#!/usr/bin/env python3
"""Deep per-token analysis of mtl_spy JSONL: signature x backtrace join,
wait attribution, and a microsecond timeline of consecutive tokens."""
import json
import sys
from collections import Counter, defaultdict


def load(path):
    evs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    evs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return evs


def enc_sig(c):
    parts = []
    for enc in c.get("encs", []) or []:
        kind = enc.get("kind", "?")
        n = enc.get("n", 0)
        names = []
        for p in enc.get("psos", []):
            nm = p[0].split("[")[0]
            if nm not in names:
                names.append(nm)
        b = enc.get("bytes")
        s = f"{kind}:{n}"
        if b:
            s += f":{b}B"
        if names:
            s += ":" + "|".join(names[:3])
        parts.append(s)
    return " + ".join(parts) if parts else "(empty)"


def main(path, w0=None, w1=None):
    evs = load(path)
    bts, commits, completes = {}, {}, {}
    waits, sigev, waitev = [], [], []
    for e in evs:
        t = e.get("ev")
        if t == "bt":
            bts[e["h"]] = e["frames"]
        elif t == "commit":
            commits[e["cb"]] = e
        elif t == "complete":
            completes[e["cb"]] = e
        elif t == "wait":
            waits.append(e)
        elif t == "signal_event":
            sigev.append(e)
        elif t == "wait_event":
            waitev.append(e)

    def bt_tag(h):
        """Short human tag for a backtrace hash."""
        fr = bts.get(h, [])
        joined = " ".join(fr)
        if "WriteData" in joined:
            return "upload(WriteData)"
        if "PostConvert" in joined:
            return "postconvert"
        if "ReadData" in joined or "DownloadDescriptor" in joined:
            return "readback(ReadData)"
        if "TopK" in joined or "MetalSampler" in joined:
            return "sampler"
        if "GpuInferenceContextMetal8Dispatch" in joined or "GpuInferenceContextMetal" in joined:
            return "graph(Dispatch)"
        if "DelegateKernel" in joined:
            return "delegate-other"
        if "dawn" in joined.lower():
            return "dawn"
        for f in fr:
            if "litert_lm" in f and "`" in f:
                return f.split("`")[-1][:60]
        return "other:" + (fr[0][:50] if fr else "?")

    cbs = []
    for cb, c in sorted(commits.items()):
        comp = completes.get(cb)
        cbs.append({
            "cb": cb, "t_create": c["tcreate"], "t_commit": c["t"],
            "tid": c["tid"], "nenc": c["nenc"], "nuh": c.get("nuh", 0),
            "bt": c.get("bt"), "encs": c.get("encs", []),
            "gstart": comp["gstart"] if comp else None,
            "gend": comp["gend"] if comp else None,
            "kstart": comp["kstart"] if comp else None,
            "t_done": comp["t"] if comp else None,
        })
    t_end = max(c["t_commit"] for c in cbs)
    t_begin = min(c["t_commit"] for c in cbs)
    if w0 is None:
        w1 = t_end - 2.0
        w0 = t_begin + (t_end - t_begin) * 0.4
    window = [c for c in cbs if w0 <= c["t_commit"] <= w1]
    window.sort(key=lambda c: c["t_commit"])

    # --- join: signature x backtrace ---
    print("== signature x commit-site (window) ==")
    joint = Counter()
    for c in window:
        joint[(enc_sig(c)[:80], bt_tag(c.get("bt")))] += 1
    for (sig, tag), n in joint.most_common(20):
        print(f"  {n:6d}x  [{tag:24s}]  {sig}")

    # --- wait attribution ---
    cb_by_id = {c["cb"]: c for c in cbs}
    print("\n== waitUntilCompleted attribution (window) ==")
    wjoin = Counter()
    wdur = defaultdict(list)
    wafter = defaultdict(list)  # how long after gend the wait returned (idle tail)
    woverlap = defaultdict(list)  # wait start - commit of that buffer
    for w in waits:
        if not (w0 <= w["t0"] <= w1):
            continue
        c = cb_by_id.get(w["cb"])
        tag = (bt_tag(c["bt"]) if c else "?") + " / " + (enc_sig(c)[:50] if c else "?")
        wjoin[tag] += 1
        wdur[tag].append((w["t1"] - w["t0"]) * 1e6)
        if c and c["gend"]:
            wafter[tag].append((w["t1"] - c["gend"]) * 1e6)
        if c:
            woverlap[tag].append((w["t0"] - c["t_commit"]) * 1e6)
    for tag, n in wjoin.most_common(10):
        d = wdur[tag]
        print(f"  {n:6d}x  wait {sum(d)/len(d):8.0f}us mean  "
              f"(start {sum(woverlap[tag])/len(woverlap[tag]):7.0f}us after commit)  on {tag}")

    print(f"\nsignal_event: {len(sigev)}  wait_event(GPU-side): {len(waitev)}")

    # --- token segmentation: cycle starts at the upload(WriteData) buffer ---
    # fallback: buffer following the wait
    starts = [i for i, c in enumerate(window) if bt_tag(c.get("bt")) == "upload(WriteData)"]
    if len(starts) < 10:
        # fallback: first graph buffer after a blit readback
        starts = []
        prev_blit = False
        for i, c in enumerate(window):
            s = enc_sig(c)
            if prev_blit and s.startswith("compute"):
                starts.append(i)
            prev_blit = s.startswith("blit")
    print(f"\ntokens found in window: {len(starts) - 1}")

    # --- per-token decomposition ---
    tok_wall, tok_gpu, tok_host = [], [], []
    for a, b in zip(starts, starts[1:]):
        seg = window[a:b]
        t0 = seg[0]["t_commit"]
        t1 = window[b]["t_commit"]
        wall = t1 - t0
        ivals = sorted((c["gstart"], c["gend"]) for c in seg if c["gstart"] and c["gend"])
        busy, c0, c1 = 0.0, None, None
        for x, y in ivals:
            if c1 is None or x > c1:
                if c1 is not None:
                    busy += c1 - c0
                c0, c1 = x, y
            else:
                c1 = max(c1, y)
        if c1 is not None:
            busy += c1 - c0
        tok_wall.append(wall)
        tok_gpu.append(busy)
        tok_host.append(wall - busy)
    if tok_wall:
        n = len(tok_wall)
        tok_wall.sort(); tok_gpu.sort(); tok_host.sort()
        def st(v):
            return f"mean {sum(v)/len(v)*1e3:6.2f}ms  p50 {v[len(v)//2]*1e3:6.2f}ms  p90 {v[int(len(v)*0.9)]*1e3:6.2f}ms"
        print(f"token wall:      {st(tok_wall)}")
        print(f"token GPU busy:  {st(tok_gpu)}")
        print(f"token GPU idle:  {st(tok_host)}   <-- host-side serial cost")

    # --- microsecond timeline of 2 tokens near the median ---
    if len(starts) > 20:
        i = starts[len(starts) // 2]
        j = starts[len(starts) // 2 + 2]
        seg = window[i:j]
        base = seg[0]["t_commit"]
        print("\n== timeline of 2 consecutive tokens (times in us since cycle start) ==")
        print(f"{'buffer':>7} {'commit':>9} {'gpuStart':>9} {'gpuEnd':>9} {'done':>9} "
              f"{'gpu_us':>7} {'gap_c':>7}  tag/sig")
        prev_end = None
        for c in seg:
            gap = (c["gstart"] - prev_end) * 1e6 if (prev_end and c["gstart"]) else 0
            print(f"{c['cb']:>7} "
                  f"{(c['t_commit']-base)*1e6:9.0f} "
                  f"{((c['gstart'] or base)-base)*1e6:9.0f} "
                  f"{((c['gend'] or base)-base)*1e6:9.0f} "
                  f"{((c['t_done'] or base)-base)*1e6:9.0f} "
                  f"{((c['gend'] or 0)-(c['gstart'] or 0))*1e6:7.0f} "
                  f"{gap:7.0f}  "
                  f"[{bt_tag(c.get('bt')):20s}] {enc_sig(c)[:70]}")
            if c["gend"]:
                prev_end = c["gend"]
        # waits inside this span
        for w in waits:
            if seg[0]["t_commit"] <= w["t0"] <= seg[-1]["t_commit"] + 0.05:
                print(f"  WAIT cb={w['cb']} start {(w['t0']-base)*1e6:.0f}us "
                      f"end {(w['t1']-base)*1e6:.0f}us (dur {(w['t1']-w['t0'])*1e6:.0f}us)")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], float(a[2]) if len(a) > 3 else None, float(a[3]) if len(a) > 3 else None)
