#!/usr/bin/env python3
"""Analyze mtl_spy JSONL: attribute command buffers per decode token.

Segments the steady-state decode region, clusters command buffers into
per-token cycles, and decomposes per-token wall time into:
encode/host gap, scheduling latency, GPU execution, completion->next-commit.
"""
import json
import sys
from collections import Counter, defaultdict


def load(path):
    evs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                evs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return evs


def main(path, decode_window=None):
    evs = load(path)
    bts = {}
    commits = {}   # cb -> commit ev
    completes = {}  # cb -> complete ev
    waits = []     # wait events (waitUntilCompleted)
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

    cbs = []
    for cb, c in sorted(commits.items()):
        comp = completes.get(cb)
        cbs.append({
            "cb": cb,
            "t_create": c["tcreate"],
            "t_commit": c["t"],
            "tid": c["tid"],
            "nenc": c["nenc"],
            "nuh": c.get("nuh", 0),
            "label": c.get("label", ""),
            "bt": c.get("bt"),
            "encs": c.get("encs", []),
            "kstart": comp["kstart"] if comp else None,
            "kend": comp["kend"] if comp else None,
            "gstart": comp["gstart"] if comp else None,
            "gend": comp["gend"] if comp else None,
            "t_done": comp["t"] if comp else None,
            "status_ok": (comp or {}).get("status") == 4,
        })

    if not cbs:
        print("no command buffers found")
        return

    # ---- pick the decode steady state ----------------------------------
    # Heuristic: last N seconds before the final buffer, excluding the tail.
    t_end = max(c["t_commit"] for c in cbs)
    t_begin = min(c["t_commit"] for c in cbs)
    print(f"total command buffers: {len(cbs)};  span {t_end - t_begin:.1f}s")

    if decode_window:
        w0, w1 = decode_window
    else:
        # Use the last 60% of the run, back off 2s from the end.
        w1 = t_end - 2.0
        w0 = t_begin + (t_end - t_begin) * 0.4
    window = [c for c in cbs if w0 <= c["t_commit"] <= w1]
    print(f"analysis window: {w0:.2f}..{w1:.2f} ({len(window)} buffers)")

    # ---- signature for each buffer -------------------------------------
    def enc_sig(c):
        parts = []
        for enc in c["encs"] or []:
            kind = enc.get("kind", "?")
            n = enc.get("n", 0)
            names = [p[0].split("[")[0] for p in enc.get("psos", [])]
            # collapse: first up to 3 distinct kernel names
            uniq = []
            for nm in names:
                if nm not in uniq:
                    uniq.append(nm)
            parts.append(f"{kind}:{n}:{'|'.join(uniq[:4])}")
        return " + ".join(parts) if parts else "(empty)"

    sig_count = Counter()
    sig_example = {}
    for c in window:
        s = enc_sig(c)
        sig_count[s] += 1
        sig_example.setdefault(s, c)

    print("\n== buffer signatures in window (count, mean GPU us, mean dispatches) ==")
    sig_gpu = defaultdict(list)
    sig_disp = defaultdict(list)
    for c in window:
        s = enc_sig(c)
        if c["gstart"] and c["gend"]:
            sig_gpu[s].append((c["gend"] - c["gstart"]) * 1e6)
        sig_disp[s].append(sum(e.get("n", 0) for e in c["encs"] or []))
    for s, n in sig_count.most_common(30):
        g = sig_gpu.get(s) or [0]
        d = sig_disp.get(s) or [0]
        print(f"  {n:6d}x  gpu={sum(g)/len(g):9.1f}us  disp={sum(d)/len(d):7.1f}  {s[:140]}")

    # ---- backtrace attribution -----------------------------------------
    print("\n== commit backtraces in window ==")
    bt_count = Counter(c["bt"] for c in window if c.get("bt"))
    for h, n in bt_count.most_common(12):
        frames = bts.get(h, ["?"])
        # pick the most informative frames: skip Metal/libdispatch noise
        interesting = [f for f in frames if not any(
            x in f for x in ("Metal`", "libdispatch", "libsystem", "AGX", "IOGPU"))]
        print(f"  {n:6d}x  h={h}")
        for f in interesting[:8]:
            print(f"           {f}")

    # ---- token clustering ----------------------------------------------
    # Group buffers into cycles: a new cycle starts with the buffer whose
    # signature equals the most common "cycle leader". Instead of guessing,
    # use periodicity: the most frequent signature whose count ~ token count.
    # Simplest robust approach: find the signature with the max count (the
    # per-layer/graph chunk buffers will have counts = k * tokens; the
    # once-per-token ones have count = tokens). Let user inspect.

    # Estimate tokens: count of the least-frequent recurring signature group
    # >= 100 (heuristic).
    recurring = [(s, n) for s, n in sig_count.items() if n >= 50]
    if recurring:
        base = min(n for _, n in recurring)
        print(f"\nrecurring signatures suggest ~{base} tokens in window")
        print(f"buffers per token ≈ {len(window) / base:.2f}")

    # ---- time decomposition over the window -----------------------------
    # Union-of-intervals GPU busy:
    ivals = sorted((c["gstart"], c["gend"]) for c in window
                   if c["gstart"] and c["gend"] and c["gend"] > c["gstart"])
    busy = 0.0
    cur0 = cur1 = None
    for a, b in ivals:
        if cur1 is None or a > cur1:
            if cur1 is not None:
                busy += cur1 - cur0
            cur0, cur1 = a, b
        else:
            cur1 = max(cur1, b)
    if cur1 is not None:
        busy += cur1 - cur0
    span = w1 - w0
    print(f"\nGPU busy in window: {busy:.2f}s / {span:.2f}s = {100*busy/span:.1f}%")

    # per-buffer means
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else float("nan")

    encode_us = mean([(c["t_commit"] - c["t_create"]) * 1e6 for c in window])
    sched_us = mean([(c["kstart"] - c["t_commit"]) * 1e6 for c in window if c["kstart"]])
    kern_us = mean([(c["kend"] - c["kstart"]) * 1e6 for c in window if c["kstart"]])
    gpu_us = mean([(c["gend"] - c["gstart"]) * 1e6 for c in window if c["gstart"]])
    g2c_us = mean([(c["t_done"] - c["gend"]) * 1e6 for c in window if c["t_done"] and c["gend"]])
    print(f"\nper-buffer means: create->commit(encode) {encode_us:.0f}us; "
          f"commit->kernelStart(sched) {sched_us:.0f}us; kernel {kern_us:.0f}us; "
          f"gpu {gpu_us:.0f}us; gpuEnd->completedHandler {g2c_us:.0f}us")

    # commit-to-commit gaps and serialization: was buffer k+1 committed only
    # after k completed?
    wseq = sorted(window, key=lambda c: c["t_commit"])
    after_complete = 0
    before_complete = 0
    gap_after_us = []
    for prev, nxt in zip(wseq, wseq[1:]):
        if prev["t_done"] is not None:
            if nxt["t_commit"] >= prev["t_done"]:
                after_complete += 1
                gap_after_us.append((nxt["t_commit"] - prev["t_done"]) * 1e6)
            else:
                before_complete += 1
    tot = after_complete + before_complete
    if tot:
        print(f"\nserialization: {after_complete}/{tot} commits happened only AFTER "
              f"the previous buffer completed ({100*after_complete/tot:.0f}%)")
        if gap_after_us:
            gap_after_us.sort()
            mid = gap_after_us[len(gap_after_us)//2]
            print(f"  gap completed(k)->commit(k+1): mean {mean(gap_after_us):.0f}us, median {mid:.0f}us")

    # waits in window
    wwin = [w for w in waits if w0 <= w["t0"] <= w1]
    if wwin:
        tot_wait = sum(w["t1"] - w["t0"] for w in wwin)
        print(f"\nwaitUntilCompleted calls in window: {len(wwin)}, total {tot_wait:.2f}s")

    # user completion handlers
    nuh = Counter(c["nuh"] for c in window)
    print(f"user-completion-handler counts per buffer: {dict(nuh)}")

    # threads
    tids = Counter(c["tid"] for c in window)
    print(f"committing threads: {dict(tids)}")


if __name__ == "__main__":
    win = None
    if len(sys.argv) >= 4:
        win = (float(sys.argv[2]), float(sys.argv[3]))
    main(sys.argv[1], win)
