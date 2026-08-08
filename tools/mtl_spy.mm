// mtl_spy.mm — DYLD_INSERT_LIBRARIES interposer that logs every Metal command
// buffer's lifecycle to a JSONL file, with kernel (PSO) names, encoder/dispatch
// counts, GPU timestamps, host waits, and commit backtraces.
//
// Build (MRC on purpose — swizzled IMPs must not let ARC re-count returns of
// new-family selectors):
//   clang++ -dynamiclib -std=c++17 -ObjC++ -fno-objc-arc -O1 mtl_spy.mm \
//     -framework Metal -framework Foundation -o mtl_spy.dylib
//
// Use:
//   MTL_SPY_OUT=/tmp/spy.jsonl DYLD_INSERT_LIBRARIES=$PWD/mtl_spy.dylib <binary>
//
// Env:
//   MTL_SPY_OUT   output path (default /tmp/mtl_spy.jsonl)
//   MTL_SPY_NOBT  set to disable commit backtraces

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <objc/runtime.h>
#include <objc/message.h>
#include <execinfo.h>
#include <dlfcn.h>
#include <mach/mach_time.h>
#include <mach-o/dyld.h>
#include <pthread.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <mutex>
#include <atomic>
#include <vector>

// ---------------------------------------------------------------- utilities

static FILE* g_out = nullptr;
static std::mutex g_out_mu;
static std::atomic<uint64_t> g_cb_seq{0};
static std::atomic<uint64_t> g_enc_seq{0};
static bool g_bt_enabled = true;
static mach_timebase_info_data_t g_tb;

static double now_s() {
  return (double)mach_absolute_time() * g_tb.numer / g_tb.denom / 1e9;
}

static uint64_t tid() {
  uint64_t t = 0;
  pthread_threadid_np(nullptr, &t);
  return t;
}

static void jesc(std::string& out, const char* s) {
  for (; *s; ++s) {
    char c = *s;
    if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
    else if ((unsigned char)c < 0x20) { out.push_back('?'); }
    else out.push_back(c);
  }
}

static void emit(const std::string& line) {
  std::lock_guard<std::mutex> l(g_out_mu);
  if (!g_out) return;
  fwrite(line.data(), 1, line.size(), g_out);
  fputc('\n', g_out);
}

__attribute__((destructor)) static void spy_fini() {
  std::lock_guard<std::mutex> l(g_out_mu);
  if (g_out) { fflush(g_out); fclose(g_out); g_out = nullptr; }
}

// ------------------------------------------------------- backtrace handling

// Dedupe backtraces by hash; full frames emitted once per hash.
static std::mutex g_bt_mu;
static std::unordered_set<uint64_t> g_bt_seen;

static uint64_t log_backtrace() {
  if (!g_bt_enabled) return 0;
  void* frames[48];
  int n = backtrace(frames, 48);
  uint64_t h = 1469598103934665603ULL;
  for (int i = 2; i < n; ++i) {  // skip our own frames
    h ^= (uint64_t)frames[i]; h *= 1099511628211ULL;
  }
  bool fresh = false;
  {
    std::lock_guard<std::mutex> l(g_bt_mu);
    fresh = g_bt_seen.insert(h).second;
  }
  if (fresh) {
    std::string line = "{\"ev\":\"bt\",\"h\":\"" + std::to_string(h) + "\",\"frames\":[";
    for (int i = 2; i < n; ++i) {
      Dl_info info;
      char buf[512];
      if (dladdr(frames[i], &info) && info.dli_fname) {
        const char* img = strrchr(info.dli_fname, '/');
        img = img ? img + 1 : info.dli_fname;
        if (info.dli_sname) {
          snprintf(buf, sizeof(buf), "%s`%s+%ld", img, info.dli_sname,
                   (long)((char*)frames[i] - (char*)info.dli_saddr));
        } else {
          snprintf(buf, sizeof(buf), "%s+0x%lx", img,
                   (long)((char*)frames[i] - (char*)info.dli_fbase));
        }
      } else {
        snprintf(buf, sizeof(buf), "%p", frames[i]);
      }
      if (i > 2) line += ",";
      line += "\"";
      jesc(line, buf);
      line += "\"";
    }
    line += "]}";
    emit(line);
  }
  return h;
}

// ------------------------------------------------ swizzling infrastructure

// Key: the Method pointer we already swizzled (avoid double swizling).
static std::mutex g_sw_mu;
static std::unordered_set<void*> g_sw_methods;
// orig IMP per (class,sel) resolved at call time via stored map keyed by name.
static std::unordered_map<std::string, IMP> g_orig;

static IMP orig_imp(id self_, SEL sel) {
  Class c = object_getClass(self_);
  std::lock_guard<std::mutex> l(g_sw_mu);
  while (c) {
    auto it = g_orig.find(std::string(class_getName(c)) + "::" + sel_getName(sel));
    if (it != g_orig.end()) return it->second;
    c = class_getSuperclass(c);
  }
  return nullptr;
}

static void swizzle(id instance, SEL sel, IMP repl) {
  if (!instance) return;
  Class cls = object_getClass(instance);
  Method m = class_getInstanceMethod(cls, sel);
  if (!m) return;
  std::lock_guard<std::mutex> l(g_sw_mu);
  if (!g_sw_methods.insert((void*)m).second) return;  // already done
  IMP orig = method_getImplementation(m);
  // Record under the class that actually holds the Method (walk up).
  Class holder = cls;
  while (holder) {
    Method hm = class_getInstanceMethod(class_getSuperclass(holder), sel);
    if (hm != m) break;
    holder = class_getSuperclass(holder);
  }
  g_orig[std::string(class_getName(holder)) + "::" + sel_getName(sel)] = orig;
  method_setImplementation(m, repl);
}

// -------------------------------------------------------- per-object state

// Attached to command buffers / encoders via associated objects.
@interface SpyCBState : NSObject {
 @public
  uint64_t seq;
  double t_create;
  double t_commit;
  int n_encoders;
  int n_user_handlers;
  std::string enc_summary;  // accumulated encoder JSON fragments
}
@end
@implementation SpyCBState
@end

@interface SpyEncState : NSObject {
 @public
  uint64_t cb_seq;
  double t_begin;
  const char* kind;
  int n_dispatch;
  uint64_t bytes_copied;
  int n_fills;
  // pso name -> count (small, linear scan fine)
  std::vector<std::pair<std::string, int>> psos;
  std::string cur_pso;
  std::string label;
}
@end
@implementation SpyEncState
@end

static const void* kCBKey = &kCBKey;
static const void* kEncKey = &kEncKey;
static const void* kEncCBKey = &kEncCBKey;
static const void* kPsoNameKey = &kPsoNameKey;

static SpyCBState* cb_state(id cb) {
  return objc_getAssociatedObject(cb, kCBKey);
}
static SpyEncState* enc_state(id enc) {
  return objc_getAssociatedObject(enc, kEncKey);
}

// ----------------------------------------------------------- PSO name hooks

typedef id (*NewPSOFn)(id, SEL, id, NSError**);
static id spy_newPSOWithFunction(id self_, SEL sel, id<MTLFunction> fn, NSError** err) {
  NewPSOFn o = (NewPSOFn)orig_imp(self_, sel);
  id pso = o(self_, sel, fn, err);
  if (pso && fn.name)
    objc_setAssociatedObject(pso, kPsoNameKey, fn.name, OBJC_ASSOCIATION_COPY);
  return pso;
}

typedef id (*NewPSOReflFn)(id, SEL, id, MTLPipelineOption, void*, NSError**);
static id spy_newPSOWithFunctionRefl(id self_, SEL sel, id<MTLFunction> fn,
                                     MTLPipelineOption opt, void* refl, NSError** err) {
  NewPSOReflFn o = (NewPSOReflFn)orig_imp(self_, sel);
  id pso = o(self_, sel, fn, opt, refl, err);
  if (pso && fn.name)
    objc_setAssociatedObject(pso, kPsoNameKey, fn.name, OBJC_ASSOCIATION_COPY);
  return pso;
}

typedef id (*NewPSODescFn)(id, SEL, MTLComputePipelineDescriptor*, MTLPipelineOption, void*, NSError**);
static id spy_newPSOWithDesc(id self_, SEL sel, MTLComputePipelineDescriptor* d,
                             MTLPipelineOption opt, void* refl, NSError** err) {
  NewPSODescFn o = (NewPSODescFn)orig_imp(self_, sel);
  id pso = o(self_, sel, d, opt, refl, err);
  NSString* name = d.label ?: d.computeFunction.name;
  if (pso && name)
    objc_setAssociatedObject(pso, kPsoNameKey, name, OBJC_ASSOCIATION_COPY);
  return pso;
}

typedef void (*NewPSOAsyncFn)(id, SEL, id, void (^)(id<MTLComputePipelineState>, NSError*));
static void spy_newPSOWithFunctionAsync(id self_, SEL sel, id<MTLFunction> fn,
                                        void (^handler)(id<MTLComputePipelineState>, NSError*)) {
  NewPSOAsyncFn o = (NewPSOAsyncFn)orig_imp(self_, sel);
  NSString* name = fn.name;
  o(self_, sel, fn, ^(id<MTLComputePipelineState> pso, NSError* err) {
    if (pso && name)
      objc_setAssociatedObject(pso, kPsoNameKey, name, OBJC_ASSOCIATION_COPY);
    handler(pso, err);
  });
}

typedef void (*NewPSODescAsyncFn)(id, SEL, MTLComputePipelineDescriptor*, MTLPipelineOption,
                                  void (^)(id<MTLComputePipelineState>, MTLComputePipelineReflection*, NSError*));
static void spy_newPSOWithDescAsync(id self_, SEL sel, MTLComputePipelineDescriptor* d,
                                    MTLPipelineOption opt,
                                    void (^handler)(id<MTLComputePipelineState>, MTLComputePipelineReflection*, NSError*)) {
  NewPSODescAsyncFn o = (NewPSODescAsyncFn)orig_imp(self_, sel);
  NSString* name = d.label ?: d.computeFunction.name;
  o(self_, sel, d, opt, ^(id<MTLComputePipelineState> pso, MTLComputePipelineReflection* refl, NSError* err) {
    if (pso && name)
      objc_setAssociatedObject(pso, kPsoNameKey, name, OBJC_ASSOCIATION_COPY);
    handler(pso, refl, err);
  });
}

static NSString* pso_name(id pso) {
  if (!pso) return @"nil";
  NSString* n = objc_getAssociatedObject(pso, kPsoNameKey);
  if (n) return n;
  NSString* l = [pso respondsToSelector:@selector(label)] ? [pso label] : nil;
  return l ?: @"?";
}

// ------------------------------------------------------------ encoder hooks

static void enc_note_pso(id enc, id pso) {
  SpyEncState* st = enc_state(enc);
  if (!st) return;
  st->cur_pso = [pso_name(pso) UTF8String];
}

static void enc_note_dispatch(id enc, MTLSize tg, MTLSize tpg, bool indirect) {
  SpyEncState* st = enc_state(enc);
  if (!st) return;
  st->n_dispatch++;
  const std::string& name = st->cur_pso.empty() ? std::string("?") : st->cur_pso;
  for (auto& p : st->psos) {
    if (p.first == name) { p.second++; return; }
  }
  char buf[128];
  if (indirect)
    snprintf(buf, sizeof(buf), "%s[ind]", name.c_str());
  else
    snprintf(buf, sizeof(buf), "%s[%lux%lux%lu]", name.c_str(),
             (unsigned long)tg.width, (unsigned long)tg.height, (unsigned long)tg.depth);
  st->psos.push_back({buf, 1});
}

typedef void (*SetPSOFn)(id, SEL, id);
static void spy_setComputePipelineState(id self_, SEL sel, id pso) {
  enc_note_pso(self_, pso);
  ((SetPSOFn)orig_imp(self_, sel))(self_, sel, pso);
}

typedef void (*DispatchTGFn)(id, SEL, MTLSize, MTLSize);
static void spy_dispatchThreadgroups(id self_, SEL sel, MTLSize tg, MTLSize tpg) {
  enc_note_dispatch(self_, tg, tpg, false);
  ((DispatchTGFn)orig_imp(self_, sel))(self_, sel, tg, tpg);
}
static void spy_dispatchThreads(id self_, SEL sel, MTLSize th, MTLSize tpg) {
  enc_note_dispatch(self_, th, tpg, false);
  ((DispatchTGFn)orig_imp(self_, sel))(self_, sel, th, tpg);
}

typedef void (*DispatchIndFn)(id, SEL, id, NSUInteger, MTLSize);
static void spy_dispatchIndirect(id self_, SEL sel, id buf, NSUInteger off, MTLSize tpg) {
  enc_note_dispatch(self_, MTLSizeMake(0,0,0), tpg, true);
  ((DispatchIndFn)orig_imp(self_, sel))(self_, sel, buf, off, tpg);
}

typedef void (*ExecICBFn)(id, SEL, id, NSRange);
static void spy_executeCommandsInBuffer(id self_, SEL sel, id icb, NSRange r) {
  SpyEncState* st = enc_state(self_);
  emit("{\"ev\":\"icb_execute\",\"t\":" + std::to_string(now_s()) +
       ",\"cb\":" + std::to_string(st ? st->cb_seq : 0) +
       ",\"len\":" + std::to_string(r.length) + "}");
  ((ExecICBFn)orig_imp(self_, sel))(self_, sel, icb, r);
}

typedef void (*CopyBufFn)(id, SEL, id, NSUInteger, id, NSUInteger, NSUInteger);
static void spy_copyFromBuffer(id self_, SEL sel, id src, NSUInteger soff,
                               id dst, NSUInteger doff, NSUInteger size) {
  SpyEncState* st = enc_state(self_);
  if (st) { st->n_dispatch++; st->bytes_copied += size; }
  ((CopyBufFn)orig_imp(self_, sel))(self_, sel, src, soff, dst, doff, size);
}

typedef void (*FillBufFn)(id, SEL, id, NSRange, uint8_t);
static void spy_fillBuffer(id self_, SEL sel, id buf, NSRange r, uint8_t v) {
  SpyEncState* st = enc_state(self_);
  if (st) { st->n_fills++; st->bytes_copied += r.length; }
  ((FillBufFn)orig_imp(self_, sel))(self_, sel, buf, r, v);
}

typedef void (*VoidFn)(id, SEL);
static void spy_endEncoding(id self_, SEL sel) {
  SpyEncState* st = enc_state(self_);
  if (st) {
    double t1 = now_s();
    std::string frag = "{\"kind\":\"";
    frag += st->kind;
    frag += "\",\"t0\":" + std::to_string(st->t_begin) +
            ",\"t1\":" + std::to_string(t1) +
            ",\"n\":" + std::to_string(st->n_dispatch);
    if (st->bytes_copied) frag += ",\"bytes\":" + std::to_string(st->bytes_copied);
    if (st->n_fills) frag += ",\"fills\":" + std::to_string(st->n_fills);
    if (!st->label.empty()) {
      frag += ",\"label\":\"";
      jesc(frag, st->label.c_str());
      frag += "\"";
    }
    if (!st->psos.empty()) {
      frag += ",\"psos\":[";
      bool first = true;
      for (auto& p : st->psos) {
        if (!first) frag += ",";
        first = false;
        frag += "[\"";
        jesc(frag, p.first.c_str());
        frag += "\"," + std::to_string(p.second) + "]";
      }
      frag += "]";
    }
    frag += "}";
    // append to the owning command buffer's summary — find via cb_seq
    // (we stored a pointer to the CB state string at encoder creation)
    NSValue* cbv = objc_getAssociatedObject(self_, kEncCBKey);
    if (cbv) {
      SpyCBState* cbst = (__bridge SpyCBState*)[cbv pointerValue];
      if (cbst) {
        if (!cbst->enc_summary.empty()) cbst->enc_summary += ",";
        cbst->enc_summary += frag;
      }
    }
  }
  ((VoidFn)orig_imp(self_, sel))(self_, sel);
}

static void hook_compute_encoder_class(id enc) {
  swizzle(enc, @selector(setComputePipelineState:), (IMP)spy_setComputePipelineState);
  swizzle(enc, @selector(dispatchThreadgroups:threadsPerThreadgroup:), (IMP)spy_dispatchThreadgroups);
  swizzle(enc, @selector(dispatchThreads:threadsPerThreadgroup:), (IMP)spy_dispatchThreads);
  swizzle(enc, @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:), (IMP)spy_dispatchIndirect);
  swizzle(enc, @selector(executeCommandsInBuffer:withRange:), (IMP)spy_executeCommandsInBuffer);
  swizzle(enc, @selector(endEncoding), (IMP)spy_endEncoding);
}

static void hook_blit_encoder_class(id enc) {
  swizzle(enc, @selector(copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:), (IMP)spy_copyFromBuffer);
  swizzle(enc, @selector(fillBuffer:range:value:), (IMP)spy_fillBuffer);
  swizzle(enc, @selector(endEncoding), (IMP)spy_endEncoding);
}

static void attach_enc_state(id enc, id cb, const char* kind) {
  if (!enc) return;
  SpyCBState* cbst = cb_state(cb);
  SpyEncState* st = [SpyEncState new];
  st->cb_seq = cbst ? cbst->seq : 0;
  st->t_begin = now_s();
  st->kind = kind;
  st->n_dispatch = 0;
  st->bytes_copied = 0;
  st->n_fills = 0;
  NSString* l = [enc respondsToSelector:@selector(label)] ? [enc label] : nil;
  if (l) st->label = [l UTF8String];
  objc_setAssociatedObject(enc, kEncKey, st, OBJC_ASSOCIATION_RETAIN);
  [st release];
  objc_setAssociatedObject(enc, kEncCBKey,
                           [NSValue valueWithPointer:(__bridge void*)cbst],
                           OBJC_ASSOCIATION_RETAIN);
  if (cbst) cbst->n_encoders++;
  // "compute" and "compute-concurrent" both get the compute hooks.
  if (strncmp(kind, "compute", 7) == 0) hook_compute_encoder_class(enc);
  else hook_blit_encoder_class(enc);
}

// ------------------------------------------------------ command buffer hooks

typedef id (*NoArgIdFn)(id, SEL);
static id spy_computeCommandEncoder(id self_, SEL sel) {
  id enc = ((NoArgIdFn)orig_imp(self_, sel))(self_, sel);
  attach_enc_state(enc, self_, "compute");
  return enc;
}
typedef id (*OneArgIdFn)(id, SEL, id);
static id spy_computeCommandEncoderWithDescriptor(id self_, SEL sel, id d) {
  id enc = ((OneArgIdFn)orig_imp(self_, sel))(self_, sel, d);
  attach_enc_state(enc, self_, "compute");
  return enc;
}
typedef id (*DispatchTypeFn)(id, SEL, NSUInteger);
static id spy_computeCommandEncoderWithDispatchType(id self_, SEL sel, NSUInteger t) {
  id enc = ((DispatchTypeFn)orig_imp(self_, sel))(self_, sel, t);
  attach_enc_state(enc, self_, t == 1 ? "compute-concurrent" : "compute");
  return enc;
}
static id spy_blitCommandEncoder(id self_, SEL sel) {
  id enc = ((NoArgIdFn)orig_imp(self_, sel))(self_, sel);
  attach_enc_state(enc, self_, "blit");
  return enc;
}
static id spy_blitCommandEncoderWithDescriptor(id self_, SEL sel, id d) {
  id enc = ((OneArgIdFn)orig_imp(self_, sel))(self_, sel, d);
  attach_enc_state(enc, self_, "blit");
  return enc;
}

typedef void (*HandlerFn)(id, SEL, id);
static void spy_addCompletedHandler(id self_, SEL sel, MTLCommandBufferHandler h) {
  SpyCBState* st = cb_state(self_);
  if (st) st->n_user_handlers++;
  ((void (*)(id, SEL, MTLCommandBufferHandler))orig_imp(self_, sel))(self_, sel, h);
}

typedef void (*EventFn)(id, SEL, id, uint64_t);
static void spy_encodeWaitForEvent(id self_, SEL sel, id ev, uint64_t val) {
  SpyCBState* st = cb_state(self_);
  emit("{\"ev\":\"wait_event\",\"t\":" + std::to_string(now_s()) +
       ",\"cb\":" + std::to_string(st ? st->seq : 0) +
       ",\"val\":" + std::to_string(val) + "}");
  ((EventFn)orig_imp(self_, sel))(self_, sel, ev, val);
}
static void spy_encodeSignalEvent(id self_, SEL sel, id ev, uint64_t val) {
  SpyCBState* st = cb_state(self_);
  emit("{\"ev\":\"signal_event\",\"t\":" + std::to_string(now_s()) +
       ",\"cb\":" + std::to_string(st ? st->seq : 0) +
       ",\"val\":" + std::to_string(val) + "}");
  ((EventFn)orig_imp(self_, sel))(self_, sel, ev, val);
}

static void spy_commit(id self_, SEL sel) {
  SpyCBState* st = cb_state(self_);
  double t = now_s();
  uint64_t bth = 0;
  if (st) {
    st->t_commit = t;
    bth = log_backtrace();
    // Register our completed handler (must precede commit). Call the original
    // IMP directly so our own handler is not counted in n_user_handlers.
    uint64_t seq = st->seq;
    auto add_orig = (void (*)(id, SEL, MTLCommandBufferHandler))orig_imp(
        self_, @selector(addCompletedHandler:));
    add_orig(self_, @selector(addCompletedHandler:), ^(id<MTLCommandBuffer> done) {
      double tc = now_s();
      std::string line = "{\"ev\":\"complete\",\"cb\":" + std::to_string(seq) +
                         ",\"t\":" + std::to_string(tc) +
                         ",\"status\":" + std::to_string((int)done.status);
      line += ",\"kstart\":" + std::to_string(done.kernelStartTime);
      line += ",\"kend\":" + std::to_string(done.kernelEndTime);
      line += ",\"gstart\":" + std::to_string(done.GPUStartTime);
      line += ",\"gend\":" + std::to_string(done.GPUEndTime);
      if (done.error) {
        line += ",\"error\":\"";
        jesc(line, done.error.localizedDescription.UTF8String ?: "?");
        line += "\"";
      }
      line += "}";
      emit(line);
    });
  }
  std::string line = "{\"ev\":\"commit\",\"cb\":" + std::to_string(st ? st->seq : 0) +
                     ",\"t\":" + std::to_string(t) +
                     ",\"tid\":" + std::to_string(tid()) +
                     ",\"tcreate\":" + std::to_string(st ? st->t_create : 0) +
                     ",\"nenc\":" + std::to_string(st ? st->n_encoders : -1) +
                     ",\"nuh\":" + std::to_string(st ? st->n_user_handlers : -1);
  NSString* lbl = [self_ respondsToSelector:@selector(label)] ? [self_ label] : nil;
  if (lbl) {
    line += ",\"label\":\"";
    jesc(line, lbl.UTF8String);
    line += "\"";
  }
  if (bth) line += ",\"bt\":\"" + std::to_string(bth) + "\"";
  if (st && !st->enc_summary.empty()) line += ",\"encs\":[" + st->enc_summary + "]";
  line += "}";
  emit(line);
  ((VoidFn)orig_imp(self_, sel))(self_, sel);
}

static void spy_enqueue(id self_, SEL sel) {
  SpyCBState* st = cb_state(self_);
  emit("{\"ev\":\"enqueue\",\"cb\":" + std::to_string(st ? st->seq : 0) +
       ",\"t\":" + std::to_string(now_s()) + ",\"tid\":" + std::to_string(tid()) + "}");
  ((VoidFn)orig_imp(self_, sel))(self_, sel);
}

static void spy_waitUntilCompleted(id self_, SEL sel) {
  SpyCBState* st = cb_state(self_);
  double t0 = now_s();
  ((VoidFn)orig_imp(self_, sel))(self_, sel);
  double t1 = now_s();
  emit("{\"ev\":\"wait\",\"cb\":" + std::to_string(st ? st->seq : 0) +
       ",\"t0\":" + std::to_string(t0) + ",\"t1\":" + std::to_string(t1) +
       ",\"tid\":" + std::to_string(tid()) + "}");
}

static void spy_waitUntilScheduled(id self_, SEL sel) {
  SpyCBState* st = cb_state(self_);
  double t0 = now_s();
  ((VoidFn)orig_imp(self_, sel))(self_, sel);
  double t1 = now_s();
  emit("{\"ev\":\"wait_sched\",\"cb\":" + std::to_string(st ? st->seq : 0) +
       ",\"t0\":" + std::to_string(t0) + ",\"t1\":" + std::to_string(t1) +
       ",\"tid\":" + std::to_string(tid()) + "}");
}

static void hook_command_buffer_class(id cb) {
  swizzle(cb, @selector(commit), (IMP)spy_commit);
  swizzle(cb, @selector(enqueue), (IMP)spy_enqueue);
  swizzle(cb, @selector(waitUntilCompleted), (IMP)spy_waitUntilCompleted);
  swizzle(cb, @selector(waitUntilScheduled), (IMP)spy_waitUntilScheduled);
  swizzle(cb, @selector(addCompletedHandler:), (IMP)spy_addCompletedHandler);
  swizzle(cb, @selector(computeCommandEncoder), (IMP)spy_computeCommandEncoder);
  swizzle(cb, @selector(computeCommandEncoderWithDescriptor:), (IMP)spy_computeCommandEncoderWithDescriptor);
  swizzle(cb, @selector(computeCommandEncoderWithDispatchType:), (IMP)spy_computeCommandEncoderWithDispatchType);
  swizzle(cb, @selector(blitCommandEncoder), (IMP)spy_blitCommandEncoder);
  swizzle(cb, @selector(blitCommandEncoderWithDescriptor:), (IMP)spy_blitCommandEncoderWithDescriptor);
  swizzle(cb, @selector(encodeWaitForEvent:value:), (IMP)spy_encodeWaitForEvent);
  swizzle(cb, @selector(encodeSignalEvent:value:), (IMP)spy_encodeSignalEvent);
}

static id new_cb_common(id cb, id queue) {
  if (!cb) return cb;
  SpyCBState* st = [SpyCBState new];
  st->seq = ++g_cb_seq;
  st->t_create = now_s();
  st->n_encoders = 0;
  st->n_user_handlers = 0;
  objc_setAssociatedObject(cb, kCBKey, st, OBJC_ASSOCIATION_RETAIN);
  [st release];
  hook_command_buffer_class(cb);
  return cb;
}

// --------------------------------------------------------------- queue hooks

static id spy_commandBuffer(id self_, SEL sel) {
  return new_cb_common(((NoArgIdFn)orig_imp(self_, sel))(self_, sel), self_);
}
static id spy_commandBufferWithUnretained(id self_, SEL sel) {
  return new_cb_common(((NoArgIdFn)orig_imp(self_, sel))(self_, sel), self_);
}
static id spy_commandBufferWithDescriptor(id self_, SEL sel, id d) {
  return new_cb_common(((OneArgIdFn)orig_imp(self_, sel))(self_, sel, d), self_);
}

static void hook_queue_class(id q) {
  if (!q) return;
  swizzle(q, @selector(commandBuffer), (IMP)spy_commandBuffer);
  swizzle(q, @selector(commandBufferWithUnretainedReferences), (IMP)spy_commandBufferWithUnretained);
  swizzle(q, @selector(commandBufferWithDescriptor:), (IMP)spy_commandBufferWithDescriptor);
  emit("{\"ev\":\"queue\",\"t\":" + std::to_string(now_s()) +
       ",\"cls\":\"" + std::string(class_getName(object_getClass(q))) + "\"}");
}

// --------------------------------------------------------------- device hooks

static id spy_newCommandQueue(id self_, SEL sel) {
  id q = ((NoArgIdFn)orig_imp(self_, sel))(self_, sel);
  hook_queue_class(q);
  return q;
}
typedef id (*NewQueueMaxFn)(id, SEL, NSUInteger);
static id spy_newCommandQueueWithMax(id self_, SEL sel, NSUInteger n) {
  id q = ((NewQueueMaxFn)orig_imp(self_, sel))(self_, sel, n);
  hook_queue_class(q);
  return q;
}
typedef id (*NewQueueDescFn)(id, SEL, id);
static id spy_newCommandQueueWithDescriptor(id self_, SEL sel, id d) {
  id q = ((NewQueueDescFn)orig_imp(self_, sel))(self_, sel, d);
  hook_queue_class(q);
  return q;
}

typedef id (*NewICBFn)(id, SEL, id, NSUInteger, NSUInteger);
static id spy_newICB(id self_, SEL sel, id desc, NSUInteger maxCount, NSUInteger opts) {
  emit("{\"ev\":\"icb_create\",\"t\":" + std::to_string(now_s()) +
       ",\"max\":" + std::to_string(maxCount) + "}");
  return ((NewICBFn)orig_imp(self_, sel))(self_, sel, desc, maxCount, opts);
}

static void hook_device(id<MTLDevice> dev) {
  if (!dev) return;
  swizzle(dev, @selector(newCommandQueue), (IMP)spy_newCommandQueue);
  swizzle(dev, @selector(newCommandQueueWithMaxCommandBufferCount:), (IMP)spy_newCommandQueueWithMax);
  if ([dev respondsToSelector:@selector(newCommandQueueWithDescriptor:)])
    swizzle(dev, @selector(newCommandQueueWithDescriptor:), (IMP)spy_newCommandQueueWithDescriptor);
  swizzle(dev, @selector(newComputePipelineStateWithFunction:error:), (IMP)spy_newPSOWithFunction);
  swizzle(dev, @selector(newComputePipelineStateWithFunction:options:reflection:error:), (IMP)spy_newPSOWithFunctionRefl);
  swizzle(dev, @selector(newComputePipelineStateWithDescriptor:options:reflection:error:), (IMP)spy_newPSOWithDesc);
  swizzle(dev, @selector(newComputePipelineStateWithFunction:completionHandler:), (IMP)spy_newPSOWithFunctionAsync);
  swizzle(dev, @selector(newComputePipelineStateWithDescriptor:options:completionHandler:), (IMP)spy_newPSOWithDescAsync);
  swizzle(dev, @selector(newIndirectCommandBufferWithDescriptor:maxCommandCount:options:), (IMP)spy_newICB);
  emit("{\"ev\":\"device\",\"t\":" + std::to_string(now_s()) +
       ",\"name\":\"" + std::string([dev.name UTF8String]) + "\"}");
}

// ------------------------------------------------------------ C interposers

extern "C" id<MTLDevice> MTLCreateSystemDefaultDevice(void);
extern "C" NSArray<id<MTLDevice>>* MTLCopyAllDevices(void);

static id<MTLDevice> spy_MTLCreateSystemDefaultDevice(void) {
  id<MTLDevice> d = MTLCreateSystemDefaultDevice();
  hook_device(d);
  return d;
}
static NSArray<id<MTLDevice>>* spy_MTLCopyAllDevices(void) {
  NSArray<id<MTLDevice>>* a = MTLCopyAllDevices();
  for (id<MTLDevice> d in a) hook_device(d);
  return a;
}

__attribute__((used)) static struct {
  const void* repl;
  const void* orig;
} interposers[] __attribute__((section("__DATA,__interpose"))) = {
    {(const void*)spy_MTLCreateSystemDefaultDevice, (const void*)MTLCreateSystemDefaultDevice},
    {(const void*)spy_MTLCopyAllDevices, (const void*)MTLCopyAllDevices},
};

// ------------------------------------------------------------------- ctor

__attribute__((constructor)) static void spy_init() {
  mach_timebase_info(&g_tb);
  const char* path = getenv("MTL_SPY_OUT");
  if (!path) path = "/tmp/mtl_spy.jsonl";
  g_out = fopen(path, "w");
  if (g_out) setvbuf(g_out, nullptr, _IOFBF, 1 << 20);
  g_bt_enabled = getenv("MTL_SPY_NOBT") == nullptr;
  fprintf(stderr, "[mtl_spy] active, logging to %s (backtraces %s)\n", path,
          g_bt_enabled ? "on" : "off");
  emit("{\"ev\":\"init\",\"t\":" + std::to_string(now_s()) + "}");
}
