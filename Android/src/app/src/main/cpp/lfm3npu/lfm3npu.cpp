// lfm3npu: LFM3-1.7B decoder on the Exynos 2400 NPU (Samsung ENN), attention core on CPU.
//
// Runs as a root helper (ENN needs /dev/vertex access) and talks a line protocol on stdin/stdout:
//   startup            -> "LOAD i n" progress lines, then "READY <vocab>" or "ERR <msg>"
//   GEN maxnew temp topk topp seed id id id ...
//                      -> "T <id>" per generated token, then "END <new> <ms_per_tok> <fed> <prefill_ms>"
//                         (the daemon keeps the processed context and only feeds the part of ids that is new;
//                          a non-matching prefix resets the state)
//   STOP               (while generating) stop after the current token
//   RESET              clear conversation state
//   QUIT
// Bundle dir: seg.txt, config.txt, seg_XX.nnc, test/sXX_{in,ref}K.bin, embed_f16.bin
#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Counts { uint32_t inputs, outputs; };
using fn_v = int (*)();
using fn_open = int (*)(const char*, uint64_t*);
using fn_close = int (*)(uint64_t);
using fn_alloc = int (*)(uint64_t, void***, Counts*, int, bool);
using fn_getfd = int (*)(void*, int*);
using fn_mi = int (*)(uint64_t, int);

struct Enn {
  fn_v init = nullptr, deinit = nullptr;
  fn_open open = nullptr; fn_close close = nullptr; fn_alloc alloc = nullptr; fn_getfd getfd = nullptr;
  fn_mi commit = nullptr, execute = nullptr;
  bool load(std::string& err) {
    const char* lib = getenv("ENN_LIB") ? getenv("ENN_LIB") : "/vendor/lib64/libenn_public_api_cpp_lib.so";
    void* h = dlopen(lib, RTLD_NOW);
    if (!h) { err = std::string("dlopen: ") + dlerror(); return false; }
    auto sym = [&](const char* s) { return dlsym(h, (std::string("_ZN3enn3api") + s).c_str()); };
    init = (fn_v)sym("13EnnInitializeEv"); deinit = (fn_v)sym("15EnnDeinitializeEv");
    open = (fn_open)sym("12EnnOpenModelEPKcPm"); close = (fn_close)sym("13EnnCloseModelEm");
    alloc = (fn_alloc)sym("21EnnAllocateAllBuffersEmPPP10_ennBufferP20_NumberOfBuffersInfoib");
    getfd = (fn_getfd)sym("33EnnGetFileDescriptorFromEnnBufferEP10_ennBufferPi");
    commit = (fn_mi)sym("15EnnBufferCommitEmi"); execute = (fn_mi)sym("15EnnExecuteModelEmi");
    if (!init || !open || !alloc || !getfd || !commit || !execute) { err = "missing ENN symbols"; return false; }
    return true;
  }
};

void dma_sync(int fd, uint64_t flags) { ioctl(fd, 0x40086200, &flags); }

std::vector<char> read_file(const std::string& p) {
  std::vector<char> b; FILE* f = fopen(p.c_str(), "rb"); if (!f) return b;
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); b.resize(n);
  if (n && fread(b.data(), 1, n, f) != (size_t)n) b.clear();
  fclose(f); return b;
}

struct Buf { int fd; size_t size; uint8_t* p; };

struct Seg {
  // spec
  std::string file; int has_post = 0, n_conv = 0, pre_layer = -1, head = 0;
  // ENN
  uint64_t id = 0; std::vector<Buf> in, out;
  std::vector<int> inmap, outmap;   // logical -> ENN buffer index
  std::vector<size_t> in_sz, out_sz; // logical byte sizes

  void write(int logical, const void* data, size_t n, size_t off = 0) {
    Buf& b = in[inmap[logical]]; dma_sync(b.fd, 2); memcpy(b.p + off, data, n); dma_sync(b.fd, 6);
  }
  void read(int logical, void* data, size_t n) {
    Buf& b = out[outmap[logical]]; dma_sync(b.fd, 1); memcpy(data, b.p, n); dma_sync(b.fd, 5);
  }
};

struct Cfg {
  int H = 2048, nh = 16, kv = 4, d = 128, K1 = 6, V = 128000, window = 256, max_ctx = 4096;
  std::map<std::string, std::pair<double, double>> rope;  // type -> (theta, partial factor)
  std::vector<std::string> types;
};

bool load_cfg(const std::string& dir, Cfg& c, std::vector<Seg>& segs, std::string& err) {
  std::FILE* f = fopen((dir + "/config.txt").c_str(), "r");
  if (!f) { err = "config.txt missing"; return false; }
  char k[64], v[4096];
  while (fscanf(f, "%63s %4095[^\n]", k, v) == 2) {
    std::string key = k; std::istringstream is(v);
    if (key == "hidden") is >> c.H; else if (key == "heads") is >> c.nh; else if (key == "kv_heads") is >> c.kv;
    else if (key == "head_dim") is >> c.d; else if (key == "conv_k1") is >> c.K1; else if (key == "vocab") is >> c.V;
    else if (key == "window") is >> c.window; else if (key == "max_ctx") is >> c.max_ctx;
    else if (key == "rope") { std::string t; double th, fr; is >> t >> th >> fr; c.rope[t] = {th, fr}; }
    else if (key == "types") { std::string t; while (is >> t) c.types.push_back(t); }
  }
  fclose(f);
  f = fopen((dir + "/seg.txt").c_str(), "r");
  if (!f) { err = "seg.txt missing"; return false; }
  char file[256]; int post, nconv, pre, head;
  while (fscanf(f, "%255s %d %d %d %d", file, &post, &nconv, &pre, &head) == 5) {
    Seg s; s.file = file; s.has_post = post; s.n_conv = nconv; s.pre_layer = pre; s.head = head; segs.push_back(s);
  }
  fclose(f);
  if (segs.empty()) { err = "seg.txt empty"; return false; }
  return true;
}

double max_err(const float* a, const float* b, size_t n) {
  double m = 0; for (size_t i = 0; i < n; i++) m = std::max(m, (double)std::fabs(a[i] - b[i])); return m;
}

bool open_seg(Enn& e, const std::string& dir, int si, Seg& s, const Cfg& c, std::string& err) {
  std::string path = dir + "/" + s.file;
  if (int rc = e.open(path.c_str(), &s.id)) { err = "EnnOpenModel(" + s.file + ") rc=" + std::to_string(rc); return false; }
  void** bufs = nullptr; Counts n{};
  if (e.alloc(s.id, &bufs, &n, 0, false)) { err = "EnnAllocateAllBuffers failed for " + s.file; return false; }
  std::vector<Buf> all;
  for (uint32_t i = 0; i < n.inputs + n.outputs; i++) {
    int fd = -1; e.getfd(bufs[i], &fd);
    size_t sz = lseek(fd, 0, SEEK_END); lseek(fd, 0, SEEK_SET);
    void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { err = "mmap failed for " + s.file; return false; }
    all.push_back({fd, sz, (uint8_t*)p});
  }
  s.in.assign(all.begin(), all.begin() + n.inputs); s.out.assign(all.begin() + n.inputs, all.end());
  // logical sizes (fp32): inputs x, [o], states...; outputs y|logits, states..., [qkvg]
  size_t H4 = c.H * 4, S4 = (size_t)c.H * c.K1 * 4, Q4 = (size_t)(c.nh * c.d + 2 * c.kv * c.d + c.nh) * 4;
  s.in_sz = {H4}; if (s.has_post) s.in_sz.push_back((size_t)c.nh * c.d * 4);
  for (int i = 0; i < s.n_conv; i++) s.in_sz.push_back(S4);
  s.out_sz = {s.head ? (size_t)c.V * 4 : H4};
  for (int i = 0; i < s.n_conv; i++) s.out_sz.push_back(S4);
  if (s.pre_layer >= 0) s.out_sz.push_back(Q4);
  if (s.in_sz.size() != s.in.size() || s.out_sz.size() != s.out.size()) {
    err = s.file + ": io count mismatch (enn " + std::to_string(s.in.size()) + "/" + std::to_string(s.out.size()) + ")"; return false;
  }
  auto fits = [](size_t have, size_t want) { return have >= want && have - want < 4096; };
  // default input map: definition order among buffers that fit
  auto map_in = [&](const std::vector<int>& prefer) {
    std::vector<int> m(s.in_sz.size(), -1); std::vector<bool> used(s.in.size(), false);
    for (size_t l = 0; l < s.in_sz.size(); l++) {
      int pick = -1;
      for (int j : prefer) if (!used[j] && fits(s.in[j].size, s.in_sz[l])) { pick = j; break; }
      if (pick < 0) return std::vector<int>();
      used[pick] = true; m[l] = pick;
    }
    return m;
  };
  std::vector<int> order(s.in.size()); for (size_t i = 0; i < order.size(); i++) order[i] = i;
  if (e.commit(s.id, 0)) { err = "EnnBufferCommit failed for " + s.file; return false; }
  // self-test: try input orders (permutations of buffer preference), pick the one that best reproduces refs
  char tp[512];
  std::vector<std::vector<float>> tin, tref;
  for (size_t l = 0; l < s.in_sz.size(); l++) {
    snprintf(tp, sizeof tp, "%s/test/s%02d_in%zu.bin", dir.c_str(), si, l); auto b = read_file(tp);
    if (b.size() != s.in_sz[l]) { tin.clear(); break; }
    tin.emplace_back((float*)b.data(), (float*)(b.data() + b.size()));
  }
  for (size_t l = 0; l < s.out_sz.size() && !tin.empty(); l++) {
    snprintf(tp, sizeof tp, "%s/test/s%02d_ref%zu.bin", dir.c_str(), si, l); auto b = read_file(tp);
    if (b.size() != s.out_sz[l]) { tref.clear(); tin.clear(); break; }
    tref.emplace_back((float*)b.data(), (float*)(b.data() + b.size()));
  }
  if (tin.empty()) {
    fprintf(stderr, "[lfm3npu] %s: no test vectors, using size order\n", s.file.c_str());
    s.inmap = map_in(order);
    std::vector<bool> used(s.out.size(), false); s.outmap.assign(s.out_sz.size(), -1);
    for (size_t l = 0; l < s.out_sz.size(); l++)
      for (size_t j = 0; j < s.out.size(); j++) if (!used[j] && fits(s.out[j].size, s.out_sz[l])) { used[j] = true; s.outmap[l] = j; break; }
    return !s.inmap.empty();
  }
  double best = 1e30; std::vector<int> best_in, best_out; std::vector<double> best_errs;
  std::sort(order.begin(), order.end());
  int tries = 0;
  do {
    auto m = map_in(order);
    if (m.empty() || (!best_in.empty() && m == best_in)) continue;
    s.inmap = m;
    for (size_t l = 0; l < tin.size(); l++) s.write(l, tin[l].data(), s.in_sz[l]);
    if (e.execute(s.id, 0)) { err = "EnnExecuteModel failed for " + s.file; return false; }
    std::vector<bool> used(s.out.size(), false); std::vector<int> om(s.out_sz.size(), -1); std::vector<double> errs;
    double total = 0;
    std::vector<float> tmp;
    for (size_t l = 0; l < s.out_sz.size(); l++) {
      double bl = 1e30; int bj = -1;
      for (size_t j = 0; j < s.out.size(); j++) {
        if (used[j] || !fits(s.out[j].size, s.out_sz[l])) continue;
        tmp.resize(s.out_sz[l] / 4); dma_sync(s.out[j].fd, 1); memcpy(tmp.data(), s.out[j].p, s.out_sz[l]); dma_sync(s.out[j].fd, 5);
        double er = max_err(tmp.data(), tref[l].data(), tmp.size());
        if (er < bl) { bl = er; bj = j; }
      }
      if (bj < 0) { total = 1e30; break; }
      used[bj] = true; om[l] = bj; errs.push_back(bl);
      double scale = 0; for (float v : tref[l]) scale = std::max(scale, (double)std::fabs(v));
      total += bl / (scale + 1e-6);
    }
    if (total < best) { best = total; best_in = m; best_out = om; best_errs = errs; }
    if (++tries >= 24) break;
  } while (std::next_permutation(order.begin(), order.end()));
  if (best_in.empty()) { err = s.file + ": could not map io buffers"; return false; }
  s.inmap = best_in; s.outmap = best_out;
  fprintf(stderr, "[lfm3npu] %s self-test max_abs_err:", s.file.c_str());
  for (double v : best_errs) fprintf(stderr, " %.4f", v);
  fprintf(stderr, " (rel score %.4f)\n", best);
  return true;
}

struct Attn {
  int layer; bool sliding; int cap; double theta, frac;
  std::vector<float> K, V;  // [kv][cap][d]
};

struct Engine {
  Enn e; Cfg c; std::vector<Seg> segs; std::vector<Attn> attn; std::map<int, int> attn_of_layer;
  const uint16_t* emb = nullptr; size_t emb_size = 0;
  std::vector<std::vector<float>> states;  // per segment, concatenated conv states (host copy not needed; kept in device buffers)
  std::vector<int> ctx; std::vector<float> logits; int pos = 0;
  std::mt19937 rng{1234};

  bool load(const std::string& dir, std::string& err) {
    if (!e.load(err)) return false;
    if (!load_cfg(dir, c, segs, err)) return false;
    int fd = open((dir + "/embed_f16.bin").c_str(), O_RDONLY);
    if (fd < 0) { err = "embed_f16.bin missing"; return false; }
    emb_size = lseek(fd, 0, SEEK_END);
    emb = (const uint16_t*)mmap(nullptr, emb_size, PROT_READ, MAP_SHARED, fd, 0);
    if (emb == MAP_FAILED) { err = "mmap embed failed"; return false; }
    if (e.init()) { err = "EnnInitialize failed"; return false; }
    for (size_t i = 0; i < segs.size(); i++) {
      printf("LOAD %zu %zu\n", i + 1, segs.size()); fflush(stdout);
      if (!open_seg(e, dir, i, segs[i], c, err)) return false;
      if (segs[i].pre_layer >= 0) {
        Attn a; a.layer = segs[i].pre_layer; const std::string& t = c.types[a.layer];
        a.sliding = t == "sliding_attention"; a.cap = a.sliding ? c.window : c.max_ctx;
        a.theta = c.rope[t].first; a.frac = c.rope[t].second;
        a.K.assign((size_t)c.kv * a.cap * c.d, 0); a.V.assign((size_t)c.kv * a.cap * c.d, 0);
        attn_of_layer[a.layer] = attn.size(); attn.push_back(std::move(a));
      }
    }
    reset();
    return true;
  }

  void reset() {
    std::vector<float> z((size_t)c.H * c.K1, 0.f);
    for (auto& s : segs) for (int k = 0; k < s.n_conv; k++) s.write(1 + s.has_post + k, z.data(), z.size() * 4);
    ctx.clear(); logits.clear(); pos = 0;
  }

  static float h2f(uint16_t h) {
    uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, f;
    if (e == 0) { if (m == 0) f = s; else { e = 127 - 15 + 1; while (!(m & 0x400)) { m <<= 1; e--; } m &= 0x3ff; f = s | (e << 23) | (m << 13); } }
    else if (e == 31) f = s | 0x7f800000 | (m << 13);
    else f = s | ((e + 127 - 15) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r;
  }

  void rope(float* x, int nheads, double theta, double frac, int p) {
    int d = c.d, half = d / 2, n = (int)(d * frac) / 2;
    for (int i = 0; i < n; i++) {
      double inv = 1.0 / std::pow(theta, 2.0 * i / d), a = p * inv; float cs = std::cos(a), sn = std::sin(a);
      for (int h = 0; h < nheads; h++) {
        float* v = x + h * d; float x1 = v[i], x2 = v[i + half];
        v[i] = x1 * cs - x2 * sn; v[i + half] = x2 * cs + x1 * sn;
      }
    }
  }

  // host attention core: qkvg -> o (nh*d), updates the layer cache
  void attention(Attn& a, std::vector<float>& qkvg, std::vector<float>& o, int p) {
    int nh = c.nh, kv = c.kv, d = c.d, rep = nh / kv;
    float* q = qkvg.data(); float* k = q + nh * d; float* v = k + kv * d; float* g = v + kv * d;
    rope(q, nh, a.theta, a.frac, p); rope(k, kv, a.theta, a.frac, p);
    int slot = a.sliding ? p % a.cap : p;
    for (int h = 0; h < kv; h++) {
      memcpy(&a.K[((size_t)h * a.cap + slot) * d], k + h * d, d * 4);
      memcpy(&a.V[((size_t)h * a.cap + slot) * d], v + h * d, d * 4);
    }
    int n = a.sliding ? std::min(p + 1, a.cap) : p + 1;   // valid slots
    std::vector<float> sc(n);
    float scale = 1.0f / std::sqrt((float)d);
    o.assign((size_t)nh * d, 0.f);
    for (int hq = 0; hq < nh; hq++) {
      int hk = hq / rep; const float* qh = q + hq * d; const float* Kb = &a.K[(size_t)hk * a.cap * d]; const float* Vb = &a.V[(size_t)hk * a.cap * d];
      float mx = -1e30f;
      for (int j = 0; j < n; j++) { const float* kj = Kb + (size_t)j * d; float s = 0; for (int t = 0; t < d; t++) s += qh[t] * kj[t]; sc[j] = s * scale; mx = std::max(mx, sc[j]); }
      float sum = 0; for (int j = 0; j < n; j++) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
      float gate = 1.0f / (1.0f + std::exp(-g[hq]));
      float* oh = &o[(size_t)hq * d];
      for (int j = 0; j < n; j++) { float w = sc[j] / sum * gate; const float* vj = Vb + (size_t)j * d; for (int t = 0; t < d; t++) oh[t] += w * vj[t]; }
    }
  }

  bool step(int tid, std::string& err) {
    if (tid < 0 || (size_t)(tid + 1) * c.H * 2 > emb_size) { err = "bad token id"; return false; }
    if (pos >= c.max_ctx) { err = "context full"; return false; }
    std::vector<float> x(c.H), o, qkvg((size_t)c.nh * c.d + 2 * c.kv * c.d + c.nh), st((size_t)c.H * c.K1);
    for (int i = 0; i < c.H; i++) x[i] = h2f(emb[(size_t)tid * c.H + i]);
    for (auto& s : segs) {
      s.write(0, x.data(), x.size() * 4);
      if (s.has_post) s.write(1, o.data(), o.size() * 4);
      if (int rc = e.execute(s.id, 0)) { err = "EnnExecuteModel rc=" + std::to_string(rc) + " " + s.file; return false; }
      if (s.head) { logits.resize(c.V); s.read(0, logits.data(), (size_t)c.V * 4); }
      else s.read(0, x.data(), x.size() * 4);
      for (int k = 0; k < s.n_conv; k++) { s.read(1 + k, st.data(), st.size() * 4); s.write(1 + s.has_post + k, st.data(), st.size() * 4); }
      if (s.pre_layer >= 0) {
        s.read(1 + s.n_conv, qkvg.data(), qkvg.size() * 4);
        attention(attn[attn_of_layer[s.pre_layer]], qkvg, o, pos);
      }
    }
    ctx.push_back(tid); pos++;
    return true;
  }

  int sample(float temp, int topk, float topp) {
    int V = (int)logits.size();
    if (temp <= 0 || topk == 1) return (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    if (topk <= 0 || topk > V) topk = std::min(V, 256);
    std::vector<int> idx(V); for (int i = 0; i < V; i++) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    std::vector<double> p(topk); double mx = logits[idx[0]], sum = 0;
    for (int i = 0; i < topk; i++) { p[i] = std::exp((logits[idx[i]] - mx) / temp); sum += p[i]; }
    double cum = 0; int keep = topk;
    for (int i = 0; i < topk; i++) { p[i] /= sum; cum += p[i]; if (cum >= topp) { keep = i + 1; break; } }
    std::discrete_distribution<int> dist(p.begin(), p.begin() + keep);
    return idx[dist(rng)];
  }
};

bool stop_requested() {
  pollfd pf{0, POLLIN, 0};
  if (poll(&pf, 1, 0) <= 0) return false;
  char line[256];
  if (!fgets(line, sizeof line, stdin)) return true;
  return strncmp(line, "STOP", 4) == 0 || strncmp(line, "QUIT", 4) == 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s BUNDLE_DIR\n", argv[0]); return 2; }
  setvbuf(stdout, nullptr, _IOLBF, 0);
  Engine eng; std::string err;
  auto t0 = std::chrono::steady_clock::now();
  if (!eng.load(argv[1], err)) { printf("ERR %s\n", err.c_str()); return 1; }
  fprintf(stderr, "[lfm3npu] loaded %zu segments in %.1fs\n", eng.segs.size(),
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  printf("READY %d\n", eng.c.V);
  std::string line; char buf[1 << 16];
  std::vector<int> stops = {124900, 124899, 124896};
  if (const char* s = getenv("LFM3_STOPS")) { stops.clear(); std::istringstream is(s); int v; while (is >> v) stops.push_back(v); }
  while (fgets(buf, sizeof buf, stdin)) {
    line = buf;
    while (!line.empty() && line.back() != '\n' && fgets(buf, sizeof buf, stdin)) line += buf;  // long GEN lines
    std::istringstream is(line); std::string cmd; is >> cmd;
    if (cmd == "QUIT") break;
    if (cmd == "RESET") { eng.reset(); printf("OK\n"); continue; }
    if (cmd != "GEN") { printf("ERR unknown command\n"); continue; }
    int maxnew, topk; float temp, topp; unsigned seed; is >> maxnew >> temp >> topk >> topp >> seed;
    eng.rng.seed(seed);
    std::vector<int> ids; int v; while (is >> v) ids.push_back(v);
    size_t p = 0; while (p < ids.size() && p < eng.ctx.size() && ids[p] == eng.ctx[p]) p++;
    bool ok = true;
    if (p < eng.ctx.size()) { eng.reset(); p = 0; }
    auto tp = std::chrono::steady_clock::now(); int fed = 0;
    for (size_t i = p; i < ids.size() && ok; i++) { ok = eng.step(ids[i], err); fed++; }
    double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();
    if (ok && eng.logits.empty()) { ok = false; err = "no logits (empty prompt)"; }
    int n = 0; double gen_ms = 0;
    while (ok && n < maxnew) {
      int t = eng.sample(temp, topk, topp);
      printf("T %d\n", t); n++;
      if (std::find(stops.begin(), stops.end(), t) != stops.end()) break;
      if (stop_requested()) { ok = eng.step(t, err); break; }  // keep ctx == tokens shown to the app
      auto ts = std::chrono::steady_clock::now();
      ok = eng.step(t, err);
      gen_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
    }
    if (!ok) { printf("ERR %s\n", err.c_str()); eng.reset(); continue; }
    printf("END %d %.1f %d %.0f\n", n, n > 1 ? gen_ms / (n - 1) : 0.0, fed, prefill_ms);
  }
  if (eng.e.deinit) eng.e.deinit();
  return 0;
}
