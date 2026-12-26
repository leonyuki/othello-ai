// Experimental neural evaluations trained on the data of train-wthor.cpp.
//   check  <dataDir> <linear.bin>                      holdout of the linear model
//   lin    <dataDir> <in.bin|-> <out.bin> <epochs> <lr> <l2>   linear SGD from an initial model, l2 towards it
//   table  <dataDir> <out.bin> <hidden> <steps> <batch> <lr>   per-class MLPs compiled to tables
//   embed  <dataDir> <linear.bin> <out> <K> <M> <epochs> <lrEmb> <lrDense> <lrLin> [classMask]
//   prune  <dataDir> <in.net> <out.net> <minCount>     drop rarely seen slots
//   net    <dataDir> <linear.bin|-> <x.net> [x.check]   holdout of a saved net
#include "nn-common.hpp"
static int NT = 3;
static void saveLin(const Lin& L, const char* p) {
    FILE* f = fopen(p, "wb");
    for (int s = 0; s < NS; ++s) { fwrite(L.w[s].data(), 4, NSTORE, f); fwrite(L.mob[s], 4, MOBN, f); fwrite(L.pot[s], 4, POTN, f); fwrite(L.bias[s], 4, 2, f); }
    fclose(f);
}
static int cmdLin(char** a) {
    Data d = loadData(a[2], 4); Lin L; if (a[3][0] == '-') L.init(); else L.read(a[3]);
    const Lin L0 = L; int ep = atoi(a[5]); float lr0 = atof(a[6]), l2 = atof(a[7]); std::mt19937 rng(3); double t0 = now();
    for (int e = 0; e < ep; ++e) {
        std::shuffle(d.tr.begin(), d.tr.end(), rng); float lr = lr0 * (1.f - 0.95f * e / std::max(1, ep - 1));
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < d.tr.size(); ++i) {
            if (i + 8 < d.tr.size()) __builtin_prefetch(&d.r[d.tr[i + 8]]);
            const Rec& r = d.r[d.tr[i]]; int f[64]; feats(r.P, r.O, f); int s = stageOf(f[NI + 4] - O_D);
            float st = lr * (r.target - L.eval(s, f)); L.sgd(s, f, st);
            if (l2 > 0) { float* W = L.w[s].data(); const float* Z = L0.w[s].data(); for (int j = 0; j < NI; ++j) { int k = slotParam[f[j]]; W[k] -= lr * l2 * (W[k] - Z[k]); } }
        }
        char t[64]; snprintf(t, 64, "lin ep%d %.0fs", e, now() - t0); report(d, t, [&](int s, const int* f) { return L.eval(s, f); });
    }
    saveLin(L, a[4]); return 0;
}
// ---- per-class MLP compiled to tables -------------------------------------
struct Adam { std::vector<float> m, v; void init(size_t n) { m.assign(n, 0); v.assign(n, 0); }
    void step(float* w, const float* g, size_t n, float lr, int t) {
        float c1 = 1 - std::pow(0.9f, t), c2 = 1 - std::pow(0.999f, t);
        #pragma omp simd
        for (size_t i = 0; i < n; ++i) { m[i] = 0.9f * m[i] + 0.1f * g[i]; v[i] = 0.999f * v[i] + 0.001f * g[i] * g[i]; w[i] -= lr * (m[i] / c1) / (std::sqrt(v[i] / c2) + 1e-8f); }
    } };
static int cmdTable(char** a) {
    Data d = loadData(a[2], 4); const int H = atoi(a[4]), steps = atoi(a[5]), B = atoi(a[6]); const float lr0 = atof(a[7]);
    Lin L; L.init(); const size_t nc = C.size(); double t0 = now(); std::mt19937 rng(5); std::normal_distribution<float> N(0, 1);
    // Parameters per class: E[3n][H], W[H][H], b[H], V[NS][H].
    struct P { int n; size_t e, w, b, v, total; }; std::vector<P> ps; std::vector<std::vector<float>> w(nc), g(nc); std::vector<Adam> ad(nc);
    for (size_t c = 0; c < nc; ++c) { P p; p.n = C[c].n; p.e = 0; p.w = 3 * p.n * H; p.b = p.w + H * H; p.v = p.b + H; p.total = p.v + NS * H; ps.push_back(p);
        w[c].resize(p.total); for (size_t i = 0; i < p.w; ++i) w[c][i] = N(rng) / std::sqrt(float(p.n)); for (size_t i = p.w; i < p.b; ++i) w[c][i] = N(rng) / std::sqrt(float(H)); for (size_t i = p.b; i < p.total; ++i) w[c][i] = 0;
        for (size_t i = p.v; i < p.total; ++i) w[c][i] = 0.01f * N(rng); ad[c].init(p.total); }
    // Representative raw index of every stored weight.
    std::vector<int> repOf(NSTORE); for (size_t c = 0; c < nc; ++c) for (int s = 0; s < C[c].slots; ++s) if (slotSign[clsSlot[c] + s] > 0) repOf[slotParam[clsSlot[c] + s]] = C[c].rep[s];
    const int XN = MOBN + POTN + 2; std::vector<float> xg(NS * XN); std::vector<float> xw(NS * XN, 0.f); Adam xa; xa.init(xw.size());
    std::vector<std::vector<float>> TG(NT, std::vector<float>(size_t(NS) * NSTORE)); std::vector<std::vector<float>> XG(NT, std::vector<float>(NS * XN));
    std::uniform_int_distribution<size_t> pick(0, d.tr.size() - 1);
    auto syncX = [&] { for (int s = 0; s < NS; ++s) { memcpy(L.mob[s], &xw[s * XN], 4 * MOBN); memcpy(L.pot[s], &xw[s * XN + MOBN], 4 * POTN); memcpy(L.bias[s], &xw[s * XN + MOBN + POTN], 8); } };
    // One MLP evaluation: h1 = relu(sum E), h2 = relu(W h1 + b), out[s] = V[s].h2
    auto fwd = [&](int c, int raw, float* h1, float* h2) {
        const float* q = w[c].data(); const P& p = ps[c]; for (int h = 0; h < H; ++h) h1[h] = 0; int r = raw;
        for (int i = 0; i < p.n; ++i) { const float* e = q + (3 * i + r % 3) * H; r /= 3; for (int h = 0; h < H; ++h) h1[h] += e[h]; }
        for (int h = 0; h < H; ++h) { h1[h] = std::max(0.f, h1[h]); h2[h] = q[p.b + h]; }
        for (int k = 0; k < H; ++k) { const float x = h1[k]; const float* W = q + p.w + k * H; for (int h = 0; h < H; ++h) h2[h] += x * W[h]; }
        for (int h = 0; h < H; ++h) h2[h] = std::max(0.f, h2[h]);
    };
    auto cls = [&](int k) { int c = nc - 1; while (clsStore[c] > k) c--; return c; };
    auto variants = [&](int c, int k, int* v) { int r = repOf[k]; v[0] = r; v[1] = remap(r, C[c].n, C[c].sym.data(), false); v[2] = remap(r, C[c].n, nullptr, true); v[3] = remap(v[1], C[c].n, nullptr, true); return v[0] == v[1] ? 1 : 2; };
    for (int st = 1; st <= steps + 1; ++st) {
        #pragma omp parallel for schedule(dynamic, 512)
        for (int k = 0; k < NSTORE; ++k) {
            int c = cls(k), v[4]; int nv = variants(c, k, v); alignas(32) float h1[128], h2[128], a2[128] = {};
            for (int z = 0; z < 4; ++z) { if (nv == 1 && (z & 1)) continue; fwd(c, v[z], h1, h2); float sg = (z < 2 ? 1.f : -1.f) / nv; for (int h = 0; h < H; ++h) a2[h] += sg * h2[h]; }
            for (int s = 0; s < NS; ++s) { const float* V = &w[c][ps[c].v + s * H]; float o = 0; for (int h = 0; h < H; ++h) o += V[h] * a2[h]; L.w[s][k] = o; }
        }
        syncX();
        if (st % 250 == 0 || st == steps + 1) { char t[64]; snprintf(t, 64, "table st%d %.0fs", st, now() - t0); report(d, t, [&](int s, const int* f) { return L.eval(s, f); }); }
        if (st > steps) break;
        std::vector<uint32_t> bt(B); for (auto& x : bt) x = d.tr[pick(rng)];
        #pragma omp parallel
        {
            auto& T = TG[omp_get_thread_num()]; auto& X = XG[omp_get_thread_num()]; std::fill(T.begin(), T.end(), 0.f); std::fill(X.begin(), X.end(), 0.f);
            #pragma omp for schedule(static)
            for (int i = 0; i < B; ++i) {
                if (i + 8 < B) __builtin_prefetch(&d.r[bt[i + 8]]);
                const Rec& r = d.r[bt[i]]; int f[64]; feats(r.P, r.O, f); int s = stageOf(f[NI + 4] - O_D); float e = (L.eval(s, f) - r.target) / B; float* G = &T[size_t(s) * NSTORE];
                for (int j = 0; j < NI; ++j) G[slotParam[f[j]]] += slotSign[f[j]] * e;
                float* x = &X[s * XN]; x[f[NI] - O_MM] += e; x[f[NI + 1] - O_OM] -= e; x[MOBN + f[NI + 2] - O_MP] += e; x[MOBN + f[NI + 3] - O_OP] -= e; x[MOBN + POTN + ((f[NI + 4] - O_D) & 1)] += e;
            }
        }
        for (int t = 1; t < NT; ++t) for (size_t i = 0; i < xg.size(); ++i) XG[0][i] += XG[t][i];
        for (size_t c = 0; c < nc; ++c) g[c].assign(ps[c].total, 0.f);
        #pragma omp parallel
        {
            std::vector<std::vector<float>> lg(nc); for (size_t c = 0; c < nc; ++c) lg[c].assign(ps[c].total, 0.f);
            #pragma omp for schedule(dynamic, 512)
            for (int k = 0; k < NSTORE; ++k) {
                float G[NS]; bool any = false; for (int s = 0; s < NS; ++s) { G[s] = 0; for (int t = 0; t < NT; ++t) G[s] += TG[t][size_t(s) * NSTORE + k]; any |= G[s] != 0; } if (!any) continue;
                int c = cls(k), v[4]; int nv = variants(c, k, v); const P& p = ps[c]; const float* q = w[c].data(); float* gg = lg[c].data(); alignas(32) float h1[128], h2[128], d2[128] = {}, d1[128];
                for (int s = 0; s < NS; ++s) for (int h = 0; h < H; ++h) d2[h] += G[s] * q[p.v + s * H + h];
                for (int z = 0; z < 4; ++z) { if (nv == 1 && (z & 1)) continue; fwd(c, v[z], h1, h2); float sg = (z < 2 ? 1.f : -1.f) / nv; float dd[128];
                    for (int s = 0; s < NS; ++s) for (int h = 0; h < H; ++h) gg[p.v + s * H + h] += sg * G[s] * h2[h];
                    for (int h = 0; h < H; ++h) { dd[h] = h2[h] > 0 ? sg * d2[h] : 0; gg[p.b + h] += dd[h]; }
                    for (int j = 0; j < H; ++j) { const float* W = q + p.w + j * H; float* gW = gg + p.w + j * H; float o = 0; const float x = h1[j]; if (x > 0) { for (int h = 0; h < H; ++h) { o += dd[h] * W[h]; gW[h] += x * dd[h]; } } d1[j] = o; }
                    int r = v[z]; for (int i = 0; i < p.n; ++i) { float* e = gg + (3 * i + r % 3) * H; r /= 3; for (int h = 0; h < H; ++h) e[h] += d1[h]; }
                }
            }
            #pragma omp critical
            for (size_t c = 0; c < nc; ++c) for (size_t i = 0; i < g[c].size(); ++i) g[c][i] += lg[c][i];
        }
        float lr = lr0 * (st > steps * 0.5 ? 0.02f + 0.98f * (steps - st) / (steps * 0.5f) : 1.f);
        for (size_t c = 0; c < nc; ++c) ad[c].step(w[c].data(), g[c].data(), g[c].size(), lr, st);
        xa.step(xw.data(), XG[0].data(), xw.size(), lr * 20, st);
    }
    saveLin(L, a[3]); return 0;
}
// ---- pattern embeddings + small mixing net ----------------------------------
// acc[k] = sum of E[slot][k]; h = clip(W1[s] acc + b1[s], 0, 1); y = linear + 16 * W2[s].h
static const float YS = 16;
static int cmdEmbed(int argc, char** a) {
    Data d = loadData(a[2], getenv("RNDREP") ? atoi(getenv("RNDREP")) : 4, getenv("FRAC") ? atof(getenv("FRAC")) : 1);
    Lin L; if (a[3][0] == '-') L.init(); else L.read(a[3]);
    const std::string out = a[4]; const int K = atoi(a[5]), M = atoi(a[6]), ep = atoi(a[7]); const float le = atof(a[8]), ld = atof(a[9]), ll = atof(a[10]);
    const int mask = argc > 11 ? strtol(a[11], nullptr, 0) : 0x3ff; const float wdE = getenv("WDE") ? atof(getenv("WDE")) : 0;
    std::mt19937 rng(11); std::normal_distribution<float> N(0, 1);
    std::vector<int> use; for (int i = 0; i < NI; ++i) if (mask >> I[i].cls & 1) use.push_back(i); for (int i = 0; i < NX; ++i) use.push_back(NI + i); const int nu = use.size();
    std::vector<float> E(size_t(NFEAT_SLOTS) * K), G(E.size(), 1e-3f); // zero start: slots never seen in training stay 0
    const size_t DS = M * K + M + M; std::vector<float> D(NS * DS); // W1[M][K], b1[M], W2[M]
    { std::vector<float> D0(DS); for (int i = 0; i < M * K; ++i) D0[i] = N(rng) / std::sqrt(float(K)) * 1.5f; for (int i = 0; i < M; ++i) D0[M * K + i] = 0.5f * (i % 2) + 0.25f, D0[M * K + M + i] = 0.02f * N(rng); for (int s = 0; s < NS; ++s) std::copy(D0.begin(), D0.end(), &D[s * DS]); }
    std::vector<float> m(D.size()), v(D.size()); std::vector<int> tt(NS);
    auto net = [&](int s, const int* f, float* acc, float* h, float* z) {
        for (int k = 0; k < K; ++k) acc[k] = 0;
        for (int j = 0; j < nu; ++j) { const float* e = &E[size_t(f[use[j]]) * K]; for (int k = 0; k < K; ++k) acc[k] += e[k]; }
        const float* W = &D[s * DS]; float y = 0;
        for (int i = 0; i < M; ++i) { float o = W[M * K + i]; for (int k = 0; k < K; ++k) o += W[i * K + k] * acc[k]; z[i] = o; h[i] = std::min(1.f, std::max(0.f, o)); y += h[i] * W[M * K + M + i]; }
        return y;
    };
    auto full = [&](int s, const int* f) { float acc[64], h[64], z[64]; return L.eval(s, f) + YS * net(s, f, acc, h, z); };
    printf("K %d M %d mask %x emb %zu dense %zu train %zu\n", K, M, mask, E.size(), D.size(), d.tr.size()); double t0 = now();
    report(d, "init", [&](int s, const int* f) { return L.eval(s, f); });
    // MINCNT: pattern slots seen less often stay zero, so they need not be stored.
    std::vector<uint8_t> off(NFEAT_SLOTS); if (getenv("MINCNT")) { std::vector<uint32_t> cn(NFEAT_SLOTS); const uint32_t mn = atoi(getenv("MINCNT")); for (auto i : d.tr) { int q[64]; feats(d.r[i].P, d.r[i].O, q); for (int j = 0; j < NI; ++j) cn[q[j]]++; } int kept = 0; for (int i = 0; i < NSLOT; ++i) { off[i] = cn[i] < mn; kept += !off[i]; } printf("kept slots %d\n", kept); }
    const size_t total = d.tr.size() * ep; size_t done = 0;
    for (int e = 0; e < ep; ++e) {
        std::shuffle(d.tr.begin(), d.tr.end(), rng); double loss = 0;
        #pragma omp parallel reduction(+ : loss)
        {
            std::vector<float> g(NS * DS); int cnt[NS] = {}; const int BS = 32; size_t local = 0; float lr = 1;
            #pragma omp for schedule(static)
            for (size_t i = 0; i < d.tr.size(); ++i) {
                if (i + 8 < d.tr.size()) __builtin_prefetch(&d.r[d.tr[i + 8]]);
                if (local++ % 4096 == 0) { size_t x; if (local > 1) { 
                    #pragma omp atomic
                    done += 4096; }
                    #pragma omp atomic read
                    x = done; 
                    float p = float(x) / total; lr = std::max(0.02f, 0.5f * (1 + std::cos(3.14159f * std::min(1.f, p)))); }
                const Rec& r = d.r[d.tr[i]]; int f[64]; feats(r.P, r.O, f); int s = stageOf(f[NI + 4] - O_D); float acc[64], h[64], z[64], da[64] = {};
                float y = net(s, f, acc, h, z), lin = L.eval(s, f), err = lin / YS + y - r.target / YS; loss += err * err;
                const float* W = &D[s * DS]; float* gs = &g[s * DS];
                for (int q = 0; q < M; ++q) { gs[M * K + M + q] += err * h[q]; float dz = (z[q] > 0 && z[q] < 1) ? err * W[M * K + M + q] : 0.f; if (dz != 0) { gs[M * K + q] += dz; for (int k = 0; k < K; ++k) { da[k] += dz * W[q * K + k]; gs[q * K + k] += dz * acc[k]; } } }
                const float l = le * lr;
                for (int j = 0; j < nu; ++j) { if (off[f[use[j]]]) continue; size_t o = size_t(f[use[j]]) * K; float *ee = &E[o], *gg = &G[o]; for (int k = 0; k < K; ++k) { gg[k] += da[k] * da[k]; ee[k] -= l * (da[k] / std::sqrt(gg[k]) + wdE * ee[k]); } }
                if (ll > 0) L.sgd(s, f, -ll * lr * YS * err);
                if (++cnt[s] == BS) {
                    cnt[s] = 0; int t = ++tt[s]; float c1 = 1 - std::pow(0.9f, float(t)), c2 = 1 - std::pow(0.999f, float(t)); float *w = &D[s * DS], *mm = &m[s * DS], *vv = &v[s * DS]; float x = ld * lr;
                    #pragma omp simd
                    for (size_t q = 0; q < DS; ++q) { float gr = gs[q] / BS; gs[q] = 0; mm[q] = 0.9f * mm[q] + 0.1f * gr; vv[q] = 0.999f * vv[q] + 0.001f * gr * gr; w[q] -= x * (mm[q] / c1) / (std::sqrt(vv[q] / c2) + 1e-7f); }
                }
            }
        }
        done = d.tr.size() * (e + 1);
        char t[96]; snprintf(t, 96, "ep%d %.0fs train %.3f", e, now() - t0, YS * std::sqrt(loss / d.tr.size())); report(d, t, full);
    }
    // <out>.net: int32 K,M,mask,NFEAT_SLOTS; float E, D. <out>.lin: the linear part.
    FILE* f = fopen((out + ".net").c_str(), "wb"); int hd[4] = {K, M, mask, NFEAT_SLOTS}; fwrite(hd, 4, 4, f); fwrite(E.data(), 4, E.size(), f); fwrite(D.data(), 4, D.size(), f); fclose(f); saveLin(L, (out + ".lin").c_str());
    return 0;
}
// Holdout of a saved net plus linear part; writes P,O,target,prediction records
// (every 7th held-out position) for check-eval.ts.
static int cmdNet(int c, char** a) {
    Data d = loadData(a[2], 1); Lin L; if (a[3][0] == '-') L.init(); else L.read(a[3]);
    FILE* f = fopen(a[4], "rb"); if (!f) { perror(a[4]); return 1; } int hd[4]; if (fread(hd, 4, 4, f) != 4) return 1;
    const int K = hd[0], M = hd[1], mask = hd[2]; const size_t DS = M * (K + 2); std::vector<float> E(size_t(hd[3]) * K), D(NS * DS);
    if (hd[3] != NFEAT_SLOTS || fread(E.data(), 4, E.size(), f) != E.size() || fread(D.data(), 4, D.size(), f) != D.size()) return 1;
    fclose(f);
    auto ev = [&](int s, const int* f) {
        float acc[64] = {}; for (int j = 0; j < NI + NX; ++j) if (j >= NI || (mask >> I[j].cls & 1)) for (int k = 0; k < K; ++k) acc[k] += E[size_t(f[j]) * K + k];
        const float* W = &D[s * DS]; float y = 0; for (int i = 0; i < M; ++i) { float o = W[M * K + i]; for (int k = 0; k < K; ++k) o += W[i * K + k] * acc[k]; y += std::min(1.f, std::max(0.f, o)) * W[M * K + M + i]; }
        return L.eval(s, f) + YS * y;
    };
    report(d, "net", ev);
    if (c > 5) { FILE* o = fopen(a[5], "wb"); int k = 0; for (auto& v : d.va) for (auto i : v) if (k++ % 7 == 0) { int q[64]; feats(d.r[i].P, d.r[i].O, q); float x[2] = {d.r[i].target, ev(stageOf(q[NI + 4] - O_D), q)}; fwrite(&d.r[i].P, 8, 2, o); fwrite(x, 4, 2, o); } fclose(o); }
    return 0;
}
// Zero the vectors of pattern slots seen fewer than <min> times in training,
// so that export-net.ts can leave them out.
static int cmdPrune(char** a) {
    Data d = loadData(a[2], 1); FILE* f = fopen(a[3], "rb"); int hd[4]; if (!f || fread(hd, 4, 4, f) != 4) return 1;
    std::vector<float> E(size_t(hd[3]) * hd[0]), D(NS * hd[1] * (hd[0] + 2)); if (fread(E.data(), 4, E.size(), f) != E.size() || fread(D.data(), 4, D.size(), f) != D.size()) return 1;
    fclose(f); std::vector<uint32_t> cnt(NFEAT_SLOTS); const uint32_t mn = atoi(a[5]);
    for (auto i : d.tr) { int q[64]; feats(d.r[i].P, d.r[i].O, q); for (int j = 0; j < NI; ++j) cnt[q[j]]++; }
    for (uint32_t t : {1, 3, 5, 10, 20, 50, 100, 200}) { int n = 0; for (int i = 0; i < NSLOT; ++i) n += cnt[i] >= t; printf(">=%u: %d slots\n", t, n); }
    for (int i = 0; i < NSLOT; ++i) if (cnt[i] < mn) for (int k = 0; k < hd[0]; ++k) E[size_t(i) * hd[0] + k] = 0;
    f = fopen(a[4], "wb"); fwrite(hd, 4, 4, f); fwrite(E.data(), 4, E.size(), f); fwrite(D.data(), 4, D.size(), f); fclose(f); return 0;
}
int main(int c, char** a) {
    if (getenv("THREADS")) NT = atoi(getenv("THREADS")); omp_set_num_threads(NT); build(); printf("slots %d stored %d raw %d instances %d\n", NSLOT, NSTORE, NRAW, NI);
    std::string m = c > 1 ? a[1] : "";
    if (m == "check") { Data d = loadData(a[2], 1); Lin L; L.read(a[3]); report(d, "linear", [&](int s, const int* f) { return L.eval(s, f); }); return 0; }
    if (m == "lin" && c == 8) return cmdLin(a);
    if (m == "table" && c == 8) return cmdTable(a);
    if (m == "embed" && c >= 11) return cmdEmbed(c, a);
    if (m == "prune" && c == 6) return cmdPrune(a);
    if (m == "net" && c >= 5) return cmdNet(c, a);
    puts("see header comment"); return 1;
}
