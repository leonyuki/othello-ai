// Policy net: which move would a deeper search play? Trained with softmax
// cross-entropy over the legal moves. Score of a move = sum of the vectors of
// all board patterns through its square (component 0), plus M ReLU units over
// the other K-1 components.
//   train <K> <M> <epochs> <lr> <out.pol> <humanRep> <selfplay.bin>...   (HUMAN=pos.bin)
#include "nn-common.hpp"
struct Q { u64 P, O; int8_t mv; bool va; };
static const int PST = 3; static inline int pst(int discs) { return discs < 24 ? 0 : discs < 42 ? 1 : 2; }
static std::vector<int> pmap; static std::vector<std::vector<int>> pbase; static int NPS; // (class,pos,idx) -> slot
struct Th { int inst, base; }; static std::vector<Th> thr[64];
static int TYPE[64];
static u64 flipv(u64 P, u64 O, int s) { static const int dx[8] = {1,1,0,-1,-1,-1,0,1}, dy[8] = {0,1,1,1,0,-1,-1,-1}; u64 r = 0; int x = s & 7, y = s >> 3;
    for (int d = 0; d < 8; ++d) { u64 f = 0; int a = x + dx[d], b = y + dy[d]; while (a >= 0 && a < 8 && b >= 0 && b < 8 && (O >> (b * 8 + a) & 1)) { f |= 1ULL << (b * 8 + a); a += dx[d]; b += dy[d]; } if (f && a >= 0 && a < 8 && b >= 0 && b < 8 && (P >> (b * 8 + a) & 1)) r |= f; } return r; }
static void buildP() {
    std::vector<int> can; int off = 0;
    for (size_t c = 0; c < C.size(); ++c) { pbase.push_back({}); for (int p = 0; p < C[c].n; ++p) { pbase[c].push_back(off); off += C[c].size; } }
    pmap.assign(off, -1); NPS = 0; int cls = 0;
    for (size_t c = 0; c < C.size(); ++c, ++cls) { std::vector<int> pw(1, 1); for (int i = 1; i < C[c].n; ++i) pw.push_back(pw.back() * 3);
        for (int p = 0; p < C[c].n; ++p) for (int i = 0; i < C[c].size; ++i) { if (i / pw[p] % 3) continue; int& a = pmap[pbase[c][p] + i]; if (a >= 0) continue; int j = remap(i, C[c].n, C[c].sym.data(), false), p2 = C[c].sym[p]; int& b = pmap[pbase[c][p2] + j]; if (b >= 0) a = b; else a = NPS++; b = a; } }
}
struct M_ { int K, M; std::vector<float> E, X, D; }; // X: [PST][type 10 + mob 32][K]; D: [PST][M*(K-1) + M + M]
int main(int argc, char** a) {
    int NT = getenv("THREADS") ? atoi(getenv("THREADS")) : 6; omp_set_num_threads(NT); build();
    // squares through instances: need the cell order, recovered from x.t of single bits
    buildP();
    for (int ii = 0; ii < NI; ++ii) { std::vector<int> pw(12, 1); for (int i = 1; i < 12; ++i) pw[i] = pw[i - 1] * 3;
        for (int s = 0; s < 64; ++s) if (I[ii].mask >> s & 1) { int v = I[ii].t[_pext_u64(1ULL << s, I[ii].mask)]; int p = std::find(pw.begin(), pw.end(), v) - pw.begin(); thr[s].push_back({ii, pbase[I[ii].cls][p]}); } }
    { int id = 0; std::fill(TYPE, TYPE + 64, -1); for (int s = 0; s < 64; ++s) { int x = std::min(s & 7, 7 - (s & 7)), y = std::min(s >> 3, 7 - (s >> 3)); if (x > y) std::swap(x, y); int k = y * (y + 1) / 2 + x; TYPE[s] = k; (void)id; } }
    int K = atoi(a[2]), M = atoi(a[3]), ep = atoi(a[4]); float lr0 = atof(a[5]); int hr = atoi(a[7]);
    std::vector<Q> d; size_t nself = 0;
    for (int i = 8; i < argc; ++i) for (auto& r : load(a[i])) d.push_back({r.P, r.O, (int8_t)r.target, bool(r.meta >> 31)}); nself = d.size();
    if (hr) { auto r = load(getenv("HUMAN")); size_t bad = 0; for (size_t i = 0; i + 1 < r.size(); ++i) { u64 all = r[i].P | r[i].O, n = (r[i + 1].P | r[i + 1].O); if ((r[i].meta ^ r[i + 1].meta) || (all & ~n) || pc(n ^ all) != 1) { bad++; continue; } int s = __builtin_ctzll(n ^ all); u64 f = flipv(r[i].P, r[i].O, s); u64 o = r[i].O ^ f, p = r[i].P | f | (1ULL << s); if (!f || !((r[i + 1].P == o && r[i + 1].O == p) || (r[i + 1].P == p && r[i + 1].O == o))) { bad++; continue; } d.push_back({r[i].P, r[i].O, (int8_t)s, bool(r[i].meta >> 31)}); } printf("human %zu skipped %zu\n", d.size() - nself, bad); }
    std::vector<uint32_t> tr, va[2]; for (size_t i = 0; i < d.size(); ++i) { if (pc(get_moves(d[i].P, d[i].O)) < 2) continue; if (d[i].va) va[i >= nself].push_back(i); else tr.push_back(i); }
    printf("slots %d self %zu train %zu val %zu %zu\n", NPS, nself, tr.size(), va[0].size(), va[1].size());
    const int XR = 42; const int J = K - 1; const size_t DS = M * (J + 2);
    std::vector<float> E(size_t(NPS) * K), GE(E.size(), 1e-2f), X(PST * XR * K), GX(X.size(), 1e-2f), D(PST * DS + 1), GD(D.size(), 1e-2f); std::mt19937 rng(7); std::normal_distribution<float> N(0, 1);
    for (int s = 0; s < PST; ++s) for (int m = 0; m < M; ++m) { for (int j = 0; j < J; ++j) D[s * DS + m * (J + 2) + j] = N(rng); D[s * DS + m * (J + 2) + J] = 0.3f; D[s * DS + m * (J + 2) + J + 1] = 0.3f * N(rng); }
    struct Mv { int sq, n, sl[12]; int x1, x2; float acc[24], z[32], s; };
    auto fwd = [&](const Q& q, Mv* mv, int& st) { int ix[64]; for (int i = 0; i < NI; ++i) ix[i] = I[i].t[_pext_u64(q.P, I[i].mask)] + 2 * I[i].t[_pext_u64(q.O, I[i].mask)];
        st = pst(pc(q.P | q.O)); int n = 0; for (u64 m = get_moves(q.P, q.O); m; m &= m - 1) { Mv& v = mv[n++]; v.sq = __builtin_ctzll(m); u64 f = flipv(q.P, q.O, v.sq); int om = std::min(31, pc(get_moves(q.O ^ f, q.P | f | (1ULL << v.sq))));
            v.n = 0; for (auto& t : thr[v.sq]) v.sl[v.n++] = pmap[t.base + ix[t.inst]]; v.x1 = (st * XR + TYPE[v.sq]) * K; v.x2 = (st * XR + 10 + om) * K;
            for (int k = 0; k < K; ++k) v.acc[k] = X[v.x1 + k] + X[v.x2 + k]; for (int i = 0; i < v.n; ++i) { const float* e = &E[size_t(v.sl[i]) * K]; for (int k = 0; k < K; ++k) v.acc[k] += e[k]; }
            v.s = v.acc[0]; for (int m2 = 0; m2 < M; ++m2) { const float* w = &D[st * DS + m2 * (J + 2)]; float o = w[J]; for (int j = 0; j < J; ++j) o += w[j] * v.acc[1 + j]; v.z[m2] = o; if (o > 0) v.s += w[J + 1] * o; } } return n; };
    static const int POS[64] = {1,0}; (void)POS;
    auto rep = [&](const char* tag) { for (int w = 0; w < 2; ++w) if (va[w].size()) { double ce = 0; long t1 = 0, t2 = 0, t3 = 0, b1 = 0, b3 = 0, n = 0; double rk = 0, brk = 0;
        #pragma omp parallel for reduction(+ : ce, t1, t2, t3, b1, b3, n, rk, brk) schedule(dynamic, 1024)
        for (size_t i = 0; i < std::min<size_t>(va[w].size(), 150000); ++i) { const Q& q = d[va[w][i]]; Mv mv[40]; int st, c = fwd(q, mv, st), t = -1; for (int j = 0; j < c; ++j) if (mv[j].sq == q.mv) t = j; if (t < 0) continue; double z = 0; int r = 0, br = 0;
            static const int H[10] = {500,-150,-250,30,1,0,10,2,1,0}; // tri index (y,x): corner, C, X, A, ...
            auto bo = [&](int j) { return 20.f * H[TYPE[mv[j].sq]] - 60.f * ((mv[j].x2 / K) % XR - 10); };
            for (int j = 0; j < c; ++j) { z += std::exp(mv[j].s - mv[t].s); r += mv[j].s > mv[t].s; br += bo(j) > bo(t); } ce += std::log(z); t1 += r < 1; t2 += r < 2; t3 += r < 3; b1 += br < 1; b3 += br < 3; rk += r; brk += br; n++; }
        printf("%s %s ce %.4f top1 %.1f top2 %.1f top3 %.1f rank %.2f | mobility order top1 %.1f top3 %.1f rank %.2f\n", tag, w ? "human" : "self", ce / n, 100. * t1 / n, 100. * t2 / n, 100. * t3 / n, rk / n, 100. * b1 / n, 100. * b3 / n, brk / n); } fflush(stdout); };
    double t0 = now(); size_t tot = tr.size() * ep, don = 0;
    for (int e = 0; e < ep; ++e) { std::shuffle(tr.begin(), tr.end(), rng);
        #pragma omp parallel
        { float lr = lr0; size_t loc = 0;
        #pragma omp for schedule(static)
        for (size_t i = 0; i < tr.size(); ++i) { if (loc++ % 1024 == 0) { size_t x;
                #pragma omp atomic capture
                { x = don; don += 1024; }
                lr = lr0 * std::max(0.03f, 1.f - float(x) / tot); }
            const Q& q = d[tr[i]]; Mv mv[40]; int st, c = fwd(q, mv, st), t = -1; float mx = -1e9; for (int j = 0; j < c; ++j) { if (mv[j].sq == q.mv) t = j; mx = std::max(mx, mv[j].s); } if (t < 0) continue; float z = 0; for (int j = 0; j < c; ++j) z += std::exp(mv[j].s - mx);
            float w8 = tr[i] < nself ? 1.f : 1.f / hr;
            float gd[1024] = {}; float* W = &D[st * DS];
            for (int j = 0; j < c; ++j) { Mv& v = mv[j]; float g = w8 * (std::exp(v.s - mx) / z - (j == t)); float da[24] = {g}; for (int m = 0; m < M; ++m) if (v.z[m] > 0) { float* w = W + m * (J + 2); float dz = g * w[J + 1]; float* gg = gd + m * (J + 2); gg[J + 1] += g * v.z[m]; gg[J] += dz; for (int k = 0; k < J; ++k) { da[1 + k] += dz * w[k]; gg[k] += dz * v.acc[1 + k]; } }
                auto up = [&](float* p, float* G) { for (int k = 0; k < K; ++k) { G[k] += da[k] * da[k]; p[k] -= lr * da[k] / std::sqrt(G[k]); } };
                for (int s = 0; s < v.n; ++s) up(&E[size_t(v.sl[s]) * K], &GE[size_t(v.sl[s]) * K]); up(&X[v.x1], &GX[v.x1]); up(&X[v.x2], &GX[v.x2]); }
            for (size_t k = 0; k < DS; ++k) { float& G = GD[st * DS + k]; G += gd[k] * gd[k]; W[k] -= 0.3f * lr * gd[k] / std::sqrt(G); } } }
        char tg[64]; snprintf(tg, 64, "K%d M%d ep%d %.0fs", K, M, e, now() - t0); rep(tg); }
    // slot counts for pruning
    std::vector<uint32_t> cnt(NPS); for (auto i : tr) { Mv mv[40]; int st, c = fwd(d[i], mv, st); for (int j = 0; j < c; ++j) for (int s = 0; s < mv[j].n; ++s) cnt[mv[j].sl[s]]++; }
    for (uint32_t t : {1, 10, 30, 100, 300, 1000}) { int n = 0; for (auto c : cnt) n += c >= t; printf("seen>=%u: %d\n", t, n); }
    uint32_t pr = getenv("PRUNE") ? atoi(getenv("PRUNE")) : 30; for (int i = 0; i < NPS; ++i) if (cnt[i] < pr) for (int k = 0; k < K; ++k) E[size_t(i) * K + k] = 0; rep("pruned");
    FILE* f = fopen(a[6], "wb"); int hd[4] = {K, M, NPS, PST}; fwrite(hd, 4, 4, f); fwrite(E.data(), 4, E.size(), f); fwrite(X.data(), 4, X.size(), f); fwrite(D.data(), 4, PST * DS, f); fclose(f);
}
