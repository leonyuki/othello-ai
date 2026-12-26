// Shared by train-nn.cpp: records, pattern classes (identical slot and stored-
// weight numbering to client/src/patterns.ts) and fast PEXT feature indices.
#pragma once
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
typedef uint64_t u64;
struct Rec { u64 P, O; float target; uint32_t meta; };
static inline int pc(u64 x) { return __builtin_popcountll(x); }
static std::vector<Rec> load(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb"); if (!f) { perror(p.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); std::vector<Rec> r(ftell(f) / sizeof(Rec)); rewind(f);
    if (fread(r.data(), sizeof(Rec), r.size(), f) != r.size()) exit(1);
    fclose(f); return r;
}
static u64 get_moves(u64 P, u64 O) {
    const u64 iO = O & 0x7e7e7e7e7e7e7e7eULL; u64 r = 0;
    auto dir = [&](int s, u64 o) {
        u64 a = o & (P << s), b = o & (P >> s);
        for (int i = 0; i < 5; ++i) a |= o & (a << s), b |= o & (b >> s);
        r |= (a << s) | (b >> s);
    };
    dir(1, iO); dir(8, O); dir(7, iO); dir(9, iO);
    return r & ~(P | O);
}
static u64 dil(u64 b) {
    const u64 L = 0xfefefefefefefefeULL, R = 0x7f7f7f7f7f7f7f7fULL;
    u64 h = b | ((b << 1) & L) | ((b >> 1) & R); return h | (h << 8) | (h >> 8);
}
struct Cls { std::string name; int n, size, slots, store; std::vector<std::vector<int>> inst; std::vector<int> sym, canon, rep; };
static std::vector<Cls> C;
static std::vector<int> clsSlot, clsStore, clsRaw;   // offsets per class
static std::vector<int> slotParam; static std::vector<int8_t> slotSign;
static int NSLOT, NSTORE, NRAW, NI;
static const int MOBN = 32, POTN = 48, DISCN = 65;
// Slot layout: pattern slots, then my mob, opp mob, my pot, opp pot, disc count.
static int O_MM, O_OM, O_MP, O_OP, O_D, NFEAT_SLOTS;
static const int NX = 5;
struct Inst { u64 mask; int cls; std::vector<int> t; };
static std::vector<Inst> I;
static const std::vector<int> STARTS = {4, 16, 22, 28, 34, 40, 46, 52};
static const int NS = 8;
static int stageOf(int d) { int s = 0; while (s + 1 < NS && d >= STARTS[s + 1]) s++; return s; }

static int remap(int idx, int n, const int* sym, bool comp) {
    int d[10], v = 0, p = 1, r = idx;
    for (int i = 0; i < n; ++i) { d[i] = r % 3; r /= 3; }
    for (int i = 0; i < n; ++i) { int x = sym ? d[sym[i]] : d[i]; v += (comp && x ? 3 - x : x) * p; p *= 3; }
    return v;
}
static void add(const char* name, std::vector<std::vector<int>> inst, std::vector<int> sym) {
    Cls c; c.name = name; c.inst = inst; c.sym = sym; c.n = sym.size(); c.size = 1; c.slots = c.store = 0;
    for (int i = 0; i < c.n; ++i) c.size *= 3;
    std::vector<int> slotOf(c.size, -1); c.canon.resize(c.size);
    for (int i = 0; i < c.size; ++i) {
        int k = std::min(i, remap(i, c.n, sym.data(), false));
        if (slotOf[k] < 0) { slotOf[k] = c.slots++; c.rep.push_back(i); }
        c.canon[i] = slotOf[k];
    }
    clsSlot.push_back(slotParam.size()); clsStore.push_back(NSTORE); clsRaw.push_back(NRAW);
    std::vector<int> po(c.slots, -1); std::vector<int8_t> so(c.slots, 0);
    for (int s = 0; s < c.slots; ++s) {
        int o = c.canon[remap(c.rep[s], c.n, nullptr, true)];
        if (s < o) { po[s] = po[o] = NSTORE + c.store++; so[s] = 1; so[o] = -1; }
    }
    for (int s = 0; s < c.slots; ++s) { slotParam.push_back(std::max(0, po[s])); slotSign.push_back(so[s]); }
    NSTORE += c.store; NRAW += c.size; C.push_back(c);
}
static std::vector<int> ln(int s, int d, int n) { std::vector<int> v; for (int i = 0; i < n; ++i) v.push_back(s + d * i); return v; }
static std::vector<int> rv(int n) { std::vector<int> v; for (int i = 0; i < n; ++i) v.push_back(n - 1 - i); return v; }
static void build() {
    add("edge10", {{0,1,2,3,4,5,6,7,9,14},{56,57,58,59,60,61,62,63,49,54},{0,8,16,24,32,40,48,56,9,49},{7,15,23,31,39,47,55,63,14,54}}, {7,6,5,4,3,2,1,0,9,8});
    add("row2", {ln(8,1,8), ln(48,1,8), ln(1,8,8), ln(6,8,8)}, rv(8));
    add("row3", {ln(16,1,8), ln(40,1,8), ln(2,8,8), ln(5,8,8)}, rv(8));
    add("row4", {ln(24,1,8), ln(32,1,8), ln(3,8,8), ln(4,8,8)}, rv(8));
    add("diag8", {ln(0,9,8), ln(7,7,8)}, rv(8));
    add("diag7", {ln(1,9,7), ln(8,9,7), ln(6,7,7), ln(15,7,7)}, rv(7));
    add("diag6", {ln(2,9,6), ln(16,9,6), ln(5,7,6), ln(23,7,6)}, rv(6));
    add("diag5", {ln(3,9,5), ln(24,9,5), ln(4,7,5), ln(31,7,5)}, rv(5));
    add("corner9", {{0,1,2,8,9,10,16,17,18},{7,6,5,15,14,13,23,22,21},{56,57,58,48,49,50,40,41,42},{63,62,61,55,54,53,47,46,45}}, {0,3,6,1,4,7,2,5,8});
    std::vector<std::vector<int>> v;
    int q[8][3] = {{0,1,8},{0,8,1},{7,-1,8},{7,8,-1},{56,1,-8},{56,-8,1},{63,-1,-8},{63,-8,-1}};
    for (auto& x : q) { std::vector<int> s; for (int r = 0; r < 2; ++r) for (int i = 0; i < 5; ++i) s.push_back(x[0] + x[1] * i + x[2] * r); v.push_back(s); }
    add("corner10", v, {0,1,2,3,4,5,6,7,8,9});
    NSLOT = slotParam.size();
    for (size_t c = 0; c < C.size(); ++c) for (auto& in : C[c].inst) {
        Inst x; x.cls = c; x.mask = 0; for (int s : in) x.mask |= 1ULL << s;
        std::vector<int> sorted = in; std::sort(sorted.begin(), sorted.end());
        x.t.resize(1 << in.size());
        for (int b = 0; b < (1 << in.size()); ++b) { int val = 0, p = 1; for (int s : in) { int k = std::lower_bound(sorted.begin(), sorted.end(), s) - sorted.begin(); if (b >> k & 1) val += p; p *= 3; } x.t[b] = val; }
        I.push_back(x);
    }
    NI = I.size();
    O_MM = NSLOT; O_OM = O_MM + MOBN; O_MP = O_OM + MOBN; O_OP = O_MP + POTN; O_D = O_OP + POTN; NFEAT_SLOTS = O_D + DISCN;
}
// f[0..NI) pattern slots (mover = digit 1), f[NI..NI+5) my mob, opp mob, my pot, opp pot, discs.
static inline void feats(u64 P, u64 O, int* f) {
    for (int i = 0; i < NI; ++i) {
        const Inst& x = I[i];
        f[i] = clsSlot[x.cls] + C[x.cls].canon[x.t[_pext_u64(P, x.mask)] + 2 * x.t[_pext_u64(O, x.mask)]];
    }
    u64 E = ~(P | O);
    f[NI] = O_MM + std::min(MOBN - 1, pc(get_moves(P, O)));
    f[NI + 1] = O_OM + std::min(MOBN - 1, pc(get_moves(O, P)));
    f[NI + 2] = O_MP + std::min(POTN - 1, pc(dil(O) & E));
    f[NI + 3] = O_OP + std::min(POTN - 1, pc(dil(P) & E));
    f[NI + 4] = O_D + 64 - pc(E);
}
// Linear model: [stage][stored param], mob, pot, tempo; from dump-linear.ts (discs).
struct Lin {
    std::vector<float> w[NS]; float mob[NS][MOBN], pot[NS][POTN], bias[NS][2];
    void init() { for (auto& x : w) x.assign(NSTORE, 0.f); memset(mob, 0, sizeof mob); memset(pot, 0, sizeof pot); memset(bias, 0, sizeof bias); }
    void read(const char* p) {
        init(); FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(1); } size_t k = 0;
        for (int s = 0; s < NS; ++s) { k += fread(w[s].data(), 4, NSTORE, f); k += fread(mob[s], 4, MOBN, f); k += fread(pot[s], 4, POTN, f); k += fread(bias[s], 4, 2, f); }
        if (k != size_t(NS) * (NSTORE + MOBN + POTN + 2)) { puts("bad linear dump"); exit(1); } fclose(f);
    }
    inline float eval(int s, const int* f) const {
        const float* W = w[s].data(); float v = 0;
        for (int i = 0; i < NI; ++i) v += slotSign[f[i]] * W[slotParam[f[i]]];
        return v + mob[s][f[NI] - O_MM] - mob[s][f[NI + 1] - O_OM] + pot[s][f[NI + 2] - O_MP] - pot[s][f[NI + 3] - O_OP] + bias[s][(f[NI + 4] - O_D) & 1];
    }
    inline void sgd(int s, const int* f, float st) {
        float* W = w[s].data();
        for (int i = 0; i < NI; ++i) W[slotParam[f[i]]] += slotSign[f[i]] * st;
        mob[s][f[NI] - O_MM] += st; mob[s][f[NI + 1] - O_OM] -= st; pot[s][f[NI + 2] - O_MP] += st; pot[s][f[NI + 3] - O_OP] -= st; bias[s][(f[NI + 4] - O_D) & 1] += st;
    }
};
struct Data { std::vector<Rec> r; std::vector<uint32_t> tr; std::vector<uint32_t> va[2]; };
static Data loadData(const char* dir, int rndRep, double frac = 1) {
    Data d; d.r = load(std::string(dir) + "/pos.bin"); size_t n0 = d.r.size();
    auto x = load(std::string(dir) + "/rnd.bin"); d.r.insert(d.r.end(), x.begin(), x.end());
    for (size_t i = 0; i < d.r.size(); ++i) {
        if (d.r[i].meta >> 31) d.va[i >= n0].push_back(i);
        else if (i >= n0) for (int k = 0; k < rndRep; ++k) d.tr.push_back(i);
        else if (frac >= 1 || (d.r[i].meta % 1000) < frac * 1000) d.tr.push_back(i);
    }
    return d;
}
template <class F> static double report(const Data& d, const char* tag, F eval) {
    double all = 0;
    for (int q = 0; q < 2; ++q) {
        double sq[NS] = {}; long n[NS] = {};
        #pragma omp parallel for schedule(static, 4096) reduction(+ : sq[:NS], n[:NS])
        for (size_t i = 0; i < d.va[q].size(); ++i) {
            const Rec& r = d.r[d.va[q][i]]; int f[64]; feats(r.P, r.O, f); int s = stageOf(f[NI + 4] - O_D);
            float e = r.target - eval(s, f); sq[s] += e * e; n[s]++;
        }
        double a = 0; long m = 0; for (int s = 0; s < NS; ++s) a += sq[s], m += n[s];
        printf("%s %s ALL %.3f |", tag, q ? "rnd" : "pos", std::sqrt(a / m)); for (int s = 0; s < NS; ++s) printf(" %.3f", std::sqrt(sq[s] / n[s]));
        puts(""); if (!q) all = std::sqrt(a / m);
    }
    fflush(stdout); return all;
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
