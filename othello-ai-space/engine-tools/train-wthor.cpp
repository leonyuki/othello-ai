// Pattern-weight trainer for client/src/patterns.ts on WTHOR tournament games.
//
// Board / solver / WTHOR reader are reused from the C++ analyser in
// /usr/othello (src/engine.*, tools/learn.cpp). Build and run: see README.md.
//
//   label  <wthorDir> <out.bin>                 replay games, label positions
//   random <eval.bin> <in.bin> <out.bin> <n> <depth>   off-book positions
//   train  <outPrefix> <stageStarts,comma> <epochs> <lr> <l2> <file.bin...>
//          (repeating a file weights it; CORNER10=1 adds the 2x5 corner class)
//
// Model (discs, side to move): sum over pattern instances of W[stage][slot]
// (indices taken with side-to-move = digit 1, opponent = digit 2), plus
// Mob[my]-Mob[opp], Pot[my]-Pot[opp] and a tempo constant per empties parity.
// Colour antisymmetry W[complement(i)] = -W[i] is built in by parameter tying.
#include <dirent.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include "engine.hpp"

static int THREADS = 3;

struct Rec {           // 24 bytes on disk
    u64 P, O;          // side to move, opponent
    float target;      // final disc difference, side to move
    uint32_t meta;     // bit31 = holdout game, bits 0..23 = game id
};

// ---- labelling ------------------------------------------------------------
struct Game { uint8_t moves[60]; int theo, depth; };

static std::vector<Game> read_wthor(const std::string& dir) {
    std::vector<std::string> files;
    if (DIR* d = opendir(dir.c_str())) {
        while (dirent* e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 4 && n.substr(n.size() - 4) == ".wtb") files.push_back(dir + "/" + n);
        }
        closedir(d);
    }
    std::sort(files.begin(), files.end());
    std::vector<Game> games;
    for (auto& path : files) {
        std::ifstream f(path, std::ios::binary);
        std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), {});
        if (b.size() < 16 || (b[12] != 0 && b[12] != 8)) continue;
        for (size_t o = 16; o + 68 <= b.size(); o += 68) {
            Game g; g.theo = b[o + 7]; g.depth = b[14];
            std::memcpy(g.moves, &b[o + 8], 60);
            games.push_back(g);
        }
    }
    printf("%zu files, %zu games\n", files.size(), games.size());
    return games;
}

struct Pos { u64 P, O; bool black; int e; float val; bool known; };

static bool replay(const Game& g, std::vector<Pos>& out) {
    u64 P = bit(parse_sq("d5")) | bit(parse_sq("e4")), O = bit(parse_sq("d4")) | bit(parse_sq("e5"));
    bool black = true;
    for (int i = 0; i < 60 && g.moves[i]; ++i) {
        int r = g.moves[i] / 10, c = g.moves[i] % 10;
        if (r < 1 || r > 8 || c < 1 || c > 8) return false;
        int sq = (r - 1) * 8 + c - 1;
        if (!get_moves(P, O)) { std::swap(P, O); black = !black; }
        if (!(get_moves(P, O) & bit(sq))) return false;
        out.push_back({P, O, black, 64 - int(popcnt(P | O)), 0, false});
        u64 f = get_flips(P, O, sq), nP = O & ~f;
        O = P | f | bit(sq); P = nP; black = !black;
    }
    return !out.empty();
}

static int cmd_label(int, char** a) {
    const int EXACT = 14;
    auto games = read_wthor(a[2]);
    if (getenv("MAXG")) { std::shuffle(games.begin(), games.end(), std::mt19937(1)); games.resize(atoi(getenv("MAXG"))); }
    FILE* fo = fopen(a[3], "wb");
    std::mutex mu; std::atomic<size_t> next{0}; std::atomic<long> bad{0}, solves{0}, npos{0}, theoDiff{0};
    std::vector<std::thread> th;
    for (int t = 0; t < THREADS; ++t) th.emplace_back([&] {
        Engine eng; eng.set_pattern_eval(nullptr);
        std::vector<Rec> buf; std::vector<Pos> ps;
        for (;;) {
            size_t gi = next.fetch_add(1);
            if (gi >= games.size()) break;
            ps.clear();
            if (!replay(games[gi], ps)) { bad++; continue; }
            const int theo = 2 * games[gi].theo - 64;  // black view
            // exact black-view value, memoised
            auto solve = [&](int i) {
                Pos& p = ps[i];
                if (!p.known) { int v = eng.solve_exact(p.P, p.O); p.val = p.black ? v : -v; p.known = true; solves++; }
                return p.val;
            };
            // Equal values at both ends => constant in between; else bisect.
            auto fill = [&](auto&& self, int lo, int hi) -> void {
                if (hi - lo < 2) return;
                if (ps[lo].val == ps[hi].val) { for (int i = lo + 1; i < hi; ++i) ps[i].val = ps[lo].val, ps[i].known = true; return; }
                int m = (lo + hi) / 2; solve(m); self(self, lo, m); self(self, m, hi);
            };
            int n = ps.size(), first = n;
            for (int i = n - 1; i >= 0 && ps[i].e <= EXACT; --i) first = i;
            if (first < n) { solve(first); solve(n - 1); fill(fill, first, n - 1); }
            // Theoretical score: exact when WTHOR solved it (22-24 empties),
            // drifting to the exact value at EXACT as errors are made. The
            // expected value in between is the linear interpolation.
            const int thDepth = games[gi].depth ? games[gi].depth : 22;
            int ti = 0; while (ti < n && ps[ti].e > thDepth) ti++;
            for (int i = 0; i < n; ++i) if (!ps[i].known)
                ps[i].val = i <= ti || first >= n ? theo : theo + (ps[first].val - theo) * float(i - ti) / (first - ti);
            if (first < n && ps[first].val != theo) theoDiff++;
            const uint32_t meta = uint32_t(gi) | (gi % 20 == 0 ? 0x80000000u : 0);
            for (auto& p : ps) if (p.e > 0) buf.push_back({p.P, p.O, float(p.black ? p.val : -p.val), meta});
            if (gi % 10000 == 0) { printf("game %zu solves %ld\n", gi, solves.load()); fflush(stdout); }
            if (buf.size() > 100000) { std::lock_guard<std::mutex> l(mu); npos += buf.size(); fwrite(buf.data(), sizeof(Rec), buf.size(), fo); buf.clear(); }
        }
        std::lock_guard<std::mutex> l(mu); npos += buf.size(); fwrite(buf.data(), sizeof(Rec), buf.size(), fo);
    });
    for (auto& x : th) x.join();
    fclose(fo);
    printf("positions %ld, bad games %ld, solves %ld, games where theory != exact@14: %ld\n", npos.load(), bad.load(), solves.load(), theoDiff.load());
    return 0;
}

static std::vector<Rec> load(const char* p) {
    FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); std::vector<Rec> r(ftell(f) / sizeof(Rec)); rewind(f);
    if (fread(r.data(), sizeof(Rec), r.size(), f) != r.size()) exit(1);
    fclose(f); return r;
}

// Off-book positions: from a tournament position play 1..5 random moves, then
// label with a fixed-depth search of the C++ engine (exact at <= 14 empties).
static int cmd_random(int, char** a) {
    pattern::PatternEval pe; if (!pe.load(a[2])) return 1;
    auto src = load(a[3]); FILE* fo = fopen(a[4], "wb");
    const size_t N = atol(a[5]); const int depth = atoi(a[6]);
    std::mutex mu; std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (int t = 0; t < THREADS; ++t) th.emplace_back([&, t] {
        Engine eng; eng.set_pattern_eval(&pe);
        std::mt19937_64 rng(1234 + t); std::vector<Rec> buf;
        for (;;) {
            size_t k = next.fetch_add(1); if (k >= N) break;
            const Rec& s = src[rng() % src.size()];
            u64 P = s.P, O = s.O; int plies = 1 + rng() % 5; bool ok = true;
            for (int i = 0; i < plies && ok; ++i) {
                u64 m = get_moves(P, O);
                if (!m) { std::swap(P, O); m = get_moves(P, O); if (!m) { ok = false; break; } }
                int c = rng() % popcnt(m); while (c--) m &= m - 1;
                int sq = __builtin_ctzll(m); u64 f = get_flips(P, O, sq), nP = O & ~f; O = P | f | bit(sq); P = nP;
            }
            if (ok && !get_moves(P, O)) { std::swap(P, O); ok = get_moves(P, O) != 0; }
            int e = 64 - popcnt(P | O);
            if (!ok || e < 4) continue;
            float v = e <= 14 ? float(eng.solve_exact(P, O)) : eng.best_move(P, O, depth, 14).score / 100.0f;
            buf.push_back({P, O, std::max(-64.f, std::min(64.f, v)), s.meta});  // inherits its game's holdout flag
            if (k % 100000 == 0) { printf("%zu\n", k); fflush(stdout); }
            if (buf.size() >= 10000) { std::lock_guard<std::mutex> l(mu); fwrite(buf.data(), sizeof(Rec), buf.size(), fo); fflush(fo); buf.clear(); }
        }
        std::lock_guard<std::mutex> l(mu); fwrite(buf.data(), sizeof(Rec), buf.size(), fo);
    });
    for (auto& x : th) x.join();
    fclose(fo); return 0;
}

// ---- model (must match client/src/patterns.ts) -----------------------------
struct Cls { const char* name; std::vector<std::vector<int>> inst; std::vector<int> sym; int canonSize, store; std::vector<int> param; std::vector<int8_t> sign; };
static std::vector<Cls> C;
static std::vector<int> clsOff;
static int OFF_MOB, OFF_POT, OFF_BIAS, NPARAM, NF;
static const int MOBN = 32, POTN = 48;

static void add(const char* name, std::vector<std::vector<int>> inst, std::vector<int> sym) {
    Cls c{name, inst, sym, 0, 0, {}, {}};
    int n = sym.size(), size = 1; for (int i = 0; i < n; ++i) size *= 3;
    std::vector<int> slotOf(size, -1), canon(size), rep, comp;
    auto map = [&](int idx, bool complement) {
        int d[10], r = idx, s = 0, p = 1;
        for (int i = 0; i < n; ++i) { d[i] = r % 3; r /= 3; }
        if (complement) { int v = 0, q = 1; for (int i = 0; i < n; ++i) { v += (d[i] ? 3 - d[i] : 0) * q; q *= 3; } return v; }
        for (int i = 0; i < n; ++i) { s += d[sym[i]] * p; p *= 3; }
        return s;
    };
    for (int i = 0; i < size; ++i) {
        int key = std::min(i, map(i, false));
        if (slotOf[key] < 0) { slotOf[key] = c.canonSize++; rep.push_back(i); }
        canon[i] = slotOf[key];
    }
    std::vector<int> pOf(c.canonSize, 0); std::vector<int8_t> sOf(c.canonSize, 0);
    for (int s = 0; s < c.canonSize; ++s) {
        int cs = canon[map(rep[s], true)];
        if (s < cs) { pOf[s] = c.store; sOf[s] = 1; pOf[cs] = c.store++; sOf[cs] = -1; }
    }
    c.param.resize(size); c.sign.resize(size);
    for (int i = 0; i < size; ++i) c.param[i] = pOf[canon[i]], c.sign[i] = sOf[canon[i]];
    C.push_back(c);
}
static std::vector<int> ln(int s, int d, int n) { std::vector<int> v; for (int i = 0; i < n; ++i) v.push_back(s + d * i); return v; }
static std::vector<int> rv(int n) { std::vector<int> v; for (int i = 0; i < n; ++i) v.push_back(n - 1 - i); return v; }
static void build(bool corner10) {
    add("edge10", {{0,1,2,3,4,5,6,7,9,14},{56,57,58,59,60,61,62,63,49,54},{0,8,16,24,32,40,48,56,9,49},{7,15,23,31,39,47,55,63,14,54}}, {7,6,5,4,3,2,1,0,9,8});
    add("row2", {ln(8,1,8), ln(48,1,8), ln(1,8,8), ln(6,8,8)}, rv(8));
    add("row3", {ln(16,1,8), ln(40,1,8), ln(2,8,8), ln(5,8,8)}, rv(8));
    add("row4", {ln(24,1,8), ln(32,1,8), ln(3,8,8), ln(4,8,8)}, rv(8));
    add("diag8", {ln(0,9,8), ln(7,7,8)}, rv(8));
    add("diag7", {ln(1,9,7), ln(8,9,7), ln(6,7,7), ln(15,7,7)}, rv(7));
    add("diag6", {ln(2,9,6), ln(16,9,6), ln(5,7,6), ln(23,7,6)}, rv(6));
    add("diag5", {ln(3,9,5), ln(24,9,5), ln(4,7,5), ln(31,7,5)}, rv(5));
    add("corner9", {{0,1,2,8,9,10,16,17,18},{7,6,5,15,14,13,23,22,21},{56,57,58,48,49,50,40,41,42},{63,62,61,55,54,53,47,46,45}}, {0,3,6,1,4,7,2,5,8});
    if (corner10) {
        std::vector<std::vector<int>> v;
        // corner, step along the edge, step inward
        int q[8][3] = {{0,1,8},{0,8,1},{7,-1,8},{7,8,-1},{56,1,-8},{56,-8,1},{63,-1,-8},{63,-8,-1}};
        for (auto& x : q) { std::vector<int> s; for (int r = 0; r < 2; ++r) for (int i = 0; i < 5; ++i) s.push_back(x[0] + x[1] * i + x[2] * r); v.push_back(s); }
        add("corner10", v, {0,1,2,3,4,5,6,7,8,9});
    }
    int o = 0; NF = 0;
    for (auto& c : C) { clsOff.push_back(o); o += c.store; NF += c.inst.size(); }
    OFF_MOB = o; OFF_POT = o + MOBN; OFF_BIAS = OFF_POT + POTN; NPARAM = OFF_BIAS + 2; NF += 5;
}
static u64 dil(u64 b) {
    const u64 L = 0xfefefefefefefefeULL, R = 0x7f7f7f7f7f7f7f7fULL;
    u64 h = b | ((b << 1) & L) | ((b >> 1) & R); return h | (h << 8) | (h >> 8);
}
// Feature = param*2 + (sign<0); zero-weight (self-complementary) slots -> dummy NPARAM.
static void feats(u64 P, u64 O, int* f) {
    static const int W3[10] = {1,3,9,27,81,243,729,2187,6561,19683};
    int k = 0;
    int dg[64]; for (int s = 0; s < 64; ++s) dg[s] = int((P >> s) & 1) + 2 * int((O >> s) & 1);
    for (size_t ci = 0; ci < C.size(); ++ci) for (auto& in : C[ci].inst) {
        int x = 0; for (size_t i = 0; i < in.size(); ++i) x += dg[in[i]] * W3[i];
        int sg = C[ci].sign[x];
        f[k++] = sg == 0 ? NPARAM * 2 : (clsOff[ci] + C[ci].param[x]) * 2 + (sg < 0);
    }
    u64 E = ~(P | O);
    int m = std::min<int>(MOBN - 1, popcnt(get_moves(P, O))), om = std::min<int>(MOBN - 1, popcnt(get_moves(O, P)));
    int p = std::min<int>(POTN - 1, popcnt(dil(O) & E)), op = std::min<int>(POTN - 1, popcnt(dil(P) & E));
    f[k++] = (OFF_MOB + m) * 2; f[k++] = (OFF_MOB + om) * 2 + 1;
    f[k++] = (OFF_POT + p) * 2; f[k++] = (OFF_POT + op) * 2 + 1;
    f[k++] = (OFF_BIAS + (popcnt(E) & 1)) * 2;
}

static int cmd_train(int argc, char** a) {
    std::string out = a[2];
    std::vector<int> starts; for (char* p = strtok(a[3], ","); p; p = strtok(nullptr, ",")) starts.push_back(atoi(p));
    const int epochs = atoi(a[4]); const float lr0 = atof(a[5]), l2 = atof(a[6]);
    build(getenv("CORNER10") != nullptr);
    const int S = starts.size();
    std::vector<Rec> all; std::vector<uint8_t> src; int nsrc = 0;
    for (int i = 7; i < argc; ++i) { auto r = load(a[i]); all.insert(all.end(), r.begin(), r.end()); src.resize(all.size(), nsrc++); }
    auto stageOf = [&](int discs) { int s = 0; while (s + 1 < S && discs >= starts[s + 1]) s++; return s; };
    std::vector<std::vector<uint32_t>> by(S), va(S);
    for (size_t i = 0; i < all.size(); ++i) { int s = stageOf(popcnt(all[i].P | all[i].O)); (all[i].meta >> 31 ? va : by)[s].push_back(i); }
    printf("stages %d params/stage %d features %d positions %zu\n", S, OFF_MOB, NF, all.size());
    std::vector<std::vector<float>> W(S); std::vector<std::vector<int8_t>> Q(S); std::vector<std::vector<float>> scale(S);
    std::vector<std::string> lines(S);
    double tot[2][3] = {}; std::mutex mu;
    std::atomic<int> next{0}; std::vector<std::thread> th;
    for (int t = 0; t < std::min(THREADS, S); ++t) th.emplace_back([&] {
        for (;;) {
            int s = next.fetch_add(1); if (s >= S) break;
            auto& ids = by[s]; const size_t n = ids.size();
            std::mt19937 rng(s + 7); std::shuffle(ids.begin(), ids.end(), rng);
            std::vector<int> F(n * NF); std::vector<float> T(n);
            for (size_t i = 0; i < n; ++i) { feats(all[ids[i]].P, all[ids[i]].O, &F[i * NF]); T[i] = all[ids[i]].target; }
            std::vector<uint32_t> cnt(NPARAM + 1); for (int f : F) cnt[f >> 1]++;
            auto& w = W[s]; w.assign(NPARAM + 1, 0.f);
            std::vector<uint32_t> ord(n); for (size_t i = 0; i < n; ++i) ord[i] = i;
            for (int ep = 0; ep < epochs; ++ep) {
                std::shuffle(ord.begin(), ord.end(), rng);
                const float lr = lr0 * (1.f - 0.95f * ep / std::max(1, epochs - 1));
                for (uint32_t i : ord) {
                    const int* f = &F[size_t(i) * NF]; float pr = 0;
                    for (int j = 0; j < NF; ++j) { float x = w[f[j] >> 1]; pr += f[j] & 1 ? -x : x; }
                    const float st = lr * (T[i] - pr);
                    for (int j = 0; j < NF; ++j) { float& x = w[f[j] >> 1]; x += (f[j] & 1 ? -st : st) - lr * l2 * x; }
                    w[NPARAM] = 0;
                }
            }
            // Mobility bins with little data stay near zero, which would be a
            // cliff next to their neighbours: hold the last supported value.
            for (auto [o, m] : {std::pair{OFF_MOB, MOBN}, std::pair{OFF_POT, POTN}}) {
                int best = int(std::max_element(&cnt[o], &cnt[o] + m) - &cnt[o]);
                for (int i = best + 1; i < m; ++i) if (cnt[o + i] < 1000) w[o + i] = w[o + i - 1];
                for (int i = best - 1; i >= 0; --i) if (cnt[o + i] < 1000) w[o + i] = w[o + i + 1];
            }
            // Int8 quantisation: per class, the clip scale with least usage-weighted error.
            auto qw = w; scale[s].resize(C.size()); Q[s].resize(OFF_MOB);
            for (size_t c = 0; c < C.size(); ++c) {
                float mx = 1e-6f; for (int i = 0; i < C[c].store; ++i) mx = std::max(mx, std::fabs(w[clsOff[c] + i]));
                double best = 1e300; float bs = mx / 127;
                for (float fr = 1.f; fr > 0.15f; fr *= 0.93f) {
                    float sc = mx * fr / 127; double e = 0;
                    for (int i = 0; i < C[c].store; ++i) { float x = w[clsOff[c] + i], y = std::max(-127.f, std::min(127.f, std::round(x / sc))) * sc; e += (cnt[clsOff[c] + i] + 1.0) * (x - y) * (x - y); }
                    if (e < best) best = e, bs = sc;
                }
                scale[s][c] = bs;
                for (int i = 0; i < C[c].store; ++i) { float y = std::max(-127.f, std::min(127.f, std::round(w[clsOff[c] + i] / bs))); Q[s][clsOff[c] + i] = int8_t(y); qw[clsOff[c] + i] = y * bs; }
            }
            // Holdout error (quantised weights), per input file.
            std::vector<double> ab(nsrc), sq(nsrc), sqf(nsrc), v0(nsrc); std::vector<long> nn(nsrc); std::vector<int> f(NF);
            double tr = 0; for (size_t i = 0; i < n; i += 10) { float pr = 0; for (int j = 0; j < NF; ++j) { float x = w[F[i * NF + j] >> 1]; pr += F[i * NF + j] & 1 ? -x : x; } tr += (T[i] - pr) * (T[i] - pr); }
            for (uint32_t id : va[s]) {
                feats(all[id].P, all[id].O, f.data()); float pr = 0, pf = 0;
                for (int j = 0; j < NF; ++j) { int k = f[j] >> 1; pr += f[j] & 1 ? -qw[k] : qw[k]; pf += f[j] & 1 ? -w[k] : w[k]; }
                double e = all[id].target - pr, e2 = all[id].target - pf; int q = src[id];
                ab[q] += std::fabs(e); sq[q] += e * e; sqf[q] += e2 * e2; v0[q] += all[id].target * all[id].target; nn[q]++;
            }
            char b[256]; std::string L; snprintf(b, 256, "stage %2d discs>=%2d n=%8zu trainRMSE %6.3f |", s, starts[s], n, std::sqrt(tr / (n / 10 + 1))); L = b;
            for (int q = 0; q < nsrc; ++q) { snprintf(b, 256, " val[%d] MAE %6.3f RMSE %6.3f (float %6.3f, zero %6.2f)", q, ab[q] / nn[q], std::sqrt(sq[q] / nn[q]), std::sqrt(sqf[q] / nn[q]), std::sqrt(v0[q] / nn[q])); L += b; }
            lines[s] = L; std::lock_guard<std::mutex> l(mu);
            for (int q = 0; q < std::min(nsrc, 2); ++q) tot[q][0] += ab[q], tot[q][1] += sq[q], tot[q][2] += nn[q];
        }
    });
    for (auto& x : th) x.join();
    for (auto& l : lines) puts(l.c_str());
    for (int q = 0; q < std::min(nsrc, 2); ++q) printf("ALL val[%d] MAE %.3f RMSE %.3f\n", q, tot[q][0] / tot[q][2], std::sqrt(tot[q][1] / tot[q][2]));

    // <prefix>.i8: quantised pattern weights, stage-major. <prefix>.json: the rest.
    FILE* f = fopen((out + ".i8").c_str(), "wb"); for (auto& q : Q) fwrite(q.data(), 1, q.size(), f); fclose(f);
    f = fopen((out + ".json").c_str(), "w");
    auto arr = [&](const char* nm, auto get, int m, bool last = false) {
        fprintf(f, "\"%s\":[", nm);
        for (int s = 0; s < S; ++s) { fprintf(f, "%s[", s ? "," : ""); for (int i = 0; i < m; ++i) fprintf(f, "%s%.5g", i ? "," : "", get(s, i)); fprintf(f, "]"); }
        fprintf(f, "]%s\n", last ? "" : ",");
    };
    fprintf(f, "{\"stageStarts\":["); for (int s = 0; s < S; ++s) fprintf(f, "%s%d", s ? "," : "", starts[s]); fprintf(f, "],\n\"classes\":[");
    for (size_t c = 0; c < C.size(); ++c) fprintf(f, "%s\"%s\"", c ? "," : "", C[c].name);
    fprintf(f, "],\n");
    arr("scales", [&](int s, int i) { return scale[s][i]; }, C.size());
    arr("mob", [&](int s, int i) { return W[s][OFF_MOB + i]; }, MOBN);
    arr("pot", [&](int s, int i) { return W[s][OFF_POT + i]; }, POTN);
    arr("bias", [&](int s, int i) { return W[s][OFF_BIAS + i]; }, 2, true);
    fprintf(f, "}\n"); fclose(f);

    // Holdout sample with this model's values, for the C++/TS agreement check:
    // records of P,O (u64), target, prediction (f32).
    f = fopen((out + ".check").c_str(), "wb");
    std::vector<int> fv(NF);
    for (size_t i = 0; i < all.size(); ++i) if (all[i].meta >> 31 && i % 7 == 0) {
        int s = stageOf(popcnt(all[i].P | all[i].O)); feats(all[i].P, all[i].O, fv.data()); double pr = 0;
        for (int j = 0; j < NF; ++j) {
            int k = fv[j] >> 1; if (k == NPARAM) continue; double x = W[s][k];
            if (k < OFF_MOB) { size_t c = C.size() - 1; while (clsOff[c] > k) c--; x = double(Q[s][k]) * scale[s][c]; }
            pr += fv[j] & 1 ? -x : x;
        }
        float v[2] = {all[i].target, float(pr)}; fwrite(&all[i].P, 8, 2, f); fwrite(v, 4, 2, f);
    }
    fclose(f);
    return 0;
}

int main(int c, char** a) {
    if (getenv("THREADS")) THREADS = std::min(8, atoi(getenv("THREADS")));
    std::string m = c > 1 ? a[1] : "";
    if (m == "label" && c == 4) return cmd_label(c, a);
    if (m == "random" && c == 7) return cmd_random(c, a);
    if (m == "train" && c >= 8) return cmd_train(c, a);
    puts("see header comment for usage"); return 1;
}
