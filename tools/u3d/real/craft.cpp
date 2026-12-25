// The workshop's machine tools: cloth that falls and folds, distance fields, nearest places and rays. Called from craft.py with numpy arrays. Lengths in cm, seconds, grams.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>
#include <omp.h>
#define API extern "C" __declspec(dllexport)
struct V { float x, y, z; };
static inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline float len(V a) { return std::sqrt(dot(a, a)); }
static inline float get(V a, int k) { return k == 0 ? a.x : k == 1 ? a.y : a.z; }

// ------------------------------------------------------------------ tree of boxes over triangles
struct Node { V lo, hi; int a, n, r; };                         // leaf: n > 0 triangles from a; else children a (left) and r (right)
struct Tree {
    std::vector<Node> N; std::vector<int> id; const V *P; const int *T;
    std::vector<V> c;
    int build(int a, int n) {
        Node q; q.lo = {1e30f, 1e30f, 1e30f}; q.hi = {-1e30f, -1e30f, -1e30f};
        V l = q.lo, h = q.hi;
        for (int i = a; i < a + n; i++) {
            for (int k = 0; k < 3; k++) { V p = P[T[3 * id[i] + k]]; q.lo = {std::min(q.lo.x, p.x), std::min(q.lo.y, p.y), std::min(q.lo.z, p.z)}; q.hi = {std::max(q.hi.x, p.x), std::max(q.hi.y, p.y), std::max(q.hi.z, p.z)}; }
            V p = c[id[i]]; l = {std::min(l.x, p.x), std::min(l.y, p.y), std::min(l.z, p.z)}; h = {std::max(h.x, p.x), std::max(h.y, p.y), std::max(h.z, p.z)};
        }
        int me = (int)N.size(); q.a = a; q.n = n; q.r = 0; N.push_back(q);
        if (n > 4) {
            V d = h - l; int ax = d.x > d.y ? (d.x > d.z ? 0 : 2) : (d.y > d.z ? 1 : 2), m = n / 2;
            std::nth_element(id.begin() + a, id.begin() + a + m, id.begin() + a + n, [&](int i, int j) { return get(c[i], ax) < get(c[j], ax); });
            int L = build(a, m), R = build(a + m, n - m);
            N[me].a = L; N[me].r = R; N[me].n = 0;
        }
        return me;
    }
    Tree(const float *p, const int *t, int nt) {
        P = (const V *)p; T = t; id.resize(nt); std::iota(id.begin(), id.end(), 0); c.resize(nt);
        for (int i = 0; i < nt; i++) c[i] = (P[t[3 * i]] + P[t[3 * i + 1]] + P[t[3 * i + 2]]) * (1.f / 3);
        N.reserve(nt); if (nt) build(0, nt);
    }
    static V near3(V p, V a, V b, V c, float &u, float &v, float &w) {      // nearest place of a triangle (Ericson)
        V ab = b - a, ac = c - a, ap = p - a; float d1 = dot(ab, ap), d2 = dot(ac, ap);
        if (d1 <= 0 && d2 <= 0) { u = 1; v = w = 0; return a; }
        V bp = p - b; float d3 = dot(ab, bp), d4 = dot(ac, bp);
        if (d3 >= 0 && d4 <= d3) { v = 1; u = w = 0; return b; }
        float vc = d1 * d4 - d3 * d2;
        if (vc <= 0 && d1 >= 0 && d3 <= 0) { v = d1 / (d1 - d3); u = 1 - v; w = 0; return a + ab * v; }
        V cp = p - c; float d5 = dot(ab, cp), d6 = dot(ac, cp);
        if (d6 >= 0 && d5 <= d6) { w = 1; u = v = 0; return c; }
        float vb = d5 * d2 - d1 * d6;
        if (vb <= 0 && d2 >= 0 && d6 <= 0) { w = d2 / (d2 - d6); u = 1 - w; v = 0; return a + ac * w; }
        float va = d3 * d6 - d5 * d4;
        if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) { w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); v = 1 - w; u = 0; return b + (c - b) * w; }
        float dn = 1 / (va + vb + vc); v = vb * dn; w = vc * dn; u = 1 - v - w; return a + ab * v + ac * w;
    }
    static float box2(const Node &q, V p) {
        float x = std::max(std::max(q.lo.x - p.x, p.x - q.hi.x), 0.f), y = std::max(std::max(q.lo.y - p.y, p.y - q.hi.y), 0.f), z = std::max(std::max(q.lo.z - p.z, p.z - q.hi.z), 0.f);
        return x * x + y * y + z * z;
    }
    float nearest(V p, float best2, int &tri, float *bc) const {
        tri = -1; int st[96], s = 0; st[s++] = 0;
        while (s) {
            const Node &q = N[st[--s]];
            if (box2(q, p) >= best2) continue;
            if (q.n) {
                for (int i = q.a; i < q.a + q.n; i++) {
                    float u, v, w; const int *t = T + 3 * id[i]; V d = near3(p, P[t[0]], P[t[1]], P[t[2]], u, v, w) - p; float e = dot(d, d);
                    if (e < best2) { best2 = e; tri = id[i]; bc[0] = u; bc[1] = v; bc[2] = w; }
                }
            } else {
                float a = box2(N[q.a], p), b = box2(N[q.r], p);
                if (a < b) { st[s++] = q.r; st[s++] = q.a; } else { st[s++] = q.a; st[s++] = q.r; }
            }
        }
        return best2;
    }
    float ray(V o, V d, float tmax, int &tri, float *bc) const {
        tri = -1; float ix = 1 / (std::fabs(d.x) < 1e-12f ? 1e-12f : d.x), iy = 1 / (std::fabs(d.y) < 1e-12f ? 1e-12f : d.y), iz = 1 / (std::fabs(d.z) < 1e-12f ? 1e-12f : d.z);
        int st[96], s = 0; st[s++] = 0;
        while (s) {
            const Node &q = N[st[--s]];
            float a = (q.lo.x - o.x) * ix, b = (q.hi.x - o.x) * ix, t0 = std::min(a, b), t1 = std::max(a, b);
            a = (q.lo.y - o.y) * iy; b = (q.hi.y - o.y) * iy; t0 = std::max(t0, std::min(a, b)); t1 = std::min(t1, std::max(a, b));
            a = (q.lo.z - o.z) * iz; b = (q.hi.z - o.z) * iz; t0 = std::max(t0, std::min(a, b)); t1 = std::min(t1, std::max(a, b));
            if (t1 < std::max(t0, 0.f) || t0 > tmax) continue;
            if (!q.n) { st[s++] = q.a; st[s++] = q.r; continue; }
            for (int i = q.a; i < q.a + q.n; i++) {
                const int *t = T + 3 * id[i]; V A = P[t[0]], e1 = P[t[1]] - A, e2 = P[t[2]] - A, h = cross(d, e2); float k = dot(e1, h);
                if (std::fabs(k) < 1e-12f) continue;
                float f = 1 / k; V m = o - A; float u = f * dot(m, h); if (u < -1e-6f || u > 1 + 1e-6f) continue;
                V g = cross(m, e1); float v = f * dot(d, g); if (v < -1e-6f || u + v > 1 + 1e-6f) continue;
                float w = f * dot(e2, g);
                if (w > 1e-5f && w < tmax) { tmax = w; tri = id[i]; bc[0] = 1 - u - v; bc[1] = u; bc[2] = v; }
            }
        }
        return tmax;
    }
};

API void nearest(const float *P, const int *T, int nt, const float *Q, int nq, float far_, int *tri, float *bc, float *dist, int threads) {
    Tree t(P, T, nt);
#pragma omp parallel for schedule(dynamic, 256) num_threads(threads)
    for (int i = 0; i < nq; i++) dist[i] = std::sqrt(t.nearest(((const V *)Q)[i], far_ * far_, tri[i], bc + 3 * i));
}
API void rays(const float *P, const int *T, int nt, const float *O, const float *D, int nq, float far_, int *tri, float *bc, float *dist, int threads) {
    Tree t(P, T, nt);
#pragma omp parallel for schedule(dynamic, 256) num_threads(threads)
    for (int i = 0; i < nq; i++) dist[i] = t.ray(((const V *)O)[i], ((const V *)D)[i], far_, tri[i], bc + 3 * i);
}

// ------------------------------------------------------------------ signed distance on a grid, exact near the surface, cut off at band
struct Sdf { const Tree *t; const V *P, *N; const int *T; int nx, ny, nz; V o; float h, band; float *D; };
static float side(const Sdf &s, V p, int tr, const float *bc) {     // N: seven normals per triangle: the face, its edges 0-1, 1-2, 2-0, its corners. Exact also at sharp edges
    const int *q = s.T + 3 * tr; V c = s.P[q[0]] * bc[0] + s.P[q[1]] * bc[1] + s.P[q[2]] * bc[2]; const V *N = s.N + (size_t)7 * tr; const float e = 1e-6f;
    static const int which[8] = {0, 2, 3, 6, 1, 5, 4, 0};
    return dot(p - c, N[which[(bc[0] <= e) | (bc[1] <= e) << 1 | (bc[2] <= e) << 2]]) < 0 ? -1.f : 1.f;
}
static void settle(const Sdf &s, int threads) {                 // cloth folded through itself: single grid points on the wrong side follow their neighbours
    const size_t sy = s.nz, sx = (size_t)s.ny * s.nz; const float h = s.h;
    for (int r = 0; r < 12; r++) {
        std::vector<std::vector<size_t>> F(s.nx);
#pragma omp parallel for schedule(dynamic, 2) num_threads(threads)
        for (int i = 1; i < s.nx - 1; i++)
            for (int j = 1; j < s.ny - 1; j++)
                for (int k = 1; k < s.nz - 1; k++) {
                    size_t c = i * sx + j * sy + k; const float *q = s.D + c; float a = *q, m = std::fabs(a); if (m < 1.1f * h) continue;
                    const float b[6] = {q[-1], q[1], q[-(ptrdiff_t)sy], q[sy], q[-(ptrdiff_t)sx], q[sx]}; int same = 0, other = 0;
                    for (int l = 0; l < 6; l++) { if (a * b[l] > 0) same++; else if (m + std::fabs(b[l]) > 1.3f * h) other++; }
                    if (other > same) F[i].push_back(c);
                }
        size_t n = 0; for (auto &f : F) { n += f.size(); for (size_t c : f) s.D[c] = -s.D[c]; }
        if (!n) break;
    }
}
static const int BL = 8;
static void block(const Sdf &s, int i0, int j0, int k0) {
    float bc[3] = {0, 0, 0}; int tr = 0; V m = {s.o.x + (i0 + BL * .5f) * s.h, s.o.y + (j0 + BL * .5f) * s.h, s.o.z + (k0 + BL * .5f) * s.h};
    float rad = BL * .5f * s.h * 1.7321f, d = std::sqrt(s.t->nearest(m, 1e30f, tr, bc)), sg = side(s, m, tr, bc);
    bool all = d > s.band + rad; int i1 = std::min(i0 + BL, s.nx), j1 = std::min(j0 + BL, s.ny), k1 = std::min(k0 + BL, s.nz); float r2 = (d + rad) * (d + rad) * 1.01f + 1e-6f;
    for (int i = i0; i < i1; i++)
        for (int j = j0; j < j1; j++) {
            float *row = s.D + ((size_t)i * s.ny + j) * s.nz;
            for (int k = k0; k < k1; k++) {
                if (all) { row[k] = sg * s.band; continue; }
                V p = {s.o.x + i * s.h, s.o.y + j * s.h, s.o.z + k * s.h}; float e = std::sqrt(s.t->nearest(p, r2, tr, bc));
                row[k] = tr < 0 ? sg * s.band : side(s, p, tr, bc) * std::min(e, s.band);
            }
        }
}
API void sdf(const float *P, const float *Nv, const int *T, int nt, const int *dim, const float *org, float h, float band, float *D, int threads) {
    Tree t(P, T, nt); Sdf s = {&t, (const V *)P, (const V *)Nv, T, dim[0], dim[1], dim[2], {org[0], org[1], org[2]}, h, band, D};
    int by = (s.ny + BL - 1) / BL, bz = (s.nz + BL - 1) / BL, nb = (s.nx + BL - 1) / BL * by * bz;
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads)
    for (int b = 0; b < nb; b++) block(s, b / (by * bz) * BL, b / bz % by * BL, b % bz * BL);
    settle(s, threads);
}

struct Grid {
    const float *D; int nx, ny, nz; float ox, oy, oz, ih;
    __declspec(noinline) float at(V p, V &g) const {
        float x = (p.x - ox) * ih, y = (p.y - oy) * ih, z = (p.z - oz) * ih;
        x = std::min(std::max(x, 0.f), nx - 1.001f); y = std::min(std::max(y, 0.f), ny - 1.001f); z = std::min(std::max(z, 0.f), nz - 1.001f);
        int i = (int)x, j = (int)y, k = (int)z; float u = x - i, v = y - j, w = z - k;
        const float *a = D + ((size_t)i * ny + j) * nz + k, *b = a + nz, *c = a + (size_t)ny * nz, *d = c + nz;
        float a0 = a[0] + (a[1] - a[0]) * w, b0 = b[0] + (b[1] - b[0]) * w, c0 = c[0] + (c[1] - c[0]) * w, d0 = d[0] + (d[1] - d[0]) * w;
        float e = a0 + (b0 - a0) * v, f = c0 + (d0 - c0) * v;
        g.x = f - e; g.y = (b0 - a0) * (1 - u) + (d0 - c0) * u;
        g.z = ((a[1] - a[0]) * (1 - v) + (b[1] - b[0]) * v) * (1 - u) + ((c[1] - c[0]) * (1 - v) + (d[1] - d[0]) * v) * u;
        float l = len(g); if (l > 1e-9f) g = g * (1 / l);
        return e + (f - e) * u;
    }
};
API void sample(const float *D, const int *dim, const float *org, float h, const float *Q, int nq, float *d, float *g, int threads) {
    Grid G = {D, dim[0], dim[1], dim[2], org[0], org[1], org[2], 1 / h};
#pragma omp parallel for num_threads(threads)
    for (int i = 0; i < nq; i++) { V q = {Q[3 * i], Q[3 * i + 1], Q[3 * i + 2]}, m = {0, 0, 0}; float e = G.at(q, m); d[i] = e; g[3 * i] = m.x; g[3 * i + 1] = m.y; g[3 * i + 2] = m.z; }
}

// ------------------------------------------------------------------ cloth: small steps, one pass per step, thread colours
static std::vector<int> colour(int n, int m, int k, const int *I, std::vector<int> &start) {
    std::vector<uint64_t> used(n, 0); std::vector<int> col(m); int top = 0;
    for (int c = 0; c < m; c++) {
        uint64_t u = 0; for (int j = 0; j < k; j++) u |= used[I[k * c + j]];
        int q = 0; while (q < 63 && (u >> q & 1)) q++;
        col[c] = q; top = std::max(top, q + 1); for (int j = 0; j < k; j++) used[I[k * c + j]] |= 1ull << q;
    }
    start.assign(top + 1, 0); for (int c = 0; c < m; c++) start[col[c] + 1]++;
    for (int q = 0; q < top; q++) start[q + 1] += start[q];
    std::vector<int> at(start.begin(), start.end() - 1), o(m); for (int c = 0; c < m; c++) o[at[col[c]]++] = c;
    return o;
}
struct Two { int i, j; float a, b, k; };                        // rest length at the start, at the end, softness
struct Three { int a, b, c; float u, v, k; };
static inline uint32_t key(int i, int j, int k, int hsz) { return (uint32_t)((i * 73856093) ^ (j * 19349663) ^ (k * 83492791)) & (hsz - 1); }
static int around(int i, const V *X, const V *R, float hs, float self, int hsz, const int *cell, const int *ord, int *L, int K) {
    int m = 0, a = (int)std::floor(X[i].x / hs), e = (int)std::floor(X[i].y / hs), f = (int)std::floor(X[i].z / hs);
    for (int c27 = 0; c27 < 27; c27++) {
        uint32_t c = key(a - 1 + c27 / 9, e - 1 + c27 / 3 % 3, f - 1 + c27 % 3, hsz);
        for (int q = cell[c]; q < cell[c + 1] && m < K; q++) {
            int j = ord[q]; if (j == i) continue;
            V dd = X[j] - X[i], r = R[j] - R[i];
            if (dot(dd, dd) > hs * hs || dot(r, r) < self * self * 2.6f) continue;                      // far away, or neighbours in the cloth itself
            bool twice = false; for (int w = 0; w < m; w++) twice |= L[w] == j;
            if (!twice) L[m++] = j;
        }
    }
    return m;
}
API int drape(int n, float *X_, const float *W, const float *X0_, int nd, const int *Di, const float *La, const float *Lb, const float *Dk, int nb, const int *Bi, const float *Bw, const float *Bk,
              const float *goal, const float *gk, const float *sdfD, const int *dim, const float *org, float h, const float *gmin, const float *gmax, const float *gpull, const float *mu,
              float self, int every, const int *lay, int steps, int ramp, float dt, const float *grav, float damp, float vmax, int threads, float *stat) {
    V *X = (V *)X_; const V *R = (const V *)X0_; const V *Gp = (const V *)goal; const V *Gr = (const V *)grav;
    std::vector<int> sd, sb, od = colour(n, nd, 2, Di, sd), ob = colour(n, nb, 3, Bi, sb);
    std::vector<Two> d(nd); std::vector<Three> b(nb); float idt2 = 1 / (dt * dt);
    for (int c = 0; c < nd; c++) { int q = od[c]; d[c] = {Di[2 * q], Di[2 * q + 1], La[q], Lb[q], Dk[q] * idt2}; }
    for (int c = 0; c < nb; c++) { int q = ob[c]; b[c] = {Bi[3 * q], Bi[3 * q + 1], Bi[3 * q + 2], Bw[2 * q], Bw[2 * q + 1], Bk[q] * idt2}; }
    std::vector<V> v(n, V{0, 0, 0}), p(n), push(n); Grid G = {sdfD, dim[0], dim[1], dim[2], org[0], org[1], org[2], 1 / h};
    const int K = 24; std::vector<int> nl(self > 0 ? (size_t)n * K : 0), nn(self > 0 ? n : 0);
    double move = 0;
    omp_set_num_threads(threads);
    for (int s = 0; s < steps; s++) {
        float t = ramp > 0 ? std::min(1.f, (s + 1.f) / ramp) : 1.f; t = t * t * (3 - 2 * t);
        bool find = self > 0 && s % every == 0;
        std::vector<int> cell, ord; float hs = self * 1.6f; int hsz = 1; while (hsz < 2 * n) hsz *= 2;
        if (find) {
            cell.assign(hsz + 1, 0); ord.resize(n); std::vector<uint32_t> c(n);
#pragma omp parallel for num_threads(threads)
            for (int i = 0; i < n; i++) c[i] = key((int)std::floor(X[i].x / hs), (int)std::floor(X[i].y / hs), (int)std::floor(X[i].z / hs), hsz);
            for (int i = 0; i < n; i++) cell[c[i] + 1]++;
            for (int i = 0; i < hsz; i++) cell[i + 1] += cell[i];
            std::vector<int> at(cell.begin(), cell.end() - 1); for (int i = 0; i < n; i++) ord[at[c[i]]++] = i;
        }
#pragma omp parallel
        {
            if (find) {
#pragma omp for schedule(static, 512)
                for (int i = 0; i < n; i++) nn[i] = around(i, X, R, hs, self, hsz, cell.data(), ord.data(), &nl[(size_t)i * K], K);
            }
#pragma omp for
            for (int i = 0; i < n; i++) {
                if (W[i] == 0) { p[i] = X[i]; continue; }
                V a = (v[i] + Gr[i] * dt) * (1 - damp); float l = len(a); if (l > vmax) a = a * (vmax / l);
                p[i] = X[i] + a * dt;
            }
            for (size_t c = 0; c + 1 < sd.size(); c++) {
#pragma omp for schedule(static)
                for (int q = sd[c]; q < sd[c + 1]; q++) {
                    const Two &e = d[q]; float wi = W[e.i], wj = W[e.j], w = wi + wj; if (w == 0) continue;
                    V u = p[e.j] - p[e.i]; float l = len(u); if (l < 1e-6f) continue;
                    float f = (l - (e.a + (e.b - e.a) * t)) / ((w + e.k) * l); p[e.i] = p[e.i] + u * (f * wi); p[e.j] = p[e.j] - u * (f * wj);
                }
            }
            for (size_t c = 0; c + 1 < sb.size(); c++) {
#pragma omp for schedule(static)
                for (int q = sb[c]; q < sb[c + 1]; q++) {
                    const Three &e = b[q]; float m = e.u + e.v, w = W[e.a] * e.u * e.u + W[e.c] * e.v * e.v + W[e.b] * m * m; if (w == 0) continue;
                    V u = (p[e.a] - p[e.b]) * e.u + (p[e.c] - p[e.b]) * e.v; float f = 1 / (w + e.k);
                    p[e.a] = p[e.a] - u * (f * W[e.a] * e.u); p[e.c] = p[e.c] - u * (f * W[e.c] * e.v); p[e.b] = p[e.b] + u * (f * W[e.b] * m);
                }
            }
            if (self > 0) {
#pragma omp for schedule(static, 512)
                for (int i = 0; i < n; i++) {
                    V a = {0, 0, 0}; const int *L = &nl[(size_t)i * K]; int m = 0;
                    for (int q = 0; q < nn[i]; q++) { V u = p[i] - p[L[q]]; float l = len(u); if (l < self && l > 1e-6f) { a = a + u * ((self - l) / l * .5f); m++; } }
                    push[i] = m ? a * (1.f / std::max(1, m)) : a;
                }
#pragma omp for
                for (int i = 0; i < n; i++) if (W[i] > 0) p[i] = p[i] + push[i];
            }
#pragma omp for
            for (int i = 0; i < n; i++) {
                if (W[i] == 0) continue;
                if (gk[i] > 0) p[i] = p[i] + (Gp[i] - p[i]) * gk[i];
                V g; float e = G.at(p[i], g);
                if (e < gmin[i]) {
                    float dn = gmin[i] - e; p[i] = p[i] + g * dn;
                    V m = p[i] - X[i]; m = m - g * dot(m, g); float l = len(m), f = mu[i] * dn; p[i] = p[i] - (l <= f ? m : m * (f / l));
                } else if (e > gmax[i]) p[i] = p[i] - g * ((e - gmax[i]) * gpull[i]);
                v[i] = (p[i] - X[i]) * (1 / dt); X[i] = p[i];
            }
        }
    }
    float mx = 0; int who = 0, fast = 0; for (int i = 0; i < n; i++) { float l = len(v[i]); move += l; fast += l > 60; if (l > mx) { mx = l; who = i; } }
    stat[0] = (float)(move / n); stat[1] = mx; stat[2] = (float)who; stat[3] = (float)fast;            // mean speed, highest speed, whose, how many points are fast
    return 0;
}
