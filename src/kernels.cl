/*
 * MODULE:     libyolocl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    OpenCL kernels of the yolocl engine: convolutions, the
 *             attention matrix products and the element-wise, pooling and
 *             resampling operations a lowered Ultralytics YOLO graph uses.
 *             Embedded into the library at build time.
 *
 * SPDX-License-Identifier: Unlicense
 */

/* All activations live in one arena buffer and all weights in a second
 * buffer; tensors are addressed by element offsets into them. Tensors are
 * NCHW with batch 1, so a convolution output is a K x (Ho * Wo) row-major
 * matrix and every 1x1 convolution is a plain GEMM.
 *
 * Indices are 32-bit: 64-bit division is emulated on GPUs. The host keeps
 * both buffers below 2^31 elements. */

#define ACT_NONE 0
#define ACT_SILU 1

#define UN_AFFINE 0
#define UN_SILU 1
#define UN_SIGMOID 2
#define UN_EXP 3

inline float silu(float v)
{
    return v / (1.0f + exp(-v));
}

/* Convolution epilogue: bias, activation, then the residual. */
inline float epilogue(float v, __global const float *Wt, int boff, int k,
                      int act)
{
    if (boff >= 0)
        v += Wt[boff + k];
    if (act == ACT_SILU)
        v = silu(v);
    return v;
}

/* ------------------------------------------------------------------------
 * Convolution as an implicit GEMM (GPU profiles).
 *
 * Per group: Y[m, n] = sum_k A[m, k] B[k, n] with A the weights stored
 * [Kg, kh, kw, cg] (Kd = kh * kw * cg columns, k = (ky * kw + kx) * cg + ci)
 * and B the im2col view of the input (Kd x N, N = Ho * Wo) gathered on the
 * fly. With cg a multiple of 16, a 16-deep K-tile shares one (ky, kx), so
 * the gather needs no division. The 1x1 stride-1 case reads B rows as they
 * are. Both operands are loaded as float4 into local memory. */

/* Output coordinates of the 4 consecutive columns gn .. gn + 3. */
inline void col_setup(int gn, int N, int Wo, int sh, int sw, int ph, int pw,
                      int4 *iy, int4 *ix, int *contig)
{
    int t[4], u[4];

    for (int q = 0; q < 4; q++) {
        const int n = gn + q;

        if (n < N) {
            const int oy = n / Wo, ox = n - oy * Wo;

            t[q] = oy * sh - ph;
            u[q] = ox * sw - pw;
        }
        else {
            t[q] = -(1 << 28);
            u[q] = -(1 << 28);
        }
    }
    *iy = (int4)(t[0], t[1], t[2], t[3]);
    *ix = (int4)(u[0], u[1], u[2], u[3]);
    *contig = gn + 3 < N && t[0] == t[3] && sw == 1;
}

inline float gather1(const __global float *xc, int H, int W, int iy, int ix)
{
    return (iy >= 0 && iy < H && ix >= 0 && ix < W) ? xc[iy * W + ix] : 0.0f;
}

/* Row gk of the implicit B tile, 4 columns. */
inline float4 load_b4(const __global float *Xg, int gk, int Kd, int gn, int N,
                      int HW, int H, int W, int direct, int fast, int ci0,
                      int kk, int kyt, int kxt, int cg, int kw, int dh,
                      int dw, int4 iy4, int4 ix4, int contig)
{
    float4 v = (float4)(0.0f);
    int ci, ky, kx;
    const __global float *xc;
    int4 iy, ix;

    if (gk >= Kd)
        return v;
    if (direct) {
        const __global float *p = Xg + gk * HW + gn;

        if (gn + 3 < N)
            return vload4(0, p);
        if (gn < N)
            v.x = p[0];
        if (gn + 1 < N)
            v.y = p[1];
        if (gn + 2 < N)
            v.z = p[2];
        return v;
    }
    if (fast) {
        ci = ci0 + kk;
        ky = kyt;
        kx = kxt;
    }
    else {
        const int sp = gk / cg;

        ci = gk - sp * cg;
        ky = sp / kw;
        kx = sp - ky * kw;
    }
    xc = Xg + ci * HW;
    iy = iy4 + ky * dh;
    ix = ix4 + kx * dw;
    if (contig && iy.x >= 0 && iy.x < H && ix.x >= 0 && ix.x + 3 < W)
        return vload4(0, xc + iy.x * W + ix.x);
    v.x = gather1(xc, H, W, iy.x, ix.x);
    v.y = gather1(xc, H, W, iy.y, ix.y);
    v.z = gather1(xc, H, W, iy.z, ix.z);
    v.w = gather1(xc, H, W, iy.w, ix.w);
    return v;
}

/* Row gm, columns gk .. gk + 3 of the weights. */
inline float4 load_a4(const __global float *Wg, int gm, int Kg, int gk,
                      int Kd)
{
    const __global float *p = Wg + gm * Kd + gk;
    float4 v = (float4)(0.0f);

    if (gm >= Kg)
        return v;
    if (gk + 3 < Kd)
        return vload4(0, p);
    if (gk < Kd)
        v.x = p[0];
    if (gk + 1 < Kd)
        v.y = p[1];
    if (gk + 2 < Kd)
        v.z = p[2];
    return v;
}

#define CONV_ARGS                                                              \
    __global const float *X, const int xoff, const int C, const int H,         \
        const int W, __global const float *Wt, const int woff,                 \
        const int boff, __global float *Y, const int yoff, const int K,        \
        const int Ho, const int Wo, const int kh, const int kw, const int sh,  \
        const int sw, const int ph, const int pw, const int dh, const int dw,  \
        const int g, const int act, const int roff

/* 128 x 128 tile per 16 x 16 work-group, 8 x 8 register block per item in
 * float4 accumulators (private arrays of that size spill with Mesa). */
#define FMA_ROW(r, s)                                                          \
    c##r##0 = mad((float4)(s), b0, c##r##0);                                   \
    c##r##1 = mad((float4)(s), b1, c##r##1)

inline void store8(__global float *Y, __global const float *Wt, int boff,
                   int act, int yoff, int roff, int gk, int m, int Kg, int n,
                   int N, float4 lo, float4 hi, int cnt)
{
    const float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    const int row = (gk + m) * N;
    float bias = 0.0f;

    if (m >= Kg)
        return;
    if (boff >= 0)
        bias = Wt[boff + gk + m];
    for (int j = 0; j < cnt; j++) {
        float x;

        if (n + j >= N)
            return;
        x = v[j] + bias;
        if (act == ACT_SILU)
            x = silu(x);
        if (roff >= 0)
            x += Y[roff + row + n + j];
        Y[yoff + row + n + j] = x;
    }
}

__kernel __attribute__((reqd_work_group_size(16, 16, 1))) void
conv_gemm_big(CONV_ARGS)
{
    __local float As[16][132];
    __local float Bs[16][132];
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int tid = ty * 16 + tx;
    const int n0 = get_group_id(0) * 128, m0 = get_group_id(1) * 128;
    const int gi = get_group_id(2);
    const int cg = C / g, Kg = K / g, khw = kh * kw, Kd = cg * khw;
    const int N = Ho * Wo, HW = H * W;
    const int direct = khw == 1 && sh == 1 && sw == 1 && ph == 0 && pw == 0;
    const int fast = (cg & 15) == 0;
    /* B loads: rows kb and kb + 8, columns nb .. nb + 3. A loads: rows ra
     * and ra + 64, k columns ka .. ka + 3. */
    const int kb = tid >> 5, nb = (tid & 31) * 4, gn = n0 + nb;
    const int ra = tid >> 2, ka = (tid & 3) * 4;
    const __global float *Xg = X + xoff + gi * cg * HW;
    const __global float *Wg = Wt + woff + gi * Kg * Kd;
    float4 c00 = 0, c01 = 0, c10 = 0, c11 = 0, c20 = 0, c21 = 0, c30 = 0,
           c31 = 0, c40 = 0, c41 = 0, c50 = 0, c51 = 0, c60 = 0, c61 = 0,
           c70 = 0, c71 = 0;
    int4 iy4, ix4;
    int contig;

    col_setup(gn, N, Wo, sh, sw, ph, pw, &iy4, &ix4, &contig);

    for (int k0 = 0; k0 < Kd; k0 += 16) {
        const int sp = fast ? k0 / cg : 0;
        const int ci0 = k0 - sp * cg, kyt = sp / kw, kxt = sp - kyt * kw;

        for (int l = 0; l < 2; l++) {
            const int r = ra + 64 * l, kk = kb + 8 * l;
            const float4 a = load_a4(Wg, m0 + r, Kg, k0 + ka, Kd);
            const float4 b = load_b4(Xg, k0 + kk, Kd, gn, N, HW, H, W,
                                     direct, fast, ci0, kk, kyt, kxt, cg, kw,
                                     dh, dw, iy4, ix4, contig);

            As[ka][r] = a.x;
            As[ka + 1][r] = a.y;
            As[ka + 2][r] = a.z;
            As[ka + 3][r] = a.w;
            vstore4(b, 0, &Bs[kk][nb]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < 16; k++) {
            const float4 a0 = vload4(0, &As[k][ty * 8]);
            const float4 a1 = vload4(0, &As[k][ty * 8 + 4]);
            const float4 b0 = vload4(0, &Bs[k][tx * 8]);
            const float4 b1 = vload4(0, &Bs[k][tx * 8 + 4]);

            FMA_ROW(0, a0.x);
            FMA_ROW(1, a0.y);
            FMA_ROW(2, a0.z);
            FMA_ROW(3, a0.w);
            FMA_ROW(4, a1.x);
            FMA_ROW(5, a1.y);
            FMA_ROW(6, a1.z);
            FMA_ROW(7, a1.w);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    {
        const int m = m0 + ty * 8, n = n0 + tx * 8, gk = gi * Kg;

        store8(Y, Wt, boff, act, yoff, roff, gk, m + 0, Kg, n, N, c00, c01, 8);
        store8(Y, Wt, boff, act, yoff, roff, gk, m + 1, Kg, n, N, c10, c11, 8);
        store8(Y, Wt, boff, act, yoff, roff, gk, m + 2, Kg, n, N, c20, c21, 8);
        store8(Y, Wt, boff, act, yoff, roff, gk, m + 3, Kg, n, N, c30, c31, 8);
        store8(Y, Wt, boff, act, yoff, roff, gk, m + 4, Kg, n, N, c40, c41, 8);
        store8(Y, Wt, boff, act, yoff, roff, gk, m + 5, Kg, n, N, c50, c51, 8);
        store8(Y, Wt, boff, act, yoff, roff, gk, m + 6, Kg, n, N, c60, c61, 8);
        store8(Y, Wt, boff, act, yoff, roff, gk, m + 7, Kg, n, N, c70, c71, 8);
    }
}

/* Tile family for layers with few output channels or few pixels: a
 * (16 RM) x (16 RN) output tile per 16 x 16 work-group, RM rows x RN
 * contiguous columns per item, RN a multiple of 4 (float4 accumulators). */
#define DEFINE_CONV_TILE(NAME, RM, RN)                                         \
    __kernel __attribute__((reqd_work_group_size(16, 16, 1))) void NAME(       \
        CONV_ARGS)                                                             \
    {                                                                          \
        __local float As[16][16 * RM + 4];                                     \
        __local float Bs[16][16 * RN + 4];                                     \
        const int tx = get_local_id(0), ty = get_local_id(1);                  \
        const int tid = ty * 16 + tx;                                          \
        const int n0 = get_group_id(0) * 16 * RN;                              \
        const int m0 = get_group_id(1) * 16 * RM;                              \
        const int gi = get_group_id(2);                                        \
        const int cg = C / g, Kg = K / g, khw = kh * kw, Kd = cg * khw;        \
        const int N = Ho * Wo, HW = H * W;                                     \
        const int direct =                                                     \
            khw == 1 && sh == 1 && sw == 1 && ph == 0 && pw == 0;              \
        const int fast = (cg & 15) == 0;                                       \
        /* B: 16 rows x 4 RN float4 columns, fixed column per item. */         \
        const int bq = 4 * RN, nb = (tid % bq) * 4, kb = tid / bq;             \
        const int bstep = 256 / bq, gn = n0 + nb;                              \
        const __global float *Xg = X + xoff + gi * cg * HW;                    \
        const __global float *Wg = Wt + woff + gi * Kg * Kd;                   \
        float4 acc[RM][RN / 4];                                                \
        int4 iy4, ix4;                                                         \
        int contig;                                                            \
                                                                               \
        col_setup(gn, N, Wo, sh, sw, ph, pw, &iy4, &ix4, &contig);             \
        for (int i = 0; i < RM; i++)                                           \
            for (int j = 0; j < RN / 4; j++)                                   \
                acc[i][j] = (float4)(0.0f);                                    \
        for (int k0 = 0; k0 < Kd; k0 += 16) {                                  \
            const int sp = fast ? k0 / cg : 0;                                 \
            const int ci0 = k0 - sp * cg, kyt = sp / kw, kxt = sp - kyt * kw;  \
                                                                               \
            for (int idx = tid; idx < 64 * RM; idx += 256) {                   \
                const int r = idx >> 2, ka = (idx & 3) * 4;                    \
                const float4 a = load_a4(Wg, m0 + r, Kg, k0 + ka, Kd);         \
                                                                               \
                As[ka][r] = a.x;                                               \
                As[ka + 1][r] = a.y;                                           \
                As[ka + 2][r] = a.z;                                           \
                As[ka + 3][r] = a.w;                                           \
            }                                                                  \
            for (int kk = kb; kk < 16; kk += bstep) {                          \
                const float4 b = load_b4(Xg, k0 + kk, Kd, gn, N, HW, H, W,     \
                                         direct, fast, ci0, kk, kyt, kxt, cg,  \
                                         kw, dh, dw, iy4, ix4, contig);        \
                                                                               \
                vstore4(b, 0, &Bs[kk][nb]);                                    \
            }                                                                  \
            barrier(CLK_LOCAL_MEM_FENCE);                                      \
            for (int k = 0; k < 16; k++) {                                     \
                float4 bv[RN / 4];                                             \
                                                                               \
                for (int j = 0; j < RN / 4; j++)                               \
                    bv[j] = vload4(0, &Bs[k][tx * RN + 4 * j]);                \
                for (int i = 0; i < RM; i++) {                                 \
                    const float a = As[k][ty * RM + i];                        \
                                                                               \
                    for (int j = 0; j < RN / 4; j++)                           \
                        acc[i][j] = mad((float4)(a), bv[j], acc[i][j]);        \
                }                                                              \
            }                                                                  \
            barrier(CLK_LOCAL_MEM_FENCE);                                      \
        }                                                                      \
        for (int i = 0; i < RM; i++)                                           \
            for (int j = 0; j < RN / 4; j += 2)                                \
                store8(Y, Wt, boff, act, yoff, roff, gi * Kg,                  \
                       m0 + ty * RM + i, Kg, n0 + tx * RN + 4 * j, N,          \
                       acc[i][j], RN / 4 > j + 1 ? acc[i][j + 1] : 0.0f,       \
                       RN / 4 > j + 1 ? 8 : 4);                                \
    }

DEFINE_CONV_TILE(conv_t16x128, 1, 8)
DEFINE_CONV_TILE(conv_t32x128, 2, 8)
DEFINE_CONV_TILE(conv_t64x64, 4, 4)
DEFINE_CONV_TILE(conv_t64x128, 4, 8)

/* ------------------------------------------------------------------------
 * Direct convolution for CPU devices: no local memory, each work-item
 * computes 8 output channels x 8 consecutive output columns held in float8
 * accumulators. NDRange: (ceil(Wo / 8), Ho, ceil(Kg / 8) * g). */
__kernel void conv_cpu(CONV_ARGS)
{
    const int ox0 = get_global_id(0) * 8, oy = get_global_id(1);
    const int cg = C / g, Kg = K / g, khw = kh * kw, Kd = cg * khw;
    const int nkb = (Kg + 7) / 8;
    const int gi = get_global_id(2) / nkb, k0 = (get_global_id(2) % nkb) * 8;
    const int HW = H * W, N = Ho * Wo;
    const __global float *Xg = X + xoff + gi * cg * HW;
    const __global float *Wg = Wt + woff + (gi * Kg) * Kd;
    float8 acc[8];
    int i;

    if (ox0 >= Wo || oy >= Ho)
        return;
    for (i = 0; i < 8; i++)
        acc[i] = 0.0f;
    for (int ci = 0; ci < cg; ci++) {
        for (int ky = 0; ky < kh; ky++) {
            const int iy = oy * sh - ph + ky * dh;

            if (iy < 0 || iy >= H)
                continue;
            for (int kx = 0; kx < kw; kx++) {
                const int ix0 = ox0 * sw - pw + kx * dw;
                const __global float *row = Xg + ci * HW + iy * W;
                const int widx = (ky * kw + kx) * cg + ci;
                float8 xv;

                if (sw == 1 && ix0 >= 0 && ix0 + 8 <= W)
                    xv = vload8(0, row + ix0);
                else {
                    float t[8];

                    for (int q = 0; q < 8; q++) {
                        const int ix = ix0 + q * sw;

                        t[q] = (ix >= 0 && ix < W) ? row[ix] : 0.0f;
                    }
                    xv = vload8(0, t);
                }
                for (i = 0; i < 8; i++) {
                    const int k = k0 + i;

                    if (k < Kg)
                        acc[i] = mad((float8)(Wg[k * Kd + widx]), xv, acc[i]);
                }
            }
        }
    }
    for (i = 0; i < 8; i++) {
        const int k = k0 + i;
        float t[8];

        if (k >= Kg)
            break;
        vstore8(acc[i], 0, t);
        for (int q = 0; q < 8 && ox0 + q < Wo; q++) {
            const int o = (gi * Kg + k) * N + oy * Wo + ox0 + q;
            float v = epilogue(t[q], Wt, boff, gi * Kg + k, act);

            if (roff >= 0)
                v += Y[roff + o];
            Y[yoff + o] = v;
        }
    }
}

/* Depthwise convolution (one input channel per group, Kg = 1), any kernel,
 * stride, padding and dilation. NDRange: (Wo, Ho, K). */
__kernel void conv_dw(CONV_ARGS)
{
    const int ox = get_global_id(0), oy = get_global_id(1),
              k = get_global_id(2);
    const int ci = k / (K / C);
    const __global float *Xc = X + xoff + ci * H * W;
    const __global float *Wk = Wt + woff + k * kh * kw;
    float acc = 0.0f;

    if (ox >= Wo || oy >= Ho)
        return;
    for (int ky = 0; ky < kh; ky++) {
        const int iy = oy * sh - ph + ky * dh;

        if (iy < 0 || iy >= H)
            continue;
        for (int kx = 0; kx < kw; kx++) {
            const int ix = ox * sw - pw + kx * dw;

            if (ix >= 0 && ix < W)
                acc = mad(Wk[ky * kw + kx], Xc[iy * W + ix], acc);
        }
    }
    {
        const int o = k * Ho * Wo + oy * Wo + ox;
        float v = epilogue(acc, Wt, boff, k, act);

        if (roff >= 0)
            v += Y[roff + o];
        Y[yoff + o] = v;
    }
}

/* Transposed convolution (groups 1, no dilation), weights [C, K, kh, kw].
 * NDRange: (Wo, Ho, K). */
__kernel void convt(__global const float *X, const int xoff, const int C,
                    const int H, const int W, __global const float *Wt,
                    const int woff, const int boff, __global float *Y,
                    const int yoff, const int K, const int Ho, const int Wo,
                    const int kh, const int kw, const int sh, const int sw,
                    const int ph, const int pw)
{
    const int ox = get_global_id(0), oy = get_global_id(1),
              k = get_global_id(2);
    float acc = boff >= 0 ? Wt[boff + k] : 0.0f;

    if (ox >= Wo || oy >= Ho)
        return;
    for (int ky = 0; ky < kh; ky++) {
        const int ty = oy + ph - ky;
        int iy;

        if (ty < 0 || ty % sh)
            continue;
        iy = ty / sh;
        if (iy >= H)
            continue;
        for (int kx = 0; kx < kw; kx++) {
            const int tx = ox + pw - kx;
            int ix;

            if (tx < 0 || tx % sw)
                continue;
            ix = tx / sw;
            if (ix >= W)
                continue;
            for (int c = 0; c < C; c++)
                acc = mad(X[xoff + (c * H + iy) * W + ix],
                          Wt[woff + ((c * K + k) * kh + ky) * kw + kx], acc);
        }
    }
    Y[yoff + (k * Ho + oy) * Wo + ox] = acc;
}

/* ------------------------------------------------------------------------
 * Data movement and element-wise operations. */

/* y[i] = a * x[i] over a rank-4 strided view; destination strided too. */
__kernel void copy4d(__global const float *X, const int xoff, const int4 shp,
                     const int4 xs, __global float *Y, const int yoff,
                     const int4 ys, const float a)
{
    const int i = get_global_id(0);
    const int n = shp.x * shp.y * shp.z * shp.w;
    int i0, i1, i2, i3, r;

    if (i >= n)
        return;
    i3 = i % shp.w;
    r = i / shp.w;
    i2 = r % shp.z;
    r /= shp.z;
    i1 = r % shp.y;
    i0 = r / shp.y;
    Y[yoff + i0 * ys.x + i1 * ys.y + i2 * ys.z + i3 * ys.w] =
        a * X[xoff + i0 * xs.x + i1 * xs.y + i2 * xs.z + i3 * xs.w];
}

__kernel void unary(__global const float *X, const int xoff,
                    __global float *Y, const int yoff, const int n,
                    const int f, const float a, const float b, const float lo,
                    const float hi)
{
    const int i = get_global_id(0);
    float v;

    if (i >= n)
        return;
    v = mad(a, X[xoff + i], b);
    if (f == UN_SILU)
        v = silu(v);
    else if (f == UN_SIGMOID)
        v = 1.0f / (1.0f + exp(-v));
    else if (f == UN_EXP)
        v = exp(v);
    Y[yoff + i] = clamp(v, lo, hi);
}

/* Broadcasting add (f = 0) or multiply (f = 1), dense rank-4 output. */
__kernel void binary4d(__global const float *A, const int aoff,
                       const int4 as, __global const float *B,
                       const int boff, const int4 bs, __global float *Y,
                       const int yoff, const int4 shp, const int f)
{
    const int i = get_global_id(0);
    const int n = shp.x * shp.y * shp.z * shp.w;
    int i0, i1, i2, i3, r;
    float p, q;

    if (i >= n)
        return;
    i3 = i % shp.w;
    r = i / shp.w;
    i2 = r % shp.z;
    r /= shp.z;
    i1 = r % shp.y;
    i0 = r / shp.y;
    p = A[aoff + i0 * as.x + i1 * as.y + i2 * as.z + i3 * as.w];
    q = B[boff + i0 * bs.x + i1 * bs.y + i2 * bs.z + i3 * bs.w];
    Y[yoff + i] = f ? p * q : p + q;
}

/* Softmax of rows of length L: one 64-item work-group per row (GPU). */
__kernel __attribute__((reqd_work_group_size(64, 1, 1))) void
softmax_rows(__global const float *X, const int xoff, __global float *Y,
             const int yoff, const int L)
{
    __local float red[64];
    const int row = get_group_id(0), t = get_local_id(0);
    const __global float *x = X + xoff + row * L;
    __global float *y = Y + yoff + row * L;
    float m = -INFINITY, s = 0.0f;
    int i;

    for (i = t; i < L; i += 64)
        m = fmax(m, x[i]);
    red[t] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (i = 32; i > 0; i >>= 1) {
        if (t < i)
            red[t] = fmax(red[t], red[t + i]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    m = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (i = t; i < L; i += 64)
        s += exp(x[i] - m);
    red[t] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (i = 32; i > 0; i >>= 1) {
        if (t < i)
            red[t] += red[t + i];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    s = 1.0f / red[0];
    for (i = t; i < L; i += 64)
        y[i] = exp(x[i] - m) * s;
}

/* Same, one work-item per row (CPU). */
__kernel void softmax_rows_cpu(__global const float *X, const int xoff,
                               __global float *Y, const int yoff, const int L,
                               const int rows)
{
    const int row = get_global_id(0);
    const __global float *x = X + xoff + row * L;
    __global float *y = Y + yoff + row * L;
    float m = -INFINITY, s = 0.0f;
    int i;

    if (row >= rows)
        return;
    for (i = 0; i < L; i++)
        m = fmax(m, x[i]);
    for (i = 0; i < L; i++) {
        const float e = exp(x[i] - m);

        y[i] = e;
        s += e;
    }
    s = 1.0f / s;
    for (i = 0; i < L; i++)
        y[i] *= s;
}

/* NDRange: (Wo, Ho, C). */
__kernel void maxpool(__global const float *X, const int xoff, const int H,
                      const int W, __global float *Y, const int yoff,
                      const int Ho, const int Wo, const int kh, const int kw,
                      const int sh, const int sw, const int ph, const int pw)
{
    const int ox = get_global_id(0), oy = get_global_id(1),
              c = get_global_id(2);
    const __global float *x = X + xoff + c * H * W;
    float m = -INFINITY;

    if (ox >= Wo || oy >= Ho)
        return;
    for (int ky = 0; ky < kh; ky++) {
        const int iy = oy * sh - ph + ky;

        if (iy < 0 || iy >= H)
            continue;
        for (int kx = 0; kx < kw; kx++) {
            const int ix = ox * sw - pw + kx;

            if (ix >= 0 && ix < W)
                m = fmax(m, x[iy * W + ix]);
        }
    }
    Y[yoff + (c * Ho + oy) * Wo + ox] = m;
}

/* Nearest upsampling, PyTorch convention src = floor(dst * in / out).
 * NDRange: (Wo, Ho, C). */
__kernel void upnear(__global const float *X, const int xoff, const int H,
                     const int W, __global float *Y, const int yoff,
                     const int Ho, const int Wo)
{
    const int ox = get_global_id(0), oy = get_global_id(1),
              c = get_global_id(2);
    int iy, ix;

    if (ox >= Wo || oy >= Ho)
        return;
    iy = min((int)floor(oy * ((float)H / Ho)), H - 1);
    ix = min((int)floor(ox * ((float)W / Wo)), W - 1);
    Y[yoff + (c * Ho + oy) * Wo + ox] = X[xoff + (c * H + iy) * W + ix];
}

/* Source coordinate of bilinear resampling, PyTorch conventions. */
inline float src_coord(int o, int in, int out, int ac)
{
    float s;

    if (ac)
        return out > 1 ? o * (float)(in - 1) / (out - 1) : 0.0f;
    s = (o + 0.5f) * ((float)in / out) - 0.5f;
    return s < 0.0f ? 0.0f : s;
}

inline float bilerp(const __global float *x, int H, int W, float sy, float sx)
{
    const int y0 = min((int)sy, H - 1), x0 = min((int)sx, W - 1);
    const int y1 = min(y0 + 1, H - 1), x1 = min(x0 + 1, W - 1);
    const float fy = sy - y0, fx = sx - x0;
    const float a = x[y0 * W + x0], b = x[y0 * W + x1];
    const float c = x[y1 * W + x0], d = x[y1 * W + x1];

    return (1.0f - fy) * ((1.0f - fx) * a + fx * b) +
           fy * ((1.0f - fx) * c + fx * d);
}

/* Bilinear resampling of whole planes. NDRange: (Wo, Ho, C). */
__kernel void bilinear(__global const float *X, const int xoff, const int H,
                       const int W, __global float *Y, const int yoff,
                       const int Ho, const int Wo, const int ac)
{
    const int ox = get_global_id(0), oy = get_global_id(1),
              c = get_global_id(2);

    if (ox >= Wo || oy >= Ho)
        return;
    Y[yoff + (c * Ho + oy) * Wo + ox] =
        bilerp(X + xoff + c * H * W, H, W, src_coord(oy, H, Ho, ac),
               src_coord(ox, W, Wo, ac));
}

/* Global average pooling. NDRange: (C). */
__kernel void gap(__global const float *X, const int xoff, __global float *Y,
                  const int yoff, const int C, const int HW)
{
    const int c = get_global_id(0);
    float s = 0.0f;

    if (c >= C)
        return;
    for (int i = 0; i < HW; i++)
        s += X[xoff + c * HW + i];
    Y[yoff + c] = s / HW;
}

/* Batched matrix product over strided operands (attention):
 * Y[b0, b1, m, n] = alpha * sum_k A[b0, b1, m, k] B[b0, b1, k, n].
 * GPU version: 16 x 16 tiles in local memory. NDRange:
 * (ceil(N / 16) * 16, ceil(M / 16) * 16, B0 * B1). */
__kernel __attribute__((reqd_work_group_size(16, 16, 1))) void
matmul(__global const float *A, const int aoff, const int4 as,
       __global const float *B, const int boff, const int4 bs,
       __global float *Y, const int yoff, const int M, const int N,
       const int K, const int B1, const float alpha)
{
    __local float At[16][17];
    __local float Bt[16][17];
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int n = get_global_id(0), m = get_global_id(1);
    const int b = get_global_id(2), b0 = b / B1, b1 = b % B1;
    const __global float *a = A + aoff + b0 * as.x + b1 * as.y;
    const __global float *bb = B + boff + b0 * bs.x + b1 * bs.y;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        const int ka = k0 + tx, kb = k0 + ty;

        At[ty][tx] = (m < M && ka < K) ? a[m * as.z + ka * as.w] : 0.0f;
        Bt[ty][tx] = (n < N && kb < K) ? bb[kb * bs.z + n * bs.w] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < 16; k++)
            acc = mad(At[ty][k], Bt[k][tx], acc);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (m < M && n < N)
        Y[yoff + (b * M + m) * N + n] = alpha * acc;
}

/* CPU version: one output per work-item. NDRange: (N, M, B0 * B1). */
__kernel void matmul_cpu(__global const float *A, const int aoff,
                         const int4 as, __global const float *B,
                         const int boff, const int4 bs, __global float *Y,
                         const int yoff, const int M, const int N,
                         const int K, const int B1, const float alpha)
{
    const int n = get_global_id(0), m = get_global_id(1);
    const int b = get_global_id(2), b0 = b / B1, b1 = b % B1;
    const __global float *a = A + aoff + b0 * as.x + b1 * as.y + m * as.z;
    const __global float *bb = B + boff + b0 * bs.x + b1 * bs.y + n * bs.w;
    float acc = 0.0f;

    if (m >= M || n >= N)
        return;
    for (int k = 0; k < K; k++)
        acc = mad(a[k * as.w], bb[k * bs.z], acc);
    Y[yoff + (b * M + m) * N + n] = alpha * acc;
}

/* ------------------------------------------------------------------------
 * Pre- and post-processing. */

/* Interleaved 8-bit RGB (already letterboxed to the input size) to planar
 * float in [0, 1]. NDRange: (W, H). */
__kernel void input_u8(__global const uchar *src, __global float *Y,
                       const int yoff, const int H, const int W)
{
    const int x = get_global_id(0), y = get_global_id(1);
    const int i = y * W + x;

    if (x >= W || y >= H)
        return;
    Y[yoff + i] = src[3 * i] * (1.0f / 255.0f);
    Y[yoff + H * W + i] = src[3 * i + 1] * (1.0f / 255.0f);
    Y[yoff + 2 * H * W + i] = src[3 * i + 2] * (1.0f / 255.0f);
}

/* Resample planes cropped to a window [top, top + ch) x [left, left + cw)
 * of the source to Ho x Wo, PyTorch bilinear conventions (the window is
 * treated as the whole input, as F.interpolate of a slice does).
 * NDRange: (Wo, Ho, C). */
__kernel void crop_resize(__global const float *X, const int xoff,
                          const int H, const int W, const int top,
                          const int left, const int ch, const int cw,
                          __global float *Y, const int yoff, const int Ho,
                          const int Wo, const int ac)
{
    const int ox = get_global_id(0), oy = get_global_id(1),
              c = get_global_id(2);
    const float sy = src_coord(oy, ch, Ho, ac), sx = src_coord(ox, cw, Wo, ac);
    const __global float *x = X + xoff + c * H * W + top * W + left;
    const int y0 = min((int)sy, ch - 1), x0 = min((int)sx, cw - 1);
    const int y1 = min(y0 + 1, ch - 1), x1 = min(x0 + 1, cw - 1);
    const float fy = sy - y0, fx = sx - x0;

    if (ox >= Wo || oy >= Ho)
        return;
    Y[yoff + (c * Ho + oy) * Wo + ox] =
        (1.0f - fy) * ((1.0f - fx) * x[y0 * W + x0] + fx * x[y0 * W + x1]) +
        fy * ((1.0f - fx) * x[y1 * W + x0] + fx * x[y1 * W + x1]);
}

/* Same resampling over nc class planes, keeping only the argmax class
 * (first maximum wins, as torch.max). NDRange: (Wo, Ho). */
__kernel void crop_resize_argmax(__global const float *X, const int xoff,
                                 const int H, const int W, const int top,
                                 const int left, const int ch, const int cw,
                                 __global uchar *Y, const int Ho,
                                 const int Wo, const int nc)
{
    const int ox = get_global_id(0), oy = get_global_id(1);
    const float sy = src_coord(oy, ch, Ho, 0), sx = src_coord(ox, cw, Wo, 0);
    const int y0 = min((int)sy, ch - 1), x0 = min((int)sx, cw - 1);
    const int y1 = min(y0 + 1, ch - 1), x1 = min(x0 + 1, cw - 1);
    const float fy = sy - y0, fx = sx - x0;
    const float w00 = (1.0f - fy) * (1.0f - fx), w01 = (1.0f - fy) * fx;
    const float w10 = fy * (1.0f - fx), w11 = fy * fx;
    const int i00 = (top + y0) * W + left + x0, i01 = (top + y0) * W + left + x1;
    const int i10 = (top + y1) * W + left + x0, i11 = (top + y1) * W + left + x1;
    float best = -INFINITY;
    int arg = 0;

    if (ox >= Wo || oy >= Ho)
        return;
    for (int c = 0; c < nc; c++) {
        const __global float *x = X + xoff + c * H * W;
        const float v = w00 * x[i00] + w01 * x[i01] + w10 * x[i10] +
                        w11 * x[i11];

        if (v > best) {
            best = v;
            arg = c;
        }
    }
    Y[oy * Wo + ox] = nc > 1 ? (uchar)arg : (uchar)(best > 0.0f);
}
