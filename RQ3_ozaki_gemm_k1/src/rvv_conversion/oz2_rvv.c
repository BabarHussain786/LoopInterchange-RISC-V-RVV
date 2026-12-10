/*
 * R6: RVV 1.0 versions of the four O(n^2) stages of Ozaki Scheme II
 * (shifts, conversion to residues, reduction mod m, CRT). They return the
 * same bits as the scalar stages of S4 (oz2_stages_scalar) for every input
 * the scalar stages accept; test_oz2_rvv.c checks this under QEMU at
 * VLEN = 128..1024 and on the K1.
 *
 * Why the results are the same:
 *  shifts    one vector lane per row (A) or per column (B); every lane adds
 *            its squares in the same order p = 0..len-1 as the scalar loop,
 *            with the same operations (|x| scaled by 2^-e0, then x*x and +,
 *            each rounded upward; no FMA). The maximum is order-free and
 *            exact. e0 and the final shift use the same scalar functions.
 *  residues  integer only: x = (-1)^sg M 2^E with an integer M < 2^53, so
 *            trunc(2^s x) = (-1)^sg trunc(M 2^(E+s)) and its residue is
 *            ((M >> -(E+s)) mod m) or ((M mod m)(2^(E+s) mod m) mod m).
 *            This is the exact value the scalar code computes in floating
 *            point and int64.
 *  reduce    the same value (acc + prod) mod m in [0, m) as the scalar code.
 *  crt_row   Garner digits, Horner in 32-bit words and centring use exact
 *            integer arithmetic, so the words are the same; the final
 *            rounding is oz2_mw_to_double_fast, which returns the same bits
 *            as the scalar oz2_mw_to_double (tested).
 *
 * Remainders without division (2026-12 revision). Vector integer division
 * is slow, so every "mod m" uses a precomputed reciprocal R = floor((2^w -
 * 1)/m) + 1 (w = 32 or 64) and q = mulhu(y, R), r = y - q m. This is exact:
 * R = 2^w/m + d with 0 <= d < 1, so y R / 2^w = y/m + e with
 * 0 <= e < y / 2^w, and the fractional part of y/m is at most 1 - 1/m;
 * hence floor(y R / 2^w) = floor(y/m) whenever y < 2^w / m. The ranges
 * used are y < 2^18 for w = 32 and y < 2^53 (residues) or y < 2^34 (reduce)
 * for w = 64, all far below 2^w / 256. test_oz2_rvv.c also checks every
 * modulus against division (V5).
 *
 * Precondition shared with the scalar code: |2^s x| < 2^1023 (always true
 * for the shifts of oz2_shifts; also for GEMMul8's shifts).
 *
 * Build: -march=rv64gcv (RVV intrinsics v1.0: GCC >= 14 or Clang >= 17),
 * with -ffp-contract=off -frounding-math like all of Ozaki-II GEMM.
 */
#include "oz2.h"

#include <fenv.h>
#include <math.h>
#include <pthread.h>
#include <riscv_vector.h>
#include <stdint.h>
#include <string.h>

#define CHUNK 256   /* lanes per strip; bounds the stack buffers below */

/* ------------------------------------------------- constant tables */
#define P2_MAX 1023
static uint16_t pow2_tab[OZ2_MAX_MODULI][P2_MAX + 1];   /* 2^e mod m_t */
static uint64_t rcp64[OZ2_MAX_MODULI];                   /* floor((2^64-1)/m) + 1 */
static uint32_t rcp32[OZ2_MAX_MODULI];                   /* floor((2^32-1)/m) + 1 */
static uint64_t red_off[OZ2_MAX_MODULI];                 /* m ceil(2^31/m): makes prod >= 0 */
static uint32_t garner_off[OZ2_MAX_MODULI];              /* m ceil(256/m): makes x - v_j > 0 */
static pthread_once_t tables_once = PTHREAD_ONCE_INIT;

static void build_tables(void)
{
    for (int t = 0; t < OZ2_MAX_MODULI; t++) {
        const uint32_t m = (uint32_t)oz2_moduli[t];
        uint32_t r = 1 % m;
        for (int e = 0; e <= P2_MAX; e++) {
            pow2_tab[t][e] = (uint16_t)r;
            r = (r * 2u) % m;
        }
        rcp64[t] = UINT64_MAX / m + 1;
        rcp32[t] = UINT32_MAX / m + 1;
        red_off[t] = (uint64_t)m * ((UINT64_C(1) << 31) / m + 1);
        garner_off[t] = m * ((256u + m - 1) / m);
    }
}

static void tables_init(void)
{
    pthread_once(&tables_once, build_tables);
}

/* ------------------------------------------------------------ shifts */
static void shifts_range_rvv(int rows, int cols, const double *X, int rowwise, int nmod, int32_t *shift,
                             int first, int last)
{
    const double Q = oz2_bound(nmod);
    const int old = fegetround();
    fesetround(FE_UPWARD);   /* the vector unit uses the dynamic rounding mode (frm) of this thread */
    const long len = rowwise ? cols : rows;
    /* lane i is x_i = row i (rowwise) or column i: element p of lane i at
     * X[i*lane_inc + p*elem_inc] */
    const long lane_inc = rowwise ? cols : 1;
    const long elem_inc = rowwise ? 1 : cols;
    double amax[CHUNK], f1[CHUNK], f2[CHUNK], v[CHUNK];
    int e0[CHUNK];
    for (int i0 = first; i0 < last;) {
        const size_t vl = __riscv_vsetvl_e64m2((size_t)(last - i0 < CHUNK ? last - i0 : CHUNK));
        const double *base = X + (size_t)i0 * lane_inc;
        const ptrdiff_t stride = (ptrdiff_t)(lane_inc * (long)sizeof(double));
        /* maximum of |x| per lane */
        vfloat64m2_t mx = __riscv_vfmv_v_f_f64m2(0.0, vl);
        for (long p = 0; p < len; p++) {
            const double *q = base + p * elem_inc;
            vfloat64m2_t x = lane_inc == 1 ? __riscv_vle64_v_f64m2(q, vl)
                                           : __riscv_vlse64_v_f64m2(q, stride, vl);
            mx = __riscv_vfmax_vv_f64m2(mx, __riscv_vfabs_v_f64m2(x, vl), vl);
        }
        __riscv_vse64_v_f64m2(amax, mx, vl);
        /* scale 2^-e0 as f1 * f2, both exact powers of two:
         * normal amax (e0 >= -1022): f1 = 2^-e0, f2 = 1, one rounding as ldexp;
         * subnormal amax: f1 = 2^1023, f2 = 2^(-e0-1023), both products exact */
        for (size_t l = 0; l < vl; l++) {
            if (amax[l] == 0) {
                e0[l] = 0; f1[l] = 0; f2[l] = 0;
                continue;
            }
            e0[l] = ilogb(amax[l]);
            if (e0[l] >= -1022) {
                f1[l] = ldexp(1.0, -e0[l]);
                f2[l] = 1.0;
            } else {
                f1[l] = 0x1p1023;
                f2[l] = ldexp(1.0, -e0[l] - 1023);
            }
        }
        const vfloat64m2_t vf1 = __riscv_vle64_v_f64m2(f1, vl);
        const vfloat64m2_t vf2 = __riscv_vle64_v_f64m2(f2, vl);
        vfloat64m2_t s = __riscv_vfmv_v_f_f64m2(0.0, vl);
        for (long p = 0; p < len; p++) {
            const double *q = base + p * elem_inc;
            vfloat64m2_t x = lane_inc == 1 ? __riscv_vle64_v_f64m2(q, vl)
                                           : __riscv_vlse64_v_f64m2(q, stride, vl);
            vfloat64m2_t a = __riscv_vfmul_vv_f64m2(__riscv_vfabs_v_f64m2(x, vl), vf1, vl);
            a = __riscv_vfmul_vv_f64m2(a, vf2, vl);
            s = __riscv_vfadd_vv_f64m2(s, __riscv_vfmul_vv_f64m2(a, a, vl), vl);
        }
        __riscv_vse64_v_f64m2(v, s, vl);
        for (size_t l = 0; l < vl; l++)
            shift[i0 + (int)l] = amax[l] == 0 ? 0 : oz2_largest_shift(v[l], Q) - e0[l];
        i0 += (int)vl;
    }
    fesetround(old);
}

static void shifts_rvv(int rows, int cols, const double *X, int rowwise, int nmod, int32_t *shift)
{
    shifts_range_rvv(rows, cols, X, rowwise, nmod, shift, 0, rowwise ? rows : cols);
}

/* ---------------------------------------------------------- residues */
/* y mod m for y < 2^53 (exact, see the header) */
static inline vuint64m2_t mod64(vuint64m2_t y, int t, size_t vl)
{
    const vuint64m2_t q = __riscv_vmulhu_vx_u64m2(y, rcp64[t], vl);
    return __riscv_vnmsac_vx_u64m2(y, (uint64_t)oz2_moduli[t], q, vl);   /* y - m q */
}

/* residues of vl elements whose bits are in u, shifts in vs; plane t of the
 * output starts at out + t*plane (vl contiguous bytes) */
static void residues_lanes(vuint64m2_t u, vint64m2_t vs, size_t vl, int nmod, int8_t *out, size_t plane)
{
    const vuint64m2_t ebits = __riscv_vand_vx_u64m2(__riscv_vsrl_vx_u64m2(u, 52, vl), 0x7ff, vl);
    vuint64m2_t M = __riscv_vand_vx_u64m2(u, (1ull << 52) - 1, vl);
    const vbool32_t normal = __riscv_vmsne_vx_u64m2_b32(ebits, 0, vl);
    M = __riscv_vor_vx_u64m2_mu(normal, M, M, 1ull << 52, vl);
    /* E = ebits - 1075 (normal), -1074 (subnormal or zero) */
    vint64m2_t E = __riscv_vsub_vx_i64m2(__riscv_vreinterpret_v_u64m2_i64m2(ebits), 1075, vl);
    E = __riscv_vmerge_vxm_i64m2(E, -1074, __riscv_vmnot_m_b32(normal, vl), vl);
    const vint64m2_t sh = __riscv_vadd_vv_i64m2(E, vs, vl);     /* trunc(M 2^sh) */
    const vbool32_t neg = __riscv_vmsne_vx_u64m2_b32(__riscv_vsrl_vx_u64m2(u, 63, vl), 0, vl);
    /* right shift by min(-sh, 63) when sh < 0 (M < 2^53: >= 53 gives 0) */
    vint64m2_t rs = __riscv_vneg_v_i64m2(sh, vl);
    rs = __riscv_vmax_vx_i64m2(rs, 0, vl);
    rs = __riscv_vmin_vx_i64m2(rs, 63, vl);
    const vuint64m2_t q = __riscv_vsrl_vv_u64m2(M, __riscv_vreinterpret_v_i64m2_u64m2(rs), vl);
    /* left exponent max(sh, 0), index into the table of 2^e mod m */
    vint64m2_t ls = __riscv_vmax_vx_i64m2(sh, 0, vl);
    ls = __riscv_vmin_vx_i64m2(ls, P2_MAX, vl);
    const vuint64m2_t off = __riscv_vsll_vx_u64m2(__riscv_vreinterpret_v_i64m2_u64m2(ls), 1, vl);
    for (int t = 0; t < nmod; t++) {
        const uint64_t m = (uint64_t)oz2_moduli[t];
        const vuint16mf2_t p2 = __riscv_vluxei64_v_u16mf2(pow2_tab[t], off, vl);
        vuint64m2_t r = mod64(q, t, vl);                                  /* q < 2^53 */
        r = __riscv_vmul_vv_u64m2(r, __riscv_vzext_vf4_u64m2(p2, vl), vl);  /* < 2^16 */
        r = mod64(r, t, vl);                                              /* |t| mod m */
        /* t < 0 and r != 0: m - r */
        const vbool32_t flip = __riscv_vmand_mm_b32(neg, __riscv_vmsne_vx_u64m2_b32(r, 0, vl), vl);
        r = __riscv_vrsub_vx_u64m2_mu(flip, r, r, m, vl);          /* t mod m in [0, m) */
        vint64m2_t c = __riscv_vreinterpret_v_u64m2_i64m2(r);
        /* centre: 2r >= m -> r - m */
        const vbool32_t hi = __riscv_vmsgeu_vx_u64m2_b32(__riscv_vsll_vx_u64m2(r, 1, vl), m, vl);
        c = __riscv_vsub_vx_i64m2_mu(hi, c, c, (int64_t)m, vl);
        const vint32m1_t c32 = __riscv_vncvt_x_x_w_i32m1(c, vl);
        const vint16mf2_t c16 = __riscv_vncvt_x_x_w_i16mf2(c32, vl);
        const vint8mf4_t c8 = __riscv_vncvt_x_x_w_i8mf4(c16, vl);
        __riscv_vse8_v_i8mf4(out + (size_t)t * plane, c8, vl);
    }
}

static void residues_rvv(const double *X, int rows, int cols, const int32_t *shift, int per_row,
                         int nmod, int8_t *out, size_t plane)
{
    tables_init();
    for (int i = 0; i < rows; i++)
        for (int j0 = 0; j0 < cols;) {
            const size_t vl = __riscv_vsetvl_e64m2((size_t)(cols - j0));
            const size_t e = (size_t)i * cols + j0;
            const vint64m2_t vs =
                per_row ? __riscv_vmv_v_x_i64m2(shift[i], vl)
                        : __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(shift + j0, vl), vl);
            const vuint64m2_t u = __riscv_vle64_v_u64m2((const uint64_t *)(const void *)(X + e), vl);
            residues_lanes(u, vs, vl, nmod, out + e, plane);
            j0 += (int)vl;
        }
}

/* transposed: lanes are rows i0.. of one column j (strided loads, contiguous
 * stores of out[t*plane + j*ld_out + i]); per-row shifts */
static void residues_t_rvv(const double *X, int rows, int cols, const int32_t *shift, int nmod,
                           int8_t *out, size_t plane, int ld_out)
{
    tables_init();
    const ptrdiff_t stride = (ptrdiff_t)((size_t)cols * sizeof(double));
    for (int i0 = 0; i0 < rows;) {
        const size_t vl = __riscv_vsetvl_e64m2((size_t)(rows - i0));
        const vint64m2_t vs = __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(shift + i0, vl), vl);
        for (int j = 0; j < cols; j++) {
            const vuint64m2_t u = __riscv_vlse64_v_u64m2(
                (const uint64_t *)(const void *)(X + (size_t)i0 * cols + j), stride, vl);
            residues_lanes(u, vs, vl, nmod, out + (size_t)j * ld_out + i0, plane);
        }
        i0 += (int)vl;
    }
}

/* ------------------------------------------------------------ reduce */
static int modulus_index(int32_t m)
{
    for (int t = 0; t < OZ2_MAX_MODULI; t++)
        if (oz2_moduli[t] == m)
            return t;
    return -1;
}

/* acc = (acc + prod) mod m in [0, m); acc in [0, m), |prod| < 2^31 */
static void reduce_rvv(int32_t *acc, const int32_t *prod, size_t len, int32_t m)
{
    tables_init();
    const int t = modulus_index(m);
    if (t < 0) {   /* not one of the moduli: the division form (same values) */
        for (size_t e = 0; e < len;) {
            const size_t vl = __riscv_vsetvl_e32m4(len - e);
            const vint32m4_t a = __riscv_vle32_v_i32m4(acc + e, vl);
            const vint32m4_t b = __riscv_vrem_vx_i32m4(__riscv_vle32_v_i32m4(prod + e, vl), m, vl);
            vint32m4_t r = __riscv_vrem_vx_i32m4(__riscv_vadd_vv_i32m4(a, b, vl), m, vl);
            r = __riscv_vadd_vx_i32m4_mu(__riscv_vmslt_vx_i32m4_b8(r, 0, vl), r, r, m, vl);
            __riscv_vse32_v_i32m4(acc + e, r, vl);
            e += vl;
        }
        return;
    }
    const uint64_t R = rcp64[t], off = red_off[t];
    for (size_t e = 0; e < len;) {
        const size_t vl = __riscv_vsetvl_e32m4(len - e);
        /* y = prod + m ceil(2^31/m) in [0, 2^32 + m), y mod m = prod mod m */
        const vint64m8_t p64 = __riscv_vsext_vf2_i64m8(__riscv_vle32_v_i32m4(prod + e, vl), vl);
        const vuint64m8_t y = __riscv_vadd_vx_u64m8(__riscv_vreinterpret_v_i64m8_u64m8(p64), off, vl);
        const vuint64m8_t q = __riscv_vmulhu_vx_u64m8(y, R, vl);
        const vuint64m8_t r64 = __riscv_vnmsac_vx_u64m8(y, (uint64_t)m, q, vl);   /* [0, m) */
        const vuint32m4_t r = __riscv_vncvt_x_x_w_u32m4(r64, vl);
        vuint32m4_t s = __riscv_vadd_vv_u32m4(
            __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vle32_v_i32m4(acc + e, vl)), r, vl);  /* [0, 2m) */
        s = __riscv_vsub_vx_u32m4_mu(__riscv_vmsgeu_vx_u32m4_b8(s, (uint32_t)m, vl), s, s, (uint32_t)m, vl);
        __riscv_vse32_v_i32m4(acc + e, __riscv_vreinterpret_v_u32m4_i32m4(s), vl);
        e += vl;
    }
}

/* --------------------------------------------------------------- CRT */
#define NW OZ2_WORDS

/* w = w * f + add over the nw word vectors (stored in wbuf[i*CHUNK]) */
static void mul_small_v(uint32_t *wbuf, int nw, uint32_t f, vuint32m1_t add, size_t vl)
{
    vuint64m2_t carry = __riscv_vzext_vf2_u64m2(add, vl);
    for (int i = 0; i < nw; i++) {
        const vuint32m1_t w = __riscv_vle32_v_u32m1(wbuf + i * CHUNK, vl);
        const vuint64m2_t x = __riscv_vadd_vv_u64m2(__riscv_vwmulu_vx_u64m2(w, f, vl), carry, vl);
        __riscv_vse32_v_u32m1(wbuf + i * CHUNK, __riscv_vnsrl_wx_u32m1(x, 0, vl), vl);
        carry = __riscv_vzext_vf2_u64m2(__riscv_vnsrl_wx_u32m1(x, 32, vl), vl);
    }
}

/* the centred magnitudes of one strip: mag[i*CHUNK + l] (nw words), sign[l] */
static void crt_strip(const int32_t *res, size_t plane, int nmod, int nw, const uint32_t *P,
                      const uint32_t *half, size_t vl, int32_t *vd, uint32_t *wbuf, uint32_t *mag,
                      int8_t *sign)
{
    /* Garner: v_t = (((c_t - v_0) inv_0t - v_1) inv_1t - ...) mod m_t, without division:
     * d = x + m ceil(256/m) - v_j > 0, y = d inv < 2^18, y mod m by the reciprocal */
    for (int t = 0; t < nmod; t++) {
        const uint32_t m = (uint32_t)oz2_moduli[t];
        const uint32_t R = rcp32[t], off = garner_off[t];
        vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vle32_v_i32m1(res + (size_t)t * plane, vl));
        for (int j = 0; j < t; j++) {
            const vuint32m1_t vj = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vle32_v_i32m1(vd + j * CHUNK, vl));
            const vuint32m1_t d = __riscv_vsub_vv_u32m1(__riscv_vadd_vx_u32m1(x, off, vl), vj, vl);
            const vuint32m1_t y = __riscv_vmul_vx_u32m1(d, (uint32_t)oz2_crt_inverse(j, t), vl);
            const vuint32m1_t q = __riscv_vmulhu_vx_u32m1(y, R, vl);
            x = __riscv_vnmsac_vx_u32m1(y, m, q, vl);   /* y - m q in [0, m) */
        }
        __riscv_vse32_v_i32m1(vd + t * CHUNK, __riscv_vreinterpret_v_u32m1_i32m1(x), vl);
    }
    /* Horner: X = v_0 + m_0 (v_1 + m_1 (... + m_{n-2} v_{n-1})) */
    memset(wbuf, 0, sizeof(uint32_t) * (size_t)nw * CHUNK);
    __riscv_vse32_v_u32m1(wbuf, __riscv_vle32_v_u32m1((const uint32_t *)(vd + (nmod - 1) * CHUNK), vl), vl);
    for (int t = nmod - 2; t >= 0; t--)
        mul_small_v(wbuf, nw, (uint32_t)oz2_moduli[t],
                    __riscv_vle32_v_u32m1((const uint32_t *)(vd + t * CHUNK), vl), vl);
    /* centre: X < P/2 stays (+), else P - X (-); X = 0 gives +0.0 */
    vbool32_t lt = __riscv_vmclr_m_b32(vl), eq = __riscv_vmset_m_b32(vl);
    vbool32_t nz = __riscv_vmclr_m_b32(vl);
    for (int i = nw - 1; i >= 0; i--) {
        const vuint32m1_t w = __riscv_vle32_v_u32m1(wbuf + i * CHUNK, vl);
        lt = __riscv_vmor_mm_b32(lt, __riscv_vmand_mm_b32(eq, __riscv_vmsltu_vx_u32m1_b32(w, half[i], vl), vl), vl);
        eq = __riscv_vmand_mm_b32(eq, __riscv_vmseq_vx_u32m1_b32(w, half[i], vl), vl);
        nz = __riscv_vmor_mm_b32(nz, __riscv_vmsne_vx_u32m1_b32(w, 0, vl), vl);
    }
    vuint64m2_t borrow = __riscv_vmv_v_x_u64m2(0, vl);
    for (int i = 0; i < nw; i++) {
        const vuint32m1_t w = __riscv_vle32_v_u32m1(wbuf + i * CHUNK, vl);
        /* d = P_i - w_i - borrow in 64 bits; borrow = d < 0 */
        const vuint64m2_t d = __riscv_vsub_vv_u64m2(
            __riscv_vrsub_vx_u64m2(__riscv_vzext_vf2_u64m2(w, vl), (uint64_t)P[i], vl), borrow, vl);
        borrow = __riscv_vsrl_vx_u64m2(d, 63, vl);
        const vuint32m1_t dl = __riscv_vnsrl_wx_u32m1(d, 0, vl);
        __riscv_vse32_v_u32m1(mag + i * CHUNK, __riscv_vmerge_vvm_u32m1(dl, w, lt, vl), vl);
    }
    /* sign: 0 (X = 0), +1 (lt), -1 */
    int8_t s_lt[CHUNK], s_nz[CHUNK];
    __riscv_vse8_v_i8mf4(s_lt, __riscv_vmerge_vxm_i8mf4(__riscv_vmv_v_x_i8mf4(0, vl), 1, lt, vl), vl);
    __riscv_vse8_v_i8mf4(s_nz, __riscv_vmerge_vxm_i8mf4(__riscv_vmv_v_x_i8mf4(0, vl), 1, nz, vl), vl);
    for (size_t l = 0; l < vl; l++)
        sign[l] = (int8_t)(s_nz[l] ? (s_lt[l] ? 1 : -1) : 0);
}

static void crt_rows_rvv(const int32_t *res, size_t plane, int nmod, int n, int32_t si, const int32_t *sB,
                         double *out, double *lo)
{
    tables_init();
    const uint32_t *P = oz2_P_words(nmod);
    const int nw = oz2_words(nmod);
    uint32_t half[NW];
    for (int i = 0; i < NW; i++)
        half[i] = (P[i] >> 1) | (i + 1 < NW ? P[i + 1] << 31 : 0);
    int32_t vd[OZ2_MAX_MODULI * CHUNK];   /* Garner digits */
    uint32_t wbuf[NW * CHUNK], mag[NW * CHUNK];
    int8_t sign[CHUNK];
    for (int j0 = 0; j0 < n;) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j0 < CHUNK ? n - j0 : CHUNK));
        crt_strip(res + j0, plane, nmod, nw, P, half, vl, vd, wbuf, mag, sign);
        /* final rounding with the scaling */
        for (size_t l = 0; l < vl; l++) {
            uint32_t w[NW] = {0};
            for (int i = 0; i < nw; i++)
                w[i] = mag[i * CHUNK + l];
            const int j = j0 + (int)l;
            if (lo) {
                if (sign[l] == 0) {
                    out[j] = 0.0;
                    lo[j] = 0.0;
                } else {
                    oz2_mw_to_dd(w, sign[l], -(si + sB[j]), &out[j], &lo[j]);
                }
            } else {
                out[j] = sign[l] == 0 ? 0.0 : oz2_mw_to_double_fast(w, sign[l], -(si + sB[j]));
            }
        }
        j0 += (int)vl;
    }
}

static void crt_row_rvv(const int32_t *res, size_t plane, int nmod, int n, int32_t si,
                        const int32_t *sB, double *out)
{
    crt_rows_rvv(res, plane, nmod, n, si, sB, out, NULL);
}

static void crt_row_dd_rvv(const int32_t *res, size_t plane, int nmod, int n, int32_t si,
                           const int32_t *sB, double *hi, double *lo)
{
    crt_rows_rvv(res, plane, nmod, n, si, sB, hi, lo);
}

const oz2_stages oz2_stages_rvv = {"rvv", shifts_rvv, residues_rvv, reduce_rvv, crt_row_rvv,
                                   shifts_range_rvv, residues_t_rvv, crt_row_dd_rvv};
