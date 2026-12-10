/*
 * The RVV stages as they were before the 2026-12 revision (division-based
 * remainders, bit-by-bit final rounding), kept unchanged as the stage set
 * "rvv_v1" so that a campaign can time the old stages in the same binary
 * (exp05: before/after). Same bits as oz2_stages_rvv and the scalar stages.
 * Built for up to 20 moduli (6 words); for more moduli the CRT is delegated
 * to the current RVV stages.
 *
 * Original description:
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
 *  reduce    the same int32 operations (RVV vrem has C's sign rule).
 *  crt_row   Garner digits, Horner in 32-bit words and centring use exact
 *            integer arithmetic, so the words are the same; the final
 *            rounding is the scalar oz2_mw_to_double.
 * Precondition shared with the scalar code: |2^s x| < 2^1023 (always true
 * for the shifts of oz2_shifts; also for GEMMul8's shifts).
 *
 * Build: -march=rv64gcv (RVV intrinsics v1.0: GCC >= 14 or Clang >= 17),
 * with -ffp-contract=off -frounding-math like all of Ozaki-II GEMM.
 */
#include "oz2.h"

#include <fenv.h>
#include <math.h>
#include <riscv_vector.h>
#include <stdint.h>
#include <string.h>

#define CHUNK 256   /* lanes per strip; bounds the stack buffers below */

/* ------------------------------------------------------------ shifts */
static void shifts_rvv(int rows, int cols, const double *X, int rowwise, int nmod, int32_t *shift)
{
    const double Q = oz2_bound(nmod);
    const int old = fegetround();
    fesetround(FE_UPWARD);   /* the vector unit uses the dynamic rounding mode (frm) */
    const int count = rowwise ? rows : cols;
    const long len = rowwise ? cols : rows;
    /* lane i is x_i = row i (rowwise) or column i: element p of lane i at
     * X[i*lane_inc + p*elem_inc] */
    const long lane_inc = rowwise ? cols : 1;
    const long elem_inc = rowwise ? 1 : cols;
    double amax[CHUNK], f1[CHUNK], f2[CHUNK], v[CHUNK];
    int e0[CHUNK];
    for (int i0 = 0; i0 < count;) {
        const size_t vl = __riscv_vsetvl_e64m2((size_t)(count - i0 < CHUNK ? count - i0 : CHUNK));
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

/* ---------------------------------------------------------- residues */
#define P2_MAX 1023
static uint16_t pow2_tab[OZ2_MAX_MODULI][P2_MAX + 1];   /* 2^e mod m_t */
static int pow2_ready;

static void pow2_init(void)
{
    if (pow2_ready)
        return;
    for (int t = 0; t < OZ2_MAX_MODULI; t++) {
        uint32_t r = 1 % (uint32_t)oz2_moduli[t];
        for (int e = 0; e <= P2_MAX; e++) {
            pow2_tab[t][e] = (uint16_t)r;
            r = (r * 2u) % (uint32_t)oz2_moduli[t];
        }
    }
    pow2_ready = 1;
}

/* one strip of vl elements x[0..vl) with shifts given as a vector */
static void residues_strip(const double *x, vint64m2_t vs, size_t vl, int nmod, int8_t *out,
                           size_t plane)
{
    const vuint64m2_t u = __riscv_vle64_v_u64m2((const uint64_t *)(const void *)x, vl);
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
        vuint64m2_t r = __riscv_vremu_vx_u64m2(q, m, vl);
        r = __riscv_vmul_vv_u64m2(r, __riscv_vzext_vf4_u64m2(p2, vl), vl);
        r = __riscv_vremu_vx_u64m2(r, m, vl);                      /* |t| mod m */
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
    pow2_init();
    for (int i = 0; i < rows; i++)
        for (int j0 = 0; j0 < cols;) {
            const size_t vl = __riscv_vsetvl_e64m2((size_t)(cols - j0));
            const size_t e = (size_t)i * cols + j0;
            const vint64m2_t vs =
                per_row ? __riscv_vmv_v_x_i64m2(shift[i], vl)
                        : __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(shift + j0, vl), vl);
            residues_strip(X + e, vs, vl, nmod, out + e, plane);
            j0 += (int)vl;
        }
}

/* ------------------------------------------------------------ reduce */
static void reduce_rvv(int32_t *acc, const int32_t *prod, size_t len, int32_t m)
{
    for (size_t e = 0; e < len;) {
        const size_t vl = __riscv_vsetvl_e32m4(len - e);
        const vint32m4_t a = __riscv_vle32_v_i32m4(acc + e, vl);
        const vint32m4_t b = __riscv_vrem_vx_i32m4(__riscv_vle32_v_i32m4(prod + e, vl), m, vl);
        vint32m4_t r = __riscv_vrem_vx_i32m4(__riscv_vadd_vv_i32m4(a, b, vl), m, vl);
        r = __riscv_vadd_vx_i32m4_mu(__riscv_vmslt_vx_i32m4_b8(r, 0, vl), r, r, m, vl);
        __riscv_vse32_v_i32m4(acc + e, r, vl);
        e += vl;
    }
}

/* --------------------------------------------------------------- CRT */
#define NW 6

/* w = w * f + add over the NW word vectors (stored in wbuf[i*CHUNK]) */
static void mul_small_v(uint32_t *wbuf, uint32_t f, vuint32m1_t add, size_t vl)
{
    vuint64m2_t carry = __riscv_vzext_vf2_u64m2(add, vl);
    for (int i = 0; i < NW; i++) {
        const vuint32m1_t w = __riscv_vle32_v_u32m1(wbuf + i * CHUNK, vl);
        const vuint64m2_t x = __riscv_vadd_vv_u64m2(__riscv_vwmulu_vx_u64m2(w, f, vl), carry, vl);
        __riscv_vse32_v_u32m1(wbuf + i * CHUNK, __riscv_vnsrl_wx_u32m1(x, 0, vl), vl);
        carry = __riscv_vzext_vf2_u64m2(__riscv_vnsrl_wx_u32m1(x, 32, vl), vl);
    }
}

extern const oz2_stages oz2_stages_rvv;

static void crt_row_rvv(const int32_t *res, size_t plane, int nmod, int n, int32_t si,
                        const int32_t *sB, double *out)
{
    if (nmod > 20) {   /* 6 words hold P only up to 20 moduli */
        oz2_stages_rvv.crt_row(res, plane, nmod, n, si, sB, out);
        return;
    }
    const uint32_t *P = oz2_P_words(nmod);
    uint32_t half[NW];
    for (int i = 0; i < NW; i++)
        half[i] = (P[i] >> 1) | (i + 1 < NW ? P[i + 1] << 31 : 0);
    int32_t vd[OZ2_MAX_MODULI * CHUNK];   /* Garner digits */
    uint32_t wbuf[NW * CHUNK], mag[NW * CHUNK];
    int8_t sign[CHUNK];
    for (int j0 = 0; j0 < n;) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j0 < CHUNK ? n - j0 : CHUNK));
        /* Garner: v_t = (((c_t - v_0) inv_0t - v_1) inv_1t - ...) mod m_t */
        for (int t = 0; t < nmod; t++) {
            const int32_t m = oz2_moduli[t];
            vint32m1_t x = __riscv_vle32_v_i32m1(res + (size_t)t * plane + j0, vl);
            for (int j = 0; j < t; j++) {
                x = __riscv_vsub_vv_i32m1(x, __riscv_vle32_v_i32m1(vd + j * CHUNK, vl), vl);
                x = __riscv_vrem_vx_i32m1(x, m, vl);
                x = __riscv_vadd_vx_i32m1_mu(__riscv_vmslt_vx_i32m1_b32(x, 0, vl), x, x, m, vl);
                x = __riscv_vrem_vx_i32m1(__riscv_vmul_vx_i32m1(x, oz2_crt_inverse(j, t), vl), m, vl);
            }
            __riscv_vse32_v_i32m1(vd + t * CHUNK, x, vl);
        }
        /* Horner: X = v_0 + m_0 (v_1 + m_1 (... + m_{n-2} v_{n-1})) */
        memset(wbuf, 0, sizeof wbuf);
        __riscv_vse32_v_u32m1(wbuf, __riscv_vle32_v_u32m1((const uint32_t *)(vd + (nmod - 1) * CHUNK), vl), vl);
        for (int t = nmod - 2; t >= 0; t--)
            mul_small_v(wbuf, (uint32_t)oz2_moduli[t],
                        __riscv_vle32_v_u32m1((const uint32_t *)(vd + t * CHUNK), vl), vl);
        /* centre: X < P/2 stays (+), else P - X (-); X = 0 gives +0.0 */
        vbool32_t lt = __riscv_vmclr_m_b32(vl), eq = __riscv_vmset_m_b32(vl);
        vbool32_t nz = __riscv_vmclr_m_b32(vl);
        for (int i = NW - 1; i >= 0; i--) {
            const vuint32m1_t w = __riscv_vle32_v_u32m1(wbuf + i * CHUNK, vl);
            lt = __riscv_vmor_mm_b32(lt, __riscv_vmand_mm_b32(eq, __riscv_vmsltu_vx_u32m1_b32(w, half[i], vl), vl), vl);
            eq = __riscv_vmand_mm_b32(eq, __riscv_vmseq_vx_u32m1_b32(w, half[i], vl), vl);
            nz = __riscv_vmor_mm_b32(nz, __riscv_vmsne_vx_u32m1_b32(w, 0, vl), vl);
        }
        vuint64m2_t borrow = __riscv_vmv_v_x_u64m2(0, vl);
        for (int i = 0; i < NW; i++) {
            const vuint32m1_t w = __riscv_vle32_v_u32m1(wbuf + i * CHUNK, vl);
            /* d = P_i - w_i - borrow in 64 bits; borrow = d < 0 */
            const vuint64m2_t d = __riscv_vsub_vv_u64m2(
                __riscv_vrsub_vx_u64m2(__riscv_vzext_vf2_u64m2(w, vl), (uint64_t)P[i], vl), borrow, vl);
            borrow = __riscv_vsrl_vx_u64m2(d, 63, vl);
            const vuint32m1_t dl = __riscv_vnsrl_wx_u32m1(d, 0, vl);
            __riscv_vse32_v_u32m1(mag + i * CHUNK, __riscv_vmerge_vvm_u32m1(dl, w, lt, vl), vl);
        }
        /* sign: 0 (X = 0), +1 (lt), -1 */
        {
            int8_t s_lt[CHUNK], s_nz[CHUNK];
            __riscv_vse8_v_i8mf4(s_lt, __riscv_vmerge_vxm_i8mf4(__riscv_vmv_v_x_i8mf4(0, vl), 1, lt, vl), vl);
            __riscv_vse8_v_i8mf4(s_nz, __riscv_vmerge_vxm_i8mf4(__riscv_vmv_v_x_i8mf4(0, vl), 1, nz, vl), vl);
            for (size_t l = 0; l < vl; l++)
                sign[l] = (int8_t)(s_nz[l] ? (s_lt[l] ? 1 : -1) : 0);
        }
        /* final rounding with the scaling: the scalar function */
        for (size_t l = 0; l < vl; l++) {
            uint32_t w[OZ2_WORDS] = {0};
            for (int i = 0; i < NW; i++)
                w[i] = mag[i * CHUNK + l];
            const int j = j0 + (int)l;
            out[j] = sign[l] == 0 ? 0.0 : oz2_mw_to_double(w, sign[l], -(si + sB[j]));
        }
        j0 += (int)vl;
    }
}

const oz2_stages oz2_stages_rvv_v1 = {"rvv_v1", shifts_rvv, residues_rvv, reduce_rvv, crt_row_rvv,
                                      NULL, NULL, NULL};
