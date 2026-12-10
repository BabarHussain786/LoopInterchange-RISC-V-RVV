/*
 * Ozaki Scheme II in plain C (Ozaki-II GEMM roadmap step R2).
 *
 * Emulates C = A B for FP64 matrices with INT8 matrix products, following
 * Ozaki, Uchino, Imamura, "Ozaki Scheme II: A GEMM-oriented emulation of
 * floating-point matrix multiplication using an integer modular technique"
 * (arXiv:2504.08009), Algorithm 1, with the moduli, the fast-mode scaling
 * bound and the exact CRT reconstruction of the GEMMul8 reference code
 * (RIKEN-RCCS/GEMMul8, MIT licence). The formulas are reimplemented here; no
 * GEMMul8 code is copied.
 *
 *   paper line 1    shifts s_i (rows of A), t_j (columns of B):
 *                   largest integers with 2^(2 s_i) N_i <= (P-1)/2, where N_i
 *                   is an upper bound of the squared 2-norm of row i and P the
 *                   product of the moduli (Cauchy-Schwarz, "fast" mode)
 *   lines 2-3       A' = trunc(2^s_i A), B' = trunc(2^t_j B)  (exact integers)
 *   lines 4-5       residues A'_t = A' mod m_t, symmetric, in [-128, 127]
 *   line 6          C'_t = A'_t B'_t, INT8 inputs, INT32 accumulation
 *                   (exact for K <= 131071; larger K is split into blocks)
 *   line 7          c''_t = C'_t mod m_t, in [0, m_t)
 *   lines 8-9       CRT: the unique integer X with X = c''_t (mod m_t) and
 *                   |X| <= (P-1)/2, exactly (Garner digits + multi-word integer)
 *   line 10         C_ij = RN(2^-(s_i + t_j) X_ij), one correctly rounded step
 *
 * Result model (exact): C_ij = RN(2^-(s_i+t_j) sum_p A'_ip B'_pj). The only
 * errors are the truncation in lines 2-3 and the final rounding.
 *
 * Matrices are row-major: A is m x k, B is k x n, C is m x n.
 * Build with -ffp-contract=off -frounding-math.
 */
#ifndef OZ2_H
#define OZ2_H

#include <stddef.h>
#include <stdint.h>

#define OZ2_MAX_MODULI 40       /* 20 GEMMul8 moduli, then 20 more primes (higher precision) */
#define OZ2_MIN_MODULI 2
#define OZ2_WORDS 10            /* 32-bit words of the CRT integers: P < 2^292 for 40 moduli */
#define OZ2_KMAX_INT32 131071   /* K * 2^14 < 2^31 for INT8 inputs in [-128, 127] */

/* The INT8 moduli: GEMMul8's 20 (in its order), then the next 20 primes below
 * 173 that are coprime to all of them; the first n are used for n moduli, so
 * every result with n <= 20 is the same as before the extension. */
extern const int32_t oz2_moduli[OZ2_MAX_MODULI];

/* INT8 GEMM back-end with the semantics of the RQ2 kernels:
 *     C[i*ldc + j] += alpha * sum_p A[i*K + p] * B[p*N + j]   (INT32)
 * A is M x K and B is K x N, both row-major INT8 (the RQ2 adapters of S6 pack
 * them into the kernel layout). Returns 0 on success. */
typedef int (*oz2_igemm_fn)(long M, long N, long K, int32_t alpha, const int8_t *A,
                            const int8_t *B, int32_t *C, long ldc, void *ctx);

/* Optional batched form (S8): the nmod independent products of one K block,
 *     C[t][i*N + j] = sum_p A[t][i*K + p] * B[t][p*N + j],   t = 0..nmod-1,
 * with C[t] set (not accumulated). Lets a back-end run the products of
 * different moduli in parallel. Returns 0 on success. */
typedef int (*oz2_batch_fn)(int nmod, long M, long N, long K, const int8_t *const *A,
                            const int8_t *const *B, int32_t *const *C, void *ctx);

typedef struct {
    const char *name;
    oz2_igemm_fn fn;
    void *ctx;
    oz2_batch_fn batch;           /* NULL: one fn call per modulus */
    int a_transposed;             /* 1: the back-end takes A as A^T (K x M, row-major),
                                     the layout the RQ2 kernels use; the driver then
                                     writes the A residues in that layout, so no copy
                                     is transposed per product (same INT32 results) */
} oz2_backend;

/* Plain C INT8 GEMM (the reference back-end). */
int oz2_igemm_ref(long M, long N, long K, int32_t alpha, const int8_t *A, const int8_t *B,
                  int32_t *C, long ldc, void *ctx);
extern const oz2_backend oz2_backend_ref;

typedef struct {
    const oz2_backend *backend;   /* NULL: oz2_backend_ref */
    long kblock;                  /* 0: OZ2_KMAX_INT32; must be <= OZ2_KMAX_INT32 */
    int check_int64;              /* 1: check every INT8 product against INT64 */
    long row_panel;               /* 0: all rows at once; else C is computed in panels of
                                     this many rows (less memory; the B planes are then
                                     packed by the back-end once per panel). Results are
                                     the same bits for every panel size. */
    int threads;                  /* threads of the O(n^2) stages (shifts, residues,
                                     reduction, CRT): 0 or 1 = serial (as before), n > 1 =
                                     OpenMP over rows/columns. Same bits for every n. */
    struct oz2_trace *trace;      /* optional: start and end of every stage (exp05) */
    /* optional: called by every thread at the start of each threaded stage
     * (tid = 0..threads-1), e.g. to pin it to a core */
    void (*thread_init)(int tid, void *arg);
    void *thread_arg;
} oz2_options;

/* Stage time line (exp05): one event per stage call of the driver. */
enum { OZ2_EV_SHIFT, OZ2_EV_CONVERT_B, OZ2_EV_CONVERT_A, OZ2_EV_PRODUCTS, OZ2_EV_REDUCE,
       OZ2_EV_RECONSTRUCT, OZ2_EV_KINDS };
typedef struct {
    int kind;                     /* OZ2_EV_* */
    int panel;                    /* row panel (0 if not panelled) */
    long block;                   /* K block start (products and reduction) */
    double t0, t1;                /* CLOCK_MONOTONIC seconds */
} oz2_event;
typedef struct oz2_trace {
    oz2_event *ev;                /* caller-owned buffer */
    int cap, len;                 /* events beyond cap are counted in dropped */
    long dropped;
} oz2_trace;
const char *oz2_event_name(int kind);
double oz2_now(void);             /* the clock used for every time and event */

typedef struct {
    /* seconds; t_total = all stages. t_products is the back-end calls only
     * (for S6 back-ends: layout + packing + kernel, see s6_times) */
    double t_shift, t_convert, t_products, t_reconstruct, t_total;
    double t_reduce;              /* reduction of the products mod m (line 7) */
    double t_check;               /* INT64 check (check_int64 only) */
    long int8_products;           /* number of INT8 GEMM calls */
    long int64_mismatches;        /* entries that differ from INT64 (check_int64) */
    long panels;                  /* row panels used */
    size_t work_bytes;            /* work memory allocated by the driver */
} oz2_stats;

enum {
    OZ2_OK = 0,
    OZ2_EINVAL = -1,     /* bad arguments (sizes, number of moduli, kblock) */
    OZ2_ENONFINITE = -2, /* NaN or Inf in A or B */
    OZ2_ENOMEM = -3,
    OZ2_EBACKEND = -4,   /* the INT8 back-end returned an error */
    OZ2_EINT64 = -5      /* an INT8 product differs from the INT64 check */
};

/* C = A B emulated with nmod moduli. opt and st may be NULL. */
int oz2_gemm(int m, int n, int k, const double *A, const double *B, double *C, int nmod,
             const oz2_options *opt, oz2_stats *st);

/* As oz2_gemm, with given shifts (NULL: computed). The caller is responsible
 * for shifts that keep |(A'B')_ij| <= (P-1)/2; used by the cross-check with
 * the GEMMul8 shift formula and by the RVV pipeline (S7). */
int oz2_gemm_shifts(int m, int n, int k, const double *A, const double *B, double *C, int nmod,
                    const oz2_options *opt, oz2_stats *st, const int32_t *shiftA,
                    const int32_t *shiftB);

/* The four O(n^2) stages as whole-plane functions. oz2_gemm uses the scalar
 * set; the RVV versions (S7) provide the same functions with identical
 * results (bit for bit). */
typedef struct {
    const char *name;
    /* shifts of the rows of X (rowwise) or of its columns */
    void (*shifts)(int rows, int cols, const double *X, int rowwise, int nmod, int32_t *shift);
    /* residues of trunc(2^shift X) for all moduli: out[t*plane + e];
     * shift per row (per_row = 1) or per column */
    void (*residues)(const double *X, int rows, int cols, const int32_t *shift, int per_row,
                     int nmod, int8_t *out, size_t plane);
    /* acc[e] = (acc[e] + prod[e] mod m) mod m in [0, m), e < len */
    void (*reduce)(int32_t *acc, const int32_t *prod, size_t len, int32_t m);
    /* one row of C: out[j] = RN(2^-(si + sB[j]) X_j), X_j from res[t*plane + j] */
    void (*crt_row)(const int32_t *res, size_t plane, int nmod, int n, int32_t si,
                    const int32_t *sB, double *out);
    /* optional (NULL: not available): shifts of the lanes first..last-1 only (rows of
     * X if rowwise, else columns), for the threaded driver; the same bits as shifts */
    void (*shifts_range)(int rows, int cols, const double *X, int rowwise, int nmod,
                         int32_t *shift, int first, int last);
    /* optional: residues written as the transpose, out[t*plane + j*rows + i] for
     * element (i, j) (per_row shifts only); used for back-ends with a_transposed */
    void (*residues_t)(const double *X, int rows, int cols, const int32_t *shift, int nmod,
                       int8_t *out, size_t plane, int ld_out);
    /* optional: one row of C as double-double, hi = RN(2^e X), lo = RN(2^e X - hi) */
    void (*crt_row_dd)(const int32_t *res, size_t plane, int nmod, int n, int32_t si,
                       const int32_t *sB, double *hi, double *lo);
} oz2_stages;

extern const oz2_stages oz2_stages_scalar;

/* oz2_gemm_shifts with a given set of stages (NULL: scalar). */
int oz2_gemm_stages(int m, int n, int k, const double *A, const double *B, double *C, int nmod,
                    const oz2_options *opt, oz2_stats *st, const int32_t *shiftA,
                    const int32_t *shiftB, const oz2_stages *stages);

/* Higher precision: the same exact integer X_ij as oz2_gemm, returned as a
 * double-double, C_hi = RN(2^-(s_i+t_j) X), C_lo = RN(2^-(s_i+t_j) X - C_hi).
 * C_hi is bit-identical to oz2_gemm's C. With enough moduli A' = 2^s A and
 * B' = 2^t B are exact (no truncation), and then C_hi + C_lo is the exact
 * product AB to about 106 bits. */
int oz2_gemm_dd(int m, int n, int k, const double *A, const double *B, double *C_hi, double *C_lo,
                int nmod, const oz2_options *opt, oz2_stats *st, const oz2_stages *stages);

/* Building blocks shared with the vector stages (S7), so that both use one
 * definition: the largest s with v 2^(2s) <= Q (exact), m_j^-1 mod m_t
 * (j < t), the OZ2_WORDS words (32 bits, least significant first) of
 * P = m_0 ... m_(nmod-1), and the number of words that hold every integer
 * below P (5 for up to 20 moduli). */
int32_t oz2_largest_shift(double v, double Q);
int32_t oz2_crt_inverse(int j, int t);
const uint32_t *oz2_P_words(int nmod);
int oz2_words(int nmod);

/* Builds the constant tables (moduli inverses, products). oz2_gemm calls it;
 * call it once before using the stage functions from several threads. */
void oz2_init(void);

/* ---- the stages, exported for tests and for the RVV versions (S7) ---- */

/* Row shifts of A (rowwise = 1, A is rows x cols) or column shifts of B
 * (rowwise = 0, B is rows x cols). Zero rows/columns get shift 0. */
void oz2_shifts(int rows, int cols, const double *X, int rowwise, int nmod, int32_t *shift);

/* Largest double <= (P - 1)/2 for nmod moduli. */
double oz2_bound(int nmod);

/* Symmetric residue of trunc(2^s x) modulo m, in [-m/2, m/2). Exact for every
 * finite x and shift with |2^s x| < 2^1023. */
int32_t oz2_residue(double x, int32_t s, int32_t m);

/* Exact CRT + scaling: from the residues c[t] in [0, m_t) (t < nmod), the
 * unique X = c[t] mod m_t with |X| <= (P-1)/2, returned as RN(2^e X). */
double oz2_crt_to_double(const int32_t *c, int nmod, int32_t e);

/* Same X as a sign and a magnitude in 32-bit words (little endian,
 * OZ2_WORDS words), for tests. Returns the sign (+1, -1 or 0). */
int oz2_crt_exact(const int32_t *c, int nmod, uint32_t mag[OZ2_WORDS]);

/* RN(sign * mag * 2^e) for an OZ2_WORDS-word magnitude: correct rounding to
 * nearest, ties to even, with subnormals and overflow. The reference version
 * (bit by bit); oz2_mw_to_double_fast returns the same bits with word shifts. */
double oz2_mw_to_double(const uint32_t mag[OZ2_WORDS], int sign, int32_t e);
double oz2_mw_to_double_fast(const uint32_t mag[OZ2_WORDS], int sign, int32_t e);

/* Double-double of sign * mag * 2^e: hi = RN(v), lo = RN(v - hi). lo = 0 when
 * hi is 0 or infinite. */
void oz2_mw_to_dd(const uint32_t mag[OZ2_WORDS], int sign, int32_t e, double *hi, double *lo);

#endif /* OZ2_H */
