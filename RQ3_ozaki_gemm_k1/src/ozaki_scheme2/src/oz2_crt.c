/*
 * Exact CRT reconstruction for Ozaki Scheme II (lines 8-10 of Algorithm 1).
 *
 * Garner's algorithm turns the residues into mixed-radix digits v_t
 * (0 <= v_t < m_t) with small-integer arithmetic only:
 *     X = v_0 + m_0 (v_1 + m_1 (v_2 + ... )),   0 <= X < P.
 * X is then built in 32-bit words (Horner), centred to (-P/2, P/2), and
 * converted to a double together with the scaling in one correctly rounded
 * step. No floating-point operation is used before the final conversion, so
 * the result is the same on every machine.
 *
 * Words: OZ2_WORDS (10) words hold every integer below P for up to 40
 * moduli; the arithmetic of one call uses only the oz2_words(nmod) low words
 * (5 for up to 20 moduli), which is exact because X < P.
 */
#include "oz2.h"

#include <math.h>
#include <pthread.h>
#include <string.h>

#define NW OZ2_WORDS
__extension__ typedef unsigned __int128 u128;   /* GCC/Clang; 64-bit targets */

/* inv[j][t] = m_j^-1 mod m_t (j < t), computed once */
static int32_t inv_tab[OZ2_MAX_MODULI][OZ2_MAX_MODULI];
static uint32_t P_words[OZ2_MAX_MODULI + 1][NW];   /* P for n moduli */
static int P_nw[OZ2_MAX_MODULI + 1];                /* words used by P */
static pthread_once_t tables_once = PTHREAD_ONCE_INIT;

static int32_t inv_mod(int32_t a, int32_t m)
{
    /* extended Euclid; a and m coprime */
    int32_t t = 0, nt = 1, r = m, nr = a % m;
    while (nr != 0) {
        const int32_t q = r / nr, tt = t - q * nt, rr = r - q * nr;
        t = nt; nt = tt; r = nr; nr = rr;
    }
    return t < 0 ? t + m : t;
}

static void mul_small(uint32_t *w, int nw, uint32_t f, uint32_t add)
{
    uint64_t carry = add;
    for (int i = 0; i < nw; i++) {
        const uint64_t x = (uint64_t)w[i] * f + carry;
        w[i] = (uint32_t)x;
        carry = x >> 32;
    }
}

static void build_tables(void)
{
    for (int t = 0; t < OZ2_MAX_MODULI; t++)
        for (int j = 0; j < t; j++)
            inv_tab[j][t] = inv_mod(oz2_moduli[j], oz2_moduli[t]);
    for (int nm = 0; nm <= OZ2_MAX_MODULI; nm++) {
        uint32_t w[NW] = {1};
        for (int t = 0; t < nm; t++)
            mul_small(w, NW, (uint32_t)oz2_moduli[t], 0);
        memcpy(P_words[nm], w, sizeof w);
        int top = NW - 1;
        while (top > 0 && w[top] == 0)
            top--;
        P_nw[nm] = top + 1;
    }
}

/* Thread-safe: the tables are built exactly once, whoever calls first. */
void oz2_init(void)
{
    pthread_once(&tables_once, build_tables);
}

int oz2_words(int nmod)
{
    oz2_init();
    return P_nw[nmod];
}

static int cmp_words(const uint32_t *a, const uint32_t *b, int nw)
{
    for (int i = nw - 1; i >= 0; i--)
        if (a[i] != b[i])
            return a[i] < b[i] ? -1 : 1;
    return 0;
}

static void sub_words(uint32_t *r, const uint32_t *a, const uint32_t *b, int nw)
{
    int64_t borrow = 0;
    for (int i = 0; i < nw; i++) {
        const int64_t x = (int64_t)a[i] - b[i] - borrow;
        r[i] = (uint32_t)x;
        borrow = x < 0;
    }
}

int oz2_crt_exact(const int32_t *c, int nmod, uint32_t mag[NW])
{
    oz2_init();
    const int nw = P_nw[nmod];
    int32_t v[OZ2_MAX_MODULI] = {0};
    /* Garner: v_t = (((c_t - v_0) inv_0t - v_1) inv_1t - ...) mod m_t */
    for (int t = 0; t < nmod; t++) {
        const int32_t m = oz2_moduli[t];
        int32_t x = c[t];
        for (int j = 0; j < t; j++) {
            x = (x - v[j]) % m;          /* |x - v_j| < 2^9 */
            if (x < 0) x += m;
            x = (x * inv_tab[j][t]) % m; /* < 2^16 */
        }
        v[t] = x;
    }
    /* Horner: X = v_0 + m_0 (v_1 + m_1 (... + m_{n-2} v_{n-1})) */
    uint32_t w[NW] = {0};
    w[0] = (uint32_t)v[nmod - 1];
    for (int t = nmod - 2; t >= 0; t--)
        mul_small(w, nw, (uint32_t)oz2_moduli[t], (uint32_t)v[t]);
    /* centre: X <= (P-1)/2 (P even: X < P/2) stays, else X - P */
    uint32_t half[NW];
    for (int i = 0; i < NW; i++)   /* half = P / 2 (P is even: modulus 256) */
        half[i] = (P_words[nmod][i] >> 1) | (i + 1 < NW ? P_words[nmod][i + 1] << 31 : 0);
    int zero = 1;
    for (int i = 0; i < NW; i++)
        zero &= w[i] == 0;
    memset(mag, 0, NW * sizeof(uint32_t));
    if (zero)
        return 0;
    if (cmp_words(w, half, NW) < 0) {
        memcpy(mag, w, NW * sizeof(uint32_t));
        return 1;
    }
    sub_words(mag, P_words[nmod], w, NW);
    return -1;
}

/* Reference rounding: bit by bit (kept unchanged as the ground truth). */
double oz2_mw_to_double(const uint32_t mag[NW], int sign, int32_t e)
{
    /* bit length */
    int top = NW - 1;
    while (top >= 0 && mag[top] == 0)
        top--;
    if (top < 0)
        return 0.0;
    int nb = 32 * top;
    for (uint32_t x = mag[top]; x; x >>= 1)
        nb++;
    const long L = (long)nb - 1 + e;      /* exponent of the leading bit */
    if (L > 1023)
        return sign < 0 ? -HUGE_VAL : HUGE_VAL;
    /* significand bits available: 53, fewer in the subnormal range */
    long p = L >= -1022 ? 53 : L + 1075;
    if (p < 0)                             /* below 2^-1075: rounds to zero */
        return sign < 0 ? -0.0 : 0.0;
    if (p > nb)
        p = nb;                            /* the value is exact */
    const long drop = (long)nb - p;        /* bits below the rounding position */
    /* q = top p bits (p <= 53), then round to nearest even */
    uint64_t q = 0;
    if (p > 0) {
        for (long b = nb - 1; b >= drop; b--) {
            const uint32_t bit = (mag[b / 32] >> (b % 32)) & 1u;
            q = (q << 1) | bit;
        }
    }
    if (drop > 0) {
        /* guard bit and sticky bits */
        const long g = drop - 1;
        const uint32_t guard = (mag[g / 32] >> (g % 32)) & 1u;
        int sticky = 0;
        for (long b = 0; b < g && !sticky; b++)
            sticky = (mag[b / 32] >> (b % 32)) & 1u;
        if (guard && (sticky || (q & 1u)))
            q++;
    }
    /* value = q * 2^(drop + e), exact in the double format */
    const double r = ldexp((double)q, (int)(drop + e));
    return sign < 0 ? -r : r;
}

/* ------------------------------------------------- fast (word) rounding */
/* bits [lo, lo + count) of the magnitude, count <= 64 */
static uint64_t get_bits(const uint32_t mag[NW], long lo, int count)
{
    if (count <= 0)
        return 0;
    const long w = lo / 32;
    const int s = (int)(lo % 32);
    u128 v = 0;
    for (int i = 2; i >= 0; i--)
        v = (v << 32) | (w + i < NW ? mag[w + i] : 0u);
    v >>= s;
    return count >= 64 ? (uint64_t)v : (uint64_t)v & ((UINT64_C(1) << count) - 1);
}

/* 1 if any bit below position g is set */
static int any_below(const uint32_t mag[NW], long g)
{
    if (g <= 0)
        return 0;
    const long w = g / 32;
    for (long i = 0; i < w; i++)
        if (mag[i])
            return 1;
    const int s = (int)(g % 32);
    return s ? (mag[w] & ((UINT32_C(1) << s) - 1u)) != 0 : 0;
}

/* The same steps as oz2_mw_to_double; q, drop and the result are returned so
 * the double-double conversion can form the remainder exactly. */
static double round_words(const uint32_t mag[NW], int sign, int32_t e, uint64_t *q_out, long *drop_out)
{
    *q_out = 0;
    *drop_out = 0;
    int top = NW - 1;
    while (top >= 0 && mag[top] == 0)
        top--;
    if (top < 0)
        return 0.0;
    const int nb = 32 * top + (32 - __builtin_clz(mag[top]));
    const long L = (long)nb - 1 + e;
    if (L > 1023)
        return sign < 0 ? -HUGE_VAL : HUGE_VAL;
    long p = L >= -1022 ? 53 : L + 1075;
    if (p < 0)
        return sign < 0 ? -0.0 : 0.0;
    if (p > nb)
        p = nb;
    const long drop = (long)nb - p;
    uint64_t q = get_bits(mag, drop, (int)p);
    if (drop > 0) {
        const long g = drop - 1;
        const uint32_t guard = (mag[g / 32] >> (g % 32)) & 1u;
        if (guard && ((q & 1u) || any_below(mag, g)))
            q++;
    }
    *q_out = q;
    *drop_out = drop;
    const double r = ldexp((double)q, (int)(drop + e));
    return sign < 0 ? -r : r;
}

double oz2_mw_to_double_fast(const uint32_t mag[NW], int sign, int32_t e)
{
    uint64_t q;
    long drop;
    return round_words(mag, sign, e, &q, &drop);
}

void oz2_mw_to_dd(const uint32_t mag[NW], int sign, int32_t e, double *hi, double *lo)
{
    uint64_t q;
    long drop;
    const double h = round_words(mag, sign, e, &q, &drop);
    *hi = h;
    *lo = 0.0;
    if (h == 0.0 || isinf(h) || q == 0)
        return;
    /* remainder R = mag - q 2^drop (exact, signed), lo = RN(sign R 2^e) */
    uint32_t qw[NW + 1] = {0};
    {
        const long w = drop / 32;
        const int s = (int)(drop % 32);
        u128 v = (u128)q << s;
        for (long i = w; i < NW + 1 && v; i++) {
            qw[i] = (uint32_t)v;
            v >>= 32;
        }
    }
    uint32_t r[NW];
    int rs = sign;
    if (qw[NW] == 0 && cmp_words(mag, qw, NW) >= 0) {
        sub_words(r, mag, qw, NW);
    } else {
        sub_words(r, qw, mag, NW);   /* rounded up: R < 0; q 2^drop < 2^(32 NW) here */
        rs = -sign;
    }
    *lo = oz2_mw_to_double_fast(r, rs, e);
}

double oz2_crt_to_double(const int32_t *c, int nmod, int32_t e)
{
    uint32_t mag[NW];
    const int sign = oz2_crt_exact(c, nmod, mag);
    return sign == 0 ? 0.0 : oz2_mw_to_double(mag, sign, e);
}

int32_t oz2_crt_inverse(int j, int t)
{
    oz2_init();
    return inv_tab[j][t];
}

const uint32_t *oz2_P_words(int nmod)
{
    oz2_init();
    return P_words[nmod];
}

double oz2_bound(int nmod)
{
    oz2_init();
    /* RD((P-1)/2) = RD(P-1) / 2: P - 1 rounded down to 53 significant bits
     * (truncation of a positive integer), then halved (exact). */
    uint32_t w[NW], one[NW] = {1};
    sub_words(w, P_words[nmod], one, NW);
    int top = NW - 1;
    while (top >= 0 && w[top] == 0)
        top--;
    int nb = 32 * top;
    for (uint32_t x = w[top]; x; x >>= 1)
        nb++;
    const int drop = nb > 53 ? nb - 53 : 0;
    uint64_t q = 0;
    for (int b = nb - 1; b >= drop; b--)
        q = (q << 1) | ((w[b / 32] >> (b % 32)) & 1u);
    return ldexp((double)q, drop - 1);
}
