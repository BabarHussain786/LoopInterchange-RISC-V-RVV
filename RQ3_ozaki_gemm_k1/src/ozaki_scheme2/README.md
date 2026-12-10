# ozaki_scheme2

Scheme II in plain C (written first, roadmap step R2): integer scaling, moduli, modular reduction to INT8, one product per modulus, CRT reconstruction in double-double or multi-word integer arithmetic (checked against an exact multi-precision result).
INT32 overflow limit: K <= 131071 for the full INT8 range [-128, 127].

## Files (`src/`)

- `oz2.h` – interface. `oz2_gemm(m, n, k, A, B, C, nmod, opt, stats)`: C = A·B (FP64, row-major) with
  nmod = 2..20 moduli. Options: INT8 back-end, K block size, INT64 check of every product.
  The back-end type `oz2_igemm_fn` has the RQ2 kernel semantics (C += α·A·B, INT8 row-major, INT32 C),
  so the RQ2 RVV and IME kernels plug in through S6 without changes.
  `oz2_gemm_shifts` takes given shifts (used for the GEMMul8 cross-check); `oz2_gemm_stages` takes a set
  of O(n²) stages (`oz2_stages_scalar`, or `oz2_stages_rvv` from S7).
- Options added for the later steps:
  - `row_panel`: C is computed in panels of rows, to use less memory. The bits are the same for every panel
    size (test T7).
  - The batched back-end form `oz2_batch_fn`: all moduli of one K block at once. S8 uses it.
  - `oz2_stats` also reports the reduction and check times, the panels and the work memory.
- `oz2.c` – Algorithm 1 of the paper (arXiv:2504.08009): line 1 shifts (fast mode: exact power-of-two
  comparison with RD((P−1)/2), norm summed with upward rounding), lines 2–5 trunc + symmetric residues,
  line 6 one INT8 product per modulus (K blocks ≤ 131071), line 7 reduction mod m,
  lines 8–10 CRT and scaling. Also `oz2_igemm_ref`, the plain C INT8 GEMM.
- `oz2_crt.c` – exact CRT: Garner digits, Horner in 6 × 32-bit words, centring, then one correctly
  rounded conversion including 2^−(s_i+s_j) (subnormals, overflow to ±inf).

Result model (checked bit for bit): C_ij = RN(2^−(s_i+s_j) Σ_p A′_ip B′_pj).

## Tests (`tests/`)

- `test_oz2.c` (R2): residues, CRT and rounding against GMP/MPFR; shifts safe and maximal; exact model;
  INT32 limit and K blocking; accuracy against the number of moduli; error handling.
- `test_oz2_crosscheck.c` (R3): moduli, the 19 `log2P` constants and the effective-bits table of GEMMul8;
  GEMMul8's shift formula emulated (equal to ours on 9120 rows); the pipeline with GEMMul8's shifts;
  bits per modulus; φ = 0.5 inputs need 15 moduli (paper: 14 or 15).
- `oz2_digest.c` – checksums of 105 results; with `-DOZ2_DIGEST_RVV` the same with the RVV stages.

## Revision 2026-12 (results for 2-20 moduli unchanged, bit for bit)

- Up to 40 moduli (`OZ2_MAX_MODULI`; moduli 21-40 are the primes 167, 163, ..., 71); P has up to 292 bits (`OZ2_WORDS` = 10).
- `oz2_gemm_dd`: double-double output, hi = RN(X 2^e) (equal to `oz2_gemm`), lo = RN(X 2^e - hi). Checked against MPFR (T11).
- `oz2_options`: `threads` (O(n^2) stages with OpenMP; per-thread rounding mode), `trace` (stage events), `thread_init` (pin hook).
- Faster exact CRT rounding (`oz2_mw_to_double_fast`), checked against the reference rounding up to 300 bits (T4).
- New tests: T10 (21-40 moduli exact), T11 (double-double).
