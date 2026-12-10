# int8_backends

Adapters calling the validated RQ2 RVV and IME INT8 kernels; K blocking; pack once and reuse.

## What is here (roadmap step R5)

| Path | Content |
|---|---|
| `../../kernels/...` | Unmodified copy of the RQ2 sources that are needed, in their RQ2 paths: the RVV INT8 kernels (8×4: 20 variants, 8×8: 16 variants), the IME kernels (`IME_NATIVE_KERNELS/`), `openmp_kernel_dispatch.h`, and RQ2's benchmark adapters `bench.h`, `rvv_adapter.c`, `ime_adapter.c`. |
| `kernels/<folder>/CHECKSUMS.sha256` | SHA-256 of every copied file. They match the RQ2 originals, which shows nothing was changed. |
| `s6_backends.h/.c` | The only new code: the RQ2 adapters behind the Scheme II back-end interface (`oz2_igemm_fn`). |
| `s6.mk` | Build rules, included by `../Makefile`. They compile the RQ2 units as RQ2's `benchmarking/build.py` does, with the same flags. |
| `test_s6.c` | Test (B1–B3, below). |

The copies live in `kernels/int8_gemm_rvv_ime/` so that every
file keeps its RQ2 path.

**How it works.** Scheme II calls row-major `C (M×N) += A (M×K)·B (K×N)`. The RQ2 code computes, column-major,
`C (M′×N′) += A (M′×K)·B (K×N′)`, with A column-major and B row-major. Setting M′ = N and N′ = M makes the two
the same:

* the Scheme II B is used directly as the RQ2 A;
* the Scheme II A is transposed once (timed as `layout`);
* the RQ2 C is the Scheme II C.

The RQ2 adapters then `pack` (timed) and `execute` (kernel time; for IME also the output scatter and the scalar
edges).

* **Pack once:** every residue plane is packed once per INT8 product, for the whole matrix, not per tile.
* **K blocking:** done by the Scheme II driver, in blocks of K ≤ 131071.
* **No silent fallback:** IME runs only if the calling thread is on an IME core of a K1 (the same check as RQ2's
  adapter). Otherwise the product is refused and Scheme II returns `OZ2_EBACKEND`. RVV requires VLEN = 256.

## Build and test

```
make test-s6-rvv                      # QEMU, VLEN 256: default kernels (RQ2 build.py defaults)
make test-s6-rvv-all                  # QEMU: all 36 RVV INT8 variants
make test-s6-rvv S6_RVV_KERNEL=igemm_kernel_8x8_zvl256b_lmul1_unroll4 S6_IME_KERNEL=ime_kernel_8x8_zvl256b_lmul1_unroll1
make test-s6-k1                       # on the K1: RVV and IME (the test finds an IME core)
```

Tests:

* **B1:** every INT8 product equals the INT64 product bit for bit. This covers random values, all −128, mixed
  −128/127, sizes around the 8×4 / 8×8 tile edges, `C += A·B`, `ldc > N`, and K = 131071 with all entries
  −128 (the INT32 limit).
* **B2:** the whole Scheme II with the back-end is bit-identical to Scheme II with the plain C INT8 GEMM, with the
  INT64 check of every product on.
* **B3:** refusals: `alpha ≠ 1`, and IME away from an IME core.

**Results so far (QEMU 8.2, VLEN 256):**

* all 36 RVV variants pass B1–B3;
* all 8 IME kernels accepted by RQ2's build (LMUL 1) compile without warnings;
* a deliberate layout error in the wrapper is detected (B1 and B2 fail).

The IME products can only be tested on the K1: QEMU has no IME.

**Notes:**

* The 8×8 RVV kernels ignore `-DCNAME`, so RQ2's `build.py` cannot build them. `s6.mk` also renames their fixed
  function name with `-D`, without editing them.
* Some copied RQ2 files contain an author line. They are kept unchanged on purpose (unmodified copies). Remove or
  anonymise them in any copy prepared for double-blind review.

## Revision 2026-12

- `s6_backend_layout(ctx, kind, a_transposed)`: with `a_transposed = 1` the A operand is given as A^T (K x M) and the per-call transpose is skipped. `s6_backend` keeps the old behaviour (0).
