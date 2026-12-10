# input_generators

Uniform, Gaussian, outliers, cancellation-prone, wide exponent range; fixed seeds. Every class includes entries whose exact result is zero.

## Files

- `inputs.h/.c` – `oz_generate(class, param, seed, m, k, n, A, B)`; param < 0 gives the default.

| Class | Entries | Default param |
|---|---|---|
| `uniform` | U(−1, 1) | – |
| `gaussian` | N(0, 1), Marsaglia polar method | – |
| `outliers` | U(−1, 1), 1 % of the entries × 2^param | 20 |
| `cancellation` | A = [X X], B = [Y; −Y + 2^−param Z]: exact result ≈ 2^−param ‖A‖‖B‖ | 20 |
| `wide_exponent` | u · 2^round(param · log2(e) · g), u ~ U(−1, 1), g ~ N(0, 1) (the paper's (rand − 0.5)·exp(φ·randn)) | 1 |

- Exact zeros in every class: entries C[m−1][n−1] and C[m−1][n−2] (a row/column pair built to cancel exactly).
- RNG: xoshiro256**; `oz_det_log` uses only IEEE basic operations (no libm), measured max error 2.45 ulp,
  so the matrices are bit-identical on every machine.
- `test_inputs.c` – statistics, zeros (checked exactly), seeds, `oz_det_log` against MPFR.
- `gen_checksum.c` – checksums of all classes; identical on x86-64 GCC 13, RISC-V GCC 13/14, Clang 17/18.
