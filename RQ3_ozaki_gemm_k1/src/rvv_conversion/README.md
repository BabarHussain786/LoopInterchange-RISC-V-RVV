# rvv_conversion

RVV versions of split, accumulate, modular reduction, CRT reconstruction, scaling (same operation order and FMA setting as scalar).

This step (R6) covers the Scheme II stages; split and accumulate belong to Scheme I (R8).

## Files

- `oz2_rvv.c` – `oz2_stages_rvv`, the RVV 1.0 versions of the four O(n²) stages of S4:

| Stage | Scalar (S4) | RVV | Why the bits are the same |
|---|---|---|---|
| shifts (scaling) | `oz2_shifts` | one lane per row/column | same order p = 0..k−1 per lane, same upward-rounded operations, no FMA; same scalar `oz2_largest_shift` |
| residues (modular reduction of A, B) | `oz2_residue` | integer: x = ±M·2^E, residue of trunc(M·2^(E+s)) | exact integer arithmetic; table of 2^e mod m |
| reduce (accumulation mod m) | int32 `%` | `vrem` (same sign rule as C) | identical integer operations |
| CRT + scaling back | `oz2_crt_to_double` | Garner, Horner (6 × 32-bit words), centring in vectors; final rounding scalar | exact integers, same rounding function |

- `test_oz2_rvv.c` – RVV stages against scalar stages, bit for bit (memcmp): shifts on all classes,
  special values and boundary rows where rounding to nearest or FMA would change the shift; residues
  over the whole valid shift range; reduction with INT32_MIN/MAX; CRT with X = 0, 1, P/2 ± 1, P − 1;
  the whole Scheme II. Needs no MPFR, so it also runs on the K1.
- `mutation_check.sh` – 8 deliberate errors in `oz2_rvv.c`; the test detects all 8.

Tested under QEMU 8.2 at VLEN 128, 256, 512, 1024 with GCC 13.3, GCC 14.2, Clang 17, Clang 18.
The K1 (VLEN 256) run is the remaining check (`make k1 && make test-k1`).

## Revision 2026-12 (bit-identical to the version above)

- `oz2_rvv.c` now: residues and Garner digits without division (reciprocal R = floor((2^w-1)/m) + 1, exact for y < 2^w/m; y < 2^53 with w = 64, y < 2^18 with w = 32); Barrett reduction (w = 64, y < 2^34); a transposed residue writer (`residues_t`, A^T for the RQ2 back-ends); up to 40 moduli (10 words); a double-double CRT row (`crt_row_dd`); tables built once with `pthread_once` (thread safe).
- `oz2_rvv_v1.c` – the previous RVV stages, unchanged, as `oz2_stages_rvv_v1` (`--stages rvv_v1`, exp05 "before").
- `mutation_check.sh` – 11 mutations (7-11 for the new Garner, Barrett and reciprocal code).
- Tested 2026-12-03 under QEMU (GCC 14.2) at VLEN 128, 256, 512, 1024: `make test-rvv`, all PASS.
