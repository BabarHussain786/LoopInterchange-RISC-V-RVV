# mpfr_reference

MPFR high-precision product; element-wise and normwise relative error; native FP64/FP32 error. Where the exact result is zero, use the error scaled by (|A||B|)_ij instead of the relative error.

## Files

- `mpfr_reference.h/.c`
  - `oz_reference_compute`: every entry c_ij as the exact sum (MPFR `mpfr_sum`, correctly rounded)
    kept as a double-double `hi + lo` (|lo| ≤ ulp(hi)/2) plus an exact-zero flag, and (|A||B|)_ij.
  - `oz_metrics_compute`: max relative error (entries ≠ 0), max scaled error |C − c|/(|A||B|)
    (all entries, and the zero entries separately), normwise ‖C − c‖_F/‖c‖_F, count of NaN/Inf.
  - `oz_entry_error`: |C_ij − c_ij| without losing `lo` (error-free TwoSum).
  - `oz_gamma`, `oz_max_scaled_ratio` (bound checks), `oz_gemm_fp64`, `oz_gemm_fp32` (native, no FMA).
- `test_reference.c` – reference against GMP rationals; native FP64 and FP32 within γ_k on all five classes.
