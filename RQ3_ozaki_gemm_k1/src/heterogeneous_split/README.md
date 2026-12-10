# heterogeneous_split

OpenMP distribution of the independent INT8 products over RVV and IME workers. The split is measured, not fixed
at 4:1 (roadmap step R9).

## Files

| File | Content |
|---|---|
| `s8_hetero.h/.c` | The heterogeneous Scheme II back-end. It uses the batched back-end interface of S4 (`oz2_batch_fn`): the products of all moduli for one K block are handed over at once. |
| `test_s8.c` | Test (H1–H3, below). |
| `s8.mk` | Build rules, included by `../Makefile`. |

**Workers.**

* As in RQ2's execution model, there are 4 IME workers on cores 0–3 and 4 RVV workers on cores 4–7. Each worker
  is pinned and has its own S6 back-end context (the unmodified RQ2 adapters).
* The calling thread's CPU affinity is restored after every call.

**Split.**

* `static` with an IME share s: the first round(s·N) products go to the IME workers (round robin), the rest to the
  RVV workers.
* `dynamic`: every worker takes the next unclaimed product.
* Share 0 means RVV workers only, and share 1 means IME workers only.

Every product is exact (INT32, K ≤ 131 071), so every split and schedule gives the same bits.

**No silent fallback.** An IME worker that is not on an IME core refuses, and the run fails with `OZ2_EBACKEND`.

`ime_as_rvv` (`--ime-as-rvv` in the S9 programs) is only for testing the scheduling without IME, for example under
QEMU: the "IME" workers then call the RVV back-end. Such rows are marked `ime_as_rvv = 1` and are not
heterogeneous results.

## Test

```
make test-s8-rvv      # QEMU: IME workers simulated with RVV (scheduling and bit-identity)
make s8-k1 && build/k1/s6/<rvv>__<ime>/test_s8      # on the K1: real IME workers
```

* **H1:** static shares 0, ¼, ½, ¾, 1 and the dynamic schedule, on 5 classes, with K blocks and row panels, every
  product checked against INT64. Results are bit-identical to the C reference: 360 of 360 runs under QEMU.
* **H2:** the number of products per worker group follows the split, and the counts add up.
* **H3:** an IME worker away from an IME core refuses.

A deliberate scheduling error (one product skipped) is detected: H1 and H2 fail.

The split sweep (campaign stage P4) and the final heterogeneous runs (P5) use
`oz2_time --backend hetero --ime-share s | --dynamic` (S9).

## Revision 2026-12

- `a_transposed` (default on in `oz2_time`/`oz2_gate`): the A residues arrive as A^T, no transpose per product.
- Per-product task record (`tasks`, `task_cap`): product, worker, CPU, engine, start and end time, for `oz2_time --timeline` (exp05).
- Gate under QEMU (IME as RVV): dynamic, static, row layout, threads, panel 7, 1+3 workers: all bit-identical to `reference_digests/oz2_digest.txt` (2026-12-03).
