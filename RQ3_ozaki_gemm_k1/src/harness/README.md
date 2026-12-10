# harness

Timer, pinning, environment recorder, CSV writer (reuse RQ2 code where possible).

## Files

- `harness.h/.c` – `oz_now` (CLOCK_MONOTONIC_RAW), `oz_timer_resolution`, `oz_pin_to_cpu`,
  `oz_current_cpu`, `oz_alloc`/`oz_free` (64-byte aligned, size-overflow check),
  CSV writer `oz_csv_*` (header, RFC 4180 quoting, `%.17g`, `nan`/`inf`, field-count check),
  JSON lines `oz_json_*`, `oz_write_environment` (machine, kernel, compiler, flags, library versions,
  timer resolution, CPU).
- `test_harness.c` – all functions, including CSV/JSON formats and the `%.17g` round trip.

The RQ2 driver prints `CSV_RUN,...` lines with `printf`; S0 keeps CSV output but writes a header and
quotes fields, so the campaign tables can be read directly by the analysis scripts.
