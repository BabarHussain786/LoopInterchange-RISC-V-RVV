# benchmarks: the `ozbench` experiment application

Builds the Ozaki-II code in a copy, checks exactness, runs the paper experiments with one fixed
protocol and keeps every measurement. Full instructions: `GUIDE.pdf` (source `GUIDE.md`).

```
./ozbench help
./ozbench k3 build && ./ozbench k3 gate && ./ozbench k3 estimate all
nohup ./ozbench k3 run all > ~/ozbench_run.log 2>&1 &
./ozbench k3 status && ./ozbench k3 pack
```

| Folder | Content |
|---|---|
| `ozbench` | the command line tool |
| `settings/` | `common.conf` (protocol, accuracy levels, sizes) and one file per board |
| `experiments/` | one script per experiment, `exp00_gate.sh` to `exp10_application.sh` |
| `lib/` | shared shell functions, statistics, time estimate, analysis joins |
| `tools/` | measurement programs: `int8_time.c` (INT8 GEMM engines), `blas_time.c` (OpenBLAS), `ozblas_time.sh` (OzBLAS) |
| `patches/` | the two documented changes applied to the build copy only |
| `scripts/` | PC scripts: `send_to_board.sh`, `fetch_from_board.sh` |

`src/` and `kernels/` are never modified by the application.
