# RQ3: Ozaki-II GEMM, code for the K1 runs

Code needed to run the Ozaki-II GEMM benchmarks on a SpacemiT K1 (and K3):

| Folder | Content |
|---|---|
| `src/` | Ozaki-II GEMM code, test programs, reference digests |
| `kernels/` | INT8 RVV and IME GEMM kernels (unchanged copies, checksummed) |
| `benchmarks/` | `ozbench` experiment application; `k1_paper/` = K1 runs for the K1-vs-K3 comparison |
| `third_party/` | OpenBLAS 0.3.34 and OzBLAS sources with build scripts |

On the K1:

```
cd ~ && git clone https://github.com/BabarHussain786/LoopInterchange-RISC-V-RVV.git
cp -r ~/LoopInterchange-RISC-V-RVV/RQ3_ozaki_gemm_k1 ~/ozbench_app
bash ~/ozbench_app/benchmarks/k1_paper/run_k1_paper.sh check
```

Full steps: `benchmarks/k1_paper/README.md`.
