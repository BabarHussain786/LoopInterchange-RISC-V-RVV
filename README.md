# Loop Interchange Benchmarks for RISC-V RVV

matrix multiplication (GEMM) and manual vectorization kernels for RISC-V Vector (RVV).  

Includes autovectorized GEMM kernels and manually vectorized RVV kernels.  

Benchmark scripts measure execution time, cycles, instructions, and IPC using `perf`.  

Supports multiple compilers (GCC/Clang) and optimization levels (O0–O3).  

Configurable matrix sizes (256–2048) with results saved in organized folders.  

## Tools Used

- GCC / Clang compilers  
- Make for building executables  
- Perf for performance measurement  
- Bash scripts for automation  
- RISC-V board or QEMU simulator  
- Utilities: awk, bc, xargs, sed

## Loop Interchange Kernels

| Kernel Name | Nature / Description |
|------------|---------------------|
| IKJ-step   | Matrix multiplication, row-major outer loop (i), middle (k), inner (j) |
| IJK-step   | Matrix multiplication, standard order: i → j → k |
| JIK-step   | Matrix multiplication, interchanged loops: j → i → k |
| JKI-step   | Matrix multiplication, interchanged loops: j → k → i |
| KIJ-step   | Matrix multiplication, interchanged loops: k → i → j |
| KJI-step   | Matrix multiplication, interchanged loops: k → j → i |

**Nature:**  
- All kernels implement **GEMM** for RISC-V RVV.  
- Used to **analyze performance impacts of loop order**.  
- Can run in **scalar or vectorized mode** depending on compiler flags.
