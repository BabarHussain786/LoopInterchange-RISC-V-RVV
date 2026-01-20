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
