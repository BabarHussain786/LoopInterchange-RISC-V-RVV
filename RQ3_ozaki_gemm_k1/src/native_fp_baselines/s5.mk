# S5 build rules, included by ../Makefile (paths relative to src).
# The 64 RQ2 kernels and RQ2's packing header are compiled unmodified with
# RQ2's kernel flags (-O3 -std=c11 -march=rv64gcv_zvl256b), each with
# -DCNAME=<its folder name> (the FP32 8x4 kernels take their name from CNAME).
S5   = native_fp_baselines
S5R  = ../kernels/rvv_fp32_fp64_gemm
S5_KSRC = $(sort $(wildcard $(S5R)/GEMM_RVV_FP*_INT8_8x*_Baseline/RVV_[SD]GEMM_FP*_8x*/[sd]gemm_kernel_*/[sd]gemm_kernel_*.c))
S5_KFLAGS = -O3 -std=c11 -Wall -Wextra -Wno-unused-function -Wno-unknown-pragmas \
            -march=rv64gcv_zvl256b -mabi=lp64d
S5_DISPATCH_DIR = $(S5R)/HETEROGENEOUS_RVV_IME_OPENMP_GEMM/src

# $(1) output dir, $(2) compiler, $(3) extra link flags, $(4) compiler for the RQ2 kernels
define S5_RULES
$(1)/s5/kernels.stamp: $(S5_KSRC) $(S5)/s5_pack.c $(S5)/s5.mk
	mkdir -p $(1)/s5
	set -e; for f in $(S5_KSRC); do n=$$$$(basename $$$$f .c); \
	  $(4) $(S5_KFLAGS) -DCNAME=$$$$n -c $$$$f -o $(1)/s5/$$$$n.o; done
	set -e; for p in d s; do for nr in 4 8; do \
	  $(2) $(S5_KFLAGS) -DS5_FP64=$$$$( [ $$$$p = d ] && echo 1 || echo 0 ) -DS5_NR=$$$$nr -I$(S5_DISPATCH_DIR) \
	    -c $(S5)/s5_pack.c -o $(1)/s5/s5_pack_$$$$p$$$$nr.o; done; done
	touch $$@
$(1)/s5/s5_sweep: $(S5)/s5_sweep.c $(S5)/s5_variants.c $(S5)/s5_variants.h $(1)/s5/kernels.stamp $(S0)
	$(2) $(CFLAGS_ALL) -Wno-unknown-pragmas -march=rv64gcv_zvl256b -mabi=lp64d -fopenmp $(INC) -I$(S5) $(3) \
	  $(S5)/s5_sweep.c $(S5)/s5_variants.c $(S0) $(1)/s5/*.o -o $$@ -lm
endef
