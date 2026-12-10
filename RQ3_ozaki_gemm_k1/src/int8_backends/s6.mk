# S6 build rules, included by ../Makefile (paths relative to src).
#
# The RQ2 sources are compiled unmodified, the way RQ2's benchmarking/build.py
# compiles them: the RVV kernel with -DCNAME=bench_rvv_entry (the 8x8 kernels
# ignore CNAME, so their fixed name is renamed with -D as well), the two adapters
# with a config header naming the dispatch and IME sources, and the IME
# folder's rvv_fallback.c. RQ2's kernel flags are kept for the RQ2 units.
#
#   S6_RVV_KERNEL   igemm_kernel_{8x4,8x8}_zvl256b_lmul{mf8,mf4,mf2,1,2}_unroll{1,2,4,8}
#   S6_IME_KERNEL   ime_kernel_{8x4,8x8}_zvl256b_lmul1_unroll{1,2,4,8} (lmul1 only, as RQ2)
# Defaults are RQ2's build.py defaults.

S6_RVV_KERNEL ?= igemm_kernel_8x4_zvl256b_lmulmf8_unroll2
S6_IME_KERNEL ?= ime_kernel_8x4_zvl256b_lmul1_unroll1

S6       = int8_backends
S6R      = ../kernels/int8_gemm_rvv_ime
S6_RT    = $(word 3,$(subst _, ,$(S6_RVV_KERNEL)))
S6_IT    = $(word 3,$(subst _, ,$(S6_IME_KERNEL)))
S6_RVV_SRC = $(S6R)/GEMM_RVV_FP32_INT8_$(S6_RT)_Baseline/RVV_IGEMM_INT8_I8I32_$(S6_RT)/$(S6_RVV_KERNEL)/$(S6_RVV_KERNEL)_i8i32.c
S6_IME_DIR = $(S6R)/IME_NATIVE_KERNELS/IME_GEMM_INT8_I8I32_$(S6_IT)_NATIVE/$(S6_IME_KERNEL)
S6_IME_SRC = $(S6_IME_DIR)/$(S6_IME_KERNEL).c
S6_DISPATCH = $(S6R)/HETEROGENEOUS_RVV_IME_OPENMP_GEMM/src/openmp_kernel_dispatch.h

# RQ2's flags (build.py), without -fopenmp (not used by these units)
S6_KFLAGS = -O3 -std=c11 -Wall -Wextra -Wno-unused-function -Wno-unknown-pragmas \
            -march=rv64gcv_zvl256b -mabi=lp64d

# $(1) = output dir, $(2) = compiler, $(3) = extra link flags.
# One variant per make call; objects and test in $(1)/s6/<rvv>__<ime>/.
S6_VDIR = s6/$(S6_RVV_KERNEL)__$(S6_IME_KERNEL)
S6_OBJS = rvv_adapter.o ime_adapter.o rvv_kernel.o ime_rvv_fallback.o s6_backends.o
define S6_RULES
$(1)/$(S6_VDIR)/s6.stamp: $(S6_RVV_SRC) $(S6_IME_SRC) $(S6)/s6_backends.c $(S6)/s6_backends.h $(S6)/s6.mk
	mkdir -p $(1)/$(S6_VDIR)
	printf '#define BENCH_RVV_NR %s\n#define BENCH_DISPATCH_SOURCE "%s"\n#define BENCH_IME_SOURCE "%s"\n' \
	  "$(lastword $(subst x, ,$(S6_RT)))" "$(S6_DISPATCH)" "$(S6_IME_SRC)" > $(1)/$(S6_VDIR)/config.h
	$(2) $(S6_KFLAGS) -I. -I$(S6R)/benchmarking/src -include $(1)/$(S6_VDIR)/config.h -c $(S6R)/benchmarking/src/rvv_adapter.c -o $(1)/$(S6_VDIR)/rvv_adapter.o
	$(2) $(S6_KFLAGS) -I. -I$(S6R)/benchmarking/src -include $(1)/$(S6_VDIR)/config.h -c $(S6R)/benchmarking/src/ime_adapter.c -o $(1)/$(S6_VDIR)/ime_adapter.o
	$(2) $(S6_KFLAGS) -DCNAME=bench_rvv_entry -D$(S6_RVV_KERNEL)_i8i32=bench_rvv_entry -c $(S6_RVV_SRC) -o $(1)/$(S6_VDIR)/rvv_kernel.o
	$(2) $(S6_KFLAGS) -c $(S6_IME_DIR)/rvv_fallback.c -o $(1)/$(S6_VDIR)/ime_rvv_fallback.o
	$(2) $(CFLAGS_ALL) -march=rv64gcv_zvl256b -mabi=lp64d $(INC) -I$(S6) -I$(S6R)/benchmarking/src \
	  -DS6_RVV_KERNEL_NAME='"$(S6_RVV_KERNEL)"' -DS6_IME_KERNEL_NAME='"$(S6_IME_KERNEL)"' \
	  -c $(S6)/s6_backends.c -o $(1)/$(S6_VDIR)/s6_backends.o
	touch $$@
$(1)/$(S6_VDIR)/test_s6: $(S6)/test_s6.c $(1)/$(S6_VDIR)/s6.stamp $(S4) $(S1) $(S0)
	$(2) $(CFLAGS_ALL) -march=rv64gcv_zvl256b -mabi=lp64d $(INC) -I$(S6) $(3) \
	  $(S6)/test_s6.c $(S4) $(S1) $(S0) $(addprefix $(1)/$(S6_VDIR)/,$(S6_OBJS)) -o $$@ -lm
endef
