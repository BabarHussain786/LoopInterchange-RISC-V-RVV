# S8 build rules, included by ../Makefile after s6.mk (paths relative to src).
S8 = heterogeneous_split
# $(1) output dir, $(2) compiler, $(3) extra link flags
define S8_RULES
$(1)/$(S6_VDIR)/test_s8: $(S8)/test_s8.c $(S8)/s8_hetero.c $(S8)/s8_hetero.h $(1)/$(S6_VDIR)/s6.stamp $(S4) $(S1) $(S0)
	$(2) $(CFLAGS_ALL) -march=rv64gcv_zvl256b -mabi=lp64d -fopenmp $(INC) -I$(S6) -I$(S8) $(3) \
	  $(S8)/test_s8.c $(S8)/s8_hetero.c $(S4) $(S1) $(S0) $(addprefix $(1)/$(S6_VDIR)/,$(S6_OBJS)) -o $$@ -lm
endef
