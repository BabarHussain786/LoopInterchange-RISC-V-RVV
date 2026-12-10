# S9 programs, included by ../Makefile (after s6.mk; paths relative to src).
S9P = campaign_tools/programs
S9_HDR = $(S9P)/s9_select.h

$(H)/oz2_gate: $(S9P)/oz2_gate.c $(S9_HDR) $(S4) $(S1) $(S0) | $(H)
	$(CC) $(CFLAGS_ALL) $(INC) $(S9P)/oz2_gate.c $(S4) $(S1) $(S0) -o $@ -lm
$(H)/oz2_time: $(S9P)/oz2_time.c $(S9_HDR) $(S4) $(S1) $(S0) | $(H)
	$(CC) $(CFLAGS_ALL) $(INC) $(S9P)/oz2_time.c $(S4) $(S1) $(S0) -o $@ -lm
$(H)/oz2_accuracy: $(S9P)/oz2_accuracy.c $(S4) $(S2) $(S1) $(S0) | $(H)
	$(CC) $(CFLAGS_ALL) $(INC) $(S9P)/oz2_accuracy.c $(S4) $(S2) $(S1) $(S0) -o $@ $(MPLIBS)

# RISC-V: with the S6 back-ends (selected RQ2 kernels), the S7 stages and the S8
# heterogeneous back-end (OpenMP)
# $(1) output dir, $(2) compiler, $(3) extra link flags
define S9_RULES
$(1)/$(S6_VDIR)/oz2_gate: $(S9P)/oz2_gate.c $(S9_HDR) $(1)/$(S6_VDIR)/s6.stamp $(S7) $(S4) $(S1) $(S0) $(S8)/s8_hetero.c $(S8)/s8_hetero.h
	$(2) $(CFLAGS_ALL) -march=rv64gcv_zvl256b -mabi=lp64d -fopenmp -DS9_WITH_S6 -DS9_WITH_S7 -DS9_WITH_S8 $(INC) -I$(S6) -I$(S8) $(3) \
	  $(S9P)/oz2_gate.c $(S8)/s8_hetero.c $(S7) $(S4) $(S1) $(S0) $(addprefix $(1)/$(S6_VDIR)/,$(S6_OBJS)) -o $$@ -lm
$(1)/$(S6_VDIR)/oz2_time: $(S9P)/oz2_time.c $(S9_HDR) $(1)/$(S6_VDIR)/s6.stamp $(S7) $(S4) $(S1) $(S0) $(S8)/s8_hetero.c $(S8)/s8_hetero.h
	$(2) $(CFLAGS_ALL) -march=rv64gcv_zvl256b -mabi=lp64d -fopenmp -DS9_WITH_S6 -DS9_WITH_S7 -DS9_WITH_S8 $(INC) -I$(S6) -I$(S8) $(3) \
	  $(S9P)/oz2_time.c $(S8)/s8_hetero.c $(S7) $(S4) $(S1) $(S0) $(addprefix $(1)/$(S6_VDIR)/,$(S6_OBJS)) -o $$@ -lm
endef
