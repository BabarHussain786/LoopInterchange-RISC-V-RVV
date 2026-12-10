#!/bin/bash
# Mutation check of test_oz2_rvv: 11 deliberate one-line errors in oz2_rvv.c
# (each a plausible porting mistake). Revision 2026-12: mutations 7-11 follow the
# division-free Garner, Barrett reduction and reciprocal tables. The test must report FAIL for every one.
# Needs a RISC-V cross compiler (RVCC) and qemu-riscv64. Takes a few minutes.
T=$(mktemp -d)
cd "$(dirname "$0")/.."
RF="-std=c11 -D_GNU_SOURCE -O2 -ffp-contract=off -frounding-math -march=rv64gcv -mabi=lp64d -static -Iinput_generators -Iozaki_scheme2/src"
REST="-fopenmp -fno-optimize-sibling-calls rvv_conversion/test_oz2_rvv.c rvv_conversion/oz2_rvv_v1.c ozaki_scheme2/src/oz2.c ozaki_scheme2/src/oz2_crt.c input_generators/inputs.c"
mut(){ id=$1; python3 -c "
import sys;s=open('rvv_conversion/oz2_rvv.c').read();o,n=sys.argv[1],sys.argv[2];assert o in s,o;open('"$T"/mut$id.c','w').write(s.replace(o,n,1))" "$2" "$3" || return
 ${RVCC:-riscv64-linux-gnu-gcc-14} $RF "$T"/mut$id.c $REST -o "$T"/mut$id -lm 2>"$T"/mut$id.err || { echo "== $4: BUILD FAIL"; head -3 "$T"/mut$id.err; return; }
 r=$(qemu-riscv64 -cpu rv64,v=true,vext_spec=v1.0,vlen=256 "$T"/mut$id | grep -E "^FAIL V" | cut -c1-24 | tr '\n' ' ')
 echo "== $4: ${r:-NOT DETECTED}"; }
mut 1 "a = __riscv_vfmul_vv_f64m2(a, vf2, vl);" "" "skip f2" &
mut 2 "fesetround(FE_UPWARD);   /* the vector" "fesetround(FE_TONEAREST);   /* the vector" "round to nearest" &
mut 3 "r = __riscv_vrsub_vx_u64m2_mu(flip, r, r, m, vl);" "" "no sign flip" &
mut 4 "lt = __riscv_vmor_mm_b32(lt, __riscv_vmand_mm_b32(eq, __riscv_vmsltu_vx_u32m1_b32(w, half[i], vl), vl), vl);" "lt = __riscv_vmor_mm_b32(lt, __riscv_vmand_mm_b32(eq, __riscv_vmsleu_vx_u32m1_b32(w, half[i], vl), vl), vl);" "centring <=" &
mut 5 "s = __riscv_vfadd_vv_f64m2(s, __riscv_vfmul_vv_f64m2(a, a, vl), vl);" "s = __riscv_vfmacc_vv_f64m2(s, a, a, vl);" "FMA" &
mut 6 "ls = __riscv_vmin_vx_i64m2(ls, P2_MAX, vl);" "ls = __riscv_vmin_vx_i64m2(ls, 62, vl);" "pow2 clamp 62" &
mut 7 "garner_off[t] = m * ((256u + m - 1) / m);" "garner_off[t] = 0;" "Garner no offset" &
mut 8 "const uint64_t R = rcp64[t], off = red_off[t];" "const uint64_t R = rcp64[t], off = 0;" "reduce no offset" &
mut 9 "rcp32[t] = UINT32_MAX / m + 1;" "rcp32[t] = UINT32_MAX / m;" "rcp32 off by one" &
# A slightly small rcp64 (UINT64_MAX / m, or - 1) is an equivalent mutant: the quotient is one short only
# when y is a multiple of m, the remainder is then m instead of 0, and the centring (r - m when 2r >= m)
# and the final -m of the reduction map m to 0 (same bits). Mutation 10 uses a wrong table entry instead.
mut 10 "const vuint64m2_t q = __riscv_vmulhu_vx_u64m2(y, rcp64[t], vl);" "const vuint64m2_t q = __riscv_vmulhu_vx_u64m2(y, rcp64[t ? t - 1 : 1], vl);" "rcp64 wrong modulus" &
mut 11 "s = __riscv_vsub_vx_u32m4_mu(__riscv_vmsgeu_vx_u32m4_b8(s, (uint32_t)m, vl), s, s, (uint32_t)m, vl);" "" "reduce no final -m" &
wait
rm -rf "$T"
