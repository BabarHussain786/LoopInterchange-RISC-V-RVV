#!/bin/bash
# Applies the two documented build-copy changes. Never run on src.
#   1. OZ_IME_CPUS / OZ_RVV_CPUS: CPU list per worker group (S8). Without the
#      variables the K1 defaults (IME 0-3, RVV 4-7) stay unchanged.
#   2. OZ_FORCE_IME (only when FORCE_IME=1, K3): the IME kernel's cpu-ai
#      marker test also accepts the core when OZ_FORCE_IME is set. Needed on
#      the K3 X100 cores, which execute IME but carry no marker.
# Usage: apply_patches.sh <kernel copy> <FORCE_IME 0|1> <IME kernel name>
set -euo pipefail
K="$1"; FORCE="$2"; IMEK="$3"
[ -f "$K/Makefile" ] || { echo "apply_patches: $K is not a kernel copy"; exit 1; }
[ -d "$K/../benchmarks" ] && { echo "apply_patches: refusing to patch the original source tree"; exit 1; }

S8="$K/heterogeneous_split/s8_hetero.c"
if ! grep -q OZ_IME_CPUS "$S8"; then
python3 - "$S8" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
s = s.replace('#include <string.h>\n', '#include <string.h>\n#include <stdlib.h>\n', 1)
old = "    x->ime_share = ime_share;\n"
new = ('    /* build-copy patch (benchmarks/patches): CPU lists per group */\n'
       '    for (int g = 0; g < 2; g++) {\n'
       '        const char *e = getenv(g ? "OZ_RVV_CPUS" : "OZ_IME_CPUS");\n'
       '        if (!e || !*e) continue;\n'
       '        char *d = strdup(e); int w = 0;\n'
       '        for (char *t = strtok(d, ","); t && w < S8_MAX_WORKERS; t = strtok(NULL, ","))\n'
       '            (g ? x->rvv_cpus : x->ime_cpus)[w++] = atoi(t);\n'
       '        free(d);\n'
       '    }\n' + old)
assert s.count(old) == 1
s = s.replace(old, new, 1)
open(p, "w").write(s)
PY
fi
[ "$(grep -c OZ_IME_CPUS "$S8")" = 1 ] || { echo "apply_patches: core-list patch failed"; exit 1; }
echo "patch 1 (core lists): ok"

if [ "$FORCE" = 1 ]; then
  F=$(find "$K/../kernels/int8_gemm_rvv_ime" -name "${IMEK}.c" | head -1)
  [ -n "$F" ] || { echo "apply_patches: IME kernel $IMEK not found"; exit 1; }
  if ! grep -q OZ_FORCE_IME "$F"; then
    sed -i '/^static int cpu_has_ime(int cpu)/,/^}/ s/if (cpu < 0) return 0;/if (cpu < 0) return 0;\n    if (getenv("OZ_FORCE_IME")) return 1;/' "$F"
  fi
  [ "$(grep -c OZ_FORCE_IME "$F")" = 1 ] || { echo "apply_patches: force-IME patch failed"; exit 1; }
  echo "patch 2 (force IME, $IMEK): ok"
fi
