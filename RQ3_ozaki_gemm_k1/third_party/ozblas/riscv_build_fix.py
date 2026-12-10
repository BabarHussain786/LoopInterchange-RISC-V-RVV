# RISC-V build fix for OzBLAS (github.com/mukunoki/ozblas, MIT licence), applied
# to the OzBLAS clone only: hides x86 intrinsics behind !ARM and maps the
# __float128 math names to long double (CPU_ARCH=ARM makes __float128 = long double).
import os
import sys
root = sys.argv[1]
p = os.path.join(root, 'src/cpu/eft.h'); s = open(p).read()
if 'RISCV_FIX' not in s:
    s = s.replace('#include <immintrin.h>', '#if !defined(ARM) // RISCV_FIX\n#include <immintrin.h>\n#endif', 1)
    L = s.split('\n'); out = []; i = 0
    while i < len(L):
        if L[i].startswith('__inline__'):
            j = i
            while not L[j].startswith('}'):
                j += 1
            b = L[i:j + 1]
            out += (['#if !defined(ARM)'] + b + ['#endif']) if any('__m' in l or '_mm' in l for l in b) else b
            i = j + 1
        else:
            out.append(L[i]); i += 1
    open(p, 'w').write('\n'.join(out))
p = os.path.join(root, 'src/cpu/ozblas_common.h'); s = open(p).read()
if 'RISCV_FIX' not in s:
    s = s.replace('#define FLT128_MIN LDBL_MIN', '#define FLT128_MIN LDBL_MIN\n#define fmaq fmal // RISCV_FIX\n'
                  '#define fabsq fabsl\n#define scalbnq scalbnl\n#define log2q log2l', 1)
    open(p, 'w').write(s)
print('PATCHED')
