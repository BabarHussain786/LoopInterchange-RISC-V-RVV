/*
 * OzBLAS accuracy on the exp02 inputs (revision 2026-12-07).
 *
 * Same inputs (oz_generate, same class, parameter, size, seed), same exact
 * reference (MPFR, oz_reference_compute) and same metrics (oz_metrics_compute)
 * as oz2_accuracy, so the OzBLAS rows can be put next to the Scheme II rows.
 * Columns: the oz2_accuracy columns, then nsplit_a, nsplit_b, nsplit_c.
 *
 * Methods (OzBLAS = Ozaki scheme I, commit a6f6198, testing defaults:
 * nSplitMax 0 = as many slices as needed, splitMode 0, reproMode 0, sumMode 0):
 *   ozblas_dgemm_fast0   FP64 slices, full accuracy (fastMode 0)
 *   ozblas_dgemm_fast1   FP64 slices, fast mode
 *   ozblas_dsgemm_fast0  FP32 slices, full accuracy
 *   ozblas_dsgemm_fast1  FP32 slices, fast mode
 *
 * The matrices are row-major and OzBLAS is column-major: C^T = B^T A^T is
 * computed (no copy; the same products).
 *
 * Usage: ozblas_accuracy [--classes all|uniform,...] [--sizes 64,128] [--seeds 5]
 *        [--work-gb 4] [--out file.csv]
 */
extern "C" {
#include "harness.h"
#include "inputs.h"
#include "mpfr_reference.h"
}
#include "ozblas.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<long> parse_list(const char *s)
{
    std::vector<long> v;
    std::string d(s);
    size_t p = 0;
    while (p <= d.size()) {
        size_t q = d.find(',', p);
        if (q == std::string::npos) q = d.size();
        if (q > p) v.push_back(atol(d.substr(p, q - p).c_str()));
        p = q + 1;
    }
    return v;
}

int main(int argc, char **argv)
{
    const char *classes = "all", *sizes_s = "64,128,256,512", *out = NULL;
    long nseeds = 5;
    double work_gb = 4;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--classes") && i + 1 < argc) classes = argv[++i];
        else if (!strcmp(argv[i], "--sizes") && i + 1 < argc) sizes_s = argv[++i];
        else if (!strcmp(argv[i], "--seeds") && i + 1 < argc) nseeds = atol(argv[++i]);
        else if (!strcmp(argv[i], "--work-gb") && i + 1 < argc) work_gb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else { fprintf(stderr, "usage: %s [--classes] [--sizes] [--seeds] [--work-gb] [--out]\n", argv[0]); return 2; }
    }
    std::vector<oz_class> cls;
    if (!strcmp(classes, "all")) {
        for (int c = 0; c < OZ_NUM_CLASSES; c++) cls.push_back((oz_class)c);
    } else {
        std::string d(classes);
        size_t p = 0;
        while (p <= d.size()) {
            size_t q = d.find(',', p);
            if (q == std::string::npos) q = d.size();
            const int c = oz_class_from_name(d.substr(p, q - p).c_str());
            if (c < 0) { fprintf(stderr, "unknown class %s\n", d.substr(p, q - p).c_str()); return 2; }
            cls.push_back((oz_class)c);
            p = q + 1;
        }
    }
    const std::vector<long> sizes = parse_list(sizes_s);

    FILE *f = out ? fopen(out, "w") : stdout;
    if (!f) { perror(out); return 1; }
    static const char *const COLS[] = {"method", "moduli", "int8_products", "class", "param", "n", "seed",
                                       "max_rel", "max_scaled", "max_scaled_zero", "norm_rel", "nonfinite",
                                       "zero_entries", "t_s", "status", "nsplit_a", "nsplit_b", "nsplit_c"};
    oz_csv c;
    oz_csv_begin(&c, f, COLS, (int)(sizeof COLS / sizeof COLS[0]));

    ozblasHandle_t h;
    ozblasCreate(&h, (uint64_t)(work_gb * 1e9));
    int fails = 0;
    for (oz_class cl : cls)
        for (long n : sizes)
            for (long seed = 1; seed <= nseeds; seed++) {
                const double param = oz_class_default_param(cl);
                double *A = (double *)oz_alloc((size_t)(n * n), 8), *B = (double *)oz_alloc((size_t)(n * n), 8);
                double *C = (double *)oz_alloc((size_t)(n * n), 8);
                oz_reference ref;
                if (!A || !B || !C || oz_generate(cl, param, (uint64_t)seed, (int)n, (int)n, (int)n, A, B) ||
                    oz_reference_compute((int)n, (int)n, (int)n, A, B, &ref)) {
                    fprintf(stderr, "cannot prepare %s n=%ld seed=%ld\n", oz_class_name(cl), n, seed);
                    fails++;
                    oz_free(A); oz_free(B); oz_free(C);
                    continue;
                }
                for (int ds = 0; ds < 2; ds++)
                    for (int fast = 0; fast < 2; fast++) {
                        h.nSplitMax = 0; h.splitMode = 0; h.fastMode = fast; h.reproMode = 0;
                        h.sumMode = 0; h.useBatchedGemmFlag = 0; h.splitEpsMode = 0; h.precxFlag = 0;
                        memset(C, 0, sizeof(double) * (size_t)(n * n));
                        const int N = (int)n;
                        const double t0 = oz_now();
                        const int32_t rc = ds
                            ? ozblasRgemm<double, float, float>(&h, 'N', 'N', N, N, N, 1.0, B, N, A, N, 0.0, C, N)
                            : ozblasRgemm<double, double, double>(&h, 'N', 'N', N, N, N, 1.0, B, N, A, N, 0.0, C, N);
                        const double t = oz_now() - t0;
                        oz_metrics m;
                        oz_metrics_compute(&ref, C, &m);
                        char method[64];
                        snprintf(method, sizeof method, "ozblas_%s_fast%d", ds ? "dsgemm" : "dgemm", fast);
                        oz_csv_str(&c, method);
                        oz_csv_str(&c, "");
                        oz_csv_str(&c, "");
                        oz_csv_str(&c, oz_class_name(cl));
                        oz_csv_double(&c, param);
                        oz_csv_int(&c, n);
                        oz_csv_int(&c, seed);
                        oz_csv_double(&c, m.max_rel);
                        oz_csv_double(&c, m.max_scaled);
                        oz_csv_double(&c, m.max_scaled_zero);
                        oz_csv_double(&c, m.norm_rel);
                        oz_csv_int(&c, m.nonfinite);
                        oz_csv_int(&c, m.zero_entries);
                        oz_csv_double(&c, t);
                        oz_csv_str(&c, rc == 0 ? "ok" : "error");
                        oz_csv_double(&c, h.nSplitA);
                        oz_csv_double(&c, h.nSplitB);
                        oz_csv_double(&c, h.nSplitC);
                        oz_csv_end_row(&c);
                        fflush(f);
                        fails += rc != 0;
                    }
                oz_reference_free(&ref);
                oz_free(A); oz_free(B); oz_free(C);
            }
    ozblasDestroy(&h);
    if (f != stdout) fclose(f);
    return fails ? 1 : 0;
}
