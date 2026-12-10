/* Tests of the S0 harness. Prints PASS/FAIL per check; exit code 0 only if all pass. */
#include "harness.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int fails;
#define CHECK(cond, what)                                                         \
    do {                                                                          \
        printf("%s %s\n", (cond) ? "PASS" : "FAIL", what);                        \
        if (!(cond)) fails++;                                                     \
    } while (0)

int main(void)
{
    /* timer: monotonic, positive resolution */
    const double t0 = oz_now();
    double t1 = t0;
    for (int i = 0; i < 1000000 && t1 == t0; i++)
        t1 = oz_now();
    CHECK(t1 > t0, "timer advances");
    CHECK(oz_timer_resolution() > 0 && oz_timer_resolution() < 1e-3, "timer resolution below 1 ms");

    /* allocation: alignment and overflow guard */
    double *p = oz_alloc(1000, sizeof(double));
    CHECK(p && ((uintptr_t)p % 64) == 0, "allocation is 64-byte aligned");
    oz_free(p);
    CHECK(oz_alloc(SIZE_MAX / 2, 4) == NULL, "allocation size overflow is refused");

    /* pinning to the current CPU succeeds and keeps the CPU */
    const int cpu = oz_current_cpu();
    CHECK(cpu >= 0 && oz_pin_to_cpu(cpu) == 0 && oz_current_cpu() == cpu, "pinning");

    /* JSON: round trip of %.17g, escaping, non-finite as strings */
    char buf[512];
    FILE *f = fmemopen(buf, sizeof buf, "w");
    oz_json j;
    oz_json_begin(&j, f);
    oz_json_str(&j, "s", "a\"b\\c");
    oz_json_double(&j, "x", 0.1);
    oz_json_double(&j, "y", INFINITY);
    oz_json_int(&j, "i", -5);
    oz_json_bool(&j, "b", 1);
    oz_json_end(&j);
    fclose(f);
    CHECK(!strcmp(buf, "{\"s\":\"a\\\"b\\\\c\",\"x\":0.10000000000000001,\"y\":\"inf\",\"i\":-5,\"b\":true}\n"),
          "JSON line format");
    double back = strtod(strstr(buf, "\"x\":") + 4, NULL);
    CHECK(back == 0.1, "%.17g round trip of a double");

    /* CSV (roadmap S0): header, quoting, %.17g round trip, field count */
    {
        char cb[512];
        FILE *g = fmemopen(cb, sizeof cb, "w");
        static const char *const cols[] = {"class", "nmod", "max_rel", "note"};
        oz_csv c;
        oz_csv_begin(&c, g, cols, 4);
        oz_csv_str(&c, "uniform");
        oz_csv_int(&c, 14);
        oz_csv_double(&c, 0.1);
        oz_csv_str(&c, "a,\"b\"");
        const int r1 = oz_csv_end_row(&c);
        oz_csv_str(&c, "x");
        oz_csv_double(&c, -INFINITY);
        const int r2 = oz_csv_end_row(&c);   /* 2 fields: error */
        fclose(g);
        CHECK(!strcmp(cb, "class,nmod,max_rel,note\nuniform,14,0.10000000000000001,\"a,\"\"b\"\"\"\nx,-inf\n"),
              "CSV format (header, RFC 4180 quoting, %.17g, -inf)");
        CHECK(r1 == 0 && r2 == -1 && c.errors == 1, "CSV row with a wrong number of fields is reported");
        const char *line2 = strchr(cb, '\n') + 1;
        CHECK(strtod(strchr(line2, ',') + 4, NULL) == 0.1, "CSV %.17g round trip of a double");
    }

    oz_write_environment(stdout, "test_harness", "");
    printf("%s: %d failure(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
