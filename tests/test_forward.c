/*
 * MODULE:     test_forward
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Run a .yolocl model on the reference input written by
 *             yolocl-export --dump-ref and compare every network output with
 *             the PyTorch reference.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <time.h>

#include "yolocl.h"

static double now_ms_(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

/* Load a little-endian float32 C-order .npy file. */
static float *load_npy(const char *path, long *n)
{
    FILE *f = fopen(path, "rb");
    unsigned char pre[10];
    char *hdr, *p;
    unsigned hl;
    long cnt = 1;
    float *d;

    if (!f || fread(pre, 1, 10, f) != 10 || memcmp(pre, "\x93NUMPY", 6)) {
        if (f)
            fclose(f);
        return NULL;
    }
    hl = pre[8] | (pre[9] << 8);
    hdr = calloc(hl + 1, 1);
    if (fread(hdr, 1, hl, f) != hl || !strstr(hdr, "'<f4'") ||
        strstr(hdr, "'fortran_order': True")) {
        free(hdr);
        fclose(f);
        return NULL;
    }
    p = strchr(strstr(hdr, "'shape'"), '(') + 1;
    while (*p && *p != ')') {
        char *e;
        long v = strtol(p, &e, 10);

        if (e == p) {
            p++;
            continue;
        }
        cnt *= v;
        p = e;
    }
    free(hdr);
    d = malloc(cnt * sizeof(float));
    if (fread(d, sizeof(float), cnt, f) != (size_t)cnt) {
        free(d);
        d = NULL;
    }
    fclose(f);
    *n = cnt;
    return d;
}

int main(int argc, char **argv)
{
    char err[1024], path[1024];
    yolocl_ctx_options o;
    yolocl_ctx *ctx;
    yolocl_model *m;
    float *x;
    long n;
    int fail = 0, reps = argc > 4 ? atoi(argv[4]) : 1;

    if (argc < 3) {
        fprintf(stderr, "usage: %s model.yolocl refdir [device] [reps]\n",
                argv[0]);
        return 2;
    }
    yolocl_ctx_options_default(&o);
    o.device = argc > 3 ? argv[3] : NULL;
    o.verbose = 1;
    ctx = yolocl_ctx_create(&o, err, sizeof(err));
    if (!ctx) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    m = yolocl_model_load(ctx, argv[1], err, sizeof(err));
    if (!m) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    snprintf(path, sizeof(path), "%s/input.npy", argv[2]);
    x = load_npy(path, &n);
    if (!x) {
        fprintf(stderr, "cannot read %s\n", path);
        return 1;
    }
    double t0 = 0;

    for (int r = 0; r < reps; r++) {
        if (r == 1) {
            yolocl_reset_profile(ctx);
            t0 = now_ms_();
        }
        if (yolocl_forward(m, x, err, sizeof(err)) < 0) {
            fprintf(stderr, "forward: %s\n", err);
            return 1;
        }
    }
    if (reps > 1)
        printf("  forward: %.2f ms (mean of %d after a warm-up)\n",
               (now_ms_() - t0) / (reps - 1), reps - 1);
    for (int i = 0; yolocl_output_name(m, i); i++) {
        const char *name = yolocl_output_name(m, i);
        long nr, no = yolocl_output(m, name, NULL, 0);
        float *ref, *out = malloc(no * sizeof(float));
        double maxerr = 0, maxref = 0;

        snprintf(path, sizeof(path), "%s/%s.npy", argv[2], name);
        ref = load_npy(path, &nr);
        if (!ref || nr != no) {
            fprintf(stderr, "%s: missing or wrong size reference\n", name);
            fail = 1;
            continue;
        }
        yolocl_output(m, name, out, no);
        for (long k = 0; k < no; k++) {
            double e = fabs((double)out[k] - ref[k]);

            if (!(e <= maxerr))
                maxerr = isnan(e) ? INFINITY : e;
            if (fabs(ref[k]) > maxref)
                maxref = fabs(ref[k]);
        }
        printf("  %-24s max abs err %.3g (relative %.3g)\n", name, maxerr,
               maxerr / (maxref + 1e-6));
        if (!(maxerr / (maxref + 1e-6) < 1e-3))
            fail = 1;
        free(ref);
        free(out);
    }
    yolocl_print_profile(ctx, stdout);
    yolocl_model_free(m);
    yolocl_ctx_destroy(ctx);
    free(x);
    printf("%s\n", fail ? "FAIL" : "OK");
    return fail;
}
