/*
 * MODULE:     libyolocl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Convolution on the host with BLAS for the cpu profile. PoCL
 *             runs the OpenCL convolution far below the CPU's peak, while
 *             an optimised sgemm reaches most of it; the buffers of the cpu
 *             profile live in host memory, so mapping them costs no copy.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "internal.h"

#ifdef YOLOCL_HAVE_CBLAS

#include <cblas.h>

int hostconv_available(void)
{
    return 1;
}

/* Floats of im2col scratch per thread block (2 MiB, about the L2 size). */
#define COL_BUDGET (512L << 10)

static int overlaps(long a, long na, long b, long nb)
{
    return a < b + nb && b < a + na;
}

/* One block of output pixels [n0, n0 + n) of group gi: im2col (unless the
 * convolution is 1x1 without stride or padding), sgemm, epilogue. Runs in
 * one thread, with a single-threaded BLAS: one thread pool for the whole
 * convolution, and the block stays in cache from im2col to the epilogue. */
static void conv_block(const struct yop *op, const float *Xg, const float *Wg,
                       const float *bias, const float *Rg, float *Yg, int Kg,
                       int cg, long N, long n0, int n, int direct, float *col)
{
    const int H = op->H, W = op->W, Wo = op->Wo, kw = op->kw;
    const int Kd = cg * op->kh * kw;
    const long HW = (long)H * W;

    if (direct)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Kg, n, cg, 1.0f,
                    Wg, Kd, Xg + n0, (int)HW, 0.0f, Yg + n0, (int)N);
    else {
        /* Row (ky * kw + kx) * cg + ci matches the weights [K, kh, kw, cg]. */
        for (int r = 0; r < Kd; r++) {
            const int ci = r % cg, kk = r / cg;
            const int ky = kk / kw, kx = kk % kw;
            const float *Xc = Xg + (long)ci * HW;
            float *d = col + (long)r * n;

            for (int q = 0; q < n; q++) {
                const long o = n0 + q;
                const int oy = (int)(o / Wo), ox = (int)(o % Wo);
                const int iy = oy * op->sh - op->ph + ky * op->dh;
                const int ix = ox * op->sw - op->pw + kx * op->dw;

                d[q] = iy >= 0 && iy < H && ix >= 0 && ix < W
                           ? Xc[(long)iy * W + ix]
                           : 0.0f;
            }
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Kg, n, Kd, 1.0f,
                    Wg, Kd, col, n, 0.0f, Yg + n0, (int)N);
    }
    /* Epilogue: bias, SiLU, then the residual, as the kernels do. */
    if (!bias && !op->act && !Rg)
        return;
    for (int k = 0; k < Kg; k++) {
        const float b = bias ? bias[k] : 0.0f;
        float *y = Yg + (long)k * N + n0;
        const float *rr = Rg ? Rg + (long)k * N + n0 : NULL;

        for (int q = 0; q < n; q++) {
            float v = y[q] + b;

            if (op->act == 1)
                v = v / (1.0f + expf(-v));
            if (rr)
                v += rr[q];
            y[q] = v;
        }
    }
}

/* A small thread pool whose idle workers sleep on a condition variable.
 * OpenMP's default policy keeps its threads spinning after a parallel
 * region, which takes the cores from PoCL running the kernels between two
 * convolutions (yolo26n-seg: 281 ms against 157 ms with sleeping threads);
 * a library cannot change that policy once libgomp is loaded. */
struct conv_job {
    const struct yop *op;
    const float *X, *Wt, *R;
    float *Y;
    int g, cg, Kg, Kd, direct;
    long N, HW, nb, nblk;
};

static struct {
    int n; /* Threads, the caller included. */
    pthread_mutex_t mu;
    pthread_cond_t go, done;
    long gen;
    int busy; /* Workers still running the current job. */
    const struct conv_job *job;
    atomic_long next;
    atomic_int fail;
    float **col; /* Scratch per thread. */
    size_t *col_n;
} pool = {.mu = PTHREAD_MUTEX_INITIALIZER,
          .go = PTHREAD_COND_INITIALIZER,
          .done = PTHREAD_COND_INITIALIZER};

static void run_blocks(const struct conv_job *j, int tid)
{
    const long tot = (long)j->g * j->nblk;
    long t;

    if (!j->direct && pool.col_n[tid] < (size_t)j->Kd * j->nb) {
        free(pool.col[tid]);
        pool.col_n[tid] = (size_t)j->Kd * j->nb;
        pool.col[tid] = malloc(sizeof(float) * pool.col_n[tid]);
        if (!pool.col[tid]) {
            pool.col_n[tid] = 0;
            atomic_store(&pool.fail, 1);
            return;
        }
    }
    while ((t = atomic_fetch_add(&pool.next, 1)) < tot) {
        const int gi = (int)(t / j->nblk);
        const long n0 = (t % j->nblk) * j->nb;
        const int n = (int)(n0 + j->nb <= j->N ? j->nb : j->N - n0);

        conv_block(j->op, j->X + (long)gi * j->cg * j->HW,
                   j->Wt + j->op->w + (long)gi * j->Kg * j->Kd,
                   j->op->b >= 0 ? j->Wt + j->op->b + (long)gi * j->Kg : NULL,
                   j->R ? j->R + (long)gi * j->Kg * j->N : NULL,
                   j->Y + (long)gi * j->Kg * j->N, j->Kg, j->cg, j->N, n0, n,
                   j->direct, pool.col[tid]);
    }
}

static void *worker(void *arg)
{
    const int tid = (int)(long)arg;
    long seen = 0;

    for (;;) {
        const struct conv_job *j;

        pthread_mutex_lock(&pool.mu);
        while (pool.gen == seen)
            pthread_cond_wait(&pool.go, &pool.mu);
        seen = pool.gen;
        j = pool.job;
        pthread_mutex_unlock(&pool.mu);
        run_blocks(j, tid);
        pthread_mutex_lock(&pool.mu);
        if (--pool.busy == 0)
            pthread_cond_signal(&pool.done);
        pthread_mutex_unlock(&pool.mu);
    }
    return NULL;
}

static int pool_create(long n);

/* Start the workers once: $YOLOCL_THREADS, else every online CPU. */
static int pool_start(void)
{
    static pthread_mutex_t once = PTHREAD_MUTEX_INITIALIZER;
    const char *e = getenv("YOLOCL_THREADS");
    long n = e ? atol(e) : sysconf(_SC_NPROCESSORS_ONLN);
    int rc;

    pthread_mutex_lock(&once);
    rc = pool.n ? 0 : pool_create(n);
    pthread_mutex_unlock(&once);
    return rc;
}

static int pool_create(long n)
{
    n = n < 1 ? 1 : n > 256 ? 256 : n;
    pool.col = calloc((size_t)n, sizeof(float *));
    pool.col_n = calloc((size_t)n, sizeof(size_t));
    if (!pool.col || !pool.col_n)
        return -1;
    for (long i = 1; i < n; i++) {
        pthread_t t;
        pthread_attr_t a;

        pthread_attr_init(&a);
        pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&t, &a, worker, (void *)i) != 0) {
            pthread_attr_destroy(&a);
            n = i; /* Run with the threads that started. */
            break;
        }
        pthread_attr_destroy(&a);
    }
    pool.n = (int)n;
    /* The parallelism is ours: a multi-threaded BLAS on top of it and of
     * PoCL's threads only contends. */
    openblas_set_num_threads(1);
    return 0;
}

/* One job at a time: the pool is shared by every context of the process. */
static pthread_mutex_t pool_owner = PTHREAD_MUTEX_INITIALIZER;

static int pool_run(const struct conv_job *j)
{
    int rc;

    pthread_mutex_lock(&pool_owner);
    atomic_store(&pool.next, 0);
    atomic_store(&pool.fail, 0);
    pthread_mutex_lock(&pool.mu);
    pool.job = j;
    pool.busy = pool.n - 1;
    pool.gen++;
    pthread_cond_broadcast(&pool.go);
    pthread_mutex_unlock(&pool.mu);
    run_blocks(j, 0);
    pthread_mutex_lock(&pool.mu);
    while (pool.busy > 0)
        pthread_cond_wait(&pool.done, &pool.mu);
    pthread_mutex_unlock(&pool.mu);
    rc = atomic_load(&pool.fail) ? -1 : 0;
    pthread_mutex_unlock(&pool_owner);
    return rc;
}

int hostconv_run(yolocl_model *m, const struct yop *op, char *err,
                 size_t errlen)
{
    yolocl_ctx *c = m->ctx;
    const int g = op->g, C = op->C, K = op->K;
    const int cg = C / g, Kg = K / g, Kd = cg * op->kh * op->kw;
    const long HW = (long)op->H * op->W, N = (long)op->Ho * op->Wo;
    const long total = (long)K * N;
    const int direct = op->kh == 1 && op->kw == 1 && op->sh == 1 &&
                       op->sw == 1 && op->ph == 0 && op->pw == 0;
    /* Pixels per block: im2col fits the budget, at least 64, a multiple
     * of 16; at least one block per thread when there is enough work. */
    long nb = COL_BUDGET / Kd;
    cl_int e1 = CL_SUCCESS, e2 = CL_SUCCESS;
    float *A = NULL, *Wt = NULL, *rtmp = NULL, *xtmp = NULL;
    const float *X, *R = NULL;
    float *Y;
    struct conv_job job;
    long nblk;
    int rc = -1;

    if (pool_start() < 0)
        goto oom;
    nb = nb < 64 ? 64 : nb;
    {
        const long per = (N + pool.n - 1) / pool.n;

        if (per >= 64 && per < nb)
            nb = per;
    }
    nb = (nb + 15) / 16 * 16;
    nblk = (N + nb - 1) / nb;

    A = clEnqueueMapBuffer(c->queue, m->arena, CL_TRUE,
                           CL_MAP_READ | CL_MAP_WRITE, 0,
                           (size_t)m->arena_n * 4, 0, NULL, NULL, &e1);
    if (e1 == CL_SUCCESS)
        Wt = clEnqueueMapBuffer(c->queue, m->weights, CL_TRUE, CL_MAP_READ, 0,
                                (size_t)m->weights_n * 4, 0, NULL, NULL, &e2);
    if (e1 != CL_SUCCESS || e2 != CL_SUCCESS) {
        ctx_err(err, errlen, "mapping buffers for the host convolution: %s",
                cl_errstr(e1 != CL_SUCCESS ? e1 : e2));
        goto unmap;
    }
    X = A + op->x;
    Y = A + op->y;
    /* sgemm overwrites Y before the residual is added, and reads X while
     * writing Y: copy any input that shares memory with the output. */
    if (op->r >= 0) {
        R = A + op->r;
        if (overlaps(op->r, total, op->y, total)) {
            rtmp = malloc(sizeof(float) * total);
            if (!rtmp)
                goto oom;
            memcpy(rtmp, R, sizeof(float) * total);
            R = rtmp;
        }
    }
    if (overlaps(op->x, (long)C * HW, op->y, total)) {
        xtmp = malloc(sizeof(float) * C * HW);
        if (!xtmp)
            goto oom;
        memcpy(xtmp, X, sizeof(float) * C * HW);
        X = xtmp;
    }

    job.op = op;
    job.X = X;
    job.Wt = Wt;
    job.R = R;
    job.Y = Y;
    job.g = g;
    job.cg = cg;
    job.Kg = Kg;
    job.Kd = Kd;
    job.direct = direct;
    job.N = N;
    job.HW = HW;
    job.nb = nb;
    job.nblk = nblk;
    if (pool_run(&job) < 0)
        goto oom;
    rc = 0;
    goto unmap;
oom:
    ctx_err(err, errlen, "out of memory in the host convolution");
unmap:
    free(rtmp);
    free(xtmp);
    if (A)
        clEnqueueUnmapMemObject(c->queue, m->arena, A, 0, NULL, NULL);
    if (Wt)
        clEnqueueUnmapMemObject(c->queue, m->weights, Wt, 0, NULL, NULL);
    return rc;
}

#else

int hostconv_available(void)
{
    return 0;
}

int hostconv_run(yolocl_model *m, const struct yop *op, char *err,
                 size_t errlen)
{
    (void)m;
    (void)op;
    ctx_err(err, errlen,
            "libyolocl was built without BLAS: no host "
            "convolution");
    return -1;
}

#endif
