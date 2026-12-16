/*
 * MODULE:     libyolocl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Internal structures shared by the libyolocl sources.
 *
 * SPDX-License-Identifier: Unlicense
 */

#ifndef YOLOCL_INTERNAL_H
#define YOLOCL_INTERNAL_H

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include "json.h"
#include "yolocl.h"

#define YOLOCL_MAX_OUTPUTS 16
#define YOLOCL_MAX_LEVELS 8

enum op_type {
    OP_CONV,
    OP_CONVT,
    OP_COPY,
    OP_UNARY,
    OP_BINARY,
    OP_SOFTMAX,
    OP_MAXPOOL,
    OP_UPNEAR,
    OP_BILINEAR,
    OP_GAP,
    OP_MATMUL,
    OP_NTYPES
};

/* Kernels, indexed for the profiling table. */
enum kern {
    K_CONV_T16,
    K_CONV_T32,
    K_CONV_T64,
    K_CONV_T64X128,
    K_CONV_BIG,
    K_CONV_CPU,
    K_CONV_DW,
    K_CONVT,
    K_COPY,
    K_UNARY,
    K_BINARY,
    K_SOFTMAX,
    K_SOFTMAX_CPU,
    K_MAXPOOL,
    K_UPNEAR,
    K_BILINEAR,
    K_GAP,
    K_MATMUL,
    K_MATMUL_CPU,
    K_INPUT_U8,
    K_CROP_RESIZE,
    K_CROP_ARGMAX,
    K_CONV_HOST,
    K_NKERN
};

struct yop {
    enum op_type type;
    unsigned mask;         /* Outputs this op contributes to. */
    int kern;              /* Kernel chosen at load time. */
    int x, y, w, b, r, x2; /* Element offsets (-1: none). */
    int C, H, W, K, Ho, Wo, kh, kw, sh, sw, ph, pw, dh, dw, g, act;
    int n, f;
    float a, bc, lo, hi;
    int shape[4], xs[4], ys[4], s2[4];
    int rows, L, HW, ac;
    int B0, B1, M, N, Kd, as[4], bs[4];
    float alpha;
    double flops, bytes;
};

struct yolocl_ctx {
    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    cl_kernel k[K_NKERN];
    yolocl_profile profile;
    char platform_name[256], device_name[256], profile_why[128];
    cl_ulong max_alloc, global_mem, local_mem;
    cl_uint compute_units;
    int unified, is_gpu, verbose, timing;
    /* Timing per kernel (verbose >= 2 or $YOLOCL_PROFILE). */
    double t_kern[K_NKERN], flops_kern[K_NKERN], bytes_kern[K_NKERN];
    long calls_kern[K_NKERN];
};

struct yolocl_model {
    yolocl_ctx *ctx;
    json *hdr;
    char name[128];
    yolocl_task task;
    int in_h, in_w;
    int nc;
    char **names;
    int reg_max, nlevels, levels[YOLOCL_MAX_LEVELS][3];
    int has_o2o;
    int nkpt, kdim;
    char **kpt_names;
    int nm;
    int out_stride;
    int angle_sigmoid;
    int pose26;     /* Pose26 head: keypoints (k + anchor) * stride. */
    int preprocess; /* 0 letterbox, 1 stretch, 2 centre crop. */
    double flops;
    /* Program. */
    struct yop *ops;
    int nops;
    long arena_n, weights_n;
    int in_off;
    int nout;
    char *out_name[YOLOCL_MAX_OUTPUTS];
    int out_off[YOLOCL_MAX_OUTPUTS];
    int out_shape[YOLOCL_MAX_OUTPUTS][4];
    int out_rank[YOLOCL_MAX_OUTPUTS];
    long out_n[YOLOCL_MAX_OUTPUTS];
    /* Device buffers. */
    cl_mem arena, weights, in_u8, scratch, map_u8;
    size_t in_u8_size, scratch_size, map_u8_size;
};

/* engine.c */
void ctx_err(char *err, size_t errlen, const char *fmt, ...);
int model_output_index(const yolocl_model *m, const char *name);
int model_run(yolocl_model *m, unsigned mask, char *err, size_t errlen);
int model_write_input_u8(yolocl_model *m, const uint8_t *rgb, char *err,
                         size_t errlen);
int model_read_output(yolocl_model *m, int idx, float *out, char *err,
                      size_t errlen);
int model_read_buffer(yolocl_model *m, cl_mem buf, size_t off, size_t bytes,
                      void *out, char *err, size_t errlen);
cl_mem model_scratch(yolocl_model *m, size_t bytes, char *err, size_t errlen);
cl_mem model_map_u8(yolocl_model *m, size_t bytes, char *err, size_t errlen);
int enqueue(yolocl_ctx *c, int kern, int dims, const size_t *gws,
            const size_t *lws, char *err, size_t errlen);
double now_ms(void);
const char *cl_errstr(cl_int e);

/* hostconv.c (BLAS on mapped buffers, cpu profile) */
int hostconv_available(void);
int hostconv_run(yolocl_model *m, const struct yop *op, char *err,
                 size_t errlen);

/* preprocess.c */
struct letterbox {
    int src_w, src_h;                   /* Source size. */
    int new_w, new_h;                   /* Resized content size. */
    int top, left;                      /* Padding before the content. */
    double gain_x, gain_y;              /* new / src per axis. */
    int crop_x, crop_y, crop_w, crop_h; /* Centre crop (classification). */
};
int preprocess(const yolocl_model *m, const uint8_t *rgb, int w, int h,
               int stride, uint8_t *out, struct letterbox *lb);

/* decode.c */
int decode_detections(yolocl_model *m, const yolocl_params *p,
                      const struct letterbox *lb, int end2end, yolocl_result *r,
                      int off_x, int off_y, char *err, size_t errlen);
int decode_classify(yolocl_model *m, const yolocl_params *p, yolocl_result *r,
                    char *err, size_t errlen);
int decode_semantic(yolocl_model *m, const struct letterbox *lb,
                    yolocl_result *r, char *err, size_t errlen);
int decode_depth(yolocl_model *m, const struct letterbox *lb, yolocl_result *r,
                 char *err, size_t errlen);
int nms_merge(yolocl_result *r, const yolocl_params *p, int rotated,
              const unsigned char *cut);
void object_clear(yolocl_object *o);
int append_object(yolocl_result *r, const yolocl_object *o);

/* polygon.c (GDAL/OGR) */
yolocl_polygon *mask_to_polygon(const uint8_t *mask, int w, int h, double x0,
                                double y0, double sx, double sy,
                                double simplify);
void polygon_free(yolocl_polygon *p);
int semantic_polygons(yolocl_result *r, double simplify, char *err,
                      size_t errlen);

#endif
