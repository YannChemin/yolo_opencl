/*
 * MODULE:     libyolocl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Prediction: pre-processing, network, decoding, and tiling of
 *             large images (detections merged by NMS across tiles, class
 *             maps stitched by nearest tile centre).
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

void yolocl_params_default(yolocl_params *p)
{
    memset(p, 0, sizeof(*p));
    p->conf = 0.25f;
    p->iou = 0.5f;
    p->max_det = 1000;
    p->end2end = -1;
    p->topk = 5;
    p->masks = 1;
    p->simplify = 1.0f;
    p->overlap = 0.2f;
}

void yolocl_result_free(yolocl_result *r)
{
    if (!r)
        return;
    for (int i = 0; i < r->n; i++)
        object_clear(&r->obj[i]);
    free(r->obj);
    free(r->top_cls);
    free(r->top_prob);
    free(r->class_map);
    free(r->class_pixels);
    free(r->depth);
    free(r);
}

static int is_detection(yolocl_task t)
{
    return t == YOLOCL_TASK_DETECT || t == YOLOCL_TASK_SEGMENT ||
           t == YOLOCL_TASK_POSE || t == YOLOCL_TASK_OBB;
}

/* Bit mask of the network outputs a prediction needs. */
static unsigned output_mask(const yolocl_model *m, int end2end,
                            const yolocl_params *p)
{
    unsigned mask = 0;
    const char *br = end2end ? "o2o." : "o2m.";

    for (int i = 0; i < m->nout; i++) {
        const char *n = m->out_name[i];

        if (!is_detection(m->task))
            mask |= 1u << i;
        else if (strncmp(n, br, 4) == 0)
            mask |= 1u << i;
        else if (strcmp(n, "proto") == 0 && p->masks)
            mask |= 1u << i;
    }
    return mask;
}

/* Run the network on one window of the image; decode into r. */
static int run_window(yolocl_model *m, const yolocl_image *img, int x0, int y0,
                      int w, int h, const yolocl_params *p, int end2end,
                      yolocl_result *r, struct letterbox *lb, uint8_t *buf,
                      char *err, size_t errlen)
{
    const uint8_t *src = img->data + (size_t)y0 * img->stride + (size_t)x0 * 3;
    double t0 = now_ms(), t1, t2;

    if (preprocess(m, src, w, h, img->stride, buf, lb) < 0) {
        ctx_err(err, errlen, "pre-processing failed (out of memory?)");
        return -1;
    }
    t1 = now_ms();
    if (model_write_input_u8(m, buf, err, errlen) < 0 ||
        model_run(m, output_mask(m, end2end, p), err, errlen) < 0)
        return -1;
    clFinish(m->ctx->queue);
    t2 = now_ms();
    r->t_pre += t1 - t0;
    r->t_infer += t2 - t1;
    switch (m->task) {
    case YOLOCL_TASK_CLASSIFY:
        return decode_classify(m, p, r, err, errlen);
    case YOLOCL_TASK_SEMANTIC:
        return decode_semantic(m, lb, r, err, errlen);
    case YOLOCL_TASK_DEPTH:
        return decode_depth(m, lb, r, err, errlen);
    default:
        return decode_detections(m, p, lb, end2end, r, x0, y0, err, errlen);
    }
}

/* Tile origins along one axis: tiles of size t with overlap, the last one
 * flush with the end. */
static int tile_origins(int size, int t, float overlap, int *out, int max)
{
    int step = (int)floorf(t * (1.0f - overlap)), n = 0;

    if (step < 1)
        step = 1;
    if (size <= t) {
        out[0] = 0;
        return 1;
    }
    for (int x = 0; n < max; x += step) {
        if (x + t >= size) {
            out[n++] = size - t;
            break;
        }
        out[n++] = x;
    }
    return n;
}

yolocl_result *yolocl_predict(yolocl_model *m, const yolocl_image *img,
                              const yolocl_params *pin, char *err,
                              size_t errlen)
{
    yolocl_params p;
    yolocl_result *r;
    struct letterbox lb;
    uint8_t *buf;
    int end2end, tiled;
    unsigned char *cut = NULL; /* Tiling: detection cut by a tile edge. */
    double t0 = now_ms();

    if (pin)
        p = *pin;
    else
        yolocl_params_default(&p);
    if (!img || !img->data || img->width <= 0 || img->height <= 0) {
        ctx_err(err, errlen, "empty image");
        return NULL;
    }
    if (p.conf < 0 || p.conf > 1 || p.iou < 0 || p.iou > 1 || p.max_det < 1) {
        ctx_err(err, errlen, "conf and iou must lie in [0, 1], max_det >= 1");
        return NULL;
    }
    end2end = p.end2end < 0 ? 0 : p.end2end;
    if (end2end && !m->has_o2o) {
        ctx_err(err, errlen,
                "model %s has no NMS-free (one-to-one) head; "
                "YOLO26 models have one",
                m->name);
        return NULL;
    }
    tiled = p.tile > 0 && (img->width > p.tile || img->height > p.tile);
    if (tiled &&
        (m->task == YOLOCL_TASK_DEPTH || m->task == YOLOCL_TASK_CLASSIFY)) {
        ctx_err(err, errlen,
                "tiling is not supported for %s models: the "
                "result must come from the whole image",
                yolocl_task_name(m->task));
        return NULL;
    }
    if (tiled && (p.overlap < 0 || p.overlap >= 0.9f)) {
        ctx_err(err, errlen, "tile overlap must lie in [0, 0.9)");
        return NULL;
    }
    r = calloc(1, sizeof(*r));
    buf = malloc((size_t)m->in_w * m->in_h * 3);
    if (!r || !buf) {
        free(r);
        free(buf);
        ctx_err(err, errlen, "out of memory");
        return NULL;
    }
    r->task = m->task;
    r->width = img->width;
    r->height = img->height;
    r->end2end = is_detection(m->task) ? end2end : 0;

    if (!tiled) {
        r->tiles = 1;
        if (run_window(m, img, 0, 0, img->width, img->height, &p, end2end, r,
                       &lb, buf, err, errlen) < 0)
            goto fail;
    }
    else {
        static int xs[4096], ys[4096];
        const int tw = p.tile < img->width ? p.tile : img->width;
        const int th = p.tile < img->height ? p.tile : img->height;
        const int nx = tile_origins(img->width, tw, p.overlap, xs, 4096);
        const int ny = tile_origins(img->height, th, p.overlap, ys, 4096);
        int n_before = 0;

        if (m->task == YOLOCL_TASK_SEMANTIC) {
            r->class_map = calloc((size_t)img->width * img->height, 1);
            if (!r->class_map) {
                ctx_err(err, errlen, "out of memory");
                goto fail;
            }
        }
        for (int iy = 0; iy < ny; iy++)
            for (int ix = 0; ix < nx; ix++) {
                yolocl_result tr;

                memset(&tr, 0, sizeof(tr));
                tr.task = m->task;
                tr.width = tw;
                tr.height = th;
                n_before = r->n;
                if (run_window(m, img, xs[ix], ys[iy], tw, th, &p, end2end,
                               is_detection(m->task) ? r : &tr, &lb, buf, err,
                               errlen) < 0) {
                    free(tr.class_map);
                    goto fail;
                }
                r->tiles++;
                if (is_detection(m->task) && r->n > n_before) {
                    /* Flag detections cut by an edge of this tile that lies
                     * inside the image: likely fragments of an object that
                     * a neighbouring tile sees whole. */
                    unsigned char *c = realloc(cut, (size_t)r->n);

                    if (!c) {
                        ctx_err(err, errlen, "out of memory");
                        goto fail;
                    }
                    cut = c;
                    for (int q = n_before; q < r->n; q++) {
                        const float *b = r->obj[q].box;
                        const float e = 2.0f;

                        cut[q] = (xs[ix] > 0 && b[0] <= xs[ix] + e) ||
                                 (ys[iy] > 0 && b[1] <= ys[iy] + e) ||
                                 (xs[ix] + tw < img->width &&
                                  b[2] >= xs[ix] + tw - e) ||
                                 (ys[iy] + th < img->height &&
                                  b[3] >= ys[iy] + th - e);
                    }
                }
                if (m->task == YOLOCL_TASK_SEMANTIC) {
                    /* Keep the pixels nearest to this tile's centre. */
                    const int cx = xs[ix] + tw / 2, cy = ys[iy] + th / 2;
                    const int lx =
                        ix > 0 ? (xs[ix - 1] + tw / 2 + cx + 1) / 2 : 0;
                    const int hx = ix + 1 < nx
                                       ? (cx + xs[ix + 1] + tw / 2 + 1) / 2
                                       : img->width;
                    const int ly =
                        iy > 0 ? (ys[iy - 1] + th / 2 + cy + 1) / 2 : 0;
                    const int hy = iy + 1 < ny
                                       ? (cy + ys[iy + 1] + th / 2 + 1) / 2
                                       : img->height;

                    r->t_pre += tr.t_pre;
                    r->t_infer += tr.t_infer;
                    for (int y = ly; y < hy; y++)
                        memcpy(r->class_map + (size_t)y * img->width + lx,
                               tr.class_map + (size_t)(y - ys[iy]) * tw +
                                   (lx - xs[ix]),
                               (size_t)(hx - lx));
                    free(tr.class_map);
                }
            }
        if (is_detection(m->task) &&
            nms_merge(r, &p, m->task == YOLOCL_TASK_OBB, cut) < 0) {
            ctx_err(err, errlen, "out of memory");
            goto fail;
        }
    }
    if (m->task == YOLOCL_TASK_SEMANTIC) {
        const size_t n = (size_t)img->width * img->height;

        r->class_pixels = calloc(256, sizeof(int64_t));
        if (!r->class_pixels) {
            ctx_err(err, errlen, "out of memory");
            goto fail;
        }
        for (size_t i = 0; i < n; i++)
            r->class_pixels[r->class_map[i]]++;
        if (p.semantic_polygons &&
            semantic_polygons(r, p.simplify, err, errlen) < 0)
            goto fail;
    }
    free(buf);
    free(cut);
    r->t_post = now_ms() - t0 - r->t_pre - r->t_infer;
    return r;
fail:
    free(buf);
    free(cut);
    yolocl_result_free(r);
    return NULL;
}
