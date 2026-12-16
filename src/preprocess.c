/*
 * MODULE:     libyolocl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Image pre-processing as Ultralytics does it: letterbox
 *             (cv2 INTER_LINEAR resize, grey 114 padding), stretch (depth)
 *             and shortest-side resize with centre crop (classification,
 *             PIL bilinear with antialiasing).
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

/* Separable resampling weights for one axis: triangle filter with half-pixel
 * centres. Without antialiasing the support is one source pixel and
 * borders are clamped, as cv2.resize(INTER_LINEAR); with antialiasing the
 * support grows with the reduction factor and the weights are normalised,
 * as PIL's BILINEAR. */
struct axis_w {
    int *start, *len;
    float *w;
    int maxlen;
};

static void axis_free(struct axis_w *a)
{
    free(a->start);
    free(a->len);
    free(a->w);
}

static int axis_init(struct axis_w *a, int in, int out, int antialias)
{
    const double scale = (double)in / out;
    const double support = antialias && scale > 1.0 ? scale : 1.0;
    const double ss = antialias && scale > 1.0 ? 1.0 / scale : 1.0;

    a->maxlen = antialias ? (int)ceil(support) * 2 + 1 : 2;
    a->start = malloc(sizeof(int) * out);
    a->len = malloc(sizeof(int) * out);
    a->w = calloc((size_t)out * a->maxlen, sizeof(float));
    if (!a->start || !a->len || !a->w)
        return -1;
    for (int x = 0; x < out; x++) {
        float *w = a->w + (size_t)x * a->maxlen;

        if (!antialias) {
            double f = (x + 0.5) * scale - 0.5;
            int x0 = (int)floor(f);

            f -= x0;
            if (x0 < 0) {
                x0 = 0;
                f = 0;
            }
            if (x0 >= in - 1) {
                x0 = in - 1;
                f = 0;
            }
            a->start[x] = x0;
            a->len[x] = x0 + 1 < in ? 2 : 1;
            w[0] = (float)(1.0 - f);
            if (a->len[x] == 2)
                w[1] = (float)f;
        }
        else {
            const double center = (x + 0.5) * scale;
            int xmin = (int)(center - support + 0.5), xmax;
            double tot = 0;

            if (xmin < 0)
                xmin = 0;
            xmax = (int)(center + support + 0.5);
            if (xmax > in)
                xmax = in;
            if (xmax - xmin > a->maxlen)
                xmax = xmin + a->maxlen;
            for (int j = xmin; j < xmax; j++) {
                double t = fabs((j - center + 0.5) * ss);
                double v = t < 1.0 ? 1.0 - t : 0.0;

                w[j - xmin] = (float)v;
                tot += v;
            }
            for (int j = 0; j < xmax - xmin; j++)
                w[j] = tot > 0 ? (float)(w[j] / tot) : 0.0f;
            a->start[x] = xmin;
            a->len[x] = xmax - xmin;
        }
    }
    return 0;
}

/* Resize an 8-bit RGB window (x0, y0, sw, sh) of src into dst (dw x dh,
 * row stride dstride bytes). */
static int resize_rgb(const uint8_t *src, int sstride, int x0, int y0, int sw,
                      int sh, uint8_t *dst, int dstride, int dw, int dh,
                      int antialias)
{
    struct axis_w ax = {0}, ay = {0};
    float *tmp;
    int rc = -1;

    if (sw == dw && sh == dh) {
        for (int y = 0; y < dh; y++)
            memcpy(dst + (size_t)y * dstride,
                   src + (size_t)(y0 + y) * sstride + (size_t)x0 * 3,
                   (size_t)dw * 3);
        return 0;
    }
    tmp = malloc(sizeof(float) * (size_t)sh * dw * 3);
    if (!tmp || axis_init(&ax, sw, dw, antialias) < 0 ||
        axis_init(&ay, sh, dh, antialias) < 0)
        goto done;
    /* Horizontal pass into float rows, then vertical pass. */
#pragma omp parallel for schedule(static)
    for (int y = 0; y < sh; y++) {
        const uint8_t *row = src + (size_t)(y0 + y) * sstride + (size_t)x0 * 3;
        float *t = tmp + (size_t)y * dw * 3;

        for (int x = 0; x < dw; x++) {
            const float *w = ax.w + (size_t)x * ax.maxlen;
            const uint8_t *p = row + (size_t)ax.start[x] * 3;
            float r = 0, g = 0, b = 0;

            for (int j = 0; j < ax.len[x]; j++) {
                r += w[j] * p[3 * j];
                g += w[j] * p[3 * j + 1];
                b += w[j] * p[3 * j + 2];
            }
            t[3 * x] = r;
            t[3 * x + 1] = g;
            t[3 * x + 2] = b;
        }
    }
#pragma omp parallel for schedule(static)
    for (int y = 0; y < dh; y++) {
        const float *w = ay.w + (size_t)y * ay.maxlen;
        uint8_t *d = dst + (size_t)y * dstride;

        for (int x = 0; x < dw * 3; x++) {
            float v = 0;

            for (int j = 0; j < ay.len[y]; j++)
                v += w[j] * tmp[(size_t)(ay.start[y] + j) * dw * 3 + x];
            v = v + 0.5f;
            d[x] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
        }
    }
    rc = 0;
done:
    free(tmp);
    axis_free(&ax);
    axis_free(&ay);
    return rc;
}

/* Python's round(): half to even. */
static int pyround(double v)
{
    return (int)nearbyint(v);
}

int preprocess(const yolocl_model *m, const uint8_t *rgb, int w, int h,
               int stride, uint8_t *out, struct letterbox *lb)
{
    const int H = m->in_h, W = m->in_w;

    memset(lb, 0, sizeof(*lb));
    lb->src_w = w;
    lb->src_h = h;
    if (m->preprocess == 2) {
        /* Classification: shortest side to the input size (torchvision
         * Resize(int)), then centre crop. */
        const int size = H < W ? H : W;
        int nw, nh, top, left;
        uint8_t *tmp;

        if (w <= h) {
            nw = size;
            nh = (int)((double)size * h / w);
        }
        else {
            nh = size;
            nw = (int)((double)size * w / h);
        }
        tmp = malloc((size_t)nw * nh * 3);
        if (!tmp)
            return -1;
        if (resize_rgb(rgb, stride, 0, 0, w, h, tmp, nw * 3, nw, nh, 1) < 0) {
            free(tmp);
            return -1;
        }
        top = pyround((nh - H) / 2.0);
        left = pyround((nw - W) / 2.0);
        for (int y = 0; y < H; y++)
            memcpy(out + (size_t)y * W * 3,
                   tmp + ((size_t)(top + y) * nw + left) * 3, (size_t)W * 3);
        free(tmp);
        lb->new_w = nw;
        lb->new_h = nh;
        lb->gain_x = (double)nw / w;
        lb->gain_y = (double)nh / h;
        lb->crop_x = left;
        lb->crop_y = top;
        lb->crop_w = W;
        lb->crop_h = H;
        return 0;
    }
    if (m->preprocess == 1) {
        /* Stretch to the input size (depth models). */
        lb->new_w = W;
        lb->new_h = H;
        lb->gain_x = (double)W / w;
        lb->gain_y = (double)H / h;
        return resize_rgb(rgb, stride, 0, 0, w, h, out, W * 3, W, H, 0);
    }
    {
        /* Letterbox: scale to fit, centre, pad with grey 114. */
        const double r = fmin((double)H / h, (double)W / w);
        int nw = pyround(w * r), nh = pyround(h * r);
        double dw, dh;

        if (nw < 1)
            nw = 1;
        if (nh < 1)
            nh = 1;
        dw = (W - nw) / 2.0;
        dh = (H - nh) / 2.0;
        lb->new_w = nw;
        lb->new_h = nh;
        lb->top = pyround(dh - 0.1);
        lb->left = pyround(dw - 0.1);
        lb->gain_x = (double)nw / w;
        lb->gain_y = (double)nh / h;
        memset(out, 114, (size_t)W * H * 3);
        return resize_rgb(rgb, stride, 0, 0, w, h,
                          out + ((size_t)lb->top * W + lb->left) * 3, W * 3, nw,
                          nh, 0);
    }
}
