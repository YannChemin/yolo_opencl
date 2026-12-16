/*
 * MODULE:     libyolocl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Decoding of the raw network outputs into results: anchors,
 *             DFL, sigmoid scores, NMS (axis-aligned and ProbIoU for
 *             oriented boxes) or the NMS-free top-k of YOLO26, keypoints,
 *             instance masks, classification, semantic class maps and
 *             depth maps, all mapped back to source pixels. Follows
 *             Ultralytics 8.4 (ultralytics/nn/modules/head.py,
 *             ultralytics/utils/nms.py, ultralytics/utils/ops.py).
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

#define MAX_NMS 30000

static float sigmoidf(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

void object_clear(yolocl_object *o)
{
    free(o->kpts);
    polygon_free(o->poly);
    memset(o, 0, sizeof(*o));
}

int append_object(yolocl_result *r, const yolocl_object *o)
{
    yolocl_object *v = realloc(r->obj, sizeof(*v) * (size_t)(r->n + 1));

    if (!v)
        return -1;
    r->obj = v;
    r->obj[r->n++] = *o;
    return 0;
}

/* Candidate detection in model input coordinates. */
struct cand {
    int a; /* Anchor index. */
    int cls;
    float score;
    float box[4]; /* xyxy, or cx cy w h for oriented boxes. */
    float angle;
};

static int cmp_cand(const void *pa, const void *pb)
{
    const struct cand *a = pa, *b = pb;

    if (a->score > b->score)
        return -1;
    if (a->score < b->score)
        return 1;
    return a->a - b->a; /* Stable for ties. */
}

static float iou_xyxy(const float *a, const float *b)
{
    const float iw = fminf(a[2], b[2]) - fmaxf(a[0], b[0]);
    const float ih = fminf(a[3], b[3]) - fmaxf(a[1], b[1]);
    float inter, ua;

    if (iw <= 0 || ih <= 0)
        return 0.0f;
    inter = iw * ih;
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return ua > 0 ? inter / ua : 0.0f;
}

/* ProbIoU of two oriented boxes (cx, cy, w, h, angle), as
 * ultralytics.utils.metrics.batch_probiou. */
static double probiou(const float *b1, float t1, const float *b2, float t2)
{
    const double eps = 1e-7;
    double a1, bb1, c1, a2, bb2, c2;

    {
        const double a = b1[2] * (double)b1[2] / 12,
                     b = b1[3] * (double)b1[3] / 12;
        const double c = cos(t1), s = sin(t1);

        a1 = a * c * c + b * s * s;
        bb1 = a * s * s + b * c * c;
        c1 = (a - b) * c * s;
    }
    {
        const double a = b2[2] * (double)b2[2] / 12,
                     b = b2[3] * (double)b2[3] / 12;
        const double c = cos(t2), s = sin(t2);

        a2 = a * c * c + b * s * s;
        bb2 = a * s * s + b * c * c;
        c2 = (a - b) * c * s;
    }
    {
        const double a = a1 + a2, b = bb1 + bb2, c = c1 + c2;
        const double det = a * b - c * c;
        const double dx = b1[0] - (double)b2[0], dy = b1[1] - (double)b2[1];
        const double t1_ = (a * dy * dy + b * dx * dx) / (det + eps) * 0.25;
        const double t2_ =
            (c * (b2[0] - (double)b1[0]) * dy) / (det + eps) * 0.5;
        double d1 = a1 * bb1 - c1 * c1, d2 = a2 * bb2 - c2 * c2, t3, bd, hd;

        d1 = d1 < 0 ? 0 : d1;
        d2 = d2 < 0 ? 0 : d2;
        t3 = 0.5 * log(det / (4 * sqrt(d1 * d2) + eps) + eps);
        bd = t1_ + t2_ + t3;
        bd = bd < eps ? eps : bd > 80.0 ? 80.0 : bd;
        hd = sqrt(1.0 - exp(-bd) + eps);
        return 1.0 - hd;
    }
}

/* Greedy NMS (torchvision semantics) or, for oriented boxes, Ultralytics'
 * fast NMS with ProbIoU (a box is dropped if any higher-scoring box of its
 * class overlaps it, kept or not). c is sorted by score; returns the count
 * kept, compacted in place. */
static int nms(struct cand *c, int n, float iou, int agnostic, int rotated,
               int max_det)
{
    unsigned char *drop = calloc((size_t)n, 1);
    int k = 0;

    if (!drop)
        return 0;
    for (int i = 0; i < n; i++) {
        if (!rotated && drop[i])
            continue;
        for (int j = i + 1; j < n; j++) {
            if (drop[j] || (!agnostic && c[i].cls != c[j].cls))
                continue;
            if (rotated
                    ? probiou(c[i].box, c[i].angle, c[j].box, c[j].angle) > iou
                    : iou_xyxy(c[i].box, c[j].box) > iou)
                drop[j] = 1;
        }
    }
    for (int i = 0; i < n && k < max_det; i++)
        if (!drop[i])
            c[k++] = c[i];
    free(drop);
    return k;
}

static int class_wanted(const yolocl_params *p, int cls)
{
    if (!p->classes || p->nclasses <= 0)
        return 1;
    for (int i = 0; i < p->nclasses; i++)
        if (p->classes[i] == cls)
            return 1;
    return 0;
}

/* Anchor centre (grid units) and stride of every anchor. */
static void make_anchors(const yolocl_model *m, float *ax, float *ay, float *st)
{
    int a = 0;

    for (int l = 0; l < m->nlevels; l++)
        for (int y = 0; y < m->levels[l][0]; y++)
            for (int x = 0; x < m->levels[l][1]; x++, a++) {
                ax[a] = x + 0.5f;
                ay[a] = y + 0.5f;
                st[a] = (float)m->levels[l][2];
            }
}

/* ltrb distances of anchor a, in grid units (DFL expectation when
 * reg_max > 1). */
static void distances(const float *boxes, int A, int reg_max, int a, float *d)
{
    for (int j = 0; j < 4; j++) {
        if (reg_max <= 1) {
            d[j] = boxes[(size_t)j * A + a];
            continue;
        }
        {
            float mx = -INFINITY, s = 0, e = 0;

            for (int b = 0; b < reg_max; b++)
                mx = fmaxf(mx, boxes[(size_t)(j * reg_max + b) * A + a]);
            for (int b = 0; b < reg_max; b++) {
                const float p =
                    expf(boxes[(size_t)(j * reg_max + b) * A + a] - mx);

                s += p;
                e += p * b;
            }
            d[j] = e / s;
        }
    }
}

static void decode_box(const yolocl_model *m, const float *boxes,
                       const float *angle, int A, int a, float ax, float ay,
                       float st, struct cand *c)
{
    float d[4];

    distances(boxes, A, m->reg_max, a, d);
    if (m->task == YOLOCL_TASK_OBB) {
        const float t = angle[a];
        const float xf = (d[2] - d[0]) / 2, yf = (d[3] - d[1]) / 2;
        const float ct = cosf(t), sn = sinf(t);

        c->box[0] = (ax + xf * ct - yf * sn) * st;
        c->box[1] = (ay + xf * sn + yf * ct) * st;
        c->box[2] = (d[0] + d[2]) * st;
        c->box[3] = (d[1] + d[3]) * st;
        c->angle = t;
    }
    else {
        c->box[0] = (ax - d[0]) * st;
        c->box[1] = (ay - d[1]) * st;
        c->box[2] = (ax + d[2]) * st;
        c->box[3] = (ay + d[3]) * st;
    }
}

/* One-to-one head: Detect.get_topk_index, then the confidence filter of
 * non_max_suppression(end2end=True). */
static int topk_e2e(const yolocl_model *m, const float *scores, int A, int nc,
                    const yolocl_params *p, struct cand *out)
{
    const int k = p->max_det < A ? p->max_det : A;
    struct cand *best = malloc(sizeof(*best) * (size_t)A);
    struct cand *flat = NULL;
    int n = 0;

    if (!best)
        return 0;
    for (int a = 0; a < A; a++) {
        float mx = -INFINITY;
        int cls = 0;

        for (int j = 0; j < nc; j++) {
            const float s = scores[(size_t)j * A + a];

            if (s > mx) {
                mx = s;
                cls = j;
            }
        }
        best[a].a = a;
        best[a].cls = cls;
        best[a].score = sigmoidf(mx);
    }
    qsort(best, (size_t)A, sizeof(*best), cmp_cand);
    if (p->agnostic) {
        for (int i = 0; i < k; i++)
            if (best[i].score > p->conf && class_wanted(p, best[i].cls) &&
                n < p->max_det)
                out[n++] = best[i];
        free(best);
        return n;
    }
    flat = malloc(sizeof(*flat) * (size_t)k * nc);
    if (!flat) {
        free(best);
        return 0;
    }
    for (int i = 0; i < k; i++)
        for (int j = 0; j < nc; j++) {
            struct cand *f = &flat[(size_t)i * nc + j];

            f->a = best[i].a;
            f->cls = j;
            f->score = sigmoidf(scores[(size_t)j * A + best[i].a]);
        }
    qsort(flat, (size_t)k * nc, sizeof(*flat), cmp_cand);
    for (int i = 0; i < k && n < p->max_det; i++)
        if (flat[i].score > p->conf && class_wanted(p, flat[i].cls))
            out[n++] = flat[i];
    free(flat);
    free(best);
    return n;
}

/* Instance mask of one detection and its outline. */
static int make_mask(const yolocl_model *m, const float *proto, int Hp, int Wp,
                     const float *coef, const struct cand *c,
                     const struct letterbox *lb, const yolocl_params *p,
                     yolocl_object *o)
{
    const int nm = m->nm, Hin = m->in_h, Win = m->in_w;
    int x0, y0, x1, y1, w, h, px0, py0, px1, py1, pw, ph;
    float *logit;
    uint8_t *mask;
    long area = 0;

    if (!p->retina) {
        /* Mask at model input resolution: proto logits, bilinear upsample
         * (align_corners False), threshold at 0, crop to the box. */
        x0 = (int)ceilf(c->box[0]);
        y0 = (int)ceilf(c->box[1]);
        x1 = (int)ceilf(c->box[2]);
        y1 = (int)ceilf(c->box[3]);
        x0 = x0 < 0 ? 0 : x0;
        y0 = y0 < 0 ? 0 : y0;
        x1 = x1 > Win ? Win : x1;
        y1 = y1 > Hin ? Hin : y1;
    }
    else {
        /* Mask at source resolution (process_mask_native). */
        float b[4];

        b[0] = (float)((c->box[0] - lb->left) / lb->gain_x);
        b[1] = (float)((c->box[1] - lb->top) / lb->gain_y);
        b[2] = (float)((c->box[2] - lb->left) / lb->gain_x);
        b[3] = (float)((c->box[3] - lb->top) / lb->gain_y);
        x0 = (int)ceilf(b[0]);
        y0 = (int)ceilf(b[1]);
        x1 = (int)ceilf(b[2]);
        y1 = (int)ceilf(b[3]);
        x0 = x0 < 0 ? 0 : x0;
        y0 = y0 < 0 ? 0 : y0;
        x1 = x1 > lb->src_w ? lb->src_w : x1;
        y1 = y1 > lb->src_h ? lb->src_h : y1;
    }
    w = x1 - x0;
    h = y1 - y0;
    if (w <= 0 || h <= 0)
        return 0;
    mask = calloc((size_t)w * h, 1);
    if (!mask)
        return -1;

    /* Source of the bilinear sampling into proto space, per output pixel:
     * sx = a_x * (x + 0.5) + b_x - 0.5 over a proto window. */
    {
        double scx, scy, offx, offy;
        int ctop = 0, cleft = 0, ch = Hp, cw = Wp;

        if (!p->retina) {
            scx = (double)Wp / Win;
            scy = (double)Hp / Hin;
            offx = offy = 0;
        }
        else {
            /* scale_masks: crop the letterbox content in proto space, then
             * resize it to the source size. */
            const double gn =
                fmin((double)Hp / lb->src_h, (double)Wp / lb->src_w);

            ch = (int)nearbyint(lb->src_h * gn);
            cw = (int)nearbyint(lb->src_w * gn);
            ch = ch < 1 ? 1 : ch;
            cw = cw < 1 ? 1 : cw;
            ctop = (int)nearbyint((Hp - ch) / 2.0 - 0.1);
            cleft = (int)nearbyint((Wp - cw) / 2.0 - 0.1);
            scx = (double)cw / lb->src_w;
            scy = (double)ch / lb->src_h;
            offx = cleft;
            offy = ctop;
        }
        /* Proto window covering the samples, plus one pixel. */
        px0 = (int)floor(fmax((x0 + 0.5) * scx - 0.5, 0)) + (int)offx;
        py0 = (int)floor(fmax((y0 + 0.5) * scy - 0.5, 0)) + (int)offy;
        px1 = (int)floor(fmax((x1 - 0.5) * scx - 0.5, 0)) + (int)offx + 2;
        py1 = (int)floor(fmax((y1 - 0.5) * scy - 0.5, 0)) + (int)offy + 2;
        px1 = px1 > cleft + cw ? cleft + cw : px1;
        py1 = py1 > ctop + ch ? ctop + ch : py1;
        pw = px1 - px0;
        ph = py1 - py0;
        logit = malloc(sizeof(float) * (size_t)(pw > 0 ? pw : 1) *
                       (ph > 0 ? ph : 1));
        if (!logit) {
            free(mask);
            return -1;
        }
        for (int y = 0; y < ph; y++)
            for (int x = 0; x < pw; x++) {
                const size_t pi = (size_t)(py0 + y) * Wp + px0 + x;
                float v = 0;

                for (int k = 0; k < nm; k++)
                    v += coef[k] * proto[(size_t)k * Hp * Wp + pi];
                logit[y * pw + x] = v;
            }
        for (int y = 0; y < h; y++) {
            double sy = (y0 + y + 0.5) * scy - 0.5;
            int iy0, iy1;
            float fy;

            sy = sy < 0 ? 0 : sy;
            iy0 = (int)sy;
            iy0 = iy0 > ch - 1 ? ch - 1 : iy0;
            iy1 = iy0 + 1 > ch - 1 ? ch - 1 : iy0 + 1;
            fy = (float)(sy - iy0);
            iy0 += ctop - py0;
            iy1 += ctop - py0;
            for (int x = 0; x < w; x++) {
                double sx = (x0 + x + 0.5) * scx - 0.5;
                int ix0, ix1;
                float fx, v;

                sx = sx < 0 ? 0 : sx;
                ix0 = (int)sx;
                ix0 = ix0 > cw - 1 ? cw - 1 : ix0;
                ix1 = ix0 + 1 > cw - 1 ? cw - 1 : ix0 + 1;
                fx = (float)(sx - ix0);
                ix0 += cleft - px0;
                ix1 += cleft - px0;
                if (iy0 < 0 || iy1 >= ph || ix0 < 0 || ix1 >= pw)
                    continue;
                v = (1 - fy) * ((1 - fx) * logit[iy0 * pw + ix0] +
                                fx * logit[iy0 * pw + ix1]) +
                    fy * ((1 - fx) * logit[iy1 * pw + ix0] +
                          fx * logit[iy1 * pw + ix1]);
                if (v > 0) {
                    mask[(size_t)y * w + x] = 1;
                    area++;
                }
            }
        }
        free(logit);
    }
    if (area == 0) {
        free(mask);
        return 1; /* Empty mask: Ultralytics drops the detection. */
    }
    if (!p->retina) {
        o->area_px = (float)(area / (lb->gain_x * lb->gain_y));
        o->poly = mask_to_polygon(mask, w, h, (x0 - lb->left) / lb->gain_x,
                                  (y0 - lb->top) / lb->gain_y, 1.0 / lb->gain_x,
                                  1.0 / lb->gain_y, p->simplify);
    }
    else {
        o->area_px = (float)area;
        o->poly = mask_to_polygon(mask, w, h, x0, y0, 1.0, 1.0, p->simplify);
    }
    free(mask);
    return 0;
}

static float clampf(float v, float lo, float hi)
{
    return v < lo ? lo : v > hi ? hi : v;
}

int decode_detections(yolocl_model *m, const yolocl_params *p,
                      const struct letterbox *lb, int end2end, yolocl_result *r,
                      int off_x, int off_y, char *err, size_t errlen)
{
    const char *br = end2end ? "o2o" : "o2m";
    char name[64];
    int ib, is, ie = -1, ip = -1, A, nc = m->nc, n = 0, rc = -1;
    float *boxes = NULL, *scores = NULL, *extra = NULL, *proto = NULL;
    float *ax = NULL, *ay = NULL, *st = NULL;
    struct cand *c = NULL;
    int next = 0, Hp = 0, Wp = 0;

    snprintf(name, sizeof(name), "%s.boxes", br);
    ib = model_output_index(m, name);
    snprintf(name, sizeof(name), "%s.scores", br);
    is = model_output_index(m, name);
    if (ib < 0 || is < 0) {
        ctx_err(err, errlen, "model %s has no %s detection head", m->name, br);
        return -1;
    }
    if (m->task == YOLOCL_TASK_SEGMENT) {
        snprintf(name, sizeof(name), "%s.mask_coefficient", br);
        ie = model_output_index(m, name);
        ip = model_output_index(m, "proto");
    }
    else if (m->task == YOLOCL_TASK_POSE) {
        snprintf(name, sizeof(name), "%s.kpts", br);
        ie = model_output_index(m, name);
    }
    else if (m->task == YOLOCL_TASK_OBB) {
        snprintf(name, sizeof(name), "%s.angle", br);
        ie = model_output_index(m, name);
    }
    A = m->out_shape[is][m->out_rank[is] - 1];
    boxes = malloc(sizeof(float) * m->out_n[ib]);
    scores = malloc(sizeof(float) * m->out_n[is]);
    ax = malloc(sizeof(float) * A);
    ay = malloc(sizeof(float) * A);
    st = malloc(sizeof(float) * A);
    c = malloc(sizeof(*c) * (size_t)(A > p->max_det ? A : p->max_det) +
               sizeof(*c));
    if (!boxes || !scores || !ax || !ay || !st || !c) {
        ctx_err(err, errlen, "out of memory");
        goto done;
    }
    if (model_read_output(m, ib, boxes, err, errlen) < 0 ||
        model_read_output(m, is, scores, err, errlen) < 0)
        goto done;
    if (ie >= 0) {
        next = m->out_shape[ie][1];
        extra = malloc(sizeof(float) * m->out_n[ie]);
        if (!extra || model_read_output(m, ie, extra, err, errlen) < 0)
            goto done;
    }
    if (ip >= 0 && p->masks) {
        Hp = m->out_shape[ip][2];
        Wp = m->out_shape[ip][3];
        proto = malloc(sizeof(float) * m->out_n[ip]);
        if (!proto || model_read_output(m, ip, proto, err, errlen) < 0)
            goto done;
    }
    make_anchors(m, ax, ay, st);

    if (end2end) {
        n = topk_e2e(m, scores, A, nc, p, c);
        for (int i = 0; i < n; i++)
            decode_box(m, boxes, extra, A, c[i].a, ax[c[i].a], ay[c[i].a],
                       st[c[i].a], &c[i]);
    }
    else {
        for (int a = 0; a < A; a++) {
            float mx = -INFINITY;
            int cls = 0;

            for (int j = 0; j < nc; j++) {
                const float s = scores[(size_t)j * A + a];

                if (s > mx) {
                    mx = s;
                    cls = j;
                }
            }
            mx = sigmoidf(mx);
            if (!(mx > p->conf) || !class_wanted(p, cls))
                continue;
            c[n].a = a;
            c[n].cls = cls;
            c[n].score = mx;
            decode_box(m, boxes, extra, A, a, ax[a], ay[a], st[a], &c[n]);
            n++;
        }
        qsort(c, (size_t)n, sizeof(*c), cmp_cand);
        if (n > MAX_NMS)
            n = MAX_NMS;
        n = nms(c, n, p->iou, p->agnostic, m->task == YOLOCL_TASK_OBB,
                p->max_det);
    }

    for (int i = 0; i < n; i++) {
        yolocl_object o;
        const int a = c[i].a;

        memset(&o, 0, sizeof(o));
        o.cls = c[i].cls;
        o.score = c[i].score;
        if (m->task == YOLOCL_TASK_OBB) {
            const float cx = (float)((c[i].box[0] - lb->left) / lb->gain_x);
            const float cy = (float)((c[i].box[1] - lb->top) / lb->gain_y);
            const float bw = (float)(c[i].box[2] / lb->gain_x);
            const float bh = (float)(c[i].box[3] / lb->gain_y);
            const float ct = cosf(c[i].angle), sn = sinf(c[i].angle);
            const float hx = fabsf(bw / 2 * ct) + fabsf(bh / 2 * sn);
            const float hy = fabsf(bw / 2 * sn) + fabsf(bh / 2 * ct);

            o.obb[0] = cx + off_x;
            o.obb[1] = cy + off_y;
            o.obb[2] = bw;
            o.obb[3] = bh;
            o.obb[4] = c[i].angle;
            o.box[0] = o.obb[0] - hx;
            o.box[1] = o.obb[1] - hy;
            o.box[2] = o.obb[0] + hx;
            o.box[3] = o.obb[1] + hy;
        }
        else {
            o.box[0] = clampf((float)((c[i].box[0] - lb->left) / lb->gain_x), 0,
                              lb->src_w) +
                       off_x;
            o.box[1] = clampf((float)((c[i].box[1] - lb->top) / lb->gain_y), 0,
                              lb->src_h) +
                       off_y;
            o.box[2] = clampf((float)((c[i].box[2] - lb->left) / lb->gain_x), 0,
                              lb->src_w) +
                       off_x;
            o.box[3] = clampf((float)((c[i].box[3] - lb->top) / lb->gain_y), 0,
                              lb->src_h) +
                       off_y;
        }
        if (m->task == YOLOCL_TASK_POSE && extra) {
            const int nk = m->nkpt, kd = m->kdim;
            const int pose26 = m->pose26;

            o.nkpt = nk;
            o.kpts = malloc(sizeof(float) * 3 * nk);
            for (int k = 0; o.kpts && k < nk; k++) {
                const float rx = extra[(size_t)(k * kd) * A + a];
                const float ry = extra[(size_t)(k * kd + 1) * A + a];
                float kx, ky;

                if (pose26) {
                    kx = (rx + ax[a]) * st[a];
                    ky = (ry + ay[a]) * st[a];
                }
                else {
                    kx = (rx * 2.0f + (ax[a] - 0.5f)) * st[a];
                    ky = (ry * 2.0f + (ay[a] - 0.5f)) * st[a];
                }
                o.kpts[3 * k] = clampf((float)((kx - lb->left) / lb->gain_x), 0,
                                       lb->src_w) +
                                off_x;
                o.kpts[3 * k + 1] =
                    clampf((float)((ky - lb->top) / lb->gain_y), 0, lb->src_h) +
                    off_y;
                o.kpts[3 * k + 2] =
                    kd == 3 ? sigmoidf(extra[(size_t)(k * kd + 2) * A + a])
                            : 1.0f;
            }
        }
        if (m->task == YOLOCL_TASK_SEGMENT && proto && extra) {
            float coef[64];
            int e;

            for (int k = 0; k < next && k < 64; k++)
                coef[k] = extra[(size_t)k * A + a];
            e = make_mask(m, proto, Hp, Wp, coef, &c[i], lb, p, &o);
            if (e < 0) {
                ctx_err(err, errlen, "out of memory");
                object_clear(&o);
                goto done;
            }
            if (e > 0) {
                object_clear(&o);
                continue;
            }
            if (o.poly && (off_x || off_y))
                for (int q = 0; q < o.poly->nrings; q++) {
                    int s0 = 0;

                    for (int t = 0; t < q; t++)
                        s0 += o.poly->ring_len[t];
                    for (int t = 0; t < o.poly->ring_len[q]; t++) {
                        o.poly->xy[2 * (s0 + t)] += off_x;
                        o.poly->xy[2 * (s0 + t) + 1] += off_y;
                    }
                }
        }
        if (append_object(r, &o) < 0) {
            object_clear(&o);
            ctx_err(err, errlen, "out of memory");
            goto done;
        }
    }
    rc = 0;
done:
    free(boxes);
    free(scores);
    free(extra);
    free(proto);
    free(ax);
    free(ay);
    free(st);
    free(c);
    return rc;
}

/* Merge detections of overlapping tiles. A detection cut by an inner tile
 * edge is dropped when an uncut detection of the same class covers most of
 * it (over half of its box); the rest goes through class-aware greedy NMS
 * on the source-pixel boxes (ProbIoU fast NMS for oriented boxes). */
int nms_merge(yolocl_result *r, const yolocl_params *p, int rotated,
              const unsigned char *cut)
{
    struct cand *c;
    int n = r->n, k, m = 0;
    yolocl_object *keep;
    unsigned char *gone;

    if (n == 0)
        return 0;
    c = malloc(sizeof(*c) * (size_t)n);
    keep = malloc(sizeof(*keep) * (size_t)n);
    gone = calloc((size_t)n, 1);
    if (!c || !keep || !gone) {
        free(c);
        free(keep);
        free(gone);
        return -1;
    }
    for (int i = 0; cut && i < n; i++) {
        const float *a = r->obj[i].box;
        const float area = (a[2] - a[0]) * (a[3] - a[1]);

        if (!cut[i] || area <= 0)
            continue;
        for (int j = 0; j < n; j++) {
            const float *b = r->obj[j].box;
            float iw, ih;

            if (j == i || cut[j] ||
                (!p->agnostic && r->obj[j].cls != r->obj[i].cls))
                continue;
            iw = fminf(a[2], b[2]) - fmaxf(a[0], b[0]);
            ih = fminf(a[3], b[3]) - fmaxf(a[1], b[1]);
            if (iw > 0 && ih > 0 && iw * ih > 0.5f * area) {
                gone[i] = 1;
                break;
            }
        }
    }
    for (int i = 0; i < n; i++) {
        if (gone[i])
            continue;
        c[m].a = i;
        c[m].cls = r->obj[i].cls;
        c[m].score = r->obj[i].score;
        if (rotated) {
            memcpy(c[m].box, r->obj[i].obb, 4 * sizeof(float));
            c[m].angle = r->obj[i].obb[4];
        }
        else
            memcpy(c[m].box, r->obj[i].box, 4 * sizeof(float));
        m++;
    }
    free(gone);
    qsort(c, (size_t)m, sizeof(*c), cmp_cand);
    k = nms(c, m, p->iou, p->agnostic, rotated, p->max_det);
    {
        unsigned char *used = calloc((size_t)n, 1);

        for (int i = 0; i < k; i++) {
            keep[i] = r->obj[c[i].a];
            if (used)
                used[c[i].a] = 1;
        }
        for (int i = 0; used && i < n; i++)
            if (!used[i])
                object_clear(&r->obj[i]);
        free(used);
    }
    free(r->obj);
    r->obj = keep;
    r->n = k;
    free(c);
    return 0;
}

int decode_classify(yolocl_model *m, const yolocl_params *p, yolocl_result *r,
                    char *err, size_t errlen)
{
    const int i = model_output_index(m, "logits"), nc = m->nc;
    float *v = malloc(sizeof(float) * nc), mx = -INFINITY, s = 0;
    int k = p->topk < nc ? p->topk : nc;

    if (!v || i < 0 || model_read_output(m, i, v, err, errlen) < 0) {
        free(v);
        return -1;
    }
    for (int j = 0; j < nc; j++)
        mx = fmaxf(mx, v[j]);
    for (int j = 0; j < nc; j++) {
        v[j] = expf(v[j] - mx);
        s += v[j];
    }
    for (int j = 0; j < nc; j++)
        v[j] /= s;
    r->top_cls = malloc(sizeof(int) * k);
    r->top_prob = malloc(sizeof(float) * k);
    for (int t = 0; t < k; t++) {
        int b = -1;

        for (int j = 0; j < nc; j++) {
            int taken = 0;

            for (int q = 0; q < t; q++)
                taken |= r->top_cls[q] == j;
            if (!taken && (b < 0 || v[j] > v[b]))
                b = j;
        }
        r->top_cls[t] = b;
        r->top_prob[t] = v[b];
    }
    r->ntop = k;
    free(v);
    return 0;
}

/* Two-stage resampling on the device, as the Ultralytics predictors do:
 * network output -> model input size, then the letterbox content window ->
 * source size. */
int decode_semantic(yolocl_model *m, const struct letterbox *lb,
                    yolocl_result *r, char *err, size_t errlen)
{
    yolocl_ctx *c = m->ctx;
    const int i = model_output_index(m, "logits");
    const int nc = m->out_shape[i][1], Hl = m->out_shape[i][2],
              Wl = m->out_shape[i][3];
    const int H = m->in_h, W = m->in_w, Ho = lb->src_h, Wo = lb->src_w;
    const size_t up = (size_t)nc * H * W * 4;
    cl_mem s = model_scratch(m, up, err, errlen), out;
    int zero = 0, ac = 0, kern;
    size_t g[3];
    cl_kernel k;

    if (!s)
        return -1;
    out = model_map_u8(m, (size_t)Wo * Ho, err, errlen);
    if (!out)
        return -1;
    kern = K_BILINEAR;
    k = c->k[kern];
    clSetKernelArg(k, 0, sizeof(cl_mem), &m->arena);
    clSetKernelArg(k, 1, sizeof(int), &m->out_off[i]);
    clSetKernelArg(k, 2, sizeof(int), &Hl);
    clSetKernelArg(k, 3, sizeof(int), &Wl);
    clSetKernelArg(k, 4, sizeof(cl_mem), &s);
    clSetKernelArg(k, 5, sizeof(int), &zero);
    clSetKernelArg(k, 6, sizeof(int), &H);
    clSetKernelArg(k, 7, sizeof(int), &W);
    clSetKernelArg(k, 8, sizeof(int), &ac);
    g[0] = (size_t)W, g[1] = (size_t)H, g[2] = (size_t)nc;
    if (enqueue(c, kern, 3, g, NULL, err, errlen) < 0)
        return -1;
    kern = K_CROP_ARGMAX;
    k = c->k[kern];
    clSetKernelArg(k, 0, sizeof(cl_mem), &s);
    clSetKernelArg(k, 1, sizeof(int), &zero);
    clSetKernelArg(k, 2, sizeof(int), &H);
    clSetKernelArg(k, 3, sizeof(int), &W);
    clSetKernelArg(k, 4, sizeof(int), &lb->top);
    clSetKernelArg(k, 5, sizeof(int), &lb->left);
    clSetKernelArg(k, 6, sizeof(int), &lb->new_h);
    clSetKernelArg(k, 7, sizeof(int), &lb->new_w);
    clSetKernelArg(k, 8, sizeof(cl_mem), &out);
    clSetKernelArg(k, 9, sizeof(int), &Ho);
    clSetKernelArg(k, 10, sizeof(int), &Wo);
    clSetKernelArg(k, 11, sizeof(int), &nc);
    g[0] = (size_t)Wo, g[1] = (size_t)Ho;
    if (enqueue(c, kern, 2, g, NULL, err, errlen) < 0)
        return -1;
    r->class_map = malloc((size_t)Wo * Ho);
    if (!r->class_map) {
        ctx_err(err, errlen, "out of memory");
        return -1;
    }
    return model_read_buffer(m, out, 0, (size_t)Wo * Ho, r->class_map, err,
                             errlen);
}

static int cmp_float(const void *a, const void *b)
{
    const float x = *(const float *)a, y = *(const float *)b;

    return x < y ? -1 : x > y;
}

int decode_depth(yolocl_model *m, const struct letterbox *lb, yolocl_result *r,
                 char *err, size_t errlen)
{
    yolocl_ctx *c = m->ctx;
    const int i = model_output_index(m, "depth");
    const int Hd = m->out_shape[i][2], Wd = m->out_shape[i][3];
    const int H = m->in_h, W = m->in_w, Ho = lb->src_h, Wo = lb->src_w;
    const size_t mid = (size_t)H * W, outn = (size_t)Ho * Wo;
    cl_mem s = model_scratch(m, (mid + outn) * 4, err, errlen);
    int zero = 0, one = 1, kern, moff = (int)mid;
    size_t g[3];
    cl_kernel k;

    if (!s)
        return -1;
    /* Depth at H/4 -> model input size -> source size, bilinear with
     * align_corners=True both times (DepthPredictor.postprocess). */
    kern = K_BILINEAR;
    k = c->k[kern];
    clSetKernelArg(k, 0, sizeof(cl_mem), &m->arena);
    clSetKernelArg(k, 1, sizeof(int), &m->out_off[i]);
    clSetKernelArg(k, 2, sizeof(int), &Hd);
    clSetKernelArg(k, 3, sizeof(int), &Wd);
    clSetKernelArg(k, 4, sizeof(cl_mem), &s);
    clSetKernelArg(k, 5, sizeof(int), &zero);
    clSetKernelArg(k, 6, sizeof(int), &H);
    clSetKernelArg(k, 7, sizeof(int), &W);
    clSetKernelArg(k, 8, sizeof(int), &one);
    g[0] = (size_t)W, g[1] = (size_t)H, g[2] = 1;
    if (enqueue(c, kern, 3, g, NULL, err, errlen) < 0)
        return -1;
    kern = K_CROP_RESIZE;
    k = c->k[kern];
    clSetKernelArg(k, 0, sizeof(cl_mem), &s);
    clSetKernelArg(k, 1, sizeof(int), &zero);
    clSetKernelArg(k, 2, sizeof(int), &H);
    clSetKernelArg(k, 3, sizeof(int), &W);
    clSetKernelArg(k, 4, sizeof(int), &zero);
    clSetKernelArg(k, 5, sizeof(int), &zero);
    clSetKernelArg(k, 6, sizeof(int), &H);
    clSetKernelArg(k, 7, sizeof(int), &W);
    clSetKernelArg(k, 8, sizeof(cl_mem), &s);
    clSetKernelArg(k, 9, sizeof(int), &moff);
    clSetKernelArg(k, 10, sizeof(int), &Ho);
    clSetKernelArg(k, 11, sizeof(int), &Wo);
    clSetKernelArg(k, 12, sizeof(int), &one);
    g[0] = (size_t)Wo, g[1] = (size_t)Ho, g[2] = 1;
    if (enqueue(c, kern, 3, g, NULL, err, errlen) < 0)
        return -1;
    r->depth = malloc(outn * sizeof(float));
    if (!r->depth) {
        ctx_err(err, errlen, "out of memory");
        return -1;
    }
    if (model_read_buffer(m, s, mid * 4, outn * 4, r->depth, err, errlen) < 0)
        return -1;
    {
        /* Statistics; the median from a strided sample of at most 1 M. */
        const size_t step = outn > 1000000 ? outn / 1000000 : 1;
        size_t ns = 0;
        float *smp = malloc(sizeof(float) * (outn / step + 1));
        double sum = 0;

        r->depth_min = INFINITY;
        r->depth_max = -INFINITY;
        for (size_t q = 0; q < outn; q++) {
            const float v = r->depth[q];

            sum += v;
            r->depth_min = fminf(r->depth_min, v);
            r->depth_max = fmaxf(r->depth_max, v);
            if (smp && q % step == 0)
                smp[ns++] = v;
        }
        r->depth_mean = (float)(sum / outn);
        if (smp && ns) {
            qsort(smp, ns, sizeof(float), cmp_float);
            r->depth_median = smp[ns / 2];
        }
        free(smp);
    }
    return 0;
}
