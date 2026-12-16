/*
 * MODULE:     libyolocl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Result writers: a text summary for people, JSON for programs
 *             and language models, GeoJSON for GIS (WGS84 lon/lat when the
 *             image is georeferenced), CSV and Ultralytics label files.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include <ogr_srs_api.h>

#include "internal.h"

int yolocl_format_parse(const char *s)
{
    static const char *names[] = {"text", "json", "geojson", "csv", "yolo"};

    for (int i = 0; s && i < 5; i++)
        if (!strcasecmp(s, names[i]))
            return i;
    if (s && (!strcasecmp(s, "txt") || !strcasecmp(s, "human")))
        return YOLOCL_FMT_TEXT;
    return -1;
}

void yolocl_write_options_default(yolocl_write_options *o)
{
    memset(o, 0, sizeof(*o));
    o->wgs84 = 1;
    o->precision = 1;
}

/* ------------------------------------------------------------------------
 * Coordinates: source pixels to the output space. */

enum space { SP_PIXEL, SP_NATIVE, SP_WGS84 };

struct xform {
    enum space sp;
    const yolocl_geo *geo;
    OGRCoordinateTransformationH ct;
    OGRSpatialReferenceH src, dst;
    double pix_area; /* Area of one pixel in CRS units squared. */
    int metres;      /* CRS linear unit is the metre. */
    int prec;        /* Decimals of written coordinates. */
};

static void xform_init(struct xform *t, const yolocl_geo *geo,
                       const yolocl_write_options *o)
{
    memset(t, 0, sizeof(*t));
    t->geo = geo;
    t->prec = o->precision;
    if (!geo || !geo->has_gt)
        return;
    t->sp = SP_NATIVE;
    t->prec = 3;
    t->pix_area = fabs(geo->gt[1] * geo->gt[5] - geo->gt[2] * geo->gt[4]);
    if (geo->srs_wkt) {
        t->src = OSRNewSpatialReference(geo->srs_wkt);
        if (t->src && OSRIsProjected(t->src)) {
            char *unit = NULL;
            const double f = OSRGetLinearUnits(t->src, &unit);

            t->metres = fabs(f - 1.0) < 1e-9;
        }
        else if (t->src && OSRIsGeographic(t->src))
            t->prec = 8;
    }
    if (o->wgs84 && t->src) {
        t->dst = OSRNewSpatialReference(NULL);
        OSRImportFromEPSG(t->dst, 4326);
        OSRSetAxisMappingStrategy(t->src, OAMS_TRADITIONAL_GIS_ORDER);
        OSRSetAxisMappingStrategy(t->dst, OAMS_TRADITIONAL_GIS_ORDER);
        t->ct = OCTNewCoordinateTransformation(t->src, t->dst);
        if (t->ct) {
            t->sp = SP_WGS84;
            t->prec = 7;
        }
    }
}

static void xform_free(struct xform *t)
{
    if (t->ct)
        OCTDestroyCoordinateTransformation(t->ct);
    if (t->src)
        OSRDestroySpatialReference(t->src);
    if (t->dst)
        OSRDestroySpatialReference(t->dst);
}

static void to_out(const struct xform *t, double px, double py, double *x,
                   double *y)
{
    const double *g;

    if (t->sp == SP_PIXEL) {
        *x = px;
        *y = py;
        return;
    }
    g = t->geo->gt;
    *x = g[0] + px * g[1] + py * g[2];
    *y = g[3] + px * g[4] + py * g[5];
    if (t->sp == SP_WGS84)
        OCTTransform(t->ct, 1, x, y, NULL);
}

/* ------------------------------------------------------------------------
 * Helpers. */

static void json_string(FILE *f, const char *s)
{
    fputc('"', f);
    for (; s && *s; s++) {
        const unsigned char c = (unsigned char)*s;

        if (c == '"' || c == '\\')
            fprintf(f, "\\%c", c);
        else if (c == '\n')
            fputs("\\n", f);
        else if (c == '\t')
            fputs("\\t", f);
        else if (c < 0x20)
            fprintf(f, "\\u%04x", c);
        else
            fputc(c, f);
    }
    fputc('"', f);
}

static void csv_string(FILE *f, const char *s)
{
    if (!strpbrk(s, ",\"\n")) {
        fputs(s, f);
        return;
    }
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '"')
            fputc('"', f);
        fputc(*s, f);
    }
    fputc('"', f);
}

static const char *cname(const yolocl_model *m, int c)
{
    const char *s = yolocl_model_class_name(m, c);

    return s ? s : "?";
}

/* A number with at most prec decimals, trailing zeros removed (JSON). */
static void num(FILE *f, double v, int prec)
{
    char b[64];
    int n;

    if (!isfinite(v)) {
        fputs("null", f);
        return;
    }
    n = snprintf(b, sizeof(b), "%.*f", prec, v);
    if (strchr(b, '.')) {
        while (n > 0 && b[n - 1] == '0')
            b[--n] = 0;
        if (n > 0 && b[n - 1] == '.')
            b[--n] = 0;
    }
    if (!strcmp(b, "-0"))
        strcpy(b, "0");
    fputs(b, f);
}

static void point(FILE *f, const struct xform *t, double px, double py)
{
    double x, y;

    to_out(t, px, py, &x, &y);
    fputc('[', f);
    num(f, x, t->prec);
    fputc(',', f);
    num(f, y, t->prec);
    fputc(']', f);
}

/* Corners of an oriented box, in source pixels. */
static void obb_corners(const float *o, double *px, double *py)
{
    const double c = cos(o[4]), s = sin(o[4]);
    const double dx[4] = {-1, 1, 1, -1}, dy[4] = {-1, -1, 1, 1};

    for (int k = 0; k < 4; k++) {
        const double ux = dx[k] * o[2] / 2, uy = dy[k] * o[3] / 2;

        px[k] = o[0] + ux * c - uy * s;
        py[k] = o[1] + ux * s + uy * c;
    }
}

/* Polygon (or multipolygon) coordinates array, GeoJSON style. In pixel
 * space the rings are written as they are; GeoJSON's winding rule is for
 * lon/lat (RFC 7946 says parsers must not reject either). */
static void poly_coords(FILE *f, const struct xform *t, const yolocl_polygon *p,
                        int multi)
{
    int ring = 0, pt = 0;

    if (multi)
        fputc('[', f);
    for (int q = 0; q < p->nparts; q++) {
        if (q)
            fputc(',', f);
        fputc('[', f);
        for (int r = 0; r < p->part_rings[q]; r++, ring++) {
            if (r)
                fputc(',', f);
            fputc('[', f);
            for (int i = 0; i < p->ring_len[ring]; i++, pt++) {
                if (i)
                    fputc(',', f);
                point(f, t, p->xy[2 * pt], p->xy[2 * pt + 1]);
            }
            fputc(']', f);
        }
        fputc(']', f);
        if (!multi)
            break;
    }
    if (multi)
        fputc(']', f);
}

static void geometry(FILE *f, const struct xform *t, const yolocl_result *r,
                     const yolocl_object *o)
{
    if (o->poly && o->poly->nparts > 0) {
        const int multi = o->poly->nparts > 1;

        fprintf(f, "{\"type\":\"%s\",\"coordinates\":",
                multi ? "MultiPolygon" : "Polygon");
        poly_coords(f, t, o->poly, multi);
        fputc('}', f);
        return;
    }
    fputs("{\"type\":\"Polygon\",\"coordinates\":[[", f);
    if (r->task == YOLOCL_TASK_OBB) {
        double px[4], py[4];

        obb_corners(o->obb, px, py);
        for (int k = 0; k <= 4; k++) {
            if (k)
                fputc(',', f);
            point(f, t, px[k % 4], py[k % 4]);
        }
    }
    else {
        const double x[5] = {o->box[0], o->box[2], o->box[2], o->box[0],
                             o->box[0]};
        const double y[5] = {o->box[1], o->box[1], o->box[3], o->box[3],
                             o->box[1]};

        for (int k = 0; k < 5; k++) {
            if (k)
                fputc(',', f);
            point(f, t, x[k], y[k]);
        }
    }
    fputs("]]}", f);
}

static void footprint(FILE *f, const struct xform *t, int w, int h)
{
    const double x[5] = {0, w, w, 0, 0}, y[5] = {0, 0, h, h, 0};

    fputs("{\"type\":\"Polygon\",\"coordinates\":[[", f);
    for (int k = 0; k < 5; k++) {
        if (k)
            fputc(',', f);
        point(f, t, x[k], y[k]);
    }
    fputs("]]}", f);
}

static int is_detection(yolocl_task t)
{
    return t == YOLOCL_TASK_DETECT || t == YOLOCL_TASK_SEGMENT ||
           t == YOLOCL_TASK_POSE || t == YOLOCL_TASK_OBB;
}

/* Objects per class, in descending order of count. */
static int class_counts(const yolocl_model *m, const yolocl_result *r, int *cls,
                        int *cnt)
{
    const int nc = yolocl_model_num_classes(m);
    int *c = calloc((size_t)(nc > 0 ? nc : 1), sizeof(int)), n = 0;

    if (!c)
        return 0;
    for (int i = 0; i < r->n; i++)
        if (r->obj[i].cls >= 0 && r->obj[i].cls < nc)
            c[r->obj[i].cls]++;
    for (int k = 0; k < nc; k++)
        if (c[k]) {
            int j = n++;

            while (j > 0 && cnt[j - 1] < c[k]) {
                cls[j] = cls[j - 1];
                cnt[j] = cnt[j - 1];
                j--;
            }
            cls[j] = k;
            cnt[j] = c[k];
        }
    free(c);
    return n;
}

static double area_units(const struct xform *t, double px)
{
    return t->sp == SP_PIXEL ? NAN : px * t->pix_area;
}

/* ------------------------------------------------------------------------
 * Text. */

static void write_text(FILE *f, const yolocl_model *m, const yolocl_result *r,
                       const yolocl_geo *geo, const yolocl_write_options *o,
                       const struct xform *t)
{
    const char *src = o->source ? o->source : "image";

    fprintf(f, "%s: %dx%d, %s model %s", src, r->width, r->height,
            yolocl_task_name(r->task), yolocl_model_name(m));
    if (r->tiles > 1)
        fprintf(f, ", %d tiles", r->tiles);
    fprintf(f, ", %.1f ms (pre %.1f, inference %.1f, post %.1f)\n",
            r->t_pre + r->t_infer + r->t_post, r->t_pre, r->t_infer, r->t_post);
    if (geo && geo->has_gt) {
        fprintf(f, "Georeferenced: pixel %.4g x %.4g", fabs(geo->gt[1]),
                fabs(geo->gt[5]));
        if (geo->epsg)
            fprintf(f, ", EPSG:%d", geo->epsg);
        else if (geo->srs_wkt)
            fprintf(f, ", CRS without EPSG code");
        fputc('\n', f);
    }

    if (is_detection(r->task)) {
        const int nc = yolocl_model_num_classes(m);
        int *cls = malloc(sizeof(int) * (nc > 0 ? nc : 1));
        int *cnt = malloc(sizeof(int) * (nc > 0 ? nc : 1));
        const int k = cls && cnt ? class_counts(m, r, cls, cnt) : 0;

        if (r->n == 0)
            fprintf(f, "No objects found.\n");
        else {
            fprintf(f, "Found %d object%s:", r->n, r->n > 1 ? "s" : "");
            for (int i = 0; i < k; i++)
                fprintf(f, "%s %d %s", i ? "," : "", cnt[i], cname(m, cls[i]));
            fputc('\n', f);
        }
        free(cls);
        free(cnt);
        for (int i = 0; i < r->n; i++) {
            const yolocl_object *b = &r->obj[i];

            fprintf(f, "  %3d %-16s %.2f  box (%.0f, %.0f)-(%.0f, %.0f)", i + 1,
                    cname(m, b->cls), b->score, b->box[0], b->box[1], b->box[2],
                    b->box[3]);
            if (r->task == YOLOCL_TASK_OBB)
                fprintf(f, "  %.0fx%.0f at %.1f deg", b->obb[2], b->obb[3],
                        b->obb[4] * 180.0 / M_PI);
            if (r->task == YOLOCL_TASK_SEGMENT && b->area_px > 0) {
                fprintf(f, "  area %.0f px", b->area_px);
                if (t->metres)
                    fprintf(f, " (%.1f m2)", area_units(t, b->area_px));
            }
            if (t->sp != SP_PIXEL) {
                double x, y;

                to_out(t, (b->box[0] + b->box[2]) / 2,
                       (b->box[1] + b->box[3]) / 2, &x, &y);
                if (t->sp == SP_WGS84)
                    fprintf(f, "  at lon %.6f lat %.6f", x, y);
                else
                    fprintf(f, "  at %.2f %.2f", x, y);
            }
            if (b->kpts) {
                int vis = 0;

                for (int q = 0; q < b->nkpt; q++)
                    vis += b->kpts[3 * q + 2] >= 0.5f;
                fprintf(f, "  %d/%d keypoints visible", vis, b->nkpt);
            }
            fputc('\n', f);
        }
    }
    else if (r->task == YOLOCL_TASK_CLASSIFY) {
        for (int i = 0; i < r->ntop; i++)
            fprintf(f, "  %d. %-24s %.4f\n", i + 1, cname(m, r->top_cls[i]),
                    r->top_prob[i]);
    }
    else if (r->task == YOLOCL_TASK_SEMANTIC) {
        const double tot = (double)r->width * r->height;
        const int nc = yolocl_model_num_classes(m);

        fprintf(f, "Class cover:\n");
        for (int pass = 0; pass < 1; pass++) {
            int *ord = malloc(sizeof(int) * (nc > 0 ? nc : 1)), n = 0;

            for (int c = 0; ord && c < nc && c < 256; c++)
                if (r->class_pixels && r->class_pixels[c]) {
                    int j = n++;

                    while (j > 0 &&
                           r->class_pixels[ord[j - 1]] < r->class_pixels[c]) {
                        ord[j] = ord[j - 1];
                        j--;
                    }
                    ord[j] = c;
                }
            for (int i = 0; i < n; i++) {
                const int c = ord[i];

                fprintf(f, "  %-24s %6.2f%%  %lld px", cname(m, c),
                        100.0 * r->class_pixels[c] / tot,
                        (long long)r->class_pixels[c]);
                if (t->metres)
                    fprintf(f, "  %.1f m2",
                            area_units(t, (double)r->class_pixels[c]));
                fputc('\n', f);
            }
            free(ord);
        }
    }
    else if (r->task == YOLOCL_TASK_DEPTH) {
        fprintf(f, "Depth (m): min %.3f, median %.3f, mean %.3f, max %.3f\n",
                r->depth_min, r->depth_median, r->depth_mean, r->depth_max);
    }
    if (o->raster_out)
        fprintf(f, "Raster written: %s\n", o->raster_out);
}

/* ------------------------------------------------------------------------
 * JSON. */

static void json_object_body(FILE *f, const yolocl_model *m,
                             const yolocl_result *r, const yolocl_object *b,
                             const struct xform *t, const struct xform *pix,
                             int pixel_coords)
{
    fprintf(f, "\"class_id\":%d,\"class\":", b->cls);
    json_string(f, cname(m, b->cls));
    fputs(",\"confidence\":", f);
    num(f, b->score, 4);
    fputs(",\"box\":[", f);
    for (int k = 0; k < 4; k++) {
        if (k)
            fputc(',', f);
        num(f, b->box[k], pix->prec);
    }
    fputc(']', f);
    if (r->task == YOLOCL_TASK_OBB) {
        fputs(",\"obb\":{\"cx\":", f);
        num(f, b->obb[0], pix->prec);
        fputs(",\"cy\":", f);
        num(f, b->obb[1], pix->prec);
        fputs(",\"w\":", f);
        num(f, b->obb[2], pix->prec);
        fputs(",\"h\":", f);
        num(f, b->obb[3], pix->prec);
        fputs(",\"angle_deg\":", f);
        num(f, b->obb[4] * 180.0 / M_PI, 2);
        fputc('}', f);
    }
    if (b->area_px > 0) {
        fputs(",\"area_px\":", f);
        num(f, b->area_px, 0);
        if (t->sp != SP_PIXEL) {
            fprintf(f, ",\"area_%s\":", t->metres ? "m2" : "crs_units2");
            num(f, area_units(t, b->area_px), 3);
        }
    }
    if (t->sp != SP_PIXEL) {
        fputs(",\"center\":", f);
        point(f, t, (b->box[0] + b->box[2]) / 2, (b->box[1] + b->box[3]) / 2);
    }
    if (b->kpts) {
        fputs(",\"keypoints\":[", f);
        for (int q = 0; q < b->nkpt; q++) {
            const char *kn = yolocl_model_kpt_name(m, q);
            double x, y;

            if (q)
                fputc(',', f);
            fputc('{', f);
            if (kn) {
                fputs("\"name\":", f);
                json_string(f, kn);
                fputc(',', f);
            }
            fputs("\"x\":", f);
            num(f, b->kpts[3 * q], pix->prec);
            fputs(",\"y\":", f);
            num(f, b->kpts[3 * q + 1], pix->prec);
            fputs(",\"visibility\":", f);
            num(f, b->kpts[3 * q + 2], 3);
            if (t->sp != SP_PIXEL) {
                to_out(t, b->kpts[3 * q], b->kpts[3 * q + 1], &x, &y);
                fputs(",\"coord\":[", f);
                num(f, x, t->prec);
                fputc(',', f);
                num(f, y, t->prec);
                fputc(']', f);
            }
            fputc('}', f);
        }
        fputc(']', f);
    }
    if (b->poly && (pixel_coords || t->sp == SP_PIXEL)) {
        fputs(",\"polygon_px\":", f);
        poly_coords(f, pix, b->poly, 1);
    }
    if (b->poly && t->sp != SP_PIXEL) {
        fputs(",\"polygon\":", f);
        poly_coords(f, t, b->poly, 1);
    }
}

static void write_json(FILE *f, const yolocl_model *m, const yolocl_result *r,
                       const yolocl_geo *geo, const yolocl_write_options *o,
                       const struct xform *t)
{
    struct xform pix;
    const int nc = yolocl_model_num_classes(m);

    memset(&pix, 0, sizeof(pix));
    pix.prec = o->precision;
    fputs("{\"source\":", f);
    json_string(f, o->source ? o->source : "");
    fprintf(f, ",\"width\":%d,\"height\":%d,\"task\":", r->width, r->height);
    json_string(f, yolocl_task_name(r->task));
    fputs(",\"model\":", f);
    json_string(f, yolocl_model_name(m));
    fprintf(f, ",\"library\":\"libyolocl %s\"", yolocl_version());
    fputs(",\"timing_ms\":{\"pre\":", f);
    num(f, r->t_pre, 2);
    fputs(",\"inference\":", f);
    num(f, r->t_infer, 2);
    fputs(",\"post\":", f);
    num(f, r->t_post, 2);
    fputc('}', f);
    if (r->tiles > 1)
        fprintf(f, ",\"tiles\":%d", r->tiles);
    if (is_detection(r->task))
        fprintf(f, ",\"nms\":%s", r->end2end ? "false" : "true");
    fputs(",\"coordinates\":", f);
    json_string(f, t->sp == SP_WGS84 ? "EPSG:4326 lon/lat"
                   : t->sp == SP_NATIVE
                       ? "raster CRS"
                       : "pixels (x right, y down, origin at the "
                         "top-left image corner)");
    if (geo && geo->has_gt) {
        fputs(",\"geotransform\":[", f);
        for (int k = 0; k < 6; k++) {
            if (k)
                fputc(',', f);
            fprintf(f, "%.12g", geo->gt[k]);
        }
        fputc(']', f);
        if (geo->epsg)
            fprintf(f, ",\"epsg\":%d", geo->epsg);
    }
    if (o->raster_out) {
        fputs(",\"raster\":", f);
        json_string(f, o->raster_out);
    }

    if (is_detection(r->task)) {
        int *cls = malloc(sizeof(int) * (nc > 0 ? nc : 1));
        int *cnt = malloc(sizeof(int) * (nc > 0 ? nc : 1));
        const int k = cls && cnt ? class_counts(m, r, cls, cnt) : 0;

        fprintf(f, ",\"count\":%d,\"counts\":{", r->n);
        for (int i = 0; i < k; i++) {
            if (i)
                fputc(',', f);
            json_string(f, cname(m, cls[i]));
            fprintf(f, ":%d", cnt[i]);
        }
        fputs("},\"objects\":[", f);
        free(cls);
        free(cnt);
        for (int i = 0; i < r->n; i++) {
            fputs(i ? ",{" : "{", f);
            json_object_body(f, m, r, &r->obj[i], t, &pix, o->pixel_coords);
            fputc('}', f);
        }
        fputs("]", f);
    }
    else if (r->task == YOLOCL_TASK_CLASSIFY) {
        fputs(",\"top\":[", f);
        for (int i = 0; i < r->ntop; i++) {
            fprintf(f, "%s{\"class_id\":%d,\"class\":", i ? "," : "",
                    r->top_cls[i]);
            json_string(f, cname(m, r->top_cls[i]));
            fputs(",\"probability\":", f);
            num(f, r->top_prob[i], 5);
            fputc('}', f);
        }
        fputs("]", f);
    }
    else if (r->task == YOLOCL_TASK_SEMANTIC) {
        const double tot = (double)r->width * r->height;
        int first = 1;

        fputs(",\"classes\":[", f);
        for (int c = 0; c < nc && c < 256; c++) {
            if (!r->class_pixels || !r->class_pixels[c])
                continue;
            fprintf(f, "%s{\"class_id\":%d,\"class\":", first ? "" : ",", c);
            first = 0;
            json_string(f, cname(m, c));
            fprintf(f, ",\"pixels\":%lld,\"fraction\":",
                    (long long)r->class_pixels[c]);
            num(f, r->class_pixels[c] / tot, 5);
            if (t->sp != SP_PIXEL) {
                fprintf(f, ",\"area_%s\":", t->metres ? "m2" : "crs_units2");
                num(f, area_units(t, (double)r->class_pixels[c]), 2);
            }
            fputc('}', f);
        }
        fputs("]", f);
        if (r->n) {
            fputs(",\"regions\":[", f);
            for (int i = 0; i < r->n; i++) {
                fputs(i ? ",{" : "{", f);
                json_object_body(f, m, r, &r->obj[i], t, &pix, o->pixel_coords);
                fputc('}', f);
            }
            fputs("]", f);
        }
    }
    else if (r->task == YOLOCL_TASK_DEPTH) {
        fputs(",\"depth_m\":{\"min\":", f);
        num(f, r->depth_min, 4);
        fputs(",\"median\":", f);
        num(f, r->depth_median, 4);
        fputs(",\"mean\":", f);
        num(f, r->depth_mean, 4);
        fputs(",\"max\":", f);
        num(f, r->depth_max, 4);
        fputc('}', f);
    }
    fputs("}\n", f);
}

/* ------------------------------------------------------------------------
 * GeoJSON. */

static void feature_props_start(FILE *f, const yolocl_model *m,
                                const yolocl_write_options *o)
{
    fputs("\"properties\":{\"model\":", f);
    json_string(f, yolocl_model_name(m));
    if (o->source) {
        fputs(",\"source\":", f);
        json_string(f, o->source);
    }
}

static void write_geojson(FILE *f, const yolocl_model *m,
                          const yolocl_result *r, const yolocl_geo *geo,
                          const yolocl_write_options *o, const struct xform *t)
{
    struct xform pix;
    int first = 1;

    memset(&pix, 0, sizeof(pix));
    pix.prec = o->precision;
    fputs("{\"type\":\"FeatureCollection\"", f);
    if (t->sp == SP_NATIVE && geo && geo->epsg)
        fprintf(f,
                ",\"crs\":{\"type\":\"name\",\"properties\":{\"name\":"
                "\"urn:ogc:def:crs:EPSG::%d\"}}",
                geo->epsg);
    fputs(",\"features\":[", f);
    if (is_detection(r->task) || (r->task == YOLOCL_TASK_SEMANTIC && r->n)) {
        for (int i = 0; i < r->n; i++) {
            const yolocl_object *b = &r->obj[i];

            fputs(first ? "\n" : ",\n", f);
            first = 0;
            fputs("{\"type\":\"Feature\",\"geometry\":", f);
            geometry(f, t, r, b);
            fputc(',', f);
            feature_props_start(f, m, o);
            fputc(',', f);
            json_object_body(f, m, r, b, t, &pix, 0);
            fputs("}}", f);
        }
    }
    else {
        /* One feature for the whole image. */
        fputs("\n{\"type\":\"Feature\",\"geometry\":", f);
        footprint(f, t, r->width, r->height);
        fputc(',', f);
        feature_props_start(f, m, o);
        fputs(",\"task\":", f);
        json_string(f, yolocl_task_name(r->task));
        if (r->task == YOLOCL_TASK_CLASSIFY && r->ntop > 0) {
            fputs(",\"class\":", f);
            json_string(f, cname(m, r->top_cls[0]));
            fputs(",\"probability\":", f);
            num(f, r->top_prob[0], 5);
            fputs(",\"top\":[", f);
            for (int i = 0; i < r->ntop; i++) {
                fputs(i ? ",{\"class\":" : "{\"class\":", f);
                json_string(f, cname(m, r->top_cls[i]));
                fputs(",\"probability\":", f);
                num(f, r->top_prob[i], 5);
                fputc('}', f);
            }
            fputc(']', f);
        }
        else if (r->task == YOLOCL_TASK_DEPTH) {
            fputs(",\"depth_min_m\":", f);
            num(f, r->depth_min, 4);
            fputs(",\"depth_median_m\":", f);
            num(f, r->depth_median, 4);
            fputs(",\"depth_mean_m\":", f);
            num(f, r->depth_mean, 4);
            fputs(",\"depth_max_m\":", f);
            num(f, r->depth_max, 4);
        }
        else if (r->task == YOLOCL_TASK_SEMANTIC) {
            const double tot = (double)r->width * r->height;
            int c1 = 1;

            fputs(",\"cover\":{", f);
            for (int c = 0; c < yolocl_model_num_classes(m) && c < 256; c++)
                if (r->class_pixels && r->class_pixels[c]) {
                    if (!c1)
                        fputc(',', f);
                    c1 = 0;
                    json_string(f, cname(m, c));
                    fputc(':', f);
                    num(f, r->class_pixels[c] / tot, 5);
                }
            fputc('}', f);
        }
        if (o->raster_out) {
            fputs(",\"raster\":", f);
            json_string(f, o->raster_out);
        }
        fputs("}}", f);
    }
    fputs("\n]}\n", f);
}

/* ------------------------------------------------------------------------
 * CSV. */

static void write_csv(FILE *f, const yolocl_model *m, const yolocl_result *r,
                      const struct xform *t)
{
    const int geo = t->sp != SP_PIXEL;
    const char *gx = t->sp == SP_WGS84 ? "lon" : "x_crs";
    const char *gy = t->sp == SP_WGS84 ? "lat" : "y_crs";

    if (is_detection(r->task)) {
        fprintf(f, "id,class_id,class,confidence,x1,y1,x2,y2,cx,cy,w,h");
        if (r->task == YOLOCL_TASK_OBB)
            fprintf(f, ",obb_cx,obb_cy,obb_w,obb_h,angle_deg");
        if (r->task == YOLOCL_TASK_SEGMENT)
            fprintf(f, ",area_px");
        if (geo)
            fprintf(f, ",%s,%s", gx, gy);
        fputc('\n', f);
        for (int i = 0; i < r->n; i++) {
            const yolocl_object *b = &r->obj[i];

            fprintf(f, "%d,%d,", i + 1, b->cls);
            csv_string(f, cname(m, b->cls));
            fprintf(f, ",%.4f,%.*f,%.*f,%.*f,%.*f,%.*f,%.*f,%.*f,%.*f",
                    b->score, t->prec, b->box[0], t->prec, b->box[1], t->prec,
                    b->box[2], t->prec, b->box[3], t->prec,
                    (b->box[0] + b->box[2]) / 2, t->prec,
                    (b->box[1] + b->box[3]) / 2, t->prec, b->box[2] - b->box[0],
                    t->prec, b->box[3] - b->box[1]);
            if (r->task == YOLOCL_TASK_OBB)
                fprintf(f, ",%.2f,%.2f,%.2f,%.2f,%.2f", b->obb[0], b->obb[1],
                        b->obb[2], b->obb[3], b->obb[4] * 180.0 / M_PI);
            if (r->task == YOLOCL_TASK_SEGMENT)
                fprintf(f, ",%.0f", b->area_px);
            if (geo) {
                double x, y;

                to_out(t, (b->box[0] + b->box[2]) / 2,
                       (b->box[1] + b->box[3]) / 2, &x, &y);
                fprintf(f, t->sp == SP_WGS84 ? ",%.7f,%.7f" : ",%.3f,%.3f", x,
                        y);
            }
            fputc('\n', f);
        }
    }
    else if (r->task == YOLOCL_TASK_CLASSIFY) {
        fprintf(f, "rank,class_id,class,probability\n");
        for (int i = 0; i < r->ntop; i++) {
            fprintf(f, "%d,%d,", i + 1, r->top_cls[i]);
            csv_string(f, cname(m, r->top_cls[i]));
            fprintf(f, ",%.5f\n", r->top_prob[i]);
        }
    }
    else if (r->task == YOLOCL_TASK_SEMANTIC) {
        const double tot = (double)r->width * r->height;

        fprintf(f, "class_id,class,pixels,fraction%s\n",
                geo ? (t->metres ? ",area_m2" : ",area_crs_units2") : "");
        for (int c = 0; c < yolocl_model_num_classes(m) && c < 256; c++) {
            if (!r->class_pixels || !r->class_pixels[c])
                continue;
            fprintf(f, "%d,", c);
            csv_string(f, cname(m, c));
            fprintf(f, ",%lld,%.5f", (long long)r->class_pixels[c],
                    r->class_pixels[c] / tot);
            if (geo)
                fprintf(f, ",%.2f", area_units(t, (double)r->class_pixels[c]));
            fputc('\n', f);
        }
    }
    else if (r->task == YOLOCL_TASK_DEPTH) {
        fprintf(
            f,
            "statistic,depth_m\nmin,%.4f\nmedian,%.4f\nmean,%.4f\nmax,%.4f\n",
            r->depth_min, r->depth_median, r->depth_mean, r->depth_max);
    }
}

/* ------------------------------------------------------------------------
 * Ultralytics labels (normalised to the image size). */

static int write_yolo(FILE *f, const yolocl_model *m, const yolocl_result *r)
{
    const double W = r->width, H = r->height;

    if (r->task == YOLOCL_TASK_CLASSIFY) {
        for (int i = 0; i < r->ntop; i++)
            fprintf(f, "%.2f %s\n", r->top_prob[i], cname(m, r->top_cls[i]));
        return 0;
    }
    if (!is_detection(r->task))
        return -1;
    for (int i = 0; i < r->n; i++) {
        const yolocl_object *b = &r->obj[i];

        fprintf(f, "%d", b->cls);
        if (r->task == YOLOCL_TASK_OBB) {
            double px[4], py[4];

            obb_corners(b->obb, px, py);
            for (int k = 0; k < 4; k++)
                fprintf(f, " %.6f %.6f", px[k] / W, py[k] / H);
        }
        else if (r->task == YOLOCL_TASK_SEGMENT && b->poly) {
            /* Outer ring of the largest part. */
            int best = 0, bestn = 0, ring = 0, pt = 0, bpt = 0;

            for (int q = 0; q < b->poly->nparts; q++) {
                if (b->poly->ring_len[ring] > bestn) {
                    bestn = b->poly->ring_len[ring];
                    best = ring;
                    bpt = pt;
                }
                for (int rr = 0; rr < b->poly->part_rings[q]; rr++, ring++)
                    pt += b->poly->ring_len[ring];
            }
            (void)best;
            for (int k = 0; k + 1 < bestn; k++)
                fprintf(f, " %.6f %.6f", b->poly->xy[2 * (bpt + k)] / W,
                        b->poly->xy[2 * (bpt + k) + 1] / H);
        }
        else {
            fprintf(f, " %.6f %.6f %.6f %.6f", (b->box[0] + b->box[2]) / 2 / W,
                    (b->box[1] + b->box[3]) / 2 / H,
                    (b->box[2] - b->box[0]) / W, (b->box[3] - b->box[1]) / H);
            for (int k = 0; b->kpts && k < b->nkpt; k++)
                fprintf(f, " %.6f %.6f %.6f", b->kpts[3 * k] / W,
                        b->kpts[3 * k + 1] / H, b->kpts[3 * k + 2]);
        }
        fprintf(f, " %.6f\n", b->score);
    }
    return 0;
}

int yolocl_write(FILE *f, yolocl_format fmt, const yolocl_model *m,
                 const yolocl_result *r, const yolocl_geo *geo,
                 const yolocl_write_options *o)
{
    yolocl_write_options def;
    struct xform t;
    int rc = 0;

    if (!o) {
        yolocl_write_options_default(&def);
        o = &def;
    }
    xform_init(&t, geo, o);
    switch (fmt) {
    case YOLOCL_FMT_TEXT:
        write_text(f, m, r, geo, o, &t);
        break;
    case YOLOCL_FMT_JSON:
        write_json(f, m, r, geo, o, &t);
        break;
    case YOLOCL_FMT_GEOJSON:
        write_geojson(f, m, r, geo, o, &t);
        break;
    case YOLOCL_FMT_CSV:
        write_csv(f, m, r, &t);
        break;
    case YOLOCL_FMT_YOLO:
        rc = write_yolo(f, m, r);
        break;
    default:
        rc = -1;
    }
    xform_free(&t);
    return rc < 0 || ferror(f) ? -1 : 0;
}
