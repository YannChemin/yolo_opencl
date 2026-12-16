/*
 * MODULE:     libyolocl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Image input through GDAL (any raster format, band choice,
 *             contrast stretch of non-8-bit data, EXIF orientation,
 *             georeferencing) and image output: class-map and depth rasters,
 *             and annotated images for people.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include <cpl_conv.h>
#include <cpl_string.h>
#include <gdal.h>
#include <ogr_srs_api.h>

#include "colormap.h"
#include "font6x13.h"
#include "internal.h"

void yolocl_read_options_default(yolocl_read_options *o)
{
    memset(o, 0, sizeof(*o));
    o->pct_low = 2.0;
    o->pct_high = 98.0;
}

void yolocl_image_free(yolocl_image *img)
{
    if (img && img->owned)
        free(img->data);
    if (img)
        memset(img, 0, sizeof(*img));
}

void yolocl_geo_free(yolocl_geo *geo)
{
    if (!geo)
        return;
    CPLFree(geo->srs_wkt);
    memset(geo, 0, sizeof(*geo));
}

int yolocl_image_from_pixels(yolocl_image *img, const uint8_t *data, int width,
                             int height, int stride, yolocl_pixfmt fmt)
{
    const int cn = fmt == YOLOCL_PIX_GRAY                           ? 1
                   : fmt == YOLOCL_PIX_RGB || fmt == YOLOCL_PIX_BGR ? 3
                                                                    : 4;

    memset(img, 0, sizeof(*img));
    if (width <= 0 || height <= 0 || !data)
        return -1;
    if (stride <= 0)
        stride = width * cn;
    img->data = malloc((size_t)width * height * 3);
    if (!img->data)
        return -1;
    img->width = width;
    img->height = height;
    img->stride = width * 3;
    img->owned = 1;
    for (int y = 0; y < height; y++) {
        const uint8_t *s = data + (size_t)y * stride;
        uint8_t *d = img->data + (size_t)y * img->stride;

        for (int x = 0; x < width; x++, s += cn, d += 3) {
            if (cn == 1)
                d[0] = d[1] = d[2] = s[0];
            else if (fmt == YOLOCL_PIX_BGR || fmt == YOLOCL_PIX_BGRA) {
                d[0] = s[2];
                d[1] = s[1];
                d[2] = s[0];
            }
            else {
                d[0] = s[0];
                d[1] = s[1];
                d[2] = s[2];
            }
        }
    }
    return 0;
}

/* Apply an EXIF orientation (2..8) to an RGB image, as cv2.imread does. */
static int apply_orientation(yolocl_image *img, int o)
{
    const int w = img->width, h = img->height;
    const int swap = o >= 5;
    const int nw = swap ? h : w, nh = swap ? w : h;
    uint8_t *d;

    if (o < 2 || o > 8)
        return 0;
    d = malloc((size_t)nw * nh * 3);
    if (!d)
        return -1;
    for (int y = 0; y < nh; y++)
        for (int x = 0; x < nw; x++) {
            int sx, sy;

            switch (o) {
            case 2:
                sx = w - 1 - x;
                sy = y;
                break;
            case 3:
                sx = w - 1 - x;
                sy = h - 1 - y;
                break;
            case 4:
                sx = x;
                sy = h - 1 - y;
                break;
            case 5:
                sx = y;
                sy = x;
                break;
            case 6:
                sx = y;
                sy = h - 1 - x;
                break;
            case 7:
                sx = w - 1 - y;
                sy = h - 1 - x;
                break;
            default:
                sx = w - 1 - y;
                sy = x;
                break;
            }
            memcpy(d + ((size_t)y * nw + x) * 3,
                   img->data + (size_t)sy * img->stride + (size_t)sx * 3, 3);
        }
    if (img->owned)
        free(img->data);
    img->data = d;
    img->width = nw;
    img->height = nh;
    img->stride = nw * 3;
    img->owned = 1;
    return 0;
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;

    return x < y ? -1 : x > y;
}

int yolocl_image_read(const char *path, const yolocl_read_options *ro,
                      yolocl_image *img, yolocl_geo *geo, char *err,
                      size_t errlen)
{
    yolocl_read_options def;
    GDALDatasetH ds;
    int nb, bands[3], w, h, byte, rc = -1;
    GDALColorTableH ct = NULL;

    if (!ro) {
        yolocl_read_options_default(&def);
        ro = &def;
    }
    memset(img, 0, sizeof(*img));
    if (geo)
        memset(geo, 0, sizeof(*geo));
    GDALAllRegister();
    CPLPushErrorHandler(CPLQuietErrorHandler);
    ds = GDALOpenEx(path, GDAL_OF_RASTER | GDAL_OF_READONLY, NULL, NULL, NULL);
    CPLPopErrorHandler();
    if (!ds) {
        ctx_err(err, errlen, "%s: cannot open as a raster (%s)", path,
                CPLGetLastErrorMsg());
        return -1;
    }
    nb = GDALGetRasterCount(ds);
    w = GDALGetRasterXSize(ds);
    h = GDALGetRasterYSize(ds);
    if (nb < 1) {
        ctx_err(err, errlen, "%s: no raster band", path);
        goto done;
    }
    if (ro->bands[0] > 0) {
        for (int i = 0; i < 3; i++) {
            bands[i] = ro->bands[i] > 0 ? ro->bands[i] : ro->bands[0];
            if (bands[i] > nb) {
                ctx_err(err, errlen, "%s has %d bands; band %d requested", path,
                        nb, bands[i]);
                goto done;
            }
        }
    }
    else if (nb >= 3) {
        int r = 0, g = 0, b = 0;

        for (int i = 1; i <= nb; i++) {
            const GDALColorInterp ci =
                GDALGetRasterColorInterpretation(GDALGetRasterBand(ds, i));

            if (ci == GCI_RedBand && !r)
                r = i;
            else if (ci == GCI_GreenBand && !g)
                g = i;
            else if (ci == GCI_BlueBand && !b)
                b = i;
        }
        bands[0] = r ? r : 1;
        bands[1] = g ? g : 2;
        bands[2] = b ? b : 3;
    }
    else {
        bands[0] = bands[1] = bands[2] = 1;
        ct = GDALGetRasterColorTable(GDALGetRasterBand(ds, 1));
    }
    byte = 1;
    for (int i = 0; i < 3; i++)
        if (GDALGetRasterDataType(GDALGetRasterBand(ds, bands[i])) != GDT_Byte)
            byte = 0;
    img->data = malloc((size_t)w * h * 3);
    if (!img->data) {
        ctx_err(err, errlen,
                "%s: %dx%d pixels do not fit in memory; use a "
                "VRT or gdal_translate -outsize to reduce it",
                path, w, h);
        goto done;
    }
    img->width = w;
    img->height = h;
    img->stride = w * 3;
    img->owned = 1;
    if (byte && !ro->force_stretch) {
        if (GDALDatasetRasterIO(ds, GF_Read, 0, 0, w, h, img->data, w, h,
                                GDT_Byte, 3, bands, 3, (GSpacing)w * 3,
                                1) != CE_None) {
            ctx_err(err, errlen, "%s: read error: %s", path,
                    CPLGetLastErrorMsg());
            goto done;
        }
        if (ct) {
            /* Palette image: expand the colour table. */
            for (size_t i = 0; i < (size_t)w * h; i++) {
                const GDALColorEntry *e =
                    GDALGetColorEntry(ct, img->data[3 * i]);

                if (e) {
                    img->data[3 * i] = (uint8_t)e->c1;
                    img->data[3 * i + 1] = (uint8_t)e->c2;
                    img->data[3 * i + 2] = (uint8_t)e->c3;
                }
            }
        }
    }
    else {
        /* Non-8-bit data: per-band percentile stretch to 0..255, ignoring
         * nodata, statistics from a strided sample. */
        float *row = malloc(sizeof(float) * w);

        if (!row) {
            ctx_err(err, errlen, "out of memory");
            goto done;
        }
        for (int c = 0; c < 3; c++) {
            GDALRasterBandH b = GDALGetRasterBand(ds, bands[c]);
            int has_nd = 0;
            const double nd = GDALGetRasterNoDataValue(b, &has_nd);
            const int sy = h > 1000 ? h / 1000 : 1,
                      sx = w > 1000 ? w / 1000 : 1;
            double *smp =
                malloc(sizeof(double) * ((size_t)(h / sy + 1) * (w / sx + 1)));
            size_t ns = 0;
            double lo = 0, hi = 255;

            for (int y = 0; smp && y < h; y += sy) {
                if (GDALRasterIO(b, GF_Read, 0, y, w, 1, row, w, 1, GDT_Float32,
                                 0, 0) != CE_None)
                    break;
                for (int x = 0; x < w; x += sx)
                    if (isfinite(row[x]) && !(has_nd && row[x] == (float)nd))
                        smp[ns++] = row[x];
            }
            if (ns) {
                qsort(smp, ns, sizeof(double), cmp_double);
                lo = ro->pct_low < 0
                         ? smp[0]
                         : smp[(size_t)(ro->pct_low / 100.0 * (ns - 1))];
                hi = ro->pct_high < 0
                         ? smp[ns - 1]
                         : smp[(size_t)(ro->pct_high / 100.0 * (ns - 1))];
            }
            free(smp);
            if (hi <= lo)
                hi = lo + 1;
            for (int y = 0; y < h; y++) {
                if (GDALRasterIO(b, GF_Read, 0, y, w, 1, row, w, 1, GDT_Float32,
                                 0, 0) != CE_None) {
                    ctx_err(err, errlen, "%s: read error", path);
                    free(row);
                    goto done;
                }
                for (int x = 0; x < w; x++) {
                    double v = (row[x] - lo) / (hi - lo) * 255.0;

                    if (!isfinite(row[x]) || (has_nd && row[x] == (float)nd))
                        v = 0;
                    img->data[((size_t)y * w + x) * 3 + c] =
                        (uint8_t)(v < 0     ? 0
                                  : v > 255 ? 255
                                            : v + 0.5);
                }
            }
        }
        free(row);
    }
    if (geo) {
        double gt[6];

        if (GDALGetGeoTransform(ds, gt) == CE_None &&
            !(gt[0] == 0 && gt[1] == 1 && gt[2] == 0 && gt[3] == 0 &&
              gt[4] == 0 && fabs(gt[5]) == 1)) {
            OGRSpatialReferenceH srs = GDALGetSpatialRef(ds);

            geo->has_gt = 1;
            memcpy(geo->gt, gt, sizeof(gt));
            if (srs) {
                const char *code;

                OSRExportToWkt(srs, &geo->srs_wkt);
                code = OSRGetAuthorityCode(srs, NULL);
                if (code && OSRGetAuthorityName(srs, NULL) &&
                    strcmp(OSRGetAuthorityName(srs, NULL), "EPSG") == 0)
                    geo->epsg = atoi(code);
            }
        }
    }
    if (!geo || !geo->has_gt) {
        const char *o = GDALGetMetadataItem(ds, "EXIF_Orientation", NULL);

        if (o && apply_orientation(img, atoi(o)) < 0) {
            ctx_err(err, errlen, "out of memory");
            goto done;
        }
    }
    rc = 0;
done:
    if (rc < 0)
        yolocl_image_free(img);
    GDALClose(ds);
    return rc;
}

/* ------------------------------------------------------------------------
 * Output rasters. */

static const char *driver_for(const char *path)
{
    const char *e = strrchr(path, '.');

    if (!e)
        return "GTiff";
    e++;
    if (!strcasecmp(e, "png"))
        return "PNG";
    if (!strcasecmp(e, "jpg") || !strcasecmp(e, "jpeg"))
        return "JPEG";
    if (!strcasecmp(e, "webp"))
        return "WEBP";
    if (!strcasecmp(e, "tif") || !strcasecmp(e, "tiff"))
        return "GTiff";
    if (!strcasecmp(e, "vrt"))
        return "GTiff";
    return "GTiff";
}

/* Copy an in-memory dataset to path with the driver of its extension. */
static int save_mem(GDALDatasetH mem, const char *path, char *err,
                    size_t errlen)
{
    const char *dn = driver_for(path);
    GDALDriverH drv = GDALGetDriverByName(dn);
    char **opts = NULL;
    GDALDatasetH out;

    if (!drv) {
        ctx_err(err, errlen, "GDAL driver %s is not available", dn);
        return -1;
    }
    if (!strcmp(dn, "GTiff")) {
        opts = CSLSetNameValue(opts, "COMPRESS", "DEFLATE");
        opts = CSLSetNameValue(opts, "TILED", "YES");
    }
    else if (!strcmp(dn, "JPEG"))
        opts = CSLSetNameValue(opts, "QUALITY", "90");
    CPLPushErrorHandler(CPLQuietErrorHandler);
    out = GDALCreateCopy(drv, path, mem, FALSE, opts, NULL, NULL);
    CPLPopErrorHandler();
    CSLDestroy(opts);
    if (!out) {
        ctx_err(err, errlen, "writing %s: %s", path, CPLGetLastErrorMsg());
        return -1;
    }
    GDALClose(out);
    return 0;
}

static GDALDatasetH mem_create(int w, int h, int nb, GDALDataType t,
                               const yolocl_geo *geo)
{
    GDALDriverH md = GDALGetDriverByName("MEM");
    GDALDatasetH ds = md ? GDALCreate(md, "", w, h, nb, t, NULL) : NULL;

    if (ds && geo && geo->has_gt) {
        GDALSetGeoTransform(ds, (double *)geo->gt);
        if (geo->srs_wkt)
            GDALSetProjection(ds, geo->srs_wkt);
    }
    return ds;
}

/* Ultralytics' default colour palette. */
static const uint32_t palette[20] = {
    0xFF3838, 0xFF9D97, 0xFF701F, 0xFFB21D, 0xCFD231, 0x48F90A, 0x92CC17,
    0x3DDB86, 0x1A9334, 0x00D4BB, 0x2C99A8, 0x00C2FF, 0x344593, 0x6473FF,
    0x0018EC, 0x8438FF, 0x520085, 0xCB38FF, 0xFF95C8, 0xFF37C7};

static void class_color(int cls, uint8_t *rgb)
{
    const uint32_t c = palette[(cls < 0 ? 0 : cls) % 20];

    rgb[0] = (uint8_t)(c >> 16);
    rgb[1] = (uint8_t)(c >> 8);
    rgb[2] = (uint8_t)c;
}

/* Inferno colour map (CC0) at t in [0, 1]. */
static void colormap(double t, uint8_t *rgb)
{
    const int i = (int)((t < 0 ? 0 : t > 1 ? 1 : t) * 255.0 + 0.5);

    rgb[0] = inferno[i][0];
    rgb[1] = inferno[i][1];
    rgb[2] = inferno[i][2];
}

int yolocl_write_raster(const char *path, const yolocl_model *m,
                        const yolocl_result *r, const yolocl_geo *geo,
                        char *err, size_t errlen)
{
    GDALDatasetH ds;
    GDALRasterBandH b;
    int rc;

    GDALAllRegister();
    if (r->task == YOLOCL_TASK_SEMANTIC && r->class_map) {
        GDALColorTableH ct = GDALCreateColorTable(GPI_RGB);
        char **cats = NULL;

        ds = mem_create(r->width, r->height, 1, GDT_Byte, geo);
        if (!ds)
            return -1;
        b = GDALGetRasterBand(ds, 1);
        if (GDALRasterIO(b, GF_Write, 0, 0, r->width, r->height, r->class_map,
                         r->width, r->height, GDT_Byte, 0, 0) != CE_None)
            goto io_fail;
        for (int i = 0; i < 256; i++) {
            GDALColorEntry e = {0, 0, 0, 255};
            uint8_t c[3];

            if (i < m->nc) {
                class_color(i, c);
                e.c1 = c[0], e.c2 = c[1], e.c3 = c[2];
            }
            GDALSetColorEntry(ct, i, &e);
        }
        GDALSetRasterColorTable(b, ct);
        GDALDestroyColorTable(ct);
        for (int i = 0; i < m->nc; i++)
            cats = CSLAddString(cats, m->names[i]);
        GDALSetRasterCategoryNames(b, cats);
        CSLDestroy(cats);
        GDALSetDescription(b, "class");
    }
    else if (r->task == YOLOCL_TASK_DEPTH && r->depth) {
        const int png = !strcmp(driver_for(path), "PNG");

        if (png) {
            /* 16-bit PNG: millimetres. */
            uint16_t *mm =
                malloc(sizeof(uint16_t) * (size_t)r->width * r->height);

            if (!mm)
                return -1;
            for (size_t i = 0; i < (size_t)r->width * r->height; i++) {
                const double v = r->depth[i] * 1000.0 + 0.5;

                mm[i] = (uint16_t)(v < 0 ? 0 : v > 65535 ? 65535 : v);
            }
            ds = mem_create(r->width, r->height, 1, GDT_UInt16, geo);
            if (!ds) {
                free(mm);
                return -1;
            }
            b = GDALGetRasterBand(ds, 1);
            rc = GDALRasterIO(b, GF_Write, 0, 0, r->width, r->height, mm,
                              r->width, r->height, GDT_UInt16, 0, 0);
            free(mm);
            if (rc != CE_None)
                goto io_fail;
            GDALSetRasterUnitType(b, "mm");
        }
        else {
            ds = mem_create(r->width, r->height, 1, GDT_Float32, geo);
            if (!ds)
                return -1;
            b = GDALGetRasterBand(ds, 1);
            if (GDALRasterIO(b, GF_Write, 0, 0, r->width, r->height, r->depth,
                             r->width, r->height, GDT_Float32, 0, 0) != CE_None)
                goto io_fail;
            GDALSetRasterUnitType(b, "m");
        }
        GDALSetDescription(b, "depth");
    }
    else {
        ctx_err(err, errlen,
                "only semantic and depth results have a raster; "
                "use an annotated image or GeoJSON for %s",
                yolocl_task_name(r->task));
        return -1;
    }
    GDALSetMetadataItem(ds, "YOLOCL_MODEL", m->name, NULL);
    rc = save_mem(ds, path, err, errlen);
    GDALClose(ds);
    return rc;
io_fail:
    ctx_err(err, errlen, "in-memory raster write failed: %s",
            CPLGetLastErrorMsg());
    GDALClose(ds);
    return -1;
}

/* ------------------------------------------------------------------------
 * Drawing. */

struct canvas {
    uint8_t *p;
    int w, h;
};

static void put(struct canvas *c, int x, int y, const uint8_t *rgb, float a)
{
    uint8_t *q;

    if (x < 0 || y < 0 || x >= c->w || y >= c->h)
        return;
    q = c->p + ((size_t)y * c->w + x) * 3;
    for (int i = 0; i < 3; i++)
        q[i] = (uint8_t)(q[i] * (1 - a) + rgb[i] * a + 0.5f);
}

static void line(struct canvas *c, float x0, float y0, float x1, float y1,
                 int t, const uint8_t *rgb)
{
    const float dx = x1 - x0, dy = y1 - y0;
    const int n = (int)fmaxf(fabsf(dx), fabsf(dy)) + 1;

    for (int i = 0; i <= n; i++) {
        const int x = (int)lroundf(x0 + dx * i / n),
                  y = (int)lroundf(y0 + dy * i / n);

        for (int a = -(t / 2); a <= (t - 1) / 2; a++)
            for (int b = -(t / 2); b <= (t - 1) / 2; b++)
                put(c, x + a, y + b, rgb, 1.0f);
    }
}

static void disc(struct canvas *c, float cx, float cy, int r,
                 const uint8_t *rgb)
{
    for (int y = -r; y <= r; y++)
        for (int x = -r; x <= r; x++)
            if (x * x + y * y <= r * r)
                put(c, (int)cx + x, (int)cy + y, rgb, 1.0f);
}

/* Text with a filled background, scaled s times, top-left at (x, y). */
static void text(struct canvas *c, int x, int y, const char *s, int sc,
                 const uint8_t *bg)
{
    const int n = (int)strlen(s);
    const uint8_t white[3] = {255, 255, 255};
    const int lum = bg[0] * 299 + bg[1] * 587 + bg[2] * 114;
    const uint8_t *fg = lum > 150000 ? (const uint8_t[3]){0, 0, 0} : white;

    for (int yy = 0; yy < FONT_H * sc + 2; yy++)
        for (int xx = 0; xx < n * FONT_W * sc + 2; xx++)
            put(c, x + xx, y + yy, bg, 1.0f);
    for (int i = 0; i < n; i++) {
        const unsigned char ch = (unsigned char)s[i];
        const unsigned char *g =
            ch >= 32 && ch < 127 ? font6x13[ch - 32] : font6x13[0];

        for (int row = 0; row < FONT_H; row++)
            for (int col = 0; col < FONT_W; col++)
                if (g[row] >> (5 - col) & 1)
                    for (int a = 0; a < sc; a++)
                        for (int b = 0; b < sc; b++)
                            put(c, x + 1 + (i * FONT_W + col) * sc + b,
                                y + 1 + row * sc + a, fg, 1.0f);
    }
}

/* Even-odd scanline fill of a polygon's rings, blended with alpha. */
static void fill_polygon(struct canvas *c, const yolocl_polygon *p,
                         const uint8_t *rgb, float alpha)
{
    float ymin = INFINITY, ymax = -INFINITY;
    int npts = 0;
    float *xs;

    for (int r = 0; r < p->nrings; r++)
        npts += p->ring_len[r];
    for (int i = 0; i < npts; i++) {
        ymin = fminf(ymin, p->xy[2 * i + 1]);
        ymax = fmaxf(ymax, p->xy[2 * i + 1]);
    }
    xs = malloc(sizeof(float) * (npts + 1));
    if (!xs)
        return;
    for (int y = (int)fmaxf(floorf(ymin), 0);
         y <= (int)fminf(ceilf(ymax), c->h - 1); y++) {
        const float sy = y + 0.5f;
        int nx = 0, off = 0;

        for (int r = 0; r < p->nrings; r++) {
            const float *v = p->xy + 2 * off;
            const int n = p->ring_len[r];

            for (int i = 0; i + 1 < n; i++) {
                const float y0 = v[2 * i + 1], y1 = v[2 * i + 3];

                if ((y0 <= sy && y1 > sy) || (y1 <= sy && y0 > sy))
                    xs[nx++] = v[2 * i] + (sy - y0) / (y1 - y0) *
                                              (v[2 * i + 2] - v[2 * i]);
            }
            off += n;
        }
        for (int i = 1; i < nx; i++)
            for (int j = i; j > 0 && xs[j - 1] > xs[j]; j--) {
                const float t = xs[j];

                xs[j] = xs[j - 1];
                xs[j - 1] = t;
            }
        for (int i = 0; i + 1 < nx; i += 2)
            for (int x = (int)ceilf(xs[i] - 0.5f);
                 x < (int)ceilf(xs[i + 1] - 0.5f); x++)
                put(c, x, y, rgb, alpha);
    }
    free(xs);
}

static const int coco_skeleton[19][2] = {
    {15, 13}, {13, 11}, {16, 14}, {14, 12}, {11, 12}, {5, 11}, {6, 12},
    {5, 6},   {5, 7},   {6, 8},   {7, 9},   {8, 10},  {1, 2},  {0, 1},
    {0, 2},   {1, 3},   {2, 4},   {3, 5},   {4, 6}};

int yolocl_write_annotated(const char *path, const yolocl_model *m,
                           const yolocl_result *r, const yolocl_image *img,
                           const yolocl_geo *geo, char *err, size_t errlen)
{
    struct canvas cv;
    const int lw =
        (int)fmaxf(roundf((img->width + img->height) / 2 * 0.003f), 2);
    const int sc = lw >= 4 ? lw / 2 : 1;
    GDALDatasetH ds;
    int rc;

    GDALAllRegister();
    cv.w = img->width;
    cv.h = img->height;
    cv.p = malloc((size_t)cv.w * cv.h * 3);
    if (!cv.p) {
        ctx_err(err, errlen, "out of memory");
        return -1;
    }
    for (int y = 0; y < cv.h; y++)
        memcpy(cv.p + (size_t)y * cv.w * 3, img->data + (size_t)y * img->stride,
               (size_t)cv.w * 3);

    if (r->task == YOLOCL_TASK_DEPTH && r->depth) {
        /* Inverse depth on the inferno map: near is bright. */
        const double lo = 1.0 / fmax(r->depth_max, 1e-6),
                     hi = 1.0 / fmax(r->depth_min, 1e-6);

        for (size_t i = 0; i < (size_t)cv.w * cv.h; i++)
            colormap((1.0 / fmax(r->depth[i], 1e-6) - lo) /
                         fmax(hi - lo, 1e-12),
                     cv.p + 3 * i);
    }
    else if (r->task == YOLOCL_TASK_SEMANTIC && r->class_map) {
        int ty = 4;

        for (size_t i = 0; i < (size_t)cv.w * cv.h; i++) {
            uint8_t col[3];

            class_color(r->class_map[i], col);
            for (int k = 0; k < 3; k++)
                cv.p[3 * i + k] =
                    (uint8_t)(cv.p[3 * i + k] * 0.5f + col[k] * 0.5f);
        }
        /* Legend of the classes present. */
        for (int i = 0; i < m->nc && i < 256; i++) {
            char s[96];
            uint8_t col[3];

            if (!r->class_pixels || !r->class_pixels[i])
                continue;
            class_color(i, col);
            snprintf(s, sizeof(s), "%s %.1f%%", m->names[i],
                     100.0 * r->class_pixels[i] / ((double)cv.w * cv.h));
            text(&cv, 4, ty, s, sc, col);
            ty += (FONT_H * sc + 4);
        }
    }
    else if (r->task == YOLOCL_TASK_CLASSIFY) {
        int ty = 4;

        for (int i = 0; i < r->ntop; i++) {
            char s[128];
            uint8_t col[3];

            class_color(r->top_cls[i], col);
            snprintf(s, sizeof(s), "%s %.2f", m->names[r->top_cls[i]],
                     r->top_prob[i]);
            text(&cv, 4, ty, s, sc, col);
            ty += FONT_H * sc + 4;
        }
    }
    else {
        for (int i = 0; i < r->n; i++) {
            const yolocl_object *o = &r->obj[i];
            uint8_t col[3];

            class_color(o->cls, col);
            if (o->poly)
                fill_polygon(&cv, o->poly, col, 0.4f);
        }
        for (int i = 0; i < r->n; i++) {
            const yolocl_object *o = &r->obj[i];
            uint8_t col[3];
            char s[128];
            float lx, ly;

            class_color(o->cls, col);
            if (r->task == YOLOCL_TASK_OBB) {
                const float ct = cosf(o->obb[4]), sn = sinf(o->obb[4]);
                float px[4], py[4];
                const float dx[4] = {-1, 1, 1, -1}, dy[4] = {-1, -1, 1, 1};

                for (int k = 0; k < 4; k++) {
                    const float ux = dx[k] * o->obb[2] / 2,
                                uy = dy[k] * o->obb[3] / 2;

                    px[k] = o->obb[0] + ux * ct - uy * sn;
                    py[k] = o->obb[1] + ux * sn + uy * ct;
                }
                for (int k = 0; k < 4; k++)
                    line(&cv, px[k], py[k], px[(k + 1) % 4], py[(k + 1) % 4],
                         lw, col);
                lx = px[0];
                ly = py[0];
            }
            else {
                line(&cv, o->box[0], o->box[1], o->box[2], o->box[1], lw, col);
                line(&cv, o->box[2], o->box[1], o->box[2], o->box[3], lw, col);
                line(&cv, o->box[2], o->box[3], o->box[0], o->box[3], lw, col);
                line(&cv, o->box[0], o->box[3], o->box[0], o->box[1], lw, col);
                lx = o->box[0];
                ly = o->box[1];
            }
            if (o->kpts) {
                const uint8_t limb[3] = {51, 153, 255},
                              joint[3] = {255, 128, 0};

                if (o->nkpt == 17)
                    for (int k = 0; k < 19; k++) {
                        const float *a = o->kpts + 3 * coco_skeleton[k][0];
                        const float *b = o->kpts + 3 * coco_skeleton[k][1];

                        if (a[2] >= 0.5f && b[2] >= 0.5f)
                            line(&cv, a[0], a[1], b[0], b[1], lw, limb);
                    }
                for (int k = 0; k < o->nkpt; k++)
                    if (o->kpts[3 * k + 2] >= 0.5f)
                        disc(&cv, o->kpts[3 * k], o->kpts[3 * k + 1], lw + 1,
                             joint);
            }
            snprintf(s, sizeof(s), "%s %.2f", m->names[o->cls], o->score);
            ly -= FONT_H * sc + 2;
            if (ly < 0)
                ly = o->box[1];
            text(&cv, (int)lx, (int)ly, s, sc, col);
        }
    }

    ds = mem_create(cv.w, cv.h, 3, GDT_Byte, geo);
    if (!ds) {
        free(cv.p);
        ctx_err(err, errlen, "GDAL MEM driver unavailable");
        return -1;
    }
    if (GDALDatasetRasterIO(ds, GF_Write, 0, 0, cv.w, cv.h, cv.p, cv.w, cv.h,
                            GDT_Byte, 3, NULL, 3, (GSpacing)cv.w * 3,
                            1) != CE_None) {
        ctx_err(err, errlen, "in-memory raster write failed: %s",
                CPLGetLastErrorMsg());
        GDALClose(ds);
        free(cv.p);
        return -1;
    }
    for (int i = 1; i <= 3; i++)
        GDALSetRasterColorInterpretation(
            GDALGetRasterBand(ds, i), (GDALColorInterp)(GCI_RedBand + i - 1));
    rc = save_mem(ds, path, err, errlen);
    GDALClose(ds);
    free(cv.p);
    return rc;
}
