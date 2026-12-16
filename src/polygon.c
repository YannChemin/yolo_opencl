/*
 * MODULE:     libyolocl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Vectorisation of instance masks and semantic class maps with
 *             GDALPolygonize: polygons with holes, along pixel edges, then
 *             simplified (Douglas-Peucker preserving topology).
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <stdlib.h>
#include <string.h>

#include <gdal.h>
#include <gdal_alg.h>
#include <ogr_api.h>

#include "internal.h"

void polygon_free(yolocl_polygon *p)
{
    if (!p)
        return;
    free(p->part_rings);
    free(p->ring_len);
    free(p->xy);
    free(p);
}

static int count_rings(OGRGeometryH g)
{
    const OGRwkbGeometryType t = wkbFlatten(OGR_G_GetGeometryType(g));
    int n = 0;

    if (t == wkbPolygon)
        return OGR_G_GetGeometryCount(g);
    if (t == wkbMultiPolygon || t == wkbGeometryCollection)
        for (int i = 0; i < OGR_G_GetGeometryCount(g); i++)
            n += count_rings(OGR_G_GetGeometryRef(g, i));
    return n;
}

static int count_points(OGRGeometryH g)
{
    const OGRwkbGeometryType t = wkbFlatten(OGR_G_GetGeometryType(g));
    int n = 0;

    if (t == wkbLineString || t == wkbLinearRing)
        return OGR_G_GetPointCount(g);
    for (int i = 0; i < OGR_G_GetGeometryCount(g); i++)
        n += count_points(OGR_G_GetGeometryRef(g, i));
    return n;
}

static void fill(OGRGeometryH g, yolocl_polygon *p, int *ring, int *pt)
{
    const OGRwkbGeometryType t = wkbFlatten(OGR_G_GetGeometryType(g));

    if (t == wkbPolygon) {
        const int nr = OGR_G_GetGeometryCount(g);

        p->part_rings[p->nparts++] = nr;
        for (int r = 0; r < nr; r++) {
            OGRGeometryH ring_g = OGR_G_GetGeometryRef(g, r);
            const int np = OGR_G_GetPointCount(ring_g);

            p->ring_len[(*ring)++] = np;
            for (int i = 0; i < np; i++) {
                p->xy[2 * *pt] = (float)OGR_G_GetX(ring_g, i);
                p->xy[2 * *pt + 1] = (float)OGR_G_GetY(ring_g, i);
                (*pt)++;
            }
        }
        return;
    }
    for (int i = 0; i < OGR_G_GetGeometryCount(g); i++)
        fill(OGR_G_GetGeometryRef(g, i), p, ring, pt);
}

static int count_polys(OGRGeometryH g)
{
    const OGRwkbGeometryType t = wkbFlatten(OGR_G_GetGeometryType(g));
    int n = 0;

    if (t == wkbPolygon)
        return 1;
    for (int i = 0; i < OGR_G_GetGeometryCount(g); i++)
        n += count_polys(OGR_G_GetGeometryRef(g, i));
    return n;
}

static yolocl_polygon *from_ogr(OGRGeometryH g)
{
    yolocl_polygon *p;
    int ring = 0, pt = 0;
    const int nparts = count_polys(g), nr = count_rings(g),
              npts = count_points(g);

    if (nparts == 0 || npts == 0)
        return NULL;
    p = calloc(1, sizeof(*p));
    if (!p)
        return NULL;
    p->part_rings = malloc(sizeof(int) * nparts);
    p->ring_len = malloc(sizeof(int) * nr);
    p->xy = malloc(sizeof(float) * 2 * npts);
    if (!p->part_rings || !p->ring_len || !p->xy) {
        polygon_free(p);
        return NULL;
    }
    p->nrings = nr;
    fill(g, p, &ring, &pt);
    return p;
}

static GDALDriverH mem_vector_driver(void)
{
    GDALDriverH d = GDALGetDriverByName("MEM");

    if (d && GDALGetMetadataItem(d, GDAL_DCAP_VECTOR, NULL))
        return d;
    return GDALGetDriverByName("Memory");
}

/* Polygonise band values of a byte raster; one multipolygon per value
 * listed (values[i]); geometries are returned in out[i] (NULL if empty). */
static int polygonize(const uint8_t *data, int w, int h, const double *gt,
                      int conn8, const int *values, int nval, OGRGeometryH *out)
{
    GDALDriverH md = GDALGetDriverByName("MEM"), vd = mem_vector_driver();
    GDALDatasetH ds, vds;
    GDALRasterBandH band;
    OGRLayerH layer;
    OGRFieldDefnH fd;
    OGRFeatureH f;
    char *opts[2] = {NULL, NULL};
    int rc = -1;

    for (int i = 0; i < nval; i++)
        out[i] = NULL;
    if (!md || !vd)
        return -1;
    ds = GDALCreate(md, "", w, h, 1, GDT_Byte, NULL);
    if (!ds)
        return -1;
    GDALSetGeoTransform(ds, (double *)gt);
    band = GDALGetRasterBand(ds, 1);
    if (GDALRasterIO(band, GF_Write, 0, 0, w, h, (void *)data, w, h, GDT_Byte,
                     0, 0) != CE_None) {
        GDALClose(ds);
        return -1;
    }
    vds = GDALCreate(vd, "", 0, 0, 0, GDT_Unknown, NULL);
    if (!vds) {
        GDALClose(ds);
        return -1;
    }
    layer = GDALDatasetCreateLayer(vds, "poly", NULL, wkbPolygon, NULL);
    fd = OGR_Fld_Create("v", OFTInteger);
    OGR_L_CreateField(layer, fd, TRUE);
    OGR_Fld_Destroy(fd);
    if (conn8)
        opts[0] = "8CONNECTED=8";
    if (GDALPolygonize(band, NULL, layer, 0, opts, NULL, NULL) != CE_None)
        goto done;
    OGR_L_ResetReading(layer);
    while ((f = OGR_L_GetNextFeature(layer)) != NULL) {
        const int v = OGR_F_GetFieldAsInteger(f, 0);
        OGRGeometryH g = OGR_F_GetGeometryRef(f);

        for (int i = 0; g && i < nval; i++) {
            if (values[i] != v)
                continue;
            if (!out[i])
                out[i] = OGR_G_CreateGeometry(wkbMultiPolygon);
            OGR_G_AddGeometry(out[i], g);
        }
        OGR_F_Destroy(f);
    }
    rc = 0;
done:
    GDALClose(vds);
    GDALClose(ds);
    return rc;
}

static OGRGeometryH simplified(OGRGeometryH g, double tol)
{
    OGRGeometryH s;

    if (tol <= 0)
        return g;
    s = OGR_G_SimplifyPreserveTopology(g, tol);
    if (!s || OGR_G_IsEmpty(s)) {
        if (s)
            OGR_G_DestroyGeometry(s);
        return g;
    }
    OGR_G_DestroyGeometry(g);
    return s;
}

yolocl_polygon *mask_to_polygon(const uint8_t *mask, int w, int h, double x0,
                                double y0, double sx, double sy,
                                double simplify)
{
    const double gt[6] = {x0, sx, 0, y0, 0, sy};
    const int one = 1;
    OGRGeometryH g;
    yolocl_polygon *p;

    GDALAllRegister();
    if (polygonize(mask, w, h, gt, 1, &one, 1, &g) < 0 || !g)
        return NULL;
    g = simplified(g, simplify);
    p = from_ogr(g);
    OGR_G_DestroyGeometry(g);
    return p;
}

int semantic_polygons(yolocl_result *r, double simplify, char *err,
                      size_t errlen)
{
    const double gt[6] = {0, 1, 0, 0, 0, 1};
    int vals[256] = {0}, nval = 0;
    OGRGeometryH g[256];

    GDALAllRegister();
    for (int v = 0; v < 256; v++)
        if (r->class_pixels && r->class_pixels[v] > 0)
            vals[nval++] = v;
    if (polygonize(r->class_map, r->width, r->height, gt, 0, vals, nval, g) <
        0) {
        ctx_err(err, errlen, "vectorising the class map failed");
        return -1;
    }
    for (int i = 0; i < nval; i++) {
        yolocl_object o;

        if (!g[i])
            continue;
        g[i] = simplified(g[i], simplify);
        memset(&o, 0, sizeof(o));
        o.cls = vals[i];
        o.score = 1.0f;
        o.area_px = (float)r->class_pixels[vals[i]];
        {
            OGREnvelope e;

            OGR_G_GetEnvelope(g[i], &e);
            o.box[0] = (float)e.MinX;
            o.box[1] = (float)e.MinY;
            o.box[2] = (float)e.MaxX;
            o.box[3] = (float)e.MaxY;
        }
        o.poly = from_ogr(g[i]);
        OGR_G_DestroyGeometry(g[i]);
        if (o.poly && append_object(r, &o) < 0) {
            object_clear(&o);
            ctx_err(err, errlen, "out of memory");
            return -1;
        }
    }
    return 0;
}
