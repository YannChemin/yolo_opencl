/*
 * MODULE:     libyolocl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Public C API of libyolocl: run Ultralytics YOLO models
 *             (detect, segment, pose, obb, classify, semantic, depth) on any
 *             OpenCL device, and write the results as text, JSON, GeoJSON,
 *             CSV, YOLO labels, rasters or annotated images.
 *
 * SPDX-License-Identifier: Unlicense
 *
 * Typical use:
 *
 *     yolocl_ctx *ctx = yolocl_ctx_create(NULL, err, sizeof(err));
 *     yolocl_model *m = yolocl_model_load(ctx, "yolo26n-seg.yolocl", err,
 * sizeof(err)); yolocl_image img; yolocl_geo geo;
 *     yolocl_image_read("scene.tif", NULL, &img, &geo, err, sizeof(err));
 *     yolocl_params p;
 *     yolocl_params_default(&p);
 *     yolocl_result *r = yolocl_predict(m, &img, &p, err, sizeof(err));
 *     yolocl_write(stdout, YOLOCL_FMT_GEOJSON, m, r, &geo, NULL);
 *     yolocl_result_free(r);
 *
 * Every function that can fail takes an error buffer and returns NULL or a
 * negative value on failure; nothing is printed to stderr unless verbose
 * output was requested.
 */

#ifndef YOLOCL_H
#define YOLOCL_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define YOLOCL_VERSION_MAJOR 0
#define YOLOCL_VERSION_MINOR 2
#define YOLOCL_VERSION_PATCH 0
#define YOLOCL_VERSION "0.2.0"
/* Binary interface version: equal to the library SOVERSION, bumped with it
 * on any incompatible change. Bindings (the Python module) compare it with
 * yolocl_abi_version() at load time. */
#define YOLOCL_ABI_VERSION 0

/* Only the functions declared here are exported from libyolocl (the library
 * is built with -fvisibility=hidden). */
#if defined(__GNUC__) && __GNUC__ >= 4
#pragma GCC visibility push(default)
#endif

const char *yolocl_version(void);
int yolocl_abi_version(void);

/* ------------------------------------------------------------------------
 * Device context. */

typedef enum {
    YOLOCL_PROFILE_AUTO = 0, /* From the device properties. */
    YOLOCL_PROFILE_CPU,      /* CPU device (pocl): no local-memory kernels. */
    YOLOCL_PROFILE_IGPU,     /* GPU sharing host memory: mapped transfers. */
    YOLOCL_PROFILE_DGPU,     /* GPU with its own memory on internal PCIe. */
    YOLOCL_PROFILE_EGPU      /* GPU behind a slow link (Thunderbolt,
                                PoCL-Remote): minimal transfers. */
} yolocl_profile;

typedef struct {
    /* Device selection: a case-insensitive substring of the platform or
     * device name ("pocl", "Iris", "rusticl", "Radeon"), or "P:D" platform
     * and device indices; NULL or "" picks the first GPU, else the first
     * device. Also read from $YOLOCL_DEVICE when NULL. */
    const char *device;
    yolocl_profile profile;
    int verbose; /* 0 silent, 1 messages on stderr, 2 per-kernel timing. */
} yolocl_ctx_options;

typedef struct yolocl_ctx yolocl_ctx;

void yolocl_ctx_options_default(yolocl_ctx_options *o);
yolocl_ctx *yolocl_ctx_create(const yolocl_ctx_options *o, char *err,
                              size_t errlen);
void yolocl_ctx_destroy(yolocl_ctx *ctx);
const char *yolocl_ctx_device_name(const yolocl_ctx *ctx);
const char *yolocl_ctx_platform_name(const yolocl_ctx *ctx);
yolocl_profile yolocl_ctx_profile(const yolocl_ctx *ctx);
const char *yolocl_profile_name(yolocl_profile p);
/* Parse "auto", "cpu", "igpu", "dgpu", "egpu"; -1 if unknown. */
int yolocl_profile_parse(const char *s);
/* Print the OpenCL platforms and devices, with their detected profile. */
int yolocl_list_devices(FILE *out);
/* Per-kernel timing (verbose >= 2 or $YOLOCL_PROFILE=1): calls, time,
 * achieved GFLOP/s and GB/s, accumulated since the last reset. */
void yolocl_print_profile(yolocl_ctx *ctx, FILE *out);
void yolocl_reset_profile(yolocl_ctx *ctx);

/* ------------------------------------------------------------------------
 * Models (.yolocl files written by yolocl-export). */

typedef enum {
    YOLOCL_TASK_DETECT = 0,
    YOLOCL_TASK_SEGMENT,
    YOLOCL_TASK_POSE,
    YOLOCL_TASK_OBB,
    YOLOCL_TASK_CLASSIFY,
    YOLOCL_TASK_SEMANTIC,
    YOLOCL_TASK_DEPTH
} yolocl_task;

typedef struct yolocl_model yolocl_model;

yolocl_model *yolocl_model_load(yolocl_ctx *ctx, const char *path, char *err,
                                size_t errlen);
void yolocl_model_free(yolocl_model *m);
yolocl_task yolocl_model_task(const yolocl_model *m);
const char *yolocl_task_name(yolocl_task t);
const char *yolocl_model_name(const yolocl_model *m);
int yolocl_model_num_classes(const yolocl_model *m);
const char *yolocl_model_class_name(const yolocl_model *m, int cls);
void yolocl_model_input_size(const yolocl_model *m, int *width, int *height);
/* Number of keypoints and values per keypoint (2 or 3) of pose models. */
void yolocl_model_kpt_shape(const yolocl_model *m, int *nkpt, int *ndim);
const char *yolocl_model_kpt_name(const yolocl_model *m, int k);
/* 1 if the model has the one-to-one (NMS-free) head of YOLO26. */
int yolocl_model_has_end2end(const yolocl_model *m);
/* Floating-point operations of one forward pass. */
double yolocl_model_flops(const yolocl_model *m);

/* ------------------------------------------------------------------------
 * Images. */

typedef struct {
    int width, height;
    int stride;    /* Bytes between rows (>= 3 * width). */
    uint8_t *data; /* Interleaved 8-bit RGB. */
    int owned;     /* 1 if yolocl_image_free() releases data. */
} yolocl_image;

/* Georeferencing of the source image: pixel (col, row) maps to
 * X = gt[0] + col * gt[1] + row * gt[2], Y = gt[3] + col * gt[4] + row * gt[5]
 * (GDAL convention; continuous pixel coordinates, (0, 0) is the corner of the
 * first pixel). has_gt is 0 for plain photographs. */
typedef struct {
    int has_gt;
    double gt[6];
    char *srs_wkt; /* Spatial reference, or NULL. */
    int epsg;      /* EPSG code when known, else 0. */
} yolocl_geo;

typedef struct {
    /* Bands to use as R, G, B (1-based); {0, 0, 0} = automatic: the RGB
     * colour interpretation if present, else bands 1, 2, 3, or band 1
     * repeated for single-band rasters. */
    int bands[3];
    /* Contrast stretch to 8 bits for non-Byte rasters: low and high
     * percentiles (default 2 and 98); a negative value means min/max. Byte
     * rasters are used as they are unless force_stretch is set. */
    double pct_low, pct_high;
    int force_stretch;
} yolocl_read_options;

void yolocl_read_options_default(yolocl_read_options *o);
/* Read any GDAL-readable raster (JPEG, PNG, GeoTIFF, JP2, WebP, VRT, ...). */
int yolocl_image_read(const char *path, const yolocl_read_options *o,
                      yolocl_image *img, yolocl_geo *geo, char *err,
                      size_t errlen);
/* Wrap or copy caller memory (RGB, BGR, RGBA, BGRA or gray). */
typedef enum {
    YOLOCL_PIX_RGB,
    YOLOCL_PIX_BGR,
    YOLOCL_PIX_RGBA,
    YOLOCL_PIX_BGRA,
    YOLOCL_PIX_GRAY
} yolocl_pixfmt;
int yolocl_image_from_pixels(yolocl_image *img, const uint8_t *data, int width,
                             int height, int stride, yolocl_pixfmt fmt);
void yolocl_image_free(yolocl_image *img);
void yolocl_geo_free(yolocl_geo *geo);

/* ------------------------------------------------------------------------
 * Prediction. */

typedef struct {
    float conf;         /* Confidence threshold (default 0.25). */
    float iou;          /* NMS IoU threshold (default 0.5, as Ultralytics). */
    int max_det;        /* Maximum detections (default 1000, as Ultralytics). */
    int end2end;        /* -1 model default (NMS), 0 NMS, 1 NMS-free head. */
    int agnostic;       /* Class-agnostic NMS. */
    const int *classes; /* Keep only these classes (NULL: all). */
    int nclasses;
    int topk;              /* Classification: classes reported (default 5). */
    int masks;             /* Segmentation: compute instance polygons (1). */
    int retina;            /* Segmentation: masks at source resolution (0 = at
                              model input resolution, as Ultralytics). */
    float simplify;        /* Polygon simplification tolerance, source pixels
                              (default 1.0; 0 keeps every pixel edge). */
    int tile;              /* Tile size in source pixels (0 = whole image). */
    float overlap;         /* Tile overlap fraction (default 0.2). */
    int semantic_polygons; /* Semantic: vectorise the class map. */
} yolocl_params;

void yolocl_params_default(yolocl_params *p);

/* A polygon or multipolygon in source pixel coordinates. */
typedef struct {
    int nparts;      /* Polygons. */
    int *part_rings; /* Rings per polygon (first ring is the outer one). */
    int nrings;
    int *ring_len; /* Points per ring (closed: last point == first). */
    float *xy;     /* All points, x y interleaved. */
} yolocl_polygon;

typedef struct {
    int cls;
    float score;
    float box[4]; /* x1 y1 x2 y2, source pixels (axis-aligned hull for
                     oriented boxes). */
    float obb[5]; /* Oriented boxes: cx cy w h angle (radians). */
    float *kpts;  /* Pose: nkpt * 3 values x y visibility. */
    int nkpt;
    yolocl_polygon *poly; /* Segment: instance outline, or NULL. */
    float area_px;        /* Segment: mask area in source pixels. */
} yolocl_object;

typedef struct {
    yolocl_task task;
    int width, height; /* Source image size. */
    int n;
    yolocl_object *obj;
    /* Classification. */
    int ntop;
    int *top_cls;
    float *top_prob;
    /* Semantic segmentation: class index per source pixel; per-class pixel
     * counts; optional polygons per class region (class in obj[i].cls). */
    uint8_t *class_map;
    int64_t *class_pixels;
    /* Depth: metres per source pixel (relative scale for uncalibrated
     * models). */
    float *depth;
    float depth_min, depth_max, depth_mean, depth_median;
    /* Timing in milliseconds. */
    double t_pre, t_infer, t_post;
    int tiles;
    int end2end; /* 1 if the NMS-free head was used. */
} yolocl_result;

yolocl_result *yolocl_predict(yolocl_model *m, const yolocl_image *img,
                              const yolocl_params *p, char *err, size_t errlen);
void yolocl_result_free(yolocl_result *r);

/* Raw network outputs of the last prediction (for testing and custom
 * decoding): copies output `name` ("o2m.boxes", "proto", "logits", ...)
 * into out (up to n floats); returns its element count or -1. Run on a
 * prepared input tensor (planar float RGB in [0, 1], model input size) with
 * yolocl_forward(). */
int yolocl_forward(yolocl_model *m, const float *chw, char *err, size_t errlen);
long yolocl_output(yolocl_model *m, const char *name, float *out, long n);
/* Names of the network outputs, NULL past the end. */
const char *yolocl_output_name(const yolocl_model *m, int i);

/* ------------------------------------------------------------------------
 * Output. */

typedef enum {
    YOLOCL_FMT_TEXT = 0, /* Human summary. */
    YOLOCL_FMT_JSON,     /* Structured, for programs and LLMs. */
    YOLOCL_FMT_GEOJSON,  /* FeatureCollection, for GIS. */
    YOLOCL_FMT_CSV,      /* One row per object. */
    YOLOCL_FMT_YOLO      /* Ultralytics label .txt (normalised). */
} yolocl_format;

/* Parse "text", "json", "geojson", "csv", "yolo"; -1 if unknown. */
int yolocl_format_parse(const char *s);

typedef struct {
    const char *source;     /* Image path, recorded in the output. */
    int wgs84;              /* GeoJSON in EPSG:4326 lon/lat (RFC 7946); 0
                               keeps the raster CRS. Default 1. */
    int pixel_coords;       /* Also write pixel coordinates (JSON). */
    const char *raster_out; /* Path of a written raster (class map, depth),
                               recorded in the output. */
    int precision;          /* Decimals of pixel coordinates (default 1). */
} yolocl_write_options;

void yolocl_write_options_default(yolocl_write_options *o);
int yolocl_write(FILE *f, yolocl_format fmt, const yolocl_model *m,
                 const yolocl_result *r, const yolocl_geo *geo,
                 const yolocl_write_options *o);

/* Rasters: semantic class map (Byte, with the class names as category
 * names and a colour table) or depth (Float32); georeferenced when geo has
 * a transform. The driver follows the extension (.tif, .png, .jpg, ...). */
int yolocl_write_raster(const char *path, const yolocl_model *m,
                        const yolocl_result *r, const yolocl_geo *geo,
                        char *err, size_t errlen);
/* An image for people: the source with boxes, masks, keypoints and labels
 * drawn on it; the colour-mapped class map blended with the source; or the
 * colour-mapped depth (inferno, near = bright). */
int yolocl_write_annotated(const char *path, const yolocl_model *m,
                           const yolocl_result *r, const yolocl_image *img,
                           const yolocl_geo *geo, char *err, size_t errlen);

#if defined(__GNUC__) && __GNUC__ >= 4
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif
