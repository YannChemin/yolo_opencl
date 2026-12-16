/*
 * MODULE:     yolocl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Command-line front end of libyolocl: run a YOLO model with
 *             OpenCL on images and print the result as text, JSON, GeoJSON,
 *             CSV or Ultralytics labels; write class maps, depth images and
 *             annotated images.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <errno.h>
#include <getopt.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "yolocl.h"

static const char *ext_of(yolocl_format f)
{
    static const char *e[] = {".txt", ".json", ".geojson", ".csv", ".txt"};

    return e[f];
}

static void usage(FILE *f)
{
    fprintf(
        f,
        "Usage: yolocl -m MODEL [options] IMAGE...\n"
        "Run a YOLO model (exported with yolocl-export) on images with "
        "OpenCL.\n"
        "IMAGE is any GDAL raster (JPEG, PNG, GeoTIFF, ...); '-' reads stdin.\n"
        "\n"
        "Model and device:\n"
        "  -m, --model FILE|NAME   model file (.yolocl); a bare name is looked "
        "up in\n"
        "                          $YOLOCL_MODEL_PATH, "
        "~/.local/share/yolocl/models,\n"
        "                          /usr/share/yolocl/models ($YOLOCL_MODEL is "
        "the default)\n"
        "  -d, --device SPEC       OpenCL device: 'P:D' indices or a name "
        "substring\n"
        "                          (e.g. 'Intel', 'pocl', 'gfx803'); default "
        "$YOLOCL_DEVICE or the\n"
        "                          first GPU\n"
        "  -p, --profile P         auto|cpu|igpu|dgpu|egpu (default auto)\n"
        "      --list-devices      list OpenCL devices and their detected "
        "profiles\n"
        "      --info              print the model description and exit\n"
        "\n"
        "Output:\n"
        "  -f, --format F          text|json|geojson|csv|yolo (default text)\n"
        "  -o, --output PATH       output file; a directory (or a path ending "
        "in '/')\n"
        "                          gets one file per image (default stdout)\n"
        "  -a, --annotate PATH     annotated image (boxes, masks, keypoints, "
        "class map\n"
        "                          or colourised depth); a directory for "
        "several images\n"
        "  -r, --raster PATH       class map (semantic) or depth (Float32 "
        "metres; 16-bit\n"
        "                          millimetres if .png) raster, georeferenced "
        "if the input is\n"
        "      --native-crs        GeoJSON/JSON in the raster CRS instead of "
        "WGS84\n"
        "      --pixel-coords      JSON: also polygons in pixel coordinates\n"
        "      --precision N       decimals of pixel coordinates (default 1)\n"
        "\n"
        "Prediction:\n"
        "  -c, --conf X            confidence threshold (default 0.25)\n"
        "      --iou X             NMS IoU threshold (default 0.5)\n"
        "      --max-det N         maximum detections (default 1000)\n"
        "      --classes LIST      keep these classes (ids or names, "
        "comma-separated)\n"
        "      --agnostic          class-agnostic NMS\n"
        "      --end2end           use the NMS-free one-to-one head (YOLO26)\n"
        "      --topk N            classification: classes reported (default "
        "5)\n"
        "      --no-masks          segmentation: boxes only\n"
        "      --retina-masks      segmentation: masks at source resolution\n"
        "      --simplify X        polygon simplification, pixels (default 1, "
        "0 = off)\n"
        "      --polygons          semantic: vectorise the class map (implied "
        "by geojson)\n"
        "      --tile N            run on N x N tiles of large images\n"
        "      --overlap X         tile overlap fraction (default 0.2)\n"
        "\n"
        "Input:\n"
        "      --bands R,G,B       bands to use (1-based), e.g. 4,3,2\n"
        "      --stretch LO,HI     percentile stretch of non-8-bit data "
        "(default 2,98)\n"
        "\n"
        "  -v, --verbose           more messages; twice: per-kernel timing\n"
        "  -q, --quiet             no messages\n"
        "  -V, --version           print the version\n"
        "  -h, --help              this help\n"
        "\n"
        "Depth models always produce an image: without -r and -a, yolocl "
        "writes\n"
        "<image>_depth.tif (metres) and <image>_depth.png (colourised) next to "
        "the\n"
        "output (in the output directory, or the current directory).\n");
}

/* ------------------------------------------------------------------------
 * Progress for batches, reported to MetaMonitor
 * (https://github.com/YannChemin/MetaMonitor): a JSON slot file replaced
 * atomically, at most once a second. Best effort; never fails the run. */

static char mm_dir[PATH_MAX];
static char mm_id[64];
static time_t mm_last;

static void mm_init(void)
{
    const char *d = getenv("METAMONITOR_SPOOL");
    char buf[PATH_MAX];

    if (!d) {
        const char *x = getenv("XDG_RUNTIME_DIR");

        if (x)
            snprintf(buf, sizeof(buf), "%s/metamonitor/slots", x);
        else
            snprintf(buf, sizeof(buf), "/run/user/%u/metamonitor/slots",
                     (unsigned)getuid());
        d = buf;
    }
    snprintf(mm_dir, sizeof(mm_dir), "%s", d);
    snprintf(mm_id, sizeof(mm_id), "yolocl-%ld", (long)getpid());
}

static void mm_write(int done, int total, const char *detail, const char *state,
                     int force)
{
    char tmp[PATH_MAX + 80], dst[PATH_MAX + 80];
    time_t now = time(NULL);
    FILE *f;

    if (!mm_dir[0] || (!force && now == mm_last))
        return;
    mm_last = now;
    snprintf(tmp, sizeof(tmp), "%s/.%s.tmp", mm_dir, mm_id);
    snprintf(dst, sizeof(dst), "%s/%s", mm_dir, mm_id);
    f = fopen(tmp, "w");
    if (!f)
        return;
    fprintf(f, "{\"name\":\"yolocl\",\"percent\":%.1f,\"detail\":\"",
            total ? 100.0 * done / total : 0.0);
    for (const char *s = detail; s && *s; s++)
        if (*s != '"' && *s != '\\' && (unsigned char)*s >= 0x20)
            fputc(*s, f);
    fprintf(f, "\",\"state\":\"%s\",\"pid\":%ld}\n", state, (long)getpid());
    if (fclose(f) == 0)
        (void)rename(tmp, dst);
    else
        (void)unlink(tmp);
}

/* ------------------------------------------------------------------------
 * Helpers. */

static int is_dir_path(const char *p)
{
    struct stat st;
    const size_t n = strlen(p);

    if (n && p[n - 1] == '/')
        return 1;
    return stat(p, &st) == 0 && S_ISDIR(st.st_mode);
}

/* File stem of an image path ("dir/a.b.jpg" -> "a.b"). */
static void stem(const char *path, char *out, size_t n)
{
    const char *b = strrchr(path, '/');
    const char *e;

    b = b ? b + 1 : path;
    if (!strcmp(path, "-"))
        b = "stdin";
    snprintf(out, n, "%s", b);
    e = strrchr(out, '.');
    if (e && e != out)
        out[e - out] = 0;
}

static void join(char *out, size_t n, const char *dir, const char *name,
                 const char *suffix)
{
    const size_t l = strlen(dir);

    snprintf(out, n, "%s%s%s%s", dir, l && dir[l - 1] != '/' ? "/" : "", name,
             suffix);
}

static char *find_model(const char *name)
{
    static char path[PATH_MAX];
    const char *dirs[4];
    char home[PATH_MAX];
    int nd = 0;

    if (strchr(name, '/') || access(name, R_OK) == 0)
        return (char *)name;
    if (getenv("YOLOCL_MODEL_PATH"))
        dirs[nd++] = getenv("YOLOCL_MODEL_PATH");
    if (getenv("HOME")) {
        snprintf(home, sizeof(home), "%s/.local/share/yolocl/models",
                 getenv("HOME"));
        dirs[nd++] = home;
    }
    dirs[nd++] = "/usr/share/yolocl/models";
    for (int i = 0; i < nd; i++) {
        /* $YOLOCL_MODEL_PATH may hold several directories. */
        char list[PATH_MAX], *save = NULL;

        snprintf(list, sizeof(list), "%s", dirs[i]);
        for (char *d = strtok_r(list, ":", &save); d;
             d = strtok_r(NULL, ":", &save)) {
            join(path, sizeof(path), d, name, "");
            if (access(path, R_OK) == 0)
                return path;
            join(path, sizeof(path), d, name, ".yolocl");
            if (access(path, R_OK) == 0)
                return path;
        }
    }
    return (char *)name;
}

static int parse_classes(const yolocl_model *m, const char *s, int **out)
{
    char *dup = strdup(s), *save = NULL;
    int n = 0, *v = malloc(sizeof(int) * (strlen(s) + 1));

    for (char *t = strtok_r(dup, ",", &save); t;
         t = strtok_r(NULL, ",", &save)) {
        char *end;
        long id;

        while (*t == ' ')
            t++;
        id = strtol(t, &end, 10);
        if (*t && !*end) {
            if (id < 0 || id >= yolocl_model_num_classes(m)) {
                fprintf(stderr, "yolocl: class id %ld out of range 0..%d\n", id,
                        yolocl_model_num_classes(m) - 1);
                n = -1;
                break;
            }
            v[n++] = (int)id;
            continue;
        }
        id = -1;
        for (int c = 0; c < yolocl_model_num_classes(m); c++)
            if (!strcasecmp(yolocl_model_class_name(m, c), t))
                id = c;
        if (id < 0) {
            fprintf(stderr, "yolocl: model %s has no class '%s'\n",
                    yolocl_model_name(m), t);
            n = -1;
            break;
        }
        v[n++] = (int)id;
    }
    free(dup);
    if (n <= 0) {
        free(v);
        *out = NULL;
        return n;
    }
    *out = v;
    return n;
}

static int parse_double(const char *s, double *v, const char *what)
{
    char *end;

    errno = 0;
    *v = strtod(s, &end);
    if (errno || end == s || *end) {
        fprintf(stderr, "yolocl: invalid %s '%s'\n", what, s);
        return -1;
    }
    return 0;
}

static int parse_int(const char *s, int *v, const char *what)
{
    double d;

    if (parse_double(s, &d, what) < 0 || d != (int)d) {
        if (d != (int)d)
            fprintf(stderr, "yolocl: %s must be an integer\n", what);
        return -1;
    }
    *v = (int)d;
    return 0;
}

static void print_info(const yolocl_model *m)
{
    int w, h, nk, kd;

    yolocl_model_input_size(m, &w, &h);
    printf(
        "model: %s\ntask: %s\ninput: %dx%d\nGFLOPs: %.1f\nend2end head: %s\n",
        yolocl_model_name(m), yolocl_task_name(yolocl_model_task(m)), w, h,
        yolocl_model_flops(m) / 1e9,
        yolocl_model_has_end2end(m) ? "yes" : "no");
    yolocl_model_kpt_shape(m, &nk, &kd);
    if (nk)
        printf("keypoints: %d x %d\n", nk, kd);
    printf("classes (%d):", yolocl_model_num_classes(m));
    for (int c = 0; c < yolocl_model_num_classes(m); c++)
        printf("%s %d:%s", c ? "," : "", c, yolocl_model_class_name(m, c));
    printf("\n");
}

enum {
    O_LIST = 256,
    O_INFO,
    O_NATIVE,
    O_PIXEL,
    O_PREC,
    O_IOU,
    O_MAXDET,
    O_CLASSES,
    O_AGNOSTIC,
    O_E2E,
    O_TOPK,
    O_NOMASKS,
    O_RETINA,
    O_SIMPLIFY,
    O_POLYGONS,
    O_TILE,
    O_OVERLAP,
    O_BANDS,
    O_STRETCH
};

int main(int argc, char **argv)
{
    static const struct option longopts[] = {{"model", 1, 0, 'm'},
                                             {"device", 1, 0, 'd'},
                                             {"profile", 1, 0, 'p'},
                                             {"list-devices", 0, 0, O_LIST},
                                             {"info", 0, 0, O_INFO},
                                             {"format", 1, 0, 'f'},
                                             {"output", 1, 0, 'o'},
                                             {"annotate", 1, 0, 'a'},
                                             {"raster", 1, 0, 'r'},
                                             {"native-crs", 0, 0, O_NATIVE},
                                             {"pixel-coords", 0, 0, O_PIXEL},
                                             {"precision", 1, 0, O_PREC},
                                             {"conf", 1, 0, 'c'},
                                             {"iou", 1, 0, O_IOU},
                                             {"max-det", 1, 0, O_MAXDET},
                                             {"classes", 1, 0, O_CLASSES},
                                             {"agnostic", 0, 0, O_AGNOSTIC},
                                             {"end2end", 0, 0, O_E2E},
                                             {"topk", 1, 0, O_TOPK},
                                             {"no-masks", 0, 0, O_NOMASKS},
                                             {"retina-masks", 0, 0, O_RETINA},
                                             {"simplify", 1, 0, O_SIMPLIFY},
                                             {"polygons", 0, 0, O_POLYGONS},
                                             {"tile", 1, 0, O_TILE},
                                             {"overlap", 1, 0, O_OVERLAP},
                                             {"bands", 1, 0, O_BANDS},
                                             {"stretch", 1, 0, O_STRETCH},
                                             {"verbose", 0, 0, 'v'},
                                             {"quiet", 0, 0, 'q'},
                                             {"version", 0, 0, 'V'},
                                             {"help", 0, 0, 'h'},
                                             {0, 0, 0, 0}};
    const char *model_arg = getenv("YOLOCL_MODEL"), *out = NULL,
               *annotate = NULL, *raster = NULL, *classes_arg = NULL;
    yolocl_ctx_options co;
    yolocl_params p;
    yolocl_read_options ro;
    yolocl_write_options wo;
    yolocl_format fmt = YOLOCL_FMT_TEXT;
    int list = 0, info = 0, verbose = 0, quiet = 0, opt, rc = 0, nimg;
    int out_dir = 0, ann_dir = 0, ras_dir = 0, polygons = 0;
    yolocl_ctx *ctx;
    yolocl_model *m;
    FILE *fo = stdout;
    char err[1024];
    double d;

    yolocl_ctx_options_default(&co);
    yolocl_params_default(&p);
    yolocl_read_options_default(&ro);
    yolocl_write_options_default(&wo);
    while ((opt = getopt_long(argc, argv, "m:d:p:f:o:a:r:c:vqVh", longopts,
                              NULL)) != -1) {
        switch (opt) {
        case 'm':
            model_arg = optarg;
            break;
        case 'd':
            co.device = optarg;
            break;
        case 'p':
            if ((int)(co.profile = yolocl_profile_parse(optarg)) < 0) {
                fprintf(stderr, "yolocl: unknown profile '%s'\n", optarg);
                return 2;
            }
            break;
        case O_LIST:
            list = 1;
            break;
        case O_INFO:
            info = 1;
            break;
        case 'f':
            if ((int)(fmt = yolocl_format_parse(optarg)) < 0) {
                fprintf(stderr, "yolocl: unknown format '%s'\n", optarg);
                return 2;
            }
            break;
        case 'o':
            out = optarg;
            break;
        case 'a':
            annotate = optarg;
            break;
        case 'r':
            raster = optarg;
            break;
        case O_NATIVE:
            wo.wgs84 = 0;
            break;
        case O_PIXEL:
            wo.pixel_coords = 1;
            break;
        case O_PREC:
            if (parse_int(optarg, &wo.precision, "precision") < 0)
                return 2;
            break;
        case 'c':
            if (parse_double(optarg, &d, "confidence") < 0)
                return 2;
            p.conf = (float)d;
            break;
        case O_IOU:
            if (parse_double(optarg, &d, "IoU") < 0)
                return 2;
            p.iou = (float)d;
            break;
        case O_MAXDET:
            if (parse_int(optarg, &p.max_det, "max-det") < 0)
                return 2;
            break;
        case O_CLASSES:
            classes_arg = optarg;
            break;
        case O_AGNOSTIC:
            p.agnostic = 1;
            break;
        case O_E2E:
            p.end2end = 1;
            break;
        case O_TOPK:
            if (parse_int(optarg, &p.topk, "topk") < 0)
                return 2;
            break;
        case O_NOMASKS:
            p.masks = 0;
            break;
        case O_RETINA:
            p.retina = 1;
            break;
        case O_SIMPLIFY:
            if (parse_double(optarg, &d, "simplify") < 0)
                return 2;
            p.simplify = (float)d;
            break;
        case O_POLYGONS:
            polygons = 1;
            break;
        case O_TILE:
            if (parse_int(optarg, &p.tile, "tile") < 0)
                return 2;
            break;
        case O_OVERLAP:
            if (parse_double(optarg, &d, "overlap") < 0)
                return 2;
            p.overlap = (float)d;
            break;
        case O_BANDS:
            if (sscanf(optarg, "%d,%d,%d", &ro.bands[0], &ro.bands[1],
                       &ro.bands[2]) != 3 &&
                sscanf(optarg, "%d", &ro.bands[0]) != 1) {
                fprintf(stderr, "yolocl: --bands takes R,G,B or one band\n");
                return 2;
            }
            break;
        case O_STRETCH:
            if (sscanf(optarg, "%lf,%lf", &ro.pct_low, &ro.pct_high) != 2) {
                fprintf(stderr, "yolocl: --stretch takes LO,HI percentiles\n");
                return 2;
            }
            ro.force_stretch = 1;
            break;
        case 'v':
            verbose++;
            break;
        case 'q':
            quiet = 1;
            break;
        case 'V':
            printf("yolocl %s\n", yolocl_version());
            return 0;
        case 'h':
            usage(stdout);
            return 0;
        default:
            usage(stderr);
            return 2;
        }
    }
    co.verbose = quiet ? 0 : verbose;
    if (list)
        return yolocl_list_devices(stdout) < 0;
    if (!model_arg) {
        fprintf(stderr, "yolocl: no model given (-m)\n\n");
        usage(stderr);
        return 2;
    }
    nimg = argc - optind;
    if (nimg < 1 && !info) {
        fprintf(stderr, "yolocl: no image given\n");
        return 2;
    }
    if (p.tile < 0 || (p.tile > 0 && p.tile < 32)) {
        fprintf(stderr, "yolocl: --tile must be at least 32 pixels\n");
        return 2;
    }

    ctx = yolocl_ctx_create(&co, err, sizeof(err));
    if (!ctx) {
        fprintf(stderr, "yolocl: %s\n", err);
        return 1;
    }
    m = yolocl_model_load(ctx, find_model(model_arg), err, sizeof(err));
    if (!m) {
        fprintf(stderr, "yolocl: %s\n", err);
        yolocl_ctx_destroy(ctx);
        return 1;
    }
    if (info) {
        print_info(m);
        goto end;
    }
    if (classes_arg &&
        (p.nclasses = parse_classes(m, classes_arg, (int **)&p.classes)) < 0) {
        rc = 2;
        goto end;
    }
    if (p.end2end == 1 && !yolocl_model_has_end2end(m)) {
        fprintf(stderr, "yolocl: model %s has no NMS-free head\n",
                yolocl_model_name(m));
        rc = 2;
        goto end;
    }
    p.semantic_polygons = polygons || fmt == YOLOCL_FMT_GEOJSON;
    if (fmt == YOLOCL_FMT_YOLO &&
        (yolocl_model_task(m) == YOLOCL_TASK_SEMANTIC ||
         yolocl_model_task(m) == YOLOCL_TASK_DEPTH)) {
        fprintf(stderr,
                "yolocl: the yolo label format has no %s results; "
                "use -r for a raster\n",
                yolocl_task_name(yolocl_model_task(m)));
        rc = 2;
        goto end;
    }
    if (raster && yolocl_model_task(m) != YOLOCL_TASK_SEMANTIC &&
        yolocl_model_task(m) != YOLOCL_TASK_DEPTH) {
        fprintf(stderr, "yolocl: -r is for semantic and depth models; use -a "
                        "for an annotated image\n");
        rc = 2;
        goto end;
    }
    out_dir = out && is_dir_path(out);
    ann_dir = annotate && (nimg > 1 || is_dir_path(annotate));
    ras_dir = raster && (nimg > 1 || is_dir_path(raster));
    if (out_dir)
        mkdir(out, 0777);
    if (ann_dir)
        mkdir(annotate, 0777);
    if (ras_dir)
        mkdir(raster, 0777);
    if (out && !out_dir) {
        if (nimg > 1 && fmt == YOLOCL_FMT_GEOJSON) {
            fprintf(stderr,
                    "yolocl: several images in one GeoJSON file are not "
                    "supported; give a directory to -o\n");
            rc = 2;
            goto end;
        }
        fo = fopen(out, "w");
        if (!fo) {
            fprintf(stderr, "yolocl: %s: %s\n", out, strerror(errno));
            rc = 1;
            goto end;
        }
    }
    else if (!out && nimg > 1 && fmt == YOLOCL_FMT_GEOJSON) {
        fprintf(stderr, "yolocl: several images in one GeoJSON stream are not "
                        "supported; give a directory to -o\n");
        rc = 2;
        goto end;
    }
    if (nimg > 1)
        mm_init();

    for (int i = optind; i < argc; i++) {
        const char *src = strcmp(argv[i], "-") ? argv[i] : "/vsistdin/";
        char st[256], path[PATH_MAX], rpath[PATH_MAX], apath[PATH_MAX];
        const char *ras = NULL, *ann = NULL;
        yolocl_image img;
        yolocl_geo geo;
        yolocl_result *r;
        FILE *f = fo;

        stem(argv[i], st, sizeof(st));
        mm_write(i - optind, nimg, argv[i], "running", 0);
        if (yolocl_image_read(src, &ro, &img, &geo, err, sizeof(err)) < 0) {
            fprintf(stderr, "yolocl: %s\n", err);
            rc = 1;
            continue;
        }
        r = yolocl_predict(m, &img, &p, err, sizeof(err));
        if (!r) {
            fprintf(stderr, "yolocl: %s: %s\n", argv[i], err);
            yolocl_image_free(&img);
            yolocl_geo_free(&geo);
            rc = 1;
            continue;
        }
        /* Rasters and images. */
        if (raster) {
            if (ras_dir)
                join(rpath, sizeof(rpath), raster, st,
                     r->task == YOLOCL_TASK_DEPTH ? "_depth.tif"
                                                  : "_classes.tif");
            else
                snprintf(rpath, sizeof(rpath), "%s", raster);
            ras = rpath;
        }
        if (annotate) {
            if (ann_dir)
                join(apath, sizeof(apath), annotate, st, ".jpg");
            else
                snprintf(apath, sizeof(apath), "%s", annotate);
            ann = apath;
        }
        if (r->task == YOLOCL_TASK_DEPTH && !raster && !annotate) {
            const char *dir = out_dir ? out : ".";

            join(rpath, sizeof(rpath), dir, st, "_depth.tif");
            join(apath, sizeof(apath), dir, st, "_depth.png");
            ras = rpath;
            ann = apath;
        }
        if (ras && yolocl_write_raster(ras, m, r, &geo, err, sizeof(err)) < 0) {
            fprintf(stderr, "yolocl: %s\n", err);
            rc = 1;
            ras = NULL;
        }
        if (ann && yolocl_write_annotated(ann, m, r, &img, &geo, err,
                                          sizeof(err)) < 0) {
            fprintf(stderr, "yolocl: %s\n", err);
            rc = 1;
            ann = NULL;
        }
        if (!quiet && verbose && ann)
            fprintf(stderr, "yolocl: wrote %s\n", ann);
        /* Structured result. */
        wo.source = argv[i];
        wo.raster_out = ras;
        if (out_dir) {
            join(path, sizeof(path), out, st, ext_of(fmt));
            f = fopen(path, "w");
            if (!f) {
                fprintf(stderr, "yolocl: %s: %s\n", path, strerror(errno));
                rc = 1;
            }
        }
        if (f) {
            if (yolocl_write(f, fmt, m, r, &geo, &wo) < 0) {
                fprintf(stderr, "yolocl: %s: writing the result failed\n",
                        argv[i]);
                rc = 1;
            }
            if (fmt == YOLOCL_FMT_TEXT && nimg > 1 && !out_dir)
                fputc('\n', f);
            if (f != fo)
                fclose(f);
            else
                fflush(f);
        }
        if (!quiet && r->task == YOLOCL_TASK_DEPTH && fmt != YOLOCL_FMT_TEXT &&
            (ras || ann))
            fprintf(stderr, "yolocl: depth image%s %s%s%s\n",
                    ras && ann ? "s" : "", ras ? ras : "",
                    ras && ann ? ", " : "", ann ? ann : "");
        else if (!quiet && r->task == YOLOCL_TASK_DEPTH && ann &&
                 fmt == YOLOCL_FMT_TEXT && f)
            fprintf(f, "Image written: %s\n", ann);
        yolocl_result_free(r);
        yolocl_image_free(&img);
        yolocl_geo_free(&geo);
    }
    mm_write(nimg, nimg, rc ? "finished with errors" : "finished",
             rc ? "failed" : "done", 1);
    if (verbose >= 2)
        yolocl_print_profile(ctx, stderr);
end:
    if (fo && fo != stdout)
        fclose(fo);
    free((void *)p.classes);
    yolocl_model_free(m);
    yolocl_ctx_destroy(ctx);
    return rc;
}
