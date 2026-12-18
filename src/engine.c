/*
 * MODULE:     libyolocl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    OpenCL device context with device profiles, loading of
 *             .yolocl model files and execution of their operation list.
 *
 * SPDX-License-Identifier: Unlicense
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

#include "internal.h"

#include <CL/cl_ext.h>
#include "kernels_cl.h"

#ifndef CL_DEVICE_PCI_BUS_INFO_KHR
#define CL_DEVICE_PCI_BUS_INFO_KHR 0x410F
#endif
#ifndef CL_DEVICE_PCI_BUS_ID_NV
#define CL_DEVICE_PCI_BUS_ID_NV 0x4008
#define CL_DEVICE_PCI_SLOT_ID_NV 0x4009
#endif

static const char *kern_names[K_NKERN] = {"conv_t16x128",
                                          "conv_t32x128",
                                          "conv_t64x64",
                                          "conv_t64x128",
                                          "conv_gemm_big",
                                          "conv_cpu",
                                          "conv_dw",
                                          "convt",
                                          "copy4d",
                                          "unary",
                                          "binary4d",
                                          "softmax_rows",
                                          "softmax_rows_cpu",
                                          "maxpool",
                                          "upnear",
                                          "bilinear",
                                          "gap",
                                          "matmul",
                                          "matmul_cpu",
                                          "input_u8",
                                          "crop_resize",
                                          "crop_resize_argmax",
                                          "conv_host_blas"};

const char *yolocl_version(void)
{
    return YOLOCL_VERSION;
}

int yolocl_abi_version(void)
{
    return YOLOCL_ABI_VERSION;
}

void ctx_err(char *err, size_t errlen, const char *fmt, ...)
{
    va_list ap;

    if (!err || !errlen)
        return;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

double now_ms(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

const char *cl_errstr(cl_int e)
{
    switch (e) {
    case CL_DEVICE_NOT_FOUND:
        return "device not found";
    case CL_MEM_OBJECT_ALLOCATION_FAILURE:
        return "memory object allocation failure";
    case CL_OUT_OF_RESOURCES:
        return "out of resources";
    case CL_OUT_OF_HOST_MEMORY:
        return "out of host memory";
    case CL_BUILD_PROGRAM_FAILURE:
        return "build program failure";
    case CL_INVALID_VALUE:
        return "invalid value";
    case CL_INVALID_BUFFER_SIZE:
        return "invalid buffer size";
    case CL_INVALID_KERNEL_ARGS:
        return "invalid kernel args";
    case CL_INVALID_WORK_GROUP_SIZE:
        return "invalid work group size";
    case CL_INVALID_WORK_ITEM_SIZE:
        return "invalid work item size";
    case CL_INVALID_GLOBAL_WORK_SIZE:
        return "invalid global work size";
    case CL_INVALID_ARG_SIZE:
        return "invalid arg size";
    case CL_INVALID_ARG_VALUE:
        return "invalid arg value";
    case CL_INVALID_MEM_OBJECT:
        return "invalid mem object";
    default:
        return "OpenCL error";
    }
}

/* ------------------------------------------------------------------------
 * Device context. */

void yolocl_ctx_options_default(yolocl_ctx_options *o)
{
    memset(o, 0, sizeof(*o));
    o->profile = YOLOCL_PROFILE_AUTO;
}

const char *yolocl_profile_name(yolocl_profile p)
{
    static const char *n[] = {"auto", "cpu", "igpu", "dgpu", "egpu"};

    return (int)p >= 0 && (int)p < 5 ? n[p] : "?";
}

int yolocl_profile_parse(const char *s)
{
    static const char *n[] = {"auto", "cpu", "igpu", "dgpu", "egpu"};

    for (int i = 0; s && i < 5; i++)
        if (strcasecmp(s, n[i]) == 0)
            return i;
    return -1;
}

/* 1 if the GPU sits on a removable PCI link (Thunderbolt / USB4 eGPU). */
static int pci_removable(cl_device_id dev)
{
    struct {
        cl_uint domain, bus, device, function;
    } pci;
    char path[96], buf[32];
    cl_uint nv_bus, nv_slot;
    FILE *f;
    int r = 0;

    if (clGetDeviceInfo(dev, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(pci), &pci,
                        NULL) != CL_SUCCESS) {
        if (clGetDeviceInfo(dev, CL_DEVICE_PCI_BUS_ID_NV, sizeof(nv_bus),
                            &nv_bus, NULL) != CL_SUCCESS ||
            clGetDeviceInfo(dev, CL_DEVICE_PCI_SLOT_ID_NV, sizeof(nv_slot),
                            &nv_slot, NULL) != CL_SUCCESS)
            return 0;
        pci.domain = 0;
        pci.bus = nv_bus;
        pci.device = nv_slot >> 3;
        pci.function = nv_slot & 7;
    }
    snprintf(path, sizeof(path),
             "/sys/bus/pci/devices/%04x:%02x:%02x.%x/removable", pci.domain,
             pci.bus, pci.device, pci.function);
    f = fopen(path, "r");
    if (!f)
        return 0;
    if (fgets(buf, sizeof(buf), f))
        r = strncmp(buf, "removable", 9) == 0;
    fclose(f);
    return r;
}

static int contains_ci(const char *hay, const char *needle)
{
    return hay && needle && strcasestr(hay, needle) != NULL;
}

/* Profile detected from the device properties, with the reason. */
static yolocl_profile detect_profile(cl_platform_id plat, cl_device_id dev,
                                     char *why, size_t whylen)
{
    cl_device_type type = 0;
    cl_bool unified = CL_FALSE;
    char pname[256] = "", dname[256] = "", dver[256] = "";

    clGetPlatformInfo(plat, CL_PLATFORM_NAME, sizeof(pname), pname, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_VERSION, sizeof(dver), dver, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_TYPE, sizeof(type), &type, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified),
                    &unified, NULL);
    if (contains_ci(dname, "remote") || contains_ci(dver, "remote")) {
        snprintf(why, whylen, "PoCL-Remote device behind a network link");
        return YOLOCL_PROFILE_EGPU;
    }
    if (!(type & (CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_ACCELERATOR))) {
        snprintf(why, whylen, "CPU device");
        return YOLOCL_PROFILE_CPU;
    }
    if (unified) {
        snprintf(why, whylen, "GPU sharing host memory");
        return YOLOCL_PROFILE_IGPU;
    }
    if (pci_removable(dev)) {
        snprintf(why, whylen, "GPU on a removable PCI link (Thunderbolt/USB4)");
        return YOLOCL_PROFILE_EGPU;
    }
    snprintf(why, whylen, "GPU with its own memory");
    return YOLOCL_PROFILE_DGPU;
}

int yolocl_list_devices(FILE *out)
{
    cl_platform_id plats[16];
    cl_uint np = 0;

    if (clGetPlatformIDs(16, plats, &np) != CL_SUCCESS || np == 0) {
        fprintf(out, "No OpenCL platform found.\n");
        return -1;
    }
    for (cl_uint p = 0; p < np; p++) {
        cl_device_id devs[16];
        cl_uint nd = 0;
        char pname[256] = "";

        clGetPlatformInfo(plats[p], CL_PLATFORM_NAME, sizeof(pname), pname,
                          NULL);
        fprintf(out, "Platform %u: %s\n", p, pname);
        if (clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, 16, devs, &nd) !=
            CL_SUCCESS)
            continue;
        for (cl_uint d = 0; d < nd; d++) {
            char dname[256] = "", why[128];
            cl_ulong mem = 0, alloc = 0;
            cl_uint cu = 0;
            yolocl_profile pr =
                detect_profile(plats[p], devs[d], why, sizeof(why));

            clGetDeviceInfo(devs[d], CL_DEVICE_NAME, sizeof(dname), dname,
                            NULL);
            clGetDeviceInfo(devs[d], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem),
                            &mem, NULL);
            clGetDeviceInfo(devs[d], CL_DEVICE_MAX_MEM_ALLOC_SIZE,
                            sizeof(alloc), &alloc, NULL);
            clGetDeviceInfo(devs[d], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu),
                            &cu, NULL);
            fprintf(out,
                    "  %u:%u  %s  [%s: %s; %u compute units, %.1f GiB, max "
                    "buffer %.1f GiB]\n",
                    p, d, dname, yolocl_profile_name(pr), why, cu,
                    mem / 1073741824.0, alloc / 1073741824.0);
        }
    }
    return 0;
}

/* Pick the device: "P:D" indices, a name substring, or the first GPU. */
static int pick_device(const char *sel, cl_platform_id *plat, cl_device_id *dev,
                       char *err, size_t errlen)
{
    cl_platform_id plats[16];
    cl_uint np = 0;
    int pi = -1, di = -1, found = 0;

    if (clGetPlatformIDs(16, plats, &np) != CL_SUCCESS || np == 0) {
        ctx_err(err, errlen,
                "no OpenCL platform found (install an ICD such "
                "as pocl-opencl-icd or mesa-opencl-icd)");
        return -1;
    }
    if (sel && *sel && sscanf(sel, "%d:%d", &pi, &di) == 2) {
        cl_device_id devs[16];
        cl_uint nd = 0;

        if (pi < 0 || (cl_uint)pi >= np ||
            clGetDeviceIDs(plats[pi], CL_DEVICE_TYPE_ALL, 16, devs, &nd) !=
                CL_SUCCESS ||
            di < 0 || (cl_uint)di >= nd) {
            ctx_err(err, errlen, "no OpenCL device %s (see --list-devices)",
                    sel);
            return -1;
        }
        *plat = plats[pi];
        *dev = devs[di];
        return 0;
    }
    /* Two passes without a selector: GPUs first, then anything. */
    for (int pass = 0; pass < 2 && !found; pass++) {
        for (cl_uint p = 0; p < np && !found; p++) {
            cl_device_id devs[16];
            cl_uint nd = 0;
            char pname[256] = "";

            clGetPlatformInfo(plats[p], CL_PLATFORM_NAME, sizeof(pname), pname,
                              NULL);
            if (clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, 16, devs, &nd) !=
                CL_SUCCESS)
                continue;
            for (cl_uint d = 0; d < nd && !found; d++) {
                char dname[256] = "";
                cl_device_type type = 0;

                clGetDeviceInfo(devs[d], CL_DEVICE_NAME, sizeof(dname), dname,
                                NULL);
                clGetDeviceInfo(devs[d], CL_DEVICE_TYPE, sizeof(type), &type,
                                NULL);
                if (sel && *sel) {
                    if (!(contains_ci(pname, sel) || contains_ci(dname, sel) ||
                          (strcasecmp(sel, "pocl") == 0 &&
                           contains_ci(pname, "Portable Computing"))))
                        continue;
                }
                else if (pass == 0 && !(type & CL_DEVICE_TYPE_GPU))
                    continue;
                *plat = plats[p];
                *dev = devs[d];
                found = 1;
            }
        }
        if (sel && *sel)
            break;
    }
    if (!found) {
        ctx_err(err, errlen,
                "no OpenCL device matches '%s' (see "
                "--list-devices)",
                sel ? sel : "");
        return -1;
    }
    return 0;
}

yolocl_ctx *yolocl_ctx_create(const yolocl_ctx_options *o, char *err,
                              size_t errlen)
{
    yolocl_ctx_options def;
    yolocl_ctx *c;
    const char *sel, *src = kernels_cl;
    char version[64] = "", opts[256], why[128];
    cl_device_type type = 0;
    cl_bool unified = CL_FALSE;
    cl_int e;

    if (!o) {
        yolocl_ctx_options_default(&def);
        o = &def;
    }
    c = calloc(1, sizeof(*c));
    if (!c) {
        ctx_err(err, errlen, "out of memory");
        return NULL;
    }
    c->verbose = o->verbose;
    c->timing = o->verbose >= 2 || (getenv("YOLOCL_PROFILE") &&
                                    atoi(getenv("YOLOCL_PROFILE")) > 0);
    sel = o->device && *o->device ? o->device : getenv("YOLOCL_DEVICE");
    if (pick_device(sel, &c->platform, &c->device, err, errlen) < 0) {
        free(c);
        return NULL;
    }
    clGetPlatformInfo(c->platform, CL_PLATFORM_NAME, sizeof(c->platform_name),
                      c->platform_name, NULL);
    clGetDeviceInfo(c->device, CL_DEVICE_NAME, sizeof(c->device_name),
                    c->device_name, NULL);
    clGetDeviceInfo(c->device, CL_DEVICE_MAX_MEM_ALLOC_SIZE,
                    sizeof(c->max_alloc), &c->max_alloc, NULL);
    clGetDeviceInfo(c->device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(c->global_mem),
                    &c->global_mem, NULL);
    clGetDeviceInfo(c->device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(c->local_mem),
                    &c->local_mem, NULL);
    clGetDeviceInfo(c->device, CL_DEVICE_MAX_COMPUTE_UNITS,
                    sizeof(c->compute_units), &c->compute_units, NULL);
    clGetDeviceInfo(c->device, CL_DEVICE_TYPE, sizeof(type), &type, NULL);
    clGetDeviceInfo(c->device, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified),
                    &unified, NULL);
    c->is_gpu = (type & (CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_ACCELERATOR)) != 0;
    c->unified = unified == CL_TRUE;

    c->profile = detect_profile(c->platform, c->device, why, sizeof(why));
    if (o->profile != YOLOCL_PROFILE_AUTO) {
        /* A forced GPU profile needs work-groups of 256 items. */
        if (o->profile != YOLOCL_PROFILE_CPU) {
            size_t wg = 0;

            clGetDeviceInfo(c->device, CL_DEVICE_MAX_WORK_GROUP_SIZE,
                            sizeof(wg), &wg, NULL);
            if (wg < 256 || c->local_mem < 16384) {
                ctx_err(err, errlen,
                        "profile %s needs work-groups of 256 items and 16 KiB "
                        "of local memory; %s has %zu items and %lu bytes",
                        yolocl_profile_name(o->profile), c->device_name, wg,
                        (unsigned long)c->local_mem);
                free(c);
                return NULL;
            }
        }
        c->profile = o->profile;
        snprintf(c->profile_why, sizeof(c->profile_why), "forced");
    }
    else
        snprintf(c->profile_why, sizeof(c->profile_why), "%s", why);

    c->context = clCreateContext(NULL, 1, &c->device, NULL, NULL, &e);
    if (e != CL_SUCCESS) {
        ctx_err(err, errlen, "clCreateContext: %s (%d)", cl_errstr(e), e);
        free(c);
        return NULL;
    }
    c->queue = clCreateCommandQueue(c->context, c->device, 0, &e);
    if (e != CL_SUCCESS) {
        ctx_err(err, errlen, "clCreateCommandQueue: %s (%d)", cl_errstr(e), e);
        yolocl_ctx_destroy(c);
        return NULL;
    }
    clGetDeviceInfo(c->device, CL_DEVICE_OPENCL_C_VERSION, sizeof(version),
                    version, NULL);
    snprintf(opts, sizeof(opts), "%s -cl-mad-enable",
             strncmp(version, "OpenCL C 1.1", 12) == 0 ? "-cl-std=CL1.1"
                                                       : "-cl-std=CL1.2");
    c->program = clCreateProgramWithSource(c->context, 1, &src, NULL, &e);
    if (e == CL_SUCCESS)
        e = clBuildProgram(c->program, 1, &c->device, opts, NULL, NULL);
    if (e != CL_SUCCESS) {
        char log[4096] = "";

        if (c->program)
            clGetProgramBuildInfo(c->program, c->device, CL_PROGRAM_BUILD_LOG,
                                  sizeof(log) - 1, log, NULL);
        ctx_err(err, errlen, "building the OpenCL kernels for %s failed: %s",
                c->device_name, log[0] ? log : cl_errstr(e));
        yolocl_ctx_destroy(c);
        return NULL;
    }
    for (int i = 0; i < K_NKERN; i++) {
        if (i == K_CONV_HOST)
            continue; /* Runs on the host, not a kernel. */
        c->k[i] = clCreateKernel(c->program, kern_names[i], &e);
        if (e != CL_SUCCESS) {
            ctx_err(err, errlen, "kernel %s: %s", kern_names[i], cl_errstr(e));
            yolocl_ctx_destroy(c);
            return NULL;
        }
    }
    if (c->verbose)
        fprintf(stderr,
                "yolocl: device %s (%s), profile %s (%s), %u compute units, "
                "%.1f GiB\n",
                c->device_name, c->platform_name,
                yolocl_profile_name(c->profile), c->profile_why,
                c->compute_units, c->global_mem / 1073741824.0);
    return c;
}

void yolocl_ctx_destroy(yolocl_ctx *c)
{
    if (!c)
        return;
    for (int i = 0; i < K_NKERN; i++)
        if (c->k[i])
            clReleaseKernel(c->k[i]);
    if (c->program)
        clReleaseProgram(c->program);
    if (c->queue)
        clReleaseCommandQueue(c->queue);
    if (c->context)
        clReleaseContext(c->context);
    free(c);
}

const char *yolocl_ctx_device_name(const yolocl_ctx *c)
{
    return c->device_name;
}

const char *yolocl_ctx_platform_name(const yolocl_ctx *c)
{
    return c->platform_name;
}

yolocl_profile yolocl_ctx_profile(const yolocl_ctx *c)
{
    return c->profile;
}

int enqueue(yolocl_ctx *c, int kern, int dims, const size_t *gws,
            const size_t *lws, char *err, size_t errlen)
{
    cl_int e = clEnqueueNDRangeKernel(c->queue, c->k[kern], dims, NULL, gws,
                                      lws, 0, NULL, NULL);

    if (e != CL_SUCCESS) {
        ctx_err(err, errlen, "kernel %s (%zu x %zu x %zu): %s (%d)",
                kern_names[kern], gws[0], dims > 1 ? gws[1] : 1,
                dims > 2 ? gws[2] : 1, cl_errstr(e), e);
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------------
 * Model loading. */

yolocl_task task_parse(const char *s)
{
    static const char *n[] = {"detect",   "segment",  "pose", "obb",
                              "classify", "semantic", "depth"};

    for (int i = 0; i < 7; i++)
        if (strcmp(s, n[i]) == 0)
            return (yolocl_task)i;
    return (yolocl_task)-1;
}

const char *yolocl_task_name(yolocl_task t)
{
    static const char *n[] = {"detect",   "segment",  "pose", "obb",
                              "classify", "semantic", "depth"};

    return (int)t >= 0 && (int)t < 7 ? n[t] : "?";
}

static char **str_array(const json *a, int *n)
{
    char **v;
    int i = 0;

    *n = 0;
    if (!a || a->type != JSON_ARRAY)
        return NULL;
    v = calloc(a->count + 1, sizeof(char *));
    for (const json *c = a->child; c; c = c->next)
        v[i++] = strdup(c->type == JSON_STRING ? c->str : "?");
    *n = i;
    return v;
}

static void get4(const json *o, const char *k, int *v)
{
    v[0] = v[1] = v[2] = v[3] = 0;
    json_ints(o, k, v, 4);
}

/* Output tile (rows x columns) of each GPU convolution kernel. */
static const struct {
    int kern, tm, tn;
    const char *name;
} conv_tiles[] = {{K_CONV_BIG, 128, 128, "big"},
                  {K_CONV_T64X128, 64, 128, "t64x128"},
                  {K_CONV_T64, 64, 64, "t64"},
                  {K_CONV_T32, 32, 128, "t32"},
                  {K_CONV_T16, 16, 128, "t16"}};

/* Choose the convolution kernel of a layer. GPU profiles take the largest
 * tile that wastes at most a quarter of its rows on missing output channels
 * and still yields enough work-groups to fill the device; $YOLOCL_CONV
 * forces one (host, cpu, big, t64x128, t64, t32, t16) for comparisons. */
static int conv_kernel(const yolocl_ctx *c, const struct yop *op)
{
    const int cg = op->C / op->g, Kg = op->K / op->g, N = op->Ho * op->Wo;
    const char *force = getenv("YOLOCL_CONV");
    const char *tgt = getenv("YOLOCL_WG_TARGET");
    long target = tgt ? atol(tgt) : (long)c->compute_units;
    int ntile = (int)(sizeof(conv_tiles) / sizeof(conv_tiles[0]));

    if (cg == 1 && op->g == op->C)
        return K_CONV_DW;
    if (force && strcmp(force, "cpu") == 0)
        return K_CONV_CPU;
    if (force && strcmp(force, "host") == 0)
        return K_CONV_HOST;
    for (int i = 0; force && i < ntile; i++)
        if (strcmp(force, conv_tiles[i].name) == 0)
            return conv_tiles[i].kern;
    /* On a CPU device, host sgemm on the mapped buffers beats the OpenCL
     * kernel by far (PoCL reached about 30 GFLOP/s with conv_cpu on an
     * i7-1165G7). */
    if (c->profile == YOLOCL_PROFILE_CPU)
        return hostconv_available() ? K_CONV_HOST : K_CONV_CPU;
    /* Measured on Iris Xe (NEO): the register block per item matters more
     * than rows wasted on missing channels; t64 beat t16/t32 even on
     * 16-channel layers. The 128 x 128 tile wins from 128 channels when it
     * still fills the device. */
    if (Kg >= 128) {
        const long wgs = (long)((N + 127) / 128) * ((Kg + 127) / 128) * op->g;

        if (wgs * 4 >= target)
            return K_CONV_BIG;
    }
    (void)ntile;
    return K_CONV_T64;
}

static int parse_op(const yolocl_ctx *c, const json *j, struct yop *op,
                    char *err, size_t errlen)
{
    const char *t = json_str(j, "t", "");
    int v[4];

    memset(op, 0, sizeof(*op));
    op->mask = (unsigned)json_num(j, "m", 0xffffffffu);
    op->x = json_int(j, "x", -1);
    op->y = json_int(j, "y", -1);
    op->w = json_int(j, "w", -1);
    op->b = json_int(j, "b", -1);
    op->r = json_int(j, "r", -1);
    op->C = json_int(j, "C", 0);
    op->H = json_int(j, "H", 0);
    op->W = json_int(j, "W", 0);
    op->K = json_int(j, "K", 0);
    op->Ho = json_int(j, "Ho", 0);
    op->Wo = json_int(j, "Wo", 0);
    if (strcmp(t, "conv") == 0 || strcmp(t, "convt") == 0) {
        op->type = t[4] ? OP_CONVT : OP_CONV;
        json_ints(j, "k", v, 2);
        op->kh = v[0], op->kw = v[1];
        json_ints(j, "s", v, 2);
        op->sh = v[0], op->sw = v[1];
        json_ints(j, "p", v, 2);
        op->ph = v[0], op->pw = v[1];
        v[0] = v[1] = 1;
        json_ints(j, "d", v, 2);
        op->dh = v[0], op->dw = v[1];
        op->g = json_int(j, "g", 1);
        op->act = json_int(j, "act", 0);
        if (op->type == OP_CONV) {
            op->kern = conv_kernel(c, op);
            op->flops = 2.0 * op->K * op->Ho * op->Wo * (op->C / op->g) *
                        op->kh * op->kw;
            op->bytes =
                4.0 * ((double)op->C * op->H * op->W +
                       (double)op->K * (op->C / op->g) * op->kh * op->kw +
                       (double)op->K * op->Ho * op->Wo * (op->r >= 0 ? 2 : 1));
        }
        else {
            op->kern = K_CONVT;
            op->flops = 2.0 * op->K * op->H * op->W * op->C * op->kh * op->kw;
            op->bytes = 4.0 * ((double)op->C * op->H * op->W +
                               (double)op->K * op->Ho * op->Wo);
        }
    }
    else if (strcmp(t, "copy") == 0) {
        op->type = OP_COPY;
        op->kern = K_COPY;
        get4(j, "shape", op->shape);
        get4(j, "xs", op->xs);
        get4(j, "ys", op->ys);
        op->a = (float)json_num(j, "a", 1.0);
        op->n = op->shape[0] * op->shape[1] * op->shape[2] * op->shape[3];
        op->bytes = 8.0 * op->n;
    }
    else if (strcmp(t, "unary") == 0) {
        op->type = OP_UNARY;
        op->kern = K_UNARY;
        op->n = json_int(j, "n", 0);
        op->f = json_int(j, "f", 0);
        op->a = (float)json_num(j, "a", 1.0);
        op->bc = (float)json_num(j, "b", 0.0);
        op->lo = (float)json_num(j, "lo", -3e38);
        op->hi = (float)json_num(j, "hi", 3e38);
        op->bytes = 8.0 * op->n;
    }
    else if (strcmp(t, "binary") == 0) {
        op->type = OP_BINARY;
        op->kern = K_BINARY;
        op->f = json_int(j, "f", 0);
        get4(j, "shape", op->shape);
        op->x = json_int(j, "x1", -1);
        get4(j, "s1", op->xs);
        op->x2 = json_int(j, "x2", -1);
        get4(j, "s2", op->s2);
        op->n = op->shape[0] * op->shape[1] * op->shape[2] * op->shape[3];
        op->bytes = 12.0 * op->n;
    }
    else if (strcmp(t, "softmax") == 0) {
        op->type = OP_SOFTMAX;
        op->kern = c->profile == YOLOCL_PROFILE_CPU ? K_SOFTMAX_CPU : K_SOFTMAX;
        op->rows = json_int(j, "rows", 0);
        op->L = json_int(j, "L", 0);
        op->bytes = 8.0 * op->rows * op->L;
    }
    else if (strcmp(t, "maxpool") == 0) {
        op->type = OP_MAXPOOL;
        op->kern = K_MAXPOOL;
        json_ints(j, "k", v, 2);
        op->kh = v[0], op->kw = v[1];
        json_ints(j, "s", v, 2);
        op->sh = v[0], op->sw = v[1];
        json_ints(j, "p", v, 2);
        op->ph = v[0], op->pw = v[1];
        op->bytes = 4.0 * op->C * ((double)op->H * op->W + op->Ho * op->Wo);
    }
    else if (strcmp(t, "upnear") == 0 || strcmp(t, "bilinear") == 0) {
        op->type = t[0] == 'u' ? OP_UPNEAR : OP_BILINEAR;
        op->kern = t[0] == 'u' ? K_UPNEAR : K_BILINEAR;
        op->ac = json_int(j, "ac", 0);
        op->bytes = 4.0 * op->C * ((double)op->H * op->W + op->Ho * op->Wo);
    }
    else if (strcmp(t, "gap") == 0) {
        op->type = OP_GAP;
        op->kern = K_GAP;
        op->HW = json_int(j, "HW", 0);
        op->bytes = 4.0 * op->C * op->HW;
    }
    else if (strcmp(t, "matmul") == 0) {
        op->type = OP_MATMUL;
        op->kern = c->profile == YOLOCL_PROFILE_CPU ? K_MATMUL_CPU : K_MATMUL;
        json_ints(j, "B", v, 2);
        op->B0 = v[0], op->B1 = v[1];
        op->M = json_int(j, "M", 0);
        op->N = json_int(j, "N", 0);
        op->Kd = json_int(j, "K", 0);
        op->x = json_int(j, "a", -1);
        get4(j, "as", op->as);
        op->x2 = json_int(j, "bm", -1);
        get4(j, "bs", op->bs);
        op->alpha = (float)json_num(j, "alpha", 1.0);
        op->flops = 2.0 * op->B0 * op->B1 * op->M * op->N * op->Kd;
        op->bytes = 4.0 * op->B0 * op->B1 *
                    ((double)op->M * op->Kd + (double)op->Kd * op->N +
                     (double)op->M * op->N);
    }
    else {
        ctx_err(err, errlen,
                "unknown operation '%s' in the model (written "
                "by a newer yolocl-export?)",
                t);
        return -1;
    }
    return 0;
}

static int read_file(const char *path, char **data, size_t *size, char *err,
                     size_t errlen)
{
    FILE *f = fopen(path, "rb");
    long n;

    if (!f) {
        ctx_err(err, errlen, "cannot open %s", path);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    *data = malloc(n > 0 ? (size_t)n : 1);
    if (!*data || fread(*data, 1, (size_t)n, f) != (size_t)n) {
        ctx_err(err, errlen, "cannot read %s", path);
        free(*data);
        fclose(f);
        return -1;
    }
    fclose(f);
    *size = (size_t)n;
    return 0;
}

yolocl_model *yolocl_model_load(yolocl_ctx *c, const char *path, char *err,
                                size_t errlen)
{
    yolocl_model *m;
    char *data = NULL, *htxt;
    size_t size;
    uint64_t hlen;
    const json *meta, *ops, *outs, *a;
    cl_mem_flags fl;
    cl_int e;
    int n;

    if (read_file(path, &data, &size, err, errlen) < 0)
        return NULL;
    if (size < 16 || memcmp(data, "YOLOCL\0\1", 8) != 0) {
        ctx_err(err, errlen,
                "%s is not a yolocl model file (convert .pt checkpoints with "
                "yolocl-export)",
                path);
        free(data);
        return NULL;
    }
    memcpy(&hlen, data + 8, 8);
    if (16 + hlen > size) {
        ctx_err(err, errlen, "%s: truncated header", path);
        free(data);
        return NULL;
    }
    m = calloc(1, sizeof(*m));
    m->ctx = c;
    htxt = malloc(hlen + 1);
    memcpy(htxt, data + 16, hlen);
    htxt[hlen] = '\0';
    m->hdr = json_parse(htxt, err, errlen);
    free(htxt);
    if (!m->hdr)
        goto fail;
    if (json_int(m->hdr, "version", 0) != 2) {
        ctx_err(err, errlen, "%s: unsupported format version %d", path,
                json_int(m->hdr, "version", 0));
        goto fail;
    }
    meta = json_get(m->hdr, "model");
    snprintf(m->name, sizeof(m->name), "%s", json_str(meta, "name", "model"));
    m->task = task_parse(json_str(meta, "task", ""));
    if ((int)m->task < 0) {
        ctx_err(err, errlen, "%s: unknown task '%s'", path,
                json_str(meta, "task", ""));
        goto fail;
    }
    {
        int sz[2] = {0, 0};

        json_ints(meta, "imgsz", sz, 2);
        m->in_h = sz[0];
        m->in_w = sz[1];
    }
    m->names = str_array(json_get(meta, "names"), &m->nc);
    m->reg_max = json_int(meta, "reg_max", 1);
    a = json_get(meta, "levels");
    m->nlevels = 0;
    for (const json *l = a ? a->child : NULL;
         l && m->nlevels < YOLOCL_MAX_LEVELS; l = l->next) {
        for (int i = 0; i < 3; i++)
            m->levels[m->nlevels][i] = (int)json_at(l, i)->num;
        m->nlevels++;
    }
    a = json_get(meta, "branches");
    m->has_o2o = 0;
    for (const json *l = a ? a->child : NULL; l; l = l->next)
        if (l->str && strcmp(l->str, "o2o") == 0)
            m->has_o2o = 1;
    {
        int ks[2] = {0, 0};

        json_ints(meta, "kpt_shape", ks, 2);
        m->nkpt = ks[0];
        m->kdim = ks[1];
        m->kpt_names = str_array(json_get(meta, "kpt_names"), &n);
        if (n != m->nkpt && m->kpt_names) {
            for (int i = 0; i < n; i++)
                free(m->kpt_names[i]);
            free(m->kpt_names);
            m->kpt_names = NULL;
        }
    }
    m->nm = json_int(meta, "nm", 0);
    m->out_stride = json_int(meta, "out_stride", 8);
    m->angle_sigmoid = json_int(meta, "angle_sigmoid", 0);
    m->pose26 = strcmp(json_str(meta, "head", ""), "Pose26") == 0;
    {
        const char *pp = json_str(meta, "preprocess", "letterbox");

        m->preprocess = strcmp(pp, "stretch") == 0       ? 1
                        : strcmp(pp, "center_crop") == 0 ? 2
                                                         : 0;
    }
    m->flops = json_num(m->hdr, "flops", 0);
    m->arena_n = (long)json_num(m->hdr, "arena", 0);
    m->weights_n = (long)json_num(m->hdr, "weights", 0);
    m->in_off = json_int(json_get(m->hdr, "input"), "offset", 0);
    if (m->arena_n >= (1L << 31) || m->weights_n >= (1L << 31)) {
        ctx_err(err, errlen,
                "%s: buffers above 2^31 elements are not "
                "supported; export with a smaller --imgsz",
                path);
        goto fail;
    }
    if (16 + hlen + (size_t)m->weights_n * 4 > size) {
        ctx_err(err, errlen, "%s: truncated weights", path);
        goto fail;
    }

    outs = json_get(m->hdr, "outputs");
    for (const json *o = outs ? outs->child : NULL; o; o = o->next) {
        int i = m->nout;

        if (i >= YOLOCL_MAX_OUTPUTS)
            break;
        m->out_name[i] = strdup(o->key);
        m->out_off[i] = json_int(o, "offset", 0);
        m->out_rank[i] = json_ints(o, "shape", m->out_shape[i], 4);
        m->out_n[i] = 1;
        for (int k = 0; k < m->out_rank[i]; k++)
            m->out_n[i] *= m->out_shape[i][k];
        m->nout++;
    }

    ops = json_get(m->hdr, "ops");
    m->nops = ops ? ops->count : 0;
    m->ops = calloc(m->nops ? m->nops : 1, sizeof(struct yop));
    n = 0;
    for (const json *o = ops ? ops->child : NULL; o; o = o->next)
        if (parse_op(c, o, &m->ops[n++], err, errlen) < 0)
            goto fail;

    /* Device buffers: one arena, one weight buffer. */
    if ((cl_ulong)m->arena_n * 4 > c->max_alloc ||
        (cl_ulong)m->weights_n * 4 > c->max_alloc) {
        ctx_err(err, errlen,
                "%s needs a %.0f MiB activation buffer and %.0f MiB of "
                "weights, above the %.0f MiB maximum allocation of %s; "
                "export with a smaller --imgsz",
                path, m->arena_n * 4 / 1048576.0, m->weights_n * 4 / 1048576.0,
                c->max_alloc / 1048576.0, c->device_name);
        goto fail;
    }
    fl = CL_MEM_READ_WRITE;
    if (c->profile == YOLOCL_PROFILE_CPU)
        fl |= CL_MEM_ALLOC_HOST_PTR;
    m->arena = clCreateBuffer(c->context, fl, (size_t)m->arena_n * 4, NULL, &e);
    if (e != CL_SUCCESS) {
        ctx_err(err, errlen, "allocating %.0f MiB on %s: %s",
                m->arena_n * 4 / 1048576.0, c->device_name, cl_errstr(e));
        goto fail;
    }
    m->weights =
        clCreateBuffer(c->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                       (size_t)m->weights_n * 4, data + 16 + hlen, &e);
    if (e != CL_SUCCESS) {
        ctx_err(err, errlen, "uploading %.0f MiB of weights to %s: %s",
                m->weights_n * 4 / 1048576.0, c->device_name, cl_errstr(e));
        goto fail;
    }
    m->in_u8_size = (size_t)m->in_h * m->in_w * 3;
    m->in_u8 = clCreateBuffer(
        c->context,
        CL_MEM_READ_ONLY |
            (c->profile == YOLOCL_PROFILE_CPU ? CL_MEM_ALLOC_HOST_PTR : 0),
        m->in_u8_size, NULL, &e);
    if (e != CL_SUCCESS) {
        ctx_err(err, errlen, "allocating the input buffer: %s", cl_errstr(e));
        goto fail;
    }
    free(data);
    if (c->verbose)
        fprintf(stderr,
                "yolocl: model %s (%s, %d classes), input %dx%d, %d ops, "
                "%.1f GFLOP, arena %.0f MiB, weights %.0f MiB\n",
                m->name, yolocl_task_name(m->task), m->nc, m->in_w, m->in_h,
                m->nops, m->flops / 1e9, m->arena_n * 4 / 1048576.0,
                m->weights_n * 4 / 1048576.0);
    return m;

fail:
    free(data);
    yolocl_model_free(m);
    return NULL;
}

void yolocl_model_free(yolocl_model *m)
{
    if (!m)
        return;
    if (m->arena)
        clReleaseMemObject(m->arena);
    if (m->weights)
        clReleaseMemObject(m->weights);
    if (m->in_u8)
        clReleaseMemObject(m->in_u8);
    if (m->scratch)
        clReleaseMemObject(m->scratch);
    if (m->map_u8)
        clReleaseMemObject(m->map_u8);
    for (int i = 0; m->names && i < m->nc; i++)
        free(m->names[i]);
    free(m->names);
    for (int i = 0; m->kpt_names && i < m->nkpt; i++)
        free(m->kpt_names[i]);
    free(m->kpt_names);
    for (int i = 0; i < m->nout; i++)
        free(m->out_name[i]);
    free(m->ops);
    json_free(m->hdr);
    free(m);
}

yolocl_task yolocl_model_task(const yolocl_model *m)
{
    return m->task;
}

const char *yolocl_model_name(const yolocl_model *m)
{
    return m->name;
}

int yolocl_model_num_classes(const yolocl_model *m)
{
    return m->nc;
}

const char *yolocl_model_class_name(const yolocl_model *m, int cls)
{
    return cls >= 0 && cls < m->nc ? m->names[cls] : "?";
}

void yolocl_model_input_size(const yolocl_model *m, int *w, int *h)
{
    if (w)
        *w = m->in_w;
    if (h)
        *h = m->in_h;
}

void yolocl_model_kpt_shape(const yolocl_model *m, int *nkpt, int *ndim)
{
    if (nkpt)
        *nkpt = m->nkpt;
    if (ndim)
        *ndim = m->kdim;
}

const char *yolocl_model_kpt_name(const yolocl_model *m, int k)
{
    static const char *coco[17] = {
        "nose",        "left_eye",      "right_eye",      "left_ear",
        "right_ear",   "left_shoulder", "right_shoulder", "left_elbow",
        "right_elbow", "left_wrist",    "right_wrist",    "left_hip",
        "right_hip",   "left_knee",     "right_knee",     "left_ankle",
        "right_ankle"};
    static char buf[16];

    if (k < 0 || k >= m->nkpt)
        return "?";
    if (m->kpt_names)
        return m->kpt_names[k];
    if (m->nkpt == 17)
        return coco[k];
    snprintf(buf, sizeof(buf), "kpt%d", k);
    return buf;
}

int yolocl_model_has_end2end(const yolocl_model *m)
{
    return m->has_o2o;
}

double yolocl_model_flops(const yolocl_model *m)
{
    return m->flops;
}

int model_output_index(const yolocl_model *m, const char *name)
{
    for (int i = 0; i < m->nout; i++)
        if (strcmp(m->out_name[i], name) == 0)
            return i;
    return -1;
}

const char *yolocl_output_name(const yolocl_model *m, int i)
{
    return i >= 0 && i < m->nout ? m->out_name[i] : NULL;
}

/* ------------------------------------------------------------------------
 * Execution. */

#define SETARG(k, i, v)                                                        \
    do {                                                                       \
        cl_int e_ = clSetKernelArg(k, i, sizeof(v), &(v));                     \
        if (e_ != CL_SUCCESS) {                                                \
            ctx_err(err, errlen, "argument %d of kernel %d: %s", i, kern,      \
                    cl_errstr(e_));                                            \
            return -1;                                                         \
        }                                                                      \
    } while (0)

static size_t rup(size_t v, size_t m)
{
    return (v + m - 1) / m * m;
}

static cl_int4 i4(const int *v)
{
    cl_int4 r;

    r.s[0] = v[0], r.s[1] = v[1], r.s[2] = v[2], r.s[3] = v[3];
    return r;
}

static int run_op(yolocl_model *m, const struct yop *op, char *err,
                  size_t errlen)
{
    yolocl_ctx *c = m->ctx;
    const int kern = op->kern;
    cl_kernel k = c->k[kern];
    cl_mem A = m->arena, Wb = m->weights;
    size_t g[3], l[3];

    switch (op->type) {
    case OP_CONV: {
        const int Kg = op->K / op->g, N = op->Ho * op->Wo;

        if (kern == K_CONV_HOST)
            return hostconv_run(m, op, err, errlen);

        SETARG(k, 0, A);
        SETARG(k, 1, op->x);
        SETARG(k, 2, op->C);
        SETARG(k, 3, op->H);
        SETARG(k, 4, op->W);
        SETARG(k, 5, Wb);
        SETARG(k, 6, op->w);
        SETARG(k, 7, op->b);
        SETARG(k, 8, A);
        SETARG(k, 9, op->y);
        SETARG(k, 10, op->K);
        SETARG(k, 11, op->Ho);
        SETARG(k, 12, op->Wo);
        SETARG(k, 13, op->kh);
        SETARG(k, 14, op->kw);
        SETARG(k, 15, op->sh);
        SETARG(k, 16, op->sw);
        SETARG(k, 17, op->ph);
        SETARG(k, 18, op->pw);
        SETARG(k, 19, op->dh);
        SETARG(k, 20, op->dw);
        SETARG(k, 21, op->g);
        SETARG(k, 22, op->act);
        SETARG(k, 23, op->r);
        for (size_t t = 0; t < sizeof(conv_tiles) / sizeof(conv_tiles[0]);
             t++) {
            const size_t tm = (size_t)conv_tiles[t].tm,
                         tn = (size_t)conv_tiles[t].tn;

            if (conv_tiles[t].kern != kern)
                continue;
            g[0] = (N + tn - 1) / tn * 16;
            g[1] = (Kg + tm - 1) / tm * 16;
            g[2] = (size_t)op->g;
            l[0] = 16, l[1] = 16, l[2] = 1;
            return enqueue(c, kern, 3, g, l, err, errlen);
        }
        if (kern == K_CONV_CPU) {
            g[0] = (size_t)(op->Wo + 7) / 8;
            g[1] = (size_t)op->Ho;
            g[2] = (size_t)(Kg + 7) / 8 * op->g;
            return enqueue(c, kern, 3, g, NULL, err, errlen);
        }
        g[0] = (size_t)op->Wo, g[1] = (size_t)op->Ho, g[2] = (size_t)op->K;
        return enqueue(c, kern, 3, g, NULL, err, errlen);
    }
    case OP_CONVT:
        SETARG(k, 0, A);
        SETARG(k, 1, op->x);
        SETARG(k, 2, op->C);
        SETARG(k, 3, op->H);
        SETARG(k, 4, op->W);
        SETARG(k, 5, Wb);
        SETARG(k, 6, op->w);
        SETARG(k, 7, op->b);
        SETARG(k, 8, A);
        SETARG(k, 9, op->y);
        SETARG(k, 10, op->K);
        SETARG(k, 11, op->Ho);
        SETARG(k, 12, op->Wo);
        SETARG(k, 13, op->kh);
        SETARG(k, 14, op->kw);
        SETARG(k, 15, op->sh);
        SETARG(k, 16, op->sw);
        SETARG(k, 17, op->ph);
        SETARG(k, 18, op->pw);
        g[0] = (size_t)op->Wo, g[1] = (size_t)op->Ho, g[2] = (size_t)op->K;
        return enqueue(c, kern, 3, g, NULL, err, errlen);
    case OP_COPY: {
        cl_int4 shp = i4(op->shape), xs = i4(op->xs), ys = i4(op->ys);

        SETARG(k, 0, A);
        SETARG(k, 1, op->x);
        SETARG(k, 2, shp);
        SETARG(k, 3, xs);
        SETARG(k, 4, A);
        SETARG(k, 5, op->y);
        SETARG(k, 6, ys);
        SETARG(k, 7, op->a);
        g[0] = rup((size_t)op->n, 64);
        return enqueue(c, kern, 1, g, NULL, err, errlen);
    }
    case OP_UNARY:
        SETARG(k, 0, A);
        SETARG(k, 1, op->x);
        SETARG(k, 2, A);
        SETARG(k, 3, op->y);
        SETARG(k, 4, op->n);
        SETARG(k, 5, op->f);
        SETARG(k, 6, op->a);
        SETARG(k, 7, op->bc);
        SETARG(k, 8, op->lo);
        SETARG(k, 9, op->hi);
        g[0] = rup((size_t)op->n, 64);
        return enqueue(c, kern, 1, g, NULL, err, errlen);
    case OP_BINARY: {
        cl_int4 xs = i4(op->xs), s2 = i4(op->s2), shp = i4(op->shape);

        SETARG(k, 0, A);
        SETARG(k, 1, op->x);
        SETARG(k, 2, xs);
        SETARG(k, 3, A);
        SETARG(k, 4, op->x2);
        SETARG(k, 5, s2);
        SETARG(k, 6, A);
        SETARG(k, 7, op->y);
        SETARG(k, 8, shp);
        SETARG(k, 9, op->f);
        g[0] = rup((size_t)op->n, 64);
        return enqueue(c, kern, 1, g, NULL, err, errlen);
    }
    case OP_SOFTMAX:
        SETARG(k, 0, A);
        SETARG(k, 1, op->x);
        SETARG(k, 2, A);
        SETARG(k, 3, op->y);
        SETARG(k, 4, op->L);
        if (kern == K_SOFTMAX_CPU) {
            SETARG(k, 5, op->rows);
            g[0] = (size_t)op->rows;
            return enqueue(c, kern, 1, g, NULL, err, errlen);
        }
        g[0] = (size_t)op->rows * 64;
        l[0] = 64;
        return enqueue(c, kern, 1, g, l, err, errlen);
    case OP_MAXPOOL:
        SETARG(k, 0, A);
        SETARG(k, 1, op->x);
        SETARG(k, 2, op->H);
        SETARG(k, 3, op->W);
        SETARG(k, 4, A);
        SETARG(k, 5, op->y);
        SETARG(k, 6, op->Ho);
        SETARG(k, 7, op->Wo);
        SETARG(k, 8, op->kh);
        SETARG(k, 9, op->kw);
        SETARG(k, 10, op->sh);
        SETARG(k, 11, op->sw);
        SETARG(k, 12, op->ph);
        SETARG(k, 13, op->pw);
        g[0] = (size_t)op->Wo, g[1] = (size_t)op->Ho, g[2] = (size_t)op->C;
        return enqueue(c, kern, 3, g, NULL, err, errlen);
    case OP_UPNEAR:
    case OP_BILINEAR:
        SETARG(k, 0, A);
        SETARG(k, 1, op->x);
        SETARG(k, 2, op->H);
        SETARG(k, 3, op->W);
        SETARG(k, 4, A);
        SETARG(k, 5, op->y);
        SETARG(k, 6, op->Ho);
        SETARG(k, 7, op->Wo);
        if (op->type == OP_BILINEAR)
            SETARG(k, 8, op->ac);
        g[0] = (size_t)op->Wo, g[1] = (size_t)op->Ho, g[2] = (size_t)op->C;
        return enqueue(c, kern, 3, g, NULL, err, errlen);
    case OP_GAP:
        SETARG(k, 0, A);
        SETARG(k, 1, op->x);
        SETARG(k, 2, A);
        SETARG(k, 3, op->y);
        SETARG(k, 4, op->C);
        SETARG(k, 5, op->HW);
        g[0] = (size_t)op->C;
        return enqueue(c, kern, 1, g, NULL, err, errlen);
    case OP_MATMUL: {
        cl_int4 as = i4(op->as), bs = i4(op->bs);

        SETARG(k, 0, A);
        SETARG(k, 1, op->x);
        SETARG(k, 2, as);
        SETARG(k, 3, A);
        SETARG(k, 4, op->x2);
        SETARG(k, 5, bs);
        SETARG(k, 6, A);
        SETARG(k, 7, op->y);
        SETARG(k, 8, op->M);
        SETARG(k, 9, op->N);
        SETARG(k, 10, op->Kd);
        SETARG(k, 11, op->B1);
        SETARG(k, 12, op->alpha);
        if (kern == K_MATMUL) {
            g[0] = rup((size_t)op->N, 16);
            g[1] = rup((size_t)op->M, 16);
            g[2] = (size_t)op->B0 * op->B1;
            l[0] = 16, l[1] = 16, l[2] = 1;
            return enqueue(c, kern, 3, g, l, err, errlen);
        }
        g[0] = (size_t)op->N, g[1] = (size_t)op->M;
        g[2] = (size_t)op->B0 * op->B1;
        return enqueue(c, kern, 3, g, NULL, err, errlen);
    }
    default:
        ctx_err(err, errlen, "unhandled operation type %d", op->type);
        return -1;
    }
}

int model_run(yolocl_model *m, unsigned mask, char *err, size_t errlen)
{
    yolocl_ctx *c = m->ctx;

    for (int i = 0; i < m->nops; i++) {
        const struct yop *op = &m->ops[i];
        double t0 = 0;

        if (!(op->mask & mask))
            continue;
        if (c->timing) {
            clFinish(c->queue);
            t0 = now_ms();
        }
        if (run_op(m, op, err, errlen) < 0)
            return -1;
        if (c->timing) {
            clFinish(c->queue);
            c->t_kern[op->kern] += now_ms() - t0;
            c->flops_kern[op->kern] += op->flops;
            c->bytes_kern[op->kern] += op->bytes;
            c->calls_kern[op->kern]++;
        }
    }
    return 0;
}

/* Print the per-kernel timing table (YOLOCL_PROFILE=1 or verbose >= 2). */
void yolocl_print_profile(yolocl_ctx *c, FILE *f)
{
    double tot = 0;

    if (!c->timing)
        return;
    for (int i = 0; i < K_NKERN; i++)
        tot += c->t_kern[i];
    fprintf(f, "yolocl: kernel time on %s (profile %s):\n", c->device_name,
            yolocl_profile_name(c->profile));
    fprintf(f, "  %-20s %7s %10s %6s %10s %8s\n", "kernel", "calls", "ms", "%",
            "GFLOP/s", "GB/s");
    for (int i = 0; i < K_NKERN; i++) {
        double t = c->t_kern[i];

        if (!c->calls_kern[i])
            continue;
        fprintf(f, "  %-20s %7ld %10.2f %6.1f %10.1f %8.1f\n", kern_names[i],
                c->calls_kern[i], t, 100.0 * t / (tot > 0 ? tot : 1),
                t > 0 ? c->flops_kern[i] / t / 1e6 : 0,
                t > 0 ? c->bytes_kern[i] / t / 1e6 : 0);
    }
    fprintf(f, "  %-20s %7s %10.2f\n", "total", "", tot);
}

void yolocl_reset_profile(yolocl_ctx *c)
{
    memset(c->t_kern, 0, sizeof(c->t_kern));
    memset(c->flops_kern, 0, sizeof(c->flops_kern));
    memset(c->bytes_kern, 0, sizeof(c->bytes_kern));
    memset(c->calls_kern, 0, sizeof(c->calls_kern));
}

/* Host -> device: mapped on shared-memory devices, copied otherwise. */
static int write_buffer(yolocl_ctx *c, cl_mem buf, size_t off, size_t bytes,
                        const void *src, char *err, size_t errlen)
{
    cl_int e;

    if (c->profile == YOLOCL_PROFILE_CPU || c->profile == YOLOCL_PROFILE_IGPU) {
        void *p = clEnqueueMapBuffer(c->queue, buf, CL_TRUE,
                                     CL_MAP_WRITE_INVALIDATE_REGION, off, bytes,
                                     0, NULL, NULL, &e);

        if (e != CL_SUCCESS) {
            ctx_err(err, errlen, "mapping a buffer: %s", cl_errstr(e));
            return -1;
        }
        memcpy(p, src, bytes);
        e = clEnqueueUnmapMemObject(c->queue, buf, p, 0, NULL, NULL);
    }
    else
        e = clEnqueueWriteBuffer(c->queue, buf, CL_FALSE, off, bytes, src, 0,
                                 NULL, NULL);
    if (e != CL_SUCCESS) {
        ctx_err(err, errlen, "writing to the device: %s", cl_errstr(e));
        return -1;
    }
    return 0;
}

int model_read_buffer(yolocl_model *m, cl_mem buf, size_t off, size_t bytes,
                      void *out, char *err, size_t errlen)
{
    yolocl_ctx *c = m->ctx;
    cl_int e;

    if (c->profile == YOLOCL_PROFILE_CPU || c->profile == YOLOCL_PROFILE_IGPU) {
        void *p = clEnqueueMapBuffer(c->queue, buf, CL_TRUE, CL_MAP_READ, off,
                                     bytes, 0, NULL, NULL, &e);

        if (e != CL_SUCCESS) {
            ctx_err(err, errlen, "mapping a buffer: %s", cl_errstr(e));
            return -1;
        }
        memcpy(out, p, bytes);
        e = clEnqueueUnmapMemObject(c->queue, buf, p, 0, NULL, NULL);
        if (e == CL_SUCCESS)
            e = clFinish(c->queue);
    }
    else
        e = clEnqueueReadBuffer(c->queue, buf, CL_TRUE, off, bytes, out, 0,
                                NULL, NULL);
    if (e != CL_SUCCESS) {
        ctx_err(err, errlen, "reading from the device: %s (%d)", cl_errstr(e),
                e);
        return -1;
    }
    return 0;
}

int model_read_output(yolocl_model *m, int idx, float *out, char *err,
                      size_t errlen)
{
    return model_read_buffer(m, m->arena, (size_t)m->out_off[idx] * 4,
                             (size_t)m->out_n[idx] * 4, out, err, errlen);
}

int model_write_input_u8(yolocl_model *m, const uint8_t *rgb, char *err,
                         size_t errlen)
{
    yolocl_ctx *c = m->ctx;
    int kern = K_INPUT_U8;
    cl_kernel k = c->k[kern];
    size_t g[2];

    if (write_buffer(c, m->in_u8, 0, m->in_u8_size, rgb, err, errlen) < 0)
        return -1;
    SETARG(k, 0, m->in_u8);
    SETARG(k, 1, m->arena);
    SETARG(k, 2, m->in_off);
    SETARG(k, 3, m->in_h);
    SETARG(k, 4, m->in_w);
    g[0] = (size_t)m->in_w, g[1] = (size_t)m->in_h;
    return enqueue(c, kern, 2, g, NULL, err, errlen);
}

static cl_mem grow(yolocl_model *m, cl_mem *buf, size_t *have, size_t bytes,
                   char *err, size_t errlen)
{
    cl_int e;

    if (*buf && *have >= bytes)
        return *buf;
    if (*buf)
        clReleaseMemObject(*buf);
    *buf = NULL;
    *have = 0;
    if (bytes > m->ctx->max_alloc) {
        ctx_err(err, errlen,
                "a %.0f MiB buffer exceeds the maximum "
                "allocation of %s",
                bytes / 1048576.0, m->ctx->device_name);
        return NULL;
    }
    *buf = clCreateBuffer(m->ctx->context, CL_MEM_READ_WRITE, bytes, NULL, &e);
    if (e != CL_SUCCESS) {
        ctx_err(err, errlen, "allocating %.0f MiB: %s", bytes / 1048576.0,
                cl_errstr(e));
        *buf = NULL;
        return NULL;
    }
    *have = bytes;
    return *buf;
}

cl_mem model_scratch(yolocl_model *m, size_t bytes, char *err, size_t errlen)
{
    return grow(m, &m->scratch, &m->scratch_size, bytes, err, errlen);
}

cl_mem model_map_u8(yolocl_model *m, size_t bytes, char *err, size_t errlen)
{
    return grow(m, &m->map_u8, &m->map_u8_size, bytes, err, errlen);
}

int yolocl_forward(yolocl_model *m, const float *chw, char *err, size_t errlen)
{
    const size_t n = (size_t)3 * m->in_h * m->in_w;

    if (write_buffer(m->ctx, m->arena, (size_t)m->in_off * 4, n * 4, chw, err,
                     errlen) < 0)
        return -1;
    if (model_run(m, 0xffffffffu, err, errlen) < 0)
        return -1;
    return clFinish(m->ctx->queue) == CL_SUCCESS ? 0 : -1;
}

long yolocl_output(yolocl_model *m, const char *name, float *out, long n)
{
    char err[256];
    int i = model_output_index(m, name);

    if (i < 0)
        return -1;
    if (out && n >= m->out_n[i] &&
        model_read_output(m, i, out, err, sizeof(err)) < 0)
        return -1;
    return m->out_n[i];
}
