/*
 * MODULE:     model_classes
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Small libyolocl program: open an OpenCL context, load a
 *             .yolocl model and print its task, input size and class names.
 *             Checks that the headers, the pkg-config file and the shared
 *             library are installed.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <stdio.h>

#include <yolocl.h>

int main(int argc, char **argv)
{
    char err[512];
    yolocl_ctx_options co;
    yolocl_ctx *ctx;
    yolocl_model *m;
    int w, h;

    if (argc != 2) {
        fprintf(stderr, "Usage: %s MODEL.yolocl\n", argv[0]);
        return 2;
    }
    yolocl_ctx_options_default(&co); /* First GPU, profile auto. */
    ctx = yolocl_ctx_create(&co, err, sizeof err);
    if (!ctx) {
        fprintf(stderr, "yolocl: %s\n", err);
        return 1;
    }
    m = yolocl_model_load(ctx, argv[1], err, sizeof err);
    if (!m) {
        fprintf(stderr, "yolocl: %s\n", err);
        yolocl_ctx_destroy(ctx);
        return 1;
    }
    yolocl_model_input_size(m, &w, &h);
    printf("yolocl %s on %s, profile %s\n", yolocl_version(),
           yolocl_ctx_device_name(ctx),
           yolocl_profile_name(yolocl_ctx_profile(ctx)));
    printf("%s: %s model, input %dx%d, %d classes\n", yolocl_model_name(m),
           yolocl_task_name(yolocl_model_task(m)), w, h,
           yolocl_model_num_classes(m));
    for (int i = 0; i < yolocl_model_num_classes(m); i++)
        printf("%4d %s\n", i, yolocl_model_class_name(m, i));
    yolocl_model_free(m);
    yolocl_ctx_destroy(ctx);
    return 0;
}
