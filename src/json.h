/*
 * MODULE:     libyolocl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Minimal JSON reader for the header of .yolocl model files.
 *
 * SPDX-License-Identifier: Unlicense
 */

#ifndef YOLOCL_JSON_H
#define YOLOCL_JSON_H

#include <stddef.h>

enum json_type {
    JSON_NULL,
    JSON_BOOL,
    JSON_NUMBER,
    JSON_STRING,
    JSON_ARRAY,
    JSON_OBJECT
};

typedef struct json json;

struct json {
    enum json_type type;
    double num;  /* JSON_NUMBER, JSON_BOOL (0 or 1) */
    char *str;   /* JSON_STRING; also the key of an object member */
    char *key;   /* Member name when the parent is an object. */
    json *child; /* First element or member. */
    json *next;  /* Next sibling. */
    int count;   /* Number of children. */
};

/* Parse a NUL-terminated document; NULL on error (message in err). */
json *json_parse(const char *text, char *err, size_t errlen);
void json_free(json *j);

/* Member of an object, or NULL. */
const json *json_get(const json *obj, const char *key);
/* Element i of an array, or NULL. */
const json *json_at(const json *arr, int i);

/* Typed accessors with a default for missing or mistyped values. */
double json_num(const json *obj, const char *key, double def);
int json_int(const json *obj, const char *key, int def);
const char *json_str(const json *obj, const char *key, const char *def);
/* Copy up to n integers of an array member into out; returns the count. */
int json_ints(const json *obj, const char *key, int *out, int n);

#endif
