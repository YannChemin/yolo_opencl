/*
 * MODULE:     libyolocl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Minimal recursive-descent JSON reader (RFC 8259, UTF-8 kept
 *             as is, \u escapes of the BMP encoded to UTF-8).
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"

struct parser {
    const char *p;
    char *err;
    size_t errlen;
    int depth;
};

static void set_err(struct parser *ps, const char *msg)
{
    if (ps->err && !ps->err[0])
        snprintf(ps->err, ps->errlen, "JSON: %s near '%.20s'", msg, ps->p);
}

static void skip_ws(struct parser *ps)
{
    while (*ps->p == ' ' || *ps->p == '\t' || *ps->p == '\n' || *ps->p == '\r')
        ps->p++;
}

static json *new_node(enum json_type t)
{
    json *j = calloc(1, sizeof(*j));

    if (j)
        j->type = t;
    return j;
}

static void put_utf8(char **o, unsigned cp)
{
    if (cp < 0x80)
        *(*o)++ = (char)cp;
    else if (cp < 0x800) {
        *(*o)++ = (char)(0xC0 | (cp >> 6));
        *(*o)++ = (char)(0x80 | (cp & 0x3F));
    }
    else {
        *(*o)++ = (char)(0xE0 | (cp >> 12));
        *(*o)++ = (char)(0x80 | ((cp >> 6) & 0x3F));
        *(*o)++ = (char)(0x80 | (cp & 0x3F));
    }
}

static char *parse_string_raw(struct parser *ps)
{
    const char *s = ++ps->p; /* After the opening quote. */
    size_t n = 0;
    char *out, *o;

    while (s[n] && s[n] != '"') {
        if (s[n] == '\\' && s[n + 1])
            n++;
        n++;
    }
    if (s[n] != '"') {
        set_err(ps, "unterminated string");
        return NULL;
    }
    out = o = malloc(n + 1);
    if (!out)
        return NULL;
    while (*ps->p != '"') {
        char c = *ps->p++;

        if (c != '\\') {
            *o++ = c;
            continue;
        }
        c = *ps->p++;
        switch (c) {
        case 'n':
            *o++ = '\n';
            break;
        case 't':
            *o++ = '\t';
            break;
        case 'r':
            *o++ = '\r';
            break;
        case 'b':
            *o++ = '\b';
            break;
        case 'f':
            *o++ = '\f';
            break;
        case 'u': {
            unsigned cp = 0;

            for (int i = 0; i < 4; i++) {
                char h = *ps->p++;

                cp <<= 4;
                if (h >= '0' && h <= '9')
                    cp |= (unsigned)(h - '0');
                else if (h >= 'a' && h <= 'f')
                    cp |= (unsigned)(h - 'a' + 10);
                else if (h >= 'A' && h <= 'F')
                    cp |= (unsigned)(h - 'A' + 10);
                else {
                    set_err(ps, "bad \\u escape");
                    free(out);
                    return NULL;
                }
            }
            put_utf8(&o, cp);
            break;
        }
        default:
            *o++ = c;
        }
    }
    ps->p++;
    *o = '\0';
    return out;
}

static json *parse_value(struct parser *ps);

static json *parse_container(struct parser *ps, int obj)
{
    json *j = new_node(obj ? JSON_OBJECT : JSON_ARRAY), *last = NULL;

    if (!j)
        return NULL;
    if (++ps->depth > 64) {
        set_err(ps, "nesting too deep");
        json_free(j);
        return NULL;
    }
    ps->p++;
    skip_ws(ps);
    if (*ps->p == (obj ? '}' : ']')) {
        ps->p++;
        ps->depth--;
        return j;
    }
    for (;;) {
        char *key = NULL;
        json *v;

        skip_ws(ps);
        if (obj) {
            if (*ps->p != '"') {
                set_err(ps, "expected member name");
                json_free(j);
                return NULL;
            }
            key = parse_string_raw(ps);
            if (!key) {
                json_free(j);
                return NULL;
            }
            skip_ws(ps);
            if (*ps->p != ':') {
                set_err(ps, "expected ':'");
                free(key);
                json_free(j);
                return NULL;
            }
            ps->p++;
        }
        v = parse_value(ps);
        if (!v) {
            free(key);
            json_free(j);
            return NULL;
        }
        v->key = key;
        if (last)
            last->next = v;
        else
            j->child = v;
        last = v;
        j->count++;
        skip_ws(ps);
        if (*ps->p == ',') {
            ps->p++;
            continue;
        }
        if (*ps->p == (obj ? '}' : ']')) {
            ps->p++;
            break;
        }
        set_err(ps, obj ? "expected ',' or '}'" : "expected ',' or ']'");
        json_free(j);
        return NULL;
    }
    ps->depth--;
    return j;
}

static json *parse_value(struct parser *ps)
{
    json *j;

    skip_ws(ps);
    switch (*ps->p) {
    case '{':
        return parse_container(ps, 1);
    case '[':
        return parse_container(ps, 0);
    case '"':
        j = new_node(JSON_STRING);
        if (j && !(j->str = parse_string_raw(ps))) {
            free(j);
            return NULL;
        }
        return j;
    case 't':
    case 'f':
        if (strncmp(ps->p, "true", 4) == 0 || strncmp(ps->p, "false", 5) == 0) {
            j = new_node(JSON_BOOL);
            if (j)
                j->num = *ps->p == 't';
            ps->p += *ps->p == 't' ? 4 : 5;
            return j;
        }
        break;
    case 'n':
        if (strncmp(ps->p, "null", 4) == 0) {
            ps->p += 4;
            return new_node(JSON_NULL);
        }
        break;
    default: {
        char *end;
        double v = strtod(ps->p, &end);

        if (end != ps->p) {
            ps->p = end;
            j = new_node(JSON_NUMBER);
            if (j)
                j->num = v;
            return j;
        }
    }
    }
    set_err(ps, "unexpected character");
    return NULL;
}

json *json_parse(const char *text, char *err, size_t errlen)
{
    struct parser ps = {text, err, errlen, 0};
    json *j;

    if (err && errlen)
        err[0] = '\0';
    j = parse_value(&ps);
    if (j) {
        skip_ws(&ps);
        if (*ps.p) {
            set_err(&ps, "trailing data");
            json_free(j);
            return NULL;
        }
    }
    return j;
}

void json_free(json *j)
{
    while (j) {
        json *n = j->next;

        json_free(j->child);
        free(j->str);
        free(j->key);
        free(j);
        j = n;
    }
}

const json *json_get(const json *obj, const char *key)
{
    if (!obj || obj->type != JSON_OBJECT)
        return NULL;
    for (const json *c = obj->child; c; c = c->next)
        if (c->key && strcmp(c->key, key) == 0)
            return c;
    return NULL;
}

const json *json_at(const json *arr, int i)
{
    const json *c;

    if (!arr || (arr->type != JSON_ARRAY && arr->type != JSON_OBJECT))
        return NULL;
    for (c = arr->child; c && i > 0; c = c->next)
        i--;
    return c;
}

double json_num(const json *obj, const char *key, double def)
{
    const json *v = json_get(obj, key);

    return v && (v->type == JSON_NUMBER || v->type == JSON_BOOL) ? v->num : def;
}

int json_int(const json *obj, const char *key, int def)
{
    return (int)json_num(obj, key, def);
}

const char *json_str(const json *obj, const char *key, const char *def)
{
    const json *v = json_get(obj, key);

    return v && v->type == JSON_STRING ? v->str : def;
}

int json_ints(const json *obj, const char *key, int *out, int n)
{
    const json *a = json_get(obj, key);
    int i = 0;

    if (!a || a->type != JSON_ARRAY)
        return 0;
    for (const json *c = a->child; c && i < n; c = c->next)
        out[i++] = (int)c->num;
    return i;
}
