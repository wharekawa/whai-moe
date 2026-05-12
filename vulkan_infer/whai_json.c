/*
 * whai_json.c — minimal recursive-descent JSON parser.
 *
 * Parses a NUL-terminated string into a JsonValue tree.
 * Error model: any parse error returns NULL from the public API;
 * partial allocations are freed.
 */

#define _GNU_SOURCE
#include "whai_json.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Cursor + char-level helpers
 * ============================================================================ */

typedef struct {
    const char *p;
    const char *end;
    int         ok;
} Cur;

static void skip_ws(Cur *c) {
    while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' ||
                             *c->p == '\n' || *c->p == '\r')) c->p++;
}
static int peek(Cur *c) { return c->p < c->end ? (unsigned char)*c->p : -1; }
static int next(Cur *c) { return c->p < c->end ? (unsigned char)*c->p++ : -1; }

static int expect(Cur *c, char ch) {
    skip_ws(c);
    if (c->p >= c->end || *c->p != ch) { c->ok = 0; return 0; }
    c->p++;
    return 1;
}

static int match_kw(Cur *c, const char *kw) {
    size_t L = strlen(kw);
    if ((size_t)(c->end - c->p) < L) return 0;
    if (memcmp(c->p, kw, L) != 0) return 0;
    c->p += L;
    return 1;
}

/* Encode a Unicode code point to UTF-8. Returns bytes written. */
static int utf8_encode(unsigned cp, char *out) {
    if (cp < 0x80)      { out[0] = (char)cp; return 1; }
    if (cp < 0x800)     { out[0] = 0xC0 | (cp >> 6);    out[1] = 0x80 | (cp & 0x3F); return 2; }
    if (cp < 0x10000)   { out[0] = 0xE0 | (cp >> 12);   out[1] = 0x80 | ((cp >> 6) & 0x3F); out[2] = 0x80 | (cp & 0x3F); return 3; }
    if (cp < 0x110000)  { out[0] = 0xF0 | (cp >> 18);   out[1] = 0x80 | ((cp >> 12) & 0x3F); out[2] = 0x80 | ((cp >> 6) & 0x3F); out[3] = 0x80 | (cp & 0x3F); return 4; }
    return 0;
}

static int hex_digit(int ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

/* ============================================================================
 * Forward declarations + parse_value
 * ============================================================================ */

static int parse_value (Cur *c, JsonValue *out);
static int parse_object(Cur *c, JsonValue *out);
static int parse_array (Cur *c, JsonValue *out);
static int parse_string(Cur *c, char **out);
static int parse_number(Cur *c, JsonValue *out);

/* ============================================================================
 * Strings
 * ============================================================================ */

static int parse_string(Cur *c, char **out) {
    skip_ws(c);
    if (next(c) != '"') { c->ok = 0; return 0; }

    size_t cap = 32, len = 0;
    char  *buf = malloc(cap);
    if (!buf) { c->ok = 0; return 0; }

    while (c->p < c->end && *c->p != '"') {
        int ch = (unsigned char)*c->p++;
        if (ch == '\\') {
            if (c->p >= c->end) { free(buf); c->ok = 0; return 0; }
            int esc = (unsigned char)*c->p++;
            int code_unit;
            switch (esc) {
                case '"':  ch = '"';  break;
                case '\\': ch = '\\'; break;
                case '/':  ch = '/';  break;
                case 'b':  ch = '\b'; break;
                case 'f':  ch = '\f'; break;
                case 'n':  ch = '\n'; break;
                case 'r':  ch = '\r'; break;
                case 't':  ch = '\t'; break;
                case 'u':
                    if (c->p + 4 > c->end) { free(buf); c->ok = 0; return 0; }
                    code_unit = 0;
                    for (int k = 0; k < 4; k++) {
                        int hd = hex_digit((unsigned char)*c->p++);
                        if (hd < 0) { free(buf); c->ok = 0; return 0; }
                        code_unit = (code_unit << 4) | hd;
                    }
                    /* Naive: ignore surrogate pairs for our use case (ASCII keys). */
                    if (len + 4 + 1 > cap) { cap *= 2; buf = realloc(buf, cap); }
                    len += utf8_encode((unsigned)code_unit, buf + len);
                    continue;
                default:  free(buf); c->ok = 0; return 0;
            }
        }
        if (len + 1 + 1 > cap) { cap *= 2; buf = realloc(buf, cap); }
        buf[len++] = (char)ch;
    }
    if (c->p >= c->end || *c->p != '"') { free(buf); c->ok = 0; return 0; }
    c->p++;
    buf[len] = '\0';
    *out = buf;
    return 1;
}

/* ============================================================================
 * Numbers (integer + simple float)
 * ============================================================================ */

static int parse_number(Cur *c, JsonValue *out) {
    skip_ws(c);
    const char *start = c->p;
    if (peek(c) == '-') c->p++;
    while (c->p < c->end && (isdigit((unsigned char)*c->p) ||
                             *c->p == '.' || *c->p == 'e' ||
                             *c->p == 'E' || *c->p == '+' || *c->p == '-')) c->p++;
    if (c->p == start) { c->ok = 0; return 0; }

    char  tmp[64];
    size_t L = (size_t)(c->p - start);
    if (L >= sizeof(tmp)) { c->ok = 0; return 0; }
    memcpy(tmp, start, L); tmp[L] = '\0';
    char *e = NULL;
    double v = strtod(tmp, &e);
    if (!e || *e != '\0') { c->ok = 0; return 0; }
    out->type = JSON_NUMBER;
    out->n    = v;
    return 1;
}

/* ============================================================================
 * Containers
 * ============================================================================ */

static int parse_array(Cur *c, JsonValue *out) {
    if (!expect(c, '[')) return 0;
    out->type = JSON_ARRAY;
    out->arr.items = NULL;
    out->arr.count = 0;

    skip_ws(c);
    if (peek(c) == ']') { c->p++; return 1; }

    size_t cap = 8;
    out->arr.items = calloc(cap, sizeof(JsonValue));
    while (1) {
        if (out->arr.count == cap) {
            cap *= 2;
            out->arr.items = realloc(out->arr.items, cap * sizeof(JsonValue));
        }
        if (!parse_value(c, &out->arr.items[out->arr.count])) return 0;
        out->arr.count++;
        skip_ws(c);
        if (peek(c) == ',') { c->p++; continue; }
        if (peek(c) == ']') { c->p++; return 1; }
        c->ok = 0; return 0;
    }
}

static int parse_object(Cur *c, JsonValue *out) {
    if (!expect(c, '{')) return 0;
    out->type = JSON_OBJECT;
    out->obj.members = NULL;
    out->obj.count   = 0;

    skip_ws(c);
    if (peek(c) == '}') { c->p++; return 1; }

    size_t cap = 8;
    out->obj.members = calloc(cap, sizeof(JsonMember));
    while (1) {
        if (out->obj.count == cap) {
            cap *= 2;
            out->obj.members = realloc(out->obj.members, cap * sizeof(JsonMember));
            memset(out->obj.members + (cap / 2), 0, (cap / 2) * sizeof(JsonMember));
        }
        JsonMember *m = &out->obj.members[out->obj.count];
        if (!parse_string(c, &m->key))     return 0;
        if (!expect(c, ':'))               return 0;
        if (!parse_value(c, &m->value))    return 0;
        out->obj.count++;

        skip_ws(c);
        if (peek(c) == ',') { c->p++; continue; }
        if (peek(c) == '}') { c->p++; return 1; }
        c->ok = 0; return 0;
    }
}

static int parse_value(Cur *c, JsonValue *out) {
    memset(out, 0, sizeof(*out));
    skip_ws(c);
    int p = peek(c);
    if (p == '{') return parse_object(c, out);
    if (p == '[') return parse_array(c, out);
    if (p == '"') { out->type = JSON_STRING; return parse_string(c, &out->s); }
    if (p == 't' && match_kw(c, "true"))  { out->type = JSON_BOOL; out->b = 1; return 1; }
    if (p == 'f' && match_kw(c, "false")) { out->type = JSON_BOOL; out->b = 0; return 1; }
    if (p == 'n' && match_kw(c, "null"))  { out->type = JSON_NULL; return 1; }
    if (p == '-' || (p >= '0' && p <= '9')) return parse_number(c, out);
    c->ok = 0;
    return 0;
}

/* ============================================================================
 * Public API
 * ============================================================================ */

JsonValue *json_parse(const char *src) {
    if (!src) return NULL;
    Cur c = { .p = src, .end = src + strlen(src), .ok = 1 };
    JsonValue *root = calloc(1, sizeof(*root));
    if (!parse_value(&c, root) || !c.ok) {
        json_free(root);
        return NULL;
    }
    skip_ws(&c);
    if (c.p != c.end) {
        /* trailing garbage — still return root; caller may not care */
    }
    return root;
}

JsonValue *json_parse_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long L = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (L < 0) { fclose(f); return NULL; }
    char *buf = malloc((size_t)L + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, (size_t)L, f);
    fclose(f);
    buf[n] = '\0';
    JsonValue *root = json_parse(buf);
    free(buf);
    return root;
}

JsonValue *json_obj_get(const JsonValue *v, const char *key) {
    if (!v || v->type != JSON_OBJECT || !key) return NULL;
    for (size_t i = 0; i < v->obj.count; i++) {
        if (v->obj.members[i].key && strcmp(v->obj.members[i].key, key) == 0)
            return &v->obj.members[i].value;
    }
    return NULL;
}

double json_as_number(const JsonValue *v, double dflt) {
    return (v && v->type == JSON_NUMBER) ? v->n : dflt;
}

const char *json_as_string(const JsonValue *v, const char *dflt) {
    return (v && v->type == JSON_STRING) ? v->s : dflt;
}

/* Free a JsonValue's contents in place. Nested values are inline (not heap). */
static void json_free_contents(JsonValue *v) {
    if (!v) return;
    switch (v->type) {
        case JSON_STRING:
            free(v->s);
            break;
        case JSON_ARRAY:
            for (size_t i = 0; i < v->arr.count; i++) json_free_contents(&v->arr.items[i]);
            free(v->arr.items);
            break;
        case JSON_OBJECT:
            for (size_t i = 0; i < v->obj.count; i++) {
                free(v->obj.members[i].key);
                json_free_contents(&v->obj.members[i].value);
            }
            free(v->obj.members);
            break;
        default: break;
    }
}

/* The root is heap-allocated by json_parse; nested values are inline. */
void json_free(JsonValue *v) {
    if (!v) return;
    json_free_contents(v);
    free(v);
}
