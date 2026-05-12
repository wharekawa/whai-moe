/*
 * whai_json.h — Minimal recursive-descent JSON parser.
 *
 * Just enough JSON to read model_weights.json (~30 KB, 2092 tensors).
 * No streaming, no dependencies — parses an in-memory string into a tree
 * of JsonValue nodes that the caller can walk by key.
 *
 * Supports: objects, arrays, strings (with \", \\, \n, \t, \uXXXX),
 *           integers, floats (basic), true/false/null.
 * Does NOT support: comments, trailing commas, NaN/Infinity.
 */

#ifndef WHAI_JSON_H
#define WHAI_JSON_H

#include <stddef.h>

typedef enum {
    JSON_NULL,
    JSON_BOOL,
    JSON_NUMBER,
    JSON_STRING,
    JSON_ARRAY,
    JSON_OBJECT
} JsonType;

typedef struct JsonValue JsonValue;
typedef struct JsonMember JsonMember;

struct JsonValue {
    JsonType type;
    union {
        int        b;          /* JSON_BOOL  */
        double     n;          /* JSON_NUMBER */
        char      *s;          /* JSON_STRING (heap, owned) */
        struct {               /* JSON_ARRAY  */
            JsonValue *items;
            size_t     count;
        } arr;
        struct {               /* JSON_OBJECT */
            JsonMember *members;
            size_t      count;
        } obj;
    };
};

struct JsonMember {
    char     *key;             /* heap, owned */
    JsonValue value;
};

/* Parse a NUL-terminated JSON string. Returns NULL on parse error.
 * Caller owns the returned tree; release via json_free. */
JsonValue *json_parse(const char *src);

/* Parse the contents of a file. Returns NULL if file missing or invalid. */
JsonValue *json_parse_file(const char *path);

/* Object lookup. Returns NULL if not an object or key missing. */
JsonValue *json_obj_get(const JsonValue *v, const char *key);

/* Helpers — return defaults on type mismatch (no error). */
double       json_as_number(const JsonValue *v, double dflt);
const char  *json_as_string(const JsonValue *v, const char *dflt);

void         json_free(JsonValue *v);

#endif /* WHAI_JSON_H */
