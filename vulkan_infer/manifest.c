/*
 * manifest.c — Parse model_weights.json into a TensorManifest.
 *
 * Schema (written by scripts/extract_weights.py, mirrors Flash-MoE):
 *   {
 *     "tensors": {
 *       "<tensor_name>": {
 *          "offset": N, "size": N,
 *          "shape": [d0, d1, ...], "dtype": "F32"|"BF16"|"U32"
 *       }, ...
 *     },
 *     "config": { ... }   // ignored here; whai_config.h has the hard-coded values
 *   }
 *
 * Lookup is via FNV-1a hashed table (8192 buckets, open addressing) per
 * Flash-MoE — find_tensor is called per-layer-per-token, must be O(1).
 */

#define _GNU_SOURCE
#include "manifest.h"
#include "whai_json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * FNV-1a hash + open-addressed insert/lookup
 * ============================================================================ */

static uint32_t fnv1a(const char *s) {
    uint32_t h = 2166136261u;
    for (; *s; s++) {
        h ^= (uint8_t)*s;
        h *= 16777619u;
    }
    return h;
}

static void ht_insert(TensorManifest *m, TensorInfo *t) {
    uint32_t idx = fnv1a(t->name) & (TENSOR_HT_SIZE - 1);
    while (m->ht[idx].key) {
        idx = (idx + 1) & (TENSOR_HT_SIZE - 1);
    }
    m->ht[idx].key   = t->name;
    m->ht[idx].value = t;
}

static void ht_build(TensorManifest *m) {
    memset(m->ht, 0, sizeof(m->ht));
    for (int i = 0; i < m->count; i++) ht_insert(m, &m->entries[i]);
    m->ht_built = 1;
}

TensorInfo *manifest_find(TensorManifest *m, const char *name) {
    if (!m || !name) return NULL;
    if (!m->ht_built) ht_build(m);
    uint32_t idx = fnv1a(name) & (TENSOR_HT_SIZE - 1);
    while (m->ht[idx].key) {
        if (strcmp(m->ht[idx].key, name) == 0) return m->ht[idx].value;
        idx = (idx + 1) & (TENSOR_HT_SIZE - 1);
    }
    return NULL;
}

/* ============================================================================
 * Loader — walks the parsed JSON tree, populates the entries array
 * ============================================================================ */

TensorManifest *manifest_load(const char *json_path) {
    JsonValue *root = json_parse_file(json_path);
    if (!root) {
        fprintf(stderr, "[manifest] cannot parse %s\n", json_path);
        return NULL;
    }
    JsonValue *tensors = json_obj_get(root, "tensors");
    if (!tensors || tensors->type != JSON_OBJECT) {
        fprintf(stderr, "[manifest] no top-level 'tensors' object in %s\n", json_path);
        json_free(root);
        return NULL;
    }

    TensorManifest *m = calloc(1, sizeof(*m));
    m->capacity = (int)tensors->obj.count + 16;
    m->entries  = calloc((size_t)m->capacity, sizeof(TensorInfo));
    m->count    = 0;

    for (size_t i = 0; i < tensors->obj.count; i++) {
        JsonMember *mem = &tensors->obj.members[i];
        if (!mem->key || mem->value.type != JSON_OBJECT) continue;

        TensorInfo *t = &m->entries[m->count];

        t->name   = strdup(mem->key);
        t->offset = (size_t)json_as_number(json_obj_get(&mem->value, "offset"), 0.0);
        t->size   = (size_t)json_as_number(json_obj_get(&mem->value, "size"),   0.0);

        const char *dt = json_as_string(json_obj_get(&mem->value, "dtype"), "F32");
        strncpy(t->dtype, dt, sizeof(t->dtype) - 1);
        t->dtype[sizeof(t->dtype) - 1] = '\0';

        JsonValue *shape = json_obj_get(&mem->value, "shape");
        t->ndim = 0;
        if (shape && shape->type == JSON_ARRAY) {
            int n = (int)shape->arr.count;
            if (n > 4) n = 4;
            for (int d = 0; d < n; d++) {
                t->shape[d] = (int)json_as_number(&shape->arr.items[d], 0.0);
            }
            t->ndim = n;
        }

        m->count++;
        if (m->count >= m->capacity) break;
    }

    ht_build(m);

    fprintf(stderr, "[manifest] loaded %d tensors from %s\n", m->count, json_path);
    json_free(root);
    return m;
}

void manifest_free(TensorManifest *m) {
    if (!m) return;
    for (int i = 0; i < m->count; i++) free(m->entries[i].name);
    free(m->entries);
    free(m);
}
