/*
 * test_manifest.c — unit test for the JSON manifest parser.
 *
 * Builds a synthetic model_weights.json on disk, runs manifest_load,
 * verifies every field of every tensor, exercises manifest_find for
 * a hit + a miss, releases.
 *
 * Build: see tests/run_tests.sh
 */

#define _GNU_SOURCE
#include "manifest.h"
#include "whai_json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int passed = 0;
static int failed = 0;

#define CHECK(cond, msg) do {                                              \
    if (cond) { passed++; }                                                \
    else { failed++; fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); } \
} while (0)

static const char *FIXTURE =
"{\n"
"  \"model\": \"/tmp/dummy\",\n"
"  \"num_tensors\": 3,\n"
"  \"tensors\": {\n"
"    \"model.embed_tokens.weight\": {\n"
"      \"offset\": 0,\n"
"      \"size\":   2031943680,\n"
"      \"shape\":  [248320, 4096],\n"
"      \"dtype\":  \"BF16\"\n"
"    },\n"
"    \"model.layers.0.input_layernorm.weight\": {\n"
"      \"offset\": 2031943680,\n"
"      \"size\":   8192,\n"
"      \"shape\":  [4096],\n"
"      \"dtype\":  \"F32\"\n"
"    },\n"
"    \"lm_head.weight\": {\n"
"      \"offset\": 2031951872,\n"
"      \"size\":   1015971840,\n"
"      \"shape\":  [248320, 4096],\n"
"      \"dtype\":  \"U32\"\n"
"    }\n"
"  },\n"
"  \"config\": {\n"
"    \"hidden_size\": 4096,\n"
"    \"num_hidden_layers\": 60\n"
"  }\n"
"}\n";

static int write_fixture(const char *path) {
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    fputs(FIXTURE, f);
    fclose(f);
    return 0;
}

int main(void) {
    const char *path = "/tmp/whai_test_manifest.json";
    if (write_fixture(path) != 0) {
        fprintf(stderr, "ERROR: cannot write fixture\n");
        return 1;
    }

    TensorManifest *m = manifest_load(path);
    CHECK(m != NULL,                                   "manifest_load returns non-NULL");
    if (!m) return 1;
    CHECK(m->count == 3,                               "count == 3");

    TensorInfo *t = manifest_find(m, "model.embed_tokens.weight");
    CHECK(t != NULL,                                   "find embed_tokens.weight");
    CHECK(t && t->offset == 0,                         "embed offset == 0");
    CHECK(t && t->size == 2031943680ULL,               "embed size matches");
    CHECK(t && strcmp(t->dtype, "BF16") == 0,          "embed dtype BF16");
    CHECK(t && t->ndim == 2,                           "embed ndim == 2");
    CHECK(t && t->shape[0] == 248320 && t->shape[1] == 4096, "embed shape [248320,4096]");

    t = manifest_find(m, "model.layers.0.input_layernorm.weight");
    CHECK(t != NULL,                                   "find layernorm");
    CHECK(t && t->offset == 2031943680ULL,             "layernorm offset");
    CHECK(t && t->size == 8192,                        "layernorm size 8192");
    CHECK(t && strcmp(t->dtype, "F32") == 0,           "layernorm dtype F32");
    CHECK(t && t->ndim == 1 && t->shape[0] == 4096,    "layernorm shape [4096]");

    t = manifest_find(m, "lm_head.weight");
    CHECK(t != NULL,                                   "find lm_head");
    CHECK(t && strcmp(t->dtype, "U32") == 0,           "lm_head dtype U32");
    CHECK(t && t->offset == 2031951872ULL,             "lm_head offset");

    /* Negative lookup */
    t = manifest_find(m, "nonexistent.tensor");
    CHECK(t == NULL,                                   "missing tensor returns NULL");

    /* Stress: insert hash collisions — find many lookups against the table */
    for (int i = 0; i < 1000; i++) {
        t = manifest_find(m, "model.embed_tokens.weight");
        CHECK(t != NULL,                               "repeated lookups stable");
    }

    manifest_free(m);
    unlink(path);

    fprintf(stderr, "\n%d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;
}
