/*
 * manifest.h — Tensor manifest (model_weights.json) loader.
 *
 * Used by weights.c at session startup. Also unit-tested in isolation
 * by tests/test_manifest.c (no Vulkan deps).
 */

#ifndef WHAI_MANIFEST_H
#define WHAI_MANIFEST_H

#include "whai_types.h"

/* Load and parse model_weights.json. Returns NULL on failure. */
TensorManifest *manifest_load(const char *json_path);

/* Free everything (entries, names, hash table is inline). */
void            manifest_free(TensorManifest *m);

/* O(1) tensor lookup via FNV-1a hash. Returns NULL if not found. */
TensorInfo     *manifest_find(TensorManifest *m, const char *name);

#endif /* WHAI_MANIFEST_H */
