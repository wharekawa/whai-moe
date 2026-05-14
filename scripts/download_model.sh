#!/usr/bin/env bash
# download_model.sh — fetch Qwen3.5-397B-A17B-4bit weights for whai-moe.
#
# Defaults to mlx-community/Qwen3.5-397B-A17B-4bit (the pre-quantized fork
# that Flash-MoE/whai-moe's binary format expects). Override REPO= to point
# at a different HuggingFace repository.
#
# Usage:
#   bash scripts/download_model.sh
#   REPO=Qwen/Qwen3.5-397B-A17B-Instruct bash scripts/download_model.sh
#   TARGET=/some/other/path bash scripts/download_model.sh
#   HF_TOKEN=hf_xxx bash scripts/download_model.sh    (for gated repos)
#
# Disk: this is a ~200 GB download. Be sure $TARGET has 220+ GB free.

set -euo pipefail

# ── Configuration ───────────────────────────────────────────────────
REPO="${REPO:-mlx-community/Qwen3.5-397B-A17B-4bit}"
TARGET="${TARGET:-/mnt/d/models/qwen35-397b}"
EXPECTED_GB=220

# ── Preflight ───────────────────────────────────────────────────────
echo "════════════════════════════════════════════════════════════════"
echo "  whai-moe model download"
echo "════════════════════════════════════════════════════════════════"
echo "[download] repo:   $REPO"
echo "[download] target: $TARGET"
echo

# Ensure the `hf` CLI is available (replaces the deprecated huggingface-cli)
export PATH="$HOME/.local/bin:$PATH"
if ! command -v hf >/dev/null 2>&1; then
    echo "[download] hf CLI not found — installing huggingface_hub via pip..."
    if command -v pip3 >/dev/null 2>&1; then
        pip3 install --user --quiet --upgrade "huggingface_hub>=0.30"
    elif command -v pip >/dev/null 2>&1; then
        pip  install --user --quiet --upgrade "huggingface_hub>=0.30"
    else
        echo "ERROR: pip not found; install Python pip first."
        exit 1
    fi
fi

if ! command -v hf >/dev/null 2>&1; then
    echo "ERROR: hf still not in PATH after install attempt."
    echo "       Try: export PATH=\"\$HOME/.local/bin:\$PATH\""
    exit 1
fi
echo "[download] hf cli: $(command -v hf) ($(hf --version 2>&1))"

# ── Disk space check ────────────────────────────────────────────────
mkdir -p "$(dirname "$TARGET")"
AVAIL_K=$(df -k "$(dirname "$TARGET")" | awk 'NR==2 {print $4}')
AVAIL_GB=$(( AVAIL_K / 1024 / 1024 ))
echo "[download] free space at $(dirname "$TARGET"): ${AVAIL_GB} GB (need ~${EXPECTED_GB} GB)"
if [ "$AVAIL_GB" -lt "$EXPECTED_GB" ]; then
    echo "ERROR: insufficient disk space."
    echo "       Have: ${AVAIL_GB} GB"
    echo "       Need: ${EXPECTED_GB} GB"
    exit 1
fi

# ── Auth token (optional for public repos, required for gated ones) ─
# hf CLI reads HF_TOKEN from the environment automatically. We deliberately
# do NOT pass it via --token because argv leaks to ps/proc/<pid>/cmdline.
if [ -n "${HF_TOKEN:-}" ]; then
    echo "[download] HF_TOKEN present in env (read by hf CLI; not echoed to argv)"
fi

# ── Download ────────────────────────────────────────────────────────
mkdir -p "$TARGET"
echo
echo "[download] starting (~200 GB; resume is automatic — safe to interrupt/re-run)..."
echo

T_START=$(date +%s)
# `hf download` (new CLI, 1.x+) is the replacement for the deprecated
# `huggingface-cli download`. Resume is automatic, symlinks default-off.
hf download "$REPO" \
    --local-dir "$TARGET" \
    --max-workers 8
T_END=$(date +%s)
T_ELAPSED=$(( T_END - T_START ))

echo
echo "[download] hf download finished in ${T_ELAPSED}s"

# ── Verify ──────────────────────────────────────────────────────────
SHARD_COUNT=$(find "$TARGET" -maxdepth 2 -name '*.safetensors' | wc -l)
if [ "$SHARD_COUNT" -eq 0 ]; then
    echo "ERROR: no .safetensors shards found in $TARGET after download."
    echo "       Check $TARGET and huggingface-cli logs."
    exit 1
fi
echo "[download] ✓ $SHARD_COUNT safetensors shards present"

# Tokenizer + config sanity check (warn but don't fail)
for required in tokenizer.json config.json; do
    if [ ! -f "$TARGET/$required" ]; then
        echo "[download] WARNING: $required missing from $TARGET"
    fi
done

# ── Size report ─────────────────────────────────────────────────────
TOTAL_HR=$(du -sh "$TARGET" | cut -f1)
TOTAL_BYTES=$(du -sb "$TARGET" | cut -f1)
TOTAL_GB=$(( TOTAL_BYTES / 1024 / 1024 / 1024 ))

echo
echo "════════════════════════════════════════════════════════════════"
echo "  Download complete"
echo "════════════════════════════════════════════════════════════════"
echo "  Repository:  $REPO"
echo "  Local path:  $TARGET"
echo "  Total size:  $TOTAL_HR (${TOTAL_GB} GB)"
echo "  Shards:      $SHARD_COUNT"
echo "  Time:        ${T_ELAPSED}s"
echo
echo "Next step:   python3 scripts/extract_weights.py --model $TARGET"
echo "════════════════════════════════════════════════════════════════"
