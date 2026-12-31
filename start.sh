#!/bin/sh
# Serve a checkpoint on 0.0.0.0:8001 with the prefix cache on.
#
# Usage: ./start.sh [glm-5.3-flash | deepSeek-v4.1-flash-1017 | MiniMax-M3.1-Flash
#                    | qwen3.5-9b | NemoChonk-Nano-95B-A7B-Uncensored
#                    | WeMM-Video-35BA3B | Muse-Glimmer-1.5-30B-Uncensored
#                    | minimind-3o-moe | yue2]
# (bare "glm" / "deepseek" / "minimax" / "qwen" / "wemm" / "music" work too; default is
# deepSeek-v4.1-flash-1017 — switching models later needs no restart:
# POST /v1/models/switch.)
#
# The prefix cache is the reason to use this script rather than invoking cwick
# directly: an agent client resends the same long system prompt every turn,
# and a cache hit turns that turn's TTFT from "re-prefill the whole thing"
# (~350 s measured on a 1018-token prompt) into a sequential read of one
# snapshot (~6 s). Drop --prefix-cache-dir to disable it.
#
# Snapshots are ~217 MiB per 1000 prompt tokens at this checkpoint, so the
# 8 GiB default holds roughly 35 of them; raise --prefix-cache-gib for a long
# session, or watch cwick:prefix_tokens_reused_total to see when eviction
# starts costing replays.
#
# Memory: the planner fills the expert cache to whatever the 80% ceiling
# leaves over (see docs/STORAGE.md) — there is no CWICK_EXPERT_CACHE_GIB here
# on purpose. Set one only if another process on this machine needs the RAM.
#
# A request that omits max_tokens inherits --max-tokens (8192 here), which at
# ~1.3 tok/s is still ~1.7 h of decoding and always ends as a client-side abort
# -- observed in a long access log as three requests whose finish_reason is
# "abort" and none "stop". There is no server-side clamp for that any more:
# --max-output-tokens was removed because it only ever applied to requests that
# omitted max_tokens, and every real client (the built-in web UI included) sets
# the field, so the clamp was dead weight that also made /v1/config and the
# settings panel report a limit nothing was held to. Bound the turn with
# max_tokens in the request instead.
#
# --lan binds 0.0.0.0 and enables the web UI so a phone on the same Wi-Fi can
# scan the app's QR. It forces single-user password login: set CWICK_PASSWORD
# (or --password) before starting, otherwise cwick generates one and prints it
# once in the auth: startup line. HTTP only; use a trusted Wi-Fi or a TLS proxy.
cd "$(dirname "$0")" || exit 1
# Ensure the runtime directories exist on a fresh checkout (logs tee,
# sqlite store and prefix-cache snapshots).
mkdir -p logs dbs pfxcache

# The music model the server pre-registers for /v1/generate. MiniMax-Music3,
# YuE2-3B and ACE-Music-V1-Flash are all hot-switchable from the settings page.
MUSIC_DIR=./models/m-a-p/YuE2-3B

case "$1" in
    glm|glm-5.3-flash)
        ROOT=./models/zai-org/GLM-5.3-Flash
        CTX=500000 ;;
    qwen|qwen3.5|qwen3.5-9b|DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic)
        # Dense BF16, 18 GiB, no experts: nothing streams, so the whole
        # checkpoint stays resident -- faulted in and wired at load (~2.6 s),
        # not faulted in piecemeal during the first prefill. The token rate is
        # then the memory bus. The KV window is 64 KiB per position: 8
        # attention layers of 4x256 keys and values, held in f32 because both
        # attention passes are GEMMs (the snapshot on disk stays bf16, half the
        # bytes). Add a fixed 50 MiB of DeltaNet state and one 64 MiB score
        # tile, and 128K positions cost 8.1 GiB against 18 GiB of wired
        # weights -- affordable on a machine this size, and the model itself
        # allows 262144.
        #
        # 128K and not 32K: an agent client sends a 30K-token system prompt
        # with its tool list, and at 32K that left 1078 output tokens and made
        # the *next* turn fail outright. Snapshots for this checkpoint are
        # ~33 MiB per 1000 prompt tokens (KV only; the DeltaNet state is a
        # fixed 50 MiB), so the prefix cache holds far more of them than the
        # GLM size quoted above suggests.
        ROOT=./models/xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic
        CTX=500000 ;;
    mm|minimax|MiniMax-M3.1-Flash)
        # 32K positions, not 500K: this checkpoint's KV is bf16 GQA at 2.3 KiB
        # per position per layer, so 500K would be 64 GiB of cache -- taken out
        # of the expert cache, which is what the token rate actually runs on.
        ROOT=./models/MiniMaxAI/MiniMax-M3.1-Flash
        CTX=500000 ;;
    nc|nemochonk|NemoChonk-Nano-95B-A7B-Uncensored)
        # 8K, not 500K: the eight DSA layers keep an f32 K/V row of 256
        # values per position, so 500K would need 4 TiB of cache. 8K is
        # 64 MiB and leaves the 59 GiB of consolidated shards resident.
        ROOT=./models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored
        CTX=8192 ;;
    ik)
        # 32K positions, not 500K: this checkpoint's KV is bf16 GQA at 2.3 KiB
        # per position per layer, so 500K would be 64 GiB of cache -- taken out
        # of the expert cache, which is what the token rate actually runs on.
        ROOT=./models/thinkingmachines/Inkling-2-Mini
        CTX=500000 ;;
    wemm|WeMM-Video-35BA3B)
        # Full BF16 omni model: 67.4 GiB of weights plus a small GQA/DeltaNet
        # state. 128K positions leave room for media prompts while staying
        # below the 80% memory ceiling on the 128 GiB target machine.
        ROOT=./models/tencent/WeMM-Video-35BA3B
        CTX=500000 ;;
    q4|qwen4|Qwen4-35B-A3B-FP8)
        # 35B-A3B MoE, 56 GiB on disk (FP8 routed experts, BF16 everything
        # else). Text + image + video through the Qwen-ViT tower, which is
        # byte-identical to WeMM's. Weights are faulted in and wired whenever
        # the 80% ceiling allows; otherwise the mapping streams from SSD.
        ROOT=./models/Qwen/Qwen4-35B-A3B-FP8
        CTX=500000 ;;
    muse|muse-glimmer|Muse-Glimmer-1.5-30B-Uncensored)
        # Dense 30B BF16 (56 GiB) plus a 50-layer ViT tower. The whole
        # checkpoint is wired when the 80% ceiling allows (measured 55.5 GiB
        # weights + 0.2 GiB state on a 128 GiB host), so decode reads RAM.
        # 128K context costs 13.6 GiB of f32 KV; the model itself allows 1M.
        ROOT=./models/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored
        CTX=131072 ;;
    minimind|minimind-3o-moe|MiniMind-O)
        # 0.77 GiB of BF16 text+vision weights: the whole checkpoint is wired
        # resident, so decode reads RAM. 32K is the checkpoint's own ceiling;
        # its KV is only 0.77 MiB per position (8 layers x 4 KV heads x 96).
        ROOT=./models/jingyaogong/minimind-3o-moe
        CTX=32768 ;;
    yue2|music)
        # Keep WeMM resident for App5 source-audio captioning and quality review;
        # all music backends are registered for lazy hot switching.
        ROOT=./models/m-a-p/
        MUSIC_DIR=./models/m-a-p/YuE2-3B
        CTX=500000 ;;
    ace|ace-music|ACE-Music-V1-Flash|ace-music-v1-flash)
        # Keep WeMM resident for App5 source-audio captioning and quality review;
        # ACE-Music-V1-Flash (looped Qwen3.5-2B LM + DiT + audio decoder) is
        # registered for lazy hot switching on the first /v1/generate call.
        ROOT=./models/tencent/WeMM-Video-35BA3B
        MUSIC_DIR=./models/ACE-Music/ACE-Music-V1-Flash
        CTX=500000 ;;
    ""|ds|deepseek|deepSeek-v4.1-flash-1017)
        ROOT=./models/deepseek-ai/DeepSeek-V4.1-Flash-1017
        CTX=500000 ;;
    *)
        echo "unknown model '$1' (want glm-5.3-flash, deepSeek-v4.1-flash-1017, MiniMax-M3.1-Flash, qwen3.5-9b, WeMM-Video-35BA3B, Qwen4-35B-A3B-FP8, NemoChonk-Nano-95B-A7B-Uncensored, Muse-Glimmer-1.5-30B-Uncensored, minimind-3o-moe or yue2)" >&2
        exit 2 ;;
esac

# NemoChonk's GPU engine (device GDP mixer / GPU prefill GEMM) corrupts logits
# -- with it on, "你好" thinks itself into a numbered-heading / Persian document.
# It is opt-in in code; do NOT re-enable it here. The CPU path is the correct one.
# ACE-Music DiT flow runs its BF16 GEMMs on Metal by default, in <=384-row
# chunks (a single 768-row window is mis-computed by the GPU kernel); this takes
# a 3-minute song from ~50 min of flow to ~6 min. Set ACE_GEMM_GPU=0 to force CPU.
CWICK_SEED=42  ./cwick serve --root "$ROOT" --host 0.0.0.0 --lan --web --jev --port 8001 \
    --verbose --backend metal --trace \
    --rt ./models/adventists-ai/Sophon-Realtime-32B-Tag \
    --img ./models/MiniMaxAI/MiniMax-H3-Image \
    --videos ./models/MiniMaxAI/MiniMax-H3 \
    --music "$MUSIC_DIR" \
    --context "$CTX"  --max-tokens 50000 --warmup 32 \
    --prefix-cache-dir ./pfxcache --password "${CWICK_PASSWORD:-cwick-local}" \
    --store ./dbs/  \
    --models-dir ./models/ \
    --prefix-cache-gib 80 \
    | tee "${CWICK_LOG:-./logs/cwick-serve.log}"
