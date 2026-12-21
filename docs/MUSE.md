# Muse-Glimmer-1.5-30B-Uncensored port status

<p align="center"><a href="MUSE.md">English</a> · <a href="MUSE.zh-CN.md">简体中文</a></p>

> This document records implemented facts and measured numbers. Unverified
> conclusions are not presented as done.
> Model root: `models/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`.

## What it is

A dense 30B multimodal checkpoint: 52 text layers (hidden 6656, 32 query heads,
2 KV heads, head_dim 128) and a 50-layer ViT-G/14 perception encoder
(hidden 1536, 16 heads, 14px patches, temporal pair 2, 2×2 pixel shuffle).
Three of every four text layers use a 2048-token sliding window; the fourth is
full attention with rotation disabled (NoPE), which is what carries the 1M
position table. Q/K are RMS-normalised per head and Q is then scaled by 3.87,
attention output is gated by `sigmoid(gate_proj(x))`, decoder norms are centred
(`x * (1 + w)`), and the final logits are tanh-softcapped at 20.

Images and video become rows for the `<|patch|>` / `<|video|>` placeholders of
the `to=ROLE` record template. Images become `<|image_start|>`, one
`<|patch|>` per merged patch, `<|image_end|>`; video becomes
`<|vid_start|>`, then per temporal group `Time: X.Xs` + `<|video|>`×N +
separator, then `<|vid_end|>`.

## Implementation

| file | role |
|---|---|
| `src/mg_model.c` | BF16 loader, geometry from `config.json`, dense decoder prefill (chunked, CPU/GPU MMA) and one-token decode, whole-step Metal decode (`mg_gdec`), KV-only prefix snapshot (kind 5) |
| `src/q35_shader.c` | the 11 Muse Metal kernels (`mg_gemv`, `mg_norm`, `mg_cnorm_res`, `mg_qk`, `mg_kv_store`, `mg_scores`, `mg_softmax`, `mg_av`, `mg_combine_gate`, `mg_silu_mul`, `mg_softcap`) |
| `src/q35_gpu.m` / `src/q35_gpu.h` | lazy Muse pipeline states on the shared `q35m` runtime, the `q35m_mg_*` encoders, buffer adoption and residency |
| `src/mg_vision.c` | Lanczos resize, smart patch grid, ViT tower (window/full attention, axial RoPE, learned position table, pixel shuffle), 6144→4096→6656 adapter |
| `src/mg_prompt.c` | the checkpoint's Jinja transport ported to C: system block (identity, cutoff, reasoning strength, recipients), `to=self` reasoning records, `to=NAME` tool records with `<atem:function_calls>`, media extraction |
| `src/mg_engine.c` | media plan (token sequence + embedding row map per attachment), prefill/decode loop, thinking budget that writes the trained `to=user` record, stale-plan clearing between turns |

Supporting changes: the tokenizer gained the Llama-3 pre-tokenizer (case-aware
word runs and contractions; `It's` is one chunk, not two), `tools.c` gained the
`<atem:...>` tool dialect, and the server gained the Muse record segmenter so
reasoning, content and tool calls are separated without leaking framing (see
[Streaming](#streaming-record-grammar-and-delta-framing)). `cwick_f32_to_bf16`
now performs correct round-to-nearest-even (the old formula was off by one for
ties and for values just above a tie); exact boundary checks are in
`tests/test_cwick.c`.

### Whole-step Metal decode

One decode token is encoded into the `q35m` command buffer with the Muse
kernels above: embedding lookup and norm, every projection, Q/K RMS norm and
RoPE, KV append, tiled scores → softmax → AV with the output gate, both centred
norm residuals, SwiGLU, final norm, LM head and the tanh softcap. Activations
stay in one shared arena (18.0 MiB at context 131072) and only the logits vector
crosses back to the host. The model norm weights (precomputed as `1 + w`) and
the RoPE tables live in two more shared buffers.

The checkpoint shards and the KV arena are adopted as zero-copy Metal buffers
through `q35m_resolve`; the arena is `mmap`ed and each K/V layer starts on a
page boundary so its buffer cannot share a page with a neighbour. The 525
buffers are scheduled as `split = 13` layers per command buffer (52 layers
become four asynchronously committed buffers with one wait at the end), which
keeps each command buffer inside the driver's resource budget. The residency
set is committed once at engine open by `mg_model_warm_device`, so the first
request no longer pays the one-time attach during decode.

The device adoption happens in `mg_model_open_device` after
`cwick_safetensors_make_resident` has wired the shards: the earlier order
touched every weight page serially before `mlock`, making startup wait for the
SSD one page at a time. With the order above, server startup measured 13.6 s
to listening (12.4 s to engine ready, including the 0.48 s residency attach)
with the shards in the page cache.

`CWICK_MG_GDEC=0` keeps the CPU fallback path; `CWICK_MG_GDEC_SPLIT` changes the
layer group size (0 = one command buffer). The GPU path differs from the CPU
reference only in f32 accumulation order: on the fixed 158-token prompt the
top-1 logit is 19.383875 versus 19.371864, the top-3 token ids are identical,
and the generated text matches the fixed CPU path.

### Prefill acceleration (GPU attention, half-activation GEMM, fused MLP)

- **GPU prefill attention** (`kernel_cwick_mg_attn` in `metal_shader.c` plus
  the `cwick_metal_mg_attn` bridge): a flash-attention-style scalar kernel.
  One threadgroup owns 8 query tokens × 2 query heads (same KV head); 128
  threads = 16 units × 8 lanes, each lane holds 16 head dims, scores use an
  8-lane butterfly reduction, online softmax, causal and sliding-window masks
  per key. K/V are the layer's f32 cache `[kvh][cap][hd]`, adopted through
  `kap_view_of` zero-copy views; the view cache grew from 24 to 256 slots to
  hold 52 layers × 2 KV heads × K/V = 208 views. `CWICK_MG_ATTN_GPU=0` is the
  CPU tile A/B arm. `make mgattnprobe` checks five shapes (32Q/2KV GQA,
  sliding windows, non-zero start positions) against a scalar reference:
  max|d| = 6.0e-8–8.9e-8, mean|d| ≈ 7e-9 (f32 accumulation order only).
- **Half-activation GEMM** (`kernel_cwick_bf16_gemm_mma_h64` / `_h128`): the
  host converts the activation to half (the linear outputs are bf16-rounded,
  and a bf16 mantissa is a subset of half's, so the conversion is lossless
  inside half's exponent range); activation tiles load as 16-byte vectors and
  accumulators `simdgroup_store` straight to the padded output, so ragged row
  counts need no staging tile. Selection: `n % 128 == 0 && n >= 8192` uses the
  64×128 tile (256 threads), otherwise 64×64 (128 threads). The probe outputs
  are bit-identical to the previous kernel (d = 0.0e+00), and each Muse
  projection shape runs 8–25% faster.
- **Precision audit (2026-12-21)**: no precision was lowered. (1) All 1436 tensors
  across the 12 shards are `BF16` on disk (55.46 GiB ≈ 59.55 GB, ≈29.77B
  parameters) — no FP8/FP4/INT8 quantization and no pruning. `mg_spec_fill`
  sets `CWICK_QUANT_BF16`, and `mg_w` maps the original tensors directly with
  no load-time cast (only the centred-norm `1 + w` and the RoPE tables are
  precomputed in f32). (2) Runtime arithmetic matches the BF16 reference: bf16
  weights, every linear/norm output rounded to bf16, f32 accumulation (CPU
  `cblas_sgemm` and the GPU paths both accumulate in f32), attention, softmax
  and the KV cache all f32, logits f32 before softcap; the decode `mg_gemv`
  decodes bf16 weights to f32, accumulates with f32 FMA and rounds the output
  to bf16. (3) The only place a narrower exponent enters is the half-activation
  GEMM: half has an 11-bit significand (≥ bf16's 8 bits) but a 5-bit exponent.
  Sampling real weights (`lm_head` 4M values, layer 0 `mlp.down/gate` 2M each):
  99.9927% / 99.926% / 99.933% round-trip bit-exactly; every mismatch is in
  the half-subnormal range `|w| < 7.6e-6`, with max absolute error 2.98e-8 and
  no Inf/NaN — the same order as f32 accumulation-order noise. `mgmmprobe3`
  reports `d = 0.0e+00` (bit-identical) between the h64/h128 kernels and the
  previous kernel, and `mgattnprobe` reports max|d| = 6.0e-8–8.9e-8. The
  full-model A/B (same input, mapping and GPU paths off/on) produces identical
  text (`SAME: True`).
- **Zero-copy host scratch + GPU rounding**: the prefill arrays
  `q / kg / vg / gate / mlp_g / mlp_u / mlp_d` are allocated 4096-byte aligned
  and registered once as no-copy Metal buffers
  (`cwick_metal_mg_out_register`), so GEMMs store straight into the host
  arrays and skip the per-projection staging `memcpy`. BF16 rounding became a
  `kernel_cwick_mg_bfround` dispatch in the same command buffer (same formula
  as the host `mg_round_bf`). `CWICK_MG_OUT_MAP=0` turns the mapping off
  (staging copy again).
- **Fused MLP** (`cwick_metal_mg_mlp`): one layer's gate GEMM → up GEMM →
  SwiGLU (`kernel_cwick_mg_silumul`, writing the half activation the down
  projection reads) → down GEMM → BF16 round in one command buffer, with no
  intermediate host round trip. On a ~180-token text request the MLP stages
  went from ~1.32 s to 1.12–1.18 s and the ~120 ms host SwiGLU disappeared.
  `CWICK_MG_GPU_GEMM=0` turns the fused MLP and the q/k/v/gate, gate/up
  batches off.
- A/B switches: `CWICK_MG_ATTN_GPU=0` (CPU attention), `CWICK_MG_OUT_MAP=0`
  (no registered outputs), `CWICK_MG_GPU_GEMM=0` (no fused/batched GEMM),
  `CWICK_MG_GPU_MEDIA=0` (vision chunks on CPU), `CWICK_MG_GPU=0` (all
  projections on CPU), `CWICK_MG_PROF=1` (`muse-prof` stage split).

## Streaming: record grammar and delta framing

The checkpoint writes its own `to=ROLE` records, so `muse_stream_segment`
(`src/server.c`) classifies bytes from the record header instead of a fixed
`<think>` marker: `to=self` is `reasoning_content`, `to=user` and
`to=commentary` are `content`, any other recipient opens the tool parser, and
`<|eom|>` / `<|eot|>` / the next `<|start|>` are framing that never reaches the
wire.

Two framing rules are silent when wrong:

- **A delta never ends mid-character.** Decoding is a per-token byte append and
  byte-level BPE splits one CJK character across two tokens, so a delta can end
  with the first one or two bytes of a three-byte character. Every delta is
  serialized as JSON, and the writer replaces ill-formed bytes with U+FFFD, so a
  client that concatenates deltas shows `◆` exactly where a character was (this
  is what the console's P-256 answer looked like: `标准的◆◆圆曲线`, `2¹⁹²` as
  `2⒈00²`). The splitter therefore holds an incomplete UTF-8 tail (up to three
  bytes) for the next delta, the same rule the generic and Inkling segmenters
  already followed. `test_muse_stream_split` drives the splitter at
  0/1/2/3/7-byte steps and asserts every emitted segment is well-formed UTF-8;
  with the hold removed, the 1/2/3/7-byte steps fail.
- **A leading close record is framing, not body.** Thinking off (budget 0) makes
  the engine write the trained close record
  `<|eom|><|start|>assistant to=user<|message|>` before the answer, so the turn
  starts at a record boundary rather than at a header. When the splitter treated
  that `<|eom|>` as a partial header, it held the whole answer until the final
  flush: a 56-token answer arrived as **one** delta whose first byte was 12.8 s
  after the request (the full generation). The splitter now skips a leading
  `<|eom|>` (and ends on a leading `<|eot|>`) before hunting for a header; the
  first token then lands at 1.62 s and the same answer arrives as 65 deltas.
  `test_muse_stream_split` pins both the classification and "the answer is
  emitted before the final flush".

### Streaming verification (2026-12-21)

`--backend metal`, temperature 0, one resident Muse instance. "Deltas" counts
content (or text) frames; every payload was decoded with a strict UTF-8 decoder
and scanned for U+FFFD.

| case | deltas | first delta | malformed / U+FFFD |
|---|---|---|---|
| chat, thinking off, 71-token answer | 65 | 1.62 s | 0 |
| chat, thinking medium | one per token | 2.74 s | 0 |
| messages, `thinking.budget_tokens=128` | 30 text deltas | — | 0 |
| messages, `input/sample_1024.png` (1296 vision rows, 50.6 s encode) | 59 | 71.6 s total | 0 |

The image case returned "一位长着棕色卷发的年轻女性微笑着看向镜头…主要颜色有米色、
棕色和银白色。" with no replacement glyphs, so the fix covers the text and the
image path (the vision rows themselves are unchanged).

## Memory

`mg_engine_open` sizes the KV cache and scratch, then asks the memory planner
whether the 55.46 GiB of weights plus state fit under the 80% host ceiling. On
the 128 GiB reference machine they do, so the shards are faulted in and wired
(no compressor, no swap); the KV arena is a 13.0 GiB f32 `mmap` at context
131072. After wiring, `mg_model_open_device` adopts the weights and KV layers
and `mg_model_warm_device` commits the 525-allocation, 65.0 GiB residency set.
Every prefill chunk — text or vision — uses the GPU MMA prefill kernel; vision
chunks were verified against a known image before being enabled by default
(`CWICK_MG_GPU_MEDIA=0` is the CPU A/B arm).

## Measured (`--backend metal`, full API request, 128 GiB host)

| path | number |
|---|---|
| server startup to listening | ≈13.6 s (engine ready ≈12.4 s, residency set 0.48 s; warm page cache) |
| text chat prefill, 177–187-token prompt | 1.70–1.77 s, 101.9–109.8 tok/s (before: 2.2–2.3 s, 73–77 tok/s) |
| text chat prefill, 692-token prompt | 4.73 s, 146.3 tok/s (before: 734 tokens 8.78 s, 83.6 tok/s) |
| text decode, steady state | 146.9 ms/token, 6.81 tok/s (re-measured 6.66–6.85; decode path unchanged) |
| text decode, full API request | 24 tokens 5.88 tok/s; 32 tokens 6.08; 91 tokens 6.51 (≈0.5 s of first-7-step ramp) |
| image encode (1024×1024 → 36×36 merged grid, 1296 rows) | ≈50.2–51.0 s, 50 ViT layers |
| image prompt prefill (1464 tokens, 1024+440 chunks) | 10.13 s, 144.5 tok/s (before: 20.5 s, ≈70.8 tok/s) |
| video encode (10 s, 18 frames, 9 groups, 1296 rows) | ≈37.7 s |
| video prompt prefill (1539 tokens, 1024+515 chunks) | 11.00 s, 139.9 tok/s (before: 21.7 s, ≈70.7 tok/s) |
| image request, end to end (chat, 28 output tokens) | ≈67.5 s (before: 74–77 s) |
| video request, end to end (chat, 28 output tokens) | ≈55.0 s (before: 61–63 s) |
| systemone decision, text (279 tokens) | one 2.49 s prefill (≈111.8 tok/s), no decode |
| prefix cache, second identical prompt | 168 of 169 tokens replayed (prefill ≈0.2 s) |

### Roofline

A text decode token reads the 52 text layers (46.87 GiB) and the LM head
(2.50 GiB) once: 49.37 GiB = 53.0 GB. The embedding lookup reads one 13 KiB
row and the vision tower is idle. The M3 Max's memory bandwidth is ≈400 GB/s,
so the ceiling for this read is ≈7.5 tok/s. The measured 6.81 tok/s sustains
≈361 GB/s, 90% of the bus, and is the roofline limit of a BF16 checkpoint this
size. Reaching 20 tok/s would need ≈1.06 TB/s (or ≈14 GiB of weights at INT4),
which the quality rules forbid. The earlier per-sublayer schedule measured
2.6–4.0 tok/s; the whole-step schedule closes that gap without changing
precision.

Prefill is compute-bound rather than bandwidth-bound: each Muse text layer
runs five GEMMs (q/k/v/gate, o, gate/up, down), and the BF16 MMA probes measure
8–10 TFLOPS on the 64×64 / 64×128 tiles. Prefill throughput rises with chunk
size because a weight row is re-read only once per 64-token tile: 177–187-token
chat prompts (3 M tiles) measure 101.9–109.8 tok/s, 692 tokens (11 tiles)
146.3 tok/s, and the 1464/1539-token media prompts (1024 + tail chunk)
139.9–144.5 tok/s. Vision-tower encoding (≈37.7 s video / 50 s image) and
decode remain the wall-clock majority; the 20 tok/s decode target is
physically unreachable on this BF16 checkpoint, and the 100 tok/s prefill
target is met.

All four interfaces accept text, image and video: `/v1/chat/completions`,
`/v1/responses`, `/v1/messages` and `/v1/systemone`. Hot switching to and from
the model through `POST /v1/models/switch` was exercised on the same server.

## Four-interface verification (2026-12-21)

Full API requests on `--backend metal`, temperature 0. Media is
`input/sample_1024.png` (1024²) and `input/pelican-cycling-10s.mp4` (10 s).
Every case returned HTTP 200 and read the media correctly (`input/sample_pelican_biking.txt`
is the text prompt used for the short chat requests).

| interface | text | image | video |
|---|---|---|---|
| chat/completions | 169-token prompt, 72.6–76.8 tok/s prefill, 5.88 tok/s decode at 24 tokens (6.81 steady), "已在 `output` 目录下创建单文件 H5 页面" | PNG via `image_url`, woman in cream dress | "一只白鹳在骑自行车。", 1532 prompt / 15 output tokens |
| messages | correct continuation, 16 tokens | 1457 tokens, "图中是一个穿着米色露胸连衣裙、微笑看向镜头的长发女子。" | "一只白鹳在骑自行车。", 1532 / 15 |
| responses | correct continuation, 16 tokens, 161 prompt tokens | 1457 tokens, 28 tokens, same answer as messages | "一只白鹳在骑自行车。", 1532 / 15 |
| systemone | noul decision returned | subject=woman, p=0.772 | noul=0.978 (animal riding a bicycle), 1603 prompt tokens |

A single request carrying the text prompt plus both the image and the video
(2836 prompt tokens) produced a coherent pelican-biking H5 game spec. Thinking
mode (`reasoning_effort=high`) emitted 399 reasoning tokens in the `thinking`
decode phase before the answer record, with the phase split and per-step tok/s
logged. Prefix cache replay cut a repeated media prompt's wall time from ~100 s
to ~49 s. The 20 tok/s decode target is not met on this checkpoint for the
roofline reason above; the prefill target moved from 50 to 100 tok/s on this
checkpoint and is met in the re-run below.

### Four-interface re-run (2026-12-21 evening, after prefill optimization)

Re-run with an empty prefix-cache directory (`--backend metal --jev`,
temperature 0; every text carries a unique marker to avoid prefix hits; same
media):

| interface | text | image | video |
|---|---|---|---|
| chat/completions | 177-token prompt, "已在 `output` 目录下创建单 H5 页面" (24 output tokens, 5.98 s wall) | 1464 tokens, 67.5 s (28 output tokens), "图中是一个穿着米色露胸连衣裙、微笑看向镜头的长发女子。" | 1539 tokens, 55.0 s, "视频里是一只白鹳（鹳）骑着自行车在路上奔跑跳跃。" |
| messages | 166 tokens, "秋风起兮叶飘零，霜染枫林醉晚晴。" | 1464 tokens, same answer as chat | 1539 tokens, same answer as chat |
| responses | 166 tokens, same poem as messages | 1464 tokens, same answer | 1539 tokens, same answer |
| systemone | 279 tokens, kind → `html`, p=0.730 | 1565 tokens, subject=woman, p=0.705 (one prefill per question, no decode) | 1610 tokens, noul=0.864 (animal riding a bicycle) |

The systemone endpoint needs `--jev` (`start.sh` passes it by default). Every
path returned HTTP 200 with correct media understanding; `make mgattnprobe`
verified the GPU attention against the scalar reference (max|d| ≤ 8.9e-8) and
the new MMA kernels are bit-identical to the previous kernel.

## Logging

Every line carries the wall clock and request id from the shared logger.
Prefill reports `x/y tokens (s, tok/s)` per 64-token chunk; decode reports
`step=… phase=thinking|content|tools elapsed=… tok/s` and a final split by
phase. Vision reports the attachment, frame/group counts and grid. `start.sh`
gains `muse` / `muse-glimmer` / `Muse-Glimmer-1.5-30B-Uncensored`.
