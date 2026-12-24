# Architecture — one C process, nine text/multimodal checkpoints, one Mac

<p align="center"><a href="ARCHITECTURE.md">English</a> · <a href="ARCHITECTURE.zh-CN.md">简体中文</a></p>

CWICK runs complete, never-pruned checkpoints on a single Apple Silicon Mac: GLM-5.3-flash
(≈306 GiB), DeepSeek-V4.1-Flash-1017 (≈475 GiB), MiniMax-M3.1-Flash (≈233 GiB),
Qwen3.5-9B (≈18 GiB), Qwen4-35B-A3B-FP8 (≈56 GiB), Inkling-2-Mini (≈18.18 GiB),
WeMM-Video-35BA3B (≈67.39 GiB, full BF16), NemoChonk-Nano-95B-A7B-Uncensored
(≈59 GiB, MXFP4 experts streamed) and Muse-Glimmer-1.5-30B-Uncensored
(≈55.46 GiB, full BF16) — one binary, no helper processes, no runtime
conversion step. The image,
video, music and realtime pipelines share the same process and resident slot. This document
maps each C component to the part of the model it implements, and says which parts are
shared and which belong to one backend.

## One-process design

`main.c` owns the CLI, `server.c` owns the HTTP surface, `engine.c` owns the shared
request path and GLM forward path (render → prefill → decode → stream), `hub.c` owns the
model library and `webui.c` serves the console. Family-specific engines implement the same
prefill/decode contract. There are no internal HTTP calls and no helper process per token:
a request entering `/v1/chat/completions` reaches the weights without leaving the address
space.

## Model contract

`model.c` reads inert JSON, validates every performance-critical dimension, and fails
closed before opening any weight payload. The quality guards hold for all nine
text/multimodal checkpoints:

- `tie_word_embeddings` must be false;
- `num_experts_per_token` is used exactly as the model defines it (top-k is never
  reduced) and every expert must be present in the corpus;
- a missing shard is a refusal to start, not a smaller model;
- dtype and block sizes are validated per backend rather than assumed: the nine
  checkpoints do not share a quantization scheme.

## Backends

A checkpoint is dispatched by family once, at load time; the request path then calls the
same two entry points (`prefill`, `decode`) on whichever backend is resident.

| family | files | weights | attention |
|---|---|---|---|
| GLM-5.3-flash | `spine.c` `attention.c` `moe.c` | FP8-E4M3 + per-128×128 F32 `weight_scale_inv` | MLA + DeltaNet (KDA), DSA pools |
| DeepSeek-V4.1 | `ds_model.c` `ds_quant.c` `ds_ops.c` `ds_engine.c` `ds_prompt.c` | FP4-E2M1 experts + E8M0, FP8 attention + block scale | compressed MLA with an indexer |
| MiniMax-M3.1 | `mm_model.c` `mm_engine.c` `mm_prompt.c` (+ `mm.h`) | NVFP4 experts, FP8 dense | bf16 GQA, 4 KV heads |
| Qwen3.5-9B | `q35_model.c` `q35_engine.c` `q35_prompt.c` `q35_gpu.c` `q35_gpu.m` `q35_shader.c` | dense BF16 | 24 Gated DeltaNet + 8 GQA |
| Qwen4-35B-A3B-FP8 | `q4_model.c` `q4_forward.c` `q4_engine.c` `q4_gpu.c` `q4_gpu.m` `q4_gpu_shader.c` (+ `q4.h`) | native FP8-E4M3 routed experts (128×128 block scales, dequantized on the fly) + BF16 dense, four-stream hyper-connections, PLE n-gram + shared Qwen-ViT tower | 30 Gated DeltaNet + 10 full attention, 256 experts top-8; GPU decode as one command buffer |
| Inkling-2-Mini | `ik.c` `ik_engine.c` `ik_prompt.c` `ik_vision.c` (+ `ik.h`) | packed NVFP4/MXFP8 experts + vision tower | looped attention + vision |
| WeMM-Video-35BA3B | `wemm_model.c` `wemm_engine.c` `wemm_prompt.c` `wemm_media.c` `wemm_vision.c` `wemm_audio.c` `wemm_decode.m` (+ `wemm*.h`) | full BF16, ≈67.39 GiB | 30 Gated DeltaNet + 10 GQA; 256 experts, top-8 |
| NemoChonk-Nano-95B-A7B-Uncensored | `nc_model.c` `nc_forward.c` `nc_engine.c` `nc_vision.c` `nc_prompt.c` `nc_tok.c` (+ `nc*.h`) | MXFP4 experts decoded natively on NEON, BF16 elsewhere; streamed from SSD | Mistral-style 95B-A7B, 256 experts, 8 DSA layers; vision tower |
| Muse-Glimmer-1.5-30B-Uncensored | `mg_model.c` `mg_vision.c` `mg_prompt.c` `mg_engine.c` (+ `mg.h`), Metal kernels in `q35_shader.c` / `q35_gpu.m` | dense BF16, ≈55.46 GiB, resident and wired | 52 layers: 3 sliding-window + 1 full NoPE layer, 32 Q / 2 KV heads; 50-layer ViT-G/14; whole-step Metal decode |

`pfx.c`, `stream.c`, `sample.c`, `tokenizer.c`, `tools.c` and the server are shared by all
nine; the loader, precision handling, prompt template and kernels are family-specific.
Qwen4's chat template is its own (`encode_q4()`, selected via `wemm_prompt_opts.q4`); it is
not interchangeable with Qwen3.5's, and its prefix snapshot is written grouped by state
kind rather than by layer order (DECISIONS §179/§183). Its decode path encodes all 40
layers plus both attention kinds, the MoE and the output head into a single Metal command
buffer; all layer norms share one resident buffer so none goes stale between buffers (§194).
Exactly one checkpoint or generation/speech pipeline is resident at a time; a validated
switch releases the previous engine and its state before loading the replacement.

## WeMM-Video-35BA3B

The WeMM backend wraps a Qwen3.5-MoE text backbone and two media towers in one resident
engine. The published checkpoint is ≈67.39 GiB across 17 safetensors shards, with BF16
matrices and no quantization or expert pruning. Its text backbone has 40 layers: 30 Gated
DeltaNet layers and 10 full GQA layers, with 256 routed experts and top-8 routing. The
vision tower is a 27-layer non-causal ViT with a four-patch merger. The audio tower is a
32-layer Whisper encoder followed by a two-layer Q-Former.

`wemm_model.c` validates the outer `wemm_qwen3_5_moe` / inner Qwen3.5-MoE configuration,
maps every shard, binds text/media tensors and implements BF16 projections, DeltaNet, GQA
and sparse MoE. `wemm_engine.c` owns prefill/decode state and the media-prefill entry
points. The default memory ceiling is 80% of RAM with no-swap active: the complete
checkpoint, recurrent/KV state, scratch and host reserve are budgeted together. When they
fit, all text and media weights are faulted in and wired; otherwise the full checkpoint
stays mapped for SSD demand paging rather than dropping experts. `start.sh wemm` selects
a 131072-token context and the Metal backend.

`wemm_prompt.c` renders the checkpoint's chat/tool template. In content order, each image,
audio or video part becomes `<|image_pad|>`, `<|audio_pad|>` or `<|video_pad|>`.
`wemm_media.c` parses the matching attachments, decodes and preprocesses them, runs the
ViT or Whisper/Q-Former tower, and replaces each placeholder with its expanded token
sequence and embeddings. Video is sampled into 4–128 frames; when an audio track is
present, its embeddings are interleaved with the visual embeddings by timestamp. Text uses
ordinary sequential positions; image/video tokens receive temporal, height and width MRoPE
positions, while audio uses sequential positions. The expanded embeddings are located by
exact token spans and substituted inside `wemm_model_forward_media`, so text and media
reach the same 40-layer forward pass in request order.

`wemm_decode.m` uses native ImageIO for images, AVFoundation's AVAssetImageGenerator with
VideoToolbox for bounded video-frame extraction, and AVFoundation's AVAssetReader with
AudioToolbox conversion to mono 16 kHz float PCM for the audio tower. Decode budgets bound input bytes, frames, pixels and
audio duration. Remote media URLs are never fetched; all API attachments are inline
base64 or base64 data URLs. Chat Completions, Responses, Messages and System One all feed
this same ordered media path; their wire shapes are documented in [SERVER.md](SERVER.md).

## Muse-Glimmer-1.5-30B-Uncensored

Muse is the dense counterpart of the MoE backends: 52 text layers, hidden 6656, 32
query heads and 2 KV heads, no experts, ≈55.46 GiB of BF16 weights that fit inside the
80% ceiling and stay wired. The attention mix is three sliding-window layers (2048
keys) followed by one full-attention layer with rotation disabled; Q/K are
RMS-normalised per head (Q then scaled by 3.87), the attention output is gated by
`sigmoid(gate_proj(x))`, decoder norms are centred (`x * (1 + w)`) and the logits are
tanh-softcapped at 20. Decode is one Metal command buffer over all 52 layers plus the
LM head (`mg_gdec`), which sustains ≈90% of the memory bus; `CWICK_MG_GDEC=0` selects
the CPU reference.

`mg_vision.c` runs a 50-layer ViT-G/14 (hidden 1536, patch 14, temporal pair 2, 2×2
pixel shuffle), then the 6144→4096→6656 adapter. `mg_prompt.c` renders the
checkpoint's own `to=ROLE` record template instead of a `<think>` marker: `to=self`
records are reasoning, `to=user`/`to=commentary` are content, any other recipient is a
tool call, and `<|eom|>`/`<|eot|>`/`<|start|>` are framing. `muse_stream_segment` in
`server.c` is the only consumer of that grammar; it also holds an incomplete UTF-8
tail across deltas (byte-level BPE splits a CJK character into two tokens) and skips a
leading close record, so every delta is valid JSON text and thinking off still streams
per token. Numbers and the regression test are in [MUSE.md](MUSE.md).

## Weight spine (the GLM path)

`spine.c` memory-maps the checkpoint:

```
config.json
resident/tensors/<name>.bin        BF16 dense spine (row-major [out,in])
resident/experts/expert-L-E.bin     one canonical raw file per layer/expert
resident-int8/tensors/<name>.i8     optional int8 data (+ .s fp16 scales)
```

Per-layer dense tensors: input norm, attention-residual norm/proj, post-attention norm,
MLP-residual norm/proj, and either the KDA set (`A_log`, `dt_bias`, q/k/v conv1d,
`o_norm`, q/k/v/g/fa/fb/b projections, `o_proj`) or the MLA set (`q_a/q_b`, `kv_a/kv_b`,
norms, `g_proj`, `o_proj`), then the dense MLP (layer 0) or the MoE spine (gate +
correction bias + routed down/up/norm + shared gate/up/down). The expert corpus is
checked for completeness at open — a missing expert fails closed (never-pruned rule).

The other five backends map the published safetensors shards directly and keep the same
split where experts exist: everything read on every token stays resident, routed experts
stream or remain demand-paged under the backend's memory policy.

## Compute

`tensor.c` implements:

- fp32 GEMMs through Accelerate (`cblas_sgemm`), with BF16 / row-int8 weights
  dequantized into an execution arena.
- RMSNorm, softmax and SiTU with a fixed operation order:
  `situ(g,u) = tanh(g/beta)*beta*sigmoid(g) * tanh(u/linear_beta)*linear_beta`,
  `rms_norm = w * x / sqrt(mean(x^2)+eps)`.
- A NEON MXFP4 expert GEMV kernel for the routed-expert path: packed e2m1 nibbles +
  e8m0 scales, a 256-row scale LUT folded into fp32 top-16 halves, `vzip` interleave
  into element order, and `vqtbl1q_u8` + `vshll` reconstruction. A scalar reference is
  kept for the unit test, which cross-checks both paths.

Per backend, on top of that:

- **Metal** (`metal.c`, `metal_shader.c`, `metal_objc.m`): the zero-copy arena. Expert
  blobs and batched projections are bound to a dispatch without a copy; the arena is
  released with `munmap` on a model switch. GLM and DeepSeek use it; MiniMax measured
  slower at these shapes and stays on the NEON pool.
- **DeepSeek**: fp4 grouped GEMM (4 activations per pass, 2 vector accumulators each),
  fp8 dense GEMM tiled 4 rows × 4 activations, and a local e4m3→f32 table because the
  conversion helper's `build_luts` branch dominates a hot loop.
- **MiniMax**: the same shape of kernels over NVFP4 (block scale is a *divisor*) and fp8
  with per-row per-32 `U8(e8m0)` scales; everything runs a chunk at a time, never one
  token at a time — a 302-token prompt as 34,428 single-row GEMVs measured 67 GMAC/s
  against 228 GMAC/s for the chunked form.
- **WeMM**: BF16 projection batches use the Metal BF16 path when available, with Accelerate
  BF16 GEMM/GEMV as the CPU path; selected experts are grouped by token count for prefill
  and projected together for decode. The ViT, Whisper and Q-Former run on the CPU.

## Attention

`attention.c` implements the GLM kernels; the other five backends have their own files
with the same interface.

- **MLA**: latent query (`q_a` + norm + `q_b`), latent KV (`kv_a_with_mqa` + norm +
  `kv_b`), RoPE on the rope slice, full attention over the KV cache
  (`scale = 1/sqrt(qk_nope+qk_rope)`), output gate (`sigmoid(g_proj)`), then `o_proj`.
  GQA maps q-heads to kv-heads.
- **KDA**: short convolution (4 taps, SiLU, three per-channel states), L2 normalized
  query/key (query additionally `/sqrt(head_dim)`), gated decay
  `gate_lower_bound * sigmoid(exp(A_log) * (gate_raw + dt_bias))`, the beta-scaled delta
  rule, per-head RMSNorm with `o_norm`, output gate, `o_proj`.
- **DeepSeek**: compressed KV plus an indexer that selects which positions the sparse
  attention reads; the indexer pools are per-request state and are snapshotted, not
  recomputed.
- **MiniMax**: bf16 GQA with 4 KV heads, RoPE applied only to the first 64 dimensions of
  each head, and `(1 + w)` norm weights (gemma-style) — a detail that silently yields the
  wrong scale if borrowed from another backend.
- **WeMM**: Gated DeltaNet on 30 layers and full GQA on 10. GQA uses interleaved
  multimodal RoPE (MRoPE) with temporal/height/width positions for image and video tokens;
  ordinary text and audio positions advance sequentially.

Prefill attention is the same math over a block of positions; the NEON inner loop is
what turned 398 ms/token into 30 ms/token on MiniMax, and it is the reason a long prompt
is bandwidth-bound rather than compute-bound.

## MoE

`moe.c` implements the GLM router and expert math:

```
logits = gate(hidden)                    # [E]
scores = sigmoid(logits)
choice = scores + gate.e_score_correction_bias
top-k ids                                # num_experts_per_token, never reduced
weights = scores[ids] / (sum + 1e-20)    # moe_renormalize, routed_scaling_factor
routed_in = routed_down(hidden)          # [RH]
per expert: gate=w1(x), up=w3(x), h=situ(gate,up), y=w2(h), scaled by weight
out = routed_up(rms_norm(sum, routed_norm)) + shared_down(situ(shared_gate,
      shared_up))
```

Experts are loaded and combined in authoritative top-k order. On a prefill the selected
experts of a whole block are batched into one GEMM per expert; on a decode step they are
one GEMV each. That difference — block GEMM versus per-token GEMV — is worth up to 5×
and is the first thing to check when a prefill looks slow.

WeMM has its own sparse MoE in `wemm_model.c`: a softmax router selects and renormalizes
the checkpoint's top-8 of 256 experts, then adds the sigmoid-gated shared expert. Prefill
groups each active expert's selected tokens into one set of BF16 projections; decode runs
the selected expert projections for one position. No expert is omitted and top-8 is never
reduced to fit memory.

## Layer tape and decode

`engine.c` implements the per-token forward tape for the GLM path; `ds_engine.c` and
`mm_engine.c` are the same tape with their own norms, attention and quantized MLPs.
Qwen3.5, Inkling and WeMM have their own forward tapes and state.

```
# per layer
attn_in = residual_combine(hidden, anchors, self_attn_res_norm * res_proj)
if layer % attn_res_block_size == 0: anchors.append(hidden); prefix = attn_out
else prefix = hidden + attn_out
normalized = rms_norm(attn_in, input_layernorm)
attn_out = attention(normalized)                    # MLA or KDA
mixed = residual_combine(prefix, anchors, mlp_res_norm * res_proj)
post = rms_norm(mixed, post_attention_layernorm)
mlp_out = dense_mlp(post) or moe(post)
hidden = prefix + mlp_out

# tail
mixed = residual_combine(hidden, anchors, output_attn_res_norm * res_proj)
logits = lm_head(rms_norm(mixed, final_norm))
```

The residual-anchor bank is per-token state (block residual): each token independently
accumulates its boundary-layer pre-attention rows. Decode samples from the last row's
logits (`t<=0` goes through argmax, which is what makes a run reproducible); prefill
advances in blocks — GLM sizes the block from its activation budget, DeepSeek and MiniMax
use `MM_CHUNK` / `DS_CHUNK` = 1024 — because the expert read is a per-block cost and a
tail block costs what a full one does.

## Server

`server.c` implements the OpenAI surface and its Anthropic sibling: `/v1/models`,
`/v1/models/switch`, `/v1/completions`, `/v1/chat/completions`, `/v1/responses`,
`/v1/messages` (+ `/models` aliases), SSE streaming (begin chunk → content deltas →
tool-call deltas → finish frame → optional usage frame → `data: [DONE]` for chat;
named events with no sentinel for the other two), and fail-closed 400s for anything not
honored exactly. Responses and Messages are adapters, not second pipelines: Responses
`input` items and Anthropic content blocks are translated into the same conversation the
chat validator produces, and only the envelope (`responses_body` / `resp_stream_*`,
`messages_body` / `msg_stream_*`) differs. WeMM preserves text/media content-part order
through all three adapters. System One is a separate readout path over the resident engine.
One generation at
a time, in arrival order: the slot is single because two answers would halve each other's
bandwidth. Everything else — `/v1/metrics`, `/v1/models`, `/v1/config`, the log stream,
`/v1/hub/*`, the console — is answered while the slot is busy, which is what makes a
30-minute prefill watchable. A model switch or a shutdown answers 503 with `Retry-After`;
a queued client that disconnected is dropped before it costs a prefill. See
[SERVER.md](SERVER.md).

`metrics.c` publishes the same state under vLLM-compatible names; `auth.c` holds the
single-user session and named API keys (hash only); `logcap.c` keeps the ring that
`/v1/logs` and `/v1/logs/stream` serve.

Observability and lifecycle are part of the contract, not an afterthought:

- `log.c` — one line-atomic logger to stdout with `--verbose` (per-request and per-step
  detail) and `--trace` (prompts, outputs, tool calls) levels, every line carrying a
  wall-clock time and, once a request is in flight, its id;
- `main.c` — `sigaction` handlers without `SA_RESTART` plus a self-pipe, so a Ctrl+C
  breaks `poll()`/generation instead of waiting for the next request;
- `mem.c` — the load-time memory plan; `stream.c` — the trimmable expert pin set and the
  cooling valve that keeps the process under it.

## Decision endpoint

`jev.c` is the second way to use the resident model: instead of asking it to write, it
renders a decision prompt, prefills it, and reads the distribution at the answer
position over the option letters. No token is generated, so the whole latency is prefill.

Four parts, and each is per family rather than global:

- **grammar** — GLM and DeepSeek get the turn with the thinking block already closed
  (`glm-chat-closed`, `deepseek-chat-closed`), MiniMax its plain chat turn, Qwen3.5 its
  non-thinking turn, Inkling its image-aware turn, WeMM its `wemm-chat-closed` turn, and
  Muse its `muse-glimmer-chat-closed` record turn;
- **readout** — the letters are resolved against the resident tokenizer (26/26 on the
  original three shipped checkpoints), which is why switching models also switches the
  interface;
- **resume** — all questions of a request share the `system` + `<state>` turn, so the
  endpoint can prefill the longest common *token* prefix once and resume each question
  from there through `cwick_engine_prefill_logits_at()`. That resume is exact only where
  the cross-token state is addressed by position: MiniMax yes, GLM and DeepSeek no
  (`|dp|` 0.41 / 0.56, answers change), so those two pay one full prefill per question.
  Media-bearing requests also pay one full prefill per question;
- **media** — Inkling and Muse accept ordered `images` (Muse also takes `videos`);
  WeMM accepts ordered top-level `images`, `audios` and `videos`. WeMM decodes and embeds the attachments once per request, expands
  each question's prompt with the resulting sequences and MRoPE positions, resets engine
  state, and performs one full media-aware prefill per question. No token is decoded.
  The measurements for text prefix reuse are in [DECISIONS.md](DECISIONS.md) §44.

## Console and model library

`webui.c` serves a single page compiled into the binary (`src/webui_embed.c`, generated
from `web/` by `tools/embed_web`, never hand-edited), so `--web` needs no assets on disk
and no second process. Five tabs: chat over `/v1/chat/completions`, the app market, the
model library, the process's own stdout/stderr, and settings — which carries the live
metrics, the trend charts, a Prometheus series browser, the resident-model switch and
read-only config. The chat composer speaks Chat Completions, Responses, Messages and
System One. It accepts multiple local image, audio and video attachments, shows previews,
allows removal before sending, and replays ordered attachments from history. Every request
is same-origin; there is no outbound endpoint to point the console at.

`hub.c` backs the library: `./models/<owner>/<name>/`, a server-side job table with
pause/resume/retry/cancel, `.incomplete` files resumed with a `Range` request, 64-bit
sizes throughout, and a read-only catalog search. Its five endpoints answer before the
generation slot, so a 400 GiB download never blocks a chat request.

App5 (`apps/music/`) is an H5 client over the shared resident slot. WeMM expands a topic or
analyzes uploaded reference audio into a duration-aware Structured Caption and, in vocal
mode, original lyrics. The selected MiniMax-Music3, YuE2-3B or ACE-Music-V1-Flash backend
then generates the track through `/v1/generate`. Because the resident slot is single, the
app switches models explicitly between captioning, generation and review. YuE2 vocal jobs
carry explicit ABC; instrumental jobs use `cot:"off"`. ACE jobs are text-to-music only
(cover and reference-audio requests are refused). After generation it switches back to
WeMM: System One reads clean, coherent and pleasant probabilities from the generated
audio, and vocal jobs also require audible-vocal presence. A chat request supplies a
written quality summary and correction suggestion. Review failure leaves the generated
artifact available; applying a suggestion updates the caption but requires a manual new
submission.

The ACE-Music-V1-Flash pipeline is split into `ace_lm.c` (looped Qwen3.5-2B language
model: a plan stage then music tokens at 25 per second, with the checkpoint's per-stage
sampling), `ace_dit.c` (three 24-layer text/audio/refiner towers, 18 refiner tensors on
layers 18–23 and a flow solver integrating the Euler ODE) and `ace_decoder.c` (folded
2×2/3×3 upsampling convolutions, a centred 4096/480 STFT head and inverse STFT to 48 kHz
stereo). `music.c` orchestrates the stages, maps them to `/v1/generate` phases (`load` /
`plan` / `global_lm` / `tokenize` / `flow` / `vocoder` / `wav`) and reports per-stage
timing. Weights stay BF16; the DiT is wired resident while the LM, text encoders and
decoder stay mapped.

The YuE2 pipeline is split into `yue2_text.m` (tokenizer, phase masks and request-local
sampling), `yue2_model.c` (28-layer MoT with separate AR/NAR branches and midpoint flow
matching) and `yue2_vae.c` (FP32 Oobleck decoder). `yue2.c` owns the stage orchestration,
exact-duration crop and WAV delivery. The parent checkpoint remains BF16; activations and
the companion decoder remain FP32. AR and NAR use separate caches, and each acoustic chunk
prefills a fresh AR cache before bidirectional NAR attention. NAR follows the release
chunk-size formula; its FP32 attention uses contiguous Accelerate K/V rows and parallel
softmax rows. Each requested song is generated in one semantic pass and one acoustic
pass; the adapter never concatenates separately generated segments. Long vocals use
melody-mode automatic score planning and reject an early native end instead of forcing
tokens past EOS. Seed and step count stay fixed, with no noise reduction, limiting or normalization.

## Tools (checkpoint protocol, not an invented one)

`tools.c` renders OpenAI tool declarations into the block GLM-5.3 itself was trained
with — copied verbatim from `zai-org/GLM-5.3-Flash/chat_template.jinja` (`<tools>` + one
JSON line per function, plus the `<tool_call><arg_key>/<arg_value>` instruction) — and
parses the model's answer back out. DeepSeek, MiniMax and WeMM have their own renderers in
`ds_prompt.c` / `mm_prompt.c` / `wemm_prompt.c`. Decoding is never constrained, so malformed
output is refused rather than forwarded.

## What is intentionally not in this framework

- **No multi-request batched prefill.** A single request uses chunked CPU GEMMs and, on
  backends where it wins, Metal projection batches. Separate requests are never combined
  into one forward pass.
- **No parallel tokenization.** One tokenizer, one request at a time.
- **No draft-model speculation on the default path.** Block verification exists
  (`MM_SPEC`) and is exact with respect to its own block arithmetic, but at n=8 a chunk
  GEMM can flip a near-tie in the argmax, and a block of 8 streams ~2× the expert bytes
  of one step — see [DECISIONS.md](DECISIONS.md) §28. It is off by default.

What is in place is the full math, the full storage contract, the full server contract,
and the Apple Silicon compute path (Accelerate + NEON + Metal). The verification suite
proves the pipeline on tiny synthetic checkpoints that exercise every layer kind.
