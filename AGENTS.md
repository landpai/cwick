# CWICK — development handoff

<p align="center"><a href="AGENTS.md">English</a> · <a href="AGENTS.zh-CN.md">简体中文</a></p>

This document is for an AI agent or a developer who has **just cloned this repo on a new
machine** and needs to understand the current state before touching anything. The
user-facing guide is [README.md](./README.md); the Chinese version of this file is
[AGENTS.zh-CN.md](./AGENTS.zh-CN.md).
Deep documentation lives in `docs/`, where every page has an English `X.md` and a Chinese
`X.zh-CN.md` that switch to each other on their third line.

## 1. What this is

CWICK implements **sixteen checkpoints** on Apple Silicon Macs: ten text/multimodal models
(GLM-5.3-flash, DeepSeek-V4.1-Flash-1017, MiniMax-M3.1-Flash, Qwen3.5-9B,
Qwen4-35B-A3B-FP8, Inkling-2-Mini, WeMM-Video-35BA3B,
NemoChonk-Nano-95B-A7B-Uncensored, Muse-Glimmer-1.5-30B-Uncensored and miniMind-3o-moe) and six generation/speech pipelines
(MiniMax-H3-Image, MiniMax-H3, MiniMax-Music3, YuE2-3B, ACE-Music-V1-Flash and
Sophon-Realtime-32B-Tag). One C
binary reads its checkpoints without runtime conversion or pruning, with an
OpenAI-compatible server, a single-page console, a model library and five H5 apps.
The large text models keep their weights on the SSD and stream them; the dense and
smaller multimodal models are resident.

**One model is resident at a time across all sixteen checkpoints.** Text/multimodal
checkpoints run whole: no pruning, no reduced top-k and no lowered precision. The
resident model is reachable through the OpenAI-compatible APIs and, with `--jev`,
`POST /v1/systemone`, which reads a typed decision from one prefill's distribution
without decoding. Image, video, music and speech pipelines use the same resident slot
and release the previous model before loading.

Measured decode for GLM / DeepSeek / MiniMax is 3.63 / 2.78 / 1.48 tok/s
(`--backend metal`, full API request). Qwen4's GPU single-step path measured
34.34–34.97 tok/s over 800 tokens and 33.93 over 8000, with 838-token prefill at
105.4 tok/s at the application boundary. Muse-Glimmer keeps its 30B dense BF16
checkpoint resident and measures ~65–84 tok/s text prefill and ~6.8 tok/s steady decode
(≈90% of the 400 GB/s bus). WeMM and the other current measurements are
recorded in `docs/PERF.md`; the WeMM figures are summarized in §3. NemoChonk-Nano streams
its MXFP4 experts: on `--backend metal` it measures ~10–12 tok/s decode and ~34–45 tok/s
prefill (a 490-token prompt in ≈13.6 s), with the CPU MXFP4 expert decode as the wall
(`docs/NEMOCHONK*.md`).

## 2. Hard constraints (read before you touch anything — these are not suggestions)

- **C only.** C11 plus nine Objective-C files (`src/metal_objc.m`, `src/q35_gpu.m`,
  `src/q4_gpu.m`, `src/h3_gpu.m`, `src/h3v_gpu.m`, `src/h3v_mp4.m`, `src/wemm_decode.m`,
  `src/yue2_text.m` and `src/qr.m`)
  for Metal bridges, native media decode and QR codes. They link only macOS system
  frameworks (Accelerate / Metal / Foundation / CoreImage / ImageIO / CoreGraphics /
  CoreVideo / CoreMedia / VideoToolbox / AudioToolbox / AVFoundation) and system
  `sqlite3` / `libcurl` (`Makefile:15-19`). No third-party libraries, no Python, no
  runtime weight-conversion step; Music3 uses its prepared checkpoint layout. One-off
  verification tools are plain C too (`tools/*.c`); shell only drives the compiler and
  the runs.
- **Sixteen checkpoint paths**: ten text/multimodal backends and six generation/speech
  pipelines share the process, sampler and server. Exactly one checkpoint or pipeline
  is resident; switching releases the old one before loading the new one. Each has its
  own loader, forward path and prompt or request contract. Adding one is another entry,
  not a rewrite of the existing paths.
  - GLM-5.3-flash: `spine.c` (resident weights, memory plan), `engine.c` (request →
    prefill/decode), `attention.c` (MLA/GQA/DeltaNet), `moe.c` (routing + expert GEMV/GEMM);
  - DeepSeek-V4.1: `ds_model.c` / `ds_engine.c` / `ds_ops.c` / `ds_quant.c` / `ds_prompt.c`;
  - MiniMax-M3.1: `mm_model.c` / `mm_engine.c` / `mm_prompt.c` (+ `mm.h`);
  - Qwen3.5: `q35_model.c` / `q35_engine.c` / `q35_prompt.c` (+ `q35.h`), and the GPU
    decode step in `q35_gpu.c` / `q35_gpu.m` / `q35_shader.c`. Dense BF16 with a
    Gated DeltaNet on 24 of its 32 layers, so it streams nothing and needs no expert cache.
    It is small enough to be held whole: `q35_model_open` faults all
    17.98 GiB in and wires it (plus the KV/DeltaNet state) when the size policy allows, and
    its prefill is parallel over value heads (delta rule) — 58% of prefill on one core
    before it was split. Attention is **two GEMMs** (score and output) through Accelerate,
    with the causal mask written into the rectangle as -1e30 so the softmax argument is
    unchanged; hand-written tiles ran at 22 GMAC/s against cblas's 750 at the same shape
    (`tools/attnbench`). Decode is a separate path (`dec_scores`/`dec_out`): one position,
    sixteen heads, so the code walks K/V rows and lets each 4 KiB row serve sixteen dots —
    a per-head matrix-vector call reads 1 KiB out of every 4 KiB and runs at 13 GB/s. The prefix
    cache carries this backend's state as `kind = 3` (`q35_prefix_pack`/`_apply`), and a
    capture is only useful if it stops where the *next* turn stops agreeing — the last
    8 tokens are searched for a thinking marker for exactly that reason. `CWICK_Q35_PROF=1`
    prints the per-block split. Two norm conventions live in that checkpoint: plain RMSNorm
    uses `1 + w`, the gated one inside the DeltaNet uses `w`. RoPE is `rotate_half`, not
    adjacent pairs, and `q_proj` interleaves `q | gate` per head. All three are documented
    in DECISIONS §51 because all three are silent when wrong; residency and the parallel
    phases are §52, the GEMM rewrite and the f32 cache §54. Decode takes the GPU as one
    command buffer (§61). Speculative verify is `CWICK_Q35_VERIFY=k` (k consecutive
    positions, one weight pass, no drafter — timings are real, text is not) and
    `CWICK_Q35_SPEC=k` (k drafts then a k+1-row verify; k drafts, not k rows — `SPEC=1` is
    one draft and a two-row pass). The drafter is the checkpoint's own MTP block when
    `model-mtp.safetensors` is present, prompt lookup otherwise; `CWICK_Q35_MTP=0` forces
    lookup. It loses in every shape measured — 20.21 tok/s against 20.66 — so it is off by
    default and §64 has the numbers. Its knobs: `CWICK_Q35_MTP_FULL=1` projects a draft
    through all 2.03 GiB of vocabulary instead of the candidate slice (acceptance 0.356
    against 0.168 on prose, for 5.5 ms), `CWICK_Q35_CAND=n` sizes that slice (default
    4096), `CWICK_Q35_MTP_WIN=n` sizes the block's own KV window (default 512 rows, 4 MiB),
    `CWICK_Q35_MTP_POSTNORM=0` feeds the fusion the residual stream instead of the
    final-normed hidden, `CWICK_Q35_MTP_SWAP=1` inverts the fusion order (which zeroes
    acceptance, so leave it), and `CWICK_Q35_MTP_NOATTN=1` closes the block's attention
    half for an ablation, `CWICK_Q35_CAND_T=f` / `CWICK_Q35_CAND_LCAP=n` set how
    much of the shortlist comes from the previous step's logits (DECISIONS §65),
    `CWICK_Q35_ROWFUSE=0` puts the k-row pass back to one dispatch per row for
    the row-local kernels, and `CWICK_Q35_GEMVN_RW=n` sweeps the k-row GEMV's
    simdgroups per threadgroup (measured flat, §65). `CWICK_Q35_GPU_CHECK=1` compares every row of a k-row pass against the
    same GPU path run one row at a time and must print `0.00000`; `CWICK_Q35_GEMVN_RP=1|2`
    forces the verify kernel's rows-per-simdgroup for a same-session A/B, since the baseline
    drifts up to 20% between sessions. `CWICK_Q35_SPEC_POISON=i` deliberately corrupts draft
    i to exercise the partial-accept path. The verify kernel reads activations straight from
    device memory and runs 128-thread groups; it is ablative-measured by `tools/q35gemab`
    (`ABL=0..3`, `MODE`, `PF`, `RPF`, `TH`, `NSGV`), which is how its marginal row was traced
    to activation traffic rather than arithmetic. §62 is the verify and the drafter, §63 the
    per-row cost of the kernel that does it.
  - Qwen4-35B-A3B-FP8: `q4_model.c` / `q4_forward.c` / `q4_engine.c` (+ `q4.h` /
    `q4_engine.h`) and the GPU single-step path in `q4_gpu.c` / `q4_gpu.m` /
    `q4_gpu_shader.c`. A native FP8 MoE checkpoint: 40 layers mixing 30 Gated
    DeltaNet recurrent layers with 10 full-attention layers, 256 experts top-8 with
    FP8-E4M3 experts (128×128 block scales) dequantized on the fly into f32 and BF16
    dense projections — nothing pruned, nothing requantized into a wider copy. The
    residual is a four-stream hyper-connection (`hc_count=4`, lowrank 256) and the
    second layer carries an n-gram (PLE) embedding whose history hash is host state.
    It reuses the same Qwen-ViT tower as WeMM for text/image/video input. Three details
    are silent when wrong and are pinned in DECISIONS: the checkpoint ships its own
    chat template through `encode_q4()` (tool markers 248058/248059, a distinct
    system-before-tools order, no padding newline in `<think>` — reusing the Qwen3.5
    template garbles the output, §179); the prefix snapshot `q4_prefix_pack` must be
    written grouped (all recurrent ssm/conv first, then all full-attention K/V, then
    the PLE ring) with `PFX_VERSION = 2` (§183/§184); and the small per-layer norm
    weights must not be rebound one buffer at a time — they go stale across command
    buffers and read back as zero, so all 40 layers' norms live in one resident
    `G.buf_normall` (~1.25 MiB, §194). Its `--context` ceiling is 262144. Decode runs
    as one Metal command buffer with a serial encoder and zero-copy activations;
    `CWICK_Q4_GPU_STEP=0` falls back to the CPU pool, `CWICK_Q4_GPU_CHECK=1` compares
    both, `CWICK_Q4_GPU_TIME=1` prints GPU time (§194/§196).
  - Inkling-2-Mini: `ik.c` / `ik_engine.c` / `ik_prompt.c` / `ik_vision.c` (+ `ik.h`).
    The complete 24-layer, three-pass loop model and its vision tower are resident and
    wired; packed NVFP4/MXFP8 experts stay resident, image prefill dequantizes active
    experts into temporary BF16 buffers, and decode uses packed Metal. Chat Completions,
    Responses and Anthropic Messages share the same text/image/tool prompt path.
  - WeMM-Video-35BA3B: `wemm_model.c` / `wemm_engine.c` / `wemm_prompt.c` /
    `wemm_media.c` / `wemm_vision.c` / `wemm_audio.c` / `wemm_decode.m` (+ `wemm*.h`).
    Full BF16 ≈67.39 GiB; 40-layer Qwen3.5-MoE (30 Gated DeltaNet + 10 GQA), 256
    experts top-8, plus ViT and Whisper/Q-Former audio towers with native video decode.
    Text/image/audio/video share one ordered prompt path through Chat Completions,
    Responses, Anthropic Messages and System One.
  - Muse-Glimmer-1.5-30B-Uncensored: `mg_model.c` / `mg_vision.c` / `mg_prompt.c` /
    `mg_engine.c` (+ `mg.h`). Dense BF16 (52 layers, 6656 wide, 32 Q / 2 KV heads,
    three sliding-window layers then one full-attention NoPE layer), centred decoder
    norms, per-head Q/K RMSNorm with Q scaled by 3.87, sigmoid output gate, tanh
    logit softcap. A 50-layer ViT-G/14 tower (1536 wide, 14px patches, temporal pair 2,
    2x2 pixel shuffle) turns images and video frames into 6656-wide rows placed at the
    `<|patch|>` / `<|video|>` placeholders of the `to=ROLE` record template. Text,
    image and video go through Chat Completions, Responses, Anthropic Messages and
    System One; the KV snapshot is prefix kind 5.
  - NemoChonk-Nano-95B-A7B-Uncensored: `nc_model.c` / `nc_forward.c` / `nc_engine.c` /
    `nc_vision.c` / `nc_prompt.c` / `nc_tok.c` (+ `nc*.h`). Mistral-style 95B-A7B MoE with
    MXFP4 experts decoded natively on NEON and BF16 elsewhere, plus a vision tower for
    text+image, so it streams the packed experts instead of holding them resident
    (`docs/NEMOCHONK*.md`). Its device GPU engine (`CWICK_NC_GPU_ENGINE`) is **opt-in and
    must stay off** in production: it owns recurrent state the chunked prefill does not
    seed, so enabling it makes image descriptions degrade and long "thinking" runs
    degenerate into numbered headings plus foreign text. `start.sh nc` must not set it.
    A DFlash2 drafter (`--drafter` / `CWICK_DRAFTER`, `src/nc_drafter.c`) and
    `CWICK_NC_SPEC` speculative decode are implemented but **opt-in and default off** (a
    plain `CWICK_NC_SPEC` is ignored unless `CWICK_NC_SPEC_EXPERIMENTAL=1` is also set):
    verification runs the batched prefill arithmetic, which is not bit-identical to the
    per-token decode path, so it is not lossless and measured ~6.4x slower on this machine
    (`docs/NEMOCHONK*.md` §9). Do not enable it in production.
  - Generation/speech: MiniMax-H3-Image (`h3*.c/.m`, `/v1/images/generations` and
    `/v1/images/edits`), MiniMax-H3 (`h3v*.c/.m`, `/v1/videos`), MiniMax-Music3
    (`music.c`, `/v1/generate`), YuE2-3B (`yue2*.c/.m`, `/v1/generate`),
    ACE-Music-V1-Flash (`ace_lm.c` / `ace_dit.c` / `ace_decoder.c` behind `music.c`,
    `/v1/generate`) and Sophon-Realtime-32B-Tag (`rt_*.c`, `/v1/realtime`). They
    occupy the same single resident slot as the nine backends.
  Supporting a new checkpoint means a new loader + any required dequantisation + a
  new prompt or request contract + new kernels. **It is not a config change.**
- **Quality rules are non-negotiable**: top-k comes from the checkpoint's own
  `num_experts_per_token`, experts are never pruned, embeddings are never tied, and a
  missing shard fails closed (better it refuses to start than quietly runs a smaller model).
- **Documentation voice**: comments and docs describe the mechanism and the measured
  number, and **never name the projects this work learned from**. This hard rule covers
  code comments, `docs/`, the README and these handoff files.
- **Docs are bilingual**: `docs/X.md` (English) + `docs/X.zh-CN.md` (Chinese), with the
  same switcher line on line 3 of both. `README.md` / `README.zh-CN.md` follow the same
  pattern, as do these two files. A new document gets both versions or none.

## 3. Current state

### ✅ Landed

- Sixteen checkpoints are wired end to end: ten text/multimodal backends (GLM, DeepSeek,
  MiniMax-M3.1, Qwen3.5-9B, Qwen4-35B-A3B-FP8, Inkling-2-Mini, WeMM-Video-35BA3B,
  NemoChonk-Nano-95B-A7B-Uncensored, Muse-Glimmer-1.5-30B-Uncensored and miniMind-3o-moe) plus MiniMax-H3-Image,
  MiniMax-H3, MiniMax-Music3, YuE2-3B, ACE-Music-V1-Flash and Sophon-Realtime-32B-Tag.
  All use `/v1/models` and the same validated switch path; only one is resident at a time. DeepSeek is bit-exact
  across the verified chain; GLM gets a structural check from `doctor` (see
  `docs/PRECISION*.md`).
- Inkling-2-Mini on Metal: full loop model + vision tower resident and wired, text and
  image understanding through Chat Completions, Responses, Anthropic Messages and
  `/v1/systemone`, streaming and buffered tool calls, tool-result replay, and Web image
  upload. Correctness anchors and full-chain timings are in `docs/PERF.md`; forward fixes
  are in §117 and the packed/image policy plus GPU-attention A/B are in §118 of
  `docs/DECISIONS.md`. GPU attention is opt-in (`CWICK_IK_GPU_ATTN=1`); the default is the
  correctness-verified CPU path.
- WeMM-Video-35BA3B is resident and wired as full BF16 ≈67.39 GiB. Its 40-layer
  Qwen3.5-MoE backbone (30 DeltaNet + 10 GQA, 256 experts top-8), ViT, Whisper/Q-Former
  audio tower and native video decoder accept text/image/audio/video through Chat
  Completions, Responses, Anthropic Messages and System One. `start.sh wemm` selects
  131072 context; GQA/DeltaNet state is ≈5.06 GiB and measured RSS is ≈73.6 GiB on the
  128 GiB machine. Attachments are inline base64/data URLs; remote URLs fail closed.
- NemoChonk-Nano-95B-A7B-Uncensored runs text+image through all four text interfaces plus
  System One (`nc_*.c`): a 95B-A7B Mistral-style MoE with native MXFP4 experts on NEON and
  BF16 elsewhere, streamed from SSD. `./start.sh nc` (8K context; the eight DSA layers keep
  an f32 K/V row of 256 values per position) wires ≈58.9 GiB with no swap and comes up in
  ≈21 s. Measured on `--backend metal`: prefill ≈34–45 tok/s (a 490-token prompt ≈13.6 s)
  and decode ≈10–12 tok/s (~9.3 GB read per token against a ~110 GB/s ceiling). The device
  GPU engine and GPU prefill GEMM are opt-in and OFF by default — they corrupt logits
  (image noise, degenerate thinking); the CPU path is the correct one. Numbers, kernel A/B
  and the Qwen4 comparison are in `docs/NEMOCHONK*.md`.
- Muse-Glimmer-1.5-30B-Uncensored is resident and wired as BF16 ≈55.46 GiB (`mg_*.c`):
  a dense 52-layer decoder (6656 wide, 32 Q / 2 KV heads, three sliding-window layers
  then one full-attention NoPE layer) plus a 50-layer ViT-G/14 tower, text+image+video
  through Chat Completions, Responses, Anthropic Messages and System One, KV snapshot
  kind 5. Measured on `--backend metal`: ≈65–84 tok/s text prefill (146 tok/s at 692
  tokens), ≈6.8 tok/s steady decode (`CWICK_MG_GDEC=0` selects the CPU path), and a
  whole-step Metal decode at ≈90% of the memory bus. Its prompt/answer framing is the
  checkpoint's own `to=ROLE` record grammar, so the server keeps a Muse segmenter
  (`muse_stream_segment`); streaming deltas hold an incomplete UTF-8 tail and skip a
  leading close record, or a CJK character arrives as `◆` and thinking-off answers
  arrive in one late delta (numbers and the regression test are in `docs/MUSE*.md`).
- miniMind-3o-moe (`mo_model.c` / `mo_vision.c` / `mo_prompt.c` / `mo_engine.c`)
  is a 0.77 GiB BF16 checkpoint: an 8-layer ChatML decoder (768 wide, 8 Q / 4 KV,
  per-head Q/K RMSNorm, 4-expert top-1 SwiGLU MoE) plus a 12-layer SigLIP2 P32-256
  tower that turns a 256×256 image into 64 patch rows. Text+image through Chat
  Completions, Responses, Anthropic Messages and System One; the whole checkpoint
  is wired resident, the text raw checkpoint is converted once to
  `model.safetensors` and SigLIP2 sits beside it. Prefill uses the Metal BF16 GEMM
  batch; a one-row decode batch is a Metal round trip per projection and measured
  slower than the CPU pool, so decode falls back to the CPU unless
  `CWICK_MO_METAL_DECODE=1`. QKV and O projections run as f32 prepacked CPU
  GEMMs (faster than the padded small-M Metal kernels), MoE batches all experts
  into two command buffers, SiLU is a vector tanh, and decode uses a dedicated
  5-worker pool. Measured on `--backend metal`: image prompt (≈100 tokens)
  prefill ≈2.2–2.6k tok/s, a 236-token System One prefill ≈3.6k tok/s, decode
  ≈465–490 tok/s; `./start.sh minimind-3o-moe`.
  On x86_64 (macOS 10.14, Intel m3-7Y32, 2 physical cores), the embedded
  shader originally failed to compile because this OS has no
  `<metal_simdgroup_matrix>` header. Matrix-unit kernels are now gated by
  `CWICK_METAL_MMA` (1 on Apple Silicon, 0 on x86_64) and 64-bit offsets use
  the `cwick_u64` alias, so `--backend metal` brings up the BF16 GEMV path on
  Intel Macs too. Same 64-token greedy decode, five alternating runs:
  CPU AVX2 130.8-133.3 tok/s (median 132.7), Metal 131.0-133.4 tok/s (median
  131.6, one 95.2 dip), output byte-identical; one outlier CPU run stalled
  83 s under host load. No speedup on the Intel integrated GPU (memory-bound
  GEMV, shared system RAM), so Metal parity is the expected result here.
  The BF16 GEMV kernel previously fell back to a scalar
  double loop. A runtime-dispatched AVX2+FMA kernel plus a 2-worker decode
  pool measured 8.08 -> 123-133 tok/s on the same 64-token greedy decode,
  with byte-identical output; CWICK_MO_DECODE_THREADS=1/2/3/5 gave
  132/133/122/81 tok/s (6-way split oversubscribes the 2-core host).
  With the sibling `siglip2-base-p32-256-ve` tower present (0.77 GiB total
  resident), an image chat request encodes 1 image in ~1.9 s (90 prompt
  tokens) and decodes at ~121 tok/s. The f32 AVX2 accumulation matches the
  scalar baseline byte-for-byte on real weights; the synthetic
  `gemm == gemv` test with uniformly random bf16 bits (values up to 3e38)
  can differ by summation order against Accelerate's sgemm on x86_64.
  The tokenizer fixes one shared pre-tokenizer bug: `\s*[\r\n]+` must stop after
  the line break, not consume the following space (`"\n thinking"` is `"\n"` then
  `" th…"`); consuming it changed the prompt and degenerated the answer.
  Its reasoning block is the HTML pair ` thinking` / `</think>` (ids 25/26), not
  GLM's ` thinking` / `</think>`: rendering or splitting on the wrong pair leaves
  every turn as reasoning with an empty `content`.
- Qwen4-35B-A3B-FP8 runs whole (native FP8 experts + BF16 dense, no pruning or
  requantisation) through all four text interfaces plus System One. Its GPU
  single-step decode — one command buffer, serial encoder, zero-copy activations —
  measured 34.34–34.97 tok/s on 800 tokens and 33.93 on 8000; application-side
  prefill reached 105.4 tok/s on 838 tokens (server long-context log 113–117).
  Three text interfaces returned byte-identical output and System One gave a typed
  decision (p=0.929). The per-layer norm buffers that went stale between command
  buffers were consolidated into one resident `G.buf_normall` (§194); the model
  residency gauge is wired (§195); both held on a fresh production instance (§196).
  `CWICK_Q4_GPU_STEP=0` falls back to the CPU pool when needed.
- WeMM representative full-chain prefill is 27.72–35.25 tok/s and decode is
  12.02–14.38 tok/s; grouped short decode is 17.30 tok/s. A 256-token prefill chunk
  reached 46.43 tok/s but was rejected for correctness and is not enabled.
- The bundled Web composer accepts multiple local images, audio and video, stores
  bounded blobs in IndexedDB, and replays them in order through Chat Completions,
  Responses and Anthropic Messages. System One accepts ordered media arrays and
  image-only choices with a question and option list.
- MiniMax-Music3, YuE2-3B, ACE-Music-V1-Flash and App5 (`apps/music/`) support instrumental
  and vocal generation. Source audio is captioned by WeMM into duration-aware Structured
  Captions before the single resident slot switches to the selected music model. App5
  defaults to ACE at 50 steps and shows live `plan` / `global_lm` / `flow` / `vocoder`
  progress, playback and download. Accepted 10 s Music3 artifacts exist for both modes;
  fixed-sample YuE2 10 s artifacts score 100 instrumental and 99 vocal (vocal presence
  0.9994). Generated audio is reviewed by a WeMM System One quality gate (clean / coherent
  / pleasant plus vocal presence, target **99**), and review suggestions can rewrite the
  caption without an automatic regeneration. Vocal jobs also require audible-vocal
  presence (≥ 0.5). The RVQ depth active-row QKV workspace bug is fixed: the residual
  stream keeps its eight-codebook stride while packed QKV/MLP workspaces use `B*n`; the
  old layout read zero V for the first six residual codebooks. Parity is hidden
  0.9999915 / logits 0.9999950.
- ACE-Music-V1-Flash (`ace_lm.c` / `ace_dit.c` / `ace_decoder.c` behind `music.c`) is a
  three-stage C port wired through `/v1/generate`: a looped Qwen3.5-2B LM (24 layers, 18
  linear-attention + 6 full-attention, loop depth 2) writes a plan and up to 4500 music
  tokens at 25 fps; two 24-layer Qwen3.5 text towers encode caption and timed lyrics; a
  24-layer DiT (three towers, 18 refiner tensors on layers 18–23, flow head) integrates
  50 Euler steps in tiled Accelerate BLAS GEMMs with per-head parallel attention; the
  decoder folds transposed convolutions into 2×2/3×3 phase kernels and inverts a
  centred 4096/480 STFT to 48 kHz stereo PCM. Weights stay BF16 and the DiT weights are
  wired resident (5.47 GiB); per-layer frame embeddings and the loop state are validated
  on load. Through App5 (`input/sample.mp3`, requested 180 s vocal, 50 steps, seed
  20260101) the accepted run generated 991.94 s (16.53 min): plan 15.18 s + global LM
  204.98 s (4120 tokens, 20.1 tok/s) + tokenize/encode 1.78 s + DiT flow 611.09 s
  (6 windows × 50 steps) + decoder 174.07 s + WAV 0.02 s. The LM ended early at
  4120/4500 tokens, so the WAV is 164.8 s (48 kHz stereo, 0 clipped samples, peak
  -1.19 dBFS); the hot-switch to WeMM took 21.8 s and the System One review scored
  **99** (clean 0.9687, coherent 0.9984, pleasant 0.9966, vocals 0.9998; 287.7 s
  wall), from 98 on the first caption (1126.06 s, 180.000 s, clean 0.9592).
- YuE2-3B (`yue2*.c/.m`) keeps BF16 MoT weights and FP32 activations/VAE, uses separate
  AR and bidirectional NAR caches, and emits exact-duration 48 kHz stereo WAV. NAR
  follows the release chunk formula and uses FP32 Accelerate attention with contiguous
  K/V rows and parallel softmax; the fixed 10 s instrumental rerun took 57.56 s and
  scored 100. The clean low-crest 180 s instrumental run took 24.57 min, produced
  zero clipped samples and scored 100. The dry 60-second vocal calibration scored
  100 with vocal presence 0.9999; its ABC helper derives BPM, key and bar count from
  the caption. Long vocal requests use one semantic and one acoustic generation pass.
  A native semantic probe ended at 684 tokens (27.4 s); forcing the remaining tokens
  to reach 180 s produced the observed late silence/crackle. Letting melody-mode CoT
  author its own score produced 4374 tokens (175.0 s) in one pass, so long vocals use
  that path and fail closed if the model ends before the requested frame count. The
  resulting single-pass 180 s vocal run took 24.81 min, had zero clipped samples and
  scored WeMM 100 with vocal presence 0.9999; its detailed review found a final hard
  cut, so outro timing remains under iteration.
  Its companion decoder resolves from `CWICK_YUE2_VAE` or `../YuE2-Vae`; all three music targets are listed by `/v1/config`
  and share the validated single-resident switch gate.
- Realtime speech (`--rt`, `Sophon-Realtime-32B-Tag`): WebSocket `/v1/realtime`,
  audio frontend + 64-layer thinker + talker/flow/HiFT, streaming PCM16 replies
  and per-turn timing, verified end to end on Metal (53 audio deltas / 10.44 s
  of non-silent speech; warm-turn prefill 2.83 s). H5 TeachMe lives at
  `/apps/teachme/`. The assistant prompt must stop at the bare
  `<|im_start|>assistant\n` — extra newlines make the first token EOS and the
  turn "complete" without audio (§82). See `docs/REALTIME.md`.
- OpenAI-compatible API: `/v1/models`, `/v1/models/<id>`, `/v1/completions`,
  `/v1/chat/completions` (SSE, `reasoning_content` separate from `content`, `tool_calls`
  generated in each checkpoint's own protocol and parsed back to the OpenAI shape).
  Streaming tool calls open as soon as the function name is written and append
  standard argument shards, including **inside** a long parameter value, so a
  one-parameter call fills in instead of landing whole at the end (§59).
  `delta.cwick_tool` remains for the bundled console. Two tool XML dialects are
  accepted (flat `<arg_key>` and nested `<function=>`), both rewritten to one
  parser (§58). The DeepSeek DSML dialect is **not** parsed yet (§59).
- Responses API (`POST /v1/responses`): `input` items (message / function_call /
  function_call_output, flat `function` tools) are translated into the chat request the
  rest of the server already validates, then answered as a `response` object or as
  `response.*` events. One adapter, not a second engine — same prompt, queue, prefix
  cache and thinking budget. No durable store: `previous_response_id` / `conversation`
  are refused by name. Code is in `server.c` (`responses_parse`, `responses_body`,
  `resp_stream_*`); tests pin the envelope, the item conversion and the refusals.
- Anthropic Messages API (`POST /v1/messages`): `system` (string or blocks), content
  blocks (`text` / `thinking` / `tool_use` / `tool_result`), flat tools with
  `input_schema`, `thinking.budget_tokens` → 思考强度, and a
  `message_start → content_block_* → message_delta → message_stop` stream with no
  `[DONE]`. Same adapter rule: `anthropic_parse` rebuilds the chat body and defers to
  `validate_body`; `messages_body` / `msg_stream_*` only write the envelope. Errors use
  `{"type":"error","error":{…}}`. `x-api-key` authenticates the same as `Authorization:
  Bearer`. Inkling accepts base64 `image` blocks; WeMM also accepts base64 `audio` and
  `video` source blocks. Refused by name: non-empty `stop_sequences`, document blocks,
  `tool_choice.any`.
- Decision endpoint (`--jev`): `POST /v1/systemone` (also `/inference/v1/systemone`)
  reads one prefill's distribution over the option letters and generates no tokens;
  `GET` on either path reports the live adapter (family / prompt grammar / readable
  letters). The adapter is re-resolved when the tokenizer loads and after every
  `POST /v1/models/switch`, so a model switch also switches the interface; a request
  naming a model the server no longer serves is a 400 that names the resident one.
  `make jevprobe` prints the letter table from a tokenizer alone. The wire format
  follows the published decision protocol: `state` is a string or any JSON value,
  `noul`'s `criteria` names its two sides (true first, always), `instructions` is
  required, `stream`/`reasoning_effort`/`thinking` are refused by name. Inkling accepts
  ordered `image`/`images`; WeMM accepts ordered `images`/`audios`/`videos`; text-only
  models refuse media. The status is 422 for "not a decision request" against 400 for
  "will not serve it".
  Ten questions and 26 options are the deliberate differences (`docs/DECISIONS.md` §48).
- Context: `--context` is KV capacity; `serve` defaults to 131072. `start.sh` uses
  500000 for GLM, DeepSeek, WeMM and Qwen4, 32768 for MiniMax and Inkling, 131072
  for Qwen3.5, and 8192 for NemoChonk (MiniMax/Inkling KV is 2.3 KiB per position per
  layer, so 500K would be 64 GiB; NemoChonk's eight DSA layers keep an f32 K/V row of 256
  values per position, so 8K is 64 MiB). Qwen4 accepts the 500000 setting but its
  effective ceiling is 262144.
- Thinking depth: 关/低/中/高/超高/极致 → 0/512/2048/8192/16384/32768, and **the engine
  enforces the ceiling itself** (it writes the closing marker into both the output and the
  context when the budget is spent). **A request with no reasoning field defaults to 关**
  (`server.c`: `CWICK_THINK_DEFAULT_LEVEL`), identically to an explicit `none`; the
  level is passed to the renderers as a real level, not as an "unset" sentinel.
  The bundled web console sends `reasoning_effort` explicitly and is unaffected.
- Prefix cache (`pfx.c`): the inference state is snapshotted to `--prefix-cache-dir` at the
  end of each prompt and replayed when the next request starts with the same tokens. A
  403-token prompt: 169.4 s cold → 9.95 s warm.
- Memory plan (`spine.c` + `stream.c`): the ceiling is 80% of RAM by default, movable with
  `--mem-fraction` / `--max-memory`; the spine and the expert arena are **wired** by
  default (`--allow-swap` opts out); near the ceiling the runtime evicts with a cooldown
  rather than trimming every step.
- Server (`server.c`): single-slot FIFO queue with every other endpoint concurrent; model
  swap and shutdown answer 503 + `Retry-After`; a queued client that disconnected is
  dropped before it costs a prefill.
- Logs: one line per event on stdout with a wall-clock time and a request id; prefill
  reports layer progress (the block size is `MM_CHUNK` / `DS_CHUNK` = 1024, so a typical
  decision prompt is *one* block and a full block costs 140–200 s on the 60-layer
  checkpoint — per-layer is the only useful granularity, otherwise a single-block prompt
  prints nothing for minutes), decode reports `decode(thinking)` / `decode(content)` /
  `decode(tools)` separately on every per-step and periodic line. The phase hint is
  pushed to all seven `engine.c`-hosted text/multimodal backends (`engine.c`: DS / MiniMax /
  Qwen3.5 / Qwen4 / GLM / Inkling / WeMM); NemoChonk logs its own
  `decode: step=… phase=…` line from `nc_engine.c`. The transition line also carries the
  finished phase's rate. Qwen3.5's prompt ends with
  `<think>\n`, so its open marker is found in a 4-token window (§56). Qwen4 ships its
  own chat template (`encode_q4()`), distinct from Qwen3.5's — do not reuse one for
  the other (§179).
- Decision prefill (`jev.c` + `engine.c`, `docs/DECISIONS.md` §44): the questions of one
  request are encoded up front, the longest common *token* prefix is prefilled once and
  each question resumes from it. MiniMax: 1145 input tokens → 449 prefilled,
  213.8 → 102.0 s (2.10×), every probability bit-identical. `usage` reports
  `input_tokens` / `cached_input_tokens` / `prefilled_tokens` / `reused_tokens`.
  **Reuse is enabled only on MiniMax** — force it on the others and the answer changes
  (§44 table). Raising the block ceiling is what paid (550 tokens: 109.3 → 95.5 s);
  splitting the prompt evenly is 4% *slower* and stays behind `CWICK_JEV_CHUNK_EVEN=1`.
- `/v1/metrics`: vLLM naming, readable while the slot is busy.
- Console (`webui.c` + generated `src/webui_embed.c`): five tabs — chat, apps,
  models, logs, settings; the chat tab speaks **all three** dialects
  (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, chosen per turn by the
  composer's `接口` select), the models tab drives `/v1/hub/*`. The translations live in
  `web/app.js` as pure functions (`respInput`/`respEventToChat`/`respFullToChat`,
  `msgMessages`/`msgEventToChat`/`msgFullToChat`) and end at `postChat`, which hands the
  widgets a chat-shaped event either way — do not add a second rendering path. Settings
  is the old console merged in: live metrics
  with four canvas trend charts, a Prometheus series browser (HELP/TYPE,
  search, any four metrics on private axes, raw or per-second delta), all
  `cwick:model_info` labels, generation preferences, read-only config and
  resident-model switching. Every request is
  same-origin; no external OpenAI endpoint is configurable. `--lan` adds a QR
  code per app.
- Five H5 apps live in `apps/`: tic-tac-toe (human first; the decision asks which
  cell has the highest win probability, sidebar shows every cell's readout), 3D kart
  (Mobius loop; real-time shuffled 12-way decisions aimed at maximum difficulty,
  sidebar shows obstacle + kart statistics), imagegen (image generation/editing),
  teachme (realtime speech) and music (App5: ACE / Music3 / YuE2 plus WeMM caption/review).
  Tic-tac-toe and kart each have their own sqlite (`store.c`, `--store DIR`, default
  `~/.cwick/apps`) and decide through `/v1/systemone`; their state lives server-side
  rather than in localStorage.
- Model library (`hub.c`): `./models/<owner>/<name>/`, resumable `.incomplete` files,
  a background job table, read-only catalog search; five `/v1/hub/*` endpoints are
  answered before the generation slot. `DELETE /v1/hub/models/<name>` removes a
  downloaded checkpoint (recursive, realpath-confined to the root, refuses the
  resident model and an active download), and the catalog entry is dropped in the
  same request. `CWICK_HUB_ENDPOINT` / `HF_ENDPOINT` override the catalog host;
  `./models` is scanned into the catalog at startup.
- Auth: PBKDF2 single-user login + Bearer + HttpOnly cookie; `--api-key NAME` mints a named
  key for agent platforms (hash only), managed via `POST|GET|DELETE /v1/auth/keys`.
- Model switching: `POST /v1/models/switch` runs a read-only model-contract dry
  run before releasing anything. Unknown architectures and broken configs are
  400 with the resident model untouched; 409 while a request is generating or
  queued. `/v1/models` and `/v1/hub/models` report `supported` (cached at
  discovery, so the polled list does no I/O under the generation lock), and
  `cwick:model_loaded` is the live 1/0 gauge.
- `make test`: **full suite PASS** (`./tests/test_cwick` prints one `ok:` per check).
- `cwick doctor` and `download_model.sh` (resume, >100 GiB, one progress line).

### ⚠️ Known, and still usable

- **Decode is bandwidth-bound on GLM, DeepSeek and MiniMax**: 3.63 / 2.78 / 1.48 tok/s
  respectively (the last one after the decode work in `docs/DECISIONS.md` §27). The
  measured cost tracks bytes per step against the same-shard read ceiling; the roofline
  arithmetic is in `docs/PERF*.md`.
- `cwick doctor`'s tensor checklist is written against the `model.language_model.*`
  naming (all three branches — KDA / DSA / MLA — exist). A checkpoint that uses another
  prefix (MiniMax does) prints a run of `FAIL missing`: that is **the checklist not
  matching, not corrupt weights**. Judge by whether `serve` loads it and `make test` passes.
- The queue has no depth limit (`slot_acquire()` accepts everything); `429` is only
  reachable on the shutdown path.
- `/v1/metrics` carries no swap or compressor numbers (vLLM's `num_requests_swapped` is
  request preemption, unrelated to OS swap — do not copy it in).
- MiniMax runs on the CPU pool, not Metal — the GPU measured *slower* at these shapes, so
  do not "just wire it up".
- **GLM and DeepSeek cannot resume a prefill in place.** Forcing it moved a decision
  probability by 0.41 (GLM) and 0.56 (DeepSeek) and changed 1–2 of 3 answers, because the
  compressed KV and the partially-filled DSA pools are not addressed by position alone; a
  GLM snapshot round-trip is better but still `|dp| = 0.11`. So `/v1/systemone` reuses the
  shared prefix on MiniMax only and pays one full prefill per question on the other two.

### Measured limits and rejected changes

- The enabled WeMM path remains at the representative rates in §3; the faster
  256-token prefill chunk failed correctness.
- Wiring the DeepSeek expert cache: **don't** — measured slower (hit rate unchanged, step
  time longer).
- MiniMax on the GPU: measured slower at these shapes; it is not a backend switch.

## 4. Layout

```text
src/
  main.c           CLI: setup | run | serve | doctor, flag parsing, single-instance lock
  server.c         HTTP/SSE, queue, auth, metrics, log stream, app-storage routes
  engine.c         request → render prompt → prefill/decode → sample → stream
  spine.c          resident weights, memory plan, expert pin cache
  stream.c         F_NOCACHE SSD streaming, eviction, prefetch, the cooling valve
  attention.c      MLA / GQA / DeltaNet kernels (NEON)
  moe.c            routing + expert GEMV/GEMM
  sample.c         sampling (t<=0 argmax; top_k → top_p → draw, HF order)
  pfx.c            prefix-cache snapshots (KV checkpoints on disk)
  models.c         model discovery + served aliases for all sixteen checkpoints
  tokenizer.c      BPE; log.c logging; logcap.c the ring behind /v1/logs
  mem.c / pool.c   memory and the NEON thread pool; prof.c phase timing (CWICK_PROFILE=1)
  metal*.c/.m      Metal kernels and the zero-copy arena
  ds_*.c           DeepSeek backend (FP4 experts, FP8 attention, prompt template)
  mm_*.c           MiniMax backend (NVFP4 experts, bf16 GQA, the <mm:think> markers)
  q35_*.c/.m       Qwen3.5 dense BF16 backend, GPU decode and shaders
  q4_*.c/.h/.m     Qwen4 native FP8 MoE backend, one-command-buffer GPU decode and shaders
  ik_*.c           Inkling loop MoE, packed experts, prompt and vision tower
  wemm_*.c/.h/.m   WeMM Qwen3.5-MoE, prompt/media, ViT, Whisper/Q-Former, native decode
  nc_*.c/.h        NemoChonk-Nano-95B-A7B MoE: MXFP4 experts (NEON), chunked prefill,
                   vision tower, prompt and Tekken tokenizer; device GPU engine opt-in
  mo_*.c/.h        miniMind-3o-moe 8-layer ChatML decoder + SigLIP2 P32-256 tower
  mg_*.c/.h        Muse-Glimmer-1.5-30B dense BF16 decoder + ViT-G/14 tower, to=ROLE
                   record prompt, whole-step Metal decode (kernels live in q35_shader.c)
  nc_drafter.c/.h  DFlash2 speculative drafter loader + CPU block-diffusion forward
                   (--drafter, CWICK_NC_SPEC; opt-in, default off, measured slower)
  h3*.c/.m         MiniMax-H3-Image pipeline
  h3v*.c/.m        MiniMax-H3 video pipeline and MP4 muxing
  music.c/.h       MiniMax-Music3 global/depth LM, flow DiT and Flow-VAE, plus ACE facade
  yue2*.c/.h/.m    YuE2-3B tokenizer/sampler, MoT AR/NAR, flow matching and Oobleck VAE
  ace_lm.c/.h      ACE looped Qwen3.5-2B prompt, plan/music stages and sampling
  ace_dit.c/.h     ACE text towers, audio/refiner towers and flow solver
  ace_decoder.c/.h ACE folded convolution decoder and inverse STFT
  rt_*.c/.h        Sophon realtime audio frontend, thinker, talker, flow and HiFT
  jev.c            decision endpoint: per-family prompt grammar, letter readout,
                   in-request shared prefix
  hub.c            model library: resumable downloads (libcurl) + catalog search
  metrics.c        vLLM-named counters behind /v1/metrics
  store.c          one sqlite per app; auth.c API keys/sessions; qr.m QR codes
  webui.c          console backend; webui_embed.c is generated — do not hand-edit
web/              console source: index.html / app.js / app.css / login.html
apps/             five H5 apps (tictactoe, kart, imagegen, teachme, music) + manifest.json
models/           downloaded checkpoints (gitignored, scanned at startup)
docs/             architecture, storage, performance, decisions, server, precision,
                  DeepSeek port, image, realtime, NemoChonk and Muse-Glimmer
                  (each in English and Chinese)
tests/test_cwick.c full regression suite
tools/            standalone C probes: kernel benchmarks, layer tests, model runners;
                 musicprobe (Music3), wemmprobe and wemmmediaprobe (WeMM)
start.sh          recommended entry point: prefix cache + web + LAN + eight text/model
                  aliases + five pipeline groups + password
```

## 5. Conventions an agent must keep

- **Run `make cwick` before judging a kernel's behaviour.** A stale binary has lied to this
  project more than once.
- **Keep the build warning-free.** `make` must print **zero** warnings (it builds with
  `-Wall -Wextra`). A new warning is a defect, not noise: fix it in the same change — cast
  an unused parameter to `void`, drop dead variables/locals, make a pointer parameter
  `const`, complete a struct initializer, or finish an `@available` guard. Never silence
  it by deleting `-Wall`/`-Wextra` or by scattering `#pragma`s; do not land code that adds
  warnings.
- After touching `web/` or `apps/` you must run `make src/webui_embed.c && make cwick`,
  otherwise the binary still carries the old assets (404, or a page that never changes).
- **One change at a time**, behind a flag that defaults off, so the comparison arm is the
  other half of the same binary.
- **"Faster" has to pass the anchor first**: a fixed prompt must produce the same top-1
  token id and logit. Without it, a kernel that computes garbage is also 3× faster.
- **A/B on the same machine, back to back.** The baseline drifts by ~20%, and ten minutes
  apart has been measured at 2.3×; anything under 30 steps is a cold cache.
- **`grep` in this repo's bash often returns nothing at all** (measured repeatedly). Search
  text with `rg` or the Grep tool; `sed -i ''` fails here, use `sed -i.bak`.
- A model directory is held by `.cwick.lock` for the process lifetime, so the CLI cannot
  start while a server is running. `CWICK_ALLOW_MULTI=1` bypasses that — **don't use it**:
  two processes evict each other's pages.
- Per-request state must be pushed explicitly into DeepSeek's own loop (initialise it in
  `ds_engine_open`; `eng->ds` is not memset). Past incident: the think budget only applied
  to the GLM loop, and DeepSeek free-ran for 16568 tokens.
- Run `make test` when done. **A fix the suite does not cover is not finished.**
- Commit style: `feat:` / `fix:` / `docs:` / `refactor:` plus a Chinese or English
  description; pushes are manual.

## 6. Getting started on a new machine

```sh
git clone <repo> cwick && cd cwick
make && make test                      # full regression suite

./download_model.sh deepseek-ai/DeepSeek-V4.1-Flash-1017 \
    -o ./deepseek-ai/DeepSeek-V4.1-Flash-1017 \
    --include '*.safetensors' '*.json' -j 2

sh ./start.sh deepseek                 # 0.0.0.0:8001, password cwick-local
```

Getting a token and the first curl request are in `README.md` under "Usage → Chat over
HTTP". Without the real weights you can still build a synthetic model with
`./cwick setup --root /tmp/synth` and exercise `make test` plus the whole server path.

## 7. Traps, and things that must not be tried again

**Block verification (`MM_SPEC`) is not bit-identical to single-token decode.**
It exists, it is exact with respect to the block's own arithmetic, and with
`MM_CHUNK_CAP=1` it reproduces the plain greedy output byte for byte — but with
n=8 the projections run as a chunk GEMM and a near-tie in the argmax can flip
(`short` -> `shorter`). Off by default. The economics are in
`docs/DECISIONS.md` §28: a block of 8 streams ~2x the expert bytes of one token
step, so a drafter needs > 2.5 tokens per forward on ordinary text to pay.

**Measured read-path limits**

- The 6.7 GB/s that `dd` reports is the page cache; the stream fd uses `F_NOCACHE`, so
  **3.4–4.0 GB/s is the device limit**.
- Sorting expert reads **by file offset** is slower, not faster (3.65 vs 3.98 GB/s) —
  ordering is not the bottleneck.
- Prefetch stays off by default: it measured worse, and the root cause is bytes, not cores.
  `CWICK_PREFETCH` exists for comparisons only.

**Memory**

- On macOS `madvise(MADV_DONTNEED)` does **nothing for file mappings** — only `munmap`
  really reclaims (that is what the hot-switch release uses: DS→GLM drops RSS from 99.7 to
  17.6 GiB).
- Trimming every step together with `cwick_stream_limit` collapses the valve (a 90 GiB cap
  reaches zero within two seconds and the log fills with "released 0.00 GiB") ⇒ it needs a
  12 s cooldown, a 1 GiB overshoot, and a floor of `max(cap/4, 256 MiB)`.
- Copying the dense weights into anonymous memory is a net loss: footprint 82 → 92 GiB, and
  it eats the expert page cache.

**Kernels (all rejected by measurement — do not reopen)**

- fp4 kernels in bf16 / fp16: instruction count only drops from 12 to 10 (they are
  issue-bound, not MAC-bound); the 16.8 / 23.1 / 38.5 GMAC/s figures are different
  measurements, not a conversion table.
- fp8 dense through native e4m3: subnormals and NaN, disproven.
- The fp4 grouped GEMM at 8 activations per pass is slower than 4 (16 accumulators
  overflow the register file).
- A single Metal matrix reaches only ~80 GB/s; the answer is batching submissions and
  waiting later (`CWICK_DS_GPU` defaults to 0).
- Sampling costs 0.10 ms/step and is not a bottleneck; `t<=0` goes through argmax, which is
  what makes a run reproducible.

**Decision prefill (`/v1/systemone`, `docs/DECISIONS.md` §44)**

- Prefill cost is **per block at the expert read**, so do not "balance" a prompt: an even
  275+275 split of 550 tokens measured 113.6 s against 109.3 s for 512+38. Raise the
  ceiling instead (512 → 1024 is the 1.14×); the extra activation buffers cost ~1.6 GiB.
- The shared-prefix resume is exact **only on MiniMax**. On GLM and DeepSeek it changes
  answers (`|dp|` 0.41 / 0.56); a GLM snapshot round-trip still leaves 0.11. Never turn it
  on for a decision endpoint to win a benchmark — a 2× that occasionally changes the
  decision is a bug, not an optimisation.
- The switch is per family in `jev_decide` (`CWICK_JEV_REUSE_ALL=1` to measure a repaired
  backend, `CWICK_JEV_NO_PREFIX_REUSE=1` to force the old path).

**Model details**

- MiniMax's thinking markers are **200059 / 200060 `<mm:think>`**, not 200050 (which is
  also in the vocabulary, and will bite).
- `DS_CHUNK` is defined in `ds_model.h` and nowhere else — a second `#define` in the `.c`
  trips `-Wmacro-redefined` and the two values then disagree.
- `ds_e4m3_to_f32()` is a function call with a `build_luts` branch — **inside a hot loop it
  must be replaced by a local table** (2.6× measured).
- Prefix cache off-by-one: `pfx_save_now` must also save the `nids-1` snapshot;
  `CWICK_PFX_MIN_TOKENS` is 32. When debugging, `cmp` the two rendered prompts byte by
  byte — it is faster than reading the code.
- When the output looks wrong, find a trustworthy baseline before suspecting a kernel: a
  "corrupted batched prefill" once turned out to be greedy decoding repeating itself on a
  prompt that repeated one phrase 30 times (`mechanical, mechanical,,`).
- Qwen4 speaks a **different chat template** from Qwen3.5 despite sharing the WeMM
  encoder (`wemm_prompt_opts.q4`, set by `model_id_uses_q4()`, selects `encode_q4()`).
  Reusing the Qwen3.5 template garbles output; `<tool_call>` is token 248058 (§179).
  Write its prefix snapshot **grouped by state kind**, not layer order (§183/§184).
- Qwen4's first decode divergence was **small per-layer norm buffers going stale across
  command buffers** and reading back as zero. Keep all 40 layers' norms in one resident
  MTLBuffer (`G.buf_normall`, §194); never rebind them one buffer at a time.
- Muse's output is a **`to=ROLE` record stream, not a `<think>` marker**: `to=self` is
  reasoning, `to=user`/`to=commentary` is content, any other recipient is a tool call, and
  `<|eom|>`/`<|eot|>`/`<|start|>` are framing. `muse_stream_segment` in `server.c` is the
  only place that knows this; `muse_split_answer` runs the same state machine over a
  buffered answer so the two paths cannot drift.
- That segmenter must hold an **incomplete UTF-8 tail** across deltas: byte-level BPE
  splits one CJK character into two tokens, and the JSON writer turns the half into
  U+FFFD, which the console shows as `◆` (`标准的◆◆圆曲线`). It must also skip a
  **leading `<|eom|>`** — thinking off injects
  `<|eom|><|start|>assistant to=user<|message|>` before the answer, and treating it as a
  partial header holds the whole answer to the final flush (one late delta, TTFT = full
  generation). `test_muse_stream_split` pins both; numbers are in `docs/MUSE*.md`.
- Muse's tokenizer is **Llama-3 byte-level BPE with `ignore_merges`**: decoding appends
  raw bytes, so never assume one token is one character. Its `to=ROLE` template is the
  checkpoint's own and is rendered by `mg_prompt.c`; it is not interchangeable with any
  other backend's template. The KV prefix snapshot is kind 5.
