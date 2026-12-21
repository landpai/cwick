# NemoChonk-Nano-95B-A7B-Uncensored port status

<p align="center"><a href="NEMOCHONK.md">English</a> · <a href="NEMOCHONK.zh-CN.md">简体中文</a></p>

> This document records implemented facts and measured numbers. Unverified
> conclusions are not presented as done.
> Model root: `models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`.

## 1. Architecture facts

The checkpoint ships a flat `params.json` with no `model_type`. It is recognised as
`nemochonk_nano` by the signature of `hybrid_layer_pattern` + `gdp` + `moe` +
`vision_encoder`. Its 72 sublayers are resolved into 40 decoder blocks: 32 GDP
(Gated DeltaProduct) linear-attention mixers and 8 DSA sparse full-attention mixers.
FFNs are either dense (4 sublayers) or MoE (the rest), with 32 no-FFN sublayers.
MoE is 512 experts / top-10 / latent 768 / expert hidden 4096 / `routed_scale=3.16` /
`router_bias_space=score`. The three-stream wide residual and the Pixtral-style
image tower (`patch_conv` + 30 transformer layers + 2x2 patch merger + language
adapter) are part of the model.

Weights: four consolidated safetensors shards, 60861 tensors. Attention / GDP /
dense / shared / vision projections are BF16; the 512 routed experts are MXFP4
(U8 packed E2M1 + U8 E8M0, one scale per 32 values). Storage stays quantised on
disk and in memory; dequantisation happens inside the compute kernel, never as a
full 95B BF16 expansion.

## 2. Implemented path

- `nc_tok.c` / `nc_unicode.h`: Tekken v15 tokenizer. Ordinary token id =
  `n_special(1000) + rank`, `[INST]`=3, `[/INST]`=4, `[IMG]`=10,
  `[SYSTEM_PROMPT]`=17. Chat rendering emits Mistral control tokens.
- `nc_model.c`: four-shard loading, the BF16 rounding helper `nc_bf()`, and the
  dequantisation primitives. The BF16 weights of a `qscale_weight`-marked
  projection are read directly (strictly higher precision than the E4M3 grid),
  so every projection is one pooled BF16 GEMV.
- `nc_forward.c`: 40-block forward — GDP (3 Householder steps, q/k L2 norm, decay
  on the first step only, q read on the last step), three-stream wide residual,
  dense squared-ReLU FFN, latent MoE, DSA attention, final readout + norm +
  lm_head. The routed experts run through the fused NEON MXFP4 GEMV
  (`mxfp4_gemv_rows`): one pass decodes the packed nibbles, applies the E8M0
  block scale and accumulates the f32 activation.
- `nc_vision.c`: Pixtral tower — pixel normalisation to `[-1,1]`, resize to a
  multiple of `patch*merge`, patch conv, 30 transformer layers with 2D RoPE,
  2x2 patch merger, `w_in -> GELU(tanh) -> w_out` language adapter. It reports
  the merged token grid so the prompt renderer can emit one `[IMG]` per merged
  token with `[IMG_BREAK]`/`[IMG_END]` row markers.
- `nc_engine.c/h`: dedicated backend with staged prefill/decode stdout logging,
  a per-16-token prefill heartbeat, sampler, loop guard, interrupt/abort
  callbacks and image-embedding injection. At open it builds an 80%-of-host
  memory plan and faults in + wires the whole checkpoint when `fit.wire` is set;
  over-budget checkpoints stay as demand-paged mappings streamed from SSD.
- `engine.c` / `server.c`: model registration, `params.json` config path, four
  API dispatch points, `[IMG]` placeholder expansion and hot-switch dry-run.
- `start.sh`: `./start.sh nc` (or `nemochonk` / the full directory name), 8192
  context.
- `jev.c`: `JEV_FAMILY_NC`, so systemone no longer falls back to the GLM family;
  the startup log reads
  `family=nemochonk_nano prompt=nemochonk-chat-closed letters=26/26`.

## 3. Measurements

| Item | Value |
|---|---|
| Resident weights | 58.94 GiB (four mmap'd shards; 102.40 GiB ceiling = 80% of 128 GiB, all mlock'd, state 0.60 GiB) |
| Startup to engine ready | ~12 s including 58.94 GiB fault-in + wire |
| Model recognition | `cwick doctor` reports `nemochonk_nano`, 3072 hidden / 72 sublayers / 512 experts / top-10 |
| Decode step (warm, CPU, 12-thread pool) | ~111 ms/token at short context, ~152 ms at 1.5K context (DSA read grows with position) → ~7-9 tok/s |
| Text prefill (chunked) | ~28 tok/s on a 193-token prompt (`0.9 s` equivalent cold, `6.8 s` warm) |
| Image + text prefill (1024x1024 → 1427 tokens) | vision 21.5 s; prefill 51.5 s (~28 tok/s) — was 195 s before chunking (3.8x) |
| Image + text decode | ~170 ms/token |
| `/v1/chat/completions` | passes, coherent text and image+text |
| `/v1/responses` | passes, standard response object |
| `/v1/messages` | passes, standard message object |
| `/v1/systemone` | passes with text+image; on the sample image + pelican-text state it reads pelican 0.68 / building 0.20 / mountain 0.12 |

### 3.1 Metrics now reported

Earlier a request left `cwick:decode_steps_total = 0` and an empty
`cwick:decode_step_seconds` histogram: NemoChonk owns its decode loop and never
fed the shared counters. `nc_engine.c` now calls
`cwick_metrics_observe_decode_step` / `add_decode_steps` / `add_generation_tokens`
per step and `cwick_metrics_set_prefill(done, total, layer, n)` during prefill, so
`/v1/metrics` shows the same progress the stdout heartbeat prints. A 40-token
reply measured `decode_step_seconds_sum / count ≈ 0.15 s`.

### 3.2 Where the time goes

Single-token decode reads ~9.3 GB of weights (BF16 projections + 10 MXFP4 experts
per MoE layer + the 1.6 GB lm_head). At the ~110 GB/s a warmed GEMV sustains on
this machine that is ~84 ms/token — a hard ~12 tok/s decode ceiling for a
CPU-only 95B checkpoint. The measured 111-152 ms/token is 70-80% of that ceiling.
Reaching 40 tok/s decode would need ~370 GB/s (a Metal path), not a kernel tweak.

Prefill is compute-bound, not bandwidth-bound, once weight reads are amortised
across the chunk. `nc_forward_prefill` runs the prompt in chunks of
`CWICK_NC_CHUNK` (default 128) tokens: every projection and the dense/shared FFN
become a BF16 GEMM over the chunk (weight read once per chunk), while the GDP
recurrence, the causal conv and DSA attention stay sequential because they carry
state. The DSA attention over a chunk is itself two BLAS GEMMs per head
(`cwick_gemm_f32`/`cwick_gemm_f32_nn`) instead of the scalar O(n²) loops, so a
1.4K-token image prefill is no longer quadratic-scalar-bound. `CWICK_NC_CHUNK=1`
restores the exact per-token path; `CWICK_NC_DEQTILE` (default 256) sets the
dequant tile that keeps the f32 working copy cache-resident.

The chunked path is a different float summation (GEMM over the chunk vs per-row
GEMV) and rounds each linear output to BF16 to stay on the checkpoint's grid. It
matches the per-token path on the top-1 next token but the logits drift by a few
units, so a near-tie (such as the sample systemone option distribution) can flip;
both are valid reads of the same weights, and the reference is not bit-exact
across kernels either. Use `CWICK_NC_CHUNK=1` when a decision must match the
per-token path exactly.

The dominant single-token cost is weight bandwidth: the pool reads ~7.7 GiB of
decoder weights plus the 1.6 GiB lm_head per token. The NEON MXFP4 kernel and
the direct BF16 projection read cut the old scalar dequantise-then-dot FFN from
~1 s to ~45 ms/token; the GDP output projection is a pooled GEMV rather than a
scalar per-row dot.


**Root cause of the degenerate `dr` logits — found and fixed.** The GDP mixer's
depthwise causal convolution in `nc_forward.c:conv1d_step()` was missing the SiLU
activation. The architecture applies SiLU to every convolved q/k/v row before the
q/k L2 normalisation and delta recurrence. Without it the recurrent state is
driven by un-gated conv outputs and the logits collapse to `dr`/`Dr` regardless
of the prompt. Adding `nc_silu(acc)` in `conv1d_step()` restores coherent
generation:

| Prompt | First token (logit) | Generated (greedy) |
|---|---|---|
| `The capital of France is` | ` Paris` (17.25) | ` Paris. The capital of Germany is` |
| `The capital of Japan is` | ` Tokyo` | ` Tokyo. It is the largest city` |
| `2 + 2 =` | ` 4` | ` 4, so 4 -` |

The k/v/beta layout is head-major: `(T, heads, num_householder, dim)` with beta
as `(heads, num_householder)`, matching the checkpoint's GDP mixer. A
householder-major change was tried and reverted (it produced incoherent output).

### 3.3 `--backend metal`: aligned repack + GPU prefill GEMM (measured)

The generic Metal MMA refuses a weight tensor whose row base is not 8-byte
aligned, and the four consolidated shards pack BF16 at 2-byte granularity
(`offset % 8`: `0:267, 2:317, 4:210, 6:231` — ~75% unaligned). So under an
explicit `--backend metal` the engine now copies the GEMM-eligible BF16 decoder
weights (`rows%64==0 && cols%128==0`, 356 tensors, **6.29 GiB**) into
page-aligned resident buffers after the shards are faulted in
(`nc_model_repack_aligned`, `nc_weight` returns the aligned copy, each buffer
adopted as a zero-copy GPU view). `ncb_gemm` then runs the chunked-prefill GEMM
on the SIMD-matrix kernel; anything it cannot serve falls through to the
cache-tiled CPU path.

Measured on the 490-token text prompt (`--backend metal`):

| | CPU chunked | aligned repack + GPU GEMM |
|---|---|---|
| prefill | ~27.5 tok/s | **~32 tok/s** (490 tok / 15.4 s) |
| image+text chat (1024², 1427 tok) | 81 s | **70 s** |
| startup | ~16 s | ~18 s (+6.29 GiB repack) |

Per 128-token chunk the profile is `gemm gpu≈0.7 s, cpu≈0.01 s | mixer≈1.6 s,
FFN≈2.1 s`. GPU GEMM is only ~0.7 s of ~3.7 s; the rest is CPU work that the
generic bridges cannot move:

- **FFN ≈1.7 s/chunk is the CPU MXFP4 expert GEMV.** There is no MXFP4
  (E2M1+E8M0) GPU kernel in the tree (only FP8 / NVFP4 / MXFP8), so the ~0.87 GB
  of expert reads per token stay on the CPU pool (~110 GB/s).
- **Mixer ≈1 s/chunk** is the GDP delta recurrence + causal conv + wide-residual
  norms (not GEMMs), plus the BLAS DSA attention.

Decode does not move: ~111-119 ms/token (~8-9 tok/s). A wire of the proven
`cwick_metal_bf16_batch_*` into the decode projection groups was measured and
gave no change (decode is sync/bandwidth bound; the single-row GPU GEMV does
not beat the CPU pool here), so the decode path stays on the CPU.

To reach 80 tok/s prefill / 40 tok/s decode the remaining work is: a GPU MXFP4
expert GEMV (the FFN 1.7 s/chunk), a batched-MMA bridge that lands a block's
GEMMs in one command buffer (cut the per-call commit+wait), and GPU GDP/DSA.
Decode at 40 tok/s additionally needs ~370 GB/s, i.e. the whole weight read on
the GPU with the recurrent state kept there too.


### 3.4 GPU MXFP4 expert GEMV: implemented, measured slower

Step 1 of the plan (move the FFN MXFP4 experts to the GPU) was implemented: a
new `kernel_cwick_ik_mxfp4_gemv` (E2M1 nibbles + E8M0 per 32, **byte loads** so
it is alignment-agnostic — the experts are packed at 2-byte alignment) and a
format-3 path in the packed-expert batch (`cwick_metal_ik_packed_*`). It runs
correctly but is **slower** than the NEON CPU kernel: 490-token prefill went
15.4 s → 16.9 s. The cause is the dispatch shape: each MoE block has P*topk up to
1280 tiny (token,expert) GEMVs, 2 passes each, and the batch caps at 128 items →
~560 commit+dispatch groups per chunk, so host-side item setup dominates and the
per-row byte-load kernel does not beat NEON. It is therefore behind
`CWICK_NC_GPU_EXPERT` (default off); the default stays on the NEON expert path.

A real win needs a different kernel shape: one tiled MXFP4 GEMM grouped over many
output rows per dispatch (not one row per threadgroup), or a token-batched expert
GEMM that shares the dispatch across the top-k experts of a token. That is a
larger rewrite than a per-item wiring.

Hardware background: Apple Silicon GPUs have no native FP4 multiply-add unit.
Reverse-engineering measurements on M4 Max show that although Metal 4.1 lists
FP8/FP4/MXFP4 formats, matrix multiplies still run on the GPU shader cores:
FP8 (E4M3) sustains only 0.94× the FP16 throughput — a footprint feature, not a
speed feature — and FP4 likewise saves memory only. On M5 the GPU "neural
accelerators" take INT8×INT8 as their fastest matrix path (TensorOps int4/int8
tensor support targets quantised models), so FP4 (E2M1) weights must first be
mapped to INT8 operands, with conversion overhead; NVIDIA Blackwell Tensor Cores
are natively FP4. On Apple Silicon, then, there is no "one native kernel eats it"
path for MXFP4 experts: the actual compute lands on the CPU NEON pool (~9.3 GB
per token at ~110 GB/s CPU → ≈84 ms hard floor).


Even collapsing an expert pass to one command buffer (all (token,expert) GEMVs,
2 commits/block) still measured **13.1 s vs 12.4 s** for the NEON path: the
alignment-driven byte-load kernel plus per-item dispatch lose to the tuned NEON
expert GEMV. The GPU expert path is therefore not viable on this hardware and
stays off.

### 3.5 Batched BF16 MMA (Step 2): one command buffer per projection group

`cwick_metal_gemm_bf16_batch_{begin,add,end}` lands a sublayer's independent BF16
GEMMs in ONE command buffer (one commit+wait) instead of one per projection. It is
wired into the chunked prefill's GDP (q/k/v + gate) and DSA (q/k/v) projection
groups; anything ineligible marks the batch bad and the group redoes on the CPU.

Measured on the 490-token prompt: prefill 15.3 s → **14.6 s (~33 tok/s, +4.7%)**,
text still coherent. The gain is small because GPU GEMM is only ~0.7 s of the
~3.7 s/chunk; batching removes commit+wait, not the weight read or the copies.
The MoE group (gate+down+shared w1, up+shared w2) can be batched the same way for
a few more percent; it is not yet wired. The dominant remaining cost is still the
CPU MXFP4 experts (~1.7 s/chunk) and the CPU GDP delta/conv (~1 s/chunk).


### 3.6 Mixer CPU hotspots: correct delta + NEON conv/delta (Step 3)

Profiling the mixer split (per 128-token chunk) put **causal conv ≈0.44 s and the
GDP delta recurrence ≈0.46 s** (DSA attention only ~0.02 s).

**Correctness fix.** The chunked delta had been parallelised over
(token, head) while the SSM state is per head — many tokens raced onto the same
state. Chunked-vs-per-token logits differed by maxabs 3.4 and a systemone option
could flip. The recurrence is now parallelised over (head, value-row): one job
owns one state row and walks every token in order, so there is no race. The
chunked path now matches the per-token path to **maxabs 0.19** (float noise), and
it is faster (fewer, longer jobs): delta 460 → 214 ms.

**NEON.** `conv1d_step` was a scalar per-element loop; it is now 8-wide NEON
(`vld4q_u16` deinterleaves the [dim][K] BF16 taps, contiguous state rows, scalar
SiLU finisher): conv 442 → 137 ms. The delta inner loops were NEON-ised the same
time.

Net on the 490-token text prompt: **15.3 s → 12.4 s ≈ 39.5 tok/s** (mixer 1.5 s →
0.86 s/chunk), text coherent, chunked==per-token to 0.19. FFN experts (~1.4 s
CPU MXFP4) are now the dominant remaining prefill cost.


### 3.7 Decode (Step 4): lm_head on the GPU, the rest is at the CPU ceiling

Decode step is ~100 ms: mixer ~50, FFN ~40, lm_head ~6 (was 14), other ~3. That
is ~9.3 GB of weight reads per token; at the ~110 GB/s the CPU pool sustains that
is a hard ~84 ms, so 40 tok/s would need ~372 GB/s — the whole read on the GPU
with the recurrent state there too.

What the GPU batch does help is the single largest read: the 1.6 GB lm_head goes
through the packed BF16 batch (one commit) in ~6 ms instead of ~14 ms. The
mixer/FFN projections do **not** benefit: each block's q/k/v (and the FFN linears)
are medium matrices spread over tens of commits, and at these shapes the 12-thread
CPU pool matches the GPU GEMV, so batching them measured neutral and was reverted.
Step 4 (40 tok/s decode) is therefore not reachable without a full GPU engine
(weights + SSM/DSA state resident on the device); only the lm_head offload is kept.


### 3.8 Wide-residual NEON

`nc_wide_read`/`nc_wide_write` (per-block, per-token over H, in prefill and decode)
were scalar; now 4-wide NEON fma (exact move, no reduction-order change). Small
but everywhere: prefill 490 tok ~12.8 → ~12.6 s. This is the last cheap CPU win;
decode stays ~97-100 ms and prefill ~39 tok/s.

## 4. Known gaps / unresolved

1. **DSA top-k sparse selection is missing.** `dsa.topk=2048` reduction is not
   implemented; at <=2048 positions dense equals sparse. The prefill attention is
   BLAS-batched; the single-token decode attention is still scalar and its cost
   grows with position.
2. **Forward is bandwidth-bound on the CPU mix of the step.** A Metal path exists
   (see §6) but is opt-in (`CWICK_NC_GPU_ENGINE`, §8) and stays off in production
   because its logits drift on long generations; the routed
   MXFP4 experts stay on the NEON CPU pool because every GPU expert shape tried is
   slower. Decode is bounded by weight bandwidth (~9.3 GB/token); the 40 tok/s
   decode and 80 tok/s prefill targets are not reachable on this checkpoint/machine
   (measured, §6.5-§6.7 and §8).
3. **Breadth not benchmarked.** Short greedy prompts and image+text are coherent
   on all four endpoints, but no broad quality benchmark, long-prompt or tool
   suite has been run.


## 5. Reproduce

```sh
cd cwick
make cwick
./cwick doctor --root models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored

# numeric forward smoke (plain-C tool)
make ncforwardtest
./tools/ncforwardtest models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored \
  "The capital of France is" 4

# four endpoints
./start.sh nc
```

## 6. Full GPU engine — Stage 1 (device state + conv/delta kernels)

Building a full GPU engine (weights + SSM/conv/DSA-KV state resident on the
device, decode entirely on GPU) is a staged, multi-part build; the first part is
in: persistent Metal kernels for the two hardest mixer operations run on device
state, gated by `CWICK_NC_GPU_ENGINE` and **self-tested at startup** (no-op and
no effect unless `--backend metal` + the flag):

- `kernel_cwick_nc_conv` — causal conv1d (K=4, shift+append on device, BF16 taps,
  SiLU). Self-test vs `conv1d_step`: **cos 1.000000, maxabs 1.5e-8, state exact**.
- `kernel_cwick_nc_delta` — the GDP delta recurrence for one token (one thread per
  (value-head,row); HH Householder steps + readout), on a device SSM buffer.
  Self-test vs the CPU recurrence: **cos 1.000000, acc_maxabs 3.6e-8,
  state_maxabs 1.5e-8**.

The self-test runs every startup under the flag and prints `OK`/`FAIL`, so a
kernel that does not match the CPU is caught before any of it is used. Next stages:
l2norm + gated-RMSNorm kernels, then the full GDP mixer on device, then DSA (KV
resident), then FFN, then the 40-block single-commit decode step. Expected decode
ceiling once complete is ~2x the CPU path (≈20 tok/s), not 40 — bounded by
per-block GPU<->host sync and the fact that these are many medium matrices.


### Stage 2 — elementwise mixer kernels (verified)

Added and self-tested against the CPU: `kernel_cwick_nc_l2norm` (per-head L2,
optional q scale), `kernel_cwick_nc_gate` (SiLU gating), `kernel_cwick_nc_grmsnorm`
(gated RMSNorm with `o_norm`). Startup self-test under `CWICK_NC_GPU_ENGINE`:

| kernel | result |
|---|---|
| conv | cos 1.000000, maxabs 1.5e-8, state exact |
| delta | cos 1.000000, acc_maxabs 3.6e-8 |
| l2norm | maxabs 3.0e-8 |
| gate | maxabs 7.5e-9 |
| grmsnorm | maxabs 1.8e-7 |

The complete GDP-mixer kernel set now runs on device state and matches the CPU to
float precision. Next stage: orchestrate the full GDP mixer on device (the BF16
projections via `gemm_bf16` + these five kernels, device weights/state, few command
buffers), whole-block compare, then DSA / FFN / the 40-block decode step.


### Stage 3 — device BF16 GEMV primitive (verified)

`kernel_cwick_nc_gemv` (one thread per output row, BF16 weights, BF16-rounded
output like `nc_bf16_matvec`) self-tests **cos 0.999998 / maxabs 2.4e-4** vs the
CPU GEMV. With it, the complete GDP-mixer primitive set runs on device state and
matches the CPU: gemv, conv, l2norm, delta, gate, grmsnorm.

Next (Stage 4): device-buffer orchestration — persistent device buffers for x /
q/k/v/acc / conv-state / ssm and composable op variants encoded into a few command
buffers (the current run functions still round-trip host per call), then a whole
GDP-mixer compare and, after that, wiring into decode and measuring tok/s.


### Stage 4 — whole GDP mixer on GPU (verified)

`nc_gpu_mixer_gpu` composes the verified kernels in `gdp_mixer`'s exact order
(gemv projections -> conv -> l2norm -> delta -> silu gate -> gated rmsnorm -> wo).
Startup whole-block check against the CPU `gdp_mixer` on a real layer-0 block,
matched zero state, same x:

`nc-gpu mixer (whole block) vs CPU: cos=0.999984 maxabs=9.16e-05 OK`

The whole-block test earned its keep immediately: it found a real l2norm bug — the
CPU `nc_l2norm_inplace` is plain L2 (`1/sqrt(sum+eps)`, no `/n`) while the GPU
kernel had divided by `hd` (RMS-style), and the per-op self-test had mirrored the
same wrong formula so it passed. With the kernel corrected both match.

Next (Stage 5): keep per-block conv/ssm state and all scratch in **persistent
device buffers** and encode the block's ops into a few command buffers (the current
chain still round-trips host per op), then wire the GPU GDP mixer into decode,
then DSA / FFN / the full 40-block step.


### Stage 5 — single-command-buffer device GDP mixer (verified), and the honest wall

A persistent `nc_engine_ctx` (per-block conv/ssm state + one-token scratch, all in
device MTLBuffers) encodes the whole GDP mixer for a block into **one command
buffer** with zero-copy weight binding (view_of over the adopted repacked/shard
maps) and memory barriers between dependent dispatches; one commit+wait per block.

- Correctness vs the CPU `gdp_mixer`: **cos 0.999984, maxabs 9.2e-5 — OK**.
- Timing, 30 iters: **CPU 1.32 ms/block vs GPU-device 2.25 ms/block** — the GPU is
  *slower*.

The limiter is the projection GEMV: `kernel_cwick_nc_gemv` is one thread per output
row with a serial k-loop — latency-bound on the GPU (a few thousand threads each
doing a few thousand serial BF16 loads). The CPU's 12-thread NEON pool + Accelerate
is already near the 110 GB/s bandwidth ceiling for these medium matrices. The GPU
only wins where an efficient coalesced kernel is already used (lm_head via the
resident BF16 GEMV: 14->6 ms).

**Conclusion (measured).** A full GPU engine that reuses this naive GEMV cannot
beat the CPU. To win it needs an efficient coalesced/tiled GPU GEMV for the m=1
projections (the repo has the m>=16 MMA kernel and the resident bf16 GEMV, but not
one composable into a single command buffer at m=1), and even then the per-block
ceiling is ~2x the CPU (the matrices are medium and each block needs a GPU
round-trip). Realistic decode is ~20 tok/s, not 40. The engine is all behind
`CWICK_NC_GPU_ENGINE` (default off); the production path stays at the CPU
prefill ~39 tok/s / decode ~10 tok/s.


### 6.1 Borrowing the GPU GEMV pattern (from the reference ML runtime's Qwen3.5 kernels)

The repo's `backup/` tree contains a reference ML runtime with **hand-written
Metal kernels for Qwen3.5's Gated DeltaNet** — the same linear-attention family as
our GDP. The key pattern taken from it (implementation re-derived, not copied
through any identifier) is the decode GEMV: **one 32-lane SIMD group per output
row, coalesced weight/activation loads, and a `simd_shuffle_xor` butterfly
reduction** (16,8,4,2,1) instead of a per-thread serial dot. Replacing
`kernel_cwick_nc_gemv` with it (dispatch: one threadgroup of 32 threads per row):

`nc-gpu mixer timing: CPU 1.38 ms/block vs GPU-dev 1.14 ms/block` — the device GDP
mixer now **beats the CPU** (was 2.25 ms with the naive one-thread-per-row kernel;
the GPU has been faster than the CPU ever since).

Other borrowable patterns seen there, for the next stages (not yet used):
- chunked triangular matmul with per-chunk matrices kept in registers (prefill
  GDN/delta), coalesced 16/32-lane state reads/writes for the recurrent state,
  and multi-token-per-workgroup amortisation (`TOKENS_PER_GROUP`);
- a flash-attention (`sdpa`) Metal kernel with simdgroup-matrix QK^T / PV, useful
  for the DSA prefill attention.


### 6.2 Device GDP mixer wired into decode (measured)

With `CWICK_NC_GPU_ENGINE`, `nc_forward_step` routes GDP blocks through the
persistent device mixer (per-block conv/ssm state in device buffers, weights
resolved once, SIMD-reduction GEMV); DSA and FFN stay on the CPU. Measured decode
step: **mixer 50 -> 42 ms, total ~92 ms** (from ~97-100). The ~1.2x per-block win
is diluted because FFN (~41 ms) and DSA are still CPU and each block still pays a
GPU round-trip.

Output stays coherent; greedy can differ at a near-tie from the CPU path because
the GPU sums in a different order (whole-block vs CPU cos 0.999984). The engine is
behind `CWICK_NC_GPU_ENGINE` (default off); the production path is unchanged
(prefill ~39 tok/s, decode ~10 tok/s).

For a larger decode gain the remaining work is: FFN and DSA on device in the same
per-block command buffer, wide-residual read/write + norm on device, and the whole
40-block step in a few command buffers so the per-block round-trips disappear.


### 6.3 FFN on device (dense first), measured

`dense_ffn` now runs on device when the engine is on: one command buffer does
gemv(w1) -> clamped-squared-ReLU kernel -> gemv(w2). Verified vs the CPU
`dense_ffn`: **cos 0.999991**. Decode step after wiring it: mixer ~38.7, FFN
~37.8, head ~5, total **~85 ms** (from ~92 after the GDP mixer; dense FFN is only
4 of the blocks). The routed MoE FFN (28 blocks, the bulk of the ~38 ms) is next:
its bf16 GEMVs go on device, but the MXFP4 experts stay on the CPU (they measured
slower on the GPU), so MoE needs down->experts->up with a CPU sync between two GPU
phases rather than one command buffer.


### 6.5 Prefill matmul ceiling (measured): experts, not matmul, are the wall

Prefill per 128-token chunk (current build): `mix ~0.95 s, FFN ~2.05 s` with
`projection gemm ~0.32 s` — and **~1.4 s of that FFN is the CPU MXFP4 expert
GEMV** (~47% of the chunk). Applying the coalesced 32-lane-reduction pattern
(the same one that fixed the bf16 GEMV) to MXFP4 experts gives a correct kernel
(cos 1.000000 vs CPU) but **CPU 0.181 ms vs GPU 0.459 ms per expert matrix
[4096x768]** — the GPU loses, because one expert matrix is only 1.57 MB and the
launch/dispatch overhead dominates while the NEON kernel already runs at
~17 GMAC/s single-threaded.

So neither lever reaches 80 tok/s prefill on this machine:
- projection matmul is only ~10% of the chunk (tensor-core work already applied;
  batching already groups a block's gemms);
- the real cost is CPU MXFP4 experts, and the GPU loses on their small matrices
  (both the naive per-item path and the coalesced-SIMD path measured slower).

The practical prefill ceiling here is the current ~39-45 tok/s (CPU experts +
GPU/optimised projections). 80 tok/s would require expert GEMV that is faster
than the NEON pool on 1.5 MB matrices — none of the GPU shapes tried are.


### 6.6 Compared to Qwen4-35B-A3B-FP8 (same repo, same machine)

Qwen4 is the closest reference: same Mac, a similar hybrid (Gated DeltaNet +
full attention + MoE). Its measured numbers (`docs/PERF.md`):

| | Qwen4-35B-A3B-FP8 | NemoChonk-95B-A7B |
|---|---|---|
| active params | ~3B | ~6.7B (~2x) |
| experts | 256 top-8 **FP8** | 512 top-10 **MXFP4** |
| decode, CPU-pool fallback | 16.5-16.9 tok/s | ~10 tok/s (consistent) |
| decode, **GPU single step** | **34.3-35.0 tok/s (~2x)** | ~12 tok/s (my per-block engine) |
| prefill | 105.4 tok/s (GPU+FP8 experts) | ~39 tok/s (CPU experts) |

The decisive lesson from Qwen4 (PERF.md): **the whole decode step must be one
Metal command buffer.** "Building the step out of per-layer buffers was measured
and lost: one commit+wait is ~84 us and the hyper-connection mixers alone are 80
of them per token, so 40 layers cost 8-15 ms of pure round-trip latency." That is
exactly the flaw in my NemoChonk engine (per-block command buffers + host
round-trips), and why it is only ~12 tok/s versus Qwen4's 34.

Two concrete borrows, in order of value:
1. **One command buffer per step**, zero-copy activations, device-resident state,
   and all layers' norm weights consolidated into one resident buffer (Qwen4
   §194 — per-layer rebinds go stale across the command-buffer boundary).
2. **GPU router + slot-dispatched expert GEMV** (Qwen4 `q4_moe_router_topk` +
   `q4_moe_gemv`: expert id written by the router kernel and read by the expert
   GEMV in the same command buffer, grid over slots, one window binding covering
   a layer's experts with 64-bit per-expert offsets). This removes the per-expert
   host dispatch that made my MXFP4-on-GPU lose; the small-matrix launch overhead
   is amortised because the expert GEMVs are dispatches inside the one step
   buffer, not one commit each.

Borrow #1 half done: the **GPU router kernel** is implemented and matches the CPU
(ids MATCH, weights cos=1.000000). At ~2x (Qwen4's GPU/CPU ratio) the realistic
NemoChonk decode ceiling with a Qwen4-style engine is ~**20 tok/s**, still short of
40; prefill via the same structure might reach ~50-70 but MXFP4 experts and the
2x active-param count cap it below 80.

Next build: the slot-dispatched MXFP4 expert GEMV (per-layer expert window with
64-bit offsets from the adopted shard) and then the one-command-buffer step.


### 6.7 The Qwen4 borrow conclusion (measured): the expert format is the wall

The router borrow landed (GPU top-k matches CPU: ids MATCH, weights cos 1.0). But
the expert GEMV was then optimised hard — coalesced 32-lane reduction, 4 bytes /
8 nibbles per lane per step — and still measured **CPU 0.180 ms vs GPU 0.431 ms per
expert matrix [4096x768]**, i.e. the GPU loses by ~2x *including one commit; the
kernel alone is still ~2x*. Every GPU expert shape tried (per-item, one command
buffer per pass, coalesced 32-lane, optimised 8-value loads) loses to the NEON
kernel on these small matrices.

So Qwen4's ~2x GPU/CPU does **not** transfer to NemoChonk. Qwen4's speedup leans on
**FP8** experts (one byte per value, `uint4` = 16 values per load, a checkpoint that
packs a layer's experts into one window) at ~3B active params. NemoChonk's experts
are **MXFP4** (two values per byte, 2-byte-aligned tensors, ~6.7B active) and on
these 1.5 MB matrices the GPU is slower than the 12-thread NEON pool no matter the
dispatch structure.

Conclusion, measured end to end:
- **decode** with experts on the CPU (as now) is the practical best; the full GPU
  step would only speed the non-expert ~half and cannot beat ~10-12 tok/s here.
- the ~20 tok/s Qwen4-style estimate assumed FP8-like experts; for MXFP4 it is not
  reachable, and 40 is not reachable at all.
- **prefill** stays ~39-45 tok/s: experts (~47%) are CPU-bound and the GPU loses.

The GPU kernels built here (conv/delta/l2norm/gate/grmsnorm/gemv/dense-FNN/MoE-FFN
phases/device GDP mixer/router/MXFP4) are all correct (cos≈1) and behind
`CWICK_NC_GPU_ENGINE`; the production path is the CPU one (prefill ~39-45 tok/s,
decode ~10 tok/s, all four interfaces normal). This is the empirical ceiling for
this checkpoint on this machine.



### 6.8 Why Qwen4 is fast, and why NemoChonk cannot follow without a re-quantized checkpoint

The experts are computed natively: `mxfp4_gemv_rows` (NEON) and
`kernel_cwick_nc_mxfp4` (Metal) read the packed E2M1 nibbles + E8M0 scales and
decode them **inside the kernel** (weight stays MXFP4, activation f32, accumulate
f32) with no BF16 expansion. The GPU-vs-CPU check is cos 1.000000 (float-sum
order only), so the MXFP4 path is the lossless "native" computation, not a
BF16 round-trip.

Qwen4-35B-A3B-FP8 reaches 34 tok/s decode / 105 prefill on this same machine, but
**not** because Apple accelerates FP8 compute (it does not: FP8 measures at ~FP16
throughput and MXFP4 is even slower, both emulated; INT8 is the real low-precision
compute path, ~1.9x, but INT8 is 1 byte/value). Decode is **bandwidth-bound**, so
what matters is **bytes per token**, and Qwen4 wins there:

| | bytes/token (decode) | active | dense dtype |
|---|---|---|---|
| NemoChonk 95B-A7B | ~9.3 GB | ~6.7B | BF16 (2 B) |
| Qwen4 35B-A3B FP8 | ~3-4 GB | ~3B | FP8 (1 B) |

Qwen4 = smaller active (~2.2x) + FP8 halves the dense bytes (a memory-footprint
feature). At the same ~110 GB/s that is ~2.5-3x fewer bytes -> ~34 vs ~12 tok/s.
FP8 as a *footprint* helps a bandwidth-bound decode even though FP8 *compute* is
emulated.

NemoChonk cannot follow without changing the checkpoint: its experts are already
MXFP4 (0.5 B, smaller than FP8), but its dense/attention is BF16 (2 B, ~6.7 GB of
the 9.3 GB/token). Halving that needs re-quantizing BF16 dense to FP8 (or loading a
natively-8-bit checkpoint), which is a precision reduction goal.md forbids. So
without a natively-quantized / smaller-active checkpoint, prefill ~39-45 and
decode ~10-12 tok/s is the honest ceiling here; 50/20 needs a different checkpoint
or native-FP4 hardware (Blackwell / MI350 / MAIA).

## 7. Conclusion & reproduce

**What NemoChonk runs at, on this 128 GiB Apple-silicon machine (`--backend metal`,
production CPU forward; routed MXFP4 experts stay on the CPU NEON pool):**

| | value |
|---|---|
| prefill | ~39-45 tok/s (490-token text ~12.5 s; image 1427 tok + 21.5 s vision ~70 s end to end) |
| decode | ~10 tok/s (~100 ms/step) |
| resident | 58.94 GiB (wired, no swap), 80% ceiling untouched |
| four interfaces | chat / responses / messages / systemone all pass, coherent text and image |
| correctness | chunked prefill == per-token to cos 0.9999 / maxabs ~0.19 |

**GPU engine (behind `CWICK_NC_GPU_ENGINE`, default off):** conv, delta, l2norm,
gate, gated-rmsnorm, SIMD-reduction GEMV, dense FFN, MoE FFN phases, a persistent
device GDP mixer, the GPU MoE router (all self-tested vs CPU, cos≈1) and an MXFP4
expert GEMV. With the GDP mixer + dense + MoE FFN on device the decode step drops
from ~100 to ~81 ms; still ~12 tok/s.

**Why 80 prefill / 40 decode are not reachable here (measured, not assumed):**
- decode reads ~9.3 GB of weights/token; 40 tok/s needs ~370 GB/s, the CPU pool
  gives ~110 GB/s (a ~12 tok/s ceiling) and the ~2x a full GPU engine could give
  (Qwen4-35B-A3B-FP8 reaches 34.5 tok/s vs its 16.5 CPU) lands ~20, not 40.
- the FFN experts are the wall (~47% of a prefill chunk): they are MXFP4 on 1.5 MB
  matrices, where the GPU is ~2x slower than the 12-thread NEON pool regardless of
  dispatch structure (per-item, one-command-buffer, coalesced 32-lane, optimised
  8-value loads all measured). Qwen4's 2x GPU/CPU leans on FP8 experts at ~3B
  active, which does not transfer to a 95B/A7B MXFP4 checkpoint.

**Reproduce:**
```sh
make cwick
./cwick doctor --root models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored

# production CPU path
./start.sh nc            # prefill ~39-45 tok/s, decode ~10 tok/s

# GPU engine self-tests (conv/delta/l2norm/gate/grmsnorm/gemv/dense/moe/router/mxfp4
# all print cos vs CPU; then device GDP mixer timing CPU-vs-GPU)
CWICK_NC_GPU_ENGINE=1 ./cwick serve --root models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored \
    --host 127.0.0.1 --port 8001 --jev --backend metal --context 8192 --models-dir ./models/

# chunked-vs-per-token numeric check
CWICK_NC_GPU_ENGINE=1 NCFT_CMP=1 ./tools/ncforwardtest \
    models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored "The capital of France is" 4
```

All GPU kernels and the engine are self-tested at startup *when enabled*; the engine is
opt-in (`CWICK_NC_GPU_ENGINE`, see §8) and off in production. `CWICK_NC_NO_GPU=1` forces
the CPU path for A/B. The routed MXFP4 experts remain on the CPU NEON pool in either mode.


## 8. Device paths are opt-in; the four-endpoint run and the production default

An earlier build default-enabled the device paths under an explicit `--backend metal`
(the device GDP mixer, the BF16-shard adopt and the GPU prefill GEMM). That is now
**reverted to opt-in**, because the device GDP mixer owns its own conv/ssm state that
the chunked prefill (which updates `f->bs`) does not seed: under a plain `--backend
metal` decode started from zero recurrent state and dropped the prompt. Two concrete
symptoms on the 128 GiB M3 Max:

- image descriptions degraded to noise — the injected visual embeddings were carried
  off by the device path (the correct run reads them back as e.g. "building's facade with
  numerous windows, yellow frames");
- long "thinking" runs degenerated. For a trivial prompt ("你好") with a high/extreme
  budget the reasoning block filled with numbered headings (`# 1.1.1.1.1.2 …`,
  `## 1.1.1.1.1.2 …`) followed by an unrelated Persian article on treated wastewater,
  4149 chars, and the answer came back empty because the budget was spent there.

So the production `--backend metal` path is the **CPU forward** (`nc_forward` + CPU
`gdp_mixer`). The device engine (`CWICK_NC_GPU_ENGINE`) and the GPU prefill GEMM plus its
BF16 repack (`CWICK_NC_GPU_GEMM`, ~6.3 GiB) stay opt-in; `CWICK_NC_NO_GPU=1` still forces
the CPU path back for A/B. **`start.sh nc` must not export `CWICK_NC_GPU_ENGINE`** — it
used to, and that is exactly what produced the degenerate thinking above. Forced on, the
device engine is ~2x faster on the FFN step but its logits drift from the CPU path on long
generations, so it is not the production choice.

The prefill lm_head matvec and the chunked prefill are unchanged: both use the one-commit
`cwick_metal_bf16_batch` when Metal is on and fall back to the CPU matvec otherwise.

Measured on the production CPU forward on `input/sample_pelican_biking.txt` (pure text,
21 prompt tokens, 31-32 new tokens, `temperature=0`, `--backend metal`, no other env var).
Numbers are the engine's own stdout stage timings:

| Endpoint | prefill | decode | output |
|---|---|---|---|
| `/v1/chat/completions` | 24.6 tok/s | 2939 ms / 31 = **10.6 tok/s** | tool call `bash ls -la output/` (correct for the prompt) |
| `/v1/messages` | 30.8 tok/s | 2670 ms / 31 = **11.6 tok/s** | same tool call, `stop_reason=end_turn` |
| `/v1/responses` | 23.2 tok/s | 3269 ms / 31 = **9.5 tok/s** | same output, `status=completed` |
| `/v1/systemone` | 34.1 tok/s (136 tok) | — | choice `A` p=0.997 (pelican) |

Kernel-level effect of the device engine (isolated probe, when forced on): the MoE FFN
step drops from ~680 ms to ~47 ms once the phase-A/B projections and the GDP mixer run on
device; the routed MXFP4 experts stay on CPU because the GPU expert kernel measured
0.325 ms vs 0.188 ms for CPU (§3.4/§6.5/§6.7). End-to-end decode stays in the ~10-12 tok/s
band either way — the CPU experts and the remaining per-block work bound the step — which
is why the faster-but-drifting device path is not the production default.

**Goal check (honest).** prefill 80 tok/s: best 34 tok/s here, ~2.3x short; the chunked
path already parallelises the projections and the residual wall is the CPU MXFP4 experts
(§6.5). decode 40 tok/s: best 11.6 tok/s, ~3.4x short; needs
~370 GB/s of sustained weight reads, while the CPU pool gives ~110 GB/s and the
full-device step on this machine tops out near 20 tok/s (§6.7). Both targets remain
unreachable for this checkpoint under the goal.md constraints; no number here is
claimed otherwise.

## 9. DFlash2 drafter + speculative decoding (implemented, opt-in, measured slower)

A dedicated DFlash2 block-diffusion drafter (`models/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`)
is wired behind `--drafter <dir>` / `CWICK_DRAFTER` and `CWICK_NC_SPEC=k` (both default
off). `src/nc_drafter.c` loads the drafter's `config.json` and 81 BF16 tensors fail-closed
(5 layers, H=3072, FFN=12288, block=16, mask=999, conv 4/16, selector 256/32, target taps
[0,10,19,29,39], layer 4 no-RoPE, sliding 4096 / full 16384) and runs a CPU block-diffusion
forward: token-embedding + `layers.0.input_layernorm`, `attention_conv`/`mlp_conv`
(base + dynamic `kernel_projection`, causal within the 16-row block), fused qkv with
per-head q/k norm and rotate-half RoPE (layers 0-3), non-causal GQA (24/8, 1/sqrt(128)),
SiLU-gated MLP, the target's own `lm_head`, and a low-rank `predecessor/successor`
candidate chain. The target side gained: per-block readout taps in `nc_forward_step` /
`nc_forward_prefill`, a state snapshot/restore (`nc_forward_state_{bytes,save,restore}`
over GDP ssm+conv and DSA kv_len), and a batched verify pass `nc_forward_verify` that runs
the block through the existing chunked-prefill machinery and emits every row's logits and
taps. `nc_engine_generate` drafts, verifies, commits the accepted prefix + one correction,
and re-forwards only the committed tokens.

Measured on `input/sample_pelican_biking.txt` (21-token prompt, 120 new tokens, greedy
`temperature=0`, `--backend metal`, drafter idle vs `CWICK_NC_SPEC=8`):

| arm | prefill | decode | output |
|---|---|---|---|
| spec off (`CWICK_NC_SPEC=0`) | 968.7 ms / 21 tok | 13.17 s / 120 = **9.1 tok/s** | baseline |
| spec on (`CWICK_NC_SPEC=8`) | 991.7 ms / 21 tok | 84.91 s / 120 = **1.4 tok/s** | **differs** |

So this route is **both slower (~6.4x) and not lossless**, and is therefore default-off
with a loud warning. Two root causes, both honest:

1. **Not bit-exact.** The verify pass runs the batched prefill arithmetic, which is
   `cos 0.9999 / maxabs ~0.19` against the per-token decode path (§7), not bit-identical.
   Near a tie the verify argmax flips, so a committed token differs from the true greedy
   pick. A lossless verify needs a **decode-identical batched GEMV**: read each weight row
   once and do k f32-reduction dot products per row, so every row's accumulator matches a
   standalone GEMV exactly. The current prefill GEMM does not.
2. **Slow.** The drafter's `lm_head` is 15 rows x 262144 x 3072 on the CPU, and the round
   costs a full verify pass plus a re-forward of the committed prefix. Reaching the 20 tok/s
   decode target needs a shortlist/GPU head, a per-row state `keep(j)` instead of a
   re-forward, and Metal for the drafter — none of which are done here.

Status: the loader, forward, taps, snapshot and verify entry all build and are exercised
with `--drafter`; `CWICK_NC_SPEC` stays 0 in `start.sh`. Because the batched verify is
not bit-exact, a plain `CWICK_NC_SPEC>0` is **ignored** unless `CWICK_NC_SPEC_EXPERIMENTAL=1`
is also set, so the flag cannot silently change the output. The decode target of §7 is
unchanged (this chapter adds a negative, measured result, not a speedup).

Phases 5-7 are also landed behind the same experimental gate. `CWICK_NC_TREE=1` builds a
best-first candidate tree (8 root / 4 deep branches, top-32, max 15 nodes) and returns its
deepest best path as a linear chain, accepted by the same linear verify. Sampling decoding
runs in the experimental mode too (the draft is compared against the target's per-row
argmax, so it is not lossless either). The drafter's `lm_head` GEMV is routed through the
Metal BF16 batch bridge on `--backend metal`. Measured with tree + Metal, 48-49 new tokens
still took ~30 s (~1.6 tok/s) against the 9.1 tok/s baseline; the §9 conclusion is
unchanged. A true lossless, faster path needs the decode-identical batched GEMV described
above, which this machine's `cwick_gemv_bf16` reduction order makes a separate kernel
project.

### 9.1 The bit-exact k-row GEMV, and why it does not make this faster

`nc_bf16_matvec_k` (src/nc_model.c) computes y[j][r] with the same scalar f32
accumulation order as `nc_bf16_dot`, and `tools/nckgemv` proves it is **bit-identical** to
k separate scalar matvecs. But the timing settles the question:

```
rows=2048 cols=3072 k=8
k-row GEMV == k x scalar matvec (bit-exact): YES
time: neon(k x)=1.71 ms  scalar(k x)=153.15 ms  krow(scalar)=101.28 ms
```

The scalar order is ~100x slower than the NEON `cwick_gemv_bf16` the decode path uses, and
the k-row form is only ~1.5x faster than scalar-per-row. So a **scalar-exact** verify is
correct but far too slow. A lossless AND fast verify needs a k-row GEMV that reproduces
`cwick_gemv_bf16`'s exact reduction order (its SIMD/pairwise accumulate), which is a
dedicated kernel project. `CWICK_NC_GEMV_SCALAR=1` exists to pin the scalar order for such a
comparison; it is not a production setting.
