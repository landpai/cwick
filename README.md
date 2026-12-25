<h1 align="center">CWICK</h1>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

**CWICK runs a complete, never-pruned large model on a single Apple Silicon Mac.**
Not a quantized sketch of one, not a distilled stand-in: the whole checkpoint,
every expert on disk, every token decided by the model itself. One C binary with
no third-party dependencies, no conversion step, and no Python — it reads the
checkpoint as published and serves it through an OpenAI-compatible API.

Serve `:8001` · `./cwick run` · [Architecture](docs/ARCHITECTURE.md) ·
[Performance](docs/PERF.md) · [Decisions](docs/DECISIONS.md) ·
[Server reference](docs/SERVER.md) · [Storage](docs/STORAGE.md) ·
[NemoChonk port](docs/NEMOCHONK.md) ·
[Development handoff](AGENTS.md)

The name is the picture: a wick is the narrow thread that lets a large body of
wax burn. Here the wax is an 18–475 GiB weight bank on the SSD, and the wick is
the few gigabytes per token that actually cross the bus.

Fifteen checkpoints are supported end to end today — not by design a closed list,
but each needs its own loader, quantizers, prompt renderer and kernels. Nine are
text/multimodal models; the other six are the image, video, three music and speech
pipelines:

| model | on disk | shape | why it is here |
|---|---|---|---|
| **GLM-5.3-flash** | ≈306 GiB, 62 shards | 45 layers, 288 routed experts, top-8, FP8-E4M3 | the original model, ≈320B parameters |
| **DeepSeek-V4.1-Flash-1017** | ≈475 GiB, 48 shards | 40 layers, 384 routed experts top-6, MLA + FP4 experts + FP8 attention | the largest one that still fits a laptop |
| **MiniMax-M3.1-Flash** | ≈233 GiB, 48 shards | 60 layers (3 dense), 128 experts top-4, NVFP4 experts + FP8 dense | the smallest of the MoE models |
| **DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic** (Qwen3.5-9B) | ≈18 GiB, 4 shards | 32 layers: 24 Gated DeltaNet + 8 GQA, dense BF16, no experts | hybrid linear attention; the only dense text model, held wholly in RAM, and the fastest |
| **Inkling-2-Mini** | ≈18.18 GiB, 1 shard | 24 stored layers, loop core run 3×, 128 experts top-8, NVFP4/MXFP8 + vision tower | complete text+image understanding with packed experts resident in 18.19 GiB |
| **WeMM-Video-35BA3B** | ≈67.39 GiB, 17 shards, full BF16 | Qwen3.5-MoE text backbone: 40 layers (30 Gated DeltaNet + 10 GQA), 256 experts top-8; 27-layer ViT vision tower; Whisper + Q-Former audio tower; native video decode | text+image+audio+video understanding |
| **Qwen4-35B-A3B-FP8** | ≈56 GiB, 33 shards, FP8 routed experts + BF16 dense | 40 layers: 30 linear-attention (Gated DeltaNet) + 10 full attention, 256 experts top-8, hyper-connections (count 4 / lowrank 256), PLE n-gram; the same Qwen-ViT tower as WeMM | text+image+video understanding; the native FP8 checkpoint, run whole |
| **NemoChonk-Nano-95B-A7B-Uncensored** | ≈59 GiB, 4 shards, MXFP4 experts + BF16 dense | Mistral-style 95B-A7B MoE, packed MXFP4 experts decoded natively on NEON and BF16 elsewhere; 8 DSA layers (f32 K/V row of 256 per position); vision tower | text+image understanding; streams its packed experts from SSD (≈10–12 tok/s decode, ≈34–45 tok/s prefill on `--backend metal`) |
| **Muse-Glimmer-1.5-30B-Uncensored** | ≈56 GiB, 12 shards, BF16 | dense 52-layer decoder (6656 wide, 32 Q / 2 KV heads, 3 sliding + 1 full NoPE layer) + 50-layer ViT-G/14 with 2×2 pixel shuffle | text+image+video understanding; resident and wired (≈65–84 tok/s text prefill, ≈6.8 tok/s steady decode on `--backend metal`; whole-step Metal decode is at ≈90% of the 400 GB/s memory bus) |
| **minimind-3o-moe** | ≈0.77 GiB, BF16 (text + SigLIP2) | 8-layer ChatML decoder (768 wide, 8 Q / 4 KV, per-head Q/K RMSNorm) with a 4-expert top-1 SwiGLU MoE, plus a 12-layer SigLIP2 P32-256 tower (64 patch rows) | text+image understanding; the whole checkpoint is wired resident (≈2.2–2.6k tok/s image-prefill, ≈3.6k tok/s on a 236-token decision prefill, ≈465–490 tok/s decode under `--backend metal`; f32-prepacked CPU QKV/O plus batched Metal MoE) |
| **MiniMax-H3-Image** | ≈190 GiB, two trees | Qwen3-VL conditioner → 50-layer DiT → tiled ViT VAE | text-to-image and image editing behind the OpenAI image API |
| **MiniMax-H3** | ≈72 GiB resident (Ref2VA subset) | 50-layer DiT (hidden 5376, 24 video latents) → tiled video VAE + audio VAE → mp4 | text- and reference-image-to-video behind the async `/v1/videos` job API |
| **MiniMax-Music3** | ≈27.01 GiB wired | Qwen3 global LM → RVQ depth decoder → flow DiT → Flow-VAE → 32 kHz stereo | text-to-music and reference-latent cover behind async `/v1/generate` |
| **YuE2-3B** | ≈6.76 GiB BF16 + ≈0.49 GiB FP32 decoder | 28-layer Mixture-of-Transformers: ABC/codec AR → 64-channel flow-matching NAR → Oobleck VAE | lyrics/ABC-conditioned instrumental and vocal music at 48 kHz stereo |
| **ACE-Music-V1-Flash** | ≈10 GiB resident (3.63 GiB LM + 0.19 GiB loop state + 5.47 GiB DiT + 0.67 GiB decoder) | looped Qwen3.5-2B LM (24 layers, loop depth 2) → two 24-layer Qwen3.5 text towers → 24-layer DiT flow → folded 2-D audio decoder | caption + timed-lyric text-to-music at 48 kHz stereo behind async `/v1/generate` |
| **Sophon-Realtime-32B-Tag** | ≈42 GiB | 64-layer FP8 thinker → talker → flow + HiFT, 24 kHz | full-duplex speech over a WebSocket, hearing and speaking in the same turn |

One model is resident at a time across **all fifteen checkpoints**: the image, video,
music and speech pipelines are hot-switched through the same `/v1/models/switch`
as the text/multimodal backends, and each releases the previous pipeline before
loading. The quality rule is not negotiable and is enforced at load time for the
text/multimodal models:
**top-k is the model's own `num_experts_per_token`** (never reduced), experts
are never pruned, embeddings are never tied, and a missing shard fails closed
instead of quietly running a smaller model.

# Contents

- [Why](#why)
- [How this was built: an agent in a loop](#how-this-was-built-an-agent-in-a-loop)
- [Supported hardware](#supported-hardware)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Usage](#usage)
  - [Text + image with Inkling-2-Mini](#text--image-with-inkling-2-mini)
  - [Qwen4 text + image + video input](#qwen4-text--image--video-input)
  - [WeMM multimodal input](#wemm-multimodal-input)
  - [Muse-Glimmer text, image and video input](#muse-glimmer-text-image-and-video-input)
  - [Music generation with MiniMax-Music3, YuE2-3B and ACE-Music-V1-Flash](#music-generation-with-minimax-music3-yue2-3b-and-ace-music-v1-flash)
- [Configuration](#configuration)
- [API](#api)
- [Models, context and memory](#models-context-and-memory)
- [Long prompts and the prefix cache](#long-prompts-and-the-prefix-cache)
- [Thinking, streaming and tools](#thinking-streaming-and-tools)
- [Image, video, music and speech pipelines](#image-video-music-and-speech-pipelines)
- [Speed](#speed)
- [Verification](#verification)
- [Detailed Guides](#detailed-guides)
- [FAQ](#faq)
- [Directory Layout](#directory-layout)
- [License](#license)

## Why

The experiment is whether a complete engine for specific checkpoints can be
**designed and written from zero by an AI agent** — loader, quantizers, kernels,
server, web console — instead of adapted from a general-purpose runtime, and
whether that agent can then improve it on its own: optimize → compile → deploy →
feedback, each turn ending in a number rather than an opinion. The engine is the
output of that loop, and the loop is why it exists at this size at all.

Two commitments follow from that, and everything else is downstream of them.
**The checkpoint runs whole** — no pruning, no reduced top-k, no lowered precision — on
a 128 GiB machine, with the SSD treated as part of the memory hierarchy rather than an
exception. And **the same resident model answers two ways**: an OpenAI-compatible chat
API, and a typed decision read out of one prefill's distribution, so the deployed model
becomes a probability-based decision service without retraining, re-weighting or a
different call stack.

Everything below is a reason it has to look the way it does:

* The best open weights now fit on machines people can own: 233–475 GiB of
  weights on a 128 GiB laptop is a scheduling problem, not a reason to ship a
  smaller model.
* MoE models tolerate aggressive expert quantization far better than dense ones,
  so the sparse part can live on disk while the arithmetic stays exact where it
  matters.
* An inference engine specialized for a small set of checkpoints can be far
  simpler, and far more honest about its numbers, than a general-purpose runner.

## How this was built: an agent in a loop

The work was split the way the loop needs it: the human set the brief and judged
the verdicts; the agent wrote the loader, the kernels, the server, and the loop
that measures them. No part of it was ported from a general-purpose engine.

What made that possible is not code generation. It is that every change goes
through the same loop, and the loop is cheap enough to run dozens of times a day:

```
   hypothesis ──► optimize ──► compile ──► anchor ──► real-hardware bench
        ▲                                                      │
        └────────────── feedback ◄── deploy (serve) ◄──────────┘
```

* **optimize / compile** — one change at a time, behind a flag that defaults off,
  so the comparison arm is the same binary.
* **anchor** — a fixed prompt must produce the same top-1 token id and logit.
  This is what makes "faster" meaningful; without it a kernel that computes
  garbage is also 3× faster.
* **real-hardware bench** — this pool, this SSD, this memory ceiling. Every number
  in this document came from this machine, with its conditions written next to it.
* **deploy → feedback** — a running serve's `/v1/metrics` and request log are the
  next hypothesis' input: which phase grew, which cache stopped hitting, which
  request spent its time queued behind a single long prefill.

The output is a list of changes that survived and a longer list that did not
([docs/DECISIONS.md](docs/DECISIONS.md)). Three that survived were found by the
loop, not by a plan: attention's inner loop vectorised (398 → 30 ms per token),
expert reads overlapped with compute (io 96 → 50 ms per token), the FP8 dense GEMM
tiled 4×4 (96 → 400 GMAC/s). Three that did not looked obvious and measured
slower: a speculative prefetcher, sorting expert reads by file offset, and copying
the dense weights into anonymous memory.

The loop can be run without a human in it — `make test`, one fixed anchor, one
benchmark command — which is the actual point. A verdict is a file, not a feeling.

## Supported hardware

* **Apple Silicon**, with 128 GiB as the design point. The planner reads the
  machine's RAM at startup, puts the ceiling at 80% of it, and fills the expert
  cache with whatever the resident spine and the KV cache leave over; the rest of
  the bank stays on the SSD. Steady state sits under that ceiling, which is what
  keeps `swap` flat instead of climbing into the tens of gigabytes and keeps the
  compressor off the pages every token touches.
* **Smaller Macs** work through the same path — SSD streaming is not a fallback
  mode, it is how every model larger than RAM runs.
* **Metal** accelerates GLM, DeepSeek, Qwen3.5, Inkling-2-Mini, Qwen4, WeMM and
  NemoChonk
  (expert GEMV, batched projections, packed Inkling experts, Qwen4's batched
  experts and lm_head; on Qwen4 Metal is a measured parity, not a decode win)
  and is the default on Apple
  Silicon; `--backend cpu` forces the CPU path. At startup it raises the GPU
  wired-memory ceiling to 80% of RAM
  and wires the inference state — KV cache, indexer pools, recurrent state — so
  the pages every token touches are neither compressed nor swapped. Expert blobs
  that live in the GPU arena are bound to the next dispatch without a copy, which
  is the whole reason unified memory is worth using here. The H3 image and video
  transformers also use Metal tensor-core GEMMs; the video path falls back per
  call with `CWICK_H3V_GPU=0` when a shape is unsupported. The MiniMax-M3.1 text
  backend stays on the CPU pool: its kernels measured *slower* on the GPU at
  these shapes, and the numbers are in [docs/DECISIONS.md](docs/DECISIONS.md)
  rather than hidden behind a flag.
* **NVIDIA and ROCm are not supported.** This is a deliberately narrow engine for
  one machine class.

## Architecture

```text
client (curl / coding agent / desktop chat app / web console / WebSocket)
  └── HTTP :8001 ──► server.c
        ├── /v1/chat/completions ──► queue (single slot, arrival order)
        │        └── engine.c ──► render prompt, prefill, decode, sample
        │              ├── GLM-5.3-flash : spine.c  attention.c  moe.c  pfx.c
        │              ├── DeepSeek-V4.1  : ds_model.c  ds_ops.c  ds_quant.c
        │              ├── MiniMax-M3.1   : mm_model.c  mm_prompt.c
        │              ├── Qwen3.5-9B     : q35_model.c  q35_prompt.c  q35_gpu.c
        │              ├── Inkling-2-Mini : ik.c  ik_engine.c  ik_prompt.c  ik_vision.c
        │              ├── Qwen4-35B-A3B-FP8 : q4_model.c  q4_forward.c  q4_engine.c
        │              ├── NemoChonk-Nano-95B-A7B : nc_model.c  nc_forward.c  nc_engine.c
        │              │        └── nc_vision.c  nc_prompt.c  nc_tok.c  (MXFP4 experts on NEON)
        │              │        └── wemm_vision.c + wemm_media.c  (shared Qwen-ViT, image+video frames)
        │              └── WeMM-Video-35BA3B : wemm_model.c  wemm_engine.c  wemm_prompt.c
        │                       └── wemm_vision.c  wemm_audio.c  wemm_media.c  wemm_decode.m
        │                            native image/audio/video decode → ordered media embeddings
        ├── /v1/images/{generations,edits} ──► h3.c ──► text encode → DiT → tiled VAE
        ├── /v1/videos ──► h3v.c ──► text encode → Ref2VA DiT → tiled video VAE + audio VAE → mp4
        ├── /v1/generate ──► music.c / yue2*.c / ace_*.c ──► Music3 flow, YuE2 AR/NAR + VAE or ACE LM + DiT + decoder → WAV
        ├── /v1/realtime (WebSocket) ──► ws.c + rt_realtime.c ──► VAD + session state
        │        └── rt_audio.c → rt_thinker.c → rt_talker.c → rt_flow.c → rt_hift.c
        ├── /v1/systemone ──► jev.c ──► one prefill, read the distribution
        ├── /v1/metrics  /v1/models  /v1/config  /v1/logs/stream
        ├── /v1/hub/*    ──► hub.c (download jobs, model catalog)
        │        └── answered while the slot is busy — this is how a 30-minute
        │            prefill stays watchable
        └── /  ├── web/     single-page console, embedded at build time
                ├── apps/   five H5 apps, one sqlite file each (store.c)
                └── models/ downloaded checkpoints, scanned at startup

state on this machine
  ├── resident : bf16 spine + KV cache + indexer pools   (wired, never swapped)
  ├── experts  : pin cache in shared memory + F_NOCACHE reads from the SSD
  ├── snapshot : pfx.c checkpoints under --prefix-cache-dir, replayed not re-prefilled
  └── compute  : pool.c (NEON threads) or metal.c (zero-copy arena blobs)
```

- **Language and dependencies**: C11 plus a few Objective-C files for the Metal
  bridge and native media decode. It links nothing but macOS system frameworks —
  Accelerate, Metal, CoreImage, ImageIO, CoreGraphics, AVFoundation, AudioToolbox,
  CoreMedia and VideoToolbox — and the system `sqlite3`. No Python, no
  BLAS, no runtime conversion step. `.pt` speech tensors are read in place by a
  small pure-C zip/pickle reader (`rt_torch.c`); no checkpoint is converted.
- **One binary, four subcommands**: `setup` (synthetic verification model), `run`
  (one prompt, or a batch-decode harness), `serve` (the API server), `doctor`
  (read every resident byte and print the plan).
- **The web console is compiled in** (`src/webui_embed.c`), so `--web` needs no
  assets on disk and no second process; the apps are files under `apps/`, served
  by the same server and stored in sqlite.
- **One model resident at a time across all thirteen checkpoints.** That is a bandwidth
  decision, not a missing feature: two generations would halve each other's
  cache. Switching to the image, video, music or speech model releases the
  text/multimodal engine first, and switching back releases it again.

## Quick Start

### 0. Prerequisites

- macOS on Apple Silicon, and `clang`. Nothing else — see
  [Supported hardware](#supported-hardware) for the memory design point.
- A checkpoint: ~18 GiB (Qwen3.5 or Inkling-2-Mini), ~56 GiB (Qwen4),
  ~59 GiB (NemoChonk), ~67.39 GiB (WeMM), ~233 GiB (MiniMax), ~306 GiB (GLM) or
  ~475 GiB (DeepSeek)
  of SSD free for text/multimodal models; the image model needs ~190 GiB, the video model ~72 GiB
  resident (Ref2VA subset; the full root holds both partitions), MiniMax-Music3
  ~27.01 GiB wired, YuE2-3B ~6.76 GiB plus its ~0.49 GiB companion decoder,
  and the speech model ~42 GiB. Download each as published — there is no
  conversion step.

### 1. Build and test

```sh
git clone <this repo> cwick
cd cwick
make            # builds ./cwick
make test       # the verification suite: engines, sampler, prefix cache, server, apps
```

### 2. Fetch a checkpoint

`download_model.sh` is curl plus bash — it resumes from the byte it reached,
handles single files above 100 GiB, and prints one progress line for the whole
repository instead of one bar per shard:

```sh
# what a repository contains and how big it is, without downloading anything
./download_model.sh deepseek-ai/DeepSeek-V4.1-Flash-1017 --list

# 48 shards, weights and config only, into the directory start.sh expects
./download_model.sh deepseek-ai/DeepSeek-V4.1-Flash-1017 \
    -o ./deepseek-ai/DeepSeek-V4.1-Flash-1017 \
    --include '*.safetensors' '*.json' -j 2
```

A downloaded directory already *is* a model root: `config.json` plus shards is
all the loader needs, and the contract validator will refuse a checkpoint whose
quality knobs were tampered with.

For the text+image model:

```sh
./download_model.sh thinkingmachines/Inkling-2-Mini \
    -o ./models/thinkingmachines/Inkling-2-Mini \
    --include '*.safetensors' '*.json' -j 2
```

For the native-FP8 text+image+video model:

```sh
./download_model.sh Qwen/Qwen4-35B-A3B-FP8 \
    -o ./models/Qwen/Qwen4-35B-A3B-FP8 \
    --include '*.safetensors' '*.json' -j 2
```

For the full-BF16 text+image+audio+video model:

```sh
./download_model.sh tencent/WeMM-Video-35BA3B \
    -o ./models/tencent/WeMM-Video-35BA3B \
    --include '*.safetensors' '*.json' -j 2
```

For the MXFP4 text+image model (Mistral-style MoE, streamed from SSD):

```sh
./download_model.sh OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored \
    -o ./models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored \
    --include '*.safetensors' '*.json' 'tekken.json' -j 2
```

For the dense BF16 text+image+video model (the 30B one, kept resident and wired):

```sh
./download_model.sh OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored \
    -o ./models/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored \
    --include '*.safetensors' '*.json' -j 2
```

### 3. Serve

```sh
sh ./start.sh glm              # GLM-5.3-flash,      0.0.0.0:8001, 500K context
sh ./start.sh deepseek         # DeepSeek-V4.1-Flash, same
sh ./start.sh minimax          # MiniMax-M3.1-Flash, 32K context (its KV is 2.3 KiB/position/layer)
sh ./start.sh qwen3.5-9b       # Qwen3.5-9B, 128K context (dense BF16, 18 GiB wired resident at load)
sh ./start.sh wemm            # WeMM-Video-35BA3B, 131072 context, --backend metal
sh ./start.sh qwen4           # Qwen4-35B-A3B-FP8, 500K context, --backend metal
sh ./start.sh nc              # NemoChonk-Nano-95B-A7B, 8192 context, --backend metal (CPU forward)
sh ./start.sh muse            # Muse-Glimmer-1.5-30B-Uncensored, 131072 context, --backend metal

# Optional DFlash2 drafter (EXPERIMENTAL, opt-in, default off: measured ~6.4x slower and
# not bit-identical to the per-token decode path — see docs/NEMOCHONK.md §9):
./cwick serve --root ./models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored \
  --drafter ./models/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 \
  --backend metal --context 8192 --port 8001 --jev   # CWICK_NC_SPEC=8 + CWICK_NC_SPEC_EXPERIMENTAL=1 to draft

# Inkling-2-Mini has its own multimodal server configuration.
./cwick serve --root ./models/thinkingmachines/Inkling-2-Mini \
  --backend metal --context 32768 --port 8001 --web --jev

# WeMM without start.sh (same context and backend):
./cwick serve --root ./models/tencent/WeMM-Video-35BA3B \
  --backend metal --context 131072 --port 8001 --web --jev
```

The Qwen3.5 checkpoint is announced to clients as
`DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic` — that is the name to put in the
`model` field and the one `GET /v1/models` reports. Its internal `model_type`
tags (`qwen3_5` / `qwen3_5_text`) only select the kernels and are also accepted
for compatibility, but are no longer the advertised name.

`start.sh` also passes `--rt`, `--img`, `--videos` and repeatable `--music`,
registering the speech, image, video and all three music pipelines. `POST /v1/images/...`,
`POST /v1/videos` and `POST /v1/generate` load their pipeline on first use through
the same one-model swap gate; an explicit `POST /v1/models/switch` (or the
settings panel) works too. `/v1/realtime` still needs a switch to
`Sophon-Realtime-32B-Tag`. These routes answer 503 while another pipeline is
resident or busy — see
[Image, video, music and speech pipelines](#image-video-music-and-speech-pipelines).

`start.sh` is the recommended entry point: it turns on the prefix cache, the web
console, LAN sharing, the model directories and a password, all of which are
easy to forget one at a time. Without a script the same server is:

```sh
./cwick serve --root ./zai-org/GLM-5.3-Flash --port 8001 --web --prefix-cache-dir ./pfxcache
```

The binary's own default port is 8000; `start.sh` serves 8001. Switching models
later needs no restart — `POST /v1/models/switch` unloads one and loads another
in the same process. `--rt <dir>` registers the speech pipeline in the same way;
after switching to `Sophon-Realtime-32B-Tag`, WebSocket clients connect to
`/v1/realtime?model=Sophon-Realtime-32B-Tag`. The H5 TeachMe app is at
`/apps/teachme/`. See [docs/REALTIME.md](docs/REALTIME.md).

## Usage

### Serve, run, inspect

```sh
./cwick run    --root ./zai-org/GLM-5.3-Flash --prompt "Explain MoE routing" --max-new 128
./cwick serve  --root ./zai-org/GLM-5.3-Flash --port 8001 --web --prefix-cache-dir ./pfxcache
./cwick doctor --root ./zai-org/GLM-5.3-Flash     # reads every resident byte and reports the plan
```

### Chat over HTTP

```sh
# single-user login (start.sh sets the password to cwick-local)
TOKEN=$(curl -s localhost:8001/v1/auth/login -H 'Content-Type: application/json' \
  -d '{"password":"cwick-local"}' | sed -n 's/.*"token":"\([^"]*\)".*/\1/p')

curl -N localhost:8001/v1/chat/completions \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.3-flash","stream":true,"max_tokens":128,
       "messages":[{"role":"user","content":"Explain MoE routing in one paragraph."}]}'
```

Streaming and non-streaming use the same request; `reasoning_effort` adds a
thinking depth, and a `tools` array turns the reply into `tool_calls`. Any
OpenAI-compatible client works — a desktop chat app, a coding agent, or the
built-in console. `POST /v1/responses` is the same engine in the Responses
dialect (`input` items in, a `response` object or `response.*` events out), for
clients that speak that API; the field and event lists are in
[docs/SERVER.md](docs/SERVER.md#responses-api). `POST /v1/messages` is the
Anthropic one — the shape Claude Code speaks — with `system`, content blocks,
`tool_use`/`tool_result`, `thinking.budget_tokens` and a
`message_start…message_stop` stream. All three dialects reach the same engine,
and both named API keys and `x-api-key` authenticate them. The built-in console
speaks all three: its **接口** selector decides which endpoint the next turn goes
to, and every dialect feeds the same bubbles, tool cards and stats line.

### Text + image with Inkling-2-Mini

`Inkling-2-Mini` accepts text and local images through all four interfaces. A
turn may contain several images, and an image-only turn is valid. Image inputs
are base64 data or `data:image/...;base64,...` URLs; remote HTTP URLs are
rejected. The same vision tower and image-placeholder expansion are used by
Chat Completions, Responses, Anthropic Messages and System One.

```sh
IMAGE=$(base64 -i corn.jpg | tr -d '\n')

# OpenAI Chat Completions
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"Inkling-2-Mini\",\"max_tokens\":128,
       \"messages\":[{\"role\":\"user\",\"content\":[
         {\"type\":\"text\",\"text\":\"What vegetable is shown? Reply with one word.\"},
         {\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64,$IMAGE\"}}]}]}"

# OpenAI Responses
curl -s http://127.0.0.1:8001/v1/responses \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"Inkling-2-Mini\",\"max_output_tokens\":128,
       \"input\":[{\"role\":\"user\",\"content\":[
         {\"type\":\"input_text\",\"text\":\"What vegetable is shown? Reply with one word.\"},
         {\"type\":\"input_image\",\"image_url\":\"data:image/jpeg;base64,$IMAGE\"}]}]}"

# Anthropic Messages
curl -s http://127.0.0.1:8001/v1/messages \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"Inkling-2-Mini\",\"max_tokens\":128,
       \"messages\":[{\"role\":\"user\",\"content\":[
         {\"type\":\"text\",\"text\":\"What vegetable is shown? Reply with one word.\"},
         {\"type\":\"image\",\"source\":{\"type\":\"base64\",
           \"media_type\":\"image/jpeg\",\"data\":\"$IMAGE\"}}]}]}"

# System One: one prefill, no generated tokens, stream/thinking stay disabled
curl -s http://127.0.0.1:8001/v1/systemone \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"Inkling-2-Mini\",\"state\":\"Image input.\",
       \"images\":[\"data:image/jpeg;base64,$IMAGE\"],
       \"questions\":{\"vegetable\":{\"type\":\"choice\",
         \"instructions\":\"What vegetable is shown in the image?\",
         \"criteria\":[\"corn\",\"carrot\",\"potato\"]}}}"
```

The three chat dialects also stream image-bearing turns with their normal SSE
event shapes. Tool results and function-call outputs can carry images in the
same request history. The bundled Web console supports multi-image selection,
paste, drag-and-drop, preview/removal and image-only turns; image blobs are kept
in IndexedDB with a 64 MiB cap while localStorage stores only references, so
history replays after reload. Its System One mode sends the same ordered image
list and disables stream, tools and thinking.

Inkling keeps the complete model: all 24 stored layers, the three loop passes,
128 experts and top-8. Packed NVFP4/MXFP8 experts remain resident (18.19 GiB
wired); image prefill materializes only active experts into temporary BF16
buffers, and decode uses packed Metal. See
[docs/PERF.md](docs/PERF.md) for full-chain measurements and
[docs/DECISIONS.md](docs/DECISIONS.md) §118 for the numerical-policy rationale.

### Qwen4 text + image + video input

`Qwen4-35B-A3B-FP8` accepts text, images and video through all four interfaces
(**no audio tower** — an audio attachment is refused with 400). It runs the
published FP8 checkpoint whole: 40 layers, 256 experts top-8, no pruning and no
change of precision. The three chat dialects preserve content-part order and
System One uses ordered top-level media arrays — the same shapes WeMM uses, minus
`audio`:

| interface | Qwen4 media shape |
|---|---|
| `POST /v1/chat/completions` | `messages[].content[]`: `image_url` (`image_url.url`), `input_video` (`video_url`) |
| `POST /v1/responses` | `input[].content[]`: `input_image` (`image_url`), `input_video` (`video_url`) |
| `POST /v1/messages` | `messages[].content[]`: `image` and `video` blocks with `source:{"type":"base64","media_type":"…","data":"…"}` |
| `POST /v1/systemone` | top-level `images` and `videos` arrays of inline payloads |

All media must be inline base64 or a base64 data URL; remote HTTP(S) URLs are
rejected. Images go through ImageIO; video frames are decoded with bounded
AVFoundation/VideoToolbox extraction and the audio track is dropped. The visual
tower is the same Qwen-ViT stack as WeMM, bound under Qwen4's own `model_type`.

```sh
IMAGE=$(base64 -i image.jpg | tr -d '\n')
VIDEO=$(base64 -i clip.mp4 | tr -d '\n')

# One ordered Chat Completions turn with text + image + video.
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"Qwen4-35B-A3B-FP8\",\"max_tokens\":128,
       \"messages\":[{\"role\":\"user\",\"content\":[
         {\"type\":\"text\",\"text\":\"Describe the image and the video together.\"},
         {\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64,$IMAGE\"}},
         {\"type\":\"input_video\",\"video_url\":\"data:video/mp4;base64,$VIDEO\"}]}]}"

# System One reads a typed decision from one prefill, no decode.
curl -s http://127.0.0.1:8001/v1/systemone \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"Qwen4-35B-A3B-FP8\",\"state\":\"Video input.\",
       \"images\":[\"data:image/jpeg;base64,$IMAGE\"],
       \"videos\":[\"data:video/mp4;base64,$VIDEO\"],
       \"questions\":{\"person\":{\"type\":\"noul\",\"instructions\":\"Does a person move in the video?\"}}}"
```

Chat, Responses and Messages also stream image-bearing turns with their normal
SSE event shapes. The System One adapter is `wemm-chat-closed` — the same ChatML
grammar as WeMM, so the decision readout sees the correct assistant header. See
[docs/DECISIONS.md](docs/DECISIONS.md) §150 for the four-endpoint measurements and
§162 for the prefill work. Qwen4's GDN/conv/PLE recurrence is one-way, so its
prefix snapshot is captured inside prefill and replayed, never rewound.

### WeMM multimodal input

`WeMM-Video-35BA3B` accepts text, images, audio and video through all four
interfaces. The three chat dialects preserve content-part order, so text and
multiple media attachments can be interleaved. System One uses ordered top-level
media arrays:

| interface | WeMM media shape |
|---|---|
| `POST /v1/chat/completions` | `messages[].content[]`: `image_url` (`image_url.url`), `input_audio` (`input_audio.data` + `format`), `input_video` (`video_url`) |
| `POST /v1/responses` | `input[].content[]`: `input_image` (`image_url`), `input_audio` (`input_audio.data` + `format`), `input_video` (`video_url`) |
| `POST /v1/messages` | `messages[].content[]`: `image`, `audio` and `video` blocks, each with `source:{"type":"base64","media_type":"…","data":"…"}` |
| `POST /v1/systemone` | top-level `images`, `audios` and `videos` arrays of inline payloads |

Every attachment must be inline base64 or a base64 data URL. Remote HTTP(S) URLs
are rejected and never fetched. Images decode through ImageIO; video uses bounded
native frame extraction through AVFoundation/VideoToolbox; audio is extracted with
AVAssetReader and downmixed/resampled by AudioToolbox to mono 16 kHz PCM for the
Whisper + Q-Former tower.

```sh
IMAGE=$(base64 -i image.jpg | tr -d '\n')
AUDIO=$(base64 -i clip.wav | tr -d '\n')
VIDEO=$(base64 -i clip.mp4 | tr -d '\n')

# One ordered Chat Completions turn with all three media types.
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"WeMM-Video-35BA3B\",\"max_tokens\":128,
       \"messages\":[{\"role\":\"user\",\"content\":[
         {\"type\":\"text\",\"text\":\"Describe the image, audio and video together.\"},
         {\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64,$IMAGE\"}},
         {\"type\":\"input_audio\",\"input_audio\":{\"data\":\"data:audio/wav;base64,$AUDIO\",\"format\":\"wav\"}},
         {\"type\":\"input_video\",\"video_url\":\"data:video/mp4;base64,$VIDEO\"}]}]}"
```

System One still performs **one prefill per question and no decode**; streaming,
tools and thinking stay disabled. The bundled Web console supports multiple
image, audio and video uploads with preview/removal and history replay across the
three chat dialects and System One.

### Muse-Glimmer text, image and video input

`Muse-Glimmer-1.5-30B-Uncensored` is the dense 30B checkpoint: 52 text layers
(6656 wide, 32 Q / 2 KV heads, three sliding-window layers then one full NoPE
layer) plus a 50-layer ViT-G/14 tower. It accepts text, images and video through
`/v1/chat/completions`, `/v1/responses`, `/v1/messages` and `/v1/systemone`;
attachments are inline base64 or data URLs, and remote URLs are rejected.

```sh
IMAGE=$(base64 -i input/sample_1024.png | tr -d '\n')

curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"Muse-Glimmer-1.5-30B-Uncensored\",\"max_tokens\":256,
       \"reasoning_effort\":\"medium\",
       \"messages\":[{\"role\":\"user\",\"content\":[
         {\"type\":\"text\",\"text\":\"用两句话中文描述这张图片。\"},
         {\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,$IMAGE\"}}]}]}"
```

The answer is the checkpoint's own `to=ROLE` record stream: `to=self` is
reasoning, `to=user`/`to=commentary` is content, any other recipient is a tool
call, and `<|eom|>`/`<|eot|>`/`<|start|>` are framing that never reaches the
wire. Every streamed delta is a complete UTF-8 string (a CJK character split
across two byte-level tokens is held for the next delta), and thinking off still
streams per token instead of delivering the whole answer in one late frame —
both are pinned by `test_muse_stream_split`, with numbers in
[docs/MUSE.md](docs/MUSE.md). Thinking depth follows the same request field as
the other backends; the engine writes the trained close record when the budget
runs out, so a capped turn answers instead of returning an empty `content`.

### Music generation with MiniMax-Music3, YuE2-3B and ACE-Music-V1-Flash

Register the converted Music3 checkpoint with `--music` (or
`CWICK_MUSIC_MODEL`). It uses the same single resident slot as text, image,
video and realtime: the first valid `/v1/generate` request releases the old
pipeline, maps and wires the 27.01 GiB music model, then runs the job on a
worker thread.

```sh
./cwick serve --root ./models/thinkingmachines/Inkling-2-Mini \
  --backend metal --context 32768 --port 8001 --web \
  --music ./models/MiniMaxAI/MiniMax-Music3
```

`POST /v1/generate` accepts the local Music3 fields `prompt` (music
description), `lyrics`, `duration`/`seconds`, `steps`, `seed`, `cfg_scale`,
`temperature` and `top_k`. It also accepts the useful Suno-style fields
`style`, `title`, `customMode`, `instrumental` and `audioWeight`. In
`customMode:true`, `style` becomes the music description and `lyrics` (or
`prompt`) becomes the sung text; `instrumental:true` forces an instrumental
directive. `style` is capped at 4000 bytes and should be an English Structured
Caption with Global Metadata / Vocal Details / Arrangement sections: the Vocal
Details section is what asks for a lead singer. A bare tag list such as
`warm acoustic pop, 96 BPM` is accepted but gives the model no vocal contract
and usually returns instrumental audio. The response is HTTP 200 with both a
Suno-style envelope and the local job object:

```sh
curl http://127.0.0.1:8001/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"MiniMax-Music3","customMode":true,"instrumental":false,
       "style":"warm acoustic pop, 96 BPM","title":"Morning Light",
       "lyrics":"[Verse]\nMorning light\n[Chorus]\nSoftly we breathe",
       "duration":20,"steps":30,"seed":7}'
```

```json
{"code":200,"msg":"success","data":{"taskId":"music_12_1","id":"music_12_1","status":"queued"}}
```

Poll `GET /v1/generate/{id}` (or the Suno-style alias
`GET /v1/generate/record-generation?id=...`) and download the finished file from
`GET /v1/generate/{id}/content`. The result is a 32 kHz, 16-bit stereo WAV.
Details include `stage_history`, `timing`, output bytes/duration and
`content_url`. stdout logs every phase: load, tokenize, reference encode,
global LM, depth, condition, flow, vocoder and WAV.

Cover mode uses `task:"cover"` with `audio`/`reference_audio` containing a
base64 or data-URL WAV, or the `POST /v1/generate/upload-cover` alias. A
completed local output can be reused with `taskId` + `audioId` (both are the
local job id). Music3 is a generation model rather than a source-separation
model, so cwick's cover path encodes the reference with the Flow-VAE encoder,
generates a new latent, and blends the reference latent back with
`audioWeight` (default `0.85`, `1.0` is closest to reconstruction). Remote HTTP
`uploadUrl` values, callbacks and the other Suno-only controls are rejected
rather than silently ignored.

YuE2-3B is a second selectable backend on the same route. Register its parent
checkpoint and optional companion decoder with another `--music`; at most three
music targets are accepted across Music3, YuE2-3B and ACE-Music-V1-Flash:

```sh
./cwick serve --root ./models/tencent/WeMM-Video-35BA3B \
  --backend metal --context 32768 --port 8001 --web \
  --music ./models/MiniMaxAI/MiniMax-Music3 \
  --music ./models/m-a-p/YuE2-3B
```

The decoder is resolved from `CWICK_YUE2_VAE`, then from the sibling
`../YuE2-Vae` directory. A parent without its required tokenizer, generation
config, weights or decoder is reported incomplete and is not switched in.
`GET /v1/config` exposes all three entries in `music_models`, including `backend`,
`vae_dir`, `complete` and `loaded`; `/v1/models/switch` and the settings/App5
selectors hot-switch between `MiniMax-Music3`, `YuE2-3B` and `ACE-Music-V1-Flash`
through the same single resident slot.

YuE2 accepts `style` or `prompt`, `lyrics`, `duration`/`seconds`, `steps`,
`seed`, `instrumental`, `cot` (`full`, `melody` or `off`), optional explicit
`abc`, `cfg_scale`, and phase-specific `abc_sampling` / `semantic_sampling`
objects. Instrumental requests must not contain sung text. `steps` defaults to
32 midpoint ODE steps; weights stay BF16, the decoder stays FP32, and no
pruning or reduced top-k mode is used. The model first generates ABC notation
when requested, then discrete codec tokens, 64-channel acoustic latents and a
48 kHz stereo waveform. An exact positive duration fixes the semantic frame
budget and crops the decoder's natural output to the requested sample count.
The result is a 48 kHz, 16-bit stereo WAV. Job details and stdout expose load,
tokenize, ABC, semantic, NAR, VAE and WAV stages separately; model-labelled
counters are exported on `/v1/metrics`.

```sh
curl http://127.0.0.1:8001/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"YuE2-3B","style":"instrumental jazz, 100 BPM, saxophone and piano",
       "duration":10,"steps":32,"seed":7,"instrumental":true,"cot":"off"}'
```

Music3-only cover and AR controls are rejected for YuE2 instead of being
silently ignored.

ACE-Music-V1-Flash is the third music backend on the same route and slot. It is
a three-stage C pipeline: a looped Qwen3.5-2B language model writes a plan and
up to 4500 music tokens at 25 frames/s, two 24-layer Qwen3.5 text towers encode
the caption and lyrics, a 24-layer DiT integrates the flow with 50 Euler steps,
and the folded 2-D decoder turns 128-channel latents into 48 kHz stereo PCM.
Weights stay BF16; there is no pruning, quantisation or runtime conversion. The
LM loop and DiT weights are resident (≈10 GiB), and switching releases the
previous pipeline first.

```sh
./cwick serve --root ./models/tencent/WeMM-Video-35BA3B \
  --backend metal --context 65536 --port 8001 --web --jev \
  --music ./models/ACE-Music/ACE-Music-V1-Flash \
  --music ./models/MiniMaxAI/MiniMax-Music3 \
  --music ./models/m-a-p/YuE2-3B

curl http://127.0.0.1:8001/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"ACE-Music-V1-Flash","customMode":true,"instrumental":false,
       "style":"Global Metadata\n...\nVocal Details\n...\nArrangement\n...",
       "title":"Morning Light","lyrics":"Verse 1\n...\nChorus\n...",
       "duration":180,"steps":50,"seed":20260101}'
```

ACE accepts `prompt` or `style`, `lyrics`, `duration`/`seconds` (1–360),
`steps` (default 50), `seed`, `title`, `customMode` and `instrumental`. Vocal
requests need lyric text; `instrumental:true` submits pure music. Output is a
48 kHz, 16-bit stereo WAV written by the job content endpoint. Live job details
and stdout report `load`, `plan`, `global_lm`, `tokenize`, `flow`
(`steps_done`/`steps_total`), `vocoder` and `wav` phases with token and window
counts; `/v1/config` lists the target with `backend:"ace"` and `loaded`.

The bundled App5 selects ACE with 50 steps, captures the source audio, asks the
resident text/multimodal model for a duration-aware Structured Caption and
lyrics, then submits the job while showing phase progress, playback and
download. When the song finishes App5 hot-switches to WeMM and runs the System
One quality gate (clean / coherent / pleasant plus vocal presence) against a
**99**-point target; vocal jobs also require presence ≥ 0.5.

### Logs and metrics

The server prints every diagnostic to **stdout**, one line per event, each with a
wall-clock time and — once a request is in flight — that request's id, so a
concurrent log is still greppable:

```
cwick: 2026-10-29 21:52:01.902 [info +183.71s] [req 4] stream=true thinking=高 (effort=High)
cwick: 2026-10-29 21:52:02.654 [info +184.46s] [req 4] [prefill] ~310/333 tokens (93.1%), layer 56/60 — 4.5 tok/s, eta 5s
cwick: 2026-10-29 21:53:15.215 [info +251.55s] [req 6] decode(content) 12/24 tokens (50.0%) — 690 ms/step, 1.45 tok/s, eta 8s
cwick: 2026-10-29 21:53:30.104 [info +266.44s] [req 6] POST /v1/chat/completions -> 200 in 12014.7ms prompt=201 completion=18 finish=stop think=12 tools=0 content=6
```

A decode line names which part of the answer it is counting — `decode(thinking)`,
`decode(content)` or `decode(tools)`. A prefill line has no such split, so it
reports a layer instead, and its token count is marked `~` because it is an
estimate derived from layers done rather than a count. A transition closes out
the finished phase with its token count, elapsed time and rate
(`decode phase: thinking -> content after 8 tokens (1.1s, 7.01 tok/s)`); the
hint is pushed to all seven `engine.c`-hosted text/multimodal backends (NemoChonk logs
its own `decode: step=… phase=…` from `nc_engine.c`), so the label on every progress
line and the transition always agree (DECISIONS §56).

`--verbose` adds per-step detail and the memory budget; `--trace` also prints the
rendered prompt, the output and every tool call (off by default: it puts user
content on stdout). `Ctrl+C` stops cleanly at any time — mid-generation the
in-flight request ends with a 503, snapshots are flushed, and the last line says
so.

`/v1/metrics` carries the same state under vLLM-compatible names, so it can be
scraped or watched in the console's **控制台** tab. Video jobs add
`cwick:video_stage_seconds_total{stage=...}` (text, pack, encode, dit, vae,
audio_vae, mux, load, total), `cwick:video_dit_steps_done` / `_total` for a live
sampling progress bar, job/frame/byte counters and `cwick:video_last_total_seconds`.
The `encode` stage is the reference-image visual VAE pass and stays zero for
text-only jobs. Completed jobs also return the same split in their `cwick`
object under `GET /v1/videos/{id}`, with `encode_ms` for first-frame conditioning.
The DiT and visual VAE also run on `--backend metal` (BF16 and F32 tensor-core
GEMMs plus tiled attention); `CWICK_H3V_GPU=0` forces the CPU path for A/B.
Music jobs add `cwick:music_jobs_accepted_total`, task/outcome counters,
`cwick:music_stage_seconds_total{stage=...}` (load, tokenize, reference_encode,
global_lm, depth, condition, flow, vocoder, wav, total), live phase/flow-step
gauges and output seconds/sample/byte counters. `cwick:music_jobs_ended_early_total`, `cwick:music_ar_retries_total`,
`cwick:music_jobs_short_total`, `cwick:music_last_duration_ratio`, the last/requested
frame and attempt gauges, and `cwick:music_dense_lyrics_total` expose duration and
vocal-density regressions. The global LM honors natural audio-end tokens, retries
short attempts up to three times, and rejects output below 25% of the requested
frames instead of forcing continuation. It projects only the contiguous 16,389-row
audio-head slice; `CWICK_MUSIC_FULL_HEAD=1` restores the full 200,000-row projection
for A/B checks. Each global-LM layer submits Q/K/V in one Metal command buffer;
`CWICK_MUSIC_LM_QKV_LEGACY=1` restores separate submissions.

### Web console, model library and the app market

`--web` serves a single-page console from the binary itself — no assets on disk,
no second process, same port as the API. Five tabs: **对话** chat (streamed over
`/v1/chat/completions`, `/v1/responses` or `/v1/messages` — the composer's
**接口** selector picks the dialect per turn, and all three are rendered by the
same code path, with reasoning and tool calls shown separately). The composer
also accepts multiple images, audio files and videos by file picker or
drag-and-drop (images also paste), with preview/removal and IndexedDB-backed
replay after reload. A System One mode sends image/audio/video-bearing decisions
and renders the choice/probability result;
**应用** the app market, **模型** the model library, **日志** this process's own
stdout and stderr (a bounded ring, so the browser follows a running serve), and
**设置** — the console and the settings in one place: live `/v1/metrics` with
four-minute trend charts (decode speed, footprint, both cache hit rates, TTFT),
a Prometheus series browser that lists every exported metric with its HELP/TYPE
and current value and can plot any four of them on private axes (raw value or
per-second delta), every label from `cwick:model_info`, the live
`cwick:model_loaded` bit, generation preferences, read-only runtime config and
switching the resident local model (entries this build cannot load are shown
as unsupported and cannot be selected), and an image-model panel that reports
`image_model.dir` / `loaded` and hot-loads `MiniMax-H3-Image`. The top bar has
a **中 / EN** switch: labels repaint in place, the content area fades in, focus
moves to the view title, and cards, the background gradient and the active
language button animate — unless `prefers-reduced-motion` is set. Every
request is same-origin;
there is no option to point the console at an external OpenAI-compatible
service. Named API keys can still be minted for other clients to call *this*
cwick instance (see authentication below).

The **模型** tab lists what is already downloaded under `./models`, the live
download queue with progress, rate and ETA, and a read-only search over the
model catalog. A download is a server-side job: pause it, resume it, retry a
failed file or cancel it; partial files survive a restart and resume with a
Range request. Repositories of a few hundred GiB and shards above 100 GiB are
handled with 64-bit sizes throughout. `docs/SERVER.md` has the five endpoints
and the on-disk layout.

The market ships five H5 apps in `apps/`, each with its own sqlite database and
its own manifest. In **tic-tac-toe** the human plays X first; every machine
move is a `/v1/systemone` decision asking which empty cell gives O the greatest
probability of winning, with per-cell tactical facts in the state and the full
probability readout in the right-hand column. In the **3D kart** the model
places every obstacle on the Mobius strip in real time: each decision shuffles
its twelve option letters, draws a variation seed and a pressure point, and
asks for the hardest possible obstacle, while the sidebar shows obstacle and
kart statistics. **H5 image studio** takes a prompt plus optional face, outfit
and pose uploads, calls `/v1/images/edits` (or `/v1/images/generations` for
plain text) for the step-one image, then posts that image plus a video prompt to
`/v1/videos`; both steps show progress, an inline preview and a download, and
paired size presets keep the two canvases matched. **TeachMe**
captures the microphone as 16 kHz PCM and streams it over the `/v1/realtime`
WebSocket: the model hears and speaks back, server-side VAD handles hands-free
turns and barge-in, and the sidebar shows the per-turn ear / prefill / decode /
talker timings. The two game apps call `POST /v1/systemone`, the image studio
calls the image and video endpoints and TeachMe calls the speech endpoint; the
chat tab goes to whichever endpoint its selector names. Each app lays itself out for a
phone screen as well as a desktop one; the console only hosts them. With `--lan`
each app has a QR code, so a phone on the same Wi-Fi can open it without knowing
the address.

What they ask the model for is a decision, not prose, and the state each one
keeps (a game, its decision log, a lap) goes into its own sqlite file under
`--store`.

`--password` (or `--lan`, which requires one) turns on single-user login: a
PBKDF2 hash, a Bearer token and an HttpOnly session cookie. For third-party agent
platforms, `--api-key NAME` issues a named key (printed once at creation, only
its hash is stored) that can be revoked with `DELETE /v1/auth/keys`.

### Concurrency and queueing

Generation is single-slot: one answer at a time, because two would halve each
other's bandwidth and neither would finish. Everything else is concurrent — a slow
generation does not block `/v1/metrics`, `/v1/models`, the log stream or the web
console, which is what makes watching a 30-minute prefill possible at all.

Requests queue in arrival order and each is served to completion. A queued client
that has disconnected is detected and dropped before it costs a prefill; a model
swap in progress answers 503 with `Retry-After`, and so does shutdown, so a caller
always knows whether to retry instead of guessing at a timeout.

## Configuration

Most knobs are flags on `serve` (or `run`); the ones that matter for a long-running
serve also have an environment twin:

| flag | default | what it does |
|---|---|---|
| `--root DIR` | — | model root: `config.json` plus the published shards |
| `--host` / `--port` | `127.0.0.1` / `8000` | `start.sh` binds `0.0.0.0:8001` |
| `--context N` | 131072 | KV capacity in tokens (>100K); `run` defaults to 4096. `start.sh` uses 500000, 32768 for MiniMax/Inkling and 131072 for WeMM |
| `--max-tokens N` | 1000000 | default `max_tokens` for requests that omit it, clamped to whatever the window leaves; `start.sh` passes 8192 |
| `--backend metal\|cpu` | metal on Apple Silicon | expert GEMV, batched projections, packed Inkling experts, WeMM, Qwen4's batched experts + lm_head, and the whole Qwen3.5 decode step on the GPU |
| `--mem-fraction PCT` | 80 | share of host RAM the process may occupy |
| `--max-memory GiB` | — | absolute ceiling; wins when it is smaller |
| `--allow-swap` | off | stop wiring the spine and the expert arena (debugging only) |
| `--prefix-cache-dir` / `--prefix-cache-gib` | off / 8 | KV snapshots on disk and their budget |
| `--warmup N` | 0 | silent N-token generation before the port opens, to pay the cold start |
| `--verbose` / `--trace` | off | per-step detail / prompts and outputs on stdout |
| `--web` / `--lan` | off | embedded console / bind `0.0.0.0` + QR sharing + forced login |
| `--jev` / `--no-jev` | off | enable `POST|GET /v1/systemone`; `start.sh` turns it on |
| `--password P` / `--api-key NAME` | — | single-user login / named key for agent platforms |
| `--models-dir DIR` | — | extra checkpoints to list (up to 8); switching loads one at a time |
| `--img DIR` | `CWICK_IMAGE_MODEL` | image checkpoint directory; exposes `POST /v1/images/generations` and `/v1/images/edits` and allows an on-demand switch to `MiniMax-H3-Image` |
| `--videos DIR` | `CWICK_VIDEO_MODEL` | video checkpoint directory; exposes `POST /v1/videos`, `GET /v1/videos/{id}` and `/content`, and allows an on-demand switch to `MiniMax-H3` |
| `--music DIR` | `CWICK_MUSIC_MODEL` | music checkpoint directory; repeat up to three times to register MiniMax-Music3, YuE2-3B and ACE-Music-V1-Flash; exposes async `POST /v1/generate`, polling, WAV download and hot switching |
| `--rt DIR` | `CWICK_REALTIME_MODEL` | speech checkpoint directory; exposes the `/v1/realtime` WebSocket and allows a switch to `Sophon-Realtime-32B-Tag` |
| `--store DIR` | `~/.cwick/apps` | one sqlite file per app plus `auth.db` |

Environment twins: `CWICK_MEM_PCT`, `CWICK_MEM_MAX_GIB`, `CWICK_STORE`,
`CWICK_PASSWORD`, `CWICK_API_KEY`, `CWICK_WARMUP`, `CWICK_WEB`, `CWICK_METAL`,
``CWICK_IMAGE_MODEL`, `CWICK_VIDEO_MODEL`, `CWICK_MUSIC_MODEL`, `CWICK_REALTIME_MODEL`, `CWICK_SEED`
(sampling seed, so a run is repeatable), `CWICK_HUB_ENDPOINT` / `HF_ENDPOINT`
(model catalog host for the **模型** tab). `--img` / `--videos` / `--music` / `--rt` win when
they and the environment variable are both set. Video-specific overrides are
`CWICK_H3V_GPU=0` (CPU fallback), `CWICK_H3V_WIRE=0/1` (wiring the DiT/VAE) and
`CWICK_H3V_REF_EDGE=N` (encode the reference image at its own short edge);
the full list is in [docs/SERVER.md](docs/SERVER.md). The library always writes
to `./models`; it is in `.gitignore`.

## API

| method | path | notes |
|---|---|---|
| GET | `/v1/models` | the resident checkpoint plus anything found under `--models-dir` / `--img` / `--videos` / `--music` / `--rt`; each entry carries `supported` / `unsupported_reason`, and non-text pipelines carry `cwick.kind` |
| GET | `/v1/realtime` | WebSocket full-duplex speech (`?model=…`); requires `--rt`, base64 PCM16 in and `response.audio.delta` out |
| POST | `/v1/models/switch` | validate the target first, then unload one and map another; 400 for an architecture this build cannot load (resident model untouched), 409 while generating or queued. `MiniMax-H3-Image` and `MiniMax-H3` hot-load the image/video pipeline without touching the text model |
| POST | `/v1/images/generations` | `b64_json` image from a JSON prompt; requires `--img` / `CWICK_IMAGE_MODEL` or an on-demand image switch |
| POST | `/v1/images/edits` | `multipart/form-data` with repeatable `image` parts; same image response shape |
| POST | `/v1/generate` | accept MiniMax-Music3 text-to-music/cover, YuE2-3B or ACE-Music-V1-Flash instrumental/vocal jobs; Suno-style `code/msg/data.taskId` envelope plus local job fields |
| GET | `/v1/generate/{id}` | job status, stage history, backend-specific full-chain timing and output metadata |
| GET | `/v1/generate/{id}/content` | complete 16-bit stereo WAV: 32 kHz for Music3, 48 kHz for YuE2 and ACE |
| POST | `/v1/generate/upload-cover` | cover alias accepting local base64/data-URL WAV in `uploadUrl`, or a completed local `taskId` + `audioId` |
| GET | `/v1/generate/record-generation?id=…` | Suno-style polling alias for a local job |
| POST | `/v1/videos` | async video job; JSON `prompt`, `size` (`WxH`, 256..2560, multiple of 32), `seconds`, optional `steps` (1–30, 0 = 30), `lora` (bool / model name: arm a few-step adapter; `Pika-H3-Flex-Turbo-LoRA` picks a 2/4/8-step Ref2VA file by `steps`, `TaoMate-R1` pins 3 distilled steps) and `image` (base64/data URL reference); only `variant:"Ref2VA"` exists; requires `--videos` / `CWICK_VIDEO_MODEL` |
| GET | `/v1/videos/{id}` | poll a job: `status`, `progress`, `phase`, `steps_done`/`steps_total`; when done, a `cwick` object with per-phase timings, `spatial_corr`, `snr_db`, `suspect_noise` |
| GET | `/v1/videos/{id}/content` | stream the finished mp4 |
| POST | `/v1/completions` | raw text completion, streaming or not |
| POST | `/v1/chat/completions` | messages, `stream`, `tools`, `reasoning_effort`; Inkling adds ordered text+image content; Qwen4 adds ordered `image_url` / `input_video`; WeMM adds ordered `image_url` / `input_audio` / `input_video` content |
| POST | `/v1/responses` | Responses dialect: `input` items in, a `response` object / `response.*` events out; Inkling accepts `input_image`; Qwen4 accepts `input_image` / `input_video`; WeMM accepts `input_image` / `input_audio` / `input_video` |
| POST | `/v1/messages` | Anthropic dialect: `system` + content blocks in, a `message` object / `message_start…message_stop` out; Inkling accepts base64 `image`; Qwen4 accepts base64 `image` / `video`; WeMM accepts base64 `image` / `audio` / `video` source blocks |
| POST | `/v1/systemone` | typed decisions (choice / score / noul), one prefill per question and no decode; requires `--jev`; Inkling accepts ordered `image` / `images`; Qwen4 accepts top-level `images` / `videos`; WeMM accepts top-level `images` / `audios` / `videos`; also `/inference/v1/systemone` |
| GET | `/v1/systemone` | the live decision adapter: family, prompt grammar, readable letters, limits |
| GET | `/v1/hub/models` | checkpoints already under `./models`, with size and completeness |
| DELETE | `/v1/hub/models/<name>` | delete a downloaded checkpoint (recursive, confined to `./models`); 409 for the resident model or an active download |
| GET | `/v1/hub/downloads` | live download jobs: progress, rate, ETA, state, error |
| GET | `/v1/hub/search?q=…` | read-only search over the model catalog (default hf-mirror) |
| POST | `/v1/hub/download` | start/resume `{"repo":"owner/name"}` into `./models/owner/name` |
| POST | `/v1/hub/download/<id>/<action>` | `pause` / `resume` / `retry` / `cancel` a job |
| GET | `/v1/metrics` | also `/metrics` and `/health`; vLLM-compatible names |
| GET | `/v1/config` | what the settings panel edits |
| POST | `/v1/auth/login` | password → Bearer token (12 h) + `cwick_session` cookie |
| POST/GET/DELETE | `/v1/auth/keys` | mint, list and revoke API keys (session required) |
| GET | `/v1/logs`, `/v1/logs/stream` | this process's stdout/stderr, tail or follow |
| GET | `/v1/store` | app storage layout, files and row counts |
| PUT/POST/GET | `/v1/apps/<id>/{state,events,games}` | per-app sqlite, so clearing browser data does not erase history |
| GET | `/v1/share/qr` | QR for LAN sharing |

The full reference — auth rules, error shapes, storage schema, app endpoints — is
in [docs/SERVER.md](docs/SERVER.md).

### Decisions: `POST /v1/systemone`

`--jev` adds a second way to use the resident model. Instead of asking it to
write an answer, the server reads the distribution at the answer position and
returns a typed one: which option, how likely each one was, how peaked the
answer was. One question costs one prefill and generates nothing.

```bash
curl -s http://127.0.0.1:8001/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"state":"My order arrived broken and I need it replaced today.",
       "questions":{"intent":{"type":"choice","instructions":"What does the customer want?",
                              "criteria":{"refund":"Money back","replace":"A replacement",
                                          "info":"Just information"}}}}'
```

```json
{"object":"systemone.decision","model":"glm-5.3-flash",
 "adapter":{"family":"glm","prompt":"glm-chat-closed","readout":"letter",
            "letters":26,"letters_total":26,"first_missing":null,"space_lead":true},
 "answers":{"intent":{"type":"choice","choice":"replace",
                      "probabilities":{"refund":0.0002,"replace":0.9998,"info":0.000005},
                      "confidence":0.999}},
 "usage":{"input_tokens":118,"cached_input_tokens":0,"output_tokens":0,
          "prefilled_tokens":118,"reused_tokens":0}}
```

Three question types: `choice` returns the winning key and the distribution over
every option; `score` returns the probability-weighted level index plus a legend;
`noul` returns the probability that the statement holds (its two sides are named
by `criteria` — `{"true": …, "false": …}`). `state` may be a string or any JSON
value. `instructions` is required on every question. Up to ten questions per
request, up to 26 options each. With `Inkling-2-Mini`, top-level `image` or
`images` accepts the same local base64/data-URL inputs as the chat dialects;
image-only state falls back to `Image input.`. With `Qwen4-35B-A3B-FP8`, the
top-level `images` and `videos` arrays accept inline base64/data-URL attachments
in order; audio is rejected. With `WeMM-Video-35BA3B`, the top-level `images`,
`audios` and `videos` arrays accept inline base64/data-URL attachments in order
within each array; remote URLs are rejected. The published path is
`/inference/v1/systemone`; `/v1/systemone` is the short form.

**It follows the model.** Each supported checkpoint gets its own prompt grammar
and its own answer spelling: GLM and DeepSeek get the turn with the thinking
block already closed (`glm-chat-closed`, `deepseek-chat-closed`), MiniMax gets
its plain chat turn (`minimax-chat-plain`), Inkling gets
`inkling2-chat-plain`, and both WeMM and Qwen4 get `wemm-chat-closed`. The adapter is resolved
when the tokenizer loads and again after every `POST /v1/models/switch`, so
switching the model switches the interface underneath this endpoint — there is no path where a
MiniMax prompt is read out of GLM logits. `GET /v1/systemone` publishes the live
one; `make jevprobe` prints the per-letter token table for a tokenizer without
loading any weights (all seven shipped text/multimodal checkpoints: 26/26 letters,
space-led).

A request that names a model the server no longer serves is refused with a 400
naming the resident one. That is deliberate: an app that cached a model id
across a switch must not receive the new model's decision under the old model's
name.

What the numbers mean matters more than the JSON shape. The probability is the
model's own next-token distribution restricted to the option letters — it is
**not calibrated**, and `confidence` is a concentration score (0 = all options
equal, 1 = one option took everything), not an estimate of being right. A flat
distribution is the honest answer to a question the model cannot decide, which
is why the whole distribution is returned rather than only its argmax.

Cost is one prefill per question; every option of a question is read from that
same pass, so a nine-cell board costs the same as a two-way choice. On this
machine a 550-token decision on MiniMax takes 95.5 s, and a three-question
request on the 320B checkpoint takes 306 s — the prefill is essentially all of
it, because the endpoint generates no tokens and there is nothing else to
amortise. Inkling's 550-token three-question request takes 20.92 s (26.30 tok/s),
and its 233-token image decision takes 32.81 s (7.10 tok/s including vision).

**A request's questions share one prefill.** Every question in a request begins
with the same `system` + `<state>` turn, so the endpoint encodes all of them
first, takes the longest common *token* prefix, prefills it once and resumes
from it for each question. Three questions sharing a 348-token prefix (1145
input tokens) prefilled 449: **213.8 s → 102.0 s (2.10×)**, with every
probability identical to the run without reuse.

That resume is only switched on where it is exact, which is measurement, not
policy: on MiniMax the in-place resume reproduces the distribution to
`|dp| = 0.0`, while forcing it on GLM and DeepSeek moved a probability by 0.41
and 0.56 and changed answers (the compressed KV and the partially-filled
attention pools are not addressed by position alone). Those two keep one full
prefill per question; `usage` still reports `input_tokens`,
`cached_input_tokens`, `prefilled_tokens` and `reused_tokens`, so the saving — or
its absence — is visible per request instead of inferred.

Both hosted apps use this endpoint for their model decisions: tic-tac-toe
asks which empty cell has the highest win probability (one letter per cell,
the argmax is the move), and the kart asks for the obstacle kind and lane that
maximise lap difficulty (a 12-way choice whose order is shuffled on every
request). Neither generates an object the browser has to parse, and each keeps
a local fallback for a refused or slow decision.

## Models, context and memory

| model | context (`start.sh`) | KV cache | experts per step | decode |
|---|---|---|---|---|
| GLM-5.3-flash | 500K | MLA latent + DeltaNet state | 8 of 288 × 42 layers | 3.6 tok/s warm, 1.7 streaming |
| DeepSeek-V4.1-Flash-1017 | 500K | compressed MLA | 6 of 384 × 40 layers | 2.8 tok/s |
| MiniMax-M3.1-Flash | 32K | bf16 GQA, 2.3 KiB/position/layer | 4 of 128 × 57 layers | 1.48 tok/s |
| Qwen3.5-9B | 128K | f32 GQA 64 KiB/position + 50 MiB DeltaNet state | none — dense, held wholly in RAM | **20.0 tok/s** |
| Inkling-2-Mini | 32K | 2.32 GiB KV + convolution state | 8 of 128, packed NVFP4/MXFP8 | **8.5–9.4 tok/s** |
| Qwen4-35B-A3B-FP8 | 500K (effective ceiling 262144) | GDN recurrence + full-attn KV + PLE n-gram state | 8 of 256 × 40 layers, FP8 | **34.34–34.97 tok/s** on the GPU single-step path (800 tokens; 33.93 at 8000). CPU pool fallback measured 16.55–16.89 tok/s (§194/§196) |
| WeMM-Video-35BA3B | 131072 (128K) | ≈5.06 GiB total GQA/DeltaNet state at 128K | 8 of 256 × 40 layers | see the measured WeMM table below |
| Muse-Glimmer-1.5-30B-Uncensored | 131072 (128K) | 13.0 GiB f32 KV arena (kind 5 snapshot) | none — dense BF16, 52 layers wired | **≈6.8 tok/s** steady (≈90% of the 400 GB/s bus); whole-step Metal decode, `CWICK_MG_GDEC=0` falls back to CPU |

Context is not free and it is not abstract: 500K positions on MiniMax would be
64 GiB of KV, which comes straight out of the expert cache and therefore out of
the token rate. That is why `start.sh minimax` caps it at 32K — measured, not
assumed.

The memory plan is one decision made at startup: **80% of RAM is the ceiling**,
the resident spine and the KV cache come out of it first, and whatever is left
becomes the expert pin cache. When the ceiling is approached the runtime evicts
cache, with a cooldown so the valve cannot collapse to nothing. `--mem-fraction`
moves the ceiling and `--max-memory GiB` pins it to an absolute number, for when
something else on the machine needs the RAM. The point is that steady-state
footprint stays under the ceiling, `swap` stays flat, and the compressor never
holds the working set — a step that hits a compressed page looks exactly like a
step that hit the SSD, and is just as slow.

Which is why the pin cache is *not* filled to the ceiling just because it fits:
past roughly a quarter of RAM the compressor starts taking pages and the whole
step slows down even as the hit rate rises, so the cap is `host / 6` and the
numbers behind it are in [docs/DECISIONS.md](docs/DECISIONS.md) §27.

Staying under the ceiling is not enough on its own, so the spine and the expert
arena are **wired** by default: the VM can neither compress nor page the bytes
every token reads. `--allow-swap` opts out, and exists for debugging a plan that
does not fit, not for running one.

Inkling-2-Mini is small enough to keep whole: cold start is 3.57 s, with 18.19 GiB
of packed weights plus 2.32 GiB of inference state wired. The final benchmark
process had a 22.4 GiB physical footprint and `swapped_out=0K`. Image requests do
not retain a second BF16 expert copy; they create temporary BF16 buffers only for
the active experts. `CWICK_IK_DUAL_EXPERTS=1` is a debug-only opt-in, not the
default, because the larger working set made packed prefill substantially slower.

Qwen4-35B-A3B-FP8 keeps its 56 GiB of published weights as published — FP8
routed experts, BF16 dense — with the memory plan under the same **80% ceiling
and default no-swap policy**. Measured steady-state footprint is ≈56.3 GiB
resident; a four-endpoint image+video run held host wiring at 64.4 GiB under a
102.4 GiB ceiling, with no compression or swap. Its one-way GDN/conv/PLE
recurrence is snapshotted inside prefill (prefix-cache kind 4) and replayed,
never rewound. There is no pre-dequantised expert copy: a measured FP8→BF16
probe was ~2× faster on the kernel but would have pushed peak RSS from 60.75 GB
to ~120 GB, so it was rejected (DECISIONS §162).

WeMM-Video-35BA3B uses the same hard **80% RAM ceiling and default no-swap
policy**: its full-BF16 weights and inference state stay wired, with `swap` kept
flat. At 131072 context its GQA/DeltaNet state is ≈5.06 GiB, and the measured
process RSS is ≈73.6 GiB on the 128 GiB design-point machine. `--allow-swap`
remains a debugging-only opt-out, not the operating policy.

## Long prompts and the prefix cache

An agent session resends the same multi-thousand-token system prompt every turn.
Re-prefilling it *is* the time to first token, so the engine snapshots the
inference state at the end of each prompt and replays it when the next request
starts with the same tokens. Same 403-token prompt, twice:

| request | wall | what happened |
|---|---|---|
| first (cold) | 169.4 s | full prefill, then `prefix cached: 403 tokens (83 ms)` |
| second (identical) | **9.95 s** | `prefix cache hit: 402 of 403 prompt tokens replayed` — the 9.95 s is 16 decode steps |

A snapshot is a checkpoint of the inference state written under
`--prefix-cache-dir`, not a cached copy of the text: 29,798 tokens of prompt is
~0.9 GB of KV and reads back in ~0.3 s against hours of prefill. Eviction is
deliberately not LRU: a session's prompt grows every turn, so age-based eviction
throws away the short base prompt that every turn still needs. Entries are ranked
by replays served, then by length, and only then by age.

## Thinking, streaming and tools

A request that sends no `reasoning_effort` (or `thinking` / `reasoning` /
`enable_thinking`) field **does not think**: the default is level 关, exactly
what an explicit `reasoning_effort:"none"` asks for. A client that never heard
of the knob gets an answer, not a 32768-token reasoning block. Thinking depth
is a request field, mapped to a token ceiling that the engine **enforces
itself**: when the ceiling is reached the engine writes the closing marker
into both the output and the context, so a turn that ran out of budget still
answers instead of returning `content=""`.

| level | 关 | 低 | 中 | 高 | 超高 | 极致 |
|---|---|---|---|---|---|---|
| budget | 0 | 512 | 2048 | 8192 | 16384 | 32768 |

`reasoning_content` and `content` are separated on both the streaming and the
non-streaming path, from the same decision — the checkpoint's own reasoning
markers (`<think>` for GLM and DeepSeek, `<mm:think>` for MiniMax, the
`to=self` / `to=user` records for Muse), not a fixed string. For Muse the record
grammar also decides tools: any recipient other than `self`/`user`/`commentary`
opens the tool parser, and framing bytes never reach either field. Tool declarations are rendered into each checkpoint's own
`<tools>`/`<tool_call>` protocol and parsed back into OpenAI `tool_calls`; while a
tool call is being emitted, the stream is labelled `decode(tools)` rather than
leaking it into the answer.

A streaming tool call is **visible while it is being written**: once the model
has produced the function name, all three dialects open the call with an empty
`arguments` and then append argument shards (chat
`delta.tool_calls[].function.arguments`, Responses
`response.function_call_arguments.delta`, Messages `input_json_delta`).
Shards continue **inside** a parameter value, so a tool call that is one long
shell script or file body fills in progressively instead of appearing whole at
the end. Concatenating the shards gives byte-for-byte the object in the final
payload; the private `delta.cwick_tool` progress field is still sent for the
bundled console. See DECISIONS §58 and §59.

## Image, video, music and speech pipelines

Five more checkpoints sit behind their own endpoints. All are single-resident
like the text/multimodal models: switching to one releases the text engine, and
switching back releases it. `--img DIR` / `--videos DIR` / `--music DIR` /
`--rt DIR` (or `CWICK_IMAGE_MODEL` / `CWICK_VIDEO_MODEL` / `CWICK_MUSIC_MODEL` /
`CWICK_REALTIME_MODEL`) register them as switch targets; `start.sh` passes all
four. A request to the wrong pipeline while another is resident returns 503.

**Images** — `POST /v1/images/generations` takes a JSON prompt and returns
`{"created":…,"data":[{"b64_json":"…"}]}`; `POST /v1/images/edits` is
`multipart/form-data` with a repeatable `image` field and the same response.
`MiniMax-H3-Image` runs a Qwen3-VL conditioner, a 50-layer DiT and a tiled ViT
VAE decoder. Two weight rules matter: the checkpoint only produces clean images
above ~4 MP, so any request is rendered on a 2048² canvas and Lanczos-downscaled
to the requested size (a 512² request costs the same as a 2048² one);
and the VAE must be decoded in 256 px tiles with overlap and cross-fade — one
whole-image pass produces a visible grid. Both responses carry a `cwick` timing
object per phase, and every phase prints a stamped `[image]` line to stdout as
it happens. Parameter limits (six steps, `guidance_scale: 1`, `b64_json` only)
and the full numerical alignment are in [docs/IMAGE.md](docs/IMAGE.md).

**Video** — `POST /v1/videos` answers `202` with a job `id`;
`GET /v1/videos/{id}` polls `status` / `progress` / `phase` /
`steps_done` / `steps_total`, and `GET /v1/videos/{id}/content` streams the mp4
once `status` is `completed`. A job takes JSON `prompt`, `size` (`WxH`, 256..2560
per axis, multiple of 32), `seconds`, optional `steps` (1–30; 0 keeps the
30-step schedule), optional `lora` (boolean or model-name string — `Pika-H3-Flex-Turbo-LoRA` selects the 2-step draft, 4-step or 8-step HD Ref2VA file from `steps`, while `TaoMate-R1` uses the banked F32 adapter and pins steps to 3; the BF16 deltas run on the Metal GEMM path. Set `CWICK_H3V_LORA` to override the root and `CWICK_H3V_LORA_BANK` for a banked adapter) and an optional `image` (base64 or data URL). Completed jobs echo `lora` and, on stdout, emit a `PERF` line with every stage plus the adapter kind and armed file/bank. `MiniMax-H3`
uses the **Ref2VA** transformer only: the reference image is folded into the
text presentation, and the first/last-frame partition is neither probed nor
accepted — naming it in `variant` gets HTTP 400. The 50-layer DiT (hidden 5376,
24 video latent channels) opens on demand at 61.73 GiB while the VAE and text
encoder stay mapped; DiT and video VAE run as BF16/F32 tensor-core GEMMs on
Metal, with `CWICK_H3V_GPU=0` as the CPU fallback. Weight stages are wired when
they fit the memory ceiling, and `cwick:model_resident_bytes` /
`cwick:model_wired` report the decision. DiT rows grow roughly with the square
of the canvas, so a 2K full 30-step job takes hours — `steps:2..4` gives a
minutes-long verification clip. Each job's `cwick` object carries per-phase
timings (including `encode_ms` for the reference-image VAE) plus `spatial_corr`,
`snr_db` and `suspect_noise`; phases reach stdout as `[video]` lines and
`/v1/metrics` as `cwick:video_*`. Full request rules in
[docs/SERVER.md](docs/SERVER.md), measured findings in `docs/DECISIONS.md` §89–§103.

```sh
# 4-step 256x256 verification clip; --noproxy '*' is needed on hosts with a proxy
TOKEN=$(curl -s --noproxy '*' localhost:8001/v1/auth/login \
  -H 'Content-Type: application/json' -d '{"password":"cwick-local"}' \
  | sed -n 's/.*"token":"\([^"]*\)".*/\1/p')
JOB=$(curl -s --noproxy '*' -X POST localhost:8001/v1/videos \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"prompt":"a slow pan across a quiet street","size":"256x256","seconds":4,"steps":4}' \
  | sed -n 's/.*"id":"\([^"]*\)".*/\1/p')
# poll GET /v1/videos/$JOB until status == completed, then:
curl -s --noproxy '*' localhost:8001/v1/videos/$JOB/content -o clip.mp4
```

**Speech** — `/v1/realtime` is a WebSocket: base64 PCM16 at 16 kHz goes in with
`input_audio_buffer.append`, and `response.audio.delta` carries 24 kHz PCM back
out. `Sophon-Realtime-32B-Tag` runs a 64-layer FP8 thinker (its per-row scales
read straight from the mapped shards), then a talker, flow and HiFT vocoder;
`.pt` tensors are read in place by `rt_torch.c`, with no conversion. Every
`response.done` carries a `cwick` object with the full-chain breakdown
(`ear_s`, `prefill_s`, `decode_s`, `talker_s`, `turn_s`, `first_audio_s`, audio
token counts, `pcm_chunks`), and the same numbers reach stdout and
`/v1/metrics` as `cwick:realtime_*`. Server-side VAD uses release hysteresis and
a 100 ms fragment floor so a quiet syllable does not split a word and a click
does not open a turn (`CWICK_RT_VAD_LEGACY=1` restores the old single threshold).
Events, metrics, and the two known failure modes are in
[docs/REALTIME.md](docs/REALTIME.md), along with the full-chain numbers below.

## Speed

Measured on an M3 Max, 128 GiB, `--backend metal`, one commit — not a fresh
benchmark of every later change. Conditions matter more than the digits: a
"resident" row is a state where the experts that reply needs are already pinned,
a "streaming" row is the same request reading them from the SSD, and the two
differ by 2× on the same binary. The MiniMax rows are newer than the rest:
decode is the default 21 GiB cache from the work in
[docs/DECISIONS.md](docs/DECISIONS.md) §27, prefill is the decision-path work in
§44 (1024-token blocks, `--backend metal`).

| model | phase | wall | tok/s | note |
|---|---|---|---|---|
| GLM-5.3-flash | decode, experts resident | 275 ms | **3.63** | 10-token reply |
| GLM-5.3-flash | decode, streaming | 590 ms | 1.69 | 83 GiB cache, 80 steps |
| GLM-5.3-flash | prefill, 403 tokens cold | 169 s | 2.4 | the second identical turn is 9.95 s |
| DeepSeek-V4.1 | decode | 360 ms | 2.78 | steady state after the memory rework |
| MiniMax-M3.1 | decode | 677 ms | **1.48** | 23 steps, default 21 GiB cache |
| MiniMax-M3.1 | prefill, 550-token decision | 95.5 s | **5.8** | one 1024-token block; 109.3 s at 512 |
| Qwen3.5-9B | decode, whole step on the GPU | 49 ms | **20.4** | 32 layers in one command buffer (DECISIONS §61); 7.0 tok/s with `CWICK_Q35_GPU=0` |
| Qwen3.5-9B | decode, CPU pool | 139 ms | **7.2** | all 17.98 GiB resident and wired; 6.2 tok/s at a 31K context |
| Qwen3.5-9B | prefill, 760-token prompt | 10.0 s | **76.2** | 512-position blocks; both attention passes are GEMMs |
| Qwen3.5-9B | prefill, 7,600-token prompt | 94.8 s | **80.2** | the same rate at 10x the context |
| Qwen3.5-9B | prefill, 14,060-token prompt | 184 s | **76.2** | flat: both attention passes are GEMMs (DECISIONS §54) |
| Qwen3.5-9B | prefill, 30,970-token prompt | 436 s | **71.0** | 94% of the flat rate at 30K — a block spends 2.3 s in attention, 4.5 s in projections |
| Qwen3.5-9B | decision, 3 questions / 525 tokens | 9.44 s | **55.6** | three prefills, no decode (see [docs/PERF.md](docs/PERF.md)) |
| Inkling-2-Mini | text prefill, 86 tokens | 3.5–3.7 s | **23.3–24.8** | full-chain stream benchmark, `max_tokens=64` |
| Inkling-2-Mini | text decode | 106–117 ms/token | **8.5–9.4** | same requests; packed Metal experts |
| Inkling-2-Mini | image prefill, 126 tokens (96 image) | 13.5–14.5 s | **8.7–9.3** | vision + on-demand active-expert BF16 Metal GEMM |
| Inkling-2-Mini | image decode | 110–124 ms/token | **8.1–9.1** | same requests; complete answer `Corn` |
| Inkling-2-Mini | text decision, 3 questions / 550 tokens | 20.92 s | **26.3** | no decode |
| Inkling-2-Mini | image decision, 1 question / 233 tokens | 32.81 s | **7.1** | `corn` p=0.999928, no decode |
| Qwen4-35B-A3B-FP8 | prefill, 335-token prompt | 7.1 s | **47.2–48.7** | 512-token chunk + real GEMM + 256-wide dequant tile; `CWICK_Q4_PF_XGPU=1` moves the routed wave to one Metal batch per wave, `CWICK_Q4_PF_GPUGEMM=1` puts the dense projections on the matrix units, and together they measure **74.8** (+57%), but neither path is byte-identical to the pool path, so both stay opt-in (§169/§170/§171). Long prompts no longer collapse either: prefill attention is a flash-attention kernel on the matrix units (`CWICK_Q4_PF_ATTN_GPU`, default on, `=0` restores the CPU loop; `CWICK_Q4_ATTN_TC=0` selects the earlier scalar GPU kernel), which takes an 87K-token prompt from 3.1 h to 28 min, or **81.3 tok/s at 5.4K and 79.0 at 16.7K** with the two switches above （§174 fixed the bridge paying 54 ms per dispatch for a 537 MB buffer the kernel never reads past the live prefix; §175 removed the head-dimension split — the 32 accumulators were never a register spill, the accumulator array was being demoted to thread-local memory by one loop left rolled — taking 87K attention from 255 to 146 ms per layer; §176 hands the routed experts to the matrix units grouped by expert, so each layer's weights are read once instead of once per token that chose them, routed 4.15 → 1.64 ms/token). **An 86,408-token prompt now prefills at 88.1 tok/s**, which retires §173's "70 is unreachable at 87K"; 97.7 at 5,408 and 92.7 at 43,208 — see §172/§173/§174/§175/§176 |
| Qwen4-35B-A3B-FP8 | prefill, ~670-token prompt | — | **35.12** | same binary, longer prompt |
| Qwen4-35B-A3B-FP8 | decode, GPU single step, 800 tokens | — | **34.34–34.97** | 40 layers + both attention kinds + MoE + lm_head encoded as ONE Metal command buffer with a serial encoder and zero-copy activations; the stale per-layer norm buffers were consolidated into resident `G.buf_normall` (§194), and the figure held on a fresh instance (§196); 33.93 tok/s over 8000 tokens |
| Qwen4-35B-A3B-FP8 | decode, 200-step run, CPU pool | 12.0 s | **16.55–16.89** | batched CPU expert GEMV + Metal lm_head; serial GDN/HC/conv work off the caller (§159/§165/§168) and both attention loops split over the pool (§171); `CWICK_Q4_GPU_STEP=0` selects this path |
| Qwen4-35B-A3B-FP8 | decode, 2.9K-token context | — | **14.70** | same binary; the per-head attention split is on from the first token now, 7.46 before §168 |
| Qwen4-35B-A3B-FP8 | GPU floor, one token's projections | — | **16.70 ms** fused / **39.24 ms** per-layer | 5.17 GiB at 309.9 GB/s with dependencies ignored; `make q4gpufloor`, measurement only (§167) |
| Qwen4-35B-A3B-FP8 | decode, 1/2/4/8 rows in one stream | — | **13.00 / 13.19 / 13.02 / 13.04** aggregate | row batching: marginal row 74.71 ms vs first row 76.90 ms, so extra rows add full steps (§165) |
| Qwen4-35B-A3B-FP8 | decode, 1/2/4/6/8/12 independent streams | — | **3.88 / 7.61 / 14.78 / 21.64 / 25.54 / 24.46** aggregate | one core per stream, weights fully resident; 6 streams pass 20 tok/s, all outputs byte-identical to single-stream. **Evaluation only, measured with a temporary probe that has since been removed — goal.md §14 keeps the server single-slot** (§166) |

### Qwen4-35B-A3B-FP8 four-endpoint measurements

The same two attachments (`input/sample_1024.png` and
`output/app3-sample1024-30step-final.mp4`) went through all four interfaces on
an **M3 Max, 128 GiB, `--backend metal`**. These are individual measured
requests, not averages or target rates (DECISIONS §150):

| endpoint | prompt tokens | media encode | prefill | decode |
|---|---|---|---|---|
| `/v1/chat/completions` (image+video) | 4010 | 67.0 s | 6.43 tok/s (624 s) | 4.96 tok/s (58 tok) |
| `/v1/chat/completions` (image) | 1060 | 20.9 s | ~6.7 tok/s | 4.9 tok/s (48 tok) |
| `/v1/responses` (image) | 1060 | 20.9 s | ~6.7 tok/s | 4.9 tok/s (48 tok) |
| `/v1/messages` (image) | 1060 | 20.9 s | ~6.7 tok/s | 4.9 tok/s (48 tok) |
| `/v1/systemone` (image+video) | 4104 | 67.8 s | 5.76 tok/s (713 s) | none (readout) |
| `/v1/systemone` (text) | 708 | — | 8.45 tok/s (84 s) | none (readout) |

All four returned HTTP 200; the image+video decision answered "yes, a person
moves" at p=0.9023. The prefill rows above are media-bearing prompts, lower than
the text-only 40 tok/s because image/video token expansion and the shared ViT
tower are inside the request. Host wiring stayed at 64.4 GiB under the 102.4 GiB
ceiling for this run.

### Muse-Glimmer-1.5-30B-Uncensored measurements

Individual full API requests on an **M3 Max, 128 GiB, `--backend metal`**
(temperature 0, one resident instance, warm page cache). The decode row is the
whole-step Metal path; `CWICK_MG_GDEC=0` selects the CPU reference, which differs
only in f32 accumulation order.

| path | number |
|---|---|
| server startup to listening | ≈13.6 s (engine ready ≈12.4 s, residency set 0.48 s) |
| text prefill, 177–187-token prompt | 1.70–1.77 s, **101.9–109.8 tok/s** |
| text prefill, 692-token prompt | 4.73 s, **146.3 tok/s** |
| text decode, steady state | 146.9 ms/token, **6.81 tok/s** |
| image encode (1024² → 36×36 merged grid, 1296 rows) | ≈50.6 s, 50 ViT layers |
| image prompt prefill (1464 tokens) | 10.13 s, 144.5 tok/s |
| image request, end to end (28 output tokens) | ≈67.5 s |
| video encode (10 s, 18 frames, 9 groups) | ≈37.7 s |
| video prompt prefill (1539 tokens) | 11.00 s, 139.9 tok/s |
| video request, end to end (28 output tokens) | ≈55.0 s |
| systemone decision, text (279 tokens) | one 2.49 s prefill (≈111.8 tok/s), no decode |
| prefix cache, second identical prompt | 168 of 169 tokens replayed (prefill ≈0.2 s) |

The roofline is the number that matters: one decode token reads the 52 text
layers (46.87 GiB) and the LM head (2.50 GiB) = 53.0 GB, against ≈400 GB/s of
memory bandwidth, so the ceiling is ≈7.5 tok/s. The measured 6.81 tok/s sustains
≈361 GB/s — **90% of the bus** — and is the limit of a BF16 checkpoint this size.
Prefill is compute-bound instead: a weight row is re-read once per 64-token tile,
which is why 177–187-token prompts sit at ~105 tok/s and 692 tokens reach 146.
Media understanding (≈50 s of ViT for a 1024² image) and decode remain the
wall-clock majority. The full per-phase breakdown, the precision audit
(all 1436 tensors BF16 on disk, no pruning, f32 accumulation) and the A/B
switches are in [docs/MUSE.md](docs/MUSE.md).

### WeMM-Video-35BA3B measurements

Representative full-chain results on an **M3 Max, 128 GiB, `--backend metal`**.
These are individual measured requests, not target rates or broad averages:

| case | input | full request | prefill | decode | note |
|---|---|---|---|---|---|
| image Chat | image; prompt 1054 | 54.70 s | 35.25 s | 12.02 s | `/v1/chat/completions` |
| image Responses | image | 56.33 s | 33.01 s | 12.71 s | `/v1/responses` |
| image System One | image | — | 21.30 tok/s including media | none | `person` p=0.999733 |
| audio Messages | audio; prompt 4024 | 198.38 s | 27.72 s | 14.38 s | `/v1/messages` |
| video Chat | video; prompt 3276 | 168.85 s | 29.32 s | 12.36 s | `/v1/chat/completions` |
| mixed Chat | image+audio+video; 3 attachments / 8270 media tokens | 374.27 s | 34.43 s | 13.45 s | ordered multimodal turn |
| grouped decode | short probe, 200 steps | — | — | **17.04 tok/s** | 200 tokens and top-10 IDs identical |
| fixed prefill | 4004-token prompt | — | **55.25 / 58.02 tok/s** | — | top-20 IDs and logits bit-identical |

Qwen4's GPU single-step decode (§194/§196) measured 34.34–34.97 tok/s over 800
tokens and 33.93 over 8000, with 838-token application-side prefill at 105.4 tok/s;
three text interfaces returned byte-identical output. A 256-token prefill chunk on
the other backend reached 46.43 tok/s but was rejected for correctness; it is not
the enabled path.

The six non-text pipelines have their own units — one rendered image, one
mp4, one song or one spoken reply, not a token rate. All measured on the same M3 Max:

| pipeline | phase | wall | note |
|---|---|---|---|
| MiniMax-H3-Image | image, 2048² canvas, `--backend cpu` | 949.0 s | text encode 46.1 + DiT 874.3 + VAE 28.3; 512² costs the same |
| MiniMax-H3-Image | image, 2048² canvas, `--backend metal` | **535.6 s** | attention 64.5 → 9.0 s/step; projections stay on the BF16 GEMM path |
| MiniMax-H3-Image | edit, 1 ref, 256² (debug floor) | 515.4 s | 2124 rows; a 2048² canvas with 3 refs is 40.3 min |
| MiniMax-H3 | video, 256², 30 steps, metal | ≈2126 s | text 84 + DiT 60–67 s/step ×30 + VAE 64; 102 frames / 4.25 s |
| MiniMax-H3 | video, 256², 4 steps, metal | 597 s | DiT 441 s; `steps:2..4` is the quick verification clip |
| MiniMax-H3 | video, 544×960, 30 steps, metal | ≈11678 s | DiT 363–409 s/step — rows grow roughly with canvas² |
| MiniMax-H3 + TaoMate-R1 | video, 1024², 3 steps, metal, `lora:true` | **4669.4 s** | DiT 3146.3 + video VAE 1378.5 + text 103.6 + refenc/pack 71; bank=cold, corr 0.929, 102 frames; ~10× the DiT budget of 30 steps at this canvas |
| MiniMax-H3 + Pika | video, 1024², 4 steps, metal, `lora:"Pika-H3-Flex-Turbo-LoRA"` | **5734.8 s** | DiT 4173.8 + video VAE 1449.5 + text 97.7; corr 0.918, WeMM review 98/100 with the fixed objective rubric |
| MiniMax-H3 + Pika | video, 1024², 4 steps, corrected prompt, metal | **5955.6 s** | DiT 4361.3 + video VAE 1481.7; same rubric scores 99/100, diagnosis: hair melting and slight facial misalignment during push-in |
| MiniMax-H3 + Pika | video, 1024², 2-step draft, metal | **3282.2 s** | DiT 1811.3 + video VAE 1358.8; `corr=0.197`, stripe noise, review 3/100 — the 2-step file fails the 95-point gate |
| MiniMax-Music3 | generate, 1 s, 2 steps, metal | 28.60 s | load 4.45 + global LM 12.72 + depth 6.51 + flow 2.33 + vocoder 2.57 |
| MiniMax-Music3 | generate, 1 s, 2 steps, compact head + grouped QKV | **25.63 s** | load 4.18 + global LM 9.90 + depth 6.62 + flow 2.39 + vocoder 2.50; same-seed WAV byte-identical to the full-head/legacy-QKV A/B |
| MiniMax-Music3 | `POST /v1/generate`, cold after text→music switch | 54.60 s | same 1 s / 2-step smoke job over HTTP; global LM 30.71 + depth 16.81 |
| MiniMax-Music3 | cover, 1 s, 2 steps, metal | 29.73 s | adds 1.91 s reference encode; source correlation 0.9858, no clipping |
| MiniMax-Music3 | reference encoder, 6 s WAV | 11.74 s | 517 latent frames at 44.1 kHz |
| YuE2-3B | `/v1/generate`, 10 s instrumental, 32 steps, metal | **110.70 s** | load 3.54 + semantic 18.06 + NAR 90.47 + VAE 2.17; exact 480,000 samples; App5/WeMM score **100** |
| YuE2-3B | `/v1/generate`, 10 s instrumental, FP32 Accelerate attention | **57.56 s** | semantic 17.67 + NAR 37.95 + VAE 1.94; zero clipped samples; WeMM **100** |
| YuE2-3B | `/v1/generate`, 180 s instrumental, release chunk formula | **1479.73 s** | semantic 443.94 + NAR 1001.54 + VAE 34.23; exact 8,640,000 samples; WeMM **68**, rejected for noise/clipping/low-mid masking |
| YuE2-3B | `/v1/generate`, 180 s instrumental, clean low-crest condition | **1474.21 s** | semantic 429.99 + NAR 1010.79 + VAE 33.42; peak -0.575 dBFS, zero clipped samples; WeMM **100** |
| YuE2-3B | `/v1/generate`, 10 s vocal, 32 steps, metal | **121.34 s** | load 3.47 + semantic 10.29 + NAR 108.94 + VAE 2.11; five-bar ABC; WeMM **99**, vocal presence 0.9994, zero full-scale PCM samples |
| ACE-Music-V1-Flash | `/v1/generate`, requested 180 s vocal (164.8 s emitted), 50 steps, seed 20260101 | **991.94 s** | plan 15.18 + global LM 204.98 (4120/4500 tokens, early EOS) + encode 1.78 + DiT flow 611.09 (6 windows × 50 steps) + decoder 174.07 + WAV 0.02; 48 kHz stereo, 0 clipped; WeMM **99** (vocals 0.9998) |
| Sophon-Realtime-32B-Tag | ear, 8.73 s audio | 0.17 s | ≈52× realtime, 55 audio embeddings |
| Sophon-Realtime-32B-Tag | turn 1, cold | 18.54 s | prefill 8.16 + decode 9.40, first audio 12.96 s, 4.08 s speech |
| Sophon-Realtime-32B-Tag | turn 2, warm | **13.22 s** | prefill 2.83 s (static prompt reused), first audio 7.67 s |

The Music3 figures are 1-second, 2-step smoke benchmarks for end-to-end
accounting, not quality settings; production requests default to 20 seconds and
30 flow steps. ACE defaults to 50 flow steps; its full-chain figures are measured
through App5 with source captioning and the WeMM quality gate. The accepted ACE
run scored **99** after a review-guided caption revision (from 98) and emitted
164.8 s of its requested 180 s (early EOS at 4120/4500 LM tokens; generation
991.94 s); the first caption produced the full 180.000 s in 1126.06 s at 98. The speech figures are wall time for one 8.73 s utterance; decode overlaps
talker synthesis, so subtracting `talker_s` leaves ~4 tok/s of pure decoding,
and prefill runs at ~22 tok/s. Full per-phase tables are in
[docs/REALTIME.md](docs/REALTIME.md), [docs/IMAGE.md](docs/IMAGE.md) and
[docs/PERF.md](docs/PERF.md) (video Metal A/B).

### What sets the token rate

The text rates are far apart for one reason: they move different numbers of bytes
per step. Same method as the table above:

| model | best decode | bytes per step | what sets the ceiling |
|---|---|---|---|
| GLM-5.3-flash | 3.63 tok/s | ~8.06 GiB of experts per step | the expert bank does not fit in RAM |
| DeepSeek-V4.1 | 2.78 tok/s | ~18 GB, mostly bf16 dense | expert fp4 GEMV measures 58.5 GB/s |
| MiniMax-M3.1 | 1.48 tok/s | ~5 GiB of misses | same-shard read ceiling; a cache above 30 GiB feeds the compressor |
| Qwen3.5-9B | 20.0 tok/s | ~16.5 GB, all resident | the GPU's path to memory: 341 GB/s of a measured 368 (§61) |
| Inkling-2-Mini | 9.4 tok/s | selected packed experts from an 18.19 GiB resident arena | expert bandwidth plus per-layer host synchronization |
| Qwen4-35B-A3B-FP8 | 16.55 tok/s | 8 of 256 FP8 experts × 40 layers + HC/PLE serial work | batched CPU GEMV; Metal expert GEMV measured at parity, not a win (§151); the rest was one thread, not the wire (§168); the routed GEMV is 97.8% in-kernel at ~2 instructions per weight, so the byte-identical floor is ~59 ms/token (§171) |

The limits are arithmetic rather than a missing optimisation: an MoE step moves 20–30 GB,
the CPU cluster reads at most 123 GB/s, and the engine serves one token per weight read
(the full derivation is in [docs/PERF.md](docs/PERF.md)). The dense model is where that
argument breaks — 16.5 GB over the GPU's 368 GB/s is 45 ms a step, and that is the rate
it now runs at. What the same loop already bought elsewhere is the prefill side — 550
tokens in 95.5 s on MiniMax (5.8 tok/s), and a three-question decision sharing one prefix
in 102 s instead of 214 s. What is left for the dense model is one lever only: more than
one token per weight read.

That lever is built and measured, and it does not pay yet. `CWICK_Q35_VERIFY=k` runs k
consecutive positions through a single weight pass, and `CWICK_Q35_GPU_CHECK=1` finds every
row of it bitwise equal to the same GPU path run one row at a time — the recurrence state
rolls through k+1 slots, so keeping the accepted prefix is one `memmove`. That pass started
at 6.4 ms per extra row and is now 4.9 (81.8 ms at k = 8 against 47.4), because ablating the
kernel showed the marginal row was activation traffic through threadgroup memory rather than
arithmetic — the multiply-adds are 1.8 ms of a 65.8 ms pass — and reading the activations
straight out of device memory removed the staging and its barriers. The only drafter on hand
that reads no weights — continuing from an earlier occurrence of the last 2-6 tokens —
returns 1.08 to 1.24 tokens per pass, which is measurably slower end to end than not
drafting at all. The learned head on disk is now bound and measured rather than priced: it
costs 2.52 GB per draft token because it shares the 2.03 GB vocabulary projection (7.0 ms,
or ~1.7 ms against a candidate slice), and it is right 35.6% of the time at depth 1, 12.5%
at depth 2 and 0% at depth 3 — so every shape of `CWICK_Q35_SPEC` is slower than one row per
step (20.19 tok/s against 20.74) and it stays off by default. What blocks 40 is no longer
the price of a draft but the number of tokens one weight pass can yield: 40 needs 2.08, the
drafter tops out at 1.40, and that ceiling is a property of the weights. Every part and the
arithmetic are in [docs/DECISIONS.md](docs/DECISIONS.md) §62 through §65.

## Verification

Beta, and it moves fast. Every change is measured on this machine before it is
kept, and the ones that lost are written down in
[docs/DECISIONS.md](docs/DECISIONS.md) — including the ones that looked obvious.

```sh
make test        # regression suite: engines, sampler, prefix cache, server, web UI, apps, media, speech
make bench       # kernel timings without loading a checkpoint
make h3vgpuprobe # Metal GEMM/attention numerical probe, no checkpoint required
make h3vprobe    # video pipeline prober (built separately, not part of make test)
make h3vmuxprobe # mp4 container checks: avcC, ctts, stss
make wemmprobe   # WeMM checkpoint forward probe: top-20 logits and optional decode
make wemmmediaprobe # WeMM vision/audio embeddings, with optional reference dumps
make musicprobe  # Music3 checkpoint/open/generate/encoder/vocoder probe
```

Correctness is anchored, not eyeballed: a fixed prompt must produce a fixed
top-1 token id and logit, and kernel changes are cross-checked against reference
implementations (the fp8 tiled GEMM measures 8.3e-6, and the FP4 grouped kernel is
bit-identical to the single-row one). `cwick doctor` reads every resident byte plus
a strided sample of the expert bank, so a corrupt shard is found before a request
is, and `/v1/metrics` publishes the same state the logs print. Inkling's fixed
arithmetic prompt returns `4`, all three image dialects return `Corn`, and image
System One returns `corn` with probability 0.999928.

WeMM's fixed anchors compare text top-1/top-10 tokens against PyTorch, vision
embeddings at ≈0.9999 correlation and audio embeddings at ≈0.9994 correlation.
The bicubic resize anchor requires exact pixel parity. A mixed System One
audio-choice anchor returns `no` with p=0.954579, and hot-switch checks verify
that the previous resident model's memory is released before WeMM is reloaded.
These are regression anchors, not a claim of universal full-model equivalence.

Qwen4's greedy anchors keep the published FP8 weights intact: the router stays
raw BF16 (§149), the prefill GEMM and the 256-token chunk are byte-identical to
the batched-GEMV path (§158/§162), and the repaired FP8 batch bridge is
numerically equivalent to DeepSeek's `stride == k` path (§153). The four
endpoints were each exercised with the same image+video attachments and all
returned coherent text (§150).

Music3's condition encoder, DiT and vocoder are cross-checked against independent
PyTorch/MPS references; the corrected Flow-VAE encoder matches to
`5.51e-5` maximum absolute error and `0.9999999999945` correlation. Its
encoder→decoder round trip reaches `0.9998` waveform correlation, and the
reference-latent cover smoke test reaches `0.9858` correlation with the source
while remaining unclipped.

## Detailed Guides

Deep documentation lives in `docs/`, and every page switches between
[English](docs/ARCHITECTURE.md) and [简体中文](docs/ARCHITECTURE.zh-CN.md) on its
first line:

- [Runtime architecture and component map](docs/ARCHITECTURE.md)
- [Memory-bounded streaming and the storage split](docs/STORAGE.md)
- [Image endpoints, canvas rules and measured pipeline](docs/IMAGE.md)
- [Realtime speech and its measured full chain](docs/REALTIME.md)
- [Measured performance, phase by phase](docs/PERF.md)
- [Decisions: what was tried, rejected, and why](docs/DECISIONS.md)
- [OpenAI-compatible server reference](docs/SERVER.md) — API, auth, apps, storage
- [The DeepSeek backend](docs/DEEPSEEK-PORT.md)
- [The NemoChonk-Nano-95B-A7B port and its measurements](docs/NEMOCHONK.md)
- [The Muse-Glimmer-1.5-30B port, streaming rules and measurements](docs/MUSE.md)
- [Precision and per-checkpoint quantization](docs/PRECISION.md)
- [The verification suite](tests/test_cwick.c)

## FAQ

- **The first tokens are slow and the log shows a low cache hit.** A fresh
  process starts with an empty expert arena; `--warmup 32` pays that before the
  port opens (1013 → 590 ms/step, 17% → 68% hit on this build).
- **Every turn re-prefills the same prompt.** Nothing is being reused: check that
  `--prefix-cache-dir` is set and that the prompt really starts with the same
  tokens (a changed system prompt or timestamp breaks the prefix).
- **`swap` climbs and the machine gets hot.** Something else claimed the RAM:
  lower `--mem-fraction` or set `--max-memory`. Never run two cwick processes on
  one Mac, even with `CWICK_ALLOW_MULTI=1` — they evict each other's pages and
  both slow down by 2–3×.
- **A request returns 503 with `Retry-After`.** A model switch or a shutdown is in
  progress. Retry after the header's delay; a queued request is not an error and
  will be served.
- **Metal printed a warning and the output is identical but slower.** No usable
  GPU device was found; cwick falls back to the CPU GEMV rather than failing a
  generation. `--backend cpu` does the same on purpose.
- **A `doctor` run takes minutes.** It reads the whole resident spine and samples
  the expert bank; `--deep` reads the bank in full instead of sampling it.

## Directory Layout

```text
cwick/
├── cwick              the built binary
├── src/               the engine — C11, no third-party code
│   ├── main.c         CLI: setup | run | serve | doctor, and flag parsing
│   ├── server.c       HTTP, SSE, queue, auth, metrics, app-storage routes
│   ├── engine.c       request → prompt render → prefill/decode → stream
│   ├── spine.c        resident weights, memory plan, expert pin cache
│   ├── stream.c       F_NOCACHE SSD streaming, eviction, prefetch
│   ├── attention.c    MLA / GQA / DeltaNet kernels (NEON)
│   ├── moe.c          router and expert GEMV/GEMM
│   ├── ds_*.c         DeepSeek-V4.1 backend: FP4 experts, FP8 attention
│   ├── q35_*.c        Qwen3.5 backend: Gated DeltaNet + gated GQA, dense BF16
│   ├── mm_*.c         MiniMax-M3.1 backend: NVFP4 experts, bf16 GQA
│   ├── ik_*.c         Inkling-2-Mini backend: loop MoE, packed experts, vision tower
│   ├── q4_*.c/.h      Qwen4-35B-A3B-FP8: GDN + full attention, FP8 MoE, HC, PLE, layer-major prefill
│   ├── wemm_*.c/.h    WeMM-Video-35BA3B: Qwen3.5-MoE, prompt/media, ViT, Whisper+Q-Former
│   ├── wemm_decode.m  native ImageIO / AVFoundation / VideoToolbox / AudioToolbox decode
│   ├── nc_*.c/.h      NemoChonk-Nano-95B-A7B: MXFP4 experts on NEON, chunked prefill, vision, Tekken
│   ├── mg_*.c/.h      Muse-Glimmer-1.5-30B: dense BF16 decoder, ViT-G/14, to=ROLE prompt,
│   │                  whole-step Metal decode (kernels live in q35_shader.c)
│   ├── h3*.c/.m       MiniMax-H3-Image: conditioner, DiT, tiled VAE
│   ├── h3v*.c/.m      MiniMax-H3 video: Ref2VA DiT, temporal/tiled VAE, mp4
│   ├── music.c        MiniMax-Music3: global/depth LM, flow DiT, Flow-VAE
│   ├── yue2*.c/.m     YuE2-3B: tokenizer/sampler, MoT AR/NAR, flow matching, Oobleck VAE
│   ├── ace_lm.c       ACE-Music-V1-Flash: looped Qwen3.5-2B prompt, plan/music stages, sampling
│   ├── ace_dit.c      ACE-Music-V1-Flash: text towers, audio/refiner towers, flow solver
│   ├── ace_decoder.c  ACE-Music-V1-Flash: folded convolution decoder and inverse STFT
│   ├── rt_*.c         speech: .pt reader, audio tower, thinker, talker, flow, HiFT, VAD
│   ├── ws.c           WebSocket transport for /v1/realtime
│   ├── metal*.c/.m    Metal kernels and the zero-copy arena
│   ├── pfx.c          prefix-cache snapshots on disk
│   ├── jev.c          decision endpoint: per-model prompt grammars, letter readout,
│   │                  in-request shared prefix
│   ├── hub.c          model library: download jobs and catalog search
│   ├── store.c        one sqlite file per app
│   └── webui*.c       the console, embedded at build time
├── web/               console source: index.html, app.js, app.css, login.html
├── apps/              five H5 apps plus manifest.json (tic-tac-toe, kart, image, TeachMe, music)
├── docs/              architecture, storage, performance, decisions, server, precision,
│                      image, video, realtime, NemoChonk, Muse-Glimmer (English + Chinese)
├── tests/             test_cwick.c — regression suite
├── tools/             standalone C probes: kernels, layer tests, model runners
├── start.sh           recommended entry point (prefix cache + web + LAN + password)
└── download_model.sh  resumable checkpoint download
```

## License

MIT + NO CLAUDE (MITNC-1.0). See [LICENSE](LICENSE). Permissive MIT-style terms
for everyone except Anthropic, PBC and its affiliates (SPDX: `LicenseRef-MITNC-1.0`).
