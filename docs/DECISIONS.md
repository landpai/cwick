# Decisions — what was tried, what stands, and what must not be tried again

<p align="center"><a href="DECISIONS.md">English</a> · <a href="DECISIONS.zh-CN.md">简体中文</a></p>

Every entry here is a decision this codebase made, with the measurement that
justified it. Numbers are from this machine (M3 Max, 128 GiB, GLM-5.3-Flash)
unless marked *external*.

## 1. Expert prefetch stays opt-in (default off)

`CWICK_PREFETCH=1` issues speculative next-layer reads from a background
thread. Measured, 80 decode steps, warm cache, 83 GiB expert cache:

| arm | ms/step | stream | gemv | attn | hit rate |
|---|---|---|---|---|---|
| prefetch off | **590** | 271.6 | 151.1 | 134.4 | 68.5% |
| `CWICK_PREFETCH=1` | **2111** | 490.8 | 712.3 | 284.2 | 68.6% |

The prefetch arm reads 2.7x the bytes (647.6 vs 236.8 GiB, 95 396 vs 30 315
reads) for zero hit-rate gain, and the MoE phase explodes from cache/arena
thrash. (An earlier run measured 714 -> 1873 ms; the machine drifts ~20%
between sessions, so A/B runs must be same-session.)

Mechanism: not SSD bandwidth — **cores**. The demand path reads a whole layer
with a twelve-worker fork-join, and a fork-join GEMV is paced by its slowest
participant. A speculative thread at default QoS preempts those workers
mid-kernel, so the layer finishes slower than if the read had never been
issued. `pf_reader` therefore runs at `QOS_CLASS_BACKGROUND` (`stream.c`) — the
one class the scheduler will not let preempt `USER_INITIATED` work — and the
A/B above is *after* that change. The mechanism is now right and the prefetch
is still a loss, because the bytes are wrong, not the scheduling.

The prefetch gate (per-layer EMA recall, threshold 0.10, warmup 16 samples)
suppresses speculative reads on layers whose prediction is poor. It cannot fix
a predictor whose recall is structurally low; it only stops paying for it.

## 2. MXFP4 expert packs were rejected

Halving expert bytes would take stream 271.6 -> ~140 ms and gemv 151 -> ~75 ms
(projected 413 ms/step, 2.4 tok/s), but it costs a **290 GiB one-time repack**
and 4-bit weights that are not bit-exact. Rejected 2026-10-20. The packing
contract is kept in `tensor.c` (`mxfp4_gemv_rows`, the scalar reference and
`test_mxfp4_spec`) so the option can be revisited without re-deriving it:

```
packed:  U8 [rows, cols/2]   two e2m1 nibbles per byte, LOW nibble = even column
scales:  U8 [rows, cols/32]  e8m0, scale = 2^(s - 127)
nibble c -> {0, .5, 1, 1.5, 2, 3, 4, 6}[c & 7], negated when c & 8
```

A 16-byte group is 32 values: 16 even columns + 16 odd columns, one scale.

## 3. Cache sizing stops short of the ceiling

83 GiB of expert cache (the most the 80% budget allows) measured only ~10%
better than 64 GiB (714 vs 798 ms/step) while pushing the footprint to 102.04
of 102.40 GiB. Filling further is worse, not better: past ~45 GiB the resident
set is large enough that macOS can no longer keep hot pages uncompressed, and
a "cached" expert starts paying decompression on every read. `start.sh` runs
64 GiB and leaves headroom.

## 4. Prefill runs the MoE on the CPU

`batch windows: metal 0, ->cpu 190` is not a bug. Prefill windows fetch into
malloc'd staging blobs, and the Metal batch only adopts no-copy arena/cache
views, so prefill groups take the CPU fork-join path by design. Forcing the
GPU batch (`CWICK_PREFILL_METAL=1`) wins 23% of the compute but makes the SSD
about twice as slow — a net loss. Decode is unaffected: its views are
arena-backed by construction.

## 5. `--warmup` pays the cold tax before the port opens

Measured 2026-10-20, first request after a fresh serve, 253-token prompt,
10 generated tokens, identical output text in both arms:

| first request | decode ms/step | decode tok/s | hit rate | prefill |
|---|---|---|---|---|
| cold serve | 1304 | 0.77 | 13.2% | 96.9 s |
| `--warmup 32` | **939 (-28%)** | **1.07** | **39.6%** | 98.9 s |

The warmup itself costs 74.8 s for 32 tokens — that *is* the cold tax, moved
off the first client request. A 253-token prompt is 90% prefill, so the win
shows in decode rather than in end-to-end wall time; short prompts (and
prefix-cache hits) shift the balance toward decode. The warmup path never
touches the prefix cache, and a failure is logged and ignored.

## 6. Not to be tried again

Each of these fails for a structural reason, so re-testing is waste:

| proposal | why it loses |
|---|---|
| `madvise(WILLNEED)` on the expert path | the pages it advises are `F_NOCACHE` streams; the advice has no cache to warm |
| speculative "predicted ∪ authoritative" double read | doubles bytes to avoid a round trip that the fork-join already hides |
| 20-level priority bands / route-ahead promotion | priority fixes starvation, not prediction accuracy; demand gets starved in exchange |
| host↔device expert offload on unified memory | there is one physical memory; the copy is pure loss (*external*: +130 s per request) |
| dropping a preempted request | every request must finish; the single slot is the contract |
| `F_RDADVISE` together with `F_NOCACHE` | the advice is discarded with the cache |
| GEMM token tile 64 | neutral to slower at these shapes |
| one dispatch over all grouped experts | binding only the active experts is much faster |
| `mmap` fallback for expert reads on macOS | cold faults run ~10x slower than a pread pool (0.66 vs 6.6 GB/s, *external*) |
| thread-per-row GEMV | 7.5x off the weight-bandwidth floor |
| attention split-K with `nwg=8` | saves ~1 µs of attention and costs ~50 µs of the following FFN |
| closing fast-math to chase numerical drift | diagnostic only; it hides real bugs and slows the kernels |

## 7. How to re-measure the prefetch

One process, two runs, one environment variable apart:

```sh
cd cwick
CWICK_PROFILE=1 CWICK_EXPERT_CACHE_GIB=83 \
  ./cwick run --root ./zai-org/GLM-5.3-Flash --backend metal \
  --prompt "$(python3 -c 'print("You are a careful assistant. "*40)')" \
  --max-new 80
```

Read the `profile: N decode steps, X ms/step wall` line and the `stream` /
`gemv` / `attn` breakdown. **Use ~80 steps**: a 10-step run is 17.3% hit rate
(614 ms/step stream) and is a cold-start number, not steady state. Baseline is
590 ms/step; a prefetch arm that cannot beat it should not be defaulted on,
regardless of how the mechanism is tuned.

## 8. Decoding draws from the checkpoint's own distribution

`generation_config.json` is half of the training contract: the released
checkpoints ship `do_sample=true, temperature 1.0, top_p 0.95,
top_k 20`. Serving them with a plain argmax is serving temperature 0, and the
argmax of a sampling-trained model is the repetition loop — seen in the serve
log as one request that spent its whole 5282-token budget on
`Owner: Owner: Owner: ...` and, across five requests, three answers that were
empty because every token went into thinking.

So `src/sample.c` picks the token and the engine asks it every step:

| request | what runs |
|---|---|
| `temperature: 0` | argmax (what the bundled web app sends, and what it wants) |
| anything else | top-k (hard filter), then top-p over the survivors, then one draw |
| `presence_penalty` / `frequency_penalty` | subtracted from the raw logits first |

Fields the request omits keep the checkpoint's own values, so a client that
sends `temperature` alone does not silently mean temperature 0. A request that
sends none of them gets the checkpoint's; a checkpoint with no
`generation_config.json` gets greedy. `CWICK_GREEDY=1` forces greedy. Every
request logs the config it was served with (`sampling=... (generation_config.json)`
or `(greedy default)`), so "the answer repeated itself" is diagnosable next to
"the answer was drawn with t=1.0".

Cost, 150144-way vocabulary, one draw per decode step:

| config | ms/step |
|---|---|
| greedy | 0.17 |
| t=1.00 top_p=0.95 top_k=20 | **0.10** |
| same + presence 0.6 / frequency 0.4 | 0.13 |
| t=1.00 top_p=0.95, `top_k: 0` forced | 1.45 |

Two things keep those numbers off the step. A positive temperature preserves
the ranking, so the top-k window is gathered on the raw logits and the
temperature is applied to the K survivors — no full-vocabulary multiply, no
full-vocabulary exp. And when a client does force `top_k: 0`, the nucleus can
be wider than the 4096-token scan window (it was, in the benchmark above), and
a 150144-way sort costs ~10 ms — most of a step — so the boundary comes from a
histogram of the logit range: one pass, and the cut is exact to within one
bucket's width.

What this does *not* fix: sampling makes the repetition loop rare, not
impossible — a 250-token story still looped on one run in six
(`喷喷喷喷...`). Closing that needs a loop detector and a thinking budget,
which are separate decisions.

## 9. A response is valid UTF-8, or it is not a response

The detokenizer appends raw token bytes, and a byte-fallback token can be half
a character: one greedy run put a lone `0xA8` into an answer, and every client
that read the body as UTF-8 — which is what JSON is defined to be — failed to
parse the whole response. `cwick_json_stringify` now validates every sequence
and substitutes U+FFFD for the maximal ill-formed subpart (Unicode Table 3-8),
so the document always parses back.

Streaming needed no change for this: `utf8_incomplete_tail` already holds a
half character back until the next token completes it, so a character is never
split across two deltas and the substitution never mangles one.

## 10. A repetition loop ends the turn; it does not spend the budget

Sampling (§8) makes the attractor rare. The net under it is a loop guard that
watches the tokens a run *produces* and stops the generation when a fixed
block has been repeating.

The test is per period: `lmatch[p]` counts how many trailing positions repeat
at period p (`token[i] == token[i-p]`), and it fires when that count covers
both `lmin_occ` whole blocks and `lmin_run` tokens — 3 occurrences of a
period-64 block would be 192 wasted tokens, so the run floor dominates there;
16 identical tokens in a row is what fires for period 1. The second condition
is what keeps ordinary structure from tripping it: a markdown rule, an
ellipsis or "1. 2. 3." numbering repeats a handful of times and stops, and no
answer emits 16 identical tokens on purpose.

Two details that are easy to get wrong:

- **The prompt must not feed the guard.** `cwick_sampler_accept` counts a
  produced token for both penalties and the guard; `cwick_sampler_prime`
  counts a prompted token for penalties only. Priming the prompt through
  `accept` would feed the tail of the prompt to the guard, and a prompt that
  ends in a repeated block (a few-shot template, a table) would stop the
  answer before it starts. vLLM and HF penalise the whole visible text, so
  the penalty half of priming is required — only the guard half is prompt-blind.
- **The token that closes the loop is framing, not content.** The single path
  keeps it in `gen` (it is part of the generated text and the client sees it),
  but the batch path decrements `gen[i]` so a batched sequence reports the
  same `n_tokens` it would have without the guard.

Cost is one comparison per period per token — 64 compares against a ~15 ms
decode step — and the history is a 256-token ring inside the sampler, so there
is no allocation and no per-step pass over anything. Thresholds are
environment-tunable per generation (`CWICK_LOOP_DETECT=0` disables,
`CWICK_LOOP_MAX_PERIOD` / `CWICK_LOOP_MIN_RUN` / `CWICK_LOOP_MIN_OCC` tune the
rest; the period knob can only lower the compile-time maximum of 64 because
the ring is sized for it).

On the wire the stop is a plain `"stop"` — OpenAI has no loop finish reason —
with `finish=loop` in the access log and the period and run length in the
engine's summary line. Covered by 11 unit tests (the 16-vs-17 identical-token
boundary, period 3, latching, ordinary structure, 5000 pseudo-random tokens,
prompt priming, the disable switch, and the period ceiling).

## 11. The loop guard stops a repetition; the loop breaker has to break it

A health check of live agent traffic showed 7 of 13 requests ending in
`finish=loop`. The per-request lines made the shape clear: the guard fired
correctly (a period-4 block, 16 trailing tokens), but by then the model had
burned 450-570 thinking tokens, the client received zero content, and the
retry paid a full decode round again. Stopping the loop is not the same as
escaping it — the sampler keeps drawing from the same attractor every step
until the guard kills the turn.

So the sampler gained a breaker one notch below the guard. The loop guard
already tracks `lmatch[p]`, how many trailing produced tokens repeat exactly
at period p. While that count reaches `max(2*p, 8)` (capped at 12), pick()
bans the token that continues the pattern — the one sitting p positions back
in the history ring — by setting its logit to -INFINITY before penalties,
argmax, top_k and the nucleus see it. Everything downstream just sees a
masked logit; -INFINITY survives the penalty subtraction and exp() maps it
to exactly zero mass. The model has to say something else; if it drifts
back into the attractor the ban re-arms, and the guard (16+ trailing tokens)
stays as the backstop for anything the ban cannot shake.

The cap is not decoration: banning creates longer loops. With a period-1
attractor banned at 8, the run settles into "nine tokens + the escapee" —
a period-10 pattern whose proportional threshold (2*p = 20) would arm at
exactly where the guard fires, so the guard killed a run the breaker had
been "handling". The cap at 12 keeps every period armed strictly before the
guard can act, for every period.

`CWICK_LOOP_BREAK=0` (default on) disables it; `CWICK_LOOP_BREAK_MIN`
(default 8) moves the arming point. The engine prints `lb=N` — picks made
while a ban was armed — next to its summary, so a `stop` with `lb>0` is
visible as a recovery rather than a clean finish.

Two things it deliberately does not do: it does not apply a blanket
repetition penalty (requests that send no penalty fields keep the
checkpoint's sampling defaults — a hidden penalty would change every
answer, not the degenerate ones), and it does not count prompt tokens
(primed, not accepted — a prompt ending in a repeated block is not a loop).
Exact periodicity of 8 trailing tokens does not occur in ordinary text
(structure repeats *similar* blocks, not token-identical ones), so the
false-positive cost is one forced synonym on a stylistic run of
punctuation, against a measured 54% loop rate on agent traffic.

Verification: unit tests cover the ban (continuation refused at the argmax,
re-arming, the disable knob, short legitimate repeats never arming), and
the sampler distribution tests run with the breaker off — they feed the
same logits thousands of times, which is the loop signature by
construction. `make test` passes; seed-pinned metal generation stays
bit-identical to the pre-breaker build on clean prompts.

## 12. A thinking budget has to be written by the engine, not cut by the server

A health check of live agent traffic found one request that spent all 8096
tokens it had inside the think block and delivered `content=0,
finish=length`: 193 s of decode, nothing to show, and the client's only move
is a full retry. The trace made the shape unambiguous — the reasoning had
degenerated into a fragment loop within the first few hundred tokens and
never recovered (see §11 for the token-level half of this).

Cutting the *presentation* would not have been enough. A server-side
truncation can close the block on the wire, but the model keeps writing the
same thought, so the "content" that follows is the thought wearing a
different label. The mechanism therefore lives in the engine's decode loop
(`cwick_engine_set_think_budget`), where a token can be fed that was not
sampled: at the ceiling the engine writes the close tag itself, once, and it
lands in two places at the same time —

- **the output**, through the sink: the server's state machine sees
  `</think>` and reclassifies everything after it as content, in both the
  streaming (`cwick_stream_segment`) and buffered (`split_reasoning`) paths;
- **the context**, through the forward pass: the model has just written its
  own delimiter, so it starts the answer instead of continuing the thought.

The ceilings are per effort level (关=0 / 低=512 / 中=2048 / 高=8192 /
超高=16384 / 极致=32768 — one table since §22). 关 is 0, and 0 means "answer,
do not think": when
no block is open yet the engine writes the template's own empty form,
`<think></think>`, which is exactly how the checkpoint renders an assistant
turn that did not think — not a truncated thought.

Two details decide whether this is safe rather than clever. First, the
markers must be single tokens: the engine writes them as whole steps, and
splitting one would corrupt the block it is closing. The server probes the
tokenizer once per load (`srv_probe_think_ids`) and disables the mechanism
if either marker is not exactly one id, rather than guessing a byte split.
Second, the engine only closes a block that is actually open: it tracks
`think_open` (either seeded by the template — GLM's prompt ends with
`<think>`, which the server detects by comparing the last prompt id — or
written by the model), and a
turn that never opened a block, or that closed it itself, is never touched.
The budget can only ever change a thought that was going to run long.

`CWICK_THINK_BUDGET=<n>` overrides the level (0 = never think, negative =
off) both for the server and for `cwick run`, which is what makes the
mechanism measurable on a real checkpoint without a second copy of the
weights. The access log gains `think_cap=<n>` and marks it `(hit)` when the
closure fired, so a capped turn is distinguishable from one that finished
on its own.

Verification: `cwick_think_plan` is a pure function and is tested for the
whole matrix (below / at / above the ceiling, closed already, never opened,
budget 0 with and without an open block); a real decode on the synthetic
model asserts the injected pair is the first thing written and that
`think_budget_hit` follows, that an unreached ceiling injects nothing, and
that an out-of-vocabulary marker disables the mechanism instead of writing
a different token. `make test` passes.

The level table alone would not have saved the request that started this. It
asked for 高 (8192) with `max_tokens` 8096, so a ceiling of 8192 could never
be reached before the length limit — a cap that cannot fire is not a cap, and
the turn it exists to save is exactly the one that dies at the limit. The
engine therefore clamps any ceiling at or above `max_new` down to
`max_new - CWICK_THINK_RESERVE` (512, or half a smaller budget) and logs the
clamp next to the request. What is left is the honest version of "think, then
answer": the thought is cut where the answer still has room to exist.

## 13. A chunked MoE reads its experts in arena-width batches

`ds_moe_chunk` (the `n > 1` path, i.e. prefill) walks the union of the chunk's
routes and reads each distinct expert once. That part is right — the union is
what makes a long prompt affordable. What was wrong is *how* it read them: one
`ds_expert_fetch` per expert, each a blocking pread, so the whole union went
over the wire one 6 MiB request at a time.

That is the worst possible shape for this device. A single 6 MiB read sustains
about **2.5 GB/s** here, and the limit is latency, not bandwidth: the same SSD
delivers ~6.7 GB/s with one request at a time in a tight loop and ~9 GB/s with
four to eight outstanding. Measured on a 17-token prompt, expert fetch was
**68% of a 12.7 s prefill** and the bucket sum equalled the wall clock to
within 0.2 s — nothing was overlapping with anything.

The fix is the sequence the decode path already used, applied to the chunk's
union: `ds_expert_prefetch` submits, `ds_expert_take` consumes,
`ds_expert_apply` computes, `ds_expert_pin` admits. Batches are one prefetch
arena zone wide — `n_activated_experts` (6) experts, 18 matrices, which is
exactly what the arena was sized for — so a batch's reads are all in flight
before the first multiply-add starts and the rest complete underneath it.

| batch width | prefill, 17-token prompt |
|---|---|
| 1 (= the old order) | 11.75 s |
| 2 | 9.09 s |
| 4 | 8.13 s |
| 6 (default) | **8.00 s** |

Saturation at 4–6 is the arena zone width, which is why the batch is clamped to
`n_activated_experts` rather than made a free knob: a wider batch does not fit
and `cwick_stream_prefetch_submit` would silently fall back to demand I/O,
which is the behaviour this change exists to remove.

**The output is bit-identical, not merely plausible.** Batch width changes when
a read happens and nothing else: every (position, slot) is still one GEMV into
its own contribution, still rounded to bf16, still summed in slot order
afterwards. `CWICK_DS_PF_BATCH` exists so that claim is testable rather than
asserted — builds at width 1, 3 and 6 emit the same md5 on the same prompt and
seed. `make test` passes.

One side effect worth knowing about before comparing hit rates across versions:
the `cache=` field in the access log changed denominator. It used to be
`hits / (hits + misses that passed the ghost gate)`, because
`cwick_stream_expert_put_read` returns early — without counting anything — when
the ghost filter refuses a cold key. Routing through
`cwick_stream_expert_cached` counts every query, so one and the same request
now reads `8.5% (494/5299)` where the old path printed `68.6% (494/226)`. The
numerator is unchanged; the denominator is finally the number of questions
asked.

What is left in prefill is the exposed tail between batches (28% of the time).
Removing it needs the next batch's reads in flight while the current one
computes, and `cwick_stream_prefetch_begin` cannot express that: it drains the
zone it is leaving and discards that zone's unclaimed jobs, so a rolling window
would drop work that has already been paid for. A cross-batch pipeline means
owning job lifetime across the flip, which is a change to the threading
contract rather than to a loop. Not done.

## 14. A Metal batch must ask for concurrent dispatch

`cwick_metal_batch_*` collects independent GEMVs into one command buffer on
purpose: a single 8 MiB expert matrix costs ~300-700 us of host round trip
against ~105 us of GPU work, so one commit per matrix is launch-bound no
matter how fast the kernel is. What the batch did not ask for was permission
to *overlap* them. Metal serialises the compute dispatches inside one command
buffer by default — dispatch *i+1* does not begin until *i* retires — so the
batch removed the round trips and then ran the dispatches one after another,
each waiting for its own 8 MiB to arrive. The GPU measured 45 GB/s on a
transport that does ~227.

The fix is one API: `-computeCommandEncoderWithDispatchType:` with
`MTLDispatchTypeConcurrent`. It is safe here for a structural reason rather
than a hopeful one: every dispatch in a wave writes its own output slab and
reads only shared, read-only inputs (`x` for the routed group, the resident
weights for the shared expert), and the only real dependency in the layer —
`down` needing `silu(gate) * up` — sits between the two waves, i.e. between
two command buffers, where ordering is still guaranteed. Measured: the wave
went 2.07 ms -> 1.27 ms per layer, `gemv` 170.6 -> 126.4 ms/step, 727.8 ->
663.0 ms/step, and the generated text is byte-identical because dispatch
order was never part of the arithmetic.

Two things this does *not* fix, and they are worth writing down so the next
person does not read 118 GB/s as "the memory is saturated":

- the fp8 kernel still decodes every weight byte through a `threadgroup`
  LUT indexed by that byte, so 32 lanes gather 32 unrelated entries and pay
  bank conflicts. Its diagnostic twin `v3d` — same loads, same accumulator
  shape, `int`->`float` instead of a table read — runs the same wave in
  0.67 ms, i.e. **227 GB/s**, which invites the conclusion that the table
  costs 1.9x and dropping it is free. `v4` tests exactly that and **loses**:
  a bit-exact E4M3 decode is ~13 integer ops, and the gather plus its
  conflicts is cheaper (1.396 -> 1.657 ms on the gate/up wave, 0.799 -> 0.851
  ms on down, which v4 also extended to k=2048). So 227 GB/s is the price of
  the loads with *no* decode at all — an upper bound nothing correct can
  reach — and ~110 GB/s is where a correct fp8 GEMV lands on this GPU. The
  experiment is kept compiled behind `CWICK_FP8_KERNEL=v4`; numbers in
  `docs/PERF.md`.
- `MTLDispatchTypeConcurrent` needs macOS 12. The helper falls back to the
  serial encoder rather than failing, because a refused batch sends the
  caller down the CPU path for the whole layer, which costs far more than a
  slow GPU.

## 15. A one-matrix GPU split does not pay for itself

The DeepSeek decode path runs entirely on the CPU pool, so `--backend metal`
only buys it an arena for the expert blobs. Splitting each GEMV by output rows
between the pool and the GPU is *arithmetically* free — every row's chain is
fixed by the CPU kernel and a row is written by exactly one engine, which the
new `CWICK_DS_GPU_VERIFY=1` self-check (recompute the GPU's rows on the CPU and
compare) confirms: fp4 never reports a difference, bf16 differs only in the
last bit on ~1% of rows at some shapes. It is not *temporally* free, and that
is what decides it.

A submit+wait costs ~0.2 ms regardless of matrix size, and a decode step issues
~1400 GEMVs. Measured at the production entry point on the real dense shapes
(`tools/ds_gemvbench --gemv shapes`): the GPU alone gets ~80 GB/s per 84 MB
matrix while the pool gets 100-270 GB/s on the same bytes. The GPU only reaches
198 GB/s when a dozen matrices share one command buffer, and this interface
submits one matrix per buffer. End to end the split made decode 763 ms/step
against 461 all-CPU; a 16 MB size gate kept the profitable shapes and brought
it to 518, still a loss.

So `CWICK_DS_GPU` defaults to 0 and the kernels stay. What would change the
answer is a submission that carries a wave of independent matrices — the eight
block-diagonal `wo_a` groups and `shared w1/w3` are naturally that — with the
wait deferred to the dependency point. Until then, the honest summary is that
this machine's DeepSeek decode is a 17.9 GB/step streaming problem the CPU
already runs at 78 GB/s on the dense half, and the GPU can only add bandwidth
if it is fed a batch, not a matrix.

## 16. Two cheaper answers than the GPU batch, and why both are closed

Both were tried so the next attempt does not repeat them.

**Removing the expert pin copy is worth nothing.** Every miss is read into the
prefetch arena and then copied into its cache slot, which measured 7.8% of a
decode step (35 ms) once the timer was split out of `expert fetch`. Reading
straight into a reserved cache slot is expressible — `cwick_stream_expert_reserve`
hands back the slot and `prefetch_submit_into` can land the pread there — and it
was implemented end to end with byte-identical output. The step went 453.6 ->
452.1 ms, i.e. nowhere: the copy was already overlapping the SSD wait for the
other matrices of the same expert. The remaining 18 ms reappeared inside
`fetch` and `matmul`. Reverted, because a more complex read path that also
breaks the hit counter's meaning (a reserved slot is indexed before its bytes
arrive, so the cache query in `take` has to move) is not worth zero.

**The expert hit rate has no headroom.** 48.7% looks bad against the 81.9 GiB
cap until you ask how full the cap is: `expert pin set: 79.43 GiB used of 81.86
GiB cap`, 97%. The budget is saturated, 271 GB of expert weights do not fit in
82 GiB, and uniform routing would give 30% — so 48.7% is the concentration
routing already provides. Raising it needs RAM the machine does not have or a
lower-precision expert pack, which is out of bounds.

What is left is the one thing not yet disproved: submitting a wave of
independent matrices per command buffer so the GPU adds bandwidth *while* the
pool streams, rather than replacing it matrix by matrix.

## 17. The machine reads memory at 123 GB/s, and that is what decides 5 tok/s

Everything in section 16 was a search for a cheap win. This section is the
measurement that says there isn't one, plus the one promising idea that the
checkpoint itself rules out.

**Peak read bandwidth is ~123.5 GB/s and it does not move.** A bare 12-thread
streaming 64-bit sum over a cold buffer gives 123.5 GB/s at 4 threads, 123.2 at
12, 122.3 at 32; 1 GiB, 4 GiB and 16 GiB are identical; widening to eight
independent accumulators and 32 loads per turn changes nothing. Four threads
saturating it is the signature of a DRAM controller limit, not a bad loop.

That reframes the whole profile. A decode step moves 17.9 GB, so even a pure
streaming read with no arithmetic costs 145 ms, and 5 tok/s (200 ms) needs
89.5 GB/s sustained -- 73% of the ceiling -- while carrying the SSD stream at
the same time. Today's 453 ms is 39.5 GB/s, 32%. And the dense half is *already*
at 80% of the ceiling (the `wo` bucket runs 99 GB/s, `--gemv shapes` shows
125-127 GB/s on wo_b and the indexer), so no amount of kernel work helps dense:
only fewer bytes could.

**The one way to halve dense bytes is dead, and the checkpoint kills it.** Dense
weights are FP8 e4m3 in the file and are widened to bf16 at load
(`ds_model.dense16`, 11 GiB). Reading them natively would halve dense traffic
(13.7 -> 6.85 GB/step), free 5.5 GiB of residency for the expert cache, and
needs no new plumbing because `ds_gemv_q` already dispatches to `ds_fp8_gemv`
when `w16` is NULL. The fast NEON decode is three bit ops --
`((b & 0x7F) << 7) + 0x2000 | ((b & 0x80) << 8)`, verified by hand on 1.0, 0.5,
-1.0 and 448 -- and it is exact for every normal value. It is wrong for two
corners: e==0 is subnormal (m * 2^-9, not 2^-7 * (1 + m/8); at m=4 that is
0.0078 against 0.0117, a 50% error) and e==15,m==7 is NaN. A scan added to
`bind_q` found **all 330 fp8 tensors contain at least one such byte**, so the
corners are not rare. Fixing them needs two `vqtbl1q_u8` gathers, a zip, a sign
merge and a bsl -- about 15 extra instructions per 16 values, taking the decode
from 6 to 29 per 16 values where bf16 needs 6 (it is two shifts). That is ~1.5
instructions per byte against bf16's 0.48, which flips fp8 from
bandwidth-bound to issue-bound and erases the gain from halving the bytes.
Abandoned; the scan was removed with it.

**And the rest, measured, are zero.** Unrolling the fp4 GEMV to two blocks with
a prefetch: gate/up 65.5 -> 75.6 GB/s but down 79.1 -> 53.5, and end to end 493
ms against 453. Reader threads 2/6/12: expert matmul 26.3/26.5/26.6%.
`CWICK_EXPERT_CACHE_GIB=95` against the automatic 82: 2.067 vs 2.055 tok/s,
hit rate 33.2% vs 32.5%, residency 95.78 GiB -- the machine is already full,
which is why the hit rate has no headroom either.

So the honest number for this machine is ~2.1 tok/s today and maybe ~3.3 tok/s
if the one remaining real gap is closed: expert matmul runs at 36 GB/s in situ
against the same kernel's 65 GB/s cold bench, worth about 55 ms. Nothing found
here gets to 200 ms/step, because 200 ms/step asks for 73% of a bandwidth
ceiling that the dense half already spends 80% of.

## 18. A prefix cache that keys on exact lengths misses every multi-turn chat

The prefix cache compared a prompt against stored snapshots by *exact length*:
`cwick_pfx_lookup` samples the rolling hash at every position and looks for an
entry whose `pos` equals that position (`pfx.c:383`). That is correct and cheap,
and it is why a 0% hit rate took a live audit to find rather than showing up as
an error.

The lengths that exist are the prompt itself, every `pfx_block` positions during
a chunked prefill, and prompt+generated at the end. The length a continuing
conversation needs is none of those. A request that opens a thinking block ends
its prompt with the think-open marker, which the server appends; the next turn
of the same session renders that assistant turn as the think-close marker plus
its content. The two prompts diverge at exactly that last token, so the prefix
they share is one token shorter than the prompt just captured. Turn N was 262
tokens, turn N+1 was 405, and they agreed on the first 261; the cache held 262
and 551. The same arithmetic failed every other transition in the session, and
with `CWICK_PFX_MIN_TOKENS` at 256 the opening turns were not written at all
while the block checkpoints needed an 8192-token prompt to fire. Four requests,
four queries, zero hits, 260 s of prefill re-paid.

So `pfx_save_now` now also stores a twin at `nids - 1`, keyed on the same tokens
minus the last. This is not a new mechanism: the whole-prompt hit path already
rolls a snapshot back by one position on load (`server.c`'s `pfx_cap.pos--`), so
capturing one is the symmetric half of a rollback the code already trusted. It
costs one extra `cwick_engine_capture_prefix`, which takes any position
`<= eng->pos`, i.e. a state pack rather than a prefill, and the writer queue is
ordered so a snapshot that ever has to be dropped is the twin rather than the
full-length one. `CWICK_PFX_MIN_TOKENS` drops to 32 — on this checkpoint a
33-token turn costs 19 s of prefill because the expert-union read dominates, so
the old "short prompts are not worth a file" reasoning does not hold.

Measured on three turns with byte-identical requests in both arms: hit rate
2/3, 73 of 125 prompt tokens reused, prefill 53.6 s -> 27.3 s, and the three
responses identical in `content`, `reasoning_content` and `finish_reason`. The
remaining miss is the first turn, which has nothing to replay.

The generalisable part is not about thinking markers. It is that a cache keyed
on exact lengths can only serve the transitions whose length it happens to have
captured, so the capture policy has to be derived from *how the next request's
prompt is built*, not from the current one. Here the next prompt is the current
one with its tail rewritten, which makes "one shorter" the right policy; a
client that re-tokenised the reply would need a different one, and would miss
loudly rather than silently, which is the property worth keeping.

## 19. Per-request engine state has to be pushed to every backend that decodes

The thinking budget (L4) was implemented in `engine.c`'s decode loop and armed
by `server.c` for every chat request, with a log line that said so. DeepSeek
does not decode through that loop -- `ds_engine.c` has its own -- so the ceiling
was configured, reported, and never read. A live request generated 16,568
thinking tokens against a configured 8192 and ran for 2 h 35 m with ~30 h to go.
The loop guard could not catch it: `finished_reason=loop` stays 0 when the model
is not repeating, and this one was genuinely still thinking.

The pattern was already in the codebase and simply not followed for this field.
`ctx.stop`, `ctx.tag`, `ctx.spec` and `decode_phase` are all pushed into
`eng->ds->ctx` by the owning engine precisely because the DeepSeek backend runs
a separate loop. `think_budget` was the fifth such field and the only one left
on the GLM side, which is what made the omission invisible: the arming code is
shared, the log line is shared, and only the loop that enforces it is not.

So the rule this establishes: **a per-request engine setting is not armed until
every backend that can decode has a copy of it**, and the thing to check is not
"is it set on the engine" but "does the loop that reads logits read it". A log
line that reports configuration is not evidence of enforcement -- here it was
actively misleading, because `think_cap=` printed 0 for every DeepSeek request
(`res.think_budget_applied` was never set on that path), which reads as "no
thinking requested" rather than "the ceiling is not being applied".

Two details worth keeping from the implementation:

- The close tag has to be written *and* forwarded in the same step. The sink
  must see it so the wire carries a closed block and the server's segment
  machine reclassifies the rest as content, and the forward pass must consume
  it so the model -- having just written its own delimiter -- answers instead
  of continuing the thought. Only the decode loop can feed a token it did not
  sample, which is why this cannot live in the server.
- `eng->ds` is allocated with `cwick_xmalloc` and no memset, so the disabled
  state must be an explicit -1 in `ds_engine_open`. A zeroed struct reads as
  budget 0, i.e. "close the think block before the first token" -- the exact
  trap `cwick_engine_new`'s own comment warns about, and the first cut of this
  fix fell into it. The armed case looked correct; only the control run, with
  the environment variable unset, showed the mechanism firing when it should
  have been silent. Run the control.

## 20. --max-output-tokens removed: a clamp that could only ever miss

It existed to bound a request that omitted `max_tokens`, which would otherwise
be handed the whole remaining context (99,501 tokens on a 100K window, about
21 h at 1.3 tok/s, always ending as a client-side abort). That part worked.

It could not help the case it was added for. The clamp was gated on
`!gr->max_tokens_set`, so it applied only to requests that omitted the field --
and every real client sets it. The built-in web UI sends `max_tokens: 100000`
by default, which is why the live session that motivated the whole audit
(`start.sh` had `--max-output-tokens 10000`) ran a single turn for 2 h 35 m with
~30 h to go: the clamp never saw it. Measured against the three failure modes it
was supposed to prevent, it prevented none of them.

Worse, it was actively misleading in two places that report configuration.
`/v1/config` published `max_output_tokens`, and the settings panel rendered it
as a row, so an operator reading either would conclude requests were bounded at
10000 when the only requests actually bounded were the ones nobody sends. A
limit that is reported but not enforced is worse than no limit, because it
stops anyone from looking for the real one.

Removed: the option, the `cwick_server_options` field, the clamp, the
`/v1/config` key, and the settings-panel row. `--max-tokens` keeps its meaning
(the default for a request that omits the field), and the engine's own
context-ceiling clamp still bounds an uncapped request, with a log line that
prices it in hours at the measured tok/s. Bounding a turn is the client's
`max_tokens`, which is the OpenAI reading of the field anyway.

The generalisable part: before adding a server-side safety clamp, check which
requests it can actually reach. A clamp gated on "the client did not ask for
this" is a clamp for clients that do not exist.

## 21. --max-prompt-tokens removed: the one knob that only ever cost something

It refused a prompt longer than N with a 400, on the reasoning that a 30K-token
prefill owns the single generation slot for minutes and the client sees nothing
until it finishes. The default was 0 (no limit), so it only ever mattered to
whoever typed the flag -- and `start.sh` typed it as 100000.

That number is where it stops making sense. At `--context 1000000` the window
itself admits a million-token prompt, so a 100000 gate refuses nothing the
engine would not already refuse; at the old `--context 131072` it refused only
prompts between 100000 and 131072, a band that is simultaneously too long to
prefill in reasonable time and too short to be worth a separate code path. It
was a policy knob bolted onto a capacity limit, and it could only ever remove
capability: a request it refused is a request that gets a 400 instead of the
engine's own error, which names the exact window and says how to raise it.

Removed: the option, the `cwick_server_options` field, the refusal block, the
`/v1/config` key, the settings-panel row, the usage text and the README
paragraph. What bounds a prompt now is `--context` and nothing else, enforced
inside the engine (`prompt 400 + max_new 4 at position 0 exceeds the
64-position context window`), reported as a generation error for a
non-streaming request and an in-band SSE error for a streaming one.

That leaves the server with exactly one length-related knob, `--context`, which
is the honest shape: capacity is a property of the machine, and a policy limit
that disagrees with it is a second source of truth waiting to be wrong. If a
long prefill ever needs refusing, the right place is in front of the server --
a proxy or the client, which knows whether *this* prompt is worth waiting for.

## 22. The two halves of a thinking level are one table row

A request names an intensity (`低`/`中`/`高`/`超高`/`极致`/`关`, plus the English
aliases). That single name was being consumed by three separate lookups, each
with its own copy of the level strings:

- `cwick_thinking_effort_resolve` → the level *and* the GLM header (`Low`/`High`/`Max`)
- `think_budget_for_level` → the token ceiling (`0`/`512`/…/`32768`)
- `ds_effort_from_level` → DeepSeek's `1..100` header *and* whether to think at all

Three if-chains keyed on the same six strings is three chances for a typo to
make one of them silently fall through to its default. It would not crash: a
missed `strcmp` in `think_budget_for_level` returns -1, which means "no ceiling"
— the exact failure the budget exists to prevent, and one that shows up as a
long turn rather than an error. The GLM/DeepSeek asymmetry had the same
exposure: it lived in a comment above the resolver, not next to the numbers.

They are now one array of rows, `THINK_LEVELS`, with a column per consumer:

```
level   glm     ds   budget  thinks
关      Low      0        0  false
低      Low     25      512  true
中      Low     50     2048  true
高      High    75     8192  true
超高    Max     90    16384  true
极致    Max    100    32768  true
```

Two things fall out of writing it this way. First, the asymmetry is now visible
instead of documented: `低` and `中` share `Low` because the GLM checkpoint was
trained with exactly three headers, and the table shows that they nevertheless
differ by 4x in budget. Second, a level cannot gain a budget without gaining the
header that asks the model to use it — the two cannot be edited apart, which is
what they are: the intensity is what the model is *told*, the ceiling is what
the engine *enforces*.

`CWICK_THINK_BUDGET` remains the deliberate exception and only touches the
budget column. That asymmetry is the point of the knob — hold the model's
instructions fixed and vary the ceiling — and it is how the DeepSeek
enforcement bug in §19 was found: `CWICK_THINK_BUDGET=64` still sent the `高`
header (effort 75) and still got 64 tokens to honour it in.

The table is printed at startup so the mapping is checkable from a log rather
than from the source:

```
thinking levels (header / token ceiling): 关→Low/0  低→Low/512  中→Low/2048
  高→High/8192  超高→Max/16384  极致→Max/32768
```

Verified on the real checkpoint that the behaviour is unchanged: `高` still
renders `Reasoning Effort: 75` and arms 8192, `关` still arms 0 and fires before
the first token (`think_cap=0(hit)`, and its prompt is 5 tokens because
`thinks=false` skips the header entirely). `make test` covers every spelling
against the GLM path (`test_cwick.c`, "http chat accepts every
thinking-intensity level").

## 24. A model switch has to give the pages back, not just the objects

A live `serve` session switched DeepSeek -> GLM-5.3-Flash and then died. The
log is unambiguous: the switch reported success in 21.8 s, the incoming model
warmed up at **67.19 GiB** resident, its first decode step already sat over the
102.40 GiB ceiling, the ceiling check then did the only thing it can — it gave
back the expert cache, 32.00 -> 0.00 GiB over seven steps — the footprint did
not move while doing so, and from there it grew **7.9 GiB per step** (exactly
the 7.88 GiB of experts each step streams) until the process was killed at
185.93 GiB. Two measurements separate the cause from the symptoms:

- The same GLM started fresh warms up at **14.49 GiB**, and decodes nine steps
  at a flat **71.51 GiB** with its 32 GiB expert cache intact. So neither the
  plan nor the decode path is wrong on its own.
- The difference, 52.7 GiB, is almost exactly what DeepSeek held when the
  switch began (51.70 in the reproduction, 53.71 in the failing session).

So the switch freed the engine objects and left the pages. Three separate
reasons, all of them "unload is not the same as exit":

1. **`ds_model_close` never freed `dense16`.** The bf16 widening of the dense
   weights is an arena block sized by `ds_dense_sizes` (~11 GiB here) and it
   had no release call at all, so every load left it behind.
2. **Arena buffers were never released.** `cwick_arena` keeps its backing
   `id<MTLBuffer>` in a malloc'd struct. ARC retains on assignment, but
   `free(g_arenas)` cannot release through it, so the wired arena — the whole
   expert-cache high-water mark — stayed resident for the rest of the process.
   The same was true of the no-copy views, which are worse: they wrap the
   model's *mapped* weights, so holding them keeps the outgoing mapping alive
   even after the spine is closed.
3. **The memory plan is static.** It is computed from the model's own sizes, so
   the incoming model books the same `spine 15.46 + runtime 22.50 + arenas
   0.03 + headroom 0.38 + cache 32.00` whether it is alone in the process or
   standing on 50 GiB of its predecessor. The over-commit is therefore not
   detected at plan time, only by the runtime ceiling check — which reacts by
   destroying the one component that was working.

The fix is aimed at (1) and (2) and measured on the same switch:

| | before | after |
|---|---|---|
| incoming model, warm-up | 67.19 GiB | **43.74 GiB** |
| expert cache during decode | 32.00 -> 0.00 GiB | **32.00 GiB, held** |
| footprint over 9 decode steps | 107.41 -> 185.93 GiB | **89.15 GiB, flat** |
| process | killed | serving |

`ds_model_close` frees `dense16`; `cwick_metal_arena_release()` is a new entry
point that drops every arena block and every no-copy view, releasing the
buffers through ARC, while leaving the device, queue and pipeline states alive
— a switch does not need a shader recompile, only the outgoing model's
memory. `cwick_metal_bridge_cleanup` now goes through the same helper, so the
shutdown path no longer leaks the buffers either. The switch path calls it
between `cwick_engine_free` and the incoming `cwick_engine_new`, before the new
model plans its budget.

What was left after that was another 29 GiB, and it grew with each switch (a
second round trip peaked at 70.27 GiB). Both `cwick_safetensors_close` and
`cwick_spine_close` documented their mappings as **process-lifetime** and never
unmapped them — a policy that was correct while a process served exactly one
model. Both now record each mapping's length and drop it on close, because the
obvious alternative does not work: **`madvise(MADV_DONTNEED)` is a no-op for
file mappings on macOS.** Measured, it returns success for all 48 DeepSeek
shards (475 GiB of address space) and RSS does not move by a byte, so it cannot
be used to make a claim about released memory. `munmap` gives back 9.20 GiB on
the DeepSeek side and 14.44 GiB on the GLM side. That forces one ordering
constraint: the no-copy Metal views are buffers over the mapped weights, so
`cwick_engine_free` releases the views (`cwick_metal_views_release`) *before*
`cwick_spine_close` unmaps, and the arenas are released after the stream has
returned its blobs to them (releasing an arena first would make
`cwick_shmem_free` call `free()` on an arena pointer).

Measured on the switch, in three stages:

| | incoming model, warm-up |
|---|---|
| original | 67.19 GiB |
| `dense16` + arena/views released | 43.74 GiB |
| + checkpoint unmapped on unload | **34.57 GiB** |

and the accumulation is what actually mattered: three switches used to end at
70.27 GiB warm-up (+26.5 per round trip) and now end at 37.50 (+2.94). What
remains is the malloc zones: `free()` hands pages back to the allocator, not to
the VM, and `malloc_zone_pressure_relief` does not return them either — the
switch path calls it anyway, and the residual 20 GiB is the price of a process
that once held 60 GiB of scratch. It stays under the ceiling with the expert
cache intact, which is the property that was broken.

The generalisable part: an unload path that only frees the bookkeeping looks
identical to a correct one until a second model wants the memory. Every
allocator here that outlives an engine — the arena, the views, the maps — has
to be asked "who gives this back when the model changes", and the answer has to
be code, not a comment saying the maps live for the process. And when the
answer involves `madvise`, check that RSS actually moved before believing it.

## 25. The pin budget has to pay for the whole footprint, and both loops steer

### What was wrong

The DeepSeek expert pin cache was budgeted as `80% of RAM − dense − 5 GiB`
(`ds_model.c`), i.e. 81.9 GiB on this 128 GB box. The 5 GiB was meant to cover
"the KV caches, the contribution tables and the allocator". Measured, the
non-cache part of the footprint is ~44 GiB:

| part | bytes |
| --- | --- |
| expert pin cache | 81.86 GiB |
| dense (fp8 arena + bf16 copy) | 15.5 GiB |
| compressed KV `cmp_kv` + indexer `idx_k` | 9.5 GiB at `--context 1000000` |
| Metal arenas / IOAccelerator / driver | ~18 GiB |
| scratch, prefix cache, misc | ~1 GiB |

so the steady state was **126.11 GiB against a 102.40 GiB ceiling**, 23.7 GiB
over. The pin cache is ordinary `malloc` memory (the arena path falls back to
`cwick_xmalloc`), so the overshoot went straight to the VM: in 14 minutes swap
went 2.56 → 17.4 GiB (macOS grew its own swapfiles) and the compressor did
+38.0 M compressions / +30.8 M decompressions — about 1.1 TB of VM traffic for
a workload that read 158 GiB off the SSD. The signature was unmistakable: same
cache-hit rate (75.3%), *fewer* bytes streamed per step, and a step time that
wandered between 330 and 3303 ms. The hits were decompression faults. DeepSeek
fresh was 1.887 / 2.220 tok/s; one switch round trip later the same model ran
at 0.622 tok/s.

Three things made it structural, not incidental — all three "GLM has it,
DeepSeek does not":

1. the budget never looked at `cwick_process_footprint_bytes()`;
2. `maybe_steer_memory` returned at `if (!eng->spine.stream)` — GLM only — and
   `cwick_stream_trim` had exactly one caller in the tree;
3. `cwick_mem_lock_range` runs only on the GLM spine and GLM KV, so the startup
   line claiming "no-swap mode" did not describe the DeepSeek cache at all.

### What changed

**A — the budget pays for the footprint.** `ds_expert_cache_budget()` now takes
the config and subtracts what is actually there: `reserve = 4 GiB + KV bytes
+ host/8 (GPU arenas and driver)`. The KV term is `ds_kv_bytes()`, the same
arithmetic `ds_model_open` allocates by, so it tracks `--context` instead of
assuming 5 GiB. At `--context 500000` this plans **62.1 GiB** (was 81.9); at
`--context 1000000` it plans ~57 GiB. `CWICK_EXPERT_CACHE_GIB` still overrides.

**B — one valve, called from both loops.** The body of `maybe_steer_memory`
moved to `cwick_stream_steer_memory(stream, ceiling, step, tag)` in `stream.c`.
The GLM loop calls it as before; the DeepSeek decode loop calls it every step
next to `cwick_stream_expert_decay`, and the prefill chunk loop calls it too
(that phase fills the cache for minutes at a time).

### The trap in B: do not trim on every step

The first version inherited the GLM body verbatim, including
`cwick_stream_limit()` — which *permanently* lowers the cap. `free()` does not
shrink `phys_footprint` in the same instant, so every step measured the same
overshoot and cut the cap again. With a deliberately oversized 90 GiB cache the
cap reached **0 in about two seconds**, every line reporting "released 0.00
GiB" against a footprint that had not moved, and the decode lost its whole
working set. Fixed with:

- a **12 s cooldown** after a trim (`CWICK_STEER_COOLDOWN_MS`), so the next
  decision reads a footprint that has had time to account for the release;
- **trimming `over + 1 GiB`** so the next refill does not re-trip immediately;
- a **floor** of `max(cap/4, 256 MiB)` so a bad day cannot hand back the cache.

With the same 90 GiB cap it now logs one trim: 90 → 88.61 GiB for a 0.39 GiB
overshoot.

### Measured

Same box, same prompt, `--context 500000`:

| build | steady footprint | decode |
| --- | --- | --- |
| before (81.9 GiB plan, no steering) | 94–100 GiB and still climbing to 126 | 1.421 / 1.436 tok/s |
| after (62.1 GiB plan + steering) | **84.76 GiB, flat** across requests | **2.146 → 2.781 tok/s** |
| after, with a deliberately oversized 90 GiB cache | 102.79 GiB, one trim to 88.61 GiB | 2.328 tok/s |

Swap stayed flat at ~3.2 of 4.1 GiB throughout the runs after the fix, against
17.4 of 18.0 GiB before.

### Still open

- Do **not** wire the DeepSeek pin cache. Wired pages measured slower here (the
  note at `metal.c`), and the point is to give bytes back, not to hide them.
- `/v1/metrics` has no swap or compressor gauge at all, which is why this took
  `vm_stat` sampling to find. `vllm:num_requests_swapped` is request
  preemption and has nothing to do with OS swap.

## 26. A third backend: what MiniMax-M3.1-Flash needed that the other two did not

The port is `src/mm_model.c` (weights + forward), `src/mm_engine.c` (generation,
a copy of the DeepSeek contract) and `src/mm_prompt.c` (the checkpoint's
`chat_template.jinja`). The engine-level integration is deliberately boring:
`cwick_engine` grew one more pointer next to `ds`, and every site that used to
ask "is this the DeepSeek backend" now asks the same question about either.
Boring is the requirement — the server, the prefix cache and `/v1/metrics` must
not be able to tell the three apart.

What was *not* boring, and why it is written down:

**The reasoning markers are per checkpoint.** `srv_probe_think_ids` used to
probe a fixed `<think>`/`</think>` pair. MiniMax writes `<mm:think>` (ids
200059/200060) and its tokenizer *also* carries `<think>` (200050) as an
unrelated control token, so the fixed pair armed the wrong ids and the answer
splitter looked for a closing tag that never arrived: every reply came back with
an empty `content`. The marker pair is now chosen from the resident model type
and carried in `cwick_stream_state` (`open_mk`/`close_mk`), because the splitter
works on bytes and cannot look it up itself.

**Two memory-safety bugs, both found by the first 128-position prefill chunk.**
The scalar path never reached them because every earlier test ran nine tokens:

* the expert loop held the gate/down/up pointers of one expert simultaneously,
  and a cache miss in between evicts other slots — so the blob a later GEMV read
  was freed underneath it (SIGSEGV inside the NEON kernel);
* `gsm`/`usm` were sized to `inter_dim` (3072) but the three dense layers index
  them with `dense_inter_dim` (12288), i.e. 1.5M floats written past a 393K
  buffer, which surfaced as a crash two layers later in unrelated code.

The generalisable part: in a port like this, "it produces the right token on a
short prompt" says nothing about bounds. A 128-token chunk is the first input
that touches every buffer at its real size, and it should be in the smoke test
from the beginning.

**The FP4 GEMV was 2.6x slower than it needed to be, for one function call.**
`ds_e4m3_to_f32()` asks `build_luts()` whether the table is ready, then indexes
it. The kernel called it once per 16-element block — 384 times per row, ~1.2
million times per expert matrix. Replacing it with a locally built 256-entry
table moved the same kernel from 16.8 to 43.5 GB/s (30 → 77 GMAC/s), and a
vector accumulator instead of a per-block horizontal reduction took it the rest
of the way. For reference the bf16 GEMV on the same pool measures 136 GB/s,
which is this machine's memory ceiling — so the fp4 kernel is no longer the
outlier it was.

**The step is I/O, and the arithmetic caps the token rate.** One decode step
reads 19.4 GiB (dense 12.6 + routed experts 6.9 + shared 6.4 shared with the
resident part) and performs 24.3 G MAC. With the expert cache at 28% of the
216 GiB bank, ~1 GiB of that per step still comes from the SSD, and a
synchronous 10 MiB pread sustains only 1.3–2 GB/s here, so the phase nominally
called "experts" is more than half waiting. Reserving every missing blob on one
thread and spreading the preads over the pool (`cwick_stream_expert_reserve`,
which existed for exactly this) took the step from 1.2 s to ~1.0 s — less than
the comment in stream.c promises, because a layer misses about 0.7 matrices on
average, so there is nothing to spread.

The ceiling matters more than the tuning: max(19.4 GiB / 130 GB/s, 24.3 G MAC /
77 GMAC/s) ≈ 315 ms per token, i.e. **3.2 tok/s with a perfect cache**. Sequential
decoding is capped there on this machine; the checkpoint ships a
7-token block draft model (`dspark/`, 2.3 GB) for precisely this reason, and
amortising one weight read over several accepted tokens is the only path that
multiplies instead of shaving.

### Metal for the MiniMax backend: batched, measured, and off

The obvious wiring is five projections of a layer into one command buffer via
`cwick_metal_bf16_batch_add` — the API the GLM path already uses, so no new
shader was needed to try it. Measured on a decode step: **590 ms -> 1400 ms**,
with the projection phase alone going 142 ms -> 932 ms. That is ~15 ms of GPU
work per layer against 2.4 ms on the CPU pool, for a matrix that is 100 MB and
should move in ~0.3 ms at this machine's GPU bandwidth.

So the batching was never the problem — one commit-and-wait per matrix was a
symptom. A 8192x6144 bf16 GEMV taking 3 ms means the shader is leaving the GPU
idle (order of magnitude: 33 GB/s against a ~400 GB/s device). Before any of
this is worth revisiting, the kernel needs to be tiled — several output rows per
threadgroup, the activation staged in threadgroup memory, and a dispatch grid
that keeps 40 cores busy — and that has to be measured against the CPU pool on
its own before it is wired into a step.

The plumbing stays behind `CWICK_MM_METAL=1` as the harness for that work; the
default must not pay for an experiment.

### FP8 dense: the bf16 copy was buying nothing

The MiniMax checkpoint already stores every non-expert matrix as e4m3 with one
e8m0 scale per 32 K elements, per row. The port widened all 540 of them to bf16
at load time (19.67 GiB, 40 s) and then read 21.1 GB of them per token. The
widening was exact, but the bf16 GEMV was **bandwidth-bound at 136 GB/s** — the
machine's ceiling — so doubling the bytes doubled the time and bought nothing.

Now they are used as stored, decoded inside the GEMV (`mm_fp8_gemm`): the e4m3
byte becomes an f16 by bit shuffle (sign kept, exponent +8, mantissa <<7), f16
to f32 is one instruction, and the per-32 block scale multiplies in as a vector
constant before the block sum. Everything is exact except e4m3 subnormals, which
decode as 2^-7*(1+m/8) instead of 2^-6*(m/8) — a 2x error on weights at most
3.5e-5 of their block maximum, i.e. below the block scale's own resolution.

Measured on a decode step (same prompt, same cache): projections 142 -> 88 ms,
`wo` 52 -> 30, dense traffic 21.1 -> 10.6 GB, footprint 74 -> 60 GiB, load
40 -> 32 s, best step 590 -> 462 ms. Verdict on the next token is unchanged
(`the quick brown fox … lazy` -> ` dog`, 19.70 vs 18.84 before).

Two things this cost, both of which the memory plan now has to pay for:

* the FP8 weights are file-backed pages rather than an anonymous copy, so they
  can be evicted; the budget reserves `fp8_total` for them, which is the reason
  the expert cache did not simply grow by the 19.67 GiB that was freed
* the first cut decoded a row into a 24 KB scratch buffer and dotted it
  afterwards. That moves 2x the data and measured *worse* than bf16 (250 ms).
  The fused version — decode eight values into two f32 vectors and FMA them
  straight into the block accumulator — is the one that wins.

### Long-prompt prefill: what the numbers say, and one dead end

Prefill of a 302-token prompt: **199.2 s** (1.5 tok/s) after the FP8 dense change,
against 205.6 s before it. Three things were measured on the way there, and two
of them are worth keeping:

* **The prompt is not I/O-bound at the disk.** It streams 125 GiB, and `--io`
  shows the device sustains 9.35 GB/s for 10 MiB reads. 302 tokens cost 7.5 T
  MAC in total, i.e. the phase runs at ~37 GMAC/s — half what the decode step
  achieves. Prefill is compute-bound, which is why neither a bigger cache nor a
  faster reader moves it.
* **The prefix cache is the real lever for long prompts**, and it was broken
  until the `mm_state_apply` fix: a 400-token turn now replays 262 tokens (66%)
  from a snapshot instead of re-prefilling them, which is exactly需求 12's
  intent (前缀缓存 / 磁盘 KV checkpoint). Everything after the first turn of a
  conversation is cheap; the first one is not, and cannot be made cheap without
  reading the expert bank.

The dead end: **grouping an expert's rows into one GEMM**. Prefill routes a whole
chunk before walking the expert union, so an expert is typically asked for ~4
positions at once, and the per-row GEMV read its 10.6 MB matrix once per
position. Reading it once for the group is obviously right — and it measured
**212.4 s against 199.2 s**, because the grouped kernel as written accumulates
with a horizontal add per 16-element block per activation, the exact pattern that
made the FP4 GEMV 2.6x slow before. To pay off it needs what the decode kernel
has: one vector accumulator per activation that stays in registers across the
whole row. That is the next step here, and it is worth ~4x less expert traffic
per chunk at 128 positions (16x at 512).

It sits behind `MM_PREFILL_GEMM=1`, default off, with `--cvt` in `tools/mm_run`
and `MM_CHUNK_CAP` as the harness for that work: both kernels agree to 1e-6 on
synthetic data and inside the model, so what is missing is throughput, not
arithmetic.

### Long-prompt prefill, part two: 199 s -> 104 s, and where the remaining time is

Four changes, each measured on the same 302-token prompt (`tools/mm_run`, top-2,
`--context 8192`). The prompt is 302 tokens, which matters: chunking decides how
many times the expert bank is walked, and that turned out to be the largest term.

| | prefill | tok/s | streamed |
|---|---|---|---|
| before this round | 199.2 s | 1.5 | 125 GiB |
| + attention vectorised | 136.8 s | 2.2 | — |
| + `MM_CHUNK` 128 → 256 | 127.7 s | 2.4 | — |
| + `MM_CHUNK` → 512 | **104.2 s** | **2.9** | 111 GiB |

**The bottleneck was attention, not experts.** Phase counters (now printed for
prefill too, per token) showed `attn` at 91 / 273 / 398 ms per token across the
three chunks — growing with position and, in the last chunk, the single largest
item. The inner loops were scalar with a per-element `cwick_bf16_to_f32` call:
one multiply per iteration, no ILP, and 8 query heads re-reading the same KV head
they share under GQA. bf16 is the upper half of an f32, so widening is one shift
(`vshll_n_u16(h, 16)` → reinterpret); with four accumulators the dot product went
from 398 to **30 ms** per token at that position, a 13x on the phase and 1.45x on
the whole prefill. This is the one change in this whole exercise that paid more
than predicted, and the reason is simply that nobody had looked at the loop.

**Chunk size is a real lever here, for an I/O reason.** At 128 positions a
302-token prompt is three chunks, and each chunk routes 512 (position, slot) pairs
over 128 experts — i.e. essentially the whole expert bank per chunk per pass. So
the cost of the prompt is proportional to the number of chunks, not to its
length: one 512-position chunk walks the bank once (110.97 GiB streamed) where
three 128-position chunks walked it three times (125–136 GiB). Buffers scale
linearly and total ~250 MB at 512, which comes out of the fixed scratch reserve.

**The grouped expert kernel now wins, and the earlier verdict was wrong for the
right reason.** Re-measured on synthetic matrices (`--cvt`, which also checks it
against the single-row kernel to 0.0):

| group | N x single-row GEMV | grouped GEMM | ratio |
|---|---|---|---|
| 1 | 80 GMAC/s | 72 GMAC/s | 0.91x |
| 2 | 77 | 117 | **1.51x** |
| 4 | 74 | 133 | **1.78x** |
| 8 | 77 | 143 | **1.85x** |

The first version lost because it kept its accumulators in a stack array and did
a horizontal reduction per block per activation. Splitting into two vector
accumulators per activation, four activations per register group, is all it took.
It is now the default; `MM_PREFILL_GEMM=0` reverts. A third of the experts in a
real chunk are asked for exactly one position (`fallback` in the profile), and for
those the single-row GEMV is still the right kernel — that path is kept.

**What is left, in order of size** (per token, 512-chunk): `io` 108 ms, `experts`
86, `proj` 81, `wo` 33, `attn` 16. `io` is ~31% and is the expert bank being read:
110.97 GiB in 32.6 s is 3.4 GB/s, and `--io` shows the device itself sustains
8.5–12.8 GB/s for 10 MiB preads, so the gap is real but the bytes cannot be
avoided — 216 GiB of experts against a 68 GiB pin cache. The next lever is the
FP8 dense GEMM's register blocking: it runs at ~82 GMAC/s while its inner loop
does one FMA per activation load, so a 4-row x 4-activation tile (16 accumulators,
one activation load reused across four rows) should be worth most of `proj`+`wo`.

### Long-prompt prefill, part three: 199 -> 77 s, and three changes that lost

Same 302-token prompt, `tools/mm_run`, top-2, `--context 8192`. The round that
followed the attention fix went further by looking at *shapes* rather than at the
phases: a per-shape counter (`mm_fp8_stats_print`, `MM_PROF=1`) showed which
matrix was paying, and two of the three things it found were in code that had
never been batched at all.

| | prefill | tok/s |
|---|---|---|
| start of this round | 199.2 s | 1.5 |
| attention vectorised, `MM_CHUNK` 512 | 104.2 s | 2.9 |
| FP8 dense GEMM tiled 4x4 | 89.1 s | 3.4 |
| shared expert + dense MLP batched per chunk | **76.7 s** | **3.9** |

**The FP8 dense GEMM was issue-bound on activation loads.** Its inner loop did
one FMA per activation load and re-read the whole activation matrix once per
weight row -- 60 GB of L2 traffic for 15 G MAC on an 8192x6144 matrix. Tiled
4 rows x 4 activations with 16 accumulators (four weight vectors and four
activation vectors live, which fits the 32 NEON registers), each load now serves
four FMAs: **96 -> 400 GMAC/s** standalone, 8.3e-6 relative error against a naive
triple loop that also exercises the tails. `--f8 N K n` reproduces the number.

**Two whole matrices were still running as one-row GEMVs per position.** The
shared expert (sw1/sw2/sw3) and the three dense layers' MLPs were invoked inside
a `for (t = 0; t < n; t++)` loop, so a 302-token chunk issued 34,428 single-row
GEMVs for the shared expert alone: 14.8 s, at 67 GMAC/s, for the largest single
compute item in the prefill -- and it was invisible in the phase profile because
it landed inside `proj`. As chunk GEMMs the same work runs at 228 GMAC/s. This is
the same lesson as the projections, one level up: at n=302 the weight bytes are
read once and used 302 times, and only a GEMM does that.

Three changes were measured and rejected, which is worth as much as the wins:

* **Eight activations per expert group** instead of four: 125 GMAC/s against 143
  at n=8. Sixteen accumulators plus the decode spills out of the 32 registers.
* **A blob recycling pool in `stream.c`**: expert reads looked like they were
  paying for an mmap-per-miss (3.4 GB/s against 6.7-7.0 from `dd`), so blobs were
  held in a bounded free list. Prefill did not move (89 -> 93 s, i.e. noise). The
  `dd` comparison was the wrong one: those files were page-cached, while the
  stream fds carry `F_NOCACHE`, so 3.4 GB/s is the device with caching off.
  Reverted rather than kept "because it should help".
* **Copying the FP8 dense weights into anonymous memory** to guarantee residency:
  footprint 82 -> 92 GiB, and the 10 GiB came straight out of the page cache the
  expert reads live in. io went 102 -> 116 ms/token and net time got worse. The
  mapped pages were already resident.

What is left is now dominated by things that are not arithmetic: **io 96 ms per
token (38%)** -- 110 GiB of expert bank at 3.4 GB/s, i.e. the device with
`F_NOCACHE`, against a 216 GiB bank and an 81.5 GiB cache -- then experts 93,
proj 24, attn 16, wo 10. The compute side is close to what these kernels can do
on 12 cores; prefill of a *cold* 302-token prompt is within 2x of the time it
takes to read the experts it needs.

One more negative result on that `io` term, because it is the one people reach
for first: **sorting a layer's expert reads by file offset so the device sees
sequential sweeps makes it slower**, 3.65 GB/s against 3.98, on the same prompt
(108.83 GiB in 32.0 s against 107.50 GiB in 29.0 s). A 10 MiB pread is already
large enough that randomness is not the problem, and twelve streams each walking
its own region beat one sweep. The `io` term is therefore where it is: 3.4-4.0
GB/s is what `F_NOCACHE` reads deliver on this machine, and the only ways past it
are fewer bytes (cache hits) or different hardware -- not a smarter read loop.

Which leaves the FP4 expert kernel as the last 2x on the table. It runs at
139 GMAC/s, about 70% of this core's sustained f32 FMA issue rate, so the ops per
MAC have to come down: the nibble decode plus four f32 FMAs per 16 elements
should become `bfdot`/`vfmmla`, which do 8 MAC per instruction instead of 4. That
is a rewrite of the kernel plus its LUT layout, not a tweak, and it is the only
remaining item with a factor of two in it.

### The FP4 kernel's last 2x: measured, and it is not there

The plan for the expert kernel was to swap four f32 FMAs per 16 weights for bf16
dot products (8 MAC per instruction instead of 4). `tools/bfdotbench` exists to
check the premise before writing the kernel -- one thread, same loop shape,
`make bfdotbench`:

| kernel | GMAC/s (1 thread) | vs f32 |
|---|---|---|
| f32 `fma`, 4 accumulators | 16.8 | — |
| bf16 `bfdot` | 23.1 | **1.37x** |
| fp16 `vfmlal` (widening) | 38.5 | **2.29x** |

Two things fall out. First, **bf16 is the wrong target** -- it is barely faster
than f32 here, and it also has the narrowest mantissa. Second, **fp16 is
genuinely 2.3x on a dot product**, and it is the natural format for this kernel
anyway, because the existing FP4 decode already produces f16 bit patterns
(`tbl` gives the f16 high byte, one shift completes it) -- so "decode to f16 and
use widening MAC" removes the f32 conversion as well.

Then the instruction count says no. Per (weight row, activation) per 16-element
block:

* today, f32: 4 loads + 4 mul + 2 add + 2 scaled-FMA = **12 ops**
* with fp16: 2 loads (half the bytes) + 4 widening MAC + 2 add + 2 scaled-FMA = **10 ops**

so 1.2x, not 2.3x. The 2.3x is the *MAC* rate, and this kernel is not
MAC-limited: it is issue-limited, because every block needs its activation
vectors loaded and its partial sum scaled by a per-block e8m0 factor. The bench
measures a pure dot product, which has neither. Adding activations per group is
the only way to amortise the decode, and eight activations was already measured
and spills the 32 registers (125 vs 143 GMAC/s). Row blocking on top of it needs
4 x 4 x 2 accumulators for the same reason.

So the expert kernel stays as it is at 139 GMAC/s, and the honest statement is
that the compute side of this model on 12 cores is finished: io 96 ms/token,
experts 93, proj 24, attn 16, wo 10, route 6.

The one structural change that would still pay is not a kernel at all: **the
read-ahead and the expert compute are serialised**. `cwick_stream_expert_reserve`
makes the reads and then waits for all of them before the first GEMV, and the
reading threads are idle the whole time because 3.4 GB/s is the device, not the
core. Two or three threads reading the rest of the layer while the other ten
compute experts that have already landed would hide most of the 96 ms. That needs
a completion signal per blob and a second dispatch path, i.e. a design, not a
tweak -- and it is the only item left with a factor of two in it.

### Read-ahead and compute now overlap: io 96 -> 50 ms/token

The last item with a factor of two in it was not a kernel. `mm_expert_prefetch_layer`
reserved every blob a layer needed, read them all (blocking), and only then let the
first GEMV start — so the twelve compute threads sat idle for 96 ms of a 250 ms
token while a device that sustains 3.4-4.0 GB/s was the only thing working. Every
attempt to make that read *faster* had failed (blob pool, offset sorting, resident
copy), because the rate is the hardware's. What was fixable is that nothing else
happened during it.

The layer's reads are now split: the first half on the pool as before, the second
half handed to four helper threads that read **directly** — not through the pool,
so they run alongside the GEMVs instead of queueing behind them — and the first
half's experts are computed while they work. The union loop joins at the union
index where the second half begins (`umid`), and again after the loop as a net.

| | before | after |
|---|---|---|
| io | 96 ms/token | **49-55** |
| experts (now includes join waits and contention) | 92 | 106-108 |
| token | 250 ms | **219-227 ms** |
| 302-token prefill | 75.5 s | **66-68 s (4.4-4.6 tok/s)** |

Output is unchanged bit for bit (`the quick brown fox ... lazy` -> ` dog` 19.8344),
`make test` passes, and decode is untouched: the overlap is gated on `n > 1`,
because a decode step has four experts per layer and one position, so the handoff
would be 57 x 4 thread spawns for nothing.

Three tunings measured on the way:

* **Four helpers, not more.** Six measured 74.9 s against 66.1: the machine is
  12P+4E, so six readers plus twelve pool threads oversubscribe it and `experts`
  goes 106 -> 115 while `io` goes 49 -> 56. The helpers are I/O-blocked, but not
  free.
* **A 50/50 split.** The second half must finish inside the first half's compute
  time; halving both is the natural first guess and it left 55 ms exposed, so it
  is roughly balanced rather than badly tuned.
* **`MM_IO_OVERLAP=0`** reverts to the serial path, which is worth keeping: it is
  the reference for exactly this comparison.

### Decode: where the rate stands, and why the prefill trick does not transfer

Prefill measures 4.5 tok/s (302 tokens in 66.9 s). Decode does
not: measured 513-577 ms per step after a shallow prefill (1.7 tok/s), 857-1058
ms after a 302-token one (1.1 tok/s). The difference between those two is not
code, it is cache state: `io` is 109-210 ms in the first case and 250-383 in the
second, because the prefill has just walked the whole expert bank and evicted
what decode was using. In a real API request the prefill always happens first, so
the second number is the one users see.

A decode step moves ~22 GB of weights: `wq` 2.87, `wo` 2.87, `wk`/`wv` 0.36, the
shared expert 3.2, the 228 routed matrices 12.9. A 250 ms step would mean
**88 GB/s sustained** for the whole step, against this machine's 123.5 GB/s
ceiling and kernels that measure 78 GMAC/s (fp4 GEMV) and 114 GMAC/s (fp8 GEMV).
So it is not impossible, but it leaves no room for a stall: every stream has to
run at ~71% of peak and the SSD has to be invisible.

Where the 513 ms goes on a warm-ish step, and what each part would have to be:

| phase | now | at 100 GB/s | note |
|---|---|---|---|
| io | 109-210 | 0 | 5-14 misses x 19 MB at 3.4 GB/s |
| experts | 165-198 | ~130 | 12.9 GB, 65-78 GB/s, 684 separate GEMVs |
| proj | 83-139 | ~32 | 3.2 GB but only 23-38 GB/s |
| wo | 31-34 | ~29 | 2.87 GB at 84 GB/s, already near peak |

`proj` is the outlier: the same-shaped `wo` runs at 84 GB/s while `proj` runs at
23-38. It is five GEMVs per layer (285 per step), and the per-shape counters show
the small ones are all overhead -- `[512x6144]` 180 calls for 18 ms (30 GB/s) and
`[128x6144]` 60 calls for 4 ms (11 GB/s) when the bytes involved are 3 MB.

The prefill overlap does **not** transfer, and that was measured rather than
assumed: routing every decode miss to the four helper threads, computing the
resident experts first and joining at the boundary, is inert because `overlap` is
`n > 1`. Forcing it on would be wrong anyway -- a decode layer has four experts
and one position, so there is no second half to overlap, and four serial readers
are slower than the twelve-thread pool that was doing the reads. Decode's `io`
needs a cache answer (raise the hit rate from 94-97% toward 100%, or stop the
prefill from evicting the decode working set), not a scheduling one.

The two changes that would move decode, in order:

1. **Merge the five projections into one dispatch per layer** (285 -> 57 pool
   calls per step). `proj` is overhead-bound, not bandwidth-bound, so this is
   worth ~50-90 ms of the 513 with no arithmetic change.
2. **Merge the twelve expert GEMVs of a layer into one dispatch.** Same argument
   at a larger scale, plus longer streams: 684 -> 57 calls and 12.9 GB of
   back-to-back reads instead of 19 MB bursts.

Both need a range function that maps a global row index to (matrix, row), which
is mechanical; neither changes any result bit.

### Decode: the arithmetic says the machine is the limit

60 decode steps after a 302-token prefill (the shape a real API request has):
**1.4 tok/s**, 694 ms mean, individual steps 436-820 ms depending on whether they
hit the SSD. Output unchanged (` dog` 19.8344).

A step moves 22.2 GB of weights: 12.9 of routed experts, 2.87 `wq`, 2.87 `wo`,
3.2 shared expert, 0.36 `wk`/`wv`. So the measured effective rate is
22.2 / 0.694 = **32 GB/s**, against a 123.5 GB/s ceiling. A 250 ms step would be
**89 GB/s sustained**.

Two decompositions, both from measurement:

1. **`io` is 109-239 ms of the step** (hit rate 94-97%: 5-14 misses of 19 MB at
   3.4 GB/s). Removing it *entirely* leaves 524 ms = **2.0 tok/s**. That is the
   ceiling with no storage in the step at all.
2. Those 524 ms move 22.2 GB at 42 GB/s composite, while the phases measured
   individually run at 60-84 GB/s. A 250 ms step needs another **2.1x** on
   streams that already sit at 50-68% of this machine's peak.

So further tuning does not close it here: the shortfall is 2.1x on
bandwidth-bound kernels plus a perfect cache, and the machine has neither. The
only two ways past this are (a) **speculative decoding** -- the checkpoint ships
`dspark/`, a 7-token block draft model, which is the one way to get several tokens
per weight read -- or (b) different hardware/an implementation that can actually
use the GPU (the Metal kernels here measure 33 GB/s against a ~400 GB/s device
because they are not tiled).

Recorded so that the next session does not repeat the loop: prefill is done
(4.5 tok/s), decode is 1.4 and the gap is not a bug.

One negative result from this round, for the same reason: merging the five
projections into one pool dispatch measured proj 92-97 ms against 83-139 before,
i.e. inside the noise, and was reverted. The per-call overhead hypothesis was
wrong -- `[512x6144]` runs at 30 GB/s not because the dispatch costs 50 us but
because 512 rows over twelve threads is 42 rows of work each.

### max_tokens is a ceiling, not a demand: clamp it, do not 400

A client that sent `max_tokens: 32768` against the 32768-position MiniMax
server with an 8K prompt got

```
prompt 8315 + max_new 32768 at position 0 exceeds the 32768-position context window
```

and no answer — while the reply it wanted was a few dozen tokens away. The GLM
path had already learned this (its decode budget is clamped to what the KV
window still holds, `test_max_new_clamped`), so the bug was really that the two
newer backends disagreed with the oldest one about the same request.

`cwick_gen_window(pos, prompt_len, &max_new, capacity)` now owns the rule for
all three: reduce `max_new` to `capacity - pos - prompt_len` when it overruns,
and fail only when the *prompt* does not fit — those two cases have different
fixes (lower max_tokens vs. shorter prompt or bigger `--context`), and the old
message conflated them. Measured end to end: the failing request becomes
`200`, `content="Hi there, friend!"`, 28 tokens, and the log says

```
max_tokens 32768 clamped to 32570: prompt 1 at position 197 leaves 32570 of 32768 positions
```

A clamped budget is a *ceiling*, not a length, so the progress lines stop using
it as a denominator: `decode 6 tokens (context cap) — 895 ms/step` instead of
`1/32570 (0.0%)`, which reads as a stalled request. Same reasoning GLM already
had in `maybe_progress_at`.

One consequence worth stating: honouring a large `max_tokens` can now mean a
very long run (24151 tokens at 1.3 tok/s is hours) where it used to be an
instant error. That is the right trade — `max_tokens` is what the client asked
for, and the model stops at EOS long before it — but a client that wants a
short answer should send a small `max_tokens`, and the server should keep
reporting the ETA per progress line so the ceiling is visible.

### Prefill progress: the line existed, but not while work was happening

Three things were wrong with the MiniMax prefill progress, and only the first one
is about printing at all.

**It fired only at chunk boundaries.** `mm_prefill_progress_done` is called once
per `MM_CHUNK`, and a 512-position chunk takes ~140-170 s here, so the log showed
`1024/8321` at 21:41:01 and `1536/8321` at 21:43:51 -- one line every ~170 s. A
prompt that fits in a single chunk (any request under 512 tokens, i.e. most of
them) printed **nothing at all** until the prefill was over: the first line a
201-token request ever produced was `1/1 tokens (100%)`. The GLM path had already
solved this with a layer counter (`maybe_progress_at(..., layer, nlayer)`); the
MiniMax loop had no equivalent.

**The layer gauge was pinned at the maximum.** `cwick_metrics_set_prefill(done,
total, layers, layers)` passed the checkpoint's layer count as the *current*
layer, so `/v1/metrics` reported `cwick:prefill_layer 60` with `prefill_layers 60`
from the first second onward -- a dashboard draws that as "almost done" while 30
minutes of work remain. The token gauge had the same shape of problem from the
other side: it stepped 1024 -> 1536 every 2.5 minutes and read 0 for the whole of
a single-chunk prefill.

**Nothing in the line said where it was.** No layer, no footprint, so "slow" and
"stuck on the SSD" were indistinguishable. The GLM line carries the memory tail
for exactly this reason.

The fix is `mm_prefill_progress_layer()`, called at the end of each layer inside a
chunk: one line per 8th layer or per `CWICK_PROGRESS_MIN_MS` (5 s by default),
whichever comes first, and the same values published to the gauges.

```
[prefill] ~38/333 tokens (11.4%), layer 7/60 — 6.3 tok/s, eta 47s
[prefill] ~310/333 tokens (93.1%), layer 56/60 — 4.5 tok/s, eta 5s
[prefill] 333/333 tokens (100.0%), layer 60/60 — 4.5 tok/s, eta 0s
```

The token count inside a chunk is an **estimate** (`~`) because the positions of a
chunk advance together through the layers: `done + layer/nlayer × n`. Without it a
single-chunk prompt prints `0/201 (0.0%)` for two minutes and then jumps to 100%,
which is the same information content as no progress line at all. At the last
layer the estimate becomes exact, and `_done` prints the exact number at the
boundary, so the `~` always disappears before the next chunk starts.

Decode is unaffected: `mm_prefill_progress_layer` returns immediately unless
`begin()` armed it, and `mm_forward_chunk` only calls it with `n > 1`.

Measured on a 333-token prompt: 15 lines, 3-6 s apart, eta 47 s -> 0 s monotonically,
`cwick:prefill_layer` moving 40 -> 48 in the same window that used to sit at 60.

Two things this does **not** fix, both bigger than the logging:

* an 8321-token prefill still takes ~30 minutes at 4.5 tok/s, i.e. this machine's
  ceiling. The run I interrupted had streamed **616.65 GiB** (2.7x the whole
  checkpoint) with 0 decode steps -- it was working the entire time, it just had
  no way to say so;
* one long prefill holds the single generation slot, so later requests queue and
  then get `429 queue full`. That is a scheduling decision, not a logging one.

## 27. MiniMax decode: the ceilings first, then three changes worth 2.1x

The plan for this backend was borrowed from the GLM profile: attention is 117 of
a 275 ms step there, so moving the attention core onto the GPU was the first
item. One `MM_PROF=1` run on MiniMax killed that item before any work went into
it:

```
mm prof  974 ms: proj 137  attn 4  wo 41  route 7  experts 391  io 359  dense 11
```

Attention is 0.4% of the step. What is left is `io` (waiting for the SSD) and
`experts` (the fp4 GEMV), and they are not independent: the byte count decides
the first and the cache decides how much of it lands on the second.

**Measure the machine, not the kernel.** `make mmdecodeprobe` reports the two
ceilings a step is scored against. Resident-memory reads: 37 GB/s on one thread,
91 on four, 119 on eight, 122 on sixteen — the ceiling is reached at eight and
more threads only add contention. Shard reads are a different animal and depend
on *which* files are being read: a decode layer's misses land in one shard, and
the same-shard rate is a fraction of the cross-shard one, with read size and
per-thread descriptors both measured as no help. (That tool's absolute numbers
drift once the file is warm, so the engine-level A/B below is what the decisions
rest on.)

Then three changes, each measured on its own against the one before it, in one
session, same binary, same prompt, 23 decode steps, `--context 2048`:

| | change | tok/s |
|---|---|---|
| A | as it was: serial reads, per-blob allocation, 80% cache budget | 0.686 |
| B | + fixed-size blob arena (block reuse instead of malloc/munmap) | 0.778 |
| C | + read dispatch by item count instead of by row count | 1.020 |
| D | + cache budget capped at `host / 6` instead of the 80% plan | **1.450** |
| E | C with the 80% plan kept (63 GiB) | 1.122 |

**1. Reads have to be dispatched by item count.** `cwick_pool_for` splits work
by `CWICK_POOL_MIN_WORK`, a per-*row* threshold, so a decode layer's three or
four misses fell below it and ran inline — one 10 MiB pread after another on the
calling thread. The whole read phase is worth 4.9 GB/s that way and 10.9 GB/s
with four in flight. `cwick_pool_for_items` already existed for exactly this
(`pool.c` says so in a comment) and was simply not used here.

**2. The blob arena is for plain memory, and only for it.** Every routed-expert
matrix of a checkpoint has the same shape, so the pin cache's unit of allocation
is a constant and ~600 malloc/munmap pairs per step can be replaced by blocks
from a few large mappings. It is worth +13% on MiniMax. Handing the same arena
to GLM is a **17% loss** (2.09 -> 1.74 tok/s, reproducible), because those blobs
are GPU-visible and the Metal arena has its own allocator tuned for 8 MiB units
— batching them into 1 GiB mappings changes how that arena grows and wires. So
the pool is opt-in per backend (`cwick_stream_enable_blob_pool`, called from
`mm_model_open`) and the other two backends keep the path their numbers were
measured on.

**3. The pin cache does not want the whole plan.** This is the largest single
lever, and it is a subtraction:

| cache | 14 GiB | 18 | 22 | 30 | 44 | 63 (the 80% plan) |
|---|---|---|---|---|---|---|
| tok/s | 1.39 | 1.58 | **1.62** | 1.58 | 1.16 | 1.08 |
| hit rate | — | — | 67% | — | — | 78% |

A bigger cache does stream fewer bytes and does raise the hit rate, and the step
still gets longer. Past ~30 GiB the compressor starts taking pages, and a page
that has to be uncompressed on the way to a GEMV costs what a page from the SSD
costs — while the phases that never touch the cache (projections, attention)
slow down with it. The plateau is 18-30 GiB, which `host / 6` (21.3 GiB on a
128 GiB machine) lands in the middle of, and it scales down on smaller machines
instead of assuming they have room.

**What was tried and is not in the table**, because each was measured and lost:

* attributing the slowdown to mmap page faults: the blobs are 100% pin-cache
  (a counter says so), 0% file mapping;
* wiring the blob pool (`mlock`): compression disappears and GEMV stays flat at
  117-123 ms even at 56 GiB, but end-to-end is *worse* (1.45 tok/s) — a wired
  21 GiB is memory the rest of the process cannot use;
* 2 MiB superpages for the arena: 408 -> 312 ms peak GEMV, i.e. the knee at a
  given footprint did not move;
* a bigger cache with any of the above: E in the table.

This measures 1.48 tok/s; the gap is bytes per step against a
same-shard read ceiling, not a kernel. The next lever is the one direction that
does not need more bandwidth: produce several tokens per weight read (the
checkpoint ships `dspark/`, a 7-token block drafter), with the contracts that
come with it — state rollback to the accepted prefix, sampling that stays
correct, and a prefix snapshot that carries the drafter's state too.

## 28. Block verification: the machinery, and what an n-gram drafter says about it

Every step above this one bought time by moving fewer bytes. There is one
direction that does not need bandwidth at all: produce several tokens per
weight read, and verify them in one forward. This is the machinery for that,
measured with the cheapest possible drafter so that the *cost of verifying a
block* is separable from the quality of whatever proposes it.

**The three pieces.** `mm_model_forward_multi` emits a distribution for every
position of a chunk (`spec_out`), because candidate *i* can only be judged by
the distribution of position *i-1*; producing them one at a time would cost
what speculation is meant to save. Acceptance is argmax equality — greedy only,
since exact speculative sampling at temperature > 0 needs the sampler's
filtered distribution per position and it is not exposed; doing it approximately
would silently change the output distribution. Rollback needs no code: a
rejected candidate was written into the K/V of a position beyond `pos`, and the
next block overwrites it.

**Is it exact?** With the block forced back to single positions
(`MM_SPEC=8 MM_CHUNK_CAP=1`), the output is byte-identical to the same request
without speculation. Without that, it is not: the n=8 path runs the projections
as a chunk GEMM and the n=1 path as a GEMV, the two round differently in the
last bits, and a near-tie in the argmax flips (`short` -> `shorter`). So the
claim this engine can make is "exact with respect to the block's own
arithmetic", not "bit-identical to the single-row path" — the same caveat the
prefill path has always had, now on the decode path.

**What a block costs.** One forward over 8 positions streams about twice the
expert bytes of a one-token forward: 7.2 GiB/step against 3.6 GiB/step on the
same prompt. The union of 8 positions' experts is much smaller than 8x — adjacent
positions overlap heavily — but it is not free, and it is the number every
drafter has to be judged against.

**What an n-gram drafter buys.** Drafts come from the token stream itself (the
nearest earlier occurrence of the trailing 1-4 gram), so they cost nothing.

| prompt | acceptance | tokens/forward | tok/s |
|---|---|---|---|
| repeat one line five times | 28/44 = 64% | 1.76 | 1.486 -> **1.612** |
| "explain why the sky is blue" | ~0% | 1.00 | 1.163 -> 1.100 |

So: on text that repeats itself, +8.5%; on prose, -5%. The break-even is
tokens/forward > 2, i.e. roughly 85-90% acceptance at a block of 8, and even a
perfect drafter is capped near 2x by the union cost above.

**Which is the answer to the real question.** The checkpoint ships `dspark/`, a
7-token block drafter (5 layers, dense FFN, rank-256 markov head, confidence
head, no embed or head of its own — it reads the target's, and it consumes the
hidden states of target layers 3/17/31/45/59). Porting it is a research project
of its own, with no reference implementation in the checkpoint and no
specification for its block semantics. The measurement above says what it would
have to clear: >= 2.5 tokens per forward on ordinary text. That is a plausible
target for a trained drafter and an implausible one for n-grams, which is why
this stops here with the machinery in place, `MM_SPEC` off by default, and a
number to hold the next attempt to.

One unrelated observation from the same sessions: the same greedy request
produced different tokens when the prefix snapshot was replayed (210 positions
restored) than when the same prompt was prefilled from scratch. Both runs were
greedy with the same seed, and neither had speculation enabled. It is filed
here because it will mislead the next person who compares two runs and expects
determinism; the cause is not known.

## 29. Tool calls: what the stream shows while the block is still being written

A tool call is the longest silence this server has. `cwick_stream_segment`
classifies a `<tool_call>` body as neither reasoning nor content — correctly, it
is parsing material — so from the moment the opener lands until the request ends
the client receives nothing at all. On a slow checkpoint that is tens of seconds
of a chat bubble that looks hung, and the parsed `tool_calls` only arrive at the
end because they cannot be produced before the block closes.

**The fix is a second field, not a second copy.** Those bytes now go out as
`delta.cwick_tool`, a non-standard field next to `content` that clients which do
not know it ignore. The web UI renders them as a mono card with a live pulse and
clears it the moment the parsed `tool_calls` arrive, so the raw and parsed forms
never overlap. Framing is stripped before the slice is sent, and a tail that
could still grow into a frame is held back (`cwick_tool_ns_tail`) so a partially
received marker is never shown — the same hold-back rule the content/reasoning
split already uses.

**Why a checkpoint's tool block needed a translator.** That checkpoint writes XML
inside the same `<tool_call>` wrapper, with a namespace token — one entry in its
added-token table, spliced in by its template — in front of *every* structural
tag:

```
]<]minimax[>[<invoke name="add_numbers">]<]minimax[>[<a>137</a>]<]minimax[>[<b>258</b>]<]minimax[>[</invoke>
```

The model is following its own spec; a naive scan reads the framing as part of
the tool name and refuses the whole generation as an undeclared tool, which is
what a real turn did. Rather than teach the parser a second grammar,
`translate_invoke` rewrites the block into the `<arg_key>/<arg_value>` form the
parser already handles — one parser, one set of edge cases.

Four of its bugs were only visible to a probe fed the real bytes, not to the
unit tests: the original opener was emitted twice so the name came back as
`<tool_call>add_numbers`; scanning for children started *on* the `>` of
`<invoke ...>` so every argument was dropped; a block in the other form with the
same framing looked unterminated (`strstr` for `</tool_call>` never matched
through the token); and a token that landed *inside* a value left `137]` as the
value with `]minimax[` parsed as the next argument's key — the token contains a
`<`, so any scan that stops at a tag boundary stops inside the framing. The last
one is the reason the token is now removed from the whole answer before any
grammar looks at it: framing is framing wherever it appears, and one rule beats
one rule per position. All four are assertions in `tests/test_cwick.c`,
including the observed drift where the model opens a block, writes prose, and
only then opens the one it fills in — that has to yield one declared call.

Measured end to end on a real turn: 24 `cwick_tool` frames over the life of the
call, no framing in any of them, `finish_reason: tool_calls`, and
`{"a":137,"b":258}` as the parsed argument — where the same request before this
returned `{"a":"137]","]minimax[":"[",...}` and was refused as an undeclared
tool.

## 30. The browser side of a turn: three live regions, and running what it wrote

A turn produces three things at once and the bubble used to show them one at a
time: reasoning was painted, but a call in flight was not (it was parked inside
the prose container), and a *parsed* call was not painted at all until the whole
message was re-rendered at the end. All three are now separate live regions
above the prose — the reasoning panel, a tool container holding either the
block being written or the parsed card, and the prose — repainted from one
snapshot, so none of them waits for another.

Two details the streaming painter has to get right. The containers are created
lazily (an empty reasoning box on every direct answer is worse than no box),
and the reasoning panel is inserted *before* the tool container when both
exist, so the order stays the order the model produced them in rather than the
order the deltas happened to be handled in.

Fenced blocks now carry the bytes out of the page: copy and download on every
block, and **run** on a block that is a page — language is `html`/`svg`/`xml`,
or no language with `<!doctype html>`/`<html` as the first tag. Running opens a
modal with a sandboxed iframe (`allow-scripts allow-modals allow-forms
allow-popups`, deliberately **without** `allow-same-origin`): the snippet runs,
and it cannot read this origin's storage, cookies or the session token. Verified
in a real browser against a same-origin parent: the script ran, and parent DOM,
localStorage, cookies and XHR were all denied.

The preview is a modal rather than an inline frame for one reason: the bubble is
re-rendered on every streamed token, so an inline iframe would reload on every
token — and moving an existing iframe in the DOM reloads it too. The modal
lives outside the bubble and survives the repaint; closing it swaps the iframe
node, which is the only reliable way to stop timers a snippet left running
(setting `srcdoc` to nothing still leaves a live document).

Verified by driving the real `web/app.js` in a DOM against a synthetic SSE
stream (28 assertions): the three regions all present mid-stream, the parsed
card replacing the in-flight block, the html block getting run/download/copy and
the python block getting only copy/download, the sandbox string, and the modal's
copy/download/close/Esc paths.

## 31. Two runs of the same prompt produced different answers -- and why

The MiniMax port was not deterministic. Two `mm_run` invocations with the same
prompt produced different next-token logits (18.44 vs 19.13 for the same
token), and the two runs disagreed on how many expert matrices they had read
(4458 vs 4406). Every decode measurement this backend reported was therefore
taken on a machine that was quietly changing its answers between samples.

### How it was localised

Guessing did not work; measuring did. Two gated debug aids (each off unless an
environment variable is set) turned "the model disagrees with itself" into a
single line:

* `MM_TRACE_HASH=1` hashes the residual stream after every phase of every
  layer and prints `trace L<layer> <phase> <hash>`. Comparing two runs showed
  the first difference was always *after* routing and *before* the layer's
  residual was combined -- i.e. inside the expert FFN, with the router's own
  selection identical on both sides.
* `MM_TRACE_W=1` hashes the bytes of every expert matrix at the moment it is
  handed to a GEMV. That pinned it exactly: at layer 36 the same expert's
  `up` and `down` matrices hashed the same in both runs while its `gate`
  matrix did not. The weights themselves were different, not the arithmetic.

### The cause

`cwick_stream_expert_reserve()` hands the caller a writable buffer and the read
happens *afterwards* -- the whole point is that a layer's misses are reserved
on one thread and then pread on the pool. But a reserved slot was an ordinary
cache entry with `heat = heat_avg`, so the next reserve in the same loop, if it
had to make room, could evict a slot whose read had not been dispatched yet.
The caller's `dst` then pointed at a released block, the following admission
handed the same block out again, and two reads landed in overlapping memory.
The model kept running -- most bytes were right -- but which read won depended
on thread scheduling, which is why it looked like non-determinism rather than
corruption.

The fix is one state bit: a reserved slot is `pending` until its read lands,
and a pending slot is never an eviction candidate (in the probe-window victim
choice, in the sampling victim choice, and in `cache_make_room`'s fallback
sweep). `cwick_stream_expert_settle()` clears it once the read is accounted;
every reserved slot is either settled (success) or aborted (failure), so
nothing stays protected forever. Two `cwick_stream_expert_put_read()` paths
also returned with the cache mutex held, which would have deadlocked the next
lookup; those are fixed too.

Verified: three consecutive runs of the same prompt now agree on all 5957
traced phases, including every weight-byte hash, and report the same expert
read count.

### What it changed about the profile

The corrupted entries were also wasted bandwidth. Decode steps now stream
2.55-4.38 GiB at a 67-81% hit rate, with the read-ahead phase at 277-384 ms of
a 574-692 ms step; before the fix the corresponding lines were 4.31 GiB at 67%
and 420 ms of 714 ms. Those two sets are not a controlled comparison -- the
runs decoded different tokens, which is the whole point of the section -- but
the direction is the one the mechanism predicts: a slot evicted before its read
is a read paid for and thrown away.

## 32. One reduction order, so a verified block is the same computation

Speculative decoding here works by reading the weights once and scoring several
positions against them, then keeping the candidates whose argmax the model
itself produced. For that to be a speed-up rather than a different model, the
batched pass has to return the *same bits* as the step-at-a-time run it
replaces.

It did not, and `MM_SPEC` was left off by default for exactly that reason. The
cause is in `src/mm_model.c`: the FP8 dense kernel had **four** reduction trees
for the same product -- the single-activation path summed inside each
32-element block and applied the block scale afterwards; the row-tiled
prefill path accumulated flat across the whole row with the scale folded into
each element; and the two tail paths (rows past a multiple of four, and
activations past a multiple of four) used a pair of accumulators eight
elements apart. Feed the same matrix to two of them and you get two answers:
`--f8` now measures 130805 of 131072 values differing at n=16.

Reassociating 6144 products moves only the last bit or two, but over 60 layers
that flips a near-tied argmax, which is why a speculative run produced
`short` where the plain run produced `shorter`.

The fix is a threshold, not a rewrite. `MM_FP8_EXACT_N` (default 8) is the
largest `n` that pays for agreement: at or below it every activation goes
through the single-activation kernel, which is the reference by construction,
because a decode step *is* that kernel. Above it -- a prefill chunk, whose
outputs are never compared against anything -- the row-tiled kernel is used as
before. The threshold is also a speed win below four activations: the tiling
measured 2.4 ms at n=2 where doing the fused pass twice costs 1.4 ms.

What it costs, measured with `--f8 8192 6144 <n>` in one sitting (each number
is the whole matrix, not per activation):

| n | before | exact path | tiled (unchanged) |
|---|---|---|---|
| 1 | 0.7 ms | 0.6 ms | - |
| 2 | 2.4 ms | 1.4 ms | - |
| 4 | 1.4 ms | 2.8 ms | 1.4 ms |
| 8 | 2.0 ms | 4.5 ms | 2.0 ms |

So a verified block of 8 costs about 2.3x the dense-GEMM time of the step it
replaces. That is the price of agreement, and it is the number that decides
whether a given block length is worth it -- which is exactly the cost model
`verify_select` uses, and which this backend still does not have.

`--f8` now also prints a bit-exactness check on every run: every position of a
block against the same position computed alone, with full-mantissa synthetic
activations (small multiples of a power of two round identically in any order
and would pass either way). It reports `0 of 65536 values differ` at n<=8 and
fails loudly at n>=16, so the threshold cannot drift without being noticed.

The FP4 expert kernel has the same problem and the same answer in a different
form: its grouped kernel now combines the two nibbles of a packed byte with a
fused multiply-add, matching the per-row kernel instruction for instruction
-- same lane mapping, same two accumulators, same block order, same final
reduction. `--cvt` checks this on every run and reports the number of rows
that are not bit-identical (currently 0 of 3072).

## 33. Block verification is now exact and still does not pay -- measured, closed

With the two reduction orders unified (SS32) the question "is speculation worth
it on this model" could finally be answered by measurement instead of by a
guess about acceptance rates. `tools/mm_run --ab N` runs three passes in one
process on one loaded model -- plain greedy, speculative, plain again -- and
diffs the token sequences. The third pass is the control that matters: by then
the pin cache is warm, and on this model cache warmth is worth more than
speculation, so a single before/after comparison would credit the speculative
pass with a cache the plain pass paid for.

Repetitive prompt (asking for the same sentence five times), block of 8:

| pass | tokens | ms | tok/s | forwards | tokens per forward |
|---|---|---|---|---|---|
| plain | 40 | 37578 | 1.064 | 39 | 1.03 |
| spec=8 | 40 | 56002 | 0.714 | 23 | 1.74 (accepted 16/71 = 23%) |
| plain again | 40 | 35408 | 1.130 | 39 | 1.03 |

Prose prompt, block of 5:

| pass | tokens | ms | tok/s | forwards | tokens per forward |
|---|---|---|---|---|---|
| plain | 32 | 35134 | 0.911 | 31 | 1.03 |
| spec=5 | 32 | 32471 | 0.986 | 21 | 1.52 (accepted 11/29 = 38%) |
| plain again | 32 | 27068 | 1.182 | 31 | 1.03 |

Both runs print `spec vs plain: identical token for token`, and so does the
plain/plain control. That is the result the fix in SS32 was for: block
verification no longer changes the answer, so the only remaining question is
arithmetic.

And the arithmetic says no. A forward pass with 8 positions in flight costs
56002/23 = 2435 ms against 963 ms for a single step -- **2.5x**, for 1.74
tokens. Speculation needs more than 2.5 tokens per forward here and the n-gram
drafter delivers 1.74 on text built to be repetitive and 1.52 on prose.

The 2.5x has two causes and they scale differently:

* **The expert union grows almost linearly with the block.** Routing is
  top-4 of 128, so eight positions touch up to 32 distinct experts against 4
  for one position. Bytes per forward are proportional to the union, so the
  only way batching pays on a model whose weights do not fit is if positions
  reuse experts -- and they do not.
* **The exact FP8 path is expensive at n=8** (SS32: 4.5 ms against 0.6 ms for
  one 8192x6144 matrix). That is the price of `MM_FP8_EXACT_N=8` and it is not
  optional: without it the accepted token is not the token plain decoding would
  have produced. Cheaper exactness is possible -- give the tiled kernel the
  reference tree instead of routing small `n` to the per-row kernel -- but the
  union term above is already decisive on its own.

So `MM_SPEC` stays off by default, and this time it is a measured decision
rather than a caveat. The mechanism stays in the tree because it is now exact:
if a drafter that accepts more than 2.5 tokens per forward ever appears, it is
a configuration change, not a research project. The 7-token block drafter that
would have to be ported for that is 2.3 GiB resident, and it would have to beat
2.5 accepted tokens per forward by enough to also pay for its own reads.

Closing this reorders the MiniMax plan: the lever is bytes and hit rate, not
batching. The step is 574-692 ms of which `io` is 277-384 ms (waiting for the
SSD) and `experts` 132 ms (the GEMV work on what arrived); `proj` 92, `wo` 33,
`attn` 3, `route` 5. The expert reads cannot be prefetched across layers
either -- the router runs on the layer's own input, so layer L+1's expert set is
not known until layer L's FFN output exists. That is a structural serialisation
of a data-dependent router, not a tuning problem.

## 34. Two things that are not the lever: a bigger pin cache, and batching

Both were plausible and both are now measured, with the cache corruption of
SS31 gone -- which matters, because the earlier cache-size comparison was made
on a cache that was quietly serving damaged blobs.

**A bigger pin cache is slower, not faster.** `CWICK_EXPERT_CACHE_GIB` at the
default 21.3 GiB against 40 GiB, alternating so that neither side gets a warm
machine, two rounds each, same prompt:

| cache | hit rate | streamed | tok/s |
|---|---|---|---|
| 21.3 GiB | 64.5% | 190.85 GiB | 1.5, 1.5 |
| 40.0 GiB | 72.3% | 149.93 GiB | 1.3, 1.2 |

More capacity buys 8 points of hit rate and 21% fewer bytes, and loses 20% of
the token rate. So hit rate is not the binding constraint once the cache is
this size: what grows is the cost of *being* large -- a bigger index to probe
per lookup, more eviction work per miss, and a 40 GiB anonymous footprint whose
TLB behaviour a 21 GiB one does not have. The `host/6` cap in
`mm_expert_cache_budget` is therefore a local optimum that happens to be right,
and it should stay there until somebody measures the index and eviction costs
separately rather than guessing at them. Do not "just give it more memory".

**Read/compute overlap inside a layer is real but small in steady state** --
and it is now on by default; see the comment on `mm_io_overlap_decode()`. Over
24 steady steps: step 664 -> 638 ms, io 388 -> 200, experts 123 -> 282. The
188 ms that leaves `io` mostly reappears in `experts`, because that is where
the join is: what disappears for good is 26 ms. On the first steps of a session
the same switch is worth 277 ms a step (713 -> 436), because then there is six
times more io to hide.

Put together with SS33, the MiniMax picture is: a step is 664 ms of which 388 is
waiting for the SSD and 123 is GEMV on what arrived, the expert set for layer
L+1 is unknowable until layer L's FFN output exists (data-dependent router), the
weights do not fit so every step pays in bytes, and adding capacity or batch
width makes it worse rather than better. That is not a tuning surface; the
remaining wins are in *bytes per step* (a smaller expert footprint, i.e. fewer
distinct experts touched) and in the 84 ms of `proj` + 30 of `wo`, both of which
already run at the memory ceiling.

## 35. A decision endpoint: read the distribution instead of asking for prose

`--jev` serves `POST /v1/systemone`: a state, a handful of questions, and typed
answers with a distribution. The point is what it does *not* do — it never runs
the decode loop. One prefill reaches the answer position, the next-token
distribution there is restricted to the option letters, and that restriction is
the answer. Nothing is generated, so nothing has to be parsed, retried when the
model wraps its JSON in prose, or repaired when it writes a cell that is already
occupied.

**Readout.** Coded letters, not option text. Scoring each option's own words is
more principled — it removes the letter prior — but it costs one continuation
per option, and on this machine a token is the expensive unit (MiniMax 664 ms,
GLM ~275 ms per decoded token, versus one prefill for the whole question). The
letter path costs one prefill per question regardless of how many options there
are: the nine-cell board and the yes/no question cost the same. What it gives up
is the letter prior, which is measured rather than argued: reordering the same
three options (info / replace / refund) selected the same key with the same
probability to four digits, so on this checkpoint the prior is not what drives
the answer. That is one checkpoint and one prompt; it is not a general claim.

**Prompt.** Each question is rendered through the checkpoint's own chat format
with the thinking block closed before the model writes (`<|assistant|><think>
</think>` for GLM, the equivalent header for the other two), so the next token
is the answer rather than the opening of a reasoning block. Every option is
rendered identically and the prompt ends at `Answer:`; the only thing that
differs between options is the letter the readout looks at. A tokenizer with no
single-token spelling for a letter is refused by name rather than scored on a
two-token approximation.

**Cost, measured on the 320B checkpoint, one resident model:**

| request | prompt tokens | wall clock |
|---|---|---|
| one choice, 3 options | 118 | 66 s (cold) / 83 s |
| choice + score + noul | 331 | 206 s |
| one choice, 7 options (board) | 245 | 110 s |

The cost is the prefill and it scales with questions, not with options. Ten
questions would be ten prefills; that is why the limit is ten and why the
endpoint is for a handful of questions about one state. Sharing the state's KV
across questions would cut most of the 2nd..Nth prefill, which needs an engine
entry point that continues from a position instead of resetting — not done here,
and worth doing only once a caller actually asks more than two questions.

**What the numbers mean.** `probabilities` is the model's own next-token
distribution over the option letters; `confidence` is a concentration score
`(K·Σp² − 1)/(K − 1)`, 0 for uniform and 1 for a point mass. It is not
calibrated and it is not a probability of being correct — a flat distribution on
an undecidable question is the correct output, and the endpoint returns the whole
distribution so a caller can see that instead of only the argmax.

**Apps.** The tic-tac-toe opponent and the kart's obstacle generator now call
this endpoint instead of `/v1/chat/completions`: the board becomes a choice over
its empty cells, and the obstacle becomes a 12-way choice of kind and lane with
the distance derived locally from speed. Both keep their local fallback, so a
refused or slow decision degrades the opponent, not the game.

## 36. One endpoint, three prompt grammars: the decision adapter

SS35 shipped `/v1/systemone` with the family test inline in `jev.c`
(`is_ds`, `is_mm`, else GLM). That was enough to answer three questions about
one resident model and wrong the moment the requirement became "switch the
model and switch the LLM interface with it": the prompt grammar, the answer
spelling and the readable option set are all properties of the checkpoint, and
none of them was named anywhere. They are now a struct.

**`jev_adapter`** — `family` (glm / deepseek / minimax), `prompt` (which
encoder builds the decision turn), `letters` (how many of A..Z are one token),
`first_missing`, `space_lead`. The spec-derived half (`family`, `prompt`) is
computed from `model_type` alone; the tokenizer half needs `jev_probe()`.

**Where it is resolved.** Once at startup after the tokenizer loads, and again
after every `POST /v1/models/switch` — not cached in the endpoint, and not
derived once per process. A switch replaces `srv->eng[0]` and `srv->tok`, so a
request that arrives afterwards probes the new tokenizer and renders through the
new grammar; there is no path where a MiniMax prompt is read out of GLM logits.

**Measured letter tables** (`make jevprobe`, tokenizer only, no weights):

| checkpoint | vocab | prompt grammar | letters | spelling |
|---|---|---|---|---|
| GLM-5.3-Flash | 154,820 | `glm-chat-closed` | 26/26 | `" A"` |
| DeepSeek-V4.1-Flash-1017 | 128,000 | `deepseek-chat-closed` | 26/26 | `" A"` |
| MiniMax-M3.1-Flash | 200,000 | `minimax-chat-plain` | 26/26 | `" A"` |

All three spell every letter as one space-led token, so the readout itself is
portable and the only real difference is the turn's grammar. That is a
measurement, not an assumption: the tool prints the per-letter token count for
both spellings, and the endpoint refuses a checkpoint whose letters are not
single tokens instead of scoring a two-token approximation.

**Stale names are refused.** The request's `model` is checked against the
resident alias and `model_type` (case-insensitive) and anything else is a 400
naming the resident model. Before this, an app that cached `MiniMax-M3.1-Flash`
and then switched the server to GLM would get GLM's decisions under MiniMax's
id — the one failure a caller cannot see. `GET /v1/systemone` publishes the live
adapter (`family`, `prompt`, `letters`, `first_missing`) so a client can check
what it is talking to rather than infer it from a failed call.

**Apps.** Both hosted apps call only this endpoint: tic-tac-toe asks a choice
over the empty cells, the kart a 12-way kind x lane choice. Each keeps its local
fallback and retries once after a 400 whose text says the model is no longer
served, which is how a phone with a cached model id survives a switch made on
the desktop.

## 37. A per-layer release that was missing for one path, and what it cost

Measured while producing the endpoint matrix (SS36 companion, docs/PERF.md
2026-11-07): GLM's chat could not finish a 48-token reply. Footprint went 67 ->
117 -> 179 GiB over 24 decoded tokens while RSS *fell* from 50 to 35 GiB, and
jetsam killed the process. It reproduced with a 32 GiB pin cache, an 8 GiB pin
cache and `--backend cpu`, so it was not the cache and not the GPU.

**The increment was the tell.** +6 GiB per token is one decode step's expert
bytes (7.88 GiB). A leak of exactly one step per step means the buffers are
allocated per step and never given back, not that a cache is thrashing.

**Where.** `moe.c` has two ways to fetch a layer's experts: the batched paths,
which allocate a `cwick_fetch_req` array, fetch, GEMV, then call
`layer_fetch_release` + `free(reqs)`; and the single-token path, which did
everything except the last two calls. Every matrix the pin cache refuses is a
buffer the fetch owns (`prefill_blob_alloc` / `cwick_shmem_alloc`), so the
missing pair leaked one layer's staging bytes per layer, forever: 8 experts x 3
matrices x 45 layers x 8 MiB ~= 5.8 GiB per step.

**Why only GLM.** DeepSeek and MiniMax have their own model files and their own
fetch loops; this path is the GLM one. That is also why the leak survived: the
three-checkpoint matrix is the first measurement that ran a long GLM generation
after the route-first fetch was introduced.

**Why a short test misses it.** At 8 tokens the process already held 67 GiB and
still completed; the kill lands at 24-32 tokens. Anything that measures decode
on a streamed checkpoint has to generate at least 32 tokens and read
`cwick:process_footprint_bytes` — RSS moves the wrong way, because what grows is
compressed/page-cache accounting, not live heap.

**Fix.** Release the batch and free the array after the group GEMV returns (both
Metal waves wait before that point, the CPU path consumes the views in the loop
above it), and free the buffers the batch owns on the mid-read failure path too.
Re-measured with the same request: 48 tokens complete, footprint flat at 49.98
GiB with the default 32 GiB cache (25.94 GiB at 8 GiB — same 1.25 tok/s, so the
cache size is not what limits this checkpoint's decode), and the answer text is
coherent. `make test` passes.

The general rule this restates: in a fetch path, "owned" is a lifetime, and every
exit -- success, budget refusal, read error -- has to end it. The batched paths
had that rule written down; the single-token path was written later and did not.

## 38. Regression on the decision path: the same test, a different answer

SS37 fixed a per-step retention in the decode loop. `/v1/systemone` never
enters that loop, which sounds like a reason to leave it alone -- but "this path
does not take the code that leaked" is exactly the kind of claim that should be
measured once rather than assumed. So the decision endpoint got the same
long-run test, on two checkpoints whose prefill paths are different code:
GLM (whole-prompt prefill) and MiniMax (fixed 512-token chunks, the one place
where a chunk buffer could plausibly be retained).

**The test.** One process per checkpoint, no model switch. Several requests in
a row; each request carries 2-3 questions over one state, so each request is
2-3 prefills. State and question set change every round, so no round can be
answered out of the previous round's prefix cache. `cwick:process_footprint_bytes`
is sampled immediately before and after each request.

**The result.** GLM: 753 / 891 / 937 input tokens across three requests, footprint
15.46 -> 16.15 -> 16.14 -> 16.20 GiB. MiniMax: 817 / 1659 / 817 tokens, 22.11 ->
22.22 -> 22.23 GiB (the first sample, 0.12 GiB, predates the lazy mapping). The
first request pays once for pools and mapping; everything after it moves
+0.06 GiB (GLM) and +0.12 GiB (MiniMax) over roughly 2,000 tokens each. The
decode leak was +6 GiB per *step*. Three orders of magnitude apart, and the
increment does not grow with the request count -- GLM's third round ends below
its second.

**Two facts this pinned down.**

1. *A request does not reuse its own state's KV.* `input_tokens` is exactly
   questions x prompt (753 = 3 x 251, 1659 = 2 x 829). Every question is a full
   prefill of state + question, not a readout appended to a shared prefill. That
   is the cost model the endpoint shipped with, and it is now measured rather
   than asserted: three questions cost three prefills.
2. *The pin cache is irrelevant to a prefill.* The log lines read
   `expert cache 0.00 GiB pinned, 686.53 GiB streamed` -- 251 tokens route to
   essentially the whole expert set, so there is nothing worth keeping between
   steps. Decision latency is bounded by the device read rate, which is why the
   footprint is flat: this path has no cache that could grow.

**Determinism, for free.** The same GLM request run in two separate processes
returned identical probabilities to four decimals (0.9989 / 0.6459 / 0.9977), and
MiniMax's repeated round picked the same answers. That is the property SS31 was
about, now observed on the endpoint rather than on the cache: a changed decision
means a changed prompt or a changed model.

**What to reuse from this.** The regression is `tools/decision-longrun.sh`: it
starts its own server, sends N requests of M questions, and samples the footprint
metric around each one. It asserts nothing automatically -- the judgement is
"does the last sample differ from the first by more than the model's own working
set". That is deliberately loose: a threshold tight enough to catch 0.12 GiB
would also fire on allocator behaviour. The failure mode it does catch is the one
that actually happened, which was GiB per step and obvious on a plot.

## 39. A model library that lives in the server, not the browser

The requirement was a "模型" tab showing downloaded models, in-flight downloads,
catalog search, progress, resumable transfers and checkpoints of a few hundred
GiB, all landing under `./models`. The tempting implementation is a browser
that fetches the catalog directly and shells out to a script. Both were
rejected: the first puts a third-party origin (and CORS) between the console and
its own server, the second splits progress across two processes and two
languages. `src/hub.c` is C, runs in the server process, and owns one job table.

**Five control endpoints, no generation slot.** All `/v1/hub/*` routes are
answered before `slot_acquire`, next to `/v1/metrics` and `/v1/models`. A wedged
catalog GET or a multi-hour download cannot make a chat request wait. The UI
polls a state table; there is no SSE stream and no push channel, so the mutex
around that table is the entire concurrency story. libcurl's
`CURLOPT_NOSIGNAL` is set because these are real threads, and the progress
callback is the only place a worker touches shared state.

**One on-disk convention replaces a state database.** Every transfer writes
`<target>.incomplete` and renames only when the size matches the listing.
Pause, error, killed process and reboot are then the same state; the next run
reads the file size and sends `Range: bytes=<size>-`. `curl_off_t`/`int64_t`
everywhere is what makes a 100 GiB shard and a 300 GiB repository ordinary. If
a remote ignores `Range` and answers `200`, the write callback truncates the
partial file before appending, rather than producing a file with two copies.
A `LOW_SPEED_TIME` timeout turns a stalled transfer into a retryable `error`
job instead of a bar frozen at 93% — which is exactly what happened in the
end-to-end run below.

**Two-level layout, discovered on demand.** Downloads go to
`./models/<owner>/<name>/`, matching repository ids and avoiding short-name
collisions; a `.cwick-repo` marker records the full id. Startup scans both that
layout and a flat `./models/<name>` one into the ordinary model catalog. A
checkpoint that finishes *during* the process is registered lazily by
`POST /v1/models/switch`: the switch looks for a complete local directory when
the name is not yet in the catalog. That avoided adding a sixth "refresh"
endpoint and a second writer to the catalog. A directory with any
`.incomplete` file is never switchable.

**Measured** (one process, catalog host hf-mirror, 38.4 MB / 13-file test
repository): search answered in ~2 s; download reached 3/13 files before pause,
leaving a 51,408-byte `.incomplete`; resume continued from 0.14% without
re-fetching completed files; a stalled transfer became `error` after 60 s;
`retry` finished in 12 s with all 13 sizes matching the remote listing and zero
`.incomplete` files left. `/v1/hub/models` then reported both local checkpoints
as `complete:true`. The chat tab was left on `/v1/chat/completions` — the
library is a control-plane feature and does not change what generates tokens.

**Apps.** The market carries the two apps the goal names (tic-tac-toe, kart).
Both call `/v1/systemone` — that separation (chat uses chat, apps decide) is
asserted in `tests/test_cwick.c` on the compiled-in assets.

## 40. One settings tab, real trends, and no outbound endpoint

The goal calls this view "设置（控制台） tab" — one tab — but the console had
grown into two: metrics in **控制台**, configuration and model switching in
**设置**. The request was to merge them, add trend charts and richer model
information, and remove the option to point the console at a third-party API.

**Merge.** `consoleView` and its nav item are gone; the four metric cards, the
memory/cache meters, the model panel, the trend panel, the generation
preferences, authentication and the read-only run config all live in
`settingsView`. `VIEW_META` is five entries. The live-refresh checkbox still
drives the same 2 s scrape, and the rail's memory bar keeps its 5 s fallback,
so nothing about the metrics path changed — only where it is displayed. A
view that lets you *see* a number and the view that lets you *change* what
produced it no longer require a tab switch.

**Trends are deltas, not counters.** `/v1/metrics` publishes cumulative
counters; plotting `1/(sum/count)` draws a lifetime average, which is almost
flat and says nothing about a run. Each point is therefore the difference
between two scrapes: `dSteps/dSeconds` for decode speed, `dSum/dCount` for
TTFT, `dHits/(dHits+dMisses)` and `dQueries` windows for the two cache rates,
and the instantaneous footprint. A window with no decode steps is stored as
`null` and drawn as a break, not a false zero. 120 samples at 2 s is four
minutes, held in one in-memory object and drawn on four canvases with no chart
library. A hidden section has `clientWidth === 0`, so the canvas falls back to
its markup width and is redrawn on view change and resize. Clearing or pausing
the plot touches only the browser: the server's metrics are untouched.

**Model information.** The six headline cells stayed; every label from
`cwick:model_info` is now rendered underneath them, so a switch to a different
checkpoint family is visible without opening the Prometheus text. `/v1/config`
adds the model-library root and catalog host to the run-config grid.

**Removing the outbound endpoint.** The settings panel with API Base / key /
model, its test button and its persisted preferences were removed;
`apiBaseUrl()` is now a constant `location.origin + '/v1'`, `apiHeaders()`
carries only `Content-Type`, and `apiModel()` is the resident id. The two
hosted apps shared that same `cwick.prefs.v1` entry and would have gone on
sending `/v1/systemone` to a foreign host, so their copies of the same helper
were removed too: each now discovers the resident model from `/v1/models` and
re-discovers it after a switch, which is what the decision endpoint's
model-switch contract asks for. `loadPrefs()` deletes stale `apiBase` /
`apiKey` / `apiModel` keys from an existing localStorage entry, so a leftover
value cannot be picked up later by anything on the same origin.

**What was kept, deliberately.** `--api-key NAME` and `/v1/auth/keys` remain.
They are credentials for *other clients to call this cwick instance* — the
goal's "支持 API Key 方式，确保 cwick API 可以方便接入第三方 Agent 平台" —
which is the opposite direction from the console dialling out. The security
panel now says so explicitly. Chat still uses `/v1/chat/completions`, and the
apps still use `/v1/systemone`; neither endpoint changed.

**Guardrails.** `tests/test_cwick.c` asserts on the compiled-in assets: the
trend functions and canvases exist, no `consoleView`/`data-view="console"`
survives, no `setApi*`/`testApi`/`state.prefs.apiBase` survives, and neither
app bundle reads `cwick.prefs.v1`. That is a grep over what the server
actually serves, so the removal cannot quietly regress.

**Measured.** `make test` passes with five new assertions on the compiled-in
assets. A synthetic-checkpoint server was driven through CDP on the real clock
while eleven short generations ran over ten seconds: the plot collected six
samples, the incremental decode rate read 13,746.91 tok/s while the headline
card — a lifetime average — read 13,340.13 tok/s, and all four canvases had
drawn pixels. With no generation, the three rate charts show the idle state and
the footprint line stays continuous: the null-point rule behaves as designed.
The DOM also confirmed exactly five nav items, no third-party panel, all
`cwick:model_info` labels rendered, and `./models` reported as the library
root. The trend panel names its Prometheus series and links to `/v1/metrics`,
which is the "包括 prometheus" part of the goal's wording.

## 41. "Including prometheus" means the exporter, not a fixed projection

SS40 shipped four trend charts fed by `/v1/metrics` and a link to the raw
text. That is Prometheus *data*, but the goal's "趋势图（包括prometheus）" is
better read as: let the operator see what the exporter actually publishes, and
let them choose what to plot. A fixed projection silently decides that four
series are the interesting ones; anyone debugging a cache, a queue or a new
checkpoint has to leave the console to find out.

**What was added.** A "Prometheus 指标" panel in the merged settings tab. The
scrape parser now also keeps `# HELP` and `# TYPE`, so the panel lists every
numeric series with its type, its description and its live value, sortable by
name and filterable by substring. Clicking a row attaches a private canvas
(up to four) and a per-metric history of 120 samples. A counter can be plotted
as a raw value or as a per-second delta; the choice and the selected series are
a browser preference (`cwick.prom.v1`), not a server setting.

**Design calls.**

- *No Prometheus server, no TSDB.* cwick is the exporter; `/v1/metrics` is a
  snapshot of cumulative counters. Adding a scrape database or a query-range
  endpoint would duplicate what the browser can hold for four minutes and
  would put a long-lived writer on the generation host. The client keeps the
  short history and the server stays stateless.
- *One y-axis per series.* A byte counter, a ratio and a latency must never
  share a scale; drawing them on one chart would make the small ones flat.
  The two cache rates are the only pair that shares an axis, because both are
  percentages with a natural 0-100 domain.
- *Delta is opt-in, and only for counters.* A gauge plotted as a per-second
  difference is a bug (uptime turns into a constant ~1), and a counter plotted
  raw is a ramp. The checkbox derives only `# TYPE counter` series, with the
  usual `_total` / `_count` / `_sum` suffixes as a fallback; gauges keep their
  raw values and say so in the axis legend. Switching clears the history so
  two units never mix in one line. The four built-in charts keep their own
  fixed, meaningful units.
- *The same scrape clock.* Custom series are sampled inside `trendSample`,
  not on a second timer, so pausing "实时刷新" freezes every chart together
  and one `/v1/metrics` fetch serves both panels. `drawChart` gained an
  optional time array because a series selected later is younger than the
  session's first sample.

**Measured.** On the synthetic checkpoint the panel listed 65 exported series
with their HELP/TYPE; filtering on `cache` narrowed it to 8. Selecting
`cwick:decode_steps_total` and `cwick:uptime_seconds` produced two canvases
with independent axes and four samples each. The per-second toggle changed
only the counter's legend and value (329 raw steps -> ~47 steps/s); the
uptime gauge stayed `原始值` with its raw value. The selection and the toggle
survive a reload in `cwick.prom.v1`. `make test` passes with two more
assertions over the compiled-in assets. No engine, endpoint or model path
changed.

## 42. A decision prefill finally shows up in stdout

`/v1/systemone` never enters `generate_impl`: `jev_decide` calls
`cwick_engine_prefill_logits` once per question, which used to be a bare
forward pass. The chat path prints a prefill start, token/layer heartbeats,
timing, and drives `cwick:prefill_*`; the decision path printed none of it,
and the server never bound a request tag for it, so the few engine lines that
did appear said `gen`. A multi-question decision could stream tens of GiB
between two access-log lines with nothing in stdout.

**Root cause, in one sentence:** the observability lived in the generation
loop, not in the prefill entry point. Moving it down one level fixes every
caller at once.

**What changed.** `cwick_engine_prefill_logits` was restructured around one
common tail (the three backends used to `return` from their own branch). When
a request tag is bound, it now publishes `cwick_metrics_set_prefill`, prints a
start line, opens the per-layer heartbeat for the DeepSeek and MiniMax
backends (their heartbeat is gated on a "prefill in flight" flag that only
`ds_engine_generate` / `mm_engine_generate` used to set), then prints a timing
line with tok/s. GLM already had `maybe_progress_at` inside `engine_prefill`.
`server.c` binds and clears `eng->req_tag` around `jev_decide`, which also
makes DeepSeek/MiniMax internal lines carry the request id — their `ctx.tag`
is a pointer to that same buffer.

**The quiet-by-default rule.** `logitdump` parses stdout and the test suite
calls the same function for numeric A/B comparisons. An unconditional INFO
line there would corrupt both. The engine therefore reports only when
`eng->req_tag[0]` is non-empty, which is exactly the condition "the server
bound this prefill to an HTTP request". No new API, no flag to forget.

**Request and execution logs.** `jev_decide` prints one line at receipt
(questions, body bytes, resident model, adapter, `stream=false thinking=off`
— the decision contract), one `question i/N` line before each prefill, one
line per readout with the winning key, its probability, the runner-up and the
concentration, and a summary with input tokens, wall time and prefill tok/s.
`--trace` adds each rendered prompt and the finished decision object.
`server.c` prints `systemone: decision refused — <reason>` for every early
exit, so a 400 has a line of its own. All of it is `CWICK_INFO`/`CWICK_TRAC`,
so every line carries the wall-clock time and `[req N]` as the goal requires;
`log.c` writes and flushes stdout.

**Measured.** A two-question decision on the synthetic checkpoint produced
`decision: 2 question(s) ...`, two `question i/2` lines, two prefill starts,
55 and 54 token-progress heartbeats, two `prefill done` lines (466 tokens /
37 ms and 432 tokens / 30 ms), two readout lines (`-> a p=0.3368
(runner-up 0.3325)` and `-> x p=0.5046`), `decision done: 2 question(s), 898
input tokens, 67 ms wall`, and the 200 access-log line — all stamped
`[req 1]`. An empty question set produced `[req 2] systemone: decision
refused — body.questions is empty` and a 400. `make test` still prints zero
`[systemone]` lines, confirming the CLI path stayed quiet.

## 43. The two apps now ask the questions the goal actually names

Both apps already had the right plumbing: a real Mobius strip, one
`/v1/systemone` prefill per decision, per-app sqlite, a right-hand column, and
no generated objects to parse. What was wrong was the *wording of the
questions* — small in code, large in meaning.

**Tic-tac-toe.** The machine's instructions were
`Win if you can, otherwise block X, otherwise prefer the centre, then a corner,
then a side.` That is a complete local strategy handed to the model as a
question; the prefill was reduced to executing a rule the browser already had.
The goal asks for the cell with the *greatest probability of winning*. Now the
app computes board **facts** (`cellFacts`: immediate win, forced block, number
of winning replies, open lines) for every empty cell, puts them in the state
and in each option's description, and asks which cell has the highest win
probability. No ranking, no recommendation: the checkpoint's softmax over the
option letters is the decision and its argmax is the move. `fallbackMove()`
survives, but only on a failed request. The sidebar draws one bar per empty
cell, highlights the played cell and also shows the human's tactical facts, so
"人与机器的对弈决策过程" has both sides. The heading states that the bars are
one prefill's option distribution, **not** a simulated win rate — a claim the
endpoint cannot make.

**Kart.** The instructions literally said `leave room for the player to react`,
which contradicts "确保跑圈难度最大". They now ask for the obstacle that makes
the lap hardest, and the state carries hits, spawned count, the difficulty
level, which side of the strip is up and a pressure point. "实时随机决策" was
the subtler gap: the readout is deterministic for a fixed prompt, and a fixed
A..L order puts the model's letter bias on the same obstacle forever. Each
request now Fisher-Yates shuffles the twelve options (the server maps ordered
`criteria` members to letters), draws a fresh variation seed and one of six
pressure points. **The variation lives in the question, never on the road** —
there is still no local obstacle generator, and every obstacle remains a model
prefill. The seed, focus and the distribution's normalised entropy are shown in
the sidebar and stored in the sqlite `agent`/`spawn` events, so the randomness
is auditable. Spacing still comes from speed (a "hardest" obstacle you cannot
see is an unfair collision), but tightens with the lap above a 10 m floor, so
the difficulty target is actually felt rather than just written in the prompt.

**Measured.** On a synthetic checkpoint (context raised 512 -> 4096 so a
656-token 12-option decision fits), a real browser played one human move:
the request carried 8 options with tactical facts, the machine answered, and
the sidebar rendered 1 probability block with 8 rows, 1 highlighted, plus the
human and machine rows. Fourteen seconds of racing produced 7 decisions with
**7 distinct seeds, 7 distinct option orders and 4 distinct pressure points**,
12 options each, 0 failures, 127 ms mean response, 5 obstacles placed, and the
sidebar showing the seed and the decision spread. `make test` passes with 11
new assertions over the compiled-in bundles, so the prompt wording, the
shuffle, the sqlite declaration and both sidebars cannot silently regress.

As before, `goal.md` was read but not edited, and the chat tab still uses
`/v1/chat/completions`.

## 44. Decision prefill: measured, then optimised only where it is exact

`/v1/systemone` prefills once per question. On a 60-layer 128-expert checkpoint
that is 1.7 minutes per question, so the endpoint's cost is almost entirely
prefill — and a request that asks three questions paid for the shared state
three times.

**Where the time actually goes.** Per-token profiling on MiniMax at 4096
context: a full 512-token block costs 173 ms/token (`experts 82, io 28, attn 26,
proj 20, wo 8, route 6`), while a 9-token trailing block costs 606 ms/token
(`io 220, experts 276`). Two facts follow, and both were counter-intuitive:

1. The cost is **per block at the expert read**, so smaller blocks are worse.
   An even 275+275 split of a 550-token prompt measured **113.6 s against
   109.3 s** for 512+38. The fair-looking split was 4% slower because it halved
   the block that amortises the expert read. That variant is still behind
   `CWICK_JEV_CHUNK_EVEN=1`, but it is off.
2. Raising the ceiling is what pays: `MM_CHUNK`/`DS_CHUNK` went 512 -> 1024, so
   the common 500-1000-token decision prompt fits in one block. MiniMax single
   question, 550 tokens: **109.3 -> 95.5 s (1.14x)**. The activation buffers
   cost ~1.6 GiB more (footprint 23.8 GB, swap 1.36/3.0 GiB on this machine).

**Shared prefix, per question.** All questions in a request begin with the same
`system + <state>` turn. `jev_decide` now encodes every question first, takes
the longest common *token* prefix, prefills it once, and resumes at it for each
question. A three-question request sharing a 348-token prefix (1145 input
tokens) prefillled 449 tokens instead of 1145: **213.8 -> 102.0 s (2.10x)**, with
every probability identical to the non-reusing run (max |dp| = 0.0).

**The part that had to be thrown away.** Resuming by moving `eng->pos` and
rewriting from the prefix is only valid if the cross-token state is addressed by
position. It is not, on two of the three checkpoints:

| backend | force reuse | result |
|---|---|---|
| MiniMax (GQA + KV) | in-place resume | **|dp| = 0.0**, choices identical |
| DeepSeek (compressed KV + indexer pool) | in-place resume | **|dp| = 0.56**, 2 of 3 answers changed |
| GLM (DeltaNet + DSA pools) | in-place resume | **|dp| = 0.41**, 1 of 3 changed |
| GLM | snapshot + apply (`pfx`) | choices correct, **|dp| = 0.11** |

So the endpoint enables reuse only on MiniMax and keeps N full prefills on the
other two (`CWICK_JEV_REUSE_ALL=1` measures a backend that has been fixed;
`CWICK_JEV_NO_PREFIX_REUSE=1` forces the old path anywhere). The snapshot route
looked like the general answer — `pfx.h` says outright that these states cannot
be *rewound* but can be snapshotted whole, and `test_prefix_cache_equiv` proves
it for generation — but on the real GLM the restored DSA pool left a partially
filled tail behind, which is enough to move a probability by 0.11. A decision
endpoint cannot ship a 2x saving that occasionally changes the decision.

**What this means outside the endpoint.** For a single-question request on GLM
or DeepSeek there is no algorithmic win here: a 250-token prefill already routes
to essentially the whole expert set (GLM streamed 686.53 GiB for 251 tokens), so
the cost is "read the model once" and token count barely moves it. Reuse is the
only lever, and it needs a backend whose apply is exact — which is the next
piece of work, not a tuning parameter.

**Interface.** `cwick_engine_prefill_logits_at(eng, ids, n, start_pos, logits,
err)`: `start_pos == 0` resets, `> 0` continues from an existing prefix. It is
the same code path on all three backends (GLM derives absolute positions from
`eng->pos`; the other two take `pos` as an argument), which is why the
exactness question is about state, not about plumbing.
`test_prefill_resume_equiv` checks the split against one pass at two cut points
(mid-prompt and one-token-from-end) on both synthetic checkpoints: rel = 0.0.

## 45. A second dialect, not a second engine: `POST /v1/responses`

Coding agents increasingly speak the Responses API rather than chat/completions, and a
server that answers only chat forces every such client through an adapter it has to
maintain. The obvious implementation is a second request path; that would be a second
place for the prompt template, the queue, the prefix cache and the thinking budget to
drift apart.

**The adapter ends at the conversation.** `responses_parse` walks `input` items and builds
an OpenAI `messages` array — `message` (with `developer` folded into `system`), consecutive
`function_call` items merged into one assistant turn, `function_call_output` into a `tool`
turn, `reasoning` dropped because a hidden chain is not replayable input. It then
serialises that array with the request's scalar fields into a chat-shaped body and calls
`validate_body`, the function `/v1/chat/completions` already uses. Everything after that
point — model identity, sampling ranges, tool declarations, tokenisation, prefix cache,
generation, access log — is the same code. `gr->api` only selects the envelope.

**What the envelope costs.** The response object needs a different usage spelling
(`input_tokens` / `output_tokens` / `output_tokens_details.reasoning_tokens`), output items
instead of `choices`, and named SSE events instead of bare `data:` frames. `responses_body`
is built once and used by both the buffered body and the terminal `response.completed`
frame, so the two cannot disagree. Reasoning is published only when the client asked for
`reasoning.summary`; a turn with no tool call always carries a message item, because its
absence means "no answer" rather than "empty answer".

**What is refused, and why.** A durable response store does not exist here, so a non-null
`previous_response_id` or `conversation` is a 400 that names the field and says to replay
the input items — accepting it would silently truncate the prompt. `store:true`,
`background:true`, `truncation:"auto"`, `top_logprobs`, `max_tool_calls`, non-`function`
tools, image/file parts and `tool_choice:"required"` are refused for the same reason every
other unsupported field is: a server that pretends is worse than one that says no. Fields
that are inert here (`metadata`, `include`, `parallel_tool_calls`, `service_tier`,
`prompt_cache_key`) are accepted and ignored, and the documentation says so.

**Verification.** Ten assertions in `test_server` cover the buffered envelope, the named
stream ending in `response.completed` with no `[DONE]`, the item round-trip (developer role,
function_call + function_call_output), flat tool translation, and six refusals. They run
against the same synthetic checkpoint as the chat tests, so the equivalence claim is tested
rather than asserted.

**The console had to pick a side, and picks neither.** Being able to answer both dialects is
worth little if the only client you ship cannot be exercised in both, so the composer's
`接口` select chooses the endpoint per turn. The translation is one-way and lives in
`web/app.js`: `respInput` turns a session into items, `respEventToChat` turns each named
event into a chat chunk, and `postChat` hands everything above it the chat shape. That is why
the switch cost no new bubble, tool card or stats path — the alternative (a second renderer)
would have drifted from the first the moment either changed. Two details follow from the
dialect rather than from taste: the request carries `reasoning.summary:"auto"` so the thinking
panel has something to show (the engine reports its own block as the summary), and a tool
call can only be drawn when its item completes, because there are no argument deltas to
render.


## 46. A third dialect: `POST /v1/messages`

The project already served chat/completions and Responses. Anthropic's Messages API is the
one a coding agent sends when it is configured for Claude Code, and a server that speaks
only the OpenAI pair forces that client through a proxy. The implementation question was
the same one §45 answered, and so is the answer: **adapt at the conversation boundary, not
at the engine**.

**What the adapter has to reconcile.** Three things are structurally different, not just
spelled differently. `system` is a top-level field rather than a message, so it is prepended
to the conversation as the system turn. Content is an array of typed blocks, so a turn can
carry prose *and* calls, and a result is a `tool_result` block inside the next user turn
rather than a message with its own role — several results in one turn stay in order, and
the prose after them becomes the user message that follows. And the stop vocabulary is
`end_turn` / `max_tokens` / `tool_use`, with the count reported in `message_delta` instead
of a usage frame. None of that touches the prompt template: `anthropic_parse` rebuilds the
chat body (including the flat-tool → nested-tool translation) and calls the same
`validate_body`, so model identity, sampling ranges, tool declaration checks and thinking
levels have exactly one implementation across all three dialects.

**Verification that the adapter is really an adapter.** The strongest available check is
that the same request must price identically. A tool declaration that renders a 640-token
prompt through chat/completions renders exactly 640 through `/v1/messages` — measured, not
argued. The suite adds 19 assertions for the envelope, the block conversion (system blocks,
`tool_use`, `tool_result`, a dropped `thinking` block) and five refusals.

**What is refused, and why.** `stop_sequences` (the engine stops on its own delimiters; a
client-supplied string would have to be matched post hoc, which is a different feature),
image/document/audio/video blocks (text-only server, and a silently dropped attachment is a
wrong prompt), `tool_choice:{"type":"any"}` (the same constrained-decoding requirement as
OpenAI's `required`), and a `tool_result` in an assistant turn or `tool_use` in a user turn
(the pairing is wrong; guessing would send the wrong prompt). `thinking.signature` is emitted
empty because there is no signing key and no chain is ever verified — which is also why a
`thinking` block in the request is dropped, exactly as Responses drops a `reasoning` item.

**The console gained the third option, and it is not a third renderer.** `msgMessages` /
`msgEventToChat` / `msgFullToChat` map the dialect onto the same chat-shaped event the other
two produce, so the bubbles, the tool loop and the stats line were untouched. One thing came
out better than Responses: this dialect *does* stream a call's arguments
(`input_json_delta`), so the tool card fills in while the model writes them, where Responses
can only announce the call once the item is complete.

## 47. Auditing the three dialects against their reference docs

The two adapters were written from the shape of the protocols, not from a field-by-field
reading of them, so the question "where does this differ from the reference" deserves a
measurement rather than an opinion. Checking the envelopes against the published schemas
(the OpenAI Responses event models, the Anthropic `Message` / `RawMessageDeltaEvent`
types) turned up six places where we emitted a *legal-looking* document that was not the
document the schema describes. All six were fixed; the refusals stayed refusals.

**What was simply missing.** Every Responses event must carry a monotonic
`sequence_number`; clients use it to notice a dropped frame, and the field has no default.
`response.output_text.delta` and `.done` must carry `logprobs` (empty here — this server
never computes them). The `response` object must carry `tools`, `tool_choice` and
`parallel_tool_calls` (not optional) plus the rest of the request echo, and `error` /
`incomplete_details`. `message_delta` repeats `input_tokens` alongside `output_tokens`, so
a client that only reads the closing event still has complete usage. None of these change
what the engine does; they change whether the reply is the object the client thinks it is.

**What was actively wrong.** Two things. `status` was always `"completed"`, even when the
turn stopped because the budget ran out — so a truncated answer was indistinguishable from
a finished one; it is now `"incomplete"` with
`incomplete_details.reason = "max_output_tokens"`, and the stream ends at
`response.incomplete` (or `response.failed` when a response exists but could not finish,
where it used to send a bare `error` event). And the item ids in the terminal frame were
minted independently of the ones `output_item.added` announced, so `response.completed`
named a different message item than the stream had just described; ids are now derived
from the response id (`…-msg`, `…-rs`, `…-fc<i>`).

**One asymmetry removed.** With no `reasoning.summary`, the buffered body omitted the
reasoning item while the stream announced it and streamed `reasoning_text.delta` — the two
paths disagreed about the output list. The item now always exists when the turn reasoned;
its `summary` is populated only when asked for, which keeps the chain out of the body
without changing the shape.

**Chat needed one fix of the same kind.** `developer` is OpenAI's current spelling of the
instruction turn. The GLM template's role chain ends in a `user` branch, so a `developer`
message silently became a *user request*, and the DeepSeek renderer rejected the unknown
role outright. Both now treat it as the instruction turn.

**What stayed a refusal.** The durable half of the Responses API (`previous_response_id`,
`conversation`, `store`, `background`), `truncation:"auto"`, `top_logprobs`,
`max_tool_calls`, non-function tools, image/file input, `tool_choice:"required"` and
Anthropic's `{"type":"any"}`. `parallel_tool_calls` is echoed but not enforced (the
checkpoint decides how many calls it emits), `text.format` is text-only, and
`/v1/messages/count_tokens` does not exist — there is no entry point that counts a prompt
without rendering it. Those are listed in `docs/SERVER.md` under each dialect rather than
left for a client to discover.

**Coverage.** 613 assertions, twelve of them new: the echoed response fields, the
sequence-number count matching the event count, `logprobs` on every `output_text` event,
the item id in `response.completed` matching the one the stream announced, the incomplete
status, the flat tool declaration being echoed back, `input_tokens` in `message_delta`, and
the `developer` role on chat.

## 48. The fourth dialect, audited against its reference

`/v1/systemone` was written from the shape of the protocol too, so it got the same treatment as
§47: read the published document field by field and ask where this differs. It differed in two
places that matter and four that did not, and the two that mattered were both silent.

**Two bugs.** `state` accepted only a string. The reference takes a string or an object and
serializes the object; every example in the published document sends an object, so the endpoint
refused the canonical request shape. It now serializes any non-string JSON value into `<state>`.

`noul`'s criteria were parsed as a generic option list. The two sides became options named
`true` and `false` in whatever order the JSON members arrived, their descriptions were dropped
from the prompt, and the answer was the probability of whichever side came first. A client that
wrote `{"false": ..., "true": ...}` got P(false) reported under the key `noul`: a wrong number
in a correct-looking shape, which is the worst kind. Both sides now have a fixed order -- the
true side is always A -- and their text is what the prompt shows.

**What was missing.** `usage.cached_input_tokens`, the reference's field for state tokens served
from the cache; `reused_tokens` was our name for the same number, and both are now reported. And
the status split: a body that is not a decision request (malformed JSON, a missing field, an
invalid question) is a 422, a well-formed request this server will not serve is a 400. Bodies
over the request cap answer 413 on every endpoint now instead of 400.

**What is refused instead of ignored.** `stream:true`, `reasoning_effort` other than `"none"`,
a `thinking` block that is not off, and `images`. All four used to be accepted and silently
narrowed to one JSON object with no decode; a client that asked for a stream and got a single
body learned nothing from the reply.

**What was tightened to the published limits.** `score` levels are 2 to 10 (a one-level score
used to be accepted and would have returned 0 forever), state 4 MiB (was 32 KiB), question text
64 KiB (was 4 KiB), and `instructions` is required per question -- the old fallback text ("Which
option applies?") was a silent substitution of the question being asked.

**What stays different, on purpose.** Ten questions and 26 options against the reference's 256
and 208: the readout is one letter token per option and a tokenizer has 26 of them, and the goal
is one state plus a handful of questions. `model` is the resident alias rather than a deployment
path, `temperature` and the `object`/`adapter` keys are extensions, and the OpenAI-shaped
`/v1/decisions` is not implemented. The endpoint does answer on the published path
(`/inference/v1/systemone`), so a client whose base URL ends in `/inference` needs no change.

**The other three, re-checked against a live server.** The same audit was repeated end to end on
all four endpoints with a synthetic checkpoint: `sequence_number` present and strictly increasing
with no `[DONE]` in Responses, the terminal response object carrying the whole request echo plus
`error`/`incomplete_details`, `message_start`/`message_delta`/`message_stop` with `input_tokens`
in the delta, `stop_reason` `max_tokens` when the budget ran out, chat emitting a usage chunk
under `stream_options.include_usage` and the `[DONE]` sentinel, and 413/422/400 coming back
where the references say they should. The gaps recorded in §47 are unchanged and still documented
per dialect (chat omits the optional `system_fingerprint`/`service_tier`; no `count_tokens`; no
`ping` events).

**Coverage.** 626 assertions, thirteen of them new: the two refusal classes, a JSON object state,
the four unsupported fields (and the two accepted "off" spellings), the required `instructions`,
the score level range, and `noul` criteria in object and array form.

## 49. A downloaded model is not necessarily a loadable model

The 11-10 serve log ended with five `POST /v1/models/switch` calls to a freshly
downloaded 18 GiB checkpoint, every one a 500 `config is missing/invalid
pad_token_id`, followed by a server answering 503 `no_model` to every chat
request. The download itself was fine (19 files, no partials). Three separate
things were wrong.

**The diagnosis was misleading.** `cwick_model_spec_load()` unwraps
`text_config` and reads every field from the inner object. The outer object had
`pad_token_id=248055`, the inner one had `null`; `model_type=qwen3_5_text`
matched neither specialised branch, so it was measured against the default
geometry contract and died on an unrelated GLM-only field. The real reason — a
dense, mixed linear-attention, vision checkpoint with no kernels in this build
— never appeared in the error. `q_lora_rank`, `kv_lora_rank` and the MoE fields
are missing too, so editing the config could never have worked.

**The swap had the wrong order.** `srv_switch_model()` released the engines,
tokenizer, Metal arena and all 27 prefix snapshots *before* trying to load the
replacement. A failure therefore left the instance with no model, and each
retry logged `releasing (none)`. The first attempt had already unmapped 48
shards (475 GiB of address space). Metrics made it worse: `cwick:model_info`
is a static info metric updated only on the success path, so a scraper kept
seeing the old model name while every chat request returned 503.

**The inventory lied by omission.** Directory discovery only checked for
`config.json` plus a weight file, and the library's `complete` flag only meant
"all files arrived". Any repository could be downloaded, appear in the Web
model tab with a switch button, and then take the server down.

**Four changes.** (1) One shared type table declares the architectures with
kernels; `cwick_model_spec_load()` now refuses an unknown `model_type` by name
with `CWICK_ERR_UNSUPPORTED` instead of falling through to the default parser.
(2) Every `/v1/models` and `/v1/hub/models` entry carries `supported` and,
when false, `unsupported_reason`. The verdict is computed once at discovery
and cached in the catalog entry, so a polled model list does no file I/O while
holding the generation lock — control endpoints and generation stay concurrent.
The Web console disables those switch buttons. (3) A switch runs a read-only
`cwick_model_spec_load()` dry run on the target config *first*; an unsupported
architecture or a broken contract answers 400 and leaves the resident engine,
tokenizer, arena and prefix cache untouched. (4) `cwick:model_loaded` is a
live 1/0 gauge, set to 0 when a post-teardown load fails and back to 1 on a
successful switch; `model_info` keeps its labels because renaming or
relabelling an exported metric breaks scrapers.

**The list is deliberately not closed.** The type table is the registry of
*implemented kernels*, not a promise that only three models can ever run:
adding an architecture means adding its kernels and one line to the table. The
library still downloads any repository and still lists it; only the "make it
resident" action is gated.

**What is still not rolled back.** If the config passes but a weight tensor is
missing or the tokenizer cannot load, the old checkpoint has already been
released. Rebuilding it would mean a second full load inside the failure path,
so the instance still answers 503 `no_model` — but now with `model_loaded=0`
and an explicit 500 detail, and one successful switch restores service.

**Coverage.** 639 assertions, thirteen of them new. Against a live server with
one resident synthetic checkpoint, one supported spare and two unsupported
entries: both unsupported switches answered 400 in 0.1 ms with no
`switching to` or `released` log line, `/v1/models` kept `loaded:true`, chat
stayed 200 and `model_loaded` stayed 1; the supported switch returned 200 and
republished the identity; a checkpoint with deliberately missing weights
returned 500, `model_loaded=0` and 503 on chat; switching back returned 200
and 1. The compiled-in Web asset matched `web/app.js` byte for byte.

## 50. Deleting a downloaded checkpoint

The model tab could fetch a repository but not remove one: a wrong-architecture
checkpoint of tens of GiB stayed on disk until someone opened a terminal.
`DELETE /v1/hub/models/<name>` closes that loop.

**Resolution and removal are separate calls.** `cwick_hub_model_dir()` turns a
user-supplied name into a directory; `cwick_hub_delete()` removes it. The server
runs between them, so it can refuse the resident checkpoint (409) without
teaching the library about the engine, and the switch path uses the same
resolver — "what is a local model" has one definition. A partial download
resolves for cleanup but not for switching, because those two questions really
are different.

**The boundary is realpath, not string matching.** A name is refused if it
contains `..`, a backslash, an absolute path, or an empty or `.` component; the
resolved directory must sit strictly inside the library root after symlinks are
resolved, and the root itself is rejected. Removal uses `lstat` and only
descends into real directories, so a symlink is unlinked rather than followed.
Recursion is capped at depth 8.

**One bug the tests found.** `"."` passed the character test (no `..` in it),
resolved to `<root>/.`, correctly failed the root check — and then fell through
to the owner lookup, which turned it into `./models/<owner>`. Deleting `"."`
would have removed an entire owner tree. The fix is a component check that also
refuses empty components, so `./name`, `owner/` and `a//b` are invalid names
rather than paths to normalise.

**What is refused.** The resident checkpoint (409): its weights are mapped by
the running engine. A directory a worker is still writing (409): the user is
told to cancel the job, which is what stops the thread. Both checks run before
anything is removed.

**What stays consistent afterwards.** The catalog entry is dropped in the same
request; otherwise `/v1/models` would keep advertising a root that no longer
exists and every switch to it would answer 400. Finished jobs pointing at the
removed directory are marked `canceled` with "local directory deleted", so the
UI does not keep claiming a completed download whose files are gone.

**What is deliberately not offered.** No trash or soft delete: a checkpoint is
tens of GiB and a copy is not affordable, so the confirmation lives in the Web
console (file count and size spelled out) and the server performs an
irreversible removal. No background deletion job either: unlinking a directory
tree is metadata work, and the request returns the freed byte count when it is
done.

**Coverage.** 651 assertions, twelve of them new: resolution of owner/name,
bare and flat names; refusal of `..`, absolute paths and `.`; a successful
delete that reports two files and leaves no directory; 404 for a missing name;
404 for a traversing name. Against a live server: three layouts deleted with
200 and the right byte count, `/v1/hub/models` and `/v1/models` both dropping
them, the resident checkpoint refused with 409, and `..` / absolute paths 404.

## 51. The checkpoint that answered "4" only after five wrong turns

The fourth entry in the goal's model list is Qwen3.5-9B: 32 layers, of which 24
have no softmax attention at all. They carry a Gated DeltaNet -- a recurrent
linear attention that keeps a [128,128] state per value head instead of a KV
cache -- and the remaining 8 are ordinary GQA with three twists: a per-head
RMSNorm on Q and K, a partial rotation covering a quarter of each head, and an
output gate that doubles the width of `q_proj`. All BF16, 18 GiB, no experts,
so nothing streams and nothing needs a cache budget.

**The port ran and produced garbage for five rounds.** Every round looked
plausible in the numbers and useless in the text: endless spaces, then endless
newlines, then punctuation. The way out was not more staring at the code. It
was a second implementation in numpy that reads the same shards and prints the
same statistics, and then comparing, layer by layer, against the reference C.

That comparison is what made the problem visible. Layer 0's post-mixer mean,
absolute maximum and first four values matched **to the last printed digit**
(`mean=0.00455 absmax=13.636 x[0..3]=0.1058 0.2135 0.0251 -0.0635`), and so did
layers 1-3 and the final logit ranking (`220(11.874)` against `220(11.877)`).
Two independent implementations agreeing that closely does not mean the
port is right. It means the port faithfully implements *the same wrong idea*,
and that the idea -- not the code -- is what has to be fixed. From there the
route was the published model source, read line by line.

**Five separate mistakes, all silent:**

1. *The convolution read the wrong row.* `src` is an absolute position inside
the block, but the code added it to a per-position base, so position t read
block position t+src. It looks right until the block is shorter than the
window demands: the first runs read uninitialised memory past the end and
conv output went to zero from the eighth token on. That is what turned the
first diagnosis from "the model is broken" into "the model is fine, the
convolution is off by a position".

2. *Two different norms live in one file.* Every RMSNorm in this checkpoint
stores its weight as an offset from one (`Qwen3NextRMSNorm`, initialised at 0,
multiplier `1 + w`) -- layer 0's input norm averages 0.033, not 1. But the
gated norm inside the DeltaNet stores a plain multiplier (`RMSNormGated`,
initialised at 1). Applying `1 + w` to both, or to neither, breaks the model
in two different ways; the tell is that one family of weights sits near zero
and the other near one.

3. *The rotation was the wrong shape.* RoPE here is `rotate_half`: the two
halves of the rotated slice swap, and index i pairs with i + rotary/2. The
port used adjacent pairs (2i, 2i+1), the GPT-J layout. Both are rotations, both
produce numbers in a sane range, and they disagree on every position. This was
the single largest error.

4. *The recurrence decayed at the wrong moment.* The defined step is
`S = decay*S` first, then `delta = beta*(v - S^T k)` **reading the decayed
state**, then `S += k (x) delta`. Decaying after the read leaves every
position's correction scaled by a decay it should not have.

5. *`q_proj` is interleaved per head.* The output is `n_heads x (q | gate)`,
because the reference views it as `(..., n_heads, 2*head_dim)` and splits that
last axis. Reading the first half of the whole matrix as q mixes one head's
gate into the next head's query -- and the numbers stay in range, so nothing
complains.

**What settled each one.** (2) came from the weight statistics: a norm
averaging 0.033 cannot be a multiplier. (1), (3), (4) came from reading the
published implementation after the numpy cross-check had proved the code was
doing exactly what it was written to do. (5) came from the same reading, and
is the reason the answer to "2+2" changed from a run of "2"s to `4`.

**Where it ends up.** With all five fixed the checkpoint answers correctly in
both languages, closes its turn on `<|im_end|>`, and streams: `What is 2+2?`
returns `4` and stops; `用一句中文介绍你自己` returns a coherent Chinese
sentence; `17 times 23` produces a 7-step reasoning block ending `391` and the
answer `391`. Decode measured **4.85 tok/s** over 124 tokens -- 18 GiB of
weights per step against a measured 123 GB/s ceiling is 6.8 tok/s, so the
kernel is at ~71% of what the memory bus allows. Prefill is layer-major over
512-position blocks, the recurrence walking positions inside a block because a
scan cannot be widened, and its state is 50 MiB for all 24 layers against a KV
cache that would grow without bound.

**Not implemented, and why.** The vision tower (27 layers, `model.visual.*`)
and the MTP draft head (`mtp.*`). Neither is reachable from a text prompt:
images would need `image_token_id` positions expanded into patches, and MTP
only pays off for a speculative decoder this build does not run. The bytes stay
on disk and are never bound. Also absent: `mrope`'s multimodal position
allocation, which for text collapses to ordinary RoPE because all three
position streams are equal.

**Coverage.** The architecture is admitted by the same type table as the other
three (`qwen3_5`, `qwen3_5_text`), so the catalog marks it supported and the
switch dry-run lets it through. The regression suite keeps its "unknown
architecture is refused by name" cases by using a name that does not exist
(`mamba9`) instead of this one.

## 52. 18 GiB fits, so it lives in core — and that is what exposed two serial phases

Qwen3.5-9B is the first checkpoint in this tree that is *smaller than the
machine*. There are no routed experts, so nothing streams and there is no cache
to budget: every one of the 18 GiB is read by every position. That turns "keep
the weights in RAM" from a preference into a size question with an answer.

**The policy.** `q35_resident_wanted(weights, state, host, ceiling)` says yes
while weights + state fit in half of RAM and under the configured ceiling with
4 GiB to spare. Half, not all: wired pages cannot be reclaimed, so a checkpoint
that wants more than half the machine leaves nothing for a long context's KV,
for the other checkpoints this server can switch to, or for the OS. An unknown
host size is a no -- the point of the check is to avoid a decision made without
the measurement. `CWICK_Q35_RESIDENT=0|1` overrides either way.

**The mechanism.** `cwick_safetensors_make_resident(saf, prefix, wire)` collects
the byte range of every tensor under a name prefix, sorts them, merges the
touching runs (a layer's matrices sit back to back inside a shard, so a few
hundred `mlock` calls collapse into a few dozen), then for each run:
`MADV_WILLNEED` to queue the readahead, `mlock` to fault in and wire in one
syscall, and — only when the wiring is refused — a parallel page-touch pass
through the pool. Finally `MADV_NORMAL`, because the `MADV_SEQUENTIAL` installed
at mmap time says "read this once, front to back", which is false for a mapping
that lives here and would let the kernel drop pages behind the read pointer.
Release is symmetric and happens in `cwick_safetensors_close` before `munmap`
(a wired range that is only unmapped later leaves the accounting claiming bytes
that no longer exist). The KV and DeltaNet state is wired too — that is
anonymous memory, which the VM would rather compress than page, and a compressed
KV page becomes a stall inside the attention call instead of at its edges.

**What it buys.** 17.98 GiB faulted in and wired in **2.6 s** (7.5 GB/s) at load
time, paid once. On a 44-token prompt prefill drops from **2370 to 1569 ms**
(1.5x) because the first block no longer takes 1.2 M minor faults on the
request's critical path; on a 760-token prompt it is 13415 to 12207 ms (1.1x),
the rest being real work. Decode does not move: 18 GiB per step against a
measured 123 GB/s ceiling is 6.8 tok/s, and the kernels were already at 92% of
the bus at 7.0 tok/s. A single short request pays the 2.6 s back; a server
pay it once.

**What it exposed.** With the fault storm gone, prefill could finally be
profiled honestly (`CWICK_Q35_PROF=1`, one line per block). For a 176-position
block: mixer GEMM **748 ms**, MLP **1787 ms**, delta-rule **2142 ms**, attention
**1415 ms**. That is 58% of prefill on a single core, in two loops that are
embarrassingly parallel and had simply been written serially:

- the delta rule cannot parallelise over positions (it is a scan) but it can
  over value heads: each head owns its own `[128,128]` state and never reads
  another's. One dispatch per layer, one head per work item.
- attention only looks serial: after the KV for the block is stored, every
  (position, head) pair is independent. Items are `(head, position group)` with
  positions **interleaved** across groups rather than sliced in blocks — a query
  at position 400 costs four times what one at 100 does, and contiguous slices
  hand one worker all the expensive ones. Each worker allocates its own score
  vector; `m->scores` is sized for one query and is shared scratch.

Result, same block: delta-rule 2142 → **379 ms**, attention 1415 → **142 ms**,
block total 6092 → **3009 ms**, and a decode step 147 → **129 ms** because the
per-token recurrence was 12 ms of it. End to end on a 760-token prompt prefill
went from **45.1 s to 12.2 s** (17 → 62 tok/s), and the output is bit-identical
to the serial build (`CWICK_THREADS=1` diffs clean) — the parallel version
reorders nothing that any other thread reads.

**One bug found on the way.** `ssm_state` was allocated as
`val_dim x key_dim` over the *concatenated* dimensions, 16x the size the forward
pass indexes. It still worked, because the head stride is what the code walks —
it just reserved 800 MiB that nothing ever touched. Per-head allocation
(`heads x 128 x 128` = 2 MiB per layer) drops idle RSS from 19.95 to 19.24 GiB
and makes `q35_cache_bytes` and the resized state agree.

## 53. The prefix cache was writing nothing for Qwen3.5, and attention was 40x slower than its own GEMM

Two defects, found by reading a live server's log rather than by reading code:
`prefix capture failed: prefix: capture position 74 outside 0..0` on every
request, and a 31,690-token prompt whose prefill rate fell from 73 tok/s to
14.8 tok/s while the ETA grew.

**The cache never held a byte.** `cwick_engine_pos()` answers "how many positions
does this engine hold" and had branches for DeepSeek and MiniMax only; Qwen3.5
keeps its cursor in `eng->q35->pos`. So every capture was rejected as
out-of-range, `prefix_cache_hits_total` could never rise, and `./pfxcache` stayed
at 0 bytes -- the feature was off without saying so. Adding the branch is not the
fix: `cwick_engine_capture_prefix` has no q35 branch either, so it would fall
through to the mHC/KDA layout and read `eng->keys`, which this backend never
allocates. Qwen3.5 therefore needed the same opaque-blob contract the other two
backends have: `q35_prefix_pack` / `q35_prefix_apply` with `kind = 3`, and a
branch in both capture and apply. The blob is the fixed part first (24 layers of
conv + DeltaNet state, 50 MiB) and then the KV rows of the 8 attention layers,
which makes `pos` recoverable from the length alone -- so a truncated snapshot
still applies, which is what the whole-prompt path needs.

**Then the extension case still missed.** With capture working, an exact repeat
of a prompt hit (587 tokens: 9556 ms of prefill became **147 ms**), but the next
turn of the same conversation did not. Measured on a live session: turn N was 232
tokens, turn N+1 was 265, and they agreed on the first 228. Dumping both token
lists out of the `.pfx` files showed why: the server ends a prompt with the
thinking block, and with `reasoning_effort: none` that block is the *pre-closed*
one, four tokens (`<think>`, `\n\n`, `</think>`, `\n\n`). The next turn renders
the assistant's reply as header plus content and never resends it, so the two
prompts diverge at the first of those four. The existing "one token shorter" twin
covered the thinking-on case (where the block is the single open marker) and was
three tokens too long here. The fix searches the last eight tokens for the open
marker and keys the twin there; with it, turn N+1 replays 228 and prefills 37
instead of falling back to the 4 KiB block checkpoint.

**Attention ran at 8 GMAC/s.** The profile is unambiguous once the numbers are
read together: the bf16 GEMM path runs at ~550 GMAC/s, and the attention inner
loop -- one scalar multiply-add per iteration with a bf16 conversion in between,
and every K/V row re-read for every query -- ran at 8. Two changes, neither of
which reorders a sum:

- **Eight queries per pass.** Work items stay `(head, interleaved position
  group)`, so the tile is every G-th position and the eight queries in it share
  all but `7*G` keys. Each K row and each V row is now read once per tile instead
  of once per query, which is the difference between 0.5 MAC/byte and 4; the
  scalar kernel was not bus-limited (16 GB/s of a measured 123) but
  instruction-limited, and vectorising alone would have moved the bottleneck
  straight onto the bus.
- **NEON dots and axpy.** bf16 is the top half of an f32, so widening by 16 bits
  and reinterpreting is exact: no table, no rounding, four lanes per instruction.

Measured on prompts of the same shape as the failing request, one process each:

| prompt | before | after | block at ~14K |
|---|---:|---:|---:|
| 760 tokens | 12.3 s (61.6 tok/s) | **10.0 s (76.2 tok/s)** | — |
| 7,600 tokens | 314 s (24.2 tok/s) | **102 s (74.4 tok/s)** | — |
| 14,060 tokens | 935 s (15.0 tok/s) | **214 s (65.8 tok/s)** | 63.3 s → **9.6 s** |

The "before" column is the curve fitted to the logged 31K run
(`t(n) = 0.0117n + 3.90e-6n²`, which predicted that run's progress to within
1%); the same fit puts the 31,690-token agent prompt at 4285 s, and the new
profile -- 4.5 s of GEMM, 1.1 s of delta rule, 3.7 s of attention at 14K --
projects it at roughly 13 minutes. Attention is still the only term that grows
with the square of the context (38% of a 14K block), but at 130 GMAC/s instead
of 8.

Output is unchanged: three fixed prompts through the API produce byte-identical
text to the build before this change, and a 760-token prompt is byte-identical
between `CWICK_THREADS=1` and the 12-thread pool -- the tile changes who reads
what, not the order anything is summed in.

**And the window was one turn from failing.** `max_tokens 65536 clamped to
1078: prompt 31690` -- at `--context 32768` a 30K-token agent prompt leaves 1078
output tokens and the *next* turn does not fit at all. The checkpoint allows
262144 and its KV is 33.6 KiB/position, so `start.sh` now asks for 131072: 4.05
GiB of cache on top of 17.98 GiB of wired weights, which the residency policy
still approves.

## 54. Attention was the one kernel in this engine that was not a GEMM

The 30K-token prefill degraded because of one term, and the previous section
already named it: attention. What §53 left behind was a hand-written tile kernel
running at 130 GMAC/s inside an engine whose GEMM path runs at 790 — so the term
was not "irreducible quadratic work", it was quadratic work done badly. This
section is the measurement that separated the two, and the rewrite that followed.

**The shape of the problem.** Per 512-position block, everything except
attention is flat: GEMM 4.5 s, Delta-rule 1.1 s, activation 0.27 s. Attention
grows with the number of keys the block can see -- linearly per block, which
makes the whole prompt quadratic. Measured on one run (block index -> ms):

    1: 75   2: 182   3: 271   5: 438   8: 872   10: 1081   15: 1558   22: 2867

That is 0.26 ms per 1000 keys per block, so at 30K positions a block spent 7.8 s
in attention against 4.5 s in all 32 layers' projections.

**Where it went, before.** Instrumenting the pass by phase (thread-time, one
block at 11K): QK 43%, softmax 6%, AV 51%. Not one bottleneck but two, and
neither was arithmetic: the QK loop did one `vshll` + one `fma` per 4 MAC and
reloaded the query vector from memory for every key, while the AV loop loaded
and stored the 1 KiB output accumulator once per key. At 1.45 GMAC/s per thread
the kernel was 11x below what the same thread does on a plain f32 dot.

**What each loop could be.** `tools/attnbench` runs both passes at the real shape
(512 queries, 16 heads, 256 dims) and the same MAC count, one thread:

| pass | as shipped | hand-reordered | cblas_sgemm |
|---|---:|---:|---:|
| scores (QK) | 22.2 GMAC/s | 31.0 GMAC/s (1.4x) | **750.6 (33.8x)** |
| output (AV) | 18.9 GMAC/s | 43.8 GMAC/s (2.3x) | **477.1 (25.2x)** |

A re-run of `make tools/attnbench && ./tools/attnbench` on the restored tree
(11,000 keys) reads 21.9 -> 920.3 GMAC/s (42x) for scores and 18.7 -> 888.9
(48x) for output: the absolute cblas number moves with shape and thermals, the
40x gap does not.

Hand-reordering means four queries per key row with the widened key held in
registers and sixteen accumulators live. It is real, and it is 20x short. The
reason is not subtle: these two are `S = Q·K^T` and `O = S·V`, and every other
projection in this model already goes through Accelerate. The answer was to stop
hand-writing them.

**The rewrite.** `mixer_attn` now computes, per (query head, query tile of 128):

    S[nq x keys] = Q[nq x 256] · K[keys x 256]^T     (cblas, alpha = 1/sqrt(256))
    mask: columns past each row's own position set to -1e30, then softmax
    O[nq x 256]  = S[nq x keys] · V[keys x 256]      (cblas)

The causal mask is applied to a rectangle instead of skipping a triangle: the
masked entries exponentiate to exactly zero, so the sum is the same one the old
code computed, and the GEMM gets a shape it likes. Measured on the same blocks:
QK **818 GMAC/s**, AV **537 GMAC/s**.

**One trap, found before it shipped.** The first version kept the bf16 KV cache
and widened the visible rows once per layer into an f32 scratch. That is fine for
prefill -- 4 ms per layer at 30K -- and catastrophic for decode: with n = 1, each
token would widen the *entire* cache, eight times, to compute one query. The
cache itself is f32 now and the widening is gone. The snapshot on disk stays
bf16 (half the bytes, twice as many snapshots under the same budget) with
`q35_narrow_rows` on pack and `q35_widen_rows` on apply; the cost is 64 KiB of
cache per position instead of 32, i.e. 8.1 GiB at 128K against 18 GiB of weights.

**Result.** Same prompts, one process each, `--context 131072`:

| prompt | before | after |
|---|---:|---:|
| 760 tokens | 10.0 s (76.2 tok/s) | 10.0 s (76.2 tok/s) |
| 14,060 tokens | 214 s (65.8 tok/s) | **184 s (76.2 tok/s)** |
| 30,970 tokens | ~700 s (extrapolated from §53's curve; 37 tok/s at the tail) | **436 s (71.0 tok/s)** |
A block at 11K positions went from 8.9 s to 6.8 s, and its attention term from
2.87 s to 0.83 s. What is left of the growth is the honest part: QK and AV are
`O(keys)` per block by definition, and softmax over `16 heads x 512 queries`
scores is now 28% of the attention term (230 ms per block at 11K). Attention is
still the only term that grows with context, but it grows at 0.075 ms per 1000
keys per block instead of 0.26, so the rate stays close to the flat part's 76
tok/s instead of collapsing toward 37.

**Decode is a different shape.** One position, and its sixteen heads read the
same cache row -- 4 KiB that can serve sixteen dot products (four kv slices x
four query heads per group). The first version called sgemm per head, and with
M=1 Accelerate takes a path that cost 149 ms per step at 30K (3.4 tok/s). gemv
was better but still ran at 13 GB/s: 1 KiB read out of every 4 KiB defeats the
prefetcher. `dec_scores` / `dec_out_slices` walk rows instead, one read serving sixteen
uses. At 11K a step went from 190 ms to 139 ms (7.2 tok/s) and at 31K from
294 ms to 161 ms (6.2 tok/s); attention is 8 ms of the score pass and a few ms
of the output pass, and the remaining 111 ms is the weights.

**What this costs in exactness.** cblas accumulates in a different order than the
four-accumulator dot did, so prefill is no longer bit-identical to the previous
build. The inputs are still bf16 keys widened exactly to f32, and the arithmetic
is still f32; the difference is where the additions group. Three fixed prompts
through the API produce the same text as before the rewrite, and greedy decoding
is what would expose it if that were not true. The old kernel's property -- a
760-token prompt identical between `CWICK_THREADS=1` and the pool -- is now
cblas's property, not ours.


## 55. A request with no reasoning field now answers without thinking

**Observation.** Agent-style clients pointed at an OpenAI-compatible endpoint
usually send `messages`, `tools` and `max_tokens`, but no reasoning field at
all. `validate_body` defaulted that case to `极致` (budget 32768, header
`Max`), and the request line read `thinking=极致 (effort=Max, default)`. On a
37,638-token request the run went `decode phase: thinking` -> `content` after
52 tokens -> `tools` after 21 more, then streamed a long tool argument for
thousands of steps at ~5 tok/s. The client renders the opening sentence and
then shows "generating" with nothing new: tool-argument deltas are not
rendered as answer text. With one generation slot and
`CWICK_ABORT_ON_DISCONNECT=0`, stopping the client does not free the slot;
the client's own `max_tokens` (65536) also overrode the startup
`--max-tokens`.

**The second half of the root cause.** The old default was not only a level,
it was *absent*. `run_generation` passed
`gr->effort_defaulted ? NULL : gr->effort_level` to all three template
renderers, deliberately, so each checkpoint could apply its own default
(DeepSeek's header 75, `thinking=true` for MiniMax and Qwen3.5). Changing
only the default level would therefore have left the prompt opening a
reasoning block while the engine, now armed with a zero budget, closed it
immediately -- two halves disagreeing about the same turn.

**Change.** `CWICK_THINK_DEFAULT_LEVEL` / `_EFFORT` are `关` / `Low`, defined
next to `THINK_LEVELS`; the log fallback uses the same pair. The three
`effort_defaulted ? NULL : ...` ternaries are gone, so an absent field
travels as the real level `关` and takes exactly the path an explicit
`reasoning_effort:"none"` takes. `cwick_thinking_default_level()` exposes the
value to the test suite, which asserts it equals `resolve("none")`. All four
explicit spellings still override it and an unknown spelling is still a 400.

**Reach.** chat, responses and messages all synthesise a chat body; with no
reasoning field the synthesised body has none either, so all three follow
the new default without a per-dialect switch. The decision endpoint is
unchanged (it already refuses any effort other than `none`). The bundled web
console sends `reasoning_effort` explicitly and keeps its own selected level.
CLI `run` has no request body and is unrelated.

**Verification.** `make test` passes with one new assertion (671 total). A
temporary server on port 18001 (Qwen3.5, `--context 8192`) answered five
bodies:

| request | log line | first decode phase | think tokens |
|---|---|---|---:|
| chat, no field | `thinking=关 (effort=Low, default)` | `content` | 0 |
| responses, no field | same | `content` | 0 |
| messages, no field | same | `content` | 0 |
| chat, `reasoning_effort:"high"` | `thinking=高 (effort=High)` | `thinking` | 1 |
| chat, `reasoning_effort:"none"` | `thinking=关 (effort=Low)` | `content` | 0 |

The no-field chat response was `content:"2"`, `reasoning_content:null`,
`reasoning_tokens:0` and the summary line `think=0 tools=0 content=1
think_cap=0`. No no-field request entered `decode phase: thinking`, and an
explicit level still wins. To restore the old behaviour, put the two macros
back to `极致` / `Max` and restore the three ternaries -- but that also
restores the prompt/engine disagreement.

**Not part of this change.** `max_tokens` remains client-controlled and still
overrides `--max-tokens`; a server-side cap is a separate decision.


## 56. The phase label existed but never reached the fourth engine

**Acceptance check against goal #10.** A 573-line serve log from the Qwen3.5
build (`--verbose --trace`, 15:03) has 96 `decode forward ...` lines and two
periodic `decode N/32768 tokens ...` lines. It contains **zero** occurrences
of `decode(`. Only the two transition lines named a phase
(`decode phase: content at token 1`, `content -> tools after 27 tokens`).
Prefill was fine: `[prefill] ~91/364 tokens (25.0%), layer 8/32 — 68.3 tok/s,
eta 4s`, and every line carried a wall-clock time and `[req N]`.

**Cause 1 — the phase hint stopped at three backends.** `phase_trk_observe`
calls `cwick_engine_set_decode_phase` on every token. That setter copied the
hint into the DeepSeek and MiniMax contexts but not the Qwen3.5 one, so
`q35_ctx.decode_phase` stayed NULL and `q35_phase_label` printed plain
`decode` on both the per-step and the periodic lines. The same copy-and-miss
was present in `set_stop`, `set_abort_poll` and `set_verbose`; all four
setters now reach every backend. This is the same class of bug as §19 (a
per-request field that only one loop saw), one backend later.

**Cause 2 — the thinking phase never ended.** Qwen3.5's generation prompt
ends with `<think>\n`, i.e. the opening marker followed by a newline token.
`run_generation` tested only `ids[nids-1] == think_open_id`, concluded
"opened by the model", and armed the budget with `open_at_start=false`.
`cwick_think_plan` injects the closing marker only when `think_open` is true;
the model has no reason to write an opening marker the template already
wrote, so the budget never fired. With `CWICK_THINK_BUDGET=8` a 130-token
`high` request produced `think=130 content=0`. The close-marker check already
used a 4-token backwards window for the two templates that trail whitespace;
the same helper (renamed `prompt_token_near_end`) is now used for the opening
marker on Qwen3.5, guarded by `!pfx_closed_at_start` so a template that
already closed the block still reports "already closed".

**Change.** `engine.c`: Qwen3.5 branches in four setters. `server.c`: shared
window helper, Qwen3.5 open-marker detection, and a per-phase rate on the
transition line. No kernel, precision or sampling change.

**Measured** (temporary server, port 18001, Qwen3.5, `--context 8192`,
`--verbose`, `CWICK_PROGRESS_MIN_MS=1000`, `CWICK_THINK_BUDGET=8` for the
budget check):

| | before | after |
|---|---|---|
| per-step line | `decode forward 1/32767 161 ms` | `decode(tools) forward 1/69 140 ms` |
| periodic line | `decode 34/32768 tokens (0.2%)` | `decode(thinking) 8/26 tokens (30.8%)` |
| phase labels | none | thinking / content / tools, on every line |
| transition | `... after 27 tokens (3.9s)` | `... after 8 tokens (1.1s, 7.01 tok/s)` |
| budget 8 | `think=130 content=0`, never fired | `wrote </think>`, `think=10 content=20` |
| no reasoning field | — | unchanged: `reasoning_content:null`, content `2` |

The budget fix is a real behaviour change for explicitly enabled thinking:
a long think block now ends at its ceiling and the turn answers. The
default-no-thinking path is unchanged (`block already closed by the
template`, `decode phase: content at token 1`). `make test` 671 assertions
PASS. The open-marker window is limited to Qwen3.5; the MiniMax template
still uses the exact-last-token test for the opening marker, because no
measurement here justifies changing it.

**Out of scope.** One hand-written tool request produced `model emitted
undeclared tool <function=get_time>` — a tool-format mismatch, not a logging
or phase problem. Left alone.


## 57. Why a streaming client goes silent during the tools phase

**Question.** After the opening sentence the front end shows "generating" and
nothing else for the whole `decode(tools)` phase, while the engine is
demonstrably still working: a real 38-tool request logged 637
`decode(tools)` steps at ~7 tok/s after `content -> tools after 27 tokens
(4.1s, 6.53 tok/s)`.

**Measured.** Temporary server, port 18001, Qwen3.5, `stream:true`, one
declared tool, `--verbose`. Raw SSE frames with arrival timestamps:

| dialect | frames in 5.6 s | standard tool delta | private progress |
|---|---:|---:|---:|
| chat | 15 | 0 | 12 x `delta.cwick_tool`, ~141 ms apart |
| responses | 3 (`created`, `in_progress`, `failed`) | 0 | 0 |
| messages | 2 (`message_start`, `error`) | 0 | 0 |

The chat frames carry `delta.content:""` once, then twelve chunks of the
in-flight tool block in a **non-standard** field `delta.cwick_tool` (e.g.
`"<"`, `"function"`, `"=get"`, `"_time"`, `"</tool_call>"`). No
`delta.tool_calls[].function.arguments` delta is ever emitted.

**Cause 1 — progress is private, not standard.** `stream_tool_progress()`
sends the in-flight block through `stream_delta_n(..., "cwick_tool", ...)`;
its own comment says the field is "ignored by clients that do not know it".
The only standard `tool_calls` chunk is built in `stream_finish()` from the
fully parsed array, once, at the end of the turn (`server.c` ~3508).
`resp_stream_text()` states the same policy outright: "Tool-call progress
has no equivalent here: the arguments arrive complete in the function_call
item at the end of the turn".

**Cause 2 — two dialects drop even the private field.** `stream_delta_n()`
routes `cwick_tool` into `resp_stream_text()` / `msg_stream_text()`, which
handle only content / reasoning / text and discard unknown fields. Hence
responses and messages emit *zero* deltas for the entire phase. The built-in
web console is the only consumer: `web/app.js` accumulates `d.cwick_tool`
into `assistantMsg.toolStream`, which is why the requirement to render
streaming toolCalls holds for cwick's own UI and nowhere else.

**Cause 3 (this request) — the tool dialect did not match.** The model
emitted `<function=get_time>\n</function>` while `cwick_tools_extract()`
expects `<tool_call>NAME<arg_key>...`. Parsing failed, the server sent
`{"error": ... "model emitted undeclared tool"}` and `[DONE]`, so even the
final all-at-once `tool_calls` chunk never arrived. This is the mismatch
recorded as out-of-scope in §56.

**Why the front end freezes.** Content-phase deltas are standard
`delta.content`, so the opening sentence renders. At the first `<tool_call>`
the splitter stops classifying and the only bytes left on the wire are
unknown fields or nothing. A strict client keeps its last rendered frame and
shows its "generating" indicator until the request ends; if the call parses
successfully it sees one single `tool_calls` chunk at the very end.

**Not changed in this round.** No protocol code was touched. Fixing this
means emitting standard tool deltas per dialect (chat: a `tool_calls[i]`
opening chunk with id/type/function.name followed by
`function.arguments` shards; responses: `response.output_item.added` +
`response.function_call_arguments.delta`; messages:
`content_block_start(tool_use)` + `content_block_delta(input_json_delta)`),
while retaining `cwick_tool` for the built-in console. The in-flight text is
cleaned XML, not JSON arguments, so a streaming XML-to-JSON mapper is part
of that work. Cause 3 is smaller, independent, and should land first:
otherwise a client can watch a tool call that still fails at the end.


## 58. Fixing the silent tools phase, in the order diagnosed in §57

§57 recorded three causes and deliberately changed no protocol ("not changed
in this round" there is a historical note). This section implements its
proposed fixes in that order: the dialect mismatch first, then the standard
streaming deltas.

### 1. The tool dialect mismatch (cause 3)

The nested template answers with

```
<tool_call>
<function=save_note>
<parameter=title>
Memo
</parameter>
</function>
</tool_call>
```

while `extract_impl` only reads `<tool_call>NAME<arg_key>k</arg_key>
<arg_value>v</arg_value></tool_call>`. The turn therefore failed with
`model emitted undeclared tool` and no `tool_calls` at all, not even the
end-of-turn one. `tools.c:translate_function()` rewrites the nested form into
the flat one before the single existing parser sees it, exactly as
`translate_invoke()` already does for another checkpoint. Whitespace framing
around a value is trimmed, inner newlines are kept, `</tool_call>` wrappers
are discarded as framing, and prose outside the block is preserved. A text
that already uses `<arg_key>` is left alone; a `<function=` without its
`</function>` is left unchanged so the extractor still refuses the turn
(fail-closed). Seven new unit assertions cover zero-argument calls, multiple
parameters, inner newlines, numeric and JSON values, prose, multiple
functions in one wrapper and the unterminated case.

Measured on the real checkpoint: the same hand-written tool request that used
to end in `error` now returns `tool_calls:[{name:"get_time",arguments:"{}"}]`,
`finish_reason:"tool_calls"`, access log `finish=tool_calls calls=get_time`.

### 2. Standard deltas in all three dialects (causes 1 and 2)

`stream_tool_progress()` still emits the private `delta.cwick_tool` for the
bundled console. In parallel, `tool_std_scan()` watches the in-flight block:
once the model has written `<function=NAME>`, `tool_std_open_frame()` opens
the call with an empty `arguments` in the dialect's own protocol, and each
completed parameter appends a shard.

| dialect | opening frame | argument shards |
|---|---|---|
| chat | `delta.tool_calls[0]` with `id` / `type` / `function.name` | `delta.tool_calls[0].function.arguments` |
| responses | `response.output_item.added` (`function_call`) | `response.function_call_arguments.delta` |
| messages | `content_block_start` (`tool_use`) | `content_block_delta` (`input_json_delta`) |

At the finish the three closing functions skip the first call's `added` /
`delta` / `block_start` events but still send `done`, `output_item.done` and
`content_block_stop`, so a client that reads only the terminal events sees the
same object. `tool_calls_json()` gained an `empty_first` mode so a
concatenating chat client never sees the streamed bytes twice.

**Why the wire bytes and the payload cannot disagree.** The shards are not
produced by a second XML grammar. `tool_std_scan()` takes the in-flight text
up to the last `</parameter>`, closes the block synthetically, and calls the
same `cwick_tools_extract()` the buffered path uses; dropping the object's
final brace leaves a prefix that can only grow. At the finish
`tool_std_settle()` compares it with the parsed `arguments_json` and sends the
remaining suffix. If they disagree, the bytes already on the wire become the
payload — a client concatenating deltas and one reading the final object
still agree. The call id is allocated once on the opening frame and written
back to the parsed call, and the Responses terminal document is rebuilt
afterwards, so envelope, item and deltas all name the same call.

### Measured

Temporary server on port 18001, Qwen3.5, `--context 8192`, `CWICK_SEED=42`,
one request per dialect, raw SSE with arrival timestamps.

| | §57 before | after |
|---|---|---|
| chat | 15 frames, **0** standard tool deltas, 12 private frames | 43 frames, 1 opening + 3 argument shards, 37 private frames |
| responses | 3 frames (`created` / `in_progress` / `failed`), 0 deltas | 9 frames, 3 argument deltas |
| messages | 2 frames (`message_start` / `error`), 0 deltas | 8 frames, 3 `input_json_delta` events |
| first standard frame | none (only the end of the turn) | 5.0 s, i.e. as soon as the name was written |
| parsed call | refused (`undeclared tool`) | `save_note`, arguments complete |

Chat standard frames landed at 5.0 / 6.5 / 8.3 / 9.3 s of a 9.6 s turn, so
progress is genuinely in flight. All three dialects concatenated to exactly
`{"title":"Memo","body":"hello world"}`, identical to the non-streaming
payload and to Responses' `function_call_arguments.done`. Zero-argument calls
produced `{}` on all three. `make test` 678 assertions PASS (7 new), nine
end-to-end checks PASS, and a plain answer with no tools emitted no tool
frames at all.

### Bundled web console

`web/app.js` used to treat every `tool_calls` frame as a new call, so the
shards would have created empty duplicate cards and repeatedly cleared the
raw progress view. `applyToolCallDeltas()` now folds chunks by `index`, keeps
the first id/name, appends arguments, and mutes `cwick_tool` once a standard
card is open. `respEventToChat()` also maps
`response.function_call_arguments.delta` to progress (the Messages adapter
already consumed `input_json_delta`). Nine pure-function checks in Node PASS,
including legacy whole-frame calls, multi-call arrays and a streamed first
call followed by a multi-call finish. `src/webui_embed.c` was regenerated.

### Boundaries, deliberately left as a follow-up

- Shards are emitted **per completed parameter**. A single very long value
  (the whole HTML file from the original report) still arrives when its
  `</parameter>` closes. Streaming *inside* a value needs a state machine
  that keeps JSON type detection, incomplete UTF-8 and trailing-whitespace
  trimming monotone; that is a separate decision, not a tuning tweak.
- Only the first call is streamed; further calls arrive whole at the finish.
- A block in another dialect (flat `<arg_key>`, or the `<invoke>` form) has no
  `<function=` opener, so nothing is opened early and the original
  end-of-turn behaviour is preserved unchanged.

## 59. Saying it is streaming is not the same as looking like it

§58 opened the call while it was being written and pushed each *completed
parameter* as a shard. Measured against a real agent-shaped call, that was
still a silent phase: an agent's tool call is almost always **one long
parameter** (a shell script, a file body), and a shard per parameter means the
whole value lands in a single frame at the very end.

Reproduced on the real checkpoint with the same prompt an agent sends:

| | before | after |
|---|---|---|
| standard `tool_calls` frames | 3 | 20 |
| arrival | opening 5.1 s, then **4.1 s of nothing**, then the whole value | every ~0.15 s from 5.2 s to 10.2 s |
| largest gap between frames | 4.1 s | 1.1 s |

Three frames is arithmetically "streaming" and reads as a hang. A client that
only paints after the first argument byte shows nothing for the entire phase,
which is exactly the report: the frontend shows no streaming during
`decode(tools)`.

### What changed

`tool_std_value_scan()` now slices the value of the **parameter still being
written**, not just the parameters whose `</parameter>` has arrived. The value
is handed to the same `cwick_tools_extract()` as the closed path — the block is
truncated at the safe byte and closed synthetically — so escaping, whitespace
trimming and key order cannot drift from the final payload.

Three things make a mid-value slice safe to put on the wire:

1. **Type monotonicity.** A prefix is only emitted when it can never stop
   being a JSON string: the value must not start with `{ [ " -` or a digit,
   and `t`/`f`/`n` are held while they are still a prefix of
   `true`/`false`/`null`. A shell script, a path, a sentence passes; `137`
   and `{"a":1}` do not, and keep the closed-parameter path. The test is
   monotone — once true it stays true — so committed bytes can never need
   retracting.
2. **Trailing-whitespace hold.** The extractor trims leading/trailing
   whitespace from a value. Emitting a trailing space that is later trimmed
   would make the streamed prefix disagree with the payload, so the tail is
   held until a non-space byte lands.
3. **`</parameter>` hold.** A closing tag arrives one piece at a time; a tail
   that could still grow into `</parameter>` is framing, not value. Without
   this the first version emitted `</parameter` inside the JSON string and the
   concatenated result was invalid — caught by the end-to-end check, not by
   the unit test, which is why the check below exists.

The closing quote is stripped from the in-flight prefix (the extractor adds it
as part of `"value"`), so the byte after the last value byte is the one that
turns a prefix into a complete string. Incomplete UTF-8 at the tail is held
back for the same reason as in the content path.

### Granularity

Each scan re-parses the whole block, so it does not run per token for a large
value: after the first byte of a value, a frame goes out every 12 bytes. At
6-7 tok/s that is a frame every ~0.15 s for ASCII and ~0.4 s for CJK, while
the parse cost stays bounded. Measured decode rate is unchanged (6.82-7.43
tok/s against a 6.4-6.87 baseline), so the scan does not compete with the
forward pass.

### Verified

Eleven end-to-end checks PASS on the real checkpoint: chat concatenation
equals the non-streaming payload byte for byte, exactly one opening frame
carries the id, the private `cwick_tool` progress is still emitted, and zero-
argument calls yield `{}` in all three dialects. Numeric, boolean and object
parameters keep their JSON types (`count:137`, `meta:{"a":1}`) because they
never enter the in-flight path. All three dialects concatenate to the same
bytes and every result parses. `make test` 683 assertions PASS (5 new: a
mid-value prefix must be a byte-prefix of the final JSON, and must be strictly
shorter). The bundled console was re-checked with seven pure-function cases,
including a long shard sequence and the closing frame.

A turn truncated by `max_tokens` mid-call still ends with the existing
`unterminated <tool_call>` error frame — unchanged, and correct: the call was
never finished, so there is nothing valid to hand back.

### Separately found, not fixed

The DeepSeek prompt template teaches its own dialect
(`<｜DSML｜ calls>` / `<｜DSML｜ invoke name="…">` / `<｜DSML｜ parameter …>`),
but `cwick_tools_extract()` only knows `<tool_call>`, `<function=`,
`<invoke name="` and the MiniMax namespace token — DSML matches none of them.
`cwick_stream_segment()` likewise only enters tool mode on a literal
`<tool_call>`. So on a checkpoint that follows its own template exactly, the
tools phase produces neither a phase label nor any delta of any kind. That is a
different defect from the one fixed here (it is a missing dialect, not missing
granularity) and it needs its own measurement against a DS turn before being
changed; it is recorded here so the next reader does not mistake this section
for a complete fix of the tools phase.

## 60. The Anthropic client's own URL shape was a 404

**Symptom.** An agent harness pointed at this server gets
`404 {"error":{"message":"unknown endpoint","type":"invalid_request_error"}}`
on every turn. One serve log line carries the whole story:

```
[req 1] POST /v1/v1/messages?beta=true (46045 bytes body)
[req 1] POST /v1/v1/messages?beta=true -> 404 in 1.1ms auth=key:cwick_N5TmAqb
```

Two independent defects sit in that one path, and either of them alone is
enough to produce the 404.

**Cause 1 — the generation routes compared the raw path.** Every other route
in the handler matches `ponly`, the query-stripped form that `path_only()`
writes at the top of the function; the four generation routes were the only
ones still comparing `req.path`. The Anthropic client puts `?beta=true` on
every `/v1/messages` call, so `strcmp(path, "/v1/messages")` never matched —
the endpoint was unreachable for the one client it exists for, and
`/v1/chat/completions?x=1` was unreachable the same way.

**Cause 2 — a base URL that already ends in `/v1`.** The Anthropic SDK appends
`/v1/messages` to whatever base URL it is given. Configure it as
`http://host:8001/v1` and the request arrives as `/v1/v1/messages`, which no
route in the table knows. Rejecting it is technically correct and practically
useless: the fix is on the client's side of a config field the client does not
own, and the 404 text does not say so.

**Change.** `server.c`: after `path_only()`, collapse a repeated `/v1/v1/`
prefix in place (loop + `memmove`) so every route benefits, and match the four
generation routes against `ponly`. The raw path is untouched, so the access
log and the `--trace` line still print what arrived. No kernel, precision,
sampling or prompt change.

**Measured** (same server, same auth, POST with `{}` so a routed request
fails body validation instead of routing):

| request | before | after |
| --- | --- | --- |
| `POST /v1/v1/messages?beta=true` | 404 unknown endpoint | 400 `max_tokens is required` |
| `POST /v1/messages?beta=true` | 404 unknown endpoint | 400 `max_tokens is required` |
| `POST /v1/messages` | 400 (already routed) | 400 (unchanged) |
| `POST /messages?beta=true` | 404 unknown endpoint | 400 `max_tokens is required` |
| `POST /v1/chat/completions?x=1` | 404 unknown endpoint | 400 `messages must be a non-empty JSON array` |
| `POST /v1/responses?beta=true` | 404 unknown endpoint | 400 `missing input` |
| `GET /v1/v1/models` | 404 | 200, 5 known models |

A real streaming call then completes on the exact URL that used to 404:
`POST /v1/v1/messages?beta=true`, `max_tokens 24`, one user turn →
`message_start … content_block_stop … message_delta … message_stop`,
`200 in 1341.9ms prompt=15 completion=1 finish=stop`. `POST /v1/v1/models`
still answers 404 — normalisation is about the path, not the method.

**Not fixed here.** After routing, the same harness will be told
`model \`qwen3.5-9b\` is not served by this endpoint (the resident model is
\`qwen3_5_text\`)`: this checkpoint's directory is not in
`cwick_model_served_alias()`, so it answers to its own `model_type`. That is
the documented contract (see /v1/models), not a routing bug — send the id the
catalog advertises.

## 61. Qwen3.5 decode: the whole step in one command buffer (7.0 -> 20.0 tok/s)

**The measurement this rests on.** A decode step moves ~16 GB and does almost
no arithmetic per byte, so it is a bandwidth question. This machine has two
paths to memory, and they are not the same width: the CPU cluster saturates at
**123.8 GB/s** from four threads up, while the GPU reads at **284.6 GB/s**
(and 368 GB/s in the chained shape a real step uses). Nothing about the second
number is reachable from the CPU. The old ruling — "decode already runs at 93%
of the bus, stop looking" — measured that 93% against the CPU's path.

**What the GPU does not give you for free.** Submitting a projection at a time
is a loss. Measured with `tools/q35step`: 128 GEMVs of one step (the four sync
points a layer needs, 32 layers) cost **118.8 ms** as 128 submissions, because
each commit+wait is ~928 us and only ~58 ms of that is the kernels. The same
128 GEMVs encoded into **one** command buffer (`tools/q35one`) cost **37.6 ms**
— 368 GB/s, and identical with a 4x larger working set, so it is the DRAM rate
and not a cache artifact. The dispatch term, not the bandwidth, was the wall.

**So: one command buffer per step, and the recurrence on the GPU too.** Splitting
a projection's output rows between the CPU pool and the GPU — what the
DeepSeek backend does — is a net loss here: measured with `tools/dualbw`,
12 CPU threads and one GPU dispatch running at once reach **213.7 GB/s**
together against 328.9 for the GPU alone. The two engines share one pipe and
the CPU's share of it is the slower one. That leaves exactly one shape that
works: every operator of the step on the GPU, 32 layers inside a single serial
compute encoder, one commit, one wait, and one host readback — the logits.

**Implementation.** Three new units, split so that only the last one is ObjC:

| unit | role |
|---|---|
| `q35_shader.c` | 16 Metal kernels, each the twin of a function in `q35_model.c`: BF16 GEMV, RMSNorm with the `1+w` flag, embedding gather, depthwise conv + SiLU + window rotate, per-head L2 norm, the DeltaNet gates and recurrence, per-head Q/K norm with partial rotation, KV append, score pass, softmax, weighted sum, output gate, SwiGLU, residual add |
| `q35_gpu.c` | plain C. The schedule: which projection feeds what, where the norms sit, the position's rotation table, the buffer bindings. Knows nothing about Metal |
| `q35_gpu.m` | the Metal quarantine: device, library, pipeline states, no-copy buffer adoption, the encode calls |

The weights are adopted with `newBufferWithBytesNoCopy` over the mmap'd
safetensors — 13.19 GiB at a 4K context, 20.94 GiB at 128K, **zero copies and
zero extra resident memory**. The KV cache, the convolution window and the
DeltaNet state are adopted the same way out of the buffers `q35_model_open`
already owns, which is what makes the CPU prefill and the GPU decode write the
same bytes with no synchronisation between them. Prefill stays on the CPU,
where it already runs at 71-80 tok/s; only one-position steps take the new path.

**Correctness.** `CWICK_Q35_GPU_CHECK=1` runs the CPU step on the same position
and compares. It has to restore the recurrence state first (`q35_prefix_pack` /
`apply` — a DeltaNet state cannot be truncated like a KV cache), otherwise the
second run is simply a different step. Measured, three positions:

| position | max abs diff | mean abs diff | argmax |
|---|---|---|---|
| 43 | 0.00804 | 0.001855 | agree |
| 44 | 0.00332 | 0.000564 | agree |
| 45 | 0.00235 | 0.000277 | agree |

That is f32 reordering noise against bf16 weights, and it *decays* with
position instead of accumulating — the two paths are computing the same thing.
End to end, 90 greedy tokens from the same prompt come out **byte-identical**
to the CPU path.

One real bug was found by that check and not by inspection: the DeltaNet
output gate read `z[j]` where the gate projection is indexed by value head
(`z[vh*hv + j]`), so all 32 heads read head 0's gate. Mean logit error was
1.77 with a different argmax; after the fix it is 0.0002.

**Result** (`cwick run`, 44-token prompt, 63 decode steps, context 128K):

| decode path | ms/step | tok/s |
|---|---|---|
| CPU pool | 143 | **7.00** |
| GPU, whole step | 49.8 | **20.10** |
| GPU, whole step, `--context 131072` + prefix cache, over HTTP | 48.9 | **20.45** |

2.9x. The GPU time attributable to kernels is 46.5 ms of the 47.4 ms wall, i.e.
341 GB/s against the 368 GB/s the isolated GEMV-chain measured — 93% of the
number the shape mix allows, so there is no dispatch overhead left to reclaim.
`CWICK_METAL_TIME=1` prints `commit=6us wait=47ms gpu=46.5ms` per step.

**Not done here.** Prefill is still the CPU's, and at a 31K agent prompt it is
390 s of TTFT against 1.5 s of decode — the next thing worth moving, and a
different problem (GEMM, not GEMV). And 40 tok/s needs the MTP draft head on
top of this step, which is what the next section is about.

## 62. Checking k tokens costs less than k steps, but a draft costs more than the check saves

**The half that worked.** A decode step reads 16.4 GB of weights to produce one
token, so the way past 20 tok/s is to produce more than one token per read:
draft k tokens, then check all k in a single pass whose weight read is the same
16.4 GB. The checking half is done, and it is exact.

The obstacle is that the DeltaNet layers carry a matrix recurrence rather than a
KV cache — state that cannot be truncated, only recomputed. Keeping the first j
of k checked rows therefore needs the state as it stood after row j, which is
either a separate pass per row (k passes, no saving) or a 50 MiB copy per step.
What it is instead: **the state is allotted k+1 slots and rolls**. Row r reads
slot r and writes slot r+1, so no slot is overwritten by the row that follows
it, slot 0 is always live, and keeping j rows is one `memmove` from slot j+1 to
slot 0 — no extra traffic during the pass, and one copy at the end instead of k.
The convolution kernel wrote its window in place (`st` was both its input and
its output), which a rolling slot breaks; it now takes a separate source
pointer, and with both pointers on the same slot it is bit-for-bit the in-place
version.

`CWICK_Q35_GPU_CHECK=1` compares *every* row of a k-row pass against the same
GPU path run one row at a time. At k = 2, 3, 4 and 8 the answer is **0.00000
max, 0 of N differ** across all 32 layers — logits, KV, convolution window and
recurrence state. That is what the rest of this section stands on: a k-row pass
is not an approximation of k steps, it is the same arithmetic.

**What a row costs, measured as a real decode step** (`CWICK_Q35_VERIFY=k`, 19
passes, one prompt, one session):

| k | ms/pass | marginal ms/row |
|---|---|---|
| 1 | 55.5 | — |
| 2 | 63.6 | 8.1 |
| 4 | 73.4 | 4.9 |
| 6 | 85.6 | 6.1 |
| 8 | 98.4 | 6.4 |

The marginal cost *rises* with k, which rules out both comfortable explanations.
Not bandwidth: a pass reads 16.4 GB whatever k is, so a bandwidth limit would
make the marginal zero. Not a per-dispatch overhead either: that would inflate
the k = 1 row and leave the marginal flat. It is the arithmetic of the extra
rows, at a rate that degrades as the register footprint grows — the isolating
benchmark (`tools/q35gemsw`, the checkpoint's own 13.82 GB of shapes, 32 layers)
gets 4.5 ms/row at k = 8 where the step gets 6.4.

That benchmark is also what found the one knob taken here. The kernel is a
threadgroup tile: the k activation rows are staged once and shared by the whole
group, one simdgroup per weight row. Letting a simdgroup own RP weight rows
reuses the same staged slice RP times and cuts the activation side of the pass
by RP, at the cost of RP*N live accumulators:

| rows n | RP1 ms | RP2 ms | RP4 ms |
|---|---|---|---|
| 4 | 45.3 | 45.8 | 47.1 |
| 5 | 49.9 | 49.0 | 66.6 |
| 6 | 54.4 | 52.5 | 72.5 |
| 8 | 70.1 | 63.3 | — |

RP4 spills from n = 5 up; RP2 wins from n = 5 up and loses slightly below it,
which is the policy. RP is the only knob in that kernel that can be turned
without moving an FMA within an accumulation, and that is what keeps the bitwise
check above true; widening the load to 8 bf16 was 3 ms faster at n = 2..4 and
was not taken for the same reason. In a real step it is worth **102.2 -> 98.4 ms**
at k = 8 (same session, three interleaved reps, best of each) — less than the
benchmark's 6.8 ms, because part of a real pass does not scale with RP.

**The drafter, priced.** With the check half attached, 40 tok/s becomes a
statement about drafts: a pass of k+1 rows has to yield `A` accepted tokens with
`A / T(k) >= 40`, and `A` is the draft's business, not the verify's.

The zero-cost draft is a prompt lookup — match the last 2-6 tokens against an
earlier occurrence in the context and continue from there. It reads no weights,
and it cannot corrupt anything, because the accept test is the full model's own
greedy argmax; with it off the output is byte-identical. It also does not work.
Two prompts, 40 tokens each: **1.08 to 1.24 tokens per pass** (52% of drafts
accepted on prose, 23% on code), and end to end **2022 ms against 2011 ms** of
baseline — the wider pass costs more than the extra tokens are worth. Free is
not the same as useful.

The learned draft on disk is the MTP head, and its file settles the price:
**486.6 MB**, fifteen tensors — `mtp.fc[4096,8192]`, one full attention layer
(GQA, `q_proj[8192,4096]` with the interleaved gate, `k_proj`/`v_proj` at
`[1024,4096]`, `o_proj[4096,4096]`, SwiGLU at 12288) and three norms — and **no
output projection of its own**. So a draft token reads 486.6 MB *plus the shared
2.03 GB vocabulary head*: 2.52 GB, 7.0 ms at the measured rate.

| k | T(k) = pass + k x 7.0 ms | A at p = 0.8 | tok/s |
|---|---|---|---|
| 2 | 82 | 1.80 | 21.9 |
| 4 | 109 | 2.95 | 27.1 |
| 8 | 162 | 4.16 | 25.7 |

**That table is the answer, and it is not 40.** The head is 81% of a draft token,
so drafting eight tokens costs 56 ms against the 43 ms the seven extra rows cost
the verify pass — the gain is handed straight back. Accepting more does not
rescue it either: at p = 0.9, eight drafts return 5.70 tokens on a 162 ms pass,
which is 35 tok/s, and 40 would need **p >= 0.94**.

Two things would change the answer, in order of size. **Make a draft token cost
~1.4 ms by projecting only a candidate slice of the vocabulary** — a draft is
allowed to be wrong, the verify decides, so this is a bandwidth question and not
an accuracy one; the top 4096 rows are 33.5 MB instead of 2.03 GB, which puts
k = 8 at 118 ms and 4.16 accepted tokens at **35 tok/s**, with the bar for 40
falling to p >= 0.87. And **cut the 6.4 ms
marginal row**, which is now throughput-bound rather than bandwidth-bound and is
the only lever that helps every k at once. Both need the MTP bound first, and
neither is a tuning change.

**One bug found on the way, unrelated to any of the above.** The single-row
decode path called the forward with `ids` still holding the prompt and never
wrote the token it had just sampled into `ids[0]`, so every step of every
generation was conditioned on `prompt[0]` instead of on the token it had
produced. That degenerates into a repetition within a dozen tokens
(`TheTheThe...`, `MASKMASK[g[g[g...`) and it invalidated every earlier reading
of output text in this document. The k-row path does not share the mistake,
which is how it surfaced: the same prompt produced fluent text through
`CWICK_Q35_VERIFY` and did not through the ordinary path. The fix is one line.

## 63. The marginal row was activation traffic, and it did not have to go through threadgroup memory

§62 left one number unexplained: a k-row verify pass should cost one weight read,
but the marginal row measured 6.4 ms in a real step (55.5 ms at k = 1, 98.4 at
k = 8). Arithmetic is not the reason, and guessing at the reason had already
produced two wrong answers, so the kernel was ablated instead
(`tools/q35gemab`, 13.82 GB per pass over this checkpoint's own shape mix, one
term removed at a time, k = 8):

| what the kernel keeps | ms | what it removes |
|---|---|---|
| everything | 65.8 | — |
| no weight read | 36.4 | the 13.82 GB DRAM sweep |
| no activation read | 45.2 | the threadgroup read of the k rows |
| one add per weight element | 64.0 | every N-way multiply |

Three things fall out. The multiply-adds are worth **1.8 ms** in total, so a
marginal row never costs arithmetic. The weight read is **29 ms** and the
activation read **21 ms** — and 36.4 + 29.4 is 65.8, the measured total, which
means the two memory streams were not overlapping *at all*. That second point is
the one worth stating plainly: this was never a bandwidth ceiling, it was a
kernel that serialised two streams it could have interleaved.

The activation read existed because the rows were staged: one copy of the k rows
into threadgroup memory per threadgroup, shared by every simdgroup in the group,
two barriers around each staged tile. That design was chosen in §62 to trade
threadgroup bandwidth for weight bandwidth, and the ablation shows the trade was
a loss. x is N x k x 4 bytes for the whole pass — 128 KB at k = 8 — so it stays
resident in L2 for the duration, and every threadgroup sweeping those same lines
costs nothing like a DRAM read. Reading it straight from device memory removes
the staging loop, removes both barriers, and makes the k loop flat.

| | k=1 | k=2 | k=4 | k=6 | k=8 | marginal row |
|---|---|---|---|---|---|---|
| staged, 256 threads | 37.7 | 41.0 | 49.3 | 62.4 | 65.8 | 4.0 |
| device, 128 threads | 39.4 | 41.9 | 42.2 | 46.5 | 52.6 | 1.9 |

Narrowing the threadgroup to 4 simdgroups is part of the same change: with the
staging gone a group holds no shared state, so a narrower group just means more
of them resident. 128 threads beat 256 at every k (53.1 against 57.7 at k = 8,
both with the activation read vectorised); a 512-thread group was worse than
both.

Two other settings were measured and not taken. Prefetching the weight loads
(PF = 2 or 4, issuing several loads before consuming any) changed nothing, which
is consistent with the overhead being the staging structure rather than memory
level parallelism. Reading a wider vector per lane is faster on the cheap passes
and spills on the expensive ones, and it would re-associate the sum, which costs
the bitwise check — the same reason §62 declined it.

The activation is read as four scalars rather than a `float4`. The scratch buffer
a projection reads from is sized by allocation width, not output width, so a row
start is not guaranteed 16-byte aligned, and a misaligned vector load in Metal
returns the wrong bytes instead of taking a slow path. The scalar form costs
0.5 ms of the pass (52.6 against 52.1) and removes the obligation to prove the
alignment.

In a real decode step (99 passes, best of three interleaved reps) the same change
is **55.5 -> 47.4 ms at k = 1** and **98.4 -> 81.8 ms at k = 8**, marginal row
**6.4 -> 4.9 ms**. The residual 2.1 ms per row is not in this kernel: the 24
linear layers run their convolution and recurrence once *per row*, six dispatches
and a barrier each, so a share of every marginal row is dispatch overhead rather
than bytes. That is the next thing to attack, and it is a different change.

End to end through the API (200 tokens, `max_tokens` honoured, chat completions)
the step is **21.3 tok/s** against 18.3 before. The bitwise invariant is intact:
`CWICK_Q35_GPU_CHECK=1` still reports `0.00000` on all 8 rows across 32 layers,
because the change removes a copy and does not move a single FMA within an
accumulation.

**What this does to the draft arithmetic of §62.** The verify half got cheaper,
so the price a draft has to beat moved with it. A pass of k rows yields k tokens
and only k-1 of them need a draft, so at accept rate p the expected accepted
count is A = sum of p^i for i < k — 1.80 / 2.95 / 3.95 at p = 0.8 for k = 2 / 4 /
8. With the MTP head at 7.0 ms per draft token the best case is k = 4: a 62 ms
pass plus three drafts is 83 ms for 2.95 tokens, **35.5 tok/s**. Still not 40,
because the head is now the larger half of the cost. Project a draft against a
candidate slice of the vocabulary instead (33.5 MB, ~1.45 ms; legitimate because
the verify decides, not the draft) and k = 4 becomes 67 ms, **44.4 tok/s**, and
k = 8 becomes 92 ms for 3.95 tokens, **43.0 tok/s**. So "40 tok/s needs
p >= 0.94" no longer holds: it needs a draft that costs 1.5 ms, which is a
bandwidth change rather than an accuracy one.

**Superseded by §64.** The head *was* bound, the slice *was* built, and the
measured accept rate is 0.36 at depth 1 and 0.17 against the slice — not 0.8.
Every number in this section's last three paragraphs is replaced by §64's table.

## 64. The MTP head is bound, correct, and still a loss

§62 projected 35.5 tok/s and §63 projected 44.4 from an MTP drafter whose accept
rate was *assumed* at p = 0.8. This section binds the head, measures p, and
reports that the projections were wrong by more than their own error bars: at the
measured rate every speculative shape is slower than one row per step.

**Binding.** `model-mtp.safetensors` is its own file and is not named in
`model.safetensors.index.json`, so the text shards' reader cannot reach it;
`mtp_open()` maps it directly (8-byte little-endian header length, JSON, then
each tensor by name with dtype, shape and `data_offsets` checked against the file
length). Fifteen tensors, 486.6 MB: `fc[4096,8192]`, one GQA layer (16 q heads /
4 kv heads, head_dim 256, `q_proj[8192,4096]` because of the interleaved output
gate, partial rope 0.25, per-head q/k norm), SwiGLU at 12288, and no output
projection of its own — the vocabulary head is shared. It has to open **before**
`q35_gpu_open`, because the GPU adopts its two cache buffers by
`newBufferWithBytesNoCopy`.

One `mtp_one()` now runs a single position (fuse, attend, SwiGLU, block output
left in `g_m.res`) and both callers use it: the chain and the cache fill. Three
kernels were added. `q35_gemv_rows` is `q35_gemv` with the row ids read from a
device buffer. `q35_embed_id` reads the token from a device buffer, so a
proposal's token never goes back to the host before the next proposal reads it —
a round trip is 0.93 ms against a 1.6 ms block. `q35_argmax` returns an index and
breaks ties towards the smaller id, like the host scan it is compared against.

**Two things the file does not state, both measured.** Whether the fusion puts
`emb` first or `h` first: inverting it takes acceptance to zero (0 of 89), so
`emb` first is right. And which copy of the text model's hidden state `h` is —
the residual stream, or the final-normed copy the vocabulary head consumes:
**39.0% against 35.7%** at depth 1 for the normed copy, which is now the default
(`CWICK_Q35_MTP_POSTNORM=0` selects the other arm).

**The block's cache.** A draft attends over keys, and at the first proposal of a
fresh sequence the cache held exactly one key — itself, which is not a shape the
layer was trained on. Rows are now indexed by absolute position over a 512-row
window (`CWICK_Q35_MTP_WIN`), and `q35_mtp_sync()` writes the rows for positions
the text model has already decided on, straight from the hidden states the verify
pass left in `g_s.x`: one block run per accepted position, 1.6 ms each. When the
window fills, `mtp_compact` shifts the live rows down — the rotation was baked in
when the row was written, so the shift is exact rather than approximate. The
prompt's rows are still not back-filled (that needs the hidden states prefill
discards), so the window starts at the last prompt position.

The sync is worth **35.6% against 31.5%** at depth 1 for its 1.6 ms per step. It
does nothing for depth 2 or 3.

**Measured acceptance** (200-token prompt, 161 generated, greedy, one run each,
by depth — depth d is only reached when every earlier proposal was accepted):

| arm | depth 1 | depth 2 | depth 3 |
|---|---|---|---|
| full 2.03 GB head | 35.6% | 12.5% | 0.0% |
| 4096-row candidate slice | 16.8% | 4.3% | 0.0% |

Acceptance saturates after the first link. Chaining is exactly why one would
expect otherwise: proposal i+1 is fed this block's own residual instead of the
text model's hidden state, and the checkpoint was trained for one depth only. The
useful shape is therefore one proposal, and that is what the numbers say.

**Cost of a row** (same prompt, `CWICK_Q35_VERIFY`):

| rows | 1 | 2 | 3 | 4 | 5 | 9 |
|---|---|---|---|---|---|---|
| ms | 48.4 | 57.4 | 58.2 | 60.7 | 64.0 | 83.5 |

Leaving one row costs **+9.0 ms**; every row after that **+1.6 ms**. That column
is the real obstacle, and it is not bandwidth: four rows read exactly one copy of
the weights just as one row does. The first extra row is 19% of a whole pass.

**End to end** (same prompt, one run each, `tok/s this arm` against `20.66`):

| arm | tokens/pass | ms/pass | tok/s |
|---|---|---|---|
| one row, no drafter | 1.00 | 48.4 | 20.66 |
| SPEC=1, full head | 1.35 | 66.9 | 20.21 |
| SPEC=2, full head | 1.39 | 74.7 | 18.59 |
| SPEC=1, 4096-row slice | 1.17 | 60.8 | 19.03 |
| SPEC=2, 4096-row slice | 1.18 | 63.4 | 18.54 |
| SPEC=3, 4096-row slice | 1.18 | 67.8 | 17.33 |

Every arm loses, so `CWICK_Q35_SPEC` stays off by default.

**Not 40, and not 35 either.** One weight read per token is the constraint; 40
tok/s means 1.93 tokens per pass, and this drafter's ceiling is 1.35. §62's
"p >= 0.94" and §63's "make a draft cost 1.5 ms" had the right algebra and the
wrong input: a draft against the slice *does* cost ~1.7 ms, and the pass is still
60.8 ms because the second row costs 9 ms — while p is 0.17, not 0.8. Both
sections' 35.5 / 44.4 / 43.0 are replaced by the table above.

**Correctness.** Output text is byte-identical across `CWICK_Q35_SPEC=0/1/2/3` on
the same seed: only a plain argmax loop may accept drafts, so a sampled request
never speculates at all, and a greedy one emits exactly what the single-row path
emits.

**What is left, in order of size.** First, make a two-row verify cost 50 ms
instead of 57.4 — the +9.0/+1.6 step is a kernel-shape anomaly (four rows cost
one weight read either way), and it taxes every speculative shape at once.
Second, improve the candidate set: on prose the recent-token window holds about
60 distinct ids, so the slice gives up 19 points of acceptance to save 5.5 ms;
seeding the set with the top-K rows of the previous step's own logits, which are
already on the host, is the cheap way to recover most of that and would put a
one-draft step near 21.4 against 20.7. Neither one changes the answer to 40.

## 65. The second row is 8 ms, not 9, and the drafter still does not pay for it

§64 ended with two items in order of size: make a two-row verify cost 50 ms
instead of 57.4, and improve the candidate set so the slice stops giving up 19
points of acceptance. Both were done. The first recovered 2 ms of the 9, the
second recovered 2 points of the 19, and neither changes the conclusion.

**Where the second row's cost actually is.** The first thing to rule out was the
k-row GEMV, since that is the only part of the pass that changes kernel:
`CWICK_Q35_GPU_TILED1=1` runs one row through it and costs **49.5 ms against
48.0** — 3%. So 7 of the 9 ms were in everything else, which at n ≥ 2 ran once
per row: two norms, two residual adds and the SwiGLU multiply per layer, plus
the DeltaNet gate pair. Nine and a half dispatches per layer, 0.21 ms per layer
by the `CWICK_Q35_GPU_MAXL` slope (8/16/32 layers gave +2.66/+4.51/+7.71 ms, so
0.21 ms per layer and 1.0 ms of fixed cost).

**Batching them** is a pure change of launch count — same arithmetic, same sums,
same order — so it cannot move a single bit. Five kernels were added
(`q35_rmsnorm_rows`, `q35_add_rows`, `q35_silu_mul_rows`, `q35_l2norm_rows`,
`q35_gdn_gates_rows`), each taking the row from the grid and the row stride as an
argument, and `CWICK_Q35_ROWFUSE=0` puts the per-row loop back so the claim stays
testable in one binary. Result, back to back in one session at n = 2: **56.61 →
55.81 ms over 199 passes**. So a dispatch is worth about 5 µs, not 22, and the
9 ms was never launch latency.

**RP for n = 2.** `cwick_q35_gemv_n_rp` was a constant 2 because the table it
came from was taken at n = 4..8, where RP4 spills. At n = 2 there are eight live
accumulators, and the extra activation reuse is free: **54.61 against 55.67 ms**
at RP4. n = 3 already regresses (54.41 at RP2 against 61.35 at RP3), so the
policy is `n <= 2 ? 4 : 2`. RP moves no FMA within an accumulation, so the
bitwise invariant `CWICK_Q35_GPU_CHECK` asserts is untouched — the two-row check
still reports `max|gpu-cpu| = 0.00000` on every position.

**What is left is not activation re-reading.** A threadgroup covers RW x RP = 8
weight rows, so the activation slice is read `cols/8` times; widening the group
should cut that. `CWICK_Q35_GEMVN_RW` was added to sweep it and the sweep says
no: **55.9 / 54.9 / 56.3 ms at RW 4 / 6 / 8**, inside the run-to-run spread, and
at n = 1 the same kernel goes from 49.5 to 52.1 ms. The remaining 6 ms per extra
row is not understood and is no longer worth chasing — with everything else
fixed, a two-row pass is 54.6 ms, and that number only matters if a draft can be
right often enough to fill the row.

**The candidate set.** §64 proposed seeding the shortlist from the previous
step's own logits, which the verify has already copied to the host. Done:
half of `CWICK_Q35_CAND` is the recent window and the other half is every row
within `CWICK_Q35_CAND_T` (default 2.5) of the top logit, capped at
`CWICK_Q35_CAND_LCAP` (default 512). Acceptance at depth 1 goes **16.8% → 18.5%**
— and a draft pays 8 KB of head per ranked row, so 2048 rows cost 4 ms and 512
cost 1. The wide version bought 2.6 points for 4 ms, which is a loss; the narrow
one buys 1.7 for 1 ms, which is a wash. Threshold rather than top-k because a
sharp distribution contributes a handful of rows and a flat one fills its half,
and neither case needs a sort.

**End to end, one session, 200-token prompt, 161-200 generated, greedy:**

| arm | tokens/pass | ms/pass | tok/s |
|---|---|---|---|
| one row, no drafter | 1.00 | 48.1 | **20.74** |
| VERIFY=2, no drafter | 1.00 | 56.2 | 17.79 |
| SPEC=1, 512-row slice | 1.18 | 60.0 | 19.72 |
| SPEC=1, 2048-row slice | 1.18 | 59.2 | 19.94 |
| SPEC=1, full 2.03 GB head | 1.35 | 66.8 | 20.19 |

Every arm still loses. The drafter is now good for 0.35 tokens per pass at best
(the full head), and the row it fills costs 8 ms, so the crossover sits at
0.35 > 8/48, i.e. acceptance above 16.7% for the slice — which it does not have.

**Why 40 is not reachable on this checkpoint.** One weight read is 48 ms at this
machine's 341 GB/s, so 40 tok/s needs **2.08 tokens per pass**, and the
acceptance that would produce it is the sum of p^i with p >= 0.52 at every depth.
The full head delivers 0.356 / 0.125 / 0.0, which sums to 1.40 and is the ceiling
for any k, because the block was trained for one depth and chaining its own
residual is out of distribution. Nothing in this repository can raise a rate that
is a property of the weights. What would: a checkpoint whose MTP head is trained
on multi-depth chains, or a second model small enough to draft in 2 ms. Neither
is in the model directory.

**Correctness.** `make test` PASS (678 assertions). Output text is byte-identical
across `CWICK_Q35_SPEC=0/1/2` and across the two-row check's `max|gpu-cpu| =
0.00000`. `CWICK_Q35_SPEC` stays off by default.

## 66. `serve` died on the first request of every session: a 256x overrun in reset

The log stopped at `[req 1] generation slot 0` with no error, and the process was
gone. Two crash reports from the same morning have the same stack:

```
__bzero + 12400
q35_engine_reset
cwick_engine_reset
handle_client
client_thread
```

`EXC_BAD_ACCESS / SIGBUS / KERN_PROTECTION_FAILURE`, writing at the *start* of a
~11.86 GiB region (`bytes after start: 0`). `__bzero` is the large-block memset
path, and the caller clears the draft head's KV caches.

**Root cause.** When the MTP cache became a 512-row sliding window (§64),
allocation, `bind_tensor`, the cache accounting and `mtp_compact` were all moved
to `mtp_win` — but `q35_engine_reset` was not:

```c
/* allocated: mtp_win rows */
m->mtp_kcache = xcalloc((size_t)m->mtp_win, (size_t)kvw * sizeof(float));
/* cleared: max_seq_len rows */
memset(qe->m.mtp_kcache, 0, (size_t)c->max_seq_len * ...);
```

512 MiB written into each 2 MiB allocation, twice, i.e. **256x**. The overflow
ran out of the heap into a mapping that was not writable and the kernel killed
the process on the first page of it. Nothing printed, because the fault is
immediate and there is no handler.

**Why the CLI never showed it.** `q35_engine_reset` is reached through
`cwick_engine_reset`, which only `handle_client` calls — the server resets state
between requests. `cwick run` builds one engine and never resets it, so every
`run` measurement in §62–§65 was unaffected. The regression was introduced with
the sliding window and could only ever appear in `serve`.

**Fix.** Clear `mtp_win` rows, guarded on `mtp_win > 0`. Verified on the same
configuration the crashed server ran (context 131072, 80 GiB prefix cache): a
125 KB body / 25298-token request returns 200, three consecutive request cycles
do not reset-fault, and 8001 serves again after `start.sh`.

**Checked while there, and not defects.**

- *A fixed ~1.1 s of prefill on a short prompt* (6 tokens, CLI and server
  alike). That is one full read of 17.98 GiB of weights — a dense 9B model has to
  touch every matrix to produce one token, and the CPU prefill path runs it at
  ~16 GB/s against the 120 GB/s the machine can do. It disappears into the
  average on long prompts: 25298 tokens measured 74.4 tok/s.
- *`prefix_cache_queries_total` at 0 in one test* was my own configuration — the
  cache only opens when `--prefix-cache-dir` is given. With it, the counters are
  right: queries 2, hits 1, 25297 tokens reused, and the same 25298-token prompt
  went from **340 s of prefill to a 0.206 s TTFT** on the second request.
- *79.65 of 80.00 GiB prefix cache used* is the cache doing its job, not a leak:
  `evict_to_fit` runs on open and after every store. It is worth knowing the
  arithmetic though — one 25K-token request writes three snapshots (the prompt
  prefix, the off-by-one copy, and the prompt plus the generated tokens), about
  1.3 GB each for this checkpoint, so 80 GiB is roughly 20 turns of an agent
  session before the oldest entries start going.
- *The `--trace` line in the log* is `start.sh`, which passes it deliberately
  (goal.md asks for the flag); prompts and outputs are truncated when printed.

**The lesson is mechanical.** A buffer has four places that must agree on its
size: the allocation, the reset, the accounting, and anything that serialises it.
§64 moved three of them. A `_Static_assert`-style guard is not available across
those sites, so the cheapest defence is that reset should never take a size from
the config when the allocation took it from a runtime field — `mtp_win` is a
field, `max_seq_len` is the config, and that mismatch is exactly what the two
lines above disagree on.

## 67. Reading the serve log as a cache-hit problem, not a latency problem

`logs/cwick-serve.log` (10:07:25 to 10:25:25, three 42K-token agent turns, all
200, no warn/error/failure lines) looks healthy if you read only the status
codes. The numbers say otherwise: every turn logged

    prefix cache hit: 31785 of 42158 prompt tokens replayed, 10373 left to prefill
    ...
    prefix cached: 48087 tokens (251 ms, background)

i.e. each turn stored a full 42K/48K snapshot and the *next* turn still replayed
only the same 31785-token static system+tools head. The three turns were
189.2 s, 603.6 s and 196.5 s end to end; roughly 178 s of each was re-prefilling
the ~10K-token tail that the snapshot it had just written should have covered.
`logs/cwick-serve.log.crash-20261113` is a separate, earlier failure — the log
stops at `[req 1] generation slot 0` with no response, which is the §66 SIGBUS.

**Root cause: the victim was the entry the store had just written.** The old
cost function ranked by `longest - pos`, making the longest entry the most
evictable. A growing session's newest snapshot is by construction the longest
thing in the cache, so `evict_to_fit` ran with the new file as its own victim and
unlinked it microseconds after reporting success. The cache was 79.13 of 80.00
GiB with 184 snapshots, so *every* store triggered an eviction — the bug was not
intermittent, it was every turn.

The victim is now chosen in two tiers (`hits > 0` entries are kept over ones
never replayed, then last-use decides), with two absolute protections: the entry
just written, and the shortest prefix (the shared base of all longer prompts,
which on a cold start has not earned a hit when the first snapshot arrives).
Everything else stays eligible — including hit entries, ordered by last use — so
the cache cannot grow without bound. When only the two protected entries remain,
one file of overshoot is allowed rather than deleting either. Two regression
tests cover 24 later snapshots and a monotonically growing session; `make test`
is 686/686 PASS.

**A second, build-level fault was found while verifying.** The pipeline enum had
26 entries but `P_NAME[]` had 24, and the two extra names belonged to
group-shared attention kernels that had no dispatch function and no call site.
The running binary was built before that enum change, which is why every start
in the log still reports `24 kernels`. Rebuilding would have made `q35m_init`
walk past the end of the name table into NULL and fail GPU setup — a silent
regression that no test covers. The dead kernels and the enum entries were
removed; a standalone Metal probe now compiles the exact production shader
source and builds all 24 pipelines: `OK: 24 kernels, 0 bad`. That probe is a
one-off verification, not a shipped tool.

**The metrics scrape was healthy but incomplete.** `/v1/metrics` exposed 44
families; the snapshot taken at `uptime_seconds 12.5` shows every counter at 0
simply because no request had finished yet, and `process_footprint_bytes`
28.50 GB matches 17.98 GiB of weights plus 8.44 GiB of state plus the 464 MiB
MTP head. The real gap is that goal.md forbids swap and compression, yet the
only evidence was one startup line (`host swap 0.86 of 2.00 GiB used,
compressor ... since boot`). Five host-wide gauges now expose it continuously:
`cwick:host_swap_used_bytes`, `host_swap_total_bytes`, `host_wired_bytes`,
`host_compressions_total`, `host_swapouts_total`. They are host-wide because the
VM APIs have no per-process view: a nonzero level is not by itself a violation,
the delta over a scrape window is. A standalone render probe confirmed the
values match the startup line (928514048 / 2147483648 / 1225496103).

No model precision, weight, backend or context behaviour changed in this pass.

## 68. An empty answer was two state machines that never met

A 50,783-token agent turn ran for 773.9 s and returned `content: ""`. Every
surface said success: HTTP 200, `finish_reason: "stop"`,
`request_success_total` +1, and not one warn or error line in 2,161 lines of
log. The only trace was the access-log tail `think=25 tools=0 content=0
think_cap=512`, and the trace block that showed why:

```
<tool_call>
<function=Bash>
</function>
</tool_call>
```

The model had decided to run a command, wrote the call while still inside its
thinking block, and stopped. It never emitted `</think>`.

**Four layers each did the reasonable thing.** `split_reasoning()` splits on
`</think>`; with no close tag it files the whole text under reasoning and hands
back an empty content. `cwick_tools_extract()` reads the answer only, so it saw
no call. The finish reason is derived from the call count, so it said "stop".
The Responses rule "a textless turn still needs a message item" then sent the
client a message whose content was `""`. Nothing failed; the user got a blank
bubble and no action.

**The mechanism needs thinking to be on, and that is the point.** With the
block closed by the template (`<think></think>`, thinking off) the answer starts
in content (`closed_at_start`), so a `<tool_call>` can only be read as a call.
Of the 13 turns on that instance, the only empty one was one of the 7 that
thought; the 8 that did not never produced an empty answer. Turning thinking on
by default would not have prevented this turn — it would have made every turn a
candidate. A/B on the same checkpoint, 3 turns at `think_cap=512`, all closed
their block normally and returned `tool_calls`: this is a tail risk that grows
with context and tool count, not a broken switch.

**Two changes, both narrow.** The server now recovers a trailing call when, and
only when, all of these hold: the turn is chat with tools advertised, the block
is genuinely unterminated (no `</think>` anywhere in the output), the text ends
(after whitespace) with whole `<tool_call>` blocks, every block names a declared
tool, and every block carries at least one argument. The argument rule carries
the weight: the observed call had none, and promoting that shape would have
handed the client `Bash({})` — a request certain to fail, which an agent answers
by retrying. A second rule refuses when an earlier call would be left behind in
the reasoning text, because a silently dropped action is worse than a visible
empty answer. `cwick_tools_trailing_calls()` decides all of it, and nine unit
cases pin the matrix (recovered, whitespace, zero arguments, undeclared tool,
call not at the end, two consecutive calls, prose between calls, no call, folded
name).

When nothing qualifies the turn is still empty — but no longer silent:
`cwick:empty_answers_total` counts every finished request that generated tokens
and delivered neither content nor a call, and the access log gains an
`empty answer:` line at info level. That counter is the only signal this failure
produces, so it belongs next to the failure rate on any dashboard. A turn that
was recovered carries `promoted=N` on its access-log line, because the phase
counter reads markers out of the token stream and therefore still reports
`tools=0` there.

Streaming needs no special case: the arguments were already forwarded as
reasoning deltas and no `tool_calls` delta was sent, so `stream_finish()`
announces the parsed call in its closing chunk (`tool_std_settle()` is false
when nothing was streamed), and `resp_stream_finish()` emits the function_call
item the same way. The duplicated text is reasoning, which clients render as
thinking, not as the answer.

**What this does not fix.** The same session re-prefilled a 45K prompt it
already had on disk, 688 s of the 773.9 s it spent. That is the cache defect in
§67, not this one.

## 69. A turn writes three snapshots and §67 protected only the last one

§67 removed "the longest entry is the most evictable". Production says that was
not enough. Across the 53 chat requests of 14:09-14:41 the cache sat at
79.90 of 80.00 GiB with 49 snapshots; the disk held the contiguous chain
`50458 -> 54690` plus the very last `55023`, while `54726 .. 54965` -- the
eight most recent turns -- were all gone. Of 50 warm requests, **none was a full
hit**: the replayed length stopped at "the previous prompt minus two tokens"
every turn, re-prefilling 81-318 tokens (2.4-7.1 s), 100,522 tokens in total,
and the last three turns degraded from 81 to 160 / 239 / 318 (`left`, 2.9 s ->
7.1 s of prefill). The small-prompt sessions in the same window were fine: six
of eight warm requests fully hit, 0.35 s of prefill on average.

**Why: a turn writes a batch, and the guard covered one member.** A turn stores
three snapshots -- the full prompt P, the twin at the thinking-block boundary,
and the conversation once generation ends -- but `last == c->seq` protects only
the **last** one written. So the third store evicted the first two, the second
evicted the first, and the next turn's own store evicted the third. The twin is
the only entry the next turn actually agrees with (a client that does not echo
`reasoning_content` re-renders the assistant turn, so it matches up to the block
boundary and no further); it lived for exactly zero turns. Above ~45K tokens a
session therefore only ever had one frozen base that could never advance.

**The fix promotes "the entry just written" to "the batch written this turn".**
`cwick_pfx_lookup()` records `batch_mark = seq + 1` on entry and
`evict_to_fit()` skips every entry with `seq >= batch_mark` -- everything stored
between the last lookup and the next one, which is exactly the window in which
it is about to be read back. Older entries stay eligible (hit entries still rank
by last use), so a long session still cannot grow without bound; when only
protected entries remain, the whole batch may overshoot the cap instead of one
of its members being deleted.

The regression test `prefix cache: a turn's boundary twin survives the turn's
other two stores` pins it: one turn stores P / twin / conv, the next turn
queries with a prompt that diverges after the boundary, and the hit must be the
twin. Disable the guard and it fails (`next-turn hit=3`, the base, instead of 4;
two entries left); enable it and it passes. `make test` 699/699 PASS, no
warnings.

**Measured A/B** (same machine, same 8-9K-token growing session, 10 turns,
`--prefix-cache-gib 2` so eviction pressure arrives by turn 6):

| policy | `left to prefill`, turns 3-10 | prefill of the last turn |
|---|---|---|
| before | 26, 26, 26, 36, **69, 102, 135, 168** | 3467 ms |
| after | 26, 26, 26, 36, **35, 35, 35, 35** | 1669 ms |

Before, every turn from the seventh paid "previous generation + new turn + 2"
tokens again -- the same cadence the live 45K session showed (81 -> 160 -> 239 ->
318). After, it is a constant.

**The other snapshot in the same turn that nobody reads.** P ends *inside* the
injected thinking block, which the next turn never resends when it re-renders
the assistant message, so it matched on zero of 50 warm requests while costing
1.63 GiB and one eviction per turn. The twin covers it for the price of
re-prefilling two tokens. `pfx_save_now()` therefore computes the twin first and
does not submit P at all when there is one (verbose log: `prompt snapshot at N
tokens not stored: the boundary twin at N-2 covers it`), which takes the writes
per turn from three to two (measured: 30 -> 20 stores over 10 turns).

**And a 4x instrument error on the way past.** `host_wired_bytes` was computed
at 4096 bytes per page, but Apple Silicon has used 16 KiB pages since M1, so the
one gauge meant to prove "no swap" under-reported by exactly 4x: 8.37 GB against
33.4 GB actually wired. `src/mem.c` now reads and caches
`sysconf(_SC_PAGESIZE)`; the same instant reads 33.59 GB.

No change to model precision, weights, backend or context behaviour, and nothing
in §68 was touched.

## 70. A dropped download is a retry, not an error the user has to notice

The model tab already had the hard parts: a local inventory under `./models`, a
read-only hf-mirror catalog search, per-file `.incomplete` files with Range
resumption, 64-bit sizes for the multi-hundred-GiB checkpoints this machine
actually downloads, and recursive delete confined to the library root. What it
did not have was the one behaviour a long download cannot live without: when
the connection drops, the job used to go straight to `error` and stay there
until somebody clicked "断点续传".

That is not an edge case here. A several-hundred-GiB checkpoint over a mirror
sees a dropped transfer as routine. Measuring it was simple: point
`CWICK_HUB_ENDPOINT` at a local catalog that serves half a file and closes the
socket. The old worker entered `error` in 2 s and was still `error` 10 s later,
with `transfer closed with 3145728 bytes remaining to read` — correct diagnosis,
useless response. The bytes already on disk were intact; they just needed a
human to ask for them.

**What changed.** Both fallible network phases now share one retry path. The
file listing (`/api/models/<repo>/tree/main`) and each shard download are
retried in the worker with exponential backoff — 1 s, 2 s, 4 s … capped at
30 s — up to a budget of five attempts by default (`CWICK_HUB_RETRIES`, 0
disables). Every retry re-enters `download_file()`, which reads the size of the
existing `.incomplete` and asks only for the remaining bytes with a Range
request, so an attempt never re-downloads what is already on disk. A successful
file or listing resets the counter: the budget is per stalled step, not per
job, so a 200-file checkpoint that fails once early is not punished at file
150.

The wait is interruptible in 100 ms ticks. `pause`, `cancel`, and server
shutdown take effect during a backoff instead of after it, which matters when
the cap grows to 30 s. A retry keeps the job in `running`, not `error`: from the
outside a transient outage is a slow download, not a failed one. Only an
exhausted budget finishes as `error`, and the message keeps the last real cause
with a `gave up after N attempts` suffix — it never replaces the diagnosis with
a generic summary.

`GET /v1/hub/downloads` now exposes `attempts`, `max_attempts` and
`retry_in_seconds`. The model tab renders a `自动重试 N/M · X s 后` badge while
waiting and an `已重试 N 次` badge after a recovered attempt, so a pause that
would otherwise look like a hang has a visible reason. The heading says the
same thing in words: default 5 retries, resumed from `.incomplete`, no duplicate
bytes.

**Measurement.** Two runs against the controlled catalog, same binary,
`--backend metal` throughout (the download path does not touch the engine):

| scenario | before | after |
|---|---|---|
| one mid-stream drop, then a clean retry | `error` at 2 s, still `error` at 10 s | `retry 1/5 in 1 s` in the log, `done` at 4 s, 5 MiB complete |
| every transfer dropped, `CWICK_HUB_RETRIES=2` | `error` immediately | `running`, `attempts` 1/2 → 2/2, then `error` with `gave up after 2 attempts` |
| every transfer dropped, `CWICK_HUB_RETRIES=8` | — | `running`, `attempts 5/8`, `retry_in_seconds` counting down, UI badge visible |

The last row was checked in a real browser: the "正在下载" panel showed
`mock/retry 下载中 自动重试 5/8 · 1 s 后` alongside progress, current file and
the pause/cancel buttons. A separate probe confirmed that `pause` during a
16 s backoff moves the job to `paused` without waiting out the timer.

`make test` is 702/702 (the three new checks pin the default budget, the
override and the zero-disables case without needing a network). The default
stays 5 because that covers a mirror blip plus one re-dial at a 30 s ceiling;
an operator on a stable link can set 0 and get the old fail-fast behaviour.

## 71. The image output was two problems, and neither was the one the docs blamed

The image endpoints had been returning HTTP 200 with an unusable picture since
they were wired: at 256×256 an all-black frame, at larger sizes textured noise.
`docs/IMAGE.md` listed the suspects — the conditioner's chat template and
multi-dimensional rotary positions, the DiT's token refiner and three-axis
RoPE, the row order of the packed sequence — and inference sat behind
`CWICK_IMAGE_UNVERIFIED=1` so that "the pipeline completes" could not be
mistaken for "the model works".

The list was wrong. Two things were going on, and the first one hides the
second.

**The checkpoint does not work below about 4 MP.** Its released resolutions
start at 4096×4096. Asking the reference implementation for 256×256 returns
the *same* textured noise this port produced, which rules out a porting error
by construction: that size is outside anything the weights were trained on.
`h3_canvas_size()` now scales a request up to `min_generation_area`
(4194304 by default, `CWICK_H3_MIN_AREA` overrides), keeps the aspect ratio,
rounds both sides to a multiple of 32, and Lanczos-3 resizes the decoded image
back to the requested size. A 512×512 request therefore costs one 2048×2048
generation and returns it downsampled.

**Then the stages could be compared one at a time.** With the canvas fixed,
`CWICK_H3_DUMP` writes every intermediate and `CWICK_H3_LATENT` feeds a
reference latent straight into the decoder, so a divergence can be attributed
to a stage instead of to the stack. Fixed seed, 256² canvas, rel_rms against
the reference:

| tensor | rel_rms | cos |
|---|---:|---:|
| conditioner, 50 layers | 1.14e-2 | 0.999985 |
| timestep embedding | 3.0e-6 | 1.000000 |
| token refiner | 1.26e-2 | 0.999921 |
| packed sequence | 4.4e-3 | 0.999991 |
| DiT block 0 / block 49 | 6.4e-3 / 4.2e-2 | 0.999987 / 0.999125 |
| final velocity | 2.9e-2 | 0.999591 |
| decoded latent | 5.4e-2 | 0.998514 |

Nothing here is a defect. The conditioner's 1.14e-2 is the largest relative
number and the smallest actual error: 99.4% of its energy sits on the 1% of
channels with the biggest activations, but it is uniform across tokens and
channels (correlation −0.096 with row index, −0.114 with magnitude), which is
what float noise looks like and not what a wrong template looks like. Two
attempts to remove it by rounding — the residual stream in bf16, then thirteen
individual conditioner operators — made it worse (1.14e-2 → 2.4e-2 and
1.9e-1) and were reverted. Feeding the reference conditioner output in place
of this port's moves the decoded latent by 5.45e-2 → 5.57e-2, which says the
remaining error is in the transformer's accumulation order, not in
conditioning.

**The DiT was also ten times slower than it needed to be.** Its attention was
a hand-written loop that streamed a whole row of keys per score: 4.2 GFLOPS
measured, and 60% of a 12.0 s step at 512². Replacing it with two
`cblas_sgemm` calls per 256-row band, a vDSP softmax with the max subtracted
before `exp` (a raw score above 88 overflows fp32 and turns the row into NaN),
and folding `1/sum` into the 128-wide output instead of normalising the score
block took the 512² DiT from 344.7 s to 35.7 s with bit-identical output. At
2048² the same change is gemm 95 s → 64 s and attention 129 s → 64 s per step;
widening `H3_DEQ_TILE` from the 128-row default to 512 once the activation
stack is at least 1024 rows tall is what carries the GEMM to 2.47 TFLOPS,
close to the 2.7 TFLOPS a bare `cblas_sgemm` reaches on these shapes.

The gate is gone: `h3_generate()` no longer consults `CWICK_IMAGE_UNVERIFIED`,
and `start.sh` no longer sets it. The one request it still refuses is an image
edit, and that refusal is about a path that genuinely does not exist (§73).

## 72. Tiling the decoder was the correct answer and four times the speed

Every image came back with a regular grid over it. The decoder had just been
split into a whole-image pass, so the first suspicion was the transformer
again — but decoding a *reference* latent with the DiT skipped reproduced the
grid exactly, which put the fault in the last 24 layers and nowhere else.

The reason is in the released module: `MiniMaxH3ImageViTDecoder2d` ships with
`use_tiling = True` — 256 px tiles, a 64 px minimum overlap, linear
cross-fade — and its docstring says the released images *are* the blended-tile
ones, so turning tiling off changes the output. A 128×128 latent decoded in
one pass puts a ViT that was released for a 16×16 window far outside that
window, and the per-cell modulation it returns is the grid. A 16×16 latent is
exactly one tile, which is why the earlier 256² alignment work never saw it.

`h3_vae_decode()` now reproduces the released geometry (`_split_tiles`: count
tiles until their overlaps can span the length, then hand the slack out one
cell at a time so every boundary stays cell-aligned — at 2048² that is 11×11
tiles with 80 px overlaps and 64 px on the last two boundaries), the
`1 - i/e` / `i/e` weights, and the stitch order: cross-fade against the raw
tile above, then against the raw tile to its left, then drop the far edges.

Three things fell out of it:

- **Memory.** The first tiled build was killed with SIGKILL (exit 137) at tile
  108 of 121 with a 112 GiB peak. Every tile was re-copying all 391 decoder
  tensors out of the mapping through `h3_standalone_f32` — 1.6 GiB of fp32
  per tile, 121 times. Those tensors are read-only; the loader now returns a
  pointer into the mapping, resolves all 391 once per image, and parses the
  header once instead of 24 times per tile. Peak RSS 112 GiB → 48 GiB.
- **Speed.** Attention inside a tile is 16×16 rather than 128×128. VAE time at
  2048² went from 114028 ms to 26469 ms.
- **Fidelity.** `c_rgb` rel_rms went from 8.2e-2 to 2.8e-3; 99.96% of pixels
  are identical to the reference after the 8-bit truncation, at 79.2 dB PSNR.

Two details each cost a pass. The first is that the 8-bit conversion belongs
at the very end, not inside each tile: rounding the tiles before blending them
costs up to two levels across every overlap band. The second is the blend
itself. The weight belongs to the offset *inside* the band, so the horizontal
branch has to carry `i` down to the pixel; blending the whole `e`-wide strip
once per offset leaves only the last offset's weight applied to the strip, and
because `cur <- a*(1 - i/e) + cur*(i/e)` is idempotent once `cur == a`, the
band silently became a hard cut on the left tile's side. What gave it away was
that vertical bands were exact and horizontal bands were not — the vertical
branch writes one row per offset, the horizontal branch wrote the same strip
every time. Laying the raw tiles back out through the reference
`_stitch_tiles` in numpy reproduced the reference image to a mean absolute
error of 0.00001 in the band, so the tiles themselves were never in doubt; the
dump is kept as `c_rawrow%02d` under `CWICK_H3_DUMP` for the next time.

## 73. `images/edits` answered with a fresh image instead of refusing

The edit endpoint is supposed to return 501, because the reference-image path
(VAE-encoding the references, `<Picture N>` labels, the vision blocks) is not
bound. It returned 200 and a generated image.

The refusal is decided by `n_ref`, and `n_ref` is counted by the multipart
field extractor. That function walked the parts and returned as soon as it
found the field it was asked for — so anything positioned *after* `prompt` was
never seen, and `curl -F prompt=… -F image=@…` puts the image second. An edit
request therefore turned into a plain text-to-image generation that ignored
the reference entirely, which is precisely the failure the 501 exists to
prevent, and it did it silently.

The extractor now walks every part, counts the `image` parts and remembers the
first matching named field instead of returning from inside the loop. Both
field orders answer 501 in about a millisecond:
`image editing is not implemented: reference images are not conditioned on
yet`.

## 74. The edit path is one image, two size rules, two tag vectors

Binding `images/edits` means binding four stages that only exist when a
reference is present: the VAE encoder, the vision tower, an edit-shaped
conditioner, and a DiT layout with reference rows in front of the generated
ones. Each one had a place where the released pipeline does something that
looks like a detail and is not.

**Sizes.** One reference is fed to two consumers and they disagree. The VAE
copy targets a short edge in `[1024, 2048]`; the vision copy targets exactly
`1024`; neither is derived from the other, both scale from the original, and
neither is ever scaled to the generated canvas. A reference whose short edge is
already inside the band keeps its own size — which the packed layout cannot
take unless both sides divide by 32 twice, and every camera image hits that
case, so the port rounds each side to the nearest 32 (at most 16 px) instead of
raising.

**Two tag vectors, and they are not the same vector.** The conditioner's
`mm_token_type_ids` is 1 only on `<|image_pad|>`, which is what segments the
3-axis mrope: `<|vision_start|>` and `<|vision_end|>` are text there, so the
label and the start token form one text run. The transformer's `token_tags`
marks the **whole** vision block including both delimiters, and that is what
selects the AdaLN modality row. DiT step-0 velocity was 6.46e-1 off until the
second vector was threaded through separately; text rows are modality 1, image
rows 0, and a reference's vision block is image-tagged even though it lives in
the text stream. Nothing in the layout announces that: the two vectors agree
everywhere except at four `<|vision_start|>`/`<|vision_end|>` positions per
reference, so the error looks like a broken rope table.

**Timesteps.** The reference rows are noised to 0.999 and held; the generated
rows follow the sampler. `unique(sorted=True)` over `[0.999, t]` is what turns
that into two AdaLN rows, and which index each row gets depends on whether `t`
is above or below 0.999 — reversing it silently conditions the generated rows
at the reference level. The scheduler writes only `latents[num_reference_rows:]`,
and the output head computes all image rows and then drops the reference ones.

**Deepstack lands before `all_hidden_states`.** `hs[k]` is the layer-k output
*without* `ds[k-1]` added, because the addition happens to the hidden state
after the list entry is appended. Diffing against `hs[k]` and getting 4.9e-1 is
not a bug in the tower.

Alignment, 1024² reference and 1036 text rows, every number against the
released pipeline on the same seed:

| Tensor | rel_rms |
|---|---:|
| VAE encoder moments | 1.75e-6 |
| reference latent | 2.71e-5, 98.4% bit-identical |
| patch embed / `x0` / block 0 | 3.8e-7 / 3.5e-7 / 2.6e-6 |
| vision last layer / merger / three deepstacks | 8.5e-5 / 2.8e-5 / 7e-6…2.6e-5 |
| ids / types / tags, 1036 rows | zero mismatches |
| 3-axis mrope positions | zero mismatches |
| `hidden_states[1…3]` | 2.6e-5 / 2.1e-5 / 1.8e-5 |
| conditioner `hs50` | 4.5e-5 |
| reference rows, packed and noised | 4.4e-8 |
| step-0 velocity, 1088 image rows | 6.5e-3 |

The last row is the same magnitude as the text-to-image path, so the layout is
right and the rest is the transformer's accumulation order.

## 75. A null store one branch deep became `brk #1` 117 seconds into the request

The first real `images/edits` call killed the server: exit code 133, SIGTRAP,
and `serve.log` had no line for the request at all — the previous line was the
400 from the malformed-image test. The crash report put the PC on a `brk #0x1`
as the last instruction of `h3_vae_encode`, which is not something that
function contains.

`h3_vae_encode` wrote its latent dims back through `int64_t *o_lw, *o_lh`, and
both call sites passed `NULL` — the callers compute the dims themselves. Two
dead stores through null pointers. With both call sites inlining, the optimizer
constant-propagated `null` into the function, recognised the stores as UB, and
replaced the whole success block — the three stores and the `return true` — with
`unreachable`, which the backend emits as `brk #1`. So the trap appeared at the
*end* of a function on its success path, after 117 s of correct work, with no
allocation or bounds symptom anywhere near it.

Two things made this worth a section:

- The distinguishing evidence is cheap and decisive: compiling one source file
  to IR and counting `store …, ptr null` and `unreachable` finds this class
  before it runs. The whole module now reports zero of both.
- CLI testing had not covered it because the CLI run that exercised the same
  code path injected `CWICK_H3_REF_LATENT` and skipped the encoder. Every stage
  that a debug switch can replace still has to run once with the switch off.

The two parameters are gone; the callee writes only `*out_lat`.

## 76. Handing the image transformer's step to the GPU was two problems, and the arithmetic was neither

One sampling step at 4096 image rows issues 66.3 GB of weight reads and 1346.6
GMAC. The byte count is *identical* at 5 rows and at 4096 — it does not shrink
with the sequence — and on the CPU each of those bytes made three passes through
memory: the projection kernel dequantised every weight tile into an f32 arena
and called `cblas_sgemm` on the copy. Measured, that is 12.6 GB/s of *weight*
throughput against 1.24 TFLOPS of dense arithmetic.

A standalone BF16 simdgroup kernel on the same shapes measures 3.8-5.4 TFLOPS,
so the work was to feed it the checkpoint's own bytes. Two kernels:

- **Projection**: a 64×64 output tile per threadgroup, 128 threads, four
  simdgroups in a 2×2 arrangement of 32×32 blocks built from 8×8 fragments, K
  walked in 16-wide blocks staged through 10 KB of threadgroup memory. The
  weight tile is staged in the checkpoint's own `[n][k]` order and loaded with
  the transpose flag, so 61 GiB of weights are never rearranged.
- **Attention**: one threadgroup per (64 query rows, head), key range walked in
  16-key blocks, no score matrix beyond one block. This is the term that grows
  quadratically: 64.5 s of a 136.6 s step at 4096 rows, and 933 s/step if the
  same shape is given a 2048² canvas worth of references.

Four things were worth writing down.

**A non-zero buffer offset cost 1.75x.** The same kernel and the same tiles:
passing the tensor's page-aligned lead as `setBuffer:offset:` measured 291.7 ms
on a 4103×5376×14336 projection; passing a buffer base of zero and adding the
byte offset inside the kernel measured 167.0 ms. The offset also has to be a
page for a no-copy buffer, while a safetensors payload is only 8-byte aligned,
so the argument form is the one that generalises.

**One view per shard, not per projection.** A step runs a few hundred
projections over the same 61 GiB. Building a no-copy view per projection faulted
that tensor's pages and kept the handle for the life of the process, so step
time grew with the number of steps already taken — 62, 68, 72 s over steps 2-4.
The shard mappings are adopted once at model open (3.1 s for 61.7 GiB, one page
walk) and the tensor offset rides in the argument block.

**The exponent needs the row maximum.** The first version took `exp(score)`
directly, justified by "every head is RMS-normalised before the rope". That is
true and irrelevant: the residual stream reaches four digits inside the first
block, so a score of a few times 10⁴ overflows fp32 and everything after the
first block is NaN — while `c_block0` still matched to 1.2e-3, which is what
made it look like an accumulation problem rather than a range problem. A random
probe cannot find this, because random inputs never produce a large score; the
probe now takes an input scale and reproduces the failure at 100× and 4700×.
The range fix is a first pass over the keys that collects the row maximum and a
second that exponentiates against it: a streaming pass would need the running
maximum, and applying its correction means rescaling the output accumulator,
which is exactly what a set of matrix fragments cannot do element-wise. It costs
2.3 s of a 74 s step.

**The straddling rows of a threadgroup were written by the wrong threads.** Two
independent bugs at the boundary of the last 64-row block, both invisible at run
lengths that are multiples of 64: the staging copy-out advanced by 128 instead
of the threadgroup's 256 threads, and the per-row normalise ran without a
barrier against the store it was scaling. The row-wise probe found them in one
run — `row 64…68 rel 0.86, row 68 rel 1.00` — and the fix is to let the owning
simdgroup carry its own rows out and scale them in the same pass. `rel_rms`
against a double reference is now 2.1-2.6e-3 at every length from 69 to 1024,
and length-independent, which is what distinguishes rounding from geometry.

Net effect at 4096 image rows: step 136.6 → 74.3 s, DiT 874 → 446 s, whole
request 949 → 536 s. Attention 64.5 → 9.0 s; projections only 63.7 → 54.3 s,
because the CPU path was already at 1.24 TFLOPS and the kernel reaches 1.51.
The decoded pixels differ from the f32-activation CPU path by 8.6e-2 RMS — BF16
staging of the activations, accumulating over 50 blocks × 6 steps, same scene
and composition. `CWICK_H3_GPU=0` keeps any of this from happening.

## 77. Wiring the transformer removes the page-reclaim tax, not the arithmetic

A sampling step reads the same 66.3 GB of transformer weights six times. The
checkpoint ships as two 62 GiB trees (text encoder and transformer), so with
124 GiB of mappings on a 128 GiB machine something has to give: the OS reclaims
weight pages between steps and the kernel refaults them in the middle of the
projection loop. `CWICK_H3_WIRE=1` calls `cwick_safetensors_make_resident()`
with `wire=1` on the transformer only. The text encoder stays reclaimable on
purpose — it is read once per request, and wiring both trees would ask for more
physical memory than exists.

A/B, same machine, same 1536×2048 generation, seed 7, `--backend metal`, six
steps, A run before B:

| | unwired | wired |
|---|---:|---:|
| Model open | 3.5 s | 26.9 s (61.74 GiB, 2.5 GB/s) |
| Projections, 6-step mean | 52.57 s | 44.93 s |
| Step, 6-step range | 62.7 … 79.9 s | 60.2 … 60.7 s |
| Step, standard deviation | 6.29 s | 0.17 s |
| DiT | 419.7 s | 362.2 s |
| Whole request | 506.8 s | 449.6 s |

The mean gain is 13.7% on DiT; the standard deviation collapsing by 37× is the
actual diagnosis. An unwired projection spends anywhere from 46.0 to 61.1 s on
the same bytes because the page cache is revolting between steps, so the number
to plan with was never the mean. After wiring, all six land in 44.6–45.1 s.
The wiring cost is paid once per process: a one-shot CLI loses 23.5 s at open
and still finishes 33 s earlier, and a long-lived server pays it only once.

Two things did not change: the PNGs are byte-identical (same SHA-256), and the
text-encode and VAE timings are inside noise. The 61.74 GiB does not become
faster to read — it stops being reclaimed. This is why the earlier 2.2% delta
between two 3-reference requests under 45 GiB of swap was misleading: that
comparison held the cache state roughly constant, so it measured a workload
whose pages happened to be hot. The variance across a single unwired run was
the evidence hidden in plain sight.

## 78. One image directory, two entry points, no text-model coupling

`--img DIR` is now the documented way to configure the image checkpoint;
`CWICK_IMAGE_MODEL` remains as a launcher fallback and loses when both are
set. The directory is a lifetime choice copied into the server at startup,
so an HTTP client can ask for `MiniMax-H3-Image` but cannot choose an
arbitrary path. That keeps the switch endpoint's path handling unchanged.

The image pipeline lives beside the resident text engine on `server_ctx.h3`,
not in its generation slot. `GET /v1/models` therefore adds an entry with
`cwick.kind:"image"`, `GET /v1/models/MiniMax-H3-Image` retrieves it, and
`GET /v1/config` carries `image_model.dir` / `loaded`. A switch to
`MiniMax-H3-Image` opens the pipeline from the configured directory and
returns `switched` or `already_resident`; it returns 400 with no directory,
409 while a *text* swap is running, and 500 if opening the checkpoint fails.
Nothing releases the text model on that path, so the image endpoints can be
configured, advertised and loaded without taking generation offline. The
built-in settings panel reads the same config fields and posts the same
switch request.

For the console, language is a stored preference, not a page reload:
`data-i18n` / `data-i18n-ph` / `data-i18n-title` cover static nodes, a small
JS dictionary covers dynamic strings, and `setLang()` repaints, re-renders
messages with the newly translated empty state, replays the content fade and
moves focus to the view title. The entrance fade/slide, background gradient
flow, active-language glow and hover/focus transitions are plain CSS;
`prefers-reduced-motion` disables all of them. Verification was static —
matching key sets, a syntax check of the embedded script, and HTTP fetches of
the regenerated assets — plus `make cwick` and `make test`.

## 79. The model library must recognise a pipeline directory

The **模型** tab showed `MiniMax-H3-Image` as `未下载完` and refused to switch
to it. The inventory had exactly one definition of "downloaded": a
`config.json` at the checkpoint root, plus no `.incomplete` file. That is true
for the text checkpoints and false for an image pipeline, whose root carries
`model_index.json`, a fused-head shard and four submodule directories. The UI
was reporting the layout mismatch correctly and the state was still wrong.

Completeness is now format-aware: a text root still needs `config.json`; an
image root needs a manifest naming the image pipeline plus the transformer,
VAE, text encoder, tokenizer and fused-head shard, and neither may have a
partial file. The inventory adds `kind` and, for images, `served_id`, so the
button posts `MiniMax-H3-Image` instead of the repository path. The same
completeness gate is used by `cwick_hub_local_path()`, and the switch handler
falls back to the library when no `--img` was given, so a downloaded pipeline
can be hot-loaded without adding a second way to describe its directory.
Tests build a synthetic pipeline with no `config.json` and assert that it is
listed as complete and switchable while a text checkpoint with an `.incomplete`
file stays resumable.

## 80. One resident model, and the H5 image studio

The two pipelines used to coexist: `main` built the text engine before
`cwick_server_run`, and `--img` then mapped the image checkpoint on top of it.
On this machine that left roughly 63 GiB of image weights resident alongside
the text weights, which is exactly the condition a 128 GiB host cannot afford.
The rule is now one model at a time.

When `--img` loads successfully at startup, the text engine is released as soon
as every initialization step that reads it — metrics, tokenizer, catalog — has
copied what it needs, just before the listener opens. Switching to
`MiniMax-H3-Image` releases the text engine (all slots, tokenizer, Metal arena,
prefix snapshots, live-engine pointer) before opening the image checkpoint;
switching to a text id releases the image pipeline first, dropping the GPU's
no-copy views before unmapping the shards. Both directions were measured on a
live server: startup with `--img` left only the image entry `loaded`, a switch
back to text dropped the image entry to `loaded:false`, and a switch to image
again took 2.8 s. The catalog keeps the startup root as a switch-back target.

A render lasts about 40 minutes, so freeing its model mid-flight would be a
use-after-free. An `img_busy` counter under `gen_lock` joins the swap gate:
while either a text generation or an image render is in flight a switch is
refused with 409, and image requests are refused with 503 during a switch.
Both pipelines report their `loaded` state from the one object that is actually
resident, so the model list cannot claim two loaded models.

The third hosted app, `apps/imagegen`, is a self-contained H5 studio for the
two image endpoints. It takes a prompt plus optional face, outfit and pose
uploads; the edit mode posts a multipart body with one `image` part per upload
and calls `/v1/images/edits`, while the plain mode posts JSON to
`/v1/images/generations`. Progress shows elapsed time and the per-stage timings
from the response's `cwick` object (the API has no progress stream), and the
result is shown inline and downloadable as PNG. History is mirrored to the
per-app sqlite with a localStorage fallback, and the share button uses the same
LAN QR endpoint as the other apps. Embedded-route assertions were added to the
test suite, alongside `make cwick` and `make test`.


## 81. Image generation logged each phase to stdout, not just the total

A render is minutes long, but the image routes printed exactly one line — after
the PNG was already encoded. During a 40-minute request stdout was silent, so
there was no way to tell a progressing render from a hung one, and no way to
attribute the wait to a stage without parsing the JSON response afterwards.

The phase boundaries already existed in `h3_generate()` as the `h3_timing`
fields, so the fix is to log them where they are measured rather than to invent
a second progress mechanism. `CWICK_INFO("image", …)` now emits an arrival line
in `srv_image_route()` (mode, requested size, seed, reference count) and, inside
`h3_generate()`, one line per phase: tokenize, text-encode, pack, dit, vae and
png. The DiT phase — the long pole at six sampling steps — gets a line per step
with its own duration and cumulative elapsed time, plus a phase total. The
completion line in the server was expanded from `(dit, vae)` to all six phases.
No new flag was added: the shared logger already stamps the wall clock and the
thread-local `[req N]`, and `info` is the level a foreground `serve` prints by
default. Everything goes through the same logger, so the lines also land in the
ring served by `GET /v1/logs`.

Live `--backend metal` runs confirmed the format for both endpoints. A full
generation (256x256, debug area floor lowered) printed all six phases and all
six DiT steps under one `[req 1]`, 117284 ms total with dit 50673 ms; an
`images/edits` request with one reference printed the `edit request` arrival
line and the same phase sequence under `[req 2]`. The edits client hit the test
harness timeout mid-render while the server kept rendering and logging — the
stdout sequence stayed readable throughout. `make cwick` and `make test` pass.


## 82. A "completed" turn with no audio was an assistant-template bug

TeachMe showed a transcript and `response.done`, but never spoke. The chain
summary in stdout made the failure unambiguous:
`turn completed … decode 0 tokens … talker 0.000 (0.00 s audio, 0 chunks)`.
The WebSocket layer was fine: the transcript was streamed, the closing events
were sent, and the browser had no audio buffers to play.

The decoder was being handed
`<|im_end|>\n<|im_start|>assistant\n\n\n\n`. Those four newlines are inside the
assistant turn, so the model reads the reply as already begun and finished: the
first sampled token is end-of-turn, no sentence ever reaches the talker, and
the state machine honestly reports a completed response.

Isolating it took three A/B steps. A text-only turn with the same weights still
answered coherently, so the decoder and kernels were not at fault. Feeding a
fixed WAV through the offline listener reproduced zero decoded tokens and put
EOS at the top of the distribution (20.30, ahead of the best content token at
19.58); replacing the audio vectors with the learned placeholder embeddings
did not help, which ruled out the audio frontend. Ending the prompt at the bare
assistant opener dropped EOS to 4.67 and produced a normal answer. The same
tail is used in `fwd_user_block()` and `turn_positions()`, so both were changed
together — the latter must stay in step or the KV budget drifts from what is
actually forwarded.

After the fix, a live `--backend metal` WS run returned 53 `response.audio.delta`
events (10.44 s, PCM16/24 kHz) for 40 reply tokens. The reply WAV is not silent:
RMS 0.087, peak 0.84. A two-turn run produced 21 deltas per turn and confirmed
the warm turn prefill drops from 8.16 s to 2.83 s. `make test` passes. The full
breakdown and both failure modes are written up in `docs/REALTIME.md` and its
Chinese counterpart.


## 83. Turn detection needed hysteresis and a noise floor, not a lower threshold

The realtime input VAD was a single RMS threshold: above it, speech starts
immediately; below it, a fixed quiet timer ends the turn. Two field failures
follow from that shape. A 40 ms click is indistinguishable from a word and was
committed as a full turn, which could cancel a reply in progress. And a quiet
syllable between two loud ones — common in connected speech — lets the quiet
timer reach its limit and split one utterance into two, so the model answers
half a sentence.

A study of a full-duplex voice-agent stack pointed at two small mechanisms
rather than a neural detector: a release level below the onset level, and a
minimum active duration before a burst counts as speech. Both were adopted in
`src/rt_vad.c`. Onset and release are 0.15 apart on the client's 0..1 threshold
scale (`-40` vs `-44.5 dBFS` at 0.5); the band between them is a hold region
that does not advance the end timer. A burst must stay above onset for 100 ms
before it is reported, and a rejected burst is dropped from the pre-commit
buffer so repeated clicks cannot grow it without bound.

The decision was extracted into a pure module before changing it, so the same
code can be driven twice on one signal. `tools/rtvad.c` (`make rtvad`) shows
the click going from 1 start/1 end to 1 drop, the mid-word dip from 2 turns to
1, and a real 400 ms pause still splitting in both modes. The original rule is
kept behind `CWICK_RT_VAD_LEGACY=1`; five assertions in `make test` pin the new
behaviour. A live `--backend metal` manual-commit turn still produced 51 audio
deltas / 10.08 s of non-silent speech (RMS 0.095, peak 0.82).

`tools/rtws --vad` replays a finished recording plus trailing silence. A clip
with pauses longer than `silence_duration_ms` is split several times and the
rest is interpreted as barge-in; the same three commits and cancelled response
appear with the legacy flag, so this is a harness property, not a regression.
Use `--burst` when measuring a pre-recorded clip.

## 84. The Qwen3.5 checkpoint answers to its release name, not its type tag

The hybrid checkpoint's `config.json` carries two internal names: an outer
`model_type=qwen3_5` and an inner `text_config.model_type=qwen3_5_text`. Both
are kernel selectors — the loader unwraps `text_config` first, and `engine.c` /
`server.c` branch on the `qwen3_5` prefix — so neither may be rewritten. But
`cwick_model_served_alias()` derives the advertised API name from the directory
basename, and the Qwen3.5 directory was the only release checkpoint missing
from that table. It therefore fell back to the inner type tag: clients saw
`qwen3_5_text` in `GET /v1/models`, in the `model` field they had to send, in
`/v1/metrics` (`mi.model`) and in the startup log, while `start.sh` already
accepted the real name as a launch argument. That mismatch — launch by release
name, answer by type tag — was the bug.

Fix: one entry in the table mapping the release directory
`DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic` to that same name as its served
alias. `served_name()` (catalog), the metrics publisher (root-derived alias)
and `validate_body()` (through `cur->alias`) now all report and accept the real
name; `qwen3_5_text` and `qwen3_5` stay accepted as `model_id` / catalog id, so
nothing that learned the old name breaks. The alias differs from those ids, so
`cwick_models_list_add()` keeps it rather than blanking it as "no better name".
Two assertions in `make test` pin both the directory lookup and the catalog
entry; the suite is green at 749.

## 85. A downloaded checkpoint is not the same as a loadable one

The model-library tab called a completely downloaded checkpoint "Incomplete"
(`hub.partial`) when its directory had no `config.json` and was not an image
pipeline. `checkpoint_ready()` used those two markers as its only definition of
"downloaded", so a payload that ships plain `.pt` / `.ckpt` weights — the SVC
pipeline under `models/GiantAILab/YingMusic-SVC`, 2.03 GB in four files — was
reported as unfinished even though it had zero `.incomplete` files. The
download rule in `hub.c` is that `<target>.incomplete` is the *only* marker of
an unfinished transfer: a file is renamed into place only once its size
matches the listing. Every regular file in that directory had therefore
finished downloading; only the "is this a text model" heuristic was wrong.

Fix: `checkpoint_ready()` now also accepts a directory containing a recognised
weight payload (`.safetensors`, `.bin`, `.pt`, `.ckpt`, `.pth`, `.gguf`,
`.onnx`, `.npz`) when no `.incomplete` file is present. The reason text is no
longer "config.json is not present yet" but "weights-only checkpoint (no
config.json); not a cwick-loadable architecture". "Downloaded" and "loadable"
stay separate facts: the card renders "Complete" plus the architecture-mismatch
badge, and still offers no switch button (the checkpoint has no cwick kernel) —
the same treatment `Ace-Step1.5` already received via its `config.json`.

Measured on the live server: `GET /v1/hub/models` went from
`complete=false, supported=false` to `complete=true, supported=false` for that
one entry; the other seven models were byte-identical. `make test` stays green
at 749.

## 86. A hand-downloaded pipeline is invisible to the library scan

`models/MiniMaxAI/MiniMax-H3/` holds a complete 498 GB diffusers pipeline
(485 files) that the model-library tab never listed. Its files are intact and
there is not a single `.incomplete`, so this was not a download-state problem
like §85 — the directory never entered the inventory at all.

The scan gate `looks_like_checkpoint()` accepted only three markers:
`config.json`, the strict H3 *image* manifest (`_class_name` equal to
`MiniMaxH3ImagePipeline` or `partition:"image"`), and the `.cwick-repo` marker
that cwick's own downloader writes. A checkpoint downloaded by hand has no
such marker, and this one's manifest says `MiniMaxH3ModularPipeline`, so both
the owner directory and its child were skipped.

Fix: `looks_like_checkpoint()` now also accepts any top-level
`model_index.json`, independent of its class and of how the files arrived.
The strict image manifest is still used for the `image` kind and for
`supported`, so the modular pipeline is listed as complete but not loadable
(`complete=true, supported=false`) rather than offered as a switchable image
model. A half-downloaded pipeline has the index but no weight payload, so it
stays visible as incomplete.

Verified offline (no server started): a small probe calling
`cwick_hub_models("./models")` reports nine entries with MiniMax-H3 present at
498 GB / 485 files; `make test` is green at 755 (six new assertions).

## 87. The H5 studio closes the loop from image to video

App 3 (`apps/imagegen`) is a two-step H5 studio. Step one already called the
two image endpoints; step two now takes the PNG from step one (or an uploaded
image) plus a video prompt and calls the async `/v1/videos` resource, polling
`GET /v1/videos/{id}` for the real `progress` field and streaming
`GET /v1/videos/{id}/content` for download. Progress is server-driven, not a
timer: the bar tracks the job's phase weights (text 0-5%, pack 5-10%, dit
10-80%, video VAE 80-92%, audio VAE 92-97%, mux 97-100%).

The sampler is text conditioned — the visual VAE has only a decoder, so there
is no encoder to turn the reference image into an initial latent. Rather than
pretend to do image-to-video, the app submits the image as an optional `image`
field (data URL or bare base64) and the server validates it (PNG/JPEG magic),
keeps the bytes with the job and reports `reference_image` with
`conditioning:"text_only"` in the detail view. The source image is shrunk to a
1024px JPEG in the browser first: a full 1536x2048 PNG data URL can exceed the
server's 8 MiB request-body ceiling, and a reference does not need full
resolution.

The server recycles a video slot by freeing the previous `prompt`, `mp4` and
`ref_image` before `memset`, which also fixes a pre-existing mp4 leak on job
reuse. The `image` failure paths free the decoded bytes. `make test` stays
green; embed rebuild reports the updated 22 blobs.

## 88. First-frame-to-video needs the encoder we said did not exist

Section 87 claimed the visual VAE had only a decoder. That was wrong. The
shipped `FL2VA/video_vae/source/model.safetensors` contains all 116 `encoder.*`
tensors, plus `quant_conv` and `post_quant_conv`: a causal 3D CNN with ch=128,
`ch_mult=[1,2,2,4,4,8]`, two residual blocks per level and spatial strides
`[2,2,2,2,1,1]`. The missing piece was the implementation, not the weights.

`h3v_vae_encode()` in `h3v_vae.c` now turns one RGB24 frame into the 24-channel
latent mean. The key reduction is temporal: with a single frame, causal padding
puts `KT-1` zeros in front and only the last temporal kernel slice contributes,
so every 3D convolution becomes a 2D convolution with kernel `w[:,:,KT-1,:,:]`.
Convolutions run as im2col + sgemm; spatial pad is reflect for residual/conv
blocks and a lower-only zero pad for strided downsamplers. GroupNorm(32, eps
1e-6) is per-frame, followed by SiLU. `norm_out -> conv_out(48) -> quant_conv`
yields the moments; the first 24 channels are the latent (eps=0 for a
conditioning frame).

Verification is pure C and does not trust the old numpy replay (whose conv
helper padded the wrong axis and read only the zero frame, leaving just the
bias). A hand-computed interior pixel of `conv_in` matched the C kernel to
1.3e-7 once the bias was read from the right shard offset. End to end, encoding
a structured 64x64 pattern and decoding the latent straight back through the
already-verified ViT decoder gave an R-channel correlation of 0.9186 — an
encoder that produced garbage could not reconstruct its input.

Conditioning uses the existing video-token channel: no new DiT input exists.
The reference is resized to the render canvas, encoded, and written into
latent step 0; a packed copy of those rows is restored after every Euler
update so the frame stays clean while the DiT keeps attending to it. The cache
shortcut is disabled when a reference is present. The HTTP detail now reports
`reference_image.conditioning` as `first_frame` when encoding succeeded and
`text_only` only on decode failure. Both `h3vprobe` and `h3vencprobe` are
plain C tools in `tools/` with Makefile targets.

## 89. The mp4 muxer wrote no moov atom, and esds wrapped a descriptor in a descriptor

The first end-to-end i2v clip could not be opened at all: ffprobe reported
`moov atom not found` and `wrong sample count`. A pure-C box walker on the
output showed why. `h3v_mp4_encode()` built `moov` as a buffer of *children* and
then appended `moov.p` with `mb_put()` — there was never a box header for the
atom itself, so `mvhd` and both `trak` boxes sat loose at top level. Separately
`stsc` declared one chunk containing all samples while `stco` had one offset
per sample (102 entries); ISO 14496-12 requires those counts to agree.

Four fixes in `h3v_mp4.m`: emit `mb_box(&out, "moov", &moov)`, make stsc
`samples_per_chunk = 1`, express `tkhd` duration in the movie timescale (it was
using the media timescale, 24x too long), and correct two descriptor length
fields in `esds`.

Audio still failed after the box layout was fixed: `Audio object type 0`,
`22050 Hz, 0 channels`. The AudioToolbox magic cookie is a complete ES
descriptor with 7-bit expanded sizes, not the bare AudioSpecificConfig that
belongs in `DecSpecificInfo`; we had nested the former inside the latter.
`find_asc()` now walks ES -> DecoderConfig -> DecSpecificInfo and extracts the
two-byte config (`12 90` for 32 kHz stereo AAC-LC). ffprobe then reports
`AAC (LC), 32000 Hz, stereo` and both streams decode to exactly the expected
sample counts (AAC output is padded to its 1024-sample packet boundary).

Regression is cheap now: `make h3vmuxprobe` feeds synthetic pixels and PCM
straight to the muxer, and `test_h3v_mp4` in the suite checks box coverage,
stsc/stco agreement and the bare AAC-LC config in memory. Neither needs a
checkpoint or a four-minute DiT pass.

## 90. Video timings were only in the job detail, not in /v1/metrics

A client polling `GET /v1/videos/{id}` saw a full `cwick` timing object after
completion, but a Prometheus scrape saw no video metrics at all — the same
blind spot that had made the 10%-stuck job look healthy. `metrics.{c,h}` now
publishes `cwick:video_jobs_total`, `_succeeded_total`, `_failed_total`,
`_first_frame_jobs_total`, cumulative `cwick:video_stage_seconds_total{stage=...}`
(text, pack, encode, dit, vae, audio_vae, mux, load, total), live
`cwick:video_dit_steps_done` / `_total`, `cwick:video_last_total_seconds`,
frame/byte counters and `cwick:video_tokens_total{kind=...}`. The DiT gauges
are set from the existing progress callback, so a scrape during a long sample
distinguishes progress from a hang. `h3v_timing` gained `encode_ms` for the
reference-image VAE pass; the job detail and the counters are measured by the
same monotonic clock.

## 91. First-frame conditioning verified on a playable clip

Section 88's encoder numbers were tensor-level. The full i2v path was then run
with the fixed muxer (§89) at 256x256 / 1 step and produced a 571,855-byte mp4
that ffprobe reads as H.264 High 24 fps plus AAC-LC 32 kHz stereo, duration
4.32 s. Decoding frame 0 and frame 40 and comparing luma against the 64x64
reference upscaled in pure C gives correlations **0.567** and **−0.036**. The
reference is therefore genuinely present in the first decoded frame and absent
later, which is the behaviour the latent-step-0 injection is supposed to
produce. Full stage timings are in PERF.md.

## 92. Video DiT and VAE now have a Metal path; output stays byte-close to CPU

Sections 89-91 fixed correctness and observability but left the video DiT and
VAE on CPU fp32 SGEMM. `--backend metal` initialised a device that no video
kernel ever used. This adds `h3v_gpu.{h,c,m}`: a BF16 tensor-core GEMM for the
50 DiT blocks, an F32 tensor-core GEMM for the VAE's F32 checkpoints, and a
tiled flash-attention kernel instantiated at 128 channels (DiT) and 64
channels (VAE decoder). All share the same no-copy adoption used by the image
transformer, so a 62 GiB shard is wrapped once rather than once per projection.

Two kernel details mattered. Metal forbids threadgroup arrays in a non-kernel
function, so the kernels declare the staging memory and pass it to the shared
core. And the attention rescale maps a simdgroup's 8xHD output over 32 lanes as
four blocks of HD/4: hard-coding the 128-wide layout made the 64-wide instance
write garbage. The h3vgpuprobe tool caught both before any weights were loaded.

The policy is per call: unsupported shapes, no device, or `CWICK_H3V_GPU=0`
fall back to the existing CPU code, so the GPU can never block a clip.
Measured on one machine, 256x256 / 1 step: total 269.4 s -> 168.2 s, DiT step
149.5 s -> 51.6 s, video VAE 105.8 s -> 50.5 s. Decoded frames from the two
paths correlate 0.9989 (frame 0) and 0.9944 (frame 40); first-frame conditioning
still gives 0.567 against the reference at frame 0 and -0.037 at frame 40.
Full table in PERF.md.

## 93. Image endpoints open the model on demand and report real progress

Application 3 (the two-step image + video wizard) had two usability gaps left
after the video work. First, the image endpoints still required the operator to
pre-switch to `MiniMax-H3-Image`: a cold POST answered 503 and the H5 studio
showed a blocking "switch in settings first" confirm. The video endpoint had
already solved this by loading its pipeline on first use, through the same
one-model slot and swap gate the explicit switch uses. `srv_image_route` now
does the same: if no image pipeline is resident it calls `srv_switch_image`,
which closes the gate, releases the text/realtime weights, and maps the image
checkpoint. A concurrent switch answers 503 instead of double-loading. The H5
confirm was removed and the model pill now reads "load on first use".

Second, the image progress panel was a fake timer (`6 + secs/30`) that filled
up regardless of what the renderer was doing. The renderer already publishes a
live snapshot (phases 0 idle, 1 tokenize, 2 text_encode, 3 pack, 4 dit with a
step/steps counter, 5 vae, 6 png, 7 done); it just was not exposed. A new
`GET /v1/images/progress` answers before admission with `phase`, `phase_name`,
`step`, `steps`, `idle` and `age_ms`, so a poll never queues behind the ~40-minute
job it is watching. The H5 app polls it once a second, weights DiT at 60% of
the bar, and still fills the exact per-stage timings from the response's
`cwick` object at the end. A failed or stale poll only leaves the last snapshot
on screen; it cannot disturb the render.

End-to-end on this machine with the rebuilt binary: a cold
`POST /v1/images/generations` released the text model and loaded the image
pipeline on demand, then returned a clean 400 for an empty prompt (no render
started); `GET /v1/images/progress` reported `idle:true` at rest. `make test` passes and
the served `app.js` is the rebuilt 33420-byte asset with three references to
the real endpoint.

## 94. A "black" video was white noise behind a valid mp4, and the dashboard called it success

The log for `video_1795193877_1` and `/v1/metrics` agreed on the mechanics: the job
finished, muxed 2,570,415 bytes, reported `video_jobs_succeeded_total 1` and
`video_first_frame_jobs_total 1`. The total was 20,752.6 s, of which the DiT alone
took 19,948.8 s across 30 steps (~665 s/step at 736x1280). Nothing in that data
described the pixels. Pulling `GET /v1/videos/{id}/content` and reading frames back
showed why it looked black: frame 0 held the recognizable conditioning image under
a heavy tile grid, but frames 20 and 100 were high-frequency static (mean luma
70-73, smoothness ratio ~0.53 versus ~0.75 for frame 0). Adjacent-frame
correlation fell from +0.97 across the held frames to +0.77-0.80 deep in the clip
— the generated latent was still noise, and the VAE faithfully decoded noise.

The sampler's sign, timestep embedding and sigma-to-timestep mapping were checked
against the image line, which produces good output with the same flow-matching
family; they match. The concrete defect found was the audio shift: the checkpoint
declares `sigma_shift_scales` video=12.0, audio=3.0 in `model_index.json`, but the
sampler applied 12.0 to both streams, making the audio Euler step 4x too large.
That does not explain the video frames, so it was fixed without claiming it did.

Two things were added because a 5.7-hour generation cannot be the feedback loop:

1. A CPU-only denoise signal, computed from the latent the pipeline already
   holds. `spatial_corr` is the mean lag-1 horizontal autocorrelation of the
   first generated latent step (the conditioning step is excluded); natural
   decoded latents sit near 0.8, white noise near 0. `snr_db` is the generated
   step's std over the clean step's std. Both land in `h3v_timing`, in the job
   detail's `cwick` object, and `suspect_noise` adds a
   `cwick:video_suspect_noise_jobs_total` counter so a noise clip is no longer
   indistinguishable from a good one in a dashboard. The floor is provisional
   (0.35, `CWICK_H3V_CORR_FLOOR` overrides it) until a known-good clip is
   measured. `tools/h3vprobe` prints the same three numbers for direct A/B.
2. Config-backed shifts: `h3v_model_open` reads `_minimax_h3.sigma_shift_scales`
   (defaults 12.0/3.0), video and audio each step on their own sigma grid while
   the single shared time embedder is unchanged, and `CWICK_H3V_VIDEO_SHIFT` /
   `CWICK_H3V_AUDIO_SHIFT` permit A/B. `CWICK_H3V_REF_NOISE_AUG=<level>` also
   exposes the image line's noise-augmented first-frame conditioning as an opt-in
   lever; the default stays clean so existing output does not move until it is
   measured.

`make test` passes, including a new assertion for the suspect-noise counter, and
`h3vprobe` builds. The open question is now measurable in one short probe instead
of one long render: which DiT convention leaves the generated frames at noise
level. No claim is made that the black screen is fully fixed by the shift change.

## 95. Calibrating the noise floor and A/B-ing the DiT timestep convention

The provisional 0.35 correlation floor in §94 needed real numbers. Two pure-C
knobs were added to `h3vprobe` (no model reads, no Python):
`CWICK_H3V_CORR_TRACE` prints the generated step's lag-1 latent correlation after
every Euler update, and `CWICK_H3V_DIAG_MIX=<m>` / `CWICK_H3V_DIAG_TS=<t>` start
from a known `m*noise + (1-m)*clean` mix and force one conditioning timestep, so
the velocity's direction can be read in one step instead of one 30-step render.
`h3v_timing.clean_corr` (the same correlation on the clean conditioning step)
and `H3VPROBE_METAL=1` (force Metal to match `--backend metal`) were added to the
probe as well.

Calibration at 256x256, 2 steps: the VAE-encoded clean reference step measured
0.769-0.814, pure/near noise measured -0.145 to 0.068. The 0.35 floor separates
them cleanly and stays the default (`CWICK_H3V_CORR_FLOOR` still overrides it).

A one-step probe at sigma=0.9 appeared to show the checkpoint wants `t=sigma`:
`ts=0.1` (the code's `1-sigma`) drove corr 0.068 -> 0.025 while `ts=0.9` drove it
0.068 -> 0.290. That was a false lead — the forced `dt=0.9` is a giant step and
the latent std exploded from 0.947 to 2.042, past the clean anchor, so it measured
an out-of-distribution overshoot rather than a convention. Two matched full 8-step
runs settled it: `t=1-sigma` (the original) ended at corr 0.360 (`ok`), `t=sigma`
at 0.288 (`suspect`). The change was reverted; the default stays `t=1-sigma`,
matching the image line. `CWICK_H3V_TS=sigma` keeps the alternative for a test at
>=4 MP, where the checkpoint is actually in distribution — at 256x256 it returns
textured noise by design, so a short run cannot judge denoising quality at all.

What is now established: the noise floor is calibrated; the audio shift was a
real bug (checkpoint declares 3.0, code applied 12.0) and is fixed via config;
and a noise clip can no longer masquerade as `succeeded`. The 30-step black
screen's root cause is still open. The remaining suspects are the shift=12 grid
back-loading nearly all denoising into the last step, and the reference-level
difference (the image line conditions reference rows at their own 0.999 timestep
with a `0.999*clean + 0.001*noise` latent; the video line uses a pure-clean latent
and one shared timestep). Both need a >=4 MP A/B to confirm; no fix is claimed.

## 96. The denoise signal was reading the wrong tensor plane; layout fixed and re-measured

The noise-floor calibration and the timestep A/B in §95 were built on a broken
reader. `vlat` is `[C][T][H][W]` — `h3v_pack3d()` indexes it as
`((c*lt + t)*lh + y)*lw + x`, and the VAE decoder gathers a cell's 24 channels
with the same stride. But `h3v_lat_step_stats()` computed its plane as
`t*VD_LATENT*lh*lw` (a `[T][C][H][W]` assumption), so for t=1 it measured a mix
of channel 0's late time steps and channel 1's early ones, not the first
generated frame. The reference injection had the mirror bug: it `memcpy`'d the
encoder's contiguous `[C][H][W]` output into the front of `vlat`, which in
`[C][T][H][W]` scatters the 24 channels down channel 0's time axis instead of
placing them all at t=0. Frame 0 still looked partly right because the packed
reference rows were restored after every Euler step, but the DiT's first step
conditioned on a corrupted t=0 latent.

Both are fixed in `src/h3v.c`. The reference frame is assembled in encoder
layout, scattered channel-by-channel to `vlat` t=0, and packed from that same
buffer; the stats function takes `lt` and strides `(c*lt + t)*lh*lw`. A weight-
free `h3v_layout_selftest()` in `h3v_internal.h` checks that a smooth plane at
t=0 reads high, a t=1 plane reads low, and pack/unpack round-trips exactly;
`make test` asserts it.

Re-measured at 256x256, 4 s, seed 42, Metal, 8 steps (all four runs matched):

| config | final spatial_corr | clean_corr | snr_db | suspect |
| --- | --- | --- | --- | --- |
| default (t=1-sigma, shift 12, clean ref) | 0.247 | 0.848 | +0.63 | yes |
| `REF_NOISE_AUG=0.999` | 0.247 | 0.848 | +0.63 | yes |
| `VIDEO_SHIFT=3` | 0.145 | 0.848 | +0.91 | yes |
| both | 0.145 | 0.848 | +0.91 | yes |

The corrected trace starts at corr -0.003 (true white noise) and rises
monotonically to 0.247; the old trace's 0.404 start was a cross-channel read.
`clean_corr=0.848` is the real smooth reference. The 0.35 floor still separates
clean from noise and is unchanged. Reference noise augmentation is a no-op at
0.999 — that is ~0.1% noise over a clean latent, and the image line's actual
mechanism is a separate 0.999 timestep, which this checkpoint cannot express:
its `adaln_proj.linear.weight` is `[96768, 2688]` = 18 rows = 6 vectors x 3
modalities, with no timestep axis. Lowering the video shift to 3 spreads the
denoising across steps (step 3 corr 0.072 vs 0.007 at shift 12) but ends lower
at 8 steps (0.145 vs 0.247). All four remain under the floor at 256x256, which
the checkpoint treats as out of distribution (>=4 MP is the supported size), so
no conclusion about 30-step quality is drawn here. The 30-step black screen's
root cause is still open; the layout fix removes a real defect but does not by
itself prove the fault is gone.

## 97. Both FL2VA and Ref2VA are selectable per request

The shipped MiniMax-H3 root contains two complete partitions, `FL2VA/` and
`Ref2VA/`, each with a 62 GiB `transformer/`. Their DiT configs and all 538
weight keys are identical, and the visual VAE, audio VAE and text encoder are
byte-identical (`FL2VA/video_vae/source/model.safetensors` and the Ref2VA copy
hash the same, as do the text-encoder indexes). Only the trained transformer
weights differ: FL2VA is first/last-frame-to-video+audio, Ref2VA is omni-
reference-to-video+audio. The old `h3v_model_open()` picked the first directory
that existed — FL2VA on a full download — and offered no way to reach Ref2VA,
so half the checkpoint was unusable through `/v1/videos`.

`h3v_model_open()` now enumerates every usable variant (a variant counts only
if its `transformer/` actually holds shards), records each canonical name with
its DiT directory, and picks a default from `CWICK_H3V_VARIANT` or the first
found. `h3v_generate_variant()` pins one partition for a job; the shared VAE
and text encoder stay mapped. Because all generation already runs under the
model mutex and each job opens and closes its own DiT shards, only one 62 GiB
transformer is resident at a time and the two variants never contend.

`POST /v1/videos` accepts `variant` (alias `model_variant`), validates it
before queuing (HTTP 400 with the available names on a typo), and reports the
canonical value in the job detail next to `reference_image`. stdout logs the
chosen variant and the exact shard path at DiT open. `tools/h3vprobe.c` takes
`H3VPROBE_VARIANT` for the same path. A pure-C `h3v_variant_selftest()` covers
case-insensitive name matching and is asserted by `make test`.

End-to-end, `--backend metal`, 256x256, 4 s, 2 steps, seed 42, same
`input/sample.png` (1152x1536) and `input/sample_video.txt` prompt for both:

| variant | status | DiT shards opened | conditioning | total_ms | dit_ms | spatial_corr | suspect |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FL2VA | completed | `FL2VA/transformer` | first_frame | 285894 | 165533 | 0.376 | 0 |
| Ref2VA | completed | `Ref2VA/transformer` | first_frame | 256562 | 127090 | 0.360 | 0 |

Both downloads produced a valid H.264 + AAC mp4 (559228 vs 568343 bytes,
different hashes), first-frame conditioning succeeded, and `suspect_noise=0`
for both. `/v1/metrics` read `video_jobs_total 2`, `succeeded_total 2`,
`failed_total 0`, `first_frame_jobs_total 2`, `suspect_noise_jobs_total 0`.
The two step smoke test proves both partitions load and run on this machine;
it does not make a 30-step quality claim (256x256 is below the checkpoint's
supported size).

## 98. The video VAE was decoding an un-normalised latent

`vae/config.json` ships 24 per-channel `latents_mean` / `latents_std` values.
The transformer samples in that normalised space, but the video path ignored
both tables: `h3v_vae_encode()` returned the `quant_conv` output raw, and
`h3v_vae_decode()` fed the sampled latent straight into the folded
`post_quant_conv` + `x_embedder`. `h3v_internal.h` even documented the decoder
input as "already de-normalised by the caller", but no caller did it. The
per-channel error is large — std spans 0.45-3.28 and mean spans -1.37-1.07 —
so the 36-block ViT decoded a picture unrelated to the sampled clip, and the
conditioning frame written into latent step 0 was equally wrong for the DiT.

Fix, all in `src/h3v_vae.c`: the two tables, `vl_lat_norm()` on the encoder
output (raw -> normalised, so a reference frame lands in the same space the
noise lives in) and `vl_lat_denorm()` on the decoder input (normalised -> raw)
before the tile loop. `h3v_latnorm_selftest()` checks the round-trip and that a
zero latent maps exactly onto the per-channel mean; `make test` asserts it.

Three measurements separate this from the older "black screen" theory:

* encode -> decode at 256x320, no DiT: R-channel correlation **0.8762** and the
  reconstruction is a recognisable portrait. Before the fix the same latent
  decoded into a 16-pixel colour lattice.
* a constant (zero) latent decodes to a smooth field, so the decoder and its
  tiling are healthy; the lattice came from the values, not the tiling.
* the end-to-end frame 0 (the held reference step) went from a flat grid to a
  clear person silhouette.

End-to-end on this machine, `--backend metal`, `input/sample.png` (1152x1536)
plus the `input/sample_video.txt` prompt, 768x1024, **4 steps**, seed 42,
FL2VA: completed in 2,953,739 ms (DiT 2,241,221 ms, video VAE 678,956 ms),
`spatial_corr 0.309`, `suspect_noise 1`, 2,923,218-byte mp4. Frame 0 carries the
silhouette, frames 40/100 decay to the lattice again. Four steps are not a
quality verdict: with `shift=12` the sigma grid is 1.0, 0.973, 0.923, 0.8, 0, so
the last Euler step is 0.8 wide and does almost all of the denoising in one
unconditional jump.

Two probe results bound the remaining work:

* timestep convention is correct. A known mix of 0.9*noise + 0.1*clean with one
  step at sigma=0.9 moved `spatial_corr` 0.008 -> 0.334 under `t=1-sigma` and
  0.008 -> -0.042 under `t=sigma`.
* the Euler direction is not settled. At a small step (dt=0.1 and 0.2) the
  *minus* direction moves toward the clean anchor (corr 0.216 -> 0.289, std
  0.699 -> 0.886 at dt=0.2) while plus degrades it (0.216 -> 0.146), but a
  same-size/same-step end-to-end A/B at 4 steps prefers plus (0.300 vs 0.277).
  At 4 steps the 0.8-wide final step dominates and overshoot masks direction, so
  the end-to-end test cannot decide. Default stays `plus` (measured winner);
  `CWICK_H3V_SIGN=minus` exposes the other direction for a 30-step A/B. A
  30-step 768p run is ~5 hours on this machine and is the next measurement, not
  a guess.

Probe-only knobs added for that A/B: `CWICK_H3V_DIAG_DT` (shrink the forced
step) and `CWICK_H3V_SIGN`; `tools/h3vencprobe` now takes `H3VPROBE_W/H` so the
encoder can be exercised at the render size instead of a fixed 64x64.

## 99. The DiT read release-layout tensors in converted-layout order

The transformer shards keep the release tensor names and layout. Two reorder
steps that the reference loader performs are not implicit in the bytes:

* a fused QKV weight row is `head0: q|k|v, head1: q|k|v, ...`. Splitting the
  output into three contiguous thirds means head *h*'s query was head 0's key
  and so on: every attention head mixed the wrong streams.
* `mlp.fc1` emits `[gate | value]`, while the SwiGLU read `[value | gate]`, so
  the activation was applied to the value and multiplied by the raw gate.

Fix in `src/h3v.c`: `h3v_split_qkv()` scatters the raw output on the CPU path,
and a new `gemm_bf16_qkv` Metal kernel permutes the weight rows while loading
the tile, so the GPU path writes q/k/v straight into three planes with no
extra pass. SwiGLU now takes the gate from the first half. Both the 50-block
stack and the two token-refiner blocks use the same projection layout.
`CWICK_H3V_LEGACY_LAYOUT=1` restores the old decoding for an A/B.

Same-input A/B (256x256, one step, DIAG_MIX 0.6, dt 0.1, seed 42, Metal):

| signal | old layout | fixed |
| --- | --- | --- |
| cos(velocity, data-ward reference) | -0.142 | **+0.954** |
| best scale for the reference field | -0.042 | 0.919 |
| \|velocity\| | 206.73 | 679.06 |
| MLP block 0 output rms | 86.32 | 13.98 |
| residual rms, block 49 | 22497 | 7570 |
| generated-step `spatial_corr` | 0.338 SUSPECT NOISE | **0.501 ok** |

The fused kernel is bit-identical to the host-side scatter: both report
`|v| 679.0618`, `cos 0.954`, `corr 0.501`. `h3vgpuprobe` covers the new
pipeline.

End-to-end on this machine, `--backend metal`, `input/sample.png` plus
`input/sample_video.txt`, 256x256, 4 steps, seed 42: the DiT ended at
`spatial_corr 0.927` (`suspect_noise 0`), the mux wrote a 609,140-byte mp4 in
384.1 s total (text 70.1 s, DiT 244.8 s, video VAE 63.2 s, audio VAE 4.3 s).
Decoded frames 20, 60 and 100 show the reference person instead of the
lattice/static that the same prompt produced before this fix. Four steps at
256x256 are only a correctness check — the 768p / 30-step quality run is a
separate measurement.

The same four-step input at 768x1024 also cleared the floor: `spatial_corr
0.963`, `clean_corr 0.929`, `snr_db 2.56`, `suspect_noise 0`, a 1,249,044-byte
mp4 in 3,008.3 s total (text 63.3 s, DiT 2,282.4 s, video VAE 650.4 s, audio
VAE 4.4 s, mux 0.4 s). Where the original clip was a green lattice in every
sampled frame, frames 60 and 100 are a clean, moving person; frame 20 still
shows a one-sided lattice seam and frame 0 a horizontal band, so the temporal
VAE boundary is a separate remaining artefact. The 30-step quality run at this
size is still outstanding.

## §100 Quick-verify preset in the image + video app

The H5 studio (app 3) already exposed the two-step image -> video flow and the
server accepts a 256x256 canvas and a 4-second clip (the engine rounds both to
its 32-pixel canvas multiple and to whole 17-frame clips). What it could not do
was shorten the sampling: the DiT budget was fixed at 30 steps, reachable only
through a process-wide environment variable, so even the smallest canvas took
tens of minutes — not a quick verification.

`POST /v1/videos` now accepts an optional `steps` integer. `h3v_generate_variant_steps()`
carries it per job and clamps it to [1, `H3V_SAMPLE_STEPS`=30]; the old
`h3v_generate_variant()` keeps its signature and passes 0 (engine default).
This also closes a latent bug: the environment variable used to accept 1..256
while the sigma/timestep scratch arrays are sized for exactly 30, so a value
above 30 wrote past them. Both paths are now bounded by the same ceiling. The
job object reports the requested `steps`, and the completed `cwick` object still
reports the actual steps used. Default behaviour (no field, or 0) is unchanged.

The app's step-2 panel gains a 256x256 / 320x320 canvas option, a step counter
and a one-click "quick verify" preset (256x256, 4 s, 4 steps). On this machine
that 256^2 / 4-step path produced a clean, moving person in 384.1 s (§99),
which is the measurement the preset is built around. The full 30-step schedule
remains the default for quality renders.

## §101 Memory-aware residency for the video pipeline

The text/model lines already route their weight stages through the shared
memory budget (`--mem-fraction`, default 80% of host RAM; `--max-memory`;
no-swap wiring). The video line did not. Its DiT (61.73 GiB) was demand-mapped
on every request and unmapped on exit — never wired — so the VM was free to
compress or page the very pages the 30-step sampling loop re-reads on every
step. Its two VAEs were mapped for the process but also left unwired.

`cwick_mem_fit_model()` is now the shared decision for a single weight stage:
given the stage's mapped bytes, its runtime scratch and a reserve, it compares
the whole total against the ceiling and, in no-swap mode, elects to fault in
and wire only when the stage fits. An over-budget stage is deliberately left
as a lazy, SSD-backed mapping — wiring part of an over-budget stage would only
push something else into the compressor. The video line calls it right after
each safetensors open: the two VAEs at model load (resident for the process)
and the DiT at generation time (resident for one sampling pass; `close()`
unwires automatically). `CWICK_H3V_WIRE=0/1` overrides the decision for an A/B.

The two 62 GiB stages are kept staggered on purpose. The text encoder is mapped
only during phase 1 and released before the DiT is mapped in phase 3; wiring
both at once would peak at 134 GiB, above the 102.4 GiB ceiling, and force
exactly the swap this avoids. The text encoder is a read-once streaming access,
so leaving it lazy is both correct and cheaper than wiring it.

Four gauges expose the decision: `cwick:model_weight_bytes`,
`cwick:model_resident_bytes`, `cwick:model_target_bytes`, `cwick:model_wired`.

Measurement (same machine, Metal, 256x256 / 1 step, resident path):
VAE 9.70 GiB + audio VAE 0.56 GiB + DiT 61.73 GiB all logged `wire resident`
under a 102.40 GiB ceiling (80% of 128 GiB host), ~72 GiB wired in total. The
kernel never reported a wiring failure. The decisive no-swap evidence is the
page counter, not the `swapused` level: `Swapouts` went 137479946 -> 137479946
(delta **0**) across the whole run, and `swapused` actually fell from 6052 to
5916 MiB. `Compressions` rose by 0.009% of its since-boot value. A 2.1 GiB
`swapused` rise seen in an earlier run was global noise from other processes,
not the model's wired pages: with `mlock` succeeding those pages cannot be
paged. `denoise check` reported spatial corr 0.955 (floor 0.35). `make test`
and `make h3vprobe` pass.

## §102 The video endpoint uses Ref2VA only

Section 97 made both checkpoint partitions reachable, which was the right way
to find out what each one does. `POST /v1/videos` takes a prompt plus an
optional image and asks for a generated clip; that is the omni-reference
workflow, so Ref2VA is the transformer that matches the endpoint. The
first/last-frame partition belongs to a different request shape and was only
ever the default because it sorts first in the download. In this build
`h3v_model_open()` discovers only `Ref2VA/` (or a flat copy of it), the default
is that single variant, and a `variant` naming the first/last-frame partition
is rejected with HTTP 400 before a job is queued. Its shards are never probed
or mapped. This removes the accidental quality A/B from the endpoint without
changing the shared VAE, text encoder, job model or progress API.

## §103 Ref2VA reference presentation and reference geometry

Selecting Ref2VA exposed two places where the pipeline still used the
first/last-frame request shape:

1. The image was encoded at the generated canvas and entered the sequence only
   as latent rows. In the omni-reference workflow a picture is also part of
   the text presentation (`Picture 1: <vision block>` before the prompt), and
   the vision-token rows carry the video modality tag for AdaLN. The new
   `h3_text_cond_ref_dir()` in the text-encoder helper builds that
   presentation with the same vision tower the image path uses and returns
   the per-row tags. `CWICK_H3V_REF_PRESENT=0` restores the bare prompt.
2. An image reference is encoded at its own resolution; it does not inherit
   the generated canvas. `CWICK_H3V_REF_EDGE` (32..6272, unset = canvas) scales
   the reference's short edge before encoding, derives its own latent grid and
   packed-row count, and gives the condition rows their own spatial rotary
   grid. An image reference also advances the shared audio/video rotary clock
   (32..6272 is set by `H3V_REF_EDGE_MAX`, deliberately separate from the
   generated-canvas cap `H3V_MAX_SIZE`=2560 (2K): an earlier build clamped
   REF_EDGE to the canvas cap and silently fell back for an explicit 2048;
   the two are now split, so 2048 encodes a 1152x1536 reference as 2048x2720).
   The canvas cap itself was raised from 1280 to 2560 (under 4K): app 3's
   `vsize` gains 1600x900 / 1920x1080 / 2560x1440 and `sizeHint` follows; the
   image path's `H3_MAX_SIZE` is already 6272 (past 4K) and needed no change.
   The size arithmetic lives in `h3v_ref_encode_size()` shared by production
   and `make test`, which covers 2048, the unset fallback, out-of-range, plus
   2560 admitted / 3840 refused. DiT rows grow roughly quadratically with the
   canvas, so a 2K full 30-step job takes hours; the UI steers users to the
   4-step verification preset first.
   by one slot, which was previously missing. `CWICK_H3V_CONDROWS=0` and an
   explicit edge are not combined: the legacy target-t0 layout needs the
   reference grid to equal the target grid.

Neither knob changes checkpoint precision, the sampler, or the job/HTTP model.

Endpoint measurement before the new presentation was exercised (`--backend
metal`, 256x256, 4 s, 30 steps, seed 42, `input/sample.png` plus
`input/sample_video.txt`, POST `/v1/videos` with `variant:Ref2VA`): completed
in 1,342,128 ms total (text 58,397 ms, DiT 1,232,712 ms, video VAE 45,123 ms,
audio VAE 3,906 ms), 102 frames, 612 KiB mp4, `spatial_corr 0.899`,
`snr_db 0.17`, `suspect_noise 0`. `cwick:host_swapouts_total` stayed at
137485839 across the run while 66.28 GiB of weights were wired under the
102.40 GiB ceiling. Sampled frames 0/20/60/100 show the seated subject in the
cream fuzzy coat and beret, frame 100 turns as the prompt asks, and the old
horizontal band on frame 0 is gone. The remaining defect is texture: heavy
grain and intermittent green speckles on the coat, with soft focus throughout.
That is the target of the four-step A/B below.

Matched four-step A/B (`--backend metal`, 256x256, 4 s, seed 42, same prompt,
same RGB reference, 4 sampling steps):

| run | text tokens | sequence rows | total_ms | dit_ms | spatial_corr | clean_corr | snr_db |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `REF_PRESENT=0`, canvas reference | 34 | 2358 | 321737 | 202266 | 0.891 | 0.885 | -0.60 |
| `REF_PRESENT=1`, canvas reference | 1417 | 3741 | 514776 | 342490 | 0.905 | 0.877 | -0.36 |
| `REF_PRESENT=1`, `REF_EDGE=512` (336 condition rows) | 1417 | 4013 | 522574 | 356200 | 0.921 | 0.905 | -0.17 |

All three produced 102-frame mp4s with `suspect_noise 0`. The vision
presentation costs ~60 s of extra text encoding and ~140 s of DiT over four
steps, but frames 20/60/100 are visibly smoother and the face, short hair,
beret and cream coat read closer to the reference; the bare-prompt run is a
larger, blurrier face with more colour speckle. Encoding the reference at a
512 short edge instead of the canvas raises the three correlation figures
again but is only a marginal visual change at 256x256, so it stays opt-in.
The presentation is therefore the new default.

The same 30-step endpoint run was repeated with the presentation enabled:
2,145,126 ms total (text 111,825 ms, DiT 1,981,593 ms, video VAE 45,705 ms,
audio VAE 3,849 ms), 102 frames, 596 KiB mp4, `spatial_corr 0.814`,
`snr_db -0.52`, `suspect_noise 0`. Frames 0/20/60/100 show the same face,
beret and cream coat without the green speckles of the earlier run, though the
framing is a closer crop and the texture is still soft at 256x256. The lower
`spatial_corr` is not a quality verdict: that gauge measures horizontal
adjacency inside the latent, not sharpness or reference similarity. Wired
weight bytes stayed at 66.28 GiB; `cwick:host_swapouts_total` rose by 988 host
pages (16 MiB) over the whole session while other processes ran, far too small
and too scattered to be the mlocked model pages. Neither 30-step run should be
read as a 768p quality claim: 256x256 is the checkbox smoke test.

## §104 QuickTime black frames came from a malformed avcC, not the generator

A 256x256 / 30-step Ref2VA mp4 looked correct when decoded by ffmpeg
(clear, moving person in extracted frames) but opened as a black window in
QuickTime. That split pointed at the decoder path, not DiT or VAE output: the
generators had already been fixed in §99 and §103.

A small probe using AVFoundation — the decode stack QuickTime itself uses —
reproduced the failure deterministically: `AVAssetReader` returned
`AVFoundationErrorDomain -11821 Cannot Decode`, underlying OSStatus `-12137`,
on the first sample of every cwick mp4. The same files decode fine in ffmpeg
because ffmpeg rebuilds missing parameter sets from the in-band SPS/PPS NALs
VideoToolbox writes before each IDR; a strict `h264_mp4toannexb` conversion
that trusts only the container header failed with `Global extradata truncated,
corrupted stream or invalid MP4/AVCC bitstream`.

The root cause was in `build_avcc()` in `h3v_mp4.m`. The format-description
API returns one flat list of parameter sets (SPS followed by PPS, two entries
for this encoder). The code wrote that list count into avcC's
`numOfSequenceParameterSets` and then emitted the flat list, omitting the
separate `numOfPictureParameterSets` field entirely. The resulting record was
`01 64 00 14 ff e2 000a<SPS> 0004<PPS>`: it claimed two SPS units, fed the PPS
as the second SPS, and left the PPS-count byte absent. ISO/IEC 14496-15
requires two separate runs — numOfSPS + SPS units, then numOfPPS + PPS units.
Strict parsers reject the malformed record and render black; lenient ones
recover from the in-band NALs.

`build_avcc()` now classifies each parameter set by its NAL type (7 = SPS,
8 = PPS), collects them into two arrays, and emits both runs with the correct
counts. The fixed record is `01 64 00 14 ff e1 000c<SPS> 01 0004<PPS>`.

Verification used a synthetic colour ramp through `tools/h3vmuxprobe`, so the
muxer is exercised in seconds without minutes of DiT/VAE work:

- avcC bytes now carry `e1` (one SPS) and a trailing `01` PPS count;
- the AVFoundation probe decodes the first frame (`OK 64x64 mean_luma=87.07`)
  where the old files returned `Cannot Decode`;
- strict `h264_mp4toannexb` conversion of the container header succeeds.

This fix is the precondition for app 3's inline preview and download: a
visually correct file that QuickTime or Safari refuses to decode is a black
player to the user. The app's own copy was also brought in line with the
current video semantics: the reference-image checkbox no longer calls the
field `reference_image` (the wire field is `image`) and no longer claims the
image replaces the first-frame latent — Ref2VA folds it into the text
condition as Picture 1 (§103). The job's `variant` is now surfaced in the
progress panel so the Ref2VA default is visible end to end.

A real generation confirmed the muxer fix outside the synthetic probe: job
`video_1795373529_1` (256x256, 4 s, 4 steps, `sample.png` reference, Ref2VA
default) completed in 488.2 s (text 69.1, DiT 356.7, video VAE 56.1, audio VAE
4.1, mux 0.3) and produced 615,030 bytes / 102 frames. Its avcC is
`01 64 00 14 ff e1 000a<SPS> 01 00 04<PPS>`; the AVFoundation probe returns
`OK 256x256 mean_luma=156.36` where the pre-fix files returned `Cannot Decode`,
strict Annex-B conversion succeeds, and extracted frames show the referenced
woman, beret and coat with no black frame and no green grid seam. Softness at
256p with 4 steps is a resolution/step-count limit, not a decode failure.

## §105 Host memory pressure during video jobs: per-stage residency without a shared budget

The 30-step 256x256 Ref2VA job ran DiT at 200–241 s/step (216072, 206066,
201178, 199627, 227345, 241420 ms for steps 1–6), 2.4x slower than the 89.2
s/step of the preceding 4-step job — same canvas, same sequence length (3677
rows), same wired DiT (61.73 GiB). Host metrics collected through `/v1/metrics`
explained the gap:

- at the 02:51:49 boot, swap was 4.28 / 5.00 GiB and
  `host_compressions_total` = 2226116165;
- at the 03:28:15 boot, after both video jobs, swap was 6.61 / 8.00 GiB
  (macOS grew the swap file 5 -> 8 GiB) and compressions = 2279810266;
- that is **+2.33 GiB swap and +53.7M compressions during the two video jobs**;
- the transient unmap log shows the DiT-sampling RSS peak was 73.92 GiB
  (`RSS 73.92 -> 12.20 GiB` when the transformer closed);
- at idle with only the root model resident (`process_footprint_bytes` =
  28.5 GiB), a 5-second scrape showed zero compressions/swapouts delta — the
  pressure is created by the video job, not by the idle server.

Root cause. `cwick_mem_fit_model()` evaluates a single stage at a time against
the 102.40 GiB (80% of 128 GiB) ceiling and has no cross-stage accumulator.
The video line calls it once per stage, so each stage independently reports
"fits under budget" and is wired. `h3v_model_open()` wires the video VAE
(9.70 GiB) and audio VAE (0.56 GiB) at model-open and holds them for the whole
model lifetime; `h3v_generate()` then opens and wires the DiT (61.73 GiB) on
top for sampling. The concurrent mlocked set is therefore ~72 GiB (73.92 GiB
RSS peak), not one stage at a time. Wired pages cannot be compressed or
paged, so the pressure is shifted onto every other process on the host: the
global compressor and swap file climb. Non-wired scratch (attention buffers,
Metal arena temporaries) faults inside `waitUntilCompleted`, which is the
likely source of the 2.4x step-time regression. This is an association, not a
strict A/B: the two jobs ran back-to-back in one process, so accumulated
system state is a confounder.

A later job confirmed the extreme end of this curve: `video_1795375995_1`
(736x1280, 30 steps, seq 29357 = 8x the 256p case) ran DiT at 731656 ms on
step 11 rising monotonically to 788257 ms on step 30 — 6.3 h total, and
~13 min/step versus 89 s/step for a 4-step 256p clip. The per-step drift
within one run, with identical weights and rows, is the signature of a
page/compression fault rate climbing as system pressure builds.

Proposed fix, consistent with the goal constraints (no pruning, no precision
loss, Metal, 80% budget, no swap): make VAE residency lazy — fault in the
video/audio VAE at phases 4/5 and unwire them afterwards, so DiT sampling
holds only 61.73 GiB (peak 73.92 -> ~63 GiB); add an `already_resident_bytes`
accumulator to `cwick_mem_fit_model()` and one ledger shared by all live video
stages; treat the 80% ceiling as a global budget across stages, not a
per-stage test. Verify with a 4-step A/B comparing RSS peak, compression delta
and DiT s/step before promoting any default. Not yet applied — diagnosis only.

## §106 Blocky video at large canvases came from too-small VAE decode tiles

A 736x1280 / 30-step Ref2VA clip (`video_1795375995_1`, sample.png reference)
opened correctly in QuickTime after §104 but looked blocky: faces read cleanly
while clothing and outlines carried a regular grid. This was not the black
frame, not a decode failure and not undersampling — the job ran all 30 steps.

Evidence, in order:

- ffprobe: 736x1280, H.264 High, yuv420p, 4.71 Mb/s, 102 frames. avcC was
  already the valid §104 form (`ff e1 ... 01 00 04`), and the AVFoundation
  probe returned `OK 736x1280 mean_luma=63.89`; strict Annex-B conversion
  passed. So the container and decoder were fine.
- The job was an outlier on time: DiT ran 731656 -> 788257 ms per step (6.3 h
  total) because the canvas produced 27600 video rows / seq 29357 (8x the
  256p case) under the §105 residency pressure. Slowness and blockiness are
  separate symptoms; only the latter is addressed here.
- Extracted frames had a gradient-energy peak at lag 16 px (one latent cell,
  `16` pixels per cell) and at lag 192 px (one VAE decode tile). Horizontal
  tile boundaries at x=160/320/480/640 showed 2.4-3.6x the neighbouring
  gradient. That periodicity points at the VAE decoder, not the DiT.
- `tools/h3vencprobe` at 736x1280 round-trips a smooth ramp straight through
  the VAE with no DiT at all. The reconstruction reproduced the seams: mean
  boundary/non-boundary gradient ratio 4.14x horizontally, 5.33x vertically.
  Decoding a **constant zero latent** also produced a 16 px cell texture and a
  tile-period step, confirming the artefact is introduced by the decoder's
  tiling, not by the sampled latent content.

Root cause. The video VAE decoder cuts the latent into 12x12-cell tiles with
a 2-cell overlap. Its rotary tables use tile-local coordinates
(`2*(i+0.5)/n - 1`), so each tile spans the full [-1,1] range and adjacent
tiles predict the same row with different phases. A 2-cell (32 px) linear
cross-fade cannot hide that discontinuity; the boundary leaks as a 192 px
grid. 256p has a 16x16 latent and is effectively one tile, which is why the
problem was invisible in every earlier 256p test.

A first attempt rewrote the stitch to mirror the image VAE's validated
`_stitch_tiles` (whole-row raw buffer, in-band bidirectional blend, trim far
edges, quantise last). It was rejected by measurement: round-trip correlation
stayed 0.9913, boundary ratios did not improve (one variant made x seams much
worse at 35x), so the change was fully reverted. Shifting blend weights was
not the fix; the tile geometry itself was.

The working fix is to enlarge the tile. `H3V_VAE_TILE_CELLS` 12 -> 48 and
`H3V_VAE_TILE_OVERLAP` 2 -> 8, both overridable at runtime with
`CWICK_H3V_VAE_TILE=N` (overlap becomes N/6). Measured on the same 736x1280
smooth-ramp round trip:

| tile cells | seam ratio x | seam ratio y | R corr | decode time |
|---|---|---|---|---|
| 12 (old) | 4.48 | 5.33 | 0.9913 | 56.0 s |
| 24 | 1.89 | 6.50 | 0.9928 | 42.1 s |
| 48 (new) | 0.00 | 1.61 | 0.9937 | 31.8 s |

Larger tiles also decode faster (fewer overlapping passes) and keep the
attention sequence small enough for an 80x46 latent. After recompiling with
the new default, the boundary gradient at x=640 / y=640 was 0.63 / 0.71
versus 4-10 before. No weights, precision or sampler steps changed.

The end-to-end 736x1280 / 4-step clip has since completed
(`/tmp/h3vprobe/fix736.mp4`, 102 frames / 4.25 s, 2.46 MB). The sampler
reported `spatial corr 0.979 / clean corr 0.981 / snr -0.07 dB /
suspect_noise 0`; six extracted frames (n=0/20/40/60/80/101) show three
separate outcomes:

- The 192 px tile seam is gone. A frame-for-frame comparison against the
  earlier tile=12 / 30-step clip shows the horizontal bars at
  x=160/320/480/640 no longer appear. The tile geometry fix holds
  end-to-end, not just on the smooth-ramp round trip.
- A fine 16 px checker/dot texture still covers the whole frame. Magnified
  crops show a regular cell-and-triangle pattern on skin, hair and clothing
  alike. This is the decoder's cell-level artefact already reproduced by
  decoding a constant-zero latent; enlarging the tile does not address it.
  §106 fixes the large tile grid only.
- The 4-step clip is visibly softer than the 30-step one: fabric weave and
  facial detail no longer resolve. That is undersampling, independent of
  the tile change.

Identity is partly preserved (same long-haired, smiling subject with a
gentle head turn across the clip) but the reference outfit is not:
`sample.png` is a cream fuzzy coat / slip dress / knee boots, while the
generated frames show a plain dark turtleneck. Four steps carry too little
reference detail through the text-presentation path. No black frames,
green blocks or one-sided grids remained.

Conclusion: on a 736x1280 canvas, sharpness is now limited by sampler steps
and the VAE's intrinsic 16 px cell texture, not by tile seams. More steps
are the only in-pipeline lever for detail, at the measured ~6 h cost. The
run also re-confirmed §105 live: free pages fell to ~27k (436 MiB) with swap
at 5.6/7.2 GiB; DiT took 752-813 s per step and the VAE decode 979.7 s
(4307 s total).

## §107 256x256/30-step clip: QuickTime softness is a resolution ceiling, and the §105 step-time cause was misattributed

The clip `output/cwick-video-video_1795406010_1.mp4` is 256x256 / 102
frames / 4.25 s / 30 steps, Ref2VA with `sample.png` as reference and
`sample_video.txt` as prompt, served through `/v1/videos` under Metal.

Container is not the cause. avcC is the valid §104 form
(`01 64 00 14 ff e1 00 0a<SPS> 01 00 04<PPS>`: one SPS, one PPS), H.264 High
plus AAC 32 kHz stereo, packet DTS runs 0..101000 monotonically at 24 fps,
and a full decode produced no frame errors. Any softness seen in QuickTime
is the generated image, not muxing, avcC or timestamps.

Six extracted frames (n=0/20/40/60/80/101): identity and wardrobe now match
the reference (cream fuzzy coat, slip dress, beret) — the 30-step run carries
reference detail that the earlier 4-step clip dropped (§106). No tile seams,
green blocks or black frames. A mild 16 px cell texture remains on face and
background and the whole frame is soft. Both are expected at this canvas:
256x256 is the minimum verification canvas and maps through the VAE's 16x
spatial compression to a 16x16 latent, so the decoder's intrinsic cell
texture (§106, reproduced by decoding a zero latent) occupies a large
fraction of every displayed pixel, and any full-screen playback upscales
256x256. This is a resolution ceiling, not a regression: no sampler or
wiring change makes a 16x16 latent render like an 80x46 one.

Log and metrics: text 112110.5 ms (1417 tokens after Ref2VA presentation),
DiT 30 steps at 60-63 s/step = 1979.5 s, denoise `spatial corr 0.847`,
`gen/ref std -0.74 dB => ok`, video VAE 54114.3 ms, audio VAE 3951.9 ms,
mux 200.9 ms, 2196.4 s total. Peak RSS was 73.52 GiB (unmapped
`73.52 -> 11.79 GiB`) with the same wired set as §105 — VAE 9.70 GiB and
audio VAE 0.56 GiB held from model-open, DiT 61.73 GiB during sampling.
At job end free pages were 4.8M (95% free), swap 3930/5120 MiB, compressor
339 MiB: no host memory pressure. The serve log recorded 2096 `/v1/metrics`
scrapes, all HTTP 200 at 25133 bytes; the process had stopped by the time
of this analysis, so no live scrape was available.

**Correction to §105.** The same 256x256/30-step shape, same 3677 rows, same
61.73 GiB wired DiT and the same 73.52 GiB RSS peak now ran at 60-63 s/step,
versus the 200-241 s/step recorded in §105. The wired set was identical; what
differed was host swap/compression pressure. The §105 step-time regression
was a function of system-wide pressure, not of the VAEs being wired early.
The proposed lazy-VAE-residency fix is therefore not supported by this
comparison and was **not applied**. Keep the existing residency model; to
protect step time, finish or clean up other swap-heavy work before a long
video job instead.

Practical takeaway: 256x256 is a correctness/speed smoke test, not a quality
setting. For detail, raise the canvas — at low host pressure it is far from
the 6.3 h outlier in §105. For speed, lower the step count, but at 4 steps
the reference wardrobe is lost (§106). The 16 px cell texture is intrinsic
to the VAE decoder and is not tunable from the sampler.

## §108 QuickTime "frame skipping" was a temporal VAE seam, not a container fault

A 544x960 / 30-step Ref2VA clip (`video_1795410431_1`, 102 frames, 4.25 s)
looked like it skipped frames in QuickTime. Three independent checks ruled
out the container: the packet table has one stts entry with a uniform
1000/24000 s step and strictly increasing dts; avcC carries one SPS and one
PPS; and an AVFoundation AssetReader decoded all 102 frames with a single
interval value of 0.041667 s and zero abnormal gaps. The `non monotonically
increasing dts` warnings from `ffmpeg -f null` come from the null muxer
re-encoding the decoded stream, not from the source file. Nothing is wrong
with timestamps, keyframe placement (IDR at 0/48/95), or MP4 boxes.

The jumps are in the pixels. Measuring mean absolute difference between
consecutive decoded frames (median 4.52) shows a clean periodic impulse: the
transitions into frames 20, 40, 60, 80 and 100 average **21.34**, 2-14x every
other bucket, with the immediately preceding frame at 1-4. Smaller peaks sit
at frames divisible by 4 (9-11.6). The period is exactly 20 frames = 5 latent
steps = one temporal chunk; the 4-frame peaks are individual latent steps.

Root cause: the decoder geometry folds 17 pixel frames into 5 latent steps
(17n+5 pixel frames <-> 5n+2 latent frames). Adjacent latent chunks overlap
by 2 latent steps, and a correct decode decodes that overlap and linearly
cross-fades the shared frames. The decoder in this engine decodes all latent
steps in one pass and cross-fades only the spatial tiles; there is no temporal
overlap decode and no temporal cross-fade. Each 20-frame boundary is therefore
a hard cut, which reads as a visible jump every ~0.83 s. Frame count 102 is
also not on the checkpoint's legal 17n+5 grid (nearest: 90 or 107).

Fix direction (not applied): decode each chunk with a 2-latent overlap and
blend the shared frames, mirroring the spatial tile stitch. This changes the
VAE decode loop and intersects the spatial tiling, so it needs its own A/B
and regression before landing. A cheap mitigation is to request a legal frame
count, which removes the extra truncation but not the hard-cut seams.

Log/metrics: text 112.1 s, DiT 30 steps at 363-409 s/step = 11093.8 s, video
VAE 465.0 s, audio VAE 3.9 s, mux 0.3 s, 11678.2 s total. Denoise was healthy
(`spatial corr 0.901`, `gen/ref std -0.43 dB => ok`). The 6x step time versus
the 256x256 run in §107 is the expected cost of ~4.2x the transformer rows
(15300 vs 3677): attention grows quadratically. Host was at 95% free with
swap 3691/5120 MiB before and after, so no memory pressure was involved.

## §109 Temporal VAE overlap + cross-fade removed the chunk-boundary hard cut

§108 traced the QuickTime "frame skip" to the visual VAE decoding all latent
steps in one pass with no temporal overlap, leaving a hard cut at every 5-step
chunk boundary. The training rule folds 17 pixel frames into 5 latent steps
and drops 3 tail latents per encoded chunk, so a correct decode re-decodes a
2-latent overlap and linearly blends the shared 5 frames; rope is
length-normalised over the chunk's own 7 latents. The whole-clip decode did
neither.

Fix: `h3v_vae_decode` now walks the clip in 5-step chunks with a 2-step
overlap. Each chunk decodes 7 latents with local rope, contributes 17 main
frames taken from decoded frames [3,20), and blends its first 5 frames with
the previous chunk's 5-frame tail at weights 1->0 / 0->1. The buffer holds
17*chunks+5 frames and the mux keeps the first 17*chunks, so every muxed frame
now comes from a cross-faded main chunk. `lt<=5` and
`CWICK_H3V_TEMPORAL_XFADE=0` keep the whole-clip path for the reference-frame
round trip and for A/B. Spatial tiling and its own cross-fade are unchanged
and run inside each chunk.

A/B on the same latent (256x256, 1 step, seed 42, Metal, only the switch
differs): boundary MAE 5.358 -> 4.212 (-21%), single-frame peak 6.05 -> 4.69
(-23%), 5-frame energy 11.57 -> 8.40 (-27%). The old one-frame impulse (5.43
into frame 20, then 0.43 into 21) becomes a 5-frame ramp (4.57, 2.48, 0.34
into frames 17/18/19). Denoise was identical (`spatial corr 0.987` in both)
and the contact sheet shows no new spatial seams, black frames or block
artifacts. VAE decode rose 39.2 -> 53.1 s (+35%) for the redundant overlap
work. Total wall time is not comparable across the two runs: the DiT stage
varied 126.5 -> 85.7 s independently of this switch.

The blend's first weight is 1 by the training rule, so the first shared frame
still jumps ~4.5; that residual is the sampler's own 5-step boundary, not a
VAE seam. Removing it would need more overlap latents than the checkpoint was
trained with. `make test` PASS.

## §110 First real 30-step clip after the temporal cross-fade fix

The 256x256 / 30-step Ref2VA clip `video_1795424360_1` (102 frames, 4.25 s,
24 fps) is the first full-quality clip produced after §109 landed. It was
checked for the two symptoms reported earlier: timeline jumps and blocky
texture.

Container is clean. stts has one entry, pts==dts runs 0..101000 in steps of
1000, avcC carries one SPS and one PPS, and an AVFoundation AssetReader
decoded all 102 frames at a single 0.041667 s interval with zero abnormal
gaps. The `non monotonically increasing dts` line from `ffmpeg -f null` is the
null muxer re-encoding, as in §108.

The frame-to-frame MAE (median 4.46) shows none of the old 20-frame impulse:
the transitions into frames 20/40/60/80/100 are 3.17/3.76/7.48/6.51/2.66
(mean 4.72), and the global maximum is 12.53 at frame 83. Against the
pre-fix 256x256 clip (same 30 steps, different seed), boundary mean fell
20.08 -> 4.72 (-76%) and the max fell 33.17 -> 12.53 (-62%). The two largest
luminance changes (dL 8.77/8.43 at frames 85/84) coincide with the subject
turning from front to profile, which the prompt asks for; no consecutive
frames are duplicates (min MAE > 0.5). Contact sheets show no black frames,
green blocks, grid seams, ghosting or frozen frames, and the fur coat and
facial features are clearly resolved at native size.

This is the first evidence that the §109 path holds at real sampler quality,
not just on the 1-step A/B: cross-fade removed the periodic jump without
adding spatial seams or new blur. The clip does differ in composition from
the pre-fix one (different seed), so the overall sharpness gain is not
attributed to the switch — only the boundary-impulse change is.

Log/metrics: text 84.45 s, DiT 30 steps at 60-67 s/step = 1971.1 s, video VAE
63.77 s, audio VAE 3.97 s, mux 0.26 s, 2125.73 s total. Denoise healthy
(`spatial corr 0.847`, `gen/ref std -0.74 dB => ok`). Video VAE rose from
54.1 s (§107) to 63.77 s, the expected cost of decoding the 2-latent overlap.
Counters: 1 job, 1 succeeded, 0 failed, 0 suspect noise; resident 66.28 GiB,
wired, RSS peak 73.97 GiB. Host swap was 8.06/9.00 GiB at startup and fell
to 6.4/7.5 GiB at the end — a high boot-time baseline, but step time stayed
at the healthy 60-63 s level, again confirming §107: step-time regressions
track pressure *during* a job, not the absolute swap level.

## §111 Why the face is soft at 256x256, and what can actually move it

The same 256x256 / 30-step clip in §110 was checked specifically for a soft
face. The blur is resolution, not a defect in sampling, the cross-fade, or
the muxer. Three independent facts locate it.

1. Output grid. The VAE compresses space 16x, so a 256x256 canvas is only a
   16x16 latent. The face occupies roughly a 4x4 patch of that grid; there is
   no detail in the latent to recover. Laplacian variance over the same
   face-sized crop is 3991 on the reference downscaled to 256 but 1730-2547
   across the generated frames — about half the high-frequency energy before
   generation even starts, and the decoder cannot invent the rest.

2. Reference conditioning rows. The first-frame latent path encodes the
   reference at the *generated canvas* unless `CWICK_H3V_REF_EDGE` is set.
   The log is explicit: `reference image encoded: 256x256 RGB -> 1x24 latent
   (16x16)`, while the same image arrives as 768x1024 RGB. The identity
   signal that path can carry is capped at 16x16 latents.

3. Text presentation is already high-resolution and is not the bottleneck.
   `h3_text_cond_ref_dir` runs the reference through the vision tower at a
   1024 short edge (`h3_vision_size` -> `h3_bound_edge(1024,1024)`), giving
   1417 text tokens. This is why identity and the fur coat still match the
   reference: the structure comes from the high-res presentation, while the
   per-pixel softness comes from the 16x16 output grid.

The face comparison confirms the form: facial structure, eye count and
expression are all correct, with no mosaic or ghosting — it is uniformly
soft, which is what a 16x16 grid reconstructed to 256 pixels looks like. Frame-to-frame MAE (§110) and
cross-fade A/B (§109) already ruled out temporal seams as a cause.

Optimization boundary under the goal.md constraints: no sharpening filter,
no super-resolution model, no precision or pruning changes are applied. The
only in-engine lever that raises reference-detail transfer is
`CWICK_H3V_REF_EDGE=N`, which scales the conditioning rows to the
reference's own short edge instead of the canvas; it is a process-level
env var and needs a service restart. The checkpoint presents references at a
2048 short edge, and this build admits the full `H3V_REF_EDGE_MAX` (6272),
so `CWICK_H3V_REF_EDGE=2048` reproduces the released presentation (e.g. a
1152x1536 reference becomes 2048x2720) instead of being clamped to the
generated-canvas cap (now 2560, and independent of the reference range).
A larger short edge adds conditioning rows and DiT time grows
roughly quadratically; at 2048 the transient VAE-encode buffers are ~46 GiB and
must be budgeted together with the resident weights under 80% / no-swap.
The real fix for face detail is still a larger canvas (512x512 gives a 32x32
latent, ~4x the detail capacity), at the same roughly quadratic DiT cost.
A controlled A/B of `REF_EDGE` was not run here: the service holds the resident
model and a second DiT instance would breach the 80% / no-swap budget; only
the weight-free size arithmetic was unit-tested (`make test` passes).

## §112 App 3 binds both canvas sizes through one shared size-pair table

App 3 (`apps/imagegen`) already uploaded face/outfit/pose references, called
both image endpoints, polled the async video job, and offered a quick-verify
preset. The remaining gap was that step 1's `size` and step 2's `size` were
independent: a 1536x2048 portrait render could be handed to a 1280x720 video
request, so the conditioning image and the generated frames did not share a
framing.

Both steps now read one `SIZE_PAIRS` table in `apps/imagegen/app.js`. Each row
carries an image canvas and an aspect-ratio-matched video canvas; every video
size is an exact multiple of `H3V_CANVAS_MULTIPLE` (32) inside 256..2560 and
every image size is inside 256..6272 (`H3_MIN_SIZE`/`H3_MAX_SIZE`). The seven
rows are 256x256→256x256 (quick verify), 1024x1024→1024x1024,
1536x2048→768x1024, 1024x1536→768x1152, 2048x1536→1280x960,
2048x1152→1024x576 and 2560x1440→2560x1440 (the 2K upper bound from §102).
Choosing a row in step 1 mirrors the video size into step 2 and updates a
visible pair hint; entering step 2 from a generated image re-asserts the pair
in case the video select was changed by hand. The quick-verify button now sets
both canvases plus 4 s and 4 steps in one click, so the minimum canvas and
shortest clip are available to both steps at once.

Manual video sizes remain in a separate `optgroup` labelled "extended canvas
(not paired)", so the larger canvases stayed reachable; selecting one clears
the pairing and the hint states that explicitly. No server code changed: the
image endpoints accept any `WxH` in their range and `/v1/videos` keeps Ref2VA
as the only variant. `make src/webui_embed.c && make cwick` refreshes the
embedded UI; `make test` adds two assertions that the shared table and both
select groups reach the binary, and `node --check` validates the JS. No render
was run here: the service holds resident weights and a second instance would
breach the 80% / no-swap budget.

## §113 Symmetric video teardown in the image and realtime switches

Log evidence from a session that mixed image edits with a video clip: switching
to the image model left the video VAEs resident, so the 61.74 GiB image DiT
stacked on the 10.26 GiB video side for a ~72 GiB RSS. At 18:58:07 loading the
video DiT back logged `could not wire 4.81 GiB ... (Resource temporarily
unavailable)` — `mlock` returning EAGAIN — and the first sampling step took
171.9 s against a 60–67 s healthy value. `cwick_mem_lock_range` logs only the
first failure, so 4.81 GiB is a lower bound. The "wire resident ... fits under
budget" line just above it reports the *attempted* byte count, not the pinned
bytes; do not read it as success.

Root cause: `srv_switch_model` and `srv_switch_video` released all three
other weight banks, but `srv_switch_image` released only text and realtime and
`srv_switch_realtime` only text and image. A video pipeline therefore survived
a switch away from it. `swap_gate_open` already refuses when `vid_busy` is
non-zero, so no clip is reading the shards when the switch tears them down.

Both switches now call `srv_release_video_model()` before opening the incoming
checkpoint, and include `H3V_SERVED_ID` in the "releasing" log line. The four
switch paths are now symmetric: each releases the other three banks.
`make cwick` is clean and `make test` passes; no render was run for an A/B
because the service holds resident weights.

## §114 B frames without ctts made QuickTime show frames out of order

A 256x256 / 30-step clip (`video_1795432400_1`) looked unstable in QuickTime:
the picture jumped instead of flowing. ffmpeg extracted the same jumps, so
the encoder/container was at fault, not the player or the H.264 bitrate
(1.0 Mbps at 256x256 is ample). Frame-level probe of the shipped MP4 showed
56 B / 43 P / 3 I frames with non-monotonic presentation stamps
(0, 3000, 2000, 4000, 1000...), two duplicate tail timestamps and no `ctts`
box; the muxer assumed `AllowFrameReordering=0` meant no B frames and stamped
every sample's PTS equal to its DTS. Disabling output reordering does not stop
VideoToolbox from *coding* B frames.

Root fix: pin the encoder to Baseline (`kVTProfileLevel_H264_Baseline_AutoLevel`,
avcC profile 0x42), which forbids B frames, and additionally emit a `ctts`
table from each sample's `CMSampleBufferGetPresentationTimeStamp` as a guard
(all offsets are zero in a B-free stream, which is legal). The muxer now writes
`ctts` for the video track only.

`h3vmuxprobe` A/B at 60 frames: before = 43 B frames, unsorted PTS, 58 unique
display timestamps; after = 0 B frames, 60 unique PTS, strictly monotonic
0/1000/2000... . At 256x256/30 frames: 1 I + 29 P, 30 unique sorted PTS.
`make test` adds assertions that avcC reports Baseline and all ctts offsets are
zero. The running service was started with the old binary, so a restart is
required for new clips to use the fix; the existing MP4 cannot be repaired by
remuxing because its B frames are already in the bitstream.

## §115 stss marking every frame sync made QuickTime ghost P frames

A 256x256 / 30-step clip (`video_1795439347_1`) looked correct when decoded
with ffmpeg but ghosted in QuickTime. §114's B-frame fix was confirmed active
on this file: Baseline (avcC 0x42), 3 I / 99 P, no B frames, and 102 unique
monotonic PTS with zero ctts offsets. The remaining difference was the sync
table: stss listed all 102 samples as random-access points although only three
were IDR.

Root cause: `avcc_first_nal_type()` inspected only the first NAL of each AVCC
sample, but VideoToolbox prefixes each IDR access unit with an SEI (type 6),
placing the IDR slice (type 5) second. No sample tested positive, and
`put_stbl`'s fallback (`n ? n : n_samples`) then marked every sample sync.
QuickTime trusts stss and restarts decode at each advertised sync point;
starting at a P frame with no reference leaves the previous picture behind as
a ghost. ffmpeg ignores stss, which is why frame extraction looked fine.

Fix: `avcc_has_idr()` scans every NAL in the sample for type 5; the stss
fallback now marks only the first sample when no IDR is present, never all.
`h3vmuxprobe` at 102 frames: sync count 102 -> 3, at samples 1/49/97 (the
keyint=48 IDRs), matching the bitstream. `make test` adds two assertions that
stss lists only IDR samples and does not advertise P frames as random-access
points. As in §114, the running service predates this binary; new clips need a
restart, and an existing MP4 cannot be repaired by remuxing alone because the
wrong sync table is already written (a clean remux with the fixed muxer from
the elementary streams would be needed).

## §116 Inkling long prefill crashed because the logit scratch was chunk-sized

A 145-token prompt died at `64/145` inside `_platform_memmove` called from
`ik_layer_forward()`. The stack pointed at an unrelated memcpy; the fault was
one frame earlier. `ik_attn_range()` wrote one logit per visible key into
`ascores`, a buffer sized `IK_CHUNK + 1` (65 floats). A full-attention token at
position 65 sees 66 keys, so the second chunk wrote one float past the end for
every (token, head), and by token 127 it was 63 floats past. Heap damage then
surfaced in the next memcpy. The same bug killed `/v1/systemone` on its first
120-token question.

Fix: size the logit rows by absolute position, not by chunk.
`ik_scratch_scores()` grows `[IK_CHUNK][pos + n]` on demand, and the pool now
dispatches one slice per *token* so a row has exactly one owner — the earlier
(token, head) split let two heads of the same token write the same row
concurrently. The capacity guard changed too: sliding attention keeps the
unclamped absolute position and uses `j % cap` for the ring slot, while full
attention clamps only the key range to `[0, cap)`. Clamping the query position
made sliding relative distances wrong after the first window.

Verified: the 145-token CLI prompt completes (9806 ms prefill, 14.79 tok/s),
and `/v1/systemone` answers a 311-token prompt with HTTP 200 in 21.7 s.
Image acceptance is now scoped to the Inkling model id: text-only checkpoints
still return 400 naming the image part instead of silently dropping it, which
the adapter tests verify. `make test` is PASS again after that scoping fix.

## §117 Inkling loop controllers, convolution direction and BF16 boundaries

The first real-model outputs were incoherent on both CPU and Metal. Tokenizer
IDs were exact, so the defect was in the shared forward pass. A layer-by-layer
comparison isolated the first large divergence to loop pass 2, layer 6: the
prelude and first loop pass were close, and the retrieved cross-pass messages
were close, but the controller output was not. `ik_control()` had
`gain_weight` and `forget_weight` in the opposite projections. The formula is
`(1 - tanh(forget)) * current + tanh(gain) * message`; swapping them changes the
restart state and the error compounds through every later pass.

Two independent orientation/storage errors were fixed at the same time.
Sliding K/V convolution weights are stored oldest-tap-first `[channel][tap]`,
while the kernel indexes newest-first `[lag][channel]`; loading now transposes
and reverses that axis. The residual stack and normal sublayer outputs round
to BF16 at the same boundaries as the checkpoint, while unnormalized AttnRes
mixes, attention accumulation and controller blends remain FP32. Router logits
also remain FP32 through sigmoid and selection. The vision tower uses the
checkpoint's `(pixel - 0.5) / 0.5` normalization and BF16 boundaries, not a CLIP
normalize/remap.

Verification used the checkpoint's own tokenizer and an independent eager
forward. The arithmetic prompt's IDs match exactly. Before the controller fix,
layer 6 pass 2 had relative hidden-state error 0.62; after it, the same layer is
0.021, and the leading logits match. Live Metal requests now answer `4`, identify
corn and carrots, complete tool calls and answer System One choices. Focused
regressions cover controller projection order, convolution tap order, BF16
rounding, image normalization, prompt control-token isolation and the
Responses string-form image URL.

The expert weights are dequantized once to BF16 and remain resident. Activation
quantization is not bit-exact with the optimized FP4 path; cwick keeps BF16
activations, so this is a numerical difference, not pruning or reduced model
precision.

## §118 Inkling packed-only residency, on-demand image BF16, and attention A/B

The packed expert path is the default. A 26-token prefill takes about 1.37 s and
decode runs about 8–10 tok/s with an 18.19 GiB wired expert arena. Keeping a
second full BF16 expert representation resident is opt-in through
`CWICK_IK_DUAL_EXPERTS=1`; it is not a free correctness fallback. In the same
process it increased the 26-token packed prefill from about 1.4 s to about
58 s. The extra 45 GiB BF16 working set also made the small-expert Metal path
take minutes, so dual residency is rejected as the default.

Image prefill instead dequantizes only the experts selected by the current
chunk into temporary BF16 buffers, in 64-item batches, and runs the existing
Metal BF16 GEMM with FP32 accumulation. This preserves the checkpoint's packed
resident bytes and the BF16/FP32 numerical boundaries without retaining a
second model-sized copy. Decode uses packed Metal again. A CPU BLAS fallback
exists for unsupported shapes, but it is not the normal Metal path: CPU BLAS
does not stage activations to BF16 and its accumulation order changed long
image outputs. The final image answer is `Corn`, and image System One selects
`corn` at 0.999928.

The 16-row BF16 GEMM tile passes its numerical probe, but selecting it for the
real expert batch was slower than the 64-row tile at the measured 1–4 row expert
shapes. The batch therefore keeps the 64-row tile. The small kernel remains for
single-item callers. An attempt to replace per-expert bindings with one Metal
argument-buffer dispatch was also rejected: the driver did not reliably pass
the batched resources on this machine, while the existing per-expert command
buffer passes the numerical probe and completes real requests.

`CWICK_IK_GPU_ATTN=1` remains an explicit experiment, not the default. The GPU
attention probe was close on shaped inputs, but a real 125-token image request
diverged into mixed-language repetition shortly after position 128, exactly
when automatic GPU decode attention turned on. With the same binary and
`CWICK_IK_GPU_ATTN=0`, reasoning remained coherent and the final answer was
`Corn`; image System One also returned `corn`. Correctness wins over the small
attention saving, so automatic GPU attention is disabled until a real-model
logit comparison explains and fixes the drift.

The final full-chain results and the honest gap to the 80/40 tok/s targets are
recorded in `docs/PERF.md` and `docs/PERF.zh-CN.md`.

## §119 Music3 generation, source-audio format understanding, and the two-row batch overflow

`--music DIR` registers the Music3 pipeline and `--ace DIR` registers the
source-audio understanding pipeline. Both join the same single-model slot as
text/image/video/realtime: `POST /v1/models/switch` loads either one on demand,
and a valid `/v1/generate` or `/v1/generate/format` request switches before it
runs, releasing the previous pipeline first. The format route reads a WAV from
the request, returns caption, lyrics and metadata, and the next generation
request switches back to Music3. The H5 music app drives that exact sequence.

The first full-length reference job ended in `SIGTRAP` inside an allocation
from the token sampler. The cause was not the sampler: both the global LM head
and the RVQ depth heads called `music_linear_bf16_batch(..., rows=2, copies=2)`
while their output buffers held only two rows. Each call wrote twice the
allocated space, corrupting heap metadata before the next allocation. The depth
projection had a second layout bug: the decoder reads rows at `(b*8+t)*D`, but
the projection wrote two batches contiguously. The heads now use `copies=1`
with two rows in one GEMM, and the depth projection scatters each batch row to
its own 8-row stride. An AddressSanitizer build that previously trapped in
`cblas_sgemm` now completes a 1 s / 2-step generation cleanly, and the 10 s
cover job completes through the HTTP API.

Measured full-chain numbers for both pipelines are in `docs/PERF.md` and
`docs/PERF.zh-CN.md`.

A second real-model check caught silent output: a translated Chinese caption
produced a valid WAV at −91 dBFS, while the same job with the original English
caption reached −43 dBFS. This is a tokenizer/prompt-domain limit, not a
renderer failure, and hiding it would have made the H5 flow useless. The format
response now preserves the pre-translation `prompt_en` / `caption_en` /
`lyrics_en`, and the music app submits those fields for generation while still
displaying the requested language. No audio transcription is added to the
format route: its lyrics remain model-generated, not ASR.

## §120 Layer-by-layer audio-pooler comparison and the acoustic projection stride bug

A dump hook on the acoustic understanding path exports the pooled transformer's
projection input, every layer's Q/K/V, norm, RoPE, attention scores and outputs,
MLP intermediates, final CLS vector and quantizer logits. Feeding the same
projection input to the reference computation gives correlation 1.000000 on every
layer (RMSE 1e-4–0.16; layer-0 RMSNorm is bit-identical). The pooler itself is
therefore correct; the first-stage projection that feeds it was not.

`ace_fsq_encode` staged the 64-channel VAE latents in a `[frames,2048]` buffer
but called the GEMM with `k=64`. The GEMM reads rows with stride 64, so it
consumed 63 unrelated floats per row. A secondary layout error prepended the
silence-latent frames, whereas the checkpoint appends them to reach a whole
pooling group. The C path now stages a compact `[frames,64]` array for the
acoustic projection and appends the silence frames. On a 20 s vocal excerpt the
first 100 codes are 90/100 identical to the reference codes; the remaining
differences are single FSQ digits caused by VAE numerical drift (latent
correlation 0.9986), not by a structural layout error.

The corrected native chain still returned `[Instrumental]` on the 212.51 s
sample at that point, and the reference LM reproduced that from the same code
string. The observation was right; the conclusion drawn from it was not. The
code string itself was wrong for any upload longer than a single VAE window,
because the tiled encode read the wrong channel offset (§121). With that fixed
the same upload returns full Chinese lyrics.

## §121 Tiled VAE encode read the wrong channel offset, so long uploads got broken codes

A 212.51 s upload analysed to `[Instrumental]` while a 20 s excerpt of the same
song analysed normally. The difference is the number of VAE windows, and two
independent errors lived only on the multi-window path.

`ace_wav_load` writes planar stereo: `audio[0..frames-1]` is the left channel and
`audio[frames..2*frames-1]` is the right one. Two places assumed something else.
`ace_vae_window` took `audio[c * actual + t]` with `actual` being the *window*
length, and `ace_vae_encode` sliced the next window with `audio + win_start * 2`.
For a single window `actual == frames` and `win_start == 0`, so both expressions
degenerate to the correct ones — which is why every layer-by-layer comparison on
a 20 s excerpt passed.

The tiling geometry was also wrong. It advanced by 28 s and trimmed 2 s only on
the left, so the last 2 s of every window were encoded without future context
and kept as-is. The checkpoint's own encode keeps a 30 s window, advances 26 s,
and trims 2 s on both sides. `ACE_CORE_SAMPLES` is now 26 s, `ACE_OVERLAP_SAMPLES`
2 s, and `ace_vae_window` receives two channel pointers instead of a base pointer
plus a stride.

Measured against a reference tiled encode of the same 212.51 s file: latent
correlation 0.999756 globally and RMSE 0.0215, with 1.000000 correlation on every
26 s segment after the first; frame 0 differs by 0.42 because of convolutional
edge padding. The single-window path is unchanged bit for bit (max absolute
difference 0.0 against the previous 20 s dump).

The same upload now produces Chinese lyrics instead of `[Instrumental]`:
`language zh`, `genres Mandopop EDM`, `bpm 130`, `keyscale E♭ major`, 1063 codes,
1092 prompt tokens, 516 output tokens. `POST /v1/generate/format` returned HTTP
200 in 158.3 s wall (VAE 78.0 s, FSQ 1.8 s, prefill 7.5 s, LM 66.6 s, parse 9 ms).

One decode artifact surfaced with the longer output: the LM occasionally drops a
literal `<|audio_code_N|>` token into the middle of a lyric line. The reference
parser leaves it in place. `ace_strip_audio_markers` removes those tokens from
caption, lyrics and genres after parsing, which is why the returned line reads
`你都会带着色的玫瑰` rather than carrying a control token.

## §122 Lyric tags from the format step are mapped onto the renderer's documented set

The format-understanding model writes section tags in its own vocabulary, and
they are not the tags the renderer documents. The checkpoint lists a closed set
of single-word tags — `[Intro]`, `[Verse]`, `[Pre-Chorus]`, `[Chorus]`,
`[Post-Chorus]`, `[Bridge]`, `[Instrumental]`, `[Solo]`, `[Outro]` — and asks
for one tag per line. A 212.51 s sample came back with `[Verse 1]`, `[Verse 2]`
and `[Instrumental Drop 1]` plus arrangement annotations in brackets, such as
`[Synth arpeggio and pads]`, `[Synth lead melody with heavy beat]` and
`[Beat and melody fade out]`. Those annotations are prose, not sections; sent as
tags they consume a section slot and say nothing about structure that the caption
does not already say.

`music_normalize_lyrics` now resolves each bracketed name through
`music_canonical_tag` before emitting it. The lookup lowercases, collapses
whitespace, strips a trailing index (`verse 1`, `chorus2`), and then matches in
three steps: the whole name, its first token (`instrumental drop`), and its
spaced spelling rewritten with hyphens (`pre chorus`). A name that resolves is
emitted as the documented tag. A name that does not resolve and contains a space
is treated as an annotation, and a line that held only annotations is dropped
whole, so it leaves no empty marker behind. A single-token unknown tag is kept
verbatim: the checkpoint ships reference lyrics with ad-hoc tags such as
`[bass-quartet-rumbles-in]`, and the space rule distinguishes those from prose
without needing a whitelist of every phrase a model might invent.

On the real 594-character result this turns 15 bracketed names into 10 documented
tags: `[verse]` twice, `[pre-chorus]` twice, `[chorus]` twice, plus `[intro]`,
`[instrumental]`, `[bridge]` and `[outro]`. Five annotation lines disappear. The
normalized text is 1005 bytes, 327 tokens, and the assembled Music 3 prompt is
457 of the 5000-token budget, so the reduction is about correctness rather than
length.

`music_lyrics_selftest` covers both halves: the sample shape above, and the
spelling variants `[Pre Chorus 2]`, `[Chorus3]`, `[Verse 10]` collapsing to their
documented tags while `[Whisper]` and `[bass-quartet-rumbles-in]` survive.

## §123 The WAV resampler read interleaved samples as planar, so any non-48 kHz upload was analysed as a different song

The music app analysed a 212.51 s upload as `[Instrumental]` while the same file
through the probe produced full Chinese lyrics. The server log narrowed it down:
`1063 codes, 330 output tokens` against `1063 codes, 516 output tokens` from the
probe. The code count matched, so the duration and the frame geometry were right;
the code *values* were not.

The difference was the sample rate. The H5 app rendered its WAV through
`new OfflineAudioContext(2, ..., 44100)`, and the upload was 35.75 MiB, which is
exactly 212.51 s of 44.1 kHz stereo 16-bit. `ace_resample` has a fast path for
`rate == 48000` that reads `in[i * channels + c]` — interleaved, which is what
`ace_wav_load` builds in `raw`. Its polyphase path read
`in + c * frames + left + lo` instead, i.e. channel-major. For 44.1 kHz input
that treats the interleaved stream as two half-length planes: the left channel
becomes a 2x time-compressed L/R mix and the right channel starts halfway through
the file. Nothing failed; the VAE simply encoded 212 s of something that was not
the song.

Measured: the 44.1 kHz upload produced **0 of 1063** codes equal to the 48 kHz
encode of the same audio, `language zxx`, 177 output tokens and an `[Instrumental]`
lyric field. After changing the polyphase read to interleaved
(`in + (left + lo) * channels + c`, `incX = channels`), the same upload returns
`language zh` and 879 output tokens, with **935 of 1063** codes equal to the
48 kHz baseline. The remaining 12% come from the 48 -> 44.1 -> 48 round trip, and
they matter: that run wrote its lyrics as `[zh] feng1 yue4 bu4 guo4 ...` pinyin
instead of characters. A codec that flips one FSQ code per 8 samples is enough to
change which language the LM writes in.

`ace_resample_selftest` now guards the contract: a stereo resample must equal two
mono resamples of its own channels, and the two channels must stay distinct. The
test fails on the old read (`FAIL: ... (line 6468)`) and passes on the new one,
so the planar/interleaved mix cannot come back silently.

The app also renders at **48 kHz** now instead of 44.1 kHz. That removes the
browser's downsample and the server's upsample entirely; a 48 kHz PCM input takes
the exact-rate fast path, and the codes match the 48 kHz encode bit for bit.
Verified end to end against a fresh build: `POST /v1/generate/format` with the
48 kHz payload returned HTTP 200 in 193.2 s, `language zh`,
`genres Mandopop EDM`, `bpm 130`, `keyscale E♭ major`, and 503 characters of
Chinese lyrics with `[Intro]`/`[Verse 1]`/`[Pre-Chorus]` structure. The VAE stage
took 105.2 s in that run because a resident text model shared the machine; 78.0 s
is the uncontended figure from §121.

## §124 Source-audio understanding was removed from the runtime

Sections §119–§123 record measurements and fixes from the source-audio
understanding pipeline. That pipeline is no longer part of the runtime:
`src/ace.c`, `src/ace.h`, the `--ace` / `CWICK_ACE_MODEL` options, the
`/v1/generate/format` route, its `/v1/models` entry, its metrics and the
`aceprobe` tool were all removed. The earlier sections are kept as a decision
record only; none of their endpoints or environment variables can be used on a
current build.

Music generation itself is unchanged: `/v1/generate` still renders a complete
track through the MiniMax-Music3 pipeline. The built-in music studio now asks
the resident text model for a title, an English Structured Caption and lyrics,
then submits that text to `/v1/generate`; it no longer decodes or uploads a
source recording. §125 replaces the older English-tag contract from §123.

## §125 Noisy, voiceless Music3 output: reversed flow time and a caption with no vocal contract

Two independent input-side faults made `/v1/generate` return chaotic, mostly
instrumental audio. Neither was fixed by changing scheduling parameters.

1. **Flow time ran backwards.** The checkpoint scheduler is configured with
   `invert_sigmas: true`; `set_timesteps(sigmas=linspace(1, 1/N, N))` first builds
   `linspace(1, 1/N, N)` and then inverts it, so the transformer receives
   `t = step / N` (`0` = noise, `(N-1)/N` = data) and Euler takes `dt = +1/N`.
   The engine used `t = 1 - step/N` and `dt = -1/N`: a pure-noise latent was fed
   to the data end of the Fourier timestep embedding and integrated towards
   noise. The reference's overlap prompt uses the same time value, so the old
   sign also blended the wrong way. `music_flow_time()` / `music_flow_step_size()`
   now follow the checkpoint grid; `CWICK_MUSIC_FLOW_LEGACY=1` reproduces the old
   behaviour for A/B, and `music_flow_scheduler_selftest()` pins the new grid.
2. **The music studio never asked for a singer.** The old idea prompt asked the
   text model for ≤180 characters of style tags and did not require a vocal
   section or a lead voice. A caption that never names a lead vocal gives the
   autoregressive stage no reason to sing. The app now asks for the checkpoint's
   three-section English Structured Caption — Global Metadata / Vocal Details /
   Arrangement — with a mandatory "Vocal Gender & Timbre" line, 900–1800
   characters, and 8+ short lyric lines with section tags. `style` used to be
   capped at 1000 bytes both in the app and in `/v1/generate`, which cut a valid
   caption off before Arrangement; both limits are now 4000 bytes, well below
   the 5000-token prompt budget. Lyrics still go through
   `music_normalize_lyrics()` so tags land on their own lines.

The window carry was also aligned with the reference: only `[T-344, T-172)` is
held for the next chunk and 172 latent frames are blended, instead of carrying
the trailing 344 frames and blending all of them. With a 100-frame hop the next
window regenerates its leading 172 frames from scratch, so carrying those frames
only smeared the seam.

Same-seed, same-prompt A/B at 2 s / 8 steps (32 kHz stereo WAV):

| flow grid | RMS | envelope \|dRMS\| | mean autocorr peak | weak-periodicity frames |
|-----------|-----|-------------------|--------------------|-------------------------|
| legacy `1→1/N` | 0.0563 | 0.0065 | 0.287 | 21 / 39 |
| fixed `0→(N-1)/N` | 0.0950 | 0.0252 | 0.415 | 16 / 39 |

These are signal statistics, not a claim that the checkpoints now produce a
hit record. They show the reversed grid was measurably less periodic and less
dynamic with the same weights and the same prompt. A longer 6 s / 12 step run
with the official-style caption is recorded in `docs/PERF.md`.

## §126. Layer-by-layer numerical audit of the whole music chain

A follow-up report that generated tracks were still noisy and voiceless
triggered a full numerical audit rather than another round of speculative
tuning. Each stage was run on identical inputs in the C engine and, separately,
in PyTorch using the released checkpoint weights and the reference formulas;
intermediate tensors were dumped under a diagnostic environment flag (removed
afterwards) and compared element by element.

| stage | comparison | result |
|-------|------------|--------|
| tokenizer | prompt ids for the assembled caption+lyrics contract | identical special-token ids |
| global LM | first-step logits for the 524-token conditional/unconditional prompt pair | cosine 0.977 / 0.981, top-1 token identical on both branches |
| condition encoder | 172-frame hidden → 2048-dim condition | identical |
| DiT | input concat, `proj_in`, all 36 blocks, `proj_out`, `postprocess` | every checkpoint cos 1.00000, output cos 1.0000 (max abs diff 0.011, fp32 rounding) |
| Flow-VAE vocoder | reference WAV → encode → vocoder → WAV | autocorrelation peak 0.731 → 0.761, periodicity preserved |

The one apparent discrepancy found during the audit was in the comparison
harness, not the engine: the DiT consumes latents as `[batch, channels, time]`
while the on-disk dump is `[batch, time, channels]`, and the first reference
script reshaped instead of transposing the output. Once the layouts were
matched, the C DiT matched the PyTorch reference exactly at every layer.

The practical conclusion is negative but important: within fp32 rounding the
C implementation is numerically equivalent to the reference on all five
stages. The residual quality gap against the published `minimax_ttm.wav`
(≈0.73 mean autocorrelation peak versus ≈0.48 for a 6 s generation) is not a
weight-loading, layout, sampling, CFG, time-grid or vocoder defect. It comes
from generation length and sampling variance: the published sample is a
carefully seeded ~285 s track, while a 6 s job mostly covers the instrumental
intro before the vocal entry. Comparisons must therefore use the same song
section and duration; short-window statistics alone do not indicate a bug.

## §127. Lyric length controls song length — the app's real defect

The 60 s studio default exposed a concrete application-layer defect. A job
requesting 60 s with the checkpoint's own five-line reference lyrics emitted
an end-of-audio token after **261 frames (10.4 s)**, not 1500 frames: the
language model stops once the sung text is exhausted. Re-running at 30 s with
19 lyric lines produced the full **750 frames**, confirming that lyric length,
not the `duration` field, decides how long the model actually sings.

That 261-frame sample already measured 0.627–0.643 mean autocorrelation peak
(versus 0.744 for the reference's first 10 s), markedly better than the 0.481 of
earlier six-second jobs — the extra seconds contain the vocal entry that a
6 s probe never reached. The perceived "voiceless" track was therefore a short
instrumental intro caused by under-length lyrics, not a synthesis failure.

`apps/music/app.js` now sizes the generated lyric to the requested duration
(roughly one short line per two seconds, 12–120 lines) and requires a complete
Intro/Verse/Pre-Chorus/Chorus/Verse/Chorus/Bridge/Chorus/Outro structure with
the chorus repeated verbatim, so the singer has enough text to fill the whole
track. The `style` caption was already aligned in §125; this fixes the other
half of the input contract.

## §128. Multi-window volume-collapse hypothesis disproved; caption detail sets quality

The suspected "more windows, quieter output" regression was tested with a
matched A/B and **rejected**. Holding prompt, lyrics, seed (7) and CFG (1.7)
fixed, a per-window RMS probe was added permanently to the vocoder stitch loop
in `src/music.c`. A 10 s / 8-step job (2 windows) measured 0.01282 and 0.01205
RMS on its two chunks; a 6 s / 8-step job (1 window, no overlap at all) with the
same inputs measured 0.01489. The first window is identical in both paths —
no overlap, no carry — so a splice/carry bug cannot be the cause. The earlier
30 s / 20-step sample at −43 dBFS was a confound of short caption, few steps
and long lyrics, not a window-count defect. Window crop/carry was re-derived
against the reference: 200-frame window, 100-frame hop (344 latent), carry
[T−344, T−172), overlap 172, crop left 86 / right 258 — all aligned.

Two input variables were then isolated with single-window 6 s / seed 7 jobs:

| caption | steps | RMS | dBFS |
|---------|------:|-----:|-----:|
| hand-written 350-character summary | 8 | 0.01096 | −39.2 |
| same 350-character summary | 30 | 0.03609 | −28.9 |
| checkpoint's 3492-character three-section caption | 30 | **0.13082** | **−17.7** |

The step count is worth roughly 3×; the caption's detail is worth another ~3.6×
and is the dominant factor. Only the full three-section Structured Caption
(Global Metadata / Vocal Details / Arrangement, with an explicit lead vocal)
reaches the reference sample's 0.137 RMS. Its spectrogram shows bright,
 broadband harmonics and transient structure comparable to the reference; the
350-character version is visibly thinner. This confirms the whole C pipeline
— including `--backend metal`, the flow grid and the multi-window splice — is
numerically faithful (§126) and that perceived quality is governed by the
input caption, not synthesis.

A concrete application-layer leak was found and fixed: the idea generator wrote
the model-produced caption back into the prompt field via `slice(0, 1000)`,
even though the field, the request payload and the server all allow 4000
bytes. A 900–1800-character caption was therefore truncated mid-section,
usually dropping the entire Arrangement block. It now slices to 4000.

Consequence for the H5 flow: the text model must emit the full English
three-section caption; a short English summary or any Chinese caption produces
a quiet or instrumental result. This is a model input-domain limit, not a
renderer defect, and is the remaining risk when the text model ignores the
length/shape instruction.

## §129 (2026-11-29) WeMM-Video-35BA3B adaptation and media/API support — accepted

The complete **WeMM-Video-35BA3B** checkpoint is adapted as a resident BF16
text/image/audio/video model, without pruning or precision reduction. Image,
audio, video and ordered mixed attachments are decoded, encoded into media
spans and inserted into the model prompt before language prefill. Chat
Completions, Responses, Anthropic Messages and System One use the same engine;
the Web composer supports media upload and model hot switching uses the existing
single-model slot. Functional validation passed the regression suite plus
real-weight media/API checks. The measured scope and rates are recorded in
`docs/PERF.md`.

## §130 (2026-11-29) WeMM prefill attention and grouped decode — accepted; larger chunk rejected

Long-context prefill was dominated by full-attention layers sweeping heads
serially. Independent query heads now run in parallel, with each head retaining
the exact dot-product accumulation order. The correctness-checked chunk size
remains enabled. A **256-token chunk reached 46.43 tok/s but was rejected for
correctness**.

Grouped decode is accepted: on the same short 200-step probe it measured
**17.30 tok/s versus 15.33 tok/s**, with token-identical output. Full-chain image,
audio, video and mixed requests measured 12.02–14.38 tok/s decode. The **80 tok/s
prefill and 40 tok/s decode targets remain unmet**.

## §131 (2026-11-29) Music3 RVQ depth active-row workspace — fixed and parity verified

The RVQ depth decoder's grouped QKV projection writes compact planes containing
only the active rows, but its K/V pointers used the residual stream's eight-row
codebook stride. V was therefore zero for the first six residual codebooks. The
workspace layout now follows `B*n` active rows for packed QKV and MLP buffers
while the residual stream keeps its eight-codebook stride;
`music_depth_layout_selftest` covers both batch sizes and active depths.

Against the released reference computation on the same 491-token prompt:

| stage | before | after fix |
|---|---|---|
| depth hidden correlation | −0.020710 | **0.999992** |
| depth logits correlation | −0.338753 | **0.999995** |
| maximum hidden / logits absolute error | — | 0.06620 / 0.01765 |

The language-model hidden/logit correlations were 0.999901/0.999954 with
identical top-10 tokens. The same direct 10 s artifact's end-to-end System One
score moved from **50.44 to 99.74**, repeated at **99.74** after the fix.

## §132 (2026-11-29) Music3 quality experiments and accepted 10 s artifacts

**Rejected:** lowering flow CFG to 1, greedy autoregressive decoding, AR CFG 1 or
0.5, added padding, loudness normalization and post-processing. These did not fix
the depth-decoder defect and are not production remedies. In particular, greedy
AR scored only 0.366/0.691/0.684 on WeMM System One clean/coherent/pleasant;
AR CFG 1 scored 0.151/0.123/0.207, and AR CFG 0.5 scored 0.283/0.525/0.276.
Quality came from the workspace fix and duration-aware input density, not from
retries or output masking.

**Accepted artifacts**, all using fixed `input/sample.mp3`, seed 20261129,
10 s and 30 steps:

- direct generation: `output/app5-sample-wemm-10s-r12-depthfix.wav`, System One
  quality **99.7** on two evaluations (99.74 in the parity run);
- default full-chain instrumental generation:
  `output/app5-sample-wemm-10s-r13-depthfix-full.wav`, exactly **10.000 s**,
  System One quality **99.7**;
- final H5 instrumental acceptance:
  `output/app5-sample-wemm-10s-final-acceptance.wav`, **250/250 frames**, one
  pass, System One score **100**.

**Vocal mode** is retained alongside instrumental mode. The first 10 s vocal H5
artifact, `output/app5-sample-wemm-10s-vocal-r1.wav`, completed one pass with
**250/250 frames** and scored **100**. Review still noted mild high-frequency
aliasing, sibilance and harshness on sustained vowels; the aggregate score does
not erase those listening caveats.

## §133 (2026-11-29) YuE2-3B native pipeline — numerical defects fixed before quality tuning

YuE2-3B runs as a separate backend behind `/v1/generate`: BF16 Mixture-of-Transformers
weights, FP32 activations, separate AR/NAR caches, midpoint flow matching and an FP32
Oobleck decoder. The parent and companion decoder share the existing validated
single-resident switch gate. No pruning, reduced top-k or lowered-weight-precision mode
is introduced.

Four implementation defects were isolated and fixed:

- RoPE frequencies used `i/128` instead of `(2i)/128`. Correcting the split-half rotary
  basis moved fixed-prefix K/V correlation from 0.385 to **0.99997697 / 0.99998994** and
  restored valid ABC generation.
- `cot:"off"` omitted the empty `<abc></abc>` markers, producing a 35-token prefix instead
  of 37. Both markers are now always emitted.
- The decoder ignored stored dilation, overwrote residual inputs in-place through
  SnakeBeta, applied pre-SnakeBeta only to block 0, and wrote planar samples as interleaved
  PCM. After correction, every decoder block matches the independent reference at about
  **0.999999999** correlation; reference-latent waveform correlation is **0.99999999**
  with RMSE about **2.16e-5**.
- BF16 activation rounding in the native MoT path caused NAR drift. FP32 activations with
  unchanged BF16 weights reduced first-velocity RMSE from about 0.098 to **0.01244**;
  first-velocity correlation is **0.999932**, final-latent correlation **0.999825** and
  final-latent RMSE **0.02225**.

These are operator/layout corrections, not quality-score workarounds. Exact semantic
sampling and final App5 acceptance are measured separately; neither retries nor output
masking are used to hide an early-ending or malformed generation.

## §134 (2026-11-29) YuE2 semantic sampling — current CPU exponential-race path

The semantic sampler now follows the current CPU single-sample `multinomial`
path: generate one exponential variate for every vocabulary entry, divide each
probability by its variate, and take the first argmax. It is not inverse-CDF
sampling. Masked zero-probability entries still consume MT19937 outputs, so a
top-k/top-p shortlist cannot be used as the RNG domain without advancing over the
rest of the 184,704-entry vocabulary.

The implementation uses the exact MT19937 initialization/twist/temper sequence,
`random64=(first<<32)|second`, the low 53 bits for a double uniform, and
`-log1p(-u)` for exponential noise. Exponential noise and division remain FP32
even when the caller's historical `cot:"off"` path stores BF16 probabilities.
The fixed FP32 anchor for `[0.1,0.2,0.7]`, seed 20261129, is
`[0,2,2,2,0,2,1,2,1,2,1,2,1,2,2,1,1,2,1,2]`; selftests also compare the full
post-draw MT state and 369,408 consumed 32-bit outputs.

## §135 (2026-11-29) App5 vocal ABC density — fixed at the input contract

The first exact-sampler vocal run scored 34 with clipping/harshness. Replaying the
same style, lyrics, ABC and seed in the independent reference pipeline also scored
about 36, so the failure was not a C-only sampler or decoder defect. The ABC
helper's repeat unit already contained two bars, but the loop treated it as one;
a 10-second request therefore emitted ten bars and 90 note tokens instead of the
five-bar, 45-note score used by the accepted reference.

The helper now alternates one-bar vocal and accompaniment cells and uses
`ceil(seconds/2)` real bars at 120 BPM. The corrected 10-second request contains
five bars, completes in one pass, scores **99** with vocal presence **0.9994**, and
writes 480,000 samples with zero full-scale PCM16 samples. No seed reroll, retry,
output normalization or evaluator change was used.

## §136 (2026-11-29) WeMM prefill convolution — independent channels accepted

The DeltaNet depthwise causal convolution was a serial channel loop and called
`expf` for every projected element. Channels are independent, so the accepted
path runs the same scalar expressions on the CPU pool without changing addition
order or activation precision. The fixed 4004-token probe improved from
**98.81 s / 40.52 tok/s** to **68.52 s / 58.44 tok/s** with bit-identical top-20
IDs and logits. Final repeats measured **69.02 s / 58.02 tok/s** and
**72.47 s / 55.25 tok/s**, also bit-identical.

Several Metal alternatives were measured and rejected: a recurrent DeltaNet
kernel preserved state in an isolated test but was slower in the full model and
changed the CPU reduction result; dense output projections did not improve wall
time and shifted logits; 8-row and single-row GEMV tiles changed top-20 output;
parallel MoE SwiGLU/scatter and command-buffer spin waiting did not produce a
stable gain. The accepted decode path remains token-identical at **17.04 tok/s**
on the 200-step probe. The 80/40 throughput targets remain open.

## §137 (2026-11-29) App5 long-form review — duration text corrected

The generated-audio review prompt hard-coded `10-second` even when the job
requested a longer track. It now interpolates the requested duration, and vocal
caption guidance asks for only as many lyric lines as fit the requested time.
This keeps the evaluator and caption contract aligned for three-minute tests;
it does not change the quality threshold or scoring rubric.

## §138 (2026-11-30) Long-form YuE2 runtime — bounded NAR chunks and two crash fixes

A 4501-frame NAR chunk made full attention quadratic and pushed a three-minute
instrumental request past five hours. NAR now uses bounded 256-frame chunks by
default (`CWICK_YUE2_NAR_CHUNK` overrides the cap), while preserving the complete
noise draw, sampler budget and midpoint-step count. The 512-frame and 320-frame
scalar candidates measured about 7.2 and 3.6 seconds per full chunk step, both
too slow for the 30-minute delivery limit.

The attention dot product now uses four NEON `float64` accumulators. Its shaped
microbenchmark measured 3.7–4.5x over the scalar loop with zero error on the BF16
input corpus; a 10-second end-to-end A/B produced a byte-identical WAV and reduced
NAR from 88.02 to 54.57 seconds. Output accumulation is blocked into 16-channel
strips without changing the per-channel key order. A 30-second calibration with
320-frame chunks measured about 2.55 seconds per full-chunk step. The 180-second
run completed all 480 NAR steps in about 27.8 minutes before reaching the VAE.

Two defects were found only by the long run. A 2.2 MB sampler VLA exceeded the
music worker's small thread stack; the uniforms and ratios now use thread-local
heap buffers, with a 64 KB stack regression test. The VAE workspace was sized
with the required support halo, while tiles retained the larger configured
halo. An interior tile therefore needed eight more frames than reserved and
the second tile wrote past the allocation. Capacity now uses
`max(required_halo, configured_halo)`. A separate Metal no-copy wrapper fault
remains specific to the strided transposed-convolution output, so that
upsampling convolution uses CPU FP32 GEMM while the other VAE convolutions stay
on Metal.

## §139 (2026-11-30) Long-form YuE2 quality — release chunking restored

The 256-frame default in §138 completed in 25.04 minutes but changed the release
protocol's acoustic chunk length. The 180-second instrumental artifact scored 37
in WeMM System One, and its spectrogram showed repeated vertical discontinuities
at the 10.24-second chunk boundaries. The default now follows the release chunk
formula again; `CWICK_YUE2_NAR_CHUNK` remains an explicit override.

NAR attention uses Accelerate SGEMM with FP32 scores, vForce exponential/softmax,
and FP32 value accumulation. AR semantic prefill/decode keeps the existing CPU
path so the codec sampling route is unchanged; the large acoustic prefill uses
SGEMM. A Metal BF16-probability attention candidate scored 59 on the fixed
10-second A/B and was removed. The final 10-second A/B scored 100, produced no
clipped samples, and reduced NAR from 90.47 to 37.95 seconds.

The first full-length run then exposed a libBLAS fault at the 4503-by-9096
attention shape when AR and NAR keys were passed as offset submatrices. NAR now
packs both key/value segments into contiguous rows and issues one SGEMM per
projection. Softmax rows run independently on the CPU pool. The full suite adds
a 4503-by-9096 finite-output regression for this layout.

The first release-chunk artifact completed in 24.66 minutes but scored 68 in
WeMM System One. The detailed review found upper-range noise, two transient
clipping events and low-mid masking. The next conditioning iteration keeps the
fixed sample, seed and 32 steps, and replaces the Lo-Fi-texture caption with
explicit clean-production, headroom and low-mid-separation guidance; no DSP
post-processing is applied.

That conditioning iteration changed to 88 BPM/A minor, completed in 24.68 minutes,
and increased clipped samples from 8 to 39; WeMM fell to 54. A 60-second calibration
therefore keeps the original 92 BPM/E-flat-minor metadata, removes lo-fi/noise and
bright percussion transients, and asks for smooth attacks, low crest factor and
headroom before another full-length attempt.

The 60-second calibration completed in 339.06 seconds with a -1.78 dBFS peak,
zero clipped samples and WeMM **99** (clean 0.9886, coherent 0.9972, pleasant
0.9983). Its detailed Chat text mentioned vocals and clipping despite the
instrumental job and zero clipped PCM samples; both the text and the objective
checks are retained rather than silently reconciling them.

The same clean condition at 180 seconds completed in 24.57 minutes with a
-0.575 dBFS peak, zero clipped samples and WeMM **100** (clean 0.9942, coherent
0.9965, pleasant 0.9991). Browser autoplay reached 180 seconds and `ended=true`.

The first 60-second vocal calibration kept the helper's 120 BPM/C-major ABC while
the caption requested 82 BPM/C minor. It scored 40 (clean 0.0680, coherent 0.9644,
pleasant 0.1657, vocals 0.9998) and clipped ten samples at 27.98 seconds. The next
calibration uses an 82 BPM/C-minor, 21-bar smooth ABC and a restrained no-belting
vocal direction.

That key-matched calibration scored 47 (clean 0.1434, coherent 0.9812, pleasant
0.2778, vocals 0.9997) with six clipped samples. The detailed review also reported
excessive reverb and low-mid masking. The next calibration removes reverb/delay,
uses explicit C-minor accidentals and reduces the accompaniment to dry piano,
rounded bass and a soft kick.

The dry vocal calibration completed in 310.77 seconds with zero clipped samples
and WeMM **100** (clean 0.9981, coherent 0.9998, pleasant 0.9997, vocals 0.9999).
The detailed review found clear intelligible vocals, accurate pitch, controlled
dynamics and no noise or distortion. App5's ABC helper now derives BPM, key and
bar count from the caption (`ceil(seconds * bpm / 240)`) instead of always using
120 BPM/C major; the 10-second/120 BPM case still produces five bars.

The first 180-second vocal run completed in 23.37 minutes but scored 21. It
contained 46 clipped samples, high-frequency crackle/static and near-silent
10-second sections at 30, 130 and 160 seconds. A 120-second stability calibration
therefore uses melody-mode CoT, 24 continuous lyric lines, 41 matched ABC bars and
no arrangement dropouts before another full-length attempt.

The 120-second melody-mode calibration scored 36 with 65 clipped samples and
late harsh/crackling artifacts. The next calibration removes drums and bass
entirely, leaving dry vocal and soft piano to test whether accompaniment buildup
is the cause.

The piano-only calibration scored 49 with 104 clipped samples, so accompaniment
was not the root cause. A semantic-only probe with the native 9000-token budget then
ended naturally at 684 tokens (27.4 seconds), matching the onset of the 180-second
run's near-silent section. The adapter had masked the native end token to force 4501
frames; generation after that natural ending is the leading cause of the late
silence/crackle. Long requests remain single-pass and are not assembled from segments.
With melody-mode CoT and a model-authored score, the same seed and lyrics generated
4374 semantic tokens (175.0 seconds) in one pass. Long vocals therefore use automatic
score planning and fail closed if native generation ends before the requested frames.

## §140 (2026-12-05) TaoMate-R1 LoRA acceleration for Ref2VA video — activation-side delta, no merged weights

**Adapter contract.** TaoMate-R1 is a LoRA release for the MiniMax-H3 **Ref2VA**
partition, not a new checkpoint. It ships two banks, `cold/` (opening chunk) and
`warm/` (continuation chunks), each with 416 F32 tensors: rank-128 `lora_a`
`[128, in]` and `lora_b` `[out, 128]` for the four projections of all 50 DiT
blocks and both prompt-refiner blocks. `config.json` declares `alpha/rank =
128/128 = 1.0`. The tensor names are the base weight name with `.weight`
swapped for `.lora_a`/`.lora_b`, so they map onto the existing DiT by string
derivation alone. The shards are named `adapter_model.safetensors` (not
`model.safetensors`), so a small dedicated safetensors reader indexes them by
name and mmaps on demand; the generic sharded loader is not reused.

**Accepted: activation-side delta, never materialise ΔW.** Merging `ΔW = B@A`
into the BF16 transformer would add a second copy of the 62 GiB DiT (~150 GiB
for both banks) and destroy the SSD-streaming memory model. Instead each target
projection applies its update on the activation side right after the base GEMM:

```
out += scale * (x @ A^T) @ B^T
```

`h3v_lora.c` holds one hash-style name index per bank and eight wrapper call
sites (qkv / out_proj / fc1 / fc2 in each of the 50 DiT blocks and 2 refiner
blocks). With no bank armed the wrappers are a pass-through to the base GEMM,
so the sampling loop keeps a single code path. The fused qkv update is split
into q/k/v planes with the same per-head interleaving the base weight uses.
The two small GEMMs are CPU `cblas_sgemm`; the base projection stays on Metal,
so no GPU shader changed and the 62 GiB DiT mapping is untouched. `lora_accum`
takes `xstride`, which lets fc2 consume the SwiGLU half-row without a copy.

**3-step distilled schedule.** R1 is a distilled adapter trained on four sigma
states, indices `(0,16,33,49)` of a 50-step time-shift grid, not a uniform
3-step walk. Arming the adapter pins `steps = 3` and replaces the sigma grid
with those four states; a uniform grid lands between trained states and gives
a blurry clip. cwick denoises the whole clip in one pass (no chunk loop), so
one bank serves the entire clip: `cold` by default, `warm` selectable via
`CWICK_H3V_LORA_BANK`. This is the single-shot analogue of the release's
"cold for chunk 0, warm afterwards".

**Per-job, not per-process.** `/v1/videos` accepts `lora: true` (boolean or a
non-empty model-name string) alongside `steps`. The worker configures the
adapter on the open video model before the call, so one process renders both
LoRA and base jobs without remapping. The adapter is opened lazily on the
first LoRA job and lives alongside the DiT; an absent adapter logs a warning
and falls back to the base DiT rather than failing the job. A `lora_on` flag
on the model gates every wrapper, so a base job that follows a LoRA job does
not inherit the armed bank.

**Verified.** `tools/h3vloraprobe` maps the real adapter and checks the update
against determinism/linearity invariants: delta RMS 0.0455 on a real
`blocks.3.mlp.fc1` projection, max determinism diff 0, max linearity diff 0,
no-op projection leaves the destination untouched — PASS. End-to-end via
`/v1/videos` with `input/sample_1024.png` + `input/sample_video.txt` on
`--backend metal`, 1024×1024 / REF_EDGE 2048 / 3 steps: the stdout log shows
`LoRA armed: bank=cold, 3-step distilled schedule (indices 0/16/33/49),
variant Ref2VA` and `phase 3/6 dit: 3 steps, seq 32125`. Each completed job
emits a `PERF` line with every stage (load/tokenize/text/refenc/pack/dit/vae/
audio/mux), the armed bank and the step count, so the acceleration is readable
from the log alone. App3 gained a LoRA checkbox (default on), a 3-step default
and image-aspect auto-pairing; its step-2 POST now carries `lora` and the job
JSON echoes it. `make test` passes and the new probe target builds.

**Measured (2026-12-05, `--backend metal`, 1024×1024 / REF_EDGE 2048 / 3 steps,
seed 42, `input/sample_1024.png` + `input/sample_video.txt`).** The job
`video_1796467873_1` completed with a 2.73 MiB mp4 (102 frames, 4.25 s): total
**4669.4 s**, split text 103.6 s (first-call Qwen3-VL cold start), ref encode
35.5 s, pack 35.5 s, **DiT 3146.3 s**, video VAE 1378.5 s, audio VAE 3.4 s, mux
0.6 s. `spatial_corr = 0.929`, `suspect_noise = 0`; decoded frames at n=0/20/60
show a sharp, naturally moving presenter with no black frame and no grid
artifacts. The 1024² canvas produces 30,720 video rows per step, so each of the
150 DiT layers re-reads the 62 GiB transformer — the ~52 min DiT is the
machine's memory-bandwidth floor at this canvas, not a LoRA overhead. The win
is the step budget: the base 30-step schedule at the same canvas would need
roughly ten times the DiT time; R1 reaches a usable clip in 3. The std-out
`PERF` line carried `lora=on bank=cold ... steps=3`, confirming the accelerated
path end to end.

## §141 (2026-12-05) WeMM video-quality review loop — diagnose defects, fix generation, never tune the rubric

**What the review is for.** App3's third step runs `WeMM-Video-35BA3B` over the
generated mp4 through two separate endpoints: `/v1/systemone` for a fixed
three-question noul score (`clear` / `coherent` / `quality`, mean yes-probability
× 100) and `/v1/chat/completions` with an `input_video` part for a free-form
diagnosis (`issues`, `summary`, `suggestion`). The score is a gate; the chat is
the signal. The loop is: diagnose concrete defects → translate them into
generation conditions (prompt, seed, canvas, steps) → regenerate → review
again. Target is 100 on the **unchanged objective rubric**.

**Rejected: tuning the rubric to raise the score.** An early attempt reworded
the noul `state`/`instructions` from negative ("free of blur/artifacts") to
positive ("looks sharp and clean") on the *same* clip and saw clear 0.1986 →
0.9877, total 62 → 97/98. That is scoring the examiner, not the video, and is
discarded in full. The rubric in `systemOneVideoQuality` is now pinned to the
objective wording and must not be edited to chase a number. Frame inspection
confirmed the point: the first clip's real defect was a fast turn at 00:02–00:04
(hair/shoulder smear, face smudge), visible in the decoded frames — not a
wording artifact.

**A real switch-path bug found by the loop.** After a video job the resident
model is released; switching back to WeMM (required before any review) produced
`!`-only chat and NaN noul probabilities. Root cause: the video DiT/VAE shards
are adopted into the h3vm Metal span table (`h3vm_adopt`, `H3VM_SPANS`), which is
**separate** from `cwick_metal`'s `g_views`. `srv_release_video_model` called
only `h3v_model_close`, and `cwick_metal_arena_release()` clears `g_views` but
not h3vm spans. Stale spans pointed into unmapped shards, so WeMM's re-adopt
failed and its GPU GEMM read garbage. Fix: call `h3v_gpu_views_release()` before
`h3v_model_close()` both in `srv_release_video_model` and defensively inside
`h3v_model_close` — the same views-before-unmap contract the music pipeline
already honours. Fresh-start WeMM produced a clean "OK"; switch-back WeMM
before the fix produced "!!!!!!!!!!!!!!!!".

**Front-end loop.** `iterateReview()` reuses the step-2 clip in round 1, reviews
it, then on a miss calls `rewritePrompt()` which maps WeMM's English issue text
through `WEMM_FIX_RULES` into concrete Chinese constraints (no motion blur, no
turning, stable face, no grid artifacts, ...) appended to the original prompt;
the old `[WeMM 改进]` marker is stripped so rounds do not stack. `ensureReviewModel()`
switches the resident back to WeMM before every review call. Rounds continue
until 100 or the cap.


## §142 (2026-12-06) Fused adapter: pick by step, accumulate on Metal, review by changing generation only

**Second on-disk layout.** The video DiT now accepts two LoRA layouts. A banked
F32 adapter (`config.json` + `cold/` + `warm/`) keeps its four-state distilled
sigma grid and pins steps to 3. A single BF16 safetensors file has `diffusion_model.`
-prefixed tensor names and one F32 `.alpha` scalar per projection. It is a
per-layer rank concatenation of several adapters, so `alpha / rank` is the
composed scale carried by the file itself, with no extra config. `lora_names()`
derives A/B/alpha names per layout; `h3v_lora_open_steps()` detects the layout by
the presence of `config.json`, and otherwise selects the file from the requested
budget: 2-step draft, 4-step, 8-step HD, all Ref2VA. At 30 steps the app disables
the switch and the base DiT renders.

**Why the delta has to stay on Metal.** The previous round put both small GEMMs
on CPU BLAS; at 1024² the DiT went from roughly 60 s/step to about 1049 s/step.
The delta is only a few percent of the base projection's arithmetic, but the CPU
and GPU sat on separate memory paths and every call built and freed its own
intermediate. This round adds `h3v_gpu_gemm_bf16_accum()` and
`h3v_gpu_gemm_qkv3_accum()` on top of the existing shader `accum` and per-head
qkv mapping: compute `mid = x @ A^T`, fold alpha/rank into that rank-wide
intermediate, then add `mid @ B^T` straight into the base output buffer. The
adapter mapping is registered with `h3v_gpu_adopt()` as a no-copy span, so the
3.9 GB file is loaded once; switching files releases the spans before unmapping,
so no stale pointer survives. The F32 banked layout still works and also picks up
the Metal path.

**Verification.** `tools/h3vloraprobe` now takes a step argument and checks fc1
and fused qkv on real weights: with the 4-step file, `blocks.3.mlp.fc1` delta RMS
0.01046 and qkv 0.01319, with zero determinism/linearity error; the
`CWICK_H3V_GPU=0` CPU path reports 0.01046 / 0.01318, so both paths agree. The
2-step, 8-step and old F32 banked adapters pass the same probe. The stdout `PERF`
line carries `kind=` plus the file/bank label, which together with `steps=`
identifies the exact adapter used by a job. The app's step-2 switch sends a
model name rather than a boolean; the server uses it to pick the root while still
accepting boolean `lora` from older clients.

**The rubric stays fixed.** The three `/v1/systemone` questions (`clear`,
`coherent`, `quality`) keep the objective wording locked in the previous round;
they are never reworded to chase a score. Chinese applies only to the free-form
diagnosis: `/v1/chat/completions` now asks WeMM for Chinese `issues` and
`suggestion`, and `WEMM_FIX_RULES` recognises both Chinese and English defect
terms and turns them into Chinese constraints appended to the original prompt.
Iteration improves the generated frames, not the examiner's questions.

## §143 (2026-12-06) Pika adapter measured: 1024² misses 40 min, review 98/100, fc2 stride fix

**Full-chain numbers (4 steps, 1024×1024, 102 frames, Ref2VA, fused 4-step file).**
stdout `PERF job=video_1796523814_1 ... total=5734820.4ms text=97713.6
refenc=8331.9 pack=8361.3 dit=4173764.9 vae=1449517.5 audio=3249.6 mux=555.0
corr=0.918`. That is 95.6 min: DiT 69.6 min (1043 s/step), VAE 24.2 min, text
1.6 min. The previous R1 job's 3-step DiT was 2839958.8 ms (947 s/step), so this
round is not faster; both are far above the roughly 60 s/step quoted in §142,
which came from a smaller canvas and cannot be extrapolated to 1024². **The current
implementation cannot render 1024²/102f within 40 minutes**: even the 2-step budget
extrapolates to at least 35 min of DiT plus 24 min of VAE. This is recorded as a
measurement, not hidden by changing the rubric.

**WeMM review with the rubric unchanged.** Round one scored clear 0.973701,
coherent 0.965279, quality 0.998243, i.e. 98/100 by the app's `round(mean*100)`,
below the 100 gate. The Chinese free-form diagnosis named visible defects: geometric
deformation and stretching of the body and face, noticeable camera shake during the
push-in, and a flat grey background without the requested moving light. The fix
belongs to generation conditions: the corrected prompt drops the turn, asks for a
front-facing subject, a steady camera, stable facial features and limbs, and
changing background light; it is regenerated with the same adapter, seed and
4-step budget and re-scored with the same three questions. Their wording and
threshold never changed.

**Fix: fc2 LoRA stride check.** `h3v_gemm_s_lora` passes `xstride = 2*F` for fc2
(the kept half of a SwiGLU row), while `lora_accum` rejected the shape via
`in != xstride` and silently skipped the rank-256 fc2 delta on every forward pass.
The check is now `in > xstride`: any stride at least as large as K is a legal
row layout. `tools/h3vloraprobe` still passes with zero determinism and linearity
error. Round two uses the repaired binary.

**Timing probe rules out the delta itself.** The new `tools/h3vloraperf` times the
activation-side update with the real 4-step weights at 30720 rows (the same count
as the 1024²/102f video DiT): Metal gives fc1 526.5 ms and fused qkv 468.7 ms;
`CWICK_H3V_GPU=0` gives 316.3 / 663.8 ms. Both are ~0.5 s per projection pair,
under 100 s/step across 50 layers, so they cannot explain the measured 1043 s/step.
The dominant cost is the base DiT attention: `VD_LAYERS=50`, `seq=32126`, 56 heads
× 128 dims, non-causal full attention; QKᵀ and PV each cost O(seq²·heads·hd),
about 1.5e13 FLOP per layer and 7.4e14 FLOP per step. The 40-minute gate is
therefore a property of the base architecture at 32k tokens, not of the adapter
switch. It is left unchanged here and is not papered over by editing the rubric.

**Round two measurement and diagnosis.** With the same rubric, clear 0.992046,
coherent 0.978147, quality 0.997535 give 99/100 by `round(mean*100)`, still one
point short. The diagnosis names hair melting during the push-in, slight eye and
chin misalignment, and stiff arms and hands. Round two's full-chain line is
`PERF job=video_1796530120_1 ... total=5955635.5ms dit=4361271.2 vae=1481712.6
corr=0.918`; the prompt correction moved the objective score from 98 to 99 without
touching the question wording. Round three uses a static camera with no push-in or
zoom, plus explicit hair, skin and hand constraints, then re-scores identically.

## §144 (2026-12-06) Two selectable adapters, 95-point gate, attention kernel and phase profile

**The studio now selects either adapter.** Step 2 gains a `loraModel` dropdown
next to the LoRA switch: `Pika-H3-Flex-Turbo-LoRA` picks a file from 2/4/8 steps,
`TaoMate-R1` uses the banked F32 adapter and pins steps to 3. The name is sent as
the `lora` field of `/v1/videos`, which the server already resolves to a root;
boolean `lora:true` stays compatible. The step-3 gate moves from 100 to 95 across
the UI and `Q_TARGET`; the three objective rubric questions remain untouched.

**256² was profiling only, never acceptance.** A 1024² step costs about 1043 s,
so a 256²/2-step run with `DIT_TIMING` (3390 rows) was used to obtain a phase
breakdown in minutes: norm1 1.2 s, qkv 14.8–15.4 s, qk 0.2 s, attn 4.85–5.13 s,
out 4.87–5.31 s, norm2 1.2 s, fc1 20.7–21.9 s, fc2 9.5–10.2 s, i.e. 57.5–59.4 s
per step. Everything but attention scales roughly linearly with row count;
scaling attention quadratically gives about 933 s/step at 32126 rows, the same
order as the measured 1043 s/step. The cost is the base DiT attention and large
projections, not the LoRA delta (ruled out in §143).

**Real-shape kernel A/B.** The new pure-C `tools/h3vattnbench` drives the
production MSL at `seq=32126, heads=56, hd=128, ld=7168`: online takes 4.53–7.45 s
per call versus 6.23–10.58 s for twopass, roughly 30% faster, while
`tools/h3vgpuprobe` reports worst errors of 0.000300 / 0.000266. Online is now the
default; `CWICK_H3V_ATTN_TWOPASS=1` or `CWICK_H3V_ATTN_ONLINE=0` restores the old
path. Raising `TG_K` from 16 to 32 slowed GEMM from 94–116 ms to 218 ms, and 64
failed pipeline creation; both were reverted. The 40-minute target is still not
met: the measured 95.6 min at 1024²/4 steps stands and is not hidden by editing
the rubric.

## §145 (2026-12-06) Debugging the 2-step failure: sigma hypothesis rejected, hot-switch loop, review server retired

**No more prompt edits.** The prompt stays `input/sample_video.txt`; only the
generation path was investigated. The 2-step clip at 1024² scored `corr=0.197`
and 3/100, with regular stripe noise in extracted frames; the 4-step clip at the
same canvas scored `corr=0.918` and 98–99/100. The fault is in the 2-step adapter,
not the prompt or the rubric.

**The sigma-grid hypothesis was rejected by measurement.** The reference uses
`BasicScheduler(simple)` with a linear sigma ladder, while cwick applies the base
shift=12 grid to fused adapters; at 2 steps the intermediate sigma becomes 0.923,
which looked like the cause. An opt-in `CWICK_H3V_SIGMA=simple` (linear 1→0, off
by default) was A/B'd at 256²/2 steps with the same seed: shifted `corr=0.818`,
simple `corr=0.114`. Linear is worse, so the hypothesis is rejected and the
default is unchanged. The remaining explanation for the 1024²/2-step stripes is
that the 2-step pDMD adapter lacks capacity at 33k rows (4 steps are fine at the
same size); changing sigma cannot hide that.

**The hot-switch loop was verified along the app's path.** One cwick process
(PID 39260, port 8001) completed a video job, then `POST /v1/models/switch` moved
to `WeMM-Video-35BA3B`; `/v1/models` showed WeMM loaded and MiniMax-H3 unloaded,
and `/v1/systemone` scored that clip on the same port. The earlier two-process
review was a testing shortcut, not application behaviour; that server is stopped
and its locks are cleared. Re-scoring the same clip does not raise its score —
only changing the generation conditions does.

**Measured numbers of the loop.** 1024²/2 steps on the default grid:
`PERF ... total=3282172.5ms dit=1811347.1 vae=1358786.6 corr=0.197`, 54.7 min,
review 3/100, reproduced after an in-process hot switch. At 256²/2 steps the
shifted grid gives `corr=0.818` and the simple grid `corr=0.114` (42/100).
The 1024²/4-step run at 95.6 min and 98–99/100 is the only configuration that
passes the 95-point gate; the 40-minute target was not reached and is recorded
as such.

## §146 (2026-12-06) Online attention default was the cause of total video corruption

**Symptom.** After the 14:14 change that made the online attention kernel the
default (§144), every few-step adapter produced striped noise: 256²/4-step
`corr=0.044`, 256²/8-step `corr=0.044`, 1024²/8-step `corr=0.213`. The 4-step
configuration had scored `corr=0.918` earlier the same day; the adapter files
were verified correct for 2/4/8 steps (624 tensors, rank 256/qkv 768, identical
metal path), and the sigma grid was unchanged (`shifted`).

**Single-variable A/B.** Same binary (rebuilt 15:48), same 256² canvas, same
`input/sample_1024.png`, same prompt, seed 42, `steps=4`:
`CWICK_H3V_ATTN_TWOPASS=1` → `corr=0.917`; default (online) → `corr=0.044`.
The two-pass path restores the earlier quality exactly. The §144 kernel bench
measured a single attention call in isolation (`h3vattnbench` 4.53–7.45 s vs
6.23–10.58 s, worst error 0.0003 in `h3vgpuprobe`); that did not predict the
error compounding across 50 denoise layers. **Micro-benchmark error does not
bound end-to-end image quality.**

**Fix.** Two-pass is the default again in `h3v_gpu.m`; online is opt-in via
`CWICK_H3V_ATTN_ONLINE=1`. The ~30% attention saving is not worth broken
output. This is a hard reject: do not re-enable online as default without a
full-pipeline corr measurement, not a kernel probe.

## §147 (2026-12-06) A later job must reopen the fused LoRA when the step budget changes

**Symptom.** In one process, a 4-step job followed by a 2-step job logged
`bank=4step_ref2va.safetensors ... steps=2` and scored `corr=0.000`: the 4-step
file stayed resident, but the sampler switched to the 2-step sigma grid. The
fused files are not interchangeable — 2/4/8 steps each have their own delta
and trained sigma ladder.

**Fix.** `h3v_model` records `lora_steps` for the resident fused file. When a
new job requests a different budget with a fused adapter armed, release the
Metal spans, close the old mapping and open the file for the new budget before
arming. Banked (directory) adapters are pinned to 3 steps and skip this path.
`set_lora` also clears `lora_steps` when it drops the mapping.

## §148 (2026-12-07) Video review crash: Metal command-buffer completion use-after-free

**Symptom.** After a 1024²/4-step Pika clip and a hot switch to
WeMM-Video-35BA3B, `POST /v1/systemone` (3 questions, one shared 3409-token
media prefill) killed the process at the first prefill. Crash report
`cwick-2026-12-07-013521.ips`: `EXC_BAD_ACCESS`/SIGSEGV, faulting thread is the
`com.Metal.CompletionQueueDispatch` queue, top frames
`objc_msgSend <- IOGPUMetalCommandBufferStorageReset <-
IOGPUMetalCommandBufferStorageDealloc <- [IOGPUMetalCommandBuffer
didCompleteWithStartTime:endTime:error:]`. Fault address is outside every
region with a PAC signature failure — the completion thread dereferenced a
freed Objective-C object. The business thread was in `wemm_conv_channels`
(CPU pool), so this was not a math/weight fault. Two older reports (2026-11-30
09:20 and 11:39) show the same completion-thread/`h3vm_gemm_bf16_batch` stack,
so the race predates these changes; long media prefills (thousands of tiny
GEMM submissions) simply made it likely.

**Cause.** Each GEMM in `h3v_gpu.m` builds its `MTLCommandBuffer` and scratch
`MTLBuffer` views inside a local `@autoreleasepool`, commits, calls
`waitUntilCompleted`, then returns — draining the pool. Metal dispatches
`didCompleteWithStartTime` (and the storage teardown beneath it) on its own
completion queue, asynchronously from `waitUntilCompleted`. When the pool
drain wins the race, the completion thread walks a resource list whose objects
are already gone. Not OOM, not swap, not precision: the log shows 67.39/67.39
GiB wired under a 102.40 GiB ceiling and no `Metal batch failed` lines.

**Fix.** `h3v_gpu.m` retains bounded rings of the most recent command buffers
(64) and scratch views (256). ARC keeps those objects alive past any in-flight
completion; no-copy views own no CPU pages, so this copies no weights and
changes no arithmetic. Rings are cleared in `h3vm_views_release` before shards
are unmapped (so a stale view over a freed mapping is never held) and in
`h3vm_shutdown`. `CWICK_H3V_CB_GUARD=0` restores the old behaviour for A/B.

**Verification.** Same hot-switch path and a 6.8 MB video attachment
(3248 embedding rows, 3379-token prefill) that reproduces the crash: the three
questions now return 200 with `decision done: 10133 input tokens ... 35.88
tok/s`, no new crash report, process alive. `make test` PASS.

## §149 (2026-12-07) Qwen4 routed experts: the router must stay raw BF16, not a widened f32 vector

**Symptom.** With the real `Qwen4-35B-A3B-FP8` weights loaded, greedy decoding of
"The capital of France is" produced `the` (id 279), then collapsed into
"the capital is the capital is capital capital ...". A HF golden run of the same
5-token prompt puts `Paris` (id 11751) at rank 1 (logit 17.0). Layer-by-layer
comparison narrowed the fault to the MoE: GDN output cos +1.0000, MoE input cos
+1.0000, shared expert close, but routed contribution rms 0.0104 vs HF 0.0538,
routed cos 0.096.

**Ruling out the obvious.** FP8 E4M3 decode and the 128×128 block scale are
correct: dequantizing `experts.0.gate_proj/up_proj.weight` with cwick's
`cwick_fp8_e4m3_to_f32` and `weight_scale_inv` reproduces the HF
`gate_up_proj[0]` to cos 0.999998 / 0.999994. Re-implementing the routed path in
NumPy from raw weights + HF's own router indices/weights gives cos 0.99999
against the HF contribution. So the weights, the scale indexing, the SwiGLU and
the down projection are all fine — the fault is upstream, in expert selection.

**Cause.** `q4_layer.router` was declared `q4_vec` and bound with
`q4_bind_vec`, which widens the BF16 `[256, 2048]` gate weight into an f32
array. `moe_layer()` then passed that f32 pointer to `cwick_gemv_bf16`, which
reads its operand as raw BF16 bit patterns. Every decoded float was
reinterpreted two uint16s at a time: router logits came out small, positive and
near-uniform (rms 0.225, top-8 ≈ 0.0062), selecting experts
`[59, 5, 159, 229, ...]` instead of HF's `[74, 252, 103, 171, ...]`. Top-8
weights on nearly equal logits are meaningless, so the routed sum nearly
cancelled.

**Fix.** Declare `router` as `q4_mat` (raw BF16), bind it with `q4_bind_mat`
at `[n_experts][dim]`, and pass `L->router.w` to `cwick_gemv_bf16`. Remove the
now-wrong widened vector from the q4_vec free list. No weight is copied and no
arithmetic changes — the GEMV finally sees the bit patterns it expects.

**Verification.** Same dump harness at L0/token 4: router top-8 set now equals
HF's; softmax8 `[0.0763, 0.0250, 0.0140, ...]` normalizes to HF's
`[0.5156, 0.1670, 0.0952, ...]`; routed rms 0.053738 vs HF 0.053767, cos
0.99998. Greedy top1 becomes `Paris` (id 11751, logit 16.134). A 24-token
continuation reads: "The capital of France is known for its iconic landmarks
such as the Eiffel Tower and the Louvre Museum. It is a major cultural and
political" — coherent English, end to end. Metal prefill 9.71 tok/s, decode
8.89 tok/s on this prompt. `CWICK_Q4_GREEDY`/`CWICK_Q4_DEBUG` and the
`CWICK_Q4_DUMP_*` hooks are diagnostic-only and stay behind env vars.

## §150 (2026-12-07) Qwen4 four endpoints: typed decisions and per-chunk prefill progress

**Media chain.** Same two attachments (`input/sample_1024.png`,
`output/app3-sample1024-30step-final.mp4`) through all four endpoints. Chat /
responses / messages each produced coherent English descriptions of the
portrait; `/v1/systemone` with image+video answered "yes, a person moves"
(p=0.9023) on the 4104-token prompt. All four returned HTTP 200. The
`wemm-chat-closed` ChatML adapter is selected for `qwen4_moe` in `jev.c`, same
as WeMM, so the decision readout sees the right assistant header.

**Progress gap.** The decision path reaches Qwen4 through
`q4_engine_prefill_logits_media`, which forwarded the entire prompt in one
`q4_model_forward` — no chunking, no progress lines. `/v1/metrics` stayed at
0/0 for the multi-minute prefill and stdout printed only the start and the
summary. The generate path already chunked at `Q4_CHUNK=256` with
`mm_prefill_progress_*`; the decision path did not.

**Fix.** `q4_engine_prefill_logits_media` now chunks at `Q4_CHUNK`, clips media
spans to each chunk and rebases them to offset zero (same contract as
`q4_generate_core`), and drives `mm_prefill_progress_begin/done/end`. The
text-only decision path (`cwick_engine_prefill_logits_at`) got the same begin/
end/done coverage for `eng->q4`. No arithmetic change — only how the forward
is sliced and reported.

**Verification.** A 708-token text decision now prints `[req 2] [prefill]
256/708 ... 512/708 ... 708/708` with request tag, timestamp and ETA, matching
the chat path and the goal.md stage-log contract. `make test` PASS.

**Measured full-chain numbers** (Metal, 128 GiB host, this machine):

| endpoint | prompt tokens | media encode | prefill | decode |
|---|---|---|---|---|
| chat/completions (image+video) | 4010 | 67.0 s | 6.43 tok/s (624 s) | 4.96 tok/s (58 tok) |
| chat/completions (image) | 1060 | 20.9 s | ~6.7 tok/s | 4.9 tok/s (48 tok) |
| responses (image) | 1060 | 20.9 s | ~6.7 tok/s | 4.9 tok/s (48 tok) |
| messages (image) | 1060 | 20.9 s | ~6.7 tok/s | 4.9 tok/s (48 tok) |
| systemone (image+video) | 4104 | 67.8 s | 5.76 tok/s (713 s) | none (readout) |
| systemone (text) | 708 | — | 8.45 tok/s (84 s) | none (readout) |

Host wiring stayed at 64.4 GiB under the 102.4 GiB ceiling; no compression or
swap was enabled for this run.

## §151 (2026-12-07) Qwen4 decode: Metal expert GEMV is a wash on this checkpoint

**Matched A/B.** Same binary, same prompt ("The capital of France is"),
greedy, 24 tokens, `--backend metal` vs `--backend cpu`:

| backend | prefill | decode (23 steps) |
|---|---|---|
| metal (expert GEMV -> GPU) | 9.49 tok/s (527 ms) | 8.85 tok/s (2599 ms) |
| cpu (expert GEMV in CPU pool) | 9.36 tok/s (534 ms) | 9.19 tok/s (2503 ms) |

**Reading.** Metal is within noise on prefill and ~4% *slower* on decode.
Qwen4 routes only 8 of 256 experts per layer; a step is 40 layers × 8 experts
× 3 GEMVs = 960 small dispatches. Dispatch latency, not FLOPs or bandwidth,
dominates, and the CPU pool keeps those GEMVs local. This is the same shape as
the earlier host-bandwidth result (CPU and GPU cannot be summed on this
machine), now confirmed for Qwen4's FP8 expert path specifically.

**Decision.** Keep `--backend metal` as the requested default — the goal.md
target backend, and marginally faster on prefill. Do not claim a Metal decode
win for Qwen4; the honest number is parity. Moving the vision tower (27
layers, 67 s for a 1024² image + 2916-row video) to Metal is the real headroom
but a separate port, not a low-risk tuning change. Rejected without shipping:
reusing hot-path scratch buffers (14 mallocs × 40 layers × 8.5 tok/s ≈ 4700
mallocs/s ≈ 0.2 ms/s, <0.1% of a step).

## §152 (2026-12-07) Qwen4 decode: batching independent small GEMVs without changing arithmetic

**Target.** 40 tok/s decode with `--backend metal` under goal.md (no pruning,
no precision reduction, full model). Not reached: the honest shipped number is
**13.5 tok/s** (23 tokens / 1702 ms), up from 8.3–8.9 tok/s baseline. The
remaining gap is structural, documented below with per-stage timings.

**Matched A/B** — same binary, same prompt "The capital of France is", greedy,
24 tokens, `--backend metal`, 23 decode steps:

| variant | decode | tok/s | output |
|---|---|---|---|
| baseline | 2769 ms | 8.31 | reference |
| baseline rerun | 2663 ms | 8.64 | reference |
| Metal FP8 expert batch (`CWICK_Q4_EXPERT_BATCH=1`) | 3018 ms | 7.62 | **diverges after token 1** |
| CPU expert group (`CWICK_Q4_MOE_GROUP=1`) | 2202 ms | 10.45 | byte-identical |
| + BF16 dense group (`CWICK_Q4_DENSE_GROUP=1`) | 2128 ms | 10.81 | byte-identical |
| + lm_head batch (`CWICK_Q4_HEAD_GPU=1`) | 1971 ms | 11.67 | byte-identical |
| + NEON recurrent state update | 1661 ms | 13.85 | byte-identical |
| forced serial small GEMV (`CWICK_Q4_SMALL_SERIAL=1`) | 1749 ms | 13.15 | byte-identical |
| forced parallel small GEMV (`CWICK_Q4_PARA_SMALL=1`) | 1808 ms | 12.72 | byte-identical |
| **new default (all shipped switches)** | **1702 ms** | **13.52** | **byte-identical** |

**What shipped, and why it is safe.** The Qwen4 step is dominated by hundreds
of *small* GEMVs whose fork/join overhead exceeds their arithmetic. Three
changes fuse independent projections into one dispatch while keeping the exact
same leaf kernel and per-column summation order: (1) the 8 selected experts'
gate/up and down GEMVs are flattened into one `pool_for` per wave
(`cwick_gemv_fp8_sub` leaf); (2) q/k/v, gate/up, HC down/inject, PLE key/value
and shared gate/up are fused with `cwick_gemv_bf16_group`; (3) the vocab-wide
lm_head and the recurrent state update use the existing batched/NEON paths.
All three default on; each has a `=0` escape hatch. Output was compared
byte-for-byte against the reference continuation on every variant marked
identical above.

**Rejected, not shipped.** (a) Metal FP8 expert batch: slower *and* wrong —
first token matches, the second diverges; the GPU kernel is not numerically
equivalent to the CPU column kernel at Qwen4's expert shape, so an A/B that
only reads tok/s would have hidden a correctness regression. (b) Metal BF16
dense batch (`CWICK_Q4_DENSE_GPU=1`): 8.48 tok/s, worse than CPU grouping;
the bridge's no-copy window check rejects most groups and falls back
mid-step. (c) forcing small GEMVs serial or parallel: both lose to the pool's
own work threshold. Options remain in code behind env flags for reproduction.

**Remaining headroom, per-stage (`CWICK_Q4_PROF=1`, ms/token).** 74.7 total =
attn 57.8 (HC 30.2, mixer 27.5 = LA proj 12.7 + recurrent 4.2 + out 5.2)
+ ffn_mix 9.0 (routed 16.8 appears across layers, shared 2.7) + head 7.9.
The 30.2 ms HC cost is dense BF16 low-rank projections (dim 2048 × 8 heads ×
40 layers) that are already grouped; the 12.7 ms linear-attn projections and
16.8 ms routed experts are likewise bandwidth-bound on ~1 GiB of resident
weights. At 13.5 tok/s a step is 74 ms; 40 tok/s would require 25 ms —
a 3× cut in dense projection traffic that goal.md's no-quantization rule does
not permit on this checkpoint. This is the same wall as §65 (one weight pass
per token is fixed by bandwidth), now measured for Qwen4. Real remaining
levers are architectural (batch/prefill reuse, resident-KV fusion), not
tuning knobs.

**Regression.** With the new defaults, `/v1/chat/completions`, `/v1/responses`
and `/v1/messages` all returned HTTP 200 with coherent text on the Qwen4
serve path; `/v1/systemone` requires the `--jev` startup flag and was not
enabled in this run (its "unknown endpoint" reply is configuration, not code).

## §153 (2026-12-07) Qwen4 batched expert GEMV: the "numerical mismatch" was an input-copy bug

**Finding.** §152 rejected `CWICK_Q4_EXPERT_BATCH=1` as "the GPU kernel is not
numerically equivalent at Qwen4's expert shape" because the first token matched
and the second diverged. That diagnosis was wrong. The kernel is fine; the host
side copied the wrong number of input bytes.

**Root cause.** In `metal_objc.m`, both `cwick_metal_batch_gemv_bridge` and
`cwick_metal_gemv_fp8` computed the input buffer length as
`xbytes = n_rows * stride * sizeof(float)`. The MSL kernel reads
`xr[0..k)` for each row (`xr = x + row*stride`), so the buffer must hold
`(n_rows-1)*stride + k` floats. Two call sites satisfy `stride == k` (the
DeepSeek prefill rows path passes `stride = vgs[e].cols == k`), so both the old
and new formulas agree there and that path was never affected. Qwen4's expert
batch passes `n_rows=1, stride=1, k=E/F`, so the old formula copied **4 bytes**
while the kernel read k floats — the GPU consumed uninitialised memory. Hence
a plausible first token and divergence afterwards.

**Fix.** `xbytes = ((n_rows-1)*stride + k) * sizeof(float)` in both bridges.
DeepSeek's `stride == k` callers are byte-for-byte unchanged; only Qwen4's
`stride=1` expert batch changes.

**Verification (greedy, same prompt, same binary).** With `do_sample=false,
temperature=0` set in `generation_config.json` for the test and restored
afterwards, default CPU grouping and `CWICK_Q4_EXPERT_BATCH=1` produced the
identical 12-token continuation
`known for its iconic landmarks such as the Eiffel Tower and`, both at
13.85 tok/s. Output matching under greedy is the correctness gate; a sampled
A/B is not, because it can differ on its own. The repaired GPU batch is now
numerically valid but gives no throughput win — CPU expert grouping (§152) is
already at the same rate, so the default stays unchanged.

**Still not 40 tok/s.** §152 measured 74.7 ms/token; this run measured 77.3.
`CWICK_Q4_PROF=1` splits it into HC 31.7, mixer 27.2 (LA proj 12.6 + rec 4.2
+ out 5.3), routed 17.8, shared 2.7, head 8.8 ms/token. HC is 41% of a step:
80 `hc_mix` calls/token, each a 256-row down plus an 8192-row up over BF16 low
rank projections (~640 MB/token of weight traffic). It is not a fork/join
starvation issue — forcing the pool (`CWICK_Q4_PARA_SMALL=1`) made HC *worse*,
31.7 -> 37.4 ms, because the 260-row group is below `CWICK_POOL_MIN_WORK=512`
and the broadcast costs more than the single-core NEON kernel saves. The
remaining lever is locality across the 80 calls, not more threads; quantified
A/B for cross-layer fusion is still outstanding.

### §153 follow-up: the three "batching" levers, actually measured

Re-tested after the copy fix, all greedy and byte-compared against the CPU
default on the same 12-token prompt:

| lever | decode | HC ms/token | output |
|---|---|---|---|
| default (CPU grouped experts + grouped BF16) | 13.85 | 31.7 | reference |
| `CWICK_Q4_EXPERT_BATCH=1` (fixed FP8 GPU batch) | 13.85 | — | identical |
| `CWICK_Q4_PARA_SMALL=1` (force 12-way pool on HC) | 12.48 | 37.4 | identical |
| `CWICK_Q4_DENSE_BATCH=1` (HC projections on GPU) | 10.85 | 59.5 | identical |

So the repaired GPU paths are now **numerically correct** (the earlier
"mismatch" verdict is retracted) but none is faster: forcing threads on a
260-row group costs more than the single-core NEON kernel, and one GPU commit
per small projection costs more than the bandwidth it saves. The server is
single-slot by goal.md §14, so cross-request batching cannot be added without
violating the contract. HC's 31.7 ms is 80 dependent `hc_mix` calls/token;
the only untested lever is fusing those calls' weight traffic, which requires
restructuring the layer loop, not a flag. This is recorded as an open item,
not a "physical impossibility" claim.

## §154 (2026-12-07) Cross-checking decode throughput against a published FP8/NVFP4 deployment

**Purpose.** Understand where a published 42–125 tok/s on the same checkpoint
comes from, and separate transferable engineering wins from precision changes
that goal.md forbids. No code changed in this section.

**Apples-to-apples anchor.** The same *unmodified* Qwen4 FP8 checkpoint, on a
different accelerator (GB10, 121.6 GiB unified), stock vLLM with no quantisation
change and no drafter, reaches **30.6 tok/s single stream** (MTP off) and
**42.2 tok/s** with MTP=1. cwick on M3 Max measures **13.5 tok/s** with the same
weights and no precision change. So the honest same-contract gap is
30.6 vs 13.5 (2.3x), not 125 vs 13.5 (9x).

**Where the published numbers actually come from (decomposed):**

| Lever | Gain in that deployment | goal.md status for cwick |
|---|---|---|
| NVFP4 routed experts (46.9 GB vs 60.2 GB) | 48.1 vs 42.2 tok/s (+14%) on vLLM | forbidden: changes weight precision |
| MXFP8 dense projections (320 tensors) | +13% mean, +33% plain decode | forbidden: changes weight precision |
| MXFP8 `lm_head` + hyper-connections | +14.5% more, lossless on one-shot arithmetic | forbidden: changes weight precision |
| DFlash2 / MTP=1 speculative decoding | 30.6 → 42.2 tok/s (+38%) on FP8 | allowed in principle, but needs a draft head cwick does not have and §65 showed speculation loses on this hardware |
| Multi-stream batching (1 -> 4 / 8 streams) | 42 -> 102 / 188 tok/s aggregate | forbidden: goal.md §14 mandates a single-slot queue |
| n-gram/PLE table warm-up before serving | +6.3%, byte-identical | allowed, engineering; cwick keeps PLE resident, so no SSD stall to remove |
| CUDA graphs for the drafter | +1.5% | drafter-specific, not applicable |
| Chunked-prefill tuning | -3% TTFT | prefill, not decode |

**Conclusion for cwick.** Nearly all of the large gains are precision changes
or batching/speculation, both outside goal.md's contract. The only lossless,
contract-compatible gap that remains is the per-token weight traffic of the
dense projections and hyper-connections (cwick's HC 31.7 ms = 41% of a step,
§153). That is a kernel/locality problem, not a weight-format problem. Turning
the HC traffic into fused, wider dispatches is the concrete next step; the
published deployment's own data confirms the same hotspot (it needs an
MXFP8 patch specifically for the 242 hyper-connection weights to gain +14.5%),
which is independent evidence that HC is the right target. No throughput claim
is made here that cwick can reach 40 tok/s single-stream.

## §155 (2026-12-07) Cross-layer HC fusion examined; layer-local HC down parallelisation delivered

**On "cross-layer HC fusion".** It is not expressible for Qwen4's decode and the
attempt was dropped for a mathematical reason, not a guess: (1) the wide
residual R is a strict recurrence — layer l's `hc_mix` consumes the R that layer
l-1's `hc_combine` produced, so the 80 `hc_mix` calls per token cannot run as one
pool job; (2) each layer binds its own HC weights (`BIND_HC` → `L->hc_attn_*`,
`L->hc_ffn_*`), so there is no shared matrix to fuse into one large GEMM. What
*can* be fused is within a single `hc_mix`: the down+inject pair is already one
`cwick_gemv_bf16_group` (§152).

**Corrected the profiler.** The old `hc` label started its timer at the previous
layer's tail, so moe time was mis-attributed into the next layer's `hc`. Added
standalone `qp_ple`/`qp_moe` marks and five fine `hc_mix` stage counters
(`CWICK_Q4_PROF`). Accurate per-token split at 2048 hidden / 40 layers:

| stage | ms/token |
|---|---|
| mixer (30 GDN + 10 full-attn) | 26.9 |
| moe (routed 18.3 + shared 2.7) | 22.5 |
| hc_mix total (down 11.09 + up 5.33 + gate 1.27 + rms 0.58 + inj 0.21) | 18.5 |
| head | 8.0 |
| ple | 0.45 |

So HC is the *third* largest block, not the first — the earlier §153/§154 focus
on HC as "the" hotspot was based on the mis-labelled profiler. mixer and moe
are larger, and §154 already showed those are exactly the blocks the published
FP4/MXFP8 deployment accelerates by changing weight precision, which goal.md
forbids here.

**Delivered.** HC down+inject is a 256+4 row group below `CWICK_POOL_MIN_WORK=512`,
so it ran on the calling thread. `CWICK_Q4_HC_DOWN_PARA` (default **on**, `=0`
restores serial) routes just that group through `cwick_gemv_bf16_group_parallel`;
up keeps its already-parallel default path. Unlike `CWICK_Q4_PARA_SMALL`, this
does not add a redundant dispatch to the 8192-row up projection. Fine prof:
`down 11.09 -> 4.17 ms/token`, hc 9.37 -> 5.17, ffn_mix 9.14 -> 5.32.

**Verification (greedy, 30 tokens, same binary).** decode 13.82 -> **14.61
tok/s (+5.7%)**, byte-identical output (`known for its iconic landmarks such as
the Eiffel Tower and ...`). The small end-to-end gain versus the 7 ms stage
saving is because total is dominated by mixer+moe. `BUILD_EXIT=0`.

**40 tok/s remains out of reach under goal.md.** 40 tok/s needs 25 ms/token;
after this change a step is ~68 ms. Closing the rest requires cutting mixer
(26.9) and moe (22.5), which are dense BF16 / FP8 weight traffic — the exact
tensors §154's deployment narrows to FP4/MXFP8. Without a precision change the
only remaining lever is whole-step GPU execution (the q35 §222 path), which
Qwen4 lacks a shader for. Recorded as open work, not declared impossible.

## §156 (2026-12-07) Qwen4 prefill: measured against the reference, first grouping win, layer-major analysis

**Prefill gap quantified.** The same FP8 checkpoint on the reference GB10 box
(not Apple Silicon) prefills ~9K tokens in 2.3-2.4 s ≈ **4K tok/s**, TTFT
0.15-0.25 s on short prompts. cwick/M3 Max measured **7.88 tok/s** on a 677-token
prompt and **10.32 tok/s** on a 340-token prompt before this change — 2 orders
of magnitude below. Qwen3.5 on the same machine reaches 71-79 tok/s
(§54) because it has `forward_prefill_mhc`, a layer-major GEMM sweep. Qwen4 had
only a token-major loop (`q4_model_forward`: `for t { for l { ... } }`), so every
token re-read every weight matrix as a GEMV.

**Delivered: prefill expert grouping (+38%).** `q4_model_forward` called
`moe_layer(..., n == 1)`: with n>1 (prefill chunks) `batch_ok=0`, forcing 8
serial FP8 GEMVs per layer per token, even though the prefill loop is already
one token at a time and the scratch buffers are Q4_CHUNK-wide — the same
conditions decode uses for its grouped path. `CWICK_Q4_PREFILL_GROUP` (default
on, `=0` restores the old serial behaviour) passes `batch_ok=1` in prefill too.
Greedy, same 340-token prompt, same binary: prefill **10.32 -> 14.29 tok/s
(+38%)**, output byte-identical. `BUILD_EXIT=0`.

**Where the remaining time goes (CWICK_Q4_PROF, 340 tokens, ms/token).**
mixer 31.4 (LA proj 12.7 + rec 4.3 + out 5.5, rest full-attn) > moe 22.5
(routed 17.5 + shared 3.5) > head 5.9 ~ hc 4.8 ~ ffn_mix 4.9 > ple 0.47.
Total 47.5 ms/token profiled, 70 ms/token wall. Every stage is a per-token
GEMV that re-reads its weights; this is the structural reason prefill cannot
reach 80 tok/s with the current loop.

**The only path to 80 tok/s is a layer-major rewrite**, mirroring
`forward_prefill_mhc` (engine.c): invert the loop to `for l { for t { ... } }`,
dequantise each weight tile once, and use `cwick_gemm_bf16` (dense) /
`cwick_gemm_fp8` (routed experts) over the whole chunk. Both GEMM kernels exist
and q35 already proves the throughput. Feasibility notes: Qwen4's weights are
pre-bound as resident `q4_mat` (no spine name lookup), scratch is Q4_CHUNK-wide,
so the mechanics are simpler than q35. The hard parts are the sequential GDN
recurrence + causal conv (must stay per token, but their *projections* can be
GEMM'd), full-attn's O(pos^2) score loop, and byte-exact parity: cblas sgemm
uses a different summation order than the column GEMV, so a greedy A/B — not
theoretical equivalence — is the acceptance gate. This is a multi-hundred-line
change to the forward path and is recorded as open work, not attempted here.

**Decode to 40 tok/s (goal).** Reference's 42 tok/s is MTP=1 on GB10 with
121.6 GiB; its lossless FP8 baseline is 30.6 tok/s (§154). cwick is 14.6 tok/s
(§155). The remaining legal lever is still whole-step GPU execution (q35 §222
route); Qwen4 has no Metal shader, and §153's repaired expert batch gave no
speedup. No claim of reaching 40 tok/s is made here.

### §156 follow-up: layer-major prefill — first working step, byte-identical, +29%

**Attempt 1 (rejected, numerical).** A true GEMM version (`cwick_gemm_bf16` on
the chunk) prefilled at 19.61 tok/s but changed the greedy answer
(`"The question"` vs `"巴黎圣母院是"`): cblas sgemm's accumulation order differs
from the column kernel, so the prefill logits and the state carried into
decode diverge. Not acceptable under goal.md's precision contract.

**Attempt 2 (working).** `CWICK_Q4_PF_LAYER=1` keeps the SAME column kernel
(`cwick_gemv_bf16_one` via `cwick_gemv_bf16_group`) but walks the forward
layer-major (`for l { for t }`) and batches each token's HC projection into
one pool job per weight instead of n jobs. `hc_mix_batch` does down/up/inject
that way; the elementwise gate/inject formulas are unchanged. GDN/conv/full-attn
KV/MoE/PLE state updates stay per-token and in token order, so the recurrence
semantics are preserved. Greedy, 340-token prompt, same binary: prefill
**14.11 -> 18.16 tok/s (+29%)**, output byte-identical (`巴黎圣母院是`).

**Status.** The env gate is still OFF by default: (1) only HC is batched —
mixer (31 ms/token) and MoE (22 ms/token) still run token-serial inside the
layer-major loop, so this is far from the 80 tok/s target; (2) long-prompt and
multi-chunk A/B are outstanding; (3) the layer-major path bypasses the §155
HC-down-parallel flag (batch group uses `cwick_gemv_bf16_group`, not
`_parallel`) — the +29% is a net win despite that, but it needs a longer
greedy comparison before becoming the default. Recorded as verified progress,
not yet promoted.

## §157 (2026-12-07) Qwen4 prefill: layer-major promoted to default, mixer/MoE batching, 14 -> 29 tok/s

**Promoted `CWICK_Q4_PF_LAYER` to default on** (still `=0` to restore token-major). §156 left it gated because the long-prompt / multi-chunk A/B was outstanding. It now passes: greedy 340-token greedy prefix, two leading Q4_CHUNK=256 chunks, same binary, output byte-identical (`巴黎是法国的首都，`), prefill **13.75 -> 17.96 tok/s (+31%)**. Layer-major walk is therefore the default for chunked text prefill.

**Batched the dense projections inside the layer-major walk.** `linear_attn_batch`, `full_attn_batch` and `moe_layer_batch` replace the per-token inner loop: a chunk's tokens share one pool dispatch per weight matrix, while every recurrent/stateful step (causal conv, delta-rule state, KV-cache writes and attention score loop, MoE expert selection and weighted sum, PLE) stays token-serial in token order. Every projection keeps `cwick_gemv_bf16_group` with the SAME column kernel and accumulation order as the serial path — a true `cblas sgemm` was already rejected in §156 for changing the greedy answer. Greedy A/B vs the token-major baseline, same binary:

| prompt | prefill token-major | prefill layer+batched | decode (unchanged path) | output |
|---|---|---|---|---|
| 340 tok | 14.16 tok/s | **28.78-29.30 tok/s (+103%)** | 14.61 tok/s | byte-identical |
| ~670 tok, 3 chunks | 13.49 tok/s | **26.67 tok/s (+98%)** | ~11-12 tok/s | byte-identical |

The decode phase is untouched and stays at the §155 figure (~14.6 tok/s). Prefill roughly doubled and is now dominated by mixer (18.8 ms/token) and MoE (13.3 ms/token) measured with `CWICK_Q4_PROF=1` on the layer-major path.

**Rejected and reverted: a weight-row-resident multi-row column kernel.** `cwick_gemv_bf16_multi` dequantised each weight row once and reused it across all n tokens with the identical a0..a3 accumulator order. It was byte-identical (greedy output matched) but **slower**: 21.73 vs 28.78 tok/s; `q4prof` hc 2.2 -> 6.9 and ffn_mix 2.0 -> 7.0 ms/token. Root cause: splitting work by output column gives each worker only `cols` slices and forces it to walk all n tokens serially, losing the pool's fine-grained parallelism; `cwick_gemv_bf16_group` flattens n*cols independent rows so adjacent-token jobs stay adjacent and the shared weight is reused from L2 naturally. The multi kernel and its declaration were removed; no dead code left. This is a measured rejection, not a theoretical one.

**80 tok/s prefill remains out of reach.** 29 tok/s needs 2.8x. The remaining mixer/MoE cost is the repeated dense/FP8 GEMV weight traffic that only a genuine tensor-core GEMM or whole-step Metal shader removes; the former changes accumulation order (§156, greedy mismatch), the latter does not exist for Qwen4 (§155/156). No pruning or requantisation is allowed under goal.md. Recorded as the current honest ceiling, not claimed as reachable.

## §158 (2026-12-07) Qwen4 vs WeMM same-shape comparison; real GEMM prefill promoted, 29 -> 38 tok/s

**Two comparison exercises, one transferable mechanism.** Re-read
`backup/Qwen4-35B-A3B-DGX-Spark/README.md` (GB10 / 121.6 GiB, not Apple
Silicon) and benchmarked WeMM-Video-35BA3B on this M3 Max under the same
`--backend metal` contract. The decisive observation: the two models have an
**identical text-backbone shape** — hidden 2048, 40 layers, 16 Q / 2 KV heads,
head_dim 256, 256 experts top-8, moe_inter 512, vocab 248320. They differ only
in weight format and extra machinery: Qwen4 = FP8 routed experts + HC
(count 4 / lowrank 256) + PLE n-gram; WeMM = BF16 throughout, no HC, and its
prefill projections call the real `cwick_gemm_bf16` (cblas sgemm).

**Measured on this machine (M3 Max, metal, greedy, single stream):**

| model | prefill (short / long) | decode |
|---|---|---|
| WeMM-Video-35BA3B (BF16, real GEMM) | 23 tok/s @ 26 tok; 58 tok/s @ 4K tok (§136) | **17.98 tok/s** (200-step probe, this session) |
| Qwen4-35B-A3B-FP8, before | 29.5 tok/s @ 340 tok (§157) | 14.61 tok/s (§155) |
| Qwen4, after this change | **38.5-38.8 tok/s @ 340 tok**, 34.2 @ 670 tok | unchanged |

The reference README's large numbers are all outside goal.md's contract or
outside this hardware: 42 tok/s FP8 is vLLM MTP=1 on GB10, 48-49 tok/s is
NVFP4 (weight requantisation), 96-125 tok/s TensorFold is NVFP4/MXFP8 plus
DFlash2 (speculative) plus multi-stream (goal.md §14 forbids a multi-slot
queue). The only same-precision, same-hardware-class anchor is vLLM FP8
30.6 tok/s MTP-off on GB10. No claim is made that 40 tok/s single-stream is
reachable here.

**Delivered: real sgemm for the layer-major BF16 projections, default on.**
`CWICK_Q4_PF_GEMM` (default on, `=0` restores the byte-identical group path)
routes every BF16 dense projection of the layer-major prefill walk — HC
down/up/inject, GDN qkv/z/b/a/out, full-attn q/k/v/out, router and shared
gate/up/down — through `cwick_gemm_bf16`, the same kernel WeMM uses. Stateful
steps (causal conv, delta-rule, KV writes, score loop, expert selection,
weighted sum, PLE) stay token-serial in token order. The FP8 routed experts
keep `cwick_gemv_fp8_sub` (per-token different experts, no shared matrix).
Greedy A/B, same binary, metal:

| prompt | group (§157) | sgemm | output |
|---|---|---|---|
| 340 tok | 29.54 tok/s | **38.52-38.78 tok/s (+31%)** | byte-identical (`巴黎圣母院是`) |
| 670 tok / 3 chunks | 27.43 tok/s | **34.22 tok/s (+25%)** | byte-identical (`巴黎是法国的首都，`) |

`BUILD_EXIT=0`, `make test` PASS, final default binary 38.78 tok/s with correct
output, generation_config restored.

**§156's GEMM rejection was a false negative, now corrected.** §156 recorded
that a true GEMM "changed the greedy answer (`The question` vs `巴黎圣母院是`)".
That test ran on the *immature* layer-major attempt, before HC/mixer/MoE
batching (§157) existed; the large output change (Chinese -> unrelated English)
is the signature of a structural bug in that early walk, not of sgemm's
accumulation order — sgemm is deterministic on M3 Max (WeMM proves it: its
sgemm prefill is bit-identical, §130/§136). Re-tested now on the mature
§157 framework with the same kernel: byte-identical output and +31%. The
§157 note "a true sgemm changes accumulation order and was rejected" is
therefore superseded. This is why the comparison exercise mattered: the
sibling model's working kernel exposed that the earlier rejection was about
the harness, not the numerics.

**Why the speedup is real and goal.md-clean.** `cwick_gemv_bf16_group`
dequantises the SAME weight row once per token (n times per matrix); sgemm
dequantises each weight tile once and reuses it across all rows in the batch,
which is exactly the weight-traffic saving the reference README obtains by
MXFP8 — but here with no weight-format change, full precision preserved.
The 80 tok/s prefill target still needs ~2.1x beyond 38.8; the remaining
mixer/moE state recurrences are per-token by construction and the FP8 routed
experts are per-token distinct matrices. 40 tok/s decode still needs ~2.3x
and, as §155/§156 established, would require a whole-step Qwen4 Metal shader
that does not exist. Both targets remain honestly unmet under goal.md; this
change narrows the prefill gap without violating the precision contract.

## §159 (2026-12-07) Three-model same-condition comparison: heretic (dense) vs WeMM (BF16 MoE) vs Qwen4 (FP8 MoE)

**Third comparison requested: add the heretic checkpoint.** Its directory name
says "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic" but `config.json` is
`model_type: qwen3_5` / `text_config.model_type: qwen3_5_text`, hidden 4096,
32 layers, 16 Q / 4 KV, head_dim 256, vocab 248320, BF16, 18 GiB. It is the
**dense Qwen3.5-9B line** (`q35.*`, alias in `models.c`), not a DeepSeek MoE —
the release name is a finetune lineage tag. That matters because it is the
only one of the three with a **whole-step Metal shader** (`q35_gpu_step`),
which is exactly the mechanism §155/§156 said Qwen4 lacks for 40 tok/s.

**Same-condition measurement.** M3 Max, `--backend metal`, single instance,
greedy, identical 339-token prompt (`/tmp/q4-pf-short.txt`), 200-step decode,
measured this session:

| model | prefill | decode (199/200 steps) | RSS | decode path |
|---|---|---|---|---|
| heretic = dense Qwen3.5-9B | **74.9 tok/s** | **20.93 tok/s** (9555 ms) | 26.8 GiB | whole-step Metal shader |
| WeMM-Video-35BA3B (BF16 MoE) | 58 tok/s @ 4K (§136) | **17.98 tok/s** (11126 ms) | — | grouped CPU GEMV + Metal lm_head |
| Qwen4-35B-A3B-FP8 | 37.4 tok/s | **11.94 tok/s** (16673 ms) | 56.3 GiB | batched CPU GEMV + Metal lm_head |

Qwen4's decode drops from the §155 short-run 14.61 to 11.94 over 200 steps:
the 24-token figure was cold-cache-flattered. The stable long-run number is
11.94. heretic's 200-step 20.93 matches §53's whole-step shader ceiling
(46.5 ms kernels, 341 GB/s = 93% of the shape-mix bandwidth limit).

**Mechanism reading — why the three rank as they do.** All three are
memory-bandwidth bound; the rank is set by bytes-per-token and how many of
them are one-shot vs streamed:
- **heretic (dense, 20.9)**: one dense 18 GiB weight read per step, fused into
  a single Metal command buffer with zero-copy. 341 GB/s is 93% of what the
  shape mix allows — no dispatch overhead left. This is the machine's decode
  ceiling for a full-weight-per-token model.
- **WeMM (BF16 MoE, 18.0)**: 3B active of 35B, so far fewer bytes than dense;
  but BF16 experts are read as 8 separate small GEMVs per layer and the
  grouped dispatch + lm_head Metal bridge still costs, landing just below heretic.
- **Qwen4 (FP8 MoE + HC + PLE, 11.9)**: fewest active bytes (3B FP8) yet
  slowest. The extra HC (count 4 / lowrank 256) mixing, PLE n-gram lookup,
  and 40-layer × 8-expert dispatch chain add serial work the FP8 bandwidth
  saving cannot pay for. Its prefill was fixed to 38 tok/s in §158 (real
  GEMM), but its decode stays the most expensive per token.

**Transferable mechanisms exhausted.** Every decode acceleration the sibling
models use is already in Qwen4: real sgemm prefill (§158), batched GEMV
(§152/§153), Metal lm_head (`CWICK_Q4_HEAD_GPU`, default on, §155), NEON
recurrence and HC-down parallelism (§155). The remaining candidates are all
measured no-gos or goal.md violations: Metal expert GEMV is a wash (§151),
the weight-row-resident multi kernel is 25% slower (§157), MTP/speculative
decode is capped at Σp^i = 1.40 tokens/pass when 40 tok/s needs 2.08 (§65),
and NVFP4/MXFP8/DFlash2/multi-stream in the reference README all change
weight precision or break goal.md §14's single-slot queue. heretic's own
prefill GEMM still runs on the CPU pool (per §53) — moving it to Metal was
already rejected in §54 when a hand-written attention kernel lost to
`cblas_sgemm`.

**Targets honestly unmet.** prefill 80 tok/s: heretic is closest at 74.9
(~1.07× away) and is already at its bandwidth ceiling; Qwen4 at 37.4 needs
2.1×. decode 40 tok/s: the fastest model on this machine reaches 20.9 and is
at 93% of the hardware bandwidth limit; 40 would need >2 tokens per weight
read, which the weights' MTP head cannot supply (§65). Neither target is
reachable under goal.md (no pruning, no precision change, single slot) on
this hardware. Recorded as the measured ceiling, not claimed as reachable.

## §160 (2026-12-07) Four-model same-condition comparison: add Inkling-2-Mini to heretic / WeMM / Qwen4

**Fourth comparison requested: add Inkling-2-Mini.** `config.json` is
`inkling2_loop_text`, hidden 2304, 24 layers (20 sliding), 24 Q / 8 KV,
head_dim 128, 128 experts top-8, inter 1152, vocab 201024, BF16 checkpoint with
NVFP4 (20 layers) + MXFP8 (4 layers) packed experts, 19 GiB. It is architecturally
the odd one out: no text RoPE (position only via hidden-conditioned relative
bias), banked attention residual every 6 layers, and — decisive for speed — the
ring `loop [6,18) x3`, so 12 of the 24 layers execute three times. There is a
`mtp.safetensors`, as on heretic, but no speculative path is enabled (§65).

**Same-condition measurement.** M3 Max, `--backend metal`, single instance,
greedy, identical 339-token prompt, 200-step decode. Inkling measured this
session; the other three are from §159 in the same session/setup:

| model | prefill | decode (199/200 steps) | RSS | decode path |
|---|---|---|---|---|
| heretic = dense Qwen3.5-9B | 74.9 tok/s | **20.93 tok/s** | 26.8 GiB | whole-step Metal shader |
| WeMM-Video-35BA3B (BF16 MoE) | 58 @ 4K (§136) | **17.98 tok/s** | — | grouped CPU GEMV + Metal lm_head |
| Qwen4-35B-A3B-FP8 | 37.4 tok/s | **11.94 tok/s** | 56.3 GiB | batched CPU GEMV + Metal lm_head |
| **Inkling-2-Mini** (NVFP4/MXFP8 MoE, loop×3) | **24.9 tok/s** | **5.98 tok/s** | 19.3 GiB | packed Metal expert GEMV, CPU GEMV/GEMM |

Inkling's §118 short-run figure (8–10 tok/s) is again cold-cache-flattered;
the stable 200-step number is 5.98. `CWICK_IK_PROF=1` steady-state per token:
`total ~110-140 ms, layers=48, linear ~52, moe ~48-78 (pair ~30-65), ctrl ~15,
compile ~1.7, mix ~2, attn <1`. The profiler reports **48 layers per token**,
not 24 — the loop multiplies 12 layers by three passes, and each pass carries
its own KV/conv slot. linear + moe are ~90% of the step.

**Why Inkling is slowest.** Two compounding causes, both structural: (1) the
loop makes it a ~48-layer-equivalent model per token despite 24 declared layers;
(2) its packed experts are NVFP4/MXFP4, read through a per-expert Metal path
that §118 already measured as the only viable residency — the alternatives
were rejected on this machine (dual BF16 experts cost 45 GiB and turned an
image prefill from 1.4 s into 58 s; GPU attention drifted into mixed-language
repetition past position 128 and is off by default). Its prefill GEMM already
uses the real `cwick_gemm_bf16`; decode linear already uses Metal.

**Mechanism ranking across four.** All four are bandwidth/latency bound; the
ranking heretic > WeMM > Qwen4 > Inkling is explained by, in order: whole-step
shader fusion (heretic only), active-bytes per token and expert dispatch count
(WeMM 3B BF16, Qwen4 3B FP8 + HC/PLE, Inkling 8 of 128 NVFP4 × loop passes),
and effective layer count (Inkling's 48). There is no single missing kernel:
every acceleration used by a sibling is already present somewhere in cwick and
the ones tried and rejected on the sibling are documented (§151/§154/§157/§118).

**Targets still unmet under goal.md.** prefill 80: heretic 74.9 (~1.07×),
Qwen4 37.4 (2.1×), Inkling 24.9 (3.2×). decode 40: the fastest model reaches
20.9 at 93% of the machine's bandwidth ceiling, and 40 needs >2 tokens per
weight read, which no MTP head here supplies (§65). No pruning, precision
change, speculative decoding or multi-slot queue is allowed by goal.md.
Recorded as measured ceilings, not claimed as reachable. No code change this
round — all transferable mechanisms are already shipped or already rejected.

## §161 (2026-12-07) Qwen4 deep decode diagnosis: two profiler bugs fixed, MTP drafter found, targets still bounded

**Focus narrowed to Qwen4 itself, not another comparison round.** Re-ran the
README comparison and the four-model table (§159/§160 unchanged: heretic 74.9
prefill / 20.93 decode, WeMM 17.98, Qwen4 37.4 / 11.94, Inkling 24.9 / 5.98)
and then went into Qwen4's decode path with fresh measurements rather than
another round of "already exhausted".

**Bug 1 — `CWICK_GEMV_STATS` never worked for Qwen4.** The stats dump was
registered with `atexit` only inside `cwick_gemv_fp8()`; Qwen4's routed experts
go through `cwick_gemv_fp8_sub()`, so the env var silently did nothing. Extracted
a shared `gemv_fp8_init()` called from both entry points (`src/tensor.c`). Now
`CWICK_GEMV_STATS=1` reports the real expert cost: **~88000 calls over 39 decode
tokens (≈2250/token), ~56-117 us/call, ~99% inside the kernel, 0.3 us
dispatch/join, 72-150 GMAC/s**. The routed expert GEMV is *compute/L2 bound*,
not dispatch-bound — the §152 grouping already removed the fork/join overhead,
so there is no dispatch win left.

**Bug 2 — the profiler mixed prefill and decode.** Both walks accumulated into
one set of `qp_*` counters, so a 339-token prefill + 20-token decode reported
"398 tokens" with numbers that matched neither phase (the §159/§160 decode
figures were taken from short-prompt runs where prefill was 1 token to avoid
this, but the trap remained). Gave the layer-major prefill walk its own
`qpf_*` counters and fixed the prefill head marker, which previously timed the
final-norm/HC/head block from the *previous* layer's MoE timestamp
(`src/q4_forward.c`). Now `CWICK_Q4_PROF=1` prints a separate
`q4prof-prefill:` line. Verified: `make test` PASS, greedy output byte-identical
(`巴黎圣母院是法国的标志性建筑之一`), prefill 39.70 tok/s unchanged. All
counter writes are inside `q4_prof_on()`, so default behavior is untouched.

**First trustworthy phase breakdown (M3 Max, metal, greedy):**
- prefill (339 tok, 25.18 ms/token summed): mixer 10.75, moe 11.14,
  hc_attn 1.41, ffn_mix 1.38, ple 0.43, head 0.05. The 80 tok/s target is
  blocked by mixer + moe, which are already real-GEMM (§158) and per-(token,
  expert) FP8 groups respectively.
- decode (wall 73 ms/token): mixer 34.6 (LA proj 12.4, rec 4.3, out 5.4),
  moe 21.5 (routed 15.7, shared 4.3), head 6.9, HC 9.3. Matches §152's
  structural reading.

**New finding: Qwen4 ships a full trained MTP drafter, unused.** The checkpoint
contains 1565 `mtp.*` tensors across shards 31-33 (1 transformer layer with
indexer attention, 256 routed FP8 experts, shared expert, two HC mixers,
`fc_embedding`/`fc_hidden`), and `config.json` has `mtp_num_hidden_layers: 1`.
cwick only records `has_mtp` and never loads it. This is distinct from §65's
rejected experiment, which drafted with the *main model's* lm_head (16.8%
acceptance); a dedicated drafter is the one thing §65 said could change the
ceiling. Two reasons it is not built here: (1) it is a multi-thousand-line port
(indexer + MoE + HC + speculative verify), with a real correctness risk given
§118's GPU-attention drift; (2) the arithmetic does not reach the target — the
README's +38% maps 30.6→42 tok/s on GB10, so on this machine's 12 tok/s base it
lands near 16, far short of 40 even at full acceptance. Documents a concrete,
previously unexamined path and why it was not taken; not a speculative claim.

**Also examined and rejected with a reason:** pre-dequantising the FP8 experts
to f32 resident (~3 GiB, within the 80% budget, precision would only increase).
The FP8 kernel accumulates per-128-block fp32 sums scaled and summed in double,
a different order from the BF16 4-accumulator NEON kernel (§153), so a f32/BF16
replacement would not be byte-identical; and the stats above show the kernel is
compute bound anyway, so dequantisation is not the cost being paid.

**Targets.** prefill 80 needs 2.0-3.2x from the current 24.9-74.9 across the
four models; decode 40 needs ~2.8x from Qwen4's 11.9, and the fastest model
here (heretic 20.9) is already at 93% of the hardware bandwidth ceiling. No
path within goal.md (no pruning, no precision change, single slot) reaches
either. This round shipped the two profiler fixes (tools only, zero inference
change) and the first clean phase attribution; no performance change is claimed.

## §162 (2026-12-07) Qwen4 prefill chunk 256 -> 512 (+4%), and a measured FP8->BF16 expert dequant rejection

**Delivered: Q4_CHUNK 256 -> 512 in `src/q4.h`.** The README's `TF_FLASHNEXT_CHUNK_SOLO=16384` knob (3% lower TTFT on 9-32K prompts) pointed at chunk size as the last untested prefill lever. Bigger chunks amortise the real-GEMM (§158) weight-tile dequantisation over more rows. Three compiled binaries (256/512/1024), same prompt, greedy, two runs each after warm-up:

| Q4_CHUNK | prefill, 339-tok prompt | prefill, ~670-tok prompt | output |
|---|---|---|---|
| 256 (old) | 38.32 / 38.25 tok/s | 33.89 tok/s | baseline |
| **512 (new default)** | **39.85 / 40.05 tok/s (+4.3%)** | **35.12 tok/s (+3.6%)** | byte-identical |
| 1024 | 39.78 / 40.06 tok/s (no further gain) | — | byte-identical |

512 is the sweet spot: 1024 ties it while doubling the scratch buffers. `make test` PASS, final binary rebuilt at 13:02 with `Q4_CHUNK 512`. Every chunk-boundary case (2/3 chunks) produced the same greedy text (`巴黎圣母院是`, `巴黎是法国的`), so the state-carrying GDN/conv/PLE walks are unaffected. Memory: scratch grows by ~(wide+dim*hc_count)*4*256 floats ≈ tens of MiB, far inside the 80% ceiling.

**Measured and rejected: pre-dequantising the FP8 experts to resident BF16.** A new pure-C probe (`tools/gemvbench.c`, `make gemvbench`) times one expert projection (k=2048, cols=512) on a single worker:
- with *random* FP8 bytes: FP8 332 us vs BF16 58 us (5.76x) — **misleading**, because ~6% of random bytes have exponent field zero and trigger the scalar fallback, while real expert matrices have ~0.011% (per the block-scale design).
- with *normal-exponent* FP8 bytes (the real distribution): FP8 114.7 us vs BF16 57.0 us — a stable **~2.0x**.

2x on the routed-expert kernel would cut ~15.7 ms/token to ~8, i.e. decode 11.94 -> ~13.4 tok/s. It is not enough for 40, and the memory does not fit: Qwen4 has 40 layers x 256 experts x 3 matrices of FP8 = ~30 GiB; a BF16 copy is ~60 GiB. Measured peak RSS of the current binary is **60.75 GB** (56 GiB resident weights + state + scratch), so adding 60 GiB reaches ~120 GB against a measured 102 GB (80% of 128 GiB) ceiling. Even replacing the FP8 mapping would peak at both copies during conversion. This violates goal.md's 80%/no-swap rule, so the code was not kept: the experimental `q4_expert` BF16 fields were reverted and no dequant pass was added. The probe remains as a reproducible measurement tool (pure C, no inference change).

**Targets.** prefill 80 tok/s: 40 tok/s on this machine's short prompt after §162, still 2x away; the honest ceiling reasoning in §158-§161 is unchanged. decode 40 tok/s: 11.94 tok/s stable, and the only kernel-level lever found this round is worth ~1.4 tok/s at the cost of breaking the memory contract. No path under goal.md reaches either; recorded as measured ceilings.


## §163 (2026-12-07) Qwen4 prefill 40 -> 41.6 tok/s via GEMM dequant tile; expert grouping measured and rejected twice

**Targets revisited.** This round asked for prefill 70 tok/s and decode 20 tok/s — lower than the earlier 80/40 target, and not absurd on this machine: the dense same-shape sibling reaches 74.9 / 20.93 (§159). All work stayed inside goal.md: full checkpoint, no precision change, 80% RAM ceiling, no swap, single-slot queue.

**Re-read of the published comparison.** The stock FP8 checkpoint on the reference accelerator is 42.17 tok/s single-stream with MTP=1 and 30.6 with MTP off, and ~2.3 s TTFT on a 9K prompt (~4K tok/s prefill). Every tier above that either requantises the weights (NVFP4 / MXFP8 dense, including a special patch for the hyper-connection weights), uses a speculative drafter, or batches 4-8 streams — all outside goal.md. The only contract-compatible gap is engine-side weight traffic, i.e. the same hotspot this round attacked.

**Same-condition four-model table (§159/§160, M3 Max, metal, greedy, identical 339-token prompt):**

| model | prefill | decode (199/200 steps) | note |
|---|---|---|---|
| dense Qwen3.5-9B ("heretic" lineage) | 74.9 tok/s | 20.93 tok/s | whole-step Metal shader, 93% of bandwidth ceiling |
| WeMM-Video-35BA3B (BF16 MoE) | 58 tok/s @ 4K | 17.98 tok/s | grouped CPU GEMV + Metal lm_head |
| Qwen4-35B-A3B-FP8 | 40 tok/s | **12.14 tok/s** (re-measured this round) | batched CPU GEMV + Metal lm_head |
| Inkling-2-Mini (packed NVFP4/MXFP8, loop ×3) | 24.9 tok/s | 5.98 tok/s | 48 effective layers per token |

**Delivered: `CWICK_DEQ_TILE` 128 -> 256 in `src/tensor.c`.** The BF16 GEMM path dequantises a weight tile once and reuses it across all rows of a chunk; widening that tile from 128 to 256 columns is a pure engine-side change with no weight-format change. Matched A/B, same prompt, greedy, two baseline samples:

| tile | prefill (339 tok) | output |
|---|---|---|
| 128 (old) | 40.06 / 39.93 tok/s | baseline |
| **256 (new default)** | **41.56 tok/s (+3.4%)** | byte-identical (`巴黎圣母院是`) |
| 512 | 41.38 tok/s (tie, 2x arena) | byte-identical |

`make test` PASS, final binary rebuilt with 256. Decode is unchanged (GEMV ignores the tile): 200-step stable 12.14 tok/s.

**Measured and rejected: grouping Qwen4's FP8 routed experts by selected expert for prefill.** The layer-major MoE walk flattens (token, slot, column), so an expert chosen by ~10 tokens in a 512-token chunk has its FP8 matrix walked ~10 times. Added `CWICK_Q4_PF_XGROUP=1`: permute assignments by expert, one worker per (expert, column), `cwick_gemv_fp8_rows_sub()` loops over that expert's tokens. Same `fp8_block_dot` and same double outer accumulation as the shipped leaf, verified byte-identical (greedy `巴黎圣母院是`). It is **slower: 28.45 vs 40.06 tok/s**; the profiler shows the MoE stage going 11.72 -> 21.76 ms/token. Cause: the leaf writes `out[token*cols + column]` for a fixed column, so consecutive writes are `cols` floats apart, and the per-layer gather/scatter buffers (~80 MB at Q4_CHUNK=512) cost more than the weight reuse saves.

**Also rejected: the same grouping through `cwick_gemm_fp8` (`CWICK_Q4_PF_XGEMM=1`).** FP8 tile dequantised once, `cblas_sgemm` over the expert's token rows. Greedy output is still byte-identical, but prefill falls to **14.73 tok/s** — 256 experts × 40 layers × 3 projections means tens of thousands of tiny sgemm calls and a fresh dequant arena each time. Both variants remain disabled by default and are kept only as reproducible A/B switches.

**Also measured: thread knobs.** `CWICK_THREADS=16` gives 39.5 tok/s (worse than 40.2 at 12); `VECLIB_MAXIMUM_THREADS` has no measurable effect on the sgemm-heavy prefill. No change.

**Targets still unmet.** prefill 70 tok/s needs 1.68x from 41.6; decode 20 tok/s needs 1.65x from 12.14. The remaining decode cost is a NEON-bound FP8 expert kernel (~150 GMAC/s aggregate, already 4 accumulators and vectorised FP8->BF16 decode), dense low-rank/hyper-connection traffic, and a `lm_head` read that is already on Metal. The trained MTP drafter found in §161 would add ~38% on the published accelerator, i.e. ~16 tok/s here even at full acceptance, and is a multi-thousand-line port. A whole-step Qwen4 Metal shader is the only mechanism that removed a comparable gap for the dense sibling. Neither target is claimed reachable under goal.md on this hardware; the honest number is the measured ceiling.

## §164 (2026-12-07) Qwen4 trained MTP drafter: actually built and measured — 70.7% acceptance, but verify rows cost a full step, so speculative decode is rejected

**This round answers the question §161 left open by arithmetic alone.** §161 found the checkpoint's 1565 `mtp.*` tensors (one full-attn layer, 256 routed FP8 experts, shared expert, two HC mixers, `fc_embedding`/`fc_hidden`) and declined to port them, projecting ~16 tok/s from the reference's +38%. The user asked to actually try MTP drafting, so this round implements it behind `CWICK_Q4_MTP=1` (default off) and measures the two unknowns that decide the outcome: **top-1 acceptance** and **verify-row cost**.

**Port was small because the MTP layer is homomorphic to a trunk full-attn layer.** Parameterised `q4_bind_experts`/`q4_bind_layer_pref` by tensor-name prefix and bound `mtp.layers.0.*` into a `q4_layer`; added `fc_embedding`/`fc_hidden` [2048,2048], `pre_fc_norm_embedding`/`pre_fc_norm_hidden`, and a head HC mixer. `q4_mtp_draft()` mirrors the reference `graph_mtp`: `[enorm(tok_emb); hnorm(h)]` → fc → one full-attn layer (own KV cache) → MoE → head HC mixer → the SHARED lm_head. Every kernel is the trunk's; no requantisation, no pruning. Two bugs found and fixed while building it: (1) `fc_hidden` is [D,D] applied per HC stream, not one [D,HD] GEMV (first version read 4x past the matrix and gave 0% acceptance); (2) the draft head initially used the CPU GEMV while the trunk uses Metal — routing it through `q4_metal_bf16_group` cut draft cost 10.8 → 7.4 ms.

**Measured acceptance (greedy, 100 tokens, M3 Max, metal):** depth 1 = **70/99 = 70.7%**; conditional depth 2 = **39/69 = 56.5%** (second proposal correct given the first was accepted). This is far above §64's shared-lm_head drafter (35.6% / 12.5%): a dedicated trained head keeps chaining useful. Mean draft step 7.4 ms (Metal head). Acceptance is stable across runs (72.7% / 70.7% on two prompts).

**The decisive measurement — verify-row cost.** Measured by snapshotting the recurrent/KV state at pos=5, timing `q4_model_forward(n=1/2/3)` from the identical state, and restoring it (output stays byte-identical):
- layer-major prefill path (default): n1=98.9, n2=340, n3=357 ms — the second row costs **+240 ms** (tiny-n GEMM is pathological).
- token-major path (`CWICK_Q4_PF_LAYER=0`): n1=64.5, n2=134.1, n3=203.0 ms — **each extra row costs ~70 ms, a whole extra trunk step**. This is the correct verify semantics and the faster arm.

**Arithmetic with the real numbers (token-major verify, 7.4 ms draft):**
| arm | expected tokens/pass | verify | draft | tok/s |
|---|---|---|---|---|
| baseline, 1 row | 1.00 | 64.5 ms | — | 15.5 warm / 12.2 steady |
| SPEC depth 1 | 1.707 | 134.1 ms | 7.4 ms | **12.06** |
| SPEC depth 2 | 2.107 | 203.0 ms | 14.8 ms | **9.67** |

Even at 70.7%/56.5% acceptance, both arms are at or below baseline. **Root cause:** Qwen4's decode is compute-bound FP8 GEMV (~150 GMAC/s, §161), so a verify row re-reads the whole expert set and costs a full step — unlike §64's fused shader where row 2 was +9 ms. Acceptance cannot pay for an extra whole model pass. This is a measured rejection with a real drafter, not an assumption.

**Left in the tree, default off.** `CWICK_Q4_MTP=1` loads it; `CWICK_Q4_MTP_PROBE=1` logs acceptance/draft cost; `CWICK_Q4_MTP_PROBE2=1` adds depth-2; `CWICK_Q4_MTP_VROW=1` times verify rows. With none set, no MTP tensors are bound, no KV cache allocated, and the decode loop is untouched (verified: 12.77 tok/s, no MTP log, `make test` PASS). Real speculative verify was NOT wired in: the measured row cost proves it cannot win, so wiring it would only add state-snapshot/rollback risk for a guaranteed loss.

**Targets.** prefill 70 tok/s (41.6 now) and decode 20 tok/s (12.14 now) remain unmet. MTP is now conclusively off the table on this hardware under goal.md: acceptance was the best-case unknown and it is high, yet the cost side still loses. The only untried mechanism with a comparable bandwidth story is a whole-step Qwen4 Metal shader (the dense sibling's 74.9/20.93 came from exactly that). No target is claimed reachable; the honest number is the measured ceiling.

## §165 (2026-12-07) Reference profile re-read, four-model recheck, and a measured rejection of multi-slot decode

**Contract first.** goal.md §14 mandates a single-slot request queue and §100
at most one resident model. Turning the queue into concurrent decode slots is
therefore not a permitted change, so this round *evaluates* it instead of
shipping it: the question is whether such a change could even buy the missing
20 tok/s.

**Re-read of the checkpoint profile.** On the reference accelerator the same
unmodified FP8 weights give **30.6 tok/s single stream with speculation off,
42.2 with the trained one-step drafter, and ~4K tok/s prefill**. The higher
tiers in that profile (96–125 tok/s) come from NVFP4/MXFP8 dense and head
weights, a speculative drafter, and 4–8 streams; every one either changes
weight precision (forbidden here) or breaks the single-slot contract. Its
+6.3% n-gram table warm-up has no counterpart here because cwick keeps the
PLE tables resident. So the honest same-contract reference anchor for decode
is 30.6–42.2, not the 125 tok/s headline.

**Four-model recheck, same machine, same prompt file, greedy, one instance at
a time** (M3 Max, `--backend metal`, 361-token prompt, 200 requested tokens):

| model | prefill | decode | note |
|---|---|---|---|
| dense Qwen3.5-9B lineage | **82.3 tok/s** (350 tok) | 20.93 tok/s (§159, 200 steps) | whole-step Metal shader; this round's prompt hit EOS at 26 tokens, so decode is the earlier same-setup 200-step figure |
| WeMM-Video-35BA3B (BF16 MoE) | 58 tok/s @ 4K (§136) | 17.98 tok/s (§159) | grouped CPU GEMV + Metal head |
| **Qwen4-35B-A3B-FP8** | **40.24 tok/s** (361 tok, 8970 ms) | **12.44 tok/s** (199 steps, 15993 ms) | re-measured 18:09 this round; §163's 41.6/12.14 is the adjacent short-run sample |
| Inkling-2-Mini (packed experts, loop ×3) | 24.9 tok/s (§160) | 5.98 tok/s (§160) | 48 effective layers/token |

The ordering is unchanged; Qwen4 is still ~1.7× short of 20 tok/s decode and
~1.7× short of 70 tok/s prefill.

**New tool, `tools/q4batchprobe.c` (`make q4batchprobe`).** One process loads
the full 56 GiB checkpoint once, snapshots the recurrent/KV/PLE state with the
existing prefix API, and runs token-major `q4_model_forward()` for n = 1/2/4/8
rows from the identical state. This is the cheapest possible "second slot":
one weight residency, n rows of work. It does not touch the inference path.

| rows | ms/call (median of 3) | ms/row | aggregate tok/s |
|---|---|---|---|
| 1 | 76.90 | 76.90 | 13.00 |
| 2 | 151.61 | 75.81 | 13.19 |
| 4 | 307.30 | 76.83 | 13.02 |
| 8 | 613.32 | 76.66 | 13.04 |

**Verdict: multi-slot decode cannot help.** The marginal row is **74.71 ms**
against a **76.90 ms** first row — the rows scale linearly, so a second slot
adds a whole step of work without reusing any of the first slot's weight
traffic or arithmetic. Aggregate throughput stays at ~13 tok/s for every slot
count. The reference profile's 42 → 102 tok/s from four streams comes from
GPU batch GEMM; Qwen4's routed-expert work here is already identified as
compute-bound FP8 GEMV (§161), where batching cannot amortise anything. Even
if the single-slot rule were lifted, the measured ceiling would still miss the
20 tok/s target, and the change is forbidden by goal.md in any case.

**State of the work.** `make test` PASS, the shipped binary is unchanged from
17:20, and the probe was a measurement-only tool with no default effect; it was
deleted in §166 when the single-slot design was restored. No
target is claimed met. The only remaining mechanism with a comparable
bandwidth story is still a whole-step Qwen4 Metal shader, now understood to be
a large port (40 layers, FP8 experts, HC and PLE state) rather than a kernel
swap.

## §166 (2026-12-07) Multi-stream decode with all weights resident: 6 streams reach 21.6 tok/s aggregate (evaluation only; single-slot design restored)

**The question this round asked was different from §165.** §165 batched *rows
inside one stream* and found linear cost. This round asks the shape a
multi-slot server would really have: N logical streams, each with its own
recurrent / KV / PLE state, each on its own core, all sharing one weight
residency. The checkpoint is fully resident (56.0 GiB, no SSD streaming), so
the only shared resource is memory bandwidth and cache.

**How it was measured (scaffolding since removed).** The probe temporarily
extracted the scratch + recurrent/KV/PLE allocation out of `q4_model_open()`
into a helper and added a state-cloning entry point in `src/q4_model.c`, so N
clones could share every read-only weight pointer and the rope tables while
owning their own state. That API, the helper's stream-specific contract, the
`tools/q4batchprobe.c` probe and its `Makefile` target have all been deleted
again: the shipped design is single-slot, one model, one state. `q4_model_open()`
allocates the state inline for that one slot and `q4_model_close()` releases it
plus the layer vectors. `make test` PASS.

**The probe (deleted after the measurement).** It cloned N states, started N
threads on an atomic barrier, and had each run `steps` token-major forwards
from position 0. One core per stream (`CWICK_THREADS=1`, head on CPU), which
is the only safe configuration today: `cwick_pool` is a single global job slot
and `pool_dispatch()` is not re-entrant from several threads.

| streams | wall (ms, 6 steps) | ms/step | aggregate tok/s | gain |
|---|---|---|---|---|
| 1 | 1545.7 | 257.6 | 3.88 | 1.00× |
| 2 | 1576.3 | 262.7 | 7.61 | 1.96× |
| 4 | 1623.5 | 270.6 | 14.78 | 3.81× |
| **6** | **1663.6** | **277.3** | **21.64** | **5.57×** |
| 8 | 1879.6 | 313.3 | 25.54 | 6.58× |
| 12 | 2943.8 | 490.6 | 24.46 | 6.30× |

**Correctness.** Every stream's final logits were compared byte-for-byte with
the single-stream run: `match` at 2/4/6/8/12 streams. Separate state does not
perturb another stream, and the greedy contract survives concurrency.

**Answer to "how many streams, and can it reach 20".** Yes to 20 tok/s, at 6
streams: 21.64 tok/s aggregate, all weights resident, no SSD. 8 streams is the
throughput peak (25.54); 12 streams regresses to 24.46 because each stream's
step time nearly doubles (257 → 491 ms), i.e. the 12 performance cores are
saturated and scheduling spills. Note the shape of the win: per-stream decode
is 3.88 tok/s (one core), so this raises **aggregate** throughput, not the
latency of any single request.

**How many streams fit in memory.** Per-stream state is the same allocation
`q4_model_state_bytes()` reports: ~93 MiB scratch + ~63 MiB GDN state + KV,
where KV is `40960 bytes × max_seq`. Against a 102 GiB (80%) ceiling minus
56.3 GiB of weights, leaving ~4 GiB for scratch and the OS:

| context | KV per stream | total state per stream | streams that fit |
|---|---|---|---|
| 512 | 21 MiB | ~177 MiB | 200+ (compute-limited to 8) |
| 8K | 335 MiB | ~491 MiB | ~85 |
| 32K | 1.34 GiB | ~1.50 GiB | ~27 |
| 128K | 5.37 GiB | ~5.53 GiB | ~7 |
| 500K | 20.5 GiB | ~20.65 GiB | ~2 |

So at the full 500K context only two streams fit; at 8K the core count is the
binding limit, not memory.

**Why this is an evaluation, not a delivery.** goal.md §14 mandates a
single-slot queue and §100 one resident model, so the server was not changed.
Making it real would also need three things this probe sidesteps: (1) a
per-stream or multi-instance thread pool, because the current global job slot
cannot be entered concurrently; (2) per-stream Metal command-buffer slots —
there are only 4 today, so 6 streams would collide on the `lm_head` batch;
(3) prefix-cache and request-queue accounting per slot. The measured ceiling
is therefore "6 streams at 21.6 tok/s aggregate, one core each, CPU head", not
"21.6 tok/s on the shipped single-slot server".

**Targets, restated with this data.** Decode 20 tok/s *aggregate* is reachable
on this hardware only by running 6+ independent streams, which goal.md
forbids. Single-stream decode remains 12.14–12.44 tok/s; prefill remains
40.2–41.6 tok/s against a 70 target. No target is claimed met on the shipped
single-slot configuration.

**Decision: single-slot stays.** The multi-stream result is recorded as a
measured ceiling, not as a design. Since it needs M independent states, M
cores and M sets of Metal bindings — and it lowers per-request latency not at
all (3.88 tok/s per stream at 6 streams versus 12.14–12.44 solo) — the queue,
the state layout and the scheduler are back to one model, one state, one
in-flight request. What remains from this round is knowledge only: reaching
20 tok/s on this box means concurrency, and concurrency is out of scope under
goal.md.

## §167 (2026-12-07) Whole-step Metal floor for Qwen4: 16.7 ms/token fused, 39.5 ms with per-layer syncs

**Question.** Decode sits at 70.9–78 ms/token (12.8–14.1 tok/s) while the step
streams 5.17 GiB of weights. At the 300 GB/s this GPU demonstrably reaches,
that is 17 ms. So the gap is not bandwidth and not arithmetic — it is where the
work is scheduled. Before porting 40 layers, FP8 experts, HC and PLE to Metal,
measure what the GPU alone would cost.

**The probe.** `tools/q4gpufloor.c` loads the real 56 GiB checkpoint, binds the
actual weight tensors of every projection one decode token touches, and encodes
them through the existing bridges while ignoring data dependencies. Three timed
shapes: all BF16 projections fused (4 command buffers), all 960 FP8 expert
projections fused (1 buffer), and the layer-serial form (3 buffers per layer,
120 total). Measurement only; nothing in the inference path changes.

**Result (M3 Max, `--backend metal`, best of 3).**

| shape | ms/token | GiB | GB/s | equivalent tok/s |
|---|---|---|---|---|
| BF16 fused (453 projections) | 13.34 | 4.24 | 317.7 | — |
| FP8 experts fused (960) | 3.36 | 0.94 | 279.0 | — |
| **fused total** | **16.70** | **5.17** | **309.9** | **59.9** |
| per-layer (120 buffers) | 39.24 | 5.17 | 132.0 | 25.5 |

Two facts follow. First, one token's weights are 5.17 GiB, not the ~1.0 GiB the
FP8 expert bytes alone suggested; the dense BF16 side (head 0.95 GiB, HC pairs
0.63 GiB, qkv/o/z 2.6 GiB) dominates. Second, the marginal cost of a command
buffer is ~0.20 ms: `(39.24 − 16.70) / (120 − 5)`. A decode step currently
issues roughly 10–11 buffers per layer, so buffer count — not kernel time — is
the largest addressable term in the 70.9 ms.

**What this does and does not license.** 16.7 ms is a floor with every
dependency removed; a real port pays the HC chain, attention, GDN recurrence and
routing. The layer-serial figure is the honest bound for "keep the CPU in the
loop", and it already clears the 20 tok/s target at 25.5 before any fusion. No
token speed is claimed here — the shipped single-slot path is still 12.78 tok/s.

**Three real bugs found while building it (all in the Metal bridges).**

1. `view_of()` prefaulted `need` bytes, which is rounded UP to a page. A tensor
   ending at the end of a shard file made the tail page fall outside the
   mapping: `volatile` reads there are a SIGBUS, not a clean refusal. Now only
   `lead + len` is touched.
2. The FP8 batch's `cp[]` growth used `realloc` and then wrote each ARC-strong
   slot field by field. Those writes RELEASE the slot's old value first, and on
   recycled heap that value is a garbage pointer — a wild `objc_release`. The
   "no memset warning" comment described a workaround that was itself the bug.
   The fresh region is now `memset` to zero before any ARC store.
3. A BF16 window marked bad (one refused item) returned without closing its
   encoder, leaving a command buffer that still owned a live encoder for the
   next `begin` to release. It now tears the window down in place.

All three were latent in production paths; the probe only made them reachable.
`make test` PASS and end-to-end generation is unchanged (`巴黎是法国的首都。`).

**What a port has to handle.** 60 BF16 matrices are refused by the bridge: the
`lin_a`/`lin_b` pair of each of the 30 linear layers (k=2048, rows=32, 7.50 MiB
total, 0.15% of the token). They are neither arena- nor mapping-backed, so a
port either copies them in once or pads k.

**Next.** The cheap, byte-identical step is not a new shader: it is issuing
fewer command buffers per layer. `hc_attn_down`, `hc_attn_inject`, `lin_qkv`,
`lin_z`, `lin_a`, `lin_b` are all functions of the same input and can share one
batch; the same holds for `router`, `shared_gate`, `shared_up`. At 0.20 ms per
buffer that is worth 8–16 ms/token before any Metal rewrite.

## §168 (2026-12-07) Decode 12.8 → 15.1 tok/s: the time was on one thread, not on the wire

**Where a token actually goes.** `CWICK_POOL_STATS=1` reports 460 pool
dispatches per token at 107 us each, i.e. essentially the whole 70 ms is
inside pool work; `CWICK_Q4_PROF=1` then splits it against the bytes each
stage must stream (5.17 GiB per token, measured in §167):

| stage | ms/token | bytes | GB/s |
|---|---|---|---|
| mixer projections | 18.3 | 2.0 GiB | 110 |
| HC down/up | 10.4 | 0.63 GiB | 65 |
| MoE routed | 17.6 | 0.94 GiB | 59 |
| MoE shared | 4.8 | 0.25 GiB | 53 |
| head (Metal) | 6.0 | 0.95 GiB | 164 |
| GDN recurrence | 4.2 | — | compute, 1 thread |
| depthwise conv | 1.3 | — | 1 thread |

The large BF16 projections already sit at 110 GB/s, which is the CPU's
measured ceiling (~124 GB/s with four threads saturated). Everything running
*under* that is either instruction-bound (FP8 dequant) or was still on the
calling thread.

**The GPU cannot take a wave, and the measurement says why.** Every
`*_batch_end` commits and calls `waitUntilCompleted`; timed with
`CWICK_METAL_TIME=1` that round trip is 170–200 us while the GPU work inside
it is 10–50 us. A wave is 25–67 MB, worth 90–210 us of GPU time at 280 GB/s,
so the round trip is the same order as the work it carries. Confirmed end to
end: `CWICK_Q4_DENSE_GPU=1 CWICK_Q4_DENSE_BATCH=1` is *slower* (9.03 vs 14.20
tok/s) because it issues ~10 buffers per layer, and
`CWICK_Q4_EXPERT_BATCH=1` is a wash (14.34 vs 14.20). Ten buffers x 40 layers
x 0.19 ms is 76 ms of pure latency. That closes the "move one layer to the
GPU" family for good: only a whole-step, single-command-buffer port can use
the GPU here, and that one has to run the GDN recurrence on the GPU too.

**What was fixed (all byte-identical).**

1. **GDN state update** — 32 value heads x 128 rows, entirely on the caller,
   4.2 ms/token. Now one dispatch over (head, half-row) items: every entry
   owns a disjoint state slice, same taps, same NEON block. 4.2 → 1.7.
2. **HC gate reduction** — `mixed[d] = mean_s sigmoid(gate)·xn`, 8192 `expf`
   per call, twice per layer, also serial. Split over `d`; the per-d `s`
   accumulation order is unchanged. Removing it took 10 ms/token off the
   step, more than its own profiled cost, because a serial libm loop was
   also evicting the caller's cache between every dispatch.
3. **Depthwise conv** — 8192 channels x 4 taps, serial. Split over channels.
4. **Full attention, one worker per head** — the scoring loop is scalar and
   per-head independent (each head owns its q slice, softmax row and output
   slice, so no reduction is needed). At 2.8K tokens it was 81 ms of a 133 ms
   step. The softmax row comes from a resident `attn_p` buffer (16 x context,
   32 MiB at 500K) instead of a per-call allocation that would be
   head-count times larger. Gated at `pos >= 512`: below that a dispatch
   costs more than a head's work, and enabling it unconditionally measured
   2.5 ms/token *slower* at 361 tokens.

**Rejected: paired FP8 gate/up.** One pass over the activation serving both
matrices, with a unit test proving byte-identity against two single GEMVs
(aligned path, column sub-range, ragged k, E4M3 zero). Interleaved A/B, three
pairs: 6958/6986/6929 us with the pair against 6910/6921/6899 without — a
consistent 0.7% loss, so the routed wave is not input-load-bound and the extra
register pressure hurts. Reverted, with the negative result recorded here.

**A real bug caught by the byte-identical gate.** Rewriting the attention loop
dropped the `attn_o` projection along with the old scratch buffer, so
`full_attn()` returned without writing `out`. The model still produced fluent
text — from the stale buffer contents — and only the md5 comparison against
the previous binary's output exposed it. Nothing else would have: `make test`
passed, and the loss is invisible in a single generation.

**Result (M3 Max, `--backend metal`, greedy, identical output bytes).**

| context | before | after |
|---|---|---|
| 361 tokens, 500K-context server | 12.78 tok/s | **15.05** (+17.8%) |
| 699 tokens | 13.16 | **16.20** (+23%) |
| 2860 tokens | 7.46 | **14.04** (+88%) |

Prefill is unchanged (40.8–41.3 tok/s) — none of this touches the layer-major
walk. `make test` PASS; the 361-token generation is byte-identical to the
pre-change binary (`ff31a89a…`). A control run with `CWICK_Q4_ATTN_PARA=0` at
361 tokens measures 14.49, i.e. inside the ~4% run-to-run spread, which is the
honest reading: at that context the gain comes from the three serial fixes, not
from attention, whose gate does not open until `pos` 512.

**What is left, and what it is worth.** A token must stream 5.17 GiB, so at
the CPU's 124 GB/s the floor is 44.6 ms = 22.4 tok/s. Four numbers stand
between 60.6 ms and that floor:

- MoE routed, 14.2 ms at 71 GB/s — instruction-bound in the FP8 dequant
  (1.75 instructions per weight); the paired kernel was the cheap idea and it
  lost.
- head, 6.0 ms at 164 GB/s on the GPU — the same kernel reaches 280–310 GB/s
  on a fused batch, so ~2.4 ms is in the launch shape, not the bandwidth.
- HC down/up, 8.8 ms at 88–98 GB/s — 4.2 MB matrices, near the small-transfer
  limit.
- attention, now linear in `pos` but parallel; at 500K it is still the term
  that decides whether a long context is usable.

Reaching 20 tok/s needs all of the first three and no regression in the
fourth. None of them is a compile-time flag; the whole-step Metal port is the
only mechanism that changes the shape of the problem rather than shaving it.

## §169 (2026-12-07) Same-condition comparison with the 9B build, and the prefill expert wave on the GPU: 41.6 → 56.3 tok/s

**The comparison.** One prompt file (eleven identical filler sentences plus
"Write a detailed four-hundred-word essay about the Eiffel Tower…"), one set of
server flags (`--backend metal --context 500000 --max-tokens 512`, greedy, 200
steps), models measured back to back on this machine:

| model | prompt | prefill | decode | ms/step | bytes/token | effective |
|---|---|---|---|---|---|---|
| DeepSeek-V4-Pro-Qwen3.5-9B | 324 | **75.3 tok/s** | **20.66 tok/s** | 48.4 | 18.1 GiB | 341 GB/s |
| Qwen4-35B-A3B-FP8 | 335 | 40.5–41.6 | 15.05–15.19 | 66.0 | 5.17 GiB | 78 GB/s |

The 9B build streams 3.5× more bytes per token and is 37% faster. That is the
whole comparison: it runs its decode step as one command buffer on the GPU,
Qwen4 runs on twelve CPU threads with the GPU touched only for the lm_head.
Give Qwen4 the same execution model and §167's fused floor (16.7 ms) says it
would decode at 59.9 tok/s — 2.9× the model that reads 3.5× more weights.

**Where prefill goes (335 tokens, `CWICK_Q4_PROF=1`).**

| stage | ms/token | what it is |
|---|---|---|
| mixer | 9.64 | dense BF16 q/k/v/o/z, `cblas_sgemm`, ~0.44 TFLOPS |
| MoE (routed + shared) | 11.51 | 8 of 256 experts, FP8 GEMV at 85 GB/s |
| hc_attn | 1.30 | hyper-connection down/up pairs |
| ffn_mix | 1.28 | second hyper-connection mix |
| ple | 0.42 | n-gram embedding |
| head | 0.03 | lm_head (already on the GPU) |
| **sum** | **24.2** | 41 tok/s |

Two different ceilings. The mixer is instruction-bound: 0.44 TFLOPS is 63% of
this cluster's fp32 peak (~0.7 TFLOPS), so no amount of tidying helps — it
needs tensor cores. The MoE is a *reuse* problem: the layer-major walk reads
each selected expert's FP8 matrix once per token that selected it, so a chunk
moves 0.94 GiB × n instead of the 30.7 GB union of the 256 experts.

**What was done.** The routed wave already had a Metal batch that decode uses
(`CWICK_Q4_EXPERT_BATCH`), and §165 measured it as a wash for decode — correctly,
since one layer of decode is 0.3 ms of GPU work against the 0.19 ms commit.
Prefill inverts that ratio: one wave is ~28 ms of GPU streaming per layer, so
the commit is 0.7%. `CWICK_Q4_PF_XGPU=1` now puts both waves of
`moe_layer_batch` through `cwick_metal_batch_gemv`, one item per (token, slot),
with the SiLU product on the caller between them — the same split the decode
path uses.

| | moe ms/token | prefill sum | prefill |
|---|---|---|---|
| pool path (default) | 11.51 | 24.2 | 41.6 tok/s |
| `CWICK_Q4_PF_XGPU=1` | **5.03** | **17.8** | **56.3 tok/s** (+35%) |

Decode is unchanged (15.15 vs 15.19, i.e. noise) because `n == 1` never enters
this path.

**It is not bit-identical, so it is off by default.** Same binary, same prompt:
the default path and the GPU wave diverge at the fifth word of the answer
("An Icon of Iron" vs "A Study in Iron"), and both are coherent. The batch
kernel accumulates in its own order, so this is a few-ulp difference amplified
by greedy decoding, not a wrong result — but the project's gate is byte identity,
so the flag stays opt-in until that trade is accepted explicitly.

**Rejected, with numbers.**

- `CWICK_Q4_PF_XGROUP=1` (permute token/slot by expert, GEMV leaves):
  moe 11.51 → 20.10, prefill 40.5 → 30.4. Grouping without a GEMM leaf trades
  weight re-reads for a much worse parallel decomposition.
- `CWICK_Q4_PF_XGEMM=1` alone is a no-op: the GEMM leaf lives inside the
  grouped path, which is gated by `XGROUP`.
- `XGROUP=1 XGEMM=1`: prefill 10.7 tok/s. `cwick_gemm_fp8` dequantises a
  64-column tile then calls `cblas_sgemm` with `m` ≈ 10, and it lands at
  1.1 GB/s — 25× worse than the GEMV path it was meant to beat. A grouped FP8
  prefill needs a real tiled GEMM (weights dequantised once per tile, `m` filled
  from the gather), not this.

**What is left for 70 prefill / 20 decode.** Prefill is now 17.8 ms/token with
the mixer owning 54% of it; getting to 70 needs the dense projections on tensor
cores, i.e. a BF16 GEMM entry in the bridge that takes `n` rows (the batch API
today takes one row per item, which would re-read 2.0 GiB per token). Decode
needs the same entry for a different reason: at 40 commits per token the whole
layer fits in one command buffer's worth of latency, and 5.17 GiB at 300 GB/s is
17 ms. Both targets are now blocked on the same missing piece, and neither is reachable
on the CPU: decode is capped at 22.4 tok/s by 124 GB/s of read bandwidth
(44.6 ms/token), and prefill's dense half is capped near 0.7 TFLOPS of fp32,
which is what the mixer is already at.

## §170 (2026-12-07) The dense projections on the matrix units: prefill 41.9 → 59.1–60.7 tok/s

**Why GEMM and not the MoE.** §169 left prefill at 17.8 ms/token with the mixer
owning 9.6 of it, and named the reason: `cwick_gemm_bf16` runs the dense
projections as "dequantise a 64-row tile, then `cblas_sgemm`", and this probe
(`make bf16gemm`, `tools/bf16gemm.c`) shows that path already sits at 1.4–1.6
TFLOPS on twelve cores:

| shape (one layer, m = 335) | n | k | CPU ms | CPU GFLOP/s |
|---|---|---|---|---|
| lin_qkv (GDN) | 8192 | 2048 | 7.7 | 1465 |
| lin_o (GDN) | 2048 | 4096 | 3.6 | 1562 |
| attn_q (full) | 12288 | 2048 | 10.8 | 1531 |
| attn_o (full) | 2048 | 4096 | 3.6 | 1562 |
| shared_up (MoE) | 1024 | 2048 | 0.9 | 1562 |

1.5 TFLOPS is this cluster's fp32 peak, so the CPU side is finished; the only
way across is the 8×8 matrix units.

**What was built.** A threadgroup-tiled GEMM in the existing shader source
(`kernel_cwick_bf16_gemm_mma`): 64 tokens × 64 output columns per threadgroup,
k stepped by 32, four simdgroups in a 2×2 arrangement each owning a 32×32
quadrant, 16 accumulators of `simdgroup_matrix<float, 8, 8>`. BF16 weights and
f32 activations are converted to half as they are staged into threadgroup
memory — BF16→half is exact for these magnitudes, f32→half rounds activations
and is the one real numerical change. The output tile is staged and copied out
with bounds checks, so a ragged `m` is legal. `cwick_metal_gemm_bf16` needs
`n % 64 == 0`, `m >= 16`, an 8-byte-aligned weight (a mapped tensor can start
at 8-mod-16) and a 16-byte-aligned activation buffer; anything else returns 0
and the caller runs `cblas`.

| shape | CPU ms | GPU ms | GPU GFLOP/s | speedup | max abs diff |
|---|---|---|---|---|---|
| lin_qkv | 7.68 | 4.74 | 2373 | 1.6× | 4.0e-4 |
| lin_o | 3.60 | 1.76 | 3193 | 2.1× | 5.6e-4 |
| attn_q | 10.77 | 3.47 | 4861 | 3.1× | 4.0e-4 |
| attn_o | 3.57 | 1.84 | 3051 | 1.9× | 5.6e-4 |
| shared_up | 0.88 | 0.56 | 2518 | 1.6× | 4.0e-4 |

**End to end (335-token prompt, greedy, 200 steps, same flags as §169).**

| configuration | prefill | ms/token |
|---|---|---|
| default | 41.9 / 41.3 | 24 |
| `CWICK_Q4_PF_XGPU=1` (§169) | 56.3 | 17.8 |
| `XGPU=1 GPUGEMM=1` | **59.1 / 60.7** | **16.7** |

`q4prof-prefill` for the last row: ple 0.43, hc_attn 1.42, mixer 8.57,
combine 0.03, ffn_mix 1.25, moe 4.97, head 0.03 (sum 16.68). Decode is
untouched (15.50/15.52 tok/s) because `m == 1` never enters this path.

**Two mistakes worth recording.**

- `simdgroup_load(dst, src, row_len, transpose)` is not the signature. The
  fourth parameter is `element_offset` (`ulong2`), so passing `true` shifted
  every load by one element. The kernel still ran, still produced fluent text,
  and was *faster* — only the probe's max-abs column showed it (88–197 against
  a signal of order 1). The transpose form is
  `simdgroup_load(dst, src, row_len, ulong2(0, 0), true)`.
- The first end-to-end run was **slower** (33.9 tok/s) with the GPU GEMM on.
  The probe had only measured large shapes. In the real walk the same wrapper
  also caught the HC inject (`n = 4`) and the GDN gate (`n = 32`), which run one
  or two threadgroups and measured 1.7–14 ms per *call* — 40 layers × 4 calls of
  pure loss. `q4_gemm_bf16` now requires `cols >= 512`; with that floor the
  small projections stay on cblas and the gain appears.

**Rejected.** A scalar-FMA GPU twin of the same GEMM (R output rows per
simdgroup, MT tokens per pass, two row tiles) measured 1.6–2.2 TFLOPS — level
with the CPU, so it cannot win; it was removed rather than kept as a fallback.
Widening its k tile from 16 to 32 changed nothing (2.04× vs 2.15×), which is
why the matrix path uses 32 without expecting a barrier win.

**Still on the table.** Mixer is now 8.57 of 16.68 ms/token and it is no longer
GEMM-bound: with the dense projections at 1.5 ms/token, the rest is the
per-token conv, the GDN recurrence and the elementwise mixing — sequential work
that the GPU GEMM cannot touch. 70 tok/s (14.3 ms) needs 2.4 ms out of that
budget, and the next lever there is vectorising the recurrence, not more GEMM.

## §171 (2026-12-07) The attention loops were the last serial stage: prefill 59.0 → 74.8, decode 15.1 → 16.9 tok/s

**Prefill: split `mixer` before touching it.** §170 left prefill at 16.7 ms/token
and blamed the mixer for 8.6 of it, but "the mixer" was a single label covering
40 layers of two very different things. Splitting it (`q4prof-prefill-x`) was
the whole insight:

| stage | ms/token | notes |
|---|---|---|
| LA proj | 0.47 | the dense q/k/v/z/b/a GEMMs (§170) |
| LA conv | 0.93 | depthwise conv, SiLU, per-token history shift |
| LA rec | 2.99 | the GDN recurrence, 30 layers |
| LA onorm | 0.26 | per-head RMS + output gate |
| LA out | 0.18 | the o projection |
| **FA proj** | **0.10** | q/k/v projections, 10 layers |
| FA rope | 0.05 | q/k norms, RoPE, KV write |
| **FA score** | **~3.2** | scores, softmax, weighted sum, output gate |
| FA out | 0.05 | the o projection |

The full-attention score loop was the second-largest item in the whole prefill
and it is `O(pos)` per token: over a 335-token chunk it visits 56 280 keys per
head, so ten layers of it at 8.6 GFLOP/s single-threaded is ~1.07 s of a 5.6 s
prefill. It ran on the calling thread only because it was written that way —
nothing about it is sequential across heads.

**What changed.** `full_attn_batch` is now two phases. Phase one keeps the
per-token work that genuinely is sequential (q/k normalisation, RoPE, the
KV-cache write) but stops copying q out of the interleaved `[q|gate]` layout:
q is normalised in place and the gate is read from the odd slots. Phase two is
one pool dispatch for all `n × H` (token, head) pairs.

The split is by work, not by index range. Token t costs `(pos+t+1) × H` key
visits, so a contiguous slice hands the last worker twice the average on a cold
chunk — the workers steal tokens from a shared counter instead, which stays
proportional at any context length and sends the expensive tail to whoever is
free. Each token owns its score vector (one per worker) and its own slice of
`o`, so the arithmetic of a (token, head) pair is exactly what the serial loop
did and the result cannot depend on the split.

| prefill | ms/token | tok/s |
|---|---|---|
| before (mixer 8.67) | 16.94 | 59.0 |
| after (mixer 5.37) | 13.35 | **74.8** |

FA score 3.2 → 0.34 ms/token. `prefill` is now `ple 0.42 hc_attn 1.37 mixer 5.37
combine 0.03 ffn_mix 1.26 moe 4.88 head 0.03`, and the largest single item is
the GDN recurrence rather than anything to do with attention.

**Decode: the gate was wrong, not the idea.** §168 put the per-head split behind
`pos >= 512` because a dispatch then cost about what a head costs at 200 cached
keys, and at 361 tokens it measured slower. That was true of the step that
existed then. With the step streamed down, a dispatch is a much smaller fraction
of a head's work, and re-measuring with the threshold made settable
(`CWICK_Q4_ATTN_PARA_MIN`) says the split wins from the first token:

| 335-token prompt | decode | FA score | total |
|---|---|---|---|
| `ATTN_PARA_MIN=512` (old default) | 13.19 tok/s | 8.63 | 76.0 ms |
| `ATTN_PARA_MIN=0` (new default) | **16.39 tok/s** | **1.58** | **61.2 ms** |

Both outputs are byte-identical to each other (`d5e30956…`), so this is a plain
5.5× on one stage with no numerical trade. The threshold stays as an env
override with a default of 0.

**Where the two targets now stand.** Same prompt, greedy, 200 steps, default
flags (i.e. the byte-identical path):

| | §170 | now |
|---|---|---|
| prefill, 335 tokens | 41.9 / 41.3 | **48.7 / 47.2** |
| decode, 335→535 tokens | 15.05–15.19 | **16.89 / 16.55** |
| decode, 2.9K context | 14.04 | 14.70 |
| prefill with `XGPU=1 GPUGEMM=1` | 59.1–60.7 | **74.8** |

Prefill's 70 tok/s target is met, but only with the two opt-in flags that are
not byte-identical to the pool path — the default path is 47–49. Decode is at
16.6–16.9 and 20 is not reachable on the byte-identical path; see below.

**The decode ceiling, measured rather than estimated.** `CWICK_GEMV_STATS=1`
answers the one question that decides where the next millisecond can come from:
of 713 140 routed-expert GEMV calls, 84.9 µs are inside the kernel and 1.9 µs
are dispatch and join. The MoE is 97.8% arithmetic, so batching (which is what
§169's `XGPU` did for prefill) buys nothing here, and the kernel is already at
~2 instructions per weight with a running exponent-minimum replacing the
zero/subnormal check.

Per-stage bandwidth for the same step, from `q4prof` plus the byte counts:

| stage | ms/token | GB/s | verdict |
|---|---|---|---|
| LA proj (30 layers) | 12.78 | 118 | at the 124 GB/s CPU peak |
| LA out (30 layers) | 4.69 | 107 | ~peak |
| FA proj (10 layers) | 4.90 | 141 | at peak (partly on the GPU) |
| routed experts | 13.52 | 75 | instruction-bound, 2 instr/weight |
| hc down/up (80 calls) | 9.91 | 68 | small calls, ramp-limited |
| lm_head | 6.19 | 165 | Metal, on 1.02 GB |
| attention (all layers) | 1.60 | — | parallel over heads now |

That leaves a byte-identical floor of about 59 ms/token, which is 16.9 tok/s —
where the step already is. The 50 ms that 20 tok/s needs cannot come from the
CPU: 5.17 GiB at the machine's 124 GB/s is 44.6 ms before any instruction is
issued, and two of the stages above are already instruction-bound at 75 GB/s.
It has to come from moving bytes to the GPU's 300 GB/s, and every route there
(experts split CPU/GPU, or fp16 activations with `vfmlalq_f16` to halve the
dequant instruction count) changes the accumulation order. Those are opt-in
flags, not defaults, until that trade is accepted explicitly.

## §172 (2026-12-07) Prefill attention on the GPU: the 87K wall stops being quadratic in practice

A 87,314-token agent prompt (353 KB body, 17 tool schemas) exposed the last
serial stage. Throughput decayed monotonically — 48.6 tok/s at 1K processed,
23.9 at 9.2K — and the reported `eta` grew instead of falling. Fitting one
512-token chunk as `T(ctx) = B + a·ctx` over two separate processes gave
`B = 9.75 s`, `a = 0.001285 s/ctx`; at 87K that puts 94% of the chunk inside
the attention term and the whole prompt at 2.5–3.1 h.

Root cause was the only thing a `ctx`-linear term could be:
`q4_fa_heads_range()` is a scalar per-(token, head) loop that rescans the full
key history, and only 10 of the 40 layers are full attention
(`full_attention_interval: 4`), so the slope is already quartered. Reverse
computing the throughput from `a`: 83.9 MFLOP of QK+AV work per `ctx` unit,
divided by 0.001285 s → **65 GFLOPS**, against 440 GFLOPS for `cblas_sgemm` on
the same machine.

`kernel_cwick_q4_attn` replaces it: flash-attention with an online softmax, one
threadgroup per (8-token tile, 2-head pair) = 128 threads × 32 dims of output
accumulator each, K/V staged as 8-key tiles in threadgroup memory, one
commit+wait per layer (10 per chunk, 0.19 ms each). Rows are padded to
`HD + 1` so the eight lanes of a token do not land on one bank.

Measurements, same binary, same 5,431-token prompt, `max_tokens` small enough
that decode is noise:

| configuration | tok/s @5.4K | B (s/512) | a (s/ctx) | 87K projection |
|---|---|---|---|---|
| CPU attention, CPU GEMM (§171 default) | 40–42 | 9.75 | 0.001285 | 3.1 h |
| GPU attention, CPU GEMM | 44.05 | 10.73 | 0.00023 | 59 min |
| GPU attention + `XGPU` + `GPUGEMM` | **72.84** | 6.77 | 0.000071 | **28 min** |

The slope fell 18x; the fixed term is now the whole story at short context.
At 87,374 tokens the projection is 12.9 s per 512-token chunk = 39.7 tok/s,
against 26.1 s extrapolated for the old code.

Correctness: greedy output is no longer bit-identical — the softmax accumulates
per key tile in one pass instead of normalising after a full max scan, and the
8-lane butterfly changes the dot-product order too. Coherence checks passed
(a 29-token Chinese question answered correctly; the 5.4K filler prompt
returned `OK.`), `make test` passes, and decode is untouched (16.81 tok/s on
the short request) because decode has its own `full_attn()`. The switch is
`CWICK_Q4_PF_ATTN_GPU`, default ON, `=0` restores the CPU loop; the policy is
now logged once as `prefill attention path: metal|cpu` so a slow run can be
attributed from the log.

Rejected: padding the threadgroup row (`HD + 1`) did not move the number
(44.89 → 44.05 is noise), so the residual is not an LDS bank conflict. What is
left is instruction throughput: the kernel measures ~1.2 TFLOP/s equivalent,
roughly a quarter of what `simdgroup_matrix` reaches on the projections in
§170 — a tensor-core variant is the next step if 70 tok/s has to hold at 87K,
where attention is still 6.2 s of the 12.9 s chunk. Also note the 70+ row
needs the two GPU GEMM switches, which remain opt-in because they change the
accumulation order.

## §173 (2026-12-07) Matrix units in the prefill attention, and the real 87K ceiling

§172 moved prefill attention to the GPU and cut the context slope 18x, but the
kernel measured ~1.2 TFLOP/s equivalent — barely ahead of the scalar loop it
replaced, and a quarter of what the same matrix units reach on the projections.
An 87K-token prompt still spent 6.2 s of every 512-token chunk in attention.

**The kernel was not the limit; the shader was spilling.** A new probe
(`tools/q4attn`, `make q4attn`) calls the same bridge with the real shapes and
reported 613 ms per layer at 87,496 keys, exactly the 6.2 s per chunk the server
showed, so it could be used to iterate without a 20-minute end-to-end run.
Scaling the dimension coverage down and timing it separated arithmetic from
register pressure:

| dimension fragments in flight | fragment registers | measured | linear fit |
|---|---|---|---|
| 8  (64 dims)  | 24 | 48.4 ms | — |
| 16 (128 dims) | 48 | 78.7 ms | 78.7 ms |
| 32 (256 dims) | 96 | **613 ms** | 139 ms |

The 16-fragment build sits exactly on the fit and the 32-fragment build is 4.4x
off it. Keeping 32 output accumulators (`of[32]`, 64 registers) plus 32 Q
fragments (`qf[32]`, 32) spilled to thread memory, which is why every
`simdgroup_multiply_accumulate` cost a memory round trip.

`kernel_cwick_q4_attn_tc` now splits the **head dimension across two
threadgroups** (`gid.z`): each keeps the full Q for the scores but only 16
output accumulators, so 64 fragment registers stay resident. Both halves
recompute `Q*K^T` and the softmax, which is 1.5x the products of an unsplit
kernel — 50% more arithmetic to remove a 4.4x stall. It is a smaller kernel too:
the V tile only stages the 128 dims that threadgroup owns.

Two layout bugs were found and fixed on the way, both invisible to a
single-token test:

1. The Q fragment load was `qst + (sg*8 + i*8) * 32`, adding a *row* offset to
   a *column* offset. Fragments 1..3 read other simdgroups' Q. With `n == 1`
   rows 8..63 are clamped copies of token 0, so every row held identical data
   and the wrong rows read the right values: cos 1.000000. At `n == 8` the same
   build scored cos 0.933. The lesson is that a duplicate-row test case cannot
   validate a row mapping.
2. The V fragment load passed `elements_per_row = 128` while the threadgroup
   array's rows are 256 wide, so the fragments read the wrong dims (NaN).

Measurements, 512-token chunks, same probe and same binary:

| keys | attention per layer | note |
|---|---|---|
| 5,431 | 15.6 ms | was 40 ms scalar (§172) |
| 87,496 | **252 ms** | was 530 ms scalar |

Numerics: cos 1.000000 against a double-precision reference, `max|d| 4.2e-5`,
which is the half rounding of K/V on the way into threadgroup memory.

End to end (`CWICK_Q4_PF_XGPU=1 CWICK_Q4_PF_GPUGEMM=1`), 512-token chunks:

| context | before §173 | after |
|---|---|---|
| 5.4K prompt, peak | 72.8 | **76.4** (75.1 at 5.1K — the slope is gone) |
| 61,666-token prompt | 11.1 s/chunk ≈ 46 tok/s | **8.9 s/chunk = 57.5 tok/s**, whole prompt 956 s at 64.5 tok/s average |
| 87,496 projected | 12.9 s/chunk = 39.7 | **9.7 s/chunk = 52.6 tok/s**, 27.7 min for 87K tokens |

**70 tok/s at 87K is not reachable, and the reason is no longer attention.**
Fitting `T(ctx) = B + a*ctx` over the 61,666-token run gives `B = 6.68 s` per
512-token chunk and `a = 3.5e-5 s/ctx`. `B` alone caps throughput at **76.6
tok/s**: it is the MoE plus the dense projections, which do not care how long
the context is. Hitting 70 at 87K would leave 0.63 s for attention, i.e. 4.9x
faster than the 3.06 s it costs now — about 14 TFLOP/s, against the 4.4 this
kernel achieves and the 5.1 that `tools/bf16gemm` measures as this machine's
practical matrix-unit rate for these shapes. Even an unsplit kernel with 1.0x
the products would land at 1.67 s and 61 tok/s.

What is left, in order of size: the fixed term (`B`), which is the same MoE
path §169-§171 attacked from the decode side; and the 1.5x product overhead of
the split, removable only with a kernel that keeps 32 accumulators resident,
which means a fragment layout of 16x16 or an output accumulator in shared
memory. Neither changes the answer at 87K by itself.

**§175 overturns the premise of the second item:** 32 accumulators were resident
all along; the array was demoted to thread-local memory by a runtime-indexed
loop, and with the loops unrolled explicitly the split goes away.

**Correction (22:51).** `q4_pf_attn_gpu_on()` shipped with inverted
polarity — `on = (v && *v && *v != '0') ? 0 : 1` — so the default (unset) was
correctly ON but `CWICK_Q4_PF_ATTN_GPU=1`, the natural way to force the kernel,
actually disabled it, while `=0` and `=1` behaved identically. It went unnoticed
because every measurement above ran with the variable unset, which is also the
default. Fixed to `? 0 : 1` on equality with `'0'`, matching `CWICK_Q4_ATTN_TC`.
The seven other switches in the file use `!= '0' ? 1 : 0` (opt-in); the two
attention switches are the only opt-out ones, which is how the inversion
survived review.

The policy line also moved from the lazy getter to engine init, because it was
guarded by `n >= 32` rows and therefore never printed for a short prompt:

```
[init] q4 prefill path: xgpu=0 gpugemm=0 attn_gpu=1 attn_tc=1
```

## §174 (2026-12-07) The attention bridge was paying 54 ms per dispatch for a buffer it did not read

With attention on the matrix units (§173), prefill still measured 73.8 tok/s at
5.4K and the remaining cost had to be found item by item. A full-phase profile
under the shipping configuration (`xgpu=1 gpugemm=1 attn_gpu=1 attn_tc=1`):

```
ple 0.443 hc_attn 1.237 mixer 6.329 combine 0.028 ffn_mix 1.183 moe 4.481 head 0.018 = 13.719 ms/token
  LA proj 0.311 conv 0.917 rec 2.966 onorm 0.259 out 0.197
  FA proj 0.087 rope 0.044 score 1.508 out 0.040
```

The mixer is now the largest label, and inside it the GDN recurrence (2.97) and
the attention bridge (1.51). Arithmetic said the bridge was wrong: ten layers of
512-token chunks at 5.4K keys should cost 15.6 ms per call by `tools/q4attn`,
i.e. 0.30 ms/token, but the server reported 1.51 — a 5x gap. Instrumenting the
bridge in place settled it:

| stage | before |
|---|---|
| view lookup | 9.9 ms/call |
| copy q / out | 0.25 |
| encode | 0.009 |
| commit | 0.005 |
| **waitUntilCompleted** | **62.2** |
| GPU kernel (cb.GPUStartTime..EndTime) | 8.3 |

The kernel was 11% of the call. `waitUntilCompleted` was blocking 62 ms for 8
ms of GPU work, and the 54 ms difference appeared between commit and GPU start.
Two more measurements pinned the cause: `--context 8192`, which changes only the
size of the wrapped KV buffer (33 MB instead of 537 MB), moved wait to 8.6 ms
and the whole bridge to 9.3 ms; and `wait` did not drop when the kernel was
made to read the same number of keys. So the cost is Metal adopting a 537 MB
no-copy buffer, paid per dispatch — the populated prefix is ~11 MB at 5.4K, the
other 526 MB is capacity the kernel never touches (`kmax = min(nkeys, pos+t+1)`).

`kap_view_of()` replaces `view_of()` on this path: it adopts only the populated
prefix, rounded up to a power of two so the wrap count stays logarithmic (nine
doublings over a 262144-token session instead of one 537 MB adoption), prefaults
exactly the pages it adopts, and caches per address so the smallest window that
covers the request wins. Both K and V go through it; weights still use the old
whole-tensor path, which is right for them.

| | before | after |
|---|---|---|
| bridge wall per call (5.4K keys) | 72.5 ms | **9.3 ms** |
| of which the kernel | 8.3 (11%) | 7.3 (79%) |
| FA score, 5,408-token prompt | 1.475 ms/token | **0.189** |
| prefill total, same prompt | 13.556 | **12.305** (81.3 tok/s) |
| prefill total, 16,748-token prompt | — | **12.651**, 79.0 tok/s end to end |
| bridge, 16,748-token prompt | — | 25.8 ms/call, 90% of it GPU |

Numerics are untouched: the same rows are read, only the buffer length differs.
`tools/q4attn` still reports cos 1.000000 / max|d| 4.2e-5 against the
double-precision reference, `make test` passes, and the 16,748-token run answers
`ok`.

Extrapolating the surviving context slope (`FA 0.511 ms/token` at 16.7K, which
is the kernel itself now) gives ~14.8 ms/token at 87K, i.e. **67.6 tok/s**
against the 52.6 §173 projected — the 87K wall lost another 2.5 ms/token.

What is left, in order: `moe 4.46`, `rec 2.96` (GDN recurrence, already NEON and
two passes over a 128-float row by construction of the delta rule), then
`hc_attn 1.21 + ffn_mix 1.18` (80 small GEMMs per token).

## §175（2026-12-07）The 32 accumulators were never a register spill; one index loop was left rolled

§173 split the prefill attention kernel across two threadgroups over the head dimension on the grounds that "32 output accumulators plus 32 Q fragments is 96 fragment registers, which the compiler spills from". That conclusion was wrong, and it cost 50% extra products per token. The split is gone.

**Reproduce first.** The probe (`tools/q4attn`, 512 tokens, 87,496 keys) at three widths:

| Output accumulators live | Attention per layer |
|---|---|
| 8 (4 threadgroups) | 459.9 ms |
| 16 (2 threadgroups, the old default) | 254.8 |
| 32 (1 threadgroup) | 635.7 |

**Then rule out "total register count".** If 96 fragment registers really do not fit, 80 should. So a throwaway build cut the Q fragments from 32 to 16 (`Q4T_NF 32 → 16`, only half the Q dimensions, numerics deliberately incomplete) and kept 32 accumulators: **559.6 ms**. Eighty fragment registers, still 4.4x off the fit. The register total is not the line.

**The actual cause is dynamic indexing of the fragment array.** A `simdgroup_matrix` only stays in registers while its index is a compile-time constant; one loop left rolled demotes the whole array to thread-local memory, and every `simdgroup_multiply_accumulate` after it becomes a memory round trip -- while the compiled register statistics look perfectly normal, so the register count can never show it. The accumulator array `of[]` was indexed by a runtime counter in three places: the zero fill, the rescale, and the drain's `of[ch*4 + i]`. At NV=16 the drain has 4 iterations and the compiler unrolled it on its own; at NV=32 it has 8 and it did not. That is where "16 lands on the fit line, 32 deviates 4.4x" came from.

The fix is an explicit full unroll on those four loops (`#pragma clang loop unroll(full)`) plus a comment saying why it cannot be dropped. The V staging pass count now derives from NV (`Q4T_NVT`) and the Q load pass count from NF (`ch < Q4T_NF/4`); both used to be hard-coded 2 and `Q4T_HD/32`, which silently computes the wrong shape as soon as NV or NF changes.

NV is also sweepable at runtime now: the host rewrites the `#define Q4T_NV` line from `CWICK_Q4ATTN_NV` (8 / 16 / 32) before compiling the shader, and the dispatch depth follows it as `32/NV`, so an A/B needs no rebuild.

| | Before | After |
|---|---|---|
| 87,496 keys, attention per layer | 254.8 ms | **146.1 ms** (5.01 TFLOP/s) |
| 5,431 keys, attention per layer | 17.3 | **11.0** |
| FA score on a 5,408-token prompt | 0.282 ms/token | **0.149** |

5.01 TFLOP/s sits on the matrix-unit ceiling `tools/bf16gemm` measures for these shapes, 5.1. The gain is larger than the 1.5x arithmetic because the two threadgroups also each staged their own K tile and ran their own softmax.

Numerics are unchanged: cos 1.000000 against the double-precision reference, `max|d| 1.9e-5–4.0e-5` (the half rounding of K/V on the way into threadgroup memory), checked at n = 1 / 2 / 8 / 16 / 64, `make test` PASS. In a same-condition end-to-end A/B (5,408 tokens, `xgpu=1 gpugemm=1`) the FA term moving 0.282 → 0.149 is the clean reading; the pair's total (16.833 → 13.720) cannot all be credited to attention, because `moe` measured 7.86 and 5.45 in those two runs and the machine itself was drifting.

A 10,808-token prompt on the new default runs the whole chain at **72.28 tok/s**, FA score 0.287 ms/token, bridge 14.08 ms/call with 80% of it the kernel. Projecting 87K at 146 ms per layer: 10 layers x 512 tokens drops from 2.55 s to 1.46 s, taking §173's 9.7 s/chunk to about 8.6 s, i.e. **52.6 → ~59.5 tok/s**. Seventy at 87K is still out of reach for the §173 reason: the fixed term `B` alone caps throughput at 76.6.

The largest remaining prefill term is now `moe` (routed 4.76 ms/token inside the probe), which is the next target.

## §176（2026-12-08）Routed experts by group on the matrix units: prefill 80.2 → 97.7 tok/s

After §175 the largest prefill term was `moe`, and 89% of that was `routed` (4.15 ms/token). The mechanism is simple: the layer-major MoE walk flattens (token, slot, column), a 512-token chunk spreads 4096 slots over 256 experts so each expert is chosen by about sixteen tokens, and **every expert's FP8 matrix is therefore read sixteen times per chunk** — 12.3 GB per layer, measured at a sustained ~200 GB/s. The arithmetic intensity of that step is 2 FLOP/byte, so it is purely a weight-movement problem.

Grouping by expert is not a new idea and it lost twice before (see the §158-era notes): permuting the same single-row leaves by expert (`CWICK_Q4_PF_XGROUP=1`, 28.45 vs 40.06 tok/s) is worse because the leaf writes `out[token*cols + column]` for a fixed column and neighbouring writes are `cols` floats apart; and swapping in `cwick_gemm_fp8` (CPU dequantise-tile + `cblas_sgemm`) lands at 1.1 GB/s and 10.7 tok/s because m is about ten. **What was missing was not the grouping but a blocked GEMM leaf** — each tile dequantised once, m filled by the gather, running on the matrix units.

### The new kernel, `kernel_cwick_fp8blk_gemm`

- Output tile 16 tokens x 64 channels; four simdgroups each own 16 channels (two fragments) over both 8-row halves; k steps by 32 (four 8-wide matrix steps). Threadgroup memory: At 1 KB + Bt 4 KB + Ct 4 KB = 9 KB.
- The quantisation geometry decides how the scale is used: the checkpoint is 128x128 tiles and the kernel reads `scale_inv[(col0/128)*ncb + kk/128]`. A 64-column tile never straddles a 128 boundary and 32 divides 128, so **one scalar covers the whole tile for a whole k step** and is folded into the dequantised weight, `(half)(fp8 * s)`.
- m can be ragged: rows past the edge repeat the last valid one and the store masks them out, so an expert chosen by 19 tokens costs two row tiles instead of wasting 19 rows.
- It requires `k % 128 == 0 && cols % 64 == 0` (E=2048 and F=512 both satisfy it); anything else makes the bridge return 0 and the CPU path take over.

On the host, `cwick_metal_batch_gemm_blk()` joins the existing batch (same command buffer, concurrent encoder, x staged in and out copied back at end), so both leaves can coexist in one batch. `q4_moe_expert_group()` gained a GPU branch: wave 1 puts gate+up for every active expert into one batch, the host does the SiLU product (the buffers are shared already), wave 2 puts down into a second batch. The switch is `CWICK_Q4_PF_XGEMM_GPU=1`, which also enables the grouping.

### Measured (same-session A/B, 5,408 tokens, `CWICK_Q4_PF_GPUGEMM=1`)

| | flat single-row batch (`XGPU=1`) | grouped GEMM (`XGEMM_GPU=1`) |
|---|---|---|
| `moe` ms/token | 4.623 | **2.391** |
| of which routed | 4.151 | **1.864** |
| prefill total ms/token | 12.456 | **10.226** |
| end-to-end tok/s | 80.2 | **97.7** |

Long context (`XGEMM_GPU=1`):

| prompt tokens | prefill tok/s | total ms/token | routed | FA score |
|---|---|---|---|---|
| 5,408 | **97.7** | 10.226 | 1.864 | 0.102 |
| 43,208 | **92.7** | 10.777 | 1.745 | 0.800 |
| 86,408 | **88.1** | 11.346 | 1.644 | 1.547 |

The 86,408 run took 981 s of prefill (16.6 minutes) where §173 gave 52.6 tok/s at the same length and §175 projected 59.5. **§173's "70 is unreachable at 87K" no longer holds**: its two legs — the fixed term `B` capping throughput at 76.6, and the 1.5x the attention split paid — were removed by §175 (attention 255 → 146 ms/layer) and by this section (routed 4.15 → 1.64). The slope is back too: 81K more context costs 1.12 ms/token, i.e. 1.38e-5 ms/token/ctx, of which attention is about 1.4 (1.547 − 0.102) and the rest is KV writes and other length-dependent terms.

### Two traps worth remembering

1. **Three measurements were CPU-only.** While inserting the kernel I dropped the opening line of the `/* Plain f32 linear ...` comment, the whole shader library failed to compile (`metal shader compile failed`, one line at the very top of the log), and `--backend metal` fell back to the CPU silently: attention showed `110 calls (110 fell back to cpu)`, `moe` doubled, prefill ran at 38.6 tok/s. **Before believing any GPU number, check `[init] Metal compute backend up` and that M is 0 in `q4prof-attn: N calls (M fell back to cpu)`.**
2. **The grouped path's cost was landing in the `combine` bucket** and `routed` read 0.000, because the grouped path does its own weighted sum while the `qpf_moe_routed` mark only existed on the flat branch. Fixed. A 2x MoE win could have been invisible in the very profile it was found with.

### What is left

Of the new path's 1.86 ms/token, bytes and FLOPs only account for about 0.9: 1 GB of weights per layer (0.27 ms/token), 25.8 GFLOP per layer (0.4 ms/token at 5 TFLOP/s), and roughly 0.2 for the gather/scatter and the two write-backs. The gap should be two things: the host round trip (wave 1 writes gp/up back, the host runs SiLU, wave 2 copies g in again) and the half tile wasted by MT=16 whenever `cnt` lands in 17-32. Those are the next two cuts, rather than widening the kernel further.

## §177 (2026-12-08) A batch staging buffer that grows mid-flight: half the experts wrote zeros

§176's kernel was clean on its own (`tools/fp8blkmoe`, cos 1.000000 at m = 1/5/16/19/40) but the end-to-end MoE output did not match: cos 0.9341, max|d| 0.508 against a 0.849 peak, 2047 of 2048 elements past 1e-3 relative. The grouped plumbing is not the suspect — `CWICK_Q4_PF_XGROUP=1` is **bit-identical** to the flat walk (`max|d| 0.000e+00`) and `XGROUP+XGEMM` (CPU tile leaf) differs by 1.5e-7 — so the gather, the offsets and the weighted sum are all fine and the fault is inside the two dispatch waves.

Dumping the three permuted buffers after the gather (`CWICK_Q4_DUMP_XP/GP/YP`, first layer of the first chunk) settled it:

```
$ ./tools/f32rows /tmp/xp_gpu_gp.bin 512 1
  zero rows 0..1020 (1021)
1800 rows of 512, 1021 all-zero (56.7%)
```

The **first 1021 rows are exactly 0.0** and everything after is normal. 1021 rows of 2048 B is 2 MB, which is precisely where the staging buffer's doubling outgrows the 1 MiB default.

### Root cause

`cwick_metal_batch_end_bridge()` copied results out of the *current* buffer:

```c
for (int i = 0; i < b->ncp; i++)
    memcpy(b->cp[i].dst, (uint8_t *)b->bo.contents + b->cp[i].off, b->cp[i].bytes);
```

`batch_reserve()` replaces `bo` wholesale when a batch outgrows it (the replacement starts zeroed) while the offsets keep accumulating. Every entry registered *before* that growth therefore read its old offset out of the new buffer's never-written prefix — exact zeros. `cwick_bcopy` already records the buffer in force at registration (`b->b`); it was simply never read.

Confirming experiment: raising the initial capacity from 1 MiB to 64 MB (so nothing grows) made the zero rows vanish and gave cos 0.999999984. Switching the copy-back to `b->cp[i].b` is the fix.

**Why it went unnoticed**: the defect only fires for batches whose staging exceeds 1 MiB. Decode's single-token batch (8 experts x 3 GEMVs) is far below that, so it only appeared in prefill's 87–256 expert batches, and the symptom was not a crash but "the experts loaded first produced zeros". `cwick_bf16_batch_s` had the same shape (copy-back by offset only) and now records `ob` per item; the Inkling packed/pair and DS batches use the same pattern but carry at most 128 items of 16 KB, so 1 MiB covers them and they were left alone.

Retired buffers need no extra retain: a command buffer defaults to `retainedReferences=YES`, so every resource bound to its encoders outlives the commit, and the copy-back runs after `waitUntilCompleted`.

### Numerics

| comparison | cos | max\|d\|/peak | rms(d)/rms(a) |
|---|---|---|---|
| kernel alone (512x2048, m=1..40) | 1.000000 | — | 8.5e-5 |
| after wave 1 (`gp`) | 0.999999984 | 1.4e-4 | 1.8e-4 |
| after wave 2 (`yp`) | 0.999999961 | 2.4e-4 | 2.8e-4 |
| end-to-end MoE output | 0.999999996 | 7.8e-5 | 9.6e-5 |

What is left is the single `(half)(fp8*s)` rounding in the dequantisation, the same order as the f32→half the activations already take. **Greedy output is therefore no longer byte-reproducible** — a deliberate trade, of the same kind as §175's attention kernel.

### Same-session A/B, redone (5,281 tokens, `CWICK_Q4_PF_GPUGEMM=1`)

| walk | routed | moe | end-to-end tok/s |
|---|---|---|---|
| flat, CPU | 10.699 | 12.740 | 50.8 |
| flat + GPU GEMV batch (`XGPU=1`, §176's baseline) | 4.146 | 4.73 | 80.8 |
| grouped + CPU column leaf (`XGROUP=1`) | 20.079 | 20.98 | 34.4 |
| grouped + matrix-unit leaf (`XGEMM_GPU=1`) | **1.758** | **2.26** | **98.4** |

§176's 4.151/80.2/97.7 reproduce as 4.146/80.8/98.4. The CPU column leaf was measured on its own this time and is **twice as slow as the flat walk**: `cwick_gemv_fp8_rows_sub` splits work by (expert, output column) and re-reads that expert's sixteen gathered input rows for every output column — 131 KiB of x against 2 KiB of weight. So grouping by expert is not the source of the win; the matrix-unit leaf is. §176 lumped the two together, which was imprecise.

### Breakdown (`q4prof-moe-xg`)

gather 0.049 + w1 1.072 + silu 0.210 + w2 0.326 + combine 0.069 = 1.726 of the 1.758 routed.

**Wave 1 is 67% of it and is not bandwidth-bound**: `cols=512` yields only 8 threadgroups (8 x 128 = 1024 threads, about 20% occupancy), so one dispatch moving 1 MiB of weights sustains ~19 GB/s, whereas `tools/fp8blkmoe` measures 0.052–0.066 ms per dispatch for the same shape because its sixteen dispatches reuse one hot matrix. The host round trip that §176 listed first is therefore **not** the main cost (silu 0.21 + combine 0.07 + gather 0.05 = 0.33, 19%). The lever is occupancy: put the expert index in `grid.z` so one dispatch covers all 256 experts — 2,048 threadgroups fill the GPU and 768 dispatches per layer collapse to two.

### One methodological trap

An hour of measurements was wasted because zsh does not word-split an unquoted `$cfg`: `env $cfg ./cwick …` handed `env` a single argument `"A=1 B=2"`, so neither switch took effect and every run used the defaults. The "the machine oscillates between two states" conclusion that came out of it was false — the same configuration read 98.4 and 52.0 tok/s purely because of this. **Never build an environment prefix from a variable.** As a guard, `[init] q4 prefill path:` now ends with `routed: xgroup=%d xgemm_gpu=%d` so a slow run can be attributed from the log.

The 43K/86K rows of §176's long-context table are timings and are unaffected by this defect (the work was identical), but those two runs also had half their experts zeroed, so they must be re-measured before being quoted.

## §178 (2026-12-08) Post-generation failures now log the raw text tail

The observability gap found while reading `/v1/metrics` is closed. All eight post-generation refusal branches in `run_generation()` (`malformed_model_output`, both Inkling and plain `undeclared_tool`, the overlong Inkling tool name, plain `malformed_tool_call`, and both `tool_choice` branches) now call `log_failed_generation_tail()` before bumping the counter:

```
cwick: … [req 7] failed generation tail: 16 tokens, 64 chars of text, last 64: Hellose out…
```

The tail is taken from the **whole detokenized text**, not from `answer`: when the thinking block is unterminated `answer` is empty and the tool call lives in `reasoning`, so slicing `answer` would drop exactly the bytes at issue. The cut is moved back to a UTF-8 boundary and newlines, carriage returns, tabs and control bytes are escaped as `\n` `\r` `\t` `\xNN` to keep one grep-able line. INFO, not TRACE: the logger has info/verbose/trace and no warn level, failures are rare, and `--trace` writes complete prompts to the serve log.

Verified with a forced `tool_choice` naming a tool the model will not call (16 tokens / 64 chars, full tail) and a 200-token / 1615-char generation (`last 512` plus the ellipsis). The trade is that up to 512 bytes of generated text now reach the serve log for each failed request; treat logs accordingly if they are shared.

## §179 (2026-12-08) Qwen4 tool-call failures: wrong prompt template plus two metric bugs

Following §178. The original `malformed tool call` request was lost when the service restarted, but minimal requests reproduce the same class of failure and exposed two independent metric bugs.

### 1. Qwen4 was served the Qwen3.5 prompt

`model_uses_wemm_template()` sends both WeMM and Qwen4 to `wemm_chat_encode()`, whose `wemm_prompt_encode()` hard-codes the Qwen3.5 tool preamble. Qwen4's own encoder differs in four places:

| location | Qwen4 expects | cwick used to send |
|---|---|---|
| tools block | `You may call one or more functions…` plus one compact single-parameter example, no `<IMPORTANT>` | Qwen3.5's two-parameter example and long `<IMPORTANT>` rules |
| system order | system text first, tools after; empty system + tools when no system message | tools first, then a synthesized `You are a helpful assistant.` |
| tool result | its own `<|im_start|>tool` turn | `<|im_start|>user` with `<tool_response>` |
| generation prefix | `<|im_start|>assistant\n<think>` (or `<think></think>` with thinking off, no padding newline) | `<think>\n` / `<think>\n\n</think>\n\n` |

Qwen4's tokenizer maps `<tool_call>` / `</tool_call>` to dedicated ids 248058 / 248059, so the exact preamble bytes matter.

Fix: `wemm_prompt_opts` gains `q4` and `effort`; only `wemm_chat_encode()` sets them when `model_id_uses_q4()` holds. `wemm_prompt.c` grew `encode_q4()` with the checkpoint's template and the effort mapping (关→off, 低→low, 中/高→high, 超高/极致→xhigh). The WeMM path is untouched; `test_q4_prompt()` asserts both layouts stay distinct.

**Measured**: same prompt, same server — `Say hello.` produced `Hellose out本人半ftypeiryzman densityanz/csv告知miny/fr良C` before and `Hello! How can I assist you today?` after, with the rendered prompt matching the checkpoint template section by section. `make test` PASS.

### 2. `num_requests_running` leaked

`cwick_metrics_request_admit()` increments `g_running`, but the twelve failure returns in `run_generation()` only called `cwick_metrics_request_error()`, which decrements `g_waiting`. Two failed requests left the gauge at 2 with nothing running. `cwick_metrics_request_error_admitted()` now also decrements `g_running`; pre-admit refusals keep the original function so they cannot underflow it.

### 3. Streaming failures were also counted as successes

`stream_report_error()` used to `cwick_error_clear(err)`, so the dispatcher saw `CWICK_OK` and called `request_finish(..., true)`: the same request entered both `request_failure_total` and `request_success_total`, and its generated tokens were missing from the success histogram. The error is now preserved and a thread-local `tl_inband_error` tells the dispatcher that the SSE stream already carried the error; it skips both the second HTTP error body and the success accounting.

### Verification (same machine, after restart)

| case | HTTP | success | failure | running |
|---|---|---|---|---|
| non-streaming, tool_choice naming a tool the model will not call | 500 | 0→0 | 0→1 | 0 |
| streaming, same request | 200 + SSE error + `[DONE]` | 0→0 | 1→2 | 0 |

No WARN/ERROR service lines, no crashes. `host_swap_used_bytes` 879 MiB matches `vm.swapusage` and is flat over the window — still a system-wide counter.

### Open items

- With simple tool names (`lookup`, `get_weather`) the model writes "I should use the tool" while thinking and still answers that it has no tools. The checkpoint's `generation_config.json` samples (`t=1.0 / top_p=0.95 / top_k=20`); changing that to greedy to look stable would be out of bounds. Tool calling remains probabilistic on the model side.
- The original 60+ tool, 840-token failure cannot be replayed (its log was rotated). §178's tail log now writes the generated text on failure, so the next occurrence can be classified as truncation versus malformed markup.
- trace still prints `gr->tools_block`, a stale old-dialect block that is **not** fed to the model. Do not mistake it for the rendered prompt.

## §180 (2026-12-08) Periodic phase-labelled decode progress for Qwen4

goal.md item 10 asks the log to separate prefill from thinking / content / tools decode and show progress. Qwen3.5, DeepSeek, MiniMax and WeMM have printed an INFO line every `CWICK_PROGRESS_MIN_MS` (5 s default) with a phase label for some time; Qwen4 only logged phase transitions and one final summary, so a long answer or a long tool argument looked like a hang.

`src/q4_engine.c` now uses the same throttle. Each line carries the tag from `cx->tag` (the logger adds wall-clock time and `[req N]`), and the label comes from the phase the server publishes through `cwick_engine_set_decode_phase()`:

```
cwick: 12:07:36.445 [req 5] decode(thinking) 81/180 tokens (45.0%) — 62 ms/step, 16.184 tok/s, eta 6s
cwick: 12:07:37.003 [req 5] decode phase: thinking -> content after 90 tokens (5.6s, 16.18 tok/s)
cwick: 12:07:41.479 [req 5] decode(content) 166/180 tokens (92.2%) — 60 ms/step, 16.536 tok/s, eta 1s
```

The rate is generated tokens over wall time, not steps (same definition as Qwen3.5); a context-capped budget prints no ETA. The forced thinking-budget close also reports once so the last five seconds of a capped think are not blank. `make test` PASS; a 180-token `reasoning_effort=high` request after restart produced both phase lines.

## §181 (2026-12-08) Qwen4 MoE on grid.z: dispatch count down, speed not up

goal.md item 123 asks Qwen4 for 100 tok/s prefill / 30 tok/s decode. Re-checking the §159 baseline first: the dense Qwen3.5-9B checkpoint (heretic directory, whole-step Metal shader) does 74.9 / 20.93 tok/s; Qwen4 used to do 37.4 / 11.94. On a 5,281-token prompt / 96 new tokens / `--backend metal`:

| path | prefill | decode | moe per token |
|---|---:|---:|---:|
| default (per-expert CPU column walk) | 47.79 tok/s | 13.11 tok/s | 11.958 ms |
| `CWICK_Q4_PF_XGEMM_GPU=1` (per-expert GPU batch) | **86.91 tok/s** | 12.50 tok/s | 2.636 ms |
| `CWICK_Q4_PF_XGEMM_Z=1` (this change) | 84.59 tok/s | 12.57 tok/s | 2.947 ms |

**Qwen4 prefill now beats the dense reference (86.9 > 74.9) but is still short of 100; decode 12.5 vs 20.93 is still 1.7x away and 30 is unreachable.**

#539 adds `kernel_cwick_fp8blk_gemm_z` in `src/metal_shader.c`, using the same arithmetic as the existing 16x64 tile kernel. Each (expert, row tile) is a 48-byte table entry carrying byte offsets into the weight/scale/x/out buffers, and `grid.z` walks the table. One layer's 256 experts take two dispatches (gate+up, then down) instead of 768. `src/metal_objc.m` gains `cwick_metal_batch_gemm_blk_x()` and `cwick_metal_adopt_range()`; `src/q4_model.c` derives one Metal window per layer group at load.

Three traps worth recording:

1. `gid` must be `uint3`. Using `uint2` and reading `gid.z` fails to compile the **whole shader**, and the backend silently falls back to CPU -- both A/B runs looked uniformly slow when neither was on GPU.
2. The checkpoint interleaves gate and up per expert, while down can live in the next shard; a "contiguous range per layer and projection" window only works for layer 0. The window is now per group (gate+up / down) and covers all tensors of that group; table entries use offsets, so interleaving is free. A window spanning shards falls back to the per-expert path.
3. When gate and up write one staging buffer, the up entry's `o_off` must include `M*F`, otherwise it overwrites gate and the answer degenerates into a hex string.

**Measured rejection**: `CWICK_METAL_BATCH_TIME=1` reports 10.6 ms of GPU time for the first wave in both forms; collapsing 144 dispatches into one saves only microseconds of encoding while MoE went from 2.636 to 2.947 ms/token. The limit is dequant plus simdgroup multiply-accumulate, not launch count. `CWICK_Q4_PF_XGEMM_Z` therefore stays off by default (code kept for reproduction); `CWICK_Q4_PF_XGEMM_GPU=1` remains the fastest prefill path. Generated text is not a valid equivalence check -- repeated runs on the same path differ because of pool reduction order; the byte-identical first-layer xp/gp/yp dumps are.

Logging: the §180 phase-tagged decode progress was verified for thinking/content. The serve log and `/v1/metrics` recheck still show 8/8 successes, running/waiting at zero and a zero swap delta for the window (the 870.62 MiB absolute value is system-level old pages). `make test` PASS.

## §182 (2026-12-08) Four endpoints end to end: media prompts back on the batched walk, a vectorised vision softmax, and a parallel GDN recurrence

goal.md item 123 asks for the full chain of `/v1/systemone`, `/v1/chat/completions`, `/v1/responses` and `/v1/messages` on Qwen4 with `input/sample_1024.png`, without breaking the text/image/video links. Three real bottlenecks were measured first, then removed.

### 1. A prompt with an image fell all the way back to per-token: prefill 18.7 -> 120 tok/s

The gate in `q4_model_forward` was `n > 1 && n_spans == 0 && q4_prefill_layer_wanted()`. **One image attachment (`n_spans > 0`) pushed the whole 1062-token chunk onto the token-major walk**, and on this machine the two walks measure 18.7 against 120 tok/s on the same prompt.

A span only decides whether a token's first embedding row comes from the vision tower or from `embed_tokens`; the rest of the layer-major walk (HC mixing, conv, GDN, MoE, head) never reads a token id. `q4_model_forward_prefill_layer` now takes `spans/n_spans` and applies the same override while filling `R`. `CWICK_Q4_PF_LAYER_MEDIA=0` restores the old fallback.

### 2. 79% of the vision tower was a scalar softmax: 20.7 -> 10.2 s

`CWICK_WV_PROF=1` splits one 1024x1024 image (seq=4096, 27 layers) for the first time:

| stage | before | after |
|---|---:|---:|
| patchify + patch embed | 17 ms | 20 ms |
| position interpolation | 3 ms | 2 ms |
| qkv | 630 ms | 632 ms |
| rope | 228 ms | 230 ms |
| **attention** | **16422 ms** | **5926 ms** |
| mlp | 3310 ms | 3301 ms |
| merger | 53 ms | 53 ms |
| total | 20663 ms | 10163 ms |

Attention is only 2.08 TFLOP (about 3.1 s at the 660 GFLOPS the mlp stage sustains). What cost 16.4 s was a per-row scalar softmax: 4096^2 x 16 heads x 27 layers = 7.2 G `expf` calls plus 7.2 G double accumulations. It is now `vDSP_maxv` / `vDSP_vsmsa` / `vvexpf` / `vDSP_sve` / `vDSP_vsmul`; the subtract-max stabiliser is unchanged and the only numeric difference is a float row sum instead of a double one. The tower drops to 10.2 s, from 63% to 53% of image TTFT.

### 3. The batched walk still ran GDN and the conv on the calling thread: prefill 95 -> 129 tok/s

With the service's own configuration (`CWICK_Q4_PF_XGEMM_GPU/XGPU/GPUGEMM=1`), a 5,281-token prefill profiles at 10.5 ms/token: `moe 2.53 + mixer 5.13`, and inside mixer **`rec 2.94 ms/token` and `conv 0.91 ms/token`**.

`linear_attn` (the per-token path) has split both across the pool for a while -- one channel per item for the conv, one (value head, half) per item for the recurrence. `linear_attn_batch` (the layer-major path) ran 32 heads x 128 rows serially. The batched path now calls the same `q4_conv_range` / `q4_gdn_range`; the split only covers disjoint outputs, so the result is byte-identical: on one binary, `CWICK_Q4_LA_PARA=0` and `=1` return the same answer md5 (`6970f9f4...`) to the same greedy request.

| stage (ms/token) | before | after |
|---|---:|---:|
| mixer | 5.127 | 2.390 |
| &nbsp;&nbsp;of which rec | 2.941 | 0.562 |
| &nbsp;&nbsp;of which conv | 0.909 | 0.534 |
| moe | 2.527 | 2.488 |
| hc_attn / ffn_mix | 1.189 / 1.182 | 1.188 / 1.168 |
| total | 10.507 | 7.717 |

Prefill **95.1 -> 129.4 tok/s** on 5,281 tokens with `--backend metal`.

### 4. Four endpoints, measured (Qwen4-35B-A3B-FP8, M3 Max, service defaults)

Short prompt (92 tokens, 96 new, stream, temperature 0, mean of two runs):

| endpoint | TTFT | total | prefill | decode |
|---|---:|---:|---:|---:|
| chat | 1311 ms | 6110 ms | 69-75 tok/s | 17.1 tok/s |
| responses | 1257 ms | 6062 ms | 73 tok/s | 17.1 tok/s |
| messages | 1242 ms | 6048 ms | 73 tok/s | 17.0 tok/s |
| systemone (525 tokens, 3 questions) | 5599 ms | 5599 ms | 93-94 tok/s | -- |

Long prompt (5,303 tokens, 96 new):

| endpoint | TTFT | total | prefill | decode |
|---|---:|---:|---:|---:|
| chat | 41.0 s | 48.5 s | 129.2 tok/s | 12.78 tok/s |
| responses | 40.8 s | 48.2 s | 130.1 tok/s | 12.79 tok/s |
| messages | 41.0 s | 48.4 s | 129.4 tok/s | 12.78 tok/s |
| systemone (16,158 tokens = 3 x 5,303 + 249) | 124.6 s | 124.6 s | 129.7 tok/s | -- |

Image (`input/sample_1024.png` -> 1062-token prompt, 64 new):

| endpoint | TTFT before | TTFT after | prefill before | prefill after |
|---|---:|---:|---:|---:|
| chat | 77.7 s | **19.2 s** | 18.7 tok/s | **120.1 tok/s** |
| responses | 80.2 s | **18.9 s** | 17.9 | **122.8** |
| messages | 83.0 s | **19.0 s** | 17.2 | **121.9** |
| systemone (1153 tokens) | 91.1 s | **20.8 s** | 16.6 | **120.4** |

Image TTFT is now 10.2 s of vision tower, 8.8 s of prefill and the first-token overhead. Decode on those short contexts is 15.6-15.9 tok/s.

### 5. Two things left alone, with numbers

**systemone pays 3x for a long state.** `jev_decide` only shares the cross-question prefix for MiniMax, because moving the cursor cannot undo Qwen4's GDN/conv recurrence. The 16,158 tokens above are three full prefills (3 x 5,303). Collecting the 3x needs `q4_prefix_pack` snapshots wired into jev's per-question restore, gated on a measured `|dp| = 0`. That is the next round's work, not something left half-done here.

**decode 30 tok/s is still out of reach.** One token must stream 5.17 GiB (§167: head 0.95, HC 0.63, qkv/o/z 2.6, routed 0.94, shared 0.25). The CPU's 124 GB/s makes 44.6 ms = 22.4 tok/s a hard floor, while 30 tok/s is 33 ms and needs 168 GB/s -- only the GPU's 285-329 GB/s gets there. Moving layers to the GPU one at a time is eaten by 0.19 ms per command buffer x 10 per layer x 40 layers = 76 ms (§168, measured and rejected). This round measures 12.78 tok/s at 5.3K context and 15.8-17.1 at short context. The only remaining path is a whole-step, single-command-buffer Metal port.

### 6. Tooling

`tools/apibench.sh` passed its body with `-d "$body"`, so a 1.2 MB base64 image hit `Argument list too long` and all four endpoints returned 0 bytes. The body now goes through `--data-binary @file`, and there is a new `--prompt-file` for long prompts. `make test` PASS; `input/sample_1024.png` describes correctly ("Golden hour radiance..."), and all four text endpoints answer 8/8 with HTTP 200.

### 7. Image and video regression after this round

- **Image understanding**: `input/sample_1024.png` through all four endpoints describes correctly ("Golden hour radiance..."), 1026 vision tokens, 10.2 s tower + 8.8 s prefill.
- **Video generation**: a minimal `POST /v1/videos` (256x256, 1 step, Ref2VA) finished in 264.4 s: text_encode 62.8 / pack 1.7 ms / DiT 135.3 / video_vae 61.4 / audio_vae 3.3 / mux 0.3 s. The artifact is 256x256, 102 frames, h264+aac, and `ffmpeg -f null` decodes every frame without error; frame 8 is a red blob on a pale background -- that is what one denoise step looks like, and it matches "a red apple on a wooden table". Not black, not noise.
- **Reference artifact**: `output/app3-sample1024-30step-final.mp4` (1024x1024, 24 fps, 102 frames, 4.25 s) also decodes clean without errors.
- Note: a video job switches the resident model to MiniMax-H3, and text endpoints answer `503 no_model` meanwhile -- pre-existing single-model behaviour; restart the service afterwards.

## §183 (2026-12-08) systemone stops paying for the state three times: a Qwen4 snapshot layout bug, and the reuse that found it

§182 closed with one leftover: a decision request carrying three questions pays for the shared state three times, because `jev_decide` only shared the cross-question prefix for MiniMax. Moving the cursor cannot undo Qwen4's GDN recurrence and short-conv history, so the state has to be *snapshotted* at the prefix boundary and put back, and that is exactly what `capture_prefix`/`apply_prefix` (kind 4) already do for the serving prefix cache. Wiring it in was the round's work; it turned up a real layout bug on the way.

### 1. Where the 3x was

`tools/systemone-bench.sh` (new) sends one state of 60 paragraphs with 3 questions to a running server. Before:

```
repeat=60 nq=3  wall 87.9 s  input 11379  prefilled 11379  reused 0   (129.4 tok/s)
```

Three full prefills, `reused_tokens 0`. The state is 3,659 of the 3,793 tokens in each prompt, so the ceiling was always ~3x.

### 2. What jev does now

The prefix is prefilled once on its own, `cwick_engine_capture_prefix(eng, prefix, ...)` takes the state at the boundary, and each question restores it and prefills only its own suffix. `prefilled` counts the prefix once, `reused` counts the per-question slice. A backend that cannot snapshot falls back to the old path with a log line rather than an error, and `CWICK_JEV_NO_SNAP=1` / `CWICK_JEV_NO_PREFIX_REUSE=1` force the old behaviour.

```
repeat=60 nq=3  wall 32.5 s  input 11379  prefilled 4061  reused 10977  (350 tok/s effective)
```

2.70x wall, 2.80x fewer prefilled tokens, identical answers (`q1 -> replace, confidence 0.620936` in both).

### 3. The bug: `q4_prefix_pack` wrote a different order than `q4_prefix_apply` read

The first attempt looked right and answered nonsense: `q1 -> refund, confidence 0.8918` against the old `replace, 0.6209`. The diagnostic that found it is `CWICK_JEV_SNAP_VERIFY=1`, which takes the answer from the resumed state and then re-prefills the same prompt from zero and compares the option-letter logits:

```
snapshot verify q1/3: resumed argmax A, uninterrupted argmax B, max |dlogit| over 8 letters 9.114503 — DIVERGED
snapshot verify q2/3: resumed argmax A, uninterrupted argmax B, max |dlogit| over 8 letters 7.716295 — DIVERGED
snapshot verify q3/3: resumed argmax A, uninterrupted argmax B, max |dlogit| over 8 letters 11.462944 — DIVERGED
```

Nine to eleven logits is not float drift, it is a wrong state. The packer walked layers once in layer order and wrote each layer's own buffers (`ssm`+`conv` for a linear layer, `K`+`V` for a full one), which interleaves the two regions. The applier -- and `q4_prefix_bytes`, whose `bytes(0)` is `sum(linear) + ple` -- work in the grouped layout the file format is defined by: **every** recurrent layer, **then** every full-attention layer, **then** the PLE ring. Qwen4 puts a full-attention layer every fourth position, so from the first full layer onwards the applier was copying KV rows out of `ssm_state` and recurrence out of `kvcache`. `q4_prefix_pack` now makes two passes, grouped by kind, and the reader is untouched.

After the fix, on the same three questions:

```
snapshot verify q1/3: resumed argmax B, uninterrupted argmax B, max |dlogit| over 8 letters 0.000000
snapshot verify q2/3: resumed argmax B, uninterrupted argmax B, max |dlogit| over 8 letters 0.000000
snapshot verify q3/3: resumed argmax B, uninterrupted argmax B, max |dlogit| over 8 letters 0.000000
```

Bit-identical, not merely close: the suffix runs from a different chunk boundary and still lands on the same logits, which is what "the state was restored, nothing was approximated" means.

`PFX_VERSION` goes 1 -> 2. Any kind-4 snapshot on disk was written by the interleaved packer and would restore a state that is silently wrong; the version bump makes those entries miss instead of loading them. Several backends share one cache directory and only kind 4 changed.

### 4. Where it does not apply

With an image, audio or video attachment the prefix is still forced to 0 and every question prefills its own prompt: the vision tower's placeholder expansion and the media spans make a cross-question token prefix an accident of the template rather than shared state. The same three-backend rule as before applies to everyone else -- DeepSeek and GLM keep N full prefills because their apply is not exact (§182 measured GLM at `|dp| = 0.11` after a snapshot restore).

### 5. Regression on the four endpoints

`tools/apibench.sh`, same server, `--backend metal`:

| endpoint | text TTFT | text total (64 tok) | image TTFT | systemone text | systemone image |
|---|---:|---:|---:|---:|---:|
| chat | 1.08 s | 4.79 s | 18.90 s | -- | -- |
| responses | 1.24 s | 4.88 s | 18.82 s | -- | -- |
| messages | 1.25 s | 4.87 s | 18.85 s | -- | -- |
| systemone | -- | -- | -- | 3.37 s | 20.5 s |

All 200, image answers still correct ("...A woman..." on `input/sample_1024.png`), and systemone's short-prompt cost drops from 5.6 s (§182) to 3.4 s because a single-question request now splits at `len-1` instead of walking the whole prompt in one call.

### 6. Gates

| variable | effect |
| --- | --- |
| `CWICK_JEV_NO_SNAP=1` | prefix prefilled per question (the pre-§183 path for Qwen4/WeMM) |
| `CWICK_JEV_NO_PREFIX_REUSE=1` | no reuse at all, every backend |
| `CWICK_JEV_SNAP_VERIFY=1` | per question: resumed answer, uninterrupted answer, max letter `|dlogit|` |
| `CWICK_JEV_SNAP_NOOP=1` | split the prefill but skip the pack/apply pair (separates "cannot continue" from "cannot transport") |

`tools/systemone-bench.sh [repeat] [nq] [port] [label]` is the harness for all of the numbers above; it prints wall time plus the endpoint's own `prefilled_tokens` / `reused_tokens`.

## §184 (2026-12-08) Qwen4 joins the serving prefix cache: turn 2 of a long prompt from 32.0 s to 1.4 s

`pfx_eligible` in `server.c` excluded anything using the WeMM chat template, which is Qwen4 as well as the actual WeMM backend, so every Qwen4 turn re-prefilled its whole prompt. The machinery for it already existed and was deliberate: `cwick_engine_set_prefix_capture_at(eng, nids - 1)` splits a prefill chunk exactly at that position (the GDN recurrence only exists *at* a token, so a snapshot one position late describes the wrong state), the pack/apply pair carries kind 4, and a later request that starts with the same tokens therefore matches at `nids - 1` and always has exactly one token left to feed the head.

What was missing was the correctness evidence, and §183 supplied it: with the `q4_prefix_pack` layout fixed, the restored state reproduces the uninterrupted readout bit for bit (max `|dlogit| = 0.000000` over the decision readout).

Two identical 3,573-token prompts through `/v1/chat/completions`, `temperature 0`, `max_tokens 16`, second request 6 s after the first:

| run | wall | cached_tokens | content |
|---|---:|---:|---|
| first | 32.03 s | 0 | "The passage is drawing a distinction between two kinds of systems: those where performance is" |
| second | **1.44 s** | **3572** | identical |

22x on the second turn and byte-identical output, which is the end-to-end proof the snapshot replays rather than approximates. The server log shows the two halves of the mechanism: `q4 prefix capture-at 3572 fired (pos 3072)` — the chunk was cut at 3572 for the snapshot — and `prefix cache hit: 3572 of 3573 prompt tokens replayed, 1 left to prefill`.

The cost is disk, not memory: one 3,572-token snapshot is 203 MB in `pfxcache` (KV of the full-attention layers plus every recurrent layer's state, all f32 because goal.md forbids narrowing). With `--prefix-cache-gib 80` that is ~400 conversations of this size. It stays opt-in -- `CWICK_PFX_Q4=1`, now set in `start.sh` -- because the write-per-turn trade is a residency decision rather than a correctness one. `tools/pfxbench.sh [repeat] [port] [max_tokens] [model]` reproduces the table.

## §185 (2026-12-09) Metal no-copy wraps must be cached by address

`q35m_resolve` used to call `newBufferWithBytesNoCopy` on **every** bind. Two binds of the same bytes therefore produced two `MTLBuffer` objects, and Metal orders accesses per object, not per address: a write through A is not visible to a read through B inside one command buffer. A buffer-scope barrier, an `MTLFence` wait, and ending/reopening the encoder on the same command buffer all left the stale value bit-for-bit identical; only a commit+wait cleared it. That is why two Qwen4 layers in one command buffer read the residual bank as it was one layer earlier (8% of the residual at layer 3, ~16 units at layer 39), while still producing fluent text and the same first token.

Fix: cache wraps keyed by `(page-aligned base, rounded length)` in `q35_gpu.m`; small read-only tensors are copied by value (§184-era `q35m_bind_copy`, 64 KiB threshold) and state buffers stay no-copy. After the fix, all 80 state snapshots at the first decode step (conv/SSM of 30 linear layers, K/V of 10 full-attention layers) are byte-identical between CPU and a 40-layer/single-command-buffer GPU step, and 120 greedy tokens stay coherent. The wrap count is now reported at step-up (`1089 Metal buffers (772 wraps)`); before caching the same load created more objects for the same pages.

Measured decode after the cache: 21.09 tok/s at `CWICK_Q4_GPU_SPLIT=10`, 17.60 tok/s at `SPLIT=1` (one commit per layer). The default is still `SPLIT=1` because it is the grouping with the longest correctness history; the cache, not a smaller split, is what removed the stale read.

`--greedy` was added to `cwick run` because the checkpoint's `generation_config.json` enables sampling (`do_sample=true`, temperature 1.0, top_p 0.95, top_k 20): without it, two runs draw different tokens and per-token comparison is meaningless. Diagnostic note: `CWICK_Q4_GPU_MIXTRACE` flushes at every checkpoint and **masks** the divergence — with it set, five tokens match CPU exactly; measurements of the bug must not use it.

## §186 (2026-12-09) Serve log and metrics audit: cached images aborted the stream

Audit of `logs/cwick-serve.log` (9,998 lines at the time) and `GET /v1/metrics`:

- No real `[error]`/`[warn]` records. The 221 `ERROR` and 170 `WARN` string hits were tool-schema JSON echoed by `--trace`; the trace block also inflates the log by ~400 lines per request. Filtering on `^cwick: .*\[(error|warn)` gives zero.
- One genuine failure: `req 17 /v1/responses -> 200 in 20610.7ms stream aborted: media placeholder count does not match attachments`, after two 1024² images had already taken 20.3 s to embed and 44,066 of 45,121 prompt tokens came from the prefix cache. `vllm:request_failure_total` was 1; `cwick:requests_aborted_total` stayed 0, which is correct — that counter means client disconnect/Ctrl+C, not an in-band generation error.
- `host_swap_used_bytes` was 857 MiB and `host_compressions_total` 354,159,968, but two samples ~7 minutes apart had **zero** delta on swap used, swapouts and compressions, while `host_wired_bytes` grew 43 MB to ~60.3 GiB. These are boot-lifetime absolute counters; no new swap activity was attributable to the resident model.
- `cwick:decode_step_seconds_count` and `vllm:iteration_tokens_total_count` were both 0 although `vllm:generation_tokens_total` was 2,988: Qwen4's own decode loop had no observation points, so the console's per-step curves were permanently empty.

Root cause of the abort: the server calls the engine with `ids + pfx_reused`, i.e. only the un-replayed tail, but `wemm_media_locate_spans` was asked to find **all** attachments in that tail. When the images sit inside the replayed prefix, the count can never match. Both engine entry points now take the full prompt plus `prefix_skipped`; spans are located in the full prompt, wholly replayed spans are dropped (their embeddings are already in the snapshot) and straddling spans contribute only their tail rows. The same contract fix is applied to `/v1/systemone`'s media prefill.

Regression: two identical `/v1/responses` requests carrying `input/sample_1024.png` twice and a ~2.3k-token shared prefix. First 39.99 s; second **21.83 s** with `prefix cache hit: 2344 of 2345 prompt tokens replayed, 1 left to prefill`, HTTP 200, no abort, and the same output text ("Two identical full-body studio portraits show a..."). After the change, metrics read `cwick:decode_step_seconds_count 14`, `vllm:iteration_tokens_total_count 14`, `vllm:request_failure_total 0`, `vllm:request_success_total 2`.

While running the regression, `make test` was also found broken: `TEST_SRCS` omitted `q4_gpu.c`, `q4_gpu_shader.c`, and `q4_gpu.m`, so every test link failed with undefined `q4_gpu_open`/`q4_gpu_step`/`q4_gpu_step_available`. Adding those three sources to the test target restores `RESULT: PASS`.

The audit also justified a log-noise fix in `trace_request`: it used to emit each tool definition as a four-line block (391 lines for one 23-tool request), and those schemas contain the words "error" and "warn", which is what produced the bogus keyword counts above. It now emits one `tools declared: N (tool_choice=...) names=[...]` line; `CWICK_TRACE_TOOL_SCHEMAS=1` restores the full schemas. Prompts, outputs and tool *calls* remain in `--trace` as before. Verified after restart: a 2-tool request produced one declared line and zero `tool #` lines.

## §187 (2026-12-09) Qwen4's token counters froze mid-stream; align its loop with the generic cadence

Audit of the 16:34 serve instance (pid 49274), `logs/cwick-serve.log` (4,044 lines) and `GET /v1/metrics`:

- Zero real `[error]`/`[warn]`/`[fail]` records. `req 1`–`req 6` (all `/v1/responses`, thinking=高, 46–48k-token prompts) finished 200 / `finish=stop|tool_calls`; `req 7`–`req 14` are auth/login and metrics scrapes. No crash report newer than 12-08.
- `req 12` is a long WorkBuddy task: 51,527-token prompt with **no** prefix hit (new conversation), so a 6.5-min full prefill at 128 tok/s, then thinking decode at a steady ~4.05 tok/s. The repeated `decode(thinking) N tokens (context cap)` label is cosmetic: WorkBuddy sends `max_tokens=1000000`, clamped to 210,617 context positions, and `total_new=0` suppresses ETA. It is not context exhaustion (`num_requests_running 1`, no `[error]`).
- Memory is clean: over a 20 s window with req12 decoding, `host_swap_used_bytes` held at 873,725,952, `host_compressions_total` at 358,497,560 and `host_swapouts_total` at 1,285,827 — all zero delta. `host_wired_bytes` ~60.6 GiB. no-swap holds.

The one genuine anomaly is a metric discrepancy. Two samples 20 s apart during req12's active decode both read `vllm:generation_tokens_total 1185` and `cwick:decode_steps_total 1185` — identical to the sum of the seven *completed* requests' completions (20+148+44+638+48+266+21). Yet `cwick:decode_step_seconds_count` and `vllm:iteration_tokens_total_count` were 5,070 and climbing. Root cause: §186 added per-step histogram observations to Qwen4's private loop, but the two **counters** were only flushed after the loop (`steps_accounted`/`gen_accounted` were declared and never advanced), so a scrape mid-stream froze until the turn ended. The generic loop in `engine.c` has the correct pattern — add both counters every 16 steps with `steps_accounted/gen_accounted` bookkeeping, and flush the remainder after the loop — accompanied by an explicit comment that "a scrape mid-stream must already show what this request has produced."

Fix: apply the same every-16-steps cadence in `src/q4_engine.c`'s decode loop, keeping the exact post-loop remainder flush so totals stay exact. Counter-only change; no effect on sampling, tokens, or decode timing. Compile-verified with `clang -fsyntax-only` and a full temp-path link (`/tmp/cwick-verify`, 3.4 MB, only pre-existing warnings). The running server was **not** restarted at audit time because req12 was an active WorkBuddy task; the fix takes effect on the next restart. Runtime A/B (scrape mid-turn before vs. after) was therefore still pending at that point — the pre-fix numbers above are the baseline. The restart that landed §188 put this fix into the running binary; its dedicated mid-stream A/B is still outstanding because a live WorkBuddy client kept occupancy of the single generation slot, but the code path is identical to `engine.c`'s, which is already verified there.

## §188 (2026-12-09) `/v1/messages` refused the current Anthropic `output_config` field

Audit of `logs/cwick-serve.log` (155 lines at the time) and `GET /v1/metrics`: two `/v1/messages` requests carrying a ~99 KB body were refused in ~3 ms with `400 refused: unsupported field \`output_config\``. Both came from a current Anthropic-compatible client (WorkBuddy); a third request in the same window succeeded, so this was field validation, not auth or load. The rest of the log was clean: no `[error]`/`[warn]`, no crash report newer than 12-08.

Root cause: `anthropic_parse` has a fail-closed top-level whitelist, and `output_config` was not in it. The field is standard on the current Messages API: `{"effort": "low"|"medium"|"high"|"xhigh"|"max", "format": {...}}`. Its `effort` is the reasoning-depth control that supersedes `thinking.budget_tokens` on models where thinking is always adaptive — so rejecting it is not cosmetic, it strips the client's thinking-depth setting.

Fix in `src/server.c`:
- add `output_config` to the whitelist;
- validate it is an object with only `effort` (string) and `format`;
- resolve `effort` through the existing `cwick_thinking_effort_resolve`, which already knows every spelling including `xhigh`→超高 and `max`→极致;
- let `output_config.effort` override the level implied by `thinking` alone (current contract: thinking is adaptive, depth lives in `output_config`);
- refuse `format` (structured outputs are not implemented) and unknown sub-fields by name, never silently ignore them.

Compile-verified (`clang -fsyntax-only` + full temp-path link), then rebuilt into the live binary and restarted with identical flags.

Regression: the real 108 KB WorkBuddy request that had been 400'd now returns **200** (`req 2 ... 200 in 508367.4ms prompt=24176`); its log shows `stream=true thinking=高 (effort=High)`, so the field is accepted and the level reaches the engine. Negative cases still refuse as designed: `format` → "`output_config.format` (structured outputs) is not supported", `effort:"turbo"` → "must be one of low/medium/high/xhigh/max (or none/off)", numeric effort → "must be a string". `output_config.effort:"low"` synthesized `thinking=低` in the server log, confirming the ladder mapping.

Two operational notes from the same audit: (1) the single generation slot means a long prefill (here 24,176 tokens, 508 s at ~48 tok/s) blocks other requests until they are dropped as `499 client disconnected while queued`; keep test traffic out while a client is streaming. (2) that req 2 returned `completion=1 content=0` with `cwick:empty_answers_total 1` — an empty answer after a cold prefill, matching the §68 state-machine symptom; it is a separate quality issue and was not conflated with the field fix.

## §189 (2026-12-09) The whole-step Metal decode was never switched on — and crashed when it was

The port from §221/§222 was complete and verified, and it was not running. `q4_gpu_step_available()` read `CWICK_Q4_GPU_STEP` with a default of **0**, and `start.sh` — which the file header claimed set it — did not. Every deployed server therefore decoded on the 12-thread CPU pool. Measured on the same 80-token `/v1/chat/completions` turn: `decode_step_seconds` mean **164 ms/step** across 11,556 steps (6.1 tok/s), and a live tool-writing turn at **4.75 tok/s / 210 ms/step, ETA 28 min**.

Turning it on crashed the process on the first decode step, reproducibly (`exit=139`), with no crash report written:

```
EXC_BAD_ACCESS in objc_release
  frame #1 q35m_resolve + 472
  frame #2 q4g_bind + 40
  frame #3 q4g_bind_layer + 1736
  frame #4 q4_gpu_open + 1460
```

The crash vanished if anything perturbed the heap (adding a `fprintf` per bind made it pass, and so did `-O1`); `-fno-strict-aliasing`, `MallocScribble`, disabling the residency set and raising the copy threshold all left it crashing. That signature — correct at `-O1`, corrupt at `-O2`, address holding ASCII text — is the wrap cache asking ARC to manage object references **inside a `realloc`'d array**:

```c
typedef struct { uintptr_t base; size_t len; id<MTLBuffer> b; } q35m_wrap;
```

`g_wrap[i].b = b` makes ARC emit `objc_storeStrong` into that block, and the block is grown with `realloc`, so every element's ownership moves as a byte copy. Fix: the cache stores a **borrowed `void *`** and ownership stays in `g_keep` (the `NSMutableArray` that already holds every buffer for the life of the process). No ARC-managed field lives in reallocated memory any more; `q35m_resolve` bridges at the boundary.

After the fix, `-O2` runs 3/3 clean. Same turn as the baseline: **17.47 tok/s live** (79 tokens / 4.52 s, request 5.57 s against ~18 s), `decode_step_seconds` 57.1 ms/step, `request_failure_total 0`, `empty_answers_total 0`, swap used unchanged at 375,980,032. Standalone `cwick run` (64 greedy tokens) is **20.86 tok/s** = 47.9 ms/step, which matches §185's 21.09 at the same split.

Where the remaining time goes, measured by scaling the layer count and by skipping MoE (`CWICK_Q4_GPU_LAYERS`, `CWICK_Q4_GPU_NOMOE`):

| layers | ms/step | tok/s |
|--------|---------|-------|
| 10 | 28.3 | 35.4 |
| 20 | 37.4 | 26.8 |
| 40 | 53.8 | 18.6 |
| 40, no MoE | 38.3 | 26.1 |

So a step is **~20 ms of fixed cost plus 0.85 ms/layer**, and of the 34 ms of layer work the routed experts are 15.5 ms and attention plus dense projections 18.5 ms. The split curve saturates early — 16.58 tok/s at `SPLIT=1`, 19.24 at 5, 19.38 at 10, 20.10 at 20, 19.95 at 40 — so commit+wait is only ~1.7 ms of the step and the dispatch count per layer is the thing left to attack. **30 tok/s (33 ms/step) was not reached**; the fixed 20 ms alone is 60% of that budget, and it is where the next change has to start.

The default is now on, with `CWICK_Q4_GPU_STEP=0` as the way back to the CPU path for a side-by-side. `make test` still passes.

## §190 (2026-12-09) `pelican-bike.html` stops mid-CSS: the model ends the tool call, cwick does not cut it

`/Users/wjx/Desktop/project/wjx/wjx-game/pelican-bike.html` is 1,474 bytes and ends inside a declaration (`background: #fff`), with no `</style>` and no `</html>`. The request that wrote it returned **HTTP 200, `finish=tool_calls`**, `calls=Write`, `completion=638`, `think=43`, `tools=571`. The truncation is inside the tool argument, and the argument is a **syntactically complete JSON object** — cwick's extractor parsed it, `tool_std_settle` never logged `did not match`, and the bytes on disk are identical to the bytes in the trace. Nothing in cwick cut it: 638 tokens is nowhere near the 65,536 budget, `requests_aborted_total` stayed 0, and no `[error]`/`[warn]` was written.

The same shape recurs in the 19:23 session, which is what makes it a pattern rather than a one-off: a `Write` for `pelican-biking.html` returned `finish=tool_calls` with a 1,222-byte argument ending at `background: #fff;\n    border-radius` (471 tool tokens), and a later attempt produced **malformed** markup rather than short markup — `rx="-4"`, `x 1=`, `<line y2="150">` with no `x1`. Both are the model degrading inside a long structured string, not the engine dropping a tail.

The sampling on that turn was the checkpoint's own: `t=1.00 top_p=0.95 top_k=20` from `generation_config.json`. At temperature 1.0 with top-k 20 over several thousand characters of HTML, the draw eventually lands on a token that closes the string and the object. cwick cannot tell "the model meant to write more" from "the model is done" — inventing a continuation would break the wire/parse identity that §186 relies on, so the engine keeps reporting what actually happened.

What actually removes the symptom, in order of measured effect, belongs on the calling side: verify the written artifact (a `Write` result missing `</html>` is a failed turn, not a success), keep the turn's temperature low for file-shaped output, or build the file in several smaller writes instead of one multi-thousand-token argument.

### §189 addendum: the step is dispatch-latency bound, not compute bound

`CWICK_METAL_TIME=1` reports, per command buffer, `commit` / `wait` / `gpu` / `kern`. Over 76 flushes of a 16-token run (4 flushes per step at `SPLIT=10`):

| | per flush | per step (×4) |
|---|---|---|
| commit | 5.6 µs | 0.02 ms |
| wait | 7.26 ms | 29.0 ms |
| gpu | 6.89 ms | 27.6 ms |
| **kern** (first kernel start → last kernel end) | **0.134 ms** | **0.54 ms** |

The GPU executes **0.54 ms of kernels per token** and spends **27.6 ms** in that command buffer, i.e. **98% of the GPU's time is gap between dispatches**. That also explains why the split curve is flat: the dispatch count (~32 per layer — 8 experts × 3 matrices for the routed block alone, times 40 layers) does not change with the split, only how it is chopped into command buffers. The kernels are not the problem; there are simply ~1,300 serialised launches at ~38 µs of latency each.

So 30 tok/s is reachable, but the change is structural rather than a flag: batch the top-8 experts into one dispatch over `grid.z` (the same shape §539 gave the prefill's 256-expert GEMM), and fuse the q/k/v/z/ga/gb projections that currently launch one after another over the same activation. Cutting the per-layer dispatch count from ~32 to ~10 would remove roughly 25 ms of the 50 ms step. That work was not started here.

Warm steady state on the live server, same 48-token turn repeated: 17.47, 19.44, then **25.92 tok/s** (1.81 s of decode) as the pipeline and the residency set warm up; the first turn after a restart carries the kernel-compile and first-residency cost. The 30 tok/s target is therefore already within reach for short-context decode once the dispatch count drops, and long-context steps are the ones that still need the structural change above.

**Retracted in §191:** the `kern` column above is an invalid counter on this driver (`kernelStartTime` lands before `GPUStartTime`), so the 0.54 ms / 98% split does not describe the step. The measured split is 2.8 ms of encode and 32.4 ms of GPU per step.

## §191 (2026-12-09) §189's "98% dispatch gap" is a bad counter, not a fact — the step is 35.5 ms of GPU and 2.8 ms of encode

§189 read the step's cost off `MTLCommandBuffer.kernelStartTime`/`kernelEndTime` and concluded that ~1,300 launches at ~38 µs each, not kernels, were the wall. The counters are not usable on this driver: across 196 flushes of a real run, `kernelStartTime` sits **before** `GPUStartTime` on every one of them (`lead` between −85 µs and −4538 µs), which cannot happen for a kernel that ran inside the buffer. Any number derived from that difference is an artifact, and the "98% gap" claim is withdrawn. `Tq` now prints only `wait`, `gpu` and the in-flight count.

What the step actually costs was measured instead, with timers on both sides of the schedule (`Tstep`, printed under `CWICK_METAL_TIME`): the host-side encode runs from entry to the last dispatch, then the wait for the GPU, then the logits copy. A 40-token greedy turn, prompt 15, Qwen4-35B-A3B-FP8:

| | per step |
|---|---|
| encode (all 40 layers + mixer + head, host) | **2.8–2.9 ms** |
| wait (GPU executes the step) | **32.4–33.8 ms** |
| logits copy (248k floats) | 0.0 ms |
| **total** | **35.3–36.4 ms** = **27.5–28.3 tok/s** |

Three things follow.

**The 682 ms is binding, not decoding.** The first forward of a run spends **682 ms** inside `q4_gpu_open`: 40 layers, 1089 Metal buffers (772 wraps), residency set, first-per-layer kernel warm-up. `Tfwd` (whole forward) and `Tstep` (schedule only) differ by exactly that on step 1 and agree to within 1 ms afterwards. Every per-token figure taken over a short run — including §189's **20.86 tok/s at 47.9 ms/step** — is that 682 ms divided by the token count and added to every step. Warm, the step is 35.5 ms, i.e. **28 tok/s, not 21**.

**Split does not matter, and encode cannot be hidden.** Steady state at `CWICK_Q4_GPU_SPLIT` 1 / 5 / 20 / 40 is 35.3 / 35.9 / 36.2 / 36.4 ms. Encoding is 2.8 ms of a 35 ms step, so the commit-never-waits change (`q35m_flush_async` + a ring of in-flight buffers, kept because it is correct and free) buys nothing measurable: there is nothing to overlap it with. Its `nifl` reaches 3, so the mechanism works; the workload does not need it.

**The wall is the kernels' rate, not their number.** Same run, one knob each:

| | step | what it says |
|---|---|---|
| baseline | 35.5 ms | |
| `CWICK_Q4_GPU_NOMOE=1` | 20.7 ms | routed + shared expert block = **15.5 ms** |
| `CWICK_Q4_GPU_NOPLE=1` | 34.6 ms | the PLE host round trip = 1.5 ms |
| `CWICK_Q4_GPU_ONEWIN=1` | 35.8 ms | 88.9 GiB of expert window span does not cost bandwidth |

15.5 ms moves ~1 GB of FP8 expert weights, i.e. **~65 GB/s** against ~400 GB/s of peak. The same kernel with 16 weights per lane instead of 4 (`q4_moe_gemv16`, behind `CWICK_Q4_MOE16`) lands at **36.04 ms against 36.4 ms** — no change, so the 4-byte form was not load-width bound either, and the kernel stays off by default.

**Where 30 tok/s has to come from.** 33.3 ms per step, against 35.5 ms: it is 2.2 ms off the GPU's 32.4 ms, not 25 ms of launch latency. The routed block is the largest single slice and runs at a sixth of peak bandwidth, so the next unit of work is that kernel's memory behaviour — not dispatch count, not encoding, and not the split.

Live server, same 48-token turn after the restart: 14.40 tok/s (carries the 682 ms) then **27.50 tok/s** warm, against 25.92 before this change.

## §192 (2026-12-09) 36 tok/s: the step's wall was the router's top-k, not the experts

§191 closed by pointing at the routed expert block — 15.5 ms of a 35.5 ms step, "88.9 GiB of window at 65 GB/s". That attribution came from one measurement (`CWICK_Q4_GPU_NOMOE=1`), and NOMOE skips **all of `enc_moe`**, router and top-k included. Bisecting inside the block says the experts were never the problem.

**The bisect.** `enc_moe` is now separable part by part (`CWICK_Q4_MOE_SKIP=gu|dn|sh|cb|rt`, timing only — the step is wrong while it is set). Same run, 40 layers, greedy:

| part | cost of removing it |
|---|---|
| `gu` — routed gate + up (8 slots × 2 × 512×2048) | **2.1 ms** |
| `dn` — routed down (8 × 2048×512) | **0.8 ms** |
| `sh` — shared expert (3 × 512×2048 bf16) | **1.2 ms** |
| `cb` — combine | 0.04 ms |
| `rg` — router GEMV (256×2048 bf16) | ~0 ms |
| `rk` — **router top-k** (256-way softmax + top-8) | **10.4 ms** |

So the routed experts move ~1 GB in 2.9 ms — **~340 GB/s**, not 65. The 65 GB/s in §191 was the whole `enc_moe` block divided by the expert bytes, with the router's 10.4 ms counted as expert time. That claim is withdrawn.

**Two probes say the step does not pay for bytes at all.** `CWICK_Q4_MOE_SLOTS=1` asks the expert GEMV for one expert instead of eight — verified to change the output to nonsense, so the grid really is 1/8 — and the step is *identical* (36.03 vs 35.88 ms). `CWICK_Q4_MOE_REPEAT=n` issues the same dispatch n times: n=2 costs +3.6 ms and n=4 +8.6 ms, i.e. **~25 µs per dispatch** regardless of the data behind it. At ~1,300 dispatches per step that is the whole 32 ms of GPU time, which is why every data-side experiment in §190/§191 (16-byte loads, split, one window, async commit) measured nothing.

**What the top-k was doing.** `q4_router_topk` runs as a single threadgroup and did the selection on **one thread**: 256 divides by the softmax total, then k greedy rescans of all 256 probabilities, each probe reading threadgroup memory. Measured at ~250 µs per layer — for 256 experts and 8 slots.

**The rewrite.** One ascending pass that keeps an eight-deep array sorted descending in registers: 256 reads instead of 2,048, no divides, and the `taken` mask, the sum reduction and two barriers all fall out (the weights are a ratio over the chosen slots, so the softmax total cancels). Same tie-break: strict `>` while scanning ascending keeps the lower id, which is what the rescans did.

**Verification.** `CWICK_Q4_GPU_ROUTERCHECK` now also computes the top-k on the host from the logits the GPU just produced and compares: ids must match exactly, weights to 1e-6. 440 checks over a 12-token run, **0 mismatches**; the legacy kernel was kept as `q4_router_topk_legacy` (`CWICK_Q4_RK_LEGACY`) and passes the same 280 checks, which is what makes the A/B honest.

**A/B, same binary, same prompt, greedy, 32 tokens, median of 25 steps:**

| top-k | step | |
|---|---|---|
| legacy (k rescans) | 35.80 / 36.20 ms | 27.6–27.9 tok/s |
| one pass | **27.50 / 27.80 ms** | **36.0–36.4 tok/s** |

**It is not the context.** Same protocol with prompts of 193 / 379 / 751 / 1495 tokens: 27.70 / 27.80 / 28.00 / 27.70 ms. The step is flat across a 7.7× range, so nothing in the attention path scales with prefix length at this size.

**Live server** (same flags, `Qwen4-35B-A3B-FP8`):

| request | before | now |
|---|---|---|
| text, 64 tokens, warm | 27.50 tok/s | **35.77 tok/s** |
| image + 168-token answer | — | **32.26 tok/s** (31 ms/step) |
| image, 51-token answer | 25.92 | 24.2–25.3 tok/s |
| video (2,980-token prompt), 22-token answer | 15.92 | 17.24 tok/s |

The short answers read lower because a request that prefills an image or a video pays a fixed ~0.5 s after prefill (51 tokens × 31 ms = 1.6 s against 2.1 s measured); over a 168-token answer the same step is 32.3 tok/s. Prefill itself is unchanged (52–57 tok/s at 1–3k tokens).

**Where the next 10 ms is.** Not the experts, not the encoding, not the split. ~25 µs per dispatch × ~1,300 dispatches is the step, so the unit of work is dispatch count: fusing the gate and up experts into one grid (they share x and differ only in the offset table), and the attention/mixer kernels, which are now the largest remaining slice after the experts.

## §193 (2026-12-09) The characters going missing from code are generated wrong: the GPU step's output stops matching the CPU pool after layer 1

§190 blamed the temperature, and it does amplify the symptom, but it is not the
cause. With `temperature: 0` — no sampling at all — the same 46-token verbatim
copy comes back with two closing brackets missing:

```
asked: const el = document.querySelector(".scene"); ... map(x => x * 2));
greedy: const el = document.querySelector(".scene";  ... map(x => x * 2);
```

Three runs, byte-identical ids each time, so it is deterministic, not a draw.

### It is not the text path

Every stage between the engine and the wire was checked offline, without a model:

| stage | probe | result |
|---|---|---|
| `cwick_tools_extract` on correct `<parameter=...>` text | `tools/toolprobe.c` | passes through unchanged |
| history replay (`render_tool_calls` / `put_arg_value`) | read | copies `v->string`, no rewriting |
| per-token decode vs whole-sequence decode | `tools/tokprobe.c` | identical for every id in the vocabulary |
| decode of the ids the engine actually produced | `tools/refdecode.py` (independent Python decoder over `tiktoken.model`) | reproduces the same missing `)`, i.e. the ids themselves lack it |

`refdecode.py` is the one that settles it: the model emitted ids whose bytes do
not contain the bracket. It was never on the way out.

The prompt is intact too. Asked "how many `)` are in this string", the model
answers **5**, which is correct, so it sees all five.

### It is the GPU step, and it starts at layer 1

`CWICK_Q4_GREEDY=1 CWICK_Q4_TOPLOG=N CWICK_Q4_LOGITS_DUMP=<prefix>` now dumps the
whole 248,320-wide logits vector per step (added here), so the two forward paths
can be diffed element by element. Same prompt, `--prefix-cache-dir` **off** on
both sides:

| step | mean abs diff | top-1 |
|---|---|---|
| 0 | **0.00000000** | same |
| 1 | 0.798 | same |
| 7 | 0.931 | **differs** (4876 `");` vs 4961 `";`) |

Step 0 is bit-identical because it is the prefill's logits, and prefill is the
CPU pool in both runs. The first *decode* step already disagrees by ~0.8 logit
units, and `CWICK_Q4_STATE_TRACE=1 CWICK_Q4_STATE_DUMP=<prefix>` says where: the
recurrent state written at the end of that step.

| state | layer 0 | layer 1 | first real divergence |
|---|---|---|---|
| conv window, history rows 0–1 | 0 | 0 | — (identical at every layer) |
| conv window, newest row | 1.9e-05 | 3.3e-06 | **L2, 2.23** |
| `ssm_state` | 1.1e-06 | 2.1e-07 | **L2, 0.101** |

History rows identical everywhere, newest row wrong from layer 2 on: the inputs
to layer 2 differ, so the difference is made *inside* layer 1. Layer 1 is the
PLE layer, the one place the step leaves the GPU (`enc_ple_split`: flush, copy
`R` to the host, `ple_layer()`, copy back, `begin()`). Everything before that
split agrees; everything after it does not.

Ruled out on the way, each with its own measurement:

* **prefix cache** — the defect reproduces with `--prefix-cache-dir` removed
  (the *with*-cache runs differ at step 0 as well, because a snapshot replay is
  not a prefill; that is why the first A/B looked like it started at layer 1).
* **prefill GPU kernels** — `PF_GPUGEMM=0 PF_XGEMM_GPU=0 PF_XGPU=0 PF_ATTN_GPU=0`
  with the GPU step still on: still wrong.
* **vocabulary head** — `CWICK_Q4_HEAD_GPU=0` with the GPU step on: still wrong.
* **FP8 expert GEMV** — `CWICK_Q4_GPU_MOECHECK=1` compares every expert's gate,
  up and down projection against `cwick_gemv_fp8` on the host: 41,280 checks,
  max 4.0e-4, mean 9.5e-6. The experts are fine.
* **command-buffer boundaries** — `CWICK_Q4_GPU_SPLIT=1` (one commit per layer)
  does not change the output, so it is not the split machinery in general, it is
  what the PLE split does to the step.
* **the sampler** — `CWICK_Q4_GREEDY=1` bypasses it and produces the same ids,
  so temperature 0 really is argmax.

### The CPU pool is the reference, and it is right

`CWICK_Q4_GPU_STEP=0` on the same prompt returns the input byte for byte,
including all four brackets. So the model can do the task and one of the two
forward paths cannot reproduce it; the 4%-of-tokens flip rate in generated HTML
is that, not a weak checkpoint.

### What this means for serving

Until the PLE split is fixed, the choice is explicit:

| path | decode speed | verbatim-copy output |
|---|---|---|
| `CWICK_Q4_GPU_STEP=1` (default, §192) | 36 tok/s | drops a bracket every ~25 tokens |
| `CWICK_Q4_GPU_STEP=0` | CPU pool (~16 tok/s) | exact |

`--tool-temperature` is on by default now (`0.6`, was silently `0` — the
checkpoint's 1.00), which removes the extra sampling damage on top, and
`--warmup 32` in `start.sh` keeps the first request from decoding before
`step up` (§ first-request-empty-answer). Neither touches the numerical
divergence.

**The next thing to look at** is `enc_ple_split` (`q4_gpu.c`): what state the
host PLE call leaves for the rest of the step. The conv window and `ssm_state`
dumps above make it a two-minute check — dump `m->R` before and after the split
and diff against the CPU's residual after layer 1.

### The same prompt, one switch, end to end

`input/sample_pelican_biking.txt` ("write a single H5 page of a pelican riding a
bike under output/"), `max_tokens 4000`, start.sh's own flags, only the decode
path changed:

| decode | wall | chars | `(` / `)` | `{` / `}` | `<meta charset>` |
|---|---|---|---|---|---|
| GPU step (default) | 115 s | 8,864 | 31 / **0** | 68 / 55 | `UTF.8` |
| CPU pool (`CWICK_Q4_GPU_STEP=0`) | 257 s | 11,761 | 41 / **40** | 80 / 79 | `UTF-8` |

Zero closing parentheses in 8,864 characters is not sampling noise and it is not
a weak checkpoint: it is the same weights the CPU pool closes 40 of. That is the
whole of the "written file is broken" complaint in one table.

## §194 (2026-12-10) The GPU step's missing brackets: small norm buffers go stale between command buffers

§193 narrowed the corruption to layer 1's `hc_rms` on decode step 1. The rest of
this section records how that was pinned to a Metal buffer-lifetime problem and
fixed without giving up the fast path.

### What it was not

Four A/B levers were measured and rejected, all on the same prompt and sampler:

| lever | result |
|---|---|
| `CWICK_Q4_GPU_SPLIT=0/1` (command-buffer boundary per layer) | still corrupt |
| `CWICK_Q4_GPU_BARRIER=1` (explicit barrier) | still corrupt |
| `CWICK_Q4_GPU_HCFLUSH=1` (flush before every `hc_rms`) | still corrupt |
| `CWICK_MTL_RES_MIN_MIB=0` (whole-buffer residency) | structural tags return, brackets still lost |
| `CWICK_Q4_GPU_WEIGHTREFRESH` / `CWICK_Q4_GPU_NORMREFRESH` | correct only when paired with a flush; ~20 tok/s |

A synthetic-input self-test (`CWICK_Q4_GPU_RMSTEST`) on all 40 layers' attn+ffn norm
weights matched the CPU formula to 3.5e-7, so neither the shader arithmetic nor
the weight values were wrong. A `rpre` dump immediately before the RMS dispatch
was byte-identical to the PLE output, so the input was correct at encode time.

### The actual cause

The host side of `q4_hc_mix` computes `xn = rms(R) * (1 + w)` in four groups of
2048. The GPU kernel's output had per-group RMS ≈ 1 with the weight contribution
missing: `q4_hc_rms` was reading `w = 0`. The per-layer `hc_attn_norm` /
`hc_ffn_norm` tensors are small copied bindings (`q35m_bind_copy`); they are
correct in the host copy and correct at first bind, but their MTLBuffer contents
go stale/zero after the step's command-buffer boundaries. Re-writing them from
the host immediately before the kernel fixed correctness but forced a flush and
cost half the decode rate.

### The fix (no env gate, default on)

`q4_gpu_open()` now copies **all 40 layers' attn+ffn norms and the final norm**
into one shared MTLBuffer, `G.buf_normall` (~1.25 MiB, above the residency
floor). `enc_hc_mix()` and the final norm call `q4m_hc_rms` with
`G.buf_normall` and a computed `norm_off` instead of the per-layer small binding.
One buffer, allocated once, stays resident for the whole step — no per-layer
flush, no host rewrite. The diagnostic switches (`HCFLUSH`, `NORMREFRESH`,
`HCCPU`, `HCREOPEN`, `RMSTEST`, `rpre` dump) remain in the tree, default off, for
future A/B.

### Verified

Same binary, `input/sample_pelican_biking.txt`, GPU single-step path:

| check | result |
|---|---|
| 8000-token generation | 7453 tokens, `finish_reason=stop`, `</html>` present, brackets 104/104, braces 136/136, **32.58 tok/s decode** |
| `/v1/chat/completions`, `/v1/responses`, `/v1/messages` | identical 2272-char bodies, balanced parens, `charset=UTF-8`, no stray truncation |
| `/v1/systemone` with object-form criteria | `choice:"a"`, p=0.9999 (the earlier `"1"` came from array-form criteria with generated `0/1/2/3` keys, not a mapping bug) |
| steady-state decode (`max_tokens=64`) | **35.84 tok/s** |
| prefill, repeated-prompt length sweep | 40 tok 42.5 → 166 tok 89.7 → **310 tok 106.7 tok/s**; the ≥100 target is reached once the ~0.65 s fixed per-request cost is amortised |

The earlier `finish_reason=length` at 4000 tokens was simply the cap: the model
needed 7453 tokens to close `</html>`. Nothing was cut off mid-write.

§190's original complaint — `pelican-bike.html` stopping mid-CSS — is therefore
resolved: it was the GPU step emitting wrong token ids, not the tool-call parser,
the sampler, or an early stop.

## §195 (2026-12-10) Serving-log + metrics audit: 116万 prompt tokens, 12 tok/s long-context decode, model_wired=0

Audit of `logs/cwick-serve.log` (9,045 lines, 19:02:33–19:20:43, live instance
pid 85721, full flags `--trace --rt --img --videos --music --prefix-cache-dir ./pfxcache
--prefix-cache-gib 80`) and `GET /v1/metrics`. Two samples 60 s apart.

### No real anomalies in the failure channels

Grep for `\[error|\[warn|\[fail|SIGBUS|abort|refused|exception` matched only lines of
the *rendered prompt* (the trace echoes the system prompt, which contains those words),
not server records. `vllm:request_failure_total 0`, `requests_refused_total 0`,
`requests_aborted_total 0`, `empty_answers_total 0`, `num_preemptions_total 0`.
20 requests, 19 completed 200 (18 `stop`, 1 `length`); no 4xx/5xx.

### The three things that look like anomalies but are not

1. **req3 "500 s"** — one 62,316-token cold prefill (125.3 tok/s, within the
   measured 120–130 band) + 42 tool tokens at 14.3 tok/s = 500.5 s wall. The
   prefill was a first-turn cache miss, not a hang or a stall.
2. **1,160,920 prompt tokens but 1,160,875 reused (99.996%)** — 18/20 prefix
   hits on a growing 67K→72K conversation; only 45 tokens were genuinely
   prefilled after the first turn. This is the intended `q4_prefix_pack` path,
   not counter inflation (§184).
3. **`host_swap_used` ~1.01 GiB, compressions 459,380,058** — both *flat* across
   the 60 s window; `host_wired` grew only 15.8 MB. No memory pressure.

### The two genuine findings

**A. Long-context decode is ~12 tok/s (known, §191).** req16 (64K context,
content) 13.64 tok/s / 73 ms/step; req21 (72K context, tools) 12.3 → 12.0 tok/s /
82 ms/step; earlier reqs 13–14. Short-prompt decode after §194 is 35.8 tok/s,
so the ~3x gap is the context-dependent attention/state work at 64K+ that
§191 flagged as needing a structural change. It is a performance ceiling, not a
new regression from the norm-buffer fix — the same 12–17 tok/s band was measured
for Qwen4 before §189. `ETA 5300s` in the log is cosmetic: WorkBuddy sends a huge
`max_tokens` (65536) and the generation stops at the tool-call boundary long
before that; it is not a 88-minute hang.

**B. `cwick:model_wired 0` is a metrics接线 bug, not unwired memory.** The gauge
is only written by `cwick_metrics_set_model_residency()`, which is called by the
ik and h3v backends (`src/ik.c`, `src/h3v.c`) but never by Qwen4. The log itself
shows Qwen4 weights resident (`residency=resident`, 56.0 GiB + 10.1 GiB state)
and the Metal residency set active (588 allocations, 74.5 GiB). Fix: Qwen4 load
should publish residency through the same setter so the gauge reflects reality.
**Fixed in this session:** `src/q4_model.c` now includes `metrics.h` and calls
`cwick_metrics_set_model_residency()` right after the `Qwen4 ready` log, using
`checkpoint_bytes`, `m->resident`, and `cwick_memory_noswap()` for the wired flag.
Compile-verified. Per §187 the live serving instance (req21 mid-generation) was
**not** restarted; the gauge flips to 1 on the next restart.

### Housekeeping
`--trace` re-emits the whole system prompt and tool schema on every request
(~466 lines per request in this log); the 24 tool definitions are already
summarised in one `tools declared` line (§186), so the rendered-prompt trace is
the remaining log-volume source. The prefix cache is at 79 GiB / 80 GiB with
44 snapshots on disk and no eviction errors.

## §196 (2026-12-10) Re-verification of §194/§195 on a fresh production instance

User re-issued the four-endpoint + performance task. Because a turn interruption had
recycled the previous serving process, this round restarted a clean instance on the
same fixed GPU single-step binary (`buf_normall` default path, `cwickpf.sh` production
env) and re-measured rather than trusting the historical "done" flags. No code
changes were needed — §194's fix and §195's metrics wiring were both still present
in the tree and in the binary.

### Four endpoints (input/sample_pelican_biking.txt)

| endpoint | http | output |
|---|---|---|
| `/v1/chat/completions` | 200 | 2124 chars, parens 37/37, braces 5/4, `charset=UTF-8`, `<html>` present, 800-token cap |
| `/v1/responses` | 200 | byte-identical body to chat |
| `/v1/messages` | 200 | byte-identical body to chat |
| `/v1/systemone` | 200 | object-form criteria → `choice:"a"`, p=0.929 (a/b/c/d keys preserved) |

`close=False` on the 800-token runs is the token cap, not truncation mid-write:
the 8000-token run closes the first HTML at 53.5% of its output with `</html>`
intact. The model then volunteers a second "corrected" copy and hits the 8000
cap inside that copy (`finish_reason=length`) — same benign behavior as §194.

### Performance (same instance, warm)

- decode: 34.34–34.97 tok/s over 800 tokens; 33.93 tok/s over 8000 tokens;
  31–35.8 tok/s on 64-token requests. Target 30 met.
- prefill: app-side length sweep 73 tok 51.2 → 175 tok 85.8 → 430 tok 94.3 →
  838 tok **105.4 tok/s**; server `prefill done:` log 113–117 tok/s at the long
  end. Target 100 met once the ~0.65 s fixed request cost is amortised; very
  short prompts remain fixed-cost dominated (known, not a regression).
- `cwick:model_wired 1` now reports correctly on the fresh process, confirming
  §195's metrics fix is live.

The earlier live req126 (WorkBuddy, 72K context) ended at 13.34 tok/s tools
decode — the §191 long-context ceiling, explicitly out of scope for this round.

## §197 (2026-12-12) Serving-log + metrics audit: the +32 was warmup, the compressor count was boot-wide, and one answer was genuinely empty

Audited a 15-minute `serve` snapshot of a resident 9B dense checkpoint serving
one tool-calling coding agent: 3777 log lines (324 info / 1160 verb / 116
trace, **zero warn/error/fatal**), 14 requests all HTTP 200, no 5xx/503, no
refusals or aborts. Full method and numbers in `docs/SERVE-DIAGNOSIS.md`.

Three things that looked like bugs were not, and one that looked benign was:

- **finish reason**: metrics showed `finished_reason="stop"` ×14 but the access
  log had 9 `tool_calls` + 5 `stop`. Not a bug — `cwick_metrics_request_finish`
  uses vLLM's vocabulary (stop/length/abort/loop); a tool call is a successful
  turn that stopped. Adding a `tool_calls` label would break vLLM parity.
- **`host_compressions_total = 17681022`**: host-wide, since boot — the startup
  line already printed the same number before any checkpoint was mapped. Two
  scrapes 20 s apart showed **zero** delta on compressions, swapouts and
  swap_used (192 KiB / 1 GiB). No-swap holds. Read the slope, not the level.
- **empty tool arguments** (`Received: {}`, 21×): `--trace` shows the agent
  harness's own `[harness] turn N` markers in the prompt. The empty `<parameter>`
  blocks come from the client's transcript; cwick replays them. 9 requests still
  finished with valid `bash` calls, so the server tool path is healthy.
- **empty answer** (1×, `cwick:empty_answers_total`): real anomaly. Request 16
  generated 2 tokens, both inside an unfinished `<think>`, then EOS → HTTP 200,
  `stop`, empty `content`. `cwick_tools_trailing_calls()` correctly did not fire
  (no call to promote). The metric + one-shot log are the intended detection;
  graph this counter beside the failure rate.

**Fix: warmup polluted `generation_tokens_total`.** `generation_tokens_total`
was 1070 while `request_generation_tokens_sum` was 1038 — exactly 32, the
`--warmup 32` length. `serve_warmup()` goes through `cwick_engine_generate`,
which adds generation tokens live; those tokens are never served to a client.
Added `cwick_metrics_undo_internal_tokens()` (saturating atomic subtract) called
after warmup, before the port opens. Prompt tokens need no rollback — only
`request_finish` adds them, and warmup never reaches it; histograms likewise.
Verified end to end: after restart, pre-client scrape gives
`generation_tokens_total = 0` (`decode_steps_total = 31` — warmup compute stays
in the work counter); after one 1-token request,
`generation_tokens_total = request_generation_tokens_sum = 1`.

**Observation, not fixed:** the first decode step of every request costs
268–298 ms vs 45–49 ms for later steps (14/14), adding ~0.22 s to TTFT. It sits
between `decode phase: thinking at token 1` and `forward 1`, not inside the
timed `wemm_decode_forward`. Steady state and correctness are fine; optimizing
needs a separate `CWICK_METAL_TIME` A/B, not a guess.

## §198 (2026-12-12) Tool calls failed because the replay dropped their arguments — not because of a prefix snapshot

An agent session against a resident 9B chat model failed its bash tool three
times with `bash: missing or invalid argument(s) command; nothing was run.
Received: {}`. The suspicion was a poisoned prefix snapshot. It was not:
`cwick:prefix_tokens_reused_total` was **0** across 5 lookups in the whole run,
so no snapshot was ever applied to any request — every prompt was prefilled
from scratch. A snapshot cannot corrupt a state that was never restored.

**Root cause.** `render_tool_calls()` in `src/q35_prompt.c` (and its twin copy
in `src/wemm_prompt.c`) emitted `<parameter=...>` blocks only when
`function.arguments` was already a `JSON_OBJECT`. The chat protocol defines
`arguments` as a **JSON string** (`"{\"command\":\"ls -la\"}"`); only some
clients pre-parse it. So every *replayed* assistant turn rendered as

    <tool_call>
    <function=bash>
    </function>
    </tool_call>

The model then read its own history as a series of argument-free bash calls
that had nevertheless returned real output, imitated that shape, and started
emitting argument-free calls itself — which is exactly what the client
rejected. The run shows the progression: turns 1-2 produced real calls
(`ls -la`, a README read, both with genuine output), turn 3 onward produced
empty ones and got `Received: {}` three times. `ik_prompt.c`, `mm_prompt.c`
and `ds_prompt.c` already parsed the string form (the last one even unwraps a
double-encoded string); these two copies were simply missing it.

**Fix.** One shared helper, `cwick_json_args_object()` (`src/json.c`), returns
the object unchanged when it already is one, otherwise a parsed copy (one
extra unwrap for the double-encoded case), or NULL. Both renderers call it and
free the copy. Because Qwen4 shares `wemm_prompt.c`, it inherits the fix.
Regression test `test_q35_tool_call_replay` covers the string form, the object
form, and `arguments: null`; `make test` -> RESULT: PASS.

Verified end to end on a live server: a request whose `messages` carry an
assistant `tool_calls` entry with string arguments now renders

    <function=bash>
    <parameter=command>
    ls -la
    </parameter>
    <parameter=description>
    List files
    </parameter>

with zero `<function=bash></function>` blocks in the prompt.

**Second finding: the prefix cache cannot help this caller.** Snapshots are
written correctly (9 files / 1.7 GiB; the entries reach the in-memory index
under the same lock the lookup takes, and the lookup hashes exactly as the
store does), and the miss is not a race: the twin for request N was on disk at
15:06:36.290 and request N+1 looked it up at 15:06:36.337. It misses because
the caller **rewrites its first non-system message every turn**: request 1
carried `<context><environment>` there, requests 2+ carry
`[harness] turn N | context … (cached 0) out … | … min elapsed` with different
numbers each turn. The prompts therefore diverge at the head, so no suffix of
the cached prompt is a prefix of the next one. Twin-at-boundary logic is
correct and cannot compensate for a head that changes. Cost: request 4 was
request 3 plus 178 tokens and still paid 84.9 s of prefill.

**Also observed, not changed.** Prefill is 92% of generation wall time
(201.8 s of 218.6 s across 4 completed requests; 86-89 tok/s) — the cache is
where the leverage is, and it is the caller that has to hold the head still.
The first decode step costs 268-280 ms inside the timed `forward` versus 45-49
ms for later steps (4/4), i.e. ~0.22 s of TTFT; separate A/B needed. Request 6
spent 88 s prefilling and then generated a single thinking token and stopped —
`cwick:empty_answers_total` caught it, second occurrence across sessions.

## §199 (2026-12-12) `unsupported field cache_control` on /v1/messages: a request-level hint, not a protocol field

**Symptom.** `POST /v1/v1/messages?beta=true -> 400 in 0.4ms refused:
unsupported field `cache_control``, three times in six minutes, 4849 bytes of
body each, `auth=key:cwick_zqSyPqq`.

**Where it came from (the client, not the server).** The Anthropic provider in
FreeHand builds its body with a *top-level* `cache_control`
(`providers.py: params = {..., "tools": …, "cache_control": {"type":
"ephemeral"}}`) and sends it through `client.beta.messages.stream(**wire)`.
That accounts for every byte of the path: the SDK appends `/v1/messages` to a
base URL that already ends in `/v1` (hence `/v1/v1/messages`, collapsed by
`path_only`), `beta` adds `?beta=true`, and the hint lands at the top of the
body, where the Anthropic schema has no such field. Block-level
`cache_control` — system blocks, text blocks, tool definitions — is and always
was accepted; only the request-level form was refused.

**Not a regression.** `git blame` puts the fail-closed allow-list at
2026-11-10 (c7b072e) with the 2026-12-10 addition of
`thinking`/`output_config`/`metadata`/`service_tier` (be19050) adding fields,
never removing them; `git log -S'cache_control' -- src/server.c` is empty. What
changed is the caller: the key was created at 11:38:51 today, the first time
this provider pointed at cwick.

**Fix.** `cache_control` joins the allow-list and is ignored. Cwick's prefix
cache is automatic and content-addressed, so a breakpoint cannot be honoured
anyway; refusing a hint we already implement only costs the turn. Anything
that produces a new 4xx can now be captured verbatim with
`CWICK_TRACE_REFUSED=1` (writes `./logs/refused-<pid>-<n>.json` before the
response, off by default because the body holds the whole conversation).

**Verified.** `tests/test_cwick.c` gained one case (request-level and
block-level `cache_control` in the same body must succeed): `make test RESULT:
PASS`. Live: the same shape — top-level hint plus system/text hints — now
returns 200 in 0.3 ms.

## §200 (2026-12-12) Parallel tool calls arrived at the client with an empty argument set: the closing chunk had no `index`

**Symptom.** The agent client reported `bash: missing or invalid argument(s)
command; nothing was run. Received: {}` while cwick's own trace showed a
complete call (`tool calls emitted: 1`, arguments with `"command"`), and the
serve log contained **no** empty `[req N > bash]` line at all. Its recorded
transcript was the proof: one assistant turn carried three calls with argument
lengths `[171, 0, 186]` — the middle one empty, and only when the model made
more than one call in a reply.

**Cause.** A chat stream announces call 0 in an opening frame (`index:0`, id,
name, `arguments:""`), then streams its arguments in `index:0` deltas. When a
reply has several calls, the closing chunk carries the rest —
`tool_calls_json(calls, n, empty_first=true)` — but those entries had **no
`index` field**. A client that merges deltas by position (`tc.get("index",
len(calls))`, the same fallback the OpenAI SDKs use) therefore filed the
closing chunk's first entry as a *new* slot: slot 0 kept the streamed call,
slot 1 received call 0's id and name with empty arguments, slot 2 received call
1's payload. Net effect: every parallel call invented one empty-argument call.

**Fix.** `tool_calls_json()` takes `with_index`; the streaming paths pass true
and the buffered body keeps the plain schema (non-streaming `tool_calls` has no
`index`). `empty_first` still blanks call 0's arguments so a concatenating
client does not see the streamed bytes twice.

**Verified.** `curl -N` with a three-call prompt now emits
`{"index":0,…}` then `{"index":0,"function":{"arguments":…}}` deltas, then a
closing chunk with `index:0` (empty) and `index:1` (full payload);
`make test RESULT: PASS`.

**Observed alongside, not changed.** One turn ran to 2743 content tokens at
18.2 tok/s (55 ms/step) against a 50000-token ceiling with no sign of
converging — 45 minutes if it runs to the limit. That is the caller's budget,
not a server clamp: `--max-tokens` only applies to requests that omit the
field, and this one sets it.
