# Decode performance: where the 0.72 s step goes

<p align="center"><a href="PERF.md">English</a> · <a href="PERF.zh-CN.md">简体中文</a></p>

Everything here was measured on the reference machine — M3 Max, 16 cores (12
performance), 128 GiB unified memory — with the full GLM-5.3-flash checkpoint
(45 layers, 288 routed experts, top-8, FP8-E4M3 on disk), `--backend metal`,
`--context 131072`. Numbers are for **one decode step** (a single token), taken
from `CWICK_PROFILE=1`, which prints a phase breakdown at the end of each
request.

Two numbers decide everything:

- **the complete routed-expert bank is 290.32 GiB** — 42 sparse layers x 288
  experts x 3 matrices x 8.0 MiB — and it does not fit in the 80% budget
  (102.40 GiB) no matter how the plan is cut;
- **one decode step touches 8.06 GiB of it** (42 x 8 experts x 3 x 8 MiB).
  That is the whole cost of a step: everything else is a rounding error.

## The measurements

| condition | ms/step | tok/s | stream | gemv | attn |
|---|---|---|---|---|---|
| Metal backend, experts resident (10-token reply) | **275** | **3.63** | 4.9 | 120 | 117 |
| Metal backend, 265-token prompt, 80 steps, 83 GiB cache (2026-10-20) | **590** | **1.69** | 271.6 | 151.1 | 134.4 |
| same + `CWICK_PREFETCH=1` (2026-10-20, QoS fix in) | **2111** | **0.47** | 490.8 | 712.3 | 284.2 |
| Metal backend, 265-token prompt, 79 steps, 83 GiB cache (2026-10-19) | 714 | 1.40 | 362 | 177 | 142 |
| Metal backend, same, 64 GiB cache | 798 | 1.25 | 462 | 208 | 151 |
| CPU backend (`--backend cpu`), cold | 1195 | 0.84 | 711 | 291 | 136 |
| Metal backend + `CWICK_PREFETCH=1` (2026-10-19, before QoS fix) | **1873** | **0.53** | — | — | — |

The 714 and 590 rows are the same configuration on different days: machine
state (thermals, other load) moves the step by ~20%. Treat 590 as the current
honest baseline and 714 as the worst case.

Four things fall out of that table.

1. **The runtime reaches 3.6 tok/s** when the experts a reply needs are in RAM: a
   step is 275 ms, and at that point neither the arithmetic, the attention nor the
   HTTP layer is the limit — the storage path is, as soon as a request has to stream.
2. **`--backend metal` is doing real work.** The expert GEMVs drop from 291 ms
   to 120 ms per step on the GPU (2.4x). The batch is accepted zero-copy for
   arena- and mapping-backed blobs, so there is no 8 MiB memcpy per matrix.
3. **The prefetch is a trap, and the QoS fix did not rescue it.** The 80-step
   A/B above is the verdict: `CWICK_PREFETCH=1` went 714 -> 1873 ms before the
   `QOS_CLASS_BACKGROUND` change and 590 -> 2111 ms after it. The prefetch arm
   reads 2.7x the bytes (647.6 vs 236.8 GiB, 95396 vs 30315 reads) for *zero*
   hit-rate gain (68.6% vs 68.5%), its demand-side pread/dispatch counters go
   to zero, and the MoE phase explodes (151 -> 712 ms) from cache/arena
   thrash. It stays opt-in, default off.

   The cause was always cores, not bytes: the demand path reads a whole layer
   with a twelve-worker fork-join (`moe.c:348-367`), a fork-join GEMV is paced
   by its slowest participant, and a prefetch thread at the default QoS
   preempts those workers mid-kernel — so the layer ends up slower than if the
   read had never been issued. The demand readers cannot be raised any
   further (they are pool workers inside a fork-join whose GEMVs already run
   `USER_INITIATED`), so `pf_reader` instead drops the *speculative* thread to
   `QOS_CLASS_BACKGROUND` (`stream.c:1110-1129`) — the one class the scheduler
   will not let preempt `USER_INITIATED` work.
   The A/B says the mechanism was not the problem; the speculative *bytes*
   were.

## Why streaming costs 362 ms and not 20 ms

At 83 GiB the cache holds ~10 600 of the 36 288 blobs (29%). Zipfian routing
rescues most of the rest: measured hits cover ~76% of the reads, so a step
streams ~1.9 GiB. 1.9 GiB / 362 ms = **5.4 GiB/s**, which is this SSD's
sustained read rate for 8 MiB random extents. The phase is at the hardware
limit, not at a software limit:

- `pread`, summed over the 12 reader threads, is 1572 ms/step; divided by 12
  that is 131 ms, but the fork-join wall is 359 ms. The gap is imbalance — one
  slow read per wave sets the wall — not idle threads.
- Slot reservation is 0.7 ms/step and cache probing 0.01 ms/step: the cache
  itself is not the problem.
- The OS page cache cannot help: expert fds are opened `F_NOCACHE` so that
  streamed bytes never evict the wired expert arena.

So the storage path is a bandwidth wall. Raising the cache from 64 to 83 GiB
buys 10% (798 -> 714 ms) and puts the footprint at 102.04 of the 102.40 GiB
ceiling, which is why the default stays at 64 GiB.

## The 714 ms row is a *warm* number — short replies pay a cold tax

The 79-step run above had time to warm the cache: by its end the hit rate was
~76% and only ~1.9 GiB/step was streamed. A 10-token reply measured on
2026-10-20 with the same 265-token prompt, same 83 GiB cache, same backend:

| | 10 steps (cold) | 79 steps (warm) |
|---|---|---|
| total | **979 ms/step** | 714 ms/step |
| stream | 614.5 | 362 |
| gemv | 208.7 | 177 |
| attn | 155.5 | 142 |
| hit rate | **17.3%** (4416/21153, prefill included) | ~76% |
| streamed | 165.26 GiB over the whole run | ~1.9 GiB/step |

Two consequences for the server:

1. **The first requests after a restart are ~37% slower per step** than the
   steady state, because the expert cache fills as requests route. The
   request-level `cache=` field in the summary line is the number to watch.
2. Cold steps also pay a one-off `alloc` cost the warm profile never shows:
   `shmem_alloc` was 189 ms/step (arena grows 21 times, `arena hot LIFO: 0
   hits / 4656 misses`). It disappears once the arena is at size.

Mitigation implemented 2026-10-20: `--warmup N` (alias `CWICK_WARMUP=N`) runs
one silent N-token generation on a throwaway prompt *before* the port opens
(`serve + serve_warmup` in `main.c`). It uses the CLI generation path, so it
never touches the prefix cache, and a failure is logged and ignored. The
generated text is discarded without decoding.

Measured 2026-10-20 (`tools/warm-ab.sh`, 253-token prompt, 10 generated
tokens, same machine, 83 GiB cache; identical output text both arms, so the
cache changes speed only):

| first request | decode ms/step | decode tok/s | hit rate | prefill wall |
|---|---|---|---|---|
| cold serve | 1304 | 0.77 | 13.2% | 96.9 s |
| `--warmup 32` | **939 (-28%)** | **1.07** | **39.6%** | 98.9 s |

The warmup itself cost 74.8 s for 32 tokens (1113 ms/step) — that *is* the
cold tax being moved off the first client request. Note prefill dominates a
253-token request (97 of 108 s end to end), so the win shows up in the decode
phase; short prompts and prefix-cache-hit prefill move the balance toward
decode, where warmup helps most. At 32 tokens the hit rate only reached 39.5%;
a longer warmup (64-128) buys more cache but pays proportionally more front
cost, and the expert set a prompt activates is prompt-specific anyway — the
durable fix for the steady state is hit-rate governance (below).

## Why prefill runs the MoE on the CPU

`batch windows: metal 0, ->cpu 190` in the profile is not a bug. Prefill
windows fetch into malloc'd staging blobs (the arena once turned a 43 s
prefill into one that never finished, `expert_view_into` in `moe.c`), and the
Metal batch only adopts no-copy arena/cache views, so prefill groups take the
CPU fork-join path by design. Forcing it (`CWICK_PREFILL_METAL=1`) was
measured: the batch wins 23% of the compute but makes the SSD about twice as
slow, which loses overall (`tensor.c:611-614`). Decode is unaffected — its
views are arena-backed by construction (`CWICK_GROUP_METAL`, default on).

## What would actually reach 3 tok/s while streaming

**MXFP4 expert packs are off the table** (decided 2026-10-20): halving the
expert bytes would take stream 271.6 -> ~140 and gemv 151 -> ~75 ms, i.e. the
projected 413 ms row below, but it costs a 290 GiB one-time repack and 4-bit
weights that are not bit-exact. See `docs/DECISIONS.md` §2 for the packing
contract that was worked out before the decision, in case it is revisited.

Without touching the bytes, the levers that remain, each measured or
measurable and none of them lossy:

| lever | expected | status |
|---|---|---|
| KDA fa/b/ga projections into the q/k/v GPU batch | -2.3 ms attn (moves work, does not remove it) | **done, measured** |
| o_proj per layer onto the GPU (batching across the recurrence boundary) | -20..-25 ms | blocked: it depends on the recurrence output, so it cannot share the q/k/v batch; a solo command buffer costs as much as the CPU pool |
| expert hit rate 68.5% -> 82% (cache grooming, evict tuning) | -115 ms stream | next |
| `--warmup N` pre-generation at serve start (default off) | first request -37% | **implemented 2026-10-20**, measured with `tools/warm-ab.sh` |
| GPU kernel clock/occupancy work | unknown | gemv 151 ms = 8.06 GiB/step = 45 GB/s, 8x under the unified-memory ceiling — the largest unmeasured candidate |

Order of work, by measured payoff:

1. **Hit-rate治理** (cache at the 80% ceiling, evict policy): -115 ms.
2. **`--warmup`**: removes the cold tax on early requests.
3. **GPU kernel profiling**: the gemv phase is 8x off the bandwidth ceiling;
   unlike everything else here, the headroom is arithmetic, not bytes.

Nothing here prunes the model, skips an expert, or reduces top-k: the router
still picks 8 of 288 per token and every one of them is applied. The honest
ceiling without MXFP4, from the 590 ms baseline: fusion + hit-rate + warmup
together land around 2.2 tok/s steady state; 3.0 tok/s needs the GPU kernel
work to pay off as well.

## Reproducing

```sh
CWICK_PROFILE=1 ./cwick serve --root ./zai-org/GLM-5.3-Flash --backend metal \
    --context 131072 --verbose --trace
# then, at the end of every request, the phases above are printed once
```

The request-level summary line is the one to watch in production:

```
prompt=265 gen=80 prefill=…/…tok/s decode=…ms/79 steps X tok/s cache=63.5%(…) streamed=…
```

`cache=` is the expert hit rate; `streamed=` is what the SSD produced. When
`X` falls below 1, `cache=` is the number to look at first.

## 2026-10-25: the step after the GPU batch stopped serialising

Same machine, same checkpoint, same `--backend metal --context 131072`,
26-token prompt, 60 decode tokens, `CWICK_PROFILE=1`. The 590 ms row above is
from 2026-10-20; this is today's build measured twice, before and after one
change.

| | ms/step | tok/s | stream | gemv | attn | rest |
|---|---|---|---|---|---|---|
| before | 727.8 | 1.374 | 390.2 | 170.6 | 132.7 | 34.3 |
| after | **663.0** | **1.508** | 379.3 | **126.4** | 124.2 | 33.2 |

The change is one function, `cwick_concurrent_encoder` in `metal_objc.m`.
Compute dispatches inside one `MTLCommandBuffer` are **serialised by
default** — dispatch *i+1* does not start until *i* retires — and both GPU
batches here consist of independent GEMVs writing disjoint output slabs, so
the default was costing exactly the overlap the batch exists to create.
`computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent` fixes it.
The generated text is byte-identical to the serial build (same md5), which is
the expected result: dispatch order was never part of the arithmetic.

A third run of the same build measured 682.4 ms/step (gemv 108.4, stream
409.2), so read the "after" row above as 1.47-1.51 tok/s rather than a
constant: the `stream` phase moves by 8% between runs on this drive while
`gemv` is stable to about the same. Everything below is a same-run comparison
for that reason.

Same run through the server (`sh ./start.sh glm-5.3-flash`, streaming, 200
generated tokens, three requests): decode **1.517 / 1.556 / 1.507 tok/s**,
end to end 1.31 tok/s. So the CLI number carries to the API path unchanged.

### What the GPU is actually limited by

`CWICK_METAL_BATCH_TIME=1` splits each wave into encode / commit+wait / GPU
time. A decode layer is two waves, 18 dispatches (eight experts' gate+up, the
shared expert's gate+up) and 9 (eight down, one shared down):

| kernel | GPU time, wave 1 | bytes | rate |
|---|---|---|---|
| v3 (threadgroup LUT), serial dispatch | 2.07 ms/layer | 192 MiB | 45 GB/s |
| v3, concurrent dispatch | 1.27 ms | 144 MiB | **118 GB/s** |
| v3d (same loads, `int`→`float` instead of a LUT) | 0.67 ms | 144 MiB | **227 GB/s** |

The third row is the interesting one, and it is easy to over-read. `v3d` is
the diagnostic twin of `v3` — identical loads, identical accumulator shape,
the only difference is that it reads no table — and it is **1.9x faster**. The
tempting conclusion is that the 256-entry `threadgroup` LUT is costing 1.9x
and should be replaced by arithmetic. That conclusion is wrong, and the next
section is the experiment that shows why: `v3d` replaces the decode with
*nothing*, so its 0.67 ms is the price of the loads alone and not a target any
correct kernel can reach. A real decode — arithmetic or table — is what puts
the kernel at ~110 GB/s.

### Decoding the byte is the floor, not the table

The obvious suspect for the remaining gap is the LUT's bank conflicts: 32
lanes index a 256-entry table with 32 unrelated bytes. So `v4` keeps v3's
slicing (8 output rows x 8 k-slices, 256 threadgroups) and swaps the table for
`cwick_fp8_v2`, a bit-exact branchless E4M3 decode built from shifts, one add
and one select — and extends the sliced shape to `k = 2048` so the down
projections get it too, which v3 cannot do. `CWICK_FP8_KERNEL=v3|v4`, same
prompt, 39 decode steps each:

| wave | dispatches | bytes | v3 (LUT) | v4 (arithmetic) |
|---|---|---|---|---|
| gate + up | 18 | 144 MiB | **1.396 ms** = 103 GB/s | 1.657 ms = 87 GB/s |
| down | 9 | 72 MiB | **0.799 ms** = 90 GB/s | 0.851 ms = 85 GB/s |

`gemv` goes 119.8 -> 151.4 ms/step; v4 is slower on both waves. A bit-exact
decode is ~13 integer ops per byte, and on this GPU a shared-memory gather
with a ~4-way bank conflict is simply cheaper than that. So:

- ~110 GB/s is where a *correct* fp8 GEMV lands here, and it is a decode
  bound, not a transport bound;
- 227 GB/s is what the transport does when nothing decodes the bytes;
- the 1.9x is therefore **not** available, and the item was removed from the
  work list below rather than left as an invitation.

`v4` stays compiled and tested behind the env var so the comparison is one
command to repeat instead of a rewrite. The negative result is the artifact.

### Why the expert cache has no headroom left

The obvious lever is the hit rate: a decode step touches 42 layers x 8 experts
x 3 matrices x 8 MiB = **8.06 GiB**, and at 50% every byte above the hit rate
is an SSD byte. `CWICK_EXPERT_DUMP` writes the routing trace, and replaying it
gives the bound any policy is playing against — the hit rate of a cache that
holds each layer's *most frequently routed* experts, i.e. the limit a perfect
frequency policy converges to:

| experts/layer | cache | oracle hit | SSD GiB/step |
|---|---|---|---|
| 16 | 15.8 GiB | 48.1% | 4.18 |
| 32 | 31.5 GiB | 65.3% | 2.80 |
| 64 | 63.0 GiB | 82.8% | 1.38 |
| 128 | 126.0 GiB | 96.3% | 0.30 |

Against that bound, an online power-of-K LFU replaying the same trace reaches
**58.4% at 31.5 GiB and 74.1% at 85 GiB**; raising the victim sample from 32
to 1024 slots moves it by 0.2 points, so the gap to the oracle is the cost of
*learning* the distribution, not of picking the victim. The build measures
50.2%, and the 8 points between that and 58.4% are prefill's one-shot experts
plus the half of the table that the open-addressed layout leaves empty.

**Measured, not assumed:** the cache size itself is a wash. Same prompt, 40
steps, `CWICK_EXPERT_CACHE_GIB` swept:

| cache | wall | stream | gemv | alloc (fill) | hit | SSD/step |
|---|---|---|---|---|---|---|
| 32 GiB | 727.8 | 390.2 | 170.6 | 36.5 | 50.4% | 3.29 GiB |
| 64 GiB | 774.5 | 413.4 | 191.0 | 88.6 | 56.5% | 2.37 GiB |
| 85 GiB | 786.4 | 424.1 | 197.4 | 107.3 | 57.3% | 2.29 GiB |

Bytes fall 30% and the phase gets *slower*: with fewer reads outstanding the
drive delivers 7.3 GiB/s instead of 9.3, which gives back what the hit rate
bought. The `alloc` column is the one-time cost of filling N slots (4095 for
32 GiB, 10675 for 85 GiB, ~0.52 ms each) and is why a short run flatters the
small cache. Subtracting it, all three land within 13 ms of each other.
(`alloc` is already inside `stream` in the profile — it is reported as
"of stream: slot reservation" — so it must not be added on top of it.)

### What `attn` is made of, and why it will not shrink

The phases add up as `total = stream + gemv + attn + rest`, which is the
invariant to hold when projecting: 390.2 + 170.6 + 132.7 + 34.3 = 727.8 for
the "before" row above. `attn` is 17-18% of a step and is **not** part of the
fp8 expert work, so it does not move when the LUT goes away. Same machine,
12-token prompt, 40 steps, split into its six parts:

| part | ms/step | share | what it is |
|---|---|---|---|
| kda_proj | 57.5 | 43% | q/k/v of the 34 KDA layers, already one bf16 GPU batch |
| mla_all | 32.5 | 24% | the 11 sparse-attention layers, end to end |
| kda_tail | 24.5 | 18% | gated RMSNorm + o_proj, another bf16 GPU batch |
| kda_rec | 9.4 | 7% | the KDA recurrence itself, CPU |
| kda_gate | 4.5 | 3% | f_a/f_b/b, decay and beta |
| kda_conv | 3.3 | 2% | short conv + sigmoid + L2 |

That run measured a cold 46.5% hit rate and 768.5 ms/step, so read the
*shares*, not the absolute milliseconds; scale by 0.86 to compare against the
663 ms row. The six parts sum to 131.6 of the 133.3 ms the profile reports
(the last 1.7 ms is timer overhead, spread over 45 layers). The point is the
composition: `kda_proj` + `kda_tail` are 82 ms of bf16 GEMV through the same
batch the fp8 experts use, and they run at ~125 GB/s with no decode at all —
they are a byte-widening shift, not a table lookup or a bit scramble. So
~110-125 GB/s is what this GPU does with a near-ideal GEMV feed, and `attn`
will not shrink along with anything that happens to the fp8 kernel.

### The arithmetic of a resident step

The cleanest way to see the wall is to ask what a step costs when the SSD is
taken out of it entirely — an expert cache large enough to hold all 290.32 GiB,
which no part of this machine can be. Every expert byte then comes from unified
memory, `stream` goes to zero, and the step is the two GPU phases plus the glue:

    126 (gemv) + 124 (attn) + 33 (rest) = 283 ms/step = 3.5 tok/s

That is the floor with **infinite memory**. So the rate is not a memory-sizing
problem, a cache-policy problem, or a tuning problem: on this GPU, with this
decode, the compute alone sets it, and no amount of RAM changes that.

The one experiment that could have moved that floor was the fp8 LUT, and it was
run and lost — `gemv` stays at 126, not 66. Had it worked, the resident step
would be 223 ms (4.5 tok/s) and the SSD would get 27 ms of the step, i.e.
0.25 GiB/step, i.e. a 97% hit rate = 281 GiB pinned on a 128 GB machine. Both
branches end in the same place — bytes per step set the rate — one of them just
ends closer.

Per decode step the model moves ~18.5 GiB of weights: 8.06 GiB of routed
experts plus ~10.4 GiB of KDA/MLA projections and shared experts, which are
resident by definition. A 250 ms step would mean moving that at 74 GB/s
aggregate, against an SSD at ~9.3 GiB/s and unified memory at ~227 GB/s:

| variant | SSD/step | stream | gemv | attn | rest | total | tok/s |
|---|---|---|---|---|---|---|---|
| before the concurrent encoder (measured) | 3.29 | 390 | 171 | 133 | 34 | 728 | 1.37 |
| today, 32 GiB (measured) | 3.29 | 379 | 126 | 124 | 33 | 663 | 1.51 |
| 85 GiB cache, 57% hit (measured, pre-concurrency build) | 2.29 | 424 | 197 | 132 | 33 | 786 | 1.27 |
| 85 GiB cache, concurrency + a gemv that does not grow | 2.29 | 424 | 126 | 132 | 33 | 715 | 1.40 |
| 88% hit, ~87 GiB pinned (does not fit, projected) | 0.97 | ~150 | 126 | 132 | 33 | 441 | 2.27 |
| every expert resident (impossible; the floor above) | 0 | 0 | 126 | 124 | 33 | 283 | 3.5 |

Row three is the surprise, and it is measured: raising the cache to 85 GiB buys
30% fewer bytes and *loses* wall clock. `stream` goes 379 -> 424 because the
queue gets shallower, and `gemv` goes 171 -> 197 **within that same sweep**, as
85 GiB of pinned expert pages crowd the GPU's working set. Row four gives that
row every benefit of the doubt — concurrency, and a `gemv` that does not grow
at all — and it still only ties today. Enlarging the cache is not a lever here;
it is a memory-pressure experiment.

Row five is the best a cache that does not fit could do: 2.27 tok/s. So the
honest spread is 1.5 today, ~2.3 from a cache that would leave nothing for the
KV cache, the arenas or the OS, and 3.5 if the expert bank were resident — which
is the machine's entire reason for existing as a streaming design.

### What MTP actually buys, measured

The speculative idea is seductive and the arithmetic kills most of it. A
2-token batch runs the MoE over the **union** of the two tokens' routing, not
over 8 experts twice, so the "one weight read, two tokens" framing holds only
if the union is near 8. It is not. Replaying `CWICK_EXPERT_DUMP` over 79 steps
and 3276 (layer, step-pair) samples:

| | experts |
|---|---|
| one token | 8.00 |
| union of two adjacent tokens | **13.03** |
| expert bytes per token, 2-token batch vs 1-token | **0.815x** |

So the second token costs 0.63x of a step's expert bytes instead of 1.0x. It
is a real saving and an 18.5% one, not 50%. That fixes the ceiling:

    step(1 token)  = 663 ms
    step(2 tokens) ~ stream 379*1.63 + gemv 126*1.63 + attn 136 + rest 40
                   ~ 999 ms
    oracle drafter (accept 1.0):  999/2     = 500 ms/token  -> 2.0 tok/s (+33%)
    measured acceptance 0.586:    999/1.586 = 630 ms/token  -> 1.59 tok/s (+5%)

**+33% is the ceiling on this model even with a perfect drafter**, because the
expert union — not the drafter — is what bounds it. Break-even is an
acceptance of 0.507, which is uncomfortably close to what the drafter actually
achieves.

The drafter itself is real. GLM-5.3-Flash ships `num_nextn_predict_layers=1`
as a complete forty-sixth block at `layers.45.*` — ominously complete: its own
288-expert bank, its own MLA attention, its own DSA indexer — plus the three
tensors that make it an MTP head (`enorm`, `hnorm`, `eh_proj`) and
`shared_head.norm`. Driving it is one fusion plus one DSA block:

    h'    = eh_proj([ enorm(emb(t+1)) , hnorm(h_t) ])
    draft = lm_head( shared_head.norm( DSA-block(h') ) )

and scored against the token the model really emits next, on greedy decoding,
30 tokens: **17/29 accepted = 58.6%**. The concatenation order is not
documented anywhere in the checkpoint; `CWICK_MTP_SWAP=1` inverts it and
measures **0/29**, which is what makes 58.6% a result rather than a
coincidence — the block is demonstrably being driven the way it was trained.

Two things are still missing before any of that turns into tokens:

- **The verify pass.** `forward_prefill_mhc` returns only the last position's
  logits and advances `pos` unconditionally. Speculation needs both positions
  (position 1 decides the draft, position 2 is the free token) and a `pos`
  the caller commits. That is a second forward entry point, not a flag.
- **A KDA rewind.** The 34 linear-attention layers fold the sequence into a
  136 MiB DeltaNet accumulator plus a 9 MiB conv window. Neither can be
  unwound — the conv window has already discarded the input it would need —
  so a rejected draft requires snapshotting ~145 MiB before the verify and
  restoring it on a miss. That is ~3 ms against a 999 ms step, so it is
  affordable; it is just not free, and it is the one place where a mistake
  corrupts output silently instead of slowing it down.

Given +5% at the measured acceptance rate and a +33% ceiling that needs a
near-perfect drafter, this item is worth finishing only if the drafter can be
pushed past ~0.75. The two candidates for that are back-filling the MTP
block's KV over the prompt (it currently attends over zeros there — h_t
carries the context, which is why it works at all) and sampling the draft from
the request's own distribution instead of taking its argmax.

The honest order of work from here:

1. **Overlap the expert fetch with the layer's own GEMV.** They are strictly
   serial today (fetch 7.5 ms, then 3.0 ms of GPU). Splitting the fetch into
   gate+up then down and committing wave one before the down reads would hide
   about a third of the read time, ~-55 ms.
2. **Batch a second token onto the same weight read.** Measured, and smaller
   than it sounds — see "What MTP actually buys" below. The drafter works
   (58.6% accepted on greedy), but a 2-token batch costs 1.63x the expert
   bytes, so the realised gain is ~5% and the ceiling even with an oracle
   drafter is +33%. The verify loop is not implemented; the draft and its
   scoring are (`CWICK_MTP=1`).

There used to be a third item here — "fp8 decode without the LUT gather",
priced at ~-60 ms off a v3d measurement that ran the same wave with no decode
at all. It was implemented as `v4` and it loses; that section is the record.
The lesson worth keeping: a diagnostic twin that removes work entirely gives
an *upper bound*, and an upper bound is not a plan.

Neither item prunes an expert, skips a layer, or narrows a weight: the router
still picks 8 of 288 and all three matrices of each are applied.

## 2026-10-26: the prefix cache hit 0% and the reason was one token

A live `serve` session was audited from its access log and `/v1/metrics`:
four chat requests, one continuous conversation, and

```
vllm:prefix_cache_queries_total       4
vllm:prefix_cache_hits_total          0     → 0.0%
cwick:prefix_tokens_reused_total      0     → 0 of 751 prompt tokens
```

Not one `prefix cache hit` line in the log, and not one `load failed` either —
the lookup itself was returning 0. The cache was healthy on every other axis
(`pfxcache/` held 8 snapshots / 149 MiB against an 80 GiB budget, so nothing
was evicted), and the prefill it was failing to skip cost 260 s of the
session's 778 s.

### The off-by-one

Turn N's prompt ends with `履衅`: the server appends it so the model
starts reasoning. Turn N+1 of the same session does not resend it — the client
renders the assistant's turn as `履畔` followed by its content, so the two
prompts diverge at exactly this last token.

Measured by extracting both rendered prompts from the trace and comparing them
byte by byte: turn N was 674 characters / 262 tokens, turn N+1 was 973 / 405,
and they agreed on the first 667 characters. The divergence lands *inside* the
`履衅` token. So the prefix two consecutive turns actually share is

```
turn N's prompt            = 262 tokens
what they really share      = 261 tokens
snapshots the cache held   = {262, 551}
```

The lookup is exact-length (`pfx.c:383` compares `e->pos` against the sampled
position), so an entry one token too long is as useless as no entry at all.
The same thing happened on every other transition: 33→51 needed 32 and held
nothing; 51→262 needed 50 and held 704.

Two more things kept a shorter entry from existing:

* `CWICK_PFX_MIN_TOKENS` was 256, so the first turns of a session were never
  written at all.
* The mid-prefill checkpoints only fire once the prompt is chunked, i.e.
  `prompt_len >= 2 * pfx_block` (8192 tokens at the default 4096). Every
  prompt in this session was under 500, so there were no intermediate entries
  to fall back on.

### The fix

Capture a twin snapshot one token shorter, keyed on the same tokens minus the
last, alongside the full-length one. `cwick_engine_capture_prefix` already
accepts any position `<= eng->pos`, so this is one extra state pack (a
~11 MiB copy here) rather than a second prefill — and it is the same one-token
rollback the whole-prompt hit path already applies on load. `CWICK_PFX_MIN_TOKENS`
drops to 32: a 33-token turn costs 19 s of prefill on this checkpoint (the
expert-union read dominates, so the cost barely depends on token count) and its
snapshot is under a megabyte.

### A/B, same requests both arms

Three turns, `reasoning_effort=High`, `max_tokens=48`, history carrying a fixed
assistant turn so both arms issue byte-identical bodies:

| turn | prompt | replayed | prefill, cache off | prefill, cache on |
|---|---|---|---|---|
| 1 | 33 | — | 19.083 s | 19.354 s (cold) |
| 2 | 42 | 32 | 15.210 s | **4.407 s** |
| 3 | 50 | 41 | 19.279 s | **3.522 s** |
| | | | 53.572 s | **27.283 s** |

Hit rate 2/3 = 66.7%, 73 of 125 prompt tokens reused. Snapshot load is ~0.1 s
(the hit lands 102 ms and 117 ms after the request arrives, then the remaining
9–10 tokens are prefilled — the residual floor is what is left, not the cache).

Correctness: the three responses are byte-identical between the arms apart from
the `id`/`created` timestamps and the `usage.prompt_tokens_details.cached_tokens`
field the hit now reports. `content`, `reasoning_content` and `finish_reason`
all match, which is the real test — a replayed state that was one position off
would show up immediately as different text. `make test` PASS and the layer
oracle is 204 checks / 0 failure / worst rel 0.

The remaining miss is turn 1, which is correct: there is nothing to replay yet.

## 2026-10-26 (later): the thinking budget was never enforced on DeepSeek

An audit of the same `serve` session (log + `/v1/metrics`) found three problems.
One of them was burning the machine: a request had generated **16,568 thinking
tokens against a configured ceiling of 8192**, had been running 2 h 35 m, and
still had ~30 h to go at its degraded rate. This section is that one.

### What was wrong

`server.c` arms the ceiling unconditionally for any chat request whose
tokenizer gives both markers as single tokens, and logs it:

```
[req 179] thinking budget 8192 tokens (level=高, block already open)
```

The enforcement lives in `engine.c`'s decode loop (`eng->think_budget` is read
at 3708, the close tag is written at 3775-3822). DeepSeek does not use that
loop: `ds_engine.c` runs its own, and a search for `think` in that file returns
two comments about the *progress label* and nothing else. So the budget was set
on the engine, reported as armed, and never read by the code that decodes.

The loop guard did not save it either -- `finished_reason=loop` stayed 0 for the
whole run, because the model was not in a repetition attractor. It was genuinely
still thinking, which is the one failure mode a loop detector cannot see.

### The fix

Push the ceiling into the backend that has its own loop, the same way
`ctx.stop`, `ctx.tag`, `ctx.spec` and `decode_phase` already are:

- `ds_engine.h`: `ctx` gains `think_budget` / `think_open_id` / `think_close_id`
  / `think_open_at_start`.
- `engine.c`'s `cwick_engine_set_think_budget` copies all four into
  `eng->ds->ctx`, including on the disarm path.
- `ds_engine.c`'s decode loop gets the same L4 block the GLM loop has: clamp to
  `max_new - CWICK_THINK_RESERVE`, ask the pure `cwick_think_plan`, and on a
  non-NONE action write the marker(s) into the output *and* feed them through
  `ds_model_forward` in the same step, so the model that just wrote its own
  delimiter answers instead of continuing the thought. `think_open` /
  `think_closed` latch exactly as on the GLM side, and the result now reports
  `think_budget_hit` / `think_budget_applied`.

### A bug the first cut introduced, and the control run that caught it

`eng->ds` comes from `cwick_xmalloc` with **no memset**, so `ctx.think_budget`
was uninitialised. A control run with `CWICK_THINK_BUDGET` unset printed
`thinking budget: 0 tokens reached` -- a zeroed struct read as "close the think
block before the first token", which is precisely the trap `cwick_engine_new`'s
own comment warns about ("0 is a legal budget, so the disabled state has to be
an explicit -1"). `ds_engine_open` now initialises all four fields to the
disabled state. Worth noting the control run is what found it: the armed case
had already looked correct.

### Verification, real checkpoint, `--backend metal`

| case | expected | observed |
|---|---|---|
| no `CWICK_THINK_BUDGET` | silent | no budget line at all; `gen=60 finish=length` (the old behaviour) |
| `CWICK_THINK_BUDGET=32` | fire at 32 | `thinking budget: 32 tokens reached`, then `gen=60 finish=stop` |
| `CWICK_THINK_BUDGET=0` | close before token 1 | `0 tokens reached`, `gen=40 finish=length` |
| `CWICK_THINK_BUDGET=200`, `--max-new 40` | clamp to 20 | `200 tokens reached` is not what appears; `20 tokens reached` is |
| server, `reasoning_effort=High`, `max_tokens=48` | clamp 8192 to 24, fire, report | `8192 clamped to 24: 48 tokens of output leave no room to answer`, then `think=25 content=23 think_cap=24(hit)` |

`make test` PASS (the existing `test_think_budget` covers the GLM path; the DS
path has no synthetic fixture, so it is covered by the runs above, which is what
`cli_arm_think_budget` exists for -- "a second server would need another copy of
the weights").

The operator-visible payoff is that `think_cap=` is now a real number. Before,
`res.think_budget_applied` was 0 for every DeepSeek request, so the access log
printed `think_cap=0` -- indistinguishable from "no thinking requested" -- while
the request was actually running under an unenforced 8192.

## 2026-11-07: the two endpoints, end to end, one model per process

Two ways to use the same resident weights, measured back to back: a chat turn
(`POST /v1/chat/completions`) and a decision (`POST /v1/systemone`). The point is
to see where the wall clock goes in each, not to crown a model.

**Method.** Every checkpoint was started in its **own fresh process** -- no
`POST /v1/models/switch` was called anywhere in this table, so nothing here is
contaminated by an outgoing model's mappings or cache. Prefix cache off (so every
prefill is cold and comparable), `--backend metal`, `--context 32768` for all
three (the same KV budget; `start.sh`'s 500K default would give GLM and DS a
different memory plan), greedy sampling, one request each. Chat prompt is the
same paragraph used as the decision `state` plus "Summarize the paragraph."; the
decision is that state with one 8-option choice. Times are the server's own
histograms (`vllm:time_to_first_token_seconds`, `request_prefill_time_seconds`,
`request_decode_time_seconds`) read from `/metrics` around the request, so they
are the numbers an operator sees.

### Chat: prefill plus one step per output token

| checkpoint | load | prompt tok | TTFT | prefill | out | decode | decode | e2e | footprint |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniMax-M3.1-Flash | 18.3 s | 261 | 55.90 s | 4.67 tok/s | 48 | 31.41 s | 1.53 tok/s | 87.31 s | 22.13 GiB |
| DeepSeek-V4.1-Flash-1017 | 16.3 s | 108 | 50.31 s | 2.15 tok/s | 32 | 14.58 s | 2.19 tok/s | 64.89 s | 84.16 GiB |
| GLM-5.3-flash | 22.4 s | 93 | 56.09 s | 1.66 tok/s | 48 | 38.28 s | 1.25 tok/s | 94.38 s | 49.98 GiB |

### Decision: one prefill, no decode

| checkpoint | input tok | wall | prefill | footprint | answer |
|---|---:|---:|---:|---:|---|
| MiniMax-M3.1-Flash | 427 | 80.91 s | 5.28 tok/s | 22.13 GiB | replace-white 0.996 |
| DeepSeek-V4.1-Flash-1017 | 249 | 84.46 s | 2.95 tok/s | 84.16 GiB | replace-white 0.998 |
| GLM-5.3-flash | 259 | 106.59 s | 2.43 tok/s | 16.08 GiB | replace-white 0.999 |

**Load** is process start to the first answered `GET /v1/models`: engine map,
tokenizer, catalog. It is not part of either request.

### What the two tables say

**A decision costs exactly one prefill.** Its wall clock equals the chat turn's
TTFT for the same prompt, and it adds no second term: GLM 106.59 s is prefill of
259 tokens at 2.43 tok/s, not "generation that failed to stop". That is also why
the answer is identical across the three checkpoints (`replace-white`, 0.996 /
0.998 / 0.999): the readout does not depend on how fast the machine is.

**The same conversation is not the same number of prompt tokens.** The same two
messages encode to 93 tokens under GLM, 108 under DeepSeek and 261 under MiniMax:
the MiniMax template carries a system scaffold the other two do not. A decision
on the same state inherits that: 259 / 249 / 427 input tokens. MiniMax still
finishes first because its prefill rate is roughly twice the other two -- it pays
more tokens at a better rate.

**Prefill rate is the family constant, not the request's.** 4.67-5.28 tok/s
(MiniMax), 2.15-2.95 (DeepSeek), 1.67-2.43 (GLM). The spread inside a family is
n=1 noise plus prompt length; the spread between families is the memory path.

**Decode is the only term that differs in kind.** 0.80 s per token on GLM, 0.65
on MiniMax, 0.46 on DeepSeek -- all far above the 275 ms/664 ms steps recorded
elsewhere in this file for short context, because a cold expert set is being read
on every step and the pin cache cannot hold the 7.88 GiB a step touches. The
first version of this measurement could not finish GLM at all; that was a leak,
not a step cost, and it is the next section.

### The leak this measurement found, and the fix

The first attempt at the GLM row was killed by jetsam three times -- 32 GiB cache
(metal), 8 GiB cache (metal), 8 GiB cache (CPU) -- always in the same way:

| decoded tokens | footprint before | RSS before | footprint after |
|---:|---:|---:|---:|
| 8 | 67.17 GiB | 50.14 GiB | 49.94 GiB |
| 16 | 117.39 GiB | 38.45 GiB | 49.95 GiB |
| 24 | 179.37 GiB | 34.91 GiB | 49.96 GiB |
| 48 | killed | -- | 49.99 GiB |

About **+6 GiB of footprint per decoded token while RSS fell**: the growth was
compressed/page-cache accounting, and the increment matched the 7.88 GiB of
experts a decode step reads. The cause was in `moe.c`, not in the stream: the
per-token MoE path allocates a `cwick_fetch_req` array for the route-first fetch
and **never called `layer_fetch_release` on it**. Every matrix the pin cache
refused is a buffer the fetch owns (`prefill_blob_alloc`), and those were simply
dropped -- one layer's staging bytes per layer, per step, forever. With eight
experts x three matrices x 45 layers that is exactly one step's worth of bytes
retained per step.

The batched paths (`moe.c` 1745 / 1969) always released; only the single-token
path added later was missing it. The fix releases the batch and frees the array
after the group GEMV returns (both Metal waves wait before that point), and the
error path frees the buffers it owns when a read fails mid-batch. `make test`
still passes.

Two consequences worth keeping:

- **GLM is usable for chat now.** 48 tokens at 1.25 tok/s, footprint flat at
  49.98 GiB with the default 32 GiB pin cache (25.94 GiB with an 8 GiB cache --
  the same speed, so the cache size is not what limits this). The answer text
  stays coherent; only the memory changed. A repeat of the same request gave
  54.06 s TTFT / 92.15 s end to end and **byte-identical output**, so the fix did
  not perturb the arithmetic.
- **A short test would not have found it.** Eight tokens already cost 67 GiB but
  the run still completed; the kill lands at 24-32 tokens. Anything that measures
  decode on this checkpoint needs at least a 32-token generation, and should read
  `cwick:process_footprint_bytes`, not RSS -- RSS *fell* while the process was
  being killed.

The logs for every run in this section are `/tmp/cwickbench-<label>/serve.log`;
the driver is a throwaway shell script, so a re-run costs one process per model
and no model switch.

### The decision path, same regression: nine prefills, no retention

The leak above was in the decode loop, and `/v1/systemone` never enters it. That
is an argument, not a measurement, so the same long-run test was run against the
decision endpoint: several requests in a row, each carrying more than one
question, footprint sampled before and after every request.

**Method.** One process per checkpoint (no model switch), `--backend metal`,
`--context 32768`, prefix cache capped at 1 GiB, state and question set changed
per round so a later round cannot be answered out of the previous round's cache.
Each question inside a request is its own prefill by design, so a request with
three questions is three prefills.

**GLM-5.3-flash** (`/tmp/jevlong-glm-5.3-flash/serve.log`):

| round | prompt tok/question | questions | input tok | wall | footprint before | after |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 251 | 3 | 753 | 364.5 s | 15.46 GiB | 16.15 GiB |
| 2 | 297 | 3 | 891 | 433.1 s | 16.15 GiB | 16.14 GiB |
| 3 | 468 | 2 | 937 | 376.7 s | 16.14 GiB | 16.20 GiB |

**MiniMax-M3.1-Flash** (`/tmp/jevlong-minimax/serve.log`; the first row's
footprint before is 0.12 GiB because the model maps lazily and the sample was
taken before the first request touched it):

| round | prompt tok/question | questions | input tok | wall | footprint before | after |
|---|---:|---:|---:|---:|---:|---:|
| short | 408 | 2 | 817 | 165.7 s | 0.12 GiB | 22.11 GiB |
| long (crosses two 512-token chunks) | 829 | 2 | 1659 | 327.5 s | 22.11 GiB | 22.22 GiB |
| short again | 408 | 2 | 817 | 153.0 s | 22.22 GiB | 22.23 GiB |

**What it shows.**

- **The decision path retains nothing.** After the first request (which maps the
  weights and allocates the pools once), GLM moves +0.06 GiB over 1,828 input
  tokens and MiniMax +0.12 GiB over 2,476. The leak fixed above was +6 GiB per
  *step*; this is two to three orders of magnitude smaller and does not grow with
  the number of requests -- round 3 is below round 2 on GLM.
- **Every question is a full prefill.** `input_tokens` is exactly questions x
  prompt (753 = 3 x 251, 1659 = 2 x 829). A request does not reuse the state's KV
  across its own questions, so a three-question decision costs three prefills,
  not one prefill plus three readouts. That is the standing limitation noted
  when the endpoint shipped; this run is the measurement of it.
- **Readouts are deterministic.** The same GLM request run twice in two separate
  processes returned `replace` 0.9989, `escalate` 0.6459, `replace` 0.9977 both
  times -- identical to the fourth decimal. MiniMax's repeated short round picked
  the same two answers. So a changed decision means a changed model or a changed
  prompt, never a changed run.
- **The pin cache does nothing for a prefill.** GLM's log lines during these
  requests read `expert cache 0.00 GiB pinned, 686.53 GiB streamed`: 251 tokens
  touch essentially the whole expert set, so there is nothing to keep between
  steps and the cost is bounded by the device read rate. That is also why the
  footprint is flat -- the decision path has no cache that could grow.

Prefill rate in this run: GLM 2.07-2.48 tok/s, MiniMax 4.93-5.34 tok/s, the same
family constants the tables above show. Nothing in this test changed a byte of
the engine; it is a regression guard, and it passes. The guard is checked in as
`tools/decision-longrun.sh` (`sh tools/decision-longrun.sh <label> <root>
[rounds] [questions]`), so the next change to prefill can re-run it instead of
re-deriving the method.

### Decision prefill: one block, one shared prefix, exact only where it is

Measured on the three resident checkpoints, `--backend metal`, context 4096,
one request per row, wall clock around `POST /v1/systemone`. "Before" is the
build at the start of this change (512-token blocks, one full prefill per
question); "after" is 1024-token blocks plus in-request prefix reuse.

| request | backend | input tok | prefill tok | before | after | speedup |
|---|---|---:|---:|---:|---:|---:|
| one question, kart-sized prompt | MiniMax | 550 | 550 | 109.3 s | 95.5 s | **1.14x** |
| three questions, 348-token shared state | MiniMax | 1145 | 449 | 213.8 s | 102.0 s | **2.10x** |
| three questions, 172-token shared state | DeepSeek | 605 | 605 | 240.1 s | 237.5 s | 1.01x |
| three questions, 173-token shared state | GLM | 611 | 611 | 306.1 s | 306.1 s | 1.00x |
| one question, same body as the kart | DeepSeek | 370 | 370 | — | 143.3 s | — |

DeepSeek and GLM keep every token because their reuse is not exact (see
`DECISIONS.md` §44): forcing it changed answers (`|dp|` 0.56 and 0.41), and a
snapshot round-trip on GLM left `|dp| = 0.11`. Their single-question cost is
"read the model once" — GLM streams 686.53 GiB for 251 tokens — so token count
barely moves them either.

**The even-split negative result**, worth keeping because it looks like it
should win: 550 tokens as 275+275 measured 113.6 s against 109.3 s for
512+38. The expert read is a per-block cost, so halving the big block costs
more than the small tail saves. Raising the ceiling (512 -> 1024) is the lever
that works; chopping evenly is not.

Memory cost of the larger block on MiniMax: footprint 23.8 GB, swap
1.36/3.0 GiB, no growth over the run.

## 2026-11-12: the same checkpoint through all four dialects, and where 40 tok/s would have to come from

Qwen3.5-9B is the one checkpoint here that fits in core: 17.98 GiB of BF16
weights, faulted in and wired at load in 2.6 s, ~1.05 GiB of KV and DeltaNet
state for 32K positions (`DECISIONS.md` §52). That makes it the right model for
the question "what does the API add on top of the engine", because there is no
storage path left to hide behind.

**Method.** One fresh process, `--backend metal --context 32768`, **prefix cache
off**, four dialects against the same 81-token prompt and `max_tokens=64`,
thinking disabled per dialect (`reasoning_effort=none` for chat,
`reasoning={"effort":"none"}` for responses, `thinking={"type":"disabled"}` for
messages — a decision has no thinking to disable). Three runs each, in order
chat → responses → messages → systemone, so the model is warm for every run.
Driver: `tools/apibench.sh` (see Reproducing), which prints per-request wall
clock from curl and takes the token counts from the server's own summary line.

### The four dialects, one prompt, one process

| dialect | prompt tok | out tok | prefill tok/s | decode tok/s | first byte | end to end |
|---|---:|---:|---:|---:|---:|---:|
| `POST /v1/chat/completions` | 81 | 41 | 37.65 | **7.04** | 6 ms | 7.98 s |
| `POST /v1/responses` | 81 | 41 | 37.69 | **7.09** | 6 ms | 7.93 s |
| `POST /v1/messages` | 81 | 41 | 37.66 | **7.09** | 6 ms | 7.94 s |
| `POST /v1/systemone` (3 questions) | 525 | 0 | **55.60** | — | — | 9.44 s |

Spread across three runs per dialect: prefill 37.3–37.9 tok/s, decode
6.98–7.12 tok/s, wall 7.91–8.05 s. The three generating dialects are within
**0.2%** of each other, which is the expected result: the dialect is a request
shape, and all three end in the same `qwen3_5` forward and the same sampler. What
the numbers do say is that **the HTTP layer and the SSE encoder cost
nothing measurable** — 8 s of wall for 41 tokens is 5.9 s of decode plus 2.2 s of
prefill, and the whole request/response envelope is under 10 ms.

`first byte` is the first byte of the SSE stream, i.e. the response header chunk,
**not** TTFT. Time to first token is the prefill column plus one step: 2.15 s +
0.14 s at 81 tokens. It is reported because a client that waits for the socket
rather than for a delta will see 6 ms and think the model answered instantly.

**A decision is three prefills, not one.** `/v1/systemone` with three questions
issued three separate ~175-token prefills (178 / 174 / 173) and zero decode, so
525 tokens at 9.44 s = 55.6 tok/s. That is *faster* per token than the chat turn
(37.7 tok/s) and for the same reason prefill is faster on a longer prompt: the
weight read is per block, so 175 tokens amortise 16.5 GB over more work than 81
does. The decision path also proves the point of the endpoint — no sampler, no
decode loop, no second cost term.

### The ceiling, for every model in the list

40 tok/s was the number asked for. It is worth writing down what that requires,
because it is not a tuning target: a decode step reads the weights it needs, and
one token comes out per read.

| model | bytes per step | 40 tok/s needs | this machine provides | best measured |
|---|---:|---:|---:|---:|
| Qwen3.5-9B | ~16.5 GB (all weights, minus the unused vision tower and the embedding row) | 660 GB/s | 123.5 GB/s CPU, 368 GB/s GPU | **20.4 tok/s** = 93% of the GPU's 368 GB/s |
| GLM-5.3-flash | ~19.9 GB (8.06 GiB of experts + ~10.4 GiB resident) | 795 GB/s | 123.5 GB/s | 3.63 tok/s (experts resident) |
| DeepSeek-V4.1-Flash-1017 | ~17.9 GB | 716 GB/s | 123.5 GB/s | 2.78 tok/s |
| MiniMax-M3.1-Flash | ~20.8 GB (19.36 GiB) | 832 GB/s | 123.5 GB/s | 1.48 tok/s |

A note on `--backend metal` for this checkpoint, revised after the fact: the CPU
pool's 7.0 tok/s was 93% of the *CPU* bus and that was correctly read as "no
headroom here" — but it was the wrong bus. Qwen3.5 is dense BF16, so a decode
step is nothing but a 16.5 GB stream of weights, and the GPU can stream that at
368 GB/s once the whole step lives in one command buffer instead of 128
commits (§61 below, and `DECISIONS.md` §61): **20.4 tok/s**, 2.9x the CPU pool,
text byte-identical. Dense models were never the case where "the GPU has nothing
to drive" was true; it was true for the *expert-scattered* MoE shape.

The 123.5 GB/s figure is measured on this host (4 threads saturate it; 1/4/16 GiB
buffers all read at the same rate). So 40 tok/s asks for **5.3x to 6.7x the CPU
memory bandwidth this machine has**, on every checkpoint in the list — and 1.8x
the GPU's, on the one dense checkpoint that can use it. The only way to close a
gap that size is to move fewer bytes per token, and every such route is excluded
by the quality rule that is written into `goal.md` and enforced at load: no
pruning, no reduced top-k, no lossy weight format. At 4 bits a 9B dense model
would move ~4.1 GB/step and cap at 30 tok/s on the GPU's bus — still short, and
no longer the model on disk.

**What is left, and what it is worth.** The one lever that reduces *bytes per
token* without touching precision is emitting more than one token per weight
read. For a dense model that is a much better trade than it is for a MoE (whose
second token widens the expert union instead of sharing it, `PERF.md` above:
0.815x per-token bytes).

This used to be projected off the CPU step, which gave 13 tok/s at k=4 and 17 at
k=8 and the conclusion "half of 40". That projection is superseded by §61: the
step is now 46.5 ms of GPU, not 129 ms of CPU, and on the GPU the per-row
arithmetic is no longer free-of-headroom — the M3 Max has ~14 TFLOP/s against a
16.5 GFLOP/token budget, so the same weight pass can verify several rows. The
algebra that replaces it has two unknowns and both are measurable:

    tok/s = k * alpha / (46.5 ms + k * c)      alpha = draft acceptance
    -> 40 tok/s needs  k * alpha >= 1.86 + 0.040 * k * c

`c` is the marginal cost of one more verified row (the projections turn from GEMV
into a k-row GEMM over the *same* bytes, so `c` is arithmetic and dispatch, not
DRAM) and it is measured by extending the full-step forward from `n == 1` to
`n == k`. `alpha` needs the draft head bound: `model-mtp.safetensors`, 486 MB,
`num_nextn_predict_layers=1`, on disk and currently unbound. The implementation
cost is not the drafter — it is the k-row forward entry point, plus a
snapshot/restore of the 50 MiB of DeltaNet state, because a rejected draft cannot
be rewound through a recurrence the way a KV cache can be truncated. Both of
those are priced, neither is done.

### Reproducing

```sh
./cwick serve --root ./models/xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic \
    --backend metal --jev --context 32768 --port 8004 --password cwick-local \
    --models-dir ./models 2>&1 | tee logs/apibench-q35.log

sh tools/apibench.sh --host http://127.0.0.1:8004 --password cwick-local \
    --tokens 64 --repeat 3 --log ./logs/apibench-q35.log
```

The script prints one row per request: endpoint, wall clock from curl, and the
prompt / generated / prefill / decode numbers read back from the server's own
summary line, so a client-side re-derivation cannot drift from what the engine
reported.

### The prefill column above is an 81-token number, and prefill is not flat

The four-dialect table measures 81 prompt tokens, where attention is free. At
agent scale the curve is what matters, and it used to bend hard: on a logged
31,690-token request the rate fell from 73.4 tok/s (first block) to 14.8 tok/s at
14K, with the ETA growing as it went. Fitting that run gives
`t(n) = 0.0117n + 3.90e-6n²`, accurate to 1% -- a quadratic term, which is
attention, running at 8 GMAC/s inside an engine whose GEMM path does 550.

`DECISIONS.md` §53 fixed the first half of that (eight queries per K/V pass,
NEON dots) and §54 the second: the two attention passes are GEMMs now, and the
K/V cache is f32 so both can run through Accelerate like every other projection.
What a caller sees, same prompt shape, one process each, `--context 131072`:

| prompt | prefill | rate |
|---|---:|---:|
| 760 tokens | 10.0 s | 76.2 tok/s |
| 7,600 tokens | 94.8 s | **80.2 tok/s** |
| 14,060 tokens | 184 s | 76.2 tok/s |
| 30,970 tokens | **436 s** | **71.0 tok/s** |

Re-run on the same binary after the tree was restored (same three prompt
shapes, one process each): 760 -> 9.79 s / 77.6 tok/s, 7,600 -> 96.9 s / 78.5,
30,970 -> 434.0 s / 71.4. That is the usual few-percent machine drift, and the
shape of the curve is unchanged.

The rate is flat out to 14K and still 94% of flat at 31K, which is the property
that was missing: what remains of the degradation is the part that cannot go
away -- the score and output passes are `O(keys)` per block by definition. They
used to cost 0.26 ms per 1000 keys per block and now cost 0.075, so a block at
30K positions spends 2.3 s in attention instead of 7.8, and 32 layers of
projections (4.5 s) stay the largest term.

Decode reads the weights once per token whatever the context -- 111 ms of a
139 ms step at 11K -- and attention is the only term that grows with it. That
term was 52 ms of a 174 ms step before §54's decode kernel and is a few ms after:
7.2 tok/s at 11K against 7.0 on a short prompt, which is to say the cache is not
what costs, the weights are.

One more number worth having: a 587-token prompt whose prefix is already cached
prefills in **147 ms** instead of 9556 ms, because the state is a sequential read
of one snapshot rather than 587 positions of work. That is the term that decides
an agent's time to first token on every turn after the first.

## 2026-11-13: the GPU was dismissed against the wrong ceiling

The ruling above says `--backend metal` has nothing to drive for this
checkpoint because "its GEMVs already run at 93% of the memory bus". That 93%
was measured against **123.5 GB/s**, and 123.5 is the *CPU cluster's* path, not
the machine's memory system. Three measurements settle it.

**CPU read bandwidth** (`tools/membwbench`, 8 GiB, three kernels, 1..16
threads):

| kernel | 1 thr | 2 thr | 4 thr | 8 thr | 12 thr | 16 thr | peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4-byte scalar sum | 75.0 | 114.9 | 122.1 | 121.7 | 121.8 | 116.8 | 123.8 |
| 16-byte vector sum | 40.3 | 80.1 | 120.4 | 117.9 | 119.3 | 113.1 | 120.4 |
| 16-byte + bf16 widening | 21.8 | 43.1 | 84.1 | 119.1 | 117.5 | 116.7 | 119.8 |

Flat from four threads, and a single thread already pulls 75 GB/s. That is a
shared cap around **120-124 GB/s on the CPU side**, not a per-core limit.

**GPU read bandwidth** (`tools/gpubw`, 4 GiB private buffer, same loop shapes,
10K..327K threads):

| kernel | peak |
|---|---:|
| `uint4` grid-stride sum | **284.6 GB/s** |
| `bf16` widening + 8 f32 adds per 16 B | **284.3 GB/s** |

The bf16 variant matching the plain transport byte for byte is the point: the
conversion a real BF16 GEMV pays is free at this rate, so 285 GB/s is available
to the kernel that would run the projections. One dispatch over a 4 GiB buffer
peaked at **329 GB/s** (`tools/dualbw`).

**They do not add** (`tools/dualbw`, 12 CPU threads and one GPU dispatch over
the same window, 4 GiB per side):

| window | GB/s |
|---|---:|
| CPU only | 123.5 |
| GPU only | **328.9** |
| both at once | **213.7** |

Running both does not reach the sum (452) and does not even hold the GPU's own
rate: it falls to 65% of it. So splitting a projection's output rows between
the CPU pool and the GPU — the shape of the split the other backends use — is
a net loss here. The two engines share one pipe, and the CPU's share of it is
the *slower* share.

**What that does to the step budget.** 16.5 GB per token, one commit:

| engine | step time | tok/s |
|---|---:|---:|
| CPU pool at 123 GB/s | 134 ms | 7.4 (measured 7.0) |
| GPU at 285 GB/s | 58 ms | 17.1 |
| GPU at 329 GB/s | 50 ms | 19.8 |

So the headroom is real and it is 2.4x, not zero. What is *not* real is
reaching it by pushing one projection at a time through `cwick_metal_*`.

**The dispatch term eats it.** `tools/q35step` replays the checkpoint's own
shape mix (32 layers, 13.82 GB, two rotating weight sets so nothing is cached)
through the production batched-BF16 API, with the same group boundaries a real
layer has — the CPU needs `in_proj` before the recurrence and `gate/up` before
`down`, so each layer is four commits:

| path | ms | GB/s | commits | us per commit+wait |
|---|---:|---:|---:|---:|
| CPU pool, `cwick_gemm_bf16` | 151.0 | 91.5 | — | — |
| GPU, batched per group | 118.8 | 116.3 | 128 | **928** |

1.27x, not 2.4x. With eight layers it is 0.95x. `CWICK_METAL_TIME=1` shows why:
`wait` is consistently about twice `gpu`, i.e. half of every batch is
scheduling, and 128 of them cost ~119 ms against a 58 ms kernel budget. This is
the same wall the source already documents for the unbatched path ("one
commit+wait per call costs ~450 us ... the unbatched path is opt-in and loses"),
only worse for a model that needs four sync points per layer.

**What was left, priced.** One commit per *step* instead of per group: a Metal
forward for the whole decode step (norms, the DeltaNet recurrence, attention,
MLP, lm_head), 32 layers inside a single command buffer. At the measured
transport that is 50-58 ms of kernel plus one round trip, i.e. **17-20 tok/s**,
which needs a better GEMV than the current one-simdgroup-per-row kernel to
reach the 285 GB/s the transport offers. On top of that, the MTP head already
on disk turns a 50-58 ms step into 2 to 2.5 tokens: `40 tok/s` needs 2.0-2.4
accepted tokens per step, so it is reachable only as **full-step GPU forward x
MTP**, and neither half is a tuning change.

That forward now exists and measured **49 ms / 20.45 tok/s** (next section); the
CPU pool it replaced is kept as `CWICK_Q35_GPU=0` and is still 95% of what the
CPU bus can do, which is the point — 95% of the wrong bus was worth 2.9x.

### The one-commit bound, measured

`tools/q35one` encodes the same 128 GEMVs of a step into **one** command buffer
(compute encoders inside a buffer run in submission order, so a dependent chain
is legal without a round trip) and waits once:

| encoding | ms | GB/s | implied tok/s at 16.5 GB |
|---|---:|---:|---:|
| 128 commits (`tools/q35step`, GPU) | 118.8 | 116 | 8.2 |
| **1 commit, 1 weight set (496 MB)** | **37.6** | **368** | **22.3** |
| 1 commit, 4 weight sets (2 GB) | 38.0 | 364 | 22.1 |

The working-set check matters: rotating four distinct copies changes nothing,
so 368 GB/s is the DRAM rate for this access pattern, not a cache artifact, and
it is *above* the 285 GB/s a single grid-stride dispatch over one 4 GiB buffer
reported (`tools/gpubw`). The chained shape — many short dispatches, each
sweeping a 8..96 MB matrix — schedules better than one long sweep.

So the dispatch wall is the whole story: 118.8 ms and 37.6 ms move the same
bytes. The step budget for a real forward is then 37.6 ms of GEMV plus
whatever the non-GEMV work costs (norms, the DeltaNet recurrence, attention
over the KV cache, the logits copy back to the CPU). That is the gap between
22 tok/s of pure GEMV and the 17-20 tok/s estimated above, and it is the thing
the full-step forward has to hold.

### The full-step forward, delivered

`CWICK_Q35_GPU=1` (the default wherever a Metal device comes up) runs a decode
position through `src/q35_gpu.c` — 32 layers, 16 kernels, **one** command
buffer, one wait. Measured on the production configuration (128K context,
prefix cache, over HTTP):

| decode path | ms/step | tok/s |
|---|---|---|
| CPU pool | 143 | 7.00 |
| GPU whole step, `cwick run`, 4K context | 49.8 | 20.10 |
| GPU whole step, serve, 128K context + prefix cache | 48.9 | **20.45** |

Kernel time is 46.5 ms of the 47.4 ms wall — 341 GB/s against the 368 GB/s the
isolated GEMV chain measured, so 93% of what this shape mix allows is already
being spent on moving weights and the rest is the norms, the recurrence, the
convolution and the attention over the KV cache. Text is byte-identical to the
CPU path for 90 greedy tokens; logits agree to 0.008 max / 0.0002 mean
(`CWICK_Q35_GPU_CHECK=1`).

### The check half, and why it is not enough

40 tok/s is a drafts question: a 46.5 ms step needs 1.86 accepted tokens per
step, and the pass that checks k tokens costs the same weight read as the pass
that checks one. That check now exists and is exact — `CWICK_Q35_VERIFY=k` runs
k+1 consecutive positions through one weight pass, and `CWICK_Q35_GPU_CHECK=1`
finds every row bitwise equal to the same GPU path run a row at a time (0.00000
max, 0 of N differ, 32 layers, k = 2/3/4/8). Keeping only the accepted prefix is
one `memmove`, because the recurrence state rolls through k+1 slots instead of
being rewritten in place.

What it costs, as a real decode step (99 passes, best of three interleaved reps):

| k | ms/pass | marginal ms/row |
|---|---|---|
| 1 | 47.4 | — |
| 8 | 81.8 | 4.9 |

Only the endpoints are quoted: this machine's baseline moves by more than 20%
between runs, and the intermediate k values moved that much across sessions, so
the marginal is read as the slope between the two ends rather than from a row a
few passes deep. The same pass in isolation, same process, same weights
(`tools/q35gemab`, 13.82 GB per pass) is 39.4 ms at k = 1 and 52.6 at k = 8,
marginal 1.9 ms — the difference to the real step is the recurrence and the
convolution, which the linear layers run once *per row*.

That kernel used to stage the k activation rows in threadgroup memory. Ablating
it one term at a time is what showed the staging was the cost: at k = 8 the
weight read is 29 ms, the activation read 21 ms, and every N-way multiply
together 1.8 ms, and 36.4 + 29.4 is exactly the measured 65.8 — the two memory
streams were serialised, not overlapping. x is only 128 KB for a whole pass, so
reading it straight out of device memory (L2-resident, no staging, no barriers)
is 52.6 ms at k = 8 against 65.8. Detail in DECISIONS §63.

The drafter is where it ends, and it is now measured rather than projected. A
prompt lookup costs nothing and returns 1.08 to 1.24 tokens per pass (52% of
drafts on prose, 23% on code) — measurably slower end to end than not drafting
at all, 2022 ms against 2011. The MTP head is bound (DECISIONS §64): 486.6 MB of
weights and **no output projection of its own**, so a draft token reads 2.52 GB
including the shared 2.03 GB head, i.e. 7.0 ms — or ~1.7 ms against a 4096-row
candidate slice.

The assume-rate table in earlier revisions of this file was evaluated at p = 0.8.
The measured rates are **0.356 / 0.125 / 0.0** by depth with the full head and
**0.185 / 0.038 / 0.0** against the slice, so the expected accepted count
A = sum of p^i saturates at 1.40 instead of reaching 2.95. One session,
200-token prompt, greedy:

| arm | tokens/pass | ms/pass | tok/s |
|---|---|---|---|
| one row, no drafter | 1.00 | 48.1 | **20.74** |
| VERIFY=2, no drafter | 1.00 | 56.2 | 17.79 |
| SPEC=1, 512-row slice | 1.18 | 60.0 | 19.72 |
| SPEC=1, 2048-row slice | 1.18 | 59.2 | 19.94 |
| SPEC=1, full 2.03 GB head | 1.35 | 66.8 | 20.19 |

Every arm loses. The reason is in the row cost: leaving one row costs **+8.0 ms**
(56.2 against 48.1) while every row after it costs **+1.6 ms**. DECISIONS §65
took 2 ms off that step — batching the per-row norms, adds and SwiGLU into one
dispatch each, and running n = 2 at RP 4 — and it did not change the sign,
because a draft has to beat 8 ms and the best draft is right 35.6% of the time.

So 40 tok/s is not "a draft that costs 1.5 ms" — that draft exists and it still
loses. 40 tok/s at one weight read per token needs **2.08 tokens per pass**; the
ceiling here is 1.40, because this checkpoint ships one MTP block trained for one
depth and chaining its own residual beyond that is out of distribution
(depth 2 = 12.5% conditional, depth 3 = 0). Closing the gap needs a trained
multi-depth drafter, which is not in the file.

Prefill is still the CPU's at 71-80 tok/s.

## MiniMax-H3 video, one-step smoke at 256x256

Measured on the same M3 Max / 128 GiB machine with `--backend metal` active.
The video pipeline is still CPU fp32 SGEMM: Metal is initialised and available,
but no H3V DiT or VAE kernel is dispatched. `CWICK_H3V_STEPS=1` is a wiring
knob, not a quality setting. First-frame-to-video, 64x64 reference, 256x256
canvas, 102 frames, 4 s at 24 fps, seq 2267 (text 7 + audio 340 + video 1920):

| stage | ms |
|---|---:|
| text encoder | 36,076 |
| pack + reference VAE encode | 550 |
| DiT, 1 step | 120,707 |
| video VAE decode | 106,580 |
| audio VAE decode | 5,089 |
| H.264/AAC mux | 196 |
| **total** | **269,355** |

The first layer alone took 115 s of the DiT step; 1280x720 reaches seq 27,974
and the same layer takes minutes, so the default 30 steps is not a usable
minutes-scale setting on this checkpoint. Speeding this up needs a Metal path
for the video DiT and VAE, not another scheduling tweak.

First-frame conditioning is measurable, not just a log line. Decoding the
output mp4 and comparing luma against the reference upscaled to 256x256, in
pure C: frame 0 correlation **0.567** (R 0.509, G 0.567, B 0.784), frame 40
correlation **−0.036**. The reference affects the first frame and then the DiT
moves away from it, which is the intended behaviour.

## Video DiT + VAE on Metal: same-machine A/B

The video pipeline now has a Metal path for its two compute stages. One GEMM
kernel stages BF16 tiles (DiT weights) and one stages F32 tiles (VAE weights);
both accumulate in FP32 fragments. Flash attention is instantiated at 128-wide
heads for the DiT and 64-wide heads for the VAE decoder. The activation is
staged into the kernel's dtype — the same trade the released BF16 pipeline
makes — and the checkpoint bytes are adopted as no-copy buffers.

Same M3 Max / 128 GiB machine, 256x256, 4 s, 102 frames, 1-step i2v smoke,
`--backend metal`. Same seed and reference frame, `CWICK_H3V_GPU=0` for the
CPU run:

| stage | CPU (ms) | Metal (ms) | ratio |
|---|---:|---:|---:|
| text encoder | 36,076 | 7,598 | 4.7x |
| DiT step | 149,547 | 51,595 | 2.9x |
| video VAE decode | 105,813 | 50,522 | 2.1x |
| audio VAE decode | 5,381 | 5,072 | 1.1x |
| H.264/AAC mux | 209 | 221 | — |
| **total** | **269,355** | **168,201** | **1.6x** |

The text stage is not on the new path: its 4.7x is first-touch page-cache
variation between the two runs, not a code change. Counting only what changed,
the DiT and video VAE together drop from 255 s to 102 s. The audio VAE stays
on the CPU (GEMV shapes, ~5 s).

The DiT phase timing includes a roughly 52 s one-off cost before the first
block: opening the 62 GiB shard index and walking one byte per page so the
no-copy Metal views are faulted in. The step itself is the 51.6 s figure.
That cost is paid once per generation on both backends and amortises over the
30 default steps.

Output fidelity was checked on the decoded frames, not just on the kernel
inputs. CPU and Metal frame 0 correlate **0.9989** pixel-wise (mean absolute
channel difference 0.015/255); frame 40 correlates **0.9944**. First-frame
conditioning is unchanged: frame 0 correlates **0.567** with the reference,
frame 40 **−0.037**. Both clips decode as H.264 High 24 fps plus AAC-LC
32 kHz stereo.

`make h3vgpuprobe` compiles the production shader and compares all four
kernels against CPU loops with no weights: F32 GEMM 1.9e-5, BF16 GEMM 7.8e-3,
strided F32 GEMM 7.6e-6, 64-wide attention 2.3e-4, 128-wide attention 2.7e-4.
`CWICK_H3V_GPU=0` is the A/B escape hatch; any unsupported shape falls back
per call, so a clip is never blocked by the GPU path.

## Inkling-2-Mini on Metal: corrected forward and four endpoints (2026-11-24)

Same M3 Max 12P+4E / 40-core GPU / 128 GiB machine, `--backend metal`,
`--context 32768`, `temperature=0`, `max_tokens=64`. Requests set the effort
record to `none`; the checkpoint can still choose to emit a thinking block.
Cold start is 28.4 s, including 28.2 s to dequantize the checkpoint into the
49.16 GiB resident arena. The arena and 2.32 GiB KV/convolution state are wired
(51.48 GiB total). The source checkpoint mapping is dropped before wiring.

`tools/apibench.sh` measures the complete HTTP round trip. For streams, `first`
is the first non-empty content, reasoning or tool delta parsed from curl's
incoming trace, not the HTTP header or the role-only frame. Prefill/decode are
the engine's own access-log timings. Text means below are the mean of two runs;
non-streaming and image rows are one run each.

| endpoint | mode | input -> generated | first visible | client total | prefill | decode |
|---|---|---:|---:|---:|---:|---:|
| `/v1/systemone` | buffered | 550 tokens, 3 questions -> 0 | 62,396 ms | 62,396 ms | 8.7 tok/s | — |
| `/v1/chat/completions` | stream | 86 -> 64 | 12,162 ms | 25,477 ms | 7.3 tok/s | 4.6 tok/s |
| `/v1/responses` | stream | 86 -> 64 | 12,297 ms | 24,920 ms | 7.3 tok/s | 4.6 tok/s |
| `/v1/messages` | stream | 86 -> 64 | 11,913 ms | 24,678 ms | 7.3 tok/s | 4.6 tok/s |
| `/v1/chat/completions` | buffered | 86 -> 64 | 25,583 ms | 25,583 ms | 7.33 tok/s | 4.55 tok/s |
| `/v1/responses` | buffered | 86 -> 64 | 25,737 ms | 25,737 ms | 7.26 tok/s | 4.54 tok/s |
| `/v1/messages` | buffered | 86 -> 64 | 25,099 ms | 25,099 ms | 7.20 tok/s | 4.79 tok/s |
| `/v1/chat/completions` | stream | 126 (96 image) -> 64 | 14,562 ms | 27,956 ms | 10.05 tok/s | 4.55 tok/s |
| `/v1/responses` | stream | 126 (96 image) -> 64 | 15,034 ms | 28,909 ms | 9.76 tok/s | 4.39 tok/s |
| `/v1/messages` | stream | 126 (96 image) -> 64 | 14,972 ms | 29,152 ms | 9.82 tok/s | 4.31 tok/s |

The image fixture is the 450x308 corn JPEG. Decode plus the 23-layer vision
tower takes 1.58 s and emits 96 merged vectors; placeholder expansion happens
before text prefill. All rows returned HTTP 200. The decision request performs
one prefill per question and generates no tokens.

Memory was sampled after the full run: process physical footprint 55.71 GB,
RSS about 52.0 GiB, writable regions 52.0 GiB resident and `swapped_out=0K`.
The host compressor counter stayed at 2,427,260,575 for the entire run and host
swap use stayed at 2,296,840,192 bytes; that swap predates cwick and is not
attributed to this process. Cumulative counters were 4,116,892 Metal linear
calls and 2,477 decode steps. No host-wide VM setting was changed.

Correctness anchors for these numbers: the rendered 26-token arithmetic prompt
has exactly the same IDs as the checkpoint tokenizer; the native forward's top
token and cwick's top token are both `<|message_model|>`, with the same leading
alternatives. Live requests return `4` for 2+2, `Corn` through all three image
dialects, `carrot, corn` for two images, a `get_weather({"city":"Paris"})` call
in all three tool envelopes, a correct tool-result follow-up, and a high-
confidence System One choice. The 145-token long-prefill regression remains
covered by §116.

## Inkling-2-Mini packed experts and multimodal full-chain results (2026-11-24)

This section supersedes the resident-memory and throughput rows above for
Inkling-2-Mini. The final configuration keeps the checkpoint's packed NVFP4 /
MXFP8 expert bytes resident: 20 NVFP4 layers and 4 MXFP8 layers, 128 experts,
top-8, all 24 stored layers and all three loop passes. Nothing is pruned,
skipped or converted to a lower-precision format.

Cold start is **3.57 s**. The wired allocation is **18.19 GiB weights + 2.32 GiB
KV/convolution state**. After the complete text/image benchmark run the process
physical footprint was **22.4 GiB** (peak 22.5 GiB), RSS about 22.0 GiB, and
writable regions reported `swapped_out=0K`. Host swap remained at roughly
2.34 GiB, all of it predating cwick; no host-wide VM setting was changed.

Text and image rows below are one streaming run per endpoint on the final
build, `--backend metal --context 32768`, `temperature=0`, `max_tokens=64`.
`first` is the first non-empty SSE delta; `total` is the complete HTTP round
trip. Prefill/decode are engine timings from the same request.

| input | endpoint | input -> generated | first visible | client total | prefill | decode |
|---|---|---:|---:|---:|---:|---:|
| text | `/v1/chat/completions` | 86 -> 64 | 3,933 ms | 11,111 ms | 23.25 tok/s | 8.52 tok/s |
| text | `/v1/responses` | 86 -> 64 | 3,746 ms | 10,233 ms | 24.37 tok/s | 9.42 tok/s |
| text | `/v1/messages` | 86 -> 64 | 3,692 ms | 10,187 ms | 24.78 tok/s | 9.40 tok/s |
| text | `/v1/systemone` | 550, 3 questions -> 0 | 20,916 ms | 20,916 ms | 26.30 tok/s | — |
| image | `/v1/chat/completions` | 126 (96 image) -> 64 | 15,795 ms | 22,495 ms | 8.89 tok/s | 9.11 tok/s |
| image | `/v1/responses` | 126 (96 image) -> 64 | 15,244 ms | 22,763 ms | 9.32 tok/s | 8.09 tok/s |
| image | `/v1/messages` | 126 (96 image) -> 64 | 16,224 ms | 23,174 ms | 8.69 tok/s | 8.71 tok/s |
| image | `/v1/systemone` | 233, 1 question -> 0 | 32,810 ms | 32,810 ms | 7.10 tok/s | — |

The image fixture is the 450x308 corn JPEG. Vision decoding plus the tower takes
about 1.4–1.7 s and emits 96 merged vectors. Image prefill dequantizes only the
active experts into temporary BF16 buffers and runs the same Metal BF16/FP32
GEMM semantics as the correctness reference; decode returns to the packed Metal
kernels. System One performs one prefill per question and generates no tokens.
All rows returned HTTP 200.

Correctness anchors on the final build: `2+2` returns `4`; the full image answer
returns `Corn`; all three image dialects produce coherent corn/color reasoning;
and image System One returns `corn` with probability 0.999928. The Web image
upload, preview/removal, IndexedDB replay and all four request builders were
verified in a real browser. `make test` and the standalone Metal numerical probe
both pass.

The requested 80 tok/s prefill / 40 tok/s decode targets are **not met**. The
measured text path is about 24–26 / 8.5–9.4 tok/s; the image path is about
7–9 / 8–9 tok/s. The remaining image cost is active-expert BF16 dequantization
plus GEMM, and the remaining decode cost is packed expert bandwidth and host
synchronization. These are full-chain numbers, not kernel-only estimates.

## Music pipelines: Music3 generation (2026-11-25)

Measured on the M3 Max with `--backend metal`, one resident pipeline, seed 42
unless noted, over HTTP on `127.0.0.1:8002`. Wall time is the complete client
request, including JSON parsing and the response.

| step | input | HTTP wall | engine stages | result |
|---|---|---:|---|---|
| switch to Music3 via `/v1/models/switch` | — | 4.7 s | 27.01 GiB mapped and wired | one pipeline resident |
| `/v1/generate/upload-cover`, English caption | 10 s excerpt, 8 steps | **94.8 s** | reference 21.5, global LM 28.6, depth 14.9, flow 19.5, vocoder 6.0 | 2.47 s / 316,576-byte 32 kHz stereo WAV, −36.6 dBFS |
| `/v1/generate`, 1 s / 2-step smoke | English prompt | 27.5 s | global + depth dominate | −43.4 dBFS, audible |

A real quality regression is recorded here rather than hidden: submitting a
Chinese style description to Music3 returned a structurally valid WAV at
−91 dBFS. The same 10 s / 8-step job with English style tags produced audible
audio. A 10 s Chinese text-to-music job took 314.7 s and a Chinese cover 332.9 s,
both silent; the English cover above took 94.8 s. §125 shows the later, larger
regression had two input-side causes, not the style language alone.

On 2026-11-26 the built-in studio's 60 s / 30-step request (prompt 151 tokens,
short style tags) completed in **4566.3 s** with the pre-fix build: load 4.8,
global LM 760.3, depth 392.0, flow 3131.5, vocoder 277.2 s. During that window
`/metrics` stayed responsive and `GET /v1/generate/{id}` kept returning
progress; the job ended `succeeded` with 60.07 s of output. Those stage numbers
are the cost of the 1500-frame autoregressive path, not the newer fix.

After aligning the flow grid and the caption contract, an offline 6 s / 12-step
run with the checkpoint's three-section English Structured Caption took
**221.7 s**: load 4.8, global LM 76.7, depth 36.4, condition 0.01, flow 88.7,
vocoder 15.0, WAV 0.01 s. The 5.991 s / 766,856-byte WAV measured −27.5 dBFS RMS,
mean autocorrelation peak 0.478, 15/119 weak-periodicity frames and a
diff-energy ratio of 0.028; the same-seed 2 s / 8-step A/B is in §125.

A follow-up HTTP smoke on the rebuilt server accepted an 1804-byte Structured
Caption (above the old 1000-byte cap) and completed a 15 s / 2-step job in
**377.7 s**: load 4.3, global LM 186.4, depth 93.7, condition 0.04, flow 37.6
(three windows), vocoder 55.5, WAV 0.02 s. The 15.000 s / 1,920,052-byte WAV
was downloadable through `GET /v1/generate/{id}/content`; polling and metrics
stayed responsive throughout. A 50 ms RMS scan found the largest adjacent jump
at 0.10 s (0.069), larger than any jump around the three window boundaries
(≤0.033), so the window carry produced no dominant seam transient.

Stage progress is written to stdout with wall-clock time and request id, and
exported as `cwick:music_stage_seconds_total`, `cwick:music_progress` and the
matching job/task/output counters. Polling and `/metrics` stayed responsive
while generation occupied the single render slot.

The published `minimax_ttm.wav` was used as a ground-truth probe (§126). A 6 s
middle section (20–26 s) measures −20.5 dBFS, mean autocorrelation peak 0.731
and 4/119 weak-periodicity frames; a matched 6 s / 30-step generation measures
−18.3 dBFS, 0.481 and 15/119. Encoding that reference section to latents and
decoding it back through the C Flow-VAE preserved the periodicity at 0.761,
which isolates the vocoder as correct and places the gap in the sampled
conditioning, not in synthesis. Loading the released transformer weights in
PyTorch and replaying the same dumped inputs reproduced the C DiT output at
cosine 1.0000 at every one of the 36 blocks (max abs diff 0.011), and the first
global-LM logits matched at cosine 0.977/0.981 with identical top-1 tokens.
These are equivalence checks, not a claim of parity with a curated 285 s track;
they establish that no weight-layout or operator defect remains in the chain.

### Input-caption A/B at fixed seed (2026-11-26)

Single-window 6 s / seed 7 / CFG 1.7 jobs, measured on the written WAV:

| caption | steps | frames | RMS | dBFS | autocorr peak |
|---------|------:|-------:|----:|-----:|--------------:|
| hand-written 350-char summary | 8 | 150 | 0.01096 | −39.2 | — |
| same 350-char summary | 30 | 150 | 0.03609 | −28.9 | 0.619 |
| checkpoint 3492-char three-section caption | 30 | 76 | 0.13082 | −17.7 | 0.493 |

A 10 s / 8-step two-window job with the 350-char caption measured 0.01282 and
0.01205 RMS per chunk — statistically identical to the 6 s / 8-step single
window (0.01489). The first window has no overlap in either case, so the earlier
"more windows are quieter" reading was a confound. Wall time for the 6 s /
30-step job was 328 s (global 71.8, depth 37.9, flow 199.3, vocoder 14.4);
the 6 s / 8-step job took 185 s (flow 57.1). Step count is the controllable
cost/quality knob; caption detail is the dominant quality knob. See §128.

## WeMM-Video-35BA3B full-chain measurements (2026-11-29)

Measured on an **M3 Max, 128 GiB, `--backend metal`**. These are individual
full-chain requests, including media processing where applicable, not averages
or kernel-only estimates. Prefill and decode columns are engine timings in
seconds except where a rate is stated.

| case | input | full request | prefill | decode | result |
|---|---|---:|---:|---:|---|
| image Chat | image; prompt 1054 | **54.70 s** | 35.25 s | 12.02 s | `/v1/chat/completions` |
| image Responses | image | **56.33 s** | 33.01 s | 12.71 s | `/v1/responses` |
| image System One | image | — | **21.30 tok/s** including media | none | `person` p=0.999733 |
| audio Messages | audio; prompt 4024 | **198.38 s** | 27.72 s | 14.38 s | `/v1/messages` |
| video Chat | video; prompt 3276 | **168.85 s** | 29.32 s | 12.36 s | `/v1/chat/completions` |
| mixed Chat | image+audio+video; 3 attachments / 8270 media tokens | **374.27 s** | 34.43 s | 13.45 s | ordered multimodal turn |
| grouped decode | short probe, 200 steps | — | — | **17.04 tok/s** | 200 tokens and top-10 IDs identical |
| fixed prefill | 4004-token prompt | — | **55.25 / 58.02 tok/s** | — | top-20 IDs and logits bit-identical |

The **80 tok/s prefill and 40 tok/s decode targets remain unmet**. A 256-token
prefill chunk reached **46.43 tok/s** but was **rejected for correctness** and is
not the enabled path.

The long-context prefill bottleneck was a serial head-by-head sweep in the
full-attention layers. Independent query heads now run in parallel while each
head retains the exact dot-product accumulation order; the accepted path keeps
the correctness-checked chunk size. DeltaNet's depthwise causal convolution now
runs by independent channel on the CPU pool. On the fixed 4004-token probe this
reduced prefill from **98.81 s / 40.52 tok/s** to **68.52 s / 58.44 tok/s**;
two final repeats measured **69.02 s / 58.02 tok/s** and **72.47 s / 55.25 tok/s**,
with bit-identical top-20 IDs and logits. Grouped decode preserves all 200 output
tokens and top-10 IDs; the final run measured **17.04 tok/s**.

## YuE2-3B correctness and stage accounting (2026-11-29)

YuE2-3B is measured with `--backend metal`, BF16 model weights, FP32 activations
and the FP32 companion decoder. One codec frame is 1920 samples at 48 kHz
(40 ms); the native decoder emits `1920*T - 64` samples. A 10.000 s delivery
therefore uses 251 frames and crops 481,856 samples to 480,000.

| check | measured result |
|---|---|
| fixed-prefix AR K / V correlation | **0.99997697 / 0.99998994** |
| first NAR velocity correlation / RMSE | **0.999932 / 0.01244** |
| final NAR latent correlation / RMSE | **0.999825 / 0.02225** |
| reference-latent VAE waveform correlation / RMSE | **0.99999999 / 2.16e-5** |
| every VAE decoder block activation correlation | approximately **0.999999999** |

The parent checkpoint uses the shared memory-fit planner: when weights and
workspace fit the host's `--mem-fraction` ceiling (80% by default), they are
faulted and wired; otherwise the safetensors mapping remains SSD demand-paged.
The decoder checks its weights and tiled workspace against the same ceiling and
refuses an over-budget decode rather than silently lowering precision. Load and
stage logs report the actual resident/wired decision.

stdout and job timing separate load, tokenize, ABC, semantic, NAR, VAE and WAV.
`/v1/metrics` exports `cwick:music_model_jobs_total` and
`cwick:music_model_stage_seconds_total` with `model="YuE2-3B"`; output duration
uses the native 48 kHz rate and requested duration, not the uncropped frame
count.

Fixed-sample App5 run (`input/sample.mp3`, WeMM caption/review, seed 20261129,
10 s, 32 midpoint steps, one pass):

| mode | generation wall | load | semantic | NAR | VAE | output | WeMM |
|---|---:|---:|---:|---:|---:|---|---:|
| instrumental | **110.70 s** | 3.54 s | 18.06 s | 90.47 s | 2.17 s | 480,000 samples / 48 kHz stereo | **100** |
| vocal | **121.34 s** | 3.47 s | 10.29 s | 108.94 s | 2.11 s | 480,000 samples / 48 kHz stereo | **99**, vocals 0.9994 |

A 2026-11-30 instrumental rerun with the same prompt, seed and 32 steps used
FP32 Accelerate attention: **57.56 s total**, 17.67 s semantic, **37.95 s NAR**,
1.94 s VAE, zero clipped samples and WeMM **100**.

The 180-second instrumental run with the release chunk formula completed in
**1479.73 s (24.66 min)**: 3.41 s load, 443.94 s semantic, **1001.54 s NAR**,
34.23 s VAE and exact 8,640,000-sample output. WeMM scored it **68** (clean
0.2935, coherent 0.9529, pleasant 0.7869); the detailed review found upper-range
noise, two transient clipping events and low-mid masking, so it was rejected.

A clean low-crest 60-second calibration (92 BPM, E-flat minor, no lo-fi/noise or
bright percussion transients) completed in **339.06 s**, measured a **-1.78 dBFS**
peak with zero clipped samples, and scored WeMM **99**.

The same clean condition at 180 seconds completed in **1474.21 s (24.57 min)**:
429.99 s semantic, **1010.79 s NAR**, 33.42 s VAE and exact 8,640,000 samples.
The peak was -0.575 dBFS with zero clipped samples; WeMM scored **100** (clean
0.9942, coherent 0.9965, pleasant 0.9991).

A dry 60-second vocal calibration (82 BPM, C minor, no reverb/delay, restrained
no-belting delivery) completed in **310.77 s**, produced zero clipped samples and
scored WeMM **100**, with vocal presence 0.9999.

The first 180-second vocal run completed in **1402.43 s (23.37 min)** but scored
**21** (clean 0.0144, coherent 0.5944, pleasant 0.0181, vocals 0.9971). It contained
46 clipped samples and near-silent sections at 30, 130 and 160 seconds, so it was
rejected. A native semantic probe ended at 684 tokens (27.4 s), confirming that the
adapter's forced continuation past EOS caused the late defect.

The corrected single-pass vocal run (`music_12_1`) used melody-mode automatic score
planning and an extended outro. It completed in **1488.80 s (24.81 min)**: 51.73 s
ABC, 286.51 s semantic, **1117.09 s NAR**, 33.39 s VAE and exact 8,640,000 samples.
The peak was -0.541 dBFS with **zero clipped samples** and no near-silent 10-second
section. WeMM scored **100** (clean 0.9987, coherent 0.9998, pleasant 0.9998,
vocals 0.9999). The detailed review still found a hard cut at 180 seconds through the
last lyric, so the artifact was not accepted as final.

A separate 10-minute throughput target was profiled on the same single-pass path.
One 4910-frame velocity pass took 18.9 s: 11.5 s attention, 1.87 s QKV and 5.39 s
MLP. MPS FP32 attention passed small-shape parity but drifted by 0.65 mean absolute
error on real activations; a full-FP32 simdgroup implementation passed parity but took
1.81 s per attention call. K32/K64 GEMM tiles, direct stores and an FP32 weight cache
were all slower. Removing repeated finite-value scans saved only 0.4 s per velocity.
None of those experiments was adopted; the verified baseline remains 24.81 minutes.

A 120-second melody-mode calibration completed in 758.22 seconds but scored 36
with 65 clipped samples and late harsh/crackling artifacts.

A piano-only 120-second calibration completed in 756.33 seconds but scored 49
with 104 clipped samples, so removing drums and bass did not fix the long-vocal
defect.

The first vocal run exposed an input-contract defect: the App5 ABC helper
repeated a two-bar phrase ten times, producing ten bars for a 10-second request.
The same over-dense score scored about 36 in the independent reference pipeline.
The helper now emits one real bar per array entry; the 10-second request has five
bars. The corrected one-pass artifact scored 99, measured −19.76 dBFS RMS and
contained zero PCM samples at the digital full-scale limit. The written review
still notes minor sibilance, low-end muddiness and compression as listening
caveats; the aggregate score does not remove them.

The parent weights were faulted and wired as 6.76 GiB under the 102.40 GiB
ceiling; the decoder reported 0.25 GiB weights and 1.44 GiB tiled workspace.
The host already had 2.92 of 4.00 GiB swap in use and nonzero lifetime compressor
counters before this server started; cwick ran in no-swap mode and wired its own
resident weights rather than changing host-wide VM settings. Browser autoplay
reached `currentTime=10`, `duration=10`, `ended=true` for both artifacts.

## Qwen4-35B-A3B-FP8: GPU single-step decode, end to end (2026-12-10)

The native FP8 MoE checkpoint runs whole — 40 layers mixing 30 Gated DeltaNet
recurrent layers with 10 full-attention layers, 256 experts top-8 with FP8-E4M3
experts dequantized on the fly and BF16 dense projections, a four-stream
hyper-connection and an n-gram (PLE) embedding on the second layer. Nothing is
pruned or requantized into a wider resident copy. It reuses the Qwen-ViT tower
shared with WeMM for text/image/video input and speaks its own chat template
(`encode_q4()`; `wemm_prompt_opts.q4`, DECISIONS §179).

The decode path encodes all 40 layers, both attention kinds, the MoE and the
output head into a **single Metal command buffer** with a serial encoder and
zero-copy activations. Building the step out of per-layer buffers was measured
and lost: one commit+wait is ~84 us and the hyper-connection mixers alone are
80 of them per token, so 40 layers cost 8–15 ms of pure round-trip latency.

| request | input | decode | prefill | note |
|---|---|---|---|---|
| 800-token text | chat | 34.34–34.97 tok/s | — | GPU single step; 200+ steps after warm-up |
| 8000-token text | chat | 33.93 tok/s | — | same binary and resident slot |
| 838-token prefill | chat | — | 105.4 tok/s | application boundary; server `prefill done:` log 113–117 at long context |
| three text interfaces | chat/responses/messages | — | — | HTTP 200, byte-identical output, 2124 chars, 37/37 brackets, `charset=UTF-8` |
| structured decision | systemone, criteria object | — | — | `choice:"a"`, p=0.929 |

The first decode divergence on the GPU path was a set of small per-layer norm
buffers going stale across the command-buffer boundary and reading back as zero,
which dropped `w` out of the `1 + w` RMSNorm and corrupted token ids (missing
brackets in generated HTML). It was fixed by consolidating all 40 layers' norms
into one resident MTLBuffer, `G.buf_normall` (~1.25 MiB), indexed by an offset
instead of a per-layer rebind (DECISIONS §194). The model residency gauge had
also read 0 because it was only wired for two other backends; it now reports 1
(§195). Both fixes were re-verified on a freshly restarted production instance:
the numbers above are that clean run, not a warm carry-over (§196).

`CWICK_Q4_GPU_STEP=0` falls back to the CPU-pool path (16.55–16.89 tok/s),
`CWICK_Q4_GPU_CHECK=1` compares the two paths, `CWICK_Q4_GPU_TIME=1` prints
per-step GPU time. The prefix snapshot is written grouped by state kind
(recurrent ssm/conv first, then full-attention K/V, then the PLE ring) with
`PFX_VERSION = 2`; `CWICK_PFX_Q4=1` makes a second turn with the same prefix hit
the snapshot (a 3573-token second turn went 32.0 s → 1.4 s, byte-identical output).
Reproduce with `tools/qtest.sh` and `tools/systemone-bench.sh`.


## Muse-Glimmer-1.5-30B-Uncensored: a dense BF16 roofline (2026-12-21)

The dense counterpart to the MoE backends: 52 text layers, no experts, and the
whole ≈55.46 GiB checkpoint resident and wired. A decode token reads the 52
layers (46.87 GiB) and the LM head (2.50 GiB) once — 53.0 GB against ≈400 GB/s
of memory bandwidth — so the ceiling for one step is ≈7.5 tok/s. The measured
146.9 ms/token (6.81 tok/s) sustains ≈361 GB/s, **90% of the bus**; the
whole-step Metal schedule (`mg_gdec`, one command buffer per layer group) closed
the gap from the earlier per-sublayer schedule at 2.6–4.0 tok/s without changing
precision.

| request | input | decode | prefill | note |
|---|---|---|---|---|
| 169-token text | chat | 5.88 tok/s (24 out), 6.81 steady | 101.9–109.8 tok/s | 177–187-token prompts; 1.70–1.77 s |
| 692-token text | chat | — | 146.3 tok/s (4.73 s) | prefill rises with chunk size: one weight row read per 64-token tile |
| 279-token decision | systemone | none | ≈111.8 tok/s (2.49 s) | one prefill, letter readout |
| 1024² image | messages | 65 output tokens | 144.5 tok/s | 50.6 s ViT encode (1296 rows) + 10.13 s prefill; ≈67.5 s end to end |
| 10 s video | chat | 28 output tokens | 139.9 tok/s | 37.7 s native decode + media encode; ≈55.0 s end to end |

Prefill is compute-bound rather than bandwidth-bound (five GEMMs per layer over
8–10 TFLOPS of BF16 MMA on the 64×64 / 64×128 tiles); decode is the roofline.
Reaching 20 tok/s would need ≈1.06 TB/s, or ≈14 GiB of weights at INT4, which the
quality rules forbid. Streaming framing is measured separately: thinking off
delivers the first delta at 1.62 s and 65 content frames for a 71-token answer,
with zero malformed UTF-8 payloads across text and image requests (the segmenter
holds an incomplete UTF-8 tail and skips the injected close record — see
[MUSE.md](MUSE.md) and `test_muse_stream_split`). GPU attention (`mgattnprobe`
max|d| ≤ 8.9e-8) and the half-activation MMA kernels (bit-identical, d = 0.0)
are documented with their A/B switches in [MUSE.md](MUSE.md).


## ACE-Music-V1-Flash through App5: requested 180 s vocal (2026-12-23)

The three-stage music backend on the same single-resident slot, measured on an
M3 Max 128 GiB with `--backend metal`. App5 uploaded `input/sample.mp3`, set
vocal / 180 s / 50 steps / seed 20260101, used WeMM to caption the source, and
reviewed the generated WAV through WeMM System One (clean / coherent / pleasant
plus vocal presence). The caption was then revised from the first review's
suggestion (dry close vocal, short room ambience, smooth consonants, controlled
peaks, clean noise floor) and regenerated with the same settings.

| run | generation | emitted | clean | coherent | pleasant | vocals | score |
|---|---|---|---|---|---|---|---|
| 1: fresh 2323 B caption, 863 B lyrics | 1126.06 s (18.77 min) | 180.000 s (4500 tokens) | 0.9592 | 0.9958 | 0.9947 | 0.9997 | 98 |
| 2: review-revised 2482 B caption, 704 B lyrics | 991.94 s (16.53 min) | 164.800 s (4120 tokens, early EOS) | 0.9687 | 0.9984 | 0.9966 | 0.9998 | **99** |

Run 2 breakdown from the job timing: plan 15.18 s, global LM 204.98 s
(plan+music 4120 tokens at 20.1 tok/s), tokenize + text towers 1.78 s, DiT flow
611.09 s (6 windows × 50 Euler steps = 300), decoder/vocoder 174.07 s (43
chunks), WAV 0.02 s; total 991.94 s with zero clipped samples (peak -1.19 dBFS).
The language model ended at token 4120 of the 4500-token (180 s at 25 fps)
budget, so the file is 164.8 s; the quality gate still scored it 99. Run 1 took
1126.06 s: global LM 234.14 s (4500 tokens at 19.2 tok/s), encode 1.65 s, flow
704.51 s (7 windows × 50 steps), decoder 185.73 s (47 chunks).

The single resident slot held the ACE weights (BF16: LM 3.63 GiB + loop state
0.19 GiB + DiT 5.47 GiB + decoder 0.67 GiB ≈ 10 GiB) during generation and
released them before loading WeMM for review: the switch took 21.8 s. Run 2
System One review used 4 questions / 12,687 prefill tokens in 287.7 s wall
(44.09 tok/s prefill); from submit to finished review took 1439 s (23.98 min),
of which generation was 991.94 s (16.53 min, under the 30-minute budget).
Output is a 48 kHz 16-bit stereo WAV, 31,641,644 bytes, 7,910,400 frames.


## ACE-Music-V1-Flash through App5: 180 s instrumental, review-driven iteration (2026-12-24)

Same single-resident-slot chain on M3 Max 128 GiB with `--backend metal`, starting
from `sh ./start.sh ace` (WeMM resident, ACE hot-switchable). App5 uploaded
`input/sample.mp3` (212.544 s), requested 180 s / 50 steps / seed 20260101,
instrumental mode, and reviewed the generated WAV through WeMM System One plus
a detailed chat review.

Two code fixes came directly out of this run:

1. `apps/music/app.js` `parseIdea()`: WeMM sometimes promotes `Instrumental Focus`,
   `Vocals` and `Vocal FX` out of the `style` string into top-level JSON keys.
   `addSections()` only merged the three headings, so `validateCaption()` rejected
   the caption and App5 paid for a second full WeMM captioning pass (~3.4 min).
   `addSections()` now merges those top-level field lines back under `Vocal Details`
   when absent; first-pass caption validation now succeeds.
2. `start.sh` `ace` branch: `ROOT` pointed at `./models/ACE-Music/`, which has no
   `config.json`, so startup failed with `no config.json or params.json`. It now
   keeps `./models/tencent/WeMM-Video-35BA3B` resident for App5 source-audio
   captioning and quality review, with `MUSIC_DIR` set to ACE for lazy hot switch.

Run 1 (fresh WeMM caption, 3255 B, "Echoes of Autumn", 118 BPM E-flat minor):
WeMM source-audio analysis 3m24s; ACE generation 1105.69 s (18.43 min, under the
30-minute budget): global LM 225.58 s, tokenize + text towers 1.79 s, DiT flow
694.64 s, decoder/vocoder 183.67 s, WAV 0.02 s. Output 4348 frames = 173.920 s
(25 fps, no early EOS), 48 kHz 16-bit stereo WAV, 33,392,684 bytes, sample peak
-1.19 dBFS, 0 clipped samples. Hot switch back to WeMM took 21 s; System One
(3 questions, 9727 prefill tokens) took 213 s: clean 0.994651, coherent 0.998556,
pleasant 0.997686 -> **100/100** (App5 gate >= 99). Detailed review (129 s)
still listed five minor issues (filter-sweep harshness, hi-hat masking, slight
drum quantization drift, low-level noise floor in quiet sections, mild transient
distortion at the 01:15 drum entry) and suggested side-chain compression,
16-18 kHz low-pass and tighter noise gating.

Run 2 feeds that suggestion back into `buildAudioCaptionPrompt()` via App5's
`correctCaptionFromReview()` path; the new WeMM caption (3130 B style, 2770 B
validated, "Echoes of Wandering Souls", 128 BPM D minor, lo-fi synthwave with
`side-chain compression`, `16-18kHz low-pass filter`, `noise gating` verbatim)
generated 1140.38 s (19.01 min) of 4775 frames = 191.000 s (no early EOS,
36,672,044 bytes, peak -1.19 dBFS, 0 clipped). System One at the time read clean
0.855999 / coherent 0.536751 / pleasant 0.826012 -> 74/100 and the detailed
review degenerated into garbled text; **that conclusion was overturned** by the
Metal concurrency fix below (the low score and gibberish were a GPU race, not a
caption-content problem).

Run 3 keeps Run 1's validated 3255 B caption structure (118 BPM E-flat minor)
and changes only five mild wording phrases that correspond to the audible
issues (restrained filter movement, warm mid-range support instead of high
sparkle, sparse soft hi-hat accents, unforced drum entry, natural reverb), same
seed and 50 steps: 1115219.886 ms (18.59 min), global LM 228.25 s, tokenize
1.85 s, DiT flow 701.15 s, decoder 183.95 s, WAV 0.02 s; 4337 frames = 173.480 s
(no early EOS), 33,308,204 bytes, peak -1.19 dBFS, 0 clipped. Its contemporaneous
54/100 and garbled review had the same root cause; after the fix it scored 100/100
with `issues: []`.

Observed stability risk: one `/v1/systemone` prefill died with SIGSEGV inside
`IOGPUMetalCommandBufferStorageDealloc` (report
`~/Library/Logs/DiagnosticReports/cwick-2026-12-24-161305.ips`) while the worker
threads were in `wemm_conv_channels`; restarting and replaying the identical
request succeeded in 213 s. The crash was reproduced later and fixed; see the
last section below.


## Metal concurrent batch page-view race: root cause of WeMM review variance (2026-12-24)

The exact same Run 1 WAV and identical `/v1/systemone` request scored 100/100
with valid JSON and five minor issues on the first pass, then 77/100 with garbled
detailed review when replayed an hour later. A 20-second slice (300 audio
embedding rows, 568 prompt tokens) isolated the non-determinism:

| configuration | repeated identical requests | prefill tok/s |
|---|---|---|
| default (concurrent encoder, fresh no-copy MTLBuffer per wrap) | clean 0.847914 / 0.922206 (0.978625 also seen) | 39.5 |
| `CWICK_METAL_BF16_BATCH=0` (WeMM Metal prefill off) | 0.977302 / 0.977302, identical embedding SHA256 | 25.6 |
| `CWICK_H3V_BATCH_SERIAL=1` (serial encoder probe) | 0.978625 x3, identical embedding SHA256 | 16.3 |
| **fix: cache `h3vm_wrap` views per 4 KiB page + concurrent encoder** | **0.978625 x3, identical embedding SHA256** | **37.4** |

Root cause: `h3vm_wrap()` in `src/h3v_gpu.m` created a new
`newBufferWithBytesNoCopy` MTLBuffer for every call over the same CPU page.
Metal hazard tracking is per buffer object, not per physical page, so when two
items of a single concurrent batch mapped `a`/`c` views onto the same 4 KiB page
(e.g. router output and the next layer's activation), the driver saw no
dependency and overlapping dispatches raced. Caching and reusing one MTLBuffer
per page (`H3VM_VIEW_CACHE 512`, cleared in `h3vm_views_release()`) makes the
hazard explicit: concurrency stays intact at ~5% throughput cost (39.5 ->
37.4 tok/s) and results become bit-identical. `make test` passes, zero-warning
build.

Re-reviewing all three full 180 s outputs after the fix (System One 200-231 s,
detailed review 110-121 s each):

| run | clean | coherent | pleasant | score | detailed issues |
|---|---|---|---|---|---|
| 1 | 0.994808 | 0.998322 | 0.997954 | **100** | `[]` (production-ready as-is) |
| 2 | 0.996699 | 0.998522 | 0.998256 | **100** | `[]` (no noise/clip/crackle/harshness/muddiness/dynamic issues) |
| 3 | 0.995019 | 0.998901 | 0.997017 | **100** | `[]` (clean and free of audible defects) |

Thus the five "minor issues" in Run 1's first detailed review, Run 2's 74/100
and Run 3's 54/100 were all manifestations of the same GPU race, not audio or
caption defects. Final accepted output is Run 3
(`output/app5-ace-perfect-instrumental-180s.wav`, 173.480 s, 18.59 min
generation, 100/100 with `issues: []`).

## Metal command-buffer completion race and 180 s vocal generation (2026-12-24)

The `IOGPUMetalCommandBufferStorageDealloc` / `IOGPUMetalCommandBufferStorageReset`
SIGSEGV was reproduced on the exact same transition (ACE generation complete ->
hot switch to WeMM -> `/v1/systemone` prefill), report
`~/Library/Logs/DiagnosticReports/cwick-2026-12-24-183953.ips`. The bounded
retain rings in `src/h3v_gpu.m` (64 command buffers, 256 buffers) were too small
for thousands of tiny GEMM submissions during a long audio prefill: a still
in-flight command buffer could be evicted from the ring while
`IOGPUMetalCommandBufferStorageReset` was walking its resource list. Clearing the
rings in `h3vm_views_release()` on a model switch had the same hazard.

Fix: grow the rings to 256 / 1024 and drain a slot only when its command buffer
is still in flight (`status < MTLCommandBufferStatusCompleted` ->
`waitUntilCompleted`), both on slot reuse and in `h3vm_cb_ring_clear()`. The
common case remains fully asynchronous; zero-warning build, `make test` PASS.
After the fix, three identical `/v1/systemone` calls on the same WAV returned
bit-identical probabilities with no crash.

A second crash on the same transition (report
`cwick-2026-12-24-225809.ips`, again on a long prefill after a hot switch) came
from the fixed 512-slot page-view cache in `h3vm_wrap()`: once a long audio
prefill mapped more than 512 pages, older slots were overwritten while their
MTLBuffer was still referenced by in-flight command buffers. Replaced with an
unbounded open-addressing hash cache (load factor 0.7, doubles on growth,
cleared after draining in `h3vm_views_release()` / `h3vm_shutdown()`). After
that fix, V3 re-review via `/v1/systemone` (274 s) returned 100 with
`issues: []`.

Vocal 180 s iteration (same `input/sample.mp3`, same WeMM reviewer, seed
20260101, 50 steps, `--backend metal`):

| run | caption / lyrics | generation | duration | clean / coherent / pleasant | vocals | score | detailed issues | low 20 ms / abrupt windows |
|---|---|---|---|---|---|---|---|---|
| V1 | WeMM caption + Chinese lyrics (garbled wording) | 1048.5 s (17.48 min) | 169.960 s | 0.977461 / 0.998813 / 0.998541 | 0.999880 | **99** | 5 (digital crackle, rhythmic stuttering, segmented vocal phrasing) | 6.44% / 1.44% |
| V2 | smooth legato / steady pulse wording + concise English lyrics | 1152.7 s (19.21 min) | 180.000 s | 0.979322 / 0.998462 / 0.997165 | 0.999722 | **99** | `[]` (professional-level vocal clarity, natural phrasing) | 5.07% / 0.47% |

V1 already met the 99-point probability threshold but failed the audible-defect
review; the objective drop/abrupt-window counts agreed with the reviewer's
"stuttering / segmented phrasing" finding (about 7-9x the clean instrumental
baseline). V2 changed only caption wording and lyric language/density and cut
abrupt windows by 3x (max adjacent-window jump 19.79x -> 7.73x), reaching
99/100 with `issues: []`. The effective wording -- original concise English
lyrics, smooth legato phrasing, even breath support, steady pulse without
stuttering or abrupt cut-offs -- was folded into the vocal caption prompt.
Accepted output: `output/app5-ace-perfect-vocal-180s.wav` (180.000 s, 48 kHz
16-bit stereo, 34,560,044 bytes, peak -1.19 dBFS, 0 clipped).


## ACE-Music-V1-Flash through App5: plan-caption conditioning, streamed 10-window timeline and 24-bit master (2026-12-24)

V3 keeps the V2 request fixed (`input/sample.mp3`, WeMM caption style 2814 B,
concise English lyrics 645 B / 117 lyric units, vocal, 180 s, 50 steps, seed
20260101) and changes only the inference/output implementation:

1. DiT condition caption follows the plan metadata: when the LM plan carries a
   usable caption it becomes the prompt condition, with the request caption as
   the fallback; BPM, key, time signature and duration are normalized before
   wrapping. The DiT prompt condition dropped from 601 tokens (V2) to 180
   tokens (V3).
2. Streamed flow timeline runs 51 forwards per window at 50 steps (one extra
   boundary forward per window), producing 10 windows x 51 = 510 forwards for
   4363 frames.
3. PCM export applies K-weighted track gain, a 4x-oversampled exponential-knee
   limiter (knee -2 dB, ceiling -0.01 dBFS) and writes 24-bit 48 kHz stereo
   WAV instead of 16-bit.

Measured V3: total 1,175,254 ms (19.59 min, under the 30-minute budget) --
plan + LM 221,888 ms (4363 tokens, 19.7 tok/s), tokenize + encode 990 ms, DiT
flow 767,079 ms (10 windows x 51 forwards, 50 steps), decoder/vocoder 182,621
ms, WAV 2,677 ms. Output 174.520 s (4363 frames, 97.0% of the 180 s request),
50,261,804 bytes, 24-bit stereo, peak -0.14 dBFS, 0 clipped samples. Hot
switch to WeMM and System One review (274 s): clean 0.999558, coherent
0.999878, pleasant 0.999908, vocals 0.999932 -> **100/100**; detailed review
(113 s) returned `issues: []`.

Musegauge 0.1.4 (`aesthetics.audiobox@1` + `clapscore.laion-music@1`, four
clips, 692.8 s total audio, CPU plugins, `--allow-unlocked` because the arm64
wheels ship no lock file, `--no-fetch` after weights were cached) rates V3
above V2 on the primary axes:

| metric | V2 vocal | V3 vocal | direction |
|---|---|---|---|
| Audiobox CE | 6.987 | **7.786** | +0.80 |
| Audiobox CU | 7.678 | **7.862** | +0.18 |
| Audiobox PC | **6.431** | 6.290 | -0.14 |
| Audiobox PQ | 8.236 | **8.266** | +0.03 |
| LAION-CLAP cosine | 0.365 | **0.536** | +0.17 |

The four-clip run means are CE 7.000, CU 7.455, PC 6.250, PQ 7.953 and
CLAP 0.389. Objective PCM analysis shows the tradeoff behind the plan-caption
conditioning and limiter: V3 is louder and more compressed (RMS -18.25 vs
-23.34 dBFS, crest 18.11 vs 22.15 dB), narrower (stereo correlation 0.908 vs
0.483, side RMS -25.61 vs -23.20 dBFS) and darker (spectral centroid 433.2 vs
1860.2 Hz, air >8 kHz energy 0.0059 vs 0.0992), with more adjacent-20 ms jumps
>12 dB (0.49% vs 0.12%, max 23.50 vs 18.39 dB). The reviewer gate and
musegauge both improve, while production complexity and transient/dynamics
metrics regress; accepted as V3 with that tradeoff recorded explicitly.
Accepted output: `output/app5-ace-v3-vocal-180s.wav` (174.520 s, 24-bit stereo,
50,261,804 bytes, peak -0.14 dBFS, 0 clipped).

## audio-aes comparison, score calibration, strict review prompt and the 15-minute budget (2026-12-24)

Environment: `--backend metal`, M3 Max (12P+4E / 40-core GPU / 128 GB). The App5
full chain is tested with the fixed `input/sample.mp3` (212.544 s, about
3.5 minutes of non-instrumental audio) through WeMM captioning -> ACE
generation -> hot switch to `WeMM-Video-35BA3B` for System One and detailed
review. External scorer: `/opt/anaconda3/bin/audio-aes <jsonl> --batch-size 8
--ckpt models/facebook/audiobox-aesthetics/checkpoint.pt`; each input line is
`{"path": ...}` and each
output line carries CE / CU / PC / PQ (1-10, 16 kHz mono 10 s windows). Results
are deterministic (V2 returned CE 6.987476825714111 in two separate runs).

| file | description | CE | CU | PC | PQ |
|---|---|---|---|---|---|
| `vocal2.wav` | V2 vocal 180 s, 50 steps, 16-bit | 6.987 | 7.678 | 6.431 | 8.236 |
| `vocal1.wav` | V1 vocal 170 s, 50 steps | 6.735 | 7.475 | 6.444 | 7.983 |
| `run1/2/3.wav` | instrumental 180 s, three runs | 6.434 / 7.604 / 6.870 | 7.273 / 8.108 / 7.615 | 5.843 / 6.149 / 6.115 | 7.732 / 8.450 / 8.070 |
| `input/sample.mp3` | reference input 212.5 s | 7.630 | 8.002 | 6.613 | 8.358 |
| `vocal3_s30.wav` | 30 steps, plan caption conditioning, 24-bit | 7.787 | 7.861 | 6.277 | 8.259 |
| `vocal4_s15.wav` | 15 steps (final), otherwise same as V3 | 7.789 | 7.849 | 6.241 | 8.234 |

Conclusions:
- audio-aes agrees with WeMM on ordering: V3/V4 beat V2 (CE +0.80, PQ +0.02),
  matching WeMM 100 vs 99; the V2 -> V3 tradeoff (louder/more compressed,
  darker spectrum) costs only 0.15 PC while CE/PQ gain.
- 50 -> 30 -> 15 steps: all four audio-aes axes move by <= 0.04 (CE +0.002,
  CU -0.012, PC -0.036, PQ -0.025), WeMM stays at 100, and generation time
  falls 19.59 -> 14.71 -> 10.83 minutes, meeting the 15-minute budget at 15 steps.
- audio-aes is insensitive to localized digital defects: degrading V2 with
  -30 dB broadband noise / 1.8x hard clipping / 1.2 kHz low-pass / a 60 ms
  dropout every 2 s / cutting to 60 s gives PQ 7.965 / 8.184 / 8.138 / 8.182 /
  8.116 (baseline 8.236, max drop 0.27) and CE mostly rises. It is a holistic
  aesthetic/production scorer, not a defect detector. WeMM's old 3 questions
  likewise returned `issues: []` for all 20 s degraded clips, and the added
  `artifacts` question reacts only to dropouts (0.527 vs 0.09-0.12 for the
  others, 0.118 clean). Pure-C objective PCM diagnostics (`wavstats` peak and
  clipping; `glitch2` and `rms1s` 20 ms low-energy/abrupt windows, per-second
  RMS and maximum single-sample jump) therefore remain an independent gate.

App5 scoring update (`apps/music/app.js`): System One now asks an additional
independent `artifacts` question (clicks, crackle, stuttering, brief dropouts,
glitches, abrupt cut-offs, hard clipping) alongside clean / coherent / pleasant
(plus vocals for vocal mode): `round((0.75 * mean(clean, coherent, pleasant) +
0.25 * (1 - artifacts)) * 100)`. Tightening the clean wording to "completely
free of audible defects, even brief ones" dropped clean from 0.98 to 0.127 and
the total to about 74 on clean audio, so that change was reverted and the
separate `artifacts` question kept (recorded, do not retry). V4 measured: clean
0.999528 / coherent 0.999885 / pleasant 0.999925 / artifacts 0.004068
(artifactFree 0.995932) / vocals 0.999942 -> **100/100**; System One took 375 s.

Strict detailed-review prompt calibration: the first strict QA prompt included
the title and the full caption and demanded not to default to an empty list; on
V4 it returned four issues ("0:00-0:28 silent intro / abrupt start", "missing
instrumental layer / lack of piano intro", "0:29-0:30 soft transition",
"1:52-1:53 subtle click"). Objective checks contradict them: per-second RMS over
0:00-0:28 is -19.6 to -26.6 dBFS (only 0:20-0:27 is a musical breakdown at -33
to -51 dBFS), and 1:52-1:53 RMS is -16.6 / -18.8 dBFS with a maximum
single-sample jump of 0.43 (-7.33 dBFS) at 113.56 s. The caption's arrangement
timeline made the model treat absent planned instruments and quiet passages as
defects. Calibration: blind review with no title or caption; explicitly do not
count arrangement, breakdowns, fades, or musical start/end at file boundaries
as defects; report only clearly audible technical defects; when none,
`issues: []` and `suggestion: "none"`. V4 re-review (94 s) returned
`issues: []` with suggestion `"none"`. On degraded clips the same prompt gives
`[]` for clean, -30 dB noise, 1.8x clipping and 1.2 kHz low-pass, and reports
"0:00-0:20 broadband background hiss" for the dropout clip (detects an anomaly
but misattributes it), consistent with the sensitivity limits above.

Final accepted output: `output/app5-ace-v4-vocal-180s.wav` (174.520 s, 48 kHz
24-bit stereo, 50,261,804 bytes, peak -0.16 dBFS, 0 clipped; generation 649,604
ms = 10.83 min: tokenize 1,000 ms / global LM 221,341 ms / DiT flow 238,924 ms /
vocoder 185,602 ms / WAV 2,736 ms, 4363 frames, flow_steps 15). The sibling
`app5-ace-v4-vocal-180s.review.json` stores the WeMM System One answers, the
detailed review, audio-aes and degraded-clip scores.

## 10-minute budget at 10 flow steps and ACE Metal view release (2026-12-25)

The budget tightened to 10 minutes. V4 (15 steps) took 10.83 minutes, so V5
kept the same caption, lyrics, seed 20260101, 180 s request and WeMM reviewer
and cut only the DiT flow to 10 steps. Result: generation 579,331 ms = 9.66
minutes (wall 583 s including submit); breakdown tokenize 1,039 ms / global LM
224,683 ms / DiT flow 164,640 ms / vocoder 186,282 ms / WAV 2,687 ms, 4363
semantic tokens, flow_steps 10. Output `output/app5-ace-v5-vocal-180s.wav`
(174.520 s, 48 kHz 24-bit stereo, 50,261,804 bytes, peak -0.18 dBFS, 0
clipped; glitch2 low20ms 11.80% / abrupt 1.13%, vs V4 11.78% / 1.08%).

Quality held at 10 steps:
- WeMM System One (356 s): clean 0.999651 / coherent 0.999903 / pleasant
  0.999890 / artifacts 0.003986 (artifactFree 0.996014) / vocals 0.999937
  -> **100/100**.
- Strict blind detailed review (104 s): `issues: []`, suggestion `"none"`,
  summary describes a clean studio-quality vocal with no hiss, clipping,
  distortion or dropouts.
- audio-aes in one run (V4 -> V5): CE 7.7890 -> 7.7859, CU 7.8494 -> 7.8428,
  PC 6.2412 -> 6.2074, PQ 8.2340 -> 8.2165 (all deltas <= 0.034), so the
  step reduction 15 -> 10 does not register as an aesthetic regression.

Stability root cause found while reviewing V5: the first `/v1/systemone` after
generation and the hot switch back to WeMM aborted with SIGABRT inside
`h3vm_wrap` -> `newBufferWithBytesNoCopy` -> IOGPUMetalBuffer init ->
`objc_storeWeak`. `music_model_close()` returned early for the ACE backend
before `if (m->gpu_adopted) h3v_gpu_views_release()`, and ACE never sets
`gpu_adopted` (it wraps weight pointers on demand). Its no-copy weight and
scratch views, the scratch buffer/command-buffer rings and the adopted-span
table therefore survived the unmapping of ACE shards; WeMM's next prefill
reused those virtual addresses and hit stale cache entries. Fix in
`src/music.c`: call `h3v_gpu_views_release()` for ACE (and adopted models)
before any backend closes or unmaps its shards. After rebuild and restart the
same review completed without a crash; `make test` 994 ok PASS.

`app5-ace-v5-vocal-180s.review.json` stores the V5 timing, WeMM System One
answers, strict detailed review, same-run audio-aes V4/V5 values and PCM stats.
`apps/music/app.js` `defaultSteps()` now returns 10 for ACE (UI text updated to
10 steps / 11 forwards per window), so the App5 default also fits the 10-minute
budget; `tests/test_cwick.c` asserts the new default.
