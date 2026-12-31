# Makefile — CWICK: full-model C runtime + OpenAI-compatible server.
#
# Targets:
#   make            build the cwick binary
#   make test       build and run the end-to-end verification suite
#   make probe      build tools/pf8probe (GLM FP8 dequantization semantics)
#   make clean

# The generated-asset rule below comes first, which would otherwise make
# `make` build only that file: keep the binary as the default goal.
.DEFAULT_GOAL := cwick

CC      ?= clang
CFLAGS   = -O2 -Wall -Wextra -fobjc-arc -I src -DACCELERATE_NEW_LAPACK -DACCELERATE_LAPACK_ILP64
LDFLAGS  = -framework Accelerate -lpthread -framework Metal -framework Foundation \
           -framework CoreImage -framework ImageIO -framework CoreGraphics \
           -framework VideoToolbox -framework CoreMedia -framework CoreVideo \
           -framework AudioToolbox -framework AVFoundation \
           -lsqlite3 -lcurl

SRCS = src/util.c src/json.c src/mem.c src/log.c src/logcap.c src/auth.c src/model.c \
       src/safetensors.c \
       src/ds_tables.c src/ds_quant.c src/ds_ops.c src/ds_model.c src/ds_engine.c \
       src/ds_prompt.c src/mm_model.c src/mm_engine.c src/mm_prompt.c \
       src/q35_model.c src/q35_engine.c src/q35_prompt.c src/q35_gpu.c src/q35_shader.c \
       src/q4_gpu.c src/q4_gpu_shader.c \
       src/q4_model.c src/q4_forward.c src/q4_engine.c \
       src/h3.c src/h3_gpu.c src/h3_gpu.m \
       src/h3v.c src/h3v_lora.c src/h3v_gpu.c src/h3v_gpu.m src/h3v_vae.c src/h3v_audio.c src/h3v_mp4.m \
       src/ik.c src/ik_vision.c src/ik_engine.c src/ik_prompt.c \
       src/wemm_prompt.c src/wemm_media.c src/wemm_model.c src/wemm_engine.c \
       src/wemm_vision.c src/wemm_audio.c src/wemm_decode.m \
       src/spine.c src/tensor.c src/pool.c \
       src/attention.c src/moe.c src/engine.c src/sample.c src/tokenizer.c src/nc_tok.c src/nc_model.c src/nc_forward.c src/nc_vision.c src/nc_prompt.c src/nc_engine.c src/nc_drafter.c src/mg_model.c src/mg_vision.c src/mg_prompt.c src/mg_engine.c src/mo_model.c src/mo_vision.c src/mo_prompt.c src/mo_engine.c src/tools.c \
       src/setup.c src/stream.c src/prof.c src/metrics.c src/pfx.c src/metal.c \
       src/metal_shader.c src/metal_objc.m src/qr.m src/q35_gpu.m src/q4_gpu.m src/webui.c src/webui_embed.c \
       src/rt_torch.c src/rt_thinker.c src/rt_audio.c src/rt_dsp.c src/rt_hift.c src/rt_flow.c \
       src/rt_talker.c src/rt_vad.c src/rt_realtime.c src/ws.c \
       src/models.c src/store.c src/server.c src/jev.c src/hub.c src/music.c src/yue2.c \
       src/ace_decoder.c src/ace_lm.c src/ace_dit.c src/yue2_text.m src/yue2_model.c src/yue2_vae.c src/main.c
HDRS = src/cwick.h src/util.h src/json.h src/log.h src/logcap.h src/auth.h src/mem.h \
       src/metrics.h src/models.h src/store.h src/hub.h src/music.h src/yue2.h src/ace_decoder.h src/ace_lm.h src/ace_dit.h \
       src/tools.h src/pfx.h src/webui.h src/qr.h src/jev.h \
       src/ds.h src/ds_ops.h src/ds_model.h src/ds_engine.h src/ds_prompt.h src/sample.h \
       src/mm.h src/mm_engine.h src/mm_prompt.h \
       src/q35.h src/q35_engine.h src/q35_prompt.h src/q35_gpu.h src/q4.h src/q4_gpu.h src/q4_engine.h src/h3.h src/h3_gpu.h \
       src/ik.h src/ik_engine.h src/ik_prompt.h src/wemm_media.h src/wemm_prompt.h \
       src/wemm.h src/wemm_engine.h src/wemm_vision.h src/wemm_audio.h src/wemm_decode.h \
       src/h3v.h src/h3v_lora.h src/h3v_gpu.h src/h3v_internal.h \
       src/nc_model.h src/nc_vision.h src/nc_prompt.h src/nc_engine.h src/nc_forward.h src/nc_tok.h src/nc_unicode.h src/mg.h src/mg_prompt.h src/mg_engine.h src/mo.h \
       src/rt_torch.h src/rt_thinker.h src/rt_audio.h src/rt_dsp.h src/rt_hift.h src/rt_flow.h \
       src/rt_talker.h src/rt_vad.h src/rt_realtime.h src/ws.h

# The chat UI and apps are compiled into the binary (see src/webui.h).
# web/ and apps/ are the source of truth; src/webui_embed.c is generated and
# committed, so a plain checkout builds without Python. The generator is C
# (tools/embed_web.c) and is built on demand; the rule only fires after an edit.
WEB_SRC = web/index.html web/app.css web/app.js web/login.html
APP_SRC = $(shell find apps -type f 2>/dev/null)
EMBED   = tools/embed_web

$(EMBED): tools/embed_web.c
	$(CC) -O2 -Wall -Wextra -o $@ tools/embed_web.c

src/webui_embed.c: $(WEB_SRC) $(APP_SRC) $(EMBED) tools/embed_web.c
	./$(EMBED)

cwick: $(SRCS) $(HDRS)
	$(CC) $(CFLAGS) -o $@ $(SRCS) $(LDFLAGS)

TEST_SRCS = src/util.c src/json.c src/mem.c src/log.c src/logcap.c src/auth.c src/model.c \
            src/safetensors.c \
            src/ds_tables.c src/ds_quant.c src/ds_ops.c src/ds_model.c src/ds_engine.c \
       src/ds_prompt.c src/mm_model.c src/mm_engine.c src/mm_prompt.c \
       src/q35_model.c src/q35_engine.c src/q35_prompt.c src/q35_gpu.c src/q35_shader.c \
       src/q4_model.c src/q4_forward.c src/q4_engine.c \
       src/q4_gpu.c src/q4_gpu_shader.c \
            src/h3.c src/h3_gpu.c src/h3_gpu.m \
            src/h3v.c src/h3v_lora.c src/h3v_gpu.c src/h3v_gpu.m src/h3v_vae.c src/h3v_audio.c src/h3v_mp4.m \
            src/ik.c src/ik_vision.c src/ik_engine.c src/ik_prompt.c \
       src/wemm_prompt.c src/wemm_media.c src/wemm_model.c src/wemm_engine.c \
       src/wemm_vision.c src/wemm_audio.c src/wemm_decode.m \
            src/spine.c src/tensor.c src/pool.c \
            src/attention.c src/moe.c src/engine.c src/sample.c src/tokenizer.c src/nc_tok.c src/nc_model.c src/nc_forward.c src/nc_vision.c src/nc_prompt.c src/nc_engine.c src/nc_drafter.c src/mg_model.c src/mg_vision.c src/mg_prompt.c src/mg_engine.c src/mo_model.c src/mo_vision.c src/mo_prompt.c src/mo_engine.c src/tools.c \
            src/setup.c src/stream.c src/prof.c src/metrics.c src/pfx.c src/metal.c \
            src/metal_shader.c src/metal_objc.m src/qr.m src/q35_gpu.m src/q4_gpu.m src/webui.c src/webui_embed.c \
            src/rt_torch.c src/rt_thinker.c src/rt_audio.c src/rt_dsp.c src/rt_hift.c src/rt_flow.c \
       src/rt_talker.c src/rt_vad.c src/rt_realtime.c src/ws.c \
            src/models.c src/store.c src/server.c src/jev.c src/hub.c src/music.c src/yue2.c \
            src/ace_decoder.c src/ace_lm.c src/ace_dit.c src/yue2_text.m src/yue2_model.c src/yue2_vae.c tests/test_cwick.c

test: $(TEST_SRCS) $(HDRS)
	@if command -v node >/dev/null 2>&1; then \
		node --check apps/music/app.js; \
	else \
		echo "note: node not found; skipped JS syntax check"; \
	fi
	$(CC) $(CFLAGS) -o tests/test_cwick $(TEST_SRCS) $(LDFLAGS)
	./tests/test_cwick

# tools/pf8probe settles the GLM FP8 E4M3 dequantization direction from
# checkpoint bytes (see docs/PRECISION.md). It links the same objects as the
# test binary because the safetensors loader reaches into mem/metrics.
probe: tools/pf8probe.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/pf8probe tools/pf8probe.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# ncprobe: verify the NemoChonk weight layout, geometry and MXFP4 decoding.
ncprobe: tools/ncprobe.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/ncprobe tools/ncprobe.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# ncmxfp4bench: single-token vs multi-token MXFP4 GEMV timing.
ncmxfp4bench: tools/ncmxfp4bench.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/ncmxfp4bench tools/ncmxfp4bench.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# nckgemv: prove the k-row GEMV is bit-identical to k scalar matvecs.
nckgemv: tools/nckgemv.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/nckgemv tools/nckgemv.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# ncforwardtest: numeric smoke test of the NemoChonk forward path.
ncforwardtest: tools/ncforwardtest.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/ncforwardtest tools/ncforwardtest.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# gpubench: raw Metal GEMV/MMA throughput probes for the NemoChonk shapes.
gpubench: tools/gpubench.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/gpubench tools/gpubench.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# ncvisionprobe: run the NemoChonk image tower on a sample and report shape/stats.
ncvisionprobe: tools/ncvisionprobe.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/ncvisionprobe tools/ncvisionprobe.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# toolprobe: cwick_tools_extract on raw text, to tell a bad generation from a
# bad extraction without loading a model.
toolprobe: tools/toolprobe.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/toolprobe tools/toolprobe.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

aceprobe: tools/aceprobe.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/aceprobe tools/aceprobe.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

acewire: tools/acewire.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/acewire tools/acewire.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

ace_latdecode: tools/ace_latdecode.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/ace_latdecode tools/ace_latdecode.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

ace_bench: tools/ace_bench.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/ace_bench tools/ace_bench.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

ace_song: tools/ace_song.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/ace_song tools/ace_song.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

ace_velprobe: tools/ace_velprobe.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/ace_velprobe tools/ace_velprobe.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

ace_frameprobe: tools/ace_frameprobe.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/ace_frameprobe tools/ace_frameprobe.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

ace_encprobe: tools/ace_encprobe.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/ace_encprobe tools/ace_encprobe.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

ace_ditprobe: tools/ace_ditprobe.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/ace_ditprobe tools/ace_ditprobe.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

ace_genprobe: tools/ace_genprobe.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/ace_genprobe tools/ace_genprobe.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

ace_tokprobe: tools/ace_tokprobe.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/ace_tokprobe tools/ace_tokprobe.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

ace_lmprobe: tools/ace_lmprobe.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/ace_lmprobe tools/ace_lmprobe.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# tokprobe: per-token decode against whole-sequence decode. The stream sink
# decodes one token at a time; a difference here is text a streaming client
# sees and a non-streaming client does not.
tokprobe: tools/tokprobe.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/tokprobe tools/tokprobe.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# Tools-only probe (no cwick objects): is the cost between commit and the GPU
# starting paid per buffer, per page, or not at all when the backing store is a
# device allocation instead of a file mapping?
mtlresprobe: tools/mtlresprobe.m
	$(CC) -O2 -Wall -Wextra -fobjc-arc -o tools/mtlresprobe \
		tools/mtlresprobe.m -framework Metal -framework Foundation

# Block-by-block comparison of two float streams (CPU vs GPU layer residuals).
rdiff: tools/rdiff.c
	$(CC) -O2 -Wall -Wextra -o tools/rdiff tools/rdiff.c -lm

# Single-worker column-kernel benchmark: FP8 block-scaled vs BF16, for the
# Qwen4 routed-expert pre-dequantisation decision.
gemvbench: tools/gemvbench.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/gemvbench tools/gemvbench.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# GPU lower bound for one Qwen4 decode token: binds the real projections of a
# token, encodes them into command buffers, reports GPU time. Measurement only;
# no inference path uses it.
q4gpufloor: tools/q4gpufloor.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/q4gpufloor tools/q4gpufloor.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# BF16 GEMM A/B: the GPU kernel against the CPU pool path, on the shapes the
# Qwen4 prefill walk issues. Measurement only; no inference path uses it.
bf16gemm: tools/bf16gemm.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/bf16gemm tools/bf16gemm.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# Muse-Glimmer prefill attention: GPU kernel against a scalar reference on the
# real cache layout, with causal and sliding-window masks. Measurement only.
mgattnprobe: tools/mgattnprobe.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/mgattnprobe tools/mgattnprobe.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# Prefill-attention A/B: the Metal kernels against a scalar reference, at the
# real chunk and context shapes. Measurement only.
q4attn: tools/q4attn.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/q4attn tools/q4attn.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# Grouped routed-expert GEMM leaf (block-scaled FP8, matrix units) against a
# scalar reference, at the real expert shapes. Measurement and numerics only.
fp8blkmoe: tools/fp8blkmoe.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/fp8blkmoe tools/fp8blkmoe.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# Row structure of a float dump: where the exactly-zero rows are. This is what
# turned "the grouped MoE output disagrees" into "the first 1021 of 1800 expert
# rows were never written" (§177). No dependencies, so it builds in a second.
f32rows: tools/f32rows.c
	$(CC) -O2 -o tools/f32rows tools/f32rows.c -lm

# Text-only smoke test for the realtime decoder (see tools/rtthink.c).rtthink: tools/rtthink.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/rtthink tools/rtthink.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# Token golden-vector probe for the Inkling checkpoint (tokenizer only).
iktok: tools/iktok.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/iktok tools/iktok.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# Ear smoke test: log-mel + audio tower + projector (see tools/rtear.c).
rtear: tools/rtear.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/rtear tools/rtear.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# WAV in, answer out: the audio rows really replace the <|audio|> embeddings
# in front of the 64-layer decoder (see tools/rtlisten.c).
rtlisten: tools/rtlisten.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/rtlisten tools/rtlisten.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# Flow smoke test: speech tokens to mel, scored against a voice prompt
# (see tools/rtflow.c).
rtflow: tools/rtflow.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/rtflow tools/rtflow.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# Vocoder smoke test: a voice prompt's mel back to 24 kHz audio
# (see tools/rthift.c).
rthift: tools/rthift.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/rthift tools/rthift.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# Whole talker: text to 24 kHz audio, with the per-stage timings
# (see tools/rtsay.c).
rtsay: tools/rtsay.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/rtsay tools/rtsay.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# WebSocket client for /v1/realtime: streams a WAV in, prints every server
# event with a client-side timestamp, writes the reply audio out.
rtws: tools/rtws.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/rtws tools/rtws.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# VAD A/B harness: same synthetic signal through both decision rules
# (see tools/rtvad.c). Links only the state machine, no model or server.
rtvad: tools/rtvad.c src/rt_vad.c src/rt_vad.h
	$(CC) -O2 -Wall -Wextra -I src -o tools/rtvad \
		tools/rtvad.c src/rt_vad.c -lm

# The GPU-vs-CPU decode-step prototype for the dense checkpoint: same shape
# mix, same number of commit+waits a real layer would make (see DECISIONS §61).
gemvstep: tools/q35step.c $(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/q35step tools/q35step.c \
		$(filter-out tests/test_cwick.c,$(TEST_SRCS)) $(LDFLAGS)

# tools/h3vprobe runs one MiniMax-H3 clip without the HTTP server, which is the
# only way to see which stage is wrong: the endpoint reports a job state, not a
# tensor. CWICK_H3V_STEPS=1 makes a wiring check cost one sampling step.
h3vprobe: tools/h3vprobe.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/h3vprobe tools/h3vprobe.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

# tools/h3vencprobe encodes one RGB frame with the visual VAE encoder and dumps
# the latent, so the first-frame conditioning path can be checked in isolation.
h3vencprobe: tools/h3vencprobe.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/h3vencprobe tools/h3vencprobe.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

# Muxer-only regression: synthetic pixels and PCM, no checkpoint and no DiT.
h3vmuxprobe: tools/h3vmuxprobe.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/h3vmuxprobe tools/h3vmuxprobe.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

# Verify the TaoMate-R1 LoRA loader and activation-side update against the
# real adapter shards, no base model needed.
h3vloraprobe: tools/h3vloraprobe.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/h3vloraprobe tools/h3vloraprobe.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

h3vloraperf: tools/h3vloraperf.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/h3vloraperf tools/h3vloraperf.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

# Compile the video shader and compare its kernels with CPU loops, no weights.
h3vgpuprobe: tools/h3vgpuprobe.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/h3vgpuprobe tools/h3vgpuprobe.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

# Time the production video-DiT attention kernel at the real sequence shape.
h3vattnbench: tools/h3vattnbench.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/h3vattnbench tools/h3vattnbench.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

# Native WeMM-Video media-tower probe.
tools/wemmmediaprobe: tools/wemmmediaprobe.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/wemmmediaprobe tools/wemmmediaprobe.c $(filter-out src/main.c,$(SRCS)) $(LDFLAGS)
wemmmediaprobe: tools/wemmmediaprobe

# Native WeMM-Video text prefill/logit probe.
tools/wemmprobe: tools/wemmprobe.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/wemmprobe tools/wemmprobe.c $(filter-out src/main.c,$(SRCS)) $(LDFLAGS)
wemmprobe: tools/wemmprobe

# Native YuE2 fixed-prefix logits probe.
yue2prefillprobe: tools/yue2prefillprobe.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/yue2prefillprobe tools/yue2prefillprobe.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

# Native YuE2 fixed-token AR step probe.
yue2stepprobe: tools/yue2stepprobe.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/yue2stepprobe tools/yue2stepprobe.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

# Native YuE2 stage-by-stage generation probe.
yue2probe: tools/yue2probe.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/yue2probe tools/yue2probe.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

# Native YuE2 multi-tile VAE bounds probe.
yue2vaeprobe: tools/yue2vaeprobe.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/yue2vaeprobe tools/yue2vaeprobe.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

# YuE2 attention dot-product throughput and numerical error.
tools/yue2attnbench: tools/yue2attnbench.c
	$(CC) -O2 -Wall -o $@ tools/yue2attnbench.c

# Native Music3 checkpoint/open/generation probe.
musicprobe: tools/musicprobe.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/musicprobe tools/musicprobe.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

# Read the MiniMax-M3.1-Flash quantizer constants out of the shards and print
# what a decoded weight looks like (see the header comment in the source).
mmprobe: tools/mm_probe.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/mm_probe tools/mm_probe.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

# tools/ds_gemvbench measures the DeepSeek quantized GEMVs on their own, so a
# decode step's cost can be split into "bytes per second" and "MACs per
# second" without a 237 GiB checkpoint in the way.
bench: tools/ds_gemvbench.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/ds_gemvbench tools/ds_gemvbench.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

# tools/ds_run and tools/ds_layertest recompute whole DeepSeek blocks from the
# shard bytes and compare them against the engine's own trace, which is the only
# check that catches a wiring mistake between the primitives (a GEMV can be
# right on its own and still be fed the wrong row range). ds_layertest drives
# ds_run as a child process, so both have to exist and be current together.
layercheck: tools/ds_run tools/ds_layertest

tools/ds_run: tools/ds_run.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o $@ tools/ds_run.c $(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

tools/ds_layertest: tools/ds_layertest.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o $@ tools/ds_layertest.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

# tools/mm_decodeprobe measures the two ceilings a decode step is scored
# against: resident-memory read bandwidth, and the shards' pread bandwidth with
# every thread on one file vs spread across files. No model and no kernels, so
# it builds on its own.
mmdecodeprobe: tools/mm_decodeprobe.c
	$(CC) -O2 -Wall -Wextra -o tools/mm_decodeprobe tools/mm_decodeprobe.c

# tools/jevprobe answers "can this checkpoint answer a decision?" from its
# tokenizer alone: the endpoint reads one token per option letter, and whether
# a letter is one token is a property of the tokenizer. No weights load.
jevprobe: tools/jevprobe.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o tools/jevprobe tools/jevprobe.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)

clean:
	rm -f cwick tests/test_cwick $(EMBED) tools/pf8probe tools/ds_gemvbench
	rm -f tools/ds_run tools/ds_layertest tools/mm_decodeprobe tools/jevprobe
	rm -f tools/h3vprobe tools/h3vencprobe tools/h3vmuxprobe tools/h3vgpuprobe tools/h3vattnbench tools/h3vloraprobe tools/h3vloraperf
	rm -f tools/wemmprobe tools/wemmmediaprobe tools/yue2probe tools/yue2vaeprobe tools/yue2prefillprobe tools/yue2stepprobe tools/yue2attnbench
	rm -rf /tmp/cwick-test-*

.PHONY: test clean probe h3vprobe h3vencprobe h3vmuxprobe h3vgpuprobe h3vattnbench h3vloraprobe h3vloraperf wemmprobe wemmmediaprobe yue2probe yue2vaeprobe yue2prefillprobe yue2stepprobe musicprobe bench layercheck mmdecodeprobe jevprobe

# Drive the MiniMax-M3.1-Flash port on its own (see the header in the source).
# bf16/fp16 dot-product throughput, one thread. Needs -march because bf16 is an
# optional feature the default target does not enable; fp16 is not, which is
# itself part of the answer this tool exists to give.
tools/bfdotbench: tools/bfdotbench.c
	$(CC) -O2 -Wall -march=armv8.2-a+bf16 -o $@ tools/bfdotbench.c

# Attention kernels at the shape qwen3.5 runs: the score pass and the output
# pass, hand-written against cblas, same MAC count. This is the tool that
# decided the rewrite -- it prints GMAC/s for each, one thread.
tools/attnbench: tools/attnbench.c
	$(CC) -O2 -Wall -Wno-deprecated-declarations -o $@ tools/attnbench.c \
		-framework Accelerate

tools/mm_run: tools/mm_run.c $(filter-out src/main.c,$(SRCS)) $(HDRS)
	$(CC) $(CFLAGS) -o $@ tools/mm_run.c \
		$(filter-out src/main.c,$(SRCS)) $(LDFLAGS)
