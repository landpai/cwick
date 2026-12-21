/* mg.h — Muse-Glimmer-1.5-30B multimodal backend.
 *
 * A dense 52-layer BF16 decoder (hidden 6656, 32 query heads, 2 KV heads,
 * head_dim 128) whose attention mix is three sliding-window layers (2048-token
 * window) followed by one full-attention NoPE layer. Each attention output is
 * gated by sigmoid(gate_proj(x)), Q and K are RMS-normalised per head (Q then
 * scaled by 3.87), the decoder norms are "centred" (x * (1 + w)) with two
 * different eps values, and the final logits are tanh-softcapped at 20.
 *
 * Images and video run through a 50-layer ViT (hidden 1536, 16 heads,
 * head_dim 96, patch 14, temporal pair 2), are merged 2x2 by pixel shuffle,
 * then projected 6144 -> 4096 -> 6656 and RMS-normalised before their rows
 * replace the <|patch|> / <|video|> placeholder tokens of the prompt.
 *
 * Everything is resident: the checkpoint is 56 GiB and the memory plan faults
 * it in and wires it when the host ceiling allows, so decode reads RAM rather
 * than the SSD.
 *
 * Output is the checkpoint's own `to=ROLE` record grammar, not a `<think>`
 * marker: `to=self` is reasoning, `to=user`/`to=commentary` is content, any
 * other recipient is a tool call. `muse_stream_segment` in server.c is the one
 * place that classifies it; it holds an incomplete UTF-8 tail across deltas and
 * skips a leading close record, so every streamed delta is valid JSON text
 * (see docs/MUSE.md).
 */
#ifndef CWICK_MG_H
#define CWICK_MG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "cwick.h"
#include "mem.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MG_MAX_LAYERS 64
#define MG_MAX_VLAYERS 64

/* Prompt control ids (tokenizer.json added_tokens). */
#define MG_TOK_BOS 200000
#define MG_TOK_EOS 200001
#define MG_TOK_EOM 200007
#define MG_TOK_EOT 200008
#define MG_TOK_PAD 200018
#define MG_TOK_START 200022
#define MG_TOK_MESSAGE 200023
#define MG_TOK_IMAGE_START 200080
#define MG_TOK_IMAGE_END 200081
#define MG_TOK_VID_START 200082
#define MG_TOK_VID_END 200083
#define MG_TOK_VID_SEP 200087
#define MG_TOK_IMAGE 200090
#define MG_TOK_VIDEO 200091
#define MG_TOK_PATCH 200092

typedef struct mg_layer {
    const uint16_t *q, *k, *v, *o, *gate;
    const uint16_t *mlp_gate, *mlp_up, *mlp_down;
    const uint16_t *in_norm, *post_attn_norm, *pre_ff_norm, *post_ff_norm;
    /* Centred weights (1 + bf16(w)) converted once at load: the hot norm
     * path uses them directly instead of re-decoding bf16 per element. */
    float *in_norm_c, *post_attn_norm_c, *pre_ff_norm_c, *post_ff_norm_c;
    bool sliding;
    bool nope;
} mg_layer;

typedef struct mg_vlayer {
    const uint16_t *q, *k, *v, *o, *fc1, *fc2;
    const uint16_t *qb, *kb, *vb, *ob, *fc1b, *fc2b;
    float *n1w, *n1b, *n2w, *n2b;
} mg_vlayer;

/* One device buffer + byte offset a q35m_* kernel can bind. */
typedef struct {
    void *b;
    size_t o;
} mg_gbuf;

/* Device decode state: the whole single-row step encoded into the q35m
 * command buffer, using the Muse kernels in q35_shader.c. Activations live in
 * one shared arena, norm weights and rope tables in two more shared buffers,
 * and the weight matrices and KV layers are adopted from the checkpoint and
 * KV arena. NULL/on=0 keeps the CPU path. */
typedef struct mg_gdec {
    int on;
    int owned;         /* this engine brought the q35m runtime up */
    mg_gbuf embed;
    mg_gbuf head;
    mg_gbuf w[MG_MAX_LAYERS][8];
    mg_gbuf kc[MG_MAX_LAYERS], vc[MG_MAX_LAYERS];
    mg_gbuf rope_cos, rope_sin;
    mg_gbuf n_in[MG_MAX_LAYERS], n_pa[MG_MAX_LAYERS];
    mg_gbuf n_pf[MG_MAX_LAYERS], n_po[MG_MAX_LAYERS];
    mg_gbuf n_final;
    void *normbuf;
    void *ropebuf;
    void *arena;
    float *arena_h;
    size_t arena_bytes;
    /* byte offsets into the shared activation arena (256-byte aligned) */
    size_t o_x, o_xn, o_q, o_kg, o_vg, o_gate, o_att, o_down;
    size_t o_mg, o_mu, o_score, o_part, o_logits;
} mg_gdec;

typedef struct mg_model {
    cwick_safetensors saf;
    char root[1024];
    bool opened;

    /* text geometry */
    int64_t H, inter, L, V, n_heads, n_kv, hd;
    float rms_eps, post_eps;
    float rope_theta;
    float qk_scale;
    float logit_mult, logit_softcap;
    int64_t window;

    const uint16_t *embed, *head;
    float *final_norm;   /* [H] f32 */
    mg_layer layers[MG_MAX_LAYERS];

    /* vision geometry */
    int64_t vH, vI, vLayers, vHeads, vhd, vPatch, vTemporal, vMerge;
    int64_t vPosSide;       /* learned position table side (32) */
    int64_t vWindowPatch;   /* window size in patch units (32) */
    int64_t vOut;           /* out_hidden_size (6144) */
    int64_t vProj;          /* projector_hidden_size (4096) */
    const uint16_t *v_patch_embed, *v_pos_embed;
    const uint16_t *v_adapter_fc1, *v_adapter_fc2, *v_proj;
    const uint16_t *v_ln_pre_w, *v_ln_pre_b, *v_ln_post_w, *v_ln_post_b;
    mg_vlayer vlayers[MG_MAX_VLAYERS];

    /* KV caches: per layer [n_kv][cap][hd] f32, contiguous so one head's
     * keys are a plain [cap][hd] matrix for cblas. */
    float **kc, **vc;
    float *kv_arena;        /* one allocation for every layer */
    void *kv_map;           /* mmap backing kv_arena when used */
    size_t kv_map_bytes;
    int64_t kv_layer_bytes; /* n_kv * cap * hd floats */

    /* rope tables: cos/sin [cap][hd/2] f32 */
    float *rope_cos, *rope_sin;

    /* scratch */
    int64_t cap;
    int64_t pos;
    float *x, *xn, *q, *kg, *vg, *att, *gate, *mlp_g, *mlp_u, *mlp_d;
    float *score;            /* [128][cap] attention query tile */
    float *logits;           /* [V] */
    float *vexp;             /* [inter] vector-exp scratch for SiLU/gate */

    uint64_t resident_bytes;
    mg_gdec *gdec;      /* device single-row decode, NULL when unavailable */
} mg_model;

/* Chunk rows per prefill pass. */
/* Positions per prefill pass. Weights are read once per pass, so a wider pass
 * amortises them; the measured optimum is ~1024 rows (2048 re-reads the
 * activation tile past the SLC and loses what it gained). Attention tiles its
 * queries at 128, so the score buffer stays 128 x keys at any context. */
#define MG_CHUNK 1024

/* Parse config.json into a spec (used by the catalog and the switch dry run). */
cwick_status mg_spec_fill(void *root, void *cfg, const char *dir,
                          cwick_model_spec *spec, cwick_error *err);

int mg_model_open(mg_model *m, const char *root, int64_t capacity,
                  cwick_error *err);
void mg_model_close(mg_model *m);
void mg_model_reset(mg_model *m);
/* Adopt the loaded weights and KV arena into the device decode path, then
 * commit the residency set once (both are no-ops without the Metal path). */
void mg_model_open_device(mg_model *m);
int mg_model_warm_device(mg_model *m);

/* Run n positions from absolute pos0. `embeds` (optional) is a row map:
 * embeds[i] != NULL replaces the token embedding of position pos0+i. Writes
 * the last position's logits to logits_out (size V) unless NULL. */
int mg_model_forward(mg_model *m, const uint32_t *ids, int64_t n, int64_t pos0,
                     float *const *embeds, float *logits_out,
                     cwick_error *err);

/* Prefix snapshot (KV only). bf16 rows, every layer. */
size_t mg_prefix_bytes(const mg_model *m, int64_t pos);
int mg_prefix_pack(const mg_model *m, int64_t pos, void *buf, size_t cap);
int mg_prefix_apply(mg_model *m, const void *buf, size_t len, int64_t want,
                    int64_t *pos_out);

/* Vision: decode + tower. `media` is the encoded image bytes (PNG/JPEG).
 * Output rows are [n_tokens][H] f32 with the pixel grid in *grid_h and *grid_w. */
int mg_vision_embed(mg_model *m, const uint8_t *data, size_t len,
                    float **embeds, int64_t *n_tokens, int64_t *grid_h,
                    int64_t *grid_w, cwick_error *err);
int mg_vision_embed_rgb(mg_model *m, const float *rgb, int64_t height,
                        int64_t width, float **embeds, int64_t *n_tokens,
                        int64_t *grid_h, int64_t *grid_w, cwick_error *err);

/* Video: frames are RGB24, `n_frames` even, all `height`x`width`. The tower
 * emits one row per merged video token in prompt order. */
int mg_vision_embed_video(mg_model *m, const uint8_t *rgb, int64_t n_frames,
                          int64_t height, int64_t width, float **embeds,
                          int64_t *n_groups, int64_t *grid_h, int64_t *grid_w,
                          cwick_error *err);

#ifdef __cplusplus
}
#endif
#endif /* CWICK_MG_H */
