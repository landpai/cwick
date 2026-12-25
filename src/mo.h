/*
 * mo.h — the MiniMind-O (minimind-3o-moe) multimodal backend.
 *
 * One Thinker: an 8-layer ChatML decoder with GQA attention, per-head Q/K
 * RMSNorm, RoPE and a 4-expert top-1 SwiGLU MoE, plus a SigLIP2 P32 vision
 * tower that turns a 256x256 image into 64 patch rows. Text output only:
 * the checkpoint also carries a Talker for speech, which this build does not
 * drive, so the audio stream is ignored and only the text head is decoded.
 *
 * Weights are BF16 and small enough (about 0.6 GiB text + 0.35 GiB vision)
 * to be held resident. Every projection goes through the shared BF16
 * GEMM/GEMV helpers, which use Metal when --backend metal is up and
 * Accelerate otherwise.
 */
#ifndef CWICK_MO_H
#define CWICK_MO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "cwick.h"
#include "mem.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MO_MAX_LAYERS 32
#define MO_MAX_EXPERTS 8
#define MO_IMAGE_TOKENS 64
#define MO_CHUNK 256
#define MO_MAX_IMAGES 8

typedef struct {
    int H, L, n_heads, n_kv, hd, inter, vocab;
    int experts, topk, max_seq;
    int image_tokens, image_token_id;
    int vH, vL, vHeads, vInter, vPatch, vImage;
    float eps, v_eps;
    double rope_theta;
} mo_cfg;

typedef struct {
    const uint16_t *wq, *wk, *wv, *wo;   /* [heads*hd,H] / [kv*hd,H] / [H,heads*hd] */
    float *q_norm, *k_norm;              /* [hd] */
    float *in_norm, *post_norm;          /* [H] */
    const uint16_t *router;              /* [E,H] */
    float *router_f32;                   /* [E,H] */
    const uint16_t *eg[MO_MAX_EXPERTS], *eu[MO_MAX_EXPERTS], *ed[MO_MAX_EXPERTS];
    /* f32 copies for the CPU prefill path: rcbF32 GEMMs skip the per-call
     * BF16 dequantisation that otherwise re-reads every expert matrix. */
    float *fq, *fk, *fv, *fo;
    float *fed[MO_MAX_EXPERTS];
} mo_layer;

typedef struct {
    const uint16_t *q, *k, *v, *o;       /* [vH,vH] */
    const uint16_t *fc1;                 /* [vInter,vH] */
    const uint16_t *fc2;                 /* [vH,vInter] */
    float *q_b, *k_b, *v_b, *o_b, *fc1_b, *fc2_b;
    float *ln1_w, *ln1_b, *ln2_w, *ln2_b;
} mo_vlayer;

typedef struct {
    mo_cfg c;
    cwick_safetensors saf;      /* text checkpoint */
    cwick_safetensors vsaf;     /* SigLIP2 vision checkpoint */
    int opened;
    int64_t capacity;

    const uint16_t *embed, *head;
    float *final_norm;
    mo_layer layers[MO_MAX_LAYERS];

    float *rope_cos, *rope_sin; /* [capacity][hd/2] */

    /* vision */
    const uint16_t *vpatch_w, *vpos_w;
    float *vpatch_b;
    float *v_post_w, *v_post_b; /* [vH] */
    mo_vlayer vlayers[32];
    /* vision projector: LayerNorm -> Linear -> GELU -> Linear */
    float *proj_ln_w, *proj_ln_b;
    const uint16_t *proj1_w, *proj2_w;
    float *proj1_b, *proj2_b;

    /* one-sequence KV state, f32 */
    float **kcache, **vcache;   /* [L][capacity][n_kv*hd] */

    float *x, *xn, *q, *kv, *att, *proj, *mlp, *mlp2, *act;
    float *scores;      /* one row of decode scores [capacity] */
    float *attn_s;      /* [MO_CHUNK][capacity] prefill score tiles */
    float *logits;

    /* image embeddings queued by the server for the next prefill */
    float *img_embeds;
    int64_t img_tokens, img_used;
    int img_owned, img_locked;

    int64_t pos;
    cwick_model_fit fit;
    uint64_t resident_bytes;
} mo_model;

/* config / weights */
cwick_status mo_spec_fill(void *rootv, void *cfgv, const char *dir,
                          cwick_model_spec *spec, cwick_error *err);
int mo_model_open(mo_model *m, const char *root, int64_t capacity,
                  cwick_error *err);
void mo_model_close(mo_model *m);
void mo_model_reset(mo_model *m);

/* `n` positions starting at absolute `pos`; logits of the last row in
 * `logits` (size vocab), or NULL. One token per call on the decode path. */
int mo_model_forward(mo_model *m, const int32_t *ids, int n, int64_t pos,
                     float *logits, cwick_error *err);

size_t mo_prefix_bytes(const mo_model *m, int64_t pos);
int mo_prefix_pack(const mo_model *m, int64_t pos, void *buf, size_t cap);
int mo_prefix_apply(mo_model *m, const void *buf, size_t len, int64_t want,
                    int64_t *pos_out);

/* SigLIP2 + projector: PNG/JPEG bytes -> 64 rows of H floats. */
int mo_vision_embed(mo_model *m, const uint8_t *data, size_t len,
                    float **embeds, int64_t *n_tokens, int64_t *rows,
                    int64_t *cols, cwick_error *err);

/* ChatML rendering. Image parts become one `<|image_pad|>` each and their
 * base64 payloads are returned in `images`. */
cwick_status mo_prompt_encode(const cwick_tokenizer *tok,
                              const char *messages_json, const char *tools_json,
                              const char *effort_level, char ***images,
                              size_t *n_images, uint32_t **ids, int64_t *n_out,
                              cwick_error *err);
void mo_prompt_free_images(char **images, size_t n);
cwick_status mo_prompt_image_token_id(const cwick_tokenizer *tok,
                                      uint32_t *id_out, cwick_error *err);

typedef struct mo_engine {
    mo_model m;
    float *logits;
    int64_t capacity, pos;
    bool opened, img_owned, img_locked;
    float *img_embeds;
    int64_t img_tokens;
    cwick_sampler_cfg smp;
    int64_t next_checkpoint;
    void (*on_prefill_done)(void *user, int64_t pos);
    void *on_prefill_done_user;
    void (*on_prefill_checkpoint)(void *user, int64_t pos);
    void *on_prefill_checkpoint_user;
    int64_t checkpoint_block;
    struct mo_ctx {
        volatile int *stop;
        bool (*abort_poll)(void *user);
        void *abort_poll_user;
        bool verbose;
        const char *tag;
        const cwick_model_spec *spec;
        const char *decode_phase;
        int64_t think_budget;
        int64_t think_open_id;
        int64_t think_close_id;
        bool think_open_at_start;
        bool think_closed_at_start;
    } ctx;
} mo_engine;

int mo_engine_open(mo_engine *me, const char *root, int64_t capacity,
                   cwick_error *err);
void mo_engine_close(mo_engine *me);
void mo_engine_reset(mo_engine *me);
cwick_status mo_engine_set_images(mo_engine *me, const float *embeds,
                                  int64_t n_tokens, const int64_t *image_tokens,
                                  size_t n_images, cwick_error *err);
int mo_engine_vision_embed(mo_engine *me, const uint8_t *data, size_t len,
                           float **embeds, int64_t *n_tokens, int64_t *rows,
                           int64_t *cols, cwick_error *err);
cwick_status mo_engine_prefill_logits(mo_engine *me, const uint32_t *ids,
                                      int64_t n, int64_t pos0, float *logits,
                                      cwick_error *err);
cwick_status mo_engine_generate(mo_engine *me, const uint32_t *prompt,
                                int64_t prompt_len, int64_t max_new,
                                bool keep_prompt, cwick_token_sink sink,
                                void *user, cwick_gen_result *result,
                                cwick_error *err);

#ifdef __cplusplus
}
#endif

#endif /* CWICK_MO_H */
