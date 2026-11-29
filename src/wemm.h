/*
 * wemm.h -- text backend for WeMM-Video-35BA3B.
 *
 * The checkpoint is a Qwen3.5-MoE text model wrapped by a multimodal model:
 * 40 layers, thirty Gated DeltaNet layers and ten full GQA layers. This file
 * deliberately implements only the text path. Vision/audio tensors are mapped
 * by the common safetensors loader but never bound or executed.
 *
 * The routed bank is 60 GiB of BF16 and is initially left as a read-only mmap.
 * The memory policy budgets the complete text payload, recurrent/KV state and
 * scratch before deciding whether to fault text pages in or wire them. No
 * expert is dropped and top-k is always the checkpoint's eight.
 */
#ifndef CWICK_WEMM_H
#define CWICK_WEMM_H

#include <stddef.h>
#include <stdint.h>

#include "cwick.h"
#include "wemm_audio.h"
#include "wemm_vision.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WEMM_MAX_LAYERS 64
#define WEMM_CHUNK 512
#define WEMM_ATTN_Q 32

typedef struct {
    int dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int head_dim;
    int rotary_dim;
    int vocab_size;
    int max_seq_len;

    int lin_k_heads;
    int lin_v_heads;
    int lin_k_dim;
    int lin_v_dim;
    int lin_group;
    int conv_kernel;
    int n_lin_layers;
    int n_full_layers;

    int n_experts;
    int top_k;
    int expert_inter;
    int shared_inter;
    int attn_gate;

    float rms_eps;
    float l2_eps;
    double rope_theta;
    int mrope_section[3];
    int mrope_interleaved;
    uint8_t *is_linear;
} wemm_config;

typedef struct {
    const uint16_t *gate;
    const uint16_t *up;
    const uint16_t *down;
} wemm_expert;

typedef struct {
    const uint16_t *qkv;
    const uint16_t *z;
    const uint16_t *a;
    const uint16_t *b;
    const uint16_t *o;
    float *conv;             /* [tap][qkv_dim] */
    float *a_log;
    float *dt_bias;
    float *norm;             /* gated RMSNorm: weight is a multiplier */
} wemm_linear_w;

typedef struct {
    const uint16_t *q;
    const uint16_t *k;
    const uint16_t *v;
    const uint16_t *o;
    float *q_norm;
    float *k_norm;
} wemm_attn_w;

typedef struct {
    int is_linear;
    float *in_norm;
    float *post_norm;
    const uint16_t *router;
    wemm_expert *experts;
    wemm_expert shared;
    const uint16_t *shared_gate;
    wemm_linear_w lin;
    wemm_attn_w attn;
} wemm_layer;

typedef struct wemm_model {
    wemm_config cfg;
    cwick_safetensors saf;
    int loaded;
    int gpu_decode;        /* opt-in Metal batch bitmask for n==1 decode */
    int gpu_prefill;       /* Metal BF16 batches for n>1 prefill projections */

    int resident;
    int resident_wired;
    uint64_t checkpoint_bytes;
    uint64_t text_bytes;
    uint64_t expert_bytes;
    uint64_t resident_bytes;
    uint64_t state_bytes;
    uint64_t state_locked_bytes;

    const uint16_t *embed;
    const uint16_t *head;
    float *final_norm;
    wemm_layer layers[WEMM_MAX_LAYERS];
    wemm_vision *vision;
    wemm_audio *audio;

    float *rope_cos;
    float *rope_sin;

    /* One sequence. Full-attention KV is f32; all DeltaNet state is f32. */
    float **kcache;
    float **vcache;
    float **conv_state;
    float **ssm_state;

    /* Chunk scratch. Per-expert projection scratch is bounded by WEMM_CHUNK,
     * not context; the prefill route gather carries at top_k rows per token. */
    float *x;
    float *xn;
    float *mix;
    float *gate;
    float *up;
    float *down;
    float *att;
    float *qb;
    float *kb;
    float *vb;
    float *lin_o;
    float *araw;
    float *braw;
    float *router;
    int *route_id;
    float *route_weight;
    int *route_tok;
    float *route_selected;
    float *expert_in;
    float *expert_gate;
    float *expert_up;
    float *expert_down;
    float *shared_gate_out;
    /* Prefill-only outputs. Shared/routed projections use disjoint regions so
     * a failed GPU group can be rerun on the CPU without corrupting its input. */
    float *moe_prefill_gate;
    float *moe_prefill_up;
    float *moe_prefill_down;
    float *route_in;
    int *route_begin;
    int *route_count;
    /* Decode-only MoE batch outputs: one shared slot followed by top-k routed
     * slots. Each projection owns a separate output region. */
    float *moe_decode_gate;
    float *moe_decode_up;
    float *moe_decode_down;
    float *attn_s;
    float *dec_out;
    size_t attn_s_cap;
    float *logits;
} wemm_model;

/* Optional media positions. Any NULL axis means "use ordinary pos on all
 * axes", which is exactly the text-only path. A later media frontend can fill
 * temporal/height/width grids and call wemm_model_forward_grid without changing
 * the recurrence or cache layout. Each array has n entries. */
typedef struct wemm_position_grid {
    const int64_t *temporal;
    const int64_t *height;
    const int64_t *width;
} wemm_position_grid;

typedef struct {
    int token_start;
    int token_count;
    const float *rows;          /* [token_count, dim] */
} wemm_embedding_span;

cwick_status wemm_spec_fill(void *root, void *cfg, const char *dir,
                           cwick_model_spec *spec, cwick_error *err);

int wemm_model_open(wemm_model *m, const char *root, int max_seq,
                    cwick_error *err);
void wemm_model_close(wemm_model *m);

/* Writes the last position's [vocab] logits. n may exceed WEMM_CHUNK.
 * forward() batches Metal projections only for n==1 decode by default;
 * n>1 prefill uses CWICK_WEMM_PREFILL_GPU (default on with Metal, 0 forces CPU).
 * The grid/media entry points share the same prefill projection path. */
int wemm_model_forward(wemm_model *m, const int32_t *ids, int n, int64_t pos,
                       float *logits, cwick_error *err);
int wemm_model_forward_grid(wemm_model *m, const int32_t *ids, int n, int64_t pos,
                            const wemm_position_grid *grid, float *logits,
                            cwick_error *err);
int wemm_model_forward_media(wemm_model *m, const int32_t *ids, int n,
                             int64_t pos, const wemm_position_grid *grid,
                             const wemm_embedding_span *spans, int n_spans,
                             float *logits, cwick_error *err);

uint64_t wemm_cache_bytes(const wemm_model *m);
int wemm_model_chunk(const wemm_model *m);

#ifdef __cplusplus
}
#endif

#endif /* CWICK_WEMM_H */
