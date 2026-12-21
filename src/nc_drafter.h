/* nc_drafter.h -- DFlash2 block-diffusion speculative drafter for
 * NemoChonk-Nano-95B-A7B.
 *
 * The drafter is a SEPARATE checkpoint (a 5-layer BF16 block-diffusion model)
 * that proposes up to block_size-1 tokens per round from one forward pass. It
 * reuses the target's token embedding and lm_head; the target verifies every
 * proposal, so acceptance is lossless with respect to the target's own
 * (greedy or sampled) decoding.
 *
 * Pure C, CPU path first. Nothing here touches the target's forward; the
 * target passes its per-block readout "taps" (target_layer_ids) and the
 * last accepted token, and gets back a candidate chain.
 */
#ifndef CWICK_NC_DRAFTER_H
#define CWICK_NC_DRAFTER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "cwick.h"
#include "nc_model.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NC_DR_MAX_LAYERS 8
#define NC_DR_MAX_TAPS   8

/* One layer's weights, resolved at open (BF16 pointers into the mapped shard). */
typedef struct nc_drafter_layer {
    cwick_st_tensor in_norm;    /* input_layernorm.weight [H] */
    cwick_st_tensor post_norm;  /* post_attention_layernorm.weight [H] */
    cwick_st_tensor q, k, v, o; /* self_attn {q,k,v,o}_proj.weight */
    cwick_st_tensor q_norm;     /* [hd] */
    cwick_st_tensor k_norm;     /* [hd] */
    cwick_st_tensor gate, up, down; /* mlp.{gate,up,down}_proj.weight */
    cwick_st_tensor attn_base;  /* attention_conv.base_kernel [2,4,H] */
    cwick_st_tensor attn_kp;    /* attention_conv.kernel_projection.weight */
    cwick_st_tensor mlp_base;   /* mlp_conv.base_kernel [2,4,H] */
    cwick_st_tensor mlp_kp;     /* mlp_conv.kernel_projection.weight */
    /* f32 copies of the small conv base kernels (2*conv_k*H each) so the
     * inner conv loop does not branch on dtype. */
    float *attn_base_f;
    float *mlp_base_f;
} nc_drafter_layer;

typedef struct nc_drafter {
    cwick_safetensors saf;
    char root[1024];
    bool opened;
    const nc_model *target;     /* borrows target tok_embeddings + lm_head */
    uint64_t resident_bytes;

    /* geometry (from config.json / dflash_config) */
    int64_t H;                  /* hidden_size */
    int64_t FFN;                /* intermediate_size */
    int64_t heads, kv_heads, hd;
    int64_t vocab;
    int64_t n_layers;
    int64_t block;              /* block_size (16) */
    int64_t mask_id;            /* mask_token_id (999) */
    int64_t conv_k;             /* conv_kernel_size (4) */
    int64_t conv_group;         /* conv_group_size (16) */
    int64_t sel_rank;           /* selector_rank (256) */
    int64_t sel_topk;           /* selector_top_k (32) */
    int64_t window;             /* sliding window (4096) */
    int64_t window_full;        /* full-attention layer span (16384) */
    float   eps;
    float   rope_theta;
    int64_t n_taps;
    int64_t taps[NC_DR_MAX_TAPS];  /* target block indices [0,10,19,29,39] */

    /* per-layer geometry derived at open */
    int     is_global[NC_DR_MAX_LAYERS]; /* full-attention (layer 4) */
    int     use_rope[NC_DR_MAX_LAYERS];  /* no_rope_layers excludes layer 4 */

    /* shared weights */
    cwick_st_tensor fc;             /* [H, n_taps*H]  taps -> H */
    cwick_st_tensor hidden_norm;    /* [H]            after fc (absorb) */
    cwick_st_tensor final_norm;     /* [H]            after last layer */
    cwick_st_tensor sel_hidden;     /* [sel_rank, H] */
    cwick_st_tensor sel_pred;       /* [vocab, sel_rank] */
    cwick_st_tensor sel_succ;       /* [vocab, sel_rank] */

    nc_drafter_layer layer[NC_DR_MAX_LAYERS];

    /* ---- forward state (CPU) ---- */
    int64_t kvw;                        /* kv_heads * hd */
    int64_t capacity;
    int64_t span[NC_DR_MAX_LAYERS];     /* per-layer attention window */
    int64_t ring_len[NC_DR_MAX_LAYERS]; /* span + block, capped to capacity+block */
    float  *ring_k[NC_DR_MAX_LAYERS];   /* ring_len * kvw */
    float  *ring_v[NC_DR_MAX_LAYERS];
    int64_t ring_floor[NC_DR_MAX_LAYERS]; /* earliest valid ring position */
    int64_t pos;                        /* next commit position */
} nc_drafter;

/* Open the drafter checkpoint at `root`, borrowing `target` for its token
 * embedding and lm_head. `capacity` bounds the drafter KV rings. Fails closed
 * on any missing tensor or unsupported geometry. */
int nc_drafter_open(nc_drafter *d, const char *root, const nc_model *target,
                    int64_t capacity, cwick_error *err);
void nc_drafter_close(nc_drafter *d);
void nc_drafter_reset(nc_drafter *d);

/* One drafter forward for the current anchor, producing a greedy candidate
 * chain. `taps` is [n_taps][H] (the target's readout at taps[] for the last
 * accepted position); `pending` is the last accepted token. Fills up to
 * block-1 tokens into out[] (length <= block-1) and returns the count. */
int nc_drafter_draft(nc_drafter *d, const float *taps, uint32_t pending,
                     int64_t anchor, uint32_t *out, int max_out);

/* Absorb one accepted token's target taps into the drafter KV rings, so the
 * next block can attend to it. Call once per committed token in order. */
int nc_drafter_absorb(nc_drafter *d, const float *taps, int64_t pos);

#ifdef __cplusplus
}
#endif
#endif /* CWICK_NC_DRAFTER_H */
