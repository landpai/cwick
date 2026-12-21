/* nc_forward.h -- token-by-token forward over the 40 decoder blocks of
 * NemoChonk-Nano.  Correctness-first CPU path; the per-block maths follows
 * the released architecture exactly (GDP gated-delta with Householder steps,
 * latent routed MoE, DSA sparse attention, three-stream wide residual). */
#ifndef CWICK_NC_FORWARD_H
#define CWICK_NC_FORWARD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "cwick.h"
#include "nc_model.h"

#ifdef __cplusplus
extern "C" {
#endif

/* One decoder block, resolved from hybrid_layer_pattern. `mixer_sub` is the
 * sublayer index carrying the attention weights; `ffn_kind` is 0=none,
 * 1=dense, 2=MoE; a dense FFN's weights live on mixer_sub+1 (ffn.ffn.*),
 * while a MoE's live on mixer_sub itself (gate/experts/shared). */
typedef struct nc_block_desc {
    int64_t mixer_sub;       /* index into layers.N */
    int mixer_kind;          /* 0=GDP(KDA), 1=DSA */
    int ffn_kind;            /* 0=none, 1=dense, 2=moe */
    int64_t ffn_sub;         /* sublayer index carrying the FFN weights */
    int64_t conn_ffn_sub;    /* sublayer carrying ffn_norm + ffn_connection */
} nc_block_desc;

/* One decoder block's recurrent / cache state. */
typedef struct nc_block_state {
    /* GDP: state[value_head][head_v][head_k], conv[3][dim]. */
    float *ssm;        /* gdp_v_heads * gdp_v_head_dim * gdp_qk_head_dim */
    float *conv_q, *conv_k, *conv_v;  /* conv_kernel_dim per head group */
    /* DSA: full K/V cache for the attention heads. */
    float *kcache;     /* capacity * dsa_n_heads * dsa_head_dim */
    float *vcache;
    int64_t kv_len;
} nc_block_state;

typedef struct nc_forward {
    nc_model *m;
    int64_t capacity;
    int64_t n_blocks;
    nc_block_desc *desc;     /* one per decoder block (40) */
    nc_block_state *bs;      /* one per decoder block (40) */
    /* Wide-residual streams: three vectors of hidden_size. */
    float *streams;
    /* scratch buffers sized to the largest projection. */
    float *a;       /* hidden */
    float *b;       /* intermediate */
    float *c;       /* hidden / kv scratch */
    float *q;       /* GDP q [nq*dk] */
    float *k;       /* GDP k [nv*HH*dk] */
    float *v;       /* GDP v [nv*HH*dv] */
    float *dec;     /* GDP decay [nq] */
    float *bet;     /* GDP beta [nq*HH] */
    float *gate;    /* router scores [experts] */
    float *selbuf;  /* attention scores [capacity] */
    float *fout;    /* FFN output [hidden] */
    float *tmp;     /* general [max(hidden, inter)] */
    float *acc;     /* MoE expert accumulator [latent] */
    float *sh;      /* shared-expert output [hidden] */
    float *xn;      /* saved mixer input [hidden] */
    float *fn;      /* saved ffn input [hidden] (feeds shared experts) */
    float *sc;      /* saved shortcut input [hidden] (feeds router+down_proj) */
    float *dsa_o;   /* DSA attention output [dim_q, <= cap_inter] */
    /* MXFP8 scratch: pre-quantized activation codes/exponents, their
     * dequantized form, and one dequantized weight row. */
    uint8_t *aq;    /* cap_inter */
    uint8_t *ae;    /* cap_inter / 32 */
    float *adeq;    /* cap_inter */
    float *wdeq;    /* cap_inter */
    float *logits;  /* vocab_size */
    int64_t cap_inter;
    /* DFlash2 target-layer taps: per configured block index, the post-block
     * readout (the normalized mixer input feeding the next block, or the final
     * hidden for the last block) of the most recent step. taps is [n_taps][H]. */
    int n_taps;
    int64_t tap_layers[8];
    float *taps;
    /* Optional verify outputs (borrowed, set by nc_forward_verify): per-row
     * logits [P][V] and per-row taps [P][n_taps][H] for a speculative verify
     * pass. NULL in the normal prefill path. */
    float *vfy_logits;
    float *vfy_taps;
    bool ready;
    void *gpu_eng;   /* device engine ctx (CWICK_NC_GPU_ENGINE), else NULL */
    void *gpu_w;     /* cwick_nc_mixer_weights[n_blocks] for GDP blocks, else NULL */
} nc_forward;

/* Allocate per-sequence state for `capacity` positions. */
int nc_forward_init(nc_forward *f, nc_model *m, int64_t capacity, cwick_error *err);
void nc_forward_free(nc_forward *f);

/* GPU engine Stage 1 self-test (conv). No-op unless --backend metal. */
void nc_gpu_selftest(void);
void nc_mtp_measure(nc_forward *f, const uint32_t *prompt, int64_t n, int gen);
void nc_mtp_spec_measure(nc_forward *f, const uint32_t *prompt, int64_t n, int gen);
void nc_gpu_verify_mixer(nc_forward *f);
void nc_forward_reset(nc_forward *f);

/* Configure target-layer taps (block indices) and allocate their buffer. */
void nc_forward_set_taps(nc_forward *f, const int64_t *layers, int n);

/* Snapshot / restore the cross-token recurrent state (GDP ssm+conv, DSA
 * kv_len) so a speculative verify pass can be rolled back on a rejected draft.
 * Streams are re-seeded each step and need no snapshot. */
size_t nc_forward_state_bytes(const nc_forward *f);
void nc_forward_state_save(const nc_forward *f, void *buf);
void nc_forward_state_restore(nc_forward *f, const void *buf);

/* Run one token at absolute position `pos`. `logits_out` has vocab_size entries.
 * image_embeds (optional, n_img tokens of hidden) are injected at the token
 * positions marked by the prompt renderer; pass the current image embedding
 * for this step or NULL. */
cwick_status nc_forward_step(nc_forward *f, uint32_t token, int64_t pos,
                             const float *image_embed, float *logits_out,
                             cwick_error *err);

/* Batched prefill: run `n` tokens at absolute positions [pos0, pos0+n) through
 * every block in one pass, sharing each weight read across the whole chunk
 * (the projections and the dense/shared FFN become GEMMs instead of GEMVs).
 * The GDP recurrence, the causal conv and the DSA attention stay sequential in
 * token order because they carry cross-token state; everything that does not
 * is amortised. `img_embeds` (img_tokens rows of hidden) replaces the embedding
 * of each token equal to `image_token_id`, consumed in order; *img_used is
 * advanced. Only the last token's logits are produced (generation and the
 * decision readout both sit there). Streams are per-token transient, so the
 * mixer/DSA state left behind is exactly what a per-token prefill produces. */
cwick_status nc_forward_prefill(nc_forward *f, const uint32_t *tokens, int64_t n,
                                int64_t pos0, const float *img_embeds,
                                int64_t img_tokens, int64_t *img_used,
                                uint32_t image_token_id, float *logits_last,
                                cwick_error *err);

/* Speculative verify pass: run `k` tokens through the batched prefill machinery
 * in one weight pass and emit every row's logits (logits_all [k][V]) and, when
 * taps are configured, every row's target-layer taps (taps_all [k][n_taps][H]).
 * State is left advanced by k; the caller snapshots/restores around it. */
cwick_status nc_forward_verify(nc_forward *f, const uint32_t *tokens, int64_t k,
                               int64_t pos0, float *logits_all, float *taps_all,
                               cwick_error *err);

#ifdef __cplusplus
}
#endif
#endif /* CWICK_NC_FORWARD_H */
