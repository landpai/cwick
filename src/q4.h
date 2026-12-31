/*
 * q4.h -- CPU/Metal text backend for the Qwen4-MoE-FP8 checkpoint.
 *
 * The checkpoint is a hybrid MoE language model with a Qwen-ViT vision
 * tower. Its 40 trunk layers interleave 30 Gated DeltaNet recurrent layers
 * with 10 full-attention (QSA-indexed) layers, and wrap every sub-layer in a
 * four-stream hyper-connection. One layer (the second) carries a hashed
 * n-gram (PLE) embedding. Routed experts are FP8 E4M3 with 128x128 block
 * scales; every other projection stays in BF16. No tensor is pruned and no
 * value is requantized: FP8 blocks are dequantized to f32 on the fly.
 *
 * The wide residual `R` is hc_count * hidden = 8192 floats per position.
 * Every mixer/MLP consumes a low-rank mixture of those streams and injects
 * its result back with a learned per-stream gate.
 */
#ifndef CWICK_Q4_H
#define CWICK_Q4_H

#include <stddef.h>
#include <stdint.h>

#include "cwick.h"

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_MAX_LAYERS 64
#define Q4_MAX_EXPERTS 512
#define Q4_CHUNK 512
#define Q4_HC_MAX 8

/* Model geometry, filled from config.json (text_config). */
typedef struct {
    int dim;             /* hidden_size                    (2048) */
    int n_layers;        /* num_hidden_layers              (40)   */
    int vocab;           /* vocab_size                     (248320) */
    int max_seq;
    int n_heads;         /* num_attention_heads            (16)   */
    int n_kv_heads;      /* num_key_value_heads            (2)    */
    int head_dim;        /* head_dim                       (256)  */
    int rotary_dim;      /* partial rotary fraction * head_dim (64) */
    int is_linear[Q4_MAX_LAYERS];

    int lin_k_heads;     /* linear_num_key_heads           (16) */
    int lin_v_heads;     /* linear_num_value_heads         (32) */
    int lin_k_dim;       /* linear_key_head_dim            (128) */
    int lin_v_dim;       /* linear_value_head_dim          (128) */
    int conv_kernel;     /* linear_conv_kernel_dim         (4)   */

    int hc_count;        /* hc_count                       (4)   */
    int hc_lowrank;      /* hc_lowrank                     (256) */

    int n_experts;       /* num_experts                    (256) */
    int top_k;           /* num_experts_per_tok            (8)   */
    int expert_inter;    /* moe_intermediate_size          (512) */
    int shared_inter;    /* shared_expert_intermediate_size(512) */

    int index_heads;     /* indexer_n_heads                (4)   */
    int index_kv_heads;  /* indexer_kv_heads               (1)   */
    int index_head_dim;  /* indexer_head_dim               (128) */
    int index_budget;    /* indexer_budget                 (2048) */
    int index_compress;  /* indexer_compress_ratio         (4)   */
    int ple_layer;       /* 0-based layer carrying PLE      (1)   */
    int ngram_parts;     /* split_ngram_parts              (128)   */

    int has_mtp;
    double rope_theta;
    float rms_eps;
    float l2_eps;

    int image_token_id;
    int video_token_id;
    int vision_start_id;
    int vision_end_id;
    int eos_id;
} q4_config;

/* Dense BF16 projection: rows x cols, row-major. */
typedef struct { const uint16_t *w; int rows, cols; } q4_mat;
typedef struct { float *v; int n; } q4_vec;

/* One FP8 expert: gate/up [F,dim], down [dim,F], each with a per-128-block
 * F32 scale. The HF checkpoint stores every expert as its own tensor. */
typedef struct {
    const uint8_t *gate, *up, *down;
    const float *gate_s, *up_s, *down_s;
    int64_t ncb;              /* scale columns (cols per 128-block) */
    int64_t down_ncb;
    int64_t gate_shard, up_shard, down_shard;
} q4_expert;

/* One contiguous mapped window holding all 256 experts of a projection.
 * The checkpoint lays those tensors out back-to-back inside one shard, so a
 * Metal buffer wrapping the window lets every expert share one dispatch:
 * entries carry byte offsets instead of pointers. */
typedef struct {
    const uint8_t *w;
    const float *s;
    size_t wlen, slen;
} q4_expert_window;

typedef struct {
    int is_linear;
    /* hyper-connection mixers: attention and MLP */
    q4_vec hc_attn_norm;
    q4_mat hc_attn_down, hc_attn_up, hc_attn_inj;
    q4_vec hc_ffn_norm;
    q4_mat hc_ffn_down, hc_ffn_up, hc_ffn_inj;

    /* Gated DeltaNet layer */
    q4_mat lin_qkv, lin_z, lin_a, lin_b, lin_o;
    q4_vec lin_conv;             /* [conv_kernel][qkv_dim] */
    q4_vec lin_a_log, lin_dt_bias, lin_norm;

    /* Full attention layer */
    q4_mat attn_q, attn_k, attn_v, attn_o;
    q4_vec attn_q_norm, attn_k_norm;
    q4_mat idx_qk;
    q4_vec idx_q_norm, idx_k_norm;

    /* MoE */
    q4_mat router;               /* [n_experts][dim] raw BF16, for cwick_gemv_bf16 */
    q4_expert *experts;   /* [n_experts] */
    q4_expert_window moe_win[3]; /* 0 gate, 1 up, 2 down; zeroed if unusable */
    q4_mat shared_gate, shared_up, shared_down;
    q4_vec shared_gate_w;

    /* PLE layer (only on q4_config.ple_layer) */
    int has_ple;
    q4_vec ple_key_norm, ple_query_norm, ple_conv_norm;
    q4_mat ple_key, ple_value;
    q4_vec ple_conv;             /* [hc_dim][conv_kernel] */
    int64_t ple_multipliers[3];
    int64_t *ple_head_vocab;     /* [n_ple_heads] */
    int64_t *ple_head_offset;    /* [n_ple_heads] */
    /* The shards are contiguous row ranges of ONE logical n-gram table.
     * A head's row (offset + hashed index) therefore crosses shard bounds. */
    const uint8_t **ngram_shards;  /* [ngram_parts] mapped FP8 tables */
    int64_t ngram_rows;            /* rows per shard */
    float ngram_scale;             /* shared E4M3 dequant scale */
    int ngram_head_dim;
    int n_ple_heads;
} q4_layer;

typedef struct q4_model {
    q4_config cfg;
    cwick_safetensors saf;

    int loaded;
    uint64_t checkpoint_bytes;
    uint64_t state_bytes;
    int resident;                /* weights faulted in / wired when it fits */

    q4_mat embed, head;
    q4_vec final_norm;
    q4_vec out_hc_norm;                          /* hyper_connection_mixer */
    q4_mat out_hc_down, out_hc_up;
    q4_layer layers[Q4_MAX_LAYERS];

    float *rope_cos, *rope_sin;  /* [max_seq][rotary_dim/2], half-cut pairs */

    /* Wide residual state: [n][hc_dim] plus per-layer recurrent/KV state. */
    float *x;                    /* [chunk][dim] mixer input */
    float *R;                    /* [chunk][hc_dim] wide residual */
    float *mixed;                /* [chunk][dim] */
    float *blk;                  /* [chunk][dim] sub-layer output */
    float *inj;                  /* [chunk][hc] injection gates */
    float *xn;                   /* [chunk][hc_dim] normalized wide */
    float *scratch_a, *scratch_b, *scratch_c;   /* [chunk][max(conv_dim,...) ] */
    /* Per-head softmax scratch for full attention: [n_heads][max_seq]. Heads
     * are independent, so each worker owns one row and the scoring loop could
     * be split without a reduction; keeping the rows resident avoids a
     * per-layer allocation that would otherwise be head-count times larger. */
    float *attn_p;
    int64_t attn_p_cap;

    /* Per-layer recurrent state, kept f32:
     * ssm[l][v_head][head_v][head_k]; conv[l][tap][qkv_dim]. */
    float **ssm_state;
    float **conv_state;
    /* full-attn KV cache: kcache[l][pos][kv_head*head_dim], vcache likewise */
    float **kcache;
    float **vcache;
    /* QSA indexer state, one entry per full-attention layer:
     * idxcache[l][pos][index_head_dim] holds the un-normalised projection of
     * each token; idxblk[l][block][index_head_dim] holds the pooled, normed
     * and rotated key that the block selector scores against. */
    float **idxcache;
    float **idxblk;

    /* PLE history: n-gram token ring and dilated conv history. */
    int *ple_prev;               /* [ngram-1] */
    float *ple_hist;             /* [(conv-1)*ngram][hc_dim] */

    float *logits;               /* [vocab] */
    float *mtp_state_out;        /* [hc_dim] optional next-step draft hidden */

    /* Optional trained MTP drafter (one full-attn layer + shared lm_head).
     * Loaded only with CWICK_Q4_MTP=1; all inference paths ignore it when
     * !loaded, so the default checkpoint/binary behaviour is unchanged. */
    struct q4_mtp {
        int loaded;
        q4_layer layer;                 /* MTP transformer layer, full-attn */
        q4_mat fc_embedding, fc_hidden; /* [dim][dim], BF16 */
        q4_vec pre_fc_norm_embedding;   /* [dim] */
        q4_vec pre_fc_norm_hidden;      /* [hc_dim], grouped RMS over HC */
        q4_vec head_norm;               /* [hc_dim] */
        q4_mat head_down, head_up;      /* [lowrank][hc_dim], [hc_dim][lowrank] */
        float *kcache, *vcache;         /* own one-layer full-attn KV cache */
        float *draft_logits;            /* [vocab], never the trunk logits */
        /* Probe counters (tokens/decided/accepted, draft wall ms). */
        uint64_t probe_n, probe_hit, probe_depth1_n, probe_depth1_hit;
        uint64_t probe_depth2_n, probe_depth2_hit;  /* 2nd proposal | 1st accepted */
        double probe_draft_ms;
        double probe_vrow[4]; uint64_t probe_vrow_n[4];  /* verify cost by rows */
    } mtp;
} q4_model;

cwick_status q4_spec_fill(void *root, void *cfg, const char *dir,
                          cwick_model_spec *spec, cwick_error *err);

int q4_model_open(q4_model *m, const char *root, int max_seq, cwick_error *err);
void q4_model_close(q4_model *m);
void q4_model_reset(q4_model *m);
uint64_t q4_model_state_bytes(const q4_model *m);

/* Prefix snapshot: the complete recurrent/KV/PLE state at a token position,
 * stored at full f32 precision (no narrowing). Opaque blob, kind 4. */
size_t q4_prefix_bytes(const q4_model *m, int64_t pos);
int q4_prefix_pack(const q4_model *m, int64_t pos, void *buf, size_t cap);
int q4_prefix_apply(q4_model *m, const void *buf, size_t len, int64_t want,
                    int64_t *pos_out);

/* One forward chunk. `spans` optionally override token embeddings with media
 * features produced by the vision tower (same contract as the WeMM backend). */
typedef struct {
    int token_start;
    int token_count;
    const float *rows;           /* [token_count][dim] */
} q4_embedding_span;

int q4_model_forward(q4_model *m, const int32_t *ids, int n, int64_t pos,
                     const q4_embedding_span *spans, int n_spans,
                     float *logits, cwick_error *err);

/* The PLE layer, exposed for the GPU step: see q4_gpu.c. It is the one layer
 * the single-command-buffer schedule hands back to the host, because the
 * n-gram hash reads a ring of token ids rather than a tensor. */
void q4_ple_layer_host(q4_model *m, q4_layer *L, int l, int token, float *R);
void q4_ple_emb_host(q4_model *m, q4_layer *L, int token, float *emb);

/* Build QSA block key `b` from the four raw indexer keys at positions 4b..4b+3.
 * Shared by the CPU prefill/decode paths and the prefix-cache restore. */
void q4_idx_block_build(q4_model *m, q4_layer *L, int l, int64_t b);

/* Checksums of the recurrent state after one decode step, for the CPU/GPU
 * comparison: two paths whose residuals agree bit-for-bit can still drift on
 * the next token if one of them advanced a conv window or a DeltaNet matrix
 * differently, and the residual of the following step is where that shows up.
 * Source of the trace is CWICK_Q4_STATE_TRACE. */
void q4_state_trace(q4_model *m, int64_t pos, const char *who);

/* One MTP draft step. `prev_id` is the last decided token, `h` is the trunk's
 * final hidden state (R after the last layer, before the output mixer), and
 * `pos` is that token's position. Writes argmax of the draft head into
 * *draft_id. Returns 0 on success, -1 if the MTP head is not loaded. */
int q4_mtp_draft(q4_model *m, int prev_id, const float *h, int64_t pos,
                 int *draft_id);

#ifdef __cplusplus
}
#endif
#endif /* CWICK_Q4_H */
