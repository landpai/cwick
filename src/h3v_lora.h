/* Video DiT LoRA adapters.
 *
 * Two on-disk layouts are supported behind one hook set:
 *
 *  - a directory with two F32 banks (rank-128 A/B tensors named
 *    `<base>.lora_a` / `.lora_b` plus a config with rank and alpha);
 *  - a single fused BF16 safetensors file with per-projection A/B tensors
 *    named `diffusion_model.<base>.lora_A.weight` / `.lora_B.weight` and an
 *    F32 scalar `<base>.alpha`.
 *
 * Neither form materialises a full delta weight: a delta W = B@A would
 * double the DiT, so the update is applied on the activation side as
 *
 *     out += (alpha/rank) * (x @ A^T) @ B^T
 *
 * with A in [rank, in] and B in [out, rank]. When the Metal backend is up,
 * both small GEMMs run there against the mapped BF16 bytes (zero copy),
 * otherwise the F32 CPU path takes over. */
#ifndef CWICK_H3V_LORA_H
#define CWICK_H3V_LORA_H

#include "cwick.h"

typedef struct h3v_lora h3v_lora;

/* Open the adapter at `root`. `steps` selects the fused adapter whose
 * training budget matches the requested sampling budget; the directory
 * layout ignores it. On failure `err` carries the reason and NULL is
 * returned. Mappings stay resident until close. */
h3v_lora *h3v_lora_open(const char *root, cwick_error *err);
h3v_lora *h3v_lora_open_steps(const char *root, int steps, cwick_error *err);
void h3v_lora_close(h3v_lora *l);
bool h3v_lora_ready(const h3v_lora *l);

/* Arm one bank. "cold" and "warm" are the only accepted roles in the
 * directory layout; the fused file accepts "single". */
bool h3v_lora_use_bank(h3v_lora *l, const char *role);

/* Apply an adapter update to a single projection.
 *
 *   out    : destination of the base GEMM, layout [n][rows], mutated in place
 *   x      : activation rows, layout [n][cols] but with row stride `xstride`
 *            (allows the SwiGLU half-row stride of 2*F)
 *   name   : base weight name, e.g. "blocks.3.mlp.fc1.weight"; the A/B tensor
 *            names are derived from it in the adapter's own namespace
 *   n      : number of rows
 *
 * Returns immediately when no adapter tensor exists for `name`; the base
 * result is then left untouched. Safe to call on every projection even with
 * no adapter armed (it is a single binary search). */
void h3v_lora_apply(h3v_lora *l, float *out, const float *x, int64_t xstride,
                    const char *name, int64_t n);

/* Same for the fused qkv projection: the fused output has 3*QKV columns and
 * is split into q/k/v planes by the caller. The adapter update is computed on
 * the fused rows then scattered into the three planes so it lines up with the
 * already-split base result. */
void h3v_lora_apply_qkv(h3v_lora *l, float *q, float *k, float *v,
                        const float *x, const char *name, int64_t n,
                        int64_t heads, int64_t hd);

/* Layout identity ("directory" / "fused") and the armed bank/file label,
 * for the stdout stage log. */
const char *h3v_lora_kind(const h3v_lora *l);
const char *h3v_lora_bank(const h3v_lora *l);

#endif /* CWICK_H3V_LORA_H */
