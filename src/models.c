/* models.c — see models.h. */
#include "models.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "json.h"
#include "log.h"

#define MAX_PATH 4096

void cwick_models_list_init(cwick_model_list *l) {
    l->v = NULL;
    l->n = l->cap = 0;
}

void cwick_models_list_free(cwick_model_list *l) {
    free(l->v);
    l->v = NULL;
    l->n = l->cap = 0;
}

bool cwick_models_list_add(cwick_model_list *l, const char *id, const char *root) {
    if (!id || !*id || !root || !*root) return false;
    /* One directory is one model, however it is spelled: the --root the
     * operator typed ("models/owner/name"), the library scan
     * ("./models/owner/name") and an absolute path all resolve to the same
     * checkpoint. Compare resolved paths so the second spelling is rejected
     * here, instead of surviving as a duplicate that dedupe_ids renames to
     * "id@2" in the settings model list. The first spelling is kept: it is the
     * one the resident engine/pipeline was opened with, so resident matching
     * by root string still lines up. */
    char canon[MAX_PATH];
    bool have_canon = realpath(root, canon) != NULL;
    for (size_t i = 0; i < l->n; i++) {
        if (strcmp(l->v[i].root, root) == 0) return false;   /* same weights */
        if (have_canon) {
            char existing[MAX_PATH];
            if (realpath(l->v[i].root, existing) &&
                strcmp(existing, canon) == 0)
                return false;   /* same weights, different spelling */
        }
    }
    if (l->n == l->cap) {
        size_t cap = l->cap ? l->cap * 2 : 8;
        cwick_model_entry *nv = (cwick_model_entry *)realloc(l->v,
                                                           cap * sizeof(*nv));
        if (!nv) return false;
        l->v = nv;
        l->cap = cap;
    }
    cwick_model_entry *e = &l->v[l->n++];
    memset(e, 0, sizeof(*e));
    snprintf(e->id, sizeof(e->id), "%s", id);
    snprintf(e->root, sizeof(e->root), "%s", root);
    if (cwick_model_served_alias(root, e->alias, sizeof(e->alias)) &&
        strcmp(e->alias, e->id) == 0)
        e->alias[0] = '\0';   /* no better name than what it calls itself */
    /* One small config read at discovery time, not on every catalog poll. */
    char why[192];
    e->supported = cwick_model_root_supported(root, why, sizeof(why));
    if (!e->supported)
        snprintf(e->unsupported_reason, sizeof(e->unsupported_reason), "%s", why);
    return true;
}

/* The name a checkpoint answers to. `model_type` inside config.json is a
 * training-run artifact ("glm5_next") that no client would guess; the release
 * checkpoints get their familiar names spelled out here, keyed by directory
 * basename. Everything else keeps its own model_type — inventing a name for
 * an arbitrary local checkpoint (a fixture, a fine-tune) would churn every
 * client that already learned the old one for no gain. */
bool cwick_model_served_alias(const char *root, char *out, size_t cap) {
    static const struct {
        const char *base;
        const char *served;
    } known[] = {
        {"GLM-5.3-Flash", "glm-5.3-flash"},
        {"DeepSeek-V4.1-Flash-1017", "deepSeek-v4.1-flash-1017"},
        {"MiniMax-M3.1-Flash", "MiniMax-M3.1-Flash"},
        {"MiniMax-Music3", "MiniMax-Music3"},
        {"ACE-Music-V1-Flash", "ACE-Music-V1-Flash"},
        {"Sophon-Realtime-32B-Tag", "Sophon-Realtime-32B-Tag"},
        {"Inkling-2-Mini", "Inkling-2-Mini"},
        {"Qwen4-35B-A3B-FP8", "Qwen4-35B-A3B-FP8"},
        {"WeMM-Video-35BA3B", "WeMM-Video-35BA3B"},
        {"NemoChonk-Nano-95B-A7B-Uncensored",
         "NemoChonk-Nano-95B-A7B-Uncensored"},
        {"Muse-Glimmer-1.5-30B-Uncensored",
         "Muse-Glimmer-1.5-30B-Uncensored"},
        {"minimind-3o-moe", "minimind-3o-moe"},
        /* The Qwen3.5 hybrid's config.json carries a training-run artifact as
         * its inner model_type ("qwen3_5_text") — that string is the kernel
         * selector, not a name any client should have to guess. Its release
         * directory is the name operators and goal.md already use; advertise
         * that, so /v1/models and the completions API answer to the real
         * checkpoint name instead of leaking the internal type tag. */
        {"DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic",
         "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic"},
    };
    if (!root || !*root || !out || cap == 0) return false;
    out[0] = '\0';
    /* Trim trailing slashes so "…/Sophon-Realtime-32B-Tag/" matches the same
     * basename as the slash-free spelling, then compare by length: the basename
     * still sits inside `root`, possibly followed by those trailing slashes. */
    size_t len = strlen(root);
    while (len > 1 && root[len - 1] == '/') len--;
    const char *base = root;
    for (size_t i = len; i > 0; i--)
        if (root[i - 1] == '/') { base = root + i; break; }
    size_t blen = len - (size_t)(base - root);
    for (size_t i = 0; i < sizeof(known) / sizeof(known[0]); i++) {
        if (blen == strlen(known[i].base) &&
            strncmp(base, known[i].base, blen) == 0) {
            snprintf(out, cap, "%s", known[i].served);
            return true;
        }
    }
    return false;
}

void cwick_models_list_dedupe_ids(cwick_model_list *l) {
    /* Two checkpoints can legitimately report the same model_type (two fine
     * tunes of one base, two copies of the fixture tree). /v1/models must
     * still be able to say which one it means, so give the later arrivals a
     * numeric suffix — and keep searching suffixes until the new id collides
     * with nothing, because renaming as we go changes what later comparisons
     * see.
     *
     * Entry 0 is never touched: it is the resident model, and its id is the
     * one this instance announces at startup and validates requests against.
     * Renaming it would silently break every client that learned the name
     * from that banner. */
    for (size_t i = 1; i < l->n; i++) {
        bool clash = false;
        for (size_t j = 0; j < l->n; j++) {
            if (j != i && strcmp(l->v[j].id, l->v[i].id) == 0) { clash = true; break; }
        }
        if (!clash) continue;

        char base[CWICK_MODEL_ID_MAX];
        snprintf(base, sizeof(base), "%s", l->v[i].id);
        for (int k = 2; k < 1000; k++) {
            char cand[CWICK_MODEL_ID_MAX];
            snprintf(cand, sizeof(cand), "%s@%d", base, k);
            bool taken = false;
            for (size_t j = 0; j < l->n; j++) {
                if (j != i && strcmp(l->v[j].id, cand) == 0) { taken = true; break; }
            }
            if (!taken) {
                snprintf(l->v[i].id, sizeof(l->v[i].id), "%s", cand);
                break;
            }
        }
    }

    /* The same argument applies to the served alias: two local checkpoints
     * with the same directory basename (a release copy and a working tree)
     * would otherwise advertise one OpenAI name for two roots. Same scheme,
     * same carve-out for entry 0. */
    for (size_t i = 1; i < l->n; i++) {
        if (!l->v[i].alias[0]) continue;
        bool clash = false;
        for (size_t j = 0; j < l->n; j++) {
            if (j == i) continue;
            if (strcmp(l->v[j].alias, l->v[i].alias) == 0 ||
                strcmp(l->v[j].id, l->v[i].alias) == 0) { clash = true; break; }
        }
        if (!clash) continue;

        char base[CWICK_MODEL_ID_MAX];
        snprintf(base, sizeof(base), "%s", l->v[i].alias);
        for (int k = 2; k < 1000; k++) {
            char cand[CWICK_MODEL_ID_MAX];
            snprintf(cand, sizeof(cand), "%s@%d", base, k);
            bool taken = false;
            for (size_t j = 0; j < l->n; j++) {
                if (j == i) continue;
                if (strcmp(l->v[j].alias, cand) == 0 ||
                    strcmp(l->v[j].id, cand) == 0) { taken = true; break; }
            }
            if (!taken) {
                snprintf(l->v[i].alias, sizeof(l->v[i].alias), "%s", cand);
                break;
            }
        }
    }
}

/* ---- probing ------------------------------------------------------ */

static bool file_readable(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode) &&
           access(path, R_OK) == 0;
}
static bool dir_readable(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode) &&
           access(path, R_OK) == 0;
}

/* Read a small text file whole. config.json is tens of bytes; a pathological
 * hundreds-of-megabytes one is refused rather than mapped into memory. */
static char *read_small_file(const char *path, size_t limit) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *buf = (char *)malloc(limit + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, limit, f);
    bool overflow = false;
    if (n == limit && !feof(f)) overflow = true;
    fclose(f);
    if (overflow) { free(buf); return NULL; }
    buf[n] = '\0';
    return buf;
}

static void basename_of(const char *path, char *out, size_t cap) {
    const char *slash = strrchr(path, '/');
    const char *name = slash ? slash + 1 : path;
    if (*name == '\0') name = path;
    snprintf(out, cap, "%s", name);
}

static bool model_config_type_is(const char *dir, const char *want) {
    char p[MAX_PATH];
    if (snprintf(p, sizeof(p), "%s/config.json", dir) >= (int)sizeof(p)) return false;
    char *text = read_small_file(p, 1u << 20);
    if (!text) return false;
    cwick_error err;
    cwick_error_clear(&err);
    json_value *j = cwick_json_parse(text, strlen(text), &err);
    free(text);
    const char *mt = j ? cwick_json_str(cwick_json_get(j, "model_type")) : NULL;
    bool ok = mt && strcmp(mt, want) == 0;
    cwick_json_free(j);
    return ok;
}

/* Resolve the companion decoder without opening weights. This must agree with
 * the facade's open_ex path: explicit environment, then the sibling VAE. */
static bool yue2_vae_complete(const char *dir, char *out, size_t cap) {
    const char *env = getenv("CWICK_YUE2_VAE");
    char sibling[MAX_PATH];
    if (!env || !*env) {
        snprintf(sibling, sizeof(sibling), "%s", dir);
        char *slash = strrchr(sibling, '/');
        if (!slash || slash == sibling) return false;
        *slash = '\0';
        size_t n = strlen(sibling);
        if (snprintf(sibling + n, sizeof(sibling) - n, "/YuE2-Vae") >=
            (int)(sizeof(sibling) - n)) return false;
        env = sibling;
    }
    char cfg[MAX_PATH], weights[MAX_PATH];
    bool ok = snprintf(cfg, sizeof(cfg), "%s/config.json", env) < (int)sizeof(cfg) &&
              snprintf(weights, sizeof(weights), "%s/model.safetensors", env) <
                  (int)sizeof(weights) && file_readable(cfg) && file_readable(weights);
    if (ok && out && cap) snprintf(out, cap, "%s", env);
    return ok;
}

/* ACE-Music roots name their pipeline in config.json under "model" rather than
 * "model_type": {"model":"ace-music-v1-flash", ...}. */
static bool model_config_root_model_is(const char *dir, const char *want) {
    char p[MAX_PATH];
    if (snprintf(p, sizeof(p), "%s/config.json", dir) >= (int)sizeof(p)) return false;
    char *text = read_small_file(p, 1u << 20);
    if (!text) return false;
    cwick_error err;
    cwick_error_clear(&err);
    json_value *j = cwick_json_parse(text, strlen(text), &err);
    free(text);
    const char *m = j ? cwick_json_str(cwick_json_get(j, "model")) : NULL;
    bool ok = m && strcmp(m, want) == 0;
    cwick_json_free(j);
    return ok;
}

bool cwick_model_music_manifest(const char *dir) {
    if (!dir || !*dir) return false;
    char p[MAX_PATH];
    if (snprintf(p, sizeof(p), "%s/modular_model_index.json", dir) <
            (int)sizeof(p) && file_readable(p)) return true;
    if (model_config_root_model_is(dir, "ace-music-v1-flash")) return true;
    return model_config_type_is(dir, "yue2");
}

/* NemoChonk layout: the checkpoint ships params.json, a consolidated
 * safetensors index and its shards, and tekken.json at the root. Requiring
 * all three keeps a partial download from being advertised as loadable. */
bool cwick_model_nc_root(const char *dir) {
    if (!dir || !*dir) return false;
    char p[MAX_PATH];
    if (snprintf(p, sizeof(p), "%s/params.json", dir) >= (int)sizeof(p) ||
        !file_readable(p)) return false;
    if (snprintf(p, sizeof(p), "%s/tekken.json", dir) >= (int)sizeof(p) ||
        !file_readable(p)) return false;
    if (snprintf(p, sizeof(p), "%s/consolidated.safetensors.index.json", dir) >=
            (int)sizeof(p) || !file_readable(p)) return false;
    /* Every shard named in the index must exist: a missing download is not a
     * model that can be served. */
    char *text = read_small_file(p, 32u << 20);
    if (!text) return false;
    bool ok = true, saw = false;
    const char *cur = text;
    while ((cur = strstr(cur, "\"consolidated-")) != NULL) {
        cur++;
        const char *end = strchr(cur, '"');
        if (!end || (size_t)(end - cur) >= 256) { ok = false; break; }
        char shard[256];
        memcpy(shard, cur, (size_t)(end - cur));
        shard[end - cur] = '\0';
        char sp[MAX_PATH];
        if (snprintf(sp, sizeof(sp), "%s/%s", dir, shard) >= (int)sizeof(sp) ||
            !file_readable(sp)) { ok = false; break; }
        saw = true;
        cur = end + 1;
    }
    free(text);
    return ok && saw;
}

bool cwick_model_config_path(const char *root, char *out, size_t cap) {
    char p[MAX_PATH];
    if (!root || !*root || !out || cap == 0) return false;
    if (snprintf(p, sizeof(p), "%s/config.json", root) < (int)sizeof(p) &&
        file_readable(p)) {
        snprintf(out, cap, "%s/config.json", root);
        return true;
    }
    if (cwick_model_nc_root(root)) {
        snprintf(out, cap, "%s/params.json", root);
        return true;
    }
    return false;
}

bool cwick_model_music_complete(const char *dir) {
    if (!cwick_model_music_manifest(dir)) return false;
    if (model_config_root_model_is(dir, "ace-music-v1-flash")) {
        /* The three models of the pipeline: the looped LM, the DiT and the
         * audio decoder. A partial download is not a loadable music model. */
        static const char *const files[] = {
            "lm/config.json", "lm/loop/config.json", "lm/loop/weights.safetensors",
            "dit/config.json", "dit/weights.safetensors",
            "decoder/config.json", "decoder/weights.safetensors",
        };
        for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++) {
            char p[MAX_PATH];
            if (snprintf(p, sizeof(p), "%s/%s", dir, files[i]) >= (int)sizeof(p) ||
                !file_readable(p)) return false;
        }
        return true;
    }
    if (model_config_type_is(dir, "yue2")) {
        static const char *const files[] = {
            "model.safetensors", "qwen.tiktoken", "yue2_generation_config.json"
        };
        for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++) {
            char p[MAX_PATH];
            if (snprintf(p, sizeof(p), "%s/%s", dir, files[i]) >= (int)sizeof(p) ||
                !file_readable(p)) return false;
        }
        return yue2_vae_complete(dir, NULL, 0);
    }
    static const char *const files[] = {
        "language_model/model.safetensors.index.json",
        "rvq_depth_decoder/diffusion_pytorch_model.safetensors",
        "condition_encoder/diffusion_pytorch_model.safetensors",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        "vocoder/diffusion_pytorch_model.safetensors",
        "tokenizer/tokenizer.json",
        "dav.pth",
    };
    for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++) {
        char p[MAX_PATH];
        if (snprintf(p, sizeof(p), "%s/%s", dir, files[i]) >= (int)sizeof(p) ||
            !file_readable(p)) return false;
    }
    return true;
}

bool cwick_model_dir_probe(const char *dir, char *id_out, size_t id_cap) {
    if (!dir || !*dir) return false;
    if (id_out && id_cap) id_out[0] = '\0';
    /* Music is advertised through its dedicated fixed id and --music option.
     * Scanning it as text would create a second, unsupported catalog row. */
    if (cwick_model_music_manifest(dir)) return false;
    /* The companion decoder is not a standalone text checkpoint or switch
     * target; it is resolved and reported with its YuE2 parent instead. */
    if (model_config_type_is(dir, "yue2_vae")) return false;

    char cfg[MAX_PATH];
    if (snprintf(cfg, sizeof(cfg), "%s/config.json", dir) >= (int)sizeof(cfg))
        return false;
    const bool nc = !file_readable(cfg) && cwick_model_nc_root(dir);
    if (!file_readable(cfg) && !nc) return false;
    if (nc && id_out && id_cap) basename_of(dir, id_out, id_cap);
    if (nc) return true;

    /* Weights: the converted tree, or the released HF shards. */
    char probe[MAX_PATH];
    bool has_weights = false;
    if (snprintf(probe, sizeof(probe), "%s/resident/tensors", dir) <
            (int)sizeof(probe) &&
        dir_readable(probe))
        has_weights = true;
    if (!has_weights &&
        snprintf(probe, sizeof(probe), "%s/model.safetensors.index.json",
                 dir) < (int)sizeof(probe) &&
        file_readable(probe))
        has_weights = true;
    if (!has_weights &&
        snprintf(probe, sizeof(probe), "%s/model.safetensors", dir) <
            (int)sizeof(probe) &&
        file_readable(probe))
        has_weights = true;
    /* A full-duplex speech checkpoint keeps its weights one level down: the
     * listening decoder in thinker/, the speaking stack in talker/. Both have
     * to be there — half a voice is not a model this build can serve. */
    if (!has_weights &&
        snprintf(probe, sizeof(probe), "%s/thinker/config.json", dir) <
            (int)sizeof(probe) &&
        file_readable(probe)) {
        char tk[MAX_PATH];
        if (snprintf(tk, sizeof(tk), "%s/talker", dir) < (int)sizeof(tk) &&
            dir_readable(tk))
            has_weights = true;
    }
    if (!has_weights) return false;

    if (id_out && id_cap) {
        basename_of(dir, id_out, id_cap);
        char *text = read_small_file(cfg, 1u << 20);
        if (text) {
            cwick_error err;
            cwick_error_clear(&err);
            json_value *root = cwick_json_parse(text, strlen(text), &err);
            if (root) {
                const char *mt = cwick_json_str(cwick_json_get(root, "model_type"));
                if (mt && *mt) {
                    snprintf(id_out, id_cap, "%s", mt);
                } else {
                    json_value *ar = cwick_json_get(root, "architectures");
                    if (ar && ar->kind == JSON_ARRAY && ar->count > 0) {
                        const char *a = cwick_json_str(ar->items[0]);
                        if (a && *a) snprintf(id_out, id_cap, "%s", a);
                    }
                }
                cwick_json_free(root);
            }
            free(text);
        }
    }
    return true;
}

/* ------------------------------------------------------------------ */
/* Architecture compatibility                                          */
/* ------------------------------------------------------------------ */
#define TYPE_HAS_PREFIX(mt, lit) (strncmp((mt), (lit), sizeof(lit) - 1) == 0)

bool cwick_model_type_supported(const char *mt) {
    if (!mt || !*mt) return false;
    if (strcmp(mt, "deepseek_v41") == 0 ||
        strcmp(mt, "deepseek_v41_text") == 0) return true;
    if (TYPE_HAS_PREFIX(mt, "minimax_m3")) return true;
    /* Qwen3.5 hybrid: Gated DeltaNet + GQA layers, dense BF16. */
    if (TYPE_HAS_PREFIX(mt, "qwen3_5")) return true;
    if (strcmp(mt, "wemm_qwen3_5_moe") == 0) return true;
    /* Inkling-2: banked attention residual, a re-run core, NVFP4 experts,
     * plus the vision tower that feeds the three chat endpoints. */
    if (TYPE_HAS_PREFIX(mt, "inkling2")) return true;
    /* Qwen4-MoE-FP8 hybrid: Gated DeltaNet + QSA + hyper-connections + PLE. */
    if (TYPE_HAS_PREFIX(mt, "qwen4_moe")) return true;
    /* NemoChonk-Nano: linear-attention (GDP) + sparse-attention hybrid MoE
     * with a 3-stream wide residual and a Pixtral-style vision tower. */
    if (strcmp(mt, "nemochonk_nano") == 0 ||
        TYPE_HAS_PREFIX(mt, "nemochonk_nano")) return true;
    /* Muse-Glimmer: dense BF16 decoder + ViT-G/14 tower, text/image/video. */
    if (TYPE_HAS_PREFIX(mt, "muse_glimmer")) return true;
    /* MiniMind-O: 8-layer ChatML decoder + SigLIP2 tower, text/image. */
    if (strcmp(mt, "minimind-o") == 0 || TYPE_HAS_PREFIX(mt, "minimind_o")) return true;
    if (strcmp(mt, "glm5_next") == 0 ||
        strcmp(mt, "glm-5.3-flash") == 0) return true;
    /* Full-duplex speech: a listening decoder plus a speaking stack, driven by
     * /v1/realtime rather than by the text completion paths. */
    if (strcmp(mt, "sophon_realtime") == 0) return true;
    /* `cwick setup` writes tiny checkpoints that use the same kernels. */
    if (TYPE_HAS_PREFIX(mt, "glm_5_3_flash_synthetic") ||
        TYPE_HAS_PREFIX(mt, "glm-5.3-flash-synthetic")) return true;
    return false;
}

bool cwick_model_root_supported(const char *root, char *why, size_t whycap) {
    if (why && whycap) why[0] = '\0';
    if (!root || !*root) {
        if (why && whycap) snprintf(why, whycap, "empty model root");
        return false;
    }
    if (cwick_model_music_manifest(root)) return true;
    char cfg[MAX_PATH];
    if (snprintf(cfg, sizeof(cfg), "%s/config.json", root) >= (int)sizeof(cfg)) {
        if (why && whycap) snprintf(why, whycap, "model root is too long");
        return false;
    }
    char *text = read_small_file(cfg, 1u << 20);
    if (!text) {
        /* NemoChonk-style checkpoint: no config.json; the layout probe is the
         * whole test and the build implements its architecture. */
        if (cwick_model_nc_root(root)) return true;
        if (why && whycap) snprintf(why, whycap, "cannot read %s", cfg);
        return false;
    }
    cwick_error err;
    cwick_error_clear(&err);
    json_value *j = cwick_json_parse(text, strlen(text), &err);
    free(text);
    if (!j) {
        if (why && whycap) snprintf(why, whycap, "%s is not valid JSON", cfg);
        return false;
    }
    const char *outer = cwick_json_str(cwick_json_get(j, "model_type"));
    const char *inner = NULL;
    json_value *tc = cwick_json_get(j, "text_config");
    if (tc && tc->kind == JSON_OBJECT)
        inner = cwick_json_str(cwick_json_get(tc, "model_type"));
    /* WeMM is selected by the outer multimodal type; other configs retain the
     * loader's inner-first precedence. */
    const char *mt = outer && strcmp(outer, "wemm_qwen3_5_moe") == 0
                         ? outer : (inner ? inner : outer);
    bool ok = cwick_model_type_supported(mt);
    if (!ok && why && whycap)
        snprintf(why, whycap,
                 "unsupported model_type \"%s\": this build implements the "
                 "GLM-5.3 / DeepSeek-V4.1 / MiniMax-M3.1 / Qwen3.5 / WeMM-Video "
                 "/ Inkling-2 kernels and the Sophon-Realtime speech pipeline only",
                 mt ? mt : "(missing)");
    cwick_json_free(j);
    return ok;
}
#undef TYPE_HAS_PREFIX

/* `depth` counts directory levels below the scanned root. A checkpoint is
 * normally <root>/<owner>/<name>, so two levels are needed; deeper trees are
 * checkpoint internals and must not be walked. */
static int models_scan_recursive(const char *dir, cwick_model_list *l, int depth) {
    struct stat st;
    if (stat(dir, &st) != 0 || !S_ISDIR(st.st_mode)) return 0;
    int added = 0;
    if (depth > 0) {
        char id[CWICK_MODEL_ID_MAX];
        if (cwick_model_dir_probe(dir, id, sizeof(id)) &&
            cwick_models_list_add(l, id, dir))
            added++;
    }
    if (depth >= 2) return added;
    DIR *d = opendir(dir);
    if (!d) return added;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0)
            continue;
        if (de->d_name[0] == '.') continue;      /* .cache, .DS_Store, … */
        char child[MAX_PATH];
        if (snprintf(child, sizeof(child), "%s/%s", dir, de->d_name) >=
            (int)sizeof(child))
            continue;
        struct stat cst;
        if (stat(child, &cst) != 0 || !S_ISDIR(cst.st_mode)) continue;
        added += models_scan_recursive(child, l, depth + 1);
    }
    closedir(d);
    return added;
}

int cwick_models_scan_dir(const char *dir, cwick_model_list *l) {
    if (!dir || !*dir) return 0;
    struct stat st;
    if (stat(dir, &st) != 0 || !S_ISDIR(st.st_mode)) {
        CWICK_INFO("models", "--models-dir %s is not readable (skipped)", dir);
        return -1;
    }
    return models_scan_recursive(dir, l, 0);
}
