#ifndef CWICK_WEMM_PROMPT_H
#define CWICK_WEMM_PROMPT_H

#include <stdbool.h>
#include <stddef.h>

#include "cwick.h"
#include "json.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WEMM_TOK_EOS         248044
#define WEMM_TOK_IM_START    248045
#define WEMM_TOK_IM_END      248046
#define WEMM_TOK_THINK_OPEN  248068
#define WEMM_TOK_THINK_CLOSE 248069
#define WEMM_TOK_VISION_START 248053
#define WEMM_TOK_VISION_END  248054
#define WEMM_TOK_IMAGE_PAD   248056
#define WEMM_TOK_VIDEO_PAD   248057
#define WEMM_TOK_AUDIO_START 248070
#define WEMM_TOK_AUDIO_END   248071
#define WEMM_TOK_AUDIO_PAD   248076

bool wemm_prompt_is_toolcall(const char *text);

#ifdef __cplusplus
}
#endif

#endif
