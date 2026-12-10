#!/bin/sh
# Two identical long prompts through /v1/chat/completions, back to back.
#
# Why this exists: the serving prefix cache only pays off if the second request
# over the same tokens replays the state instead of prefilling it again. That is
# one number (total_ms) and one equivalence check (the two answers must be the
# same string at temperature 0). This script prints both, plus the server's own
# `cached_tokens` for each run.
#
#   sh tools/pfxbench.sh [repeat] [port] [max_tokens]
#
# `repeat` paragraphs of ~85 words is ~2.6K tokens at 30, ~5.2K at 60.
set -e

REPEAT=${1:-60}
PORT=${2:-8001}
MAXTOK=${3:-16}
MODEL=${4:-Qwen4-35B-A3B-FP8}
TMP=${TMPDIR:-/tmp}/cwick-pfxbench
mkdir -p "$TMP"

TOK=$(curl -s --noproxy '*' -X POST "http://127.0.0.1:$PORT/v1/auth/login" \
      -H 'Content-Type: application/json' -d '{"password":"cwick-local"}' \
      | sed -n 's/.*"token":"\([^"]*\)".*/\1/p')
[ -n "$TOK" ] || { echo "login failed on port $PORT" >&2; exit 1; }

PARA="Streaming kernels are limited by bandwidth and pointer chasing is limited by latency, so a machine with short latency and narrow bandwidth behaves differently from one with the opposite pair. The distinction matters because it decides which optimisations are worth trying: widening a load helps the first machine and does nothing for the second. "
PROMPT=""
i=0
while [ $i -lt "$REPEAT" ]; do PROMPT="$PROMPT$PARA"; i=$((i + 1)); done

BODY=$TMP/body.json
printf '{"model":"%s","max_tokens":%s,"temperature":0,"messages":[{"role":"user","content":"%s\\n\\nSummarise the distinction in one sentence."}]}' \
       "$MODEL" "$MAXTOK" "$PROMPT" > "$BODY"

run() {   # run <label>
    curl -s --noproxy '*' -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Authorization: Bearer $TOK" -H 'Content-Type: application/json' \
        --data-binary @"$BODY" -o "$TMP/$1.json" -w '%{time_total}'
}

T1=$(run first)
sleep 6      # the snapshot is written by a worker; give it a moment to land
T2=$(run second)

for L in first second; do
    U=$(sed 's/.*"usage":{\([^}]*\)}.*/\1/p' "$TMP/$L.json")
    C=$(sed 's/.*"content":"\([^"]*\)".*/\1/p' "$TMP/$L.json" | head -2 | tr '\n' ' ')
    if [ "$L" = "first" ]; then W=$T1; else W=$T2; fi
    echo "$L: wall=${W}s  usage: $U"
    echo "   content: $C"
done
echo "first=$T1s second=$T2s"
if cmp -s "$TMP/first.json" "$TMP/second.json"; then
    echo "answers: identical bodies"
else
    # usage differs (cached_tokens), so compare the content field only.
    if [ "$(sed 's/.*"content":"\([^"]*\)".*/\1/p' "$TMP/first.json")" = \
         "$(sed 's/.*"content":"\([^"]*\)".*/\1/p' "$TMP/second.json")" ]; then
        echo "answers: identical content (usage differs as expected)"
    else
        echo "answers: DIFFERENT — the replay did not reproduce the prefill"
    fi
fi
