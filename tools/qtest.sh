#!/bin/sh
# Output-quality sweep over the four text entry points, one payload.
#
#   sh tools/qtest.sh [OUTDIR]
#
# Same user text everywhere; the only differences are the dialect and, for
# chat/completions, the temperature (the checkpoint ships 1.00, which is what
# an agent client gets when it sends none). One generation slot means these
# run strictly one after another -- that is on purpose, so a queue never
# hides a slow path.
set -u
OUT=${1:-output/qtest}
BASE=http://127.0.0.1:8001
KEY=${CWICK_KEY:-cwick-check}
MODEL=Qwen4-35B-A3B-FP8
PROMPT_FILE=input/sample_pelican_biking.txt
mkdir -p "$OUT" || exit 1

PROMPT=$(cat "$PROMPT_FILE")
echo "prompt: $PROMPT"

# JSON-escape the prompt once (quotes, backslashes, newlines are all we can hit).
ESC=$(printf '%s' "$PROMPT" | perl -pe 's/([\\"])/\\$1/g' | perl -0pe 's/\n/\\n/g')

post() { # name path body
    name=$1; path=$2; body=$3
    echo "=== $name ($path)"
    t0=$(date +%s)
    code=$(curl -s -m 1800 -o "$OUT/$name.json" -w "%{http_code}" \
        -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
        -d "$body" "$BASE$path")
    t1=$(date +%s)
    echo "    http=$code  wall=$((t1 - t0))s  bytes=$(wc -c <"$OUT/$name.json")"
}

# 1. chat/completions at the checkpoint default (1.00) -- what an agent that
#    sends no temperature gets today.
post chat-t100 /v1/chat/completions "{
  \"model\": \"$MODEL\",
  \"messages\": [{\"role\": \"user\", \"content\": \"$ESC\"}],
  \"max_tokens\": 2400
}"

# 2. chat/completions at 0.60 -- the temperature this repo now uses for tool
#    traffic, and the one the checkpoint's own card recommends for coding.
post chat-t060 /v1/chat/completions "{
  \"model\": \"$MODEL\",
  \"messages\": [{\"role\": \"user\", \"content\": \"$ESC\"}],
  \"max_tokens\": 2400,
  \"temperature\": 0.6
}"

# 3. /v1/responses
post responses /v1/responses "{
  \"model\": \"$MODEL\",
  \"input\": \"$ESC\",
  \"max_output_tokens\": 2400,
  \"temperature\": 0.6
}"

# 4. /v1/messages (Anthropic dialect)
post messages /v1/messages "{
  \"model\": \"$MODEL\",
  \"max_tokens\": 2400,
  \"temperature\": 0.6,
  \"messages\": [{\"role\": \"user\", \"content\": \"$ESC\"}]
}"

# 5. /v1/systemone: one prefill, no generated tokens. The state is the same
#    instruction; the question asks what the instruction asks for.
post systemone /v1/systemone "{
  \"model\": \"$MODEL\",
  \"state\": \"$ESC\",
  \"questions\": {
    \"deliverable\": {
      \"type\": \"choice\",
      \"instructions\": \"What does the state ask for?\",
      \"criteria\": [
        {\"key\": \"a\", \"description\": \"a single self-contained HTML page\"},
        {\"key\": \"b\", \"description\": \"a Python script\"},
        {\"key\": \"c\", \"description\": \"a shell command\"},
        {\"key\": \"d\", \"description\": \"plain prose with no code\"}
      ]
    }
  }
}"

echo "=== done, files in $OUT"
