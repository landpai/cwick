#!/bin/sh
# Time one POST /v1/systemone against the *resident* server.
#
# Why this exists: every question in a decision request is
# "system + <state> + question", and the state is identical across them, so the
# only thing that separates a good reuse path from a bad one is how many times
# that state is prefilled. This script sends one state of `repeat` paragraphs
# with `nq` questions and prints the wall time plus the numbers the endpoint
# itself reports (prefilled_tokens / reused_tokens), so a change to the reuse
# path shows up as a token count rather than an opinion.
#
#   sh tools/systemone-bench.sh [repeat] [nq] [port] [label]
#
# Default 60 paragraphs x 3 questions is ~6.3K tokens of state: three full
# prefills there cost ~150 s on Qwen4, which is long enough for the saving to
# be unambiguous and short enough to iterate on.
set -e

REPEAT=${1:-60}
NQ=${2:-3}
PORT=${3:-8001}
LABEL=${4:-run}
HERE=$(cd "$(dirname "$0")/.." && pwd)
TMP=${TMPDIR:-/tmp}/cwick-jevbench
mkdir -p "$TMP"

TOK=$(curl -s --noproxy '*' -X POST "http://127.0.0.1:$PORT/v1/auth/login" \
      -H 'Content-Type: application/json' -d '{"password":"cwick-local"}' \
      | sed -n 's/.*"token":"\([^"]*\)".*/\1/p')
if [ -z "$TOK" ]; then echo "login failed on port $PORT" >&2; exit 1; fi

MODEL=$(curl -s --noproxy '*' "http://127.0.0.1:$PORT/v1/systemone" \
        -H "Authorization: Bearer $TOK" \
        | sed -n 's/.*"model":"\([^"]*\)".*/\1/p')
if [ -z "$MODEL" ]; then echo "systemone did not report a model" >&2; exit 1; fi

PARA="The support queue has been growing for three days. Half the tickets are the same question about a password reset link that expires before the mail arrives, the other half are refunds that were approved but never paid. Two agents are on leave next week and the team lead needs one decision rather than a list. "
STATE=""
i=0
while [ $i -lt "$REPEAT" ]; do STATE="$STATE$PARA"; i=$((i + 1)); done

# The question set is fixed; only `repeat` changes between runs, so two runs at
# different `repeat` values isolate the state cost from the question cost.
QUESTIONS='"q1":{"type":"choice","instructions":"What is the single most useful next action?","criteria":{"refund":"give the money back and close the case","replace":"send a replacement unit today","credit":"offer store credit and keep the order","repair":"pay for a repair","explain":"explain the policy and change nothing","escalate":"hand the case to a human owner","wait":"wait one more day for more information","decline":"decline the request"}}'
if [ "$NQ" -ge 2 ]; then
    QUESTIONS="$QUESTIONS,\"q2\":{\"type\":\"choice\",\"instructions\":\"Which option is safest if the facts are wrong?\",\"criteria\":{\"refund\":\"give the money back and close the case\",\"replace\":\"send a replacement unit today\",\"credit\":\"offer store credit and keep the order\",\"repair\":\"pay for a repair\",\"explain\":\"explain the policy and change nothing\",\"escalate\":\"hand the case to a human owner\",\"wait\":\"wait one more day for more information\",\"decline\":\"decline the request\"}}"
fi
if [ "$NQ" -ge 3 ]; then
    QUESTIONS="$QUESTIONS,\"q3\":{\"type\":\"choice\",\"instructions\":\"If only one thing is done, what is it?\",\"criteria\":{\"refund\":\"give the money back and close the case\",\"replace\":\"send a replacement unit today\",\"credit\":\"offer store credit and keep the order\",\"repair\":\"pay for a repair\",\"explain\":\"explain the policy and change nothing\",\"escalate\":\"hand the case to a human owner\",\"wait\":\"wait one more day for more information\",\"decline\":\"decline the request\"}}"
fi
if [ "$NQ" -ge 4 ]; then
    QUESTIONS="$QUESTIONS,\"q4\":{\"type\":\"choice\",\"instructions\":\"Which option would a careful manager refuse?\",\"criteria\":{\"refund\":\"give the money back and close the case\",\"replace\":\"send a replacement unit today\",\"credit\":\"offer store credit and keep the order\",\"repair\":\"pay for a repair\",\"explain\":\"explain the policy and change nothing\",\"escalate\":\"hand the case to a human owner\",\"wait\":\"wait one more day for more information\",\"decline\":\"decline the request\"}}"
fi

BODY=$TMP/$LABEL.json
printf '{"model":"%s","state":"%s","temperature":1.0,"questions":{%s}}' \
       "$MODEL" "$STATE" "$QUESTIONS" > "$BODY"

W=$(curl -s --noproxy '*' -X POST "http://127.0.0.1:$PORT/v1/systemone" \
    -H "Authorization: Bearer $TOK" -H 'Content-Type: application/json' \
    --data-binary @"$BODY" -o "$TMP/$LABEL.out.json" -w '%{time_total}')

# Answer keys only: the probabilities move with the numerics of a resumed
# prefill, and two runs are compared on the choice, not on the fourth decimal.
ANSWERS=$(sed 's/"probabilities":{[^}]*}//g' "$TMP/$LABEL.out.json" \
          | sed 's/.*"answers":\({[^}]*}\).*/\1/')
USAGE=$(sed 's/.*"usage":\({[^}]*}\).*/\1/p' "$TMP/$LABEL.out.json")
echo "$LABEL repeat=$REPEAT nq=$NQ wall=${W}s"
echo "  usage: $USAGE"
echo "  answers: $ANSWERS"
