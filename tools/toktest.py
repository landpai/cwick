#!/usr/bin/env python3
"""Ask the server to echo a string verbatim, then show the ids it actually
emitted next to their bytes.

The point is the gap between "what was asked" and "what came back": with the
reference decode in refdecode.py this proves whether a missing character was
never generated (an id the sampler cannot pick) or was generated and lost on
the way out.

  toktest.py <prompt> [--max N]
"""
import base64
import json
import os
import sys
import urllib.request

MODEL_DIR = "models/Qwen/Qwen4-35B-A3B-FP8"
IDS = os.environ.get("CWICK_IDS", "logs/ids.txt")


def ranks():
    r = {}
    for line in open("%s/tiktoken.model" % MODEL_DIR, "rb"):
        p = line.split()
        if len(p) == 2:
            r[int(p[1])] = base64.b64decode(p[0])
    return r


def ask(prompt, max_tokens=200, temperature=0):
    body = json.dumps({
        "model": "Qwen4-35B-A3B-FP8",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8001/v1/chat/completions", body,
        {"Content-Type": "application/json",
         "Authorization": "Bearer %s" % os.environ.get("CWICK_KEY", "cwick-check")})
    text = ""
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            pay = line[6:]
            if pay == "[DONE]":
                break
            try:
                d = json.loads(pay)
            except Exception:
                continue
            for c in d.get("choices", []):
                text += (c.get("delta") or {}).get("content") or ""
    return text


def last_ids():
    try:
        lines = [l for l in open(IDS) if ":" in l]
        return [int(x) for x in lines[-1].split(":", 1)[1].split()]
    except Exception:
        return []


def main():
    prompt = sys.argv[1]
    mx = 200
    if "--max" in sys.argv:
        mx = int(sys.argv[sys.argv.index("--max") + 1])
    got = ask(prompt, mx)
    r = ranks()
    print("asked : %r" % prompt)
    print("got   : %r" % got)
    print("match : %s" % (got.strip() == prompt.strip()))
    ids = last_ids()
    print("ids   : %s" % ids)
    print("pieces: %s" % [r.get(i, b"<oov>").decode("utf-8", "replace") for i in ids])


if __name__ == "__main__":
    main()
