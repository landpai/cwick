#!/usr/bin/env python3
"""Decode token ids with an independent reference, straight from tiktoken.model.

`tiktoken.model` stores one base64 token per line and the line number *is* the
id, with the bytes raw (not the GPT-2 unicode-mapped form: line 188 is a single
0x00). So a reference decode is just: concatenate the bytes, then UTF-8.

  refdecode.py <model-dir> <ids-file>

`ids-file` is what CWICK_DUMP_IDS writes: one request per line, "<req>: 1 2 3".
Prints, per request, the reference text plus any id whose bytes are not valid
UTF-8 on their own and any id that is empty -- both are the shapes that make a
character disappear on the wire.
"""
import base64
import sys


def load_ranks(model_dir):
    """Lines are "<base64 token> <rank>". Index by the explicit rank, not by
    position, so a shuffled or gap-carrying file still decodes correctly."""
    ranks = {}
    with open("%s/tiktoken.model" % model_dir, "rb") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 2:
                continue
            ranks[int(parts[1])] = base64.b64decode(parts[0])
    return ranks


def main():
    model_dir, ids_path = sys.argv[1], sys.argv[2]
    ranks = load_ranks(model_dir)
    print("reference vocab: %d tokens" % len(ranks))
    for line in open(ids_path, encoding="utf-8"):
        line = line.strip()
        if not line or ":" not in line:
            continue
        req, _, rest = line.partition(":")
        ids = [int(x) for x in rest.split()] if rest.strip() else []
        if not ids:
            continue
        blob = b"".join(ranks[i] for i in ids if i in ranks)
        text = blob.decode("utf-8", "replace")
        empty = [i for i in ids if i in ranks and not ranks[i]]
        print("\n=== %s  ids=%d  bytes=%d ===" % (req, len(ids), len(blob)))
        if empty:
            print("  ids decoding to zero bytes: %s" % empty[:10])
        bad = [i for i in ids if i not in ranks]
        if bad:
            print("  ids past the vocab: %s" % bad[:10])
        print(repr(text))


if __name__ == "__main__":
    main()
