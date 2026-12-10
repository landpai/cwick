#!/usr/bin/env python3
"""Score the HTML each endpoint returned, with the same checks for all of them.

    python3 tools/qcheck.py output/qtest

Every endpoint returns the page in a different envelope, so the first job is
to get the text out; the second is to score it. The score is deliberately
mechanical: an H5 page is broken if a tag never closes, if a script string is
left dangling, or if the file stops before </html>. Those are exactly the
failures that make a page render as a blank frame, and they are all
measurable without a browser.
"""
import json
import re
import sys
import pathlib


def text_of(path):
    """Pull the assistant text out of whichever envelope this file uses."""
    d = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(d.get("choices"), list) and d["choices"]:
        return d["choices"][0].get("message", {}).get("content") or ""
    if isinstance(d.get("content"), list) and d["content"]:
        return "".join(p.get("text", "") for p in d["content"])
    if isinstance(d.get("output"), list):
        out = []
        for item in d["output"]:
            for c in item.get("content", []) or []:
                if c.get("type") in ("output_text", "text"):
                    out.append(c.get("text", ""))
        if out:
            return "".join(out)
    if isinstance(d.get("output_text"), str):
        return d["output_text"]
    return ""


def strip_fence(s):
    """Unwrap a fenced block only when the whole answer is one.

    An answering model often starts with ```html and no newline before the
    doctype, so a naive search matches the *closing* fence of the first block
    and returns the prose between two blocks instead of the page.
    """
    m = re.match(r"\s*```[a-zA-Z]*[ \t]*\r?\n?(.*?)\r?\n?```\s*$", s, re.S)
    return m.group(1) if m else s


def score(text):
    html = strip_fence(text)
    r = {}
    r["chars"] = len(html)
    r["complete"] = html.rstrip().lower().endswith("</html>")
    r["has_svg"] = "<svg" in html.lower()
    r["has_script"] = "<script" in html.lower()
    # tag balance: <div> vs </div>, ignoring void elements
    void = {"br", "img", "input", "meta", "link", "hr", "source", "path",
            "circle", "rect", "line", "polyline", "polygon", "ellipse",
            "stop", "use", "animate", "animateTransform", "area", "base",
            "col", "embed", "param", "track", "wbr"}
    opens = re.findall(r"<([a-zA-Z][\w:-]*)(?:\s[^<>]*)?>", html)
    closes = re.findall(r"</([a-zA-Z][\w:-]*)>", html)
    from collections import Counter
    co = Counter(t.lower() for t in opens if t.lower() not in void)
    cc = Counter(t.lower() for t in closes)
    r["unclosed"] = sum(max(0, co[t] - cc[t]) for t in co)
    r["stray_close"] = sum(max(0, cc[t] - co[t]) for t in cc)
    # JS string/paren sanity inside <script>
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, re.S)
    js = "\n".join(scripts)
    r["js_quotes_odd"] = js.count("'") % 2 or js.count('"') % 2
    r["js_paren_skew"] = js.count("(") - js.count(")")
    r["js_brace_skew"] = js.count("{") - js.count("}")
    return r


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "output/qtest")
    print(f"{'file':<16}{'chars':>7}{'complete':>10}{'svg':>5}{'script':>8}"
          f"{'unclosed':>10}{'stray':>7}{'jsq_odd':>9}{'paren':>7}{'brace':>7}")
    for p in sorted(root.glob("*.json")):
        if p.stem == "systemone":
            d = json.loads(p.read_text(encoding="utf-8"))
            print(f"{p.stem:<16}{json.dumps(d, ensure_ascii=False)[:150]}")
            continue
        try:
            r = score(text_of(p))
        except Exception as e:                       # noqa: BLE001
            print(f"{p.stem:<16} parse error: {e}")
            continue
        print(f"{p.stem:<16}{r['chars']:>7}{str(r['complete']):>10}"
              f"{str(r['has_svg']):>5}{str(r['has_script']):>8}"
              f"{r['unclosed']:>10}{r['stray_close']:>7}"
              f"{str(r['js_quotes_odd']):>9}{r['js_paren_skew']:>7}"
              f"{r['js_brace_skew']:>7}")


if __name__ == "__main__":
    main()
