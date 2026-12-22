"""Decode speed where drafting should help (a file rewritten with small edits) and where it can't (fresh
code, a story), against a running OpenAI-style server: this engine or llama-server.

    python bench/draft_bench.py --url http://127.0.0.1:8090 --name draft32 --out results.jsonl

Greedy, thinking off, each request once after a warm-up. Speeds are the server's own `timings`. The
replies are kept in the output file, so runs with and without drafting can be compared. Standard
library only.
"""

import argparse
import json
import os
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def ask(url, content, max_tokens):
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"], d["timings"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, help="JSON lines, appended to")
    ap.add_argument("--only", default="", help="comma-separated task names")
    a = ap.parse_args()

    with open(os.path.join(HERE, "bench.py"), encoding="utf-8") as f:
        src = f.read().split("def vram_mib")[0]
    tasks = {
        "rewrite": ("Rename the method `ask` to `send` and the constant `PARA` to `PARAGRAPH` everywhere in this "
                    "file. Reply with the whole changed file and nothing else.\n\n```python\n" + src + "```", 2400),
        "code": ("Write a Python module with an LRU cache class (get, put, delete, resize, stats) and unit tests "
                 "for it. Code only.", 600),
        "story": ("Write a 300-word short story about a lighthouse keeper.", 400),
    }
    only = [t for t in a.only.split(",") if t]
    ask(a.url, "Say hello in five words.", 16)
    ask(a.url, "Count from one to thirty in words.", 128)
    for task, (prompt, n) in tasks.items():
        if only and task not in only:
            continue
        text, t = ask(a.url, prompt, n)
        row = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "name": a.name, "task": task,
               "tps": round(t["predicted_per_second"], 1), "tokens": t["predicted_n"],
               "drafted": t.get("draft_n", 0), "accepted": t.get("draft_n_accepted", 0), "reply": text}
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(", ".join(f"{k}={v}" for k, v in row.items() if k != "reply"), flush=True)


if __name__ == "__main__":
    main()
