"""The llama.cpp bench's workloads, against any server, so the numbers line up.

D:\\llama.cpp\\bench\\bench.ps1 starts llama-server per config and sends, in order: a warm-up, a
128-token count, two 256-token stories (decode speed from each), and a ~4k-token summarise request
with 16 tokens out (prefill speed). This sends the same requests to a server that is already running,
either llama-server (OpenAI chat API) or sp-daemon (`/v1/chat`), and appends one row to a CSV.

    python bench/bench.py --kind sp --url http://127.0.0.1:3010 --log bench/daemon-3010.log --name g26b
    python bench/bench.py --kind openai --url http://127.0.0.1:8080 --name qwen4-moe40

Speeds come from the server's own timings when it reports them (llama-server's `timings`), which is
what bench.ps1 recorded; otherwise from the client clock, with time to first token as the prefill.
The `source` column says which. Standard library only.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import time
import urllib.request

PARA = ("The lighthouse stood at the edge of the world, its lamp turning slowly through the long winter "
        "nights while the sea threw itself against the rocks below. ")
LONG = PARA * 150  # roughly 4k tokens, as in bench.ps1

FIELDS = ["when", "name", "kind", "url", "decode_tps", "decode_tps2", "prefill4k_tps", "prefill_s",
          "prefill_tokens", "source", "vram_mib", "note"]


def post(url, body, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    chunks = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        while True:
            line = r.readline()
            if not line:
                break
            if first is None and line.strip():
                first = time.perf_counter()
            chunks.append(line)
    return b"".join(chunks).decode("utf-8", "replace"), t0, first, time.perf_counter()


def sse_frames(text):
    """`data:` payloads of an SSE body, parsed where they are JSON."""
    out = []
    for line in text.splitlines():
        if line.startswith("data:"):
            p = line[5:].strip()
            if p and p != "[DONE]":
                try:
                    out.append(json.loads(p))
                except ValueError:
                    out.append(p)
    return out


class OpenAI:
    """llama-server: non-streaming, so `timings` comes back whole, as bench.ps1 read it."""

    def __init__(self, url, model):
        self.url, self.model = url.rstrip("/"), model

    def ask(self, content, max_tokens):
        body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
                "temperature": 0.7, "chat_template_kwargs": {"enable_thinking": False}}
        if self.model:
            body["model"] = self.model
        text, t0, _first, t1 = post(self.url + "/v1/chat/completions", body)
        d = json.loads(text)
        t = d.get("timings") or {}
        u = d.get("usage") or {}
        return {"decode_tps": t.get("predicted_per_second"),
                "prefill_tps": t.get("prompt_per_second"),
                "prompt_tokens": t.get("prompt_n") or u.get("prompt_tokens"),
                "out_tokens": t.get("predicted_n") or u.get("completion_tokens"),
                "wall": t1 - t0, "source": "server" if t else "client"}


TURN_PREFILL = re.compile(r"TURN-PHASE: prefill (\d+) tok in (\d+) ms")
TURN_TOTAL = re.compile(r"TURN-PHASE: total (\d+) ms = prefill (\d+) .*decode (\d+) \((\d+) tok, ([\d.]+) tok/s\)")


class SpDaemon:
    """sp-daemon `/v1/chat` (SSE text deltas, no token counts). The daemon logs each turn's own timings
    (`TURN-PHASE:` lines), so with `--log` those are used, like llama-server's `timings`; without it, the
    client clock, with the first frame as the end of prefill and no token counts."""

    def __init__(self, url, log):
        self.url, self.log = url.rstrip("/"), log

    def _log_size(self):
        return os.path.getsize(self.log) if self.log and os.path.exists(self.log) else 0

    def ask(self, content, max_tokens):
        # byteexact defaults on and isn't implemented for the MoE expert branch.
        body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
                "temperature": 0.7, "byteexact": False}
        start = self._log_size()
        text, t0, first, t1 = post(self.url + "/v1/chat", body)
        frames = sse_frames(text)
        errors = [f["error"] for f in frames if isinstance(f, dict) and "error" in f]
        if errors:
            raise RuntimeError("sp-daemon: " + "; ".join(errors))
        reply = "".join(f.get("delta", "") for f in frames if isinstance(f, dict))
        first = first or t1
        r = {"decode_tps": None, "prefill_tps": None, "prompt_tokens": None, "out_tokens": None,
             "wall": t1 - t0, "ttft": first - t0, "source": "client", "reply": reply}
        if self.log:
            time.sleep(0.3)  # the TURN-PHASE line can land just after the stream ends
            with open(self.log, "rb") as f:
                f.seek(start)
                new = f.read().decode("utf-8", "replace")
            pf = TURN_PREFILL.findall(new)
            tot = TURN_TOTAL.findall(new)
            if pf and tot:
                n_pf, pf_ms = int(pf[-1][0]), int(pf[-1][1])
                _total, _pre, _dec_ms, n_dec, tps = tot[-1]
                r.update(decode_tps=float(tps), prompt_tokens=n_pf, out_tokens=int(n_dec),
                         prefill_tps=n_pf / (pf_ms / 1000) if pf_ms else None, ttft=pf_ms / 1000,
                         source="server")
        return r


def vram_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kind", choices=["openai", "sp"], required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--name", required=True, help="config name for the CSV row")
    ap.add_argument("--model", default="", help="model field for OpenAI-style servers")
    ap.add_argument("--csv", default=os.path.join(os.path.dirname(__file__), "results.csv"))
    ap.add_argument("--note", default="")
    ap.add_argument("--log", default="", help="sp-daemon's SP_DAEMON_LOG, for its own per-turn timings")
    ap.add_argument("--show", action="store_true", help="print each reply")
    a = ap.parse_args()

    s = OpenAI(a.url, a.model) if a.kind == "openai" else SpDaemon(a.url, a.log)
    s.ask("Say hello in five words.", 16)  # warm-up (pages weights in)
    s.ask("Count from one to thirty in words.", 128)
    d1 = s.ask("Write a 200-word short story about a lighthouse keeper.", 256)
    d2 = s.ask("Write a 200-word short story about a mountain climber.", 256)
    t0 = time.perf_counter()
    pf = s.ask("Summarise this in one sentence:\n" + LONG, 16)
    pf_s = time.perf_counter() - t0
    if a.show:
        for r in (d1, d2, pf):
            print(r)

    row = {"when": time.strftime("%Y-%m-%d %H:%M"), "name": a.name, "kind": a.kind, "url": a.url,
           "decode_tps": round(d1["decode_tps"], 1) if d1["decode_tps"] else "",
           "decode_tps2": round(d2["decode_tps"], 1) if d2["decode_tps"] else "",
           "prefill4k_tps": round(pf["prefill_tps"], 1) if pf["prefill_tps"] else "",
           "prefill_s": round(pf.get("ttft", pf_s), 2), "prefill_tokens": pf["prompt_tokens"] or "",
           "source": d2["source"], "vram_mib": vram_mib() or "", "note": a.note}
    new = not os.path.exists(a.csv)
    with open(a.csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(", ".join(f"{k}={row[k]}" for k in FIELDS if row[k] != ""))


if __name__ == "__main__":
    main()
