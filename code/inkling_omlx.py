"""Inkling 2 Mini through oMLX's OpenAI-compatible API: speed, memory, pointer task.

Usage: python3 inkling_omlx.py --model Inkling-2-Mini-oQ4e-mtp --label passes3 [--n 40] [--out r.json]
Needs oMLX 0.8.1+ running on localhost:8000. Standard library only.
The API key is read from ~/.omlx/settings.json (or OMLX_API_KEY).
"""
import argparse, json, os, random, re, time, urllib.request

BASE = os.environ.get("OMLX_BASE", "http://127.0.0.1:8000")
KEY = os.environ.get("OMLX_API_KEY") or json.load(
    open(os.path.expanduser("~/.omlx/settings.json")))["auth"]["api_key"]
POOL = ("James John Robert Michael William David Richard Joseph Thomas Charles Daniel Matthew "
        "Anthony Mark Paul Steven Andrew Kevin Brian George Edward Ronald Timothy Jason Jeffrey "
        "Ryan Jacob Gary Eric Jonathan Stephen Larry Justin Scott Brandon Frank Peter Henry Jack "
        "Mary Patricia Jennifer Linda Elizabeth Barbara Susan Jessica Sarah Karen Nancy Lisa "
        "Betty Helen Sandra Donna Carol Ruth Sharon Michelle Laura Emily Anna Rachel Emma Alice "
        "Grace Rose Amy Kate Lucy Jane Diana Martin Simon Adam Oliver Victor Albert Arthur Louis "
        "Samuel Walter Harry Roger Carl Bruce Alan Philip Howard Eugene Russell").split()
HOPS = [1, 2, 3, 4, 6, 8, 12]
LONG_PROMPT = "用廣東話，三句之內解釋點解個天係藍色。"


def make_question(rng, hops):
    names = rng.sample(POOL, 3 * (hops + 1))
    chains = [names[i * (hops + 1):(i + 1) * (hops + 1)] for i in range(3)]
    facts = [f"{a} points to {b}." for c in chains for a, b in zip(c, c[1:])]
    rng.shuffle(facts)
    q = (" ".join(facts) + f"\n\nStart at {chains[0][0]} and keep following who each person "
         "points to until you reach someone who points to nobody. Who is that? "
         "Reply with the name only.")
    return q, chains[0][-1]


def call(path, body=None, method=None, timeout=600):
    req = urllib.request.Request(
        BASE + path, data=None if body is None else json.dumps(body).encode(),
        method=method or ("POST" if body is not None else "GET"),
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def chat(model, text, max_tokens, think=True):
    body = {"model": model, "messages": [{"role": "user", "content": text}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.time()
    first = None
    out, usage = "", {}
    for line in call("/v1/chat/completions", body):
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        d = json.loads(line[5:])
        if d.get("usage"):
            usage = d["usage"]
        for ch in d.get("choices", []):
            piece = ch.get("delta", {}).get("content") or ""
            if piece or ch.get("delta", {}).get("reasoning_content"):
                first = first or time.time()
            out += piece
    return out, usage, first - t0 if first else None, time.time() - t0, first


def direct(model, q):
    """No scratchpad: raw prompt that already starts the answer, so only the loops can help."""
    prompt = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
              "<|message_user|><|content_text|>" + q + "<|end_message|>"
              "<|message_model|><|content_text|>Answer:")
    r = json.load(call("/v1/completions", {"model": model, "prompt": prompt,
                                           "max_tokens": 4, "temperature": 0}))
    return r["choices"][0]["text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default="result_inkling_omlx.json")
    a = ap.parse_args()
    rng = random.Random(0)
    questions = {h: [make_question(rng, h) for _ in range(a.n)] for h in HOPS}

    chat(a.model, "Say hi.", 8, True)  # loads the model
    speeds = []
    text = ""
    for _ in range(3):
        text, usage, ttft, total, first = chat(a.model, LONG_PROMPT, 300, True)
        n = usage.get("completion_tokens", 0)
        speeds.append({"completion_tokens": n, "ttft_s": round(ttft, 2),
                       "tps": round(usage.get("generation_tokens_per_second") or
                                    (n - 1) / max(total - ttft, 1e-6), 1)})
    health = json.load(call("/health"))
    mem = health["engine_pool"]["current_model_memory"] / 1e9
    acc, misses = {}, []
    t0 = time.time()
    for h in HOPS:
        ok = 0
        for q, ans in questions[h]:
            out = direct(a.model, q)
            cands = set(re.findall(r"[A-Z][a-z]+", q.split("\n")[0]))
            got = next((w for w in re.findall(r"[A-Z][a-z]+", out) if w in cands), out.strip()[:20])
            ok += got == ans
            if got != ans and len(misses) < 30:
                misses.append({"hops": h, "want": ans, "got": got})
        acc[h] = ok / a.n
        print(f"{a.label} hops={h:2d} acc={acc[h]:.2f} chance={1/(3*(h+1)):.2f}", flush=True)
    run = {"label": a.label, "model": a.model, "n_per_hop": a.n, "speed_runs": speeds,
           "gen_tps": sorted(s["tps"] for s in speeds)[1], "model_memory_gb": round(mem, 1),
           "acc": acc, "acc_mean": round(sum(acc.values()) / len(acc), 3),
           "chain_s": round(time.time() - t0, 1), "long_answer": text, "misses": misses}
    print(json.dumps({k: run[k] for k in ("label", "gen_tps", "model_memory_gb", "acc_mean",
                                          "speed_runs")}), flush=True)
    data = json.load(open(a.out)) if os.path.exists(a.out) else {"hops": HOPS, "runs": []}
    data["runs"] = [r for r in data["runs"] if r["label"] != a.label] + [run]
    json.dump(data, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
