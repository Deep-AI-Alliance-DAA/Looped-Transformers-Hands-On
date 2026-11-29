"""Inkling varloop on an Nvidia GPU through vLLM: same weights, 1..5 loop passes.

Usage: python3 inkling_vllm.py --vllm /path/to/venv/bin/vllm --gpu 1 --mem 0.72 --label rtx5090
       [--passes 1 2 3 4 5] [--n 40] [--out result.json]
Needs a vLLM build with Inkling 2 support (0.35+ / nightly). Standard library only.
Starts one local vLLM server per pass count (the pass count is a load-time override),
runs the same chain test and questions (seed 0) as the MLX scripts, then stops that server.
"""
import argparse, json, os, random, re, shutil, signal, subprocess, time, urllib.request

REPO = "thinkingmachines/TML-d24-varloop-research"
BASE = ""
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


def call(path, body=None, timeout=600):
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def speed(max_tokens=300):
    body = {"model": "inkling", "messages": [{"role": "user", "content": LONG_PROMPT}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    t0, first, n, text = time.time(), None, 0, ""
    for line in call("/v1/chat/completions", body):
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        d = json.loads(line[5:])
        if d.get("usage"):
            n = d["usage"]["completion_tokens"]
        for ch in d.get("choices", []):
            dl = ch.get("delta", {})
            piece = (dl.get("content") or "") + (dl.get("reasoning_content") or dl.get("reasoning") or "")
            if piece:
                first = first or time.time()
                text += piece
    return {"completion_tokens": n, "ttft_s": round(first - t0, 2),
            "tps": round((n - 1) / max(time.time() - first, 1e-6), 1)}, text


def direct(q):
    """No scratchpad: raw prompt that already starts the answer, so only the loops can help."""
    prompt = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
              "<|message_user|><|content_text|>" + q + "<|end_message|>"
              "<|message_model|><|content_text|>Answer:")
    r = json.load(call("/v1/completions", {"model": "inkling", "prompt": prompt, "max_tokens": 4,
                                           "temperature": 0, "skip_special_tokens": False}))
    return r["choices"][0]["text"]


def gpu_used(gpu):
    o = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout
    try:
        return int(o.strip())
    except ValueError:  # unified-memory boxes (GB10) report N/A
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm", required=True)
    ap.add_argument("--gpu", type=int, required=True, help="nvidia-smi index")
    ap.add_argument("--mem", type=float, required=True, help="vLLM --gpu-memory-utilization")
    ap.add_argument("--label", required=True)
    ap.add_argument("--passes", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--host-ram", default="30G", help="cap on host RAM for the server")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--max-len", type=int, default=4096, help="context length; lower it if VRAM is tight")
    ap.add_argument("--kv-gib", type=float, default=0,
                    help="fixed KV cache size in GiB; use on unified-memory boxes (GB10) where vLLM's free-memory profiling is unreliable")
    ap.add_argument("--model", default=REPO, help="repo id or a local folder with the checkpoint")
    ap.add_argument("--out", default="result_inkling_vllm.json")
    a = ap.parse_args()
    global BASE
    BASE = f"http://127.0.0.1:{a.port}"
    rng = random.Random(0)
    questions = {h: [make_question(rng, h) for _ in range(a.n)] for h in HOPS}
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(a.gpu))
    out = {"repo": REPO, "label": a.label, "engine": "vLLM", "n_per_hop": a.n, "hops": HOPS,
           "gpu_memory_utilization": a.mem, "kv_cache_gib_fixed": a.kv_gib or None,
           "max_model_len": a.max_len, "runs": []}

    for p in a.passes:
        cmd = [a.vllm, "serve", a.model, "--host", "127.0.0.1", "--port", str(a.port),
               "--served-model-name", "inkling", "--max-model-len", str(a.max_len),
               "--gpu-memory-utilization", str(a.mem),
               "--limit-mm-per-prompt", json.dumps({"image": 0}),  # text only
               "--hf-overrides", json.dumps({"text_config": {"loop_num_passes": p}})]
        if a.kv_gib:
            cmd += ["--kv-cache-memory-bytes", str(int(a.kv_gib * 2**30))]
        if shutil.which("systemd-run"):  # keep the server from starving other services of host RAM
            cmd = ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={a.host_ram}",
                   "-p", "MemorySwapMax=0"] + cmd
        before = gpu_used(a.gpu)
        log = open(f"vllm_{a.label}_p{p}.log", "w")
        t0 = time.time()
        srv = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            ok = False
            while time.time() - t0 < 900 and srv.poll() is None:
                try:
                    call("/health", timeout=3)
                    ok = True
                    break
                except Exception:
                    time.sleep(3)
            if not ok:
                raise SystemExit(f"server did not come up for passes={p}; see {log.name}")
            load_s = time.time() - t0
            speed(16)  # warm-up
            sp = [speed()[0] for _ in range(2)]
            s3, text = speed()
            sp.append(s3)
            acc, misses = {}, []
            t1 = time.time()
            for h in HOPS:
                good = 0
                for q, ans in questions[h]:
                    got_raw = direct(q)
                    cands = set(re.findall(r"[A-Z][a-z]+", q.split("\n")[0]))
                    got = next((w for w in re.findall(r"[A-Z][a-z]+", got_raw) if w in cands), got_raw.strip()[:20])
                    good += got == ans
                    if got != ans and len(misses) < 30:
                        misses.append({"hops": h, "want": ans, "got": got})
                acc[h] = good / a.n
                print(f"{a.label} passes={p} hops={h:2d} acc={acc[h]:.2f} chance={1/(3*(h+1)):.2f}", flush=True)
            logtxt = open(log.name, errors="replace").read()
            m = re.search(r"Model loading took ([\d.]+) GiB", logtxt)
            kv = re.search(r"Available KV cache memory: ([\d.]+) GiB", logtxt)
            kvt = re.search(r"GPU KV cache size: ([\d,]+) tokens", logtxt)
            mem_kb = [int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0]
            run = {"passes": p, "load_s": round(load_s, 1), "speed_runs": sp,
                   "gen_tps": sorted(s["tps"] for s in sp)[1],
                   "weights_gib": float(m.group(1)) if m else None,
                   "kv_cache_gib": float(kv.group(1)) if kv else (a.kv_gib or None),
                   "kv_cache_tokens": int(kvt.group(1).replace(",", "")) if kvt else None,
                   "host_mem_available_gib": round(mem_kb / 2**20, 1),
                   "gpu_reserved_mib": None if before is None else gpu_used(a.gpu) - before,
                   "acc": acc, "acc_mean": round(sum(acc.values()) / len(acc), 3),
                   "chain_s": round(time.time() - t1, 1), "long_answer": text, "misses": misses}
            print(json.dumps({k: run[k] for k in ("passes", "load_s", "gen_tps", "weights_gib",
                                                  "gpu_reserved_mib", "acc_mean")}), flush=True)
            out["runs"].append(run)
            json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
        finally:
            if srv.poll() is None:  # stop only the server this script started
                os.killpg(srv.pid, signal.SIGTERM)
                try:
                    srv.wait(60)
                except subprocess.TimeoutExpired:
                    os.killpg(srv.pid, signal.SIGKILL)
            log.close()
            time.sleep(5)


if __name__ == "__main__":
    main()
