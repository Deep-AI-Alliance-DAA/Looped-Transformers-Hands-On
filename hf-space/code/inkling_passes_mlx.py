"""Inkling varloop on MLX: same weights, 1..5 loop passes, chain-following test.

Usage: python inkling_passes_mlx.py [--passes 1 2 3 4 5] [--n 20] [--out result.json]
Needs an mlx-lm build with Inkling 2 support (see article).
"""
import argparse, gc, json, random, re, time

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

REPO = "thinkingmachines/TML-d24-varloop-research"
POOL = ("James John Robert Michael William David Richard Joseph Thomas Charles Daniel Matthew "
        "Anthony Mark Paul Steven Andrew Kevin Brian George Edward Ronald Timothy Jason Jeffrey "
        "Ryan Jacob Gary Eric Jonathan Stephen Larry Justin Scott Brandon Frank Peter Henry Jack "
        "Mary Patricia Jennifer Linda Elizabeth Barbara Susan Jessica Sarah Karen Nancy Lisa "
        "Betty Helen Sandra Donna Carol Ruth Sharon Michelle Laura Emily Anna Rachel Emma Alice "
        "Grace Rose Amy Kate Lucy Jane Diana Martin Simon Adam Oliver Victor Albert Arthur Louis "
        "Samuel Walter Harry Roger Carl Bruce Alan Philip Howard Eugene Russell").split()
NAMES = []  # filled at runtime: names that are one token (with a leading space)
HOPS = [1, 2, 3, 4, 6, 8, 12]
LONG_PROMPT = "用廣東話，三句之內解釋點解個天係藍色。"


def make_question(rng, hops):
    names = rng.sample(NAMES, 3 * (hops + 1))
    chains = [names[i * (hops + 1):(i + 1) * (hops + 1)] for i in range(3)]
    facts = [f"{a} points to {b}." for c in chains for a, b in zip(c, c[1:])]
    rng.shuffle(facts)
    start, end = chains[0][0], chains[0][-1]
    q = (" ".join(facts) + f"\n\nStart at {start} and keep following who each person points to "
         "until you reach someone who points to nobody. Who is that? "
         "Reply with the name only.")
    return q, end


def build(tok, text, direct=True):
    ids = tok.apply_chat_template([{"role": "user", "content": text}],
                                  add_generation_prompt=True, reasoning_effort="none")
    if direct:  # force the answer to start right away: no thinking text, only the loops
        ids = ids + tok.encode("<|message_model|><|content_text|>Answer:", add_special_tokens=False)
    return ids


def gen(model, tok, prompt, max_tokens, sampler):
    text, last = "", None
    for r in stream_generate(model, tok, prompt, max_tokens=max_tokens, sampler=sampler):
        text += r.text
        last = r
    return text, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="result_inkling_mlx.json")
    a = ap.parse_args()

    path = snapshot_download(REPO)
    base = json.load(open(f"{path}/config.json"))
    from mlx_lm.utils import load_tokenizer
    from pathlib import Path
    tok0 = load_tokenizer(Path(path))
    first = {}
    for n in POOL:
        t = tok0.encode(" " + n, add_special_tokens=False)
        if len(t) == 1:
            first[n] = t[0]
    NAMES.extend(first)
    print(len(NAMES), "single-token names", flush=True)
    assert len(NAMES) >= 3 * (max(HOPS) + 1)
    rng = random.Random(0)
    questions = {h: [make_question(rng, h) for _ in range(a.n)] for h in HOPS}
    sampler = make_sampler(temp=0.0)
    out = {"repo": REPO, "n_per_hop": a.n, "hops": HOPS, "runs": []}

    for p in a.passes:
        tc = json.loads(json.dumps(base["text_config"]))
        tc["loop_config"]["num_passes"] = p
        t0 = time.time()
        model, tok = load(path, model_config={"text_config": tc})
        load_s = time.time() - t0
        mx.reset_peak_memory()
        acc, samples = {}, []
        t0 = time.time()
        for h in HOPS:
            ok = 0
            for q, ans in questions[h]:
                # No scratchpad: read the token right after "Answer:" and pick the
                # most likely name among everyone mentioned in the puzzle.
                logits = model(mx.array([build(tok, q)]))[0, -1]
                cands = sorted(set(re.findall(r"[A-Z][a-z]+", q.split("\n")[0])))
                scores = [logits[first[c]].item() for c in cands]
                pick = cands[scores.index(max(scores))]
                ok += pick == ans
                if len(samples) < 40 and pick != ans:
                    samples.append({"hops": h, "want": ans, "got": pick})
            acc[h] = ok / a.n
            print(f"passes={p} hops={h:2d} acc={acc[h]:.2f} chance={1/(3*(h+1)):.2f}", flush=True)
        chain_s = time.time() - t0
        text, r = gen(model, tok, build(tok, LONG_PROMPT, direct=False), 300, sampler)
        run = {"passes": p, "load_s": round(load_s, 1), "chain_s": round(chain_s, 1),
               "acc": acc, "gen_tps": round(r.generation_tps, 1),
               "prompt_tps": round(r.prompt_tps, 1),
               "peak_gb": round(mx.get_peak_memory() / 1e9, 1),
               "long_answer": text, "misses": samples}
        print(json.dumps({k: run[k] for k in ("passes", "load_s", "chain_s", "gen_tps", "peak_gb")}),
              flush=True)
        print(text, flush=True)
        out["runs"].append(run)
        json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
        del model
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
