"""細細個 looped transformer（PyTorch 版）。有 Nvidia GPU 就自動用 CUDA，冇就用 CPU。
裝：pip install torch numpy      玩：python looped_torch.py
"""
import argparse, json, random, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

N = 32  # 每條題目有幾多個 node


def make_batch(bs, max_hops, rng):
    """題目：每個 node 指住下一個 node，連成幾條 chain。每個 node 都要答「我條 chain 嘅終點係邊個」。
    回傳 nxt[b, a] = node a 指住邊個（終點指住自己）、答案、同埋每個 node 離終點幾多步。"""
    order = np.argsort(rng.random((bs, N)), axis=1)          # 每條題目將 node 亂排
    cut = rng.random((bs, N)) < 0.15                         # 喺邊度斬開做新 chain
    run = np.zeros(bs, int)
    for i in range(N):                                       # chain 唔可以長過 max_hops
        cut[:, i] |= run >= max_hops
        run = np.where(cut[:, i], 0, run + 1)
    cut[:, -1] = True
    rows = np.arange(bs)[:, None]
    nxt = np.empty((bs, N), int)
    nxt[rows, order] = np.where(cut, order, np.roll(order, -1, axis=1))
    end, hops = np.tile(np.arange(N), (bs, 1)), np.zeros((bs, N), int)
    for _ in range(max_hops):                                # 老老實實逐步行到尾，計答案
        step = nxt[rows, end]
        hops += step != end
        end = step
    return nxt, end, hops


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class LoopedTransformer(nn.Module):
    def __init__(self, d=96, heads=4):
        super().__init__()
        self.who, self.points_to = nn.Embedding(N, d), nn.Embedding(N, d)
        self.prelude = Block(d, heads)   # 行一次
        self.core = Block(d, heads)      # 重複行嘅就係呢一層
        self.coda = Block(d, heads)      # 行一次
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, N)

    def forward(self, nxt, passes):
        x = self.who(torch.arange(N, device=nxt.device)) + self.points_to(nxt)   # 「我係邊個」+「我指住邊個」
        x0 = self.prelude(x)
        x = x0
        for _ in range(passes):          # 成個 looped transformer 嘅重點就係呢個 for loop
            x = self.core(x + x0)        # 同一組 weights；每轉都加返 prelude 嘅 output
        return self.head(self.norm(self.coda(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--train-hops", type=int, default=8)     # 訓練時 chain 最長幾多步
    ap.add_argument("--test-hops", type=int, default=16)     # 測試時去到幾長
    ap.add_argument("--train-passes", type=int, default=4)   # 訓練時每步隨機行 1 至呢個數咁多轉
    ap.add_argument("--out", default="result_torch.json")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0); random.seed(0)
    rng = np.random.default_rng(0)
    model = LoopedTransformer().to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={dev}  parameters={n_params:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        nxt, end, _ = (torch.as_tensor(t, device=dev) for t in make_batch(a.batch, a.train_hops, rng))
        passes = random.randint(1, a.train_passes)
        loss = F.cross_entropy(model(nxt, passes).flatten(0, 1), end.flatten())
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 250 == 0:
            print(f"step {step:5d}  loss {loss.item():.3f}  {time.time() - t0:.0f}s", flush=True)
    train_s = round(time.time() - t0)

    model.eval()
    nxt, end, hops = make_batch(4000, a.test_hops, np.random.default_rng(123))
    acc = {}
    with torch.no_grad():
        for passes in range(1, 9):
            pred = model(torch.as_tensor(nxt, device=dev), passes).argmax(-1).cpu().numpy()
            acc[passes] = [round(float((pred == end)[hops == h].mean()), 4) for h in range(1, a.test_hops + 1)]
            reach = next((h for h, v in enumerate(acc[passes], 1) if v < 0.9), a.test_hops + 1) - 1
            print(f"行 {passes} 轉：90% 準確度去到 {reach:2d} hops |", " ".join(f"{v * 100:3.0f}" for v in acc[passes]))
    json.dump({"device": dev, "params": n_params, "steps": a.steps, "train_seconds": train_s,
               "train_hops": a.train_hops, "train_passes": a.train_passes, "acc_by_passes": acc},
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
