"""細細個 looped transformer（MLX 版，Apple Silicon Mac 用）。同 looped_torch.py 係同一條題目、同一個 model。
裝：pip install mlx numpy      玩：python looped_mlx.py
"""
import argparse, json, random, time
import numpy as np
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten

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
        self.attn = nn.MultiHeadAttention(d, heads, bias=True)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def __call__(self, x):
        h = self.n1(x)
        x = x + self.attn(h, h, h)
        return x + self.fc2(nn.gelu(self.fc1(self.n2(x))))


class LoopedTransformer(nn.Module):
    def __init__(self, d=96, heads=4):
        super().__init__()
        self.who, self.points_to = nn.Embedding(N, d), nn.Embedding(N, d)
        self.prelude = Block(d, heads)   # 行一次
        self.core = Block(d, heads)      # 重複行嘅就係呢一層
        self.coda = Block(d, heads)      # 行一次
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, N)

    def __call__(self, nxt, passes):
        x = self.who(mx.arange(N)) + self.points_to(nxt)   # 「我係邊個」+「我指住邊個」
        x0 = self.prelude(x)
        x = x0
        for _ in range(passes):          # 成個 looped transformer 嘅重點就係呢個 for loop
            x = self.core(x + x0)        # 同一組 weights；每轉都加返 prelude 嘅 output
        return self.head(self.norm(self.coda(x)))


def loss_fn(model, nxt, end, passes):
    return nn.losses.cross_entropy(model(nxt, passes).reshape(-1, N), end.reshape(-1), reduction="mean")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--train-hops", type=int, default=8)     # 訓練時 chain 最長幾多步
    ap.add_argument("--test-hops", type=int, default=16)     # 測試時去到幾長
    ap.add_argument("--train-passes", type=int, default=4)   # 訓練時每步隨機行 1 至呢個數咁多轉
    ap.add_argument("--out", default="result_mlx.json")
    a = ap.parse_args()
    mx.random.seed(0); random.seed(0)
    rng = np.random.default_rng(0)
    model = LoopedTransformer()
    mx.eval(model.parameters())
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    dev = str(mx.default_device())
    print(f"device={dev}  parameters={n_params:,}")
    warm = int(a.steps * 0.3)                                 # 先慢慢加 learning rate，之後 cosine 落返嚟
    sched = optim.join_schedules([optim.linear_schedule(4e-5, 1e-3, warm),
                                  optim.cosine_decay(1e-3, a.steps - warm)], [warm])
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.01)
    step_fn = nn.value_and_grad(model, loss_fn)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        nxt, end, _ = (mx.array(t) for t in make_batch(a.batch, a.train_hops, rng))
        passes = random.randint(1, a.train_passes)
        loss, grads = step_fn(model, nxt, end, passes)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        if step % 250 == 0:
            print(f"step {step:5d}  loss {loss.item():.3f}  {time.time() - t0:.0f}s", flush=True)
    train_s = round(time.time() - t0)

    model.eval()
    nxt, end, hops = make_batch(4000, a.test_hops, np.random.default_rng(123))
    acc = {}
    for passes in range(1, 9):
        pred = np.array(mx.argmax(model(mx.array(nxt), passes), axis=-1))
        acc[passes] = [round(float((pred == end)[hops == h].mean()), 4) for h in range(1, a.test_hops + 1)]
        reach = next((h for h, v in enumerate(acc[passes], 1) if v < 0.9), a.test_hops + 1) - 1
        print(f"行 {passes} 轉：90% 準確度去到 {reach:2d} hops |", " ".join(f"{v * 100:3.0f}" for v in acc[passes]))
    json.dump({"device": dev, "params": n_params, "steps": a.steps, "train_seconds": train_s,
               "train_hops": a.train_hops, "train_passes": a.train_passes, "acc_by_passes": acc},
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
