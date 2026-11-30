# 大家都在做 Agent，我去玩 Looped Transformers

[English](https://github.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/blob/main/medium/en.md) · [繁體中文](https://github.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/blob/main/medium/zh-TW.md) · **简体中文** · [廣東話](https://github.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/blob/main/medium/yue.md)

大家都在做 Agent。这次我没有跟，改去玩另一样东西：**looped transformer**。我在自己的 RTX 5090 用 PyTorch 训练了一个小的，在 M5 Ultra 用 MLX 又训练了一个，每次不用半分钟。之后再在四部机器上把真实的 looped model Inkling 由 1 轮跑到 5 轮：RTX 5090、L20 和一部 GB10 经 vLLM，Mac 经 oMLX 0.8.4 和纯 MLX。这篇文章由零讲起，附上 code 和运行方法。

### 一句话讲完

> 一般 model 想推理得深一点，就要加层数。Looped transformer 不加层，而是把中间那几层**多跑几轮**。

就是这么简单。同一组权重，用多几次。

![一般 transformer 与 looped transformer 的对比](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh-CN/01-standard-vs-looped.gif)

### 用考试来想

想像你正在解一条数学题。

- **Agent 的做法**：想一步，写下来，回头看自己写了什么，再想下一步。草稿纸越写越长。写字很慢，纸也有限。
- **Looped transformer 的做法**：下笔之前，先在脑中把题目多想两三轮。纸上一个字都没有多。

两者不是二选一。Agent 的每一步仍然是 model 在思考；model 本身想得深一点，外面那个循环就可以少跑几轮。

![循环在哪里跑：Agent 在外面，looped transformer 在里面](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/img/zh-CN/01-where-the-loop-lives.png)

### 为什么重要

一个 model 有两样东西，以前是绑在一起的：

![是什么 / 靠什么得来](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-CN-01.png)

一般 transformer 加一层，两样一起增加。只想多推几步，也得多付 RAM。

Looped transformer 把两者拆开：权重占的 RAM 不变，用时间换步数。所以它最适合 RAM 紧张的地方，例如笔记本电脑、单张显卡、手机。

![加层还是多绕几轮：RAM、推理步数和时间的示意比较](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/img/zh-CN/02-layers-vs-passes.png)

代价也要讲清楚。跑 3 轮就慢 3 倍。而且它**不会令 model 知道更多**，因为参数没有增加。David Louapre 的原文做过实验，要三个小 model 死记 100 万条随机事实：loop 4 轮的和没有 loop 的记住的数量几乎一样（约 29 万条），参数多 2.4 倍的那个才记到 66 万条。

上星期有两个真实 model 就是用这一招：Thinking Machines 的 **Inkling 2 Mini**（24 层，中间 12 层跑 3 轮）和 Z.ai 的 **GLM-5.4**（28 层跑 2 轮）。

### Model 里面只有三个部分

1.  **Prelude**（开头）：运行一次，把输入转成 model 自己能处理的东西。
2.  **Core**（中间）：重复运行的就是这一部分。
3.  **Coda**（结尾）：运行一次，把结果转回答案。

![Prelude、Core、Coda 三个部分](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/img/zh-CN/03-prelude-core-coda.png)

整个重点其实只是一个 `for` 循环：

    x0 = prelude(x)
    x = x0
    for _ in range(passes):      # 跑多少轮，运行时才决定
        x = core(x + x0)         # 同一组权重；每轮加回 prelude 的输出
    answer = coda(x)

每轮加回 `x0` 是为了稳定：让 model 每一轮都记得题目本身是什么。Inkling 也是每轮由 prelude 的输出重新开始。

### 我自己的实验：追箭头

题目很简单：32 个 node，每个指向下一个，连成几条 chain。每个 node 都要回答「我这条 chain 的终点是哪一个」。

![为什么每层可达距离可以加倍](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh-CN/02-pointer-jumping.gif)

（示意图，不是数据。）最直接的做法是一层走一个箭头。但 attention 有一招叫 **pointer jumping**：每个 node 同时问「我指向的那个，它又指向谁？」一层之后，每个 node 都知道两步之后是谁；再一层就是四步、八步。每层加倍。

这条题目是原文寻宝游戏的简化版，code 是我自己写的。Model 很小：

- 344,960 个参数，prelude、core、coda 各一层
- 训练时 chain **最长 8 步**，每个 training step 随机跑 1 至 4 轮
- 测试时去到 **16 步**，也就是它从未见过的长度

四部机器的结果（准确度达 90% 的最长 chain）：

![中间跑多少轮 / RTX 5090（PyTorch） / L20（PyTorch） / GB10（PyTorch） / M5 Ultra（MLX）](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-CN-02.png)

![RTX 5090 的结果](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh-CN/09-my-own-run-rtx5090.gif)

![M5 Ultra 使用 MLX 的结果](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh-CN/10-my-own-run-m5ultra-mlx.gif)

可以看到三件事：

- **跑 1 轮，刚好到 8 步就停。** 1 轮即总共 3 层，2 × 2 × 2 = 8。9 步以上是 0%。
- **多跑几轮，没有训练过的 16 步也答得到。** 权重一个都没有改，只是跑久了。
- **两部机器训练出来的 model 不完全一样。** 5090 那个 2 轮已经到 15 步，Mac 那个要 3 轮才稳定。两个 framework 起始的随机权重不同，训练出来的解法就有少许出入。每部机器我只跑了一次，所以这个差别不能用来判断 MLX 和 PyTorch 哪个较好。

时间方面，这个 model 小到数字没有比较意义。不要把 30 秒和 16 秒当成 Mac 对 5090 的 benchmark。

### 在 Nvidia 上怎样玩

**我的小 model**（有 GPU 会自动用 CUDA，没有就用 CPU）：

    pip install torch numpy
    python looped_torch.py

想看它的极限，可以改用 `--train-hops 16 --test-hops 32 --train-passes 6`。

**真实 model：Inkling。** 我用可以自选轮数的 research 版（`TML-d24-varloop-research`，约 20 GB），在三部 Nvidia 机器上经 [vLLM](https://github.com/vllm-project/vllm) 实际跑了：RTX 5090（32 GB）、L20（48 GB），以及一部 GB10（MSI EdgeXpert：Arm CPU，128 GB 内存由 CPU 和 GPU 共用）。

先说一个陷阱。我测试当日（2026-11-29）vLLM 的正式版还加载不了 Inkling，所以我在一个独立环境安装了 nightly 版（`0.34.1rc1.dev335`；GB10 是 Arm 架构，用的是下一个 commit 的 aarch64 wheel，`dev336`）：

    python3 -m venv vllm-venv
    vllm-venv/bin/pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly

轮数在启动 server 时设置，只是 override 里的一个数字，硬盘上的权重完全不变：

    vllm-venv/bin/vllm serve thinkingmachines/TML-d24-varloop-research 
      --hf-overrides '{"text_config": {"loop_num_passes": 3}}' 
      --limit-mm-per-prompt '{"image": 0}' 
      --max-model-len 1024 --gpu-memory-utilization 0.75

    python3 inkling_vllm.py --vllm vllm-venv/bin/vllm --gpu 1 --mem 0.75 --label rtx5090 --max-len 1024   # 我的测试 script

`file inkling_vllm.py` 会为每个轮数开一个 server，问和 Mac 那边相同的题目，然后关掉那个 server。

结果（同一份 checkpoint，只改轮数）：

**每秒输出多少 token**（越高越快）

![轮数 / RTX 5090 / L20 / GB10](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-CN-03.png)

**答对率**（随机猜大约 8%）

![轮数 / RTX 5090 / L20 / GB10](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-CN-04.png)

**每 1,000 个 token 的 KV cache**（5090 和 L20 相同）

![轮数 / KV cache](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-CN-05.png)

![Inkling 在 RTX 5090、L20 和 GB10 上经 vLLM：不同轮数的速度和准确度](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh-CN/13-inkling-passes-nvidia-vllm.gif)

- **每多一轮就慢一截，幅度和预计的差不多。** 这个 model 有 24 层，中间 12 层重复运行，所以 1 轮是跑 24 层，3 轮是跑 48 层。层数加倍，5090 由每秒 349 个 token 变成 183 个，几乎刚好一半。L20 也一样（200 变 107）。GB10 跌幅小一点（68 变 38）。
- **权重没有增加。** 三部机器在每个轮数下，vLLM 报告的权重都是 17.64 GiB。
- **KV cache 却会增加，这是「RAM 不变」没有说的部分。** 每一轮都要保留自己的 attention cache，所以每 1,000 个 token 的 context 所需内存是直线上升的，由 1 轮的 0.46 GiB 到 5 轮的 1.39 GiB。Prompt 短的时候不会察觉，context 长就会：跑 4 轮时，vLLM 在我给它的内存之内开不了 4,096 token 的 context，直接拒绝启动。
- **追箭头题的走势和 Mac 上一样。** 1 轮和 2 轮持平，3 轮上一级，之后没有再进步。题目相同，同样「不准写草稿」（只看 "Answer:" 之后第一个 token），每个轮数 280 条题目，只跑一次，随机猜约 8%。它支持「那几轮确实有在做事」，更细的结论就说不了。
- **两张卡都是共用的。** 5090 本身已经有另一个服务占用 7 GB，L20 被占用 20 GB，我没有停掉它们。所以 context 设得很短：5090 是 1,024 token（4、5 轮是 512），L20 是 4,096（4、5 轮是 2,048）。官方要求 32 GB VRAM；context 短的话，5090 剩下的 23 GB 已经跑得动。
- **GB10 是三部之中最慢、内存最多的。** 它有 128 GB，但由 CPU 和 GPU 共用；跑 3 轮时每秒 38 个 token，5090 是 183 个。它同样是共用的：LM Studio 加载了另外三个 model（约 53 GB），我没有停掉。Context 和 5090 一样是 1,024 token。
- **GB10 多了三件事要处理。** 第一，vLLM 第一次启动时要编译一个小工具，需要 Python 的 header（`python3-dev`）。第二，启动很慢：第一个 server 约 6 分钟，之后每个 2 至 3 分钟，两张卡只要 24 秒。第三件最花时间：内存是共用的，vLLM 量度「GPU 可用内存」期间数字会变，所以 `--gpu-memory-utilization` 靠不住。设 0.2 时，它在权重之外再给了 KV cache 21.4 GiB；设 0.1 时就以 "Error in memory profiling" 拒绝启动。最后可行的做法是直接指定 KV cache 大小，并把比例设低：`--kv-cache-memory-bytes 8589934592 --gpu-memory-utilization 0.05`（8 GiB，我的 script 里是 `--kv-gib 8 --mem 0.05`）。1 轮是用第一种方法跑的，2 至 5 轮用固定大小。固定 8 GiB 之下，2 轮时 cache 放得下 11,389 个 token，5 轮时是 5,693 个，即每 1,000 token 0.70 和 1.41 GiB，增幅和两张卡一样。
- **不要把这些速度和下面 Mac 的数字当成硬件 benchmark 来比较。** 引擎不同（这里是 vLLM，Mac 那边是未合并的 mlx-lm branch 或 oMLX），oMLX 用的还是 4-bit checkpoint。

我也试过 model card 上的 `transformers` 写法（`AutoModelForMultimodalLM.from_pretrained(model_id, text_config={"loop_num_passes": 2})`）。在我的机器上权重加载得非常慢，我把它停掉了，所以这条路我不能保证。另外还有给 llama.cpp 用的 GGUF 版（`ggml-org/Inkling-2-Mini-GGUF`），我没有跑过。

### 在 Mac（MLX）上怎样玩

**我的小 model**：

    pip install mlx numpy
    python looped_mlx.py

MLX 版和 PyTorch 版是同一个 model、同一条题目，两份 code 几乎逐行对应。写法上最大的分别是 MLX 是 lazy 的，要调用 `mx.eval(...)` 才会真正计算。

**真实 model：Inkling。** Mac 上有两条路，两条我都在 M5 Ultra 上实际跑了：

![路线一：oMLX / 路线二：纯 MLX](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-CN-06.png)

![在 Mac 上玩 Inkling 的两条路](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/img/zh-CN/04-mac-two-routes.png)

#### 路线一：oMLX 0.8.4（最简单、最快）

[oMLX](https://github.com/jundot/omlx) 是一个 Mac app，内含 MLX server。它由 0.8.1 开始支持 Inkling 2 Mini，0.8.4（2026-11-26）再加入专为 loop 层编写的 Metal kernel 和 LoopCD。我的 Mac 原本是 0.8.0，早了一个版本，还没有 Inkling 支持，所以升级到 0.8.4。

步骤只有三个：

1.  到 [GitHub releases](https://github.com/jundot/omlx/releases) 下载 0.8.4 的 DMG（macOS 26/27 选 `macos26-27`），取代旧的 app 后重新打开。设置和 model 都存放在 `~/.omlx`，不会遗失。
2.  在 oMLX 的下载页面找 `mlx-community/Inkling-2-Mini-oQ4e-mtp`，16.9 GB。
3.  当作一般的 OpenAI API 使用：

<!-- -->

    curl http://localhost:8000/v1/chat/completions 
      -H "Authorization: Bearer $OMLX_API_KEY" -H "Content-Type: application/json" 
      -d '{"model": "Inkling-2-Mini-oQ4e-mtp", "messages": [{"role": "user", "content": "Why is the sky blue?"}]}'

    python3 inkling_omlx.py --model Inkling-2-Mini-oQ4e-mtp --label passes3   # 我的测试 script

下载完成后，oMLX 会自动认出它是 `inkling2_loop`，config 写明 24 层当中第 6 至 18 层跑 3 轮。

结果（全部都是 3 轮，M5 Ultra）：

![设置 / 每秒输出多少 token / 内存 / 答对率](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-CN-07.png)

![同样跑 3 轮，oMLX 0.8.4 快多少](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh-CN/12-inkling-omlx-speed-m5ultra.gif)

- **快了两倍多。** 同样跑 3 轮，由每秒 46 个 token 变成 106 个；再打开 MTP 达到 124 个。MTP 是让 model 一次预先猜后面几个 token，猜对就省下时间。
- **MTP 只改变速度，不改变答案。** 打开和关闭时，280 条追箭头题的答案完全相同。
- **LoopCD 在这条题目上看不出分别。** LoopCD 是选 token 时拿最后一轮与第一轮比较。打开后 280 条答对 69 条，未打开是 66 条，相差 3 条等于没有分别；速度则慢了约一成（106 变 94）。LoopCD 加 MTP 那一组的三次计时是 83、104、120，波动很大，104 这个数字不宜看得太准。
- **两条路的数字不能直接比较。** Checkpoint 不同（4-bit 16 GB 对原版 20 GB），所以「快两倍多」当中有多少来自 oMLX 的 kernel、多少来自量化，我无法分开。答对率的量度方法和题目也略有不同，24% 对 28% 不代表 oMLX 版本较差。
- **在 oMLX 关不掉 thinking。** 我在 chat API 传入 `reasoning_effort: "none"`，它仍然先写一段 thinking。所以「不准写草稿」的测试我改用 `/v1/completions`，自行组合 prompt，逼它在 "Answer:" 之后直接作答。
- **在 oMLX 可以改轮数，但只有 3 轮有用。** 界面没有轮数选项，不过它会读取 model 文件夹内 `config.json` 的 `loop_config.num_passes`。我备份了 config，逐次改成 1 至 5，unload 后再 load，完成后还原（`code/omlx_passes.sh`）：

![轮数 / 每秒输出多少 token / 内存 / 答对率](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-CN-08.png)

速度同样随轮数下降，但答对率一离开 3 轮就跌到随机猜（约 8%）甚至更差。原因是这份 checkpoint 训练时固定跑 3 轮（config 写着 `is_varloop: false`），不像路线二那份 research 版是训练成 1 至 5 轮都可以。所以在 oMLX 改轮数只换到速度，换不到可用的答案；想逐个轮数测试，仍然要走路线二。这次 3 轮的三次计时是 97、113、126（中位数 113），上表那次是 124，即这个数字本身有一成左右的波动。内存只有 3 轮是 18.4 GB，其余是 17.7 GB，与关闭 MTP 时相同，看来 MTP 在其他轮数没有激活，这一点我没有再查。

#### 路线二：纯 MLX（可以自选轮数）

这条路用的是可以自选轮数的 research 版 `TML-d24-varloop-research`（一个 20 GB 的 checkpoint）。

有一个陷阱要先说。官方 blog 写 `pip install mlx-lm` 就可以，但我测试当日（2026-11-29）最新版本 0.32.2 还没有 Inkling。支持仍是一个未合并的 pull request（[\#2086](https://github.com/ml-explore/mlx-lm/pull/2086)），所以我安装了那个 branch。它需要 Python 3.11 或以上：

    export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MLX_LM=0.32.3
    pip install "mlx-lm @ https://github.com/jundot/mlx-lm/archive/e2b5bbd3bd.zip"
    python inkling_passes_mlx.py        # 1 至 5 轮逐个测试

改轮数只是改 config 里的一个数字，权重完全不变：

    cfg = json.load(open(f"{path}/config.json"))["text_config"]
    cfg["loop_config"]["num_passes"] = 2            # 1 至 5
    model, tok = load(path, model_config={"text_config": cfg})

结果（同一份 checkpoint，只改轮数）：

![中间 12 层跑多少轮 / 每秒输出多少 token / 内存 / 答对率](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-CN-09.png)

![Inkling 在 M5 Ultra 上：不同轮数的速度、内存和准确度](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh-CN/11-inkling-passes-m5ultra-mlx.gif)

- **内存完全没有增加（我的 prompt 都很短），速度随轮数下降。** 这就是上面说的「RAM 不变，用时间换步数」，在真实 model 上看得很清楚。
- **追箭头题：1 轮到 3 轮有进步，之后持平。** 题目和我的小 model 那条一样，只是写成英文句子（"Amy points to Ben."）。我不让它写草稿，直接看它在 "Answer:" 之后第一个 token 选哪个名字，所以只有内部循环帮得上忙。随机猜大约是 8%。
- **不要太倚重这些准确度数字。** 每格只有 40 条题目，只跑了一次，连 1 步的题目也只答对三成左右。这个结果支持「多两轮有帮助」这个方向，但说明不了多少轮最好。这个 model 平时会先写一段 thinking 才回答，我是刻意拿走了它的草稿纸。

MLX 是 Apple Silicon 专用的。我试过在 Linux 上跑：CPU 版慢到跑不完，CUDA 版在我的 GPU 机器上编译不了。Nvidia 用 PyTorch 和 vLLM，Mac 用 MLX。

### 四台机器放在一起

上面 Nvidia 和 Mac 是分开讲的，这里把四台机器放进同一个表。全部用同一份 research checkpoint，只改轮数；三台 Nvidia 机器用 vLLM，Mac 用纯 MLX。最后一栏 oMLX 是另一份 4-bit checkpoint（`Inkling-2-Mini-oQ4e-mtp`），训练时固定 3 轮。

**每秒输出多少 token**（越高越快）

![轮数 / RTX 5090 / L20 / GB10 / M5 Ultra（纯 MLX） / M5 Ultra（oMLX）](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-CN-10.png)

**答对率**（随机猜大约 8%）

![轮数 / RTX 5090 / L20 / GB10 / M5 Ultra（纯 MLX） / M5 Ultra（oMLX）](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-CN-11.png)

oMLX 一栏是修改 config 逐个轮数跑出来的。它比纯 MLX 快，但那份 checkpoint 训练时固定 3 轮，所以只有 3 轮答得对，其余轮数跌到随机猜的水平。

![Inkling 在四台机器跑 1 至 5 轮](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh-CN/14-inkling-passes-four-machines.gif)

- **「答对」是指追箭头题的答对率。** 题目给出一串「Amy 指向 Ben、Ben 指向 Carl……」，问从某个人开始沿着箭头走几步会到达谁。Model 不准写草稿，只看它第一个答案，所以它只能靠内部循环去算。280 条题目答对的百分比就是这个数字；随机猜大约是 8%。
- **四台机器走势一样。** 轮数越多越慢；答对率在 3 轮上一级，之后没有再升。
- **Mac 不是最慢的，要看用哪个引擎。** 只看 3 轮（Inkling 2 Mini 的设置），由快到慢排列：

![3 轮排名 / 机器 / 引擎 / 每秒 token / 答对率](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-CN-12.png)

用纯 MLX，Mac 只比 GB10 快；改用 oMLX 就比 L20 快，仅次于 5090。图中斜纹的一组长条就是 oMLX。排名表用的 124 来自之前单独跑 3 轮的那次，逐个轮数跑的那次是 113，两个数字都比 L20 快。

- **不要当成硬件 benchmark。** Mac 用的引擎不同（MLX 对 vLLM），每格只跑了一次。oMLX 用的是另一份 4-bit checkpoint，训练时固定 3 轮，所以它快了多少来自引擎、多少来自量化，分不出来。

### 引擎调校：同一台机器可以快很多

上面的排名不是硬件的极限。同一台 M5 Ultra，由纯 MLX 改用 oMLX，3 轮就由每秒 46 个 token 变成 124 个，机器没有变，变的是 inference 引擎和它的设置。所以看这类数字时，要一并问「引擎调校过没有」。

我实际量到的调校：

![调校 / 机器 / 结果](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-CN-13.png)

还有几项我**没有试**，但很可能有帮助：

- **Nvidia 用量化 checkpoint。** 三台 Nvidia 机器跑的是原装权重（17.64 GiB），Mac 最快的结果用的是 4-bit。也就是说，Nvidia 那边还没用上 Mac 已经用了的方法。
- **同时处理多个 request。** 我全部是一次问一条。vLLM 的强项是 batching，多人同时使用时，总输出量通常比单一 request 高很多。
- **清走卡上的其他东西。** 5090 和 GB10 测试时都有其他服务占用内存，用不了长 context。
- **GB10 的启动时间。** 每个 server 要 2 至 6 分钟才启动，我没有去找原因。

一句话：硬件决定上限，引擎和设置决定你能用到上限的几成。Looped model 还很新，各个引擎的支持才刚推出（vLLM 要 nightly 版，oMLX 到 0.8.4 才有 loop kernel），所以这些数字之后很可能再升。

### 它和人脑有什么相似

![人脑视觉皮层与 looped transformer 的对比](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh-CN/08-brain-vs-loop.gif)

这一段是类比，不是说两者相同。

- **大脑本来就会循环。** 一般 transformer 是单程路，信号由第一层走到最后一层就结束。视觉皮层不是这样，高层区域有大量连接通回低层，同一批神经元会处理同一个刺激多于一次。
- **容易的一次完成，困难的多跑几轮。** 认出朋友的脸不用想，计算 17 × 23 就要想一会。原文有一个实验，model 自己学会了短 chain 早点停、长 chain 做久一点。
- **深度是用时间换来的，不是用体积。** 头骨就这么大。题目难了，你不会多长几层脑，而是想久一点。
- **想久一点，也记不起从未学过的东西。** 这和上面「loop 不会增加记忆」是同一回事。

不相似的地方：大脑是连续运作的，不是整整齐齐跑 3 轮；每两个区域之间都有来回连接，不是整块跑完再从头开始；学习方法也不同。准确的说法是 looped transformer **借用了大脑的一个设计原则**，并没有模拟大脑。

### 总结

Agent 在 model 外面循环，每一轮都要写字。Looped transformer 在里面循环，不用写字。循环换来的是推理步数，换不到知识；省的是 RAM，付出的是时间。我那个 34 万参数的小 model，训练时只见过最长 8 步的题目，多跑两轮就答到 16 步，在 5090、L20、GB10 和 M5 Ultra 上都重现了。真实 model Inkling 在 RTX 5090、L20、GB10 和 Mac 上都是每多跑一轮就慢一截，权重大小不变；会增加的只有 KV cache，context 长的时候就要留意。在 Mac 上，oMLX 0.8.4 跑同样 3 轮比纯 MLX 快两倍多。

### 文件与出处

- Code：`code/looped_torch.py`（Nvidia）、`code/looped_mlx.py`（Mac）、`code/inkling_passes_mlx.py`（纯 MLX，Inkling 跑 1 至 5 轮）、`code/inkling_omlx.py`（经 oMLX 测试 Inkling）、`code/omlx_passes.sh`（在 oMLX 修改 config 跑 1 至 5 轮）、`code/inkling_vllm.py`（Nvidia 经 vLLM，Inkling 跑 1 至 5 轮）
- 我的运行结果和 log：`source/result_5090.json`、`source/result_l20.json`、`source/result_gb10.json`、`source/result_m5ultra_mlx.json`、`source/result_inkling_m5ultra_mlx.json`、`source/result_inkling_m5ultra_omlx.json`、`source/result_inkling_m5ultra_omlx_passes.json`、`source/result_inkling_5090_vllm.json`、`source/result_inkling_l20_vllm.json`、`source/result_inkling_gb10_vllm.json`、`source/run_*.log`
- 这个概念、chain 题目和「死记事实」实验的数字出自 David Louapre, [Looped Transformers: Thinking twice with the same weights](https://huggingface.co/spaces/dlouapre/looped-transformers)（Hugging Face，2026-11-25，CC BY 4.0）。GIF 01、02、08 是我重画的示意图。
- Inkling 2 Mini 的运行方法和硬件要求：[Hugging Face blog](https://hf.co/blog/inkling2mini)、[TML-d24-varloop-research model card](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)
- GLM-5.4：[Z.ai overview](https://docs.z.ai/guides/llm/glm-5.4)
- oMLX：[GitHub releases](https://github.com/jundot/omlx/releases)（0.8.1 开始支持 Inkling 2 Mini，0.8.4 加入 loop kernel 和 LoopCD）、[Inkling-2-Mini-oQ4e-mtp](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ4e-mtp)
