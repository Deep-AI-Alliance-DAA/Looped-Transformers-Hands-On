# 大家都在做 Agent，我去玩 Looped Transformers

[English](https://github.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/blob/main/medium/en.md) · **繁體中文** · [简体中文](https://github.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/blob/main/medium/zh-CN.md) · [廣東話](https://github.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/blob/main/medium/yue.md)

大家都在做 Agent。這次我沒有跟，改去玩另一樣東西：**looped transformer**。我在自己的 RTX 5090 用 PyTorch 訓練了一個小的，在 M5 Ultra 用 MLX 又訓練了一個，每次不用半分鐘。之後再在四部機器上把真實的 looped model Inkling 由 1 輪跑到 5 輪：RTX 5090、L20 和一部 GB10 經 vLLM，Mac 經 oMLX 0.8.4 和純 MLX。這篇文章由零講起，附上 code 和執行方法。

### 一句話講完

> 一般 model 想推理得深一點，就要加層數。Looped transformer 不加層，而是把中間那幾層**多跑幾輪**。

就是這麼簡單。同一組權重，用多幾次。

![一般 transformer 與 looped transformer 的對比](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/01-standard-vs-looped.gif)

### 用考試來想

想像你正在解一條數學題。

- **Agent 的做法**：想一步，寫下來，回頭看自己寫了甚麼，再想下一步。草稿紙愈寫愈長。寫字很慢，紙也有限。
- **Looped transformer 的做法**：下筆之前，先在腦中把題目多想兩三輪。紙上一個字都沒有多。

兩者不是二選一。Agent 的每一步仍然是 model 在思考；model 本身想得深一點，外面那個迴圈就可以少跑幾輪。

![迴圈在哪裡跑：Agent 在外面，looped transformer 在裡面](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/img/zh/01-where-the-loop-lives.png)

### 為甚麼重要

一個 model 有兩樣東西，以前是綁在一起的：

![是甚麼 / 靠甚麼得來](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-01.png)

一般 transformer 加一層，兩樣一起增加。只想多推幾步，也得多付 RAM。

Looped transformer 把兩者拆開：權重佔的 RAM 不變，用時間換步數。所以它最適合 RAM 緊張的地方，例如筆記型電腦、單張顯示卡、手機。

![加層還是多繞幾輪：RAM、推理步數和時間的示意比較](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/img/zh/02-layers-vs-passes.png)

代價也要講清楚。跑 3 輪就慢 3 倍。而且它**不會令 model 知道更多**，因為參數沒有增加。David Louapre 的原文做過實驗，要三個小 model 死記 100 萬條隨機事實：loop 4 輪的和沒有 loop 的記住的數量幾乎一樣（約 29 萬條），參數多 2.4 倍的那個才記到 66 萬條。

上星期有兩個真實 model 就是用這一招：Thinking Machines 的 **Inkling 2 Mini**（24 層，中間 12 層跑 3 輪）和 Z.ai 的 **GLM-5.4**（28 層跑 2 輪）。

### Model 裡面只有三個部分

1.  **Prelude**（開頭）：執行一次，把輸入轉成 model 自己能處理的東西。
2.  **Core**（中間）：重複執行的就是這一部分。
3.  **Coda**（結尾）：執行一次，把結果轉回答案。

![Prelude、Core、Coda 三個部分](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/img/zh/03-prelude-core-coda.png)

整個重點其實只是一個 `for` 迴圈：

    x0 = prelude(x)
    x = x0
    for _ in range(passes):      # 跑多少輪，執行時才決定
        x = core(x + x0)         # 同一組權重；每輪加回 prelude 的輸出
    answer = coda(x)

每輪加回 `x0` 是為了穩定：讓 model 每一輪都記得題目本身是甚麼。Inkling 也是每輪由 prelude 的輸出重新開始。

### 我自己的實驗：追箭頭

題目很簡單：32 個 node，每個指向下一個，連成幾條 chain。每個 node 都要回答「我這條 chain 的終點是哪一個」。

![為甚麼每層可達距離可以加倍](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/02-pointer-jumping.gif)

（示意圖，不是數據。）最直接的做法是一層走一個箭頭。但 attention 有一招叫 **pointer jumping**：每個 node 同時問「我指向的那個，它又指向誰？」一層之後，每個 node 都知道兩步之後是誰；再一層就是四步、八步。每層加倍。

這條題目是原文尋寶遊戲的簡化版，code 是我自己寫的。Model 很小：

- 344,960 個參數，prelude、core、coda 各一層
- 訓練時 chain **最長 8 步**，每個 training step 隨機跑 1 至 4 輪
- 測試時去到 **16 步**，也就是它從未見過的長度

四部機器的結果（準確度達 90% 的最長 chain）：

![中間跑多少輪 / RTX 5090（PyTorch） / L20（PyTorch） / GB10（PyTorch） / M5 Ultra（MLX）](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-02.png)

![RTX 5090 的結果](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/09-my-own-run-rtx5090.gif)

![M5 Ultra 使用 MLX 的結果](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/10-my-own-run-m5ultra-mlx.gif)

可以看到三件事：

- **跑 1 輪，剛好到 8 步就停。** 1 輪即總共 3 層，2 × 2 × 2 = 8。9 步以上是 0%。
- **多跑幾輪，沒有訓練過的 16 步也答得到。** 權重一個都沒有改，只是跑久了。
- **兩部機器訓練出來的 model 不完全一樣。** 5090 那個 2 輪已經到 15 步，Mac 那個要 3 輪才穩定。兩個 framework 起始的隨機權重不同，訓練出來的解法就有少許出入。每部機器我只跑了一次，所以這個差別不能用來判斷 MLX 和 PyTorch 哪個較好。

時間方面，這個 model 小到數字沒有比較意義。不要把 30 秒和 16 秒當成 Mac 對 5090 的 benchmark。

### 在 Nvidia 上怎樣玩

**我的小 model**（有 GPU 會自動用 CUDA，沒有就用 CPU）：

    pip install torch numpy
    python looped_torch.py

想看它的極限，可以改用 `--train-hops 16 --test-hops 32 --train-passes 6`。

**真實 model：Inkling。** 我用可以自選輪數的 research 版（`TML-d24-varloop-research`，約 20 GB），在三部 Nvidia 機器上經 [vLLM](https://github.com/vllm-project/vllm) 實際跑了：RTX 5090（32 GB）、L20（48 GB），以及一部 GB10（MSI EdgeXpert：Arm CPU，128 GB 記憶體由 CPU 和 GPU 共用）。

先說一個陷阱。我測試當日（2026-11-29）vLLM 的正式版還載入不了 Inkling，所以我在一個獨立環境安裝了 nightly 版（`0.34.1rc1.dev335`；GB10 是 Arm 架構，用的是下一個 commit 的 aarch64 wheel，`dev336`）：

    python3 -m venv vllm-venv
    vllm-venv/bin/pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly

輪數在啟動 server 時設定，只是 override 裡的一個數字，硬碟上的權重完全不變：

    vllm-venv/bin/vllm serve thinkingmachines/TML-d24-varloop-research 
      --hf-overrides '{"text_config": {"loop_num_passes": 3}}' 
      --limit-mm-per-prompt '{"image": 0}' 
      --max-model-len 1024 --gpu-memory-utilization 0.75

    python3 inkling_vllm.py --vllm vllm-venv/bin/vllm --gpu 1 --mem 0.75 --label rtx5090 --max-len 1024   # 我的測試 script

`file inkling_vllm.py` 會為每個輪數開一個 server，問和 Mac 那邊相同的題目，然後關掉那個 server。

結果（同一份 checkpoint，只改輪數）：

**每秒輸出多少 token**（越高越快）

![輪數 / RTX 5090 / L20 / GB10](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-03.png)

**答對率**（隨機猜大約 8%）

![輪數 / RTX 5090 / L20 / GB10](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-04.png)

**每 1,000 個 token 的 KV cache**（5090 和 L20 相同）

![輪數 / KV cache](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-05.png)

![Inkling 在 RTX 5090、L20 和 GB10 上經 vLLM：不同輪數的速度和準確度](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/13-inkling-passes-nvidia-vllm.gif)

- **每多一輪就慢一截，幅度和預計的差不多。** 這個 model 有 24 層，中間 12 層重複執行，所以 1 輪是跑 24 層，3 輪是跑 48 層。層數加倍，5090 由每秒 349 個 token 變成 183 個，幾乎剛好一半。L20 也一樣（200 變 107）。GB10 跌幅小一點（68 變 38）。
- **權重沒有增加。** 三部機器在每個輪數下，vLLM 回報的權重都是 17.64 GiB。
- **KV cache 卻會增加，這是「RAM 不變」沒有說的部分。** 每一輪都要保留自己的 attention cache，所以每 1,000 個 token 的 context 所需記憶體是直線上升的，由 1 輪的 0.46 GiB 到 5 輪的 1.39 GiB。Prompt 短的時候不會察覺，context 長就會：跑 4 輪時，vLLM 在我給它的記憶體之內開不了 4,096 token 的 context，直接拒絕啟動。
- **追箭頭題的走勢和 Mac 上一樣。** 1 輪和 2 輪持平，3 輪上一級，之後沒有再進步。題目相同，同樣「不准寫草稿」（只看 "Answer:" 之後第一個 token），每個輪數 280 條題目，只跑一次，隨機猜約 8%。它支持「那幾輪確實有在做事」，更細的結論就說不了。
- **兩張卡都是共用的。** 5090 本身已經有另一個服務佔用 7 GB，L20 被佔用 20 GB，我沒有停掉它們。所以 context 設得很短：5090 是 1,024 token（4、5 輪是 512），L20 是 4,096（4、5 輪是 2,048）。官方要求 32 GB VRAM；context 短的話，5090 剩下的 23 GB 已經跑得動。
- **GB10 是三部之中最慢、記憶體最多的。** 它有 128 GB，但由 CPU 和 GPU 共用；跑 3 輪時每秒 38 個 token，5090 是 183 個。它同樣是共用的：LM Studio 載入了另外三個 model（約 53 GB），我沒有停掉。Context 和 5090 一樣是 1,024 token。
- **GB10 多了三件事要處理。** 第一，vLLM 第一次啟動時要編譯一個小工具，需要 Python 的 header（`python3-dev`）。第二，啟動很慢：第一個 server 約 6 分鐘，之後每個 2 至 3 分鐘，兩張卡只要 24 秒。第三件最花時間：記憶體是共用的，vLLM 量度「GPU 可用記憶體」期間數字會變，所以 `--gpu-memory-utilization` 靠不住。設 0.2 時，它在權重之外再給了 KV cache 21.4 GiB；設 0.1 時就以 "Error in memory profiling" 拒絕啟動。最後可行的做法是直接指定 KV cache 大小，並把比例設低：`--kv-cache-memory-bytes 8589934592 --gpu-memory-utilization 0.05`（8 GiB，我的 script 裡是 `--kv-gib 8 --mem 0.05`）。1 輪是用第一種方法跑的，2 至 5 輪用固定大小。固定 8 GiB 之下，2 輪時 cache 放得下 11,389 個 token，5 輪時是 5,693 個，即每 1,000 token 0.70 和 1.41 GiB，增幅和兩張卡一樣。
- **不要把這些速度和下面 Mac 的數字當成硬件 benchmark 來比較。** 引擎不同（這裡是 vLLM，Mac 那邊是未合併的 mlx-lm branch 或 oMLX），oMLX 用的還是 4-bit checkpoint。

我也試過 model card 上的 `transformers` 寫法（`AutoModelForMultimodalLM.from_pretrained(model_id, text_config={"loop_num_passes": 2})`）。在我的機器上權重載入得非常慢，我把它停掉了，所以這條路我不能保證。另外還有給 llama.cpp 用的 GGUF 版（`ggml-org/Inkling-2-Mini-GGUF`），我沒有跑過。

### 在 Mac（MLX）上怎樣玩

**我的小 model**：

    pip install mlx numpy
    python looped_mlx.py

MLX 版和 PyTorch 版是同一個 model、同一條題目，兩份 code 幾乎逐行對應。寫法上最大的分別是 MLX 是 lazy 的，要呼叫 `mx.eval(...)` 才會真正計算。

**真實 model：Inkling。** Mac 上有兩條路，兩條我都在 M5 Ultra 上實際跑了：

![路線一：oMLX / 路線二：純 MLX](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-06.png)

![在 Mac 上玩 Inkling 的兩條路](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/img/zh/04-mac-two-routes.png)

#### 路線一：oMLX 0.8.4（最簡單、最快）

[oMLX](https://github.com/jundot/omlx) 是一個 Mac app，內含 MLX server。它由 0.8.1 開始支援 Inkling 2 Mini，0.8.4（2026-11-26）再加入專為 loop 層編寫的 Metal kernel 和 LoopCD。我的 Mac 原本是 0.8.0，早了一個版本，還沒有 Inkling 支援，所以升級到 0.8.4。

步驟只有三個：

1.  到 [GitHub releases](https://github.com/jundot/omlx/releases) 下載 0.8.4 的 DMG（macOS 26/27 選 `macos26-27`），取代舊的 app 後重新開啟。設定和 model 都存放在 `~/.omlx`，不會遺失。
2.  在 oMLX 的下載頁面找 `mlx-community/Inkling-2-Mini-oQ4e-mtp`，16.9 GB。
3.  當作一般的 OpenAI API 使用：

<!-- -->

    curl http://localhost:8000/v1/chat/completions 
      -H "Authorization: Bearer $OMLX_API_KEY" -H "Content-Type: application/json" 
      -d '{"model": "Inkling-2-Mini-oQ4e-mtp", "messages": [{"role": "user", "content": "Why is the sky blue?"}]}'

    python3 inkling_omlx.py --model Inkling-2-Mini-oQ4e-mtp --label passes3   # 我的測試 script

下載完成後，oMLX 會自動認出它是 `inkling2_loop`，config 寫明 24 層當中第 6 至 18 層跑 3 輪。

結果（全部都是 3 輪，M5 Ultra）：

![設定 / 每秒輸出多少 token / 記憶體 / 答對率](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-07.png)

![同樣跑 3 輪，oMLX 0.8.4 快多少](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/12-inkling-omlx-speed-m5ultra.gif)

- **快了兩倍多。** 同樣跑 3 輪，由每秒 46 個 token 變成 106 個；再開啟 MTP 達到 124 個。MTP 是讓 model 一次預先猜後面幾個 token，猜對就省下時間。
- **MTP 只改變速度，不改變答案。** 開啟和關閉時，280 條追箭頭題的答案完全相同。
- **LoopCD 在這條題目上看不出分別。** LoopCD 是選 token 時拿最後一輪與第一輪比較。開啟後 280 條答對 69 條，未開啟是 66 條，相差 3 條等於沒有分別；速度則慢了約一成（106 變 94）。LoopCD 加 MTP 那一組的三次計時是 83、104、120，波動很大，104 這個數字不宜看得太準。
- **兩條路的數字不能直接比較。** Checkpoint 不同（4-bit 16 GB 對原版 20 GB），所以「快兩倍多」當中有多少來自 oMLX 的 kernel、多少來自量化，我無法分開。答對率的量度方法和題目也略有不同，24% 對 28% 不代表 oMLX 版本較差。
- **在 oMLX 關不掉 thinking。** 我在 chat API 傳入 `reasoning_effort: "none"`，它仍然先寫一段 thinking。所以「不准寫草稿」的測試我改用 `/v1/completions`，自行組合 prompt，迫它在 "Answer:" 之後直接作答。
- **在 oMLX 可以改輪數，但只有 3 輪有用。** 介面沒有輪數選項，不過它會讀取 model 資料夾內 `config.json` 的 `loop_config.num_passes`。我備份了 config，逐次改成 1 至 5，unload 後再 load，完成後還原（`code/omlx_passes.sh`）：

![輪數 / 每秒輸出多少 token / 記憶體 / 答對率](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-08.png)

速度同樣隨輪數下降，但答對率一離開 3 輪就跌到隨機猜（約 8%）甚至更差。原因是這份 checkpoint 訓練時固定跑 3 輪（config 寫著 `is_varloop: false`），不像路線二那份 research 版是訓練成 1 至 5 輪都可以。所以在 oMLX 改輪數只換到速度，換不到可用的答案；想逐個輪數測試，仍然要走路線二。這次 3 輪的三次計時是 97、113、126（中位數 113），上表那次是 124，即這個數字本身有一成左右的波動。記憶體只有 3 輪是 18.4 GB，其餘是 17.7 GB，與關閉 MTP 時相同，看來 MTP 在其他輪數沒有啟用，這一點我沒有再查。

#### 路線二：純 MLX（可以自選輪數）

這條路用的是可以自選輪數的 research 版 `TML-d24-varloop-research`（一個 20 GB 的 checkpoint）。

有一個陷阱要先說。官方 blog 寫 `pip install mlx-lm` 就可以，但我測試當日（2026-11-29）最新版本 0.32.2 還沒有 Inkling。支援仍是一個未合併的 pull request（[\#2086](https://github.com/ml-explore/mlx-lm/pull/2086)），所以我安裝了那個 branch。它需要 Python 3.11 或以上：

    export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MLX_LM=0.32.3
    pip install "mlx-lm @ https://github.com/jundot/mlx-lm/archive/e2b5bbd3bd.zip"
    python inkling_passes_mlx.py        # 1 至 5 輪逐個測試

改輪數只是改 config 裡的一個數字，權重完全不變：

    cfg = json.load(open(f"{path}/config.json"))["text_config"]
    cfg["loop_config"]["num_passes"] = 2            # 1 至 5
    model, tok = load(path, model_config={"text_config": cfg})

結果（同一份 checkpoint，只改輪數）：

![中間 12 層跑多少輪 / 每秒輸出多少 token / 記憶體 / 答對率](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-09.png)

![Inkling 在 M5 Ultra 上：不同輪數的速度、記憶體和準確度](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/11-inkling-passes-m5ultra-mlx.gif)

- **記憶體完全沒有增加（我的 prompt 都很短），速度隨輪數下降。** 這就是上面說的「RAM 不變，用時間換步數」，在真實 model 上看得很清楚。
- **追箭頭題：1 輪到 3 輪有進步，之後持平。** 題目和我的小 model 那條一樣，只是寫成英文句子（"Amy points to Ben."）。我不讓它寫草稿，直接看它在 "Answer:" 之後第一個 token 選哪個名字，所以只有內部迴圈幫得上忙。隨機猜大約是 8%。
- **不要太倚重這些準確度數字。** 每格只有 40 條題目，只跑了一次，連 1 步的題目也只答對三成左右。這個結果支持「多兩輪有幫助」這個方向，但說明不了多少輪最好。這個 model 平時會先寫一段 thinking 才回答，我是刻意拿走了它的草稿紙。

MLX 是 Apple Silicon 專用的。我試過在 Linux 上跑：CPU 版慢到跑不完，CUDA 版在我的 GPU 機器上編譯不了。Nvidia 用 PyTorch 和 vLLM，Mac 用 MLX。

### 四台機器放在一起

上面 Nvidia 和 Mac 是分開講的，這裡把四台機器放進同一個表。全部用同一份 research checkpoint，只改輪數；三台 Nvidia 機器用 vLLM，Mac 用純 MLX。最後一欄 oMLX 是另一份 4-bit checkpoint（`Inkling-2-Mini-oQ4e-mtp`），訓練時固定 3 輪。

**每秒輸出多少 token**（越高越快）

![輪數 / RTX 5090 / L20 / GB10 / M5 Ultra（純 MLX） / M5 Ultra（oMLX）](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-10.png)

**答對率**（隨機猜大約 8%）

![輪數 / RTX 5090 / L20 / GB10 / M5 Ultra（純 MLX） / M5 Ultra（oMLX）](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-11.png)

oMLX 一欄是修改 config 逐個輪數跑出來的。它比純 MLX 快，但那份 checkpoint 訓練時固定 3 輪，所以只有 3 輪答得對，其餘輪數跌到隨機猜的水平。

![Inkling 在四台機器跑 1 至 5 輪](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/14-inkling-passes-four-machines.gif)

- **「答對」是指追箭頭題的答對率。** 題目給出一串「Amy 指向 Ben、Ben 指向 Carl……」，問從某個人開始沿著箭頭走幾步會到達誰。Model 不准寫草稿，只看它第一個答案，所以它只能靠內部迴圈去算。280 條題目答對的百分比就是這個數字；隨機猜大約是 8%。
- **四台機器走勢一樣。** 輪數越多越慢；答對率在 3 輪上一級，之後沒有再升。
- **Mac 不是最慢的，要看用哪個引擎。** 只看 3 輪（Inkling 2 Mini 的設定），由快到慢排列：

![3 輪排名 / 機器 / 引擎 / 每秒 token / 答對率](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-12.png)

用純 MLX，Mac 只比 GB10 快；改用 oMLX 就比 L20 快，僅次於 5090。圖中斜紋的一組長條就是 oMLX。排名表用的 124 來自之前單獨跑 3 輪的那次，逐個輪數跑的那次是 113，兩個數字都比 L20 快。

- **不要當成硬件 benchmark。** Mac 用的引擎不同（MLX 對 vLLM），每格只跑了一次。oMLX 用的是另一份 4-bit checkpoint，訓練時固定 3 輪，所以它快了多少來自引擎、多少來自量化，分不出來。

### 引擎調校：同一台機器可以快很多

上面的排名不是硬件的極限。同一台 M5 Ultra，由純 MLX 改用 oMLX，3 輪就由每秒 46 個 token 變成 124 個，機器沒有變，變的是 inference 引擎和它的設定。所以看這類數字時，要一併問「引擎調校過沒有」。

我實際量到的調校：

![調校 / 機器 / 結果](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/zh-13.png)

還有幾項我**沒有試**，但很可能有幫助：

- **Nvidia 用量化 checkpoint。** 三台 Nvidia 機器跑的是原裝權重（17.64 GiB），Mac 最快的結果用的是 4-bit。也就是說，Nvidia 那邊還沒用上 Mac 已經用了的方法。
- **同時處理多個 request。** 我全部是一次問一條。vLLM 的強項是 batching，多人同時使用時，總輸出量通常比單一 request 高很多。
- **清走卡上的其他東西。** 5090 和 GB10 測試時都有其他服務佔用記憶體，用不了長 context。
- **GB10 的啟動時間。** 每個 server 要 2 至 6 分鐘才啟動，我沒有去找原因。

一句話：硬件決定上限，引擎和設定決定你能用到上限的幾成。Looped model 還很新，各個引擎的支援才剛推出（vLLM 要 nightly 版，oMLX 到 0.8.4 才有 loop kernel），所以這些數字之後很可能再升。

### 它和人腦有甚麼相似

![人腦視覺皮層與 looped transformer 的對比](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/08-brain-vs-loop.gif)

這一段是類比，不是說兩者相同。

- **大腦本來就會迴圈。** 一般 transformer 是單程路，訊號由第一層走到最後一層就結束。視覺皮層不是這樣，高層區域有大量連接通回低層，同一批神經元會處理同一個刺激多於一次。
- **容易的一次完成，困難的多跑幾輪。** 認出朋友的臉不用想，計算 17 × 23 就要想一會。原文有一個實驗，model 自己學會了短 chain 早點停、長 chain 做久一點。
- **深度是用時間換來的，不是用體積。** 頭骨就這麼大。題目難了，你不會多長幾層腦，而是想久一點。
- **想久一點，也記不起從未學過的東西。** 這和上面「loop 不會增加記憶」是同一回事。

不相似的地方：大腦是連續運作的，不是整整齊齊跑 3 輪；每兩個區域之間都有來回連接，不是整塊跑完再從頭開始；學習方法也不同。準確的說法是 looped transformer **借用了大腦的一個設計原則**，並沒有模擬大腦。

### 總結

Agent 在 model 外面迴圈，每一輪都要寫字。Looped transformer 在裡面迴圈，不用寫字。迴圈換來的是推理步數，換不到知識；省的是 RAM，付出的是時間。我那個 34 萬參數的小 model，訓練時只見過最長 8 步的題目，多跑兩輪就答到 16 步，在 5090、L20、GB10 和 M5 Ultra 上都重現了。真實 model Inkling 在 RTX 5090、L20、GB10 和 Mac 上都是每多跑一輪就慢一截，權重大小不變；會增加的只有 KV cache，context 長的時候就要留意。在 Mac 上，oMLX 0.8.4 跑同樣 3 輪比純 MLX 快兩倍多。

### 檔案與出處

- Code：`code/looped_torch.py`（Nvidia）、`code/looped_mlx.py`（Mac）、`code/inkling_passes_mlx.py`（純 MLX，Inkling 跑 1 至 5 輪）、`code/inkling_omlx.py`（經 oMLX 測試 Inkling）、`code/omlx_passes.sh`（在 oMLX 修改 config 跑 1 至 5 輪）、`code/inkling_vllm.py`（Nvidia 經 vLLM，Inkling 跑 1 至 5 輪）
- 我的執行結果和 log：`source/result_5090.json`、`source/result_l20.json`、`source/result_gb10.json`、`source/result_m5ultra_mlx.json`、`source/result_inkling_m5ultra_mlx.json`、`source/result_inkling_m5ultra_omlx.json`、`source/result_inkling_m5ultra_omlx_passes.json`、`source/result_inkling_5090_vllm.json`、`source/result_inkling_l20_vllm.json`、`source/result_inkling_gb10_vllm.json`、`source/run_*.log`
- 這個概念、chain 題目和「死記事實」實驗的數字出自 David Louapre, [Looped Transformers: Thinking twice with the same weights](https://huggingface.co/spaces/dlouapre/looped-transformers)（Hugging Face，2026-11-25，CC BY 4.0）。GIF 01、02、08 是我重畫的示意圖。
- Inkling 2 Mini 的執行方法和硬件要求：[Hugging Face blog](https://hf.co/blog/inkling2mini)、[TML-d24-varloop-research model card](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)
- GLM-5.4：[Z.ai overview](https://docs.z.ai/guides/llm/glm-5.4)
- oMLX：[GitHub releases](https://github.com/jundot/omlx/releases)（0.8.1 開始支援 Inkling 2 Mini，0.8.4 加入 loop kernel 和 LoopCD）、[Inkling-2-Mini-oQ4e-mtp](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ4e-mtp)
