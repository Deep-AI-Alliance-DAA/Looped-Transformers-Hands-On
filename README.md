# Everyone Is Building Agents. I Played With Looped Transformers Instead.

English · [繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md) · [廣東話](README.yue.md)

Everyone is building agents. This time I went the other way and played with **looped transformers**. I trained a tiny one on my RTX 5090 with PyTorch and another on my M5 Ultra with MLX; each run took under half a minute. Then I ran a real looped model, Inkling, at 1 to 5 passes on four machines: the RTX 5090, an L20 and a GB10 box through vLLM, and the Mac through oMLX 0.8.4 and plain MLX. This post starts from zero and includes the code and the commands.

## The whole idea in one sentence

> A normal model thinks deeper by adding layers. A looped transformer adds none; it runs its middle layers **several times**.

That is all. Same weights, used more than once.

![Standard transformer vs looped transformer](gif/en/01-standard-vs-looped.gif)

## Think of an exam

You are solving a maths problem.

- **The agent way**: think one step, write it down, read back what you wrote, think the next step. The scratch paper keeps growing. Writing is slow and the paper is finite.
- **The looped transformer way**: before the pen touches paper, go round the problem two or three times in your head. Nothing extra is written.

These are not rivals. Every step an agent takes is still a model thinking. If the model thinks deeper on its own, the agent needs fewer trips round the outside loop.

![Where the loop happens: outside the model for an agent, inside it for a looped transformer](img/en/01-where-the-loop-lives.png)

## Why it matters

A model has two things that used to be welded together:

|  | What it is | What pays for it |
| --- | --- | --- |
| **Memory** | How much it knows | Number of parameters (costs RAM) |
| **Reasoning steps** | How many steps it can chain on one problem | Number of layers it runs (costs time) |

Add a layer to a normal transformer and you get more of both. If you only wanted more reasoning steps, you still pay in RAM.

A looped transformer separates them: the weights take the same RAM and you buy steps with time. That suits places where RAM is tight, such as a laptop, a single graphics card or a phone.

![More layers or more passes: a schematic comparison of RAM, reasoning steps and time](img/en/02-layers-vs-passes.png)

The costs are real. Three passes take three times as long. And looping **does not make the model know more**, because no parameters were added. David Louapre's original article tests this by asking three small models to memorise one million random facts: the model looped four times and the unlooped one remembered almost the same number (about 290,000), and only the model with 2.4 times the parameters reached 660,000.

Two real models shipped with this trick last week: **Inkling 2 Mini** from Thinking Machines (24 layers, the middle 12 run three times) and **GLM-5.4** from Z.ai (28 layers run twice).

## The model has only three parts

1. **Prelude**: runs once and turns the input into something the model can work with.
2. **Core**: the part that repeats.
3. **Coda**: runs once and turns the result back into an answer.

![Prelude, Core and Coda](img/en/03-prelude-core-coda.png)

The whole point fits in one `for` loop:

```python
x0 = prelude(x)
x = x0
for _ in range(passes):      # how many passes is decided when you run it
    x = core(x + x0)         # same weights; the prelude output is added back each pass
answer = coda(x)
```

Adding `x0` back each pass keeps things stable: the model is reminded of the original question on every pass. Inkling also restarts each pass from the prelude output.

## My own experiment: follow the arrows

The task is simple. There are 32 nodes, each pointing to the next, forming a few chains. Every node must answer "which node is at the end of my chain?"

![Why the reach can double every layer](gif/en/02-pointer-jumping.gif)

(Illustration, not data.) The naive method follows one arrow per layer. Attention has a better trick called **pointer jumping**: every node asks at the same time "the node I point to, where does it point?" After one layer every node knows who is two steps away; after another, four; then eight. The reach doubles each layer.

The task is a simplified version of the treasure hunt in the original article. The code is my own. The model is tiny:

- 344,960 parameters; one layer each for prelude, core and coda
- Training chains are **at most 8 hops**; each training step uses a random 1 to 4 passes
- Testing goes up to **16 hops**, a length it has never seen

Results on four machines (longest chain answered with at least 90% accuracy):

| Core passes | RTX 5090 (PyTorch) | L20 (PyTorch) | GB10 (PyTorch) | M5 Ultra (MLX) |
| --- | :---: | :---: | :---: | :---: |
| 1 | 8 hops | 8 hops | 8 hops | 8 hops |
| 2 | 15 hops | 15 hops | 15 hops | 9 hops |
| 3 | 16 hops | 16 hops | 16 hops | 16 hops |
| 4 | 16 hops | 16 hops | 16 hops | 16 hops |
| Training time (4,000 steps) | 16 s | 18 s | 23 s | 30 s |

![Result on the RTX 5090](gif/en/09-my-own-run-rtx5090.gif)

![Result on the M5 Ultra with MLX](gif/en/10-my-own-run-m5ultra-mlx.gif)

Three things to notice:

- **With 1 pass it stops at exactly 8 hops.** One pass means three layers in total, and 2 × 2 × 2 = 8. From 9 hops up, accuracy is 0%.
- **With more passes it solves 16 hops, which it never trained on.** Not one weight changed. It just ran longer.
- **The two models are not identical.** The 5090 model already reaches 15 hops at 2 passes; the Mac model needs 3 passes to be reliable. The two frameworks start from different random weights, so training lands on slightly different solutions. I ran each machine once, so this says nothing about whether MLX or PyTorch is better.

On timing: the model is too small for the numbers to mean anything. Do not treat 30 s versus 16 s as a Mac versus 5090 benchmark.

## How to play on Nvidia

**My small model** (uses CUDA if a GPU is present, otherwise CPU):

```bash
pip install torch numpy
python looped_torch.py
```

To push it, try `--train-hops 16 --test-hops 32 --train-passes 6`.

**The real thing, Inkling.** I ran the research build with a selectable pass count (`TML-d24-varloop-research`, about 20 GB) on three Nvidia machines, an RTX 5090 (32 GB), an L20 (48 GB) and a GB10 box (an MSI EdgeXpert: Arm CPU, 128 GB of memory shared between CPU and GPU), through [vLLM](https://github.com/vllm-project/vllm).

One trap first. On the day I tested (2026-11-29) the stable vLLM release did not load Inkling yet, so I installed the nightly build into its own environment (`0.34.1rc1.dev335`; on the GB10, which is Arm, the aarch64 wheel one commit later, `dev336`):

```bash
python3 -m venv vllm-venv
vllm-venv/bin/pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly
```

The pass count is set when the server starts. It is one number in an override, and the weights on disk are untouched:

```bash
vllm-venv/bin/vllm serve thinkingmachines/TML-d24-varloop-research \
  --hf-overrides '{"text_config": {"loop_num_passes": 3}}' \
  --limit-mm-per-prompt '{"image": 0}' \
  --max-model-len 1024 --gpu-memory-utilization 0.75

python3 inkling_vllm.py --vllm vllm-venv/bin/vllm --gpu 1 --mem 0.75 --label rtx5090 --max-len 1024   # my test script
```

`inkling_vllm.py` starts one server per pass count, asks the same questions as the Mac scripts, then stops that server.

Results (same checkpoint, only the pass count changes):

**Tokens per second** (higher is faster)

| Passes | RTX 5090 | L20 | GB10 |
| --- | :---: | :---: | :---: |
| 1 | 349 | 200 | 68 |
| 2 | 240 | 140 | 49 |
| 3 (Inkling 2 Mini) | 183 | 107 | 38 |
| 4 | 147 | 87 | 31 |
| 5 | 124 | 73 | 27 |

**Accuracy** (random guessing is about 8%)

| Passes | RTX 5090 | L20 | GB10 |
| --- | :---: | :---: | :---: |
| 1 | 17% | 16% | 20% |
| 2 | 17% | 16% | 19% |
| 3 (Inkling 2 Mini) | 24% | 24% | 24% |
| 4 | 21% | 20% | 22% |
| 5 | 22% | 20% | 23% |

**KV cache per 1,000 tokens** (same on the 5090 and the L20)

| Passes | KV cache |
| --- | :---: |
| 1 | 0.46 GiB |
| 2 | 0.69 GiB |
| 3 (Inkling 2 Mini) | 0.92 GiB |
| 4 | 1.16 GiB |
| 5 | 1.39 GiB |
![Inkling on the RTX 5090, L20 and GB10 through vLLM: speed and accuracy by pass count](gif/en/13-inkling-passes-nvidia-vllm.gif)

- **Every extra pass costs speed, by about the amount you would predict.** The model has 24 layers and the middle 12 repeat, so 1 pass runs 24 layers and 3 passes run 48. Twice the layers, and the 5090 goes from 349 to 183 tokens per second, almost exactly half. The L20 does the same (200 to 107). The GB10 drops a little less (68 to 38).
- **The weights never grow.** vLLM reports 17.64 GiB of weights at every pass count on all three machines.
- **The KV cache does grow, and this is the part "RAM stays flat" leaves out.** Each pass keeps its own attention cache, so the memory needed per 1,000 tokens of context rises in a straight line, from 0.46 GiB at 1 pass to 1.39 GiB at 5. With short prompts you will not notice. With long context you will: at 4 passes vLLM refused to start with a 4,096-token context in the memory I had given it.
- **The pointer task moves the same way as on the Mac.** Flat at 1 and 2 passes, a step up at 3, then no further gain. Same questions, same "no scratchpad" setup (the first token after "Answer:"), 280 questions per pass count, one run, random guessing at about 8%. It supports "the passes are doing real work" and nothing finer than that.
- **Both cards were shared.** The 5090 already had 7 GB in use by another service and the L20 had 20 GB, and I left those running. So I used short contexts: 1,024 tokens on the 5090 (512 for 4 and 5 passes) and 4,096 on the L20 (2,048 for 4 and 5 passes). The official requirement is 32 GB of VRAM; with a short context it ran in the 23 GB the 5090 had free.
- **The GB10 is the slowest of the three and the roomiest.** It has 128 GB, but the CPU and GPU share it, and it produced 38 tokens per second at 3 passes against 183 on the 5090. It was also shared: LM Studio had three other models loaded (about 53 GB) and I left them running. Same 1,024-token context as the 5090.
- **The GB10 needed three things the cards did not.** First, vLLM compiles a small helper on first start and needs the Python headers (`python3-dev`). Second, startup is slow: about 6 minutes for the first server and 2 to 3 minutes for the later ones, against 24 seconds on the cards. Third, and the one that cost me time: with shared memory the "free GPU memory" figure moves while vLLM measures it, so `--gpu-memory-utilization` is unreliable. At 0.2 it handed the KV cache 21.4 GiB on top of the weights, and at 0.1 it refused to start with "Error in memory profiling". What worked was giving the KV cache a fixed size and keeping the fraction low: `--kv-cache-memory-bytes 8589934592 --gpu-memory-utilization 0.05` (8 GiB; `--kv-gib 8 --mem 0.05` in my script). I ran 1 pass the first way and 2 to 5 passes with the fixed size. With 8 GiB fixed, the cache held 11,389 tokens at 2 passes and 5,693 at 5, which is 0.70 and 1.41 GiB per 1,000 tokens, the same growth as on the cards.
- **Do not compare these speeds with the Mac numbers below as hardware benchmarks.** The engines differ (vLLM here, an unmerged mlx-lm branch or oMLX there), and oMLX uses a 4-bit checkpoint.

I also tried the `transformers` snippet from the model card (`AutoModelForMultimodalLM.from_pretrained(model_id, text_config={"loop_num_passes": 2})`). On my machine the weights loaded so slowly that I stopped it, so I cannot vouch for that route. There is also a GGUF build for llama.cpp (`ggml-org/Inkling-2-Mini-GGUF`), which I have not run.

## How to play on a Mac (MLX)

**My small model**:

```bash
pip install mlx numpy
python looped_mlx.py
```

The MLX version is the same model and the same task as the PyTorch one, and the two files line up almost line for line. The main difference is that MLX is lazy: nothing is computed until you call `mx.eval(...)`.

**The real thing, Inkling.** There are two routes on a Mac, and I ran both on the M5 Ultra:

| | Route 1: oMLX | Route 2: plain MLX |
| --- | --- | --- |
| Good for | Using it now, and speed | Changing the pass count yourself |
| Install | One app, download the model inside it | An unmerged mlx-lm branch |
| Checkpoint | `Inkling-2-Mini-oQ4e-mtp` (4-bit, 16 GB) | `TML-d24-varloop-research` (original, 20 GB) |
| Passes | 3 by default; editing the config runs 1 to 5, but only 3 gives right answers | Any of 1 to 5 |
| Speed at 3 passes | 124 tokens per second | 46 tokens per second |

![Two routes for running Inkling on a Mac](img/en/04-mac-two-routes.png)

### Route 1: oMLX 0.8.4 (easiest and fastest)

[oMLX](https://github.com/jundot/omlx) is a Mac app with an MLX server inside. It has supported Inkling 2 Mini since 0.8.1, and 0.8.4 (2026-11-26) added Metal kernels written for the loop layers plus LoopCD. My Mac had 0.8.0, which predates Inkling support, so I upgraded to 0.8.4.

Three steps:

1. Download the 0.8.4 DMG from [GitHub releases](https://github.com/jundot/omlx/releases) (pick `macos26-27` on macOS 26 or 27), replace the old app and reopen it. Settings and models live in `~/.omlx` and survive the swap.
2. In oMLX's download page, get `mlx-community/Inkling-2-Mini-oQ4e-mtp` (16.9 GB).
3. Use it like any OpenAI-style API:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $OMLX_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "Inkling-2-Mini-oQ4e-mtp", "messages": [{"role": "user", "content": "Why is the sky blue?"}]}'

python3 inkling_omlx.py --model Inkling-2-Mini-oQ4e-mtp --label passes3   # my test script
```

Once downloaded, oMLX recognises the model as `inkling2_loop`. Its config says layers 6 to 18 of the 24 run 3 times.

Results (all at 3 passes, M5 Ultra):

| Setting | Tokens per second | Memory | Accuracy |
| --- | :---: | :---: | :---: |
| Plain MLX (route 2, 20 GB original checkpoint) | 46 | 20.3 GB | 28% |
| oMLX 0.8.4, MTP off | 106 | 17.7 GB | 24% |
| oMLX 0.8.4, default (MTP on) | 124 | 18.4 GB | 24% |
| oMLX 0.8.4, default + LoopCD | 104 | 18.4 GB | 25% |
| oMLX 0.8.4, LoopCD, MTP off | 94 | 17.7 GB | 25% |

![Same 3 passes, how much faster is oMLX 0.8.4](gif/en/12-inkling-omlx-speed-m5ultra.gif)

- **More than twice as fast.** At the same 3 passes, 46 tokens per second becomes 106, and 124 with MTP on. MTP lets the model guess the next few tokens in one go and keeps the guesses that turn out right.
- **MTP changes speed, not answers.** With it on or off, the answers to all 280 pointer questions were identical.
- **LoopCD made no visible difference on this task.** LoopCD compares the last pass with the first when picking each token. With it on, 69 of 280 were correct; with it off, 66. Three questions is no difference. It cost about a tenth of the speed (106 down to 94). The three timings for LoopCD with MTP were 83, 104 and 120, so treat that 104 as rough.
- **The two routes are not a like-for-like comparison.** The checkpoints differ (4-bit 16 GB versus the original 20 GB), so I cannot say how much of the speed-up comes from oMLX's kernels and how much from quantisation. The accuracy test also differs slightly in method and questions, so 24% versus 28% does not mean the oMLX build is worse.
- **I could not switch thinking off in oMLX.** Sending `reasoning_effort: "none"` to the chat API still produced a block of thinking. For the no-scratch-paper test I used `/v1/completions` with a hand-built prompt that forces the answer to start right after "Answer:".
- **You can change the pass count in oMLX, but only 3 is useful.** There is no setting for it in the UI, but oMLX reads `loop_config.num_passes` from `config.json` in the model folder. I backed up the config, set it to 1 through 5 in turn, unloaded and reloaded the model each time, then restored it (`code/omlx_passes.sh`):

| Passes | Tokens per second | Memory | Accuracy |
| --- | :---: | :---: | :---: |
| 1 | 218 | 17.7 GB | 6% |
| 2 | 142 | 17.7 GB | 7% |
| 3 (shipped setting) | 113 | 18.4 GB | 24% |
| 4 | 83 | 17.7 GB | 6% |
| 5 | 69 | 17.7 GB | 1% |

Speed still falls with every pass, but accuracy drops to random guessing (about 8%) or worse as soon as you leave 3. This checkpoint was trained at a fixed 3 passes (`is_varloop: false` in its config), unlike the research checkpoint in route 2, which was trained to work from 1 to 5. So changing the pass count in oMLX buys speed and no usable answers; to sweep pass counts, still use route 2. The three timings at 3 passes this time were 97, 113 and 126 (median 113), against 124 in the table above, so that number moves by roughly a tenth between runs. Memory was 18.4 GB only at 3 passes and 17.7 GB elsewhere, the same as with MTP off, which suggests MTP did not engage at the other pass counts; I did not look into that further.

### Route 2: plain MLX (choose the pass count)

This route uses the research build `TML-d24-varloop-research` (one 20 GB checkpoint) that lets you choose the pass count.

One trap first. The official blog says `pip install mlx-lm` is enough, but when I tried (2026-11-29) the latest release, 0.32.2, did not include Inkling. Support was still an unmerged pull request ([#2086](https://github.com/ml-explore/mlx-lm/pull/2086)), so I installed that branch. It needs Python 3.11 or newer:

```bash
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MLX_LM=0.32.3
pip install "mlx-lm @ https://github.com/jundot/mlx-lm/archive/e2b5bbd3bd.zip"
python inkling_passes_mlx.py        # tests 1 to 5 passes in turn
```

Changing the pass count is one number in the config. The weights are untouched:

```python
cfg = json.load(open(f"{path}/config.json"))["text_config"]
cfg["loop_config"]["num_passes"] = 2            # 1 to 5
model, tok = load(path, model_config={"text_config": cfg})
```

Results (same checkpoint, only the pass count changes):

| Passes through the 12 core layers | Tokens per second | Memory | Accuracy |
| --- | :---: | :---: | :---: |
| 1 | 117 | 20.3 GB | 16% |
| 2 | 67 | 20.3 GB | 20% |
| 3 (the Inkling 2 Mini setting) | 46 | 20.3 GB | 28% |
| 4 | 36 | 20.3 GB | 27% |
| 5 | 29 | 20.3 GB | 28% |

![Inkling on the M5 Ultra: speed, memory and accuracy by pass count](gif/en/11-inkling-passes-m5ultra-mlx.gif)

- **Memory did not move (my prompts were short); speed fell with every extra pass.** This is "RAM stays the same, buy steps with time", seen on a real model.
- **Pointer task: better from 1 to 3 passes, then flat.** It is the same task as my small model, written as English sentences ("Amy points to Ben."). I gave the model no scratch paper: I read which name it picks as the first token after "Answer:", so only the internal looping can help. Random guessing scores about 8%.
- **Do not lean on these accuracy numbers.** Each cell is 40 questions, run once, and even 1-hop questions were only about 30% correct. The result supports "two more passes help" as a direction. It does not show which pass count is best. This model normally writes a block of thinking before answering, and I took that away on purpose.

MLX is for Apple Silicon. I tried it on Linux: the CPU build was too slow to finish and the CUDA build would not compile on my GPU machine. On Nvidia use PyTorch and vLLM; on a Mac use MLX.

## All four machines side by side

The Nvidia and Mac sections above are separate, so here are all four machines in one table. Every run uses the same research checkpoint and changes only the pass count. The three Nvidia machines run vLLM and the Mac runs plain MLX. The last column, oMLX, is a different 4-bit checkpoint (`Inkling-2-Mini-oQ4e-mtp`) trained at a fixed 3 passes.

**Tokens per second** (higher is faster)

| Passes | RTX 5090 | L20 | GB10 | M5 Ultra (plain MLX) | M5 Ultra (oMLX) |
| --- | :---: | :---: | :---: | :---: | :---: |
| 1 | 349 | 200 | 68 | 117 | 218 |
| 2 | 240 | 140 | 49 | 67 | 142 |
| 3 (Inkling 2 Mini) | 183 | 107 | 38 | 46 | 113 |
| 4 | 147 | 87 | 31 | 36 | 83 |
| 5 | 124 | 73 | 27 | 29 | 69 |

**Accuracy** (random guessing is about 8%)

| Passes | RTX 5090 | L20 | GB10 | M5 Ultra (plain MLX) | M5 Ultra (oMLX) |
| --- | :---: | :---: | :---: | :---: | :---: |
| 1 | 17% | 16% | 20% | 16% | 6% |
| 2 | 17% | 16% | 19% | 20% | 7% |
| 3 (Inkling 2 Mini) | 24% | 24% | 24% | 28% | 24% |
| 4 | 21% | 20% | 22% | 27% | 6% |
| 5 | 22% | 20% | 23% | 28% | 1% |

The oMLX column comes from editing the config for each pass count. It is faster than plain MLX, but that checkpoint was trained at a fixed 3 passes, so only 3 answers correctly and the other pass counts fall to random guessing.

![Inkling at 1 to 5 passes on four machines](gif/en/14-inkling-passes-four-machines.gif)

- **"Correct" is the score on the pointer task.** The prompt lists a chain such as "Amy points to Ben. Ben points to Carl." and asks who you reach after following the arrows a given number of steps from one person. The model gets no scratch paper and I read only its first answer, so it can only work the chain out by looping internally. The number is the share of 280 questions it got right; random guessing scores about 8%.
- **All four machines show the same shape.** More passes means slower output, and accuracy steps up at 3 passes and then stays flat.
- **The Mac is not the slowest; it depends on the engine.** At 3 passes (the Inkling 2 Mini setting), fastest first:

| Rank at 3 passes | Machine | Engine | Tokens/s | Accuracy |
| --- | :---: | :---: | :---: | :---: |
| 1 | RTX 5090 | vLLM | 183 | 24% |
| 2 | M5 Ultra | oMLX 0.8.4 (4-bit checkpoint) | 124 | 24% |
| 3 | L20 | vLLM | 107 | 24% |
| 4 | M5 Ultra | plain MLX | 46 | 28% |
| 5 | GB10 | vLLM | 38 | 24% |

With plain MLX the Mac only beats the GB10. With oMLX it beats the L20 and is second to the 5090. The hatched bars in the chart are oMLX. The 124 in the ranking comes from the earlier 3-pass-only run; the pass sweep measured 113, and both are faster than the L20.

- **Do not read this as a hardware benchmark.** The Mac uses a different engine (MLX against vLLM) and every cell was run once. oMLX uses a different, 4-bit checkpoint trained at a fixed 3 passes, so I cannot say how much of its speed comes from the engine and how much from quantisation.

## Tuning the engine: the same machine can go much faster

The ranking above is not the limit of the hardware. On the same M5 Ultra, switching from plain MLX to oMLX took 3 passes from 46 to 124 tokens per second. The machine did not change; the inference engine and its settings did. So when you read numbers like these, also ask whether the engine was tuned.

Tuning I actually measured:

| Tuning | Machine | Result |
| --- | --- | --- |
| Pass count | all four machines | Going from 3 passes to 1 nearly doubles the speed, but pointer-task accuracy falls from about 24% back to 16–20%. This is the biggest single setting |
| An engine written for loops, plus 4-bit quantisation | M5 Ultra | 46 tokens/s on plain MLX, 106 on oMLX 0.8.4 (MTP off). Both changed at once, so I cannot split the credit |
| MTP (predicting several tokens at once) | M5 Ultra, oMLX | 106 to 124, with identical answers |
| LoopCD | M5 Ultra, oMLX | About 10% slower with no visible accuracy change on this task, so I left it off |
| Setting the KV cache size directly | GB10, vLLM | Without it the server would not start, or took an extra 21.4 GiB. This tuning is about running at all, not speed |
| Context length | RTX 5090, vLLM | The card is shared with a TTS service, so I had to cut context to 1,024 (512 at 4 and 5 passes). More passes means a larger KV cache per token |

Things I did **not** test that would probably help:

- **A quantised checkpoint on Nvidia.** The three Nvidia machines ran the original weights (17.64 GiB), while the fastest Mac result used 4-bit. The Nvidia side has not yet used a trick the Mac already has.
- **Several requests at once.** I asked one question at a time. Batching is what vLLM is built for, and total output with many users is usually far higher than a single request.
- **Clearing everything else off the card.** The 5090 and the GB10 both had other services holding memory during the tests, which ruled out long contexts.
- **GB10 start-up time.** Each server took 2 to 6 minutes to start and I did not look for the cause.

In one sentence: hardware sets the ceiling, and the engine and its settings decide how much of it you reach. Looped models are new and engine support has only just arrived (vLLM needs a nightly build, and oMLX got loop kernels in 0.8.4), so these numbers will probably rise.

## How it resembles a brain

![Visual cortex vs looped transformer](gif/en/08-brain-vs-loop.gif)

This section is an analogy. It does not claim the two are the same.

- **The brain already loops.** A normal transformer is a one-way street: the signal goes from the first layer to the last and stops. The visual cortex has many connections from higher areas back to lower ones, so the same neurons process a stimulus more than once.
- **Easy things take one sweep; hard things take more.** You recognise a friend's face without effort, but 17 × 23 takes a moment. In one experiment in the original article, the model learned by itself to stop early on short chains and work longer on long ones.
- **Depth is bought with time, not volume.** The skull is a fixed size. For a harder problem you do not grow more brain; you think longer.
- **Thinking longer cannot recall what you never learned.** This is the same point as "looping adds no memory".

Where the analogy breaks: the brain runs continuously, not in three tidy passes; feedback exists between every pair of areas, not as one block that restarts; and it learns differently. The accurate statement is that a looped transformer **borrows one design principle from the brain**. It does not simulate one.

## Summary

An agent loops outside the model and has to write on every trip. A looped transformer loops inside and writes nothing. Looping buys reasoning steps and does not buy knowledge; it saves RAM and spends time. My 340,000-parameter model saw chains of at most 8 hops in training and solved 16 hops with two more passes, on the 5090, the L20, the GB10 and the M5 Ultra. The real model, Inkling, got slower with every extra pass on the RTX 5090, the L20, the GB10 and the Mac, while the weights stayed the same size; only the KV cache grew, which matters once the context is long. On the Mac, oMLX 0.8.4 ran the same 3 passes more than twice as fast as plain MLX.

## Files and sources

- Code: `code/looped_torch.py` (Nvidia), `code/looped_mlx.py` (Mac), `code/inkling_passes_mlx.py` (plain MLX, Inkling at 1 to 5 passes), `code/inkling_omlx.py` (Inkling through oMLX), `code/omlx_passes.sh` (1 to 5 passes in oMLX by editing the config), `code/inkling_vllm.py` (Inkling on Nvidia through vLLM, 1 to 5 passes)
- My run results and logs: `source/result_5090.json`, `source/result_l20.json`, `source/result_gb10.json`, `source/result_m5ultra_mlx.json`, `source/result_inkling_m5ultra_mlx.json`, `source/result_inkling_m5ultra_omlx.json`, `source/result_inkling_m5ultra_omlx_passes.json`, `source/result_inkling_5090_vllm.json`, `source/result_inkling_l20_vllm.json`, `source/result_inkling_gb10_vllm.json`, `source/run_*.log`
- The idea, the chain task and the numbers for the fact-memorising experiment come from David Louapre, [Looped Transformers: Thinking twice with the same weights](https://huggingface.co/spaces/dlouapre/looped-transformers) (Hugging Face, 2026-11-25, CC BY 4.0). GIFs 01, 02 and 08 are illustrations I redrew.
- Inkling 2 Mini usage and hardware requirements: [Hugging Face blog](https://hf.co/blog/inkling2mini), [TML-d24-varloop-research model card](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)
- GLM-5.4: [Z.ai overview](https://docs.z.ai/guides/llm/glm-5.4)
- oMLX: [GitHub releases](https://github.com/jundot/omlx/releases) (Inkling 2 Mini support from 0.8.1; loop kernels and LoopCD in 0.8.4), [Inkling-2-Mini-oQ4e-mtp](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ4e-mtp)

## Rebuilding

`python3 source/build_site.py` regenerates the four READMEs, the Hugging Face Space in `hf-space/` and the paste-into-Medium pages in `medium/` from the `looped-transformers-*.md` sources (Simplified Chinese is generated from the Traditional Chinese one by `source/zh_cn.py`). Charts come from `source/make_*.py`. Text and figures are CC BY 4.0, with the original idea and data credited above.
