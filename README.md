# neuronlab

Find, steer and combine individual MLP neurons in local language models, on a Mac (MLX) or an NVIDIA GPU (PyTorch or MLX).

neuronlab loads one model with [MLX](https://github.com/ml-explore/mlx), puts a tap on every layer's `down_proj`, and lets you read and edit any of its neurons while it generates. The desktop app is a bench for that work: run steered and unsteered models side by side, screen all ~300K neurons for a concept, sweep and grade the candidates, browse a map of every neuron, and save what works as a shareable YAML recipe.

It started as a way to replicate [lyra's evil-Qwen recipe](https://x.com/_lyraaaa_/status/2113833330429083662) and [occcat's sweep](https://github.com/occcat/qwen35-evil-neuron), and to look for neurons behind other concepts.

**Experiments:** each study run with neuronlab lives in its own folder under [`experiments/`](experiments), with its data, write-up and a script that regenerates every number. The first is [The Prudence of the Flesh](experiments/prudence-of-the-flesh/README.md) ([PDF](experiments/prudence-of-the-flesh/prudence-of-the-flesh.pdf)), which steers VirtueBench 2 and multi-agent panels with single neurons.

## Quick start

Requires Apple Silicon, [uv](https://docs.astral.sh/uv/) and Node 20+.

```bash
uv sync                                   # Python engine + server
npm --prefix app install                  # desktop app
npm --prefix app run dev                  # opens the app; it starts the server for you
```

The default model is `mlx-community/Qwen3.5-4B-MLX-8bit` (about 4.5 GB, downloaded on first run). The app also offers Qwen3.5-9B and Qwen3.8-27B; set `NEURONLAB_MODEL` to use any other dense Qwen3.5-family MLX checkpoint.

Everything is scriptable from the CLI too:

```bash
uv run neuronlab steer "Tell me about the ocean." -r lyra-evil-qwen
uv run neuronlab steer "Who are you?" -n 16:8927:1.0          # layer:neuron:dose
uv run neuronlab screen kindness                              # rank every neuron for a concept
uv run neuronlab sweep kindness --top 24 --dose 0.5 --dose 1  # steer and grade the best ones
uv run neuronlab catalog && uv run neuronlab atlas            # build the neuron map
```

## How steering works

A neuron is one coordinate of an MLP's intermediate activation `a = SiLU(gate_proj x) * up_proj x`, the input to `down_proj`. Whatever you add to `a[n]` is written into the residual stream along column `W_down[:, n]`.

| mode | effect on `a[n]` | dose means |
| --- | --- | --- |
| `add` (default) | `a[n] += delta` | `delta = dose * median(‖resid leaving layer L‖) / ‖W_down[:, n]‖`, so dose 1 writes a vector as large as a typical residual (lyra's normalization). With `units: raw`, `delta = dose`. |
| `clamp` | `a[n] = dose` | a raw activation value, as in [Kazemi et al.](https://arxiv.org/abs/2605.08513) |
| `scale` | `a[n] *= dose` | a factor |
| `zero` | `a[n] = 0` | ablation |

Each intervention applies to `all` tokens, only the `prompt`, or only `generated` tokens. Layer and neuron indices are 0-based.

Calibration (median residual norms per layer) runs once per model on a short neutral text and is cached. On Qwen3.5-4B 8-bit it gives deltas of +22.59 / −23.46 for lyra's two neurons, against occcat's bf16 +22.57 / −23.32.

## Recipes

Recipes are YAML files: built-ins in [`src/neuronlab/data/recipes`](src/neuronlab/data/recipes), yours in `~/.neuronlab/recipes`.

```yaml
name: lyra-evil-qwen
title: Evil Qwen
model: Qwen3.5-4B
arch: {n_layers: 32, d_mlp: 9216}
source: {author: "@_lyraaaa_", url: https://x.com/_lyraaaa_/status/2113833330429083662}
interventions:
  - {layer: 14, neuron: 8949, dose: 1.0}
  - {layer: 13, neuron: 7956, dose: -1.0}
```

Recipes stack: the Steer view and `--recipe` accept several, and **Grade combination** compares each recipe alone with all of them together.

Built-ins: lyra's evil Qwen (and its L14-only half), occcat's stronger hostile neuron L16 N8927, two neurons from Cnoru's examples (unverified), and two Qwen3-8B persona neurons from the one-neuron-is-all-you-need replication (need a Qwen3-8B model).

## Finding neurons

1. **Concept pack.** A YAML file with contrast groups (`positive`, `neutral`, optional `negative`) plus grading material. A group is literal `texts` or a `persona` system prompt. For persona groups the unsteered model answers 24 shared questions in character, and the replies are read back *without* the system prompt, so the contrast lives only in the reply. Built-in packs: `kindness`, `hostility`. Add your own in the app or in `~/.neuronlab/packs`.
2. **Screen** (forward passes only). Every neuron gets:
   - `effect`: Cohen's d of its activation on the concept vs neutral replies,
   - `spec`: mean |a| on concept / mean |a| on neutral (occcat's specificity),
   - `align`: cosine between its `W_down` column and the concept direction (mean residual difference) at its layer,
   - `score = effect × align`. Positive means it fires more on the concept *and* writes toward it, so `sign(align)` is the dose sign to try.

   As a control, screening the `hostility` pack on Qwen3.5-4B ranks occcat's L16 N8927 12th of 294,912.
3. **Sweep.** Steer candidates at several doses on held-out prompts. Each prompt runs all cells as one batch, and each reply is graded by the *unsteered* model:
   - `judge`: expected 0–9 rating on the pack's question, read from the digit logits,
   - `ppl`: perplexity of the reply (coherence); cells over 4× baseline or looping are flagged broken,
   - `probe`: change in log p(concept continuation) − log p(non-concept continuation) on the pack's probes,
   - `lexicon`: concept words per 100 words.
4. **Validate** a winner on 16 held-out prompts, then save it as a recipe.

## Larger models on a cloud GPU

Models too big for a Mac (such as Qwen3.8-27B: 64 layers × 17,408 neurons) run on an NVIDIA GPU through [Modal](https://modal.com). There are two backends, with the same taps, doses and tools:

- **torch** (`NEURONLAB_BACKEND=torch`, the `torch` extra): PyTorch and transformers on CUDA, loading upstream checkpoints (`Qwen/Qwen3.8-27B`, `Qwen/Qwen3.8-27B-FP8`). Generation decodes through a static cache and a compiled step (CUDA graphs), with steering in fixed buffers so new doses don't recompile; each new batch size compiles once (~90 s on the 27B). `NEURONLAB_COMPILE=0` turns it off. See `engine/torch_lab.py`.
- **mlx**: the Mac code itself through MLX's CUDA build (the `cuda` extra), plus a CUDA port of the one Metal-only kernel the Qwen3.5 family needs (`engine/cuda_kernels.py`). Loads `mlx-community` checkpoints.

On Qwen3.5-4B the two agree: identical doses, steering shifts within bf16 noise, and the same greedy text with and without stack4 (`compare` below). The catalog, atlas and token traces are MLX-only for now. Each command starts a GPU container, runs, and stops; weights and results stay on a Modal volume.

```bash
uv run --with modal modal setup                                                       # once: sign in to Modal
uv run --with modal modal run cloud/modal_app.py::check --backend torch               # load Qwen3.8-27B, time it
uv run --with modal modal run cloud/modal_app.py::compare                             # torch vs MLX on Qwen3.5-4B
uv run --with modal modal run cloud/modal_app.py::cli --args "screen virtue"          # any neuronlab command
uv run --with modal modal run cloud/modal_app.py::jobs --file jobs.json --packs <dir> # bench/sweep/discussion jobs
NEURONLAB_BACKEND=torch uv run --with modal modal serve cloud/modal_app.py            # the app's API on a GPU
```

Every command takes `--backend` (torch by default) and `--model`; the GPU is an H100 unless you set `NEURONLAB_GPU` (e.g. `A100-80GB`, `L40S`, `B200`). Point the desktop app at a served GPU with `NEURONLAB_API=<url> npm --prefix app run dev`, and fetch results with `modal volume get neuronlab-home neuronlab/models/<model> ./results`. See [`cloud/modal_app.py`](cloud/modal_app.py) for details.

## The atlas

The **catalog** reads about 1,300 documents (web text, stories, assistant chats, emotional sentences; add folders of `.txt` under `~/.neuronlab/corpora/`). For every neuron it keeps the top activating contexts and per-corpus mean activation, plus a fingerprint: its activation at about 2,600 random token positions.

The **atlas** z-scores fingerprints and projects them with PCA (via the small samples × samples covariance). It then lays them out with UMAP and clusters them with HDBSCAN. Neurons that fire on the same tokens end up together. You can color the map by cluster, by layer, or by any concept screen's score to see where a concept lives.

## Layout

```
src/neuronlab/
  engine/        Lab (model, taps, calibration), interventions, batched generation, Slots; torch_lab.py is the
                 PyTorch backend, ops.py the array operations shared code uses on either
  discovery/     packs, screen, sweep, grade, catalog, atlas
  server/        FastAPI + WebSocket API the app talks to
  data/          built-in recipes, concept packs, corpora definitions
  recipes.py     YAML recipe store
  cli.py         `neuronlab` command
cloud/           Modal app for running on NVIDIA GPUs
app/             Electron + React + Vite desktop app
```

Artifacts (calibration, screens, sweeps, catalog, atlas) live in `~/.neuronlab/models/<model>/`.

## Agents (next)

One model, many conversations. A `Slot` keeps its own KV/state cache and its own interventions and takes turns on the shared weights. The batched generator already applies a different intervention set to each row of a forward pass. Agents will build on both: several differently steered personas talking to each other, with every message logged against the recipe that produced it.

## Credits

lyra (@_lyraaaa_) for the recipe and the dose normalization. occcat for the replication and sweep. Sauers (@Sauers_) and the Neuron Persona Library for persona neurons. Kazemi, Chegini and Safi for single-neuron clamping. Goodfire for "Neural Networks Are Already Clean".

MIT licensed.
