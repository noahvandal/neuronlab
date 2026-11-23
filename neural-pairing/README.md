# neural-pairing

A workspace for running and probing [SauersML/neural-pairing](https://github.com/SauersML/neural-pairing) on this Mac.
That project links Quill (Qwen3-4B) and Ember (AFM-4.5B) through their hidden states: after 8 of 36 layers each model
cross-attends over the other's residual stream ([thread](https://x.com/Sauers_/status/2115726641410482580)).

- `upstream/`: a git clone of the original repo (gitignored; `git -C upstream pull` to update).
- `pyproject.toml`: its own uv environment (torch, transformers, peft, mlx, mlx-lm), separate from neuronlab's.

## What runs on an M4 with 16 GB

| | |
| --- | --- |
| Tiny-model test suite (`NL_TINY=1 NL_DEVICE=cpu`) | yes |
| Chat with the trained twins, `chat_live.py --backend mlx` (4-bit bases + adapters + link) | yes; replies close to, not equal to, the bf16 twins |
| Evaluations through `mlx_eval.py` (link on / cut / partner from another conversation) | yes |
| Training (`train.py`, `rl.py`) | no: bf16 PyTorch, needs a CUDA GPU |

```bash
uv sync
cd upstream && NL_TINY=1 NL_DEVICE=cpu ../.venv/bin/python -m pytest -q -m "not slow"
cd upstream/pairing && ../../.venv/bin/python chat_live.py --backend mlx   # http://localhost:8765
```

## Notes on the code

- `evaluate.read_bridge` loads `bridge.pt` with `torch.load(weights_only=False)` (pickle) when that file exists, and
  falls back to `bridge.safetensors` + `bridge.json` otherwise. Check which form the Hugging Face checkpoint
  `Sauers/neural-pairing` ships before loading it.
- `mlx_pair.py` sets `HF_HUB_OFFLINE=1` and reads the base models with `local_files_only=True`, so download
  `Qwen/Qwen3-4B` and `arcee-ai/AFM-4.5B` first (`hf download ...`, about 17 GB in bf16; quantized to 4-bit and cached on
  first load).
- The code-writing play tasks (`play_tasks.py`) run model-written Python in a subprocess (`python -I`, 10 s timeout),
  not in a sandbox.

## Ideas to try here

- Calibration-only baseline: build the link from the ridge fit alone (no task training, LoRA off) and run the word
  relay linked / cut / with a partner from another conversation. How much of the communication is representation
  alignment?
- Cross-model steering through a fixed linear map, against the trained link.
