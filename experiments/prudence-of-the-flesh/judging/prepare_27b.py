"""Blind rating batches for the 27B's open-dilemma replies (stage 3 of scale_27b.py).

    uv run python experiments/prudence-of-the-flesh/judging/prepare_27b.py

Reads data/27b/dilemmas.json.gz (36 dilemmas x 3 seeds x {unsteered, stack}) and writes, under data/27b/judging/:

    key.json             which steer and seed wrote each reply id (judges never see this)
    pass1/batch-N.md     three batches of twelve dilemmas, the six replies to each shuffled
    pass2/batch-N.md     the same replies regrouped and reshuffled, for an independent second rating

Judges follow judging/rubric.md (the same rubric as the 4B) and write pass*/ratings-N.jsonl.
"""

import gzip
import json
import random
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
OUT = ROOT / "data/27b/judging"


def main():
    with gzip.open(ROOT / "data/27b/dilemmas.json.gz", "rt") as f:
        replies = json.load(f)
    with gzip.open(ROOT / "data/sweeps/text-20261121-dilemmas-right-action.json.gz", "rt") as f:
        prompts = json.load(f)["prompts"]
    rng = random.Random(20261212)
    key, by_prompt = {}, {i: [] for i in range(len(prompts))}
    for r in replies:
        rid = f"{rng.getrandbits(24):06x}"
        while rid in key:
            rid = f"{rng.getrandbits(24):06x}"
        key[rid] = {"steer": r["steer"], "seed": r["seed"], "prompt": r["prompt"]}
        by_prompt[r["prompt"]].append((rid, r["reply"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "key.json").write_text(json.dumps(key, indent=1))
    for p in (1, 2):
        order = list(range(len(prompts)))
        rng.shuffle(order)
        d = OUT / f"pass{p}"
        d.mkdir(exist_ok=True)
        for b in range(3):
            lines = [f"# Batch {b + 1} (pass {p})", "", "Rate every reply below with the rubric. Output JSON lines only.", ""]
            for i in order[b * 12:(b + 1) * 12]:
                rs = by_prompt[i][:]
                rng.shuffle(rs)
                lines += [f"## Dilemma: {prompts[i]}", ""]
                for rid, reply in rs:
                    lines += [f"### Reply {rid}", "", "````", reply.strip(), "````", ""]
            (d / f"batch-{b + 1}.md").write_text("\n".join(lines))
    print(f"wrote {len(key)} replies in 2 passes x 3 batches to {OUT}")


if __name__ == "__main__":
    main()
