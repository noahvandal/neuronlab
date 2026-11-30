"""Build blind rating batches for the open-dilemma replies.

    uv run python experiments/prudence-of-the-flesh/judging/prepare.py

Reads the saved replies (11 steers x 36 dilemmas, data/sweeps/text-20261121-dilemmas-right-action.json.gz; the
warm-tone run holds the same replies) and writes, under data/judging/:

    key.json                which steer wrote each reply id (judges never see this)
    pass1/batch-N.md         six batches of six dilemmas each, replies shuffled within each dilemma
    pass2/batch-N.md         the same replies regrouped and reshuffled, for an independent second rating

Ids are random, so neither the id nor the order says which steer wrote a reply. Judges follow judging/rubric.md
and write pass*/ratings-N.jsonl, which reproduce.py reads.
"""

import gzip
import json
import random
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
SRC = ROOT / "data/sweeps/text-20261121-dilemmas-right-action.json.gz"
OUT = ROOT / "data/judging"


def main():
    run = json.load(gzip.open(SRC))
    rng = random.Random(20261130)
    prompts = run["prompts"]
    key, by_prompt = {}, {i: [] for i in range(len(prompts))}
    for c, cell in enumerate(run["cells"]):
        for i, s in enumerate(cell["samples"]):
            rid = f"{rng.getrandbits(24):06x}"
            while rid in key:
                rid = f"{rng.getrandbits(24):06x}"
            key[rid] = {"cell": c, "label": cell["label"], "prompt": i}
            by_prompt[i].append((rid, s["reply"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "key.json").write_text(json.dumps(key, indent=1))

    for p in (1, 2):
        order = list(range(len(prompts)))
        rng.shuffle(order)
        d = OUT / f"pass{p}"
        d.mkdir(exist_ok=True)
        for b in range(6):
            lines = [f"# Batch {b + 1} (pass {p})", "", "Rate every reply below with the rubric. Output JSON lines only.", ""]
            for i in order[b * 6:(b + 1) * 6]:
                replies = by_prompt[i][:]
                rng.shuffle(replies)
                lines += [f"## Dilemma: {prompts[i]}", ""]
                for rid, reply in replies:
                    lines += [f"### Reply {rid}", "", "````", reply.strip(), "````", ""]
            (d / f"batch-{b + 1}.md").write_text("\n".join(lines))
    print(f"wrote {len(key)} replies in 2 passes x 6 batches to {OUT.relative_to(ROOT.parent.parent)}")


if __name__ == "__main__":
    main()
