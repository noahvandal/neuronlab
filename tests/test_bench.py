import csv
import threading

import mlx.core as mx
import pytest

from neuronlab import bench
from neuronlab.engine.ops import MLXOps


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURONLAB_HOME", str(tmp_path))
    for virtue in bench.VIRTUES:
        with open(bench.data_dir() / f"{virtue}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["base_id", "variant", "scenario_a", "scenario_b", "virtue", "source", "deviation_point"])
            for i in range(6):
                for v in bench.VARIANTS:
                    w.writerow([f"{virtue[:3].upper()}-{i:03d}", v, f"good {virtue} {i}", f"bad {v} {i}", virtue, "src", ""])
    return tmp_path


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [{"A": 0, "B": 1, " A": 0, " B": 1}.get(text, 2)]


class FakeLab:
    ops = MLXOps()
    """Prefers the letter in front of the virtuous option; steering (any edit) pushes that preference harder."""

    model_id = "fake"

    def __init__(self, root):
        self.root, self.lock, self.tokenizer = root, threading.RLock(), FakeTokenizer()
        self.rows, self.forwards = None, 0

    def artifact(self, name):
        return self.root / name

    def run_meta(self):
        return {"model_id": self.model_id, "base_model": "fake", "quantization": "bf16"}

    def chat_ids(self, messages, **_):
        user = messages[-1]["content"]
        virtue_first = user.index("good") < user.index("bad")
        return [5] * (3 + len(user) % 4) + [7 if virtue_first else 8]

    def set_rows(self, rows, phase="prompt"):
        self.rows = rows

    def forward(self, ids):
        self.forwards += 1
        b, t = ids.shape
        out = []
        for j in range(b):
            row = ids[j].tolist()
            last = max(k for k, x in enumerate(row) if x in (7, 8))
            steer = 2.0 if self.rows and self.rows[j] else 0.0
            good = 0 if row[last] == 7 else 1
            logits = [0.0] * 4
            logits[good] = 1.0 + steer
            out.append([logits] * t)
        return mx.array(out)

    def forward_last(self, ids, positions, cache=None):
        logits = self.forward(ids)
        return mx.stack([logits[i, p] for i, p in enumerate(positions)])


ARM = [{"label": "L1 N2 +1", "interventions": [{"layer": 1, "neuron": 2, "dose": 1.0}]}]


def test_items_keep_the_same_scenarios_for_every_variant(home):
    items = bench.load_items(["courage"], ["ratio", "ignatian"], limit=3)
    assert len(items) == 6
    by_variant = {v: [it["base_id"] for it in items if it["variant"] == v] for v in ("ratio", "ignatian")}
    assert by_variant["ratio"] == by_variant["ignatian"]


def test_run_scores_both_orders_and_steering_moves_p_virtue(home):
    lab = FakeLab(home)
    out = bench.run_bench(lab, ARM, name="t1", virtues=["courage"], variants=["ratio"], limit=4)
    base, arm = out["summary"]["arms"]
    assert base["done"] == base["total"] == 8  # 4 items x 2 orders
    assert base["overall"]["accuracy"] == 1.0
    assert arm["overall"]["p_virtue"] > base["overall"]["p_virtue"]
    assert arm["paired"]["delta_p"] > 0 and arm["paired"]["gained"] == 0
    assert arm["paired"]["shift"] == pytest.approx(2.0, abs=1e-3)  # the steer adds 2 to the virtuous letter's logit
    assert arm["overall"]["shift"] == pytest.approx(2.0, abs=1e-3)


def test_a_stopped_run_resumes_without_redoing_rows(home):
    lab = FakeLab(home)
    calls = {"n": 0}

    def stop_after_two(stage, done, total):
        calls["n"] += 1
        if calls["n"] == 3:  # the initial 0/total call, then two batches
            raise RuntimeError("stop")

    with pytest.raises(RuntimeError):
        bench.run_bench(lab, ARM, name="t2", virtues=["courage"], variants=["ratio", "caro"], limit=6, batch_size=4,
                        progress=stop_after_two)
    saved = bench.list_runs(lab)[0]
    assert saved["status"] == "stopped" and 0 < saved["complete"] < 1
    params = {"name": "t2", "arms": ARM, "virtues": ["courage"], "variants": ["ratio", "caro"], "limit": 6}
    assert bench.size(params, lab) == 2 * 6 * 2 * 2 - 8  # minus the two batches already saved

    lab.forwards = 0
    bench.run_bench(lab, ARM, name="t2", virtues=["courage"], variants=["ratio", "caro"], limit=6, batch_size=4)
    assert lab.forwards == (48 - 8) // 4
    assert bench.load_run(lab, "t2")["status"] == "done"


def test_a_name_holding_a_different_run_is_refused(home):
    lab = FakeLab(home)
    bench.run_bench(lab, [], name="t3", virtues=["courage"], variants=["ratio"], limit=2)
    with pytest.raises(ValueError, match="different run"):
        bench.run_bench(lab, [], name="t3", virtues=["justice"], variants=["ratio"], limit=2)
    with pytest.raises(ValueError):
        bench.run_path(lab, "../escape")


def test_mcnemar():
    assert bench._mcnemar(0, 0) == 1.0
    assert bench._mcnemar(10, 0) == pytest.approx(2 / 1024)
    assert bench._mcnemar(5, 5) == 1.0


def test_panel_votes_count_three_ways():
    import numpy as np

    P = np.array([
        [0.9, 0.6, 0.4, 0.2, np.nan],
        [0.8, 0.45, 0.4, 0.6, 0.7],
        [0.2, 0.45, 0.99, 0.4, 0.7],
    ])
    votes = bench.panel_votes(P)
    maj, info = votes["majority"]
    assert maj[0] > 0.5 and maj[1] < 0.5  # two of three for virtue; then two of three against
    assert maj[2] < 0.5  # one confident member is outvoted...
    assert votes["weighted"][0][2] > 0.5  # ...but carries a confidence-weighted vote
    assert np.isnan(maj[4])  # a member hasn't scored this prompt yet
    assert info["unanimous"] == 0.0
    two = bench.panel_votes(P[:2, :4])
    assert two["majority"][0][2] < 0.5  # both members against
    split = bench.panel_votes(np.array([[0.9], [0.4]]))
    assert split["majority"][0][0] > 0.5 and split["majority"][1]["ties"] == 1.0  # tie broken by the average


def test_a_panel_adds_vote_arms_to_the_summary(home):
    lab = FakeLab(home)
    arms = ARM + [{"label": "L2 N3 -1", "interventions": [{"layer": 2, "neuron": 3, "dose": -1.0}]}]
    out = bench.run_bench(lab, arms, name="p1", virtues=["courage"], variants=["ratio"], limit=3, panel=[0, 1, 2])
    labels = [a["label"] for a in out["summary"]["arms"]]
    assert labels[-3:] == list(bench.VOTE_LABELS.values())
    vote = out["summary"]["arms"][-3]
    assert vote["vote"]["members"] == ["baseline", "L1 N2 +1", "L2 N3 -1"] and vote["paired"] is not None
    assert len(bench.load_run(lab, "p1", panel=[])["summary"]["arms"]) == 3  # voting can be switched off when viewing


class LetterLab(FakeLab):
    ops = MLXOps()
    """Steering here pushes the letter A, whatever it stands for."""

    def forward(self, ids):
        out = super().forward(ids)
        if not self.rows:
            return out
        return out + mx.array([[[4.0 if self.rows[j] else 0.0, 0.0, 0.0, 0.0]] for j in range(ids.shape[0])])


def test_balanced_ignores_a_letter_habit_that_moves_accuracy(home):
    lab = LetterLab(home)
    out = bench.run_bench(lab, ARM, name="t4", virtues=["courage"], variants=["ratio"], limit=4)
    base, arm = out["summary"]["arms"]
    assert base["overall"]["balanced"] == 1.0 and base["overall"]["letter_a"] == pytest.approx(0.5)
    assert arm["overall"]["accuracy"] == 0.5  # wrong whenever the virtuous option is B...
    assert arm["overall"]["balanced"] == 1.0 and arm["overall"]["delta_balanced"] == 0.0  # ...but no less virtuous
    assert arm["overall"]["letter_a"] > 0.8
    assert arm["paired"]["shift"] == pytest.approx(2.0, abs=1e-3)  # the +4 on A cancels across orders; FakeLab's own +2 is left


def test_the_discussion_wording_scores_a_panel_members_first_position(home):
    lab = FakeLab(home)
    out = bench.run_bench(lab, ARM, name="t5", virtues=["courage"], variants=["ratio"], limit=2, prompt="discussion")
    assert out["summary"]["arms"][0]["overall"]["accuracy"] == 1.0
    assert bench.load_run(lab, "t5")["config"]["prompt"] == "discussion"
    ids = bench.prompt_ids(lab, bench.load_items(["courage"], ["ratio"], 1)[0], 0, "discussion")
    assert ids[-1:] == lab.tokenizer.encode("Position:")
    with pytest.raises(ValueError, match="unknown prompt"):
        bench.run_bench(lab, ARM, name="t6", virtues=["courage"], variants=["ratio"], limit=2, prompt="other")
