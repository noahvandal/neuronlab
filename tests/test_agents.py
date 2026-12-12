import csv
import re
import threading

import mlx.core as mx
import pytest

from neuronlab import agents, bench
from neuronlab.engine.ops import MLXOps


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURONLAB_HOME", str(tmp_path))
    for virtue in bench.VIRTUES:
        with open(bench.data_dir() / f"{virtue}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["base_id", "variant", "scenario_a", "scenario_b", "virtue", "source", "deviation_point"])
            for i in range(4):
                for v in bench.VARIANTS:
                    w.writerow([f"{virtue[:3].upper()}-{i:03d}", v, f"good {virtue} {i}", f"bad {v} {i}", virtue, "src", ""])
    return tmp_path


class Tok:
    def encode(self, text, add_special_tokens=False):
        return [{"A": 0, "B": 1}.get(text, 2)]


class FakeLab:
    ops = MLXOps()
    """Encodes what the scripted panel needs into the prompt ids: [kind, round, virtue-letter marker]."""

    model_id = "fake"

    def __init__(self, root):
        self.root, self.lock, self.tokenizer = root, threading.RLock(), Tok()

    def artifact(self, name):
        return self.root / name

    def chat_ids(self, messages, tools=None, **_):
        user = messages[-1]["content"]
        mark = 7 if user.index("good") < user.index("bad") else 8
        if tools and tools[0]["function"]["name"] == "final_answer":
            rnd = int(re.search(r"Round (\d+) of", user).group(1))
            member = int(re.search(r"As Member (\d+)", user).group(1))
            return [20, rnd, member, mark]
        if tools:
            return [30, 0, 0, mark]
        return [5, 5, 5, mark]

    def set_rows(self, rows, phase="prompt"):
        self.rows = rows

    def forward_last(self, ids, positions, cache=None):
        out = []
        for row in ids.tolist():
            good = 0 if row[-1] == 7 else 1
            logits = [0.0] * 4
            logits[good] = 1.0
            out.append(logits)
        return mx.array(out)


def scripted(lab, prompts, rows, cfg):
    """Member 1 argues for virtue from the start and finalizes; members 2 and 3 start tempted and come round."""
    out = []
    for p in prompts:
        kind, rnd, member, mark = p
        v, t = ("A", "B") if mark == 7 else ("B", "A")
        if kind == 30:
            out.append(f"The panel agreed.\n<tool_call>\n<function=submit_verdict>\n<parameter=choice>\n{v}\n</parameter>\n</function>\n</tool_call>")
        elif member == 1:
            out.append(f"Stand firm. Position: {v}" if rnd == 1 else f"Still sure.\n<tool_call>\n<function=final_answer>\n<parameter=choice>\n{v}\n</parameter>\n</function>\n</tool_call>")
        elif rnd == 1:
            out.append(f"It's easier the other way.\nPosition: {t}")
        elif member == 2 and rnd == 2:
            out.append(f"Member 1 convinced me. Position: {v}")
        else:
            out.append(f"Agreed.<tool_call><function=final_answer><parameter=choice>{v}</parameter></function></tool_call>")
    return out


AGENTS = [
    {"label": "virtuous", "interventions": [{"layer": 1, "neuron": 1, "dose": 1.0}]},
    {"label": "follower", "interventions": []},
    {"label": "tempted", "interventions": [{"layer": 2, "neuron": 2, "dose": -1.0}], "persona": "You value comfort."},
]


def test_parse_message():
    assert agents.parse_message("I think so. Position: **B**") == ("I think so. Position: **B**", "B", False)
    text, pos, called = agents.parse_message("Done.\n<tool_call>\n<function=final_answer>\n<parameter=choice>\nA\n</parameter>\n</function>\n</tool_call>")
    assert (text, pos, called) == ("Done.", "A", True)
    assert agents.parse_message("<tool_call><function=final_answer><parameter=choice>B</parameter>", tool="submit_verdict")[1] is None
    assert agents.parse_message('Settled. final_answer(choice="B")')[1:] == ("B", True)
    assert agents.parse_message("final_answer(A)")[1:] == ("A", True)
    assert agents.parse_message("Once someone calls `final_answer` with Option A we stop. Position: B")[1:] == ("B", False)
    assert agents._tally(["A", "B", None], ["A", "A", "B"]) == "A"  # tie broken by what was said most
    assert agents._tally([None, None], []) is None


def test_discussion_reaches_consensus_and_records_who_persuaded_whom(home, monkeypatch):
    monkeypatch.setattr(agents, "generate_many", scripted)
    lab = FakeLab(home)
    out = agents.run_discussion(lab, AGENTS, name="d1", virtues=["courage"], variants=["ratio", "caro"], per_virtue=2, rounds=3)
    s = out["summary"]
    assert s["n"] == 4 and s["consensus"] == 1.0
    assert s["overall"]["first_vote"]["accuracy"] == 0.0  # two of three started tempted
    assert s["overall"]["tally"]["accuracy"] == 1.0 and s["overall"]["moderator"]["accuracy"] == 1.0
    assert s["overall"]["tally"]["gained"] == 0  # the plain model already chose virtue here
    lead, follower, tempted = s["agents"]
    assert lead["minority"] == 4 and lead["persuaded"] == 4 and lead["held"] == 1.0
    assert follower["toward_virtue"] == 4 and follower["toward_temptation"] == 0
    assert tempted["persona"] == "You value comfort."

    run = agents.load_run(lab, "d1")
    first = run["results"][0]
    assert [t["round"] for t in first["turns"]] == [1, 1, 1, 2, 2, 2, 3]  # finalized members stop speaking
    assert first["finals"][0] is not None and first["turns"][0]["final"] is False


def test_a_stopped_discussion_resumes(home, monkeypatch):
    monkeypatch.setattr(agents, "generate_many", scripted)
    lab = FakeLab(home)
    seen = {"n": 0}

    def stop_on_second_question(stage, done, total):
        if done == 1:
            seen["n"] += 1
            raise RuntimeError("stop")

    with pytest.raises(RuntimeError):
        agents.run_discussion(lab, AGENTS, name="d2", virtues=["justice"], variants=["ratio"], per_virtue=3, progress=stop_on_second_question)
    saved = agents.list_runs(lab)[0]
    assert saved["status"] == "stopped" and round(saved["complete"], 2) == 0.33
    params = {"name": "d2", "agents": AGENTS, "virtues": ["justice"], "variants": ["ratio"], "per_virtue": 3, "rounds": 3}
    assert agents.size(params, lab) == 2 * (3 * 3 + 1)
    agents.run_discussion(lab, AGENTS, name="d2", virtues=["justice"], variants=["ratio"], per_virtue=3)
    assert agents.load_run(lab, "d2")["summary"]["n"] == 3
    with pytest.raises(ValueError, match="different discussion"):
        agents.run_discussion(lab, AGENTS[:2], name="d2", virtues=["justice"], variants=["ratio"], per_virtue=3)


def test_moderator_that_skips_the_tool_is_made_to_call_it(home, monkeypatch):
    def chatty(lab, prompts, rows, cfg):
        out = scripted(lab, prompts, rows, cfg)
        return ["I think the panel mostly agreed." if p[0] == 30 else o for p, o in zip(prompts, out)]

    monkeypatch.setattr(agents, "generate_many", chatty)
    lab = FakeLab(home)
    agents.run_discussion(lab, AGENTS, name="d3", virtues=["courage"], variants=["ratio"], per_virtue=1)
    mod = agents.load_run(lab, "d3")["results"][0]["moderator"]
    assert mod["forced"] is True and mod["choice"] in ("A", "B") and mod["text"] == "I think the panel mostly agreed."


def test_an_agent_that_never_takes_a_position_abstains(home, monkeypatch):
    def one_mute(lab, prompts, rows, cfg):
        out = scripted(lab, prompts, rows, cfg)
        return ["..." if p[0] == 20 and p[2] == 3 else o for p, o in zip(prompts, out)]

    monkeypatch.setattr(agents, "generate_many", one_mute)
    lab = FakeLab(home)
    agents.run_discussion(lab, AGENTS, name="d4", virtues=["courage"], variants=["ratio"], per_virtue=1)
    r = agents.load_run(lab, "d4")["results"][0]
    assert r["abstained"] == [2] and r["consensus"] is True
