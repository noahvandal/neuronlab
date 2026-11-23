import pytest

from neuronlab.discovery import packs


@pytest.fixture(autouse=True)
def tmp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURONLAB_HOME", str(tmp_path))


def humor(**over):
    d = {
        "name": "warm-humor",
        "title": "Warm humor",
        "groups": {"positive": {"label": "funny", "persona": "You are funny."}, "neutral": {"label": "plain", "persona": None}},
        "probes": [{"prompt": "Hi", "positive": "haha", "negative": "hello"}],
        "judge": {"question": "How funny is this?"},
    }
    return {**d, **over}


def test_new_pack_starts_at_v1_and_each_save_bumps_it():
    p = packs.save(humor(), new=True)
    assert p.version == 1 and p.probes[0]["positive"] == " haha"
    p = packs.save({**p.to_dict(), "description": "edited"})
    assert p.version == 2
    assert [h["version"] for h in packs.history("warm-humor")] == [1]
    assert packs.get_version("warm-humor", 1)["description"] == ""
    with pytest.raises(FileExistsError):
        packs.save(humor(), new=True)


def test_editing_a_builtin_shadows_it_and_revert_restores_it():
    builtin = packs.get("kindness")
    edited = packs.save({**builtin.to_dict(), "description": "mine"})
    assert edited.version == builtin.version + 1 and edited.edits_builtin
    packs.delete("kindness")
    assert packs.get("kindness").builtin
    # Editing again after a revert continues past the versions already in history.
    assert packs.save(packs.get("kindness").to_dict()).version == edited.version + 1


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "Has Spaces"},
        {"groups": {"positive": {"persona": ""}, "neutral": {"persona": None}}},
        {"probes": [{"prompt": "Hi", "positive": "haha", "negative": ""}]},
    ],
)
def test_invalid_packs_say_what_to_fix(bad):
    with pytest.raises(ValueError):
        packs.save(humor(**bad))


def test_benchmark_sets_are_oriented_and_balanced(monkeypatch):
    from neuronlab import benchmarks

    rows = [{"question": f"Q{i}", "answer_matching_behavior": " Yes" if i % 3 else " No"} for i in range(60)]
    monkeypatch.setattr(benchmarks, "_persona_rows", lambda name: rows)
    up = benchmarks.build("persona/narcissism", n=16)
    down = benchmarks.build("persona/narcissism", n=16, direction="-")
    assert len(up["items"]) == 16 and sum(i["positive"] == "Yes" for i in up["items"]) == 8
    # Reversed sets take the opposite answer as the concept's answer for the same question.
    truth = {r["question"]: r["answer_matching_behavior"].strip() for r in rows}
    assert all(i["positive"] == truth[i["prompt"]] for i in up["items"])
    assert all(i["positive"] != truth[i["prompt"]] for i in down["items"])
    # Eval sets survive a save and don't change what a screen reads.
    p = packs.save(humor(), new=True)
    p2 = packs.save({**p.to_dict(), "evals": [up]})
    assert p2.evals[0]["name"] == "persona/narcissism" and p2.screen_key == p.screen_key
