import mlx.core as mx
import numpy as np
import pytest

from neuronlab import recipes
from neuronlab.engine.interventions import Intervention, compile_rows


def raw(iv):
    return iv.dose * 10.0


def test_rows_are_independent():
    rows = [[], [Intervention(2, 3, 1.0)], [Intervention(2, 5, 0.0, mode="clamp")]]
    edits = compile_rows(rows, "prompt", d_mlp=8, raw_delta=raw)
    a = mx.ones((3, 4, 8))
    out = np.array(edits[2].apply(a))
    assert np.allclose(out[0], 1.0)  # baseline row untouched
    assert np.allclose(out[1, :, 3], 11.0) and np.allclose(np.delete(out[1], 3, axis=1), 1.0)
    assert np.allclose(out[2, :, 5], 0.0)


def test_scale_zero_and_scope():
    rows = [[Intervention(0, 1, 3.0, mode="scale"), Intervention(0, 2, mode="zero"), Intervention(0, 4, 1.0, tokens="generated")]]
    prompt = compile_rows(rows, "prompt", d_mlp=6, raw_delta=raw)
    gen = compile_rows(rows, "generated", d_mlp=6, raw_delta=raw)
    a = mx.full((1, 2, 6), 2.0)
    p, g = np.array(prompt[0].apply(a)), np.array(gen[0].apply(a))
    assert np.allclose(p[0, :, 1], 6.0) and np.allclose(p[0, :, 2], 0.0) and np.allclose(p[0, :, 4], 2.0)
    assert np.allclose(g[0, :, 4], 12.0)


def test_bad_neuron_raises():
    with pytest.raises(ValueError):
        compile_rows([[Intervention(0, 99, 1.0)]], "prompt", d_mlp=8, raw_delta=raw)


def test_builtin_recipes_load_and_stack():
    lyra = recipes.get("lyra-evil-qwen")
    assert [(iv.layer, iv.neuron, iv.dose) for iv in lyra.interventions] == [(14, 8949, 1.0), (13, 7956, -1.0)]
    assert lyra.compatible(32, 9216) and not lyra.compatible(36, 12288)
    stacked = recipes.stack([lyra, recipes.get("occcat-hostile-l16")], scales=[0.5, 1.0])
    assert [iv.dose for iv in stacked] == [0.5, -0.5, 1.0]


def test_recipe_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURONLAB_HOME", str(tmp_path))
    r = recipes.Recipe(name="My Find!", interventions=[Intervention(3, 4, 0.5, tokens="generated")])
    path = recipes.save(r)
    assert path.name == "my-find.yaml"
    back = recipes.get("my-find")
    assert back.interventions[0].tokens == "generated" and not back.builtin
    recipes.delete("my-find")
    with pytest.raises(KeyError):
        recipes.get("my-find")


def test_recipe_string_round_trip():
    from neuronlab.recipes import parse_recipe_str, recipe_str

    ivs = parse_recipe_str("L14N8949+1 l13 n7956 -1.0 L9N302-0.525")
    assert recipe_str(ivs) == "L9N302-0.525 L13N7956-1.0 L14N8949+1.0"
    with pytest.raises(ValueError):
        parse_recipe_str("L11E11N1111+0.6")


def test_neuronary_round_trip():
    from neuronlab import neuronary
    from neuronlab.recipes import Recipe

    src = {
        "id": "abc12345", "name": "Mul test", "description": "d", "model": "Qwen/Qwen3.5-4B",
        "neurons": [{"layer": 7, "neuron": 4595, "dose": 0.5}], "method": {"op": "mul", "apply_to": "generation"},
        "sampling": {"temperature": 0.7, "repetition_penalty": 1.1}, "tags": ["t"],
        "examples": [{"prompt": "p", "output": "o", "base_output": "b"}], "author": "someone", "date": "2026-10-28",
    }
    r = neuronary.from_neuronary(src)
    assert (r.interventions[0].mode, r.interventions[0].tokens) == ("scale", "generated")
    out = neuronary.to_neuronary(Recipe.from_dict(r.to_dict()))
    assert out["neurons"] == src["neurons"] and out["method"]["op"] == "mul" and out["method"]["apply_to"] == "generation"
    assert out["recipe"] == "L7N4595+0.5" and out["id"] == "abc12345" and out["author"] == "someone"
    assert out["examples"] == src["examples"] and out["sampling"] == src["sampling"]


def test_neuronary_rejects_what_it_cannot_express():
    from neuronlab import neuronary
    from neuronlab.engine import Intervention
    from neuronlab.recipes import Recipe

    mixed = Recipe(name="m", interventions=[Intervention(1, 2, 1.0), Intervention(1, 3, 2.0, mode="scale")])
    with pytest.raises(neuronary.FormatError):
        neuronary.to_neuronary(mixed)
    with pytest.raises(neuronary.FormatError):
        neuronary.to_neuronary(Recipe(name="c", interventions=[Intervention(1, 2, 5.0, mode="clamp")]))


def test_builtin_recipes_export():
    from neuronlab import neuronary
    from neuronlab.recipes import list_recipes

    for r in list_recipes():
        if r.builtin and all(iv.units == "normalized" for iv in r.interventions):
            assert neuronary.to_neuronary(r)["model"].count("/") == 1
