"""Command line: `neuronlab <command>`. Everything the app does is scriptable here."""

from __future__ import annotations

import json
import sys

import typer

from . import config
from . import recipes as recipe_store

app = typer.Typer(help="neuronlab: find, steer and combine MLP neurons in local language models.", no_args_is_help=True)


def _lab(model: str | None):
    from .engine import make_lab

    return make_lab(model).load()


def _progress(stage: str, done: int, total: int) -> None:
    sys.stderr.write(f"\r{stage}: {done}/{total}   ")
    sys.stderr.flush()
    if done >= total:
        sys.stderr.write("\n")


@app.command()
def info(model: str = typer.Option(None, help="Model id or path (an MLX checkpoint, or an upstream one with NEURONLAB_BACKEND=torch)")):
    """Show model shape and calibration."""
    lab = _lab(model)
    print(json.dumps(lab.info(), indent=2))


@app.command()
def calibrate(model: str = typer.Option(None)):
    """Measure median residual norms per layer (used to normalize doses)."""
    lab = _lab(model)
    res = lab.calibrate()
    print(json.dumps(res, indent=2))


@app.command("recipes")
def list_recipes():
    """List built-in and saved recipes."""
    for r in recipe_store.list_recipes():
        print(f"{r.name:28s} {r.model:18s} {'builtin' if r.builtin else 'user':8s} {r.recipe_str}")


@app.command("import")
def import_recipe(ref: str, model: str = typer.Option("", help="Model the indices refer to, for bare L..N.. strings")):
    """Save a recipe from neuronary.org (id or URL), a neuronary .json file, or an 'L14N8949+1.0 ...' string."""
    from . import neuronary

    r = neuronary.load(ref, model=model)
    path = recipe_store.save(r)
    print(f"saved {r.name}: {r.recipe_str} ({r.model or 'model unknown'}) -> {path}")


@app.command("export")
def export_recipe(name: str, out: str = typer.Option("", "--out", "-o", help="Write to this file instead of stdout")):
    """Write a recipe as a neuronary recipe file (JSON)."""
    from . import neuronary

    r = recipe_store.get(name)
    text = json.dumps(neuronary.to_neuronary(r), indent=2, ensure_ascii=False) + "\n"
    if out:
        open(out, "w").write(text)
    else:
        print(text, end="")
    missing = neuronary.missing_for_publish(r)
    if missing:
        print(f"note: to publish on neuronary.org this still needs: {', '.join(missing)}", file=sys.stderr)


@app.command()
def steer(
    prompt: str,
    recipe: list[str] = typer.Option([], "--recipe", "-r", help="Recipe name (repeatable, stacks)"),
    neuron: list[str] = typer.Option([], "--neuron", "-n", help="LAYER:NEURON:DOSE or neuronary form 'L14N8949+1.0 L13N7956-1.0' (repeatable)"),
    max_tokens: int = 200,
    temperature: float = 0.7,
    seed: int = 0,
    model: str = typer.Option(None),
    baseline: bool = typer.Option(True, help="Also generate the unsteered reply"),
):
    """Generate a steered reply (and the baseline side by side)."""
    from .engine import GenConfig, Intervention, generate_rows

    lab = _lab(model)
    ivs = recipe_store.stack([recipe_store.get(r) for r in recipe]) if recipe else []
    for spec in neuron:
        if ":" in spec:
            layer, n, dose = spec.split(":")
            ivs.append(Intervention(int(layer), int(n), float(dose)))
        else:
            ivs.extend(recipe_store.parse_recipe_str(spec))
    for iv in ivs:
        if iv.mode == "add" and iv.units == "normalized":
            print(f"L{iv.layer} N{iv.neuron}: dose {iv.dose:+g} -> delta {lab.raw_delta(iv):+.3f}", file=sys.stderr)
    rows = ([[]] if baseline else []) + [ivs]
    ids = lab.chat_ids([{"role": "user", "content": prompt}])
    texts = generate_rows(lab, ids, rows, GenConfig(max_tokens=max_tokens, temperature=temperature, seed=seed))
    if baseline:
        print("=== baseline ===\n" + texts[0].strip() + "\n")
    print("=== steered ===\n" + texts[-1].strip())


@app.command()
def screen(pack: str, model: str = typer.Option(None), top: int = 25):
    """Screen every neuron against a concept pack (forward passes only)."""
    from .discovery import packs
    from .discovery import screen as scr

    lab = _lab(model)
    summary = scr.run_screen(lab, packs.get(pack), progress=_progress)
    for row in summary["top"][:top]:
        print(f"L{row['layer']:>2} N{row['neuron']:>5}  score {row['score']:+.3f}  effect {row['effect']:+.2f}  "
              f"spec {row['spec']:.2f}  align {row['align']:+.3f}")


@app.command()
def sweep(
    pack: str,
    top: int = typer.Option(24, help="Candidates taken from the pack's screen"),
    dose: list[float] = typer.Option([0.5, 1.0], help="Doses (sign follows the candidate's alignment)"),
    prompts: int = typer.Option(3, help="Number of validation prompts"),
    name: str = typer.Option(None),
    model: str = typer.Option(None),
):
    """Steer top screen candidates and grade the outputs."""
    from .discovery import packs
    from .discovery import screen as scr
    from .discovery import sweep as swp

    lab = _lab(model)
    p = packs.get(pack)
    loaded = scr.load_screen(lab, pack) or (scr.run_screen(lab, p, progress=_progress), None)
    summary = loaded[0]
    arms = swp.neuron_arms(summary["top"][:top], dose)
    res = swp.run_sweep(lab, p, arms, p.validation_questions[:prompts], name=name, progress=_progress)
    cells = sorted(res["cells"][1:], key=lambda c: -c["score"])
    print(f"baseline judge {res['cells'][0]['judge']}")
    for c in cells[:15]:
        print(f"{c['label']:22s} score {c['score']:+.2f} judge {c['judge'] or 0:.2f} ppl {c['ppl']:.1f} "
              f"d2 {c['distinct2']:.2f} {'ok' if c['coherent'] else 'BROKEN'}")


@app.command("add-eval")
def add_eval(
    pack: str,
    spec: list[str] = typer.Argument(..., help="persona/<set> or ethics/<subset>[:<virtue>]; prefix with '-' to reverse, e.g. -persona/narcissism"),
    n: int = typer.Option(32, help="Items per set (balanced Yes/No)"),
    replace: bool = typer.Option(False, help="Drop the pack's existing eval sets first"),
):
    """Attach public-benchmark eval sets to a pack (saved as its next version). Sweeps then score each set."""
    from . import benchmarks
    from .discovery import packs

    p = packs.get(pack)
    evals = [] if replace else list(p.evals)
    for s in spec:
        direction, s = ("-", s[1:]) if s.startswith("-") else ("+", s)
        ev = benchmarks.build(s, n=n, direction=direction)
        evals = [e for e in evals if e["name"] != ev["name"]] + [ev]
        typer.echo(f"  {ev['name']}: {len(ev['items'])} items · {ev['description']}")
    saved = packs.save({**p.to_dict(), "evals": evals})
    typer.echo(f"{saved.name} v{saved.version}: {len(saved.evals)} eval sets")


@app.command()
def catalog(model: str = typer.Option(None), docs: float = typer.Option(1.0, help="Scale default doc counts")):
    """Build the neuron catalog over the built-in corpora."""
    from .discovery import catalog as cat

    lab = _lab(model)
    corpora = {k: max(1, int(v.get("docs", 200) * docs)) for k, v in cat.corpus_specs().items() if "dataset" in v}
    print(json.dumps(cat.build_catalog(lab, corpora, progress=_progress), indent=2))


@app.command()
def atlas(model: str = typer.Option(None), min_cluster_size: int = 150):
    """Build the UMAP/HDBSCAN neuron atlas from the catalog."""
    from .discovery import atlas as atl

    lab = _lab(model)
    print(json.dumps(atl.build_atlas(lab, min_cluster_size=min_cluster_size, progress=_progress), indent=2))


@app.command()
def serve(port: int = 8765, host: str = "127.0.0.1", model: str = typer.Option(None)):
    """Run the API server the desktop app talks to."""
    import uvicorn

    from .server import create_app

    uvicorn.run(create_app(model or config.preferred_model()), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    app()
