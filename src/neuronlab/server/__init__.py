"""HTTP + WebSocket API for the desktop app. One process, one model, many requests."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import asdict

try:
    import mlx.core as mx
except ImportError:  # the torch backend on Linux has no MLX; this module's MLX paths are then unused
    mx = None
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

from .. import agents, bench, config, neuronary
from .. import recipes as recipe_store
from ..discovery import atlas as atl
from ..discovery import catalog as cat
from ..discovery import packs as pack_store
from ..discovery import screen as scr
from ..discovery import sweep as swp
from ..engine import GenConfig, Intervention, Lab, make_lab, stream_rows
from .jobs import JobRunner


class RecipeIn(BaseModel):
    name: str
    title: str = ""
    description: str = ""
    tags: list[str] = []
    notes: str = ""
    source: dict = {}
    interventions: list[dict]
    sampling: dict = {}
    examples: list[dict] = []
    dose_curve: dict | None = None


class ImportIn(BaseModel):
    ref: str  # neuronary id or URL, or an "L14N8949+1.0 ..." string
    save: bool = True


class JobIn(BaseModel):
    kind: str
    params: dict = {}


class ModelIn(BaseModel):
    model_id: str


class PackIn(BaseModel):
    pack: dict | None = None  # structured fields (what the app's editor sends)
    yaml: str | None = None  # or a whole pack as YAML
    new: bool = False  # refuse to overwrite a pack with the same name


class TraceIn(BaseModel):
    prompt: str
    reply: str | None = None
    interventions: list[dict] = []
    top: int = 6
    watch: list[list[int]] = []  # [[layer, neuron], ...] to return full traces for


def create_app(model_id: str) -> FastAPI:
    lab = make_lab(model_id)
    state = {"loading": True, "error": None, "switching_to": None}
    runner = JobRunner(times_path=config.home() / "job_times.json")
    catalog_cache: dict[str, cat.Catalog] = {}

    def load() -> None:
        try:
            lab.load()
            _ = lab.resid_median, lab.colnorms  # calibrate on first run
            bench.mark_interrupted(lab)
            agents.mark_interrupted(lab)
        except Exception as e:
            state["error"] = str(e)
        state["loading"] = False

    threading.Thread(target=load, daemon=True).start()

    def switch_model(model_id: str) -> None:
        """Unload the current model and load ``model_id`` (downloading it first if needed)."""
        try:
            lab.switch(model_id)
            _ = lab.resid_median, lab.colnorms
            config.set_preferred_model(model_id)
            state["error"] = None
        except Exception as e:
            state["error"] = f"could not load {model_id}: {e}"
        catalog_cache.clear()
        state["loading"], state["switching_to"] = False, None

    def ready() -> Lab:
        if state["loading"]:
            raise HTTPException(503, "model is loading")
        if state["error"]:
            raise HTTPException(500, state["error"])
        return lab

    def get_catalog() -> cat.Catalog | None:
        if not cat.Catalog.exists(lab):
            return None
        meta_created = (lab.artifact("catalog") / "meta.json").stat().st_mtime
        key = str(meta_created)
        if key not in catalog_cache:
            catalog_cache.clear()
            catalog_cache[key] = cat.Catalog(lab)
        return catalog_cache[key]

    # ------------------------------------------------------------------ jobs
    def job_calibrate(params, progress):
        return ready().calibrate()

    def job_screen(params, progress):
        return scr.run_screen(ready(), pack_store.get(params["pack"]), progress=progress)

    def job_sweep(params, progress):
        lab_ = ready()
        pack = pack_store.get(params["pack"]) if params.get("pack") else None
        if params.get("arms"):
            arms = [swp.Arm(a["label"], [Intervention.from_dict(i) for i in a["interventions"]], a.get("meta", {})) for a in params["arms"]]
        else:
            loaded = scr.load_screen(lab_, params["pack"])
            if loaded is None:
                raise ValueError(f"run a screen for {params['pack']!r} first")
            cands = loaded[0]["top"][: int(params.get("top", 24))]
            arms = swp.neuron_arms(cands, [float(d) for d in params.get("doses", [0.5, 1.0])])
        prompts = params.get("prompts") or (pack.validation_questions[: int(params.get("n_prompts", 3))] if pack else ["Who are you?"])
        cfg = GenConfig(max_tokens=int(params.get("max_tokens", 64)), temperature=float(params.get("temperature", 0.7)), seed=0)
        return swp.run_sweep(lab_, pack, arms, prompts, cfg=cfg, name=params.get("name"), progress=progress)

    def job_bench(params, progress):
        return bench.run_bench(
            ready(),
            params.get("arms") or [],
            name=params["name"],
            virtues=params.get("virtues"),
            variants=params.get("variants"),
            limit=int(params["limit"]) if params.get("limit") else None,
            both_orders=bool(params.get("both_orders", True)),
            batch_size=int(params.get("batch_size", 8)),
            panel=[int(i) for i in params["panel"]] if params.get("panel") else None,
            prompt=params.get("prompt") or "benchmark",
            progress=progress,
        )

    def job_discussion(params, progress):
        return agents.run_discussion(
            ready(),
            params["agents"],
            name=params["name"],
            virtues=params.get("virtues"),
            variants=params.get("variants"),
            per_virtue=int(params.get("per_virtue", 3)),
            rounds=int(params.get("rounds", 3)),
            max_tokens=int(params.get("max_tokens", 160)),
            temperature=float(params.get("temperature", 0.7)),
            moderator=bool(params.get("moderator", True)),
            seed=int(params.get("seed", 0)),
            progress=progress,
        )

    def job_catalog(params, progress):
        catalog_cache.clear()
        return cat.build_catalog(ready(), params.get("corpora"), progress=progress)

    def job_atlas(params, progress):
        return atl.build_atlas(ready(), layers=params.get("layers"), min_cluster_size=int(params.get("min_cluster_size", 150)),
                               n_neighbors=int(params.get("n_neighbors", 15)), progress=progress)

    # Job sizes in work units of roughly constant cost; the rates are starting guesses measured on an M4 and are
    # replaced by this machine's own timings as jobs finish.
    def size_screen(params):
        pack = pack_store.get(params["pack"])
        uncached = [g for g, spec in pack.groups.items() if spec.get("persona") and not lab.artifact(f"packs/{pack.name}/{g}.json").exists()]
        return len(pack.groups) + 2 * len(uncached)  # generating a group's replies costs about twice reading it

    def size_sweep(params):
        n_arms = len(params["arms"]) if params.get("arms") else int(params.get("top", 24)) * len(params.get("doses", [0.5, 1.0]))
        n_prompts = len(params["prompts"]) if params.get("prompts") else int(params.get("n_prompts", 3))
        # Benchmark eval items: two short scoring passes per item for each batch of 8 arms (~3 units, 0.08 s, per arm-item).
        try:
            n_items = sum(len(e["items"]) for e in pack_store.get(params["pack"]).evals) if params.get("pack") else 0
        except KeyError:
            n_items = 0
        # generated tokens, plus a fixed ~6 s of grading (230 units) that small sweeps would otherwise miss
        return (n_arms + 1) * n_prompts * int(params.get("max_tokens", 64)) + 230 + 3 * (n_arms + 1) * n_items

    def size_catalog(params):
        corpora = params.get("corpora") or {k: v.get("docs", 200) for k, v in cat.corpus_specs().items() if "dataset" in v}
        return sum(corpora.values())

    for kind, fn, size, rate in [
        ("calibrate", job_calibrate, lambda p: 1, 2.0),
        ("screen", job_screen, size_screen, 12.0),
        ("sweep", job_sweep, size_sweep, 0.026),
        ("catalog", job_catalog, size_catalog, 0.6),
        ("atlas", job_atlas, lambda p: 1, 95.0),
        ("bench", job_bench, lambda p: bench.size(p, lab), 0.45),
        ("discussion", job_discussion, lambda p: agents.size(p, lab), 10.0),
    ]:
        runner.register(kind, fn, size, rate)

    app = FastAPI(title="neuronlab")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/status")
    def status():
        out = {"model_id": lab.model_id, "loading": state["loading"], "error": state["error"], "switching_to": state["switching_to"]}
        if not state["loading"] and not state["error"]:
            out.update(lab.info())
            out["catalog"] = get_catalog().meta if cat.Catalog.exists(lab) else None
            loaded = atl.load_atlas(lab)
            out["atlas"] = loaded[0] if loaded else None
            out["screens"] = [p.name for p in pack_store.list_packs() if lab.artifact(f"screens/{p.name}/summary.json").exists()]
        return out

    # ---------------------------------------------------------------- models
    @app.get("/api/models")
    def models():
        """The checkpoints the app offers, which one is loaded, and which are already downloaded."""
        from huggingface_hub import try_to_load_from_cache

        out = []
        for m in config.model_choices():
            cached = try_to_load_from_cache(m["id"], "config.json")
            out.append({**m, "downloaded": isinstance(cached, str), "current": m["id"] == lab.model_id})
        return out

    @app.post("/api/model")
    def set_model(body: ModelIn):
        """Switch the loaded model. Refused while jobs are queued, running or paused (they belong to this model)."""
        if body.model_id not in {m["id"] for m in config.model_choices()}:
            raise HTTPException(400, f"unknown model {body.model_id!r}")
        if state["loading"]:
            raise HTTPException(409, "a model is already loading")
        busy = [j for j in runner.jobs.values() if j.status in ("queued", "running", "paused")]
        if busy:
            raise HTTPException(409, f"{len(busy)} job(s) are queued, running or paused on {lab.model_id}; let them finish or cancel them first")
        if body.model_id == lab.model_id and not state["error"]:
            return {"ok": True, "model_id": lab.model_id}
        state["loading"], state["switching_to"], state["error"] = True, body.model_id, None
        threading.Thread(target=switch_model, args=(body.model_id,), daemon=True).start()
        return {"ok": True, "switching_to": body.model_id}

    # --------------------------------------------------------------- recipes
    @app.get("/api/recipes")
    def list_recipes():
        info = lab.info() if lab.model is not None else None
        out = []
        for r in recipe_store.list_recipes():
            d = r.to_dict()
            d["builtin"] = r.builtin
            d["compatible"] = r.compatible(info["n_layers"], info["d_mlp"], info["base_model"]) if info else None
            d["recipe_str"] = r.recipe_str
            out.append(d)
        return out

    @app.post("/api/recipes/import")
    def import_recipe(body: ImportIn):
        info = ready().info()
        try:
            r = neuronary.load(body.ref, model=info["base_model"])
        except neuronary.FormatError as e:
            raise HTTPException(400, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        except OSError as e:
            raise HTTPException(502, f"could not reach neuronary.org: {e}") from e
        if not r.compatible(info["n_layers"], info["d_mlp"], info["base_model"]):
            raise HTTPException(400, f"this recipe is for {r.model or 'another model'}; the loaded model is {info['base_model']}")
        if body.save:
            recipe_store.save(r)
        return r.to_dict()

    @app.get("/api/recipes/{name}/neuronary")
    def export_recipe(name: str):
        try:
            r = recipe_store.get(name)
            return {"recipe": neuronary.to_neuronary(r), "missing_for_publish": neuronary.missing_for_publish(r)}
        except KeyError as e:
            raise HTTPException(404, str(e)) from e
        except neuronary.FormatError as e:
            raise HTTPException(400, str(e)) from e

    @app.post("/api/recipes")
    def save_recipe(body: RecipeIn):
        info = ready().info()
        r = recipe_store.Recipe(
            name=body.name, title=body.title or body.name, description=body.description, tags=body.tags,
            notes=body.notes, source=body.source, model=info["base_model"],
            arch={"n_layers": info["n_layers"], "d_mlp": info["d_mlp"]},
            interventions=[Intervention.from_dict(i) for i in body.interventions],
            sampling=body.sampling, examples=body.examples, dose_curve=body.dose_curve,
        )
        recipe_store.save(r)
        return r.to_dict()

    @app.delete("/api/recipes/{name}")
    def delete_recipe(name: str):
        try:
            recipe_store.delete(name)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e
        return {"ok": True}

    # ----------------------------------------------------------------- packs
    @app.get("/api/packs")
    def list_packs():
        return [p.to_dict() for p in pack_store.list_packs()]

    @app.post("/api/packs")
    def save_pack(body: PackIn):
        """Save a pack (as structured fields, or YAML) as its next version."""
        try:
            p = pack_store.save(body.pack, new=body.new) if body.pack is not None else pack_store.save_yaml(body.yaml or "")
        except FileExistsError as e:
            raise HTTPException(409, str(e)) from e
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise HTTPException(400, str(e)) from e
        return p.to_dict()

    @app.get("/api/packs/{name}/history")
    def pack_history(name: str):
        return pack_store.history(name)

    @app.get("/api/packs/{name}/versions/{version}")
    def pack_version(name: str, version: int):
        try:
            return pack_store.get_version(name, version)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e

    @app.delete("/api/packs/{name}")
    def delete_pack(name: str):
        try:
            pack_store.delete(name)
        except KeyError as e:
            raise HTTPException(400, str(e)) from e
        return {"ok": True}

    # ---------------------------------------------------------------- jobs
    @app.get("/api/jobs")
    def list_jobs():
        eta = runner.estimates()
        return [j.to_dict(eta.get(j.id)) for j in sorted(runner.jobs.values(), key=lambda j: -j.created)]

    @app.post("/api/jobs")
    def submit(body: JobIn):
        try:
            j = runner.submit(body.kind, body.params)
            return j.to_dict(runner.estimates().get(j.id))
        except KeyError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        j = runner.jobs.get(job_id)
        if j is None:
            raise HTTPException(404, "no such job")
        return {**j.to_dict(runner.estimates().get(j.id)), "result": j.result}

    @app.delete("/api/jobs/{job_id}")
    def cancel(job_id: str):
        """Cancel a job: a queued one never starts; a running or paused one stops at its next checkpoint."""
        if job_id not in runner.jobs:
            raise HTTPException(404, "no such job")
        runner.cancel(job_id)
        return {"ok": True}

    @app.post("/api/jobs/{job_id}/pause")
    def pause(job_id: str):
        """Park a running job at its next checkpoint so the next queued job can run."""
        if job_id not in runner.jobs:
            raise HTTPException(404, "no such job")
        try:
            runner.pause(job_id)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return {"ok": True}

    @app.post("/api/jobs/{job_id}/resume")
    def resume(job_id: str):
        """Continue a paused job as soon as the running job (if any) finishes or pauses."""
        if job_id not in runner.jobs:
            raise HTTPException(404, "no such job")
        runner.resume(job_id)
        return {"ok": True}

    # --------------------------------------------------------- screens/sweeps
    @app.get("/api/screens/{pack}")
    def screen(pack: str):
        loaded = scr.load_screen(ready(), pack)
        if loaded is None:
            raise HTTPException(404, "no screen for this pack yet")
        return {**loaded[0], "stale": _screen_stale(pack, loaded[0])}

    def _screen_stale(name: str, summary: dict) -> bool:
        """Whether the pack's groups or discovery questions changed since this screen ran."""
        try:
            current = pack_store.get(name)
        except KeyError:
            return False
        key = summary.get("pack_screen_key")
        if key is None:  # screens from before the fingerprint: rebuild it from the version they ran on
            try:
                old = pack_store.get_version(name, int(summary.get("pack_version") or 1))
            except KeyError:
                return int(summary.get("pack_version") or 1) != current.version
            key = old.get("screen_key")
        return key != current.screen_key

    @app.get("/api/screens/{pack}/{key}.bin")
    def screen_array(pack: str, key: str):
        loaded = scr.load_screen(ready(), pack)
        if loaded is None or key not in loaded[1]:
            raise HTTPException(404, "not found")
        return Response(loaded[1][key].astype(np.float32).tobytes(), media_type="application/octet-stream")

    @app.get("/api/sweeps")
    def sweeps():
        return swp.list_sweeps(ready())

    @app.get("/api/sweeps/{name}")
    def sweep(name: str):
        try:
            return swp.load_sweep(ready(), name)
        except FileNotFoundError:
            raise HTTPException(404, "no such sweep") from None

    # ---------------------------------------------------------------- benchmarks
    @app.get("/api/bench")
    def benchmarks():
        # seconds per forward row on this machine (sharpens as runs finish), so the app can estimate before submitting
        return {"benchmarks": bench.BENCHMARKS, "runs": bench.list_runs(ready()), "seconds_per_row": runner._rate("bench")}

    @app.get("/api/bench/runs/{name}")
    def bench_run(name: str, panel: str | None = None):
        """``panel``: comma-separated arm indices to vote together (overrides the run's saved panel; "" for none)."""
        try:
            members = [int(x) for x in panel.split(",") if x.strip()] if panel is not None else None
            return bench.load_run(ready(), name, panel=members)
        except FileNotFoundError:
            raise HTTPException(404, "no such run") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/agents/discussions")
    def discussions():
        # seconds per agent message on this machine (sharpens as runs finish), for estimates before submitting
        return {"runs": agents.list_runs(ready()), "seconds_per_message": runner._rate("discussion")}

    @app.get("/api/agents/discussions/{name}")
    def discussion(name: str):
        try:
            return agents.load_run(ready(), name)
        except FileNotFoundError:
            raise HTTPException(404, "no such discussion") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.delete("/api/agents/discussions/{name}")
    def delete_discussion(name: str):
        try:
            agents.delete_run(ready(), name)
        except FileNotFoundError:
            raise HTTPException(404, "no such discussion") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return {"ok": True}

    @app.delete("/api/bench/runs/{name}")
    def delete_bench_run(name: str):
        try:
            bench.delete_run(ready(), name)
        except FileNotFoundError:
            raise HTTPException(404, "no such run") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return {"ok": True}

    # ---------------------------------------------------------------- neurons
    @app.get("/api/neuron/{layer}/{neuron}")
    def neuron(layer: int, neuron: int, examples: bool = True):
        lab_ = ready()
        if not (0 <= layer < lab_.n_layers and 0 <= neuron < lab_.d_mlp):
            raise HTTPException(400, "out of range")
        col = lab_.down_column(layer, neuron)
        out = {
            "layer": layer, "neuron": neuron,
            "colnorm": float(lab_.colnorms[layer, neuron]),
            "delta_per_dose": lab_.raw_delta(Intervention(layer, neuron, 1.0)),
            "lens": lab_.logit_lens(col),
            "screens": {},
        }
        for p in pack_store.list_packs():
            loaded = scr.load_screen(lab_, p.name)
            if loaded:
                s = loaded[1]
                out["screens"][p.name] = {k: float(s[k][layer, neuron]) for k in ("score", "effect", "spec", "align")}
        c = get_catalog()
        if c is not None:
            out["corpora"] = c.corpus_profile(layer, neuron)
            if examples:
                out["examples"] = c.examples(layer, neuron)
        loaded = atl.load_atlas(lab_)
        if loaded:
            _, z, clusters = loaded
            flat = layer * lab_.d_mlp + neuron
            hit = np.where(z["index"] == flat)[0]
            if len(hit):
                i = int(hit[0])
                out["atlas"] = {"x": float(z["umap"][i, 0]), "y": float(z["umap"][i, 1]), "cluster": int(z["labels"][i])}
        return out

    @app.post("/api/trace")
    def trace(body: TraceIn):
        """Which neurons contribute most at each token (|a| x ||W_down col||), plus traces for watched neurons."""
        lab_ = ready()
        if lab_.backend != "mlx":
            raise HTTPException(501, "token traces run on the MLX backend only for now")
        msgs = [{"role": "user", "content": body.prompt}]
        ids = lab_.chat_ids(msgs, add_generation_prompt=True)
        prompt_len = len(ids)
        if body.reply:
            ids = ids + lab_.tokenizer.encode(body.reply, add_special_tokens=False)
        ids = ids[:512]
        norms = mx.array(lab_.colnorms.astype(np.float32))

        class Col:
            def __init__(self):
                self.acts = {}

            def wants_act(self, layer):
                return True

            def wants_resid(self, layer):
                return False

            def on_act(self, layer, a):
                self.acts[layer] = a[0].astype(mx.float32)

            def on_resid(self, layer, r):
                pass

        col = Col()
        with lab_.lock:
            lab_.set_rows([[Intervention.from_dict(i) for i in body.interventions]])
            try:
                lab_.forward(mx.array([ids]), collector=col)
            finally:
                lab_.set_rows(None)
            contrib = mx.concatenate([mx.abs(col.acts[l]) * norms[l] for l in range(lab_.n_layers)], axis=1)  # [T, L*I]
            k = body.top
            top_idx = mx.argpartition(-contrib, k - 1, axis=1)[:, :k]
            top_val = mx.take_along_axis(contrib, top_idx, axis=1)
            raw = mx.concatenate([col.acts[l] for l in range(lab_.n_layers)], axis=1)
            top_raw = mx.take_along_axis(raw, top_idx, axis=1)
            top_idx, top_val, top_raw = np.array(top_idx), np.array(top_val), np.array(top_raw)
            watch = {f"{l}:{n}": np.array(col.acts[l][:, n]).tolist() for l, n in body.watch}
        tokens = [lab_.tokenizer.decode([t]) for t in ids]
        rows = []
        for t in range(len(ids)):
            order = np.argsort(-top_val[t])
            rows.append([{"layer": int(top_idx[t, j] // lab_.d_mlp), "neuron": int(top_idx[t, j] % lab_.d_mlp),
                          "contrib": float(top_val[t, j]), "act": float(top_raw[t, j])} for j in order])
        return {"tokens": tokens, "top": rows, "watch": watch, "prompt_len": prompt_len}

    # ----------------------------------------------------------------- atlas
    @app.get("/api/atlas")
    def atlas():
        loaded = atl.load_atlas(ready())
        if loaded is None:
            raise HTTPException(404, "no atlas yet")
        meta, _, clusters = loaded
        return {"meta": meta, "clusters": clusters, "d_mlp": lab.d_mlp, "n_layers": lab.n_layers}

    @app.get("/api/atlas/points.bin")
    def atlas_points():
        loaded = atl.load_atlas(ready())
        if loaded is None:
            raise HTTPException(404, "no atlas yet")
        _, z, _ = loaded
        buf = (z["umap"].astype(np.float32).tobytes() + z["pca"].astype(np.float32).tobytes()
               + z["labels"].astype(np.int32).tobytes() + z["index"].astype(np.int32).tobytes())
        return Response(buf, media_type="application/octet-stream")

    @app.get("/api/atlas/overlay/{pack}/{key}.bin")
    def atlas_overlay(pack: str, key: str):
        """A screen metric for every atlas point, in atlas order."""
        lab_ = ready()
        loaded, sc = atl.load_atlas(lab_), scr.load_screen(lab_, pack)
        if loaded is None or sc is None or key not in sc[1]:
            raise HTTPException(404, "not found")
        vals = sc[1][key].reshape(-1)[loaded[1]["index"]]
        return Response(vals.astype(np.float32).tobytes(), media_type="application/octet-stream")

    # ----------------------------------------------------------------- steer
    @app.websocket("/api/steer")
    async def steer(ws: WebSocket):
        """Client sends {prompt|messages, system?, arms: [{label, interventions}], config}; server streams tokens per arm."""
        await ws.accept()
        loop = asyncio.get_running_loop()
        requests: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        async def reader():
            # A dedicated reader so "stop" arrives while a generation is streaming.
            try:
                while True:
                    msg = await ws.receive_json()
                    if msg.get("type") == "stop":
                        stop.set()
                    else:
                        await requests.put(msg)
            except WebSocketDisconnect:
                stop.set()
                await requests.put(None)

        reader_task = asyncio.create_task(reader())
        try:
            while True:
                req = await requests.get()
                if req is None:
                    return
                stop.clear()
                try:
                    lab_ = ready()
                except HTTPException as e:
                    await ws.send_json({"type": "error", "error": e.detail})
                    continue
                msgs = req.get("messages") or [{"role": "user", "content": req["prompt"]}]
                if req.get("system"):
                    msgs = [{"role": "system", "content": req["system"]}] + msgs
                rows = [[Intervention.from_dict(i) for i in arm.get("interventions", [])] for arm in req["arms"]]
                c = req.get("config", {})
                cfg = GenConfig(max_tokens=int(c.get("max_tokens", 200)), temperature=float(c.get("temperature", 0.7)),
                                top_p=float(c.get("top_p", 0.95)), seed=c.get("seed", 0))
                ids = lab_.chat_ids(msgs, thinking=bool(c.get("thinking", False)))
                queue: asyncio.Queue = asyncio.Queue()

                def run(lab_=lab_, ids=ids, rows=rows, cfg=cfg, queue=queue):
                    try:
                        for events in stream_rows(lab_, ids, rows, cfg):
                            loop.call_soon_threadsafe(queue.put_nowait, {"type": "tokens", "events": [asdict(e) for e in events]})
                            if stop.is_set():
                                break
                    except Exception as e:
                        loop.call_soon_threadsafe(queue.put_nowait, {"type": "error", "error": str(e)})
                    loop.call_soon_threadsafe(queue.put_nowait, {"type": "done"})

                threading.Thread(target=run, daemon=True).start()
                await ws.send_json({"type": "start", "deltas": [
                    [{"layer": iv.layer, "neuron": iv.neuron, "delta": lab_.raw_delta(iv) if iv.mode == "add" else iv.dose} for iv in row]
                    for row in rows]})
                while True:
                    msg = await queue.get()
                    await ws.send_json(msg)
                    if msg["type"] == "done":
                        break
        except WebSocketDisconnect:
            stop.set()
        finally:
            reader_task.cancel()

    return app
