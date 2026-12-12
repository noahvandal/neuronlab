"""The atlas: a 2-D map of neurons, laid out by how they behave.

Each neuron's fingerprint is its activation at the catalog's sampled token
positions. Fingerprints are z-scored per neuron, so neurons that fire on the
same kinds of tokens land near each other regardless of scale. Then:

    PCA    via the small samples x samples covariance (cheap, exact, instant 2-D view)
    UMAP   on the top PCA components, for the map
    HDBSCAN on the UMAP layout, for clusters (-1 = unclustered)

Clusters are described by the sampled tokens their members fire on most.
"""

from __future__ import annotations

import json
import time

try:
    import mlx.core as mx
except ImportError:  # the torch backend on Linux has no MLX; this module's MLX paths are then unused
    mx = None
import numpy as np

from ..engine import Lab

N_COMPONENTS = 32


def _standardized_chunks(fp: np.ndarray, chunk: int = 32768):
    """Yield (start, z-scored fingerprint columns as float32 [S, chunk])."""
    for start in range(0, fp.shape[1], chunk):
        x = mx.array(fp[:, start : start + chunk]).astype(mx.float32)
        x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-4)
        yield start, x


def pca(fp: np.ndarray, k: int = N_COMPONENTS) -> tuple[np.ndarray, np.ndarray]:
    """Project every neuron onto the top-k principal components. Returns (coords [N, k], explained ratio [k])."""
    s = fp.shape[0]
    cov = mx.zeros((s, s), dtype=mx.float32)
    for _, x in _standardized_chunks(fp):
        cov = cov + x @ x.T
        mx.eval(cov)
    evals, evecs = np.linalg.eigh(np.array(cov))
    top = np.argsort(evals)[::-1][:k]
    u = mx.array(evecs[:, top].astype(np.float32))  # [S, k]
    coords = np.zeros((fp.shape[1], k), dtype=np.float32)
    for start, x in _standardized_chunks(fp):
        coords[start : start + x.shape[1]] = np.array(u.T @ x).T
    return coords, (evals[top] / evals.sum()).astype(np.float32)


def build_atlas(lab: Lab, layers: list[int] | None = None, n_neighbors: int = 15, min_cluster_size: int = 150, progress=None) -> dict:
    if getattr(lab, "backend", "mlx") != "mlx":
        raise NotImplementedError("the atlas is MLX-only for now (NEURONLAB_BACKEND=mlx)")
    import hdbscan
    import umap

    t0 = time.time()
    cat_dir = lab.artifact("catalog")
    fp = np.load(cat_dir / "fingerprints.npy", mmap_mode="r")
    samples = json.loads((cat_dir / "samples.json").read_text())
    d_mlp = lab.d_mlp
    layers = layers if layers is not None else list(range(lab.n_layers))
    cols = np.concatenate([np.arange(l * d_mlp, (l + 1) * d_mlp) for l in layers])
    # Dead neurons (never vary on the samples) carry no information about behaviour.
    # Column std in chunks keeps peak memory near the float16 fingerprint size.
    live = np.zeros(len(cols), dtype=bool)
    for s in range(0, len(cols), 32768):
        live[s : s + 32768] = np.asarray(fp[:, cols[s : s + 32768]], dtype=np.float32).std(axis=0) > 1e-3
    cols = cols[live]
    fp = np.ascontiguousarray(fp[:, cols])

    if progress:
        progress("PCA", 0, 1)
    coords, explained = pca(fp)
    if progress:
        progress(f"UMAP on {len(cols):,} neurons", 0, 1)
    # No random_state: it forces single-threaded UMAP, which is very slow at ~300K points.
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=0.05, metric="euclidean", low_memory=True, n_jobs=-1, verbose=False)
    xy = reducer.fit_transform(coords).astype(np.float32)
    if progress:
        progress("HDBSCAN", 0, 1)
    # "leaf" keeps fine-grained groups; the default merges a dense map into one giant cluster.
    labels = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=10, cluster_selection_method="leaf").fit_predict(xy).astype(np.int32)

    # Describe each cluster by the sample tokens its members fire on most.
    clusters = []
    for c in sorted(set(labels.tolist()) - {-1}):
        members = np.where(labels == c)[0]
        sub = fp[:, members].astype(np.float32)
        z = (sub - sub.mean(axis=0)) / (sub.std(axis=0) + 1e-4)
        top = np.argsort(-z.mean(axis=1))[:8]
        layer_hist = np.bincount(cols[members] // d_mlp, minlength=lab.n_layers)
        clusters.append({
            "id": int(c),
            "size": int(len(members)),
            "center": [float(xy[members, 0].mean()), float(xy[members, 1].mean())],
            "top_samples": [{"token": samples[i]["token"], "context": samples[i]["context"]} for i in top],
            "layers": layer_hist.tolist(),
        })

    out = lab.artifact("atlas")
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "atlas.npz", index=cols.astype(np.int32), umap=xy, pca=coords[:, :2], labels=labels)
    meta = {
        "model_id": lab.model_id,
        "model": lab.run_meta(),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.time() - t0, 1),
        "layers": layers,
        "n_points": int(len(cols)),
        "n_clusters": len(clusters),
        "pca_explained": explained.tolist(),
        "params": {"n_neighbors": n_neighbors, "min_cluster_size": min_cluster_size},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "clusters.json").write_text(json.dumps(clusters, indent=2))
    return meta


def load_atlas(lab: Lab) -> tuple[dict, dict[str, np.ndarray], list[dict]] | None:
    out = lab.artifact("atlas")
    if not (out / "meta.json").exists():
        return None
    z = dict(np.load(out / "atlas.npz"))
    return json.loads((out / "meta.json").read_text()), z, json.loads((out / "clusters.json").read_text())
