import { useEffect, useMemo, useRef, useState } from "react";
import createScatterplot from "regl-scatterplot";
import { api, type AtlasCluster, type Job } from "../api";
import { runJob, useStore } from "../store";
import { cssVar, hexToRgb, useTheme } from "../theme";

// Nord frost and aurora hues, readable on both the light and dark canvas.
const PALETTE = ["#5e81ac", "#d08770", "#a3be8c", "#b48ead", "#88c0d0", "#ebcb8b", "#bf616a", "#8fbcbb", "#81a1c1", "#c9826b", "#97b48a", "#a58fb0", "#6f9fb8", "#d6b56f"];

function gradient(n: number, stops: [number, number, number][]): string[] {
  const out: string[] = [];
  for (let i = 0; i < n; i++) {
    const t = (i / (n - 1)) * (stops.length - 1);
    const k = Math.min(stops.length - 2, Math.floor(t));
    const f = t - k;
    const c = stops[k].map((v, j) => Math.round(v + (stops[k + 1][j] - v) * f));
    out.push(`rgb(${c[0]},${c[1]},${c[2]})`);
  }
  return out;
}
const LAYER_COLORS = gradient(64, [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]]);

interface Points {
  n: number;
  umap: Float32Array;
  pca: Float32Array;
  labels: Int32Array;
  index: Int32Array;
}

export default function Atlas() {
  const { status, inspect, sendToSteer } = useStore();
  const { theme } = useTheme();
  const [points, setPoints] = useState<Points | null>(null);
  const [clusters, setClusters] = useState<AtlasCluster[]>([]);
  const [dMlp, setDMlp] = useState(9216);
  const [colorBy, setColorBy] = useState<string>("cluster");
  const [proj, setProj] = useState<"umap" | "pca">("umap");
  const [overlay, setOverlay] = useState<Float32Array | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const [picked, setPicked] = useState<number | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [docScale, setDocScale] = useState(1);
  const [error, setError] = useState<string | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const plotRef = useRef<ReturnType<typeof createScatterplot> | null>(null);

  const hasAtlas = !!status?.atlas;
  const hasCatalog = !!status?.catalog;

  useEffect(() => {
    if (!hasAtlas) return;
    (async () => {
      const a = await api.atlas();
      setClusters([...a.clusters].sort((x, y) => y.size - x.size));
      setDMlp(a.d_mlp);
      const buf = await api.atlasPoints();
      const n = a.meta.n_points;
      setPoints({
        n,
        umap: new Float32Array(buf, 0, 2 * n),
        pca: new Float32Array(buf, 8 * n, 2 * n),
        labels: new Int32Array(buf, 16 * n, n),
        index: new Int32Array(buf, 20 * n, n),
      });
    })().catch((e) => setError(e.message));
  }, [hasAtlas, status?.atlas?.created]);

  useEffect(() => {
    setOverlay(null);
    if (colorBy.startsWith("screen:")) {
      api.atlasOverlay(colorBy.slice(7), "score").then(setOverlay).catch((e) => setError(e.message));
    }
  }, [colorBy, status?.atlas?.created]);

  // Normalized coordinates for the current projection.
  const coords = useMemo(() => {
    if (!points) return null;
    const src = proj === "umap" ? points.umap : points.pca;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let i = 0; i < points.n; i++) {
      const x = src[2 * i], y = src[2 * i + 1];
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
    const s = 1.9 / Math.max(x1 - x0, y1 - y0);
    const x = new Float32Array(points.n), y = new Float32Array(points.n);
    for (let i = 0; i < points.n; i++) {
      x[i] = (src[2 * i] - (x0 + x1) / 2) * s;
      y[i] = (src[2 * i + 1] - (y0 + y1) / 2) * s;
    }
    return { x, y };
  }, [points, proj]);

  useEffect(() => {
    if (!canvasRef.current || !points || plotRef.current) return;
    const { width, height } = canvasRef.current.getBoundingClientRect();
    const plot = createScatterplot({
      canvas: canvasRef.current,
      width,
      height,
      pointSize: 2,
      performanceMode: points.n > 200000,
      backgroundColor: cssVar("--canvas"),
      pointColorActive: cssVar("--text"),
      lassoColor: cssVar("--accent"),
    } as any);
    plot.subscribe("pointOver", (i: number) => setHover(i));
    plot.subscribe("pointOut", () => setHover(null));
    plot.subscribe("select", ({ points: sel }: { points: number[] }) => setPicked(sel.length ? sel[0] : null));
    plot.subscribe("deselect", () => setPicked(null));
    plotRef.current = plot;
    const ro = new ResizeObserver(() => {
      const r = canvasRef.current!.getBoundingClientRect();
      plot.set({ width: r.width, height: r.height } as any);
    });
    ro.observe(canvasRef.current);
    return () => {
      ro.disconnect();
      plot.destroy();
      plotRef.current = null;
    };
  }, [points]);

  useEffect(() => {
    const plot = plotRef.current;
    if (!plot || !points || !coords) return;
    plot.set({ backgroundColor: cssVar("--canvas"), pointColorActive: cssVar("--text"), lassoColor: cssVar("--accent") } as any);
    let z: Float32Array | Int32Array;
    let colors: string[];
    if (colorBy === "cluster") {
      const maxC = Math.max(0, ...clusters.map((c) => c.id));
      colors = [cssVar("--line-2"), ...Array.from({ length: maxC + 1 }, (_, i) => PALETTE[i % PALETTE.length])];
      z = new Int32Array(points.n);
      for (let i = 0; i < points.n; i++) z[i] = points.labels[i] + 1;
    } else if (colorBy === "layer") {
      colors = LAYER_COLORS;
      const nL = status?.n_layers ?? 32;
      z = new Float32Array(points.n);
      for (let i = 0; i < points.n; i++) z[i] = Math.floor(points.index[i] / dMlp) / (nL - 1);
    } else {
      if (!overlay) return;
      const lo = hexToRgb(cssVar("--line"));
      colors = gradient(64, [lo, lo, hexToRgb(cssVar("--pos")), hexToRgb(cssVar("--pos"))]);
      const sorted = Float32Array.from(overlay).sort();
      const hi = sorted[Math.floor(sorted.length * 0.999)] || 1;
      z = new Float32Array(points.n);
      for (let i = 0; i < points.n; i++) z[i] = Math.max(0, Math.min(1, overlay[i] / hi));
    }
    plot.set({ colorBy: "valueA", pointColor: colors } as any);
    plot.draw({ x: Array.from(coords.x), y: Array.from(coords.y), valueA: Array.from(z) } as any, { zDataType: colorBy === "cluster" ? "categorical" : "continuous" } as any);
  }, [coords, colorBy, overlay, clusters, points, dMlp, status?.n_layers, theme]);

  const neuronAt = (i: number | null) => (i === null || !points ? null : { layer: Math.floor(points.index[i] / dMlp), neuron: points.index[i] % dMlp, cluster: points.labels[i] });
  const hov = neuronAt(hover);
  const pick = neuronAt(picked);
  const pickCluster = pick ? clusters.find((c) => c.id === pick.cluster) : undefined;

  const build = async (kind: "catalog" | "atlas") => {
    setError(null);
    try {
      const params = kind === "catalog" && docScale !== 1 ? { corpora: { web: Math.round(400 * docScale), stories: Math.round(200 * docScale), chat: Math.round(300 * docScale), emotion: Math.round(400 * docScale) } } : {};
      await runJob(kind, params, setJob);
    } catch (e) {
      setError((e as Error).message);
    }
    setJob(null);
  };

  const zoomCluster = (id: number) => {
    if (!points || !plotRef.current) return;
    const idx: number[] = [];
    for (let i = 0; i < points.n; i++) if (points.labels[i] === id) idx.push(i);
    plotRef.current.zoomToPoints(idx, { transition: true, padding: 0.4 } as any);
  };

  return (
    <div className="col" style={{ gap: 12 }}>
      <div className="view-head">
        <div>
          <h1>Atlas</h1>
          <p>
            Every neuron as a point. Neurons that fire on the same sampled tokens sit together (UMAP over their activation fingerprints); colors are HDBSCAN clusters,
            layers, or a concept screen's score. Hover to identify, click to inspect, scroll to zoom.
          </p>
        </div>
        <div className="row">
          {job && (
            <div className="col" style={{ width: 240, gap: 4 }}>
              <span className="small muted">
                {job.kind}: {job.stage} {job.total ? `${job.done}/${job.total}` : ""}
              </span>
              <div className="progress">
                <div style={{ width: `${job.total ? (100 * job.done) / job.total : 5}%` }} />
              </div>
            </div>
          )}
          <label className="row small muted">
            catalog size
            <select value={docScale} onChange={(e) => setDocScale(+e.target.value)}>
              <option value={0.25}>quick (¼)</option>
              <option value={1}>default</option>
              <option value={2}>large (2×)</option>
            </select>
          </label>
          <button className="btn" disabled={!!job} onClick={() => build("catalog")}>
            {hasCatalog ? "Rebuild catalog" : "Build catalog"}
          </button>
          <button className="btn primary" disabled={!!job || !hasCatalog} onClick={() => build("atlas")}>
            {hasAtlas ? "Rebuild atlas" : "Build atlas"}
          </button>
        </div>
      </div>
      {error && <div className="error">{error}</div>}
      {!hasAtlas ? (
        <div className="empty">
          {hasCatalog
            ? "Catalog ready. Build the atlas to lay out every neuron (PCA → UMAP → HDBSCAN, a few minutes)."
            : "First build the catalog: one pass over web text, stories, chats and emotional sentences that records where every neuron fires."}
        </div>
      ) : (
        <div className="atlas">
          <div className="atlas-canvas">
            <canvas ref={canvasRef} />
            <div className="atlas-legend">
              <select value={colorBy} onChange={(e) => setColorBy(e.target.value)}>
                <option value="cluster">color: cluster</option>
                <option value="layer">color: layer</option>
                {(status?.screens ?? []).map((p) => (
                  <option key={p} value={`screen:${p}`}>
                    color: {p} score
                  </option>
                ))}
              </select>
              <select value={proj} onChange={(e) => setProj(e.target.value as "umap" | "pca")}>
                <option value="umap">UMAP</option>
                <option value="pca">PCA</option>
              </select>
              {hov && (
                <span className="chip">
                  L{hov.layer} N{hov.neuron} {hov.cluster >= 0 ? `· cluster ${hov.cluster}` : ""}
                </span>
              )}
            </div>
          </div>
          <div className="atlas-side">
            {pick && (
              <div className="panel col">
                <div className="row">
                  <h2 className="mono">
                    L{pick.layer} N{pick.neuron}
                  </h2>
                  <span className="spacer" />
                  <button className="btn sm" onClick={() => inspect(pick.layer, pick.neuron)}>
                    Inspect
                  </button>
                  <button className="btn sm" onClick={() => sendToSteer(`L${pick.layer} N${pick.neuron}`, [{ layer: pick.layer, neuron: pick.neuron, dose: 1 }])}>
                    Steer
                  </button>
                </div>
                {pickCluster && <ClusterCard c={pickCluster} onZoom={() => zoomCluster(pickCluster.id)} />}
              </div>
            )}
            <div className="panel col">
              <h3>
                {clusters.length} clusters · {points?.n.toLocaleString()} neurons
              </h3>
              {clusters.slice(0, 60).map((c) => (
                <ClusterCard key={c.id} c={c} onZoom={() => zoomCluster(c.id)} />
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function ClusterCard({ c, onZoom }: { c: AtlasCluster; onZoom: () => void }) {
  const peak = c.layers.indexOf(Math.max(...c.layers));
  return (
    <div style={{ borderTop: "1px solid var(--line)", paddingTop: 8 }} className="col">
      <div className="row">
        <span className="tag" style={{ borderColor: PALETTE[c.id % PALETTE.length], color: PALETTE[c.id % PALETTE.length] }}>
          #{c.id}
        </span>
        <span className="small muted">
          {c.size} neurons · mostly L{peak}
        </span>
        <span className="spacer" />
        <button className="btn ghost sm" onClick={onZoom}>
          zoom
        </button>
      </div>
      <div className="small" style={{ lineHeight: 1.7 }}>
        {c.top_samples.slice(0, 5).map((s, i) => (
          <div key={i} className="mono" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
            <span className="faint">…{s.context.slice(-28)}</span>
            <span style={{ background: "color-mix(in srgb, var(--pos) 30%, transparent)", borderRadius: 3 }}>{s.token}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
