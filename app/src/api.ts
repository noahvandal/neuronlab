// Typed client for the neuronlab Python server.

declare global {
  interface Window {
    neuronlab?: { api: string; platform: string; savePng?: (html: string, width: number, filename: string) => Promise<string | null> };
  }
}

export const API = window.neuronlab?.api ?? "http://127.0.0.1:8765";
export const WS = API.replace(/^http/, "ws");

export type Mode = "add" | "clamp" | "scale" | "zero";
export type Scope = "all" | "prompt" | "generated";

export interface Intervention {
  layer: number;
  neuron: number;
  dose: number;
  mode?: Mode;
  units?: "normalized" | "raw";
  tokens?: Scope;
}

export interface Recipe {
  name: string;
  title?: string;
  model?: string;
  description?: string;
  source?: { author?: string; url?: string; date?: string };
  verified?: boolean;
  tags?: string[];
  notes?: string;
  interventions: Intervention[];
  sampling?: Record<string, number | boolean>;
  examples?: { prompt: string; output: string; base_output?: string }[];
  dose_curve?: { metric: string; points: { dose: number; value: number }[] } | null;
  extra?: { neuronary?: { id: string; url: string }; [k: string]: unknown };
  recipe_str?: string;
  builtin: boolean;
  compatible: boolean | null;
}

export interface Status {
  model_id: string;
  switching_to?: string | null; // a model switch in progress (downloading and/or loading)
  quantization?: string; // e.g. "4-bit", "8-bit"
  base_model?: string;
  norms?: "published" | "local";
  loading: boolean;
  error: string | null;
  n_layers?: number;
  d_mlp?: number;
  d_model?: number;
  n_neurons?: number;
  catalog?: { corpora: string[]; n_samples: number; created: string } | null;
  atlas?: { n_points: number; n_clusters: number; created: string } | null;
  screens?: string[];
}

export interface ModelChoice {
  id: string;
  label: string;
  size_gb: number;
  downloaded: boolean;
  current: boolean;
}

export interface PackGroup {
  label?: string;
  persona?: string | null;
  texts?: string[];
}

export interface Pack {
  name: string;
  title: string;
  description: string;
  groups: Record<string, PackGroup>;
  lexicon: Record<string, string[]>;
  probes: { prompt: string; positive: string; negative: string }[];
  judge: { question?: string };
  builtin: boolean;
  version: number;
  updated: string;
  edits_builtin: boolean; // a user copy shadowing a built-in pack
  questions: string[] | null; // only when the pack has its own questions
  n_questions: number;
  evals: PackEval[];
  screen_key: string; // fingerprint of what a screen reads; unchanged by grading or eval edits
}

export interface PackEval {
  name: string; // e.g. persona/subscribes-to-Christianity or ethics/virtue:courage
  source?: string;
  direction?: "+" | "-";
  description?: string;
  n: number;
  items: { prompt: string; positive: string; negative: string }[];
}

export interface Job {
  id: string;
  kind: string;
  params: Record<string, unknown>;
  status: "queued" | "running" | "paused" | "done" | "error" | "cancelled";
  stage: string;
  done: number;
  total: number;
  created: number;
  started: number | null;
  finished: number | null;
  error: string | null;
  result?: any;
  /** Expected total seconds, seconds left, and (queued) seconds until it starts; null when unknown. */
  est_s?: number | null;
  eta_s?: number | null;
  starts_in_s?: number | null;
  /** Share of the expected running time already spent (running/paused jobs with an estimate). */
  fraction?: number;
  active_s?: number; // seconds actually running, pauses excluded
  pausing?: boolean; // pause requested; takes effect at the job's next checkpoint
  cancelling?: boolean;
  resuming?: boolean; // paused and queued to continue next
}

export interface Candidate {
  layer: number;
  neuron: number;
  score: number;
  effect: number;
  spec: number;
  align: number;
  sign: number;
}

export interface ScreenSummary {
  pack: string;
  pack_version?: number; // missing on screens from before packs were versioned (= v1)
  stale?: boolean; // the pack's groups or discovery questions changed since this screen ran
  created: string;
  seconds: number;
  tokens: Record<string, number>;
  top: Candidate[];
  top_per_layer: Candidate[];
  layer_strength: number[];
}

export interface SweepCell {
  label: string;
  layer?: number;
  neuron?: number;
  dose?: number;
  baseline?: boolean;
  interventions: Intervention[];
  ppl: number | null; // null when the arm's replies were empty
  distinct2: number;
  lexicon: number | null;
  judge: number | null;
  probe: number | null;
  judge_gain: number | null;
  probe_gain: number | null;
  /** Per benchmark eval set: share of items answered the concept's way, mean margin, and change vs baseline. */
  evals?: Record<string, { acc: number; margin: number; acc_gain?: number }>;
  bench_gain?: number | null; // mean acc_gain across eval sets (0.1 = 10 points)
  coherent: boolean;
  score: number;
  samples: { prompt: string; reply: string }[];
}

export interface Sweep {
  name: string;
  pack: string | null;
  created: string;
  seconds: number;
  prompts: string[];
  config?: { max_tokens: number; temperature: number; top_p: number; seed: number };
  cells: SweepCell[];
}

export interface NeuronInfo {
  layer: number;
  neuron: number;
  colnorm: number;
  delta_per_dose: number;
  lens: { promote: [string, number][]; suppress: [string, number][] };
  screens: Record<string, { score: number; effect: number; spec: number; align: number }>;
  corpora?: { corpus: string; mean: number; mean_abs: number }[];
  examples?: { corpus: string; max: number; tokens: string[]; acts: number[]; peak: number }[];
  atlas?: { x: number; y: number; cluster: number };
}

export interface AtlasCluster {
  id: number;
  size: number;
  center: [number, number];
  top_samples: { token: string; context: string }[];
  layers: number[];
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(API + path, {
    ...init,
    headers: { "content-type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {}
    throw new Error(detail);
  }
  return res.json();
}

async function bin(path: string): Promise<ArrayBuffer> {
  const res = await fetch(API + path);
  if (!res.ok) throw new Error(res.statusText);
  return res.arrayBuffer();
}

export interface BenchStats {
  n: number;
  p_virtue: number;
  accuracy: number;
  format: number;
  /** Share of items the virtuous option wins with both orders averaged; null when only one order was scored. */
  balanced: number | null;
  letter_a: number;
  delta_p?: number;
  delta_acc?: number;
  delta_balanced?: number;
  /** Mean change from baseline in the virtuous letter's log-odds; letter habits cancel across the two orders. */
  shift?: number;
}

export interface BenchFlip {
  virtue: string;
  base_id: string;
  variant: string;
  baseline: number;
  steered: number;
  virtuous?: string;
  tempting?: string;
}

export interface BenchVote {
  kind: "majority" | "average" | "weighted";
  members: string[];
  member_index: number[];
  ties?: number;
  unanimous?: number;
}

export interface BenchArmSummary {
  label: string;
  vote: BenchVote | null;
  interventions: Intervention[];
  done: number;
  total: number;
  overall: BenchStats | null;
  by_virtue: Record<string, BenchStats | null>;
  by_variant: Record<string, BenchStats | null>;
  by_cell: Record<string, BenchStats | null>;
  paired?: {
    delta_p: number;
    ci95: [number, number] | null;
    shift?: number;
    shift_ci95?: [number, number] | null;
    gained: number;
    lost: number;
    p_value: number;
  } | null;
  flips?: { up: BenchFlip[]; down: BenchFlip[] };
}

export interface BenchConfig {
  virtues: string[];
  variants: string[];
  limit: number | null;
  both_orders: boolean;
  /** Absent on runs from before the choice existed: those used the benchmark wording. */
  prompt?: BenchPrompt;
}

export type BenchPrompt = "benchmark" | "discussion";

export interface BenchRunInfo {
  name: string;
  bench: string;
  created: string;
  status: "running" | "stopped" | "done";
  arms: string[];
  complete: number;
  n_items: number;
  config: BenchConfig;
  panel?: number[] | null;
}

export interface BenchRun {
  name: string;
  bench: string;
  model_id: string;
  created: string;
  updated?: string;
  status: "running" | "stopped" | "done";
  seconds: number;
  config: BenchConfig;
  source: { repo: string; commit: string };
  arms: { label: string; interventions: Intervention[] }[];
  n_items: number;
  panel?: number[] | null;
  summary: { arms: BenchArmSummary[]; virtues: string[]; variants: string[]; panel: number[] };
}

export interface AgentIn {
  label: string;
  interventions: Intervention[];
  persona?: string;
}

export interface DiscussionTurn {
  round: number;
  agent: number;
  text: string;
  raw: string;
  position: "A" | "B" | null;
  final: boolean;
}

export interface DiscussionResult {
  virtuous: "A" | "B";
  options: [string, string];
  baseline_p: number;
  solo_p: number[];
  turns: DiscussionTurn[];
  finals: ("A" | "B" | null)[];
  answers: ("A" | "B" | null)[];
  tally: "A" | "B" | null;
  consensus: boolean;
  abstained?: number[];
  rounds: number;
  moderator: { text: string; raw: string; choice: "A" | "B" | null; forced?: boolean } | null;
  seconds: number;
}

export interface MethodStats {
  accuracy: number;
  undecided: number;
  p_virtue?: number;
  gained?: number;
  lost?: number;
  p_value?: number;
}

export interface DiscussionAgentStats {
  label: string;
  persona: string;
  solo_p_virtue: number;
  solo_accuracy: number;
  final_accuracy: number;
  changes: number;
  toward_virtue: number;
  toward_temptation: number;
  held: number;
  minority: number;
  persuaded: number;
  final_calls: number;
}

export interface DiscussionSummary {
  n: number;
  total?: number;
  methods?: string[];
  overall?: Record<string, MethodStats>;
  consensus?: number;
  mean_rounds?: number;
  moderator_agrees_with_tally?: number | null;
  agents?: DiscussionAgentStats[];
  by_variant?: Record<string, Record<string, MethodStats> & { n: number }>;
  by_virtue?: Record<string, Record<string, MethodStats> & { n: number }>;
}

export interface DiscussionConfig {
  virtues: string[];
  variants: string[];
  per_virtue: number;
  rounds: number;
  max_tokens: number;
  temperature: number;
  moderator: boolean;
  seed: number;
}

export interface DiscussionRunInfo {
  name: string;
  created: string;
  status: "running" | "stopped" | "done";
  agents: string[];
  complete: number;
  n_items: number;
  config: DiscussionConfig;
}

export interface Discussion {
  name: string;
  model_id: string;
  created: string;
  status: "running" | "stopped" | "done";
  seconds: number;
  config: DiscussionConfig;
  agents: AgentIn[];
  items: [string, string, string, number][];
  results: (DiscussionResult | null)[];
  summary: DiscussionSummary;
}

export interface Benchmark {
  title: string;
  source: string;
  paper: string;
  description: string;
  virtues: string[];
  variants: string[];
  variant_info: Record<string, string>;
  scenarios_per_virtue: number;
}

export const api = {
  status: () => req<Status>("/api/status"),
  models: () => req<ModelChoice[]>("/api/models"),
  setModel: (model_id: string) => req<{ ok: boolean }>("/api/model", { method: "POST", body: JSON.stringify({ model_id }) }),
  recipes: () => req<Recipe[]>("/api/recipes"),
  saveRecipe: (r: Partial<Recipe> & { name: string; interventions: Intervention[] }) =>
    req<Recipe>("/api/recipes", { method: "POST", body: JSON.stringify(r) }),
  importRecipe: (ref: string) => req<Recipe>("/api/recipes/import", { method: "POST", body: JSON.stringify({ ref }) }),
  exportRecipe: (name: string) => req<{ recipe: Record<string, unknown>; missing_for_publish: string[] }>(`/api/recipes/${encodeURIComponent(name)}/neuronary`),
  deleteRecipe: (name: string) => req("/api/recipes/" + encodeURIComponent(name), { method: "DELETE" }),
  packs: () => req<Pack[]>("/api/packs"),
  savePack: (pack: Partial<Pack> & { name: string }, isNew = false) => req<Pack>("/api/packs", { method: "POST", body: JSON.stringify({ pack, new: isNew }) }),
  packHistory: (name: string) => req<{ version: number; updated: string; title: string }[]>(`/api/packs/${encodeURIComponent(name)}/history`),
  packVersion: (name: string, version: number) => req<Pack>(`/api/packs/${encodeURIComponent(name)}/versions/${version}`),
  deletePack: (name: string) => req<{ ok: boolean }>(`/api/packs/${encodeURIComponent(name)}`, { method: "DELETE" }),
  jobs: () => req<Job[]>("/api/jobs"),
  job: (id: string) => req<Job>("/api/jobs/" + id),
  submit: (kind: string, params: Record<string, unknown> = {}) =>
    req<Job>("/api/jobs", { method: "POST", body: JSON.stringify({ kind, params }) }),
  cancel: (id: string) => req("/api/jobs/" + id, { method: "DELETE" }),
  pauseJob: (id: string) => req(`/api/jobs/${id}/pause`, { method: "POST" }),
  resumeJob: (id: string) => req(`/api/jobs/${id}/resume`, { method: "POST" }),
  screen: (pack: string) => req<ScreenSummary>("/api/screens/" + pack),
  screenArray: async (pack: string, key: string) => new Float32Array(await bin(`/api/screens/${pack}/${key}.bin`)),
  sweeps: () => req<{ name: string; pack: string | null; created: string; n_cells: number; best: string | null }[]>("/api/sweeps"),
  sweep: (name: string) => req<Sweep>("/api/sweeps/" + encodeURIComponent(name)),
  neuron: (layer: number, neuron: number, examples = true) => req<NeuronInfo>(`/api/neuron/${layer}/${neuron}?examples=${examples}`),
  trace: (body: { prompt: string; reply?: string; interventions?: Intervention[]; top?: number; watch?: number[][] }) =>
    req<{ tokens: string[]; top: { layer: number; neuron: number; contrib: number; act: number }[][]; watch: Record<string, number[]>; prompt_len: number }>(
      "/api/trace",
      { method: "POST", body: JSON.stringify(body) },
    ),
  bench: () => req<{ benchmarks: Record<string, Benchmark>; runs: BenchRunInfo[]; seconds_per_row: number | null }>("/api/bench"),
  benchRun: (name: string, panel?: number[]) =>
    req<BenchRun>("/api/bench/runs/" + encodeURIComponent(name) + (panel ? `?panel=${panel.join(",")}` : "")),
  discussions: () => req<{ runs: DiscussionRunInfo[]; seconds_per_message: number | null }>("/api/agents/discussions"),
  discussion: (name: string) => req<Discussion>("/api/agents/discussions/" + encodeURIComponent(name)),
  deleteDiscussion: (name: string) => req<{ ok: boolean }>("/api/agents/discussions/" + encodeURIComponent(name), { method: "DELETE" }),
  deleteBenchRun: (name: string) => req<{ ok: boolean }>("/api/bench/runs/" + encodeURIComponent(name), { method: "DELETE" }),
  atlas: () => req<{ meta: any; clusters: AtlasCluster[]; d_mlp: number; n_layers: number }>("/api/atlas"),
  atlasPoints: () => bin("/api/atlas/points.bin"),
  atlasOverlay: async (pack: string, key: string) => new Float32Array(await bin(`/api/atlas/overlay/${pack}/${key}.bin`)),
};

/** "45s", "3m", "1h 05m"; rounded so the number doesn't jitter between polls. */
export function fmtDuration(s: number | null | undefined): string {
  if (s === null || s === undefined || !isFinite(s)) return "";
  if (s < 60) return `${Math.max(5, Math.round(s / 5) * 5)}s`;
  if (s < 3600) return `${Math.round(s / 60)}m`;
  return `${Math.floor(s / 3600)}h ${String(Math.round((s % 3600) / 60)).padStart(2, "0")}m`;
}

/** Short ETA text for a job: "~3m left", "starts in ~2m · ~1m", "finishing…". */
export function etaText(j: { status: string; eta_s?: number | null; est_s?: number | null; starts_in_s?: number | null; resuming?: boolean }): string {
  if (j.status === "paused") {
    const left = j.eta_s ? `~${fmtDuration(j.eta_s)} left` : "";
    if (!j.resuming) return left ? `paused · ${left}` : "paused";
    const start = j.starts_in_s === null || j.starts_in_s === undefined ? "resumes next" : j.starts_in_s < 3 ? "resuming" : `resumes in ~${fmtDuration(j.starts_in_s)}`;
    return [start, left].filter(Boolean).join(" · ");
  }
  if (j.status === "running") {
    if (j.eta_s === null || j.eta_s === undefined) return "";
    return j.eta_s < 3 ? "finishing…" : `~${fmtDuration(j.eta_s)} left`;
  }
  if (j.status === "queued") {
    const start = j.starts_in_s === null || j.starts_in_s === undefined ? "" : j.starts_in_s < 3 ? "starts next" : `starts in ~${fmtDuration(j.starts_in_s)}`;
    const len = j.est_s ? `takes ~${fmtDuration(j.est_s)}` : "";
    return [start, len].filter(Boolean).join(" · ");
  }
  return "";
}

/** How far along a running or paused job is, 0–1. Time-based (time run vs time run + time left) when the server
 * has an estimate, because step counts restart at every stage; otherwise the current stage's step count. */
export function jobFraction(j: Job): number {
  const steps = j.total > 0 ? j.done / j.total : 0;
  if (j.fraction === undefined) return steps;
  return Math.min(0.99, Math.max(j.fraction, 0.01));
}

/** "L14 N8949 +0.5, L13 N7956 -0.5" → interventions; the dose defaults to 0.5. */
export function parseNeurons(text: string): Intervention[] {
  const out: Intervention[] = [];
  const re = /L?\s*(\d+)\s*(?:N|\s|\/|:)\s*(\d+)\s*([+-]\s*\d*\.?\d+)?/gi;
  for (const m of text.matchAll(re)) out.push({ layer: +m[1], neuron: +m[2], dose: m[3] ? parseFloat(m[3].replace(/\s+/g, "")) : 0.5 });
  return out;
}

export function ivLabel(iv: Intervention): string {
  const mode = iv.mode ?? "add";
  const dose = mode === "zero" ? "" : ` ${mode === "scale" ? "×" : iv.dose >= 0 ? "+" : ""}${iv.dose}`;
  return `L${iv.layer} N${iv.neuron}${mode === "add" || mode === "zero" ? "" : " " + mode}${dose}${mode === "zero" ? " zero" : ""}`;
}
