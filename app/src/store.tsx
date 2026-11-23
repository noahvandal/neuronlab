// App-wide state: navigation, server status, recipes, and the Steer bench (shared so other views can send neurons to it).
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api, type Intervention, type Job, type Recipe, type Status } from "./api";

export type View = "steer" | "recipes" | "discover" | "sweeps" | "bench" | "neuron" | "atlas" | "trace" | "jobs" | "agents";

export interface Arm {
  id: string;
  label: string;
  interventions: Intervention[];
  output: string;
  running: boolean;
}

let armSeq = 0;
export const newArm = (label: string, interventions: Intervention[] = []): Arm => ({
  id: `arm-${++armSeq}`,
  label,
  interventions,
  output: "",
  running: false,
});

interface Store {
  view: View;
  go: (v: View) => void;
  status: Status | null;
  recipes: Recipe[];
  reloadRecipes: () => Promise<void>;
  jobs: Job[];
  refreshJobs: () => Promise<void>;
  arms: Arm[];
  setArms: React.Dispatch<React.SetStateAction<Arm[]>>;
  sendToSteer: (label: string, interventions: Intervention[]) => void;
  neuronFocus: { layer: number; neuron: number } | null;
  inspect: (layer: number, neuron: number) => void;
  sweepFocus: string | null;
  openSweep: (name: string) => void;
}

const Ctx = createContext<Store | null>(null);

export function StoreProvider({ children }: { children: ReactNode }) {
  const [view, setView] = useState<View>(() => (window.location.hash.slice(1) as View) || "steer");
  const [status, setStatus] = useState<Status | null>(null);
  const [recipes, setRecipes] = useState<Recipe[]>([]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [arms, setArms] = useState<Arm[]>([newArm("Baseline"), newArm("Steered")]);
  const [neuronFocus, setNeuronFocus] = useState<{ layer: number; neuron: number } | null>(null);
  const [sweepFocus, setSweepFocus] = useState<string | null>(null);
  const prevDone = useRef(new Set<string>());

  const reloadRecipes = useCallback(async () => setRecipes(await api.recipes()), []);
  const refreshJobs = useCallback(async () => {
    try {
      setJobs(await api.jobs());
    } catch {}
  }, []);

  // Poll status until the model is loaded, then keep it (and jobs) fresh.
  useEffect(() => {
    let alive = true;
    const tick = async () => {
      try {
        const s = await api.status();
        if (alive) setStatus(s);
      } catch {
        if (alive) setStatus(null);
      }
      await refreshJobs();
    };
    tick();
    const id = setInterval(tick, 1500);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, [refreshJobs]);

  useEffect(() => {
    if (status && !status.loading) reloadRecipes();
  }, [status?.loading, reloadRecipes]);

  // First run: preload the replication target so Steer is one click away from lyra's result.
  const seeded = useRef(false);
  useEffect(() => {
    if (seeded.current || !recipes.length) return;
    seeded.current = true;
    const lyra = recipes.find((r) => r.name === "lyra-evil-qwen" && r.compatible);
    if (lyra) setArms((prev) => prev.map((a, i) => (i === 1 && !a.interventions.length ? { ...a, label: lyra.title ?? lyra.name, interventions: lyra.interventions.map((iv) => ({ ...iv })) } : a)));
  }, [recipes]);

  // When a job finishes, refresh status-derived data once.
  useEffect(() => {
    const finished = jobs.filter((j) => j.status === "done" && !prevDone.current.has(j.id));
    finished.forEach((j) => prevDone.current.add(j.id));
    if (finished.length) api.status().then(setStatus).catch(() => {});
  }, [jobs]);

  const sendToSteer = useCallback((label: string, interventions: Intervention[]) => {
    setArms((prev) => {
      const baseline = prev.find((a) => a.interventions.length === 0) ?? newArm("Baseline");
      const steered = prev.filter((a) => a !== baseline);
      return [baseline, ...steered.slice(0, 2), newArm(label, interventions.map((iv) => ({ ...iv })))];
    });
    setView("steer");
  }, []);

  const value = useMemo<Store>(
    () => ({
      view,
      go: setView,
      status,
      recipes,
      reloadRecipes,
      jobs,
      refreshJobs,
      arms,
      setArms,
      sendToSteer,
      neuronFocus,
      inspect: (layer, neuron) => {
        setNeuronFocus({ layer, neuron });
        setView("neuron");
      },
      sweepFocus,
      openSweep: (name) => {
        setSweepFocus(name);
        setView("sweeps");
      },
    }),
    [view, status, recipes, reloadRecipes, jobs, refreshJobs, arms, sendToSteer, neuronFocus, sweepFocus],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useStore(): Store {
  const s = useContext(Ctx);
  if (!s) throw new Error("useStore outside provider");
  return s;
}

/** Submit a job and resolve when it completes (polling). */
export async function runJob(kind: string, params: Record<string, unknown>, onUpdate?: (j: Job) => void): Promise<Job> {
  let job = await api.submit(kind, params);
  // A paused job is still on its way: keep waiting until it is resumed and finishes, or is cancelled.
  while (job.status === "queued" || job.status === "running" || job.status === "paused") {
    await new Promise((r) => setTimeout(r, 800));
    job = await api.job(job.id);
    onUpdate?.(job);
  }
  if (job.status === "error") throw new Error(job.error ?? "job failed");
  if (job.status === "cancelled") throw new Error(`${kind} was cancelled`);
  return job;
}
