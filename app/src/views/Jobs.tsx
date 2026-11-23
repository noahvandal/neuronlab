import { api, etaText, jobFraction, type Job } from "../api";
import { useStore } from "../store";

const fmtTime = (s: number | null) => (s ? new Date(s * 1000).toLocaleTimeString() : "");
const fmtClock = (s: number) => new Date(s * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });

export default function Jobs() {
  const { jobs, refreshJobs, openSweep } = useStore();
  return (
    <div className="col" style={{ gap: 16 }}>
      <div className="view-head">
        <div>
          <h1>Jobs</h1>
          <p>
            Screens, sweeps, catalogs and atlases run one at a time in the background; steering keeps working while they run. <b>Pause</b> parks a running job
            and starts the next one in the queue; <b>Resume</b> continues it from where it stopped as soon as the model is free.
          </p>
        </div>
      </div>
      {!jobs.length && <div className="empty">No jobs yet.</div>}
      {jobs.map((j) => (
        <div key={j.id} className="panel col">
          <div className="row">
            <h2>{j.kind}</h2>
            <span className="mono faint small">{JSON.stringify(j.params).slice(0, 90)}</span>
            <span className="spacer" />
            {etaText(j) && <span className="small muted">{etaText(j)}{j.status === "running" && j.eta_s ? ` · done ~${fmtClock(Date.now() / 1000 + j.eta_s)}` : ""}</span>}
            <span className={"tag " + (j.status === "done" ? "good" : j.status === "error" ? "bad" : j.status === "running" ? "accent" : j.status === "paused" ? "warn" : "")}>{j.status}</span>
            <span className="faint small">
              {fmtTime(j.started ?? j.created)}
              {j.finished && j.started ? ` · ${Math.round(j.active_s ?? j.finished - j.started)}s` : ""}
            </span>
            <JobControls j={j} onChange={refreshJobs} />
            {j.status === "done" && j.kind === "sweep" && (
              <button
                className="btn sm"
                onClick={async () => {
                  const full = await api.job(j.id);
                  openSweep(full.result.name);
                }}
              >
                Open
              </button>
            )}
          </div>
          {(j.status === "running" || j.status === "paused") && (
            <>
              <div className="row small muted">
                <span>
                  {j.stage} {j.total > 1 ? `${j.done}/${j.total}` : ""}
                  {j.pausing ? " · pausing at the next checkpoint…" : j.cancelling ? " · cancelling…" : ""}
                </span>
                <span className="spacer" />
                <span className="mono">{Math.round(100 * jobFraction(j))}%</span>
              </div>
              <div className={"progress" + (j.status === "paused" ? " paused" : "")}>
                <div style={{ width: `${100 * jobFraction(j)}%` }} />
              </div>
            </>
          )}
          {j.error && <div className="error">{j.error}</div>}
        </div>
      ))}
    </div>
  );
}

export function JobControls({ j, onChange }: { j: Job; onChange: () => void }) {
  const act = (f: (id: string) => Promise<unknown>) => () => f(j.id).then(onChange, (e) => alert((e as Error).message));
  return (
    <>
      {j.status === "running" && !j.cancelling && (
        <button className="btn ghost sm" disabled={j.pausing} title="Stop at the next checkpoint and let the next queued job run" onClick={act(api.pauseJob)}>
          {j.pausing ? "Pausing…" : "Pause"}
        </button>
      )}
      {j.status === "paused" && !j.cancelling && (
        <button className="btn sm" disabled={j.resuming} title="Continue from where it stopped, next in line" onClick={act(api.resumeJob)}>
          {j.resuming ? "Resuming…" : "Resume"}
        </button>
      )}
      {(j.status === "queued" || j.status === "running" || j.status === "paused") && (
        <button className="btn ghost sm danger" disabled={j.cancelling} onClick={act(api.cancel)}>
          {j.cancelling ? "Cancelling…" : "Cancel"}
        </button>
      )}
    </>
  );
}
