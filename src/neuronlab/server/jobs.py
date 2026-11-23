"""Background jobs (screen, sweep, catalog, atlas, calibrate) run one at a time.

There is one model, so one job holds the "active slot" at a time; each job runs on its own thread. Jobs report
progress through ``progress(stage, done, total)``, which is also their checkpoint: it is always called outside the
model lock, so a job can safely stop there.

* **Cancel** a queued job and it never starts; cancel a running or paused one and it stops at its next checkpoint.
* **Pause** a running job and it parks its thread at the next checkpoint (keeping its work so far in memory) and
  frees the slot, so the next queued job starts. **Resume** puts it at the front of the queue; it continues from
  where it stopped as soon as the slot is free.

Each job kind can say how big a job is (``size(params)``, in work units with a roughly constant cost). Finished jobs
record seconds per unit in ``~/.neuronlab/job_times.json``, so estimates sharpen with use; until then a built-in
starting rate is used. A running job's estimate is the larger of "expected total minus elapsed" and the live rate of
its current step, so it never promises less than the step in front of it still needs. Paused time is not counted.
"""

from __future__ import annotations

import json
import statistics
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


class JobCancelled(Exception):
    """Raised at a job's checkpoint when it has been cancelled."""


@dataclass
class Job:
    kind: str
    params: dict
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    status: str = "queued"  # queued | running | paused | done | error | cancelled
    stage: str = ""
    stage_started: float | None = None
    size: float | None = None
    done: int = 0
    total: int = 0
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    paused_at: float | None = None
    paused_s: float = 0.0  # total time spent paused
    result: dict | None = None
    error: str | None = None
    # Control flags, set from request threads and read at the job's checkpoints.
    want_pause: bool = field(default=False, repr=False)
    want_cancel: bool = field(default=False, repr=False)
    resuming: bool = field(default=False, repr=False)  # paused, and queued to continue
    _wake: threading.Event = field(default_factory=threading.Event, repr=False)

    def active_seconds(self, now: float) -> float:
        """Time spent actually running (excludes queueing and pauses)."""
        if not self.started:
            return 0.0
        end = self.finished or (self.paused_at if self.status == "paused" else None) or now
        return max(0.0, end - self.started - self.paused_s)

    def to_dict(self, eta: dict | None = None) -> dict:
        return {
            **(eta or {}),
            "id": self.id, "kind": self.kind, "params": self.params, "status": self.status,
            "stage": self.stage, "done": self.done, "total": self.total,
            "created": self.created, "started": self.started, "finished": self.finished,
            "active_s": round(self.active_seconds(time.time()), 1),
            "pausing": self.want_pause and self.status == "running",
            "cancelling": self.want_cancel and self.status in ("running", "paused"),
            "resuming": self.resuming and self.status == "paused",
            "error": self.error, "has_result": self.result is not None,
        }


class JobRunner:
    def __init__(self, times_path: Path | None = None) -> None:
        self.jobs: dict[str, Job] = {}
        self._handlers: dict[str, Callable] = {}
        self._sizes: dict[str, tuple[Callable, float]] = {}
        self._cv = threading.Condition()
        self._pending: list[Job] = []  # run order: new jobs, and paused jobs asked to resume
        self._active: Job | None = None
        self._times_path = times_path
        self._times: dict[str, list[list[float]]] = {}
        if times_path and times_path.exists():
            try:
                self._times = json.loads(times_path.read_text())
            except ValueError:
                self._times = {}
        threading.Thread(target=self._schedule, daemon=True).start()

    def register(self, kind: str, handler: Callable, size: Callable | None = None, rate: float = 0.0) -> None:
        """``handler(params, progress) -> result dict``. ``size(params)`` is the job's work units and ``rate`` the
        starting guess of seconds per unit, both optional (no estimate without them)."""
        self._handlers[kind] = handler
        if size:
            self._sizes[kind] = (size, rate)

    # ------------------------------------------------------------ estimates
    def _rate(self, kind: str) -> float | None:
        seen = self._times.get(kind) or []
        if seen:
            return statistics.median(sec / max(units, 1e-9) for units, sec in seen[-12:])
        return self._sizes[kind][1] if kind in self._sizes else None

    def _expected(self, job: Job) -> float | None:
        rate = self._rate(job.kind)
        return job.size * rate if job.size is not None and rate else None

    def _remaining(self, job: Job, now: float) -> float | None:
        if job.status == "queued":
            return self._expected(job)
        if job.status not in ("running", "paused"):
            return 0.0
        at = job.paused_at if job.status == "paused" and job.paused_at else now
        exp = self._expected(job)
        left = exp - job.active_seconds(now) if exp is not None else None
        if job.total > 1 and job.done > 0 and job.stage_started:
            step = (at - job.stage_started) / job.done * (job.total - job.done)
            left = max(left, step) if left is not None else step
        return max(left, 0.0) if left is not None else None

    def estimates(self) -> dict[str, dict]:
        """Per job: expected total seconds, seconds left, the fraction done, and (queued) seconds until it starts."""
        now = time.time()
        out: dict[str, dict] = {}
        with self._cv:
            order = ([self._active] if self._active else []) + list(self._pending)
        for job in self.jobs.values():
            left = self._remaining(job, now)
            eta: dict = {"est_s": self._expected(job), "eta_s": left}
            if job.status in ("running", "paused") and left is not None:
                ran = job.active_seconds(now)
                eta["fraction"] = ran / (ran + left) if ran + left > 0 else 0.0
            out[job.id] = eta
        ahead, unknown = 0.0, False
        for job in order:
            left = out[job.id]["eta_s"]
            if job.status == "queued" or job.resuming:
                out[job.id]["starts_in_s"] = None if unknown else ahead
            if left is None:
                unknown = True
            else:
                ahead += left
        return out

    def _record(self, job: Job) -> None:
        if job.size is None or not job.started or not job.finished or not self._times_path:
            return
        self._times.setdefault(job.kind, []).append([job.size, round(job.active_seconds(job.finished), 2)])
        self._times[job.kind] = self._times[job.kind][-30:]
        try:
            self._times_path.write_text(json.dumps(self._times))
        except OSError:
            pass

    # ------------------------------------------------------------ control
    def submit(self, kind: str, params: dict) -> Job:
        if kind not in self._handlers:
            raise KeyError(f"unknown job kind {kind!r}")
        job = Job(kind, params)
        if kind in self._sizes:
            try:
                job.size = float(self._sizes[kind][0](params))
            except Exception:
                job.size = None
        with self._cv:
            self.jobs[job.id] = job
            self._pending.append(job)
            self._cv.notify_all()
        return job

    def cancel(self, job_id: str) -> None:
        job = self.jobs[job_id]
        with self._cv:
            if job.status == "queued":
                job.status, job.finished = "cancelled", time.time()
                self._pending = [j for j in self._pending if j is not job]
            elif job.status in ("running", "paused"):
                job.want_cancel = True
                if job.status == "paused":
                    # Wake its thread so it unwinds; it no longer competes for the slot.
                    self._pending = [j for j in self._pending if j is not job]
                    job.resuming = False
                    job._wake.set()
            self._cv.notify_all()

    def pause(self, job_id: str) -> None:
        job = self.jobs[job_id]
        if job.status != "running":
            raise ValueError("only a running job can be paused")
        job.want_pause = True

    def resume(self, job_id: str) -> None:
        """Queue a paused job to continue next (ahead of jobs that haven't started)."""
        job = self.jobs[job_id]
        with self._cv:
            if job.status == "running" and job.want_pause:
                job.want_pause = False  # not parked yet: just keep going
                return
            if job.status != "paused" or job.resuming:
                return
            job.resuming = True
            self._pending.insert(0, job)
            self._cv.notify_all()

    # ------------------------------------------------------------ running
    def _schedule(self) -> None:
        while True:
            with self._cv:
                while self._active is not None or not self._pending:
                    self._cv.wait()
                job = self._pending.pop(0)
                if job.status == "cancelled":
                    continue
                self._active = job
                now = time.time()
                if job.status == "paused":
                    gap = now - (job.paused_at or now)
                    job.paused_s += gap
                    if job.stage_started:
                        job.stage_started += gap
                    job.status, job.paused_at, job.resuming = "running", None, False
                    job._wake.set()
                    continue
                job.status, job.started = "running", now
            threading.Thread(target=self._run, args=(job,), daemon=True).start()

    def _checkpoint(self, job: Job) -> None:
        if job.want_cancel:
            raise JobCancelled
        if not job.want_pause:
            return
        with self._cv:
            job.want_pause = False
            job.status, job.paused_at = "paused", time.time()
            job._wake.clear()
            if self._active is job:
                self._active = None
            self._cv.notify_all()
        job._wake.wait()  # until the scheduler resumes it (or cancel wakes it)
        if job.want_cancel:
            raise JobCancelled

    def _run(self, job: Job) -> None:
        def progress(stage: str, done: int, total: int) -> None:
            if stage != job.stage or job.stage_started is None:
                job.stage_started = time.time()
            job.stage, job.done, job.total = stage, done, total
            self._checkpoint(job)

        try:
            self._checkpoint(job)  # cancelled or paused before it really began
            job.result = self._handlers[job.kind](job.params, progress)
            job.status, job.finished = "done", time.time()
            self._record(job)
        except JobCancelled:
            job.status = "cancelled"
        except Exception as e:  # surfaced to the UI
            job.status, job.error = "error", f"{e}\n{traceback.format_exc(limit=4)}"
        finally:
            job.finished = job.finished or time.time()
            with self._cv:
                if self._active is job:
                    self._active = None
                self._cv.notify_all()
