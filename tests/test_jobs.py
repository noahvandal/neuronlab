import threading
import time

from neuronlab.server.jobs import JobRunner


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def make_runner():
    """A runner with a 'count' job that steps through `n` checkpoints, logging (job name, step)."""
    log, gate = [], threading.Event()
    gate.set()
    r = JobRunner()

    def count(params, progress):
        for i in range(params["n"]):
            gate.wait()
            log.append((params["name"], i))
            time.sleep(0.01)
            progress("counting", i + 1, params["n"])
        return {"name": params["name"]}

    r.register("count", count, size=lambda p: p["n"], rate=0.01)
    return r, log, gate


def test_pause_lets_the_next_job_run_and_resume_continues_where_it_stopped():
    r, log, gate = make_runner()
    a = r.submit("count", {"name": "a", "n": 50})
    b = r.submit("count", {"name": "b", "n": 5})
    assert wait_for(lambda: len(log) >= 3)
    r.pause(a.id)
    assert wait_for(lambda: a.status == "paused")
    assert wait_for(lambda: b.status == "done")  # b ran while a was parked
    stopped_at = a.done
    r.resume(a.id)
    assert wait_for(lambda: a.status == "done")
    steps = [i for name, i in log if name == "a"]
    assert steps == list(range(50))  # nothing repeated or skipped across the pause
    assert stopped_at < 50 and a.paused_s > 0


def test_cancel_running_and_paused_jobs():
    r, log, gate = make_runner()
    a = r.submit("count", {"name": "a", "n": 500})
    assert wait_for(lambda: a.status == "running" and a.done > 0)
    r.cancel(a.id)
    assert wait_for(lambda: a.status == "cancelled")

    b = r.submit("count", {"name": "b", "n": 500})
    assert wait_for(lambda: b.done > 0)
    r.pause(b.id)
    assert wait_for(lambda: b.status == "paused")
    r.cancel(b.id)
    assert wait_for(lambda: b.status == "cancelled")

    c = r.submit("count", {"name": "c", "n": 3})  # the slot is free again
    assert wait_for(lambda: c.status == "done")


def test_queued_job_cancel_and_estimates():
    r, log, gate = make_runner()
    gate.clear()  # hold the first job at its first step
    a = r.submit("count", {"name": "a", "n": 10})
    b = r.submit("count", {"name": "b", "n": 10})
    assert wait_for(lambda: a.status == "running")
    est = r.estimates()
    assert est[b.id]["starts_in_s"] is not None and est[b.id]["eta_s"] > 0
    r.cancel(b.id)
    assert b.status == "cancelled"
    gate.set()
    assert wait_for(lambda: a.status == "done")
    assert not any(name == "b" for name, _ in log)
