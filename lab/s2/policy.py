"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Queue- and cold-start-aware autoscaler based on Little's Law and backlog drain rate."""
    cap = max(1e-6, obs.capacity)
    prev_t = mem.get("prev_t")
    prev_wait = mem.get("prev_wait", 0)

    # Estimate instantaneous arrival rate from served work + net queue growth
    if prev_t is not None and obs.t > prev_t:
        dt = obs.t - prev_t
        lam_inst = max(0.0, obs.running + (obs.waiting - prev_wait) / dt)
    else:
        lam_inst = float(obs.running + obs.waiting)

    # Exponentially smooth arrival rate to filter short transient bursts when cold_s is large
    alpha = 0.65 if obs.cold_s <= 15.0 else 0.45
    lam_smooth = alpha * lam_inst + (1.0 - alpha) * mem.get("lam_smooth", lam_inst)
    mem["lam_smooth"] = lam_smooth
    mem["prev_t"] = obs.t
    mem["prev_wait"] = obs.waiting

    # 1) Workers needed to keep up with incoming arrival rate (with small headroom for SLO <= 2 s)
    target_util = 0.82
    steady_workers = lam_smooth / (cap * target_util)

    # 2) Extra workers to drain existing queue backlog over an amortised horizon (DECIDE_EVERY + cold_s)
    #    Long cold starts amortise backlog over a wider window so short bursts don't trigger wasteful spawns.
    drain_horizon = DECIDE_EVERY + 0.6 * obs.cold_s
    backlog_workers = obs.waiting / (cap * drain_horizon)

    raw_desired = max(MIN_WORKERS, math.ceil(steady_workers + backlog_workers))

    # 3) Scale-down stabilisation window proportional to cold start so warm workers aren't dropped prematurely
    current = obs.ready + obs.starting
    hold_window = max(20.0, min(35.0, obs.cold_s + 10.0))
    hist = mem.setdefault("q_recs", [])
    hist.append((obs.t, raw_desired))
    mem["q_recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= hold_window]
    if raw_desired < current:
        raw_desired = max(d for _, d in hist)

    return min(MAX_WORKERS, max(MIN_WORKERS, raw_desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
