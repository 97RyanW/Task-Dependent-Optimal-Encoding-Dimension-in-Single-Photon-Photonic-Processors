"""Compute walk data, relaxed optima, finite trial schedules and phase maps."""
from __future__ import annotations

import copy
import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from model import (ROOT, calibration_penalty, calibration_x, event_bound, event_probability,
                   exact_finite_job, finite_amplitudes, infinite_amplitudes,
                   integer_schedule, load_parameters, optimise_dimension,
                   relaxed_cost, truncation_bound)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def compute_optima(p):
    summaries = {}
    for a in ["spatial", "temporal"]:
        summaries[a] = {}
        for objective in ["time", "energy"]:
            optimum = optimise_dimension(a, p, objective)
            schedule = integer_schedule(a, optimum["dimension"], p, objective)
            finite = exact_finite_job(schedule)
            gap = schedule["upper"] / optimum["relaxed_cost"] - 1
            summaries[a][objective] = {**optimum, "schedule": schedule,
                                        "finite_job": finite, "relative_certified_gap": gap}

    return summaries


def task_map(parameters, dims, walk_times, losses):
    """Optimise each architecture separately and check all four tail bounds."""
    cfg = copy.deepcopy(parameters)
    shape = (len(losses), len(walk_times))
    opt_d = np.zeros(shape, int)
    time_ratio = np.empty(shape)
    energy_ratio = np.empty(shape)
    margin = np.inf
    for i, walk_time in enumerate(walk_times):
        cfg["task"]["walk_time"] = float(walk_time)
        for architecture in ("temporal", "spatial"):
            # The temporal law is independent of the spatial layer loss.
            if architecture == "spatial":
                cfg["spatial"]["loss_db_per_layer"] = losses[:, None]
            best = {}
            for objective in ("time", "energy"):
                costs = relaxed_cost(architecture, dims, cfg, objective)["cost"]
                best[objective] = costs.min(axis=-1)
                if objective == "time":
                    best["d"] = dims[costs.argmin(axis=-1)]
                tail = relaxed_cost(architecture, dims[-1] + 1, cfg, objective,
                                    use_zero_bias=True)["cost"]
                if architecture == "spatial":
                    tail = tail[:, 0]
                ratio = tail / best[objective]
                if not np.all(ratio > 1):
                    raise AssertionError("Uncertified task-map minimum")
                margin = min(margin, float(np.min(ratio) - 1))
            if architecture == "temporal":
                temporal = best
            else:
                spatial = best
        time_ratio[:, i] = temporal["time"] / spatial["time"]
        energy_ratio[:, i] = temporal["energy"] / spatial["energy"]
        opt_d[:, i] = np.where(spatial["time"] <= temporal["time"], spatial["d"], temporal["d"])
    return dict(optimal_dimension=opt_d, time_ratio=time_ratio,
                energy_ratio=energy_ratio, margin=margin)


def main() -> None:
    p = load_parameters()
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    summaries = compute_optima(p)
    local = copy.deepcopy(p)
    local["task"]["certificate"] = "event"
    local_optima = compute_optima(local)

    task = p["task"]
    u, k = task["walk_time"], task["measured_sites"]
    target = event_probability(infinite_amplitudes(u, 256), k)
    walk_rows = []
    for walk_time in [1.0, 2.0, 4.0]:
        full = infinite_amplitudes(walk_time, 256)
        ref = event_probability(full, k)
        for d in range(2, 49):
            finite = finite_amplitudes(d, walk_time)
            value = event_probability(finite, k)
            # Evaluate the orthogonal component to avoid 1 - overlap**2 cancellation.
            projection = np.vdot(finite, full[:d]) * finite
            trace_distance = np.hypot(np.linalg.norm(full[:d] - projection),
                                      np.linalg.norm(full[d:]))
            walk_rows.append(dict(walk_time=walk_time, dimension=d, target=ref,
                                  finite_probability=value, actual_bias=abs(value-ref),
                                  certified_bias=float(truncation_bound(d, walk_time)),
                                  event_bound=float(event_bound(d, walk_time, k)),
                                  trace_distance=trace_distance))
    write_csv(results / "walk_convergence.csv", walk_rows)
    np.savez_compressed(results / "walk_distributions.npz", n=np.arange(20),
                        infinite=np.abs(infinite_amplitudes(u, 20))**2,
                        d4=np.pad(np.abs(finite_amplitudes(4,u))**2,(0,16)),
                        d8=np.pad(np.abs(finite_amplitudes(8,u))**2,(0,12)))

    dimension_rows = []
    for a in ["spatial", "temporal"]:
        for d in range(2, 49):
            t = relaxed_cost(a, d, p, "time")
            e = relaxed_cost(a, d, p, "energy")
            row = dict(architecture=a, dimension=d, bound=float(t["bound"]),
                       available=float(t["available"]), probability=float(t["survival"]),
                       interval=float(t["interval"]), calibration=float(t["calibration"]),
                       drift=float(t["drift"]), run_power=float(t["power"]),
                       time=float(t["cost"]), energy=float(e["cost"]),
                       time_cadence=float(t["tau"]) if bool(t["feasible"]) else np.nan,
                       energy_cadence=float(e["tau"]) if bool(t["feasible"]) else np.nan)
            dimension_rows.append(row)
    write_csv(results / "dimension_sweep.csv", dimension_rows)
    ss = np.logspace(-8, 5, 400)
    write_csv(results / "calibration_law.csv", [dict(s=s, x=x, g=g) for s,x,g in
              zip(ss, calibration_x(ss), calibration_penalty(ss))])

    # All maps use a broad candidate set, then independently check a monotone
    # lower-bound certificate at its endpoint. This is not a silent grid cutoff.
    dims = np.arange(2, 97)
    walk_times = np.linspace(0.2, 4.0, 81)
    losses = np.linspace(0.0, 0.8, 81)
    standard = task_map(p, dims, walk_times, losses)
    specific = task_map(local, dims, walk_times, losses)
    uniform_temporal = standard["time_ratio"] < 1
    event_temporal = specific["time_ratio"] < 1
    to_temporal = int(np.count_nonzero(~uniform_temporal & event_temporal))
    to_spatial = int(np.count_nonzero(uniform_temporal & ~event_temporal))

    qs = np.logspace(-9,-3,81)
    chis = np.linspace(0,2,81)
    robustness_ratio = np.empty((81,81))
    robustness_d = np.empty((81,81), int)
    robustness_certificate_margin = np.inf
    for i,q in enumerate(qs):
        cfg = copy.deepcopy(p); cfg["common"]["drift_per_layer"] = float(q)
        s = relaxed_cost("spatial", dims, cfg, "time")["cost"]
        sm = float(np.min(s))
        for j,chi in enumerate(chis):
            cfg["temporal"]["dynamic_setting_cost"] = float(chi)
            t = relaxed_cost("temporal", dims, cfg, "time")["cost"]
            tm = float(np.min(t))
            robustness_ratio[j,i] = tm/sm
            robustness_d[j,i] = int(dims[np.argmin(s)] if sm <= tm else dims[np.argmin(t)])
            for a,best in [("spatial",sm),("temporal",tm)]:
                floor = float(relaxed_cost(a,97,cfg,"time",use_zero_bias=True)["cost"])
                robustness_certificate_margin = min(robustness_certificate_margin, floor/best-1)
                if floor <= best:
                    raise AssertionError("Robustness map lacks a global tail certificate")
    np.savez_compressed(results / "phase_maps.npz", walk_times=walk_times, losses=losses,
                        optimal_dimension=standard["optimal_dimension"],
                        time_ratio=standard["time_ratio"], energy_ratio=standard["energy_ratio"],
                        event_optimal_dimension=specific["optimal_dimension"],
                        event_time_ratio=specific["time_ratio"], event_energy_ratio=specific["energy_ratio"],
                        drift=qs, dynamic_cost=chis, robustness_ratio=robustness_ratio,
                        robustness_dimension=robustness_d)

    summary = dict(task_target=target, parameters=p, optima=summaries,
                   event_optima=local_optima,
                   phase_maps=dict(points=int(standard["time_ratio"].size+robustness_d.size),
                                   repeated_event_points=int(specific["time_ratio"].size),
                                   changed_time_preferences=to_temporal + to_spatial,
                                   spatial_to_temporal=to_temporal,
                                   temporal_to_spatial=to_spatial,
                                   maximum_candidate_dimension=96,
                                   certificate_dimension=97,
                                   minimum_phase_certificate_margin=standard["margin"],
                                   minimum_event_certificate_margin=specific["margin"],
                                   minimum_robustness_certificate_margin=robustness_certificate_margin),
                   finite_status="These are trial schedules. See finite_optima.csv for the complete burst search.",
                   mathematical_status="See verification.json and dimension_checks.json for separate numerical checks.",
                   wolfram_status="Separate optional check. See wolfram_verification.json if run.")
    (results / "summary.json").write_text(json.dumps(clean_json(summary),indent=2,allow_nan=False)+"\n")
    run_record = dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,
                      scipy=scipy.__version__,random_seed=p["random_seed"],
                      execution_timestamp_utc=datetime.now(timezone.utc).isoformat(),
                      wolfram_invoked_by_this_script=False)
    (results / "run_record.json").write_text(json.dumps(run_record,indent=2)+"\n")
    print(json.dumps(dict(target=target,optima={a:{o:{k:v for k,v in r.items() if k in
                ['dimension','relaxed_cost','tau','relative_certified_gap','certificate_dimension']}
                for o,r in rr.items()} for a,rr in summaries.items()},
                phase_certified_points=summary["phase_maps"]["points"]),indent=2))


if __name__ == "__main__":
    main()
