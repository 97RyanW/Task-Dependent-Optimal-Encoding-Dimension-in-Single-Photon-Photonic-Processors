"""Compute and save every quantity used in the manuscript and its figures."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from model import (ROOT, calibration_penalty, calibration_x, event_probability,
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


def main() -> None:
    p = load_parameters()
    results = ROOT / "results"
    generated = ROOT / "paper/generated"
    results.mkdir(exist_ok=True); generated.mkdir(exist_ok=True)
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
            overlap = np.vdot(finite, full[:d])
            trace_distance = float(np.sqrt(max(0, 1 - abs(overlap) ** 2)))
            walk_rows.append(dict(walk_time=walk_time, dimension=d, target=ref,
                                  finite_probability=value, actual_bias=abs(value-ref),
                                  certified_bias=float(truncation_bound(d, walk_time)),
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
    opt_d = np.zeros((81,81), int)
    time_ratio = np.empty((81,81))
    energy_ratio = np.empty((81,81))
    phase_certificate_margin = np.inf
    for i, walk_time in enumerate(walk_times):
        cfg = copy.deepcopy(p)
        cfg["task"]["walk_time"] = float(walk_time)
        temporal_t = relaxed_cost("temporal", dims, cfg, "time")["cost"]
        temporal_e = relaxed_cost("temporal", dims, cfg, "energy")["cost"]
        temporal_t_min, temporal_e_min = np.min(temporal_t), np.min(temporal_e)
        for j, loss in enumerate(losses):
            cfg["spatial"]["loss_db_per_layer"] = float(loss)
            spatial_t = relaxed_cost("spatial", dims, cfg, "time")["cost"]
            spatial_e = relaxed_cost("spatial", dims, cfg, "energy")["cost"]
            sidx, tidx = int(np.argmin(spatial_t)), int(np.argmin(temporal_t))
            opt_d[j,i] = int(dims[sidx] if spatial_t[sidx] <= temporal_t[tidx] else dims[tidx])
            time_ratio[j,i] = temporal_t_min / np.min(spatial_t)
            energy_ratio[j,i] = temporal_e_min / np.min(spatial_e)
            for architecture, objective, best in [
                ("spatial","time",float(np.min(spatial_t))),
                ("spatial","energy",float(np.min(spatial_e))),
                ("temporal","time",float(temporal_t_min)),
                ("temporal","energy",float(temporal_e_min))]:
                floor = float(relaxed_cost(architecture, 97, cfg, objective, use_zero_bias=True)["cost"])
                phase_certificate_margin = min(phase_certificate_margin, floor / best - 1)
                if floor <= best:
                    raise AssertionError("Phase-map search lacks a global tail certificate")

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
                        optimal_dimension=opt_d, time_ratio=time_ratio, energy_ratio=energy_ratio,
                        drift=qs, dynamic_cost=chis, robustness_ratio=robustness_ratio,
                        robustness_dimension=robustness_d)

    summary = dict(task_target=target, parameters=p, optima=summaries,
                   phase_maps=dict(points=int(opt_d.size+robustness_d.size),
                                   maximum_candidate_dimension=96,
                                   certificate_dimension=97,
                                   minimum_phase_certificate_margin=phase_certificate_margin,
                                   minimum_robustness_certificate_margin=robustness_certificate_margin),
                   mathematical_status="Analytical proofs in manuscript; independently checked numerically in Python.",
                   wolfram_status="NOT EXECUTED: no Wolfram kernel available in this environment.")
    (results / "summary.json").write_text(json.dumps(clean_json(summary),indent=2,allow_nan=False)+"\n")
    # Values consumed by the paper have a single generated source.
    macros = [r"% Generated by code/python/run_experiments.py; do not edit by hand.",
              rf"\newcommand{{\TargetProbability}}{{{target:.10f}}}"]
    for a,label in [("spatial","Spatial"),("temporal","Temporal")]:
        for objective,objlabel in [("time","Time"),("energy","Energy")]:
            out = summaries[a][objective]
            macros += [rf"\newcommand{{\{label}{objlabel}Dimension}}{{{out['dimension']}}}",
                       rf"\newcommand{{\{label}{objlabel}Cost}}{{{out['relaxed_cost']:.1f}}}",
                       rf"\newcommand{{\{label}{objlabel}Cadence}}{{{out['tau']:.2f}}}",
                       rf"\newcommand{{\{label}{objlabel}Gap}}{{{100*out['relative_certified_gap']:.3f}}}",
                       rf"\newcommand{{\{label}{objlabel}Certificate}}{{{out['certificate_dimension']}}}"]
    (generated / "values.tex").write_text("\n".join(macros)+"\n")
    table = []
    for a, label in [("spatial","Spatial"),("temporal","Temporal")]:
        for objective in ["time","energy"]:
            o = summaries[a][objective]; sched=o["schedule"]
            unit = r"$\Delta_0$" if objective=="time" else r"$P_0\Delta_0$"
            table.append(f"{label} & {objective} & {o['dimension']} & {o['relaxed_cost']:.1f} & "
                         f"{sched['upper']:.1f} & {100*o['relative_certified_gap']:.3f}\\% \\\\")
    (generated / "optima_rows.tex").write_text("\n".join(table)+"\n")
    run_record = dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,
                      scipy=scipy.__version__,random_seed=p["random_seed"],
                      execution_timestamp_utc=datetime.now(timezone.utc).isoformat(),
                      wolfram_executed=False)
    (results / "run_record.json").write_text(json.dumps(run_record,indent=2)+"\n")
    print(json.dumps(dict(target=target,optima={a:{o:{k:v for k,v in r.items() if k in
                ['dimension','relaxed_cost','tau','relative_certified_gap','certificate_dimension']}
                for o,r in rr.items()} for a,rr in summaries.items()},
                phase_certified_points=summary["phase_maps"]["points"]),indent=2))


if __name__ == "__main__":
    main()
