"""Analytical resource model. All reference parameters are dimensionless.

This module implements bounds and a relaxed optimisation. Executed verification is recorded separately by verify_results.py.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import gammaln, jv
from scipy.stats import nbinom

ROOT = Path(__file__).resolve().parents[2]


def load_parameters() -> dict[str, Any]:
    return json.loads((ROOT / "results/parameters.json").read_text())


def truncation_bound(d: int | np.ndarray, u: float) -> np.ndarray:
    """Uniform effect-probability bound on the finite half-line walk."""
    d = np.asarray(d, dtype=float)
    if u == 0:
        return np.zeros_like(d)
    log_b = d * np.log(abs(u)) - gammaln(d + 1) + 0.5 * np.log1p((u / d) ** 2)
    return np.exp(np.minimum(0.0, log_b))


def event_bound(d: int | np.ndarray, u: float, k: int) -> np.ndarray:
    """Bound for the first k modes. Invalid dimensions have infinite cost."""
    dims = np.asarray(d, dtype=int)
    if k < 1:
        raise ValueError("The event must contain at least one mode")
    # An excursion reaches site d before returning to site k-1.
    order = 2 * np.maximum(dims, k) - k + 1
    uniform = truncation_bound(dims, u)
    if u == 0:
        return np.where(dims >= k, 0.0, np.inf)
    log_local = np.log(2.0) + order * np.log(abs(u)) - gammaln(order + 1)
    return np.where(dims >= k, np.minimum(uniform, np.exp(np.minimum(0, log_local))), np.inf)


def infinite_amplitudes(u: float, sites: int) -> np.ndarray:
    """Exact method-of-images solution, including its complex phase."""
    n = np.arange(sites)
    if u == 0:
        out = np.zeros(sites, dtype=complex)
        out[0] = 1
        return out
    return (-1j) ** n * (n + 1) * jv(n + 1, 2 * u) / u


def finite_amplitudes(d: int, u: float) -> np.ndarray:
    """Independent finite-chain propagation by tridiagonal diagonalisation."""
    values, vectors = eigh_tridiagonal(np.zeros(d), np.ones(d - 1))
    return vectors @ (np.exp(-1j * u * values) * vectors[0, :])


def event_probability(amplitudes: np.ndarray, measured_sites: int) -> float:
    return float(np.sum(np.abs(amplitudes[:measured_sites]) ** 2))


def calibration_x(s: float | np.ndarray) -> np.ndarray:
    """Stable positive root of 2*x**2 + 3*s*x - s = 0."""
    s = np.asarray(s, dtype=float)
    if np.any(s < 0):
        raise ValueError("The dimensionless calibration cost must be nonnegative")
    # Rationalisation avoids catastrophic cancellation for large s.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        x = 2.0 / (3.0 + np.sqrt(9.0 + 8.0 / s))
    return np.where(s == 0, 0.0, x)


def calibration_penalty(s: float | np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=float)
    x = calibration_x(s)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (1.0 + s / x) / (1.0 - x) ** 2
    return np.where(s == 0, 1.0, g)


def resources(architecture: str, d: int | np.ndarray, p: dict[str, Any]) -> dict[str, np.ndarray]:
    """Reference resource laws, deliberately separated from physical evidence."""
    d = np.asarray(d, dtype=float)
    common, cfg = p["common"], p[architecture]
    settings = d * (d - 1)
    program_time = common["program_time_per_setting"] * settings
    if architecture == "spatial":
        depth = d
        survival = common["eta0"] * 10.0 ** (-cfg["loss_db_per_layer"] * depth / 10)
        interval = np.ones_like(d)
        calibration = cfg["calibration_base"] + cfg["calibration_per_setting"] * settings
        power = cfg["base_power"] + cfg["power_per_setting"] * settings
    elif architecture == "temporal":
        stages = d - 1
        survival = common["eta0"] * 10.0 ** (-cfg["loss_db_per_stage"] * stages / 10)
        interval = np.maximum(1.0, d / cfg["bins_per_reference_interval"])
        calibration = (cfg["calibration_base"] + cfg["calibration_per_stage"] * stages
                       + cfg["dynamic_setting_cost"] * settings)
        power = cfg["base_power"] + cfg["power_per_stage"] * stages
    else:
        raise ValueError(architecture)
    drift = common["drift_per_layer"] * cfg["drift_multiplier"] * d
    return dict(interval=interval, survival=survival, calibration=calibration,
                power=power, calibration_power=np.full_like(d, cfg["calibration_power"]),
                drift=drift, program_time=program_time,
                program_energy=common["program_power"] * program_time)


def relaxed_cost(architecture: str, d: int | np.ndarray, p: dict[str, Any],
                 objective: str = "time", use_zero_bias: bool = False) -> dict[str, np.ndarray]:
    """Continuous-cadence, non-integer-shot lower bound for a finite job."""
    d = np.asarray(d, dtype=int)
    r = resources(architecture, d, p)
    task = p["task"]
    rule = task.get("certificate", "uniform")
    if use_zero_bias:
        b = np.zeros_like(d, dtype=float)
    elif rule == "uniform":
        b = truncation_bound(d, task["walk_time"])
    elif rule == "event":
        b = event_bound(d, task["walk_time"], task["measured_sites"])
    else:
        raise ValueError(f"Unknown certificate {rule}")
    available = task["epsilon"] - task["static_bias"] - b
    feasible = (available > 0) & (d >= max(2, task["measured_sites"]))
    safe_available = np.where(feasible, available, 1.0)
    if objective == "time":
        effective_cal = r["calibration"]
        prefactor = r["interval"] / r["survival"]
        setup = r["program_time"]
    elif objective == "energy":
        effective_cal = r["calibration"] * r["calibration_power"] / r["power"]
        prefactor = r["interval"] * r["power"] / r["survival"]
        setup = r["program_energy"]
    else:
        raise ValueError(objective)
    s = effective_cal * r["drift"] / safe_available
    x = calibration_x(s)
    K = np.log(2.0 / task["delta"]) / 2.0
    cost = setup + K * prefactor * calibration_penalty(s) / safe_available ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = x * safe_available / r["drift"]
    tau = np.where(r["drift"] == 0, np.inf, tau)
    return {**r, "d": d, "bound": b, "available": available, "s": s, "x": x,
            "tau": tau, "feasible": feasible, "cost": np.where(feasible, cost, np.inf)}


def optimise_dimension(architecture: str, p: dict[str, Any], objective: str = "time") -> dict[str, Any]:
    """Global scan terminated by a monotone lower bound for every later mode count.

    For these reference laws the costs with truncation bound set to zero are
    monotone: programming cost, interval, inverse transmission, calibration cost,
    run/calibration powers, and drift rate are all nondecreasing. Minimising over
    cadence preserves that monotonicity. The scanned cost must therefore exceed
    the current incumbent beyond the returned certificate dimension.
    """
    start = max(2, p["task"]["measured_sites"])
    best_cost = np.inf
    best_d = None
    scanned_d, scanned_cost = [], []
    for block_start in range(start, 10000, 32):
        dims = np.arange(block_start, block_start + 32)
        out = relaxed_cost(architecture, dims, p, objective)
        floors = relaxed_cost(architecture, dims, p, objective, use_zero_bias=True)["cost"]
        for i, d in enumerate(dims):
            cost = float(out["cost"][i])
            if best_d is not None and float(floors[i]) > best_cost:
                chosen = relaxed_cost(architecture, int(best_d), p, objective)
                return dict(architecture=architecture, objective=objective, dimension=int(best_d),
                            relaxed_cost=best_cost, tau=float(chosen["tau"]),
                            drift_fraction=float(chosen["x"]), truncation_bound=float(chosen["bound"]),
                            certificate_dimension=int(d), certificate_floor=float(floors[i]),
                            scanned_dimensions=scanned_d, scanned_costs=scanned_cost)
            scanned_d.append(int(d)); scanned_cost.append(cost)
            if cost < best_cost:
                best_cost, best_d = cost, int(d)
    raise RuntimeError("Tail certificate not obtained; refusing to call a truncated scan global")


def integer_schedule(architecture: str, d: int, p: dict[str, Any], objective: str = "time") -> dict[str, Any]:
    """Construct and certify an implementable schedule near the relaxed optimum.

    This is not claimed to be the exact optimum over all integer schedules.
    Its upper bound is compared with the global relaxed lower bound instead.
    """
    out = relaxed_cost(architecture, d, p, objective)
    if not bool(out["feasible"]):
        raise ValueError("Infeasible dimension")
    interval, drift, available = map(float, [out["interval"], out["drift"], out["available"]])
    cal, survival = float(out["calibration"]), float(out["survival"])
    centre = float(out["tau"]) / interval
    if not np.isfinite(centre):
        raise ValueError("Integer constructor currently requires positive drift")
    candidates = sorted(set(max(1, int(np.floor(centre)) + i) for i in range(-4, 7)))
    K = np.log(2 / p["task"]["delta"]) / 2
    best = None
    for B in candidates:
        tau = B * interval
        stat_margin = available - drift * tau
        if stat_margin <= 0:
            continue
        N = int(np.ceil(K / stat_margin ** 2))
        active_time = N * interval / survival
        run_lower = active_time * (1 + cal / tau)
        time_lower = float(out["program_time"]) + run_lower
        time_upper = time_lower + cal
        power, pcal = float(out["power"]), float(out["calibration_power"])
        energy_lower = float(out["program_energy"]) + active_time * (power + pcal * cal / tau)
        energy_upper = energy_lower + pcal * cal
        upper = time_upper if objective == "time" else energy_upper
        result = dict(dimension=d, objective=objective, B=B, tau=tau, samples=N,
                      statistical_margin=stat_margin, detection_probability=survival,
                      time_lower=time_lower, time_upper=time_upper,
                      energy_lower=energy_lower, energy_upper=energy_upper,
                      run_power=power, calibration_power=pcal, calibration_time=cal,
                      interval=interval, program_time=float(out["program_time"]),
                      program_energy=float(out["program_energy"]))
        if best is None or upper < best["upper"]:
            best = {**result, "upper": upper}
    if best is None:
        raise RuntimeError("No feasible integer cadence")
    return best


def exact_finite_job(schedule: dict[str, Any]) -> dict[str, float]:
    """Negative-binomial expectation, with omitted calibration-tail error bounded.

    If F is the failures before N detections, S=F+N attempts are required.
    E ceil(S/B) = sum_{k>=0} P(S > kB). A quantile starts a finite tail;
    the residual is bounded by E[(S-KB)_+]/B + P(S>KB), estimated exactly
    through a negative-binomial truncated first-moment identity.
    """
    N, B, pdet = schedule["samples"], schedule["B"], schedule["detection_probability"]
    max_s = int(np.ceil(nbinom.ppf(1 - 1e-13, N, pdet) + N))
    max_k = int(np.ceil(max_s / B))
    ks = np.arange(max_k + 1, dtype=np.int64)
    expected_calibrations = float(np.sum(nbinom.sf(ks * B - N, N, pdet)))
    # For k beyond max_k, ceil(S/B)-max_k <= (S-max_k B)_+/B + 1_{S>max_k B}.
    threshold_f = max_k * B - N
    tail_prob = float(nbinom.sf(threshold_f, N, pdet))
    tail_first_f = N * (1 - pdet) / pdet * float(nbinom.sf(threshold_f - 1, N + 1, pdet))
    positive_part = max(0.0, tail_first_f - threshold_f * tail_prob)
    tail_bound = positive_part / B + tail_prob
    active = N * schedule["interval"] / pdet
    expected_time = schedule["program_time"] + active + schedule["calibration_time"] * expected_calibrations
    expected_energy = (schedule["program_energy"] + schedule["run_power"] * active
                       + schedule["calibration_power"] * schedule["calibration_time"] * expected_calibrations)
    return dict(expected_calibrations=expected_calibrations, expected_time=expected_time,
                expected_energy=expected_energy, omitted_calibrations_bound=tail_bound)
