"""Independent finite-job checks for the fixed reference task and hardware laws.

The main model uses SciPy. This check rebuilds the baseline from decimal
constants, uses interval arithmetic and sums a finite Fourier series. It
compares the answers with the main model and the rows of the paper.
"""
from __future__ import annotations

import csv
import json
import math
from functools import lru_cache

from mpmath import iv, mp

from model import ROOT, exact_finite_job

iv.dps = 40
number = iv.mpf
K = iv.log(200) / 2
TAIL = 11


def allowance(d, rule):
    residual = number("0.019")
    if rule == "envelope":
        return residual
    uniform = number(2)**d * iv.sqrt(1 + number(4)/(d*d)) / math.factorial(d)
    order = 2*d - 1
    event = number(2)**(order + 1) / math.factorial(order)
    # Capping at one does not affect feasibility for the stated tolerance.
    bias = uniform if rule == "uniform" else min(event, uniform)
    return residual - bias


def hardware(d, architecture, objective):
    """Return cost of setup, one active time unit and one calibration, plus dt,q,p."""
    settings = d*(d-1)
    setup = number("0.02") * settings
    if architecture == "spatial":
        dt = number(1)
        loss = number("0.12") * d
        calibration = 10 + number("0.5") * settings
        drift = number("0.000001") * d
        power = 1 + number("0.02") * settings
    else:
        dt = max(number(1), number(d) / 8)
        loss = number("0.04") * (d-1)
        calibration = 10 + 2*(d-1) + number("0.05") * settings
        drift = number("0.0000012") * d
        power = 1 + number("0.02") * (d-1)
    p = number("0.6") * iv.exp(-iv.log(10) * loss / 10)
    if objective == "time":
        power = number(1)
    else:
        calibration *= 3
    return setup, power, calibration, dt, drift, p


def relaxed(d, rule, architecture, objective):
    setup, power, cal, dt, q, p = hardware(d, architecture, objective)
    available = allowance(d, rule)
    if available < 0:
        return None
    assert available > 0
    s = cal * q / (power * available)
    # Direct quadratic root, independent of the rationalised implementation.
    x = (iv.sqrt(9*s*s + 8*s) - 3*s) / 4
    return setup + K * dt * power * (1+s/x) / (p*(available*(1-x))**2)


@lru_cache(maxsize=512)
def roots(burst):
    # Conjugate pairs. For even B the unpaired root is exactly -1.
    terms = []
    for j in range(1, (burst+1)//2):
        angle = 2*j*iv.pi / burst
        terms.append((iv.mpc(iv.cos(angle), iv.sin(angle)), 2))
    if burst % 2 == 0:
        terms.append((iv.mpc(-1, 0), 1))
    return terms


def integer_power(z, n):
    """Use multiplication only, avoiding any complex logarithm branch."""
    result = iv.mpc(1, 0)
    while n:
        if n % 2:
            result *= z
        z *= z
        n //= 2
    return result


def rounding_correction(burst, samples, p):
    """E[ceil(S/B) - S/B] via the distribution of (-S) mod B."""
    correction = number(burst-1) / 2
    for z, multiplicity in roots(burst):
        phi = integer_power(p*z / (1 - (1-p)*z), samples)
        correction -= multiplicity * (phi / (1-z)).real
    return correction / burst


def candidate_bursts(d, rule, architecture, objective):
    setup, power, cal, dt, q, p = hardware(d, architecture, objective)
    available = allowance(d, rule)
    burst_limit = available/(dt*q)
    largest = int(burst_limit.a)
    assert largest < burst_limit < largest + 1
    for burst in range(1, largest+1):
        required = K / (available - q*dt*burst)**2
        count = int(required.a) + 1
        assert count - 1 < required <= count
        lower = setup + count*(power*dt + cal/burst)/p
        yield lower, burst, count


def certify(rule, architecture, objective, pilot):
    costs = {d: relaxed(d, rule, architecture, objective) for d in range(2, TAIL)}
    feasible = {d: cost for d, cost in costs.items() if cost is not None}
    best_d = min(feasible, key=feasible.get)
    lower = feasible[best_d]
    other = [cost for d, cost in feasible.items() if d != best_d]
    other.append(relaxed(TAIL, "envelope", architecture, objective))
    other_floor = min(other)
    assert best_d == pilot["dimension"]
    assert abs(float(lower.mid) - pilot["relaxed_cost"]) < 1e-7
    _, _, cal, _, _, p = hardware(best_d, architecture, objective)
    candidates = list(candidate_bursts(best_d, rule, architecture, objective))
    # A single upper bound rules out every other dimension and most bursts.
    cheapest_floor = min(row[0] for row in candidates)
    upper = cheapest_floor + cal
    assert upper < other_floor
    evaluated = []
    excluded = []
    for floor, burst, count in candidates:
        if floor > upper:
            excluded.append(floor)
            continue
        cost = floor + cal * rounding_correction(burst, count, p)
        assert floor <= cost < floor+cal
        evaluated.append((cost, burst, count))
    value, best_b, best_n = min(evaluated, key=lambda row: row[0])
    runners = [v for v, b, _ in evaluated if b != best_b] + excluded
    runner = min(runners)
    assert value < runner and value < other_floor
    assert value.b - value.a < number("1e-20")

    # Recompute the winning cost from the independent negative-binomial sum.
    schedule = pilot["schedule"]
    assert (schedule["B"], schedule["samples"]) == (best_b, best_n)
    finite = exact_finite_job(schedule)
    delta = abs(finite["expected_"+objective] - float(value.mid))
    assert delta < 1e-7 and finite["omitted_calibrations_bound"] < 1e-8
    return dict(certificate=rule, architecture=architecture, objective=objective,
                dimension=best_d, B=best_b, samples=best_n,
                relaxed=float(lower.mid), finite=float(value.mid), other_floor=float(other_floor.mid),
                gap_percent=float((100*(value/lower-1)).mid),
                feasible_bursts=len(candidates), fourier_bursts=len(evaluated),
                cost_interval=str(value), relaxed_interval=str(lower),
                exclusion_upper=str(upper), competing_dimension_lower=str(other_floor),
                competing_burst_lower=str(runner), negative_binomial_difference=delta,
                expected_calibrations=finite["expected_calibrations"])


def high_precision_walk():
    """Check small event biases by an independent 70-digit finite sine expansion."""
    mp.dps = 70
    rows = []
    for u in (1, 2, 4):
        target = sum(((j+1)*mp.besselj(j+1, 2*u)/u)**2 for j in range(2))
        for d in range(2, 25):
            angles = [mp.pi*j/(d+1) for j in range(1, d+1)]
            def amplitude(n):
                return 2*mp.fsum(mp.sin(x)*mp.sin((n+1)*x) *
                                 mp.exp(-2j*u*mp.cos(x)) for x in angles)/(d+1)
            observed = sum(abs(amplitude(n))**2 for n in range(2))
            raw = mp.mpf(u)**d / mp.factorial(d) * mp.sqrt(1+(mp.mpf(u)/d)**2)
            local = 2*mp.mpf(u)**(2*d-1) / mp.factorial(2*d-1)
            bias = abs(observed-target)
            assert bias <= min(1, raw, local) + mp.mpf("1e-63")
            rows.append(dict(u=u, dimension=d, target=mp.nstr(target, 35),
                             probability=mp.nstr(observed, 35), error=mp.nstr(bias, 25),
                             uniform=mp.nstr(min(1, raw), 25),
                             event=mp.nstr(min(1, raw, local), 25)))
    return rows


def save_csv(name, rows):
    with (ROOT/"results"/name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def check_table(rows):
    """Compare the typeset numerical rows with the interval calculation."""
    manuscript = ROOT / "paper/main.tex"
    if not manuscript.exists():
        return False
    table = manuscript.read_text(encoding="utf-8").split(r"\label{tab:optima}")[1]
    table = table.split(r"\end{tabular}")[0]
    for row in rows:
        fields = [
            row["architecture"].title(), row["objective"], str(row["dimension"]),
            str(row["B"]), str(row["samples"]), f"{row['relaxed']:.1f}",
            f"{row['finite']:.1f}", f"{row['other_floor']:.1f}",
            f"{row['gap_percent']:.3f}" + r"\%",
        ]
        line = " & ".join(fields)
        assert line in table, f"Missing manuscript result: {line}"
        table = table.split(line, 1)[1]
    return True


def main():
    if not __debug__:
        raise RuntimeError("Run checks with assertions enabled")
    summary = json.loads((ROOT/"results/summary.json").read_text())
    rows = []
    for rule, field in [("uniform", "optima"), ("event", "event_optima")]:
        for architecture in ("spatial", "temporal"):
            for objective in ("time", "energy"):
                result = certify(rule, architecture, objective, summary[field][architecture][objective])
                rows.append(result)
                print(rule, architecture, objective, result["dimension"], result["B"],
                      result["samples"], result["finite"], flush=True)
    save_csv("walk_precision.csv", high_precision_walk())
    keys = ("certificate", "architecture", "objective", "dimension", "B", "samples",
            "relaxed", "finite", "other_floor", "gap_percent", "feasible_bursts", "fourier_bursts")
    save_csv("finite_optima.csv", [{key: row[key] for key in keys} for row in rows])
    checks = dict(interval_digits=iv.dps, tail_start=TAIL, finite_optima=rows,
                  manuscript_table_checked=check_table(rows),
                  total_bursts=sum(r["feasible_bursts"] for r in rows),
                  total_fourier_evaluations=sum(r["fourier_bursts"] for r in rows))
    (ROOT/"results/dimension_checks.json").write_text(json.dumps(checks, indent=2)+"\n")


if __name__ == "__main__":
    main()
