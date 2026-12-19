"""Independent numerical checks and stochastic diagnostics for the manuscript.

These checks supplement, and do not replace, the mathematical proofs.
"""
from __future__ import annotations

import copy
import math
import json
import platform
import sys

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, jv
from scipy.stats import beta

from model import (ROOT, calibration_penalty, calibration_x, event_bound, event_probability,
                   exact_finite_job, finite_amplitudes, infinite_amplitudes,
                   load_parameters, optimise_dimension,
                   relaxed_cost, truncation_bound)


def verify_maps(parameters, summary):
    """Recompute task maps point by point with the adaptive dimension search."""
    cfg = copy.deepcopy(parameters)
    comparisons = 0
    with np.load(ROOT / "results/phase_maps.npz") as grids:
        arrays = {key: grids[key] for key in grids.files}
        for rule, prefix in (("uniform", ""), ("event", "event_")):
            cfg["task"]["certificate"] = rule
            for i, u in enumerate(arrays["walk_times"]):
                cfg["task"]["walk_time"] = float(u)
                # The temporal reference is independent of spatial loss.
                temporal = {obj: optimise_dimension("temporal", cfg, obj)
                            for obj in ("time", "energy")}
                for j, loss in enumerate(arrays["losses"]):
                    cfg["spatial"]["loss_db_per_layer"] = float(loss)
                    for objective, loop in temporal.items():
                        mesh = optimise_dimension("spatial", cfg, objective)
                        ratio = loop["relaxed_cost"] / mesh["relaxed_cost"]
                        target = arrays[prefix + objective + "_ratio"][j, i]
                        assert abs(ratio / target - 1) < 1e-12
                        if objective == "time":
                            winner = loop if ratio < 1 else mesh
                            assert winner["dimension"] == arrays[prefix + "optimal_dimension"][j, i]
                    comparisons += 1
        uniform = arrays["time_ratio"] < 1
        event = arrays["event_time_ratio"] < 1
        switches = int(np.count_nonzero(uniform != event))
        assert switches == summary["phase_maps"]["changed_time_preferences"]
        assert np.count_nonzero(~uniform & event) == summary["phase_maps"]["spatial_to_temporal"]
        assert np.count_nonzero(uniform & ~event) == summary["phase_maps"]["temporal_to_spatial"]
        return dict(cases=comparisons, time_preference_changes=switches)


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run checks with assertions enabled")
    p = load_parameters()
    rng = np.random.default_rng(p["random_seed"])
    checks = []

    def record(name: str, **values):
        checks.append(dict(name=name, passed=True, **values))

    # Matrix exponentiation does not use the tridiagonal eigenvector solver.
    max_finite_disagreement = 0.0
    for d in [2,3,4,7,11,19,32]:
        H = np.diag(np.ones(d-1),1) + np.diag(np.ones(d-1),-1)
        for u in [0.0,0.1,1.0,2.0,4.0,6.0]:
            dense = expm(-1j*u*H)[:,0]
            eig = finite_amplitudes(d,u)
            err = float(np.max(np.abs(dense-eig)))
            max_finite_disagreement = max(max_finite_disagreement,err)
            assert err < 5e-13
    record("dense_exponential_vs_tridiagonal_eigensolver",cases=42,
           maximum_absolute_error=max_finite_disagreement)

    # A separate, explicit sine-transform solution tests the finite propagation.
    max_sine_error = 0.0
    for d in [3,6,10,21,40]:
        j=np.arange(1,d+1); n=np.arange(d)
        V=np.sqrt(2/(d+1))*np.sin(np.pi*(n[:,None]+1)*j[None,:]/(d+1))
        for u in [0.3,2.,5.]:
            psi=V @ (np.exp(-2j*u*np.cos(np.pi*j/(d+1)))*V[0])
            error=float(np.max(np.abs(psi-finite_amplitudes(d,u))))
            max_sine_error=max(max_sine_error,error)
            assert error<5e-13
    record("independent_discrete_sine_transform",cases=15,maximum_absolute_error=max_sine_error)

    # Infinite-chain Bessel formula against a much larger finite matrix.
    max_infinite_error=0.0
    H=np.diag(np.ones(127),1)+np.diag(np.ones(127),-1)
    for u in [0.1,0.5,1.,2.,4.,6.]:
        large=expm(-1j*u*H)[:,0]
        full=infinite_amplitudes(u,128)
        error=float(np.max(np.abs(full-large)))
        max_infinite_error=max(max_infinite_error,error)
        assert error<5e-13
        assert abs(np.linalg.norm(full)-1)<5e-13
    record("half_line_Bessel_solution_vs_large_matrix",cases=6,maximum_absolute_error=max_infinite_error)

    # Uniform bias guarantee: pure-state trace distance bounds every effect.
    max_bound_violation=0.0; bound_cases=0
    local_cases = 0
    max_local_excess = 0.0
    for u in np.linspace(0.1,6.,31):
        full=infinite_amplitudes(float(u),256)
        for d in range(2,41):
            finite=finite_amplitudes(d,float(u))
            # Stable distance bound avoids subtracting nearly equal numbers.
            norm_diff=np.sqrt(np.sum(np.abs(finite-full[:d])**2)+np.sum(np.abs(full[d:])**2))
            component = full[:d] - np.vdot(finite, full[:d]) * finite
            trace = np.hypot(np.linalg.norm(component), np.linalg.norm(full[d:]))
            assert trace <= norm_diff + 2e-12
            b=float(truncation_bound(d,float(u)))
            violation=float(trace-b)
            max_bound_violation=max(max_bound_violation,violation)
            assert violation<2e-11
            ev=abs(event_probability(finite,min(2,d))-event_probability(full,min(2,d)))
            for k in sorted({1, 2, d, max(1, d // 2)}):
                window_error = np.linalg.norm(finite[:k] - full[:k])
                order = 2*d-k+1
                assert window_error <= float(u)**order / math.factorial(order) + 2e-12
                observed = abs(event_probability(finite, k) - event_probability(full, k))
                local = float(event_bound(d, float(u), k))
                assert observed <= local + 2e-12
                max_local_excess = max(max_local_excess, observed - local)
                local_cases += 1
            assert ev<=b+2e-12
            bound_cases+=1
    record("uniform_walk_truncation_bound",cases=bound_cases,
           maximum_excess_over_bound=max_bound_violation,
           numerical_tolerance=2e-11)

    record("first_k_amplitude_and_event_bounds", cases=local_cases,
           maximum_excess_over_bound=max_local_excess, numerical_tolerance=2e-12)
    # Evaluate Duhamel's integrand directly: the elementary envelope must exceed
    # the numerical integral, independently of matrix propagation.
    integral_cases=0
    for d in [2,3,5,8,12,20]:
        for u in [0.1,1.,2.,4.,6.]:
            def integrand(z):
                if z==0: return 0.0
                vals=np.array([d*jv(d,2*z)/z,(d+1)*jv(d+1,2*z)/z])
                return float(np.linalg.norm(vals))
            integral,error=quad(integrand,0,u,epsabs=1e-13,epsrel=1e-12)
            raw=float(np.exp(d*np.log(u)-gammaln(d+1))
                      *np.sqrt(1+(u/d)**2))
            assert integral<=raw+1e-11
            integral_cases+=1
    record("Duhamel_integral_vs_factorial_envelope",cases=integral_cases)

    # Independent scalar optimisation of the dimensionless objective.
    max_objective_relative_error=0.; max_x_error=0.
    calibration_rows=[]
    for s in np.logspace(-9,7,97):
        # Optimise in logit(x), rather than using the quadratic or its root.
        def fn(z):
            x=1/(1+np.exp(-z))
            return np.log1p(s/x)-2*np.log1p(-x)
        fit=minimize_scalar(fn,bounds=(-30,5),method="bounded",options={"xatol":1e-12})
        numeric_x=1/(1+np.exp(-fit.x)); exact_x=float(calibration_x(s))
        predicted=float(calibration_penalty(s)); numerical=float(np.exp(fit.fun))
        rel=abs(predicted/numerical-1)
        max_objective_relative_error=max(max_objective_relative_error,rel)
        max_x_error=max(max_x_error,abs(numeric_x-exact_x))
        assert rel<2e-10
        assert 0<exact_x<1/3
        assert abs(2*exact_x**2+3*s*exact_x-s)<1e-8*max(1,s)
        calibration_rows.append(dict(s=float(s),closed_x=exact_x,numerical_x=numeric_x,
                                     closed_g=predicted,numerical_g=numerical))
    record("closed_calibration_law_vs_independent_minimisation",cases=97,
           maximum_relative_objective_error=max_objective_relative_error,
           maximum_absolute_drift_fraction_error=max_x_error)
    small_s=1e-14; large_s=1e12
    assert abs((float(calibration_penalty(small_s))-1)/(2*np.sqrt(2*small_s))-1)<1e-5
    assert abs(float(calibration_penalty(large_s))/large_s/(27/4)-1)<1e-10
    record("small_and_large_calibration_cost_asymptotics",cases=2)

    # General power-law drift condition is checked without the linear root.
    for alpha in [0.5,1.,1.5,2.]:
        for E,c,q in [(0.019,50.,1e-6),(0.1,3.,0.01),(0.005,1.,0.02)]:
            tmax=(E/q)**(1/alpha)
            def obj(y):
                tau=tmax/(1+np.exp(-y))
                return np.log1p(c/tau)-2*np.log(E-q*tau**alpha)
            fit=minimize_scalar(obj,bounds=(-20,10),method="bounded")
            tau=tmax/(1+np.exp(-fit.x))
            root=c*E-q*tau**alpha*(2*alpha*tau+(2*alpha+1)*c)
            assert abs(root)<2e-5*max(c*E,1e-6)
            assert q*tau**alpha/E<1/(2*alpha+1)+1e-6
    record("power_law_drift_stationarity",cases=12)

    # Check global tail certificates against much broader independent scans.
    global_cases=0
    for a in ["spatial","temporal"]:
        for objective in ["time","energy"]:
            for u in [0.2,1.,2.,4.]:
                cfg=copy.deepcopy(p);cfg["task"]["walk_time"]=u
                out=optimise_dimension(a,cfg,objective)
                dims=np.arange(2,2001)
                cost=relaxed_cost(a,dims,cfg,objective)["cost"]
                assert int(dims[np.argmin(cost)])==out["dimension"]
                assert abs(float(np.min(cost))/out["relaxed_cost"]-1)<1e-12
                floors=relaxed_cost(a,dims,cfg,objective,use_zero_bias=True)["cost"]
                assert np.all(np.diff(floors)>=-1e-8)
                assert out["certificate_floor"]>out["relaxed_cost"]
                global_cases+=1
    record("global_dimension_certificates_vs_2000_mode_scan",cases=global_cases)

    summary=json.loads((ROOT/"results/summary.json").read_text())
    record("task_maps_vs_adaptive_dimension_search", **verify_maps(p, summary))

    # Finite-job overhead: exact distribution and Monte Carlo agree.
    max_finite_mc_z=0.;wall_rows=[]
    repeats=30000
    for a in ["spatial","temporal"]:
        for objective in ["time","energy"]:
            sched=summary["optima"][a][objective]["schedule"]
            finite=exact_finite_job(sched)
            assert sched["time_lower"]-1e-7<=finite["expected_time"]<=sched["time_upper"]+1e-7
            assert sched["energy_lower"]-1e-7<=finite["expected_energy"]<=sched["energy_upper"]+1e-7
            assert finite["omitted_calibrations_bound"]<1e-8
            N,B,pdet=sched["samples"],sched["B"],sched["detection_probability"]
            attempts=rng.negative_binomial(N,pdet,size=repeats)+N
            calibrations=(attempts+B-1)//B
            wall=sched["program_time"]+attempts*sched["interval"]+calibrations*sched["calibration_time"]
            se=float(np.std(wall,ddof=1)/np.sqrt(repeats))
            z=abs(float(np.mean(wall))-finite["expected_time"])/se
            max_finite_mc_z=max(max_finite_mc_z,z)
            assert z<5
            wall_rows.append(dict(architecture=a,objective=objective,repetitions=repeats,
                                 exact_expected_time=finite["expected_time"],
                                 Monte_Carlo_mean=float(np.mean(wall)),standard_error=se,z_score=z))
    record("finite_job_negative_binomial_expectation_and_Monte_Carlo",cases=4,
           repetitions_per_case=repeats,maximum_standard_error_discrepancy=max_finite_mc_z)

    # Honest coverage diagnostic with a worst-envelope, constant bias. The
    # concentration guarantee is analytical; this is a reproducible sanity check.
    coverage_rows=[]
    theta=summary["task_target"]
    for a in ["spatial","temporal"]:
        sched=summary["optima"][a]["time"]["schedule"]
        d=sched["dimension"]
        ideal=event_probability(finite_amplitudes(d,p["task"]["walk_time"]),p["task"]["measured_sites"])
        res=relaxed_cost(a,d,p)
        bias_allowance=p["task"]["static_bias"]+float(res["drift"])*sched["tau"]
        for sign in [-1,1]:
            mu=float(np.clip(ideal+sign*bias_allowance,0,1))
            ns=sched["samples"]; estimates=rng.binomial(ns,mu,size=repeats)/ns
            failures=int(np.sum(np.abs(estimates-theta)>p["task"]["epsilon"]))
            upper95=float(beta.ppf(0.95,failures+1,repeats-failures)) if failures<repeats else 1.
            assert upper95<p["task"]["delta"]
            coverage_rows.append(dict(architecture=a,bias_sign=sign,samples=ns,repetitions=repeats,
                                      failures=failures,one_sided_95_percent_upper_failure_rate=upper95))
    record("Bernoulli_coverage_with_envelope_bias",cases=4,repetitions_per_case=repeats)

    # Simple counterexample to treating differential loss as pure erasure.
    unequal_loss_probability=1/(1+0.9)
    unequal_loss_bias=unequal_loss_probability-0.5
    assert unequal_loss_bias>p["task"]["epsilon"]
    record("differential_loss_requires_a_bias_budget",intensity_transmissions=[1.,0.9],
           conditional_probability=unequal_loss_probability,bias=unequal_loss_bias)

    import csv
    for filename,rows in [("calibration_checks.csv",calibration_rows),
                          ("finite_job_checks.csv",wall_rows),("coverage_checks.csv",coverage_rows)]:
        with (ROOT/"results"/filename).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(all_passed=True,check_groups=len(checks),checks=checks,
                python=sys.version,platform=platform.platform(),random_seed=p["random_seed"],
                wolfram_invoked_by_this_script=False,
                interpretation="Numerical verification of a theoretical model, not experimental data or proof of novelty.")
    (ROOT/"results/verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(dict(all_passed=True,check_groups=len(checks),
                          walk_bound_cases=bound_cases,maximum_calibration_relative_error=max_objective_relative_error,
                          maximum_finite_MC_z=max_finite_mc_z),indent=2))


if __name__=="__main__":
    main()
