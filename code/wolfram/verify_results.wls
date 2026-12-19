#!/usr/bin/env wolframscript
(* ::Package:: *)

(* Independent Wolfram Language verification.
   Run on macOS: wolframscript -file code/wolfram/verify_results.wls
   This script creates results/wolfram_verification.json only when executed. *)

ClearAll["Global`*"];
root = ExpandFileName[FileNameJoin[{DirectoryName[$InputFileName], "..", ".."}]];
params = Import[FileNameJoin[{root, "results", "parameters.json"}], "RawJSON"];
params = params /. r_Real :> Rationalize[r, 10^-12];
pythonSummary = Import[FileNameJoin[{root, "results", "summary.json"}], "RawJSON"];
checks = {};
assert[name_String, condition_] := If[TrueQ[condition],
  AppendTo[checks, <|"name" -> name, "passed" -> True|>],
  Print["FAILED: ", name]; If[$FrontEnd === Null, Exit[1], Abort[]]];

(* Algebraic verification is independent of the numerical Python root. *)
xExpr = (Sqrt[9 s^2 + 8 s] - 3 s)/4;
gExpr = (1 + s/xExpr)/(1 - xExpr)^2;
assert["calibration quadratic", FullSimplify[2 xExpr^2 + 3 s xExpr - s,
  Assumptions -> s > 0] == 0];
assert["small-cost coefficient", FullSimplify[
  Limit[(gExpr - 1)/Sqrt[s], s -> 0, Direction -> "FromAbove"] == 2 Sqrt[2]]];
assert["large-cost coefficient", FullSimplify[Limit[gExpr/s, s -> Infinity] == 27/4]];
assert["drift fraction upper limit", FullSimplify[Limit[xExpr, s -> Infinity] == 1/3]];
derivative = D[Log[(1 + c/tau)/(e - q tau^alpha)^2], tau];
assert["power-law drift stationarity", FullSimplify[
 derivative tau (tau + c) (e - q tau^alpha) -
 (q tau^alpha (2 alpha tau + (2 alpha + 1) c) - c e),
 Assumptions -> {tau > 0, c > 0, e > 0, q > 0, alpha > 0, e > q tau^alpha}] == 0];
assert["integrated factorial envelope", FullSimplify[
 Integrate[z^(d - 1)/Factorial[d - 1], {z, 0, u},
  Assumptions -> {u > 0, d > 0}] == u^d/Factorial[d],
 Assumptions -> {u > 0, d > 0}]];

bound[n_Integer, u_] := Min[1, u^n/Factorial[n] Sqrt[1 + (u/n)^2]];
eventBound[n_Integer, u_, k_Integer] :=
  Min[bound[n, u], 2 u^(2 n - k + 1)/Factorial[2 n - k + 1]];
halfAmplitude[n_Integer, u_] := (-I)^n (n + 1) BesselJ[n + 1, 2 u]/u;
chain[n_Integer] := Normal[SparseArray[
 {Band[{1, 2}] -> 1, Band[{2, 1}] -> 1}, {n, n}]];
walkRows = {{"u", "d", "finiteProbability", "halfLineProbability", "bias", "bound", "eventBound"}};
Do[
 psi = MatrixExp[-I N[u, 90] chain[n]] . UnitVector[n, 1];
 half = N[Table[halfAmplitude[j, u], {j, 0, n - 1}], 90];
 target = Total[Abs[half[[1 ;; 2]]]^2];
 finite = Total[Abs[psi[[1 ;; 2]]]^2];
 overlap = Conjugate[psi] . half;
 distance = Sqrt[Max[0, 1 - Abs[overlap]^2]];
 assert["walk norm u=" <> ToString[u] <> " d=" <> ToString[n],
   Abs[Conjugate[psi] . psi - 1] < 10^-45];
 assert["walk bound u=" <> ToString[u] <> " d=" <> ToString[n],
   distance <= N[bound[n, u], 60] + 10^-40];
 assert["event bound u=" <> ToString[u] <> " d=" <> ToString[n],
   Abs[finite - target] <= N[eventBound[n, u, 2], 70] + 10^-62];
 AppendTo[walkRows, N[{u, n, finite, target, Abs[finite - target], bound[n, u],
   eventBound[n, u, 2]}, 30]],
 {u, {1, 2, 4}}, {n, 2, 24}];

xStar[z_] := 2/(3 + Sqrt[9 + 8/z]);
gStar[z_] := (1 + z/xStar[z])/(1 - xStar[z])^2;
cost[a_String, n_Integer, objective_String, rule_String] := Module[
 {common, cfg, settings, interval, pdet, cal, drift, power, pcal, setup, eleft, ceff, pref, ss, u},
 common = params["common"]; cfg = params[a]; settings = n (n - 1);
 If[a == "spatial",
  interval = 1;
  pdet = common["eta0"] 10^(-cfg["loss_db_per_layer"] n/10);
  cal = cfg["calibration_base"] + cfg["calibration_per_setting"] settings;
  power = cfg["base_power"] + cfg["power_per_setting"] settings,
  interval = Max[1, n/cfg["bins_per_reference_interval"]];
  pdet = common["eta0"] 10^(-cfg["loss_db_per_stage"] (n - 1)/10);
  cal = cfg["calibration_base"] + cfg["calibration_per_stage"] (n - 1) +
    cfg["dynamic_setting_cost"] settings;
  power = cfg["base_power"] + cfg["power_per_stage"] (n - 1)];
 drift = common["drift_per_layer"] cfg["drift_multiplier"] n;
 u = params["task"]["walk_time"];
 eleft = params["task"]["epsilon"] - params["task"]["static_bias"] -
   If[rule == "optima", bound[n, u], eventBound[n, u, params["task"]["measured_sites"]]];
 If[eleft <= 0, Return[Infinity]];
 setup = common["program_time_per_setting"] settings;
 pcal = cfg["calibration_power"];
 If[objective == "time", ceff = cal; pref = interval/pdet,
  ceff = cal pcal/power; pref = interval power/pdet;
  setup = setup common["program_power"]];
 ss = ceff drift/eleft;
 N[setup + Log[2/params["task"]["delta"]]/2 pref/eleft^2 gStar[ss], 50]];

optima = Association[];
Do[
 values = Table[cost[a, n, objective, rule], {n, 2, 64}];
 bestIndex = First[Ordering[values, 1]];
 bestD = bestIndex + 1; bestValue = values[[bestIndex]];
 reference = pythonSummary[rule][a][objective];
 assert["dimension comparison " <> rule <> " " <> a <> " " <> objective,
  bestD == reference["dimension"]];
 assert["cost comparison " <> rule <> " " <> a <> " " <> objective,
  Abs[bestValue/reference["relaxed_cost"] - 1] < 10^-10];
 AssociateTo[optima, rule <> "_" <> a <> "_" <> objective ->
   <|"dimension" -> bestD, "relaxed_cost" -> N[bestValue, 20]|>],
 {rule, {"optima", "event_optima"}}, {a, {"spatial", "temporal"}}, {objective, {"time", "energy"}}];

out = <|"executed" -> True, "all_passed" -> True,
 "wolfram_version" -> $Version, "system" -> $System,
 "walk_precision_digits" -> 90, "check_count" -> Length[checks],
 "checks" -> checks, "optima" -> optima,
 "note" -> "The Wolfram script checks the walk, calibration and relaxed optima for both bounds."|>;
Export[FileNameJoin[{root, "results", "wolfram_walk_checks.csv"}], walkRows, "CSV"];
Export[FileNameJoin[{root, "results", "wolfram_verification.json"}], out, "RawJSON"];
Print["All ", Length[checks], " Wolfram checks passed."];
If[$FrontEnd === Null, Exit[0]];
