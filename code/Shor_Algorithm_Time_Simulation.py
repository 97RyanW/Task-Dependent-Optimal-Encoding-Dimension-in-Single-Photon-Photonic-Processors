# Abstract step count for Shor's algorithm as dimension scales

import numpy as np
import matplotlib.pyplot as plt
from math import ceil, log2, log

m0 = 15
a = 7

n = ceil(log2(m0))
t = 2*n + 1
Q = t + n

P_target = 0.99

epsilon = 0.01
delta = 0.01
tau = 0.001
epsilon_max = 0.01

p0 = 0.001
gamma = 0.001

c = 299792458
ng = 1.468
tau0 = 1e-6
T = 1e-9
ki = 2.3e-5
L_fixed = 0.5
B = 4

tau_setup_1q = 2e-6
tau_setup_2q = 3e-6
tau_setup_switch = 0.5e-6

tau_cal_1q = 10e-6
tau_cal_2q = 15e-6
tau_cal_switch = 2e-6

tau_cf_unit = 1e-9
tau_verify_unit = 1e-9

N_mod_1q = 0
N_mod_2q = 0

N_1q_Shor = 2*t + N_mod_1q
N_2q_Shor = t*(t-1)//2 + N_mod_2q

N_error_channels = N_1q_Shor + N_2q_Shor

N_values = np.arange(1, Q+1)
d_values = 2**N_values

def multiplicative_order(a, m):
    x = 1
    for r in range(1, m+1):
        x = (x*a) % m
        if x == 1:
            return r
    raise ValueError("Multiplicative order not found")

def euler_phi(r):
    result = r
    p = 2

    while p*p <= r:
        if r % p == 0:
            while r % p == 0:
                r //= p
            result -= result/p
        p += 1

    if r > 1:
        result -= result/r

    return result

r = multiplicative_order(a, m0)
p_good = euler_phi(r)/r

N_det = ceil(log(1-P_target)/log(1-p_good))

def p_noise(d):
    return p0 + gamma*log2(d)

def channel_probability(d):
    return 1-(1-p_noise(d))**(1/N_error_channels)

def state_fidelity(d):
    p = channel_probability(d)
    F = 1.0

    for _ in range(N_error_channels):
        F = (1-p)*F+p/d

    return F

def epsilon_total(d):
    return 1-state_fidelity(d)

def fidelity_admissible(d):
    return epsilon_total(d) <= epsilon_max

def number_of_photons(N):
    return ceil(Q/N)

def processing_loop_length(d):
    return (c/ng)*d*T

def effective_optical_length(d, N):
    M = number_of_photons(N)
    return M*(L_fixed+processing_loop_length(d))

def setup_operations(N):
    M = number_of_photons(N)

    return (
        [tau_setup_1q]*(M*N)
        + [tau_setup_2q]*(M*N)
        + [tau_setup_switch]*(2*M)
    )

def S_setup(N):
    return sum(setup_operations(N))/tau0

def calibration_operations(N):
    M = number_of_photons(N)

    return (
        [tau_cal_1q]*(M*N)
        + [tau_cal_2q]*(M*N)
        + [tau_cal_switch]*(2*M)
    )

def calibration_paths(N):
    return [[operation] for operation in calibration_operations(N)]

def calibration_distribution(N):
    S = len(calibration_operations(N))
    return {S: 1.0}

def S_calibration(N):
    distribution = calibration_distribution(N)

    expected_batches = sum(
        probability*ceil(S/B)
        for S, probability in distribution.items()
    )

    paths = calibration_paths(N)

    critical_path = max(
        sum(path) for path in paths
    )

    return expected_batches*critical_path/tau0

def S_execution(d, N):
    L = effective_optical_length(d, N)
    N_q = N

    return (
        N_det*np.exp(2*ki*L)
        * T*(1+2**N_q)/tau0
    )

def b_d(d):
    return 0.0

def h_0_a(d):
    return 0.0

def q_a(d):
    return 1.0

def E_a(d):
    return epsilon-b_d(d)-h_0_a(d)

def admissible(d):
    E = E_a(d)
    q = q_a(d)

    return E > 0 and q > 0 and 0 < tau < E/q

def sampling_count(d):
    E = E_a(d)
    q = q_a(d)

    if not admissible(d):
        return np.inf

    K = 0.5*log(2/delta)

    return ceil(K/(E-q*tau)**2)

def S_est(N, d):
    E = sampling_count(d)

    return (
        E*(tau_cf_unit*t**2+tau_verify_unit*n**3)
        /tau0
    )

def S_total(N, d):
    return (
        S_setup(N)
        + S_calibration(N)
        + S_execution(d, N)
        + S_est(N, d)
    )

setup_values = np.full(len(N_values), np.nan)
cal_values = np.full(len(N_values), np.nan)
exec_values = np.full(len(N_values), np.nan)
est_values = np.full(len(N_values), np.nan)
total_values = np.full(len(N_values), np.nan)

fidelity_values = np.full(len(N_values), np.nan)
error_values = np.full(len(N_values), np.nan)

for i, N in enumerate(N_values):
    d = d_values[i]

    fidelity_values[i] = state_fidelity(d)
    error_values[i] = epsilon_total(d)

    if admissible(d) and fidelity_admissible(d):
        setup_values[i] = S_setup(N)
        cal_values[i] = S_calibration(N)
        exec_values[i] = S_execution(d, N)
        est_values[i] = S_est(N, d)
        total_values[i] = S_total(N, d)

if np.all(np.isnan(total_values)):
    raise ValueError(
        "No encoding dimension satisfies both error constraints."
    )

idx = np.nanargmin(total_values)

N_opt = N_values[idx]
d_opt = d_values[idx]

print("\nSHOR PHOTONIC QPU SIMULATION")
print("="*45)

print(f"Factoring integer:          {m0}")
print(f"Base:                       {a}")
print(f"Multiplicative order:       {r}")
print(f"Control qubits:             {t}")
print(f"Target qubits:              {n}")
print(f"Total logical qubits:       {Q}")
print(f"Required detections:        {N_det}")

print("\nERROR CONSTRAINTS")
print("-"*45)
print(f"Epsilon:                    {epsilon}")
print(f"Delta:                      {delta}")
print(f"Tau:                        {tau}")
print(f"Maximum infidelity:         {epsilon_max}")
print(f"Allowed dimensions:         {np.sum(~np.isnan(total_values))}")
print(f"Evaluated dimensions:       {len(d_values)}")
print(f"Maximum dimension:          {d_values[-1]}")

print("\nQUANTUM STATE FIDELITY")
print("-"*45)
print(f"Optimal fidelity:           {fidelity_values[idx]:.8f}")
print(f"Optimal infidelity:         {error_values[idx]:.8f}")
print(f"Required fidelity:          {1-epsilon_max:.8f}")
print(f"Fidelity constraint:        {fidelity_admissible(d_opt)}")

print("\nOPTIMAL ENCODING")
print("-"*45)
print(f"N:                          {N_opt}")
print(f"d:                          {d_opt}")
print(f"Number of photons:          {number_of_photons(N_opt)}")
print(f"Error allowance:            {E_a(d_opt):.6f}")
print(f"Sampling count:             {sampling_count(d_opt)}")
print(f"Minimum S_total:            {total_values[idx]:.6f}")

print("\nSHOR LOGICAL GATE COUNTS")
print("-"*45)
print(f"Single-qubit gate calls:    {N_1q_Shor}")
print(f"Two-qubit gate calls:       {N_2q_Shor}")
print(f"Error channels:             {N_error_channels}")

plt.figure(figsize=(10, 6))

plt.plot(
    d_values,
    total_values,
    marker='o',
    label=r'$S_{\mathrm{total}}(d)$'
)

plt.axvline(
    d_opt,
    linestyle='--',
    label=f'Optimal dimension: d={d_opt}'
)

plt.xlabel("Encoding dimension d")
plt.ylabel(r"$S_{\mathrm{total}}(d)$")
plt.title("Total Step Count Cost of Shor's Algorithm")
plt.xscale("log", base=2)
plt.xlim(2, 8192)
plt.xticks(d_values, [str(d) for d in d_values], rotation=45)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))

plt.plot(d_values, setup_values, marker='o', label="Setup")
plt.plot(d_values, cal_values, marker='o', label="Calibration")
plt.plot(d_values, exec_values, marker='o', label="Execution")
plt.plot(d_values, est_values, marker='o', label="Estimation")

plt.xscale("log", base=2)
plt.xlim(2, 8192)
plt.xlabel("Encoding dimension")
plt.ylabel("Normalised cost")
plt.title("Individual Contributions to S_total")
plt.xticks(d_values, [str(d) for d in d_values], rotation=45)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))

plt.plot(
    d_values,
    fidelity_values,
    marker='o',
    label=r'$F(\rho_d^{ideal},\rho_d^{actual})$'
)

plt.axhline(
    1-epsilon_max,
    linestyle='--',
    label='Minimum permitted fidelity'
)

plt.axvline(
    d_opt,
    linestyle=':',
    label=f'Optimal dimension: d={d_opt}'
)

plt.xlabel("Encoding dimension d")
plt.ylabel("Quantum State Fidelity")
plt.title("Dimension-Dependent Quantum State Fidelity")
plt.xscale("log", base=2)
plt.xlim(2, 8192)
plt.xticks(d_values, [str(d) for d in d_values], rotation=45)
plt.ylim(0.98, 1.001)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

print("\nCOST BREAKDOWN")
print("="*125)

print(
    f"{'N':>4} {'d':>8} {'M':>5} "
    f"{'Fidelity':>12} {'Infidelity':>12} "
    f"{'Setup':>12} {'Cal':>12} "
    f"{'Exec':>12} {'Est':>12} {'Total':>12}"
)

for i, N in enumerate(N_values):
    print(
        f"{N:4d} "
        f"{d_values[i]:8d} "
        f"{number_of_photons(N):5d} "
        f"{fidelity_values[i]:12.6f} "
        f"{error_values[i]:12.6f} "
        f"{setup_values[i]:12.4f} "
        f"{cal_values[i]:12.4f} "
        f"{exec_values[i]:12.4f} "
        f"{est_values[i]:12.4f} "
        f"{total_values[i]:12.4f}"
    )
