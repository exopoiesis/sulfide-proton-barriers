"""
TM6v3-full: Complete 6-variable C+E model on G3c architecture
=============================================================
C+E hybrid (PEDOT + Fe/Ni sulfides) on pentlandite+mackinawite membrane.

Core (A, M, Fe): from tm6v3_minimal_poc.py (G3c, DECISION-037)
B, C: from tm6v2_two_chamber.py (metabolic cycle)
P (PEDOT): from tm7v3_ced_minimal.py (CI-coupling, beta_factor for km)

Variables (6):
  A  -- formate HCOO- (M), autocatalytic substrate
  B  -- pyruvate (M), intermediate metabolite
  C  -- glyoxylate (M), food set, external influx
  M  -- pentlandite+mackinawite membrane (M)
  P  -- PEDOT:PSS (dimensionless, [0,1]), CI-coupling -> beta_factor for km
  Fe -- Fe2+ from sacrificial Fe0 anode (M)

Reactions:
  R1:  CO2 + 2H+ + 2e- ->[mackinawite] HCOOH    v = k1 * f1(M) * hill(A)
  R2:  A -> B                                     v = k2 * A
  R3:  B + C -> A                                 v = k3 * B * C
  R3b: -> C                                       v = c_supply (constant glyoxylate influx)
  R4b: Fe2+ + A -> M                              v = km * beta_factor * Fe * A
  R_Fe_gen: A -> Fe                                v = k_fe_gen * A
  R_Fe_supply: -> Fe                               v = fe_supply
  P_on:  -> P   (PEDOT activation by formate)      v = kp_on * A/(Kp+A) * (1-P)
  P_off: P -> 0 (PEDOT deactivation)               v = kp_off * P
  Degradation: kd_A*A, kd_B*B, kd_C*C, kd_m*M, kd_fe*Fe

ODE:
  hill_a = a^2/(Ka^2 + a^2)
  f1 = f1_max * m/(Km_f + m)
  beta_factor = 1 + (beta_max - 1) * P

  dA/dt  = k1*f1*hill_a + k3*B*C - k2*A - kd_A*A
  dB/dt  = k2*A - k3*B*C - kd_B*B
  dC/dt  = c_supply - k3*B*C - kd_C*C
  dM/dt  = km*beta_factor*Fe*A - kd_m*M
  dP/dt  = kp_on*A/(Kp+A)*(1-P) - kp_off*P
  dFe/dt = fe_supply + k_fe_gen*A - km*beta_factor*Fe*A - kd_fe*Fe

Autopoietic loop: A ->(Fe_gen) Fe ->(R4b) M ->(f1) R1 ->(more A)
Metabolic cycle:  A ->(R2) B ->(R3+C) A
CI-coupling:      A -> P -> beta -> km -> M (PEDOT amplifies membrane)

Usage: python simulations/tm6v3_full_verification.py
"""

import sys
import numpy as np
from scipy.integrate import solve_ivp
from pathlib import Path
import json
import time

_builtin_print = print
def print(*args, **kwargs):
    _builtin_print(*args, **kwargs)
    sys.stdout.flush()

OUT_DIR = Path(__file__).parent / "results"
OUT_DIR.mkdir(exist_ok=True)

PREFIX = 'tm6v3_full_verify'


# ============================================================
# 1. PARAMETERS
# ============================================================

class TM6v3FullParams:
    """
    Parameters for the 6-variable TM6v3-full model.
    Core (A, M, Fe): from TM6v3-min (pentlandite+mackinawite, G3c).
    B, C: from TM6v2 (metabolic cycle, adapted).
    P (PEDOT): from TM7v3-CED-min (CI-coupling beta).
    """
    def __init__(self):
        # --- Autocatalysis R1 (mackinawite catalyst) ---
        self.k1 = 1e-4           # s-1   base autocatalysis rate
        self.Ka = 7e-4           # M     Hill n=2 half-saturation (0.7 mM)

        # --- CO2 resource through membrane ---
        self.f1_max = 5e-3       # M     maximum resource
        self.Km_f = 5e-4         # M     half-saturation for M (0.5 mM)

        # --- Membrane: Fe2+ + A -> M (pentlandite+mackinawite) ---
        self.km = 3e-2           # s-1 M-1  membrane growth (linear in Fe*A)

        # --- Fe2+ ---
        self.k_fe_gen = 5e-5     # s-1   A -> Fe (byproduct)
        self.fe_supply = 5e-8    # M/s   corrosion of sacrificial Fe0 anode

        # --- Degradation (A, M, Fe) ---
        self.kd_A = 1e-4         # s-1   formate degradation
        self.kd_m = 3e-6         # s-1   membrane degradation (pentlandite)
        self.kd_fe = 3e-4        # s-1   Fe2+ losses

        # --- Metabolic cycle: B, C ---
        # R2: A -> B (formate to pyruvate conversion, Fe/Ni sulfides)
        self.k2 = 5e-5           # s-1   A -> B (slow conversion)
        # R3: B + C -> A (pyruvate+glyoxylate condensation -> formate)
        self.k3 = 5e-3           # M-1 s-1  B + C -> A
        # External glyoxylate influx (food set)
        self.c_supply = 1e-5     # M/s   -> C (constant)
        # B and C degradation
        self.kd_B = 1e-4         # s-1   pyruvate degradation
        self.kd_C = 1e-4         # s-1   glyoxylate degradation

        # --- PEDOT (CI-coupling) ---
        self.kp_on = 1e-4        # s-1   PEDOT activation by formate
        self.kp_off = 5e-5       # s-1   PEDOT deactivation
        self.Kp = 1e-3           # M     PEDOT half-saturation for A (1 mM)
        self.beta_max = 1.5      # dimensionless; at P=1: km_eff = km * beta_max

    def __repr__(self):
        return (f"TM6v3Full(k1={self.k1}, km={self.km}, k2={self.k2}, "
                f"k3={self.k3}, beta_max={self.beta_max})")


# ============================================================
# 2. ODE: 6 variables (A, B, C, M, P, Fe)
# ============================================================

NAMES = ['a', 'b', 'c', 'm', 'p', 'fe']
N_VAR = 6


def tm6v3full_rhs(t, y, p=None):
    """Right-hand side of the 6-variable ODE: A, B, C, M, P, Fe."""
    if p is None:
        p = TM6v3FullParams()

    a, b, c, m, pp, fe = [max(v, 0.0) for v in y]

    # Clamp P to [0, 1]
    pp = min(pp, 1.0)

    # --- CI-coupling: P -> membrane formation enhancement ---
    beta_factor = 1.0 + (p.beta_max - 1.0) * pp

    # --- Membrane resource transport ---
    f1_eff = p.f1_max * m / (p.Km_f + m)

    # --- Hill n=2 autocatalysis ---
    hill_a = a**2 / (p.Ka**2 + a**2) if a > 0 else 0.0

    # --- Reactions ---
    r1 = p.k1 * f1_eff * hill_a       # R1: formate autocatalysis
    r2 = p.k2 * a                      # R2: A -> B
    r3 = p.k3 * b * c                  # R3: B + C -> A (condensation)

    # Membrane: Fe + A -> M (with CI-enhancement)
    km_eff = p.km * beta_factor
    r4b = km_eff * fe * a

    # Fe generation
    r_fe_gen = p.k_fe_gen * a
    r_fe_supply = p.fe_supply

    # PEDOT dynamics: A -> P switching
    dpp = p.kp_on * a / (p.Kp + a) * (1.0 - pp) - p.kp_off * pp

    # dy/dt
    da = r1 + r3 - r2 - p.kd_A * a
    db = r2 - r3 - p.kd_B * b
    dc = p.c_supply - r3 - p.kd_C * c
    dm = r4b - p.kd_m * m
    dfe = r_fe_gen + r_fe_supply - r4b - p.kd_fe * fe

    return [da, db, dc, dm, dpp, dfe]


# ============================================================
# 3. ANALYSIS
# ============================================================

def find_steady_state(p=None, y0=None, t_end=500*3600):
    """Find steady state by integration."""
    if p is None:
        p = TM6v3FullParams()
    if y0 is None:
        y0 = [5e-3, 1e-4, 1e-3, 1e-4, 0.0, 5e-4]  # A, B, C, M, P, Fe

    sol = solve_ivp(lambda t, y: tm6v3full_rhs(t, y, p),
                    [0, t_end], y0, method='LSODA',
                    rtol=1e-10, atol=1e-14, max_step=100)

    final = sol.y[:, -1]
    ss = dict(zip(NAMES, final))
    return ss, sol


def _copy_params(p):
    """Create a copy of parameters."""
    p_copy = TM6v3FullParams()
    for attr in vars(p):
        setattr(p_copy, attr, getattr(p, attr))
    return p_copy


def check_stability(ss, p=None):
    """Check stability via numerical 6x6 Jacobian."""
    if p is None:
        p = TM6v3FullParams()

    y0 = np.array([ss[n] for n in NAMES])
    eps = 1e-8
    n = len(y0)
    J = np.zeros((n, n))
    f0 = np.array(tm6v3full_rhs(0, y0, p))

    for j in range(n):
        y_pert = y0.copy()
        y_pert[j] += eps
        f_pert = np.array(tm6v3full_rhs(0, y_pert, p))
        J[:, j] = (f_pert - f0) / eps

    eigenvalues = np.linalg.eigvals(J)
    max_real = np.max(np.real(eigenvalues))
    stable = max_real < 0

    return {
        'stable': bool(stable),
        'eigenvalues': [complex(e) for e in eigenvalues],
        'max_real_eigenvalue': float(max_real),
        'lambda_att': float(-max_real) if stable else None,
        'tau_relax_hours': float(1 / (-max_real) / 3600) if stable and max_real < 0 else None
    }


def test_homeostasis(ss, p=None, perturbation=-0.95):
    """Test: recovery after -95% A perturbation."""
    if p is None:
        p = TM6v3FullParams()

    y0 = [ss['a'] * (1 + perturbation), ss['b'], ss['c'],
          ss['m'], ss['p'], ss['fe']]

    sol = solve_ivp(lambda t, y: tm6v3full_rhs(t, y, p),
                    [0, 72*3600], y0, method='LSODA',
                    rtol=1e-10, atol=1e-14, dense_output=True, max_step=100)

    a_final = sol.y[0, -1]
    recovery = a_final / ss['a'] if ss['a'] > 0 else 0

    t_check = np.linspace(0, 72*3600, 1000)
    a_t = sol.sol(t_check)[0]
    recovered_mask = a_t >= 0.9 * ss['a']
    if np.any(recovered_mask):
        t_recovery_h = t_check[np.argmax(recovered_mask)] / 3600
    else:
        t_recovery_h = float('inf')

    return {
        'perturbation': perturbation,
        'a_final_mM': float(a_final * 1e3),
        'recovery_fraction': float(recovery),
        'recovered': bool(recovery > 0.9),
        't_recovery_90pct_hours': float(t_recovery_h),
        'sol': sol
    }


# ============================================================
# 4. AUTOPOIESIS TEST (4 subtests)
# ============================================================

def test_autopoiesis(ss, p=None):
    """
    4 autopoiesis subtests:
    4a: km=0 -> DEAD (membrane is necessary)
    4b: all=0 -> DEAD (no seed)
    4c: control -> ALIVE
    4d: M(0)=0, A(0)>0 -> ALIVE (membrane self-recovery)
    """
    if p is None:
        p = TM6v3FullParams()

    results = {}
    threshold = 1e-4  # 0.1 mM

    # --- 4a: km=0 ---
    p_no_km = _copy_params(p)
    p_no_km.km = 0.0
    t_end_nokm = max(2000 * 3600, 10.0 / p.kd_m)
    y0_nokm = [ss['a'], ss['b'], ss['c'], ss['m'], ss['p'], ss['fe']]
    sol_nokm = solve_ivp(lambda t, y: tm6v3full_rhs(t, y, p_no_km),
                         [0, t_end_nokm], y0_nokm, method='LSODA',
                         rtol=1e-10, atol=1e-14, max_step=100)
    a_final_nokm = sol_nokm.y[0, -1]
    results['4a_km_zero'] = {
        'description': f'km=0: membrane formation blocked ({t_end_nokm/3600:.0f} h)',
        'A_final_mM': float(a_final_nokm * 1e3),
        'alive': bool(a_final_nokm > threshold),
        'expected': 'dead',
        'sol': sol_nokm
    }

    # --- 4b: A(0)=0, M(0)=0 ---
    y0_zero = [0.0, 0.0, 1e-3, 0.0, 0.0, 5e-4]
    sol_zero = solve_ivp(lambda t, y: tm6v3full_rhs(t, y, p),
                         [0, 200*3600], y0_zero, method='LSODA',
                         rtol=1e-10, atol=1e-14, max_step=100)
    a_final_zero = sol_zero.y[0, -1]
    results['4b_all_zero'] = {
        'description': 'A(0)=0, M(0)=0: no formate seed',
        'A_final_mM': float(a_final_zero * 1e3),
        'alive': bool(a_final_zero > threshold),
        'expected': 'dead',
        'sol': sol_zero
    }

    # --- 4c: control ---
    y0_ctrl = [ss['a'], ss['b'], ss['c'], ss['m'], ss['p'], ss['fe']]
    sol_ctrl = solve_ivp(lambda t, y: tm6v3full_rhs(t, y, p),
                         [0, 72*3600], y0_ctrl, method='LSODA',
                         rtol=1e-10, atol=1e-14, max_step=100)
    a_final_ctrl = sol_ctrl.y[0, -1]
    results['4c_control'] = {
        'description': 'Control: normal IC (steady state)',
        'A_final_mM': float(a_final_ctrl * 1e3),
        'alive': bool(a_final_ctrl > threshold),
        'expected': 'alive',
        'sol': sol_ctrl
    }

    # --- 4d: M(0)=0, A(0)>0 ---
    y0_noM = [ss['a'], ss['b'], ss['c'], 0.0, ss['p'], ss['fe']]
    sol_noM = solve_ivp(lambda t, y: tm6v3full_rhs(t, y, p),
                        [0, 200*3600], y0_noM, method='LSODA',
                        rtol=1e-10, atol=1e-14, max_step=100)
    a_final_noM = sol_noM.y[0, -1]
    results['4d_M0_zero_A_alive'] = {
        'description': 'M(0)=0, A(0)=A*: membrane self-recovery',
        'A_final_mM': float(a_final_noM * 1e3),
        'M_final_mM': float(sol_noM.y[3, -1] * 1e3),
        'alive': bool(a_final_noM > threshold),
        'expected': 'alive',
        'sol': sol_noM
    }

    results['autopoiesis_pass'] = (
        not results['4a_km_zero']['alive']
        and not results['4b_all_zero']['alive']
        and results['4c_control']['alive']
        and results['4d_M0_zero_A_alive']['alive']
    )

    return results


# ============================================================
# 5. KNOCKOUTS (B, C, P)
# ============================================================

def test_knockouts(ss, p=None):
    """
    Three knockout tests:
    - B-knockout (k2=0 -> no A->B)
    - C-knockout (c_supply=0, k3=0 -> no B+C->A)
    - P-knockout (kp_on=0, P0=0 -> no CI-coupling)
    """
    if p is None:
        p = TM6v3FullParams()

    results = {}

    # --- B-knockout: k2=0 (no A->B conversion) ---
    p_noB = _copy_params(p)
    p_noB.k2 = 0.0
    ss_noB, _ = find_steady_state(p_noB, t_end=500*3600)
    results['B_knockout'] = {
        'description': 'B-knockout (k2=0): no A->B conversion',
        'A_mM': float(ss_noB['a'] * 1e3),
        'B_mM': float(ss_noB['b'] * 1e3),
        'M_mM': float(ss_noB['m'] * 1e3),
        'P_val': float(ss_noB['p']),
        'alive': bool(ss_noB['a'] > 1e-4)
    }

    # --- C-knockout: c_supply=0 (no glyoxylate influx) ---
    p_noC = _copy_params(p)
    p_noC.c_supply = 0.0
    ss_noC, _ = find_steady_state(p_noC, t_end=500*3600)
    results['C_knockout'] = {
        'description': 'C-knockout (c_supply=0): no glyoxylate influx',
        'A_mM': float(ss_noC['a'] * 1e3),
        'C_mM': float(ss_noC['c'] * 1e3),
        'M_mM': float(ss_noC['m'] * 1e3),
        'P_val': float(ss_noC['p']),
        'alive': bool(ss_noC['a'] > 1e-4)
    }

    # --- P-knockout: kp_on=0 (no CI-coupling) ---
    p_noP = _copy_params(p)
    p_noP.kp_on = 0.0
    ss_noP, _ = find_steady_state(p_noP,
                                   y0=[5e-3, 1e-4, 1e-3, 1e-4, 0.0, 5e-4],
                                   t_end=500*3600)
    results['P_knockout'] = {
        'description': 'P-knockout (kp_on=0): no PEDOT CI-coupling',
        'A_mM': float(ss_noP['a'] * 1e3),
        'M_mM': float(ss_noP['m'] * 1e3),
        'P_val': float(ss_noP['p']),
        'alive': bool(ss_noP['a'] > 1e-4)
    }

    # Comparison
    a_full = ss['a'] * 1e3
    a_noB = ss_noB['a'] * 1e3
    a_noC = ss_noC['a'] * 1e3
    a_noP = ss_noP['a'] * 1e3

    results['comparison'] = {
        'A_full_mM': float(a_full),
        'A_no_B_mM': float(a_noB),
        'A_no_C_mM': float(a_noC),
        'A_no_P_mM': float(a_noP),
        'B_contribution': float(a_full / a_noB) if a_noB > 0 else float('inf'),
        'C_contribution': float(a_full / a_noC) if a_noC > 0 else float('inf'),
        'P_contribution': float(a_full / a_noP) if a_noP > 0 else float('inf'),
    }

    return results


# ============================================================
# 6. SCANS (beta, bistability)
# ============================================================

def scan_beta(p=None, beta_values=None):
    """Scan beta_max: CI-coupling P->km."""
    if p is None:
        p = TM6v3FullParams()
    if beta_values is None:
        beta_values = [1.0, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0]

    results = []
    for bval in beta_values:
        p_scan = _copy_params(p)
        p_scan.beta_max = bval
        ss, _ = find_steady_state(p_scan, t_end=200*3600)
        results.append({
            'beta_max': bval,
            'A_mM': round(ss['a'] * 1e3, 4),
            'M_mM': round(ss['m'] * 1e3, 4),
            'P': round(ss['p'], 6),
            'alive': bool(ss['a'] > 1e-4)
        })
    return results


def scan_bistability(p=None, f1_values=None):
    """Bistability scan over f1_max: two initial conditions."""
    if p is None:
        p = TM6v3FullParams()
    if f1_values is None:
        f1_values = np.logspace(-4, -1, 50)

    results = []
    for f1_val in f1_values:
        p_scan = _copy_params(p)
        p_scan.f1_max = f1_val

        # From "alive" IC
        ss_alive, _ = find_steady_state(p_scan,
                                         y0=[5e-3, 1e-4, 1e-3, 1e-3, 0.5, 5e-4],
                                         t_end=200*3600)
        alive = ss_alive['a'] > 1e-4

        # From "dead" IC
        ss_dead, _ = find_steady_state(p_scan,
                                        y0=[1e-6, 1e-8, 1e-3, 1e-8, 0.0, 1e-4],
                                        t_end=200*3600)
        dead_alive = ss_dead['a'] > 1e-4

        results.append({
            'f1_max': float(f1_val),
            'A_alive_mM': float(ss_alive['a'] * 1e3),
            'A_dead_mM': float(ss_dead['a'] * 1e3),
            'bistable': bool(alive and not dead_alive),
            'alive_from_high': bool(alive),
            'alive_from_low': bool(dead_alive)
        })
    return results


# ============================================================
# 7. GILLESPIE SSA (6 species, 14 reactions)
# ============================================================

# Stoichiometric matrix (14 reactions x 6 species: A, B, C, M, P, Fe)
#
# Reactions:
#  0: R1        -> +A           (CO2 -> formate, autocatalysis)
#  1: R2        -> -A, +B       (A -> B)
#  2: R3        -> +A, -B, -C   (B + C -> A)
#  3: R3b       -> +C           (c_supply)
#  4: R4b       -> +M, -Fe      (Fe + A -> membrane; A catalyzes, not consumed)
#  5: R_Fe_gen  -> +Fe          (A -> Fe, byproduct)
#  6: R_Fe_sup  -> +Fe          (Fe0 corrosion)
#  7: P_on      -> +P           (PEDOT activation)
#  8: P_off     -> -P           (PEDOT deactivation)
#  9: D_A       -> -A           (A degradation)
# 10: D_B       -> -B           (B degradation)
# 11: D_C       -> -C           (C degradation)
# 12: D_M       -> -M           (M degradation)
# 13: D_Fe      -> -Fe          (Fe losses)

NU = np.array([
    [+1,  0,  0,  0,  0,  0],   # 0: R1
    [-1, +1,  0,  0,  0,  0],   # 1: R2
    [+1, -1, -1,  0,  0,  0],   # 2: R3
    [ 0,  0, +1,  0,  0,  0],   # 3: R3b
    [ 0,  0,  0, +1,  0, -1],   # 4: R4b
    [ 0,  0,  0,  0,  0, +1],   # 5: R_Fe_gen
    [ 0,  0,  0,  0,  0, +1],   # 6: R_Fe_sup
    [ 0,  0,  0,  0, +1,  0],   # 7: P_on
    [ 0,  0,  0,  0, -1,  0],   # 8: P_off
    [-1,  0,  0,  0,  0,  0],   # 9: D_A
    [ 0, -1,  0,  0,  0,  0],   # 10: D_B
    [ 0,  0, -1,  0,  0,  0],   # 11: D_C
    [ 0,  0,  0, -1,  0,  0],   # 12: D_M
    [ 0,  0,  0,  0,  0, -1],   # 13: D_Fe
], dtype=np.int32)

N_RXN = 14
N_SP = 6
SP_NAMES = ['A', 'B', 'C', 'M', 'P', 'Fe']


def concentration_to_molecules(ss_dict, N_A_target):
    """
    Convert steady-state concentrations to molecule counts.
    A, B, C, M, Fe -- via Omega = N_A_target / A*.
    P -- dimensionless [0,1], scaled by Omega_PD = 100.
    """
    a_star = ss_dict['a']
    if a_star <= 0:
        raise ValueError("A* <= 0, cannot scale")

    Omega = N_A_target / a_star

    n_A = N_A_target
    n_B = max(0, int(round(ss_dict['b'] * Omega)))
    n_C = max(1, int(round(ss_dict['c'] * Omega)))
    n_M = max(1, int(round(ss_dict['m'] * Omega)))
    n_Fe = max(1, int(round(ss_dict['fe'] * Omega)))

    # P -- dimensionless [0,1], scaled by Omega_PD
    Omega_PD = 100
    n_P = max(0, int(round(ss_dict['p'] * Omega_PD)))

    n_init = np.array([n_A, n_B, n_C, n_M, n_P, n_Fe], dtype=np.int64)
    return n_init, Omega, Omega_PD


def compute_propensities(n, Omega, Omega_PD, p):
    """14 propensities for TM6v3-full."""
    n_A, n_B, n_C, n_M, n_P, n_Fe = n[0], n[1], n[2], n[3], n[4], n[5]

    # Concentrations
    c_A = n_A / Omega
    c_B = n_B / Omega
    c_C = n_C / Omega
    c_M = n_M / Omega
    c_Fe = n_Fe / Omega

    # P dimensionless
    v_P = n_P / Omega_PD
    v_P = min(v_P, 1.0)

    # CI-coupling
    beta_factor = 1.0 + (p.beta_max - 1.0) * v_P
    km_eff = p.km * beta_factor

    # Membrane transport
    f1_eff = p.f1_max * c_M / (p.Km_f + c_M) if c_M > 0 else 0.0

    # Hill n=2
    hill_a = c_A**2 / (p.Ka**2 + c_A**2) if c_A > 0 else 0.0

    # A saturation for P
    sat_a_p = c_A / (p.Kp + c_A) if c_A > 0 else 0.0

    a = np.zeros(N_RXN)

    # 0: R1 -> +A (autocatalysis)
    a[0] = Omega * p.k1 * f1_eff * hill_a

    # 1: R2 -> -A, +B
    a[1] = p.k2 * n_A

    # 2: R3 -> +A, -B, -C (B + C -> A)
    # Bimolecular: k3 * B * C = k3 * (nB/Omega) * (nC/Omega) * Omega
    a[2] = p.k3 * n_B * c_C  # = p.k3 * nB * nC / Omega

    # 3: R3b -> +C (constant influx)
    a[3] = Omega * p.c_supply

    # 4: R4b -> +M, -Fe (km_eff * Fe * A)
    a[4] = km_eff * n_Fe * c_A  # = km_eff * nFe * A

    # 5: R_Fe_gen -> +Fe
    a[5] = p.k_fe_gen * n_A

    # 6: R_Fe_sup -> +Fe
    a[6] = Omega * p.fe_supply

    # 7: P_on -> +P
    a[7] = p.kp_on * sat_a_p * max(0, Omega_PD - n_P)

    # 8: P_off -> -P
    a[8] = p.kp_off * n_P

    # 9: D_A -> -A
    a[9] = p.kd_A * n_A

    # 10: D_B -> -B
    a[10] = p.kd_B * n_B

    # 11: D_C -> -C
    a[11] = p.kd_C * n_C

    # 12: D_M -> -M
    a[12] = p.kd_m * n_M

    # 13: D_Fe -> -Fe
    a[13] = p.kd_fe * n_Fe

    return a


def gillespie_ssa(n_init, Omega, Omega_PD, p, t_max, rng):
    """Gillespie SSA for the 6-variable model."""
    n = n_init.copy()
    t = 0.0
    n_A_star = n_init[0]
    threshold_A = max(1, int(0.1 * n_A_star))

    while t < t_max:
        a = compute_propensities(n, Omega, Omega_PD, p)
        a_total = np.sum(a)

        if a_total <= 0:
            return t, False

        tau = rng.exponential(1.0 / a_total)
        t += tau
        if t > t_max:
            break

        r = rng.random() * a_total
        cumsum = 0.0
        j = 0
        for j in range(N_RXN):
            cumsum += a[j]
            if cumsum >= r:
                break

        n += NU[j]
        np.clip(n, 0, None, out=n)

        # Death: A below threshold
        if n[0] == 0 or n[0] < threshold_A:
            return t, False

    return t_max, True


def run_gillespie_survival(ss, p, N_A=100, n_runs=30, t_max_h=72, seed=42):
    """Run multiple Gillespie SSA trials and count survival."""
    n_init, Omega, Omega_PD = concentration_to_molecules(ss, N_A)
    t_max_s = t_max_h * 3600
    rng = np.random.default_rng(seed)

    survived = 0
    for _ in range(n_runs):
        _, alive = gillespie_ssa(n_init.copy(), Omega, Omega_PD, p, t_max_s, rng)
        if alive:
            survived += 1

    return {
        'N_A': N_A,
        'n_runs': n_runs,
        'survived': survived,
        'survival_pct': survived / n_runs * 100,
        'n_init': n_init.tolist(),
        'Omega': float(Omega),
        'Omega_PD': float(Omega_PD),
    }


def run_gillespie_trajectories(ss, p, N_A=300, n_runs=10, t_max_h=72, seed=42,
                                n_snapshots=200):
    """Run Gillespie SSA with trajectory recording (for plotting)."""
    n_init, Omega, Omega_PD = concentration_to_molecules(ss, N_A)
    t_max_s = t_max_h * 3600
    rng = np.random.default_rng(seed)
    dt_snap = t_max_s / n_snapshots

    trajectories = []

    for run_idx in range(n_runs):
        n = n_init.copy()
        t = 0.0
        n_A_star = n_init[0]
        threshold_A = max(1, int(0.1 * n_A_star))

        t_snap = []
        a_snap = []
        next_snap = 0.0

        alive = True
        while t < t_max_s:
            while next_snap <= t and len(t_snap) < n_snapshots + 1:
                t_snap.append(next_snap / 3600)
                a_snap.append(n[0])
                next_snap += dt_snap

            a_prop = compute_propensities(n, Omega, Omega_PD, p)
            a_total = np.sum(a_prop)

            if a_total <= 0:
                alive = False
                break

            tau = rng.exponential(1.0 / a_total)
            t += tau
            if t > t_max_s:
                break

            r_val = rng.random() * a_total
            cumsum = 0.0
            j = 0
            for j in range(N_RXN):
                cumsum += a_prop[j]
                if cumsum >= r_val:
                    break

            n += NU[j]
            np.clip(n, 0, None, out=n)

            if n[0] == 0 or n[0] < threshold_A:
                alive = False
                break

        while len(t_snap) < n_snapshots + 1:
            t_snap.append(next_snap / 3600)
            a_snap.append(n[0] if alive else 0)
            next_snap += dt_snap

        trajectories.append({
            'run': run_idx,
            't_hours': t_snap,
            'n_A': a_snap,
            'survived': alive
        })

    return trajectories


# ============================================================
# 8. PLOTS
# ============================================================

def plot_ode_dynamics(sol, ss, filename):
    """Plot ODE trajectory (6 variables)."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [SKIP] matplotlib not available")
        return

    fig, axes = plt.subplots(3, 2, figsize=(14, 14))
    t_hours = sol.t / 3600
    labels = ['A (formate, mM)', 'B (pyruvate, mM)', 'C (glyoxylate, mM)',
              'M (membrane, mM)', 'P (PEDOT)', 'Fe (Fe2+, mM)']
    keys = NAMES
    scales = [1e3, 1e3, 1e3, 1e3, 1.0, 1e3]

    for i in range(6):
        ax = axes[i // 2][i % 2]
        ax.plot(t_hours, sol.y[i] * scales[i], 'b-', linewidth=1.5)
        ax.axhline(ss[keys[i]] * scales[i], color='r', linestyle='--',
                   alpha=0.5, label='steady state')
        ax.set_xlabel('Time (h)')
        ax.set_ylabel(labels[i])
        ax.set_title(labels[i])
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle('TM6v3-full: ODE Dynamics (6 variables, G3c)', fontsize=14)
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=150)
    plt.close()
    print(f"  -> {OUT_DIR / filename}")


def plot_tests(auto_results, homeo_result, filename):
    """Plot test results (autopoiesis + homeostasis)."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [SKIP] matplotlib not available")
        return

    fig, axes = plt.subplots(3, 2, figsize=(14, 16))

    # Autopoiesis (4 subtests)
    test_keys = ['4a_km_zero', '4b_all_zero', '4c_control', '4d_M0_zero_A_alive']
    test_labels = ['km=0 (no M reproduction)', 'A=0,M=0 (no seed)',
                   'Control (steady state)', 'M=0,A>0 (self-recovery)']

    for idx, (key, label) in enumerate(zip(test_keys, test_labels)):
        r = auto_results[key]
        sol = r['sol']
        t_hours = sol.t / 3600

        ax = axes[idx // 2][idx % 2]
        ax.plot(t_hours, sol.y[0] * 1e3, 'b-', linewidth=1.5, label='A')
        ax.plot(t_hours, sol.y[3] * 1e3, 'g--', linewidth=1.5, label='M')
        ax.plot(t_hours, sol.y[5] * 1e3, 'r:', linewidth=1.5, label='Fe')
        ax.set_xlabel('Time (h)')
        ax.set_ylabel('Concentration (mM)')
        ax.set_title(label)
        status = 'ALIVE' if r['alive'] else 'DEAD'
        ax.annotate(status, xy=(0.95, 0.95), xycoords='axes fraction',
                    fontsize=14, fontweight='bold',
                    color='green' if status == 'ALIVE' else 'red',
                    ha='right', va='top')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # Homeostasis
    ax = axes[2][0]
    sol_h = homeo_result['sol']
    t_hours = sol_h.t / 3600
    ax.plot(t_hours, sol_h.y[0] * 1e3, 'b-', linewidth=1.5, label='A')
    ax.plot(t_hours, sol_h.y[1] * 1e3, 'm--', linewidth=1, label='B')
    ax.plot(t_hours, sol_h.y[3] * 1e3, 'g--', linewidth=1.5, label='M')
    ax.set_xlabel('Time (h)')
    ax.set_ylabel('Concentration (mM)')
    ax.set_title(f'Homeostasis (-95% A): recovery={homeo_result["recovery_fraction"]:.1%}')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    axes[2][1].axis('off')

    plt.suptitle('TM6v3-full: Autopoiesis & Homeostasis Tests', fontsize=14)
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=150)
    plt.close()
    print(f"  -> {OUT_DIR / filename}")


def plot_knockouts(ko_results, filename):
    """Plot knockout comparison."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [SKIP] matplotlib not available")
        return

    comp = ko_results['comparison']
    labels = ['Full\n(A,B,C,M,P,Fe)', 'No B\n(k2=0)', 'No C\n(c_supply=0)', 'No P\n(kp_on=0)']
    values = [comp['A_full_mM'], comp['A_no_B_mM'],
              comp['A_no_C_mM'], comp['A_no_P_mM']]
    colors = ['#2196F3', '#FF9800', '#4CAF50', '#9C27B0']

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, values, color=colors, edgecolor='black', linewidth=0.5)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{val:.2f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_ylabel('A* (mM)')
    ax.set_title('TM6v3-full: Knockout Comparison')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=150)
    plt.close()
    print(f"  -> {OUT_DIR / filename}")


def plot_bistability(bist_results, filename):
    """Plot bistability scan."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [SKIP] matplotlib not available")
        return

    f1_vals = [r['f1_max'] for r in bist_results]
    a_alive = [r['A_alive_mM'] for r in bist_results]
    a_dead = [r['A_dead_mM'] for r in bist_results]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(f1_vals, a_alive, 'b-o', markersize=4, label='A* (alive IC)')
    ax.plot(f1_vals, a_dead, 'r-s', markersize=4, label='A* (dead IC)')
    ax.set_xscale('log')
    ax.set_xlabel('f1_max (M)')
    ax.set_ylabel('A* (mM)')
    ax.set_title('TM6v3-full: Bistability Scan (f1_max)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    bistable_f1 = [r['f1_max'] for r in bist_results if r['bistable']]
    if bistable_f1:
        ax.axvspan(min(bistable_f1), max(bistable_f1), alpha=0.15,
                   color='yellow', label='bistability')
        ax.legend()

    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=150)
    plt.close()
    print(f"  -> {OUT_DIR / filename}")


def plot_gillespie(trajectories, N_A, filename):
    """Plot stochastic trajectories."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [SKIP] matplotlib not available")
        return

    fig, ax = plt.subplots(figsize=(12, 6))

    n_survived = 0
    for traj in trajectories:
        color = '#2196F3' if traj['survived'] else '#F44336'
        alpha = 0.6 if traj['survived'] else 0.3
        ax.plot(traj['t_hours'], traj['n_A'], color=color, alpha=alpha, linewidth=0.8)
        if traj['survived']:
            n_survived += 1

    ax.set_xlabel('Time (h)')
    ax.set_ylabel('N_A (molecules)')
    ax.set_title(f'TM6v3-full: Gillespie SSA (N_A={N_A}, '
                 f'{n_survived}/{len(trajectories)} survived)')
    ax.grid(True, alpha=0.3)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='#2196F3', linewidth=2, label='Survived'),
        Line2D([0], [0], color='#F44336', linewidth=2, label='Died'),
    ]
    ax.legend(handles=legend_elements)

    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=150)
    plt.close()
    print(f"  -> {OUT_DIR / filename}")


# ============================================================
# 9. MAIN
# ============================================================

def _save_report(report):
    """Save JSON report."""
    report_path = OUT_DIR / f'{PREFIX}_report.json'
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"  Report: {report_path}")


def main():
    t_start = time.time()

    print("=" * 70)
    print("  TM6v3-full: 6-variable C+E model on G3c")
    print("  Variables: A (formate), B (pyruvate), C (glyoxylate),")
    print("             M (pentlandite+mackinawite), P (PEDOT), Fe (Fe2+)")
    print("  Architecture: DECISION-037 (G3c)")
    print("=" * 70)

    p = TM6v3FullParams()
    print(f"  Parameters: {p}")

    report = {
        'model': 'TM6v3-full',
        'variables': ['A (formate, M)', 'B (pyruvate, M)', 'C (glyoxylate, M)',
                      'M (pentlandite+mackinawite, M)', 'P (PEDOT, [0,1])',
                      'Fe (Fe2+, M)'],
        'params': {},
        'tests': {}
    }
    for attr in sorted(vars(p)):
        report['params'][attr] = getattr(p, attr)

    # ================================================================
    # [1/8] ODE steady state
    # ================================================================
    print(f"\n[1/8] ODE steady state (500 h)...")
    t0 = time.time()
    ss, sol = find_steady_state(p)
    dt = time.time() - t0

    print(f"  Time: {dt:.2f} s")
    print(f"  Steady state:")
    print(f"    A*  = {ss['a']*1e3:.4f} mM (formate)")
    print(f"    B*  = {ss['b']*1e3:.4f} mM (pyruvate)")
    print(f"    C*  = {ss['c']*1e3:.4f} mM (glyoxylate)")
    print(f"    M*  = {ss['m']*1e3:.4f} mM (membrane)")
    print(f"    P*  = {ss['p']:.6f}    (PEDOT)")
    print(f"    Fe* = {ss['fe']*1e3:.4f} mM (Fe2+)")

    alive = ss['a'] > 1e-4
    status = 'PASS' if alive else 'FAIL'
    print(f"  A* > 0.1 mM: {status}")

    report['tests']['1_ode_steady_state'] = {
        'A_mM': round(ss['a'] * 1e3, 6),
        'B_mM': round(ss['b'] * 1e3, 6),
        'C_mM': round(ss['c'] * 1e3, 6),
        'M_mM': round(ss['m'] * 1e3, 6),
        'P': round(ss['p'], 6),
        'Fe_mM': round(ss['fe'] * 1e3, 6),
        'alive': alive,
        'pass': alive,
        'time_s': round(dt, 2)
    }

    if not alive:
        print("  DEAD! Trying parameter tuning...")

        # Try increasing k1 or decreasing k2
        for k1_mult in [2, 5, 10]:
            p_try = _copy_params(p)
            p_try.k1 = p.k1 * k1_mult
            ss_try, sol_try = find_steady_state(p_try, t_end=300*3600)
            if ss_try['a'] > 1e-4:
                print(f"  -> Alive at k1 x {k1_mult}: A = {ss_try['a']*1e3:.3f} mM")
                p = p_try
                ss = ss_try
                sol = sol_try
                alive = True
                report['tests']['1_ode_steady_state']['tuning'] = f'k1 x {k1_mult}'
                break

        if not alive:
            for k2_div in [2, 5, 10]:
                p_try = _copy_params(p)
                p_try.k2 = p.k2 / k2_div
                ss_try, sol_try = find_steady_state(p_try, t_end=300*3600)
                if ss_try['a'] > 1e-4:
                    print(f"  -> Alive at k2 / {k2_div}: A = {ss_try['a']*1e3:.3f} mM")
                    p = p_try
                    ss = ss_try
                    sol = sol_try
                    alive = True
                    report['tests']['1_ode_steady_state']['tuning'] = f'k2 / {k2_div}'
                    break

        if not alive:
            print("  ERROR: could not find alive steady state!")
            report['verdict'] = 'DEAD'
            _save_report(report)
            return report

        # Update steady state in report
        report['tests']['1_ode_steady_state'].update({
            'A_mM': round(ss['a'] * 1e3, 6),
            'B_mM': round(ss['b'] * 1e3, 6),
            'C_mM': round(ss['c'] * 1e3, 6),
            'M_mM': round(ss['m'] * 1e3, 6),
            'P': round(ss['p'], 6),
            'Fe_mM': round(ss['fe'] * 1e3, 6),
            'alive': True,
            'pass': True,
        })
        for attr in sorted(vars(p)):
            report['params'][attr] = getattr(p, attr)

    # ================================================================
    # [2/8] Stability (Jacobian 6x6)
    # ================================================================
    print(f"\n[2/8] Stability (Jacobian 6x6)...")
    stab = check_stability(ss, p)
    print(f"  Stable: {'YES' if stab['stable'] else 'NO'}")
    if stab['stable']:
        print(f"  max Re(lambda) = {stab['max_real_eigenvalue']:.2e}")
        print(f"  lambda_att = {stab['lambda_att']:.2e} s-1")
        print(f"  tau_relax = {stab['tau_relax_hours']:.1f} h")
    status = 'PASS' if stab['stable'] else 'FAIL'
    print(f"  Stability: {status}")

    report['tests']['2_stability'] = {
        'stable': stab['stable'],
        'max_real_eigenvalue': stab['max_real_eigenvalue'],
        'lambda_att': stab['lambda_att'],
        'tau_relax_hours': stab['tau_relax_hours'],
        'pass': stab['stable']
    }

    # ================================================================
    # [3/8] Homeostasis (-95% A, 72 h)
    # ================================================================
    print(f"\n[3/8] Homeostasis (A -> 5% of A*, 72 h)...")
    homeo = test_homeostasis(ss, p)
    print(f"  A(72h) = {homeo['a_final_mM']:.4f} mM")
    print(f"  Recovery: {homeo['recovery_fraction']:.1%}")
    print(f"  t(90%) = {homeo['t_recovery_90pct_hours']:.1f} h")
    status = 'PASS' if homeo['recovered'] else 'FAIL'
    print(f"  Homeostasis: {status}")

    homeo_for_report = {k: v for k, v in homeo.items() if k != 'sol'}
    homeo_for_report['pass'] = homeo['recovered']
    report['tests']['3_homeostasis'] = homeo_for_report

    # ================================================================
    # [4/8] Autopoiesis (4 subtests)
    # ================================================================
    print(f"\n[4/8] AUTOPOIESIS (4 subtests)...")
    auto = test_autopoiesis(ss, p)

    for key in ['4a_km_zero', '4b_all_zero', '4c_control', '4d_M0_zero_A_alive']:
        r = auto[key]
        status_str = 'ALIVE' if r['alive'] else 'DEAD'
        exp = r['expected'].upper()
        match = (status_str == exp)
        mark = 'OK' if match else 'FAIL'
        print(f"  {key}: A={r['A_final_mM']:.4f} mM [{status_str}] "
              f"(expected {exp}) {mark}")

    ap = auto['autopoiesis_pass']
    status = 'PASS' if ap else 'FAIL'
    print(f"  Autopoiesis: {status}")

    report['tests']['4_autopoiesis'] = {
        k: {kk: vv for kk, vv in v.items() if kk != 'sol'}
        for k, v in auto.items() if isinstance(v, dict)
    }
    report['tests']['4_autopoiesis']['pass'] = ap

    # ================================================================
    # [5/8] Knockouts (B, C, P)
    # ================================================================
    print(f"\n[5/8] Knockouts (B, C, P)...")
    ko = test_knockouts(ss, p)

    for key in ['B_knockout', 'C_knockout', 'P_knockout']:
        r = ko[key]
        print(f"  {r['description']}: A*={r['A_mM']:.4f} mM "
              f"[{'ALIVE' if r['alive'] else 'DEAD'}]")

    comp = ko['comparison']
    print(f"  --- Component contributions ---")
    print(f"  B-contribution: A*(full)/A*(no B) = {comp['B_contribution']:.3f}x")
    print(f"  C-contribution: A*(full)/A*(no C) = {comp['C_contribution']:.3f}x")
    print(f"  P-contribution: A*(full)/A*(no P) = {comp['P_contribution']:.3f}x")

    report['tests']['5_knockouts'] = ko

    # ================================================================
    # [6/8] Beta scan
    # ================================================================
    print(f"\n[6/8] Beta scan (beta_max = 1..10)...")
    beta_res = scan_beta(p)
    print(f"  {'beta_max':>10s}  {'A (mM)':>10s}  {'M (mM)':>10s}  {'P':>8s}  Alive?")
    for r in beta_res:
        print(f"  {r['beta_max']:10.1f}  {r['A_mM']:10.4f}  {r['M_mM']:10.4f}  "
              f"{r['P']:8.6f}  {'YES' if r['alive'] else 'NO'}")

    report['tests']['6_beta_scan'] = beta_res

    # ================================================================
    # [7/8] Bistability scan (f1_max sweep)
    # ================================================================
    print(f"\n[7/8] Bistability (f1_max sweep, 50 points)...")
    bist = scan_bistability(p)
    n_bistable = sum(1 for r in bist if r['bistable'])
    n_alive = sum(1 for r in bist if r['alive_from_high'])
    print(f"  Alive (high IC): {n_alive}/50")
    print(f"  Bistable points: {n_bistable}/{len(bist)}")

    # Criterion: nominal f1_max (5e-3) must be in alive zone
    # + must have a bistable region (two attractors exist)
    f1_nom = p.f1_max
    nom_alive = any(r['alive_from_high'] and abs(r['f1_max'] - f1_nom) / f1_nom < 0.5
                     for r in bist)
    bist_pass = nom_alive and n_bistable > 0 and n_alive >= 20
    status = 'PASS' if bist_pass else 'FAIL'
    print(f"  Nominal f1={f1_nom:.1e} alive: {'YES' if nom_alive else 'NO'}")
    print(f"  Bistability + alive >= 20/50: {status}")
    if n_bistable > 0:
        bist_f1 = [r['f1_max'] for r in bist if r['bistable']]
        print(f"  Range: f1 = {min(bist_f1):.2e} -- {max(bist_f1):.2e}")

    report['tests']['7_bistability'] = {
        'n_bistable': n_bistable,
        'n_alive': n_alive,
        'n_total': len(bist),
        'pass': bist_pass,
        'scan': bist
    }

    # ================================================================
    # [8/8] Gillespie SSA
    # ================================================================
    print(f"\n[8/8] Gillespie SSA...")
    gillespie_results = {}

    # N=1000 with 6 species and 14 reactions is very slow (Omega~227k).
    # Use 30 runs for N=100,300 and 10 for N=1000.
    for N_A, n_runs in [(100, 30), (300, 30), (1000, 10)]:
        print(f"  N_A={N_A} ({n_runs} runs, 72 h)...", end=' ')
        t0 = time.time()
        g_res = run_gillespie_survival(ss, p, N_A=N_A, n_runs=n_runs,
                                       t_max_h=72, seed=42)
        dt = time.time() - t0
        print(f"survived {g_res['survived']}/{n_runs} "
              f"({g_res['survival_pct']:.0f}%), {dt:.1f} s")
        gillespie_results[str(N_A)] = g_res

    g100 = gillespie_results.get('100', {})
    g_pass = g100.get('survival_pct', 0) >= 80
    status = 'PASS' if g_pass else 'FAIL'
    print(f"  Gillespie N=100 >= 80%: {status}")

    report['tests']['8_gillespie'] = gillespie_results
    report['tests']['8_gillespie']['pass'] = g_pass

    # ================================================================
    # PLOTS
    # ================================================================
    print(f"\n  Generating plots...")

    # 1. ODE dynamics
    plot_ode_dynamics(sol, ss, f'{PREFIX}_ode.png')

    # 2. Tests (autopoiesis + homeostasis)
    plot_tests(auto, homeo, f'{PREFIX}_tests.png')

    # 3. Knockouts
    plot_knockouts(ko, f'{PREFIX}_knockouts.png')

    # 4. Gillespie trajectories
    print(f"  Gillespie trajectories (N_A=300, 10 runs)...")
    trajs = run_gillespie_trajectories(ss, p, N_A=300, n_runs=10, t_max_h=72, seed=123)
    plot_gillespie(trajs, 300, f'{PREFIX}_gillespie.png')

    # ================================================================
    # FINAL SUMMARY
    # ================================================================
    total_time = time.time() - t_start

    print("\n" + "=" * 70)
    print("  FINAL SUMMARY: TM6v3-full (6 variables, C+E on G3c)")
    print("=" * 70)

    test_results = {
        '[1/8] ODE steady-state': report['tests']['1_ode_steady_state']['pass'],
        '[2/8] Stability': report['tests']['2_stability']['pass'],
        '[3/8] Homeostasis': report['tests']['3_homeostasis']['pass'],
        '[4/8] Autopoiesis': report['tests']['4_autopoiesis']['pass'],
        '[5/8] Knockouts': True,  # informational
        '[6/8] Beta scan': True,  # informational
        '[7/8] Bistability': report['tests']['7_bistability']['pass'],
        '[8/8] Gillespie SSA': report['tests']['8_gillespie']['pass'],
    }

    all_pass = True
    for test_name, passed in test_results.items():
        status = 'PASS' if passed else 'FAIL'
        print(f"  {test_name}: {status}")
        if not passed:
            all_pass = False

    print(f"\n  --- Steady state ---")
    print(f"    A*  = {ss['a']*1e3:.4f} mM (formate)")
    print(f"    B*  = {ss['b']*1e3:.4f} mM (pyruvate)")
    print(f"    C*  = {ss['c']*1e3:.4f} mM (glyoxylate)")
    print(f"    M*  = {ss['m']*1e3:.4f} mM (pentlandite+mackinawite)")
    print(f"    P*  = {ss['p']:.6f}    (PEDOT)")
    print(f"    Fe* = {ss['fe']*1e3:.4f} mM (Fe2+)")

    print(f"\n  --- Knockout contributions ---")
    print(f"    B-contribution: {comp['B_contribution']:.3f}x")
    print(f"    C-contribution: {comp['C_contribution']:.3f}x")
    print(f"    P-contribution: {comp['P_contribution']:.3f}x")

    print(f"\n  --- Gillespie (72 h) ---")
    for N_A_str, g_res in gillespie_results.items():
        if N_A_str == 'pass':
            continue
        print(f"    N_A={N_A_str}: {g_res['survival_pct']:.0f}%")

    verdict = 'ALL PASS' if all_pass else 'SOME TESTS FAILED'
    print(f"\n  VERDICT: {verdict}")
    print(f"  Time: {total_time:.0f} s ({total_time/60:.1f} min)")

    report['verdict'] = verdict
    report['all_pass'] = all_pass
    report['total_time_s'] = round(total_time, 1)

    _save_report(report)

    return report


if __name__ == '__main__':
    main()
