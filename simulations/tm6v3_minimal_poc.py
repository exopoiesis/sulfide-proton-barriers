"""
TM6v3 Minimal Proof-of-Concept: 3-variable model (A, M, Fe)
================================================================
Task B1: minimal proof-of-concept of autopoiesis.

Architecture: pentlandite + mackinawite (G3c bilayer).
Mapping: A=formate, M=pentlandite+mackinawite membrane, Fe=Fe2+
R1 catalyst: mackinawite (onset ~23 mV, Panico 2025)
Anode: sacrificial Fe0
FE = 8% (Roldan 2015)

Variables:
  A  -- formate HCOO- (mM)
  M  -- membrane (pentlandite+mackinawite) (relative units ~ mM by mass)
  Fe -- Fe2+(aq) (mM)

Reactions:
  R1: CO2 + 2H+ + 2e- ->[mackinawite] HCOOH
      v = k1 * f1(M) * hill(A)    with FE=0.08
  R3_M: Fe2+ -> membrane deposition M (depends on A)
      v = km * Fe * A
  R_Fe_supply: -> Fe2+ (Fe0 corrosion)
      v = R_Fe (constant)
  R_Fe_gen: A -> Fe2+ (metabolic byproduct)
      v = k_fe_gen * A
  D_A: A -> 0 (dilution/diffusion)
      v = kd_A * A
  D_M: M -> 0 (membrane corrosion at pH 2-3)
      v = kd_m * M
  D_Fe: Fe2+ -> 0 (precipitation/oxidation)
      v = kd_fe * Fe

Autocatalytic loop: A ->(Fe_gen) Fe ->(R3_M) M ->(f1) R1 ->(more A)

Usage: python simulations/tm6v3_minimal_poc.py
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


# ============================================================
# 1. PARAMETERS TM6v3-min
# ============================================================

class TM6v3MinParams:
    """
    Parameters of the minimal 3-variable TM6v3 model.

    Core: TM6v2-min (Q-009), updated for pentlandite+mackinawite (G3c).
    """
    def __init__(self):
        # --- Autocatalysis R1 (mackinawite catalyst) ---
        # k1: base rate CO2 -> HCOOH on mackinawite
        # TM6v2-min: k1 = 1e-4 (without PEDOT, alpha=0)
        # FE = 0.08 -> k1_eff = k1_raw * FE
        # Mackinawite onset ~23 mV (Panico 2025; vs greigite 400 mV) -> better, keep k1
        self.k1 = 1e-4          # s^-1         base autocatalysis

        # Hill n=2 half-saturation
        self.Ka = 7e-4          # M           (from TM6v1/v2)

        # f1: CO2 resource (solubility ~33 mM at 1 atm)
        # Delivered through membrane -> f1 = 5e-3 M (as in TM6v2)
        self.f1 = 5e-3          # M

        # Km_f: half-saturation on M for transport
        # Pentlandite 200-500 nm, less porous than SiO2 -> Km_f slightly higher
        # TM6v2: Km_f = 3e-4 (SiO2+PBA). Pentlandite: denser but thinner
        # Net: ~2x SiO2 (denser, but e- transport built in)
        self.Km_f = 5e-4        # M           (vs 3e-4 TM6v2)

        # --- Membrane R3_M: Fe2+ + A -> M ---
        # TM6v2: km = 3e-2 (with s2 factor)
        # In TM6v3: km directly couples Fe and A
        # Pentlandite precipitates from Fe2++Ni2++S2- at 25C
        # A (formate) as reductant/ligand accelerates precipitation
        self.km = 3e-2          # s^-1 M^-1   membrane formation

        # --- Fe2+ ---
        self.k_fe_gen = 5e-5    # s^-1         A -> Fe (byproduct)
        self.fe_supply = 5e-8   # M/s          sacrificial Fe0 anode corrosion

        # --- Degradation ---
        # kd_A: formate in open system dilutes/oxidizes
        # TM6v2: kd = 1e-4 for A
        self.kd_A = 1e-4        # s^-1         formate degradation

        # kd_m: pentlandite corrosion at pH 2-3
        # From Q-068: ~0.1 nm/h at pH 2-4
        # Thickness 200-500 nm -> relative rate: 0.1/350 ~ 3e-4 /h = 8e-8 /s
        # But in model M is in mM (not nm), different scale
        # TM6v2: kd_m = 1e-6 (SiO2, very stable)
        # Pentlandite less stable than SiO2 at pH 2-3, but more stable than FeS
        # TM6v1: kd_m = 1e-5 (FeS mackinawite)
        # Pentlandite -- between SiO2 and FeS: ~3e-6
        self.kd_m = 3e-6        # s^-1         membrane degradation

        # kd_fe: Fe2+ losses (precipitation, oxidation)
        # TM6v2: kd_fe = 2e-4
        # Without PBA ion sieve -> higher leakage
        # But pentlandite is impermeable to Fe2+ (cubic, no channels)
        # Keep: kd_fe = 3e-4 (slightly worse than TM6v2 with PBA)
        self.kd_fe = 3e-4       # s^-1         Fe2+ losses

    def __repr__(self):
        return (f"TM6v3Min(k1={self.k1}, km={self.km}, kd_A={self.kd_A}, "
                f"kd_m={self.kd_m}, Km_f={self.Km_f})")


# ============================================================
# 2. ODE: 3 variables (A, M, Fe)
# ============================================================

def tm6v3_rhs(t, y, p=None):
    """Right-hand side of the 3-variable ODE: A, M, Fe."""
    if p is None:
        p = TM6v3MinParams()

    a, m, fe = [max(v, 0) for v in y]

    # Membrane resource transport
    f1_eff = p.f1 * m / (p.Km_f + m)

    # Hill n=2 autocatalysis
    hill_a = a**2 / (p.Ka**2 + a**2) if a > 0 else 0.0

    # R1: CO2 ->[mackinawite] HCOOH (through membrane)
    r1 = p.k1 * f1_eff * hill_a

    # R3_M: Fe2+ + A -> membrane M
    r3m = p.km * fe * a

    # Fe generation
    r_fe_gen = p.k_fe_gen * a
    r_fe_supply = p.fe_supply

    # Degradation
    d_a = p.kd_A * a
    d_m = p.kd_m * m
    d_fe = p.kd_fe * fe

    # dy/dt
    da = r1 - d_a
    dm = r3m - d_m
    dfe = r_fe_gen + r_fe_supply - r3m - d_fe

    return [da, dm, dfe]


# ============================================================
# 3. STEADY STATE SEARCH
# ============================================================

def find_steady_state(p=None, y0=None, t_end=500*3600):
    """Find steady state by integration."""
    if p is None:
        p = TM6v3MinParams()
    if y0 is None:
        y0 = [5e-3, 1e-4, 5e-4]  # A, M, Fe

    sol = solve_ivp(lambda t, y: tm6v3_rhs(t, y, p),
                    [0, t_end], y0, method='LSODA',
                    rtol=1e-10, atol=1e-14, max_step=100)

    final = sol.y[:, -1]
    names = ['a', 'm', 'fe']
    ss = dict(zip(names, final))
    return ss, sol


def check_stability(ss, p=None):
    """Check stability via Jacobian."""
    if p is None:
        p = TM6v3MinParams()

    y0 = np.array([ss['a'], ss['m'], ss['fe']])
    eps = 1e-8
    n = len(y0)
    J = np.zeros((n, n))
    f0 = np.array(tm6v3_rhs(0, y0, p))

    for j in range(n):
        y_pert = y0.copy()
        y_pert[j] += eps
        f_pert = np.array(tm6v3_rhs(0, y_pert, p))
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


# ============================================================
# 4. HOMEOSTASIS TEST
# ============================================================

def test_homeostasis(ss, p=None, perturbation=-0.95):
    """Test: recovery after -95% A perturbation."""
    if p is None:
        p = TM6v3MinParams()

    y0 = [ss['a'] * (1 + perturbation), ss['m'], ss['fe']]

    sol = solve_ivp(lambda t, y: tm6v3_rhs(t, y, p),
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
        't_recovery_90pct_hours': float(t_recovery_h)
    }


# ============================================================
# 5. AUTOPOIESIS TEST (key test!)
# ============================================================

def test_autopoiesis(ss, p=None):
    """
    Key autopoiesis test: membrane is necessary AND produced by metabolism.

    Four tests:
    1. km=0 (membrane formation blocked) -> membrane degrades -> A must fall
       Shows: without membrane REPRODUCTION, the system dies.
    2. A(0)=0, M(0)=0 -> system stays dead (no formate seed)
       Shows: system does not self-start from nothing.
    3. Normal steady state -> alive (control)
    4. M(0)=0, A(0)>0 -> system CAN recover M from Fe+A
       Shows: autopoiesis works (metabolite builds membrane).
    """
    if p is None:
        p = TM6v3MinParams()

    results = {}

    # Test 1: km=0 -> membrane not reproduced -> death
    p_no_km = TM6v3MinParams()
    for attr in vars(p):
        setattr(p_no_km, attr, getattr(p, attr))
    p_no_km.km = 0.0  # block membrane formation

    # t_end: 5/kd_m ~ 5/(3e-6) = 1.67e6 s ~ 463 h, use 2000 h
    t_end_nokm = max(2000 * 3600, 5.0 / p.kd_m)
    y0_nokm = [ss['a'], ss['m'], ss['fe']]
    sol_nokm = solve_ivp(lambda t, y: tm6v3_rhs(t, y, p_no_km),
                         [0, t_end_nokm], y0_nokm, method='LSODA',
                         rtol=1e-10, atol=1e-14, max_step=100)
    a_final_nokm = sol_nokm.y[0, -1]

    results['km_zero'] = {
        'description': f'km=0: membrane formation blocked ({t_end_nokm/3600:.0f} h)',
        'A_final_mM': float(a_final_nokm * 1e3),
        'M_final_mM': float(sol_nokm.y[1, -1] * 1e3),
        'Fe_final_mM': float(sol_nokm.y[2, -1] * 1e3),
        'alive': bool(a_final_nokm > 1e-4),
        'expected': 'dead (M degrades -> f1_eff->0 -> A->0)',
        'sol': sol_nokm
    }

    # Test 2: A(0)=0, M(0)=0 -> should stay dead
    y0_zero = [0.0, 0.0, 5e-4]  # only Fe2+ from external source
    sol_zero = solve_ivp(lambda t, y: tm6v3_rhs(t, y, p),
                         [0, 200*3600], y0_zero, method='LSODA',
                         rtol=1e-10, atol=1e-14, max_step=100)
    a_final_zero = sol_zero.y[0, -1]

    results['all_zero'] = {
        'description': 'A(0)=0, M(0)=0: no formate seed',
        'A_final_mM': float(a_final_zero * 1e3),
        'M_final_mM': float(sol_zero.y[1, -1] * 1e3),
        'Fe_final_mM': float(sol_zero.y[2, -1] * 1e3),
        'alive': bool(a_final_zero > 1e-4),
        'expected': 'dead (Hill(0)=0 -> R1=0)',
        'sol': sol_zero
    }

    # Test 3: Normal steady state -> control (alive)
    y0_alive = [ss['a'], ss['m'], ss['fe']]
    sol_alive = solve_ivp(lambda t, y: tm6v3_rhs(t, y, p),
                          [0, 72*3600], y0_alive, method='LSODA',
                          rtol=1e-10, atol=1e-14, max_step=100)
    a_final_alive = sol_alive.y[0, -1]

    results['control'] = {
        'description': 'Normal steady state (control)',
        'A_final_mM': float(a_final_alive * 1e3),
        'M_final_mM': float(sol_alive.y[1, -1] * 1e3),
        'Fe_final_mM': float(sol_alive.y[2, -1] * 1e3),
        'alive': bool(a_final_alive > 1e-4),
        'expected': 'alive (A->A*)',
        'sol': sol_alive
    }

    # Test 4: M(0)=0 but A(0)>0 -> membrane self-recovery (autopoiesis!)
    y0_noM = [ss['a'], 0.0, ss['fe']]
    sol_noM = solve_ivp(lambda t, y: tm6v3_rhs(t, y, p),
                        [0, 200*3600], y0_noM, method='LSODA',
                        rtol=1e-10, atol=1e-14, max_step=100)
    a_final_noM = sol_noM.y[0, -1]

    results['M0_zero_A_alive'] = {
        'description': 'M(0)=0, A(0)=A*: membrane self-recovery',
        'A_final_mM': float(a_final_noM * 1e3),
        'M_final_mM': float(sol_noM.y[1, -1] * 1e3),
        'Fe_final_mM': float(sol_noM.y[2, -1] * 1e3),
        'alive': bool(a_final_noM > 1e-4),
        'expected': 'alive (A->Fe->M->f1->R1->A: autopoietic loop)',
        'sol': sol_noM
    }

    # Autopoiesis PASS if:
    # 1. km=0 -> dead (membrane necessary)
    # 2. A=0,M=0 -> dead (needs seed)
    # 3. Control -> alive
    # 4. M=0,A>0 -> alive (membrane self-recovers)
    results['autopoiesis_pass'] = (
        not results['km_zero']['alive']      # membrane necessary
        and not results['all_zero']['alive']  # does not self-start from nothing
        and results['control']['alive']       # control alive
        and results['M0_zero_A_alive']['alive']  # membrane self-recovers
    )

    return results


# ============================================================
# 6. BISTABILITY (f1 scan)
# ============================================================

def scan_bistability(p=None, f1_values=None):
    """Scan f1: are there two steady states?"""
    if p is None:
        p = TM6v3MinParams()
    if f1_values is None:
        f1_values = np.logspace(-4, -1, 50)

    results = []
    for f1_val in f1_values:
        p_scan = TM6v3MinParams()
        p_scan.f1 = f1_val

        # From "alive" initial condition
        ss_alive, _ = find_steady_state(p_scan, y0=[5e-3, 1e-3, 5e-4], t_end=200*3600)
        alive = ss_alive['a'] > 1e-4

        # From "dead" initial condition
        ss_dead, _ = find_steady_state(p_scan, y0=[1e-6, 1e-8, 1e-4], t_end=200*3600)
        dead_alive = ss_dead['a'] > 1e-4

        results.append({
            'f1': float(f1_val),
            'A_alive_mM': float(ss_alive['a'] * 1e3),
            'A_dead_mM': float(ss_dead['a'] * 1e3),
            'bistable': bool(alive and not dead_alive),
            'alive_from_high': bool(alive),
            'alive_from_low': bool(dead_alive)
        })

    return results


# ============================================================
# 7. GILLESPIE SSA (3 species, 7 reactions)
# ============================================================

# Stoichiometric matrix (7 reactions x 3 species: A, M, Fe)
NU_V3 = np.array([
    [+1,  0,  0],   # R1:  -> A (autocatalysis)
    [ 0, +1, -1],   # R3M: Fe -> M (membrane formation, consumes Fe)
    [ 0,  0, +1],   # R_Fe_gen: A -> Fe (A not consumed, net +Fe)
    [ 0,  0, +1],   # R_Fe_supply: -> Fe
    [-1,  0,  0],   # D_A: A -> 0
    [ 0, -1,  0],   # D_M: M -> 0
    [ 0,  0, -1],   # D_Fe: Fe -> 0
], dtype=np.int32)

N_RXN_V3 = 7
N_SP_V3 = 3
SP_NAMES_V3 = ['A', 'M', 'Fe']


def concentration_to_molecules_v3(ss_dict, N_A_target):
    """Convert concentrations to molecule counts."""
    y_ss = np.array([ss_dict['a'], ss_dict['m'], ss_dict['fe']])
    a_star = y_ss[0]
    Omega = N_A_target / a_star
    n_init = np.round(y_ss * Omega).astype(np.int64)
    n_init[0] = N_A_target
    return n_init, Omega


def compute_propensities_v3(n, Omega, p):
    """7 propensities for TM6v3-min."""
    n_A, n_M, n_Fe = n[0], n[1], n[2]
    c_A = n_A / Omega
    c_M = n_M / Omega
    c_Fe = n_Fe / Omega

    # Membrane transport
    f1_eff = p.f1 * c_M / (p.Km_f + c_M) if c_M > 0 else 0.0

    # Hill n=2
    hill_a = c_A**2 / (p.Ka**2 + c_A**2) if c_A > 0 else 0.0

    a = np.zeros(N_RXN_V3)
    a[0] = Omega * p.k1 * f1_eff * hill_a       # R1: autocatalysis
    a[1] = p.km * n_Fe * c_A                      # R3M: Fe + A -> M (n_Fe * c_A for correct scaling)
    a[2] = p.k_fe_gen * n_A                        # R_Fe_gen: A -> A + Fe
    a[3] = Omega * p.fe_supply                     # R_Fe_supply: -> Fe
    a[4] = p.kd_A * n_A                            # D_A
    a[5] = p.kd_m * n_M                            # D_M
    a[6] = p.kd_fe * n_Fe                          # D_Fe

    return a


def gillespie_ssa_v3(n_init, Omega, p, t_max, rng,
                     record_trajectory=False, record_interval=100.0):
    """Gillespie SSA for the 3-variable model."""
    n = n_init.copy()
    t = 0.0
    n_A_star = n_init[0]
    threshold_A = max(1, int(0.1 * n_A_star))

    if record_trajectory:
        t_rec = [0.0]
        n_rec = [n.copy()]
        next_record = record_interval

    while t < t_max:
        a = compute_propensities_v3(n, Omega, p)
        a_total = np.sum(a)

        if a_total <= 0:
            if record_trajectory:
                t_rec.append(t)
                n_rec.append(n.copy())
                return t, False, (np.array(t_rec), np.array(n_rec))
            return t, False, None

        tau = rng.exponential(1.0 / a_total)
        t += tau
        if t > t_max:
            break

        r = rng.random() * a_total
        cumsum = 0.0
        j = 0
        for j in range(N_RXN_V3):
            cumsum += a[j]
            if cumsum >= r:
                break

        n += NU_V3[j]
        np.clip(n, 0, None, out=n)

        if record_trajectory and t >= next_record:
            t_rec.append(t)
            n_rec.append(n.copy())
            next_record += record_interval

        # Death: A=0
        if n[0] == 0:
            if record_trajectory:
                t_rec.append(t)
                n_rec.append(n.copy())
                return t, False, (np.array(t_rec), np.array(n_rec))
            return t, False, None

        # Basin escape
        if n[0] < threshold_A:
            if record_trajectory:
                t_rec.append(t)
                n_rec.append(n.copy())
                return t, False, (np.array(t_rec), np.array(n_rec))
            return t, False, None

    if record_trajectory:
        t_rec.append(t_max)
        n_rec.append(n.copy())
        return t_max, True, (np.array(t_rec), np.array(n_rec))
    return t_max, True, None


def run_gillespie_survival(ss, p, N_A=100, n_runs=50, t_max_h=72, seed=42):
    """Run multiple Gillespie trials and count survival."""
    n_init, Omega = concentration_to_molecules_v3(ss, N_A)
    t_max_s = t_max_h * 3600
    rng = np.random.default_rng(seed)

    survived = 0
    escape_times = []

    for run in range(n_runs):
        _, alive, _ = gillespie_ssa_v3(n_init.copy(), Omega, p, t_max_s, rng)
        if alive:
            survived += 1
        escape_times.append(t_max_s if alive else _)

    return {
        'N_A': N_A,
        'n_runs': n_runs,
        'survived': survived,
        'survival_pct': survived / n_runs * 100,
        'n_init': n_init.tolist(),
        'Omega': float(Omega),
    }


# ============================================================
# 8. SENSITIVITY ANALYSIS (Sobol)
# ============================================================

def run_sensitivity(p_nom=None, N_sobol=512):
    """Sobol sensitivity analysis with SALib."""
    try:
        from SALib.sample import saltelli
        from SALib.analyze import sobol
    except ImportError:
        print("  [SKIP] SALib not installed")
        return None

    if p_nom is None:
        p_nom = TM6v3MinParams()

    param_names = ['k1', 'km', 'kd_A', 'kd_m', 'kd_fe', 'Km_f',
                   'f1', 'Ka', 'k_fe_gen', 'fe_supply']
    nom_values = [p_nom.k1, p_nom.km, p_nom.kd_A, p_nom.kd_m,
                  p_nom.kd_fe, p_nom.Km_f, p_nom.f1, p_nom.Ka,
                  p_nom.k_fe_gen, p_nom.fe_supply]

    problem = {
        'num_vars': len(param_names),
        'names': param_names,
        'bounds': [[v/5, v*5] for v in nom_values]
    }

    X = saltelli.sample(problem, N_sobol, calc_second_order=False)
    print(f"  Sobol: {len(X)} ODE evaluations ({N_sobol} base samples)")

    # ------------------------------------------------------------------
    # TWO OBSERVABLES (see paper/reviews/KineticTrap/SOBOL_OBSERVABLES.md).
    # Computed from the SAME samples (no extra ODE runs):
    #   Astar    : steady-state formate A* (mM) -- which params set the ALIVE LEVEL.
    #   survival : binary alive/dead (A* > 0.1 mM) -- which params govern crossing the
    #              separatrix into the dead trap (the bistability / "protocell survival").
    # *** S_T RANKING IS OBSERVABLE-DEPENDENT ***: e.g. membrane corrosion kd_m is ~0
    # for Astar but a top-3 driver for survival. NEVER compare an S_T number from one
    # observable against a result file / manuscript figure for the other.
    # ------------------------------------------------------------------
    Y_astar = np.zeros(len(X))
    Y_surv = np.zeros(len(X))
    n_alive = 0

    for i, xi in enumerate(X):
        p_i = TM6v3MinParams()
        for j, name in enumerate(param_names):
            setattr(p_i, name, xi[j])

        try:
            ss_i, _ = find_steady_state(p_i, t_end=100*3600)
            Y_astar[i] = ss_i['a'] * 1e3  # mM
        except:
            Y_astar[i] = 0.0
        alive = Y_astar[i] > 0.1
        Y_surv[i] = 1.0 if alive else 0.0
        if alive:
            n_alive += 1

        if (i + 1) % max(1, len(X) // 10) == 0:
            pct = (i + 1) / len(X) * 100
            print(f"    {i+1}/{len(X)} ({pct:.0f}%)")

    frac_alive = n_alive / len(X)
    print(f"  Fraction alive: {frac_alive*100:.1f}%")

    # Analyse BOTH observables on the same sample matrix.
    Si_astar = sobol.analyze(problem, Y_astar, calc_second_order=False)
    Si_surv = sobol.analyze(problem, Y_surv, calc_second_order=False)

    def _pack(Si):
        ranked = sorted(zip(param_names, Si['S1'], Si['ST']), key=lambda x: -x[2])
        return {
            'S1': Si['S1'].tolist(),
            'ST': Si['ST'].tolist(),
            'ranked': [{'name': n, 'S1': float(s1), 'ST': float(st)}
                       for n, s1, st in ranked],
        }

    results = {
        'param_names': param_names,
        'bounds_factor': 5,  # parameter ranges = [nominal/5, nominal*5]
        'n_evaluations': len(X),
        'frac_alive': frac_alive,
        # observable-keyed indices -- DO NOT compare across observables.
        'observables': {
            'Astar_mM': {'description': 'steady-state formate A* (mM)', **_pack(Si_astar)},
            'survival': {'description': 'binary alive/dead, A* > 0.1 mM', **_pack(Si_surv)},
        },
        # back-compat top-level = Astar observable (legacy default).
        'observable_of_toplevel': 'Astar_mM',
        'S1': Si_astar['S1'].tolist(),
        'ST': Si_astar['ST'].tolist(),
    }
    results['ranked'] = results['observables']['Astar_mM']['ranked']

    for label, Si in [('Astar (mM)', Si_astar), ('survival (0/1)', Si_surv)]:
        ranked = sorted(zip(param_names, Si['S1'], Si['ST']), key=lambda x: -x[2])
        print(f"\n  [observable: {label}]  {'Parameter':<12s} {'S1':>8s} {'ST':>8s}")
        print(f"  {'-'*40}")
        for name, s1, st in ranked:
            marker = " ***" if st > 0.3 else (" **" if st > 0.1 else "")
            print(f"  {name:<12s} {s1:8.3f} {st:8.3f}{marker}")

    return results


# ============================================================
# 9. PLOTS
# ============================================================

def plot_ode_trajectory(sol, ss, title='TM6v3 Minimal: ODE Trajectory'):
    """Plot ODE trajectory."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [SKIP] matplotlib not available")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    t_hours = sol.t / 3600
    labels = ['A (formate)', 'M (membrane)', 'Fe (Fe2+)']
    units = ['mM', 'mM', 'mM']

    for i, (ax, label, unit) in enumerate(zip(axes, labels, units)):
        ax.plot(t_hours, sol.y[i] * 1e3, 'b-', linewidth=1.5)
        ax.axhline(list(ss.values())[i] * 1e3, color='r', linestyle='--',
                   alpha=0.5, label=f'steady state')
        ax.set_xlabel('Time (h)')
        ax.set_ylabel(f'{label} ({unit})')
        ax.set_title(label)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'tm6v3_min_ode_trajectory.png', dpi=150)
    plt.close()
    print(f"  -> {OUT_DIR / 'tm6v3_min_ode_trajectory.png'}")


def plot_autopoiesis_test(autopoiesis_results, title='TM6v3: Autopoiesis Test'):
    """Plot autopoiesis test results."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [SKIP] matplotlib not available")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    test_names = ['km_zero', 'all_zero', 'control', 'M0_zero_A_alive']
    test_labels = ['km=0 (no M reproduction)', 'A=0,M=0 (no seed)',
                   'Control (steady state)', 'M=0,A>0 (self-recovery)']

    for ax_idx, (test_name, test_label) in enumerate(
            zip(test_names, test_labels)):
        r = autopoiesis_results[test_name]
        sol = r['sol']
        t_hours = sol.t / 3600

        ax = axes[ax_idx // 2][ax_idx % 2]
        ax.plot(t_hours, sol.y[0] * 1e3, 'b-', linewidth=1.5, label='A (formate)')
        ax.plot(t_hours, sol.y[1] * 1e3, 'g--', linewidth=1.5, label='M (membrane)')
        ax.plot(t_hours, sol.y[2] * 1e3, 'r:', linewidth=1.5, label='Fe (Fe2+)')
        ax.set_xlabel('Time (h)')
        ax.set_ylabel('Concentration (mM)')
        ax.set_title(f'{test_label}')
        status = 'ALIVE' if r['alive'] else 'DEAD'
        ax.annotate(status, xy=(0.95, 0.95), xycoords='axes fraction',
                    fontsize=14, fontweight='bold',
                    color='green' if status == 'ALIVE' else 'red',
                    ha='right', va='top')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'tm6v3_min_autopoiesis_test.png', dpi=150)
    plt.close()
    print(f"  -> {OUT_DIR / 'tm6v3_min_autopoiesis_test.png'}")


def plot_bistability(bist_results, title='TM6v3: Bistability Scan'):
    """Plot bistability scan."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [SKIP] matplotlib not available")
        return

    f1_vals = [r['f1'] for r in bist_results]
    a_alive = [r['A_alive_mM'] for r in bist_results]
    a_dead = [r['A_dead_mM'] for r in bist_results]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(f1_vals, a_alive, 'b-o', markersize=4, label='A* (from alive IC)')
    ax.plot(f1_vals, a_dead, 'r-s', markersize=4, label='A* (from dead IC)')
    ax.set_xscale('log')
    ax.set_xlabel('f1 (M)')
    ax.set_ylabel('A* (mM)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Mark bistable region
    bistable_f1 = [r['f1'] for r in bist_results if r['bistable']]
    if bistable_f1:
        ax.axvspan(min(bistable_f1), max(bistable_f1), alpha=0.15, color='yellow',
                   label='bistability')
        ax.legend()

    plt.tight_layout()
    plt.savefig(OUT_DIR / 'tm6v3_min_bistability.png', dpi=150)
    plt.close()
    print(f"  -> {OUT_DIR / 'tm6v3_min_bistability.png'}")


# ============================================================
# 10. MAIN
# ============================================================

def main():
    t_start = time.time()

    print("=" * 70)
    print("  TM6v3 MINIMAL PROOF-OF-CONCEPT")
    print("  3 variables: A (formate), M (pentlandite+mackinawite), Fe (Fe2+)")
    print("  Architecture: G3c bilayer + minimal topology")
    print("=" * 70)

    p = TM6v3MinParams()
    print(f"\n  Parameters: {p}")

    report = {
        'model': 'TM6v3_minimal',
        'task': 'B1',
        'variables': ['A (formate)', 'M (pentlandite+mackinawite)', 'Fe (Fe2+)'],
        'architecture': 'G3c bilayer',
        'params': {k: getattr(p, k) for k in
                   ['k1', 'Ka', 'f1', 'Km_f', 'km', 'k_fe_gen', 'fe_supply',
                    'kd_A', 'kd_m', 'kd_fe']}
    }

    # ---- 1. ODE steady state ----
    print("\n[1/7] Finding steady state (500 h)...")
    ss, sol = find_steady_state(p)

    print(f"  Steady state (mM):")
    for k, v in ss.items():
        print(f"    {k.upper():3s} = {v*1e3:.4f}")

    alive = ss['a'] > 1e-4
    print(f"  Alive: {'YES' if alive else 'NO'}")

    report['steady_state'] = {
        'values_mM': {k: round(v*1e3, 6) for k, v in ss.items()},
        'alive': alive
    }

    # Parameter tuning if dead
    if not alive:
        print("\n  System is dead! Tuning parameters...")
        for k1_mult in [2, 5, 10, 20, 50]:
            p_try = TM6v3MinParams()
            p_try.k1 = p.k1 * k1_mult
            ss_try, _ = find_steady_state(p_try, t_end=200*3600)
            if ss_try['a'] > 1e-4:
                print(f"  -> Alive at k1 x {k1_mult}: A = {ss_try['a']*1e3:.3f} mM")
                p = p_try
                ss = ss_try
                sol = _
                alive = True
                report['parameter_tuning'] = f'k1 x {k1_mult}'
                break

        if not alive:
            # Try increasing km
            for km_mult in [2, 5, 10]:
                p_try = TM6v3MinParams()
                p_try.km = p.km * km_mult
                ss_try, _ = find_steady_state(p_try, t_end=200*3600)
                if ss_try['a'] > 1e-4:
                    print(f"  -> Alive at km x {km_mult}: A = {ss_try['a']*1e3:.3f} mM")
                    p = p_try
                    ss = ss_try
                    sol = _
                    alive = True
                    report['parameter_tuning'] = f'km x {km_mult}'
                    break

    if not alive:
        print("\n  ERROR: could not find alive steady state!")
        print("  Manual parameter tuning required.")
        with open(OUT_DIR / 'tm6v3_min_report.json', 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        return report

    # ---- 2. Stability ----
    print("\n[2/7] Checking stability (Jacobian)...")
    stab = check_stability(ss, p)
    print(f"  Stable: {'YES' if stab['stable'] else 'NO'}")
    if stab['stable']:
        print(f"  lambda_att = {stab['lambda_att']:.2e} s^-1")
        print(f"  tau_relax = {stab['tau_relax_hours']:.1f} h")
    report['stability'] = {k: v for k, v in stab.items() if k != 'eigenvalues'}

    # ---- 3. Homeostasis ----
    print("\n[3/7] Homeostasis test (-95% A)...")
    homeo = test_homeostasis(ss, p)
    print(f"  A(72h) = {homeo['a_final_mM']:.3f} mM")
    print(f"  Recovery: {homeo['recovery_fraction']:.1%}")
    print(f"  t(90%) = {homeo['t_recovery_90pct_hours']:.1f} h")
    report['homeostasis'] = homeo

    # ---- 4. Autopoiesis test (KEY) ----
    print("\n[4/7] AUTOPOIESIS TEST...")
    autopoiesis = test_autopoiesis(ss, p)

    for key in ['km_zero', 'all_zero', 'control', 'M0_zero_A_alive']:
        r = autopoiesis[key]
        status = 'ALIVE' if r['alive'] else 'DEAD'
        print(f"  {r['description'][:50]:<50s} -> A={r['A_final_mM']:.4f} mM [{status}]")

    print(f"\n  AUTOPOIESIS: {'PASS' if autopoiesis['autopoiesis_pass'] else 'FAIL'}")
    if autopoiesis['autopoiesis_pass']:
        print(f"    -> Membrane necessary (km=0 kills)")
        print(f"    -> System does not self-start (A=0,M=0 dead)")
        print(f"    -> Metabolite rebuilds membrane (M=0,A>0 alive)")
        print(f"    -> Autopoietic loop: A -> Fe -> M -> f1 -> R1 -> A")

    report['autopoiesis'] = {
        k: {kk: vv for kk, vv in v.items() if kk != 'sol'}
        for k, v in autopoiesis.items() if isinstance(v, dict)
    }
    report['autopoiesis']['pass'] = autopoiesis['autopoiesis_pass']

    # ---- 5. Bistability ----
    print("\n[5/7] Bistability scan (f1)...")
    bist = scan_bistability(p)
    n_bistable = sum(1 for r in bist if r['bistable'])
    print(f"  Bistable points: {n_bistable}/{len(bist)}")
    if n_bistable > 0:
        bist_f1 = [r['f1'] for r in bist if r['bistable']]
        print(f"  Bistability range: f1 = {min(bist_f1):.2e} -- {max(bist_f1):.2e}")
        print(f"  f1 nominal = {p.f1:.2e}, margin = {p.f1 / min(bist_f1):.1f}x")
    report['bistability'] = {
        'n_bistable': n_bistable,
        'scan': bist
    }

    # ---- 6. Gillespie SSA ----
    print("\n[6/7] Gillespie SSA...")
    gillespie_results = {}

    for N_A in [100, 300, 1000]:
        n_runs = 50
        print(f"\n  N_A = {N_A} ({n_runs} runs, 72 h)...")
        t0 = time.time()
        g_res = run_gillespie_survival(ss, p, N_A=N_A, n_runs=n_runs, t_max_h=72)
        dt = time.time() - t0
        print(f"    Survival: {g_res['survived']}/{n_runs} ({g_res['survival_pct']:.0f}%)")
        print(f"    n_init: {g_res['n_init']}")
        print(f"    Time: {dt:.1f} s")
        gillespie_results[N_A] = g_res

    report['gillespie'] = gillespie_results

    # Long run N_A=100
    print(f"\n  Long run: N_A=100, 500 h, 30 runs...")
    t0 = time.time()
    g_long = run_gillespie_survival(ss, p, N_A=100, n_runs=30, t_max_h=500, seed=99)
    dt = time.time() - t0
    print(f"    Survival 500h: {g_long['survived']}/30 ({g_long['survival_pct']:.0f}%)")
    print(f"    Time: {dt:.1f} s")
    report['gillespie_long'] = g_long

    # ---- 7. Sensitivity Analysis ----
    print("\n[7/7] Sensitivity Analysis (Sobol)...")
    sa_results = run_sensitivity(p, N_sobol=512)
    if sa_results:
        report['sensitivity'] = sa_results

    # ---- Plots ----
    print("\n" + "=" * 70)
    print("PLOTS")
    print("=" * 70)
    plot_ode_trajectory(sol, ss)
    plot_autopoiesis_test(autopoiesis)
    plot_bistability(bist)

    # ---- SUMMARY ----
    total_time = time.time() - t_start

    print("\n" + "=" * 70)
    print("  SUMMARY: TM6v3 Minimal PoC (3 variables: A, M, Fe)")
    print("=" * 70)

    print(f"""
  ODE steady state:
    A*  = {ss['a']*1e3:.4f} mM (formate)
    M*  = {ss['m']*1e3:.4f} mM (pentlandite+mackinawite membrane)
    Fe* = {ss['fe']*1e3:.4f} mM (Fe2+)

  Stability: {'YES' if stab['stable'] else 'NO'}
  tau_relax = {stab['tau_relax_hours']:.1f} h

  Homeostasis (-95% A): {'PASS' if homeo['recovered'] else 'FAIL'}
    Recovery: {homeo['recovery_fraction']:.1%}
    t(90%) = {homeo['t_recovery_90pct_hours']:.1f} h

  Bistability: {'YES' if n_bistable > 0 else 'NO'}
  {f'  Range: f1 = {min(bist_f1):.2e} -- {max(bist_f1):.2e}' if n_bistable > 0 else ''}

  Gillespie (72 h):
    N_A=100:  {gillespie_results[100]['survival_pct']:.0f}% survival ({gillespie_results[100]['survived']}/50)
    N_A=300:  {gillespie_results[300]['survival_pct']:.0f}% survival ({gillespie_results[300]['survived']}/50)
    N_A=1000: {gillespie_results[1000]['survival_pct']:.0f}% survival ({gillespie_results[1000]['survived']}/50)

  Gillespie (500 h, N_A=100): {g_long['survival_pct']:.0f}% survival ({g_long['survived']}/30)

  Autopoiesis test:
    km=0 (no M reproduction)   -> {'DEAD' if not autopoiesis['km_zero']['alive'] else 'ALIVE!'} (A={autopoiesis['km_zero']['A_final_mM']:.4f} mM)
    A=0, M=0 (no seed)         -> {'DEAD' if not autopoiesis['all_zero']['alive'] else 'ALIVE!'} (A={autopoiesis['all_zero']['A_final_mM']:.4f} mM)
    Control (steady state)      -> {'ALIVE' if autopoiesis['control']['alive'] else 'DEAD!'} (A={autopoiesis['control']['A_final_mM']:.4f} mM)
    M=0, A>0 (self-recovery)    -> {'ALIVE' if autopoiesis['M0_zero_A_alive']['alive'] else 'DEAD!'} (A={autopoiesis['M0_zero_A_alive']['A_final_mM']:.4f} mM)
    AUTOPOIESIS: {'PASS' if autopoiesis['autopoiesis_pass'] else 'FAIL'}""")

    if sa_results:
        print(f"\n  Sensitivity (Sobol ST):")
        for r in sa_results['ranked'][:5]:
            marker = " ***" if r['ST'] > 0.3 else (" **" if r['ST'] > 0.1 else "")
            print(f"    {r['name']:<12s}: ST = {r['ST']:.3f}{marker}")
        print(f"  Fraction alive: {sa_results['frac_alive']*100:.1f}%")

    print(f"\n  Time: {total_time:.0f} s ({total_time/60:.1f} min)")
    print("=" * 70)

    # Save
    report['summary'] = {
        'alive': alive,
        'stable': stab['stable'],
        'homeostasis': homeo['recovered'],
        'autopoiesis': autopoiesis['autopoiesis_pass'],
        'bistability': n_bistable > 0,
        'gillespie_100_pct': gillespie_results[100]['survival_pct'],
        'gillespie_1000_pct': gillespie_results[1000]['survival_pct'],
        'total_time_s': round(total_time, 1),
    }

    report_path = OUT_DIR / 'tm6v3_min_report.json'
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"  Report: {report_path}")

    return report


if __name__ == '__main__':
    main()
