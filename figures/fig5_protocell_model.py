#!/usr/bin/env python3
"""
Figure 5: Protocell Model Results.

Three-panel figure:
(a) Reaction network diagram (A, M, Fe with feedback)
(b) ODE time evolution — convergence from two ICs
(c) Gillespie SSA — 10 trajectories + mean

ODE system (TM6v3-min, from simulations/tm6v3_minimal_poc.py):
  f1_eff = f1 * M / (Km_f + M)
  hill_a = A^2 / (Ka^2 + A^2)
  dA/dt  = k1 * f1_eff * hill_a - kd_A * A
  dM/dt  = km * A * Fe - kd_m * M
  dFe/dt = k_fe_gen * A + fe_supply - km * A * Fe - kd_fe * Fe

Steady state: A*=4.82 mM, M*=31.4 mM, Fe*=0.655 mM
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import numpy as np
from scipy.integrate import solve_ivp

plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'axes.linewidth': 1.2,
    'xtick.major.width': 1.0,
    'ytick.major.width': 1.0,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

OUTDIR = r'D:\home\ignat\project-third-matter\paper\figures'

# ── Model parameters (TM6v3-min, identical to tm6v3_minimal_poc.py) ──
PARAMS = dict(
    k1=1e-4,          # CO2 -> formate base rate (s^-1)
    Ka=7e-4,           # Hill half-saturation for A (M)
    f1=5e-3,           # max membrane feedback (M)
    Km_f=5e-4,         # membrane half-saturation for feedback (M)
    km=3e-2,           # membrane formation rate (s^-1 M^-1)
    k_fe_gen=5e-5,     # Fe generation from A (s^-1)
    fe_supply=5e-8,    # constant Fe supply (M/s)
    kd_A=1e-4,         # A degradation (s^-1)
    kd_m=3e-6,         # M degradation (s^-1)
    kd_fe=3e-4,        # Fe degradation (s^-1)
)


def ode_rhs(t, y, p):
    """Right-hand side of the ODE system (TM6v3-min).

    Equations:
      f1_eff = f1 * M / (Km_f + M)
      hill_a = A^2 / (Ka^2 + A^2)
      dA/dt  = k1 * f1_eff * hill_a - kd_A * A
      dM/dt  = km * A * Fe - kd_m * M
      dFe/dt = k_fe_gen * A + fe_supply - km * A * Fe - kd_fe * Fe
    """
    A, M, Fe = [max(v, 0) for v in y]

    # Membrane transport of resources
    f1_eff = p['f1'] * M / (p['Km_f'] + M)

    # Hill n=2 autocatalysis on A
    hill_a = A**2 / (p['Ka']**2 + A**2) if A > 0 else 0.0

    # R1: CO2 -> formate (catalysed by membrane)
    r1 = p['k1'] * f1_eff * hill_a

    # R3_M: Fe + A -> membrane M (consumes Fe)
    r3m = p['km'] * Fe * A

    # Fe generation
    r_fe_gen = p['k_fe_gen'] * A
    r_fe_supply = p['fe_supply']

    # Degradation
    d_a = p['kd_A'] * A
    d_m = p['kd_m'] * M
    d_fe = p['kd_fe'] * Fe

    dA = r1 - d_a
    dM = r3m - d_m
    dFe = r_fe_gen + r_fe_supply - r3m - d_fe

    return [dA, dM, dFe]


def run_ode(y0, t_span=(0, 500 * 3600), n_points=2000):
    """Solve ODE and return time (hours) and concentrations (mM)."""
    sol = solve_ivp(ode_rhs, t_span, y0, args=(PARAMS,),
                    method='LSODA', dense_output=True,
                    max_step=100,
                    rtol=1e-10, atol=1e-14)
    t = np.linspace(t_span[0], t_span[1], n_points)
    y = sol.sol(t)
    return t / 3600, y  # convert to hours, concentrations in M


# ── Gillespie SSA (matching tm6v3_minimal_poc.py propensities) ───────
# Stoichiometric matrix: 7 reactions x 3 species (A, M, Fe)
NU = np.array([
    [+1,  0,  0],   # R1:  -> A (autocatalysis)
    [ 0, +1, -1],   # R3M: Fe -> M (membrane formation, consumes Fe)
    [ 0,  0, +1],   # R_Fe_gen: A -> A + Fe
    [ 0,  0, +1],   # R_Fe_supply: -> Fe
    [-1,  0,  0],   # D_A: A -> 0
    [ 0, -1,  0],   # D_M: M -> 0
    [ 0,  0, -1],   # D_Fe: Fe -> 0
], dtype=np.int32)


def gillespie_ssa(y0_counts, t_max_s, Omega, seed=None,
                  max_steps=50_000_000, dt_record=360.0):
    """Run one Gillespie SSA trajectory using Omega scaling.

    Molecule counts: N_A, N_M, N_Fe.
    Omega = N_A_target / c_A* (system size parameter).
    Concentrations recovered as c = N / Omega.

    Memory-efficient: only records state at fixed intervals (dt_record seconds)
    instead of storing every single reaction event.

    Parameters
    ----------
    y0_counts : list of 3 ints — initial molecule counts [N_A, N_M, N_Fe]
    t_max_s : float — maximum simulation time in seconds
    Omega : float — system size parameter
    seed : int or None — RNG seed
    max_steps : int — safety limit on total reaction events
    dt_record : float — recording interval in seconds (default 360 = 6 min)

    Returns
    -------
    (t_record, N_A_record) — arrays on a regular time grid
    """
    rng = np.random.default_rng(seed)
    p = PARAMS

    N_A, N_M, N_Fe = [int(x) for x in y0_counts]
    t = 0.0

    # Pre-allocate recording arrays on a fixed time grid
    t_record = np.arange(0, t_max_s + dt_record, dt_record)
    n_rec = len(t_record)
    N_A_record = np.zeros(n_rec, dtype=np.float64)
    N_A_record[0] = N_A
    record_idx = 1  # next index to fill

    n = np.array([N_A, N_M, N_Fe], dtype=np.int64)
    n_steps = 0

    while t < t_max_s and n_steps < max_steps:
        # Convert counts to concentrations (M)
        c_A = n[0] / Omega
        c_M = n[1] / Omega
        c_Fe = n[2] / Omega

        # Membrane transport
        f1_eff = p['f1'] * c_M / (p['Km_f'] + c_M) if c_M > 0 else 0.0

        # Hill n=2
        hill_a = c_A**2 / (p['Ka']**2 + c_A**2) if c_A > 0 else 0.0

        # Propensities (molecules/s)
        a = np.zeros(7)
        a[0] = Omega * p['k1'] * f1_eff * hill_a     # R1: autocatalysis
        a[1] = p['km'] * n[2] * c_A                    # R3M: Fe + A -> M
        a[2] = p['k_fe_gen'] * n[0]                     # R_Fe_gen: A -> A + Fe
        a[3] = Omega * p['fe_supply']                    # R_Fe_supply: -> Fe
        a[4] = p['kd_A'] * n[0]                          # D_A
        a[5] = p['kd_m'] * n[1]                           # D_M
        a[6] = p['kd_fe'] * n[2]                          # D_Fe
        a = np.maximum(a, 0)

        a_total = np.sum(a)
        if a_total <= 0:
            # Fill remaining record slots with current state (absorbing)
            while record_idx < n_rec:
                N_A_record[record_idx] = n[0]
                record_idx += 1
            break

        # Time to next reaction
        dt = rng.exponential(1.0 / a_total)
        t += dt
        if t > t_max_s:
            # Fill remaining with current state
            while record_idx < n_rec:
                N_A_record[record_idx] = n[0]
                record_idx += 1
            break

        # Record state at all grid points we just passed
        while record_idx < n_rec and t >= t_record[record_idx]:
            N_A_record[record_idx] = n[0]
            record_idx += 1

        # Choose reaction
        r = rng.random() * a_total
        cumsum = 0.0
        j = 0
        for j in range(7):
            cumsum += a[j]
            if cumsum >= r:
                break

        # Apply stoichiometry
        n += NU[j]
        np.clip(n, 0, None, out=n)
        n_steps += 1

        # Death: A=0
        if n[0] == 0:
            # Fill remaining with 0
            while record_idx < n_rec:
                N_A_record[record_idx] = 0
                record_idx += 1
            break

    # Safety: if loop ended due to max_steps, fill remaining
    while record_idx < n_rec:
        N_A_record[record_idx] = n[0]
        record_idx += 1

    return (t_record, N_A_record)


def draw_network(ax):
    """Panel (a): Reaction network diagram."""
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('(a) Reaction network', fontsize=12, fontweight='bold', pad=10)

    # Node positions (triangle)
    nodes = {
        'A': (0, 1.0),
        'M': (-1.0, -0.6),
        'Fe': (1.0, -0.6),
    }
    node_colors = {
        'A': '#2196F3',
        'M': '#FF9800',
        'Fe': '#4CAF50',
    }
    node_labels = {
        'A': 'A\n(formate)',
        'M': 'M\n(membrane)',
        'Fe': 'Fe$^{2+}$',
    }

    # Draw nodes
    for name, (cx, cy) in nodes.items():
        circle = plt.Circle((cx, cy), 0.35, facecolor=node_colors[name],
                             edgecolor='black', linewidth=1.5, alpha=0.85,
                             zorder=5)
        ax.add_patch(circle)
        ax.text(cx, cy, node_labels[name], ha='center', va='center',
                fontsize=9, fontweight='bold', color='white', zorder=6)

    # Arrows between nodes
    arrow_kw = dict(arrowstyle='->', mutation_scale=18, lw=2.0)

    # Food -> A (R1: CO2 reduction)
    ax.annotate('', xy=(0, 0.62), xytext=(0, 1.4),
                arrowprops=dict(**arrow_kw, color='#2196F3'))
    ax.text(0.25, 1.25, 'R1\n(CO$_2$ red.)', fontsize=7, color='#1565C0',
            ha='left', va='center')
    ax.text(0, 1.5, 'CO$_2$', fontsize=9, fontweight='bold',
            color='#666666', ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.15', facecolor='#EEEEEE',
                      edgecolor='#999999'))

    # A -> Fe (R3: Fe generation)
    ax.annotate('', xy=(0.72, -0.38), xytext=(0.25, 0.68),
                arrowprops=dict(**arrow_kw, color='#4CAF50'))
    ax.text(0.7, 0.25, 'R3', fontsize=8, color='#2E7D32',
            fontweight='bold', ha='center')

    # Fe -> M (R4: membrane growth)
    ax.annotate('', xy=(-0.65, -0.55), xytext=(0.65, -0.55),
                arrowprops=dict(**arrow_kw, color='#FF9800'))
    ax.text(0.0, -0.85, 'R4 (A$\\cdot$Fe$\\to$M)', fontsize=7,
            color='#E65100', ha='center')

    # M -> A feedback (dashed, positive feedback via f1)
    ax.annotate('', xy=(-0.2, 0.68), xytext=(-0.78, -0.28),
                arrowprops=dict(arrowstyle='->', mutation_scale=18, lw=2.0,
                                color='#E91E63', linestyle='dashed'))
    ax.text(-0.85, 0.35, 'f$_1$', fontsize=11, color='#C2185B',
            fontweight='bold', ha='center',
            bbox=dict(boxstyle='round,pad=0.1', facecolor='#FCE4EC',
                      edgecolor='#E91E63'))
    ax.text(-1.15, 0.15, 'positive\nfeedback', fontsize=7, color='#C2185B',
            ha='center', style='italic')


def draw_ode(ax):
    """Panel (b): ODE time evolution.

    Two ICs converge to the same steady state.
    Y axis is linear (concentrations in mM).
    """
    ax.set_title('(b) ODE: convergence to steady state', fontsize=12,
                 fontweight='bold', pad=10)

    # IC 1: low initial (within alive basin)
    t1, y1 = run_ode([5e-3, 1e-5, 1e-4])
    # IC 2: high initial (above steady state)
    t2, y2 = run_ode([1e-2, 5e-2, 5e-3])

    # Plot A (in mM)
    ax.plot(t1, y1[0] * 1000, '-', color='#2196F3',
            lw=1.8, label='A (IC low)')
    ax.plot(t2, y2[0] * 1000, '--', color='#2196F3',
            lw=1.8, label='A (IC high)')

    # Plot M (in mM)
    ax.plot(t1, y1[1] * 1000, '-', color='#FF9800',
            lw=1.8, label='M (IC low)')
    ax.plot(t2, y2[1] * 1000, '--', color='#FF9800',
            lw=1.8, label='M (IC high)')

    # Plot Fe (in mM) - scale up for visibility
    ax.plot(t1, y1[2] * 1000, '-', color='#4CAF50',
            lw=1.8, label='Fe (IC low)')
    ax.plot(t2, y2[2] * 1000, '--', color='#4CAF50',
            lw=1.8, label='Fe (IC high)')

    ax.set_xlabel('Time (h)', fontsize=11)
    ax.set_ylabel('Concentration (mM)', fontsize=11)
    ax.legend(fontsize=7, ncol=2, loc='center right', framealpha=0.9)
    ax.set_xlim(0, 500)
    ax.set_ylim(bottom=0)
    ax.tick_params(direction='in', top=True, right=True)

    # Steady state annotation
    A_ss = y1[0, -1] * 1000
    M_ss = y1[1, -1] * 1000
    Fe_ss = y1[2, -1] * 1000
    ax.text(0.02, 0.95,
            f'A*={A_ss:.2f} mM\n'
            f'M*={M_ss:.1f} mM\n'
            f'Fe*={Fe_ss:.3f} mM',
            transform=ax.transAxes, fontsize=7.5, va='top',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='#F5F5F5',
                      edgecolor='#CCCCCC'))

    return A_ss, M_ss, Fe_ss


def draw_gillespie(ax):
    """Panel (c): Gillespie SSA trajectories.

    Uses Omega scaling matching tm6v3_minimal_poc.py.
    V = 10e-12 L (10 pL), N_A(0)=100.

    Memory-efficient: gillespie_ssa returns data on a fixed time grid,
    so no interpolation is needed.
    """
    t_max = 48 * 3600  # 48 hours (reduced from 72 for speed)
    N_A0 = 100
    n_traj = 5  # reduced from 10 for speed with large Omega

    ax.set_title(f'(c) Gillespie SSA ({n_traj} trajectories)', fontsize=12,
                 fontweight='bold', pad=10)

    # Compute steady state concentrations (M) for Omega calculation
    _, y_ss = run_ode([5e-3, 1e-4, 5e-4])
    c_A_star = y_ss[0, -1]  # A* in M
    c_M_star = y_ss[1, -1]  # M* in M
    c_Fe_star = y_ss[2, -1]  # Fe* in M

    # Omega = N_A_target / c_A*
    Omega = N_A0 / c_A_star
    print(f'  Omega = {Omega:.0f}')

    # Initial molecule counts from concentrations
    N_M0 = max(1, int(round(c_M_star * Omega)))
    N_Fe0 = max(1, int(round(c_Fe_star * Omega)))

    # dt_record for Gillespie (6 minutes = 360 s)
    dt_record = 360.0

    # Run trajectories
    t_grid = None
    A_all = []
    survived = 0

    for i in range(n_traj):
        print(f'  Gillespie trajectory {i + 1}/{n_traj} ...', end=' ',
              flush=True)
        ts, As = gillespie_ssa(
            [N_A0, N_M0, N_Fe0], t_max, Omega=Omega, seed=42 + i,
            max_steps=50_000_000, dt_record=dt_record
        )
        print(f'done (final N_A={As[-1]:.0f})')

        if t_grid is None:
            t_grid = ts
            A_all = np.zeros((n_traj, len(t_grid)))

        A_all[i] = As

        # Plot individual trajectory (thin, transparent)
        ax.plot(t_grid / 3600, As, '-', color='#90CAF9',
                lw=0.8, alpha=0.5)

        # Check survival
        if As[-1] > 0:
            survived += 1

    # Mean trajectory
    A_mean = np.mean(A_all, axis=0)
    ax.plot(t_grid / 3600, A_mean, '-', color='#1565C0', lw=2.5,
            label='Mean ($N_A$)', zorder=5)

    # Shade +/- std
    A_std = np.std(A_all, axis=0)
    ax.fill_between(t_grid / 3600,
                    np.maximum(A_mean - A_std, 0),
                    A_mean + A_std,
                    color='#2196F3', alpha=0.15)

    t_max_h = t_max / 3600
    ax.set_xlabel('Time (h)', fontsize=11)
    ax.set_ylabel('$N_A$ (molecule count)', fontsize=11)
    ax.set_xlim(0, t_max_h)
    ax.set_ylim(bottom=0)
    ax.tick_params(direction='in', top=True, right=True)

    ax.legend(fontsize=9, loc='upper right')

    # Survival annotation
    ax.text(0.02, 0.95,
            f'Survival: {survived}/{n_traj} ({100 * survived / n_traj:.0f}%)\n'
            f'$N_A$(0) = {N_A0}, $\\Omega$ = {Omega:.0f}',
            transform=ax.transAxes, fontsize=9, va='top',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8F5E9',
                      edgecolor='#4CAF50'))


def main():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    draw_network(axes[0])
    A_ss, M_ss, Fe_ss = draw_ode(axes[1])
    draw_gillespie(axes[2])

    fig.suptitle('TM6v3-min Protocell Model: Reaction Network, ODE, and '
                 'Stochastic Dynamics',
                 fontsize=13, fontweight='bold', y=1.03)
    fig.tight_layout()

    # Save
    out_base = f'{OUTDIR}/fig5_protocell_model'
    fig.savefig(f'{out_base}.png')
    fig.savefig(f'{out_base}.pdf')
    plt.close(fig)
    print('Saved: fig5_protocell_model.png')
    print('Saved: fig5_protocell_model.pdf')
    print(f'Steady states: A*={A_ss:.2f} mM, M*={M_ss:.1f} mM, Fe*={Fe_ss:.3f} mM')


if __name__ == '__main__':
    main()
