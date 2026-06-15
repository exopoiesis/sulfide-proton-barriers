#!/usr/bin/env python3
"""
Figure 4: Activation Barrier Comparison across Iron Sulfide Minerals.

Bar chart of E_a for H diffusion with DFT literature references,
diffusion coefficients, and transit times through 200 nm membrane.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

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


def arrhenius_D(Ea_eV, T=298, D0=1e-3, a=3.0e-8):
    """Estimate D_H from Arrhenius with typical prefactor.

    D = (a^2 * nu) * exp(-Ea/kT), with nu ~ D0/a^2 ~ 10^13 s^-1.
    Using D0 ~ 1e-3 cm^2/s as conventional prefactor.
    """
    kT = 8.617333e-5 * T  # eV
    return D0 * np.exp(-Ea_eV / kT)


def tau_transit(D, L_cm=200e-7):
    """Transit time: tau = L^2 / (2D)."""
    if D <= 0:
        return np.inf
    return L_cm**2 / (2 * D)


def format_time(t_s):
    """Human-readable time format."""
    if t_s < 1:
        return f'{t_s:.1f} s'
    elif t_s < 3600:
        return f'{t_s / 60:.0f} min'
    elif t_s < 86400:
        return f'{t_s / 3600:.1f} h'
    elif t_s < 3.15e7:
        return f'{t_s / 86400:.0f} d'
    elif t_s < 3.15e10:
        return f'{t_s / 3.15e7:.0f} yr'
    else:
        exp = int(np.log10(t_s / 3.15e7))
        return f'10$^{{{exp}}}$ yr'


def main():
    # Data
    minerals = [
        'Mackinawite\n(intra)',
        'Pyrite\n(vacancy)',
        'Pentlandite\n(vacancy, prim.)',
        'Pentlandite\n(vacancy, 2x2x2)',
        'Mackinawite\n(inter)',
    ]
    Ea_values = [0.44, 0.79, 1.29, 1.43, 4.19]
    colors = ['#4CAF50', '#9E9E9E', '#7FAED4', '#2266AA', '#F44336']
    edge_colors = ['#2E7D32', '#616161', '#4A7BA7', '#1A4A7A', '#C62828']

    # DFT literature references
    dft_refs = {
        'Mackinawite DFT (lit.)': 1.12,
    }

    # Compute D_H and tau
    D_values = [arrhenius_D(Ea) for Ea in Ea_values]
    tau_values = [tau_transit(D) for D in D_values]

    # Use actual computed D_H from JSON where available
    D_actual = [4.88e-10, None, 1.27e-24, 5.03e-27, 1.93e-73]
    tau_actual = [0.41, None, 1.58e14, 3.97e16, 1.03e63]

    # ── Plot ────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(minerals))
    bar_width = 0.6

    bars = ax.bar(x, Ea_values, bar_width, color=colors,
                  edgecolor=edge_colors, linewidth=1.5, zorder=3)

    # DFT literature reference lines
    line_styles = ['--', ':']
    line_colors = ['#FF9800', '#9C27B0']
    for i, (label, value) in enumerate(dft_refs.items()):
        ax.axhline(value, color=line_colors[i], ls=line_styles[i],
                   lw=1.5, alpha=0.8, zorder=2)
        ax.text(len(minerals) - 0.5, value + 0.05, label,
                fontsize=9, color=line_colors[i], ha='right',
                va='bottom', style='italic')

    # Barrier value labels on bars
    for i, (bar, Ea) in enumerate(zip(bars, Ea_values)):
        y_pos = bar.get_height() + 0.08
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                f'{Ea:.2f} eV',
                ha='center', va='bottom', fontsize=11, fontweight='bold',
                color=edge_colors[i])

    # D_H annotations below bars
    for i in range(len(minerals)):
        D = D_actual[i] if D_actual[i] is not None else D_values[i]
        tau = tau_actual[i] if tau_actual[i] is not None else tau_values[i]

        log_D = np.log10(D) if D > 0 else -999
        tau_str = format_time(tau)

        annotation = f'log$_{{10}}D_H$ = {log_D:.0f}\n$\\tau_{{200nm}}$ = {tau_str}'
        ax.text(x[i], -0.55, annotation,
                ha='center', va='top', fontsize=8, color='#444444',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='#F5F5F5',
                          edgecolor='#DDDDDD', alpha=0.9))

    # Formatting
    ax.set_xticks(x)
    ax.set_xticklabels(minerals, fontsize=10)
    ax.set_ylabel('Activation barrier $E_a$ (eV)', fontsize=13)
    ax.set_title('H Diffusion Barriers in Iron Sulfide Minerals\n'
                 '(MACE-MP-0 large, T = 298 K)',
                 fontsize=13, fontweight='bold', pad=12)

    ax.set_ylim(-1.2, max(Ea_values) + 0.8)
    ax.axhline(0, color='black', lw=0.5, zorder=1)
    ax.tick_params(direction='in', top=True, right=True)

    # Highlight the functional regime
    ax.axhspan(-0.1, 0.8, color='#E8F5E9', alpha=0.4, zorder=0)
    ax.text(0.02, 0.15, 'Functional\ntransport\nregime',
            transform=ax.transAxes, fontsize=9, color='#2E7D32',
            style='italic', va='center')

    # Blocking regime
    ax.axhspan(1.0, max(Ea_values) + 0.8, color='#FFEBEE', alpha=0.3, zorder=0)
    ax.text(0.02, 0.85, 'Blocking\nregime',
            transform=ax.transAxes, fontsize=9, color='#C62828',
            style='italic', va='center')

    fig.tight_layout()

    # Save
    out_base = f'{OUTDIR}/fig4_barrier_comparison'
    fig.savefig(f'{out_base}.png')
    fig.savefig(f'{out_base}.pdf')
    plt.close(fig)
    print('Saved: fig4_barrier_comparison.png')
    print('Saved: fig4_barrier_comparison.pdf')


if __name__ == '__main__':
    main()
