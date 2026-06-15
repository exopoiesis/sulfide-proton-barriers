#!/usr/bin/env python3
"""
Figure 3: Mackinawite Dual NEB Profiles.

Two-panel figure comparing intra-layer (Grotthuss, 0.44 eV)
and inter-layer (van der Waals gap, 4.19 eV) H diffusion in
layered mackinawite (FeS, P4/nmm).
"""

import json
import os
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
RESULTS = r'D:\home\ignat\project-third-matter\results'

# Hardcoded fallback
FALLBACK_INTRA = [
    0.0, 0.015, 0.056, 0.197, 0.361, 0.430,
    0.440, 0.432, 0.358, 0.176, 0.053, 0.015, 0.0
]
FALLBACK_INTER = [
    0.0, 0.375, 1.326, 2.457, 4.188, 3.217,
    1.962, 1.583, 1.645, 1.672, 1.673, 0.783, 0.0
]


def load_mackinawite_data(filepath):
    """Load mackinawite NEB data from JSON."""
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        intra = np.array(data['intra_neb_energies_eV'])
        inter = np.array(data['inter_neb_energies_eV'])
        return intra, inter, data
    except (FileNotFoundError, json.JSONDecodeError, KeyError) as e:
        print(f'Warning: {e}. Using hardcoded values.')
        return np.array(FALLBACK_INTRA), np.array(FALLBACK_INTER), None


def plot_neb_panel(ax, rc, energies, rc_smooth, smooth_energies,
                   color, marker_color, Ea, title, label_extra=''):
    """Plot a single NEB panel."""
    ax.fill_between(rc_smooth, 0, smooth_energies, alpha=0.15, color=color)
    ax.plot(rc_smooth, smooth_energies, '-', color=color, lw=1.5, alpha=0.7)
    ax.plot(rc, energies, 'o', color=marker_color, markersize=7,
            markeredgecolor='black', markeredgewidth=0.8, zorder=5)

    # Zero line
    ax.axhline(0, color='gray', lw=0.5, ls='-', alpha=0.5)

    # Barrier annotation
    rc_max = rc[np.argmax(energies)]
    ax.hlines(Ea, 0, rc_max, colors=color, linestyles='dashed', lw=1.0)
    ax.annotate(f'$E_a$ = {Ea:.2f} eV',
                xy=(rc_max, Ea),
                xytext=(rc_max + 0.15, Ea * 0.85),
                fontsize=11, fontweight='bold', color=marker_color,
                arrowprops=dict(arrowstyle='->', color=marker_color, lw=1.2),
                ha='left')

    ax.set_xlabel('Reaction coordinate', fontsize=12)
    ax.set_ylabel('Relative energy (eV)', fontsize=12)
    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
    ax.set_xlim(-0.02, 1.02)
    ax.tick_params(direction='in', top=True, right=True)

    if label_extra:
        ax.text(0.97, 0.95, label_extra, transform=ax.transAxes,
                fontsize=9, ha='right', va='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#F8F8F8',
                          edgecolor='#CCCCCC'))


def main():
    mack_file = os.path.join(RESULTS, 'q071_neb_mackinawite_large.json')
    intra_e, inter_e, data = load_mackinawite_data(mack_file)

    Ea_intra = np.max(intra_e)
    Ea_inter = np.max(inter_e)

    # Smooth interpolation
    from scipy.interpolate import make_interp_spline

    rc_intra = np.linspace(0, 1, len(intra_e))
    rc_inter = np.linspace(0, 1, len(inter_e))
    rc_smooth = np.linspace(0, 1, 200)

    spl_intra = make_interp_spline(rc_intra, intra_e, k=3)
    spl_inter = make_interp_spline(rc_inter, inter_e, k=3)
    intra_smooth = spl_intra(rc_smooth)
    inter_smooth = spl_inter(rc_smooth)

    # ── Two-panel figure ────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Panel (a): Intra-layer
    plot_neb_panel(
        ax1, rc_intra, intra_e, rc_smooth, intra_smooth,
        color='#4CAF50', marker_color='#2E7D32',
        Ea=Ea_intra,
        title='(a) Intra-layer (Grotthuss)',
        label_extra='$d_{hop}$ = 3.67 \u00c5\n'
                     '$D_H$ ~ 5$\\times$10$^{-10}$ cm$^2$/s\n'
                     '$\\tau_{50nm}$ ~ 0.4 s'
    )
    ax1.set_ylim(-0.05, Ea_intra * 1.4)

    # Diffusion direction annotation
    ax1.annotate('', xy=(0.85, 0.5), xytext=(0.65, 0.5),
                 xycoords='axes fraction',
                 arrowprops=dict(arrowstyle='->', color='#4CAF50', lw=2.0))
    ax1.text(0.75, 0.44, 'in-plane', transform=ax1.transAxes,
             fontsize=8, ha='center', color='#2E7D32', style='italic')

    # Panel (b): Inter-layer
    plot_neb_panel(
        ax2, rc_inter, inter_e, rc_smooth, inter_smooth,
        color='#F44336', marker_color='#C62828',
        Ea=Ea_inter,
        title='(b) Inter-layer (vdW gap crossing)',
        label_extra='$d_{hop}$ = 3.49 \u00c5\n'
                     '$D_H$ ~ 10$^{-73}$ cm$^2$/s\n'
                     'Effectively blocked'
    )
    ax2.set_ylim(-0.3, Ea_inter * 1.3)

    # Diffusion direction annotation
    ax2.annotate('', xy=(0.85, 0.5), xytext=(0.65, 0.5),
                 xycoords='axes fraction',
                 arrowprops=dict(arrowstyle='->', color='#F44336', lw=2.0))
    ax2.text(0.75, 0.44, 'cross-layer', transform=ax2.transAxes,
             fontsize=8, ha='center', color='#C62828', style='italic')

    # Note about Y-axis scale difference
    fig.text(0.5, -0.02,
             'Note: Y-axis scales differ by ~10$\\times$'
             ' (0.44 eV intra vs 4.19 eV inter)',
             ha='center', fontsize=9, style='italic', color='#666666')

    fig.suptitle('Mackinawite (FeS): H Diffusion Pathways (MACE-MP-0 large)',
                 fontsize=13, fontweight='bold', y=1.02)
    fig.tight_layout()

    # Save
    out_base = f'{OUTDIR}/fig3_mackinawite_neb'
    fig.savefig(f'{out_base}.png')
    fig.savefig(f'{out_base}.pdf')
    plt.close(fig)
    print('Saved: fig3_mackinawite_neb.png')
    print('Saved: fig3_mackinawite_neb.pdf')


if __name__ == '__main__':
    main()
