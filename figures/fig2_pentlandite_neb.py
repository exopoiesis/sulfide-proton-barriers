#!/usr/bin/env python3
"""
Figure 2: Pentlandite NEB Profiles.

Compares vacancy-mediated H diffusion barriers in primitive cell
(17 atoms) and 2x2x2 supercell (136 atoms) using MACE-MP-0 large.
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

# Hardcoded fallback data
FALLBACK_PRIMITIVE = [
    0.0, -0.713, 0.376, 1.290, 0.876, 0.251,
    -0.100, -0.532, -1.378, -1.485, -1.296, -0.774, -0.119
]
FALLBACK_SUPERCELL = [
    0.0, -1.520, -0.973, -0.508, -0.756, -0.003,
    0.827, 1.432, 1.212, 1.198, -0.723, -1.553, -0.091
]


def load_neb_data(filepath, key='neb_energies_eV'):
    """Load NEB energies from JSON, falling back to hardcoded values."""
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        # Try several possible keys
        for k in [key, 'neb_energies', 'image_energies', 'energies']:
            if k in data:
                return np.array(data[k]), data
        # If nested
        if 'neb' in data and 'energies' in data['neb']:
            return np.array(data['neb']['energies']), data
        raise KeyError(f'No energy key found in {filepath}')
    except (FileNotFoundError, json.JSONDecodeError, KeyError) as e:
        print(f'Warning: {e}. Using hardcoded values.')
        return None, None


def main():
    # Load data
    prim_file = os.path.join(RESULTS, 'q071_neb_pentlandite_large.json')
    super_file = os.path.join(RESULTS, 'q071_neb_pentlandite_2x2x2_large.json')

    prim_energies, prim_data = load_neb_data(prim_file)
    super_energies, super_data = load_neb_data(super_file)

    if prim_energies is None:
        prim_energies = np.array(FALLBACK_PRIMITIVE)
    if super_energies is None:
        super_energies = np.array(FALLBACK_SUPERCELL)

    # Normalize reaction coordinate to [0, 1]
    n_prim = len(prim_energies)
    n_super = len(super_energies)
    rc_prim = np.linspace(0, 1, n_prim)
    rc_super = np.linspace(0, 1, n_super)

    # Barrier heights
    Ea_prim = np.max(prim_energies)
    Ea_super = np.max(super_energies)

    # Create smooth interpolated curves
    from scipy.interpolate import make_interp_spline

    rc_smooth = np.linspace(0, 1, 200)

    # Primitive: spline interpolation
    if n_prim >= 4:
        spl_prim = make_interp_spline(rc_prim, prim_energies, k=3)
        prim_smooth = spl_prim(rc_smooth)
    else:
        prim_smooth = np.interp(rc_smooth, rc_prim, prim_energies)

    # Supercell: spline interpolation
    if n_super >= 4:
        spl_super = make_interp_spline(rc_super, super_energies, k=3)
        super_smooth = spl_super(rc_smooth)
    else:
        super_smooth = np.interp(rc_smooth, rc_super, super_energies)

    # ── Plot ────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5.5))

    # Plot smooth curves
    ax.plot(rc_smooth, prim_smooth, '--', color='#7FAED4', lw=1.5,
            alpha=0.6, zorder=1)
    ax.plot(rc_smooth, super_smooth, '-', color='#2266AA', lw=1.5,
            alpha=0.6, zorder=1)

    # Plot actual NEB images as markers
    ax.plot(rc_prim, prim_energies, 's', color='#7FAED4', markersize=7,
            markeredgecolor='#4A7BA7', markeredgewidth=1.0,
            label=f'Primitive cell (17 atoms), $E_a$ = {Ea_prim:.2f} eV',
            zorder=3)
    ax.plot(rc_super, super_energies, 'o', color='#2266AA', markersize=7,
            markeredgecolor='#1A4A7A', markeredgewidth=1.0,
            label=f'2$\\times$2$\\times$2 supercell (136 atoms), $E_a$ = {Ea_super:.2f} eV',
            zorder=3)

    # Barrier height annotations
    # Primitive barrier
    rc_max_prim = rc_prim[np.argmax(prim_energies)]
    ax.hlines(Ea_prim, 0, rc_max_prim, colors='#7FAED4', linestyles='dotted',
              lw=1.0, zorder=2)
    ax.annotate(f'{Ea_prim:.2f} eV',
                xy=(rc_max_prim, Ea_prim),
                xytext=(rc_max_prim - 0.15, Ea_prim + 0.25),
                fontsize=10, color='#4A7BA7',
                arrowprops=dict(arrowstyle='->', color='#4A7BA7', lw=1.0),
                ha='center')

    # Supercell barrier
    rc_max_super = rc_super[np.argmax(super_energies)]
    ax.hlines(Ea_super, 0, rc_max_super, colors='#2266AA', linestyles='dotted',
              lw=1.0, zorder=2)
    ax.annotate(f'{Ea_super:.2f} eV',
                xy=(rc_max_super, Ea_super),
                xytext=(rc_max_super + 0.15, Ea_super + 0.25),
                fontsize=10, color='#1A4A7A',
                arrowprops=dict(arrowstyle='->', color='#1A4A7A', lw=1.0),
                ha='center')

    # Zero line
    ax.axhline(0, color='gray', lw=0.5, ls='-', alpha=0.5)

    # Labels and formatting
    ax.set_xlabel('Reaction coordinate', fontsize=13)
    ax.set_ylabel('Relative energy (eV)', fontsize=13)
    ax.set_title('Pentlandite: Vacancy-Mediated H Diffusion (MACE-MP-0 large)',
                 fontsize=13, fontweight='bold', pad=12)
    ax.legend(fontsize=10, loc='lower left', framealpha=0.9,
              edgecolor='#CCCCCC')

    ax.set_xlim(-0.02, 1.02)
    y_min = min(np.min(prim_energies), np.min(super_energies)) - 0.3
    y_max = max(Ea_prim, Ea_super) + 0.6
    ax.set_ylim(y_min, y_max)

    ax.tick_params(direction='in', top=True, right=True)

    # Size convergence note
    delta = abs(Ea_super - Ea_prim)
    ax.text(0.98, 0.05,
            f'Size convergence: $\\Delta E_a$ = {delta:.2f} eV',
            transform=ax.transAxes, fontsize=9, ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#F8F8F8',
                      edgecolor='#CCCCCC'))

    fig.tight_layout()

    # Save
    out_base = f'{OUTDIR}/fig2_pentlandite_neb'
    fig.savefig(f'{out_base}.png')
    fig.savefig(f'{out_base}.pdf')
    plt.close(fig)
    print('Saved: fig2_pentlandite_neb.png')
    print('Saved: fig2_pentlandite_neb.pdf')


if __name__ == '__main__':
    main()
