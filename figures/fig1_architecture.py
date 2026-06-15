#!/usr/bin/env python3
"""
Figure 1: G3c Bilayer Architecture Schematic.

Publication-quality cross-section of the pentlandite+mackinawite
bilayer membrane showing proton blocking, electron transport,
and CO2 reduction.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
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


def main():
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.set_aspect('equal')
    ax.axis('off')

    # -- pH gradient background ------------------------------------------------
    # Inner chamber (left) - acidic, warm colors
    inner_bg = mpatches.FancyBboxPatch(
        (0.3, 0.5), 3.0, 7.0,
        boxstyle="round,pad=0.1",
        facecolor='#FFE0E0', edgecolor='none', alpha=0.5, zorder=0
    )
    ax.add_patch(inner_bg)

    # Outer chamber (right) - alkaline, cool colors
    outer_bg = mpatches.FancyBboxPatch(
        (6.7, 0.5), 3.0, 7.0,
        boxstyle="round,pad=0.1",
        facecolor='#D0E8FF', edgecolor='none', alpha=0.5, zorder=0
    )
    ax.add_patch(outer_bg)

    # pH labels
    ax.text(1.8, 7.2, 'pH 2-3', fontsize=14, fontweight='bold',
            color='#CC3333', ha='center', va='center')
    ax.text(1.8, 6.7, '(inner chamber)', fontsize=9, color='#CC3333',
            ha='center', va='center', style='italic')

    ax.text(8.2, 7.2, 'pH 8-9', fontsize=14, fontweight='bold',
            color='#2266AA', ha='center', va='center')
    ax.text(8.2, 6.7, '(outer / ocean)', fontsize=9, color='#2266AA',
            ha='center', va='center', style='italic')

    # -- Pentlandite layer (inner, thick) --------------------------------------
    pent_x = 3.6
    pent_w = 1.4  # represents 200-500 nm
    pent_rect = mpatches.FancyBboxPatch(
        (pent_x, 1.0), pent_w, 6.0,
        boxstyle="round,pad=0.05",
        facecolor='#4A7BA7', edgecolor='#2C4A6E', linewidth=2.0,
        alpha=0.85, zorder=2
    )
    ax.add_patch(pent_rect)

    # Pentlandite label and formula
    ax.text(pent_x + pent_w / 2, 4.8, 'Pentlandite', fontsize=11,
            fontweight='bold', color='white', ha='center', va='center',
            rotation=90, zorder=3)
    ax.text(pent_x + pent_w / 2, 3.5,
            '(Fe,Ni)$_9$S$_8$\n200-500 nm',
            fontsize=8, color='white', ha='center', va='center',
            rotation=90, zorder=3)

    # Properties box - pentlandite: placed as callout to the LEFT
    # Each property on its own line with generous spacing
    props_pent_lines = [
        r'$\sigma$ = 10-100 S/cm',
        r'$E_a^{H^+}$ = 1.43 eV',
        r'$D_{H^+}$ $\sim$ 10$^{-27}$ cm$^2$/s',
    ]
    props_pent_text = '\n'.join(props_pent_lines)
    ax.text(pent_x + pent_w / 2, 2.0, props_pent_text,
            fontsize=7, color='white', ha='center', va='center',
            rotation=90, zorder=3, linespacing=1.6,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#2C4A6E',
                      alpha=0.7, edgecolor='none'))

    # -- Mackinawite layer (outer, thin) ---------------------------------------
    mack_x = 5.2
    mack_w = 0.6  # represents 20-50 nm (thinner)
    mack_rect = mpatches.FancyBboxPatch(
        (mack_x, 1.0), mack_w, 6.0,
        boxstyle="round,pad=0.05",
        facecolor='#5EA55E', edgecolor='#2E6E2E', linewidth=2.0,
        alpha=0.85, zorder=2
    )
    ax.add_patch(mack_rect)

    # Mackinawite label and formula
    ax.text(mack_x + mack_w / 2, 4.8, 'Mackinawite', fontsize=10,
            fontweight='bold', color='white', ha='center', va='center',
            rotation=90, zorder=3)
    ax.text(mack_x + mack_w / 2, 3.5,
            'FeS\n20-50 nm',
            fontsize=8, color='white', ha='center', va='center',
            rotation=90, zorder=3)

    # Properties box - mackinawite: placed as callout to the RIGHT
    props_mack_lines = [
        r'$\eta_{onset}$ = 23 mV',
        r'$E_a^{intra}$ = 0.44 eV',
        r'CO$_2$ $\rightarrow$ HCOO$^-$',
    ]
    props_mack_text = '\n'.join(props_mack_lines)
    # Place outside the narrow mackinawite strip, to the right
    ax.text(6.25, 1.6, props_mack_text,
            fontsize=7.5, color='#2E6E2E', ha='left', va='center',
            linespacing=1.6, zorder=3,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8F5E8',
                      alpha=0.9, edgecolor='#2E6E2E', linewidth=0.8))
    # Connector line from mackinawite layer to properties box
    ax.annotate('', xy=(6.2, 1.6), xytext=(mack_x + mack_w, 1.6),
                arrowprops=dict(arrowstyle='-', color='#2E6E2E',
                                lw=0.8, linestyle='dotted'), zorder=3)

    # -- Arrows: H+ blocked ----------------------------------------------------
    # H+ trying to go from inner to outer - blocked
    for y_pos in [5.5, 4.0]:
        ax.annotate('', xy=(3.55, y_pos), xytext=(2.5, y_pos),
                    arrowprops=dict(arrowstyle='->', color='#CC3333',
                                    lw=2.0, connectionstyle='arc3,rad=0'),
                    zorder=4)
        # X mark (blocked)
        ax.text(3.75, y_pos, r'$\times$', fontsize=16, color='#CC3333',
                fontweight='bold', ha='center', va='center', zorder=5)

    ax.text(2.2, 5.5, r'H$^+$', fontsize=13, fontweight='bold',
            color='#CC3333', ha='center', va='center')
    ax.text(2.2, 4.0, r'H$^+$', fontsize=13, fontweight='bold',
            color='#CC3333', ha='center', va='center')
    ax.text(1.5, 4.75, 'BLOCKED', fontsize=9, fontweight='bold',
            color='#CC3333', ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.15', facecolor='#FFE0E0',
                      edgecolor='#CC3333', linewidth=0.8))

    # -- Arrows: e- transport through pentlandite ------------------------------
    # Electron flowing from inner to mackinawite surface
    ax.annotate('', xy=(5.15, 6.0), xytext=(3.55, 6.0),
                arrowprops=dict(arrowstyle='->', color='#FFD700',
                                lw=2.5, connectionstyle='arc3,rad=-0.15'),
                zorder=4)
    ax.text(4.35, 6.35, r'e$^-$', fontsize=13, fontweight='bold',
            color='#B8860B', ha='center', va='center', zorder=5)
    ax.text(4.35, 5.65, r'$\sigma$ = 10-100 S/cm',
            fontsize=7, color='#B8860B', ha='center', va='center',
            style='italic')

    # -- CO2 reduction on mackinawite surface ----------------------------------
    # CO2 coming from ocean side
    ax.annotate('', xy=(5.85, 2.8), xytext=(7.2, 2.8),
                arrowprops=dict(arrowstyle='->', color='#2266AA',
                                lw=2.0), zorder=4)
    ax.text(7.5, 2.8, r'CO$_2$', fontsize=12, fontweight='bold',
            color='#2266AA', ha='center', va='center')

    # Formate going to ocean
    ax.annotate('', xy=(7.8, 2.0), xytext=(5.85, 2.0),
                arrowprops=dict(arrowstyle='->', color='#2266AA',
                                lw=2.0), zorder=4)
    ax.text(7.5, 2.15, r'HCOO$^-$', fontsize=11, fontweight='bold',
            color='#116611', ha='center', va='bottom')

    # Reaction annotation on mackinawite surface
    ax.text(7.0, 2.4, r'CO$_2$ + H$_2$O + 2e$^-$',
            fontsize=7.5, color='#444444', ha='center', va='center')

    # -- Dimension annotations -------------------------------------------------
    # Pentlandite thickness
    ax.annotate('', xy=(pent_x, 0.65), xytext=(pent_x + pent_w, 0.65),
                arrowprops=dict(arrowstyle='<->', color='#333333', lw=1.2))
    ax.text(pent_x + pent_w / 2, 0.35, '200-500 nm',
            fontsize=9, ha='center', va='center', color='#333333')

    # Mackinawite thickness
    ax.annotate('', xy=(mack_x, 0.65), xytext=(mack_x + mack_w, 0.65),
                arrowprops=dict(arrowstyle='<->', color='#333333', lw=1.2))
    ax.text(mack_x + mack_w / 2, 0.35, '20-50 nm',
            fontsize=9, ha='center', va='center', color='#333333')

    # -- Fe0 anode (inner chamber) ---------------------------------------------
    fe_rect = mpatches.FancyBboxPatch(
        (0.8, 2.5), 1.0, 1.5,
        boxstyle="round,pad=0.1",
        facecolor='#888888', edgecolor='#555555', linewidth=1.5,
        alpha=0.8, zorder=2
    )
    ax.add_patch(fe_rect)
    ax.text(1.3, 3.25, r'Fe$^0$', fontsize=12, fontweight='bold',
            color='white', ha='center', va='center', zorder=3)
    ax.text(1.3, 2.85, 'anode', fontsize=8, color='#DDDDDD',
            ha='center', va='center', zorder=3)

    # Fe -> Fe2+ + 2e-
    ax.annotate('', xy=(3.55, 3.0), xytext=(1.85, 3.0),
                arrowprops=dict(arrowstyle='->', color='#888888',
                                lw=1.5, linestyle='dashed'), zorder=4)
    ax.text(2.7, 3.25, r'Fe$^{2+}$ + 2e$^-$', fontsize=8,
            color='#666666', ha='center', va='center')

    # -- Title -----------------------------------------------------------------
    ax.text(5.0, 7.8, 'G3c Bilayer Membrane Architecture',
            fontsize=15, fontweight='bold', ha='center', va='center',
            color='#222222')

    # -- pH gradient arrow at bottom -------------------------------------------
    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('pH',
                                              ['#FF6666', '#FFFFFF', '#6699DD'])
    ax_inset = fig.add_axes([0.15, 0.02, 0.7, 0.025])
    ax_inset.imshow(gradient, aspect='auto', cmap=cmap)
    ax_inset.set_xticks([0, 128, 255])
    ax_inset.set_xticklabels(['pH 2', 'pH 5.5', 'pH 9'], fontsize=9)
    ax_inset.set_yticks([])
    ax_inset.set_xlabel('pH gradient', fontsize=10)

    # Save
    out_base = f'{OUTDIR}/fig1_architecture'
    fig.savefig(f'{out_base}.png')
    fig.savefig(f'{out_base}.pdf')
    plt.close(fig)
    print(f'Saved: fig1_architecture.png')
    print(f'Saved: fig1_architecture.pdf')


if __name__ == '__main__':
    main()
