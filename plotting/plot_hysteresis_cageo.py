"""Constitutive curves for MF-IMPES, without denominator regularization.
Run: python plot_hysteresis_cageo.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--outdir',type=Path,default=Path('analysis/figures'))
OUT=parser.parse_args().outdir
OUT.mkdir(parents=True,exist_ok=True)
S_wr, S_gr_d, S_gr_i, n_i = 0.20, 0.10, 0.25, 3
S_upper = 1 - S_wr
C_L = 1 / S_gr_i - 1 / S_upper
Smax_values = (0.4, 0.6, 0.8)


def C(x):
    return np.clip(x, 0, 1)


def krw(S):
    return C((1 - S - S_wr) / (1 - S_wr)) ** 2


def krc_d(S):
    return C((S - S_gr_d) / (1 - S_wr - S_gr_d)) ** 2


def Sgt(Smax):
    return Smax / (1 + C_L * Smax)


def krc_i(S, Smax):
    trapped = Sgt(Smax)
    return krc_d(Smax) * C((S - trapped) / (Smax - trapped)) ** n_i


plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
    'font.size': 10, 'axes.labelsize': 11, 'legend.fontsize': 9,
    'axes.linewidth': 0.8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'savefig.facecolor': 'white',
})
fig, ax = plt.subplots(figsize=(6.8, 4.3), layout='constrained')
S = np.linspace(0, S_upper, 1001)
ax.plot(S, krw(S), color='#0072B2', lw=2, label=r'Brine, $k_{rw}$')
ax.plot(S, krc_d(S), color='#D55E00', lw=2, label=r'CO$_2$ drainage, $k_{rc}^{d}$')
styles = [('--', '#009E73'), ('-.', '#8E5A00'), (':', '#7854A3')]
for smax, (ls, color) in zip(Smax_values, styles):
    trapped = Sgt(smax)
    s = np.linspace(trapped, smax, 401)
    ax.plot(s, krc_i(s, smax), ls=ls, color=color, lw=2.1,
            label=rf'Imbibition, $S_{{\max}}={smax:.1f}$')
    ax.plot(smax, krc_d(smax), marker='o', ms=5.8, mfc='white',
            mec='0.18', mew=1.1, ls='none', zorder=5)
    ax.plot(trapped, 0, marker='s', ms=5.6, mfc=color, mec='white',
            mew=0.6, ls='none', zorder=5, clip_on=False)
    assert np.isclose(krc_i(trapped, smax), 0)
    assert np.isclose(krc_i(smax, smax), krc_d(smax))
    print(f'Smax={smax:.1f}, Sgt={trapped:.6f}')

ax.set(xlim=(0, 0.825), ylim=(0, 1.05),
       xlabel=r'CO$_2$ saturation, $S_c$', ylabel=r'Relative permeability, $k_r$')
ax.set_xticks(np.arange(0, 0.81, 0.1))
ax.set_yticks(np.linspace(0, 1, 6))
ax.set_axisbelow(True)
ax.grid(axis='y', color='0.90', lw=0.6)
ax.spines[['top', 'right']].set_visible(False)
ax.tick_params(length=3.5, width=0.8)
ax.legend(loc='upper center', bbox_to_anchor=(0.51, 0.99), frameon=False,
          handlelength=2.5, ncol=1, labelspacing=0.45)
fig.savefig(OUT / 'fig01_hysteresis.pdf')
fig.savefig(OUT / 'fig01_hysteresis.png', dpi=600)
plt.close(fig)
