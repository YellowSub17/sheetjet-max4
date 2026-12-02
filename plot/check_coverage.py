'''
Are kinks and spikes in a run's powder caused by the mask changing which azimuths each q bin sees?

The powder I(q) is the mean of the good pixels in each q bin. If the intensity depends on azimuth
and the masked pixels (module gaps, beamstop, edges, detector edge) cover different azimuths in
neighbouring bins, the mean steps even though the sample did not change. This compares, from the
cake in the proc file (no raw data):

    plain        every good pixel, as in the stored powder
    kept         the same, but only in the azimuthal sectors that are well covered at every q
    fixed        those sectors with equal weight each: a fixed set of azimuths at every q

A feature that is present in "plain" but gone in "fixed" comes from the coverage, not the sample.
Coverage of a sector = good pixels / all pixels of the sector in that q bin (from the geometry).

Frames are averaged first. Writes two figures to data/proc/qc/: {run}_coverage.png and {run}_sectors.png (the run mean with the sectors used shown).

usage: python plot/check_coverage.py PROC_FILE [--mark 0.67] [--min-cover 0.5] [--qmin 0.3 --qmax 1.2] [--show]
'''
import argparse
import os
import warnings

import numpy as np

from const import PROC_DIR
from procdata import ProcData


def combine(I, counts, keep):
    '''plain, kept (pixel-weighted) and fixed (equal weight) curves from the run-mean cake I and its pixel counts,
    for the sectors kept.'''
    good = np.isfinite(I) & (counts > 0)
    Iz = np.where(good, I, 0.0)
    w = np.where(good, counts, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        plain = (Iz * w).sum(1) / w.sum(1)
        kept = (Iz[:, keep] * w[:, keep]).sum(1) / w[:, keep].sum(1)
        fixed = np.where(good[:, keep], I[:, keep], np.nan).mean(1)
    return plain, kept, fixed


def plot_sectors(p, keep, phi, mark):
    '''Run mean with the sectors used by the fixed-sector powder clear and the excluded ones darkened,
    and the ring at q = mark. Sector k is the wedge of phi +- half a sector about the beam centre.'''
    import matplotlib.pyplot as plt
    from matplotlib.patches import Wedge
    fig, ax = plt.subplots(figsize=(8, 8))
    p.plot_mean(ax, mask=True)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    centre = float(p.attrs['beam_x']), float(p.attrs['beam_y'])
    half = 0.5 * (phi[1] - phi[0])
    for k, a in enumerate(phi):
        # angles in data coordinates, like the cake's phi: 0 = +x (right), 90 = +y (down in the image)
        ax.add_patch(Wedge(centre, 6000, a - half, a + half, fc='none' if keep[k] else 'k',
                           alpha=1 if keep[k] else 0.55, ec='w', lw=0.5))
        r = 1250
        ax.text(centre[0] + r * np.cos(np.radians(a)), centre[1] + r * np.sin(np.radians(a)), f'{a:.0f}',
                color='w' if not keep[k] else 'yellow', ha='center', va='center', fontsize=8)
    ax.contour(p.geometry()[3], levels=[mark], colors='r', linestyles='--', linewidths=0.8)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_title(f'{p.name}: fixed-sector powder: sectors used (darkened = excluded)')
    fig.tight_layout()
    return fig


def bump(y, x, x0, half=0.03, wing=(0.05, 0.12)):
    '''Height of the feature at x0 (peak within +-half) over the straight line through the wings, as % of that line.'''
    near = np.abs(x - x0) <= half
    left = (x >= x0 - wing[1]) & (x <= x0 - wing[0])
    right = (x >= x0 + wing[0]) & (x <= x0 + wing[1])
    if not (near.any() and left.any() and right.any()):
        return np.nan
    base = np.interp(x[near], [x[left].mean(), x[right].mean()], [np.nanmean(y[left]), np.nanmean(y[right])])
    return 100 * np.nanmax(y[near] - base) / np.nanmean(base)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('proc', help='proc file of the run')
    parser.add_argument('--mark', type=float, default=0.67, help='q of the feature to measure (1/A)')
    parser.add_argument('--min-cover', type=float, default=0.5, help='a kept sector needs this good-pixel fraction at every q')
    parser.add_argument('--qmin', type=float, default=None, help='q range the sectors must be covered over (default: whole cake)')
    parser.add_argument('--qmax', type=float, default=None)
    parser.add_argument('--out', default=None, help='figure file (default data/proc/qc/{run}_coverage.png)')
    parser.add_argument('--show', action='store_true', help='also open the figure window')
    args = parser.parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use('Agg')       # no display needed, e.g. on a cluster
    import matplotlib.pyplot as plt

    p = ProcData.from_path(args.proc)
    if 'cake/I' not in p:
        raise SystemExit(f'{p.path} has no cake')
    q = p['cake/q']
    qmin = q[0] if args.qmin is None else args.qmin
    qmax = q[-1] if args.qmax is None else args.qmax

    try:
        fs = p.fixed_sector_powder(args.min_cover, args.qmin, args.qmax)
    except ValueError as e:
        raise SystemExit(str(e))
    keep, phi, coverage = fs['sectors'], fs['phi'], fs['coverage']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        I = np.nanmean(p['cake/I'], axis=0)
    plain, kept, fixed = combine(I, p['cake/counts'].astype(float), keep)

    print(f'{p.name}: {len(p.I)} frames, q {q[0]:.2f}-{q[-1]:.2f}, coverage needed over q {qmin:.2f}-{qmax:.2f}')
    print(f'  sectors kept ({keep.sum()} of {len(keep)}): phi = ' + ', '.join(f'{a:.0f}' for a in phi[keep]))
    print(f'  feature at q = {args.mark} (peak over a straight line through its wings, % of the level):')
    for label, y in (('plain', plain), ('kept sectors', kept), ('fixed sectors', fixed)):
        print(f'    {label:13s}{bump(y, q, args.mark):+6.2f} %')

    fig, axs = plt.subplots(3, 1, figsize=(8, 11), sharex=True)
    axs[0].plot(q, plain, label='plain (all good pixels)')
    axs[0].plot(q, kept, label='kept sectors, pixel-weighted')
    axs[0].plot(q, fixed, label='fixed sectors (kept, equal weight)')
    axs[0].set_ylabel('I (run mean, per pixel)')
    axs[0].legend()
    axs[0].set_title(p.name)

    axs[1].plot(q, plain / fixed, label='plain / fixed')
    axs[1].plot(q, kept / fixed, label='kept / fixed')
    axs[1].set_ylabel('ratio')
    axs[1].legend()

    extent = (q[0], q[-1], 360 - 0.5 * 360 / len(phi), -0.5 * 360 / len(phi))
    im = axs[2].imshow(coverage.T, aspect='auto', extent=extent, vmin=0, vmax=1, cmap='viridis')
    axs[2].set_yticks(phi[::2]); axs[2].set_ylabel('phi (deg; 0 right, 90 down)')
    axs[2].set_xlabel('q (1/$\\AA$)')
    fig.colorbar(im, ax=axs, label='good-pixel fraction of the sector', fraction=0.03, pad=0.02)
    for ax in axs:
        ax.axvline(args.mark, color='r', ls=':', lw=1)
    out = args.out or f'{PROC_DIR}/qc/{p.name}_coverage.png'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f'  figure: {out}')
    out_sectors = out.replace('_coverage.png', '_sectors.png') if out.endswith('_coverage.png') else out + '_sectors.png'
    plot_sectors(p, keep, phi, args.mark).savefig(out_sectors, dpi=100)
    print(f'  figure: {out_sectors}')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
