'''
Are kinks and spikes in a run's powder caused by the mask changing which azimuths each q bin sees?

The powder I(q) is the mean of the good pixels in each q bin. If the intensity depends on azimuth
and the masked pixels (module gaps, beamstop, edges, detector edge) cover different azimuths in
neighbouring bins, the mean steps even though the sample did not change. This compares, from the
cake in the proc file (no raw data):

    plain        every good pixel, as in the stored powder
    kept         the same, but only in the azimuthal sectors that are well covered at every q
    balanced     those sectors with equal weight each: a fixed set of azimuths at every q

A feature that is present in "plain" but gone in "balanced" comes from the coverage, not the sample.
Coverage of a sector = good pixels / all pixels of the sector in that q bin (from the geometry).

Frames are averaged first. Writes a figure to data/proc/qc/{run}_coverage.png.

usage: python plot/check_coverage.py PROC_FILE [--mark 0.67] [--min-cover 0.5] [--qmin 0.3 --qmax 1.2] [--show]
'''
import argparse
import os
import warnings

import numpy as np

from const import PROC_DIR
from procdata import ProcData
from utils import cake_index


def sector_means(p):
    '''Run-mean cake I (nq, n_sec), good pixels per bin and all pixels per bin (from the geometry).'''
    xx, yy, _, q_map = p.geometry()
    meta = p.dset_attrs('powder/I')
    nq, qmin, qmax = int(meta['nq']), float(meta['qmin']), float(meta['qmax'])
    cake = p['cake/I']
    n_sec = cake.shape[2]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        I = np.nanmean(cake, axis=0)
    qidx = np.digitize(q_map, np.linspace(qmin, qmax, nq + 1)).ravel() - 1
    ok = (qidx >= 0) & (qidx < nq)
    cidx = cake_index(qidx[ok], np.arctan2(yy, xx).ravel()[ok], n_sec)
    full = np.bincount(cidx, minlength=(nq // 2) * n_sec).reshape(nq // 2, n_sec)
    return I, p['cake/counts'].astype(float), full.astype(float)


def combine(I, counts, coverage, q, min_cover, qmin, qmax):
    '''plain, kept and balanced curves, and the sectors kept (well covered at every q in qmin-qmax).'''
    window = (q >= qmin) & (q <= qmax)
    keep = (coverage[window] >= min_cover).all(axis=0)
    good = np.isfinite(I) & (counts > 0)
    Iz = np.where(good, I, 0.0)
    w = np.where(good, counts, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        plain = (Iz * w).sum(1) / w.sum(1)
        kept = (Iz[:, keep] * w[:, keep]).sum(1) / w[:, keep].sum(1) if keep.any() else np.full(len(q), np.nan)
        balanced = np.where(good[:, keep], I[:, keep], np.nan).mean(1) if keep.any() else np.full(len(q), np.nan)
    return plain, kept, balanced, keep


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

    I, counts, full = sector_means(p)
    with np.errstate(invalid='ignore', divide='ignore'):
        coverage = counts / full
    plain, kept, balanced, keep = combine(I, counts, coverage, q, args.min_cover, qmin, qmax)
    phi = p['cake/phi']

    print(f'{p.name}: {len(p.I)} frames, q {q[0]:.2f}-{q[-1]:.2f}, coverage needed over q {qmin:.2f}-{qmax:.2f}')
    print(f'  sectors kept ({keep.sum()} of {len(keep)}): phi = ' + (', '.join(f'{a:.0f}' for a in phi[keep]) or 'none'))
    if not keep.any():
        print('  no sector is covered everywhere: lower --min-cover or narrow --qmin/--qmax')
    else:
        print(f'  feature at q = {args.mark} (peak over a straight line through its wings, % of the level):')
        for label, y in (('plain', plain), ('kept sectors', kept), ('balanced', balanced)):
            print(f'    {label:13s}{bump(y, q, args.mark):+6.2f} %')

    fig, axs = plt.subplots(3, 1, figsize=(8, 11), sharex=True)
    axs[0].plot(q, plain, label='plain (all good pixels)')
    axs[0].plot(q, kept, label='kept sectors, pixel-weighted')
    axs[0].plot(q, balanced, label='kept sectors, equal weight')
    axs[0].set_ylabel('I (run mean, per pixel)')
    axs[0].legend()
    axs[0].set_title(p.name)

    axs[1].plot(q, plain / balanced, label='plain / balanced')
    axs[1].plot(q, kept / balanced, label='kept / balanced')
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
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
