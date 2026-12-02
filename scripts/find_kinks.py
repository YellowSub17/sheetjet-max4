'''
Find runs whose powder has narrow kinks and spikes, to exclude them (or look at them with
plot/check_coverage.py).

The kinks come from the mask: module gaps, the beamstop and the detector edge cut different azimuths in
neighbouring q bins, so the mean of the good pixels steps where the cut changes. They are the same in every
frame of a run, and the weaker the sample's own signal, the more they stand out (percent of the level).

Per run this takes the mean powder over its frames, fits a smooth curve to it (Savitzky-Golay, window
--smooth in 1/A, much wider than a kink but narrower than the water peak), and scores the residual in percent
of the curve: the largest residual in the q range (and where), and the rms. The same residual is also given
as a percent of the powder's contrast (largest minus smallest value of the smooth curve in the range), which
is what decides whether a kink stands out: a weak sample, whose powder has little structure, shows the same
kink much more clearly. A run is flagged when that contrast score exceeds --threshold percent. With --fixed it also scores the fixed-sector powder (ProcData.fixed_sector_powder), which
doesn't have the mask kinks: a kink in the plain powder that is gone there is the mask, one that stays in
both is more likely the sample.

Reads proc files only. Writes data/proc/qc/kinks.csv and prints the runs, worst first.

usage: python scripts/find_kinks.py [PROC_FILE ...] [--group GROUP] [--threshold 5] [--fixed]
'''
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np
from scipy.signal import savgol_filter

from const import PROC_DIR
from procdata import ProcData


def kink_score(q, I, smooth=0.3, qmin=0.4, qmax=2.1):
    '''Largest and rms residual (% of the smooth curve) of I(q) in qmin-qmax, and the q of the largest.'''
    dq = np.median(np.diff(q))
    n = int(round(smooth / dq)) // 2 * 2 + 1                     # odd window
    ok = np.isfinite(I)
    if ok.sum() < n + 2:
        return dict(max_pct=np.nan, q_at_max=np.nan, rms_pct=np.nan, vs_contrast_pct=np.nan)
    q, I = q[ok], I[ok]
    base = savgol_filter(I, n, 3, mode='interp')
    resid = 100 * (I - base) / base
    w = (q >= qmin) & (q <= qmax)
    i = np.argmax(np.abs(resid[w]))
    contrast = base[w].max() - base[w].min()
    return dict(max_pct=abs(resid[w][i]), q_at_max=q[w][i], rms_pct=np.sqrt(np.mean(resid[w] ** 2)),
                vs_contrast_pct=100 * abs(I[w][i] - base[w][i]) / contrast)


def score_run(p, smooth, qmin, qmax, fixed):
    I = np.nanmean(p.I, axis=0)
    out = dict(run=p.name, n_frames=len(p.I), level=np.nanmean(I))
    out.update(kink_score(p.q, I, smooth, qmin, qmax))
    if fixed:
        try:
            fs = p.fixed_sector_powder()
            f = kink_score(fs['q'], np.nanmean(fs['I'], axis=0), smooth, qmin, qmax)
            out.update(fixed_max_pct=f['max_pct'], fixed_vs_contrast_pct=f['vs_contrast_pct'], n_sectors=int(fs['sectors'].sum()))
        except (ValueError, KeyError):
            out.update(fixed_max_pct=np.nan, fixed_vs_contrast_pct=np.nan, n_sectors=0)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('procs', nargs='*', help='proc files (default: every run in data/proc/)')
    parser.add_argument('--group', default=None, help='only this group, when no files are given')
    parser.add_argument('--smooth', type=float, default=0.3, help='smoothing window (1/A); kinks are narrower than this')
    parser.add_argument('--qmin', type=float, default=0.4)
    parser.add_argument('--qmax', type=float, default=2.1)
    parser.add_argument('--threshold', type=float, default=5.0,
                        help='flag runs whose largest residual exceeds this percent of the powder contrast (a starting value: look at the table)')
    parser.add_argument('--fixed', action='store_true', help='also score the fixed-sector powder (slower: geometry per run)')
    parser.add_argument('--out', default=f'{PROC_DIR}/qc/kinks.csv')
    args = parser.parse_args()

    paths = args.procs or sorted(glob.glob(f'{PROC_DIR}/{args.group or "*"}/*_proc.h5'))
    rows = []
    for i, path in enumerate(paths):
        t0 = time.time()
        try:
            rows.append(score_run(ProcData.from_path(path), args.smooth, args.qmin, args.qmax, args.fixed))
        except Exception as e:
            print(f'{path}: skipped ({type(e).__name__}: {e})')
        print(f'\r[{i + 1}/{len(paths)}] {os.path.basename(path)[:60]:60s} {time.time() - t0:5.1f} s', end='', file=sys.stderr, flush=True)
    print(file=sys.stderr)
    rows.sort(key=lambda r: -np.nan_to_num(r['vs_contrast_pct'], nan=-1))
    for r in rows:
        r['flag'] = bool(r['vs_contrast_pct'] > args.threshold)

    cols = ['run', 'flag', 'vs_contrast_pct', 'max_pct', 'q_at_max', 'rms_pct', 'level', 'n_frames']
    if args.fixed:
        cols += ['fixed_vs_contrast_pct', 'fixed_max_pct', 'n_sectors']
    print(f'{len(rows)} runs, residual of the mean powder from a {args.smooth:g} 1/A smooth curve, '
          f'q {args.qmin:g}-{args.qmax:g}; flagged above {args.threshold:g} % of the powder contrast')
    print(f'{"run":58s} flag  %contrast  max %   at q   rms %   level frames' + ('  fixed %contrast  sectors' if args.fixed else ''))
    for r in rows:
        line = (f'{r["run"][:58]:58s} {"  *  " if r["flag"] else "     "} {r["vs_contrast_pct"]:8.1f} {r["max_pct"]:6.2f} {r["q_at_max"]:6.3f} '
                f'{r["rms_pct"]:7.3f} {r["level"]:7.1f} {r["n_frames"]:6d}')
        if args.fixed:
            line += f'  {r["fixed_vs_contrast_pct"]:14.1f}  {r["n_sectors"]:7d}'
        print(line)
    print(f'{sum(r["flag"] for r in rows)} flagged')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(f'written: {args.out}')


if __name__ == '__main__':
    main()
