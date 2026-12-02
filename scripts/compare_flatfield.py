'''
Compare flat fields made by calib_flatfield.py: how much does each module's gain differ from a
reference flat field, and is that more than the fit can resolve?

For each flat field after the first, prints the difference (%) of every module's gain from the
reference, in the detector layout (top row first), and the same difference in units of its
uncertainty: the gain's fit error in the compared flat field combined with the reference's
run-to-run spread (or its fit error, if it was made from one run). Gains of both have geometric
mean 1, so the differences are relative.

usage: python scripts/compare_flatfield.py water gas_background [gas_background2 ...]
       (names as given to calib_flatfield.py --name, or paths to flat field files)
'''
import argparse
import os

import h5py
import numpy as np

from const import *


def load(name):
    '''(module gains, relative uncertainty of each, number of runs) of a flat field, by name or path.'''
    path = name if os.path.exists(name) else f'{CALIB_DIR}/flatfield_{name}.h5'
    with h5py.File(path, 'r') as f:
        gains = f['module_gains'][...]
        run_gains = f['runs/module_gains'][...]
        run_errors = f['runs/module_gain_errors'][...]
    n_runs = len(run_gains)
    if n_runs > 1:
        rel = np.log(run_gains).std(axis=0, ddof=1)      # run-to-run spread
    else:
        rel = (run_errors / run_gains)[0]                # one run: the fit error
    return gains, rel, n_runs


def show(values, fmt):
    for k in range(N_MODS[0]):
        print('   ' + '  '.join(fmt.format(values[N_MODS[1]*k + m]) for m in range(N_MODS[1])))


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Compare per-module flat fields with a reference.')
    parser.add_argument('reference', help='reference flat field (name or path), e.g. water')
    parser.add_argument('others', nargs='+', help='flat fields to compare with it')
    args = parser.parse_args()

    ref, ref_rel, ref_runs = load(args.reference)
    print(f'reference {args.reference}: {ref_runs} run(s), typical uncertainty {100*np.median(ref_rel):.2f}%')

    for name in args.others:
        gains, rel, n_runs = load(name)
        diff = np.log(gains / ref)
        sigma = np.sqrt(rel**2 + ref_rel**2)
        print(f'\n{name} vs {args.reference}  ({n_runs} run(s)):')
        print('  difference (%), detector layout, top row first:')
        show(100*(gains/ref - 1), '{:+6.2f}')
        print('  difference / uncertainty:')
        show(diff / sigma, '{:+6.1f}')
        print(f'  max |difference| {100*np.abs(gains/ref - 1).max():.2f}%, rms {100*np.sqrt(np.mean(diff**2)):.2f}%, '
              f'{(np.abs(diff) > 2*sigma).sum()}/{len(diff)} modules differ by more than 2 sigma')
