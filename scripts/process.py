import argparse
import glob
import os
import time
import traceback

import numpy as np

from const import *
from rawdata import RawData, STATS_VERSION




def find_runs(date=None, group=None):
    '''(date, group, sub_group, run_number) for every master file under DATA_DIR/{date}/raw/'''
    pattern = f'{DATA_DIR}/{date or "*"}/raw/{group or "*"}/*/*_master.h5'
    runs = []
    for path in sorted(glob.glob(pattern)):
        run_dir = os.path.dirname(path)
        group_i = os.path.basename(os.path.dirname(run_dir))
        sub_group = os.path.basename(run_dir)[len(group_i)+1:]          # {group}-{sub_group}
        run_number = int(os.path.basename(path).split('_')[-2])         # {group}-{sub_group}_{run}_master.h5
        date_i = int(path.split('/raw/')[0].split('/')[-1])
        runs.append((date_i, group_i, sub_group, run_number))
    return runs


def process_run(run, overwrite=False, check_mask=False):
    # redone when the data files present changed (e.g. the rest of a partly downloaded run arrived)
    data_files = dict(data_files=run.data_files_attr())

    if overwrite or run.read_proc('mask', data_files) is None:
        m = run.create_run_mask(overwrite=overwrite)
        print(f'    mask: {(m>0).sum()} px')
    elif check_mask:
        # recompute from the saved run mean (~10 s), for after the masking code changed
        old = run.create_run_mask()
        m = run.create_run_mask(recompute=True)
        print(f'    mask: {(m>0).sum()} px, ' + ('unchanged' if np.array_equal(old, m) else f'CHANGED in {(old != m).sum()} px'))

    # redone when the data files, the code version, or the mask or flat field (by content hash) changed
    attrs = dict(data_files, version=STATS_VERSION, **run.input_hashes())
    if overwrite or run.read_proc('powder/I', attrs) is None:
        out = run.save_frame_stats()
        print(f'    powders: {out["powder_I"].shape}, saturated px: {out["n_saturated"].sum()}')




if __name__=='__main__':

    parser = argparse.ArgumentParser(description='Run masks, per-frame powders and frame statistics for every run.')
    parser.add_argument('--date', type=int)
    parser.add_argument('--group')
    parser.add_argument('--overwrite', action='store_true', help='redo everything, re-reading the raw data')
    parser.add_argument('--check-mask', action='store_true',
                        help='recompute each mask from its saved run mean and redo the powders if it changed')
    args = parser.parse_args()

    runs = find_runs(args.date, args.group)
    print(f'{len(runs)} runs in {DATA_DIR}')

    failed = []
    for date, group, sub_group, run_number in runs:
        print(f'{date} {group}-{sub_group}_{run_number}')
        t0 = time.time()
        try:
            run = RawData(date, group, sub_group, run_number)
            process_run(run, overwrite=args.overwrite, check_mask=args.check_mask)
            print(f'    done in {time.time()-t0:.0f} s -> {run.proc_path}')
        except Exception as e:
            print(f'    FAILED: {e}')
            if not isinstance(e, FileNotFoundError):
                traceback.print_exc()
            failed.append((date, group, sub_group, run_number, str(e)))

    print(f'\n{len(runs)-len(failed)}/{len(runs)} runs processed')
    for f in failed:
        print('  failed:', *f)
