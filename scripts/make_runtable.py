'''
One table of what was collected, a row per run: data/datalog.csv and data/timelog.csv combined with what
each run's master h5 file says (detector distance, energy, number of frames, timing, signal level).

It is a reference for the data, not for processing (data/proc/qc/summary.csv, made by plot/plot_qc.py,
says what has been processed). The table is rebuilt from scratch every time and never hand-edited.

Rows: every datalog row, plus any master file on disk that isn't in the datalog. A run whose master file
isn't on this machine keeps its log columns and has the master columns empty (has_master = False).

Joining the timelog: the Data ID is not enough on its own (some are blank or copied from another group, e.g.
gas_background2 carries gas_background's), so a candidate is only accepted when its time agrees with the
master's start time (timelog times are local, master times UTC). Runs that don't match by ID, or have no
master file to check against, fall back to the nearest unused timelog row in time. timelog_match says which
happened and timelog_dt_min the gap in minutes (timelog time minus master start).

Where both logs have a column (resolution, exposure, flows, rotation, comment) the datalog value is used,
the timelog fills blanks, and log_conflict lists columns where they disagree.

usage: python scripts/make_runtable.py [--out data/runtable.csv]
'''
import argparse
import collections
import csv
import datetime
import re

import numpy as np

from const import *
from utils import read_master_info, edge_resolution
from process import find_runs

try:
    import zoneinfo
    LOCAL_TZ = zoneinfo.ZoneInfo('Europe/Stockholm')
except Exception:   # no tz database: November is UTC+1
    LOCAL_TZ = datetime.timezone(datetime.timedelta(hours=1))

YEAR = 2026
ID_TOL_MIN = 15      # a Data ID match is rejected if the timelog time is further than this from the master's start
TIME_TOL_MIN = 5     # fallback match by time alone

# column names: datalog header -> table name. The timelog has the same headers for the shared ones.
SHARED = {'Flow linearized (uL/min)': 'flow_uL_min', 'Flow of gas 2 (mL/min)': 'flow_gas2_mL_min',
          'Liquid (PSI x 10)': 'liquid_psi_x10', 'Gas 1 (PSI)': 'gas1_psi', 'Gas 2 (PSI x 10)': 'gas2_psi_x10',
          'Resolution (Å)': 'resolution_A', 'Exposure time (s)': 'exposure_s',
          'Rotation steps (2500 = normal to beam)': 'rotation_steps', 'Comment': 'comment'}

COLUMNS = (['date', 'group', 'sub_group', 'run', 'run_id', 'has_master', 'in_datalog', 'include', 'sample_type',
            'data_id', 'n_data_files_present', 'n_data_files_expected']
           + list(SHARED.values()) + ['nozzle_image',
            'timelog_match', 'timelog_dt_min', 'timelog_time', 'samples', 'nozzle', 'keV_log', 'timelog_comment', 'log_conflict',
            'setup_id', 'distance_m', 'wavelength_A', 'energy_keV', 'beam_x', 'beam_y', 'centre_shift_px',
            'count_time_s', 'frame_time_s', 'n_cycles', 'subframe_ms', 'n_images', 'n_images_planned', 'gain_files_id',
            'start_utc', 'end_utc', 'start_local', 'duration_s',
            'pixel_sum_mean', 'pixel_sum_min', 'pixel_sum_max', 'pixel_sum_cv_pct', 'max_value_max',
            'saturated_px_sum', 'error_px_max', 'efficiency_min',
            'attenuator_transmission', 'total_flux', 'ring_current_mA', 'sample_temperature', 'beam_size_x', 'beam_size_y',
            'sample_name', 'phi_min', 'phi_max', 'jfjoch_release',
            'd_min_edge_A', 'd_min_corner_A', 'q_max_corner', 'master_path'])


def norm_id(s):
    '''Data ID made comparable between the logs: lower case, no spaces around the hyphen.'''
    return re.sub(r'\s*-\s*', '-', s.strip().lower())


def read_timelog(path):
    '''Timelog rows as dicts with an aware local datetime (None if the row has no time) and the normalised
    Data ID. The date is D/M and only given on the first row of each day, so it is filled down.'''
    rows, day = [], None
    with open(path, newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            day = r['Date'].strip() or day
            r['dt'] = None
            if day and r['Time'].strip():
                d, m = (int(x) for x in day.split('/'))
                h, mi = (int(x) for x in r['Time'].strip().split(':'))
                r['dt'] = datetime.datetime(YEAR, m, d, h, mi, tzinfo=LOCAL_TZ)
            r['id'] = norm_id(r['Data ID'])
            r['used'] = False
            rows.append(r)
    return rows


def minutes(a, b):
    return (a - b).total_seconds() / 60


def match_timelog(rows, timelog):
    '''Fill each row's 'tl' (timelog row or None), 'timelog_match' and 'timelog_dt_min'. Each timelog row is
    used for at most one run. Runs with a master file go first, in time order, so that the time check decides.'''
    by_id = collections.defaultdict(list)
    for t in timelog:
        if t['id']:
            by_id[t['id']].append(t)

    def take(row, t, how):
        t['used'] = True
        row['tl'], row['timelog_match'] = t, how
        row['timelog_dt_min'] = minutes(t['dt'], row['start_local']) if t['dt'] and row.get('start_local') else None

    order = sorted(rows, key=lambda r: (r.get('start_local') is None, r.get('start_local') or datetime.datetime.min.replace(tzinfo=LOCAL_TZ)))
    for row in order:
        row['tl'], row['timelog_match'], row['timelog_dt_min'] = None, 'none', None
        cands = [t for t in by_id.get(norm_id(row['data_id']), []) if not t['used']] if row['data_id'] else []
        if row.get('start_local'):
            timed = [t for t in cands if t['dt'] and abs(minutes(t['dt'], row['start_local'])) <= ID_TOL_MIN]
            if timed:
                take(row, min(timed, key=lambda t: abs(minutes(t['dt'], row['start_local']))), 'id+time')
        elif cands:
            take(row, cands[0], 'id')       # nothing to check the time against

    for row in order:                       # by time alone
        if row['tl'] is None and row.get('start_local'):
            free = [t for t in timelog if not t['used'] and t['dt'] and abs(minutes(t['dt'], row['start_local'])) <= TIME_TOL_MIN]
            if free:
                take(row, min(free, key=lambda t: abs(minutes(t['dt'], row['start_local']))), 'time')


def same(a, b):
    a, b = a.strip(), b.strip()
    try:
        return float(a) == float(b)
    except ValueError:
        return a == b


def merge_logs(row, dlog):
    '''Datalog columns, the timelog's extras, and the shared columns (datalog first, timelog fills blanks).'''
    t = row['tl']
    row.update(include=dlog['Include'].strip() if dlog else '', sample_type=dlog['Sample Type'].strip() if dlog else '',
               nozzle_image=dlog['Image of nozzle'].strip() if dlog else '')
    conflicts = []
    for head, name in SHARED.items():
        a = dlog[head].strip() if dlog else ''
        b = t[head].strip() if t else ''
        row[name] = a or b
        if a and b and not same(a, b):
            conflicts.append(name)
    row['log_conflict'] = ';'.join(conflicts)
    if t:
        row.update(timelog_time=t['dt'].strftime('%Y-%m-%d %H:%M') if t['dt'] else '', samples=t['Samples'].strip(),
                   nozzle=t['Nozzle'].strip(), keV_log=t['keV'].strip(), timelog_comment=t['Comment'].strip())


def add_master(row):
    '''Master file columns, and the ones derived from them.'''
    info = read_master_info(row['master_abs'])
    row['has_master'] = info is not None
    if info is None:
        return
    row.update(info)
    if 'start_utc' in info:
        row['start_local'] = info['start_utc'].astimezone(LOCAL_TZ)
        if 'end_utc' in info:
            row['duration_s'] = (info['end_utc'] - info['start_utc']).total_seconds()
    if info.get('n_cycles') and 'count_time_s' in info:
        row['subframe_ms'] = 1000 * info['count_time_s'] / info['n_cycles']
    if {'beam_x', 'beam_y', 'distance_m', 'wavelength_A'} <= info.keys():
        row['d_min_edge_A'], row['d_min_corner_A'], row['q_max_corner'] = edge_resolution(
            info['beam_x'], info['beam_y'], info['distance_m'], info['wavelength_A'])
        row['_setup'] = (round(1000*info['distance_m'], 1), round(info['beam_x'], 1), round(info['beam_y'], 1),
                         round(info['wavelength_A'], 4), info.get('n_cycles'), round(info.get('count_time_s', 0), 4))


def fmt(v):
    if v is None:
        return ''
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, datetime.datetime):
        return v.strftime('%Y-%m-%d %H:%M:%S')
    if isinstance(v, (float, np.floating)):
        return '' if np.isnan(v) else f'{v:.6g}'
    return str(v)


def master_path(date, group, sub_group, run):
    name = f'{group}-{sub_group}'
    return f'{DATA_DIR}/{date}/raw/{group}/{name}/{name}_{run}_master.h5'


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Combine the datalog, timelog and master files into one table.')
    parser.add_argument('--out', default=f'{DATA_DIR}/runtable.csv')
    args = parser.parse_args()

    with open(f'{DATA_DIR}/datalog.csv', newline='', encoding='utf-8-sig') as f:
        datalog = list(csv.DictReader(f))
    timelog = read_timelog(f'{DATA_DIR}/timelog.csv')

    rows, logged = [], {}
    for d in datalog:
        key = (d['Date'].strip(), d['Group'].strip(), d['Sub Group'].strip(), d['Scan'].strip())
        logged[key] = d
        rows.append(dict(date=key[0], group=key[1], sub_group=key[2], run=key[3], in_datalog=True,
                         data_id=d['Data ID'].strip(), dlog=d))
    extra = [(str(d), g, s, str(n)) for d, g, s, n in find_runs() if (str(d), g, s, str(n)) not in logged]
    for key in extra:
        rows.append(dict(date=key[0], group=key[1], sub_group=key[2], run=key[3], in_datalog=False, data_id='', dlog=None))

    for row in rows:
        row['run_id'] = f"{row['group']}-{row['sub_group']}_{row['run']}"
        row['master_abs'] = master_path(row['date'], row['group'], row['sub_group'], row['run'])
        row['master_path'] = os.path.relpath(row['master_abs'], DATA_DIR)    # relative to data/, so it holds on any machine
        add_master(row)

    match_timelog(rows, timelog)
    for row in rows:
        merge_logs(row, row['dlog'])

    # runs sharing a detector setup (distance, centre, wavelength, cycles, count time), and the centre shift
    setups = {}
    for row in rows:
        if '_setup' in row:
            setups.setdefault(row['_setup'], []).append(row)
    centres = collections.Counter((s[1], s[2]) for s, rs in setups.items() for _ in rs)
    mode_centre = centres.most_common(1)[0][0] if centres else None
    for k, (s, rs) in enumerate(sorted(setups.items(), key=lambda kv: min(r['start_utc'] for r in kv[1])), 1):
        for r in rs:
            r['setup_id'] = f'S{k}'
            r['centre_shift_px'] = float(np.hypot(s[1] - mode_centre[0], s[2] - mode_centre[1]))

    rows.sort(key=lambda r: (r['date'], r.get('start_utc') is None, r.get('start_utc') or datetime.datetime.min.replace(tzinfo=datetime.timezone.utc),
                             r['group'], r['sub_group'], int(r['run']) if r['run'].isdigit() else 0))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([fmt(r.get(c)) for c in COLUMNS])

    n_master = sum(r['has_master'] for r in rows)
    how = collections.Counter(r['timelog_match'] for r in rows)
    print(f'{len(rows)} runs ({len(datalog)} in the datalog + {len(extra)} only on disk), {n_master} with a master file here')
    print('timelog match: ' + ', '.join(f'{k} {v}' for k, v in sorted(how.items())))
    print(f'timelog rows not used by any run: {sum(1 for t in timelog if not t["used"])} of {len(timelog)}')
    conflicts = [r for r in rows if r['log_conflict']]
    print(f'{len(conflicts)} runs where the logs disagree: ' + ', '.join(f"{r['run_id']} ({r['log_conflict']})" for r in conflicts[:6]) + (' ...' if len(conflicts) > 6 else ''))
    if extra:
        print('on disk but not in the datalog: ' + ', '.join(f'{g}-{s}_{n}' for _, g, s, n in extra[:8]) + (' ...' if len(extra) > 8 else ''))
    partial = [r for r in rows if r['has_master'] and r['n_data_files_present'] < r['n_data_files_expected']]
    if partial:
        print(f'{len(partial)} runs with data files missing: ' + ', '.join(r['run_id'] for r in partial[:6]) + (' ...' if len(partial) > 6 else ''))

    if setups:
        print('\ndetector setups (same distance, beam centre, wavelength, cycles and count time):')
        print(f'  {"id":4s} {"dist mm":>8s} {"centre":>14s} {"cycles":>6s} {"count s":>8s} {"runs":>5s}  groups')
        for s, rs in sorted(setups.items(), key=lambda kv: kv[1][0]['setup_id'].lstrip('S').zfill(4)):
            groups = sorted({r['group'] for r in rs})
            print(f'  {rs[0]["setup_id"]:4s} {s[0]:8.1f} {f"({s[1]:.1f}, {s[2]:.1f})":>14s} {str(s[4]):>6s} {s[5]:8.3f} {len(rs):5d}  '
                  + ', '.join(groups[:4]) + (f' (+{len(groups) - 4})' if len(groups) > 4 else ''))
    print(f'\nwrote {args.out}')
