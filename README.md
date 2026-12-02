# sheetjet-max4

Analysis of liquid-sheet-jet X-ray scattering data from the PSI JUNGFRAU 9M detector at MAX IV.
For every run this builds a labelled detector mask (gaps, module edges, chip seams, beamstop, blob,
bad pixels, streaks), applies a per-module flat field, and stores the azimuthally integrated powder
pattern I(q) of every frame in one processed h5 file per run. The plotting scripts work from those
processed files only.


## Install

Requires Python >= 3.9.

```
git clone <repo url> sheetjet-max4
cd sheetjet-max4
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

This installs numpy, scipy, h5py, hdf5plugin (needed to read the compressed JUNGFRAU data) and
matplotlib, and makes `src/rawdata.py`, `src/procdata.py`, `src/aniso.py`, `src/utils.py` and `src/const.py` importable from anywhere, so the scripts in
`scripts/` and `plot/` run from any folder. The install is editable: changes to `src/` take effect
without reinstalling. Activate the environment (`source .venv/bin/activate`) in each new shell.

A conda environment works too: activate it and run `pip install -e .` inside it.

The `data/` folder is not in the repo (it is in `.gitignore`), so make it and put the raw data in
it, following the layout under [Data](#data):

```
mkdir -p data/20261105/raw
# copy or download the runs into data/20261105/raw/{group}/{group}-{sub_group}/
```

On a fresh copy there is no flat field yet (`data/proc/calib/flatfield_water.h5`), and the powders
need it, so make it before the first processing run:

```
python scripts/calib_flatfield.py --name water --group water
python scripts/process.py --date 20261105
```


## Data

All data lives in the `data/` folder of the package (next to `src/`). It is not tracked by git:
put the raw data there yourself; the processed output is written there too. Expected layout:

```
data/{date}/raw/{group}/{group}-{sub_group}/{group}-{sub_group}_{run}_master.h5
data/{date}/raw/{group}/{group}-{sub_group}/{group}-{sub_group}_{run}_data_000001.h5   (, _000002, ...)

data/proc/{group}/{group}-{sub_group}_{run}_proc.h5            processed output (one per run)
data/proc/calib/flatfield_water.h5                              per-module flat field
```

e.g. `data/20261105/raw/water/water-longaxis/water-longaxis_4_master.h5`.

A run with some data files missing is processed with the files present (with a warning) and is
redone automatically once the rest arrive.

### Proc file contents

Everything per frame comes from one pass through the raw data. Intensities are flat-fielded and use
only good pixels (`mask == 0`); saturated pixels are left out, with no other intensity cut. The
histograms use the raw values instead. The parameters used are stored as attributes (on `/mask`
and `/powder/I`), and a run is redone when they, the data files present or the statistics code version
change. `/powder/I` also stores `mask_hash` and `flatfield_hash`, 64-bit content hashes of the mask
used (as booleans) and of the flat field, so the powders are redone when either one really changes,
e.g. after recalibrating the flat field. The mask has no version number: after editing the masking
code, run `scripts/process.py --check-mask`, which recomputes each mask from its saved run mean
(about 10 s per run, no raw data read) and redoes the powders only where the mask changed.

| Dataset | Shape | |
|---|---|---|
| `/mask` | (H, W) uint8 | labelled mask (see [Mask labels](#mask-labels)) |
| `/mean`, `/std`, `/max` | (H, W) | per-pixel mean, standard deviation and maximum over the run (raw) |
| `/powder/I`, `/powder/std` | (frames, 256) | mean and std of the pixels in each q bin (q 0.3-2.3) |
| `/powder/counts` | (frames, 256) | pixels per q bin |
| `/powder/q` | (256,) | bin centres (1/A) |
| `/cake/I` | (frames, 128, 16) | mean I(q, phi): 128 q bins x 16 azimuthal sectors |
| `/cake/q`, `/cake/phi`, `/cake/counts` | | bin centres (phi in deg: 0 = right, 90 = down) and pixels per bin |
| `/hist/frame` | (frames, 1090) | histogram of raw pixel values per frame, all good pixels |
| `/hist/q` | (64, 1090) | the same summed over the run, in 64 q bins (edges `/hist/q_edges`) |
| `/hist/edges` | (1089,) | unit bins for values -16 to 1023, then 48 log bins up to 2^24; bin 0 is below the first edge, the last bin above the last |
| `/frame/total` | (frames,) | total intensity of the good pixels in the q range |
| `/frame/max`, `/frame/n_saturated` | (frames,) | largest unsaturated pixel value, number of saturated pixels |


### Run table

`python scripts/make_runtable.py` writes `data/runtable.csv`: what was collected, one row per run, from
`data/datalog.csv`, `data/timelog.csv` and each run's master file (no frames are read, so it takes
seconds). It is rebuilt from scratch every time. Master-file columns include `distance_m`,
`n_images`, `n_cycles` (sub-frames summed per image), start and duration, per-image signal level
(`pixel_sum_*`), and a `setup_id` shared by runs with the same distance, beam centre, wavelength, cycles and
count time. Runs whose master file isn't on the machine keep their log columns. Timelog rows are matched by
Data ID only when the time agrees with the master's start (some Data IDs are blank or copied from another
group); `timelog_match` and `timelog_dt_min` say how each row was matched. It records what was collected;
what has been processed is in `data/proc/qc/summary.csv`.

## Layout

| Path | |
|---|---|
| `src/const.py` | detector geometry, data paths |
| `src/rawdata.py` | `RawData`: reads a raw run, builds the run mask, computes the powders and frame statistics, and writes them to the run's proc file |
| `src/procdata.py` | `ProcData`: opens a proc file (datasets read on demand) and post-processes it, e.g. solid-angle and polarization corrections, and views it (`check_run`, `plot_powders`, `plot_mean`, `plot_mask`), has a fixed-sector powder that avoids kinks from the mask (`fixed_sector_powder`, `plot_powders(fixed=True)`) and the anisotropy of the run mean (`aniso`, `plot_aniso`) |
| `src/aniso.py` | anisotropy of a run's mean image against its azimuthal average (harmonics, cakes, ring-centre fit); used through `ProcData.aniso` and `ProcData.plot_aniso` |
| `src/utils.py` | run-independent helpers: `geometry_maps` (per-pixel x, y, 2theta, q), `cake_index`, `pixel_factors` (solid angle and polarization), `array_hash`, and master-file readers (`read_master_info`, `present_data_files`) |
| `scripts/process.py` | processes every run (mask, powders and frame statistics), skipping runs already done |
| `scripts/make_runtable.py` | `data/runtable.csv`: one row per run with the datalog, the timelog and what each master file says (distance, energy, frames, timing, signal level) |
| `scripts/calib_flatfield.py` | fits the per-module flat field from the steps across module boundaries |
| `scripts/slurm_process.sh`, `scripts/submit_all.sh` | SLURM job for one group, and the commands to submit one job per group |
| `scripts/find_kinks.py` | scores every run's mean powder for narrow kinks (from the mask cutting different azimuths at different q) and flags the worst, to `data/proc/qc/kinks.csv` |
| `scripts/check_blob.py` | checks whether the bright blob changes shape within or between runs |
| `plot/plot_powders.py` | powders of a run: I(q) against frame, and the mean |
| `plot/plot_mask.py` | mask labels next to the run mean, and the mask overlaid on the mean |
| `plot/plot_ff.py` | flat field used for a run, with each module's gain |
| `plot/plot_aniso.py` | command line version of `ProcData.plot_aniso` for sample and gas runs, plus the ring-azimuth figure |
| `plot/check_coverage.py` | checks whether a kink or spike in a run's powder comes from the mask changing which azimuths each q bin sees (plain vs fixed-sector mean, coverage map) |
| `plot/plot_qc.py` | QC image per run and `summary.csv` of all runs, in `data/proc/qc/` |


## Usage

Process all runs of a date (or one group), from the repo root:

```
python scripts/process.py --date 20261105
python scripts/process.py --date 20261105 --group water
python scripts/process.py --date 20261105 --overwrite      # redo everything
python scripts/process.py --date 20261105 --check-mask     # after editing the masking code
python scripts/process.py                                   # every date
```

On a SLURM cluster, run one job per group. From the repo root (with the flat field already made):

```
bash scripts/submit_all.sh            # prints an sbatch command for every group in data/*/raw/
bash scripts/submit_all.sh | bash     # submits them; logs go to logs/
sbatch --job-name=proc_water scripts/slurm_process.sh water     # a single group
```

Edit the `#SBATCH` lines in `scripts/slurm_process.sh` (time, memory, partition, account) for your
cluster.

Make the flat field from the water runs, then reprocess so the powders use it:

```
python scripts/calib_flatfield.py --name water --group water
python scripts/process.py --date 20261105 --overwrite
```

Check the masks and frames of every processed run: one image per run and a table of all runs
(geometry, mask label counts, beamstop extent, low-intensity frames, saturated pixels, completeness,
and the run's row of `data/datalog.csv`) in `data/proc/qc/`:

```
python plot/plot_qc.py
```

Plot from a proc file:

```
P=data/proc/water/water-longaxis_4_proc.h5
python plot/plot_powders.py $P
python plot/plot_mask.py $P
python plot/plot_ff.py $P
python plot/plot_aniso.py $P --gas data/proc/gas_background/gas_background-gas_background_1_proc.h5
```

In Python:

Processing goes raw -> proc file -> post-processing:

```python
from rawdata import RawData
from procdata import ProcData

# raw data: build the mask and write everything to the proc file (what scripts/process.py does)
run = RawData(20261105, 'water', 'longaxis', 4)
mask = run.create_run_mask()      # loads the saved mask if its parameters match
run.save_frame_stats()

# proc file: datasets are read when first used
p = ProcData('water', 'longaxis', 4)       # or ProcData.from_path('data/proc/water/water-longaxis_4_proc.h5')
p.q, p.I, p.mask > 0, p['cake/I'], p.attrs['clen']

# post-processing: powders and cake corrected for solid angle and polarization
c = p.corrected()
c['q'], c['I'], c['cake_I']
```

### Geometry and corrections

q is computed per run from the run's own master file: wavelength, beam centre and detector
distance (`RawData.__init__` / `utils.geometry_maps`), for a flat detector perpendicular to the beam.
The 20261104 gas runs were taken at 0.226 m and the 20261105 runs at 0.266 m; `summary.csv` lists the
geometry of every run.

The stored powders and cake are **not** corrected for solid angle or polarization. Use
`ProcData(group, sub_group, run).corrected(solid_angle=True, polarization=True, pol_frac=0.99)` to get them
corrected: the solid-angle correction makes the intensities per steradian, so runs at different
detector distances can be compared, and the polarization correction assumes a beam polarized along
the detector x axis (horizontal) by `pol_frac`. Without the corrections the water peak sits at
q = 1.93 1/A; with them at 1.97, matching the beamline's own azimuthal integration
(`/entry/azint` in the master files).


## Mask labels

| Value | Label |
|---|---|
| 0 | good |
| 1 | gaps between modules |
| 2 | module edges (`edges-{n}px`) |
| 3 | chip seams (`seams-{n}px`) |
| 4 | beamstop |
| 5 | blob |
| 6 | bad pixels |
| 7 | streaks |

Use `mask > 0` for all masked pixels. The label names are also stored in the `labels` attribute of
`/mask`.
