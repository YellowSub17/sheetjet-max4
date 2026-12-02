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
| `scripts/compare_flatfield.py` | compares flat fields made from different runs (gas vs water), module by module |
| `scripts/find_kinks.py` | scores every run's mean powder for narrow kinks from the mask (see [Kinks from the mask](#kinks-in-the-powder-from-the-mask)); with `--fixed` also scores the fixed-sector powder; writes `data/proc/qc/kinks.csv` |
| `scripts/check_blob.py` | checks whether the bright blob changes shape within or between runs |
| `plot/plot_powders.py` | powders of a run: I(q) against frame, and the mean |
| `plot/plot_mask.py` | mask labels next to the run mean, and the mask overlaid on the mean |
| `plot/plot_ff.py` | flat field used for a run, with each module's gain |
| `plot/plot_aniso.py` | command line version of `ProcData.plot_aniso` for sample and gas runs, plus the ring-azimuth figure |
| `plot/check_coverage.py` | one run: is a kink or spike in its powder from the mask changing which azimuths each q bin sees? Writes `{run}_coverage.png` (plain vs fixed-sector powder, their ratio, sector coverage map) and `{run}_sectors.png` (run mean with the sectors used shown) |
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
python plot/check_coverage.py $P --mark 0.67        # kink at q = 0.67 from the mask? two figures in data/proc/qc/
```

Score every run's powder for kinks from the mask (reads proc files only; `--fixed` is much slower on a
cluster because it reads every run's cake, so run it once and keep the CSV):

```
python scripts/find_kinks.py --fixed                 # table, worst first, and data/proc/qc/kinks.csv
python scripts/find_kinks.py --group water_KB --threshold 3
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

Viewing (each method draws on `ax` if given, else makes a figure; use a kernel restart after code changes):

```python
p.check_run()                                   # powders, mean image and mask in one figure
p.plot_powders(ax)                              # I(q) of every frame; max_lines, corrected, color, label, alpha
p2.plot_powders(ax, color='r', alpha=0.4, label='run 2')      # overlay a second run on the same axes
p.plot_powders(ax, fixed=True)                  # fixed-sector powder instead (see Kinks from the mask)
p.plot_mean(ax, mask=True)                      # run mean, masked pixels grey; vmax sets the scale
ax.contour(p.geometry()[3], levels=[0.67], colors='r', linestyles='--')   # ring of q = 0.67 on the mean
p.plot_mask(ax)                                 # mask labels
p.plot_aniso(others=[p2])                       # mean / azimuthal average (anisotropy), see aniso.py

fs = p.fixed_sector_powder(min_cover=0.5, qmin=0.4, qmax=0.9)
fs['q'], fs['I'], fs['sectors'], fs['phi'], fs['coverage']
p.sector_coverage()                             # (128, 16) good-pixel fraction of each cake bin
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


## Kinks in the powder from the mask

The stored powder is the mean of the good pixels in each q bin. The module gaps, the beamstop and its tail,
and the detector edge cut different azimuths in neighbouring q bins, and the scattering is not azimuthally
uniform, so the mean steps or spikes wherever the cut changes. In the November data this gives kinks at
q of about 0.46, 0.53-0.55, 0.64-0.67 and 0.77, from the two horizontal gaps (they lie 256-294 px above
and below the beam centre: the vertical sectors are cut for q 0.46-0.53, the diagonal ones for 0.64-0.73).
They are the same in every frame of a run and scale with the signal, so they stand out on a weak powder
(e.g. `Prochlorococcus_MED4-longaxis-second-reservoir_10`, level 279, kink 8 % of the powder contrast)
and are barely visible on a strong one. They are an artefact of the mask, not sample structure.

**Fixed-sector powder.** `ProcData.fixed_sector_powder()` uses the cake (16 sectors of 22.5 deg, 128 q bins): it
keeps the sectors with at least `min_cover` (0.5) of their pixels good at every q in `qmin`-`qmax` (default the
whole cake) and averages them with equal weight, so every q bin averages the same azimuths.
`plot_powders(fixed=True)` plots it. What it is not: it doesn't fill in or model the masked pixels, it covers
only the kept azimuths (its level differs by a few percent from the plain powder, so compare shapes), it has
half the q bins and more noise, and a sector that is only partly covered still biases the mean a little. A
single bad q bin (a narrow dip in coverage) drops a sector for the whole range, so on the whole cake only
3-6 of 16 sectors survive: narrow `qmin`/`qmax` or lower `min_cover` to keep more.

**Checking a run.** `plot/check_coverage.py PROC_FILE --mark 0.67` writes two figures: the plain powder against the
fixed-sector one and their ratio above the sector coverage map (sector against q, dark = masked), and the run
mean with the sectors used shown clear and the rest darkened. It prints the height of the feature at `--mark`
in each curve; a feature that is in the plain powder and gone in the fixed one is the mask.

**Scanning all runs.** `scripts/find_kinks.py` fits a smooth curve (Savitzky-Golay, 0.3 1/A, wider than a kink,
narrower than the water peak) to each run's mean powder and scores the largest residual in q 0.4-2.1, as a percent
of the level (`max_pct`) and of the powder contrast, the largest minus the smallest value of the smooth curve
(`vs_contrast_pct`, which decides the flag, default above 5). With `--fixed` it scores the fixed-sector powder
too (`fixed_vs_contrast_pct`, `n_sectors`). Result on the 256 processed runs (20261104-05):
- every run has the same kink, about 1 % of the level, mostly at q = 0.66 (193 runs; 0.77-0.78 in 40; 0.46 in 21);
  what differs is how much it stands out: median 2.4 % of the contrast, 35 of 227 runs above 5 %;
- the fixed-sector powder lowers the score about 4 times (3-6 times for most runs); no run is above 3 %,
  and the worst remaining are `water_KB` runs at 2-3 %, about the sample's own variation;
- there is no gap in the scores to cut at, so the 5 % threshold is only a starting value. Excluding the flagged
  runs would discard good data for something every run has: prefer the fixed-sector powder for q 0.4-0.9, and
  exclude a run only where the kink swamps the signal being fitted;
- ignore runs with a level below about 50 (no beam, e.g. `test2`, `test_restart`: scores are noise), and treat runs
  with only 3 kept sectors (`test2`, `Goldnanorods_10x`, `celluloseNC_100x`, ...) with care.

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
