'''
Reading a run's processed file (written by rawdata.RawData) and fast post-processing of it, such
as the solid-angle and polarization corrections. Nothing here touches the raw data.
'''
import os
import warnings

import h5py
import numpy as np

from const import *
from utils import geometry_maps, cake_index, pixel_factors



class ProcData():
    '''
        One run's proc file. Datasets are read when first asked for and then kept, so the large
        per-pixel images (/std, /max) cost nothing unless used:

            p = ProcData('water', 'longaxis', 4)
            p['powder/I'], p.mask, p.attrs['clen']
            c = p.corrected()        # solid angle and polarization corrected powders and cake
    '''

    def __init__(self, group=None, sub_group=None, run_number=None, path=None):
        '''The run's proc file (data/proc/{group}/{group}-{sub_group}_{run_number}_proc.h5), or the
        file at path (see from_path).'''
        if path is None:
            if None in (group, sub_group, run_number):
                raise TypeError('give group, sub_group and run_number (or path=...)')
            path = proc_path(group, sub_group, run_number)
        if not os.path.exists(path):
            raise FileNotFoundError(f'{path} not found: process the run first (scripts/process.py)')
        self.path = os.path.abspath(path)
        with h5py.File(path, 'r') as f:
            self.attrs = dict(f.attrs)
            self.datasets = []
            f.visititems(lambda name, obj: self.datasets.append(name) if isinstance(obj, h5py.Dataset) else None)
        self._data = {}
        self._geometry = {}
        self._coverage = None

    @classmethod
    def from_path(cls, path):
        '''Open a proc file by its path, e.g. one given on the command line.'''
        return cls(path=path)

    def __repr__(self):
        return f'ProcData({self.path!r})'

    def __contains__(self, name):
        return name in self.datasets

    def __getitem__(self, name):
        if name not in self._data:
            if name not in self.datasets:
                raise KeyError(f'{name} not in {self.path}')
            with h5py.File(self.path, 'r') as f:
                self._data[name] = f[name][...]
        return self._data[name]

    def dset_attrs(self, name):
        '''Attributes of one dataset (e.g. the parameters it was made with).'''
        with h5py.File(self.path, 'r') as f:
            return dict(f[name].attrs)


    # run id: {group}-{sub_group}_{run}_proc.h5 in the {group} folder, date from the raw master path
    @property
    def name(self):
        return os.path.basename(self.path)[:-len('_proc.h5')]

    @property
    def group(self):
        return os.path.basename(os.path.dirname(self.path))

    @property
    def sub_group(self):
        return self.name.rsplit('_', 1)[0][len(self.group)+1:]

    @property
    def run(self):
        return self.name.rsplit('_', 1)[1]

    @property
    def date(self):
        return self.attrs['master_path'].split('/raw/')[0].split('/')[-1]


    @property
    def mask(self):
        return self['mask']

    @property
    def labels(self):
        '''Mask label names (e.g. edges-4px), from the mask's attrs.'''
        labels = self.dset_attrs('mask').get('labels')
        if labels is None:
            return DEFAULT_LABELS[:int(self.mask.max()) + 1]
        return [l.decode() if isinstance(l, bytes) else str(l) for l in labels]

    @property
    def mean(self):
        return self['mean']

    @property
    def q(self):
        return self['powder/q']

    @property
    def I(self):
        return self['powder/I']

    @property
    def flatfield_path(self):
        '''Flat field the powders were divided by (None if none).'''
        if 'powder/I' not in self:
            return None
        path = self.dset_attrs('powder/I').get('flatfield')
        return None if path in (None, 'None') else path

    def flatfield(self):
        '''The flat field image the powders were divided by (ones if none).'''
        if self.flatfield_path is None:
            return np.ones(DET_SHAPE)
        with h5py.File(self.flatfield_path, 'r') as f:
            return f['flatfield'][...]

    def geometry(self, centre=None):
        '''(xx, yy, two_theta, q) per pixel (m, m, rad, 1/A) from the run's geometry, or about
        another beam centre (x, y) in pixels.'''
        centre = tuple(centre) if centre is not None else (float(self.attrs['beam_x']), float(self.attrs['beam_y']))
        if centre not in self._geometry:
            self._geometry[centre] = geometry_maps(*centre, float(self.attrs['clen']), float(self.attrs['lamb']))
        return self._geometry[centre]


    def corrected(self, solid_angle=True, polarization=True, pol_frac=0.99):
        '''
            Per-frame powders and cake corrected for solid angle and polarization (see pixel_factors).
            The factor of each bin is the mean factor of the good pixels in it, from the saved mask
            and the run's geometry, and the bin mean is divided by it (exact when the anisotropy
            within a bin is the polarization itself).

            Returns a dict: q, I (frames, nq), factor (nq,), and cake_q, cake_phi, cake_I (frames,
            nq/2, n_sec), cake_factor (nq/2, n_sec) when the proc file has a cake.
        '''
        xx, yy, two_theta, q_map = self.geometry()
        p = self.dset_attrs('powder/I')
        nq, qmin, qmax = int(p['nq']), float(p['qmin']), float(p['qmax'])
        out = dict(q=self.q, I=self.I)
        if 'cake/I' in self:
            out.update(cake_q=self['cake/q'], cake_phi=self['cake/phi'], cake_I=self['cake/I'])

        fac = pixel_factors(xx, yy, two_theta, float(self.attrs['clen']), solid_angle, polarization, pol_frac).ravel()
        qidx = np.digitize(q_map, np.linspace(qmin, qmax, nq + 1)).ravel() - 1
        sel = np.where((self.mask.ravel() == 0) & (qidx >= 0) & (qidx < nq))[0]
        qidx, fac = qidx[sel], fac[sel]

        out['factor'] = np.bincount(qidx, fac, nq) / np.bincount(qidx, minlength=nq)
        out['I'] = out['I'] / out['factor']
        if 'cake_I' in out:
            n_sec = out['cake_I'].shape[2]
            nc = (nq // 2) * n_sec
            cidx = cake_index(qidx, np.arctan2(yy, xx).ravel()[sel], n_sec)
            with np.errstate(invalid='ignore', divide='ignore'):
                out['cake_factor'] = (np.bincount(cidx, fac, nc) / np.bincount(cidx, minlength=nc)).reshape(nq // 2, n_sec)
            out['cake_I'] = out['cake_I'] / out['cake_factor']
        return out


    def sector_coverage(self):
        '''(nq/2, n_sec) fraction of each cake bin's pixels that are good (mask == 0): good pixels / all
        pixels of the bin from the geometry. Low where gaps, the beamstop or the detector edge cut the bin.'''
        if self._coverage is None:
            xx, yy, _, q_map = self.geometry()
            meta = self.dset_attrs('powder/I')
            nq, qmin, qmax = int(meta['nq']), float(meta['qmin']), float(meta['qmax'])
            n_sec = self['cake/I'].shape[2]
            qidx = np.digitize(q_map, np.linspace(qmin, qmax, nq + 1)).ravel() - 1
            ok = (qidx >= 0) & (qidx < nq)
            cidx = cake_index(qidx[ok], np.arctan2(yy, xx).ravel()[ok], n_sec)
            full = np.bincount(cidx, minlength=(nq // 2) * n_sec).reshape(nq // 2, n_sec)
            with np.errstate(invalid='ignore', divide='ignore'):
                self._coverage = self['cake/counts'] / full
        return self._coverage

    def fixed_sector_powder(self, min_cover=0.5, qmin=None, qmax=None, corrected=False):
        '''
            Powder from a fixed set of azimuthal sectors, for q ranges where the mask (module gaps,
            beamstop, detector edge) cuts different azimuths in neighbouring q bins and so makes the
            plain powder step or kink. The sectors used are those with at least min_cover of their pixels
            good at every q in qmin-qmax (default: the whole cake); each frame's I at a q is the mean
            of those sectors with equal weight, so every q bin averages the same azimuths. It does not
            fill in or correct the masked pixels, and covers only those azimuths (its level differs a few
            percent from the plain powder: compare shapes). Uses the cake, so q has half the powder's bins.

            Returns a dict: q (nq/2,), I (frames, nq/2), sectors (n_sec,) bool of the sectors used,
            phi (n_sec,) their centres in deg, coverage (nq/2, n_sec). corrected=True uses the solid
            angle and polarization corrected cake (see corrected()).
        '''
        if 'cake/I' not in self:
            raise ValueError(f'{self.path} has no cake')
        q, phi, coverage = self['cake/q'], self['cake/phi'], self.sector_coverage()
        cake = self.corrected()['cake_I'] if corrected else self['cake/I']
        window = (q >= (q[0] if qmin is None else qmin)) & (q <= (q[-1] if qmax is None else qmax))
        sectors = (coverage[window] >= min_cover).all(axis=0)
        if not sectors.any():
            raise ValueError(f'no sector has {min_cover:g} of its pixels good over the whole q range: '
                             'lower min_cover or narrow qmin-qmax')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)     # all-NaN bins
            I = np.nanmean(cake[:, :, sectors], axis=2)
        return dict(q=q, I=I, sectors=sectors, phi=phi, coverage=coverage)


    # ---- viewing: each draws on the axes it is given (or a new figure) and returns them; matplotlib
    # is only imported when one of these is first used, so ProcData stays light on a cluster

    def plot_powders(self, ax=None, max_lines=None, cmap='viridis', corrected=False, color=None, label=None, alpha=1.0, fixed=False):
        '''
            I(q) of the run's frames, one line each, coloured by frame number (first frame darkest,
            last frame brightest). Every frame is drawn, or with max_lines at most that many, evenly
            spaced. corrected=True divides out the solid angle and polarization first (see corrected()).

            To compare runs, draw them on the same axes (p1.plot_powders(ax); p2.plot_powders(ax, ...))
            and tell them apart with color (one colour for every frame, instead of cmap) and label (shown
            in a legend), with alpha < 1 for runs with many frames. Use corrected=True when the runs
            have different detector distances, so both are per steradian.

            fixed=True plots the fixed-sector powder instead (see fixed_sector_powder, default
            settings), which has no kinks from the mask cutting different azimuths at different q.
        '''
        import matplotlib.pyplot as plt
        new = ax is None
        if new:
            _, ax = plt.subplots(figsize=(8, 4))
        if fixed:
            fs = self.fixed_sector_powder(corrected=corrected)
            q, I = fs['q'], fs['I']
        else:
            q, I = self.q, (self.corrected()['I'] if corrected else self.I)
        rows = I if max_lines is None else I[::max(1, -(-len(I) // max_lines))]
        colours = [color] * len(rows) if color is not None else plt.get_cmap(cmap)(np.linspace(0, 1, len(rows)))
        for k, (colour, row) in enumerate(zip(colours, rows)):
            ax.plot(q, row, color=colour, lw=1, alpha=alpha, label=label if k == 0 else None)
        if label is not None:
            legend = ax.legend()
            for handle in getattr(legend, 'legend_handles', getattr(legend, 'legendHandles', [])):
                handle.set_alpha(1)    # the swatch stays visible when the lines are faint
        ax.set_xlabel('q (1/$\\AA$)')
        ax.set_ylabel('I (corrected, per sr)' if corrected else 'I (mean per pixel)')
        if new:
            ax.set_title(f'{self.name}: {len(rows)} of {len(I)} frames' + (', fixed sectors' if fixed else ''))
        return ax

    def plot_mean(self, ax=None, vmax=None, mask=False):
        '''
            The run mean image, from 0 to vmax (default 4 x the median of the good pixels), with the
            beam centre marked. mask=True leaves out every masked pixel (any label above 0: gaps, edges,
            seams, beamstop, blob, bad pixels, streaks), drawn light grey, so only the pixels the
            powders are made from are shown.
        '''
        import matplotlib.pyplot as plt
        new = ax is None
        if new:
            _, ax = plt.subplots(figsize=(6, 6))
        mean = self.mean.astype(float)
        if vmax is None:
            vmax = 4 * np.median(mean[self.mask == 0])
        if mask:
            mean = np.ma.masked_where(self.mask > 0, mean)
        cmap = plt.get_cmap('viridis').copy()
        cmap.set_bad('lightgrey')     # the masked pixels
        ax.imshow(mean, cmap=cmap, vmin=0, vmax=vmax, interpolation='nearest')
        ax.plot(float(self.attrs['beam_x']), float(self.attrs['beam_y']), 'r+', ms=10)
        ax.set_title(f'{self.name}: mean' if new else 'mean')
        return ax

    def plot_mask(self, ax=None, legend=True):
        '''The labelled mask, one colour per label (see LABEL_COLOURS), with the label names as a legend.'''
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap, BoundaryNorm
        from matplotlib.patches import Patch
        new = ax is None
        if new:
            _, ax = plt.subplots(figsize=(6, 6))
        labels = self.labels
        ax.imshow(self.mask, cmap=ListedColormap(LABEL_COLOURS[:len(labels)]),
                  norm=BoundaryNorm(np.arange(len(labels) + 1) - 0.5, len(labels)), interpolation='nearest')
        if legend:
            ax.legend(handles=[Patch(facecolor=c, edgecolor='grey', label=l) for c, l in zip(LABEL_COLOURS, labels)],
                      loc='upper center', bbox_to_anchor=(0.5, -0.06), ncol=4, fontsize=6, frameon=False)
        ax.set_title(f'{self.name}: mask' if new else 'mask')
        return ax

    def check_run(self, max_lines=None, corrected=False, figsize=(8, 8), dpi=None):
        '''
            One figure to check a run at a glance: the powders of its frames on top, the run mean and
            the mask below (their axes are shared, so zooming one zooms the other). Returns the figure.
        '''
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=figsize, dpi=dpi)
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.3)
        ax = self.plot_powders(fig.add_subplot(gs[0, :]), max_lines=max_lines, corrected=corrected)
        ax.set_title(self.name)
        mean_ax = self.plot_mean(fig.add_subplot(gs[1, 0]))
        self.plot_mask(fig.add_subplot(gs[1, 1], sharex=mean_ax, sharey=mean_ax))
        return fig

    def aniso(self, centre=None):
        '''
            Anisotropy of the run mean about a centre, as an aniso.Aniso (harmonics(), cake(),
            relative_image(): see aniso.py). centre: None or 'beam' = the beam centre from the master
            file (right for gas runs); 'ring' = fit the water ring's centre (right for sample runs);
            or (x, y) in pixels.
        '''
        from aniso import Aniso, fit_ring_centre
        a = Aniso(self, centre if isinstance(centre, (tuple, list)) else None)
        if centre == 'ring':
            fit_ring_centre(a)
        return a

    def plot_aniso(self, others=(), centre=None, others_centre=None):
        '''
            How far the run mean departs from its azimuthal average (the powder). Two figures:
            the azimuthal harmonics (cos, sin, cos2, sin2 of phi, relative to I0) against q, with the
            expected horizontal-polarization term, and the mean / azimuthal average image. Pass other
            ProcData runs in others to overlay them (harmonics) and put them beside this one (images).
            centre is for this run and others_centre for the others, as in aniso(): None / 'beam',
            'ring' or (x, y). Returns the two figures.
        '''
        from aniso import plot_harmonics, plot_relative_images
        runs = [self.aniso(centre)] + [o.aniso(others_centre) for o in others]
        return plot_harmonics(runs), plot_relative_images(runs)
