'''
Helpers shared by rawdata.RawData (which writes the proc files) and procdata.ProcData (which reads
them), so both bin the detector in exactly the same way, and by the scripts that read master files.
'''
import datetime
import hashlib
import os

import h5py
import numpy as np

from const import *

HC_KEV_A = 12.398419843   # keV x Angstrom


def array_hash(a):
    '''64-bit content hash of an array (dtype, shape and values) as 16 hex characters. Stable between
    runs and machines, and changes if a single element does (not python's hash(), which is salted).'''
    a = np.ascontiguousarray(a)
    h = hashlib.blake2b(digest_size=8)
    h.update(f'{a.dtype.str}{a.shape}'.encode())
    h.update(a)
    return h.hexdigest()


def geometry_maps(beam_x, beam_y, clen, lamb):
    '''Per-pixel x, y (m, from the beam centre), scattering angle 2theta (rad) and q (1/A), for a flat
    detector perpendicular to the beam at distance clen (m).'''
    xx, yy = np.meshgrid((np.arange(DET_SHAPE[1]) - beam_x)*PIXEL_DX, (np.arange(DET_SHAPE[0]) - beam_y)*PIXEL_DX)
    two_theta = np.arctan2(np.hypot(xx, yy), clen)
    return xx, yy, two_theta, 4 * np.pi / lamb * np.sin(two_theta/2)


def cake_index(qidx, phi, n_sec):
    '''Cake bin of each pixel: pairs of powder q bins x n_sec sectors centred on 0, 90, 180, 270 deg.'''
    sec = np.floor((phi / (2*np.pi) + 0.5/n_sec) * n_sec).astype(int) % n_sec
    return (qidx // 2) * n_sec + sec


def pixel_factors(xx, yy, two_theta, clen, solid_angle=True, polarization=True, pol_frac=0.99):
    '''
        Factor each pixel's measured intensity carries from the geometry, to divide out:
            solid angle:   pixel area / clen^2 * cos^3(2theta) (sr), so corrected intensities are per
                           steradian and comparable between detector distances
            polarization:  pol_frac*(1 - sin^2(2theta) cos^2(phi)) + (1-pol_frac)*(1 - sin^2(2theta) sin^2(phi)),
                           for a beam polarized along the detector x axis (horizontal) by pol_frac
    '''
    f = np.ones(two_theta.shape)
    if solid_angle:
        f *= PIXEL_DX**2 / clen**2 * np.cos(two_theta)**3
    if polarization:
        s2 = np.sin(two_theta)**2
        phi = np.arctan2(yy, xx)
        f *= pol_frac * (1 - s2*np.cos(phi)**2) + (1 - pol_frac) * (1 - s2*np.sin(phi)**2)
    return f


def present_data_files(master_path):
    '''(present, missing): the /entry/data/data_* datasets of a master file whose linked files exist
    (dataset names), and the file names of the links whose files don't.'''
    present, missing = [], []
    with h5py.File(master_path, 'r') as f:
        for name in sorted(k for k in f['/entry/data'] if k.startswith('data_')):
            link = f['/entry/data'].get(name, getlink=True)
            if isinstance(link, h5py.ExternalLink):
                path = os.path.join(os.path.dirname(master_path), link.filename)
                if not os.path.exists(path):
                    missing.append(link.filename)
                    continue
            present.append(name)
    return present, missing


def _parse_time(s):
    '''UTC datetime of a master file time stamp such as 2026-11-05T19:37:12.044Z.'''
    return datetime.datetime.fromisoformat(s.rstrip('Z')).replace(tzinfo=datetime.timezone.utc)


def read_master_info(master_path):
    '''
        What a master file says about its run, as a flat dict (None if the file isn't there). Reads only
        scalars and the small per-image arrays, never the frames, the pixel mask or the ADU histograms,
        so it takes milliseconds. Fields the file lacks are left out.

            distance_m, wavelength_A, energy_keV, beam_x, beam_y, count_time_s, frame_time_s, n_cycles,
            n_images (written), n_images_planned, start_utc, end_utc (datetimes), gain_files_id (short
            hash of the 18 gain map names), n_data_files_present, n_data_files_expected, and over the
            run's images: pixel_sum_mean/min/max/cv_pct, max_value_max, saturated_px_sum,
            error_px_max, efficiency_min
            attenuator_transmission, total_flux, ring_current_mA, sample_temperature, beam_size_x/y,
            sample_name, jfjoch_release, phi_min/phi_max (goniometer): in the files seen so far the
            first three are 0 (not recorded), kept so they can be checked on other machines
    '''
    if not os.path.exists(master_path):
        return None
    det = '/entry/instrument/detector'
    info = {}
    with h5py.File(master_path, 'r') as f:
        def get(path):
            return f[path][()] if path in f else None

        for key, path in dict(distance_m=f'{det}/distance', wavelength_A='/entry/instrument/beam/incident_wavelength',
                              beam_x=f'{det}/beam_center_x', beam_y=f'{det}/beam_center_y',
                              count_time_s=f'{det}/count_time', frame_time_s=f'{det}/frame_time',
                              n_cycles=f'{det}/number_of_cycles', n_images=f'{det}/detectorSpecific/nimages_written',
                              n_images_planned=f'{det}/detectorSpecific/nimages').items():
            v = get(path)
            if v is not None:
                info[key] = int(v) if key.startswith('n_') else float(v)
        if 'wavelength_A' in info:
            info['energy_keV'] = HC_KEV_A / info['wavelength_A']

        # fields that are 0 in the files seen so far (attenuator, flux, ring current) but may differ elsewhere
        for key, path in dict(attenuator_transmission='/entry/instrument/attenuator/attenuator_transmission',
                              total_flux='/entry/instrument/beam/total_flux', ring_current_mA='/entry/source/current',
                              sample_temperature='/entry/sample/temperature').items():
            v = get(path)
            if v is not None and np.size(v):
                info[key] = float(np.ravel(v)[0])
        size = get('/entry/instrument/beam/incident_beam_size')
        if size is not None and np.size(size) >= 2:
            info['beam_size_x'], info['beam_size_y'] = (float(x) for x in np.ravel(size)[:2])
        for key, path in dict(sample_name='/entry/sample/name',
                              jfjoch_release='/entry/instrument/detector/detectorSpecific/jfjoch_release').items():
            v = get(path)
            if v is not None:
                info[key] = v.decode() if isinstance(v, bytes) else str(v)
        phi = get('/entry/sample/goniometer/phi')
        if phi is not None and np.size(phi):
            info['phi_min'], info['phi_max'] = float(np.min(phi)), float(np.max(phi))

        for key, path in dict(start_utc='/entry/start_time', end_utc='/entry/end_time').items():
            v = get(path)
            if v is not None:
                info[key] = _parse_time(v.decode() if isinstance(v, bytes) else str(v))

        gains = get(f'{det}/detectorSpecific/gain_file_names')
        if gains is not None:
            h = hashlib.blake2b(digest_size=3)
            h.update('\n'.join(g.decode() if isinstance(g, bytes) else str(g) for g in np.atleast_1d(gains)).encode())
            info['gain_files_id'] = h.hexdigest()

        psum = get('/entry/image/pixel_sum')
        if psum is not None and np.size(psum):
            psum = np.asarray(psum, np.float64)
            info.update(pixel_sum_mean=psum.mean(), pixel_sum_min=psum.min(), pixel_sum_max=psum.max(),
                        pixel_sum_cv_pct=100*psum.std()/psum.mean() if psum.mean() else np.nan)
        for key, path, func in [('max_value_max', '/entry/image/max_value', np.max),
                                ('saturated_px_sum', '/entry/image/saturated_pixels', np.sum),
                                ('error_px_max', '/entry/image/error_pixels', np.max),
                                ('efficiency_min', f'{det}/detectorSpecific/data_collection_efficiency_image', np.min)]:
            v = get(path)
            if v is not None and np.size(v):
                info[key] = func(v).item()

    present, missing = present_data_files(master_path)
    info.update(n_data_files_present=len(present), n_data_files_expected=len(present) + len(missing))
    return info


def edge_resolution(beam_x, beam_y, clen, lamb):
    '''
        (d_min at the nearest detector edge in A, d_min at the farthest corner in A, q at that corner in
        1/A) for a flat detector perpendicular to the beam at distance clen (m), from the beam centre in pixels.
    '''
    h, w = DET_SHAPE
    r_edge = min(beam_x, w - 1 - beam_x, beam_y, h - 1 - beam_y) * PIXEL_DX
    r_corner = np.hypot(max(beam_x, w - 1 - beam_x), max(beam_y, h - 1 - beam_y)) * PIXEL_DX
    d = lambda r: lamb / (2 * np.sin(np.arctan2(r, clen) / 2))
    return d(r_edge), d(r_corner), 2 * np.pi / d(r_corner)
