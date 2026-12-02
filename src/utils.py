'''
Helpers shared by rawdata.RawData (which writes the proc files) and procdata.ProcData (which reads
them), so both bin the detector in exactly the same way.
'''
import hashlib

import numpy as np

from const import *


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
