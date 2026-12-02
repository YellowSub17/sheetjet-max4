'''
Anisotropy of the run means, from proc files only (no raw data).

Figures:
    1. azimuthal harmonics (cos, sin, cos2, sin2 of phi, relative to I0) against q for every run,
       with the expected horizontal-polarization cos2 term, plus I0 and the cos term against radius
    2. sample vs gas: ring peak q against azimuth, I(phi) at a few q, and the I(q, phi)/I(q) cakes
    3. mean / azimuthal average images, sample and gas side by side

Sample runs are centred on their water ring (fitted here); gas runs have no ring and use the
beam centre from their master file. phi = 0 is +x (right), 90 deg is +y (down in the image).

usage: python plot/plot_aniso.py SAMPLE_PROC [SAMPLE_PROC ...] --gas GAS_PROC [GAS_PROC ...]
'''
import argparse
import warnings

import matplotlib.pyplot as plt

from aniso import Aniso, fit_ring_centre, plot_harmonics, plot_ring_azimuth, plot_relative_images
from procdata import ProcData






if __name__=='__main__':

    parser = argparse.ArgumentParser(description='Anisotropy of sample and gas run means.')
    parser.add_argument('samples', nargs='+', help='proc files of sample runs (centred on their ring)')
    parser.add_argument('--gas', nargs='+', required=True, help='proc files of gas runs (master beam centre)')
    args = parser.parse_args()

    warnings.simplefilter('ignore', RuntimeWarning)

    samples = [Aniso(ProcData.from_path(path)) for path in args.samples]
    for a in samples:
        master = a.centre
        centre, R, rms = fit_ring_centre(a)
        print(f'{a.name}: ring centre ({centre[0]:.1f}, {centre[1]:.1f}), master ({master[0]:.1f}, {master[1]:.1f}), '
              f'ring radius {R:.1f} px, rms {rms:.1f} px')
    gases = [Aniso(ProcData.from_path(path)) for path in args.gas]

    plot_harmonics(samples + gases)
    plot_ring_azimuth(samples[0], gases[0])
    plot_relative_images([samples[0], gases[0]])

    plt.show()
