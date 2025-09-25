#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 24 23:18:59 2022

@author: cretignier
"""

import getopt
import glob as glob
import os
import sys

import astropy.units as u
import lightkurve as lk
import matplotlib.pylab as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astroquery.mast import Catalogs, Observations, Tesscut
from lightkurve import LightCurve, search_lightcurve
from tqdm import tqdm

import my_classes as myc
import my_functions as myf

#pixelfile = lk.search_targetpixelfile('TIC120183168')[1].download()
#lc = pixelfile.to_lightcurve(method='pld').remove_outliers().scatter()

# Search for the light curve of a target (e.g., TIC ID, star name, etc.)
starname = "TOI 4499"  # Replace with the actual TIC ID or target name

def query_lc(starname, mission='TESS',authors=None):

    output = []
    plt.figure()
    if (mission=='TESS'):
        if authors is None:
            authors = ['QLP','TESS-SPOC','SPOC']
        offset = 0
        for author in authors:
            lc_collection = search_lightcurve(starname, mission=mission, author=author).download_all()
            print(lc_collection)

            if lc_collection:
                t = []
                f = []
                for lc in lc_collection:
                    lc_clean = lc.remove_nans().copy()
                    if author=='QLP':
                        flux = np.array(lc_clean.flux.value)
                    else:
                        flux = np.array(lc_clean.SAP_FLUX.flux.value)

                    lc = LightCurve(
                        time=np.array(lc_clean.time.value),                  # ensure plain NumPy array
                        flux=flux,                 
                        flux_err=np.array(lc_clean.flux_err.value),          # same for error
                        time_format='btjd',
                        time_scale='tdb',
                        meta=lc_clean.meta)
                    print(len(np.array(lc.time.value)))
                    lc = lc.bin(time_bin_size=100./(24*60))  # seconds
                    print(len(np.array(lc.time.value)))
                    times = np.array(lc.time.value)
                    flux = np.array(lc.flux.value)
                    flux = flux/np.nanmedian(flux)
                    f.append(flux)
                    t.append(times)

                t = np.hstack(np.array(t))+57000
                f = np.hstack(np.array(f))
                phot = myc.tableXY(t,f)
                phot.clip(min=[None,0.9])
                phot.order()
                plt.scatter(phot.x,phot.y+offset,marker='.',color=None,alpha=0.4)

                plt.text(np.min(t),1+offset+0.01,author,color=None)#phot.plot(ls='',fmt='.')
                offset+=0.01
                output.append(phot)
            else:
                print(f"No light curves found for target: {starname}")

    return output
output = query_lc('TOI 4499')
output[0].clip(min=[None,0.98])


