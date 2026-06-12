#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct 28 15:43:11 2019

@author: cretignier
"""

from IPython import get_ipython

ipython = get_ipython()
try:
    ipython.magic('matplotlib')
    ipython.magic('load_ext autoreload')
    ipython.magic('autoreload 2')
except:
    ipython.run_line_magic('matplotlib', '')
    ipython.run_line_magic('load_ext', 'autoreload')
    ipython.run_line_magic('autoreload', '2')

import os
import sys

cwd = os.getcwd()
root = '/'.join(cwd.split('/')[:-1])

if root+'/Python/Rassine_public' not in sys.path:
    sys.path.append(root+'/Python/Rassine_public')
if root+'/Python/TACS' not in sys.path:
    sys.path.append(root+'/Python/TACS') #Until TACS is pip installable
if root+'/Python/FINCH' not in sys.path:
    sys.path.append(root+'/Python/FINCH') #Until FINCH is pip installable
if root+'/Python/SNAKY' not in sys.path:
    sys.path.append(root+'/Python/SNAKY') #Until SNAKY is pip installable
if '/Users/cretignier/Desktop/Market' not in sys.path:
    sys.path.append('/Users/cretignier/Desktop/Market')


import matplotlib

try:
    matplotlib.use('Qt5Agg',force=True)
except:
    matplotlib.use('Agg',force=True)

import glob as glob
import pickle

import matplotlib.pylab as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.interpolate import interp1d
from tqdm import tqdm

import finch as Finch
import my_classes as myc
import my_functions as myf
import my_rassine_tools as myr
import my_sun_tools as mys
import my_variables as myv
import Rassine_functions as ras
import tacs

print('Using matplotlib backend:',plt.get_backend())

