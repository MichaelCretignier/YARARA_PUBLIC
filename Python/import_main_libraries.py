#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct 28 15:43:11 2019

@author: cretignier
"""

import sys

sys.path.append('/Users/cretignier/Documents/GitHub/Rassine_public/')

import matplotlib

try:
    matplotlib.use('Qt5Agg',force=True)
except:
    matplotlib.use('Agg',force=True)

import glob as glob
import os
import pickle

import matplotlib.pylab as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.interpolate import interp1d
from tqdm import tqdm

import Finch as Finch
import my_classes as myc
import my_functions as myf
import my_rassine_tools as myr
import my_variables as myv
import Rassine_functions as ras

print('Using matplotlib backend: ',plt.get_backend())
