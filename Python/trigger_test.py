#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jan 19 18:49:52 2020

@author: Cretignier Michael 
@university University of Geneva
"""



import getopt
import glob as glob
import os
import pickle
import sys
import time
import tracemalloc

import astropy.coordinates as astrocoord
import matplotlib.pylab as plt
import numpy as np
import pandas as pd
import psutil
from astropy import units as u
from colorama import Fore
from tqdm import tqdm

import my_functions as myf

import my_classes as myc
import my_rassine_tools as myr

# =============================================================================
# TABLE
# =============================================================================
#
# stage = -2 (preprocessing importation from dace)
# stage = -1 (launch trigger RASSINE)
# stage = 0  (optionnal functions to be run only once manually)
# stage = 1 (basic operation and statistics)
# stage = 2 (cosmics correction)
# stage = 3 (telluric water correction)
# stage = 4 (telluric oxygen correction)
# stage = 5 (contam pca correction)
# stage = 6 (telluric pca correction)
# stage = 7 (ccf moment/activity correction)
# stage = 8 (frog correction ghost_a)
# stage = 9 (frog correction ghost_b)
# stage = 10 (fourier correction)
# stage = 11 (correct continuum)
# stage = 12 (correct mad)
# stage = 13 (atmospheric parameters)
# stage = 14 (correct brute)
# stage = 15 (run kitcat)
# stage = 16 (atmospheric parameters 2)
# stage = 17 (activity proxy)
# stage = 18 (correction profile)
# stage = 19 (compute all ccf)
# stage = 20 (all map)
# stage = 21 (compute lbl)
# stage = 22 (compute dbd)
# stage = 23 (compute aba)
# stage = 24 (compute bt)
# stage = 25 (compute wbw)
# stage = 26 (correct morpho + 1 year line rejection)
# stage = 27 (final graphic summary) ---------------- BEGIN OF THE TIME DOMAIN
# stage = 28 (SHELL correction)
# stage = 29 (COLOR LBL PCA correction)
# stage = 30 (LBL PCA correction)
# stage = 31 (BIS correction)
# stage = 32 (General Analysis)
# stage = 33 (l1 periodogram)
# stage = 34 (hierarchical periodogram)
# stage = 35 (light the directory)
# stage = 36 (yarara qc file creation)
#
# =============================================================================


# =============================================================================
# MEMORY AND TIME MONITORING
# =============================================================================

tracemalloc.start()
top_stats = []
memory_history = [[-99.9,0,0,0]]
begin = time.time()
time_step = {'begin':begin}
timestamp_reduction = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())

debug_mode = 0

# =============================================================================
# PARAMETERS
# =============================================================================

star = 'K2-100'
ins = 'HARPN'
input_product = 's1d'

stage = 1000       #begin at 1 when data are already processed 
stage_break = 29   #break included
cascade = True
close_figure = True
planet_activated = False
rassine_full_auto = 0
bin_length = 1
fast = False
reference = None
verbose = 2
prefit_planet = False
drs_version = 'old'
sub_dico_to_analyse = 'matching_diff'
snr_simu = 0
m_clipping = 3
fap = 1 #FAP in percent
Number = 1
product_v2 = 's1d' 
check_qc = 1


if len(sys.argv)>1:
    optlist,args =  getopt.getopt(sys.argv[1:],'s:i:b:e:c:p:a:l:r:f:d:v:k:D:S:m:F:N:P:Q:')
    for j in optlist:
        if j[0] == '-s':
            star = j[1]
        elif j[0] == '-i':
            ins = j[1]
        elif j[0] == '-b':
            stage = int(j[1])
        elif j[0] == '-e':
            stage_break = int(j[1])
        elif j[0] == '-c':
            cascade = int(j[1])      
        elif j[0] == '-p':
            planet_activated = int(j[1])  
        elif j[0] == '-a':
            rassine_full_auto = int(j[1])  
        elif j[0] == '-l':
            bin_length = float(j[1])
        elif j[0] == '-r':
            reference = j[1] 
        elif j[0] == '-f':
            fast = int(j[1]) 
        elif j[0] == '-d':
            close_figure = int(j[1]) 
        elif j[0] == '-v':
            verbose = int(j[1]) 
        elif j[0] == '-k':
            prefit_planet = int(j[1]) 
        elif j[0] == '-D':
            drs_version = j[1] 
        elif j[0] == '-S':
            snr_simu = j[1]   
        elif j[0] == '-m':
            m_clipping = int(j[1])
        elif j[0] == '-F':
            fap = float(j[1])
        elif j[0] == '-N':
            Number = int(j[1])
        elif j[0] == '-P':
            product_v2 = j[1]               
        elif j[0] == '-Q':
            check_qc = int(j[1])   

print('\n [INFO] This is a test \n ')

for j in  tqdm(range(10000)):
    x = np.random.randn(1000)
    y = np.random.randn(1000)
    z = x*y[:,np.newaxis]

print('\n [INFO] End of the test \n ')