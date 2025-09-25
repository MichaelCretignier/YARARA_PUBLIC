#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct  4 09:49:09 2021

@author: cretignier
"""

import getopt
import glob as glob
import os
import pickle
import sys
import time

import matplotlib.pylab as plt
import numpy as np
import pandas as pd

import my_classes as myc
import my_functions as myf
import my_rassine_tools as myr

star = 'HD10700'
ins = 'HARPS03'
p_tol = 10 #tolerance of relative difference between periods

if len(sys.argv)>1:
    optlist,args =  getopt.getopt(sys.argv[1:],'s:i:')
    for j in optlist:
        if j[0] == '-s':
            star = j[1]
        elif j[0] == '-i':
            ins = j[1]    
            

cwd = os.getcwd()
root = '/'.join(cwd.split('/')[:-1])
directory_yarara = root+'/Yarara/'            
directory_to_dace = directory_yarara + star + '/data/s1d/spectroDownload'
directory_rassine = '/'.join(directory_to_dace.split('/')[0:-1])+'/'+ins
directory_reduced_rassine = directory_rassine + '/STACKED/'
directory_workspace = directory_rassine + '/WORKSPACE/'
directory_kep = directory_rassine + '/KEPLERIAN/'

ins_name = ins.split('_')[0].lower()

if star=='SOAP':
    ins_name='soap'

cascade = {'HARPS03':[30,38],
           'HARPS15':[30,38],
           'HARPN':[30,38],
           'SOAP':[21,28]
           }[ins_name.upper()]


myf.launch_os('rm '+directory_kep+'Vectors_keplerian_fitted*.p')
myf.launch_os('rm -rf '+directory_kep+'iter*')
print('\n [INFO] Planet fitted reset ! \n')

# ==============================================================================================
# Add the 1st planets iterations using signals in V2 (L1 perio) without QC
# Add the 2nd planets iterations using signals in V2 (GLS perio) with QC
# ==============================================================================================

# =============================================================================
# first iteration without planet fitted
# =============================================================================

myf.launch_os('python trigger_yarara_%s.py -f 1 -F 0.1 -b %.0f -e %.0f -i %s -s %s'%(ins_name, 50, 50, ins, star))
myf.launch_os('python trigger_yarara_%s.py -f 1 -F 0.1 -b %.0f -e %.0f -i %s -s %s'%(ins_name, cascade[1]-1, cascade[1], ins, star))
plt.close('all')

myf.launch_os('rm '+directory_kep+'Vectors_keplerian_fitted_1.p')
myf.launch_os('rm '+directory_kep+'Vectors_keplerian_fitted_2.p')

myf.touch_dir(directory_kep+'/iter0')
all_files = glob.glob(directory_kep+'/*.*')
for f in all_files:
    f2 = f.split('.')
    f2[-2] = f2[-2]+'_iter0'
    f3 = '.'.join(f2)
    f3 = f3.replace('/KEPLERIAN/','/KEPLERIAN/iter0/')
    os.system('cp '+f+' '+f3)

myf.launch_os('python trigger_yarara_%s.py -f 1 -F 0.1 -b %.0f -e %.0f -i %s -s %s'%(ins_name, 49, 49, ins, star))
myf.launch_os('python trigger_yarara_%s.py -f 0 -F 0.1 -b %.0f -e %.0f -i %s -s %s'%(ins_name, 50, 50, ins, star))
myf.launch_os('python trigger_yarara_%s.py -f 1 -F 0.1 -b %.0f -e %.0f -i %s -s %s'%(ins_name, cascade[1]-1, cascade[1], ins, star))
  
myf.touch_dir(directory_kep+'iter1') 
all_files = glob.glob(directory_kep+'*.*')
for f in all_files:
    f2 = f.split('.')
    f2[-2] = f2[-2]+'_iter1'
    f3 = '.'.join(f2)
    f3 = f3.replace('/KEPLERIAN/','/KEPLERIAN/iter1/')
    
    os.system('cp '+f+' '+f3)

# =============================================================================
# Iteration planet V2 fitted
# =============================================================================

print('\n [INFO] Iteration V2 launched ! \n')

myf.launch_os('python trigger_yarara_%s.py -f 1 -F 1 -b %.0f -e %.0f -i %s -s %s'%(ins_name, cascade[1]-2, cascade[1], ins, star))
plt.close('all')

myf.touch_dir(directory_kep+'iter2')
all_files = glob.glob(directory_kep+'*.*')
for f in all_files:
    f2 = f.split('.')
    f2[-2] = f2[-2]+'_iter2'
    f3 = '.'.join(f2)
    f3 = f3.replace('/KEPLERIAN/','/KEPLERIAN/iter2/')
    
    os.system('cp '+f+' '+f3)  

myf.launch_os('python trigger_yarara_%s.py -b %.0f -e %.0f -i %s -s %s'%(ins_name, cascade[1]+1, cascade[1]+1, ins, star))
