#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 17 10:41:21 2019

@author: cretignier
"""

from __future__ import print_function

import getopt
import glob as glob
import multiprocessing as multicpu
import os
import runpy
import sys
import threading
from colorama import Fore

import numpy as np
import pandas as pd

from Rassine_functions import (
    intersect_all_continuum,
    make_sound,
    matching_diff_continuum,
    preprocess_fits,
    preprocess_match_stellar_frame,
    preprocess_prematch_stellar_frame,
)

"""COMMMENT OF DEVELOPPERS : WE ADMISE THE USER TO USE THE RASSINE_TRIGGER.PY RATHER THAN TO INTERACT DIRECTLY WITH THE MULTIPROCESSED FILE HERE"""

output_dir = 'unspecified'
only_print_end = True
nthreads = 4 
anchor_file = 'unspecified' 
feedback = False  # allow feedback from rassine DO NOT SWITCH ON this button except if you know what you are doing
files_to_reduce = '/Users/cretignier/Documents/HD8651/data/s1d/STACKED/S' # generic name of the spectra to reduce (found later with a glob call)
plot_end = False
plx_mas = 0
instrument = 'HARPS'
process = 'RASSINE' #either PREPROCESS, MATCHING OR RASSINE


#sys arguments bypass the previous ones
if len(sys.argv)>1:
    optlist,args =  getopt.getopt(sys.argv[1:],'s:i:o:a:l:P:n:e:v:d:k:p:w:')
    for j in optlist:
        if j[0] == '-s': #spectrum file
            files_to_reduce = j[1]
        if j[0] == '-o': #output directory
            output_dir = j[1]
        if j[0] == '-l': #anchor file
            anchor_file = j[1]
        if j[0] == '-P': #only print end
            only_print_end = j[1]
        if j[0] == '-n': 
            nthreads = int(j[1])
        if j[0] == '-e': 
            plot_end = j[1]
        if j[0] == '-i': #instrument
            instrument = j[1]
        if j[0] == '-v': #process to run (PREPROCESS, MATCHING, RASSINE)
            process = j[1]     
        if j[0] == '-p': 
            plx_mas = float(j[1])
        if j[0] == '-w': 
            savgol_window = int(float(j[1]))
        if j[0] == '-d': 
            dlambda = j[1]
            if dlambda == 'None':
                dlambda = None
            else:
                dlambda = float(dlambda)
        if j[0] == '-k': #pickle file containing the RV to remove or float number with systemic velocity
            rv = j[1] 
            if len(rv.split('/'))==1:
                rv = float(rv)
            else :
                rv_file = rv
                if rv_file.split('.')[-1]=='csv':
                    rv = pd.read_csv(rv_file)['model']  # RV time-series to remove in kms, (binasry  or known planets) otherwise give the systemic velocity
                    rv = rv[np.array(pd.read_csv(rv_file)['already_processed']==0)]
                elif rv_file.split('.')[-1]=='p':
                    rv = pd.read_pickle(rv_file)['model']
                    rv = rv[np.array(pd.read_csv(rv_file)['already_processed']==0)]
                else:
                    print('Cannot read this file format')

if len(files_to_reduce.split('.csv'))>1:
    print(' [INFO] Table founded')
    table = pd.read_csv(files_to_reduce)
    mask_selected = np.array(table['already_processed']==0)
    table = table.loc[mask_selected]
    rassine_files_to_preprocess = np.sort(table['fileroot'])
    print(' [INFO] Number of new spectra to preprocess : %.0f'%(len(table)))
else:
    print(' [INFO] Table not founded')
    rassine_files_to_preprocess = np.sort(glob.glob(files_to_reduce+'*.fits'))

rassine_files_to_reduce = np.sort(glob.glob(files_to_reduce+'*.p'))

if output_dir=='':
    output_dir = os.path.dirname(rassine_files_to_reduce[0])+'/'

def init(lock):
    global starting
    starting = lock

def run_preprocessing(file_liste):
    starting.acquire() # no other process can get it until it is released
    threading.Timer(6.0, starting.release).start() # release in 6 seconds
    preprocess_fits(file_liste, instrument=instrument, plx_mas=plx_mas, final_sound=False, output_dir=output_dir) 

def run_matching_wrapper(args):
    return preprocess_match_stellar_frame(args[0], args = args[1],final_sound=False) 


def run_rassine(file_liste):
    # Run the driver in this worker process: Python/NumPy/SciPy imports are
    # cached across spectra instead of spawning a new interpreter per file.
    # Preserve the CLI flags and isolate argv for the existing Rassine.py code.
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Rassine.py')
    previous_argv = sys.argv
    try:
        for name in file_liste:
            sys.argv = [script, '-s', str(name), '-o', str(output_dir),
                        '-a', str(feedback), '-P', str(only_print_end),
                        '-e', str(plot_end)]
            if anchor_file not in ('', 'unspecified'):
                sys.argv.extend(['-l', str(anchor_file)])
            runpy.run_path(script, run_name='__main__')
    finally:
        sys.argv = previous_argv

def run_matching_diff(file_liste):
    starting.acquire() # no other process can get it until it is released
    threading.Timer(6.0, starting.release).start() # release in 6 seconds
    matching_diff_continuum(file_liste, sub_dico = 'matching_anchors', master=anchor_file, savgol_window = savgol_window, zero_point=False) 

def run_intersect_continuum(file_liste):
    starting.acquire() # no other process can get it until it is released
    threading.Timer(6.0, starting.release).start() # release in 6 seconds
    intersect_all_continuum(file_liste, add_new=True) 


def main():
    global nthreads
    global dlambda

    if process=='RASSINE':

        print(' Number of files to reduce %.0f'%(len(rassine_files_to_reduce)))

        if not len(rassine_files_to_reduce):
            sys.exit(Fore.RED+' [ERROR] No file found to be reduced'+Fore.RESET)

        if nthreads >= multicpu.cpu_count():
            print(Fore.YELLOW+' [WARNING] Your number of cpu (%s) is smaller than the number your entered (%s), enter a smaller value please'%(multicpu.cpu_count(),nthreads)+Fore.RESET)
        else:
            if len(rassine_files_to_reduce)<nthreads:
                nthreads = len(rassine_files_to_reduce)
                print(Fore.YELLOW+' [WARNING] Less spectra than cpu, cpu reduced to : %s'%(nthreads)+Fore.RESET)
            chunks = [rassine_files_to_reduce[j::nthreads] for j in range(nthreads)]
            for n,c in enumerate(chunks):
                print(' Chunks to be processed in rassine multiprocessed (CPU=%.0f):'%(n))
                print(pd.DataFrame(c))
            if nthreads == 1:
                run_rassine(chunks[0])
            else:
                with multicpu.Pool(processes=nthreads) as pool:
                    pool.map(run_rassine, chunks)
            print('[INFO] Number of core = %.0f'%(nthreads))

        make_sound('Racine Multiprocessing has finished')


    elif process=='INTERSECT':

        print(' Number of files to reduce %.0f'%(len(rassine_files_to_reduce)))

        if not len(rassine_files_to_reduce):
            sys.exit(Fore.RED+' [ERROR] No file found to be intersected'+Fore.RESET)

        if nthreads >= multicpu.cpu_count():
            print(Fore.YELLOW+' [WARNING] Your number of cpu (%s) is smaller than the number your entered (%s), enter a smaller value please'%(multicpu.cpu_count(),nthreads)+Fore.RESET)
        else:
            if len(rassine_files_to_reduce)<nthreads:
                nthreads = len(rassine_files_to_reduce)
                print(Fore.YELLOW+' [WARNING] Less spectra than cpu, cpu reduced to : %s'%(nthreads)+Fore.RESET)
            chunks = [rassine_files_to_reduce[j::nthreads] for j in range(nthreads)]
            with multicpu.Pool(processes=nthreads, initializer=init, initargs=(multicpu.Lock(),)) as pool:
                pool.map(run_intersect_continuum, chunks)
            print('[INFO] Number of core = %.0f'%(nthreads))

        make_sound('Racine Multiprocessing has finished')



    elif process=='SAVGOL':

        print(' Number of files to reduce %.0f'%(len(rassine_files_to_reduce)))

        if not len(rassine_files_to_reduce):
            sys.exit(Fore.RED+' [ERROR] No file found to be savgol scaled'+Fore.RESET)

        if nthreads >= multicpu.cpu_count():
            print(Fore.YELLOW+' [WARNING] Your number of cpu (%s) is smaller than the number your entered (%s), enter a smaller value please'%(multicpu.cpu_count(),nthreads)+Fore.RESET)
        else:
            if len(rassine_files_to_reduce)<nthreads:
                nthreads = len(rassine_files_to_reduce)
                print(Fore.YELLOW+' [WARNING] Less spectra than cpu, cpu reduced to : %s'%(nthreads)+Fore.RESET)
            chunks = [rassine_files_to_reduce[j::nthreads] for j in range(nthreads)]
            with multicpu.Pool(processes=nthreads, initializer=init, initargs=(multicpu.Lock(),)) as pool:
                pool.map(run_matching_diff, chunks)
            print('[INFO] Number of core = %.0f'%(nthreads))

        make_sound('Racine Multiprocessing has finished')



    elif process=='PREPROCESS':

        print(' Number of files to preprocess %.0f'%(len(rassine_files_to_preprocess)))

        if not len(rassine_files_to_preprocess):
            sys.exit(Fore.RED+' [ERROR] No file found to be preprocessed')

        if nthreads >= multicpu.cpu_count():
            print(Fore.YELLOW+' [WARNING] Your number of cpu (%s) is smaller than the number your entered (%s), enter a smaller value please'%(multicpu.cpu_count(),nthreads)+Fore.RESET)
        else:
            if len(rassine_files_to_preprocess)<nthreads:
                nthreads = len(rassine_files_to_preprocess)
                print(Fore.YELLOW+' [WARNING] Less spectra than cpu, cpu reduced to : %s'%(nthreads)+Fore.RESET)
            chunks = np.array_split(rassine_files_to_preprocess, nthreads)
            with multicpu.Pool(processes=nthreads,initializer=init, initargs=(multicpu.Lock(),)) as pool:
                pool.map(run_preprocessing, chunks)
            print('[INFO] Number of core = %.0f'%(nthreads))

        make_sound('Preprocessing in multiprocessed has finished')


    elif process=='MATCHING':

        print(' Number of files to match %.0f'%(len(rassine_files_to_reduce)))

        wave_min = None ; wave_max = None ; holes = None ; rv_mean = None ; stc_grid=None

        if not len(rassine_files_to_reduce):
            sys.exit(Fore.RED+' [ERROR] No file found to be match'+Fore.RESET)

        master_file = rassine_files_to_reduce[0].split('PREPROCESSED/')[0]+'MASTER/RASSINE_Master_spectrum*.p'
        master_file = glob.glob(master_file)
        if len(master_file):
            master_file = pd.read_pickle(master_file[0])
            params = master_file['parameters']
            wave_min_k = np.round(params['wave_min'],4)
            wave_max_k = np.round(params['wave_max'],4)
            dlambda = np.round(params['dwave'],4)
            hole_left = np.round(params['hole_left'],4)
            hole_right = np.round(params['hole_right'],4)
            holes = [hole_left,hole_right]
            stc_grid = master_file['wave']
            rv_mean = params['RV_sys']
        else:
            wave_min_k = None
            wave_max_k = None

        if nthreads >= multicpu.cpu_count():
            print(Fore.YELLOW+' [WARNING] Your number of cpu (%s) is smaller than the number your entered (%s), enter a smaller value please'%(multicpu.cpu_count(),nthreads)+Fore.RESET)
        else:
            args = preprocess_prematch_stellar_frame(rassine_files_to_reduce, dlambda=dlambda, rv=rv, wave_min_k=wave_min_k, wave_max_k=wave_max_k, holes=holes, rv_mean=rv_mean, stc_grid=stc_grid)
            if len(rassine_files_to_reduce)<nthreads:
                nthreads = len(rassine_files_to_reduce)
                print(Fore.YELLOW+' [WARNING] Less spectra than cpu, cpu reduced to : %s'%(nthreads)+Fore.RESET)
        
            split = np.array_split(np.arange(len(rassine_files_to_reduce)), nthreads)
        
            chunks = [(rassine_files_to_reduce[split[j]],(args[0],args[1],args[2],args[3],args[4],args[5],args[6][split[j]],args[7][split[j]],args[8][split[j]],args[9][split[j]],args[10][split[j]],args[11][split[j]],args[12])) for j in range(nthreads)]
        
            with multicpu.Pool(processes=nthreads) as pool:
                pool.map(run_matching_wrapper, chunks)
            print('[INFO] Number of core = %.0f'%(nthreads))
    
        make_sound('Matching in multiprocessed has finished')


if __name__ == "__main__":
    multicpu.freeze_support()
    main()
