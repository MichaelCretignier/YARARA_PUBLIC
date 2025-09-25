import os

import Boo_classes as byc
import Boo_functions as byf
import Boo_ghost_analysis as Boo_process
import Boo_import_data as Boo_imp
import Boo_plot as Boo_plot
import Boo_science as Boo_sci
import matplotlib.pylab as plt
import numpy as np
import pandas as pd

import_data = True
process_data = True
extract_index = True

def import_data(instrument, output_dir, table, rv_sys, bin_length, drs, force=False):

    byf.print_ram(step='import_data')

    extraction = {
        'HARPN':['Y:50-200_X:500-1500','Y:130-260_X:2100-3750'],
        'HARPS03':['Y:115-300_X:0-2650','Y:220-370_X:2000-3750'],
        'HARPS15':['Y:115-300_X:0-2650','Y:220-370_X:2000-3750']}[instrument]
    
    wave_orders = {
        'HARPN':[1,2,3],
        'HARPS03':[5,6,7],
        'HARPS15':[5,6,7],        
        }[instrument]
    
    if (os.path.exists(output_dir+'raw_ghost.p'))&(not bool(force)):
        print(' [INFO] Products already found and will be read')
    else:
        Boo_imp.import_rawfrm(
            output_dir=output_dir,
            table=table,
            instrument=instrument,
            drs=drs,
            rv_sys=rv_sys,
            bin_length=bin_length,
            extraction=extraction,
            wave_orders=wave_orders)

def process_data(output_dir, instrument, force=False, extraction_hw=250):
    byf.print_ram(step='process_data')

    if (os.path.exists(output_dir+'Extracted_data.p'))&(not bool(force)):
        print(' [INFO] Products already found and will be read')
    else:
        Boo_process.process_raw(output_dir,instrument,extraction_hw=extraction_hw)

def extract_mindex(output_dir, teff, vel_factor=1.0):
    byf.print_ram(step='extracte_mindex')
    if vel_factor=='auto':
        v_grid = np.array([0.75, 0.875, 1.0, 1.125, 1.25])
        chi = []
        for v in v_grid:
            Boo_sci.extract_index(output_dir, teff, vel_factor=v)
            chi2 = pd.read_pickle(output_dir+'Mindex_summary.p')['S2D']['Chi2_res']
            chi2 = np.median(chi2,axis=1)
            chi.append(chi2)
        chi = np.array(chi)
        vel_factor = []
        print('\n [INFO] Optimization of the velocity parameter concluded.\n')
        for c in chi.T:
            calib = byc.tableXY(v_grid,c,0*c)
            calib.interpolate(new_grid=100,method='cubic')
            vel_factor.append(calib.x[np.argmin(calib.y)])
            print(' [AUTO] Optimal velocity parameter = %.2f'%(vel_factor[-1]))
        vel_factor = np.array(vel_factor)
        plt.close('Final_plot')

    Boo_sci.extract_index(output_dir, teff, vel_factor=vel_factor)

def plot_data(output_dir, fig_ca2=True, fig_science=True):
    byf.print_ram(step='plot_data')
    Boo_plot.plot_results(output_dir, fig_ca2 = fig_ca2, fig_science = fig_science)
    Boo_plot.plot_gif(output_dir)

def plot_detector(output_dir):
    Boo_plot.plot_detector(output_dir)

def plot_mindex(output_dir):
    byf.print_ram(step='plot_mindex')
    Boo_plot.plot_Mindex(output_dir)
    Boo_plot.plot_gif(output_dir)

def produce_gif(output_dir):
    Boo_plot.plot_gif(output_dir)