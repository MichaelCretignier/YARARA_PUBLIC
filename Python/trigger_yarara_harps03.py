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

import my_classes as myc
import my_functions as myf
import my_rassine_tools as myr
import my_variables as myv

# =============================================================================
# TABLE
# =============================================================================
#
# stage, time_step = -2 (preprocessing importation from dace)
# stage, time_step = -1 (launch trigger RASSINE)
# stage, time_step = 0  (postprocessing)
# stage, time_step = 1 (basic operation and statistics)
# stage, time_step = 2 (cosmics correction) -------------------- BEGIN OF THE FLUX DOMAIN
# stage, time_step = 3 (fourier correction)
# stage, time_step = 4 (telluric water correction)
# stage, time_step = 5 (telluric oxygen correction)
# stage, time_step = 6 (telluric pca correction)
# stage, time_step = 7 (ccf moment/activity correction)
# stage, time_step = 8 (frog correction ghost A)
# stage, time_step = 9 (correction stitching)
# stage, time_step = 10 (frog correction ghost B)
# stage, time_step = 11 (TH contam)
# stage, time_step = 12 (correct continuum)
# stage, time_step = 13 (correct mad)
# stage, time_step = 14 (atmospheric parameters)
# stage, time_step = 15 (correct brute)
# stage, time_step = 16 (run kitcat)
# stage, time_step = 17 (atmospheric parameters 2)
# stage, time_step = 18 (activity proxy)
# stage, time_step = 19 (correction profile)
# stage, time_step = 20 (compute all ccf)
# stage, time_step = 21 (all map)
# stage, time_step = 22 (compute lbl)
# stage, time_step = 23 (compute dbd)
# stage, time_step = 23 (compute aba)
# stage, time_step = 24 (compute bt)
# stage, time_step = 25 (compute wbw)
# stage, time_step = 26 (1 year line rejection)
# stage, time_step = 27 (final graphic summary) ---------------- BEGIN OF THE TIME DOMAIN
# stage, time_step = 28 (activity proxy)
# stage, time_step = 29 (SHELL correction)
# stage, time_step = 30 (COLOR LBL PCA correction)
# stage, time_step = 31 (LBL PCA correction)
# stage, time_step = 32 (BIS correction)
# stage, time_step = 33 (General Analysis)
# stage, time_step = 34 (l1 periodogram)
# stage, time_step = 35 (hierarchical periodogram)
# stage, time_step = 36 (light the directory)
# stage, time_step = 37 (yarara qc file creation)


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

star = 'HD20794'
ins = 'HARPS03'
input_product = 's1d'

stage = 1000          #begin at 1 when data are already processed 
stage_break = 28    #break included
cascade = True
close_figure = True
planet_activated = False
rassine_full_auto = 0
bin_length = 1
fast = False
reference = None
verbose=2
prefit_planet = False
drs_version = '3.5'
sub_dico_to_analyse = 'matching_diff'
snr_simu = 0
m_clipping = 3
fap = 1 #FAP in percent
Number = 0
product_v2 = 's1d'
check_qc = 1
text_param = ''

if len(sys.argv)>1:
    optlist,args =  getopt.getopt(sys.argv[1:],'s:i:b:e:c:p:a:l:r:f:d:v:k:D:S:m:F:N:P:Q:T:')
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
        elif j[0]=='T':
            text_param = str(j[1])

ins = ins+'_'+drs_version

cwd = os.getcwd()
root = '/'.join(cwd.split('/')[:-1])
directory_yarara = root+'/Yarara/'    
directory_to_dace = directory_yarara + star + '/data/'+input_product+'/spectroDownload'
directory_rassine = '/'.join(directory_to_dace.split('/')[0:-1])+'/'+ins
directory_reduced_rassine = directory_rassine + '/STACKED/'
directory_workspace = directory_rassine + '/WORKSPACE/'

stage_init = stage
filename_time = directory_rassine + '/REDUCTION_INFO/Time_informations_reduction_yarara_%.0f_%.0f_%s.csv'%(stage_init,stage_break,timestamp_reduction)
myf.touch_dir(directory_rassine + '/REDUCTION_INFO')

if reference=='median':
    reference = None

if len(drs_version.split('.'))>2:
    drs_version = 'new'
else:
    drs_version = 'old'

# =============================================================================
# BEGINNING OF THE TRIGGER
# =============================================================================

myr.print_iter(verbose)

obs_loc = astrocoord.EarthLocation(lat=-29.260972*u.deg, lon=-70.731694*u.deg, height=2400) #HARPN

instrument = ins#[0:5]

def monitor_ram(stage=0):
    snapshot = tracemalloc.take_snapshot()
    top_stats.append(snapshot.statistics('traceback'))
    mem = tracemalloc.get_traced_memory()
    memory_history.append([stage]+[i/1e9 for i in mem]+[psutil.virtual_memory().percent])
    print(Fore.CYAN + '\n [INFO] RAM [Gb] allocated now and peak value : ',memory_history[-1],Fore.RESET+'')
    tracemalloc.clear_traces()

def break_func(stage, step, time_step, offset=0, jump=None, save=True):

    #monitoring memory

    monitor_ram(stage=stage)
    myf.print_ram(step=stage)

    now = time.time()
    time_step[step] = now 

    table_time = pd.DataFrame(time_step.values(),index=time_step.keys(),columns=['time_abs'])
    dt = np.hstack([0,np.diff(table_time['time_abs'])])
    table_time['time_step_min'] = dt
    table_time['frac_time']=100*table_time['time_step_min']/np.sum(table_time['time_step_min'])
    table_time['time_step_min'] /= 60 #convert in minutes
    table_time['stage'] = np.array(memory_history)[:,0]
    table_time['RAM_gb'] = np.array(memory_history)[:,1]
    table_time['RAM_gb_peak'] = np.array(memory_history)[:,2]
    table_time['RAM_filled'] = np.array(memory_history)[:,3]

    table_time[['time_step_min','frac_time','RAM_gb','RAM_gb_peak']] = np.round(table_time[['time_step_min','frac_time','RAM_gb','RAM_gb_peak']],2)

    if save:
        table_time.to_csv(filename_time)

    if stage>=stage_break:
        return 1e6, time_step
    else:
        if cascade:
            if jump is None:
                return stage + 1 + offset, time_step
            else:
                return jump, time_step
        else:
            return stage, time_step


if stage==-1:
    
    # =============================================================================
    # RUN RASSINE TRIGGER
    # =============================================================================
    
    dace_table = pd.read_csv(directory_workspace.replace('WORKSPACE','DACE_TABLE')+'Dace_extracted_table.csv')
    if np.sum(dace_table['already_processed']==0):
        myr.reset_yarara(star, instrument)
        myf.launch_os('python Rassine_trigger.py -s %s -i %s -a %s -b %s -d %s -l 0.01 -o %s'%(star, [instrument[0:5],'ESPRESSO'][drs_version!='old'], str(rassine_full_auto), str(bin_length), ins, directory_rassine+'/'))
    else:
        print(' [INFO] All the files are already processed.')

    reduced_files = glob.glob(directory_reduced_rassine+'RASSINE*.p')

    if len(reduced_files):   
        myf.touch_dir(directory_workspace)
        for k in reduced_files:
            os.system('cp '+k+' '+directory_workspace)              

    os.system('rm -rf '+directory_reduced_rassine)
    myr.venting_params(star, instrument)

    stage, time_step = break_func(stage, 'rassine', time_step, save=False)

# =============================================================================
# RUN YARARA
# =============================================================================

try:
    sts = myr.spec_time_series(directory_workspace)
    sts.planet = bool(len(directory_workspace.split('_planet'))>1)
    sts.instrument = ins
    sts.debug_mode = debug_mode
    
    print('------------------------\n STAR LOADED : %s \n------------------------'%(sts.starname))

    if fast:
        print('\n [INFO] %s analysis %s %s reference spectrum launched...\n'%(['Fast','Super fast'][fast-1],ins,['with','without'][int(reference is None)]))
        print(' [INFO] Product used for the YV2 branch : %s'%(product_v2))
    else:
        print('\n [INFO] Complete analysis %s %s reference spectrum launched...\n'%(ins,['with','without'][int(reference is None)]))

    sts.yarara_analyse_summary()
    bin_length = sts.yarara_get_bin_length()
    p_min = sts.pmin_periodogram

    if sts.starname=='HD128621':
        products=['s1d']
    else:
        products=['s1d','e2ds']
    
    products=['s1d']

except:
    print('\n [ERROR] No files found for star : %s and instrument : %s'%(star,instrument))
    if stage>=0:
        stage = 9999


# =============================================================================
# LOAD DATA IN YARARA
# =============================================================================

if stage==0:
    #sts.yarara_inject_planet()
    sts.yarara_homogeneous_reduction()
    sts.import_raw()
    sts.copy_spectrum()
    sts.yarara_analyse_summary()
    sts.yarara_simbad_query()
    sts.yarara_simbad_check_coordinates(update=False)
    sts.yarara_db_query()
    sts.yarara_obs_info(kw=['instrument',[ins]])
    sts.yarara_galactic_coordinates()
    plt.close()

    sts.flux_error(ron=11)
    sts.continuum_error()
    
    sts.yarara_exploding_pickle()

    bin_length = sts.yarara_get_bin_length()
    sts.import_dace_table_rv(bin_length=bin_length,dbin=0)
    sts.import_table()
    sts.yarara_flux_density()

    sts.yarara_check_rv_sys()
    sts.yarara_check_fwhm()
    plt.close('all')
    
    harps_mask = sts.yarara_ccf(mask=sts.mask_harps, ccf_oversampling=1, plot=True, save=True, rv_range=None) 
    sts.yarara_master_ccf('matching_diff',name_ext='_mask_HARPS')
    sts.supress_weird_ccf(sub_dico='matching_diff', supress=True)

    sts.yarara_correct_secular_acc(update_rv=True)    
    sts.import_dace_rhk(bin_length=bin_length)

    magicat = pd.read_pickle(root+'/Python/MASK_CCF/Magicat.p')
    yv0 = sts.yarara_ccf(mask=magicat, ccf_oversampling=1, plot=True, save=True, rv_range=None, check_snr_line=False) 
    sts.yarara_master_ccf('matching_diff',name_ext='_mask_MAGICAT')

    rv_sys = sts.star_info['Rv_sys']['YARARA']*1000
    model_prefitted = np.array(sts.table['rv_shift'])*1000
    yv0['rv'].y += model_prefitted + rv_sys
    yv0['rv'].export_to_dace(sts.dir_root+'KEPLERIAN/'+sts.starname+'_magicat_timeseries.rdb',species=['HARPS03']*len(sts.table))
    #sts.export_to_dace(yv0['rv'],ext='_magicat',ccf_dico='matching_diff')  
    harps_mask = sts.yarara_ccf(sub_dico='matching_diff', mask=sts.mask_harps, ccf_oversampling=1, plot=True, save=True, rv_range=None) 
    sts.yarara_statistic(sub_dico='matching_diff',ext_num='X',rv_label='YV0',ccf_mask='CCF_'+sts.mask_harps,match_drs_ylim=False)
    harps_mask['rv'].rms_w()
    sts.yarara_star_info(RV_rms=['RV0',np.round(harps_mask['rv'].rms,2)])

    snr = myc.tableXY(sts.table.jdb,sts.table.snr)
    snr.y = 1/np.sqrt(1/650**2+1/snr.y**2)
    sts.yarara_obs_info(kw=['SNR_computed',snr.y])
    
    sts.supress_weird_snr(ext='0')

    sts.scale_cmap()

    sts.yarara_supress_doubtful_spectra(supress=False)

    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'preprocessing', time_step)
        
if stage==1:
    #STATISTICS
    
    sts.yarara_add_step_dico('matching_diff',0,sub_dico_used='matching_anchors') #sts.yarara_add_step_dico('matching_brute',0,chain=True)
    
    #COLOR TEMPLATE
    print('\n Compute bolometric constant')
    sts.yarara_flux_constant()
    sts.yarara_color_template()
    
    sts.yarara_map_1d_to_2d(instrument = ins)

    #ERROR BARS ON FLUX AND CONTINUUM
    print('\n Add flux errors')
    sts.yarara_non_zero_flux()
    sts.flux_error(ron=11)
    sts.continuum_error()

    #BERV SUMMARY
    sts.yarara_berv_summary(sub_dico='matching_diff', continuum='linear', dbin_berv = 3, nb_plot=2)
    
    #table
    if sum(sts.table.jdb>53340):
        sts.supress_time_spectra(jdb_min=0,jdb_max=53340,supress=False,comment_line='PSF_instability')
    sts.import_table()

    #ACTIVITY
    print('\n Compute activity proxy')
    sts.yarara_activity_index(sub_dico='matching_diff', continuum = 'linear')
    sts.yarara_iron_lines(reference='snr')
    sts.yarara_atmos_xgb_spectroscopy()
    
    print('\n Make SNR statistics figure')
    sts.snr_statistic()
    print('\n Make DRS RV summary figure')
    sts.dace_statistic()
    sts.yarara_binning_statistic()
    sts.yarara_compute_magnitude()
    sts.yarara_gaia_query()

    sts.yarara_transit_def(period=100000,T0=0,duration=0.0001,auto=True)

    print('\n Crop spectra') 
    sts.yarara_get_first_wave()
    sts.yarara_cut_spectrum(wave_min=3805,wave_max=6865.00)

    sts.yarara_get_seasons(Plot=True,airmass_max=1.5)

    if close_figure:
        plt.close('all')

    #sts.yarara_plot_rcorr_dace(bin_length=bin_length, detrend=2)

    sts.yarara_exploding_pickle()

    #CORRECT MAD
    output = sts.yarara_ccf(mask=sts.mask_harps, ccf_oversampling=1, plot=True, save=True, rv_range=None)     
    sts.yarara_correct_mad(sub_dico = 'matching_diff',
                           continuum = 'linear',
                           k_sigma = 2,
                           k_mad = 2,
                           n_iter = 1,
                           rv_shift=output['rv'].y,
                           rejection_lim=10,
                           ext='0')

    spectrum_removed = (sts.counter_mad_removed>10)
    sts.supress_time_spectra(liste=spectrum_removed,comment_line='matching_mad_rejection_iter0')

    sts.yarara_median_master(sub_dico = 'matching_diff', 
                        continuum = 'linear',
                        method = 'mean', #if smt else than max, the classical weighted average of v1.0
                        approx_telluric=False)
    

    sts.import_closest_sp()
    sts.yarara_ID_card()

    os.system('touch '+root+'/Yarara/'+star+'/data/s1d/YARARA_LOGS/'+ins+'/rassine_finished.txt')
    print(' [INFO] RASSINE and initialization correctly up to the end !\n')

    stage, time_step = break_func(stage, 'statistics', time_step)
     
# =============================================================================
# COSMICS
# =============================================================================

if stage==2:
    sts.yarara_add_versioning()
    sts.pickle_corrupted()
    sts.keplerian_push_candidates()
    sts.check_flag()
    
    #CORRECT COSMICS
        
    sts.yarara_correct_cosmics(sub_dico = 'matching_diff', 
                               continuum = 'linear', 
                               k_sigma = 5,
                               cluster_max = 1)

    if reference is None:        
        sts.yarara_approximate_telluric(sub_dico='matching_cosmics',model='empirical')

        #MEDIAN MASTER
        sts.yarara_median_master(sub_dico = 'matching_cosmics', 
                         continuum = 'linear', method = 'median',
                         approx_telluric=True,
                         jdb_range=[54194,55037,0])

        sts.yarara_approximate_telluric(sub_dico='matching_cosmics',model='empirical',reference_ratio='master')

        sts.yarara_telluric(sub_dico = 'matching_cosmics', 
                            continuum = 'linear',
                            reference='norm',
                            ratio=True)
        
        sts.yarara_master_ccf(sub_dico='matching_cosmics',name_ext='_telluric',rvs = np.array(sts.table['berv'])*1000)

        sts.yarara_median_master(sub_dico = 'matching_cosmics', 
                                 continuum = 'linear',
                                 method = 'mean', #if smt else than max, the classical weighted average of v1.0
                                 approx_telluric=True,
                                 jdb_range=[54194,55037,0])

    sts.yarara_temperature_variation(plot = True, sub_dico = 'matching_cosmics')
    sts.yarara_iron_lines()
    sts.yarara_atmos_xgb_spectroscopy()
    sts.yarara_starinfo_database(starname=sts.starname)
    sts.yarara_stellar_atmos(sub_dico='matching_diff', reference='master', continuum='linear') #sub_dico only for errorbars
    sts.yarara_atmos_comparative()

    sts.yarara_correct_continuum_absorption(model=None, T=None, g=None)
    sts.yarara_ca2_cleaned2(sub_dico='matching_cosmics')
    sts.yarara_activity_mhk(sub_dico='matching_cosmics',fit_model='amp')
    mag = sts.yarara_finch(proxy_name='MHK_cleaned2',load_archive = 'proxy_mhk',trend_degree=0,automatic_fit=False,offset_instrument='no!',predict='today')

    sts.yarara_activity_rv_std(code='ARVE')

    sts.yarara_ID_card()

    v = sts.import_ccf_timeseries('CCF_'+sts.mask_harps,'matching_diff','rv')
    sts.keplerian_get_component()
    v.y += sts.keplerian_full.y
    sts.export_to_dace(v,ext='_v0_ccf',ccf_dico='matching_diff')

    v = sts.import_dace_sts()
    sts.keplerian_get_component()
    v.y += sts.keplerian_full.y
    sts.export_to_dace(v,ext='_drs',ccf_dico='matching_diff')

    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'matching_cosmics', time_step)
    
# =============================================================================
# FOURIER
# =============================================================================
    
if stage==3:
    #CORRECT INTERFERENCE PATTERN
    sb = 'matching_cosmics'
    
    if reference is None:       
        #MEDIAN MASTER
        sts.yarara_telluric(sub_dico = sb, 
                    continuum = 'linear',
                    reference='norm',
                    ratio=True,
                    normalisation='left')   

        
        sts.yarara_median_master(sub_dico = sb, 
                                 continuum = 'linear',
                                 method = 'mean', #if smt else than max, the classical weighted average of v1.0
                                 approx_telluric=True,
                                 jdb_range=[54194,55037,0])
    
    
    #CORRECT PATTERN IN FOURIER SPACE
    sts.yarara_correct_pattern(sub_dico = sb, 
                               continuum = 'linear', 
                               reference = 'master', 
                               correct_blue = True, 
                               correct_red = True,
                               approx_telluric=True,
                               jdb_range=[54194,55037],
                               width_range=[1.3,1.7])
    
    if close_figure:
        plt.close('all')
                    
    stage, time_step = break_func(stage, 'matching_fourier', time_step)

# =============================================================================
# TELLURIC WATER
# =============================================================================

if stage==4:
    #CORRECT TELLURIC WATER
    file_test = sts.import_spectrum()
    
    sb = sts.import_dico_root('matching_fourier')  

    #TELLURIC FOR MEDIAN MASTER

    if reference is None:
        #MEDIAN MASTER FOR TELLURIC CORRECTION
        sts.yarara_median_master(sub_dico = sb, 
                                 continuum = 'linear',
                                 method = 'mean', #if smt else than max, the classical weighted average of v1.0
                                 approx_telluric=True)

    sts.yarara_telluric(sub_dico = sb, 
                        mask='telluric',
                        continuum = 'linear',
                        reference='norm',
                        ratio=True,
                        normalisation='left')   


    if reference is None:
        #MEDIAN MASTER FOR TELLURIC CORRECTION
        sts.yarara_median_master(sub_dico = sb, 
                                 continuum = 'linear',
                                 method = 'mean', #if smt else than max, the classical weighted average of v1.0
                                 approx_telluric=True)


    sts.yarara_telluric(sub_dico = sb, 
                        mask='h2o',
                        continuum = 'linear',
                        reference='norm',
                        ratio=True,
                        normalisation='left')   
    
    
    #CORRECT WATER TELLURIC WITH CCF
    sts.yarara_correct_telluric_proxy(sub_dico = sb,
                                      sub_dico_output='telluric',
                                      reference = 'master',
                                      proxies_corr = ['h2o_depth','h2o_fwhm'], 
                                      wave_min_correction = 4400,
                                      min_r_corr = 0.4,
                                      sigma_ext=2)

    if close_figure:
        plt.close('all')
        
    stage, time_step = break_func(stage, 'matching_telluric', time_step)


# =============================================================================
# TELLURIC OXYGEN
# =============================================================================

if stage==5:
    #CORRECT OXYGEN WATER
    file_test = sts.import_spectrum()
    
    sb = sts.import_dico_root('matching_fourier')  

    if reference is None:
        #MEDIAN MASTER FOR TELLURIC CORRECTION
        sts.yarara_median_master(sub_dico = sb, 
                                 continuum = 'linear',
                                 method = 'median', #if smt else than max, the classical weighted average of v1.0
                                 approx_telluric=True)

    #TELLURIC FOR MEDIAN MASTER
    sts.yarara_telluric(sub_dico = sb, 
                        mask='o2',
                        continuum = 'linear',
                        reference='norm',
                        ratio=True,
                        normalisation='left')   

    
    #CORRECT WATER TELLURIC WITH CCF
    sts.yarara_correct_telluric_proxy(sub_dico = 'matching_telluric',
                                      sub_dico_output='oxygen',
                                      reference = 'master',
                                      proxies_corr = ['h2o_depth','h2o_fwhm','o2_depth','o2_fwhm'], 
                                      wave_min_correction = 4400,
                                      min_r_corr = 0.4,
                                      sigma_ext=2)

    sts.yarara_correct_oxygen(sub_dico = 'matching_oxygen', 
                               oxygene_bands = [[5787,5835]], 
                               reference = 'master', 
                               continuum = 'linear')
    
    sts.yarara_atmos_condition()
    sts.import_fits_header(kw=['AIRM START','AMBI FWHM START'],new_kw_name=['airmass','seeing'])

    if close_figure:
        plt.close('all')
        
    stage, time_step = break_func(stage, 'matching_oxygen', time_step)

# =============================================================================
# TELLURIC PCA
# =============================================================================

if stage==6:
    #CORRECT TELLURIC WITH PCA    
    sb = sts.import_dico_root('matching_fourier')  
    
    if reference is None:
        sts.yarara_median_master(sub_dico = 'matching_oxygen', 
                                 continuum = 'linear',
                                 method = 'mean' #if smt else than max, the classical weighted average of v1.0
                                 )
        
    sts.yarara_correct_telluric_gradient(sub_dico_detection = sb,
                                         sub_dico_correction = 'matching_oxygen', 
                                         inst_resolution = 110000, 
                                         continuum = 'linear',
                                         reference = 'master',
                                         equal_weight = True,
                                         wave_min_correction = 4400,
                                         calib_std = 1e-3,
                                         nb_pca_comp_kept = None,
                                         nb_pca_max_kept = 3)   

    sts.yarara_telluric(sub_dico = 'matching_pca', 
                        continuum = 'linear',
                        reference='norm',
                        ratio=True, ext_image_name='telluric_corrected')

    sts.yarara_master_ccf(sub_dico='matching_pca',name_ext='_telluric', rvs = np.array(sts.table['berv'])*1000)

    del sts.all_ccf_saved['matching_pca']

    sts.yarara_telluric(sub_dico = 'matching_cosmics', 
                        continuum = 'linear',
                        reference='norm',
                        ratio=True, ext_image_name='telluric')
    
    sts.yarara_master_ccf(sub_dico='matching_cosmics',name_ext='_telluric', rvs = np.array(sts.table['berv'])*1000)

    del sts.all_ccf_saved['matching_cosmics']

    if close_figure:
        plt.close('all')
        
    stage, time_step = break_func(stage, 'matching_pca', time_step)

# =============================================================================
# CCF MOMENTS
# =============================================================================   

ref = ['master','median'][reference is None]

# =============================================================================
# CCF MOMENTS
# =============================================================================

if stage==7:

    #CORRECT ACTIVITY WITH PROXIES + CCF MOMENT
    print('\n Compute activity proxy')
    sts.yarara_iron_lines()
    sts.yarara_atmos_xgb_spectroscopy()
    sts.yarara_vcat(sub_dico='matching_pca')
    sts.yarara_compute_vsini()
    sts.yarara_activity_index(sub_dico='matching_pca', continuum = 'linear')
    sts.yarara_ccf(mask = sts.mask_harps, sub_dico='matching_pca', plot=True, ccf_oversampling=1, rv_range=None)      
    proxy_vec = sts.yarara_determine_optimal_Sindex(sub_dico='matching_cosmics', substract_map=['ghost_a','ghost_b'], pca_iteration=3)

    wave = sts.material.wave
    wave_cut = np.linspace(np.min(wave)-1,np.max(wave)+1,4).astype('int')
    wave_cut = np.array([[wave_cut[0],wave_cut[-1]]]+[[i,j] for i,j in zip(wave_cut[0:-1],wave_cut[1:])])
    wave_cut = np.hstack([wave_cut,np.array(['W','B','G','R'])[:,np.newaxis]])[::-1]
    
    psf_vec = []
    for w1,w2,name in wave_cut: #Blue, Green and Red CCF correction (White compute as a comparison with old pipeline)
        psf_vecs = sts.yarara_determine_optimal_psf(
            sub_dico='matching_pca', 
            f_cut=0.04, 
            algo='pca_scikit', 
            nb_comp=5,
            wave_min=int(w1),
            wave_max=int(w2),
            ext='_'+name)

        if name!='W':
            if psf_vecs is not None:
                psf_vec.append(psf_vecs)
        else:
            if len(psf_vec)==0:
                if psf_vecs is None:
                    psf_vecs = [sts.ccf_fwhm.y,sts.ccf_contrast.y]
                psf_vec.append(psf_vecs)

    psf_vec = np.vstack(psf_vec)
    
    plt.close('all')

    if os.path.exists(sts.directory.replace('WORKSPACE','KEPLERIAN')+'Vectors_candidates.p'):
        rv_shift = np.array(sts.table.rv_candidates)/1000
    else:
        base_vec = psf_vec.copy()
        if proxy_vec is not None:
            base_vec = np.vstack([base_vec,sts.table[proxy_vec]])
        base_vec = np.vstack([base_vec,np.ones(len(sts.table))])
        sts.ccf_rv.fit_base(base_vec)
        rv_shift = sts.ccf_rv.vec_residues.y/1000

    sts.yarara_correct_activity(sub_dico = 'matching_pca',
                                proxy_corr = [proxy_vec],
                                psf_corr = psf_vec,
                                smooth_corr = 1,
                                weight=True,
                                reference = ref,
                                rv_shift = rv_shift)

    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'matching_activity', time_step, offset=-0.5)
   
# =============================================================================
# GHOST
# =============================================================================
     
if stage==7.5:
    #CORRECT STATIC FP PATTERN

    sb = sts.import_dico_root('matching_activity')

    sts.yarara_extract_pattern(sub_dico = sb, 
                            reference = ref, 
                            bin_time = 100,
                            chunck_size_aa = 50,
                            substract_map = ['stitching'],
                            save = True,
                            width_extract = [[7.75,8.1],[7.2,7.4]])

    plt.close('all')
    
    stage, time_step = break_func(stage, 'matching_fourier2', time_step, offset=-0.5)

if stage==8:
    #CORRECT FROG
    sub_dico = sts.import_dico_root('matching_fourier2')

    sts.yarara_correct_borders_pxl(pixels_to_reject=np.hstack([np.arange(1,6), np.arange(4092,4097)]))
    sts.yarara_produce_mask_frog(frog_file=root+'/Python/Material/Ghost_'+ins.split('_')[0]+'.p')
    #sts.yarara_produce_mask_stitching(frog_file=root+'/Python/Material/Ghost_'+ins+'.p')
    
    sts.yarara_correct_frog(correction = 'ghost_a',
                            sub_dico = sub_dico,
                            reference = ref,
                            berv_shift='berv', treshold_contam=3.5, equal_weight=False, 
                            pca_comp_kept=3, complete_analysis=False, algo_pca='pca')
    
    if close_figure:
        plt.close('all')
                
    stage, time_step = break_func(stage, 'matching_ghost_a', time_step)

# =============================================================================
# STITCHIHG
# =============================================================================

if stage==9:
    #CORRECT FROG
    sts.yarara_correct_stitching(sub_dico=sts.import_dico_root('matching_ghost_a'), smooth_box=3, reference=ref)

    if close_figure:
        plt.close('all')
                
    stage, time_step = break_func(stage, 'matching_stitching', time_step)
        
# =============================================================================
# GHOSTB
# =============================================================================
     
if stage==10:
    #CORRECT GHOST B CONTAM
    sts.yarara_correct_frog(correction = 'ghost_b',
                            sub_dico = 'matching_stitching', 
                            reference = ref,
                            berv_shift='berv', wave_max_train=4100, equal_weight=True,
                            pca_comp_kept=2, treshold_contam=2.5, complete_analysis=False, algo_pca='pca')
    
    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'matching_ghost_b', time_step)

# =============================================================================
# THAR CONTAM
# =============================================================================
        
if stage==11:
    #CORRECT TH CONTAM    
    sts.yarara_correct_frog(correction = 'thar',
                            sub_dico = sts.import_dico_root('matching_ghost_b'), 
                            reference = ref,
                            berv_shift='berv', wave_max_train=4100, equal_weight=True, 
                            pca_comp_kept=2, treshold_contam=1, complete_analysis=False, rcorr_min=0.4)

    if close_figure:
        plt.close('all')
        
    if False:
        sts.yarara_correct_berv_line(sub_dico = sts.import_dico_root('matching_thar'),
                                     continuum = 'linear',
                                     reference = ref,
                                     jdb_range=[[0,100000,2,4],[54988,55021,0,1]], 
                                     method='weighted',wave_min=4170,wave_max=4230)
        

    if close_figure:
        plt.close('all')

        
    stage, time_step = break_func(stage, 'matching_thar', time_step)
          
# =============================================================================
# CONTINUUM
# =============================================================================
      
if stage==12:
    #CORRECT CONTINUUM     
    sb = sts.import_dico_root('matching_thar')

    sts.yarara_correct_smooth(sub_dico=sb,
                           continuum='linear',
                           reference=ref,
                           window_ang = 5)
  
    if reference is None:
        sts.yarara_retropropagation_correction(correction_map='matching_smooth',
                                    sub_dico='matching_cosmics',
                                    continuum='linear')

    sts.yarara_snr_curve(
        snr_flat=620,
        sub_dico='matching_smooth',
        reference=ref,
        ext=['0','1'][int(reference=='master')],
        limit_auto=0) # DEFAULT -25% of SNR (~ -50% flux)
    
    sts.snr_statistic(version=2)
    sts.yarara_correct_flatfield(sub_dico='matching_smooth', reference=ref, substract_map=[])

    if close_figure:
        plt.close('all')
        
    stage, time_step = break_func(stage, 'matching_smooth', time_step)   
    
# =============================================================================
# MAD
# =============================================================================
      
if stage==13:
    #CORRECT MAD

    sts.import_table()    
    sb = sts.import_dico_root('matching_flatfield')

    sts.yarara_correct_mad(sub_dico=sb,
                           continuum='linear',
                           k_sigma = 2,
                           k_mad = 0.5,
                           n_iter = 1,
                           ext=['1','2'][int(reference=='master')])

    spectrum_removed = (sts.counter_mad_removed>[0.15,0.15][int(reference=='master')])
    sts.supress_time_spectra(liste=spectrum_removed,comment_line='matching_mad_rejection')

    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range=None) 
            
    if close_figure:
        plt.close('all')
        
    stage, time_step = break_func(stage, 'matching_mad', time_step)
   
    
# =============================================================================
# STELLAR ATMOS
# =============================================================================
      
if stage==14:
    #TEMPERATURE + MODEL FIT
        
    sts.yarara_temperature_variation(plot = True, sub_dico = 'matching_psf')

    sts.yarara_median_master(sub_dico = 'matching_mad', 
                             continuum = 'linear',
                             method = 'median', #if smt else than max, the classical weighted average of v1.0
                             supress_telluric=False,
                             shift_spectrum=None)
    
    if reference!='master':
        sts.import_material()
        load = sts.material
        load['reference_spectrum_backup'] = load['reference_spectrum']
        myf.pickle_dump(load,open(sts.directory+'Analyse_material.p','wb'))
    
    sts.yarara_cut_spectrum(wave_min=None, wave_max=6834)

    sts.yarara_iron_lines()
    sts.yarara_atmos_xgb_spectroscopy()
    sts.yarara_stellar_atmos(sub_dico='matching_diff', reference='master', continuum='linear') #sub_dico only for errorbars
    sts.yarara_atmos_comparative()

    sts.yarara_correct_continuum_absorption(model=None, T=None, g=None)

    sts.yarara_ca2_cleaned2()

    sts.yarara_activity_mhk(fit_model='amp')
    sts.yarara_activity_rv_std(code='GP')
    sts.yarara_activity_rv_std(code='ARVE')
    
    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_psf', ccf_oversampling=1, rv_range=None)     
    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range=None) 

    if reference=='master':
        sts.yarara_snr_curve(snr_flat=620, ext='2', limit_auto=0, sub_dico='matching_mad', add_map=[])
        sts.snr_statistic(version=2)
    
    sts.scale_cmap(algo_version=2)
    sts.yarara_describe()
    #BASELINE
    sts.yarara_baseline_summary(Plot=True)

    sts.yarara_extract_telluric()

    if close_figure:
        plt.close('all')
            
    stage, time_step = break_func(stage, 'stellar_atmos1', time_step)   
    
# =============================================================================
# BRUTE
# =============================================================================
    
if stage==15:
    #CORRECT BRUTE    
    sts.yarara_correct_brute(sub_dico='matching_mad',
                             continuum='linear',
                             min_length=3,
                             k_sigma=2,
                             percent_removed=10, #None if sphinx 
                             ghost2=False,
                             borders_pxl=True)

    if close_figure:
        plt.close('all')
        
    stage, time_step = break_func(stage, 'matching_brute', time_step)

# =============================================================================
# KITCAT
# =============================================================================

if stage==16:
    #KITCAT MASK

    if os.path.exists(sts.dir_root+'CCF_MASK/CCF_kitcat_mask_'+sts.starname+'.fits'):
        os.system('rm '+sts.dir_root+'CCF_MASK/CCF_kitcat_mask_'+sts.starname+'.fits')
    if os.path.exists(sts.dir_root+'CCF_MASK/CCF_kitcat_cleaned_mask_'+sts.starname+'.fits'):
        os.system('rm '+sts.dir_root+'CCF_MASK/CCF_kitcat_cleaned_mask_'+sts.starname+'.fits')
    
    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range=None) 

    sts.import_telluric(ext='')
    
    command_line = sts.yarara_preprocess_mask(sub_dico_ref='matching_diff', sub_dico='matching_mad', method='stack', 
                                              plot=True, template_telluric=False, shift_spectrum=np.array(sts.table.ccf_rv), rhk_percentile=100)
    
    myf.make_sound('Kitcat will be launched in a few seconds')
    #take the line code printed by yarara

    myf.launch_os(command_line)

    sts.kitcat_tiravel_filter(sigma_lim=2.0,suppress=True)
    
    sts.import_kitcat() ; cut = np.min(sts.kitcat['catalogue']['wave']) + 0.5*(np.max(sts.kitcat['catalogue']['wave']) - np.min(sts.kitcat['catalogue']['wave']))

    sts.yarara_detector(wave_cut=[cut])

    sts.kitcat_match_spectrum(windows='large',clean=False)
    sts.kitcat_clean_asym_noise(sub_dico='matching_mad',reference='median',suppress=True)

    sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range = None) 
    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range = None) 
    
    sts.yarara_kitcat_plot(wave_min=4435,wave_max=4445, nb_bins=30, sub_dico='matching_mad')
    
    sts.kitcat_statistic_telluric(clean=False,telluric_ext='')

    sts.yarara_statistic(sub_dico='matching_mad',ext_num='2',rv_label='YV1')

    if False:
        sts.kitcat_produce_generic_mask(telluric_tresh=0.01,weight_col='weight_rv',clean=False,rv_sys=None)    
    
    if close_figure:
        plt.close('all')
        
    stage, time_step = break_func(stage, 'kitcat', time_step)
        
# =============================================================================
# STELLAR ATMOS2
# =============================================================================
    
if stage==17:
    #COMPUTE MORE ATMOS PARAM

    #for plot comparison

    ccf_output = sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', save=False, rv_range = None, delta_window=5, ccf_oversampling=3)     
    sts.yarara_master_ccf(sub_dico='matching_mad',name_ext='_mask_HARPS')

    sts.import_magicat(rv_range=2)
    sts.yarara_ccf(mask=sts.magicat, plot=True, sub_dico='matching_mad', save=False, rv_range=None, delta_window=5, ccf_oversampling=3,ext_image_name='MagiCat') 
    sts.yarara_master_ccf(sub_dico='matching_mad',name_ext='_mask_MAGICAT')    

    ccf_output = sts.yarara_ccf(mask = 'kitcat_cleaned_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', save=False, rv_range = None, delta_window=5, ccf_oversampling=3)
    sts.yarara_master_ccf(sub_dico='matching_mad')
    
    sts.yarara_vcat(sub_dico='matching_mad')

    sts.yarara_vsin(fwhm_star=sts.fwhm, fwhm_inst=3.4, vmicro=None)
    sts.yarara_compute_vsini()
    sts.yarara_gyrochro()

    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'stellar_atmos2', time_step)

# =============================================================================
# ACTIVITY PROXY
# =============================================================================

if stage==18:
    #WB ACTIVITY
    sts.yarara_activity_index(sub_dico='matching_psf', continuum = 'linear', substract_map=['ghost_a','ghost_b','thar','mad','stitching','smooth'])

    sts.yarara_activity_index_pca(
        sub_dico='matching_diff',
        substract_map=[],
        low_pass_freq=0.035*0,
        proxies_supp=[])

    sts.yarara_activity_index_pca(
        sub_dico='matching_mad',
        add_map=['activity'],
        low_pass_freq=0.035*0,
        rv = sts.import_ccf_timeseries('CCF_kitcat_mask_%s'%(sts.starname),'matching_mad','rv'),
        proxies_supp=[])

    sts.yarara_activity_index_pca(
        sub_dico='matching_smooth',
        add_map=[],
        low_pass_freq=0.035*0,
        proxies_supp=[])

    sts.yarara_activity_index_pca(
        sub_dico='matching_cosmics',
        substract_map=[],
        window_ang=2.0,
        low_pass_freq=0.035*0,
        proxies=['CaIIK','CaIIH'],
        rv = sts.import_ccf_timeseries('CCF_kitcat_mask_%s'%(sts.starname),'matching_mad','rv'),
        proxies_supp=[])
    
    sts.import_dico_tree()
    condition = np.array(sts.dico_tree.loc[sts.dico_tree['dico']=='matching_activity','valid'])[0]
    if condition&(sts.compute_zscore('CaII_cleaned')>10):
        
        if os.path.exists(sts.directory.replace('WORKSPACE','KEPLERIAN')+'Vectors_candidates.p'):
            rv_shift = np.array(sts.table.rv_candidates)
        else:
            ccf_output = sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', save=False, ccf_oversampling=1) 
            rv_shift = ccf_output['rv'].y - np.median(ccf_output['rv'].y)

        sts.ccf_tomography = {}
        sts.yarara_doppler_tomography(
            sub_dico='matching_mad',
            add_map=['activity'],
            contam_region=True,#False, 
            rv_shift=rv_shift,
            proxy_used='MHK_cleaned', 
            sym_profile=False,
            vicinity=9, 
            flux_max=0.95,#0.95,
            flux_cut=1.00,#0.75,
            depth_min=0.01,#0.20, #remove CaII + other but also telluric on Sun 
            rv_range=10,
            save=True,
            deg_detrend=2,
            nb_comp=1,
            mask_ccf='auto') #'K1E'
        
    else:
        pass

    ccf_output = sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', save=False, ccf_oversampling=3) 

    bis_pca = sts.yarara_ccf_bis(ccf_output,sub_dico='matching_mad',reduction='pca')

    sts.export_master_srf()

    del ccf_output

    bis = bis_pca[0] 
    bis2 = bis_pca[1]
    sts.yarara_obs_info(kw=['BIS',bis.y])
    sts.yarara_obs_info(kw=['BIS_std',bis.yerr])
    sts.yarara_obs_info(kw=['BIS2',bis2.y])
    sts.yarara_obs_info(kw=['BIS2_std',bis2.yerr])
    
    if close_figure:
        plt.close('all')  
    
    stage, time_step = break_func(stage, 'activity proxy', time_step)
    
# =============================================================================
# ALL CCF
# =============================================================================

if stage==19:
    #COMPUTE ALL DICTIONNARY CCF    

    sts.supress_weird_ccf(sub_dico='matching_mad', supress=False)

    dust = sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_diff', save=False, rv_range = None, delta_window=5, ccf_oversampling=3,ext_image_name='comp_DRS')     
    dust = sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', save=False, rv_range = None, delta_window=5, ccf_oversampling=3,ext_image_name='comp_YV1')     
    dust = sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', add_map=['activity'], save=False, rv_range = None, delta_window=5, ccf_oversampling=3,ext_image_name='comp_YA')     

    for mask_ccf in [sts.mask_harps,'kitcat_mask_'+sts.starname+'.p']:
        sts.yarara_ccf_all(continuum='linear',
                           mask = mask_ccf,
                           rv_range = None,
                           ccf_oversampling=1,
                           dicos = ['all','light','minimum'][int(fast)])
        
        sts.yarara_ccf(mask = mask_ccf,
                        plot = False,
                        sub_dico = 'matching_mad',
                        save = True, 
                        rv_range = None,  
                        ccf_oversampling = 1, 
                        add_map = ['activity'],
                        save_ccf_profile = True,
                        ccf_name = 'matching_instrument')

    sts.yarara_ccf_replace_nan()
    v = sts.import_ccf_timeseries('CCF_kitcat_mask_%s'%(sts.starname),'matching_instrument','rv')
    sts.keplerian_get_component()
    v.y += sts.keplerian_full.y
    sts.export_to_dace(v,ext='_va_ccf',ccf_dico='matching_instrument')
    v_unbinned = sts.convert_unbinned(v)
    v_unbinned.export_to_dace(sts.dir_root+'KEPLERIAN/'+sts.starname+'_yarara_va_ccf_unbinned_timeseries.rdb',species=[sts.instrument]*len(v_unbinned.x))

    v = sts.import_ccf_timeseries('CCF_kitcat_mask_%s'%(sts.starname),'matching_mad','rv')
    sts.keplerian_get_component()
    v.y += sts.keplerian_full.y
    sts.export_to_dace(v,ext='_v1_ccf',ccf_dico='matching_mad')
    v_unbinned = sts.convert_unbinned(v)
    v_unbinned.export_to_dace(sts.dir_root+'KEPLERIAN/'+sts.starname+'_yarara_v1_ccf_unbinned_timeseries.rdb',species=[sts.instrument]*len(v_unbinned.x))


    sts.update_basis_fitted()

    if False:
        for sub_dico in ['matching_smooth','matching_mad']:
            sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico=sub_dico, ccf_oversampling=1, rv_range = None) 
            sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico=sub_dico, ccf_oversampling=1, rv_range = None) 
                
    stage, time_step = break_func(stage, 'all_ccf', time_step)

# =============================================================================
# ALL MAP
# =============================================================================       

if stage==20:
    print('\n')

    sts.yarara_map_all(wave_min=3920, wave_max=3980)
    plt.close('all')
    sts.yarara_map_all(wave_min=4430, wave_max=4500)
    plt.close('all') 
    sts.yarara_map_all(wave_min=4830, wave_max=4900)
    plt.close('all') 
    sts.yarara_map_all(wave_min=5730, wave_max=5800)
    plt.close('all') 
    sts.yarara_map_all(wave_min=5875, wave_max=5915)
    plt.close('all') 
    sts.yarara_map_all(wave_min=6200, wave_max=6270)
    plt.close('all') 
    sts.yarara_map_all(wave_min=6530, wave_max=6600)
    plt.close('all') 

    sts.yarara_comp_all(analysis='h2o_1')
    sts.yarara_comp_all(analysis='h2o_2')
    sts.yarara_comp_all(analysis='o2_1')
    sts.yarara_comp_all(analysis='ha')

    if close_figure:
        plt.close('all')  

    stage, time_step = break_func(stage, 'all_map', time_step)

# =============================================================================
# E2DS
# =============================================================================
    
if stage==21:
    if 'e2ds' in products:
        sts.import_e2ds(drs_version=drs_version)
        sts.yarara_produce_mask_frog(frog_file=root+'/Python/Material/Ghost_'+ins.split('_')[0]+'.p',product='e2ds')
        sts.propagate_correction_e2ds(k_sigma=2,k_mad=2)

    stage, time_step = break_func(stage, 'e2ds', time_step)

# =============================================================================
# LBL
# =============================================================================
    
if stage==22:
    #COMPUTE LBL
    for product in products:

        sts.yarara_lbl(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', 
                    calib_std=1e-3,
                    all_dico=['all','light','minimum'][1],#int(fast)],
                    product=product)
        
        sts.yarara_lbl_iter(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', 
                            calib_std=1e-3, 
                            flux_max=0.95, 
                            oversampling=10, 
                            normalised=False, 
                            rm_outliers=False, 
                            all_dico=['all','light','minimum'][1],#int(fast)],
                            product=product)

    sts.kitcat_statistic_lbl(clean=False,telluric_tresh=1)      

    plt.close('all')
    if product=='e2ds':
        for a,b in zip([1,2,5,3,5,2,4],[1,2,4,3,2,5,'xavier']):
            save = sts.lbl_detector(sub_dico='matching_mad', ncutx=a, ncuty=b, cutt=None, alpha=0.5, rv_lim=19,
                                    pre='_%s'%(sts.instrument), periodogram=True,
                                    kw_dico='lbl_iter',product='e2ds',axis_y_var='K',
                                    col=0)
    plt.close('all')

    stage, time_step = break_func(stage, 'lbl', time_step)


if fast:
    dicos = ['matching_mad']
else:
    dicos = ['matching_mad','matching_pca','matching_diff']

# =============================================================================
# DBD
# =============================================================================

if stage==23:    
    #COMPUTE DBD
    for product in products:
        sts.yarara_dbd(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', 
                    calib_std=1e-3,
                    product=product,
                    all_dico=dicos)
            
    stage, time_step = break_func(stage, 'dbd', time_step)

# =============================================================================
# ABA
# =============================================================================
    
if stage==24:
    #COMPUTE ABA
    for product in products:
        sts.yarara_aba(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', 
                    calib_std=1e-3, 
                    product=product,
                    all_dico=dicos)
        
    stage, time_step = break_func(stage, 'aba', time_step)

# =============================================================================
# BT
# =============================================================================
    
if stage==25:
    #COMPUTE BT
    if False: #no more used since useless and crash on lesta because of memory issue (division by 0 ?)
        sts.yarara_bt(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, all_dico=dicos)
        
    stage, time_step = break_func(stage, 'bt', time_step)

# =============================================================================
# WBW
# =============================================================================
     
if stage==26:
    #COMPUTE WBW
    if False:
        sts.yarara_wbw(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std = 1e-3, treshold_sym=0.40, treshold_asym=0.40, all_dico=dicos)

    if close_figure:
        plt.close('all')
        
    stage, time_step = break_func(stage, 'wbw', time_step)

# =============================================================================================================================
# End of the flux corrections from YARARA V1 | YARARA V2 is beginning RV corrections
# =============================================================================================================================

# =============================================================================
# CORRECTION LINE MORPHO + SUPRESSION 1Y LINE
# =============================================================================

if stage==27:
    for product in products:
        sts.yarara_lbl(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, product=product, all_dico=['matching_mad'])
        sts.yarara_lbl_iter(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, product=product, flux_max=0.95, oversampling=10, all_dico=['matching_mad'], normalised=False, rm_outliers=False)
        
        sts.lbl_fit_base('matching_morpho', sub_dico='matching_mad', kw_dico='lbl', proxies=['dbd_0','aba_6','aba_7'], time_detrending=0, add_step=0, save_info=True, product=product)
        sts.lbl_fit_base('matching_morpho', sub_dico='matching_mad', kw_dico='lbl_iter', proxies=['dbd_0','aba_6','aba_7'], time_detrending=0, add_step=0, save_info=True, product=product)
    
        sts.lbl_supress_1year(sub_dico='matching_morpho', kw_dico='lbl', fap=1, p_min=0, add_step=0,product=product)
        sts.lbl_supress_1year(sub_dico='matching_morpho', kw_dico='lbl_iter', fap=1, p_min=0, add_step=0,product=product)
        
        sts.lbl_polar_1year(kw_dico='lbl',sub_dico='matching_morpho',product=product)
        sts.lbl_polar_1year(kw_dico='lbl_iter',sub_dico='matching_morpho',product=product)

    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'matching_morpho', time_step)


# =============================================================================
# FINAL PLOT
# =============================================================================       

if stage==28:
    
    sts.copy_spectrum()
    
    sts.yarara_curve_rv(poly_deg=0, metric='gaussian',last_dico='matching_1y')
    plt.close('all')

    sts.yarara_plot_all_rv('CCF_'+sts.mask_harps, 'matching_morpho', ofac=10, photon_noise=0.7, deg_detrending=2, p_min=p_min, method='iterative')
    plt.close('all')
    
    sts.yarara_plot_all_rv('CCF_kitcat_mask_'+sts.starname, 'matching_morpho', ofac=10, photon_noise=0.7, deg_detrending=2, p_min=p_min, method='iterative')


    if close_figure:
        plt.close('all')
        
    stage, time_step = break_func(stage, 'final_plot_v1', time_step)

        
# =============================================================================
# POST RV CORRECTION (CA,WB,BIS)
# =============================================================================       

if stage==29:
    print('\n Determine rotationnal period')
    sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, pmax=100, rhk=1, ca2=0, ha=1, h=0, wb=0, mg1=0, nad=0, bis=0, cb=0, fwhm=1, vspan=1, rv=1)

    sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range = None)

    sts.yarara_median_master(sub_dico = 'matching_mad', 
                     continuum = 'linear',
                     method = 'median', #if smt else than max, the classical weighted average of v1.0
                     supress_telluric=False,
                     shift_spectrum=np.array(sts.table.ccf_rv),
                     mask_percentile = [None,50])

    sts.export_master_srf()

    directory_kep = sts.directory.replace('WORKSPACE','KEPLERIAN')

    myf.launch_os('rm '+directory_kep+'Vectors_keplerian_fitted*.p')
    myf.launch_os('rm -rf '+directory_kep+'iter*')

    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'activity_proxy2', time_step)
    

      
# =============================================================================
# TIME-DOMAIN    
# =============================================================================

try:
    sts.dir_root =  sts.dir_root.replace('s1d',product_v2)
except:
    pass

if stage==30:    
    sub_dico1 = 'matching_mad'
    
    # =============================================================================
    # shell correction 
    # =============================================================================
    
    rv_ref = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,sub_dico1,'rv')

    sts.yarara_correct_shell(sub_dico='matching_mad', 
                            reduction='pca', 
                            reference='master',
                            continuum='linear',
                            substract_map=[],
                            add_map=[],
                            continuum_absorption=True,
                            velocity_unit=True,
                            wave_min=None, 
                            wave_max=None, 
                            m=2, m_shell=3, kind='inter', 
                            nb_comp=10,
                            nb_comp_kept=5,
                            min_element_nb=30,
                            ordering='var_lbl',
                            offset=False,
                            save_correction=False,
                            force_reduction=False,
                            power_max=None,
                            blended_lines=1,
                            mask_rejection=True,
                            cross_validation=True,
                            algo_clustering='SHELL',
                            cv_percent_rm=20,
                            cv_sim=100,
                            rv_ref=rv_ref,
                            cv_frac_affected=0.01,
                            pca_iteration=5,
                            treshold_percent=90,
                            treshold_z=2,
                            snr_min = 1)

    
    sts.yarara_obs_info(kw=['shell_fitted',sts.shell_composite.y])
    
    base_shell = list(sts.shell_coeff[:,1:].T)
    base_shell_std = list(0*sts.shell_coeff[:,1:].T)
    
    sts.yarara_correct_v2(base_shell, base_shell_std, sub_dico1, 1, 
                          kw_sub_dico='shell', DBD=True, product=product_v2, 
                          kw_dico='lbl_iter', min_r_percentile=25, alpha_crit=1, 
                          z_crit=0.25, time_detrending=0, rm_keplerian=True, grid_simu=['fine','large','large'][int(fast)])

    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'matching_shell', time_step)

if stage==31:
    sub_dico1 = 'matching_shell'

    if product_v2=='e2ds':        
        # =============================================================================
        # long wavelength contamination
        # =============================================================================
            
        sts.lbl_pca(reduction='pca', sub_dico=sub_dico1, kw_dico='lbl_iter', col=0, product=product_v2,
                    nb_comp_kept='auto', ordering='var_lbl', ext='_detector', color_residues='k', 
                    contam_training=True, recenter=True, standardize=True, 
                    wave_bins=0, depth_bins=0, pixel_bins=512, order_bins=8.5,
                    cross_validation=True, cv_percent_rm=20, cv_sim=100, cv_frac_affected=0.01, 
                    nb_comp=10, algo_clustering='SHELL', snr_min=0.5, treshold_percent=95,treshold_z=1.5)    
                
        base = sts.base_vec_pca.T
        base_std = sts.base_vec_pca_std.T
        
        sts.yarara_correct_v2(base, base_std, sub_dico1, 2, 
                            kw_sub_dico='detector', DBD=True, product=product_v2, 
                            kw_dico='lbl_iter', min_r_percentile=25, alpha_crit=1, 
                            z_crit=0.25, time_detrending=0, grid_simu=['fine','large','large'][int(fast)])

        if close_figure:
            plt.close('all')
    
    stage, time_step = break_func(stage, 'matching_detector', time_step)

if stage==32:
    if product_v2=='s1d':
        sub_dico1 = 'matching_shell'
    else:
        sub_dico1 = 'matching_detector'
                
    # =============================================================================
    # fixed slice based on stellar stacking
    # =============================================================================
            
    base_slice, base_slice_std = sts.lbl_slice(reduction='pca', sub_dico=sub_dico1, 
                        kw_dico='lbl_iter', col=0, product=product_v2, nb_comp_kept=5, nb_comp=5, 
                        ext='_slice', contam_training=True, kernel_file='auto', algo_clustering='SHELL',
                        nb_slice_split=10, nb_slice=2)
    
    base = [b for b in base_slice]
    base_std = [b for b in base_slice_std] 
    
    sts.yarara_correct_v2(base, base_std, sub_dico1, 3, 
                          kw_sub_dico='slice', DBD=True, product=product_v2, 
                          kw_dico='lbl_iter', min_r_percentile=25, alpha_crit=1, 
                          z_crit=0.25, time_detrending=0,condition_satisfied=bool(len(base)), grid_simu=['fine','large','large'][int(fast)])

    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'matching_slice', time_step)

if stage==33:
    sub_dico1 = 'matching_slice'
                
    # =============================================================================
    # long wavelength contamination
    # =============================================================================
            
    sts.lbl_pca(reduction='pca', sub_dico=sub_dico1, kw_dico='lbl_iter', col=0, product=product_v2,
                nb_comp_kept='auto', ordering='var_lbl', ext='_color', color_residues='k', 
                contam_training=True, recenter=True, standardize=True, wave_bins=4, depth_bins=0,
                algo_clustering='SHELL', cross_validation=True, cv_percent_rm=20, cv_sim=100, cv_frac_affected=0.01, 
                nb_comp=10, snr_min=0.5, treshold_percent=95,treshold_z=1.5)    
            
    base = sts.base_vec_pca.T
    base_std = sts.base_vec_pca_std.T
    
    sts.yarara_correct_v2(base, base_std, sub_dico1, 4, 
                          kw_sub_dico='color', DBD=True, product=product_v2, 
                          kw_dico='lbl_iter', min_r_percentile=25, alpha_crit=1, 
                          z_crit=0.25, time_detrending=0,condition_satisfied=sts.component_detected, grid_simu=['fine','large','large'][int(fast)])

    sts.lbl_filter_outliers('matching_color',kw='lbl_iter',product=product_v2,sigma_lim=2.5)
    sts.lbl_filter_outliers('matching_color',kw='lbl',product=product_v2,sigma_lim=2.5)

    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'matching_color', time_step)

if stage==34:
    sub_dico1 = 'matching_color'
                
    # =============================================================================
    # final correction 
    # =============================================================================
    
    sts.lbl_pca(reduction='pca', sub_dico=sub_dico1, kw_dico='lbl_iter', col=0, product=product_v2,
                nb_comp_kept='auto', ordering='var_lbl', ext='_empca', color_residues='k',
                contam_training=True, recenter=True, standardize=True, wave_bins=0, depth_bins=0,   
                cross_validation=True, cv_percent_rm=20, cv_sim=100, nb_comp=10, 
                snr_min=0.5, treshold_percent=95, treshold_z=1.5)   
            
    base2 = sts.base_vec_pca.T
    base2_std = sts.base_vec_pca_std.T

    sts.yarara_correct_v2(base2, base2_std, sub_dico1, 5, 
                          kw_sub_dico='empca', DBD=True, product=product_v2, 
                          kw_dico='lbl_iter', min_r_percentile=25, alpha_crit=1, 
                          z_crit=0.25, time_detrending=0,condition_satisfied=sts.component_detected, grid_simu=['fine','large','large'][int(fast)])

    v = sts.import_ccf_timeseries('CCF_kitcat_mask_%s'%(sts.starname),'matching_empca','rv')
    sts.keplerian_get_component()
    v.y += sts.keplerian_full.y
    sts.export_to_dace(v,ext='_v2_ccf',ccf_dico='matching_empca')
    v_unbinned = sts.convert_unbinned(v)
    v_unbinned.export_to_dace(sts.dir_root+'KEPLERIAN/'+sts.starname+'_yarara_v2_ccf_unbinned_timeseries.rdb',species=[sts.instrument]*len(v_unbinned.x))

    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'matching_empca', time_step, offset=1)

if stage==35:
    
    # =============================================================================
    # MASTER DS spectrum
    # =============================================================================

    rv_ds = np.array(sts.table.rv_candidates)/1000
    rv_ds = rv_ds - np.median(rv_ds)

    sts.yarara_median_master(sub_dico = 'matching_mad', 
             continuum = 'linear',
             method = 'median', #if smt else than max, the classical weighted average of v1.0
             supress_telluric = False, 
             shift_spectrum = rv_ds,
             mask_percentile = [None,50])
    
    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'master_DS', time_step, offset=0)

if stage==36:
    rv_std_ins = 0.7
    sts.lbl_treshold_blue(sub_dicos=['matching_diff','matching_morpho','matching_empca'],wave_bins=10)    
    sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, pmax=100, rhk=1, ca2=0, ha=1, h=0, wb=0, mg1=0, nad=0, bis=0, cb=0, fwhm=1, vspan=1, rv=1)
    sts.yarara_compute_vsini(offset=True)
    sts.yarara_compute_vsini()
    sts.yarara_gyrochro()
    plt.close('all')

    #sts.yarara_polar_rotation(windows=None) 
    jdb_min=None;jdb_max=None
    sts.yarara_statistic(sub_dico='matching_instrument',ext_num='A',rv_label='YVA',jdb_min=jdb_min,jdb_max=jdb_max)
    sts.yarara_statistic(sub_dico='matching_mad',ext_num='2',rv_label='YV1',jdb_min=jdb_min,jdb_max=jdb_max)
    sts.yarara_statistic(sub_dico='matching_empca',ext_num='3',rv_label='YV2',jdb_min=jdb_min,jdb_max=jdb_max)
    sts.plot_basis_fitted()

    sts.copy_spectrum()

    sts.yarara_curve_rv(poly_deg=0, metric='gaussian')

    for dic in ['diff','mad','empca']:
        save = sts.lbl_detector(sub_dico='matching_'+dic,ncutx=6,ncuty=6,
                            kw_dico='lbl_iter',product=product_v2,axis_y_var='K',
                            col=0)
        plt.close('all')

    sts.yarara_plot_comp_dace_v2('LBL_ITER_kitcat_mask_'+sts.starname, 
                                 sub_dico='matching_mad', 
                                 photon_noise=rv_std_ins, p_min=p_min,
                                 zorder1=3,
                                 zorder2=3,
                                 m_out=2,
                                 jdb_min=jdb_min,jdb_max=jdb_max,
                                 substract_model = True)
    
    for axis_y_var in ['k','p']:
        sts.yarara_plot_comp_dace_v3('LBL_ITER_kitcat_mask_'+sts.starname,
                                    sub_dico1='matching_mad', 
                                    sub_dico2='matching_empca',
                                    photon_noise=rv_std_ins,
                                    zorder1=3,
                                    zorder2=3,
                                    p_min=p_min,
                                    m_out=2,
                                    reference='DRS',
                                    jdb_min=jdb_min,jdb_max=jdb_max,
                                    axis_y_var=axis_y_var,
                                    substract_model = True)    
    
    sts.yarara_plot_comp_dace_v2('CCF_kitcat_mask_'+sts.starname, 
                                 sub_dico='matching_mad', 
                                 photon_noise=rv_std_ins, p_min=p_min,
                                 zorder1=3,
                                 zorder2=3,
                                 substract_model = True)
    
    for axis_y_var in ['k','p']:
        sts.yarara_plot_comp_dace_v3('CCF_kitcat_mask_'+sts.starname,
                                    sub_dico1='matching_mad', 
                                    sub_dico2='matching_empca',
                                    photon_noise=rv_std_ins,
                                    zorder1=3,
                                    zorder2=3,
                                    p_min=p_min,
                                    m_out=2,
                                    reference='DRS',
                                    axis_y_var=axis_y_var,
                                    substract_model = True) 


    sts.yarara_plot_all_rv('LBL_kitcat_mask_'+sts.starname, 'matching_empca', ofac=10, photon_noise=0.7, deg_detrending=2, p_min=p_min, method='tree')
    
    sts.lbl_treshold_blue(sub_dicos=['matching_diff','matching_morpho','matching_empca'])
    for sb,name in zip(['matching_diff','matching_mad','matching_empca'],['YARARA_V0','YARARA_V1','YARARA_V2']):
        sts.lbl_color_investigation(sub_dico=sb, 
                                    kw_dico='lbl_iter', 
                                    col=0, 
                                    m=2, 
                                    contam_training=True, 
                                    wave_bins=5, 
                                    ext=name, 
                                    deg_detrending=2,
                                    valid_lines=True,
                                    axis_y_var='p') 

        if False:
            sts.lbl_color_investigation(sub_dico=sb, 
                                        kw_dico='dbd', 
                                        col=0, 
                                        m=2, 
                                        contam_training=True, 
                                        wave_bins=5, 
                                        ext=name, 
                                        deg_detrending=2,
                                        valid_lines=True,
                                        axis_y_var='p')


    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'statistic_v2', time_step)


# =============================================================================
# PERIODOGRAM L1
# =============================================================================

if stage==37:
    sts.import_table()
    sts.import_lbl_iter()
    rv_std_sg = sts.star_info['SG']['ARVE']
    rv_std_oscgran = np.array(sts.table.rv_texp_std)
    rv_std_ins = np.sqrt(0.70**2 + rv_std_sg**2 + rv_std_oscgran**2) 
    sts.keplerian_push_candidates()
    
    p_min = 2
    deg = 0
    
    vec_shell = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_shell','rv')    
    vec_color = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_color','rv')    
    vec_lbl2 = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname, 'matching_empca', 'rv')
    vec_lbl = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname, 'matching_mad', 'rv')
    vec_ref = sts.import_dace_sts()
              
    ts = {sb:v for  sb,v in zip(['yarara_drs','yarara_mad','yarara_shell','yarara_color','yarara_empca'],[vec_ref, vec_lbl, vec_shell, vec_color, vec_lbl2])}
    
    file_base_vec = pd.read_pickle(sts.dir_root+'KEPLERIAN/Vectors_fitted.p')
    for name in list(ts.keys()):
        base_vec = None
        photon_noise = np.nanmedian(rv_std_ins)#'auto'
        sb = 'matching_'+name.split('_')[1]
        if name=='yarara_drs':
            vec = vec_ref.copy()        
        else:
            vec = vec_lbl.copy()
        if sb in file_base_vec.keys():
            base_vec = np.array(file_base_vec[sb]['components'])

        sts.periodogram_l1(vec, base_vec=base_vec, name_ext='_'+name, photon_noise=photon_noise, sort_val='period', p_min=p_min, fap_min=int(np.log10(fap/100)), filter_harmonics=0.03)
        ts[name].l1_table = vec.l1_table
        plt.close('all')

    signal_periods = np.array(ts['yarara_empca'].l1_table['period'])
    if sts.starname=='Sun':
        if len(signal_periods)>5:
            signal_periods = signal_periods[0:5]
    
    sts.keplerian_clean()
        
    for name in list(ts.keys()):
        v = ts[name]
        sts.periodogram_kep(v, photon_noise=rv_std_ins, jitter=0.0, fap=fap, name_ext='_'+name, deg=1, p_min=p_min, periods=list(v.l1_table['period']), name_pre='l1_', fit_ecc=True, periodic=0.25, fit_from='raw', get_back='resolved')
    
    os.system('rm -rf '+sts.dir_root+'KEPLERIAN/Keplerian_l1_yarara_empca*days*png')
    
    baseline = (np.max(vec_ref.x)-np.min(vec_ref.x))
    for period_v2 in np.array(sts.planet_fitted['yarara_empca']['p']):
        if (baseline>10)&(period_v2<2000)&(baseline>period_v2):
            sts.keplerian_test_signal(ts['yarara_empca'],'yarara_empca',period_v2,fap=fap,nb_sim=100,percentage_cv=10,ext='_l1')
    
    myf.pickle_dump(sts.planet_fitted, open(sts.dir_root+'KEPLERIAN/Planets_fitted_table_l1.p','wb'))
    
    sts.keplerian_draw_model(name_ext='_l1')
    
    sts.yarara_add_keplerians(v1='matching_mad',v2='matching_empca',table_to_read='l1',filter_QC=False)

    if close_figure:
        plt.close('all')
        
    stage, time_step = break_func(stage, 'l1_periodogram', time_step)

# =============================================================================
# PERIODOGRAM GLS ITERATIVE
# =============================================================================

if stage==38:
    sts.import_table()
    sts.import_lbl_iter()
    rv_std_sg = 0#sts.star_info['SG']['ARVE']
    rv_std_oscgran = np.array(sts.table.rv_texp_std)
    rv_std_ins = np.sqrt(0.70**2 + rv_std_sg**2 + rv_std_oscgran**2) 
    #sts.keplerian_push_candidates()
    
    p_min = 2
    fit_from = 'res'
    deg = 0
    
    vec_shell = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_shell','rv')    
    vec_color = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_color','rv')    
    vec_lbl2 = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname, 'matching_empca', 'rv')
    vec_lbl = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname, 'matching_mad', 'rv')
    vec_ref = sts.import_dace_sts()
              
    ts = {sb:v for  sb,v in zip(['yarara_drs','yarara_mad','yarara_shell','yarara_color','yarara_empca'],[vec_ref, vec_lbl, vec_shell, vec_color, vec_lbl2])}

    sts.keplerian_clean() 
    sts.import_transit_model()
    sts.import_planet()
    for name in list(ts.keys()):
        sts.periodogram_kep(ts[name], photon_noise=rv_std_ins, jitter=0.0, 
                            fap=fap, name_ext='_'+name, deg=deg, 
                            p_min=p_min, fit_ecc=False, 
                            fit_from = fit_from,
                            periodic=0.25)

    ts['yarara_mad'].rv_residues.rms_w()
    ts['yarara_empca'].rv_residues.rms_w()
    sts.yarara_star_info(RV_rms=['YV1',np.round(ts['yarara_mad'].rv_residues.rms,2)])
    sts.yarara_star_info(RV_rms=['YV2',np.round(ts['yarara_empca'].rv_residues.rms,2)])
    ts['yarara_mad'].rv_residues.export(sts.dir_root+'KEPLERIAN/RV_residual_YV1.csv',format='csv',columns=['jdb','rv','rv_std','qc'])
    ts['yarara_empca'].rv_residues.export(sts.dir_root+'KEPLERIAN/RV_residual_YV2.csv',format='csv',columns=['jdb','rv','rv_std','qc'])

    os.system('rm -rf '+sts.dir_root+'KEPLERIAN/Keplerian_yarara_empca*days*png')
    baseline = (np.max(vec_ref.x)-np.min(vec_ref.x))
    for period_v2 in np.array(sts.planet_fitted['yarara_empca']['p']):
        if (baseline>10)&(period_v2<2000)&(baseline>period_v2):
            sts.keplerian_test_signal(vec_lbl2,'yarara_empca',period_v2,fap=fap,nb_sim=100,percentage_cv=10)

    sts.keplerian_draw_model()

    myf.pickle_dump(sts.planet_fitted, open(sts.dir_root+'KEPLERIAN/Planets_fitted_table_iter.p','wb'))

    sts.yarara_add_keplerians(v1='matching_mad',v2='matching_empca',table_to_read='iter')

    sts.import_photometry()
    sts.light_curve_periodogram(name='yarara_empca')
    
    vec_lbl2.planet_fitted = sts.planet_fitted['yarara_empca'].sort_values(by='k',ascending=False)
    signal_periods = np.array(vec_lbl2.planet_fitted['p'])
    
    sts.planet_simu_absorption(planet=signal_periods)
        
    sts.import_dace_summary(bin_length=bin_length)

    if sts.planet:
        sts.keplerian_clean()
        sts.import_planet()
        true_p = sts.planet_params['period']
        
        for name in list(ts.keys()):
            sts.periodogram_kep(ts[name], photon_noise=rv_std_ins, jitter=0.0, fap=fap, name_ext='_'+name, deg=0, p_min=p_min, periods=list(true_p), name_pre='injected_', fit_ecc=False, species=np.array(sts.table['ins']), periodic=0.25)

        sts.yarara_periodogram_map(mask=None, p_min=p_min, ofac=10, planet=true_p, alias = None, period_split=7, fap=1, photon_noise=0.3, vmax=1, plot_1day=False)
        
        sts.yarara_keplerian_chain('CCF_kitcat_mask_'+sts.starname, time_detrending=0, fix_phases=True) #auto detection of p in the function                         
        sts.yarara_keplerian_chain('CCF_kitcat_mask_'+sts.starname, time_detrending=0, fix_phases=False) #auto detection of p in the function                         

    sts.keplerian_get_component()
    for name,v in zip(['_drs','_v1','_v2','_shell','_color'],[vec_ref, vec_lbl, vec_lbl2, vec_shell, vec_color]):
        v.y += sts.keplerian_full.y
        sts.export_to_dace(v,ext=name, ccf_dico=['matching_diff','matching_mad'][int(name!='_drs')])
        v_unbinned = sts.convert_unbinned(v)
        v_unbinned.export_to_dace(sts.dir_root+'KEPLERIAN/'+sts.starname+'_yarara'+name+'_unbinned_timeseries.rdb',species=[sts.instrument]*len(v_unbinned.x))

    mag = sts.yarara_finch(proxy_name='MHK_cleaned2',load_archive = 'proxy_mhk',x_unit='years',predict='today')

    sts.yarara_ID_card()#ins='INS_MERGED')
    sts.yarara_merge_ins_summary()

    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'gls_periodogram', time_step, offset=1)
    
if stage==39:

    rv_std_sg = np.array(sts.table['rv_texp_std'])

    sts.planet_fitted = {}

    instruments = glob.glob(root+'/Yarara/%s/data/s1d/*'%(sts.starname))
    instruments = np.array([i.split('/')[-1] for i in instruments])
    instruments = instruments[[len(i.split('_'))==1 for i in instruments]]

    save = []
    stats = []
    for i in instruments:
        path = root+'/Yarara/%s/data/s1d/%s/WORKSPACE/Analyse_summary.p'%(sts.starname,i)
        if os.path.exists(path):
            tab = pd.read_pickle(path)
            save.append(tab)
            stats.append([i,len(np.unique(tab['jdb'].astype('int')))])
    save = pd.concat(save)
    save = save.sort_values(by='jdb')
    myf.pickle_dump(save, open(root+'/Yarara/%s/data/s1d/INS_MERGED/WORKSPACE/Analyse_summary.p'%(sts.starname),'wb'))

    stats = pd.DataFrame(stats,columns=['ins','nb_night'])
    stats = stats.sort_values(by='nb_night',ascending=False).reset_index(drop=True)
    ref_instrument = stats['ins'][0]

    file_ref = root+'/Yarara/%s/data/s1d/%s/STAR_INFO/Stellar_info_%s.p'%(sts.starname,ref_instrument,sts.starname)
    ref = pd.read_pickle(file_ref)

    for kw1,kw2 in zip(['Rv_sys','Mstar','Rstar','Teff','Log_g','FeH','RV_rms','RV_rms'],['YARARA','YARARA','YARARA','YARARA','YARARA','YARARA','photon','RV0']):
        ref[kw1][kw2+'('+myv.ins_code[sts.instrument]+')'] = ref[kw1][kw2]
        del ref[kw1][kw2]

    for i in np.array(stats['ins'][1:]):
        f = root+'/Yarara/%s/data/s1d/%s/STAR_INFO/Stellar_info_%s.p'%(sts.starname,i,sts.starname)
        file_open = pd.read_pickle(f)
        ins = f.split('/STAR_INFO')[0].split('/')[-1]
        for kw1,kw2 in zip(['Rv_sys','Mstar','Rstar','Teff','Log_g','FeH','RV_rms','RV_rms'],['YARARA','YARARA','YARARA','YARARA','YARARA','YARARA','photon','RV0']):
            try:
                ref[kw1][kw2+'('+myv.ins_code[ins]+')'] = file_open[kw1][kw2]
            except:
                pass
    
    myf.pickle_dump(ref, open(root+'/Yarara/%s/data/s1d/INS_MERGED/STAR_INFO/Stellar_info_%s.p'%(sts.starname,sts.starname),'wb'))

    
    for version in ['YV0','YV1','YV2']:
        save = [] ; files_yv1 = glob.glob(root+'/Yarara/%s/data/s1d/*/KEPLERIAN/RV_%s.csv'%(sts.starname,version))
        species = []
        for offset,f in enumerate(files_yv1):
            instrument = f.split('/s1d/')[1].split('/')[0]
            file_yv1 = pd.read_csv(f,index_col=0)
            yerr = np.array(file_yv1['rv_std'])
            rv_ins = myv.ins_std[instrument]
            yerr = np.sqrt(rv_ins**2 + rv_std_sg**2 + yerr**2) 
            vec = myc.tableXY(np.array(file_yv1['jdb']),np.array(file_yv1['rv']),yerr)
            vec.mask_qc = np.array(file_yv1['qc']).astype('bool')
            save.append([np.array(file_yv1['jdb']),vec.y,vec.yerr,vec.mask_qc])
            species.append([instrument]*len(vec.x))
        save = np.hstack(save)
        species = np.hstack(np.array(species))
        species = species[np.argsort(save[0])]
        
        save = save[:,np.argsort(save[0])]
        yv1 = myc.tableXY(save[0],save[1],save[2])
        yv1.mask_qc = save[3].astype('bool')
        plt.subplot(2,1,1) ; ax = plt.gca() ; yv1.plot(species=species)

        species = species[yv1.mask_qc]
        save = save[:,yv1.mask_qc]
        yv1.masked(yv1.mask_qc)
        
        table_kep = myf.touch_pickle(root+'/Yarara/%s/data/s1d/%s/KEPLERIAN/table_keplerians.p'%(sts.starname,sts.instrument))

        base_vec = [species==s for s in np.unique(species)]
        if len(table_kep):
            print(table_kep)
            for pi in np.array(table_kep['p']):
                vector = myc.tableXY(yv1.x,0*yv1.x,0*yv1.x)
                vector.evaluate_keplerian(table_kep.loc[table_kep['p']==pi])
                base_vec.append(vector.keplerian.y)
        base_vec = np.array(base_vec)

        yv1.fit_base(base_vec)
        plt.subplot(2,1,2,sharex=ax) ; yv1.vec_residues.plot(species=species)

        if len(table_kep):
            table_kep['k'] = np.array(table_kep['k']).astype('float')*yv1.coeff_fitted[-len(table_kep):]
            print(table_kep)

        sts.periodogram_l1(
            yv1.vec_residues,
            name_ext='_MERGED_%s'%(version),
            photon_noise=0.5,
            sort_val='period',
            p_min=2,
            fap_min=int(np.log10(1/100)),
            species=species,
            filter_harmonics=0.03)

        sts.periodogram_kep(
            yv1.vec_residues, 
            photon_noise=0.0, 
            jitter=0.0, 
            fap=1, 
            name_ext='_MERGED_%s'%(version), 
            deg=0, 
            p_min=2, 
            nb_planet=4,
            fit_ecc=False, 
            periodic=0.25)

        match = myf.match_nearest(yv1.vec_residues.x,yv1.vec_residues.rv_residues.x)[:,0].astype('int')
        species = species[match]
        yv1.vec_residues.rv_residues.export(sts.dir_root+'KEPLERIAN/RV_residual_MERGED_%s.csv'%(version),format='csv',columns=['jdb','rv','rv_std','qc'],species=species)
        
        match = myf.match_nearest(yv1.x,yv1.vec_residues.rv_residues.x)[:,0].astype('int')
        species = species[match]
        yv1.vec_residues.rv_residues.export(sts.dir_root+'KEPLERIAN/RV_residual_MERGED_%s.csv'%(version),format='csv',columns=['jdb','rv','rv_std','qc'],species=species)

        if len(table_kep):
            sts.planet_fitted['MERGED_%s'%(version)] = pd.concat([table_kep,sts.planet_fitted['MERGED_%s'%(version)]])

    myf.pickle_dump(sts.planet_fitted, open(sts.dir_root+'KEPLERIAN/Planets_fitted_table_MERGED.p','wb'))

    os.system('mv '+root+'/Yarara/%s/data/s1d/%s/KEPLERIAN/*MERGED* '%(sts.starname,sts.instrument)+root+'/Yarara/%s/data/s1d/INS_MERGED/KEPLERIAN/'%(sts.starname))

    stage, time_step = break_func(stage, 'simu_detection', time_step)

# =============================================================================
# PRODUCE QC FILE YARARA
# =============================================================================

if stage==40:  
    try:
        os.system('touch '+root+'/Yarara/'+star+'/data/s1d/YARARA_LOGS/'+ins+'/yarara_finished.txt')
        print(' [INFO] YARARA reduced correctly up to the end !\n')
    except:
        print(' [WARNING] Cannot save the qc file yarara \n')
    
if stage==41:    
    sts.yarara_analyse_summary(rm_old=True)


if stage==42:

    dust = sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', add_map=['activity'], save=False, rv_range = None, delta_window=5, ccf_oversampling=3,ext_image_name='comp_YA')     

    os.system('rm '+sts.dir_root+'DETECTION_LIMIT/*')
    vec_lbl2 = sts.import_ccf_timeseries('LBL_kitcat_mask_'+sts.starname,'matching_empca','rv')
    vec_ref = sts.import_dace_sts()
    rv_std_ins = 0.70

    sts.keplerian_get_component()
    model_prefitted = sts.keplerian_model.y
    for v in [vec_ref, vec_lbl2]:
        v.species_recenter(species=sts.table['ins'],ref=0) 
        v.y+=model_prefitted

    sts.periodogram_kep(vec_lbl2, photon_noise=rv_std_ins, jitter=0.00, 
                        fap=fap, name_ext='_yarara_v2_lbl', deg=2, 
                        p_min=p_min, fit_ecc=False, species=sts.table['ins'], 
                        periodic=0.25) 
    
    final_model = myc.tableXY(sts.table['jdb'],0*sts.table['jdb'],0*sts.table['jdb'])
    final_model.evaluate_keplerian(sts.planet_fitted['yarara_v2_lbl'])
    
    vec_ref.y-=final_model.keplerian.y
    vec_lbl2.y-=final_model.keplerian.y

    ins_stability = 0.7
    vec_white = vec_lbl2.copy() ; vec_white.y*=0 ; vec_white.y+=np.random.randn(len(vec_white.y))*ins_stability
    
    nb_phase = 36
    fap = 0.99
    k = myf.my_ruler(0.1, 5, 0.05, 0.4)
    p = myf.my_ruler(2.9, 2000, 0.1, 50)
    tresh_diff = 0.2
    tresh_phase = 0.2
    photon_noise = 0.7
    degree_detrending = 2
    button_phi = 1
    button_k = 1
    highest = False

    sts.simu_detection_limit2(vec_lbl2, ext='_yarara_v2_lbl', photon_noise = photon_noise, degree_detrending = degree_detrending,
                            nb_phase = nb_phase, fap = fap, k = k, p = p,
                            tresh_diff = tresh_diff, tresh_phase = tresh_phase,
                            button_phi = button_phi, button_k = button_k, highest = highest)  

    sts.simu_detection_limit2(vec_ref, ext='_drs', photon_noise = photon_noise, degree_detrending = degree_detrending,
                            nb_phase = nb_phase, fap = fap, k = k, p = p,
                            tresh_diff = tresh_diff, tresh_phase = tresh_phase,
                            button_phi = button_phi, button_k = button_k, highest = highest)   

    sts.simu_detection_limit2(vec_white, ext='_white', photon_noise = photon_noise, degree_detrending = degree_detrending,
                            nb_phase = nb_phase, fap = fap, k = k, p = p,
                            tresh_diff = tresh_diff, tresh_phase = tresh_phase,
                            button_phi = button_phi, button_k = button_k, highest = highest)   
    
    sts.plot_detection_limit2(file_ref=None, 
                            file=None, 
                            Mstar=None, 
                            overfit=1, 
                            color_line='C0',
                            cmap='cubehelix',
                            yscale='log',
                            levels = [1,3,5,10],
                            planet_fitted = sts.planet_fitted['yarara_v2_lbl'],
                            y_axis='K')

    stage, time_step = break_func(stage, 'simu_detection', time_step)

if stage==43:
    sts.yarara_ardent(NlocalCPU=20, force_reduction_stab=True, force_reduction_rv=True)


# =============================================================================
# SAVE TIME
# =============================================================================

myr.print_iter(time.time() - begin)

try:
    sts.plot_info_reduction(kw='yarara_%.0f_%.0f'%(stage_init,stage_break))
except:
    pass

# =============================================================================
# EXTRA
# =============================================================================

if stage==47:
    sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, pmax=100, rhk=1, ca2=0, ha=1, h=0, wb=0, mg1=0, nad=0, bis=0, cb=0, fwhm=1, vspan=1, rv=1)
    sts.yarara_compute_vsini(offset=True)
    sts.yarara_compute_vsini()
    sts.yarara_gyrochro()
    plt.close('all')

if stage==48:
    harps_mask = sts.yarara_ccf(mask=sts.mask_harps, ccf_oversampling=1, plot=True, save=True, rv_range=None) 
    sts.yarara_master_ccf('matching_diff',name_ext='_mask_HARPS')

        
if stage==79:

    output = sts.yarara_ccf(
        mask = 'kitcat_mask_'+sts.starname+'.p',
        mask_name = None,
        plot = False,
        sub_dico = 'matching_mad',
        save = False, 
        rv_range = None,  
        ccf_oversampling = 1, 
        add_map = ['activity'],
        save_ccf_profile = True,
        ccf_name = 'matching_instrument',
        color_penality = False,
        )
    
    

if stage==49: #yarara iter
    sts.import_table()
    rv_std_ins = 0.70
    
    vec_lbl = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname, 'matching_mad', 'rv')
    
    model_prefitted = np.array(sts.table['rv_shift'])*1000
    secular_drift = np.array(sts.table['rv_sec'])
    night_drift = np.array(sts.table['rv_sec'])

    sts.keplerian_get_component()
    model_trend = sts.keplerian_trend_model.y
    model_prefitted = sts.keplerian_model.y
    vec_lbl.species_recenter(species=sts.table['ins'],ref=0) 
    vec_lbl.y+=model_prefitted
          
    # get the noise level from GLS iteratif
    sts.periodogram_kep(vec_lbl, photon_noise=rv_std_ins, jitter=0.0, 
                        fap=fap, name_ext='_yarara_empca', deg=2, 
                        p_min=p_min, fit_ecc=False, species=sts.table['ins'], 
                        periodic=0.25)
    
    sts.keplerian_clean()

    vec_lbl.rv_residues.rms_w()
    photon_noise = np.round(myf.mad(vec_lbl.rv_residues.y),2)

    file_base_vec = pd.read_pickle(sts.dir_root+'KEPLERIAN/Vectors_fitted.p')
    base_vec = np.array(file_base_vec['matching_empca']['components'])
    base_vec_std = np.array(file_base_vec['matching_empca']['components_std'])

    # get the periods from L1 iteratif
    sts.periodogram_l1(vec_lbl, base_vec=base_vec, name_ext='_yarara_empca', photon_noise=photon_noise, sort_val='period', p_min=p_min, fap_min=int(np.log10(fap/100)), species=sts.table['ins'],filter_harmonics=0.00)

    sts.yarara_add_keplerians(periods=list(vec_lbl.l1_table['period']),from_data=False,ext='1')

    sts.import_dico_tree()

    ref = sts.dico_tree.loc[sts.dico_tree['dico']=='matching_empca','dico_used'].values[0]
    ref_nb = sts.dico_tree.loc[sts.dico_tree['dico']==ref,'step'].values[0]
    number = sts.dico_tree.loc[sts.dico_tree['dico']=='matching_empca','step'].values[0]
    
    #refit the empca dictionnary uncluding the penalised periods
    sts.yarara_correct_v2(base_vec, base_vec_std, 'matching_mad', number-ref_nb-1, 
                        kw_sub_dico='empca', DBD=False, product=product_v2, 
                        kw_dico='lbl_iter', min_r_percentile=25, alpha_crit=1, 
                        z_crit=0.25, time_detrending=0, grid_simu='large',
                        condition_satisfied=bool(len(base_vec)))

    vec_lbl2 = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname, 'matching_empca', 'rv')
    vec_lbl2.species_recenter(species=sts.table['ins'],ref=0) 
    vec_lbl2.y+=model_prefitted

    # get the noise level from GLS iteratif
    sts.periodogram_kep(vec_lbl2, photon_noise=rv_std_ins, jitter=0.0, 
                        fap=fap, name_ext='_yarara_empca', deg=2, 
                        p_min=p_min, fit_ecc=False, species=sts.table['ins'], 
                        periodic=0.25)

    os.system('rm -rf '+sts.dir_root+'KEPLERIAN/Keplerian_yarara_empca*days*png')
    for period_v2 in np.array(sts.planet_fitted['yarara_empca']['p']):
        sts.keplerian_test_signal(vec_lbl2,'yarara_empca',period_v2,fap=fap,nb_sim=100,percentage_cv=10)

    tab1 = sts.planet_fitted['yarara_empca']
    qc_kw = myf.string_contained_in(list(tab1.keys()),'QC')[1]
    if len(qc_kw):
        qc1 = np.product(tab1[qc_kw],axis=1).astype('bool')
        tab1 = tab1[qc1]

    sts.yarara_add_keplerians(periods=list(tab1['p']),from_data=False,ext='2')

    stage, time_step = break_func(stage, 'yarara_iter_kep', time_step)


if stage==50: #yarara iter

    if product_v2=='s1d':
        chain = ['mad','shell','slice','color','empca']
    else:
        ['mad','shell','detector','slice','color','empca']

    sts.plot_basis_fitted()
    sts.import_dico_tree()

    if fast:
        grid_simu = 'large'
    else:
        grid_simu = 'fine'

    for i in np.arange(1,len(chain)):
        sub_dico = chain[i]
        previous_sb = chain[i-1]
        ref = sts.dico_tree.loc[sts.dico_tree['dico']=='matching_'+sub_dico,'dico_used'].values[0]
        ref_nb = sts.dico_tree.loc[sts.dico_tree['dico']==ref,'step'].values[0]
        number = sts.dico_tree.loc[sts.dico_tree['dico']=='matching_'+sub_dico,'step'].values[0]

        base = sts.full_basis['matching_'+sub_dico]['components']
        base_std = sts.full_basis['matching_'+sub_dico]['components_std']
                
        sts.yarara_correct_v2(base, base_std, 'matching_'+previous_sb, number-ref_nb-1, 
                            kw_sub_dico=sub_dico, DBD=False, product=product_v2, 
                            kw_dico='lbl_iter', min_r_percentile=25, alpha_crit=1, 
                            z_crit=0.25, time_detrending=0, grid_simu=grid_simu,
                            condition_satisfied=bool(len(base)))


if stage==74:
    #27.318678820987667
    sts.yarara_get_moon_rv(obs_loc)
    sts.import_table()
    moon2 = np.array(sts.table.rv_moon)
    berv = np.array(sts.table.berv)
    sts.yarara_time_variations(wave_min=5500,wave_max=5600,sub_dico='matching_thar',berv_shift=moon2)
    
if stage==75:
    sts.yarara_exploding_pickle()

if stage==51: #form the database for the slice master production
    nb_comp_color = 5
    fap = 0.1
    kw_dico = 'lbl_iter'
    sub_dico1, sub_dico2 = [('matching_shell','matching_color'),('matching_color','matching_empca')][0]
    alpha_crit = 1 #1% of significance alpha
    z_crit = 0.25
    
    if sub_dico2=='matching_color':
        sts.lbl_pca(reduction='pca', sub_dico=sub_dico1, kw_dico=kw_dico, col=0, nb_comp_kept=nb_comp_color, ordering='var_lbl',
                    ext='_color', color_residues='k', contam_training=True, recenter=True, standardize=True, wave_bins=4, depth_bins=0,
                    snr_min=0.5)    
    else:
        sts.lbl_pca(reduction='pca', sub_dico=sub_dico1, kw_dico=kw_dico, col=0, nb_comp_kept=nb_comp_color, ordering='var_lbl',
                ext='_empca', color_residues='k', contam_training=True, recenter=True, standardize=True, wave_bins=0, depth_bins=0)    
    
        
    base = [sts.base_vec_pca[:,j] for j in range(nb_comp_color)]
                
    sts.yarara_ccf_fit(sub_dico2, sub_dico = sub_dico1, proxies = base, time_detrending = 0, save_in_raw=False)
    sts.lbl_fit_vec(sub_dico2, sub_dico = sub_dico1, kw_dico = kw_dico, base_vec = base, time_detrending = 0, add_step = 0, save_database=True)
    sts.lbl_kolmo_cat(base, sub_dico=sub_dico2, kw_dico = kw_dico, alpha_kolmo=alpha_crit, z_lim = z_crit, ext=sub_dico2, depth_var = 'depth_rel')
    sts.lbl_xgb_cat(sub_dico=sub_dico2, kw_dico=kw_dico, analysis='all', var='r', percentile=20, Plot=True, my_dpi=192) 
    sts.lbl_xgb_cat(sub_dico=sub_dico2, kw_dico=kw_dico, analysis='all', var='s', percentile=20, Plot=True, my_dpi=192) 
    plt.close('all')

    vec_color = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,sub_dico1,'rv')    
    vec_color.fit_base(sts.base_vec_pca.T)
    
    components = [myc.tableXY(sts.table.jdb,i,j) for i,j in zip(vec_color.coeff_fitted[0:nb_comp_color,np.newaxis]*sts.base_vec_pca.T[0:nb_comp_color],vec_color.coeff_fitted_std[0:nb_comp_color,np.newaxis]*np.ones((nb_comp_color,len(vec_color.x))))]
    plt.figure(figsize=(18,9))
    for i in np.arange(nb_comp_color):
        plt.subplot(2,nb_comp_color,i+1+nb_comp_color)
        p = np.hstack([sts.matrix_corr_lbl['pixels_l1'],sts.matrix_corr_lbl['pixels_l2']])
        w = np.hstack([sts.matrix_corr_lbl['wave'],sts.matrix_corr_lbl['wave']])
        c = np.hstack([sts.matrix_corr_lbl['s_proxy_%.0f'%(i+1)],sts.matrix_corr_lbl['s_proxy_%.0f'%(i+1)]])
        r = np.hstack([sts.matrix_corr_lbl['r_proxy_%.0f'%(i+1)],sts.matrix_corr_lbl['r_proxy_%.0f'%(i+1)]])
        c-=np.nanmedian(c)
        c/=np.nanstd(c)
        
        m = p!=0
        p = p[m] ; w = w[m] ; c = c[m] ; r = r[m]
        order = np.argsort(abs(r)) ; p = p[order] ; w = w[order] ; c = c[order] ; r = r[order]
        lim = np.nanmax([abs(np.nanpercentile(c,2.5)),np.nanpercentile(c,97.5)])
        plt.scatter(p,w,c=c,cmap='seismic',vmin=-2,vmax=2,alpha=0.8,s=20)
        plt.title(r'Z score $(\alpha_%s)$'%(i+1),fontsize=14)
        #ax = plt.colorbar(pad=0)
        
        #ax.ax.set_ylabel(r'Z score $(\alpha_%s)$'%(i+1),fontsize=15)
        
        plt.xlabel('Pixel',fontsize=14)
        if not 0:
            plt.ylabel(r'Wavelength $\lambda$ [$\AA$]',fontsize=14)
        for j in [512*i for i in range(1,8)]:
            plt.axvline(x=j,color='k',ls='--',alpha=0)
        plt.axhline(y=5310,color='k',ls='--',alpha=1)
        plt.subplot(4,nb_comp_color,i+1+nb_comp_color)
        components[i].periodogram(Norm=True,level=1-fap/100) 
        plt.ylim(0,None)
        plt.subplot(4,nb_comp_color,i+1)
        plt.title('rms : %.0f cm/s'%(np.std(components[i].y)*100),fontsize=14)
        components[i].null()
        components[i].y*=100
        #components[i].plot(capsize=0)
        plt.scatter(components[i].x,components[i].y,s=20,color='k')
        myf.plot_TH_changed(color='r',ls='--',time=vec_color.x)
        plt.xlim(np.min(vec_color.x)-40,np.max(vec_color.x)+40)
        plt.xlabel('Time - 2,400,000 [days]',fontsize=14)
        plt.ylabel(r'$<\alpha_%.0f>\cdot PC_%.0f$ [cm/s]'%(i+1,i+1),fontsize=14)
    plt.subplots_adjust(left=0.05,right=0.95,top=0.95,bottom=0.07,hspace=0.4,wspace=0.45)
    plt.savefig('/Users/cretignier/Documents/Yarara/database/%s/PCA_%s_%s.png'%(sts.instrument,sub_dico2,sts.starname))


# =============================================================================
# MERGE INSTRUMENT
# =============================================================================

if stage==52:
    sts.yarara_atmos_comparative()
    sts.yarara_correct_continuum_absorption(model=None, T=None, g=None)
    try:
        sts.yarara_ca2_cleaned2()
        sts.yarara_activity_mhk(fit_model='amp')
    except:
        sts.yarara_ca2_cleaned2(sub_dico='matching_diff')
        sts.yarara_activity_mhk(sub_dico='matching_diff',fit_model='amp')
    mag = sts.yarara_finch(proxy_name='MHK_cleaned2',load_archive = 'proxy_mhk',x_unit='years',predict='today')
    mag = sts.yarara_finch(proxy_name='MHK_cleaned',load_archive = 'proxy_mhk',trend_degree=0,automatic_fit=False,offset_instrument='no!')


if stage==53:
    #sts.yarara_db_query()
    #sts.yarara_check_rv_sys()
    #sts.yarara_iron_lines(reference='snr')
    #sts.yarara_iron_lines()
    #sts.yarara_activity_index(sub_dico='matching_diff', continuum = 'linear')
    #sts.yarara_atmos_xgb_spectroscopy()

    sts.yarara_correct_continuum_absorption(model=None, T=None, g=None)
    sts.yarara_ca2_cleaned2(sub_dico='matching_cosmics')
    sts.yarara_activity_mhk(sub_dico='matching_cosmics',fit_model='amp')
    mag = sts.yarara_finch(proxy_name='MHK_cleaned2',load_archive = 'proxy_mhk',trend_degree=0,automatic_fit=False,offset_instrument='no!',predict='today')
    #sts.yarara_check_rv_sys()

    #harps_mask = sts.yarara_ccf(sub_dico='matching_diff', mask=sts.mask_harps, ccf_oversampling=1, plot=True, save=True, rv_range=None) 
    #sts.yarara_statistic(sub_dico='matching_diff',ext_num='X',rv_label='YV0',ccf_mask='CCF_'+sts.mask_harps,match_drs_ylim=False)

    #sts.yarara_statistic(sub_dico='matching_mad',ext_num='2',rv_label='YV1')
    #sts.yarara_statistic(sub_dico='matching_empca',ext_num='3',rv_label='YV2')
    
    #sts.yarara_ID_card()

if stage==54:
    mag = sts.yarara_finch(proxy_name='MHK_cleaned2',load_archive = 'proxy_mhk',trend_degree=0,automatic_fit=False,offset_instrument='no!',predict='today')
    sts.yarara_ID_card()

if stage==55:
    sts.ccf_order_per_order('kitcat_mask_'+sts.starname+'.p',sub_dico='matching_diff',color=0)
    sts.ccf_order_per_order(sts.mask_harps,sub_dico='matching_diff',color=1)
    sts.ccf_order_per_order('kitcat_mask_'+sts.starname+'.p',sub_dico='matching_mad',color=2) 
    plt.show()
    plt.savefig(sts.dir_root+'IMAGES/CCF_order_by_order.png')
    
if stage==56:
    sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, pmax=100, rhk=1, ca2=0, ha=1, h=0, wb=0, mg1=0, nad=0, bis=0, cb=0, fwhm=1, vspan=1, rv=1)
    sts.yarara_polar_rotation(windows=None)
    
    mask2 = sts.yarara_get_best_mask(sub_dico='matching_empca',poly_deg=2)
    vec_lbl2 = sts.import_ccf_timeseries(mask2,'matching_empca','rv')         
    sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, pmax=100, rhk=1, ca2=0, ha=0, h=0, wb=1, mg1=0, nad=0, bis=1, cb=0, rv=vec_lbl2, ext='2')

if stage==45:
    if len(glob.glob(sts.dir_root+'WORKSPACE/RASSINE*.p')):
        sts.yarara_analyse_summary(rm_old=True)

if stage==76: 
    sts.yarara_CaII_ghost_analysis(drs_version=drs_version, force=Number)

if stage==57:
    sts.update_basis_fitted()


if stage==58:
    sts.lbl_fit_sinus_film(period = myf.my_ruler(10,55,0.1,0.25), frequency = np.linspace(1/400,1/10,2000), 
                   sub_dico=['matching_pca'], seasons=[0], good_morpho=False, kw_dico='lbl', col=0,
                   color_axis='line_depth', radial_axis='r_corr', cmax=1, cmin=0,  bbox=(0.15, -0.2),
                   fit_lbl=True, loop=0, delay=10, planet = [0,26,np.pi],circle=[0.0,'r','-',2], hist=72, kde=False)

    sts.lbl_fit_sinus_film(period = myf.my_ruler(10,55,0.1,0.25), frequency = np.linspace(1/400,1/10,2000), 
                   sub_dico=['matching_pca'], seasons=[0], good_morpho=False, kw_dico='dbd', col=0,
                   color_axis='line_depth', radial_axis='r_corr', cmax=1, cmin=0,  bbox=(0.15, -0.2),
                   fit_lbl=True, loop=0, delay=10, planet = [0,26,np.pi],circle=[0.0,'r','-',2], hist=72, kde=False)    
    
    
if stage==59:
    sub_dico=sub_dico_to_analyse
    
    sts.import_table()
    sts.import_lbl_iter()
    valid_lines = np.array(sts.lbl_iter['matching_morpho']['catalog']['valid'])
    deg=0
    
    if (np.max(sts.table.jdb) - np.min(sts.table.jdb))>(2*365.25):
        fig = plt.figure(figsize=(16,7))
        mat_2,dust = sts.lbl_fit_sinus(365.25,sub_dico=sub_dico,kw_dico='lbl_iter',subplot_name=[fig,122],season=0, cmax=10, color_axis='K', deg=deg, plot_proxies=False, kde=False, light_title='After YARARA', legend=False, valid_lines=valid_lines, fontsize=16, pfont=13, rfont=13)
        plt.subplots_adjust(left=0.04,right=0.97,top=0.89,bottom=0.10)
        plt.close()
        
        mat_2['star'] = sts.starname
        mat_2['instrument'] = sts.instrument    
        
        file = sts.directory.split('Yarara/')[0]+'Yarara/statistics/'
        if not os.path.exists(file):
            os.system('mkdir '+file)
        
        if not os.path.exists(file+'1year_'+sub_dico+'.csv'):
            table2 = mat_2
        else:
            table2 = pd.read_csv(file+'1year_'+sub_dico+'.csv',index_col=0)
            loc = np.where((table2['star']==sts.starname)&(table2['instrument']==sts.instrument))[0]
            if len(loc):
                kept = np.setdiff1d(np.arange(len(table2)),loc)
                table2 = table2.loc[kept].reset_index(drop=True)
            
            table2 = pd.concat([table2,mat_2])
            
        table2 = table2.reset_index(drop=True)
        table2.to_csv(file+'1year_'+sub_dico+'.csv')
    
if stage==61:
    sts.yarara_activity_mhk(sub_dico='matching_cosmics',fit_model='amp')


if stage==62:
    for a,b in zip([1,2,5,3,5,2,4],[1,2,4,3,2,5,'xavier']):
        save = sts.lbl_detector(sub_dico='matching_mad', ncutx=a, ncuty=b, cutt=None, alpha=0.5, rv_lim=19,
                                pre='_%s'%(sts.instrument), periodogram=True, file_ext='png',
                                kw_dico='lbl_iter',product='e2ds',axis_y_var='K',
                                col=0)

if stage==63:
    # sts.yarara_activity_index(sub_dico='matching_psf', continuum = 'linear', substract_map=['ghost_a','ghost_b','thar','mad','stitching','smooth'])
    #sts.yarara_stellar_atmos(sub_dico='matching_diff', reference='master', continuum='linear') #sub_dico only for errorbars
    #sts.yarara_teff_spectroscopic(sub_dico='matching_mad',master='master')
    
    if True:
        plt.close('all')
        sts.yarara_activity_mhk(fit_model='peak')
        plt.close('all')
        sts.yarara_activity_mhk(fit_model='full')
        plt.close('all')
    sts.yarara_activity_mhk(fit_model='amp')
    plt.close('all')

if stage==68:
    sts.keplerian_get_component()

    v = sts.import_ccf_timeseries('CCF_'+sts.mask_harps,'matching_diff','rv')
    v.y += sts.keplerian_full.y
    sts.export_to_dace(v,ext='_v0_ccf',ccf_dico='matching_diff')

    v = sts.import_dace_sts()
    v.y += sts.keplerian_full.y
    sts.export_to_dace(v,ext='_drs',ccf_dico='matching_diff')

    v = sts.import_ccf_timeseries('CCF_kitcat_mask_%s'%(sts.starname),'matching_instrument','rv')
    v.y += sts.keplerian_full.y
    sts.export_to_dace(v,ext='_va_ccf',ccf_dico='matching_instrument')

    v = sts.import_ccf_timeseries('CCF_kitcat_mask_%s'%(sts.starname),'matching_mad','rv')
    v.y += sts.keplerian_full.y
    sts.export_to_dace(v,ext='_v1_ccf',ccf_dico='matching_mad')

    vec_shell = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_shell','rv')    
    vec_color = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_color','rv')    
    vec_lbl2 = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname, 'matching_empca', 'rv')
    vec_lbl = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname, 'matching_mad', 'rv')
    vec_ref = sts.import_dace_sts()

    for name,v in zip(['_drs','_v1','_v2','_shell','_color'],[vec_ref, vec_lbl, vec_lbl2, vec_shell, vec_color]):
        v.y += sts.keplerian_full.y
        sts.export_to_dace(v,ext=name, ccf_dico=['matching_diff','matching_mad'][int(name!='_drs')])

    sts.yarara_merge_ins_summary()

if stage==69:
    sts.pickle_protocol(to_protocol=3) 
       
if stage==70:
    sts.import_magicat(rv_range=2)
    sts.import_kitcat()
    kitcat = sts.kitcat['catalogue']

    match = myf.match_nearest(np.array(kitcat['freq_mask0']),np.array(sts.magicat['freq_mask0']))
    magicat_inv = np.setdiff1d(np.arange(len(kitcat)),np.array(match[:,0]).astype('int'))
    kitcat_inv = kitcat.loc[magicat_inv]

    sub_dico = 'matching_mad'
    ccf_output1 = sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico=sub_dico, save=False, rv_range = None, delta_window=5, ccf_oversampling=1)     
    ccf_output2 = sts.yarara_ccf(mask = kitcat, plot=True, sub_dico=sub_dico, save=False, rv_range = None, delta_window=5, ccf_oversampling=1)
    ccf_output3 = sts.yarara_ccf(mask = sts.magicat, plot=True, sub_dico=sub_dico, save=False, rv_range=None, delta_window=5, ccf_oversampling=1) 
    ccf_output4 = sts.yarara_ccf(mask = kitcat_inv, plot=True, sub_dico=sub_dico, save=False, rv_range=None, delta_window=5, ccf_oversampling=1) 

    print(ccf_output1['rv'].rms, ccf_output2['rv'].rms, ccf_output3['rv'].rms, ccf_output4['rv'].rms)



if stage==94:
    sts.yarara_starinfo_database(starname=None)

if stage==95:
    #sts.import_raw()
    #sts.copy_spectrum()
    sts.yarara_simbad_query()
    sts.yarara_simbad_check_coordinates(update=False)
    time.sleep(2)
    sts.yarara_compute_magnitude()

if stage==96:
    sts.yarara_simbad_query()
    sts.yarara_galactic_coordinates()
    plt.close('all')
    sts.yarara_get_seasons(Plot=True,airmass_max=1.5)

if stage==98:
    output = sts.yarara_ccf(mask=sts.mask_harps, 
                            sub_dico='matching_diff', 
                            ccf_oversampling=1, 
                            plot=True, 
                            save=True, 
                            rv_range=None, 
                            save_ccf_profile=True) 

    sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p',
                plot = True,
                sub_dico = 'matching_mad',
                save = True, 
                rv_range = None,  
                ccf_oversampling = 1, 
                add_map = ['activity'],
                save_ccf_profile = True,
                ccf_name = 'matching_instrument')
    

if stage==99:
    #print(' [STEP0] Run: python run_database_yarara.py -t yarara_99_99 -i HARPS03 -s HD128621 -N ?')

    system = [
        'FallChallenge3.csv',
        'FallChallenge1.csv',
        'FallChallenge2.csv',
        'example1.csv',
        'example2.csv',
        'example3.csv',
        'SummerChallenge.csv'][Number]
    
    sts.yarara_inject_planet(system=system)
    print(' [STEP1] Run: python run_database_yarara.py -t yarara_101_101 -i %s -s '%(sts.instrument)+'%s_planet-%s'%(sts.starname,system[:-4]))
    print(' [STEP2] Download: python yarara_load_star.py -s '+'%s_planet-%s'%(sts.starname,system[:-4])+' -l 1 -p 2 -P 1 -i %s'%(sts.instrument))
    print(' [STEP3] Analyse on DACE + Update the candidate model')    
    print(' [STEP4] Run: rsync_yarara22 (push)')    
    print(' [STEP5] Run: python run_database_yarara.py -t yarara -i %s -s '%(sts.instrument)+'%s_planet-%s'%(sts.starname,system[:-4]))


if stage==100:
    sts.yarara_db_query()


if stage==101:
    sts.yarara_analyse_summary(rm_old=True)
    sts.import_table()
    harps_mask = sts.yarara_ccf(sub_dico='matching_diff', mask=sts.mask_harps, ccf_oversampling=1, plot=True, save=True, rv_range=None) 
    sts.yarara_statistic(sub_dico='matching_diff',ext_num='X',rv_label='YV0',ccf_mask='CCF_'+sts.mask_harps,match_drs_ylim=False)
    v = harps_mask['rv'].copy()
    sts.export_to_dace(v,ccf_dico='matching_diff',ext='_v0')


if stage==102:
    systems = ['TauCeti1.csv','TauCeti2.csv','TauCeti3.csv']
    for i in systems:
        sts.yarara_inject_planet(system=i)
    print('python run_database_yarara.py -t yarara -i %s -s '%(sts.instrument)+','.join(['%s_planet-%s'%(sts.starname,i) for i in systems]))
 


if stage==666:
    sts.reset_yarara()

if False:     

    # =============================================================================
    # MORE analysis
    # =============================================================================

    sts.yarara_telluric(sub_dico = 'matching_cosmics', 
                        mask='o2',
                        continuum = 'linear',
                        reference='norm',
                        ratio=True,
                        reference_ratio='master',
                        normalisation='left')   

    sts.yarara_telluric(sub_dico = 'matching_cosmics', 
                        mask='o2',
                        continuum = 'linear',
                        reference=False,
                        ratio=False,
                        normalisation='left')   

    sts.yarara_telluric(sub_dico = 'matching_cosmics', 
                        mask='o2',
                        continuum = 'linear',
                        reference='norm',
                        ratio=True,
                        reference_ratio='model',
                        normalisation='left')   
    
    a,b,c = sts.yarara_map(ratio=True,sub_dico='matching_diff',reference='model',wave_min=6250,wave_max=6300,Plot=False)
    a2,b2,c2 = sts.yarara_map(ratio=True,sub_dico='matching_diff',reference='master',wave_min=6250,wave_max=6300,Plot=False)
    a3,b3,c3 = sts.yarara_map(ratio=False,sub_dico='matching_diff',reference=False,wave_min=6250,wave_max=6300,Plot=False)

    plt.plot(a.T,color='k',alpha=0.01)
    plt.plot(a2.T+0.5,color='g',alpha=0.01)
    plt.plot(a3.T-0.5,color='r',alpha=0.01)


    # =============================================================================
    #     
    # =============================================================================
        
    os.system('run trigger_yarara_harps03.py -b 1000 -i HARPS03 -s HD128621')
    
    save1 = sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_pca', ccf_oversampling=1, rv_range = None, save=False) 
    save2 = sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_pca', ccf_oversampling=1, rv_range = None, save=False) 

    kernel = sts.yarara_create_kernel(sub_dico='matching_activity',wave_min=3900,power_snr=2,save=True,ext='magnetic_cycle')
    sts.yarara_kernel_from_proxy('CaII',sub_dico='matching_pca', substract_map=['stitching','ghost_a','ghost_b','thar','smooth'], r_min=0, wave_min=3900, wave_max=None, power_snr=1, smooth_corr=1,save=False)
    sts.yarara_kernel_from_proxy('WB',sub_dico='matching_smooth', substract_map=[], r_min=0, wave_min=3900, wave_max=None, power_snr=1, smooth_corr=1,save=False)
    
    
    sts.yarara_time_variations(sub_dico='matching_pca',reference='master',substract_map=['stitching','ghost_a','ghost_b','thar','smooth'],Plot=False,proxy_corr='CaII',proxy_detrending=0)
    plt.figure() ; sts.yarara_snr_contam(analysis='snr_limit',sub_dico='matching_activity')
    plt.figure() ; sts.yarara_snr_contam(analysis='snr_limit',sub_dico='matching_activity', slope_vec=sts.slope_corr*sts.std_norm_corr)    
    
    sts.yarara_time_variations(sub_dico='matching_pca',Plot=False,proxy_corr='WB')
    
    sts.yarara_time_variations(sub_dico='matching_smooth',Plot=True,proxy_corr='berv',modulo=365.25,nb_bins=30,wave_min=3000,wave_max=4000)
    


    os.system('run trigger_yarara_harps03.py -b 1000 -i HARPS03 -s HD10700')
    sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_pca', ccf_oversampling=1, rv_range = None, save=True) 
    sts.yarara_kernel_from_proxy('ccf_fwhm',sub_dico='matching_pca', substract_map=['stitching','ghost_a','ghost_b','thar','smooth'], r_min=0, wave_min=4000, wave_max=None, power_snr=1, smooth_corr=1,save=False)


    # =============================================================================
    #     
    # =============================================================================

    ####

    d = sts.keplerian_add_planets('HD109200_planet-SummerChallenge',list_par_kep=[
        [31.9652, 0.9348, 0.0, 0.0, 82.930, 55500, 'C'],
        [10.303750, 0.2275, 0.0, 0.0, 194.940240, 55500, 'C'],        
        [118.377740, 0.0856, 0.0, 0.0, 164.740444, 55500, 'C'],        
        ])

    d = sts.keplerian_add_planets('HD128621_planet-SummerChallenge',list_par_kep=[
        [118.377740, 0.4168, 0.0, 0.0, 164.740444, 55500, 'C'],
        [10.303750, 0.3207, 0.0, 0.0, 194.940240, 55500, 'C'],        
        [32.1593, 1.0169, 0.0, 0.0, 78.701, 55500, 'C'],        
        ])

    d = sts.keplerian_add_planets('HD215152',list_par_kep=[
        [10.86644, 0.8196, 0.0, 0.0, 106.724, 55500, 'C'],
        [7.28269, 0.7635, 0.0, 0.0, 80.203, 55500, 'C'],
        [165.916, 0.6521, 0.0, 0.0, 298.844, 55500, 'C'],
        [25.1927, 0.7443, 0.0, 0.0, 259.701, 55500, 'C'],
        [5.75877, 0.5771, 0.0, 0.0, 320.650, 55500, 'C'],
        ])

    d = sts.keplerian_add_planets('HD128621',list_par_kep=[[29187.636207, 5553.92, 0.524, 232.3, 120.86, 55500, 'P']]) #old
    
    d = sts.keplerian_add_planets('HD128621',list_par_kep=[[29187.636207, 5556.89, 0.524, 232.3, 120.86, 55500, 'P']])

    d = sts.keplerian_add_planets('HD61421',list_par_kep=[[14917.069987, 1775.000000, 0.390000, 89.230000, 100.683000, 55500, 'C'],])

    d = sts.keplerian_add_planets('WASP-47',list_par_kep=[
        [4.159129,139.393,0,0,247.461924,55500, 'P'],
        [9.030501,5.083,0,0,158.749488,55500, 'P'],
        [603.937,28.062,0.212,103.112,185.882,55500, 'P'],
        ])

    d = sts.keplerian_add_planets('WASP-38',list_par_kep=[
        [6.871360, 250.060, 0.03039, 43.121, 42.371, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('GJ328',list_par_kep=[
        [3994.6, 42.705, 0.2509, 288.828, 14.461, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('GJ338B',list_par_kep=[
        [25000, 52.264, 0.1573, 211.871, 115.909, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('HD128620',list_par_kep=[
        [29187.636207, 4610.881, 0.524000, 52.300000, 300.860000, 55500, 'P'],
        ])

    sts.keplerian_add_planets('HD20794', #Cretignier et al.+23
                              list_par_kep = [
                                  [18.32, 0.56, 0.09, 349, 222, 55500,'C'],
                                  [89.58, 0.78, 0.13, 151, 36, 55500,'C'],
                                  #[644.6, 0.61, 0.40, 214, 102, 55500,'C']
                                  ],)

    sts.keplerian_inactive_model('HD192310')
    sts.keplerian_reactive_model('HD192310')

    sts.keplerian_add_model('HD60779',list_par_kep=[[30.01393, 2.839, 0.0, 0.0, 75.507321, 55500],
                                                    [104.343, 3.598, 0.0, 0.0, 41.62, 55500]
                                                    ])


    sts.keplerian_add_model('HD48948',list_par_kep=[[37.99233, 2.0413, 0.0, 0.0, 238.458, 55500], #from MCMC posterior
                                                    [7.340400, 1.8740, 0.0, 0.0, 294.770, 55500],
                                                    [151.043, 1.5082, 0.0, 0.0, 279.016, 55500],
                                                    ])

    sts.keplerian_add_model('K00246',list_par_kep=[[636.660, 17.077, 0.0, 0.0, 241.569, 55500],
                                                    [5.398761, 3.016, 0.0, 0.0, 214.124727, 55500],
                                                    [2579.48, 4.576, 0.0, 0.0, 125.371, 55500],
                                                    ])

    sts.keplerian_add_model('HD160691',list_par_kep=[[644.769, 36.1177, 0, 0, 331.870, 55500],
                                                    [3997.03, 22.103, 0, 0, 290.515, 55500],
                                                    [307.291, 11.6842, 0, 0, 209.619, 55500],
                                                    [9.640346, 3.1202, 0, 0, 303.231, 55500]])

    sts.keplerian_add_model('HD69830',list_par_kep=[[8.668809, 3.4267, 0, 0, 17.013, 55500],
                                                    [31.62157, 2.5517, 0, 0, 302.200, 55500],
                                                    [200.878, 1.6740, 0, 0, 107.417, 55500]])

    sts.keplerian_add_model('Gl876',list_par_kep=[[2.0661743, 3.845, 0.1435, 197.33, 57.735, 55500],
                                                [10.012979, 5.462, 0.0690, 345.16, 266.175, 55500],
                                                [15.043869,20.405, 0.03737, 120.111, 128.854, 55500],
                                                [30.229626, 88.139, 0.00436, 197.46, 353.6439, 55500],
                                                [61.033142, 211.124, 0.001535, 129.47, 106.1000, 55500]])

    sts.keplerian_add_model('HD10180',list_par_kep=[[49.7805, 4.1634, 0, 0, 157.106, 55500],
                                                [5.759453, 4.3089, 0, 0, 36.647, 55500],
                                                [122.671, 2.7796, 0, 0, 331.230, 55500],
                                                [2563.40, 2.7377, 0, 0, 111.688, 55500],
                                                [16.35168, 2.4704, 0, 0, 96.582, 55500]])

    sts.keplerian_add_model('HD75732',list_par_kep=[[0.736547, 6.02, 0.05, 86.00, 326.535036, 55500],
                                                [259.88, 5.14, 0.08, 262.40, 103.063281, 55500],
                                                [3822.40, 15.20, 0.17, 174.70, 124.440797, 55500],
                                                [44.3989, 9.89, 0.03, 2.40, 151.273322, 55500],
                                                [5574.20, 38.6, 0.13, 290.90, 8.64, 55500],
                                                [14.6516,71.37,0.00,0.00,198.430479,55500]])
    

    sts.keplerian_add_model('HD190360',list_par_kep=[[2878.931, 23.2301, 0.348056, 12.431, 259.324, 55500],
                                                    [17.117703, 5.1386, 0.0, 0.0, 298.017, 55500]
                                                    ])


    d = sts.keplerian_add_planets('HD176986',list_par_kep=[
        [6.491635, 2.2109, 0.0, 0.0, 331.463, 55500, 'P'],
        [16.812299, 2.7204, 0.0, 0.0, 7.845, 55500, 'P'],
        [61.3720, 1.1533, 0.0, 0.0, 178.337, 55500, 'C'],
        ])

    sts.keplerian_add_model('HD4113',list_par_kep=[[25000, 246.23, 0.3349, 183.173, 264.913, 55500],
                                                    [526.59574, 89.898, 0.89839, 311.457, 49.026, 55500]
                                                    ])

    sts.keplerian_add_model('HD166724',list_par_kep=[[4621.052, 72.177, 0.71496, 200.500, 19.137, 55500],])

    sts.keplerian_add_planets('HD114330',list_par_kep=[[20000, 468.628111, 0, 0, 221.974, 55500, 'P']])


    d = sts.keplerian_add_planets('HD39091',list_par_kep=[
        [2087.128, 193.206, 0.640160, 331.267, 192.837145, 55500, 'P'],
        ])

    sts.keplerian_add_planets('EP246214735',list_par_kep=[
        [36.54939, 1.902, 0.0, 0.0, 359.40, 55500],
        [11285, 7.557, 0.625, 184.30, 92.2, 55500]], candidates=False)

    sts.keplerian_add_model('K2-2',list_par_kep=[[9.100416, 3.298, 0.0, 0.0, 213.611120, 55500],])

    sts.keplerian_add_model('HD210067',list_par_kep=[[10.21300, 48478.310, 0.0, 0.0, 270.15717, 55500],])

    sts.keplerian_add_model('HD16160',list_par_kep=[[30000, 713.101, 0.6585891, 133.6102, 101.0506, 55500],])



    sts.keplerian_add_model('HD5806',list_par_kep=[[807.29, 3.617, 0.0, 0.0, 267.39, 55500],])
    sts.keplerian_add_model('HD5806',list_par_kep=[[22.696053, 1.511, 0.0, 0.0, 217.67, 55500],])

    sts.keplerian_add_model('HD189733A',list_par_kep=[[2.218576, 200.215, 0.032750, 164.2487, 150.014532, 55500],])
    
    sts.transit_add_model('HD189733A', {'2.2-R12.7':[59770.410421]})



    sts.keplerian_add_planets('HIP41378',list_par_kep=[[15.572090, 1.6941, 0, 0, 52.075380, 55500,'C'],
                                                    [31.706030, 0.8962, 0, 0, 296.255922, 55500,'C'],
                                                    [63.0982, 0.8052, 0, 0, 92.46, 55500,'C'],
                                                    [542.079700, 2.3595, 0, 0, 49.705009, 55500,'P'],
                                                    [1191.026, 2.2968, 0, 0, 80.233, 55500,'P'],
                                                    ])


    sts.transit_add_model('HIP41378', {'0.0-R1.0':[57166.2611,58279.7081,58836.48,59671.5464,57142.0170],
                                       '15.57-R2.9':[57152.2797,57167.8499,57183.4187,57199.0033,57790.734,58257.90086,58273.47139,58507.030358,59238.949138],
                                       '31.71-R2.6':[57163.16576,57194.86375,57606.985,58272.88676],
                                       '542.1-R1.0':[57186.9152,58271.0747,58813.0913,59355.1005,59897.0460],
                                       })

    sts.transit_add_model('HD136352', {'11.6-R1.7':[58631.6976,58643.2891,58944.3755,58955.9500,58967.5250,59037.1900],
                            '27.6-R2.9':[58650.9018,58954.4100,59036.9900,59009.5900],
                            '107.5-R2.6':[59009.7500]})
    
    sts.transit_add_model('HD128621', {'0.0-R1.0':[56482.195]})

    sts.transit_add_model('HD60779', {'30.0':[59252.950]})

    sts.transit_add_model('TOI2134', {'9.2-R3.2':[59407.546692],
                                      '95.0-R6.0':[59718.969576]})

    sts.keplerian_add_model('TOI2134',list_par_kep=[[95.65544, 10.383, 0.3856, 173.545, 93.350687, 55500],
                                                    [9.226743, 3.130, 0.0, 0.0, 269.242714, 55500],
                                                    [4000, 6.882, 0.0, 0.0, 55.475, 55500]
                                                    ])

    sts.keplerian_add_model('TOI1742',list_par_kep=[[2021.50, 19.001, 0.0, 0.0, 318.42, 55500],
                                                    [21.269055, 2.319, 0.0, 0.0, 217.797029, 55500],
                                                    [57.6859, 1.894, 0.0, 0.0, 68.13, 55500],
                                                    [149.319, 1.412, 0.0, 0.0, 95.88, 55500],
                                                    ])

    sts.transit_add_model('TOI1742', {'21.26-R1.9':[60320.525214]})



    sts.transit_add_model('K00246', {'5.4':[59817.147194,55006.858666],
                                      '9.6':[54969.37863]})

    sts.transit_add_model('TOI-1774', {'16.7-R2.7':[59674.41202]})

    sts.transit_add_model('TOI1774', {'16.7':[59674.41202,58872.341155],
                                      '35.8':[59606.37]})

    sts.keplerian_add_model('HD50554',list_par_kep=[[5.969340, 0.80, 0.0, 0.0, 104.068440, 55500],
                                                    [28.069395, 0.80, 0.0, 0.0, 165.859654, 55500],
                                                    [1221.190, 93.852, 0.48338, 2.632, 356.093, 55500],
                                                    ])

    sts.transit_add_model('HD50554', {'6.0-R1.3':[59505.193695],
                                      '28.0-R1.6':[59508.008646]})



    sts.keplerian_add_model('TOI1774',list_par_kep=[[16.710042, 2.051, 0.0, 0.0, 156.753441, 55500],
                                                    [87.609, 2.095, 0.0, 0.0, 326.49, 55500]])

    sts.keplerian_add_planets('TOI-1774',list_par_kep=[[16.710042, 2.051, 0.0, 0.0, 156.753441, 55500]],candidates=True)


    sts.transit_add_model('TOI1453', {'4.3135-R1.1':[60333.250353],
                                      '6.589-R2.1':[60344.15117],
                                        })

    sts.transit_add_model('TOI-451', {'1.8586-R1.9':[58410.99932],
                                        '9.1910-R3.1':[58411.806253],
                                        '16.3648-R4.1':[58416.634939],                                        
                                        })

    sts.transit_add_model('HD109200_planet-SummerChallenge', {'10.31-R1.0':[54971.5052],
                                      '118.4-R1.0':[55120.2901]})

    sts.transit_add_model('HD219134', {'3.09-R1.4':[57126.700001],
                                      '6.76-R1.3':[57474.045910]})

    sts.transit_add_model('HD5806', {'22.7-R2.3':[60212.730096]})

    sts.transit_add_model('HD152843', {'11.6-R3.4':[58994.2854318],
                                      '19.56-R5.8':[59724.3483087]})

    sts.transit_add_model('EP246214735', {'36.57':[57741.5809]})

    sts.transit_add_model('K2-2', {'9.10-R2.5':[58081.39333]})

    sts.transit_add_ephemerides('HD197481', 'c', [18.859020, 58342.222300, 4.50, 0, 0]) # old reference
    sts.transit_add_ephemerides('HD197481', 'c', [18.85882, 60133.8723, 4.47, 0, 0]) # both transit
    sts.transit_add_ephemerides('HD197481', 'c', [18.85882, 60152.7309, 4.34, 0, 0]) # transit 2

    sts.transit_add_ephemerides('HIP58490', 'b', [18.7137718, 60340.72376, 6.60, 0, 0]) # transit 2


    #candidates 

    sts.keplerian_add_planets('HD1581',
                                 list_par_kep=[[15.66182, 0.6674, 0.0, 0.0, 174.589, 55500,'C'],
                                                #[230.063, 0.7893, 0.0, 0.0, 45.763, 55500],
                                                    ])

    sts.keplerian_add_candidates('HD128621_planet-example1',
                                 list_par_kep=[[9.563424, 9.7727, 0.0, 0.0, 40.572, 55500],
                                                [3013.535, 103.072, 0.0, 0.0, 45.763, 55500],
                                                    ])
    
    sts.keplerian_add_candidates('HD128621_planet-example3',
                                 list_par_kep=[[14.46, 2.5, 0.0, 0.0, 185.601660, 55500],
                                                    ])

    sts.keplerian_add_candidates('HD128621',list_par_kep=None)


    sts.keplerian_add_candidates('HD109200_planet-SummerChallenge',
                                 list_par_kep=[
                                    [10.303750, 0.2598, 0.0, 0.0, 194.940240, 55500],
                                    [31.9700, 0.7937, 0.0, 0.0, 85.970, 55500],
                                    [118.377740, 0.2382, 0.0, 0.0, 164.740444, 55500],
                                                    ])

    sts.transit_add_model('TOI5531', {'4.54-R1.75':[58873.596672]})
    sts.keplerian_add_model('TOI5531',
                                 list_par_kep=[
                                    [4.535225, 1.869, 0.0, 0.0, 138.506720, 55500],
                                    [7.77933, 2.233, 0.0, 0.0, 28.6, 55500],
                                    [28.3755, 3.425, 0.0, 0.0, 218.13, 55500],
                                    [2000, 4.363, 0.0, 0.0, 348.32, 55500],
                                                    ])



    sts.keplerian_add_candidates('TOI-451',
                                 list_par_kep=[
                                    [10.303750, 0.2598, 0.0, 0.0, 194.940240, 55500],
                                    [31.9700, 0.7937, 0.0, 0.0, 85.970, 55500],
                                    [118.377740, 0.2382, 0.0, 0.0, 164.740444, 55500],
                                                    ])

    sts.keplerian_add_planets('test',
                                 list_par_kep=[
                                    [7.435583, 3.965, 0.0, 0.0, 55.605532, 55500]],candidates=False)

    sts.keplerian_add_candidates('TOI-2018',
                                 list_par_kep=[
                                    [7.435583, 3.965, 0.0, 0.0, 55.605532, 55500],
                                                    ])


    sts.transit_add_model('TOI-5817', {'15.6-R3.0':[59799.303854]})

    sts.keplerian_add_candidates('TOI-5817',
                                 list_par_kep=[
                                    [15.614606, 2.57, 0.0, 0.0, 328.100154, 55500],
                                                    ])

    sts.keplerian_add_candidates('TOI-6199',
                                 list_par_kep=[
                                    [3.831180, 19.654, 0.4794, 24.166, 153.985472, 55500],
                                                    ])


    vec0 = pd.read_csv('/Users/cretignier/Documents/Yarara/Kepler-10_backup/data/s1d/HARPN/KEPLERIAN/Kepler-10_drs_timeseries.rdb',sep='\t',skiprows=[1])
    vec0 = myc.tableXY(vec0['jdb'],vec0['vrad'],vec0['svrad'])

    vec1 = pd.read_csv('/Users/cretignier/Documents/Yarara/Kepler-10_backup/data/s1d/HARPN/KEPLERIAN/Kepler-10_yarara_v1_timeseries.rdb',sep='\t',skiprows=[1])
    vec1 = myc.tableXY(vec1['jdb'],vec1['vrad'],vec1['svrad'])

    vec2 = pd.read_csv('/Users/cretignier/Documents/Yarara/Kepler-10_backup/data/s1d/HARPN/KEPLERIAN/Kepler-10_yarara_v2_timeseries.rdb',sep='\t',skiprows=[1])
    vec2 = myc.tableXY(vec2['jdb'],vec2['vrad'],vec2['svrad'])

    plt.figure(figsize=(16,8))
    plt.subplot(3,1,1)
    vec0.periodogram(p_min=0.7,Norm=True,norm_val=True)
    plt.plot([0,0],[0,0],color='k',label='DRS')
    plt.legend()
    plt.xlim(None,400) ; plt.ylim(0.01,None)
    plt.axvline(x=0.83749,color='g',alpha=0.4)
    plt.axvline(x=45.2943,color='g',alpha=0.4)
    plt.subplot(3,1,2)
    vec1.periodogram(p_min=0.7,Norm=True,norm_val=True)
    plt.plot([0,0],[0,0],color='k',label='YV1')
    plt.legend()
    plt.xlim(None,400) ; plt.ylim(0.01,None)
    plt.axvline(x=0.83749,color='g',alpha=0.4)
    plt.axvline(x=45.2943,color='g',alpha=0.4)
    plt.subplot(3,1,3)
    vec2.periodogram(p_min=0.7,Norm=True,norm_val=True)
    plt.plot([0,0],[0,0],color='k',label='YV2')
    plt.legend()
    plt.xlim(None,400) ; plt.ylim(0.01,None)
    plt.axvline(x=0.83749,color='g',alpha=0.4)
    plt.axvline(x=45.2943,color='g',alpha=0.4)
    plt.subplots_adjust(hspace=0,left=0.07,right=0.98,top=0.97)
    plt.savefig('/Users/cretignier/Documents/Yarara/Kepler-10_backup/data/s1d/HARPN/IMAGES/for_aldo2.png')


    gjmask = pd.read_pickle('/Users/cretignier/Documents/Yarara/GJ1018/data/s1d/ESPRESSO19/KITCAT/kitcat_mask_GJ1018.p')['catalogue']

    gjmask = pd.read_pickle('/Users/cretignier/Documents/Yarara/HD197481/data/s1d/ESPRESSO19/KITCAT/kitcat_mask_HD197481.p')['catalogue']
    gjmask = gjmask.loc[gjmask['wave']<6800].reset_index(drop=True)

    sts.yarara_ccf(
        mask = gjmask, 
        plot=True, 
        reference='/Users/cretignier/Documents/Yarara/HD197481/data/s1d/ESPRESSO19/WORKSPACE/Analyse_material.p', 
        sub_dico='matching_pca', 
        mask_name='Kitcat',
        ccf_oversampling=1,
        save_ccf_profile=True, 
        rv_range=None) 
