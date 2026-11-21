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
drs_version = '3.3.12'
sub_dico_to_analyse = 'matching_diff'
snr_simu = 0
m_clipping = 3
fap = 1 #FAP in percent
Number = 0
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

ins = ins+'_'+drs_version

cwd = os.getcwd()
root = '/'.join(cwd.split('/')[:-1])
directory_yarara = root+'/Yarara/'            
directory_to_dace = directory_yarara + star + '/data/%s/spectroDownload'%(product_v2)
directory_rassine = '/'.join(directory_to_dace.split('/')[0:-1])+'/'+ins
directory_reduced_rassine = directory_rassine + '/STACKED/'
directory_workspace = directory_rassine + '/WORKSPACE/'

stage_init = stage
filename_time = directory_rassine + '/REDUCTION_INFO/Time_informations_reduction_yarara_%.0f_%.0f_%s.csv'%(stage_init,stage_break,timestamp_reduction)
myf.touch_dir(directory_rassine + '/REDUCTION_INFO')

if len(drs_version.split('.'))>2:
    drs_version = 'new'
else:
    drs_version = 'old'

# =============================================================================
# BEGINNING OF THE TRIGGER
# =============================================================================

obs_loc = astrocoord.EarthLocation(lat=28.754000*u.deg, lon=-17.889055*u.deg, height=2387.2) #HARPN

instrument = ins#[0:5]

def ram_variables():
    try:
        from pympler import asizeof

        sizes = []

        for name, obj in globals().items():
            try:
                size = asizeof.asizeof(obj)
                sizes.append((name, size))
            except:
                pass

        # sort largest → smallest
        sizes = sorted(sizes, key=lambda x: x[1], reverse=True)
        
        total = sum(size for _, size in sizes)

        print(f"\nTotal memory (locals): {total/1e6:.3f} MB\n")

        # Only first 15
        for name, size in sizes[:15]:
            percent = 100 * size / total if total > 0 else 0
            print(f"{name:30s} {size/1e6:10.3f} MB   ({percent:6.2f}%)")
    except:
        pass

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
        myf.launch_os('python Rassine_trigger.py -s %s -i %s -a %s -b %s -d %s -l 0.01 -o %s'%(star, [instrument,'ESPRESSO'][drs_version!='old'], str(rassine_full_auto), str(bin_length), ins, directory_rassine+'/'))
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
    else:
        print('\n [INFO] Complete analysis %s %s reference spectrum launched...\n'%(ins,['with','without'][int(reference is None)]))
    print(' [INFO] Product used for the YV2 branch : %s'%(product_v2))

    sts.yarara_analyse_summary()
    bin_length = sts.yarara_get_bin_length()
    p_min = sts.pmin_periodogram

    if sts.starname=='Sun':
        products=['s1d']
    else:
        products=['s1d','e2ds']
    
    products = ['s1d']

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

    sts.import_dace_table_rv(bin_length=bin_length,dbin=0)
    sts.import_table()
    sts.yarara_flux_density()

    sts.yarara_rough_rv_sys()
    sts.yarara_check_rv_sys_wrapper()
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
    yv0['rv'].export_to_dace(sts.dir_root+'KEPLERIAN/'+sts.starname+'_magicat_timeseries.rdb',species=['HARPN']*len(sts.table))
    #sts.export_to_dace(yv0['rv'],ext='_magicat',ccf_dico='matching_diff')  
    harps_mask = sts.yarara_ccf(sub_dico='matching_diff', mask=sts.mask_harps, ccf_oversampling=1, plot=True, save=True, rv_range=None) 
    sts.yarara_statistic(sub_dico='matching_diff',ext_num='X',rv_label='YV0',ccf_mask='CCF_'+sts.mask_harps,match_drs_ylim=False)
    harps_mask['rv'].rms_w()
    sts.yarara_star_info(RV_rms=['RV0',np.round(harps_mask['rv'].rms,2)])

    snr = myc.tableXY(sts.table.jdb,sts.table.snr,0*sts.table.jdb)
    snr.y = 1/np.sqrt(1/1000**2+1/snr.y**2)
    sts.yarara_obs_info(kw=['SNR_computed',snr.y])

    sts.supress_weird_snr(ext='0')

    sts.scale_cmap()

    sts.yarara_supress_doubtful_spectra(supress=False)
    
    #sts.supress_time_spectra(num_min=None, num_max=None)
    #sts.split_instrument(instrument=ins)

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

    #ACTIVITY
    print('\n Compute activity proxy')
    sts.yarara_activity_index(sub_dico='matching_diff', continuum = 'linear')
    sts.yarara_iron_lines(reference='snr')
    sts.yarara_atmos_xgb_spectroscopy()

    #table
    #sts.yarara_flag(time_windows=[[59342,59347]]) #8-13 May 2021 
    mask_guiding = (sts.table.jdb>59342)&(sts.table.jdb<59347)
    if sum(mask_guiding)&(sts.starname.split('_')[0]!='Sun'):
        sts.supress_time_spectra(supress=False,liste=mask_guiding,comment_line='guiding')
    sts.import_table() 
    
    print('\n Make SNR statistics figure')    
    sts.snr_statistic()
    print('\n Make DRS RV summary figure')
    sts.dace_statistic()
    sts.yarara_binning_statistic()
    sts.yarara_compute_magnitude()
    sts.yarara_gaia_query()

    sts.yarara_transit_def(period=100000,T0=0,duration=0.0001,auto=True)

    #CROPING     
    print('\n Crop spectra')   
    sts.yarara_get_first_wave()
    sts.yarara_cut_spectrum(wave_min=3900,wave_max=6865.00)

    sts.yarara_get_seasons(Plot=True,airmass_max=1.5)
    sts.yarara_get_all_seasons(airmass_max=1.5)

    if close_figure:
        plt.close('all')
        
    sts.yarara_exploding_pickle()

    #CORRECT MAD
    sts.yarara_correct_mad(sub_dico='matching_diff',
                           continuum='linear',
                           k_sigma = 2,
                           k_mad = 2,
                           n_iter = 1,
                           rejection_lim=10,
                           ext='0')

    spectrum_removed = (sts.counter_mad_removed>10)
    sts.supress_time_spectra(liste=spectrum_removed,comment_line='matching_mad_rejection_iter0')

    sts.yarara_median_master(sub_dico = 'matching_diff', 
                                continuum = 'linear',
                                method = 'median', #if smt else than max, the classical weighted average of v1.0
                                approx_telluric=False)

    sts.import_closest_sp()

    try:
        sts.yarara_snaky(sub_dico='matching_diff')
        sts.import_snaky()
    except:
        pass

    sts.yarara_ID_card()  


    os.system('touch '+root+'/Yarara/'+star+'/data/s1d/YARARA_LOGS/'+ins+'/rassine_finished.txt')
    print(' [INFO] RASSINE and initialization correctly up to the end !\n')

    stage, time_step = break_func(stage, 'statistics', time_step)
     
    if sts.starname=='Sun':
        sts.yarara_correct_smooth(sub_dico='matching_diff',
                           continuum='linear',
                           reference='median',
                           window_ang = 1)
    
# =============================================================================
# COSMICS
# =============================================================================

#sts.yarara_inject_planet(amp=[0.4,0.4,0.4,0.4],period=[7.142,27.123,101.543,213.594],phase=[0,0,0,0])
#sts.yarara_inject_planet(amp=[0.7,0.7,0.7],period=[7.142,67.123,143.594],phase=[0,0,0])

if stage==2:
    sts.yarara_add_versioning()
    sts.pickle_corrupted()
    sts.keplerian_push_candidates()
    sts.check_flag()

    #CORRECT COSMICS

    sub_dico = 'matching_diff'
    
    sts.yarara_correct_cosmics(sub_dico = sub_dico,
                               continuum = 'linear',
                               k_sigma = 5,
                               cluster_max = 30)

    if reference is None:        

        sts.yarara_approximate_telluric(sub_dico='matching_cosmics')

        #MEDIAN MASTER
        sts.yarara_median_master(sub_dico = 'matching_cosmics', 
                         continuum = 'linear', method = 'median',
                         approx_telluric=True)

        sts.yarara_approximate_telluric(sub_dico='matching_cosmics',model='empirical',reference_ratio='master')
        
        sts.yarara_telluric(sub_dico = 'matching_cosmics', 
                            continuum = 'linear',
                            reference='norm',
                            ratio=True)
        
        sts.yarara_master_ccf(sub_dico='matching_cosmics',name_ext='_telluric',rvs = np.array(sts.table['berv'])*1000)

        sts.yarara_median_master(sub_dico = 'matching_cosmics', 
                                 continuum = 'linear',
                                 method = 'median', #if smt else than max, the classical weighted average of v1.0
                                 approx_telluric=True)

    
    sts.yarara_temperature_variation(plot = True, sub_dico = 'matching_cosmics')
    sts.yarara_iron_lines()
    sts.yarara_atmos_xgb_spectroscopy()
    sts.yarara_starinfo_database(starname=sts.starname) #needed for ca2_cleaned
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
# TELLURIC WATER
# =============================================================================

if stage==3:
    #CORRECT TELLURIC WATER                                                                       

    sts.yarara_correct_blaze(sub_dico = 'matching_cosmics',
                               substract_map=['telluric','oxygen'],
                               reference = 'master',
                               window_ang = 2)

    sts.yarara_telluric(sub_dico = 'matching_blaze', 
                        mask='telluric',
                        continuum = 'linear',
                        reference='norm',
                        ratio=True,
                        normalisation='left')   


    if reference is None:
        #MEDIAN MASTER FOR TELLURIC CORRECTION
        sts.yarara_median_master(sub_dico = 'matching_blaze', 
                                 continuum = 'linear',
                                 method = 'median', #if smt else than max, the classical weighted average of v1.0
                                 approx_telluric=True)


    sts.yarara_telluric(sub_dico = 'matching_blaze', 
                        mask='h2o',
                        continuum = 'linear',
                        reference='norm',
                        ratio=True,
                        normalisation='left')   
    
    
    #CORRECT WATER TELLURIC WITH CCF
    sts.yarara_correct_telluric_proxy(sub_dico = 'matching_blaze',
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

if stage==4:
    #CORRECT OXYGEN WATER

    #TELLURIC FOR MEDIAN MASTER
    sts.yarara_telluric(sub_dico = 'matching_cosmics', 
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
                               oxygene_bands = [[5787,5830]], 
                               reference = 'master', 
                               continuum = 'linear')

    sts.yarara_atmos_condition()

    if sts.starname.split('_')[0]!='Sun':
        sts.import_fits_header(kw=['AIRMASS','ACQ FWHMX','ACQ FWHMY'],new_kw_name=['airmass','seeing_x','seeing_y'])
    else:
        sts.import_fits_header(kw=['AIRMASS'],new_kw_name=['airmass'])

    if close_figure:
        plt.close('all')
        
    stage, time_step = break_func(stage, 'matching_oxygen', time_step)

# =============================================================================
# THAR CONTAM
# =============================================================================

if stage==5:
    #CORRECT TH CONTAM
    sts.import_table()
    nb_spec = sum(sts.table.jdb<57505)

    if nb_spec>15:
        jdb_range=[53000,57505,0]
    else:
        jdb_range=[0,100000,1]

    sts.yarara_produce_mask_contam(frog_file=root+'/Python/Material/Contam_HARPN.p')
    #sts.yarara_produce_mask_telluric(telluric_tresh=0.001)
    
    ccf_output = sts.yarara_ccf(mask = sts.mask_harps, plot = True, sub_dico = 'matching_oxygen', substract_map=['psf'], ccf_oversampling = 1, rv_range = None, save=False)     
        
    fwhm = ccf_output['fwhm']

    sts.import_dico_tree()
    if reference is None:  #psf does not exist yet     
        nb = sum(fwhm.x<56737)
        if nb:
            fwhm.y[0:nb] = fwhm.y[0:nb] - np.median(fwhm.y[0:nb]) + np.median(fwhm.y[nb:2*nb])

    activity_ortho = np.array([np.ones(len(fwhm.x)),fwhm.y])
    activity_ortho = np.array([np.ones(len(fwhm.x)),np.array(sts.table.CaII_cleaned2)])


    sts.yarara_correct_frog(correction = 'contam',
                            sub_dico = 'matching_oxygen', 
                            reference='median',
                            wave_min = 5710 , wave_max = 5840, activity_ortho=activity_ortho,
                            berv_shift='berv', wave_max_train=7000, pca_comp_kept=1, algo_pca='pca',
                            treshold_contam=0.5, equal_weight=True, complete_analysis=False, 
                            rcorr_min=0, rcorr_crit = 0.65)

    if close_figure:
        plt.close('all')
        
    stage, time_step = break_func(stage, 'matching_contam', time_step)

# =============================================================================
# TELLURIC PCA
# =============================================================================

if stage==6:
    #CORRECT TELLURIC WITH PCA    
    sb = sts.import_dico_root('matching_contam')  
    
    if reference is None:
        sts.yarara_median_master(sub_dico = sb, 
                                 continuum = 'linear',
                                 method = 'mean' #if smt else than max, the classical weighted average of v1.0
                                 )
    
    sts.yarara_correct_telluric_gradient(sub_dico_detection = 'matching_blaze',
                                         sub_dico_correction = sb, 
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

    sts.yarara_telluric(sub_dico = 'matching_cosmics', 
                        continuum = 'linear',
                        reference='norm',
                        ratio=True, ext_image_name='telluric')
    
    sts.yarara_master_ccf(sub_dico='matching_cosmics',name_ext='_telluric', rvs = np.array(sts.table['berv'])*1000)

    if close_figure:
        plt.close('all')
        
    stage, time_step = break_func(stage, 'matching_pca', time_step)
   
# =============================================================================
# CCF MOMENTS
# =============================================================================
ref = ['master','median'][reference is None]
    
if stage==7:

    #CORRECT ACTIVITY WITH PROXIES + CCF MOMENT
    print('\n Compute activity proxy')
    sts.yarara_iron_lines()
    sts.yarara_atmos_xgb_spectroscopy()
    sts.yarara_vcat(sub_dico='matching_pca')
    sts.yarara_compute_vsini()
    sts.yarara_activity_index(sub_dico='matching_pca', continuum = 'linear')
    sts.yarara_ca2_cleaned2(sub_dico='matching_pca')
    dust = sts.yarara_ccf(mask = sts.mask_harps, sub_dico='matching_pca', plot=True, ccf_oversampling=1, rv_range=None)      
    proxy_vec = sts.yarara_determine_optimal_Sindex(sub_dico='matching_cosmics', substract_map=['ghost_a','ghost_b'], pca_iteration=3)

    wave = sts.material.wave
    wave_cut = np.linspace(np.min(wave)-1,np.max(wave)+1,4).astype('int')
    wave_cut = np.array([[wave_cut[0],wave_cut[-1]]]+[[i,j] for i,j in zip(wave_cut[0:-1],wave_cut[1:])])
    wave_cut = np.hstack([wave_cut,np.array(['W','B','G','R'])[:,np.newaxis]])[::-1]

    if sts.starname.split('_')[0]=='Sun':
        vsini = myf.solar_vsini(sts.table.jdb-0.5)
        vsini -= np.mean(vsini)
        ortho_to = np.array([vsini]).astype('float')
        psf_vec = [ortho_to]
    else:
        ortho_to = None
        psf_vec = []
    
    for w1,w2,name in wave_cut: #Blue, Green and Red CCF correction (White compute as a comparison with old pipeline)
        psf_vecs = sts.yarara_determine_optimal_psf(
            sub_dico='matching_pca', 
            f_cut=0.04, 
            algo='pca_scikit', 
            nb_comp=5,
            wave_min=int(w1),
            wave_max=int(w2),
            ortho_to=ortho_to,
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
    
    stage, time_step = break_func(stage, 'matching_activity', time_step)
   
# =============================================================================
# GHOST
# =============================================================================
     
if stage==8:
    #CORRECT FROG    
    sb = sts.import_dico_root('matching_activity')
    
    sts.yarara_correct_borders_pxl(pixels_to_reject=np.hstack([np.arange(1,6), np.arange(4092,4097)]))
    sts.yarara_produce_mask_frog(frog_file=root+'/Python/Material/Ghost_'+ins.split('_')[0]+'.p')
    
    sts.yarara_correct_frog(correction = 'ghost_a',
                            sub_dico = sb, 
                            reference = ref,
                            wave_max_train=4500,
                            berv_shift='berv', treshold_contam=0.2, equal_weight=2, pca_comp_kept=2, complete_analysis=False)
    
    if close_figure:
        plt.close('all')
                
    stage, time_step = break_func(stage, 'matching_ghost_a', time_step)

# =============================================================================
# GHOSTB
# =============================================================================
     
if stage==9:
    #CORRECT GHOST B CONTAM
    sts.yarara_correct_frog(correction = 'ghost_b',
                            sub_dico = sts.import_dico_root('matching_ghost_a'), 
                            reference = ref,
                            berv_shift='berv', wave_max_train=4100, pca_comp_kept=2, treshold_contam=1, equal_weight=True, complete_analysis=False)
    
    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'matching_ghost_b', time_step)
    
 
# =============================================================================
# FOURIER
# =============================================================================
    
if stage==10:
    #CORRECT INTERFERENCE PATTERN
    
    #MEDIAN MASTER
    if reference is None:        
        sts.yarara_median_master(sub_dico = sts.import_dico_root('matching_ghost_b'), 
                                 continuum = 'linear',
                                 method = 'mean', #if smt else than max, the classical weighted average of v1.0
                                 jdb_range=[0,100000,1])
        
    #CORRECT PATTERN IN FOURIER SPACE
    sts.yarara_correct_pattern(sub_dico = sts.import_dico_root('matching_ghost_b'), 
                               continuum = 'linear', 
                               reference = 'master', 
                               correct_blue = True, 
                               correct_red = True,
                               width_range=[2.5,3.5],
                               jdb_range=[0,100000]) #all the time a pattern on HARPN
    
    if close_figure:
        plt.close('all')
                
    stage, time_step = break_func(stage, 'matching_fourier', time_step, offset=1) #offset to match HARPS03 number cascade
                  
# =============================================================================
# CONTINUUM
# =============================================================================
      
if stage==12:
    #CORRECT CONTINUUM 
        
    sts.yarara_correct_smooth(sub_dico = sts.import_dico_root('matching_fourier'),
                           continuum = 'linear',
                           reference = ref,
                           window_ang = 5)
  
    if reference is None:
        sts.yarara_retropropagation_correction(correction_map='matching_smooth',
                                    sub_dico='matching_cosmics',
                                    continuum='linear')

    sts.yarara_snr_curve(
        snr_flat=700,
        sub_dico='matching_smooth',
        reference=ref,
        ext=['0','1'][int(reference=='master')],
        limit_auto=0)
    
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
    sb = sts.import_dico_root('matching_flatfield')
    sts.yarara_correct_mad(sub_dico=sb,
                           continuum='linear',
                           k_sigma = 2.0,
                           k_mad = 0.5,
                           n_iter = 1,
                           ext=['1','2'][int(reference=='master')])

    spectrum_removed = (sts.counter_mad_removed>[0.15,0.15][int(reference=='master')])
    sts.supress_time_spectra(liste=spectrum_removed,comment_line='matching_mad_rejection_iter%.0f'%(1+int(reference=='master')))

    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range=None) 

    if close_figure:
        plt.close('all')
        
    stage, time_step = break_func(stage, 'matching_mad', time_step)
    
# =============================================================================
# STELLAR ATMOS
# =============================================================================
      
if stage==14:
    #TEMPERATURE + MODEL FIT   
    
    sts.yarara_temperature_variation(sub_dico = 'matching_psf', plot = True)
    
    sts.yarara_median_master(sub_dico = 'matching_mad', 
                             continuum = 'linear',
                             method = 'median', #if smt else than max, the classical weighted average of v1.0
                             supress_telluric=False,
                             shift_spectrum=None)
    
    if reference!='master':
        sts.import_material()
        load = sts.material
        load['reference_spectrum_backup'] = load['reference_spectrum'].copy()
        myf.pickle_dump(load,open(sts.directory+'Analyse_material.p','wb'))
    
    sts.yarara_cut_spectrum(wave_min=None, wave_max=6834)
        
    sts.yarara_iron_lines()
    sts.yarara_atmos_xgb_spectroscopy()
    sts.yarara_stellar_atmos(sub_dico='matching_diff', reference='master', continuum='linear')
    sts.yarara_atmos_comparative()

    sts.yarara_correct_continuum_absorption(model=None, T=None, g=None)

    sts.yarara_ca2_cleaned2()
    
    sts.yarara_activity_mhk(fit_model='amp')
    sts.yarara_activity_rv_std(code='GP')
    sts.yarara_activity_rv_std(code='ARVE')

    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_psf', ccf_oversampling=1, rv_range=None)     
    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range=None) 

    if reference=='master':
        sts.yarara_snr_curve(snr_flat=700, ext='2', limit_auto=0, sub_dico='matching_mad', add_map=[])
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
    
    command_line = sts.yarara_preprocess_mask(sub_dico_ref='matching_cosmics', sub_dico='matching_mad', method='stack', 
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
    sts.yarara_activity_index(sub_dico='matching_psf', continuum = 'linear', substract_map=['ghost_a','ghost_b','smooth','mad'])
    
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
        substract_map=['ghost_a','ghost_b','contam'],
        window_ang=2.0,
        low_pass_freq=0.035*0,
        proxies=['CaIIK','CaIIH'],
        rv = sts.import_ccf_timeseries('CCF_kitcat_mask_%s'%(sts.starname),'matching_mad','rv'),
        proxies_supp=[])

    sts.yarara_activity_index_pca(
        sub_dico='matching_pca',
        substract_map=['ghost_a','ghost_b'],
        low_pass_freq=0.035*0,
        proxies=['CaIIK','CaIIH'],
        reference='master',
        window_ang=2,
        denoise_algo=1,
        static_base_vec=True,
        N_bootstrap=300,
        rv = sts.import_ccf_timeseries('CCF_kitcat_mask_%s'%(sts.starname),'matching_mad','rv'),
        save=True,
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
        
        try:
            sts.yarara_doppler_tomography(
                sub_dico='matching_mad',
                add_map=['activity'],
                contam_region=True,#False, 
                proxy_used='MHK_cleaned', 
                rv_shift=rv_shift,
                sym_profile=False,
                vicinity=9, 
                flux_max=0.95,#0.95,
                flux_cut=1.00,#0.75,
                depth_min=0.01,#0.20, #remove CaII + other but also telluric on Sun
                rv_range=10,
                save=True,
                deg_detrend=2,
                nb_comp=1,
                mask_ccf='auto')
        except:
            print(' [ERROR] Tomographic recipe failed')
    else:
        print(' [INFO] Tomographic recipe skipped')

    ccf_output = sts.yarara_ccf(mask = 'kitcat_cleaned_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', save=False, rv_range = None,  ccf_oversampling=3) 
    yv1 = ccf_output['rv'].copy()
    bis_pca = sts.yarara_ccf_bis(ccf_output,sub_dico='matching_mad',reduction='pca')
    
    sts.keplerian_get_component()
    model_trend = sts.keplerian_trend_model.y
    model_unresolved = sts.keplerian_unresolved_model.y
    model_prefitted = sts.keplerian_model.y
    yv1.y += model_prefitted+model_unresolved+model_trend
    yv1.mask_qc = ~(sts.table.flag.astype('bool'))
    yv1.export(sts.dir_root+'KEPLERIAN/RV_YV1.csv',format='csv',columns=['jdb','rv','rv_std','qc'])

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

    stage, time_step = break_func(stage, 'activity_proxy', time_step)


# =============================================================================
# ALL CCF
# =============================================================================
    
if stage==19:
    #COMPUTE ALL DICTIONNARY CCF
    #dicos = ['matching_contam','matching_stitching','matching_mad','matching_brute']

    sts.supress_weird_ccf(sub_dico='matching_mad', supress=False)

    dust = sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_diff', save=False, rv_range = None, delta_window=5, ccf_oversampling=3,ext_image_name='comp_DRS')     
    dust = sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', save=False, rv_range = None, delta_window=5, ccf_oversampling=3,ext_image_name='comp_YV1')     
    dust = sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', add_map=['activity'], save=False, rv_range = None, delta_window=5, ccf_oversampling=3, ext_image_name='comp_YA')     

    for mask_ccf in [sts.mask_harps,'kitcat_mask_'+sts.starname+'.p']:
        sts.yarara_ccf_all(continuum='linear', 
                           mask = mask_ccf, 
                           rv_range =  None, 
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
        for sub_dico in ['matching_mad']:
            sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico=sub_dico, ccf_oversampling=1, rv_range = None) 
            sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico=sub_dico, ccf_oversampling=1, rv_range = None) 
            
    stage, time_step = break_func(stage, 'all_ccf', time_step)
 
# =============================================================================
# ALL MAP
# =============================================================================       

if stage==20:
    print('\n')

    sts.yarara_venting_YVA() # venting matching_instrument for SNAKY
    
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
    if (sts.starname!='Sun')&('e2ds' in products):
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
                            product=product,
                            all_dico=['all','light','minimum'][1],#int(fast)],
                            )

    sts.kitcat_statistic_lbl(sub_dico='matching_diff', clean=False, telluric_tresh=1, produce_mask=False)  

    plt.close('all')
    if product=='e2ds':
        for a,b in zip([1,2,5,3,5,2,4],[1,2,4,3,2,5,6]):
            save = sts.lbl_detector(sub_dico='matching_mad', ncutx=a, ncuty=b, cutt=None, alpha=0.5, rv_lim=19,
                                    pre='_%s'%(sts.instrument),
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

# =============================================================================
# End of the flux corrections from YARARA V1 | YARARA V2 is beginning RV corrections
# =============================================================================

# =============================================================================
# CORRECTION LINE MORPHO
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

    sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, pmax=100, rhk=1, ca2=0, ha=1, h=0, wb=0, mg1=0, nad=0, bis=0, cb=0, fwhm=1, vspan=1, rv=1, product=product_v2)
    
    sts.yarara_median_master(sub_dico = 'matching_mad', 
             continuum = 'linear',
             method = 'median', #if smt else than max, the classical weighted average of v1.0
             supress_telluric=False, 
             shift_spectrum=np.array(sts.table.ccf_rv),
             mask_percentile = [None,50])

    sts.export_master_srf()

    if close_figure:
        plt.close('all')

    directory_kep = sts.directory.replace('WORKSPACE','KEPLERIAN')
    
    myf.launch_os('rm '+directory_kep+'Vectors_keplerian_fitted*.p')
    myf.launch_os('rm -rf '+directory_kep+'iter*')

    stage, time_step = break_func(stage, 'activity_proxy2', time_step)
    
# =============================================================================
# TIME-DOMAIN    
# =============================================================================

try:
    sts.dir_root =  sts.dir_root.replace('s1d',product_v2)
    if not os.path.exists(sts.dir_root+'WORKSPACE/Analyse_summary.p'):
        sts.yarara_analyse_summary()
except:
    pass


if stage==30:    
    sub_dico1 = 'matching_mad'
               
    # =============================================================================
    # shell correction 
    # =============================================================================
    
    sts.dir_root =  sts.dir_root.replace(product_v2,'s1d')
    sts.directory =  sts.directory.replace(product_v2,'s1d')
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
                            cv_percent_rm=20,
                            cv_sim=100,
                            rv_ref = rv_ref, 
                            cv_frac_affected=0.01,
                            treshold_percent=90,
                            treshold_z=2,
                            snr_min = 1)

    sts.dir_root =  sts.dir_root.replace('s1d',product_v2)
    sts.directory =  sts.directory.replace('s1d',product_v2)

    sts.yarara_obs_info(kw=['shell_fitted',sts.shell_composite.y])
    
    base_shell = list(sts.shell_coeff[:,1:].T)
    base_shell_std = list(0*sts.shell_coeff[:,1:].T)
    
    sts.yarara_correct_v2(base_shell, base_shell_std, sub_dico1, 1, 
                          kw_sub_dico='shell', DBD=True, product=product_v2, 
                          kw_dico='lbl_iter', min_r_percentile=25, alpha_crit=1, 
                          z_crit=0.25, time_detrending=0, grid_simu=['fine','large','large'][int(fast)])

    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'matching_shell', time_step)


if stage==31:
    sub_dico1 = 'matching_shell'

    if product_v2=='e2ds':        
        # =============================================================================
        # long wavelength contamination
        # =============================================================================
            
        sub_dico1 = 'matching_mad'

        sts.lbl_pca(reduction='pca', sub_dico=sub_dico1, kw_dico='lbl_iter', col=0, product=product_v2,
                    nb_comp_kept='auto', ordering='var_lbl', ext='_detector', color_residues='k', 
                    contam_training=True, recenter=True, standardize=True, 
                    wave_bins=0, depth_bins=0, pixel_bins=512, order_bins=8.5,
                    cross_validation=True, cv_percent_rm=20, cv_sim=100, cv_frac_affected=0.01, 
                    nb_comp=10, snr_min=0.5, treshold_percent=95,treshold_z=1.5)    
                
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
                        ext='_slice', contam_training=True, kernel_file='manual', 
                        nb_slice_split=10, nb_slice=3)
    
    base = [b for b in base_slice]
    base_std = [b for b in base_slice_std]
    
    sts.yarara_correct_v2(base, base_std, sub_dico1, 3, 
                          kw_sub_dico='slice', DBD=True, product=product_v2, 
                          kw_dico='lbl_iter', min_r_percentile=25, alpha_crit=1, 
                          z_crit=0.25, time_detrending=0, condition_satisfied=bool(len(base)),
                          grid_simu=['fine','large','large'][int(fast)])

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
                cross_validation=True, cv_percent_rm=20, cv_sim=100, cv_frac_affected=0.01, 
                nb_comp=10, snr_min=0.5, treshold_percent=95,treshold_z=1.5)    
            
    base = sts.base_vec_pca.T
    base_std = sts.base_vec_pca_std.T
    
    sts.yarara_correct_v2(base, base_std, sub_dico1, 4, 
                          kw_sub_dico='color', DBD=True, product=product_v2, 
                          kw_dico='lbl_iter', min_r_percentile=25, alpha_crit=1, 
                          z_crit=0.25, time_detrending=0, condition_satisfied=sts.component_detected,
                          grid_simu=['fine','large','large'][int(fast)])

    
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
                contam_training=True, recenter=True, standardize=True, valid_lines=True, wave_bins=0, depth_bins=0,   
                cross_validation=True, cv_percent_rm=20, cv_sim=100, nb_comp=10, 
                snr_min=0.5, treshold_percent=95, treshold_z=1.5)   
            
    base2 = sts.base_vec_pca.T
    base2_std = sts.base_vec_pca_std.T

    sts.yarara_correct_v2(base2, base2_std, sub_dico1, 5, 
                          kw_sub_dico='empca', DBD=True, product=product_v2, 
                          kw_dico='lbl_iter', min_r_percentile=25, alpha_crit=1, 
                          z_crit=0.25, time_detrending=0,condition_satisfied=sts.component_detected,
                          grid_simu=['fine','large','large'][int(fast)])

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
    sub_dico1 = 'matching_empca'
    
    # =============================================================================
    # BIS correction 
    # =============================================================================

    sts.import_proxies() ; bis = sts.bis.y
    sts.bis.gp_derivative(Plot=False)
    sts.yarara_obs_info(kw=['BIS2',sts.bis.gp_gradient.y])
    sts.yarara_obs_info(kw=['BIS2_std',sts.bis.gp_gradient.yerr])
    
    base3 = np.array([sts.bis.y] + [sts.bis.gp_gradient.y])
    base3_std = np.array([sts.bis.yerr] + [sts.bis.gp_gradient.yerr])

    sts.yarara_correct_v2(base3, base3_std, sub_dico1, 6, 
                          kw_sub_dico='bis', DBD=False, product=product_v2, 
                          kw_dico='lbl_iter', min_r_percentile=25, alpha_crit=1, 
                          z_crit=0.25, time_detrending=0,condition_satisfied=False)

    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'matching_bis', time_step)

if stage==36:
    rv_std_ins = 0.7
    sts.lbl_treshold_blue(sub_dicos=['matching_diff','matching_morpho','matching_empca'],wave_bins=10)    
    sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, pmax=100, rhk=1, ca2=0, ha=1, h=0, wb=0, mg1=0, nad=0, bis=0, cb=0, fwhm=1, vspan=1, rv=1)
    sts.yarara_compute_vsini(offset=True)
    sts.yarara_compute_vsini()
    sts.yarara_gyrochro()
    plt.close('all')

    #sts.yarara_polar_rotation(windows=None) 
    sts.yarara_statistic(sub_dico='matching_instrument',ext_num='A',rv_label='YVA')
    sts.yarara_statistic(sub_dico='matching_mad',ext_num='2',rv_label='YV1')
    sts.yarara_statistic(sub_dico='matching_empca',ext_num='3',rv_label='YV2')
    sts.plot_basis_fitted()

    sts.copy_spectrum()

    sts.yarara_curve_rv(poly_deg=0, metric='gaussian')

    for dic in ['diff','mad','empca']:
        save = sts.lbl_detector(sub_dico='matching_'+dic,ncutx=8,ncuty=8,
                            kw_dico='lbl_iter',product=product_v2,axis_y_var='K',
                            col=0)
        plt.close('all')

    sts.yarara_plot_comp_dace_v2('LBL_ITER_kitcat_mask_'+sts.starname, 
                                 sub_dico='matching_mad', 
                                 photon_noise=rv_std_ins, p_min=p_min,
                                 zorder1=3,
                                 zorder2=3,
                                 m_out=2,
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
    rv_std_sg = 0#sts.star_info['SG']['ARVE']
    rv_std_oscgran = np.array(sts.table.rv_texp_std)
    rv_std_ins = np.sqrt(0.55**2 + rv_std_sg**2 + rv_std_oscgran**2) 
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
    rv_std_ins = np.sqrt(0.55**2 + rv_std_sg**2 + rv_std_oscgran**2) 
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

    if False:
        sts.yarara_pyaneti(
            vec_ref, 
            sts.planet_fitted['yarara_drs'], 
            tag='drs',
            species=None, 
            var_ecc='e', 
            prior='uniform',
            Prot=None,
            poly_deg=0)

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
    sts.yarara_snaky(sub_dico='matching_diff')
    sts.import_snaky()

    sts.yarara_ID_card()#ins='INS_MERGED')
    sts.yarara_merge_ins_summary()

    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'gls_periodogram', time_step, offset=1)
    

if stage==39:
    vec_lbl2 = sts.import_ccf_timeseries('LBL_kitcat_mask_'+sts.starname,'matching_empca','rv')
    vec_ref = sts.import_dace_sts()
    rv_std_ins = 0.70

    sts.keplerian_get_component()
    model_unresolved = sts.keplerian_unresolved_model.y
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

    if False:
        os.system('rm '+sts.dir_root+'DETECTION_LIMIT/*')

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

# =============================================================================
# PRODUCE QC FILE YARARA
# =============================================================================

if stage==40:    
    try:
        os.system('touch '+root+'/Yarara/'+star+'/data/s1d/YARARA_LOGS/'+ins+'/yarara_finished.txt')
        print(' [INFO] YARARA reduced correctly up to the end !\n')
    except:
        print(' [WARNING] Cannot save the qc file yarara \n')

if stage==43:
    sts.yarara_ardent(NlocalCPU=[1,20][int(root.split('/')[1]=='srv')], force_reduction_stab=True, force_reduction_rv=True)

# =============================================================================
# SAVE TIME
# =============================================================================

myr.print_iter(time.time() - begin)

try:
    sts.plot_info_reduction(kw='yarara_%.0f_%.0f'%(stage_init,stage_break))
except:
    pass

# =============================================================================
# E2DS
# =============================================================================
    
if stage==222:

    sts.import_e2ds(drs_version=drs_version)
    sts.yarara_produce_mask_frog(frog_file=root+'/Python/Material/Ghost_'+ins.split('_')[0]+'.p',product='e2ds')
    sts.propagate_correction_e2ds(k_sigma=2,k_mad=2)

    sts.dir_root =  sts.dir_root.replace('s1d','e2ds')

    sts.yarara_lbl(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', 
                calib_std=1e-3,
                all_dico=['all','light','minimum'][1],
                product='e2ds')

    sts.yarara_lbl_iter(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', 
                        calib_std=1e-3, 
                        flux_max=0.95, 
                        oversampling=10, 
                        normalised=False, 
                        rm_outliers=False,
                        product='e2ds',
                        all_dico=['all','light','minimum'][1],
                        )

    for dic in ['diff','mad']:
        save = sts.lbl_detector(sub_dico='matching_'+dic,ncutx=5,ncuty=5,
                            kw_dico='lbl_iter',product='e2ds',axis_y_var='K',
                            col=0)
        plt.close('all')
    

# =============================================================================
# MERGE INSTRUMENT
# =============================================================================


if stage==41:
    sts.yarara_analyse_summary(rm_old=True)

if stage==47:
    sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, pmax=100, rhk=1, ca2=0, ha=1, h=0, wb=0, mg1=0, nad=0, bis=0, cb=0, fwhm=1, vspan=1, rv=1)
    sts.yarara_compute_vsini(offset=True)
    sts.yarara_compute_vsini()
    sts.yarara_gyrochro()
    plt.close('all')

if stage==48:
    harps_mask = sts.yarara_ccf(mask=sts.mask_harps, ccf_oversampling=1, plot=True, save=True, rv_range=None) 
    sts.yarara_master_ccf('matching_diff',name_ext='_mask_HARPS')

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



if stage==51: #form the database for the slice master production
    nb_comp_color = 5
    fap = 0.1
    kw_dico = 'lbl_iter'
    sub_dico1, sub_dico2 = [('matching_shell','matching_color'),('matching_color','matching_empca')][0]
    alpha_crit = 1 #1% of significance alpha
    z_crit = 0.25
    
    if sub_dico2=='matching_color':
        sts.lbl_pca(reduction='pca_scikit', sub_dico=sub_dico1, kw_dico=kw_dico, col=0, nb_comp_kept=nb_comp_color, ordering='var_lbl',
                    ext='_color', color_residues='k', contam_training=True, recenter=True, standardize=True, wave_bins=4, depth_bins=0,
                    snr_min=0.5)    
    else:
        sts.lbl_pca(reduction='empca', sub_dico=sub_dico1, kw_dico=kw_dico, col=0, nb_comp_kept=nb_comp_color, ordering='var_lbl',
                ext='_empca', color_residues='k', contam_training=True, recenter=True, standardize=True, wave_bins=0, depth_bins=0)    
    
        
    base = [sts.base_vec_pca[:,j] for j in range(nb_comp_color)]
    
    for j in range(0,len(base)):
        sts.yarara_obs_info(kw=['pca_color_v%.0f'%(j+1),base[j]])
            
    sts.yarara_ccf_fit(sub_dico2, sub_dico = sub_dico1, proxies = base, time_detrending = 0)
    sts.lbl_fit_vec(sub_dico2, sub_dico = sub_dico1, kw_dico = kw_dico, base_vec = base, time_detrending = 0, add_step = 0, save_database=True)
    sts.lbl_kolmo_cat(base, sub_dico=sub_dico2, kw_dico = kw_dico, alpha_kolmo=alpha_crit, z_lim = z_crit, ext=sub_dico2, depth_var = 'depth_rel')
    sts.lbl_xgb_cat(sub_dico=sub_dico2, kw_dico=kw_dico, analysis='all', var='r', percentile=20, Plot=True, my_dpi=192) 
    sts.lbl_xgb_cat(sub_dico=sub_dico2, kw_dico=kw_dico, analysis='all', var='s', percentile=20, Plot=True, my_dpi=192) 
    plt.close('all')

    vec_color = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,sub_dico1,'rv')    
    vec_color.fit_base(sts.base_vec_pca.T)
    
    sts.import_star_info()
    spec = sts.star_info['Sp_type']['fixed']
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
        plt.scatter(p,w,c=c,cmap='seismic',vmin=-2,vmax=2,alpha=0.8)
        ax = plt.colorbar(pad=0)
        ax.ax.set_ylabel(r'Z score $(c_%s)$'%(i+1),fontsize=15)
        
        plt.xlabel('Pixels',fontsize=15)
        if not i:
            plt.ylabel(r'Wavelength $\lambda$ [$\AA$]',fontsize=15)
        for j in [512*i for i in range(1,8)]:
            plt.axvline(x=j,color='k',ls='--',alpha=1)
        plt.axhline(y=5310,color='k',ls='-',alpha=1)
        plt.subplot(4,nb_comp_color,i+1+nb_comp_color)
        components[i].periodogram(Norm=True,level=1-fap/100) 
        plt.ylim(0,None)
        plt.subplot(4,nb_comp_color,i+1)
        plt.title('rms : %.0f cm/s'%(np.std(components[i].y)*100),fontsize=14)
        components[i].null()
        components[i].y*=100
        components[i].plot(capsize=0)
        myf.plot_TH_changed(color='r',ls='--',time=vec_color.x)
        plt.xlim(np.min(vec_color.x)-40,np.max(vec_color.x)+40)
        plt.xlabel('Time - 2,400,000 [days]',fontsize=15)
        plt.ylabel(r'$<c_%.0f>\cdot P_%.0f$ [cm/s]'%(i+1,i+1),fontsize=15)
    plt.subplots_adjust(left=0.05,right=0.95,top=0.95,bottom=0.07,hspace=0.4,wspace=0.45)
    plt.savefig(sts.dir_root+'IMAGES/PCA_%s_%s_%s.png'%(sub_dico2,sts.starname,spec))
    
if stage==52:
    sts.yarara_atmos_comparative()
    sts.yarara_correct_continuum_absorption(model=None, T=None, g=None)
    try:
        sts.yarara_ca2_cleaned2()
        sts.yarara_activity_mhk(fit_model='amp')
    except:
        sts.yarara_ca2_cleaned2(sub_dico='matching_diff')
        sts.yarara_activity_mhk(sub_dico='matching_diff',fit_model='amp')
    sts.export_master_srf()
    mag = sts.yarara_finch(proxy_name='MHK_cleaned2',load_archive = 'proxy_mhk',x_unit='years',predict='today')
    mag = sts.yarara_finch(proxy_name='MHK_cleaned',load_archive = 'proxy_mhk',trend_degree=0,automatic_fit=False,offset_instrument='no!')

if stage==53:
    mag = sts.yarara_finch(proxy_name='MHK_cleaned2',load_archive = 'proxy_mhk',x_unit='years',predict='today')
    sts.yarara_snaky(sub_dico='matching_diff')
    sts.import_snaky()

    sts.yarara_ID_card()#ins='INS_MERGED')
    sts.yarara_merge_ins_summary()

if stage==54:
    sts.yarara_atmos_xgb_spectroscopy()
    mag = sts.yarara_finch(proxy_name='MHK_cleaned2',load_archive = 'proxy_mhk',trend_degree=0,automatic_fit=False,offset_instrument='no!',predict='today')
    mag = sts.yarara_finch(proxy_name='MHK_cleaned',load_archive = 'proxy_mhk',trend_degree=0,automatic_fit=False,offset_instrument='no!')
    sts.yarara_ID_card()


if stage==56:
    sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, pmax=100, rhk=1, ca2=0, ha=1, h=0, wb=0, mg1=0, nad=0, bis=0, cb=0, fwhm=1, vspan=1, rv=1)
    sts.yarara_polar_rotation(windows=100)

    mask2 = sts.yarara_get_best_mask(sub_dico='matching_empca',poly_deg=2)
    vec_lbl2 = sts.import_ccf_timeseries(mask2,'matching_empca','rv')         
    sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, pmax=100, rhk=1, ca2=0, ha=0, h=0, wb=1, mg1=0, nad=0, bis=1, cb=0, rv=vec_lbl2, ext='2')

if stage==57:
    sts.update_basis_fitted()

if stage==41:
    if len(glob.glob(sts.dir_root+'WORKSPACE/RASSINE*.p')):
        sts.yarara_analyse_summary(rm_old=True)
    
if stage==42:
    sts.yarara_merge_instrument(instruments=['HARPS03','HARPS15','HARPN','ESPRESSO'],main_ins=None)
 
if stage==44:
    sts.lbl_fit_sinus_film(period = myf.my_ruler(10,55,0.1,0.25), frequency = np.linspace(1/400,1/10,2000), 
                   sub_dico=['matching_pca'], seasons=[0], good_morpho=False, kw_dico='lbl', col=0,
                   color_axis='line_depth', radial_axis='r_corr', cmax=1, cmin=0,  bbox=(0.15, -0.2),
                   fit_lbl=True, loop=0, delay=10, planet = [0,26,np.pi],circle=[0.0,'r','-',2], hist=72, kde=False)

    sts.lbl_fit_sinus_film(period = myf.my_ruler(10,55,0.1,0.25), frequency = np.linspace(1/400,1/10,2000), 
                   sub_dico=['matching_pca'], seasons=[0], good_morpho=False, kw_dico='dbd', col=0,
                   color_axis='line_depth', radial_axis='r_corr', cmax=1, cmin=0,  bbox=(0.15, -0.2),
                   fit_lbl=True, loop=0, delay=10, planet = [0,26,np.pi],circle=[0.0,'r','-',2], hist=72, kde=False)    
    
if stage==45:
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
    sts.export_master_srf()

if stage==62:
    for a,b in zip([1,2,5,3,5,2,4],[1,2,4,3,2,5,6]):
        save = sts.lbl_detector(sub_dico='matching_mad', ncutx=a, ncuty=b, cutt=None, alpha=0.5, rv_lim=19,
                                pre='_%s'%(sts.instrument), periodogram=True, file_ext='png',
                                kw_dico='lbl_iter',product='e2ds',axis_y_var='K',
                                col=0)


if stage==63:
    #sts.yarara_activity_index(sub_dico='matching_psf', continuum = 'linear', substract_map=['ghost_a','ghost_b','thar','mad','stitching','smooth'])
    #proxy_vec = sts.yarara_determine_optimal_Sindex(sub_dico='matching_cosmics', substract_map=['ghost_a','ghost_b'], pca_iteration=3)
    #sts.yarara_stellar_atmos(sub_dico='matching_diff', reference='master', continuum='linear') #sub_dico only for errorbars
    #sts.yarara_teff_spectroscopic(sub_dico='matching_mad',master='master')
    if False:
        plt.close('all')
        sts.yarara_activity_mhk(fit_model='peak')
        plt.close('all')
        sts.yarara_activity_mhk(fit_model='full')
        plt.close('all')
    sts.yarara_activity_mhk(fit_model='amp')
    plt.close('all')

if stage==64:

    w = np.array([[3800,4500],
         [4500,4800],
         [4800,5050],
         [5050,5250],
         [5250,5550],
         [5550,6000],
         [6000,7000]])
    
    contrast = []
    rv = []
    fwhm = []
    ccf_res = []
    vgrid = np.arange(-15000,15000,830)
    for w0,w1 in zip(w[:,0],w[:,1]):
        output = sts.yarara_ccf(
            mask = 'kitcat_mask_'+sts.starname+'.p', 
            plot = True, 
            sub_dico = 'matching_cosmics', 
            substract_map = ['telluric','oxygen'],
            save_ccf_profile = True, 
            wave_min = w0,
            wave_max = w1,
            ext_image_name = 'comp_%.0f_%.0f'%(w0,w1))   

        med = np.median(output['contrast'].y)
        output['contrast'].y = (output['contrast'].y-med) 

        med = np.median(output['fwhm'].y)
        output['fwhm'].y = (output['fwhm'].y-med)

        med = np.median(output['rv'].y)
        output['rv'].y = (output['rv'].y-med) 

        contrast.append(output['contrast'])
        rv.append(output['rv'])
        fwhm.append(output['fwhm'])

        new = []
        for j in sts.ccf_res_map:
            vec = myc.tableXY(sts.all_ccf_saved['matching_cosmics'][0],j)
            vec.smooth(replace=False)
            vec.smoothed.interpolate(new_grid=vgrid)
            new.append(vec.smoothed.y)
        new = np.array(new)
        ccf_res.append(new)
    ccf_res = np.array(ccf_res)
    med = np.median(ccf_res,axis=2)
    ccf_res -= med

    test = myc.table(np.hstack(ccf_res).T)
    dust,dust, base_vec = test.dim_reduction('pca_scikit',3,None)

    from matplotlib import cm

    x = vgrid
    y = np.arange(len(sts.table.jdb))
    X, Y = np.meshgrid(x, y)
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    for i in range(len(contrast))[0:4]:
        j = i*2
        maps = ccf_res[i]+j-np.median(ccf_res[i],axis=1)[:,np.newaxis]
        ax.plot_surface(X, Y, maps, cmap=cm.seismic,vmin=-0.4+j,vmax=0.4+j)

    for i in range(len(contrast)):
        rv[i].split_seasons(min_gap=130)
        contrast[i].split_seasons(min_gap=130)
        fwhm[i].split_seasons(min_gap=130)
        t = myc.tableXY(rv[i].seasons_meanx,rv[i].seasons_meany,rv[i].seasons_meany_std)
        plt.subplot(3,1,1)
        rv[i].plot(capsize=0,color='C%.0f'%(i),alpha=0.1)
        t.plot(capsize=0,color='C%.0f'%(i),alpha=1.0,ls='-',zorder=100)
        t = myc.tableXY(contrast[i].seasons_meanx,contrast[i].seasons_meany,contrast[i].seasons_meany_std)
        plt.subplot(3,1,2)
        contrast[i].plot(capsize=0,color='C%.0f'%(i),alpha=0.1)
        t.plot(capsize=0,color='C%.0f'%(i),alpha=1.0,ls='-',zorder=100)
        t = myc.tableXY(fwhm[i].seasons_meanx,fwhm[i].seasons_meany,fwhm[i].seasons_meany_std)
        plt.subplot(3,1,3)
        fwhm[i].plot(capsize=0,color='C%.0f'%(i),alpha=0.1)
        t.plot(capsize=0,color='C%.0f'%(i),alpha=1.0,ls='-',zorder=100)


    #blue CCF
    output_blue = sts.yarara_ccf(
        mask = 'kitcat_mask_'+sts.starname+'.p', 
        plot=True, 
        sub_dico='matching_cosmics', 
        substract_map=['telluric','oxygen'],
        save_ccf_profile=True, 
        wave_min=3800,
        wave_max=4200,
        ext_image_name='comp_blue')

    #green CCF
    output_green = sts.yarara_ccf(
        mask = 'kitcat_mask_'+sts.starname+'.p', 
        plot=True, 
        sub_dico='matching_cosmics', 
        substract_map=['telluric','oxygen'],
        save_ccf_profile=True, 
        wave_min=4200,
        wave_max=4600,
        ext_image_name='comp_green')

    #green CCF
    output_red = sts.yarara_ccf(
        mask = 'kitcat_mask_'+sts.starname+'.p', 
        plot=True, 
        sub_dico='matching_cosmics', 
        substract_map=['telluric','oxygen'],
        save_ccf_profile=True, 
        wave_min=5400,
        wave_max=8000,
        ext_image_name='comp_red')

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
    sts.yarara_exploding_pickle()
    #sts.pickle_protocol(to_protocol=3)
    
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

if stage==76: 
    sts.yarara_CaII_ghost_analysis(drs_version=drs_version, force=Number)
    #myf.launch_os('python Ghost_analysis.py -s %s -i %s -f %.0f'%(sts.starname, sts.instrument, 1))

if stage==84: 
    sts.yarara_snaky(sub_dico='matching_diff', tag=Number)
    sts.import_snaky()
    sts.yarara_ID_card()

if stage==82:
    sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', 
                   plot=True, 
                   sub_dico='matching_mad', 
                   ccf_oversampling=1, 
                   rv_range = None,
                   add_map=['activity']) 
    
    sts.import_ccf()
    sts.import_proxies()
    
    sts.table_proxy2 = pd.concat([sts.table_proxy2,sts.table_proxy2_std],ignore_index=False,axis=1)
    
    tab = sts.table_ccf['CCF_'+'kitcat_mask_'+sts.starname]['matching_mad']['table']
    tab['vrad'] = tab['rv']
    tab['svrad'] = tab['rv_std']
    tab['bis_span'] = tab['bisspan']
    tab['sig_bis_span'] = tab['bisspan_std']


    matching = {'s_mw':'CaII','sig_s':'CaII_std',
                'ha':'Ha','sig_ha':'Ha_std',
                'na':'NaD','sig_na':'NaD_std',
                'ca':'CaI','sig_ca':'CaI_std',
                'rhk':'RHK','sig_rhk':'RHK_std'}
    
    for i in matching.keys():
        tab[i] = np.array(sts.table_proxy2[matching[i]])

    t = myc.table(tab)
    t.export_to_dace(sts.dir_root+'KEPLERIAN/vrad_activity_injected.rdb')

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

    sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname.split('_')[0]+'.p',
                plot = False,
                sub_dico = 'matching_mad',
                save = True, 
                rv_range = None,  
                ccf_oversampling = 1, 
                add_map = ['activity'],
                save_ccf_profile = True,
                ccf_name = 'matching_instrument')

if stage==99:
    #print(' [STEP0] Run: python run_database_yarara.py -t yarara_99_99 -i HARPN -s Sun_B57000_E61000 -N 0')
    #print(' [STEP0] Run: python run_database_yarara.py -t yarara_99_99 -i HARPN -s Sun_B57001_E61001 -N 1')
    #print(' [STEP0] Run: python run_database_yarara.py -t yarara_99_99 -i HARPN -s Sun_B57002_E61002 -N 2')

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
 

if stage==103:
    sts.yarara_produce_mask_frog(frog_file=root+'/Python/Material/Ghost_'+ins.split('_')[0]+'.p',product='e2ds')
if stage==104:
    sts.propagate_correction_e2ds(k_sigma=2,k_mad=2)

if stage==105:
    sts.yarara_ccf_all(continuum='linear', 
                        mask = 'G2_espresso', 
                        rv_range =  None, 
                        ccf_oversampling=1, 
                        dicos = 'all')

if stage==666:
    sts.reset_yarara()

if stage==777:
    sts.pickle_corrupted(suppress=True)

# =============================================================================
# SAVE INFO TIME
# =============================================================================

if False:     

    d = sts.keplerian_add_planets('Sun_B57000_E61000_planet-FallChallenge3',list_par_kep=[
        [922.164, 7.3143, 0.0, 0.0, 222.569, 55500, 'C'],
        [105.4461, 1.8111, 0.0, 0.0, 156.456, 55500, 'C'],
        [633.035, 1.8792, 0.0, 0.0, 213.193, 55500, 'C'],
        [26.472536, 0.5252, 0.0, 0.0, 300.620867, 55500, 'C'],
        [53.900251, 0.4727, 0.0, 0.0, 141.741450, 55500, 'C'],
        [373.004481, 0.2612, 0.0, 0.0, 305.228198, 55500, 'C'],
        ])

    sts.transit_add_model('Sun_B57000_E61000_planet-FallChallenge3', {
                            '26.5-R2.0':[57152.2818],
                            '53.9-R2.0':[57163.1609],
                            '373-R2.0':[57142.0194],
                            }) 

    d = sts.keplerian_add_planets('Sun_B57001_E61001_planet-FallChallenge1',list_par_kep=[
        [52.100080, 0.7141, 0.0, 0.0, 144.064869, 55500, 'C'],
        [90.748760, 0.4385, 0.0, 0.0, 347.066124, 55500, 'C'],
        [41.215000, 0.2690, 0.0, 0.0, 26.235060, 55500, 'C'],
        [433.493845, 0.2555, 0.0, 0.0, 45.334498, 55500, 'C'],
        ])

    sts.transit_add_model('Sun_B57001_E61001_planet-FallChallenge1', {
                            '41.2-R2.0':[54971.5052],
                            '52.1-R2.0':[54971.1748],
                            '90.7-R2.0':[54981.4550],
                            '473-R2.0':[55120.2901],
                            }) 

    d = sts.keplerian_add_planets('Sun_B57002_E61002_planet-FallChallenge2',list_par_kep=[
        [3352.90, 20.2687, 0.0, 0.0, 356.362, 55500, 'C'],
        [616.296, 16.6745, 0.0, 0.0, 188.950, 55500, 'C'],
        [63.795746, 0.3216, 0.0, 0.0, 127.049292, 55500, 'C'],
        [369.517092, 0.100, 0.0, 0.0, 10.692709, 55500, 'C'],
        ])

    sts.transit_add_model('Sun_B57002_E61002_planet-FallChallenge2', {
                            '63.8-R2.0':[59640.15797],
                            '369-R2.0':[59646.0919],
                            })

    sts.keplerian_add_planets('WASP-47',list_par_kep=[[4.159129, 139.393, 0, 0, 247.461924, 55500,'P'],
                                                    [603.937, 28.062, 0.2120, 103.112, 185.882, 55500,'C'],
                                                    [9.030501, 5.083, 0, 0, 158.749488, 55500,'P'],
                                                    [0.789610, 4.764, 0, 0, 74.722078, 55500,'P'],
                                                    ])

    sts.transit_add_model('TOI4499', {'3.49-R2.1':[60338.925724],
                                      '5.54-R2.1':[60335.262371]})

    sts.keplerian_add_planets('TOI4499',
                              list_par_kep=[[145.5041, 129.780, 0.35032, 297.509, 20.195, 55500, 'P'],
                                            [3.490212, 2.0, 0, 0, 296.046407, 55500, 'C'],
                                            [5.538772, 1.5, 0, 0, 95.551365, 55500, 'C'],
                                            ])

    sts.transit_add_model('Kepler-10', {'0.83-R1.5':[55034.08687,58683.867901],
                                      '45.3-R2.4':[55062.26648]})

    sts.keplerian_add_planets('Kepler-10',
                              list_par_kep=[[0.837491, 2.424, 0.0, 0.0, 205.360670, 55500, 'C'],
                                            [45.294301, 2.804, 0.0, 0.0, 329.114673, 55500, 'C'],
                                            ])

    sts.keplerian_add_planets('HD32564',
                              list_par_kep=[[2.5565602, 4.144, 0.0471, 56.33, 89.217, 55500, 'P'],
                                            [11.064644, 3.574, 0.0192, 330.18, 341.633, 55500, 'P'],
                                            [23.62652, 2.902, 0.0724, 307.49, 311.540, 55500, 'P'],
                                            [49.14485, 1.7597, 0.0692, 85.06, 83.370, 55500, 'P'],
                                            [126.6270, 1.0130, 0.00, 0.00, 272.822, 55500, 'C'],
                                            ])

    d = sts.keplerian_add_planets('TOI2134_planet-example2',list_par_kep=[
        [87.5358, 10.031, 0.0, 0.0, 55.92, 55500, 'C'],
        ])

    d = sts.keplerian_add_planets('HIP27188',list_par_kep=[
        [292.162, 1.3704, 0.0, 0.0, 134.56, 55500, 'C'],
        ])

    d = sts.keplerian_add_planets('TOI-1774',list_par_kep=[
        [16.710042, 2.306, 0.0, 0.0, 156.753441, 55500, 'C'],
        [24.6134, 1.487, 0.0, 0.0, 185.26, 55500, 'C'],
        [35.8359, 2.303, 0.0, 0.0, 235.84, 55500, 'C'],
        ])

    d = sts.keplerian_add_planets('HD93385',list_par_kep=[
        [7.342288, 1.3177, 0.0, 0.0, 198.906, 55500, 'C'],
        [13.18077, 1.6451, 0.0, 0.0, 225.353, 55500, 'C'],
        [45.7384, 1.4234, 0.0, 0.0, 128.887, 55500, 'C'],
        ])

    d = sts.keplerian_add_planets('HD3651',list_par_kep=[
        [62.24119, 16.351, 0.62506, 241.765, 300.212, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('Kepler444',list_par_kep=[
        [5000, 44.199, 0.4508, 274.537, 273.076, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP1',list_par_kep=[
        [1490.815000, 123.925, 0.32042, 270.930, 117.990, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP2',list_par_kep=[
        [3817.5, 41.117, 0.270, 124.702, 328.13, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP3',list_par_kep=[
        [423.252, 59.928, 0.08841, 252.987, 313.440, 55500, 'P'],
        [3574.795, 22.093, 0.58360, 135.145, 53.232, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP4',list_par_kep=[
        [2242.14, 29.371, 0.1660, 35.439, 171.336, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP5',list_par_kep=[
        [5000, 548, 0.86, 124, 156, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP7',list_par_kep=[
        [2146.7, 25.276, 0.0915, 33.23, 278.65, 55500, 'P'],
        [396.034, 34.901, 0.14613, 218.502, 101.767, 55500, 'P'],
        ])
    
    d = sts.keplerian_add_planets('KP12',list_par_kep=[
        [5.723376, 75.333408, 0.121663, 145.472950, 47.330173, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP22',list_par_kep=[
        [2.61587149, 88.802, 0.03417, 64.36, 71.273, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP32',list_par_kep=[
        [389.3447, 53.556, 0.36331, 62.211, 276.823, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP54',list_par_kep=[
        [1660.613, 74.930, 0.41470, 222.275, 344.590, 55500, 'P'],
        [5000.000000, 19.325, 0.0, 0.0, 258.172, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP55',list_par_kep=[
        [3000, 13.382, 0.0571, 299.40, 259.414, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP57',list_par_kep=[
        [1212.700, 94.620, 0.49353, 2.908, 351.525, 55500, 'P'],
        ])
    
    d = sts.keplerian_add_planets('KP59',list_par_kep=[
        [10000, 63.08, 0.0, 0.0, 311.32, 55500, 'P'],
        [4466, 56.46, 0.215, 268.446, 352.1, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP63',list_par_kep=[
        [433.045, 12.329, 0.1133, 349.62, 57.372, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP64',list_par_kep=[
        [1505.725, 139.315, 0.49788, 288.010, 65.449, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP65',list_par_kep=[
        [1033.451, 104.661, 0.39467, 215.133, 193.752, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP68',list_par_kep=[
        [462.524, 34.266, 0.15407, 222.256, 234.268, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP68',list_par_kep=[
        [462.524, 34.266, 0.15407, 222.256, 234.268, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP69',list_par_kep=[
        [1147.499, 93.430, 0.54384, 97.940, 0.135, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('OC015',list_par_kep=[
        [3000, 137.66, 0.150, 78.54, 134.56, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('OC244',list_par_kep=[
        [300, 820.0, 0.350, 106.366, 203.3, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('OC250',list_par_kep=[
        [300, 1693.2, 0.0, 0.0, 8.757, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('K2-312',list_par_kep=[
        [901.408, 176.069, 0.83471, 44.742, 101.642, 55500, 'P'],
        [0.719571, 3.340, 0.0, 0.0, 44.783487, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP74',list_par_kep=[
        [1244.817, 7.1902, 0.1041, 182.789, 101.219, 55500, 'P'],
        [75.6746, 2.7083, 0.0, 0.0, 341.677, 55500, 'C'],
        [41.8030, 2.2430, 0.0, 0.0, 35.814, 55500, 'C'],
        [12.46089, 1.3542, 0.0, 0.0, 161.18, 55500, 'C'],
        ])

    d = sts.keplerian_add_planets('KP76',list_par_kep=[
        [120.0528, 58.407, 0.15238, 274.192, 55.549, 55500, 'P'],
        [9315, 91.4, 0.126, 45.9, 252.5, 55500, 'P'],
        [18.219960, 19.953, 0.1510, 292.096, 289.168, 55500, 'C'],
        ])

    d = sts.keplerian_add_planets('CD-23395',list_par_kep=[
        [16547, 88.19, 0.407, 226.40, 244.37, 55500, 'P'],
        [344.0421, 51.261, 0.46518, 255.498, 145.293, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('KP79',list_par_kep=[
        [1500, 68.603, 0.2709, 281.271, 325.791, 55500, 'P'],
        [7.84427, 42.120, 0.0718, 327.78, 52.59, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('TOI1742',list_par_kep=[
        [2274.95, 22.091, 0.0, 0.0, 44.84, 55500, 'P'],
        [21.269084, 2.107, 0.0, 0.0, 217.904775, 55500, 'P'],
        [57.5266, 2.023, 0.0, 0.0, 6.20, 55500, 'P'],
        [149.315, 2.066, 0.0, 0.0, 86.37, 55500, 'P'],
        ])

    sts.transit_add_model('TOI1742', {'21.2-R1.9':[60660.830697],
                                      })

    d = sts.keplerian_add_planets('TOI1774',list_par_kep=[
        [16.710042, 2.306, 0.0, 0.0, 156.753441, 55500, 'P'],
        [24.6134, 1.487, 0.0, 0.0, 185.26, 55500, 'C'],
        [35.8359, 2.303, 0.0, 0.0, 235.84, 55500, 'C'],
        ])

    d = sts.keplerian_add_planets('HIP48443',list_par_kep=[
        [16.710042, 2.306, 0.0, 0.0, 156.753441, 55500, 'P'],
        [24.6134, 1.487, 0.0, 0.0, 185.26, 55500, 'P'],
        [35.8359, 2.303, 0.0, 0.0, 235.84, 55500, 'P'],
        ])


    d = sts.keplerian_add_planets('HD80653',list_par_kep=[
        [908.335, 180.849, 0.83928, 43.931, 111.410, 55500, 'P'],
        [0.719571, 3.273, 0.0, 0.0, 44.783611, 55500, 'P'],
        ])

    d = sts.keplerian_add_planets('HD4628',list_par_kep=[
        [14.71611, 0.7665, 0.0, 0.0, 303.19, 55500, 'P'],
        [26.4248, 0.4638, 0.0, 0.0, 240.90, 55500, 'C'],
        ])

    d = sts.keplerian_add_planets('HD128165',list_par_kep=[
        [192.754, 0.9575, 0.0, 0.0, 215.796, 55500, 'P'],
        ])

    sts.keplerian_add_planets('TOI561',
                                 list_par_kep=[
                                    [0.446571, 1.956, 0.0, 0.0, 80.803368, 55500,'P'],
                                    [10.778833, 2.129, 0.0, 0.0, 149.830429, 55500,'C'],
                                    [25.712216, 3.393, 0.0, 0.0, 259.996675, 55500,'C'],
                                    [76.563829, 2.195, 0.0, 0.0, 204.518723, 55500,'C'],
                                                    ])

    sts.transit_add_model('TOI1774', {'16.7-R2.7':[58872.341155,59674.41202],
                                      '35.8-R1.0':[59606.37],
                                      })

    sts.transit_add_model('TOI561', {'0.44-R1.5':[60285.469459],
                                      '10.78-R2.6':[60273.231624],
                                      '25.71-R2.9':[58521.899814],
                                      '77.03-R3.2':[58538.197642],
                                      })

    sts.transit_add_model('TOI5788', {'6.33-R1.5':[59788.410948],
                                      '16.21-R2.0':[59786.442643],
                                      })

    sts.transit_add_model('TOI396', {'3.58-R1.8':[59169.27128],
                                      '5.97-R2.4':[59120.537697],
                                      '11.2-R2.1':[59117.261055],
                                      })
    
    sts.transit_add_model('TOI-2322', {'11.3-R1.0':[60160.451337],
                                      '20.2-R1.9':[59037.417539],
                                      })

    sts.keplerian_add_planets('TOI5788',
                                 list_par_kep=[
                                    [6.334613, 1.125, 0.0, 0.0, 96.932501, 55500,'P'],
                                    [16.213427, 2.029, 0.0, 0.0, 314.605347, 55500,'P']
                                                    ])

    sts.transit_add_model('TOI5493', {'9.40-R2.4':[59230.46413],
                                      '14.6-R2.3':[59238.318898],
                                      '24.4-R5.2':[59235.609176]
                                      })

    sts.keplerian_add_planets('TOI2134',list_par_kep=[[95.852845, 10.680, 0.355400, 163.200000, 120.060756, 55500,'P'],
                                                    [9.229198, 3.187, 0.098000, 183.000000, 321.044981, 55500,'P'],
                                                    #[4000, 6.706, 0.0, 0.0, 51.294, 55500,'C']
                                                    ])

    sts.transit_add_model('TOI2134', {'9.22-R3.2':[60496.590963],
                                      '95.85-R6.0':[60485.79438],
                                      '0.0-R0.0':[59718.97]
                                      })

    sts.transit_add_model('TOI-1453', {'4.31-R1.1':[60333.250353],
                                      '6.58-2.1':[60344.151170],
                                      })
    
    sts.keplerian_add_planets('TOI-1453',
                                 list_par_kep=[
                                    [4.313526, 0.788, 0.0, 0.0, 274.625094, 55500,'P'],
                                    [6.588680, 2.010, 0.0, 0.0, 9.617618, 55500,'P']
                                                    ])

    #detection limit
    vec = sts.import_ccf_timeseries('LBL_kitcat_mask_'+sts.starname,'matching_CaWCaY','rv')
    vec_ref = sts.import_dace_sts()
    
    sts.simu_detection_limit(vec, rv_ref = None, 
                             add_noise = 0.5, degree_detrending = 2,
                             nb_perm = 1, ofac = 10, fap = None, multi_cpu = 4,
                             k = np.arange(0.2,2.41,0.1), 
                             p = myf.my_ruler(4.9, 249.9, 0.5, 5),
                             nb_phase = 10)
    
    sts.plot_detection_limit(files='2.4', faps=2, Mstar=1, tresh_diff=0.2, tresh_phase=0.2,
                             cmap='gnuplot', color_line='k', xscale='log', overfit=1, button_phi=1, button_k=1, highest=False)
    
    
    #keplerian fit
    vec_lbl = sts.import_ccf_timeseries('LBL_kitcat_mask_'+sts.starname,'matching_CaWCaY','rv')
    vec_ccf = sts.import_ccf_timeseries('CCF_kitcat_mask_'+sts.starname,'matching_CaWCaY','rv')
    vec_ref = sts.import_dace_sts()
    
    sts.periodogram_l1(vec_lbl,name_ext='_yarara_lbl', photon_noise=0.7)
    sts.periodogram_l1(vec_ccf,name_ext='_yarara_ccf', photon_noise=0.7)
    sts.periodogram_l1(vec_ref,name_ext='_drs', photon_noise=0.7)
    
    vec_ccf.export_to_dace(sts.dir_root+'/DETECTION_LIMIT/yarara_sts.rdb')
    vec_ref.export_to_dace(sts.dir_root+'/DETECTION_LIMIT/drs_sts.rdb')
    
    sts.export_to_dace(vec_ccf,ext='_ccf')
    sts.export_to_dace(vec_lbl,ext='_lbl')
    
    sts.keplerian_import_model(filename=sts.starname+'_drs_keplerian.dace')
    sts.keplerian_import_model(filename=sts.starname+'_yarara_keplerian.dace')
    sts.keplerian_draw_model()
    sts.keplerian_comp_model()
    
    #lbl analysis
    
    sts.lbl_plot(kw_dico='lbl',col=0,num=2113,sub_dico=['matching_diff','matching_pca','matching_brute'])
    
    sts.lbl_fit_sinus(36, season=3, good_morpho=False, fit_lbl=True, planet=[0,26,np.pi/2], kw_dico = 'lbl', col = 0,
                      color_axis='line_depth',radial_axis='r_corr',sub_dico='matching_pca',num_sim=1,hist=72)
    
    sts.lbl_fit_sinus_all(365.25, season=0, good_morpho=False, kw_dico = 'lbl', col = 0, color_axis='line_depth')
    
    #sts.lbl_fit_sinus_periodogram_simu(seasons=[0], frequency = np.linspace(1/400,1/8,4000), period = myf.my_ruler(8,400,0.1,1), 
    #                              good_morpho=False, kw_dico = 'lbl', col = 0, sub_dico=['matching_pca','matching_brute','matching_CaWCaY'], num_sim=1)
    
    sts.lbl_fit_sinus_periodogram('matching_brute_0_lbl_0_pmin_3_pmax_1000.p')
    
    
    sts.lbl_fit_sinus_film(period = myf.my_ruler(6,400,0.05,0.1), frequency = np.linspace(1/400,1/10,2000), 
                       sub_dico=['matching_pca','matching_1y'], seasons=[3], good_morpho=False, kw_dico='lbl', col=0,
                       color_axis='K', radial_axis='r_corr', cmax=None,
                       fit_lbl=True, loop=0, delay=10, planet = [0,26,np.pi],circle=[0.0,'r','-',2], hist=72, kde=True)
    


    sts.periodogram_kep(vec_lbl2, photon_noise=0.3, p_min=2, jitter=0.7, fap=1, name_ext='_yarara_lbl_v2', deg=0, fit_ecc=False, periodic=0.25)
    residuals = myc.tableXY(vec_lbl2.x,vec_lbl2.y-vec_lbl2.model_keplerian,vec_lbl2.yerr)
    residuals.split_seasons()
    rv_noise = np.mean(np.array(residuals.seasons_std)[np.array(residuals.seasons_nb)>5])

    #HD48948

    vec_ref = vec_shell.copy()

    sts.yarara_get_seasons(airmass_max=1.5)
    simu_time,std_time = sts.yarara_simulate_sampling(jdb_min=np.max(vec_ref.x),jdb_max=np.max(vec_ref.x)+365,dstep=1,season_gap=True, random_hour=False)
    

    sts.periodogram_l1(vec_ref, name_ext='_simu', photon_noise=1.3, sort_val='period', p_min=2, fap_min=-2,filter_harmonics=0.05)
    fap0 = np.array(vec_ref.l1_table['log10faps'][0:2])

    sts.periodogram_kep(vec_ref, photon_noise=0.3, p_min=2, jitter=0.7, fap=1, name_ext='_yarara_v2_lbl', deg=0, fit_ecc=False, periodic=0.25) 
    vec_ref.planet_fitted = sts.planet_fitted['yarara_v2_lbl'].sort_values(by='p',ascending=False)

    length = 7
    nb = 4
    simu_vec,simu_random = sts.yarara_quadrature_observations(38, vec_ref, simu_time, chunck_size=length, nb_chunck=nb, photon_noise=rv_noise, random_hour=std_time, optimise='k')
    sts.periodogram_l1(simu_vec, name_ext='_simu', photon_noise=1.3, sort_val='period', p_min=2, fap_min=-2,filter_harmonics=0.05)
    fap_k = np.array(simu_vec.l1_table['log10faps'][0:2])
    sts.periodogram_l1(simu_random, name_ext='_simu', photon_noise=1.3, sort_val='period', p_min=2, fap_min=-2,filter_harmonics=0.05)
    
    fap_random = np.array(simu_vec.l1_table['log10faps'][0:2])
    simu_vec,simu_random = sts.yarara_quadrature_observations(38, vec_ref, simu_time, chunck_size=length, nb_chunck=nb, photon_noise=rv_noise, random_hour=std_time, optimise='phi')
    sts.periodogram_l1(simu_vec, name_ext='_simu', photon_noise=1.3, sort_val='period', p_min=2, fap_min=-2,filter_harmonics=0.05)

    fap_phi = np.array(simu_vec.l1_table['log10faps'][0:2])
    simu_vec,simu_random = sts.yarara_quadrature_observations(27, vec_ref, simu_time, chunck_size=length, nb_chunck=nb, photon_noise=rv_noise, random_hour=std_time, optimise='p', program=[[59900,59905],[60000,60005]])
    sts.periodogram_l1(simu_vec, name_ext='_simu', photon_noise=1.3, sort_val='period', p_min=2, fap_min=-2,filter_harmonics=0.05)
    fap_p = np.array(simu_vec.l1_table['log10faps'][0:2])


    plt.close('all')

    fp,fs,fn,sp = sts.import_sun_filling()
    sts.import_table_ccf()
    ccf_rv = np.array(sts.table_ccf['CCF_kitcat_mask_Sun']['matching_instrument']['table']['rv']*1000)
    a,b,c = sts.yarara_map(
        sub_dico='matching_mad',
        add_map=['activity'],
        reference=False,
        correction_factor=True,
        wave_min=3000,
        wave_max=8000,
        Plot=False,
        rv_shift=ccf_rv*0)
    
    cond2 = (fp.y<0.03)&(sp.y<0.01)&(fn.y<1)
    cond1 = (fp.x<57700) ; metric = np.array(fp.y) ; metric[~cond1] = 0 ; cond1 = np.argsort(metric)[-sum(cond2):]
    cond1 = np.in1d(np.arange(len(fp.x)),cond1)
    cond1 = cond1|((sp.y>75)&(fp.x<58700))

    activ = np.median(a[cond1],axis=0)
    activ = myc.tableXY(c,activ,0*activ)
    quiet = np.median(a[cond2],axis=0)
    quiet = myc.tableXY(c,quiet,0*quiet)
    dico = {
        'jdb_high':fp.x[cond1],
        'jdb_low':fp.x[cond2],
        'wave':activ.x,
        'flux_high':activ.y,
        'flux_low':quiet.y
        }
    pickle.dump(dico,open(sts.dir_root+'EXPORT/Atlas_HARPN_YARARA.p','wb'))





    # planet test 
    planet_p = np.array([26.89, 36.41, 49.40]) 
    planet_k = np.array([1.5])
    
    k,p = np.meshgrid(planet_k,planet_p)
    k = np.ravel(k) ; p = np.ravel(p)
    
    
    for kp, pp in zip(k,p):
        ext = '_planet_%.0f_%.1f'%(pp,kp)
        sts.lbl_fit_sinus_periodogram_simu(seasons=[0], period = myf.my_ruler(3,400,0.01,2), planet=[kp,pp,0],
                                           kw_dico = 'lbl', col = 0, sub_dico=['matching_brute'], num_sim=1) 






    sts.import_table()
    sts.import_proxies()

    def plot(vec,ylabel=''):
        plt.figure(figsize=(18,3))
        plt.axes([0.06,0.15,0.35,0.8]) ; ax = plt.gca()
        vec.plot(markersize=3)
        plt.xlabel('Jdb - 2,400,000 [days]')
        plt.ylabel(ylabel)
        plt.axes([0.46,0.15,0.17,0.8],sharey=ax)
        vec.x -= 60478
        vec.plot(color='C0',markersize=3)    
        plt.xlim(0.31,0.79)
        plt.xlabel('Jdb - 2,400,000 [days]')
        plt.axes([0.67,0.15,0.17,0.8],sharey=ax)
        vec.plot(color='C0',markersize=3)    
        plt.xlim(1.31,1.79)
        plt.xlabel('Jdb - 2,400,000 [days]')

        plt.axes([0.89,0.15,0.10,0.8],sharey=ax)
        bins = np.linspace(np.min(vec.y),np.max(vec.y),20)
        plt.hist(vec.y[vec.x<0],color='k',alpha=0.4,bins=bins,orientation='horizontal',density=True)
        plt.hist(vec.y[vec.x>0],color='C0',alpha=0.4,bins=bins,orientation='horizontal',density=True)
        plt.show()

    hum = myc.tableXY(sts.table.jdb,sts.table.humidity)
    hum.null()
    plot(hum,ylabel='Humidity [a.u]')

    ca2 = myc.tableXY(sts.table.jdb,sts.table.CaII_cleaned,sts.table.CaII_cleaned_std)
    plot(ca2,ylabel='CaIIH&K [a.u]')

    ha = myc.tableXY(sts.table.jdb,sts.table.Ha,sts.table.Ha_std)
    plot(ha,ylabel='Ha[a.u]')

    rv = sts.import_ccf_timeseries('CCF_kitcat_mask_HD166620_B59600_E62000','matching_mad','rv')
    plot(rv,ylabel='RV [m/s]')

    fwhm = sts.import_ccf_timeseries('CCF_kitcat_mask_HD166620_B59600_E62000','matching_mad','fwhm')
    plot(fwhm,ylabel='FWHM [km/s]')
    
    vec_lbl = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_mad','rv')
    vec_lbl2 = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_detector','rv')
    proxy = myc.tableXY(vec_lbl.x,vec_lbl.y-vec_lbl2.y,0*vec_lbl.x)

    plt.figure(figsize=(8,12))
    plt.subplots_adjust(top=0.95,bottom=0.07)
    mask_jdb = vec_lbl.x<60478
    v1 = vec_lbl.masked(mask_jdb,replace=False)
    v2 = vec_lbl2.masked(mask_jdb,replace=False)
    v21 = proxy.masked(mask_jdb,replace=False)

    tab = pd.DataFrame(np.array([vec_lbl.x,vec_lbl.y,vec_lbl2.y,vec_lbl.yerr]).T,columns=['jdb','RV_raw','RV_corrected','RV_err'])
    #tab.to_csv('/Users/cretignier/Documents/Yarara/HD166620_B59600_E62000/data/e2ds/HARPN/EXPORT/RV_instrumental_corrected.csv')
    
    plt.subplot(3,1,1)
    v1.plot(color='k',fmt='.',label='$\\sigma_{\\gamma}$ = %.2f m/s'%(np.median(v1.yerr)))
    plt.legend()
    ax = plt.gca()
    plt.title(r'std = %.2f m/s'%(np.std(v1.y)))
    plt.ylabel('Raw RVs [m/s]')
    plt.subplot(3,1,2,sharex=ax,sharey=ax)
    v21.plot(color='k',fmt='.')
    plt.title(r'std = %.2f m/s'%(np.std(v21.y)))
    plt.ylabel('Inst. proxy [m/s]')
    plt.subplot(3,1,3,sharex=ax,sharey=ax)
    v2.plot(color='k',fmt='.')
    plt.title(r'std = %.2f m/s'%(np.std(v2.y)))
    plt.ylabel('Decorrelated RVs [m/s]')
    plt.savefig('/Users/cretignier/Documents/Yarara/HD166620_B59600_E62000/data/e2ds/HARPN/EXPORT/Plot1.pdf')

    plt.figure(figsize=(16,5))
    v1 = vec_lbl.masked(mask_jdb,replace=False)
    v1.periodogram(p_max=2,p_min=0.01,axis_y_var='K')

    v2 = vec_lbl2.masked(mask_jdb,replace=False)
    v2.periodogram(p_max=2,p_min=0.01,axis_y_var='K',color='g')
    
    star = 'HD128165'
    
    a = pd.read_pickle('/Users/cretignier/Documents/Yarara/%s/data/s1d/HARPN/REDUCTION_INFO/Info_reduction.p'%(star))
    b = pd.read_csv('/Users/cretignier/Documents/Yarara/%s/data/s1d/HARPN/WORKSPACE/Analyse_summary.csv'%(star))
    
    if star=='Sun':
        c=1
    else:
        c=0

    plt.subplot(3,1,1)
    plt.scatter(b['jdb'],a['matching_psf']['proxy_used'][c],s=5)
    plt.subplot(3,1,2)
    plt.scatter(b['jdb'],a['matching_psf']['proxy_used'][c+2],s=5)
    plt.subplot(3,1,3)
    plt.scatter(b['jdb'],a['matching_psf']['proxy_used'][c+4],s=5)

    alpha = np.arange(0,24,1)
    dec = np.arange(-20,90,10)

    save = []
    for i in tqdm(alpha):
        for j in dec:
            save.append([i,j])

    save2 = []
    for i,j in tqdm(save):
        airmass,time = myf.star_year_observability(
            '%s 00 00.0000'%(str(i).zfill(2)),
            '%s 00 00.0000'%(str(j).zfill(2)),
            instrument='HARPN',
            Plot=False,
            return_curve=True,
            new=False,
            year0=2021)
        save2.append(airmass)
    save2 = np.array(save2)

    save3 = save2[:,::5]
    test = np.reshape(save3,(24,11,366))

    dico = {'alpha':alpha,'dec':dec,'airmass':test}
    pickle.dump(dico,open('/Users/cretignier/Documents/THE/Visibility.p','wb'))

    from scipy.interpolate import interp2d

    alphas = None
    decs = None

    table = pd.read_pickle('/Users/cretignier/Documents/THE/Visibility.p')
    table_alix = pd.read_csv('/Users/cretignier/Documents/THE/done_the_isochrones.csv')
    table_alix['ra'] = table_alix['ra_j2000']/360*24
    table_alix['dec'] = table_alix['dec_j2000']

    alphas = np.array(table_alix['ra'])
    decs = np.array(table_alix['dec'])


    plt.figure(figsize=(15,6))
    for counter,airmass_lim in enumerate([1.5,1.7]):
        vis_days = np.sum(table['airmass']<airmass_lim,axis=2).T
        alpha = table['alpha']
        dec = table['dec']

        dec_i = np.linspace(-20,80, 100)
        alpha_i = np.linspace(0, 24, 100)
        A,D = np.meshgrid(alpha_i,dec_i)
        f = interp2d(alpha, dec, vis_days, kind='quintic')
        Z2 = f(alpha_i, dec_i)

        season_length = np.array([int(f(a, d)[0]) for a,d in zip(alphas,decs)])
        table_alix['season_length'] = season_length
        table_alix.to_csv('/Users/cretignier/Documents/THE/done_the_isochrones.csv')

        mask3 = np.array(table_alix['Teff(K)'])<6000
        mask4 = np.array(table_alix['logg'])>4.2

        lin_slope_w = -0.0019266207878483237
        lin_intercept_w = 17.6071001223549

        mask_pass = (np.array(table_alix['Teff(K)'])*lin_slope_w+lin_intercept_w>np.array(table_alix['Vmag']))

        table_final = table_alix.loc[mask3&mask4&mask_pass]

        ax = plt.subplot(1,2,counter+1) ; plt.title('Z>%.1f'%(airmass_lim))
        CS = ax.contourf(A,D,Z2,cmap='summer')
        CS = ax.contour(A,D,Z2,cmap='Greys',vmin=-300)
        ax.clabel(CS, inline=True, fontsize=10,fmt='%.0f')
        plt.scatter(table_final['ra'],table_final['dec'],color='k',marker='o',s=30-5*(table_final['Vmag']-2))
        plt.xlabel('Ra [hours]')
        plt.ylabel('Dec [deg]')



    
    