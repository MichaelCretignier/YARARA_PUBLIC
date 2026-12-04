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
# stage = -2 (preprocessing importation from dace)
# stage = -1 (launch trigger RASSINE)
# stage = 0  (postprocessing)
# stage = 1 (basic operation and statistics)
# stage = 2 (cosmics correction)
# stage = 3 (fourier correction)
# stage = 4 (telluric water correction)
# stage = 5 (telluric oxygen correction)
# stage = 6 (telluric pca correction)
# stage = 7 (ccf moment/activity correction)
# stage = 8 (frog correction ghost A)
# stage = 9 (correction stitching)
# stage = 10 (frog correction ghost B)
# stage = 11 (TH contam)
# stage = 12 (correct continuum)
# stage = 13 (correct mad)
# stage = 14 (atmospheric parameters)
# stage = 15 (correct brute)
# stage = 16 (run kitcat)
# stage = 17 (atmospheric parameters 2)
# stage = 18 (activity proxy)
# stage = 19 (correction profile)
# stage = 20 (compute all ccf)
# stage = 21 (all map)
# stage = 22 (compute lbl)
# stage = 23 (compute dbd)
# stage = 24 (compute aba)
# stage = 25 (compute bt)
# stage = 26 (compute wbw)
# stage = 27 (1 year line rejection)
# stage = 28 (final graphic summary)
# stage = 29 (YARARA RV corrections proxies Ca,SAS1Y,WB)
# stage = 30 (YARARA RV corrections proxies PCA)
# stage = 31 (l1 periodogram)
# stage = 32 (hierarchical periodogram)
# stage = 33 (yarara qc file creation)
#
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

star = 'HD20794'
ins = 'SOPHIE'
input_product = 's1d'


stage = 1000       #begin at 1 when data are already processed 
stage_break = 29   #break included
cascade = True
close_figure = True
planet_activated = False
rassine_full_auto = 1
bin_length = 1
fast = True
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
text_param = ''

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
        elif j[0]=='T':
            text_param = str(j[1])

ins = ins+'_'+drs_version

cwd = os.getcwd()
root = '/'.join(cwd.split('/')[:-1])
directory_yarara = root+'/Yarara/'            
directory_to_dace = directory_yarara + star + '/data/s1d/spectroDownload'
directory_rassine = '/'.join(directory_to_dace.split('/')[0:-1])+'/'+ins
directory_reduced_rassine = directory_rassine + '/STACKED/'
directory_workspace = directory_rassine + '/WORKSPACE/'

stage_init = stage
filename_time = directory_rassine + '/REDUCTION_INFO/Time_informations_reduction_yarara_%.0f_%.0f_%s.csv'%(stage_init,stage_break,timestamp_reduction)
myf.touch_dir(directory_rassine + '/REDUCTION_INFO')

# =============================================================================
# BEGINNING OF THE TRIGGER
# =============================================================================

myr.print_iter(verbose)

obs_loc = astrocoord.EarthLocation(lat=-29.260972*u.deg, lon=-70.731694*u.deg, height=2400) #HARPS

begin = time.time()
all_time= [begin]

time_step = {'begin':0}
button=0
instrument = ins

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
        
if stage==-2:
    
    # =============================================================================
    # EXTRACT INFORMATION IF IMPORTED FROM DACE
    # =============================================================================
    
    myr.move_extract_dace(directory_to_dace, instrument=instrument)

    myr.extract_table_dace(star, instrument=[instrument], update_table=False, auto_trend=True, degree_max=None, m=m_clipping, prefit_planet=prefit_planet, drs_version=drs_version, check_qc=check_qc)
    if os.path.exists('/'.join(directory_to_dace.split('/')[0:-1])+'/'+instrument+'/DACE_TABLE/Dace_extracted_table.csv'):
        if not os.path.exists(pd.read_csv('/'.join(directory_to_dace.split('/')[0:-1])+'/'+instrument+'/DACE_TABLE/Dace_extracted_table.csv')['fileroot'][0]):
           error = sys.exit('[ERROR] No file found according to the dace table fileroot')
    else:
        error = sys.exit()
        
    plt.close('all')
    stage, time_step = break_func(stage, 'dace_extraction', time_step, save=False)


if stage==-1:
    
    # =============================================================================
    # RUN RASSINE TRIGGER
    # =============================================================================
    
    #in topython terminal, change the Trigger file 

    myf.launch_os('python Rassine_trigger.py -s %s -i %s -a %s -b %s -d %s -l 0.01 -o %s'%(star, 'SOPHIE', str(rassine_full_auto), str(bin_length), ins, directory_rassine+'/'))
    
    reduced_files = glob.glob(directory_reduced_rassine+'RASSINE*.p')

    if len(reduced_files):   
        if not os.path.exists(directory_workspace):
            os.system('mkdir '+directory_workspace)
            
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
        print('\n [INFO] Fast analysis %s %s reference spectrum launched...\n'%(ins,['with','without'][int(reference is None)]))
        print(' [INFO] Product used for the YV2 branch : %s'%(product_v2))
    else:
        print('\n [INFO] Complete analysis %s %s reference spectrum launched...\n'%(ins,['with','without'][int(reference is None)]))

    sts.simu = {}
    sts.model_keplerian_fitted = {}
    sts.file_base_vec = myf.touch_pickle(sts.dir_root.replace('s1d',product_v2)+'KEPLERIAN/Vectors_fitted.p')
    sts.file_base_vec['matching_mad'] = {'components':[],'components_std':[]}

    sts.yarara_analyse_summary()
    bin_length = sts.yarara_get_bin_length()
    p_min = sts.pmin_periodogram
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
    sts.yarara_analyse_summary()
    sts.yarara_simbad_query()
    #sts.yarara_simbad_check_coordinates(update=False) #impossible without import raw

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
    sts.keplerian_push_candidates()

    sts.yarara_rough_rv_sys()
    sts.yarara_check_rv_sys_wrapper()
    plt.close('all')
    
    harps_mask = sts.yarara_ccf(mask=sts.mask_harps, ccf_oversampling=1, plot=True, save=True, rv_range=None) 
    sts.yarara_master_ccf('matching_diff',name_ext='_mask_HARPS')
    sts.supress_weird_ccf(sub_dico='matching_diff', supress=True)

    sts.yarara_correct_secular_acc(update_rv=True)    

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
    sts.import_dace_rhk(bin_length=bin_length)
    sts.yarara_activity_index(sub_dico='matching_diff', continuum = 'linear')
    sts.yarara_iron_lines(reference='snr')
    sts.yarara_atmos_xgb_spectroscopy(resolution=75000,phot=True)

    #table
    sts.import_table()
    
    print('\n Make SNR statistics figure')    
    sts.snr_statistic()
    print('\n Make DRS RV summary figure')
    sts.dace_statistic()
    sts.yarara_binning_statistic()
    sts.yarara_compute_magnitude()
    sts.yarara_gaia_query()
    sts.yarara_transit_def(period=100000,T0=0,duration=0.0001)
    
    print('\n Crop spectra')   
    sts.yarara_get_first_wave()
    sts.yarara_cut_spectrum(wave_min=3900,wave_max=6865.00)

    sts.yarara_get_seasons(Plot=False,airmass_max=1.5)
    sts.yarara_db_query()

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
                               k_sigma = 5)
    
    if reference is None:        
        #MEDIAN MASTER

        sts.yarara_approximate_telluric(sub_dico='matching_cosmics')

        sts.yarara_median_master(sub_dico = 'matching_cosmics', 
                         continuum = 'linear',
                         method = 'mean', #if smt else than max, the classical weighted average of v1.0
                         approx_telluric=False)
        
        sts.yarara_telluric(sub_dico = 'matching_cosmics', 
                            continuum = 'linear',
                            reference='norm',
                            resolution = 70000,
                            ratio=True)
        
        sts.yarara_master_ccf(sub_dico='matching_cosmics',name_ext='_telluric')

        sts.yarara_median_master(sub_dico = 'matching_cosmics', 
                                 continuum = 'linear',
                                 method = 'mean', #if smt else than max, the classical weighted average of v1.0
                                 approx_telluric = False)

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
    #TELLURIC FOR MEDIAN MASTER

    if reference is None:
        #MEDIAN MASTER FOR TELLURIC CORRECTION
        sts.yarara_median_master(sub_dico = 'matching_cosmics', 
                                 continuum = 'linear',
                                 method = 'mean')

    sts.yarara_telluric(sub_dico = 'matching_cosmics', 
                        mask='telluric',
                        continuum = 'linear',
                        reference='norm',
                        ratio=True,
                        resolution = 70000,
                        normalisation='left')   


    if reference is None:
        #MEDIAN MASTER FOR TELLURIC CORRECTION
        sts.yarara_median_master(sub_dico = 'matching_cosmics', 
                                 continuum = 'linear',
                                 method = 'mean')


    sts.yarara_telluric(sub_dico = 'matching_cosmics', 
                        mask='h2o',
                        continuum = 'linear',
                        reference='norm',
                        ratio=True,
                        resolution = 70000,
                        normalisation='left')   
    
    
    #CORRECT WATER TELLURIC WITH CCF
    sts.yarara_correct_telluric_proxy(sub_dico = 'matching_cosmics',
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
    #TELLURIC FOR MEDIAN MASTER
    if reference is None:
        #MEDIAN MASTER FOR TELLURIC CORRECTION
        sts.yarara_median_master(sub_dico = 'matching_cosmics', 
                                 continuum = 'linear',
                                 method = 'mean')

    #TELLURIC FOR MEDIAN MASTER
    sts.yarara_telluric(sub_dico = 'matching_cosmics', 
                        mask='o2',
                        continuum = 'linear',
                        reference='norm',
                        ratio=True,
                        resolution = 70000,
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

    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'matching_oxygen', time_step)


# =============================================================================
# TELLURIC PCA
# =============================================================================

if stage==5:
    #CORRECT TELLURIC WITH PCA    
        
    if reference is None:
        sts.yarara_median_master(sub_dico = 'matching_oxygen', 
                                 continuum = 'linear',
                                 method = 'mean' #if smt else than max, the classical weighted average of v1.0
                                 )
    
    sts.yarara_correct_telluric_gradient(sub_dico_detection = 'matching_cosmics',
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
                        resolution = 70000,
                        ratio=True, ext_image_name='telluric_corrected')

    sts.yarara_master_ccf(sub_dico='matching_pca',name_ext='_telluric', rvs = np.array(sts.table['berv'])*1000)

    del sts.all_ccf_saved['matching_pca']

    sts.yarara_telluric(sub_dico = 'matching_cosmics', 
                        continuum = 'linear',
                        reference='norm',
                        resolution = 70000,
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

    
if stage==6:
    #CORRECT ACTIVITY WITH PROXIES + CCF MOMENT
    print('\n Compute activity proxy')
    sts.yarara_iron_lines()
    sts.yarara_activity_index(sub_dico='matching_pca', continuum = 'linear')
    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_pca', ccf_oversampling=1, rv_range=None) 
    proxy_vec = sts.yarara_determine_optimal_Sindex(sub_dico='matching_cosmics', substract_map=[], pca_iteration=3)

    wave = sts.material.wave
    wave_cut = np.linspace(np.min(wave)-1,np.max(wave)+1,4).astype('int')
    wave_cut = np.array([[wave_cut[0],wave_cut[-1]]]+[[i,j] for i,j in zip(wave_cut[0:-1],wave_cut[1:])])
    wave_cut = np.hstack([wave_cut,np.array(['W','B','G','R'])[:,np.newaxis]])
    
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

        if psf_vecs is None:
            psf_vecs = [sts.ccf_fwhm.y,sts.ccf_contrast.y]
        
        if name!='W':
            psf_vec.append(psf_vecs)
    psf_vec = np.vstack(psf_vec)

    plt.close('all')
    
    sts.yarara_correct_activity(sub_dico = 'matching_pca', 
                                proxy_corr = [proxy_vec],
                                psf_corr = psf_vec,
                                smooth_corr=1, 
                                reference = ref)

    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'matching_activity', time_step)

          
# =============================================================================
# CONTINUUM
# =============================================================================
      
if stage==7:    

    sb = sts.import_dico_root('matching_activity')
    
    sts.yarara_correct_smooth(sub_dico=sb,
                           continuum='linear',
                           reference=ref,
                           window_ang = 5)
  
    if reference is None:
        sts.yarara_retropropagation_correction(correction_map='matching_smooth',
                                    sub_dico='matching_cosmics',
                                    continuum='linear')

    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'matching_smooth', time_step)   
  
    
# =============================================================================
# MAD
# =============================================================================
      
if stage==8:
    #CORRECT MAD
    sts.yarara_correct_mad(sub_dico='matching_smooth',
                           continuum='linear',
                           k_sigma = 2,
                           k_mad = 2,
                           n_iter = 1,
                           ext=['1','2'][int(reference=='master')])

    spectrum_removed = (sts.counter_mad_removed>[0.15,0.15][int(reference=='master')])
    sts.supress_time_spectra(liste=spectrum_removed)
    
    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range=None) 
    
    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'matching_mad', time_step)   

   
# =============================================================================
# STELLAR ATMOS
# =============================================================================
      
if stage==9:
    #TEMPERATURE + MODEL FIT
    
    sts.yarara_temperature_variation(plot = True, sub_dico = 'matching_pca')
    
    sts.yarara_median_master(sub_dico = 'matching_mad', 
                             continuum = 'linear',
                             method = 'median', #if smt else than max, the classical weighted average of v1.0
                             supress_telluric=False,
                             shift_spectrum=None)
    
    if reference!='master':
        sts.import_material()
        load = sts.material
        load['reference_spectrum_backup'] = load['reference_spectrum']
        load.to_pickle(sts.directory+'Analyse_material.p')
    
    sts.yarara_cut_spectrum(wave_min=None, wave_max=6834)
        
    sts.yarara_iron_lines()
    sts.yarara_atmos_xgb_spectroscopy(resolution=75000,phot=True) 
    sts.yarara_stellar_atmos(sub_dico='matching_diff', reference='master', continuum='linear') #sub_dico only for errorbars

    sts.yarara_correct_continuum_absorption(model=None, T=None, g=None)

    sts.yarara_activity_mhk(substract_map = [])

    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_psf', ccf_oversampling=1, rv_range=None)     
    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range=None) 

    sts.yarara_snr_curve(snr_flat=500,sub_dico='matching_mad',ext=['0','1'][int(reference=='master')],limit_auto=2)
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
    
if stage==10:
    #CORRECT BRUTE    
    sts.yarara_correct_borders_pxl(pixels_to_reject=np.hstack([np.arange(1,30), np.arange(1922,1952)]))
    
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

if stage==11:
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
    
    if False:
        sts.kitcat_produce_generic_mask(telluric_tresh=0.01,weight_col='weight_rv',clean=False,rv_sys=None)    

    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'kitcat', time_step)

        
# =============================================================================
# STELLAR ATMOS2
# =============================================================================
    
if stage==12:
    #for plot comparison
    ccf_output = sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', save=False, rv_range = None, delta_window=5, ccf_oversampling=3)     
    sts.yarara_master_ccf(sub_dico='matching_mad',name_ext='_mask_HARPS')

    sts.import_magicat(rv_range=2)
    sts.yarara_ccf(mask=sts.magicat, plot=True, sub_dico='matching_mad', save=False, rv_range=None, delta_window=5, ccf_oversampling=3,ext_image_name='MagiCat') 
    sts.yarara_master_ccf(sub_dico='matching_mad',name_ext='_mask_MAGICAT')    

    ccf_output = sts.yarara_ccf(mask = 'kitcat_cleaned_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', save=False, rv_range = None, delta_window=5, ccf_oversampling=3)
    sts.yarara_master_ccf(sub_dico='matching_mad')
        
    sts.yarara_vsin(fwhm_star=sts.fwhm, fwhm_inst=5.5, vmicro=None)

    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'stellar_atmos2', time_step)

        
# =============================================================================
# ACTIVITY PROXY
# =============================================================================

if stage==13:
    #WB ACTIVITY
    sts.yarara_activity_index(sub_dico='matching_psf', continuum = 'linear', substract_map=['smooth','mad'])
    
    sts.yarara_activity_index_pca(
        sub_dico='matching_cosmics',
        substract_map=[],
        low_pass_freq=0.035*0,
        proxies=['CaIIH','CaIIK'],
        rv = sts.import_ccf_timeseries('CCF_kitcat_mask_%s'%(sts.starname),'matching_mad','rv'),
        proxies_supp=[])

    sts.yarara_activity_index_pca(
        sub_dico='matching_smooth',
        add_map=[],
        low_pass_freq=0.035*0,
        proxies=['CaIIH','CaIIK'],
        rv = sts.import_ccf_timeseries('CCF_kitcat_mask_%s'%(sts.starname),'matching_mad','rv'),
        proxies_supp=[])

    sts.yarara_activity_index_pca(
        sub_dico='matching_mad',
        add_map=['activity','fourier'],
        low_pass_freq=0.035*0,
        proxies=['CaIIH','CaIIK'],
        rv = sts.import_ccf_timeseries('CCF_kitcat_mask_%s'%(sts.starname),'matching_mad','rv'),
        proxies_supp=[])

    sts.import_dico_tree()

    if np.array(sts.dico_tree.loc[sts.dico_tree['dico']=='matching_activity','valid'])[0]:

        sts.ccf_tomography = {}
        
        sts.yarara_doppler_tomography(
            sub_dico='matching_mad',
            add_map=['activity'],
            contam_region=True,#False, 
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
            mask_ccf='auto')

    ccf_output = sts.yarara_ccf(mask = 'kitcat_cleaned_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', save=False, rv_range = None,  ccf_oversampling=3) 
    bis_pca = sts.yarara_ccf_bis(ccf_output,sub_dico='matching_mad',reduction='pca')
    
    bis = bis_pca[0] 
    bis2 = bis_pca[1]
    sts.yarara_obs_info(kw=['BIS',bis.y])
    sts.yarara_obs_info(kw=['BIS_std',bis.yerr])
    sts.yarara_obs_info(kw=['BIS2',bis2.y])
    sts.yarara_obs_info(kw=['BIS2_std',bis2.yerr])
    
    ccf_output['rv'].yerr+=0.7
    
    if close_figure:
        plt.close('all')  

    stage, time_step = break_func(stage, 'activity_proxy', time_step)
    
# =============================================================================
# ALL CCF
# =============================================================================

if stage==14:
    #COMPUTE ALL DICTIONNARY CCF    

    dust = sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_diff', save=False, rv_range = None, delta_window=5, ccf_oversampling=3,ext_image_name='comp_DRS')     
    dust = sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', save=False, rv_range = None, delta_window=5, ccf_oversampling=3,ext_image_name='comp_YV1')     
    dust = sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', add_map = ['activity'], save=False, rv_range = None, delta_window=5, ccf_oversampling=3,ext_image_name='comp_YA')     

    for mask_ccf in [sts.mask_harps,'kitcat_mask_'+sts.starname+'.p']:
        sts.yarara_ccf_all(continuum='linear', 
                           mask = mask_ccf, 
                           rv_range = None, 
                           ccf_oversampling=1, 
                           dicos = ['all','light'][int(fast)])

    sts.yarara_ccf_replace_nan()
        
    if False:
        for sub_dico in ['matching_smooth','matching_mad']:
            sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico=sub_dico, ccf_oversampling=1, rv_range = None) 
            sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico=sub_dico, ccf_oversampling=1, rv_range = None) 
        
            
    stage, time_step = break_func(stage, 'all_ccf', time_step)

 
# =============================================================================
# ALL MAP
# =============================================================================       

if stage==15:
    print('\n')
    sts.yarara_map_all(wave_min=3920, wave_max=3980)
    plt.close('all')
    sts.yarara_map_all(wave_min=4430, wave_max=4500)
    plt.close('all') 
    sts.yarara_map_all(wave_min=4830, wave_max=4900)
    plt.close('all') 
    sts.yarara_map_all(wave_min=5730, wave_max=5800)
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
        
    dust = sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_cosmics', save=False, rv_range = None, delta_window=5, ccf_oversampling=1,ext_image_name='comp_test')     


# =============================================================================
# LBL
# =============================================================================
    
if stage==16:
    #COMPUTE LBL
    sts.yarara_lbl(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3)
    
    sts.yarara_lbl_iter(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, flux_max=0.95, oversampling=10, normalised=False, rm_outliers=False)
 
    sts.instrument = ins
    sts.kitcat_statistic_lbl(clean=False,telluric_tresh=1)      
 
    stage, time_step = break_func(stage, 'lbl', time_step)
              
    
if fast:
    dicos = ['matching_mad']
else:
    dicos = ['matching_mad','matching_pca','matching_diff']

# =============================================================================
# DBD
# =============================================================================

if stage==17:    
    #COMPUTE DBD
    sts.yarara_dbd(
        kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', 
        calib_std=1e-3, 
        all_dico=dicos, 
        width_rv=3)
    
    stage, time_step = break_func(stage, 'dbd', time_step)


# =============================================================================
# ABA
# =============================================================================
    
if stage==18:
    #COMPUTE ABA
    sts.yarara_aba(
        kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', 
        calib_std=1e-3, 
        all_dico=dicos)
    
    stage, time_step = break_func(stage, 'aba', time_step)


# =============================================================================
# BT
# =============================================================================
    
if stage==19:
    #COMPUTE BT
    if False:
        sts.yarara_bt(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, all_dico=dicos)
    
    stage, time_step = break_func(stage, 'bt', time_step)


# =============================================================================
# WBW
# =============================================================================
     
if stage==20:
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

if stage==21:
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

if stage==22:
    
    sts.copy_spectrum()
    
    sts.yarara_curve_rv(poly_deg=0, metric='gaussian',last_dico='matching_1y')
    
    if close_figure:
        plt.close('all')
    
    sts.yarara_plot_all_rv('CCF_kitcat_mask_'+sts.starname, 'matching_morpho', ofac=10, photon_noise=0.7, deg_detrending=2, p_min=p_min, method='iterative')

    if close_figure:
        plt.close('all')
        
    stage, time_step = break_func(stage, 'final_plot_v1', time_step)

        
# =============================================================================
# POST RV CORRECTION (CA,WB,BIS)
# =============================================================================       

if stage==23:
          
    print('\n Determine rotationnal period')

    sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, pmax=100, rhk=1, ca2=0, ha=1, h=0, wb=0, mg1=0, nad=0, bis=0, cb=0, fwhm=1, vspan=1, rv=1, product=product_v2)
    sts.yarara_star_info(Pmag=['YARARA',np.round(sts.Pmag,1)])
    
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
except:
    pass

if stage==24:    
    sub_dico1 = 'matching_mad'
           
    # =============================================================================
    # shell correction 
    # =============================================================================
    
    sts.dir_root =  sts.dir_root.replace(product_v2,'s1d')
    sts.directory =  sts.directory.replace(product_v2,'s1d')

    for comp_kept in [5]:    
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
                                nb_comp_kept=comp_kept,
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
                                cv_frac_affected=0.01,
                                treshold_percent=95,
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
                          z_crit=0.25, time_detrending=0)

    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'matching_shell', time_step)

if stage==25:

    sub_dico1 = 'matching_shell'
                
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
                          z_crit=0.25, time_detrending=0, condition_satisfied=sts.component_detected)

    
    sts.lbl_filter_outliers('matching_color',kw='lbl_iter',product=product_v2,sigma_lim=2.5)
    sts.lbl_filter_outliers('matching_color',kw='lbl',product=product_v2,sigma_lim=2.5)

    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'matching_color', time_step)

if stage==26:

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
                          z_crit=0.25, time_detrending=0,condition_satisfied=sts.component_detected)

    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'matching_empca', time_step)

if stage==27:

    rv_std_ins = 2.0
    sts.lbl_treshold_blue(sub_dicos=['matching_diff','matching_morpho','matching_empca'],wave_bins=10)    
    sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, pmax=100, rhk=1, ca2=0, ha=1, h=0, wb=0, mg1=0, nad=0, bis=0, cb=0, fwhm=1, vspan=1, rv=1)
    sts.yarara_star_info(Pmag=['YARARA',np.round(sts.Pmag,1)])
    #sts.yarara_polar_rotation(windows=None) 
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
    
    sts.yarara_plot_comp_dace_v3('LBL_ITER_kitcat_mask_'+sts.starname,
                                 sub_dico1='matching_mad', 
                                 sub_dico2='matching_empca',
                                 photon_noise=rv_std_ins,
                                 zorder1=3,
                                 zorder2=3,
                                 p_min=p_min,
                                 m_out=2,
                                 reference='DRS',
                                 axis_y_var='p',
                                 substract_model = True)    
    
    sts.yarara_plot_comp_dace_v2('CCF_kitcat_mask_'+sts.starname, 
                                 sub_dico='matching_mad', 
                                 photon_noise=rv_std_ins, p_min=p_min,
                                 zorder1=3,
                                 zorder2=3,
                                 substract_model = True)
    
    sts.yarara_plot_comp_dace_v3('CCF_kitcat_mask_'+sts.starname,
                                sub_dico1='matching_mad', 
                                sub_dico2='matching_empca',
                                photon_noise=rv_std_ins,
                                zorder1=3,
                                zorder2=3,
                                p_min=p_min,
                                m_out=2,
                                reference='DRS',
                                axis_y_var='p',
                                substract_model = True) 


    sts.yarara_plot_all_rv('LBL_kitcat_mask_'+sts.starname, 'matching_empca', ofac=10, photon_noise=2.0, deg_detrending=2, p_min=p_min, method='tree')
    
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

if stage==28:
    sts.import_table()
    sts.import_lbl_iter()
    rv_std_sg = 0#sts.star_info['SG']['ARVE']
    rv_std_oscgran = np.array(sts.table.rv_texp_std)
    rv_std_ins = np.sqrt(2.0**2 + rv_std_sg**2 + rv_std_oscgran**2) 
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
    
    sts.keplerian_clean()
        
    for name in list(ts.keys()):
        v = ts[name]
        sts.periodogram_kep(v, photon_noise=rv_std_ins, jitter=0.0, fap=fap, name_ext='_'+name, deg=1, p_min=p_min, periods=list(v.l1_table['period']), name_pre='l1_', fit_ecc=True, periodic=0.25, fit_from='raw', get_back='resolved')
    
    os.system('rm -rf '+sts.dir_root+'KEPLERIAN/Keplerian_l1_yarara_empca*days*png')
    
    myf.pickle_dump(sts.planet_fitted, open(sts.dir_root+'KEPLERIAN/Planets_fitted_table_l1.p','wb'))
    
    sts.keplerian_draw_model(name_ext='_l1')
    
    sts.yarara_add_keplerians(v1='matching_mad',v2='matching_empca',table_to_read='l1',filter_QC=False)

    if close_figure:
        plt.close('all')
        
    stage, time_step = break_func(stage, 'l1_periodogram', time_step)

if stage==29:
    sts.import_table()
    sts.import_lbl_iter()
    rv_std_sg = 0#sts.star_info['SG']['ARVE']
    rv_std_oscgran = np.array(sts.table.rv_texp_std)
    rv_std_ins = np.sqrt(2.0**2 + rv_std_sg**2 + rv_std_oscgran**2) 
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

    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'gls_periodogram', time_step, offset=1)
    

# =============================================================================
# PRODUCE QC FILE YARARA
# =============================================================================

if stage==30:  
    try:
        os.system('touch '+root+'/Yarara/'+star+'/data/s1d/YARARA_LOGS/'+ins+'/yarara_finished.txt')
        print(' [INFO] YARARA reduced correctly up to the end !\n')
    except:
        print(' [WARNING] Cannot save the qc file yarara \n')

myr.print_iter(time.time() - begin)

try:
    sts.plot_info_reduction(kw='yarara_%.0f_%.0f'%(stage_init,stage_break))
except:
    pass
    

# =============================================================================
# MOON CONTAMINATION (IN DEV)
# =============================================================================

if stage==35:
    #27.318678820987667
    sts.yarara_get_moon_rv(obs_loc)
    sts.import_table()
    moon2 = np.array(sts.table.rv_moon)
    berv = np.array(sts.table.berv)
    sts.yarara_time_variations(wave_min=5500,wave_max=5600,sub_dico='matching_thar',berv_shift=moon2)
    

# =============================================================================
# MERGE INSTRUMENT
# =============================================================================

if stage==36:
    sts.yarara_plot_all_rv('LBL_kitcat_mask_'+sts.starname, 'matching_mad', ofac=10, photon_noise=0.3)
    plt.close('all')


if stage==37:
    sts.snr_statistic()
    sts.dace_statistic()

if stage==38:
    #activity_indicators
    sts.yarara_stellar_atmos(sub_dico='matching_diff', reference='master', continuum='linear')
    sts.yarara_correct_continuum_absorption(model=None, T=None, g=None)
    sts.yarara_activity_index(sub_dico='matching_pca', continuum = 'linear', substract_map=['mad','smooth'])
    
if stage==39:
    sts.ccf_order_per_order('kitcat_mask_'+sts.starname+'.p',sub_dico='matching_diff',color=0)
    sts.ccf_order_per_order(sts.mask_harps,sub_dico='matching_diff',color=1)
    sts.ccf_order_per_order('kitcat_mask_'+sts.starname+'.p',sub_dico='matching_mad',color=2) 
    plt.show()
    plt.savefig(sts.dir_root+'IMAGES/CCF_order_by_order.png')
    
if stage==40:
    sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, rhk=1, ca2=0, ha=1, h=0, wb=1, mg1=0, nad=0, bis=1, rv=1)
    sts.yarara_star_info(Pmag=['YARARA',np.round(sts.Pmag,1)])
    #sts.yarara_curve_rv(poly_deg=2, metric='gaussian')

if stage==41:
    if len(glob.glob(sts.dir_root+'WORKSPACE/RASSINE*.p')):
        sts.yarara_analyse_summary(rm_old=True)
    
if stage==42:
    sts.yarara_merge_instrument(instruments=['HARPS03','HARPS15','HARPN','ESPRESSO'],main_ins=None)
    
if stage==43:
    vec_lbl = sts.import_ccf_timeseries('LBL_kitcat_mask_'+sts.starname,'matching_morpho','rv')
    vec_lbl2 = sts.import_ccf_timeseries('LBL_kitcat_mask_'+sts.starname,'matching_empca','rv')
    sts.export_to_dace(vec_lbl, ext='_v1')    
    sts.export_to_dace(vec_lbl2, ext='_v2')    

if stage==44:
    sts.lbl_fit_sinus_film(period = myf.my_ruler(10,55,0.1,0.25), frequency = np.linspace(1/400,1/10,2000), 
                   sub_dico=['matching_pca'], seasons=[0], good_morpho=False, kw_dico='lbl', col=0,
                   color_axis='line_depth', radial_axis='r_corr', cmax=1, cmin=0,  bbox=(0.15, -0.2),
                   fit_lbl=True, loop=0, delay=10, planet = [0,26,np.pi],circle=[0.0,'r','-',2], hist=72, kde=False)

    sts.lbl_fit_sinus_film(period = myf.my_ruler(10,55,0.1,0.25), frequency = np.linspace(1/400,1/10,2000), 
                   sub_dico=['matching_pca'], seasons=[0], good_morpho=False, kw_dico='dbd', col=0,
                   color_axis='line_depth', radial_axis='r_corr', cmax=1, cmin=0,  bbox=(0.15, -0.2),
                   fit_lbl=True, loop=0, delay=10, planet = [0,26,np.pi],circle=[0.0,'r','-',2], hist=72, kde=False)    
    
if stage==61:
    myr.venting_params(star, instrument)
    sts.yarara_iron_lines(reference='snr')
    sts.yarara_iron_lines()
    sts.yarara_atmos_xgb_spectroscopy(resolution=75000,phot=True)
    sts.yarara_stellar_atmos(sub_dico='matching_diff', reference='master', continuum='linear') #sub_dico only for errorbars
    sts.yarara_correct_continuum_absorption(model=None, T=None, g=None)
    sts.yarara_activity_mhk()

if stage==62:
    sts.import_dace_rhk(bin_length=bin_length)
    sts.yarara_check_rv_sys()
    sts.yarara_activity_index(sub_dico='matching_psf', continuum = 'linear', substract_map=['smooth','mad'])
    proxy_vec = sts.yarara_determine_optimal_Sindex(sub_dico='matching_cosmics', substract_map=[], pca_iteration=3)
    sts.yarara_activity_mhk()
    sts.yarara_activity_mha()
    
    #sts.yarara_determine_optimal_Sindex()
    #sts.yarara_determine_optimal_psf()
    #sts.dbd_psf(sub_dico='matching_pca')

if stage==63:
    sts.yarara_activity_index(sub_dico='matching_psf', continuum = 'linear', substract_map=['thar','mad','stitching','smooth'])
    sts.yarara_stellar_atmos(sub_dico='matching_diff', reference='master', continuum='linear') #sub_dico only for errorbars
    sts.yarara_teff_spectroscopic(sub_dico='matching_mad',master='master')
    #sts.yarara_activity_mhk()

if stage==69:
    vec_lbl2 = sts.import_ccf_timeseries('LBL_kitcat_mask_'+sts.starname,'matching_empca','rv')
    vec_ref = sts.import_dace_sts()
    
    sts.simu_detection_limit2(vec_lbl2, ext='_yarara_v2_lbl', photon_noise = 0.7, degree_detrending=2,
                            nb_phase = 36, fap=0.99,
                            k = np.arange(0.2, 5.1, 0.2), 
                            p = myf.my_ruler(2.9, 2000, 0.1, 50),
                            tresh_diff=0.1, tresh_phase=0.2,
                            button_phi = 1, button_k = 1, highest=False)   

    sts.simu_detection_limit2(vec_ref, ext='_drs', photon_noise = 0.7, degree_detrending=2,
                            nb_phase = 36, fap=0.99,
                            k = np.arange(0.2, 5.1, 0.2), 
                            p = myf.my_ruler(2.9, 2000, 0.1, 50),
                            tresh_diff=0.1, tresh_phase=0.2,
                            button_phi = 1, button_k = 1, highest=False)   
    
    sts.plot_detection_limit2(file_ref=None, file=None, Mstar=None, overfit=3, color_line='k',cmap='viridis')
    
if stage==84: 
    try:
        sts.yarara_atmos_xgb_spectroscopy()
    except:
        pass
    sts.yarara_snaky(sub_dico='matching_diff', tag=Number)
    sts.import_snaky()
    sts.yarara_ID_card()

if stage==999:
    sts.import_table()
    sts.import_star_info()
    sts.import_telluric()
    sts.star_spec = sts.spectrum(norm=True,num=np.argmax(sts.table.snr))
    sts.file_test = sts.import_spectrum(num=np.argmax(sts.table.snr))
    try:
        sts.import_kitcat()
    except:
        pass
        
# =============================================================================
# SAVE TIME
# =============================================================================

myr.print_iter(time.time() - begin)

if button:
    table_time = pd.DataFrame(time_step.values(),index=time_step.keys(),columns=['time_step'])
    table_time['frac_time']=100*table_time['time_step']/np.sum(table_time['time_step'])
    table_time['time_step'] /= 60 #convert in minutes
    filename_time = sts.dir_root+'REDUCTION_INFO/Time_informations_reduction_%s.csv'%(time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()))
    table_time.to_csv(filename_time)
    
    myf.make_sound('Ya ra ra has finished')    
    
if stage==666:
    sts.reset_yarara()

if False:     
    # =============================================================================
    # MORE analysis
    # =============================================================================
        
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
    
        
    #lbl analysis
    
    sts.lbl_plot(kw_dico='lbl',col=0,num=2113,sub_dico=['matching_diff','matching_pca','matching_brute'])
    
    sts.lbl_fit_sinus(36, season=3, good_morpho=False, fit_lbl=True, planet=[0,26,np.pi/2], kw_dico = 'lbl', col = 0,
                      color_axis='line_depth',radial_axis='r_corr',sub_dico='matching_pca',num_sim=1,hist=72)
    
    sts.lbl_xgb_cat(sub_dico='matching_empca', kw_dico='lbl_iter', season=3, period=36, analysis='all', var='r', percentile=20, Plot=True, my_dpi=192) 
    
    sts.lbl_fit_sinus_all(365.25, season=0, good_morpho=False, kw_dico = 'lbl', col = 0, color_axis='line_depth')
    
    #sts.lbl_fit_sinus_periodogram_simu(seasons=[0], frequency = np.linspace(1/400,1/8,4000), period = myf.my_ruler(8,400,0.1,1), 
    #                              good_morpho=False, kw_dico = 'lbl', col = 0, sub_dico=['matching_pca','matching_brute','matching_CaWCaY'], num_sim=1)
    
    sts.lbl_fit_sinus_periodogram('matching_brute_0_lbl_0_pmin_3_pmax_1000.p')

    sts.lbl_fit_sinus(36.5, 
                       sub_dico='matching_pca', season=3, good_morpho=False, kw_dico='dbd', col=0, deg=0,
                       color_axis='K', radial_axis='r_corr', cmax=None, 
                       fit_lbl=True, hist=72, kde=False)    
    
    sts.lbl_fit_sinus_film(period = myf.my_ruler(10,55,0.1,0.25), frequency = np.linspace(1/400,1/10,2000), 
                       sub_dico=['matching_pca'], seasons=[3], good_morpho=False, kw_dico=['lbl','dbd'], col=0,
                       color_axis='line_depth', radial_axis='r_corr', cmax=1, cmin=0,  bbox=(0.15, -0.2),
                       fit_lbl=True, loop=0, delay=10, planet = [0,26,np.pi],circle=[0.0,'r','-',2], hist=72, kde=False)
    
    

    # planet test 
    planet_p = np.array([26.89, 36.41, 49.40]) 
    planet_k = np.array([1.5])
    
    k,p = np.meshgrid(planet_k,planet_p)
    k = np.ravel(k) ; p = np.ravel(p)
    
    
    for kp, pp in zip(k,p):
        ext = '_planet_%.0f_%.1f'%(pp,kp)
        sts.lbl_fit_sinus_periodogram_simu(seasons=[0], period = myf.my_ruler(3,400,0.01,2), planet=[kp,pp,0],
                                           kw_dico = 'lbl', col = 0, sub_dico=['matching_brute'], num_sim=1) 

    
    
    for name,v in zip(['drs','yarara_v1_lbl','yarara_v2_lbl','yarara_shell','yarara_shell7','yarara_color'],[vec_ref, vec_lbl, vec_lbl2, vec_shell, vec_shell_all, vec_color]):
        sts.periodogram_kep(v, photon_noise=0.3, jitter=0.7, 
                            fap=1, name_ext='_'+name, deg=1, 
                            p_min=2, fit_ecc=False, species=sts.table['ins'], 
                             periodic=0.25, transits={'11.6':[58631.6976,58643.2891,58944.3755,58955.9500,58967.5250,59037.1900],
                                                      '27.6':[58650.9018,58954.4100,59036.9900,59009.5900],
                                                      '107.5':[59009.7500],
                                                      '328':[59009.7500]})
                                                     
        sts.periodogram_kep(v, photon_noise=0.3, jitter=0.7, 
                            fap=1, name_ext='_'+name, deg=1, 
                            p_min=2, fit_ecc=False, species=sts.table['ins'], 
                             periodic=0.25, transits=[58631.6976,58643.2891,58944.3755,58955.9500,58967.5250,59037.1900])    
    
    
    
    flux, flux_std, conti, conti_err = sts.import_sts_flux(load=['flux','flux_err','matching_diff','continuum_err'])
    wave = np.array(sts.material.wave)

    plt.subplot(2,2,1)
    jdb1 = sts.table.jdb[86:136]
    flux1 = conti[86:136,::1000].T/conti[86:136,110000]
    couleur1 = np.mean(flux1[-5:],axis=0)/np.mean(flux1[0:5],axis=0)
    couleur1 /= np.median(couleur1)
    t = myc.table(flux1)
    t.plot(x=wave[::1000],color=abs(jdb1-np.mean(jdb1)),cmap='jet',new=False)
    plt.ylabel('Continuu/Continuum(5000)')
    plt.subplot(2,2,2)
    plt.plot(jdb1,couleur1,'k.-')
    plt.xlabel('Jdb')
    plt.subplot(2,2,3)
    flux2 = conti[136:,::1000].T/conti[136:,100000]
    couleur2 = np.mean(flux2[-5:],axis=0)/np.mean(flux2[0:5],axis=0)
    couleur2 /= np.median(couleur2)
    jdb2 = sts.table.jdb[136:]
    t = myc.table(flux2)
    t.plot(x=wave[::1000],color=abs(jdb2-np.mean(jdb2)),cmap='jet',new=False)
    plt.xlabel('Wave')
    plt.ylabel('Continuu/Continuum(5000)')
    plt.subplot(2,2,4)
    plt.plot(jdb2,couleur2,'k.-')
    plt.xlabel('Jdb')

    dust = sts.yarara_ccf(
        mask = 'kitcat_mask_'+sts.starname+'.p', 
        plot=True, 
        sub_dico='matching_cosmics', 
        save=False, rv_range = None, 
        delta_window=5, ccf_oversampling=1,
        ext_image_name='comp_test1',time_min=59590)

    dust2 = sts.yarara_ccf(
        mask = 'kitcat_mask_'+sts.starname+'.p', 
        plot=True, 
        sub_dico='matching_cosmics',
        reference=False, 
        save=False, rv_range = None, 
        delta_window=5, ccf_oversampling=1,
        ext_image_name='comp_test2',time_min=59590)

    dust2 = sts.yarara_ccf(
        mask = 'G2', 
        plot=True, 
        sub_dico='matching_cosmics',
        reference=False, 
        save=False, rv_range = None, 
        delta_window=5, ccf_oversampling=1,
        ext_image_name='comp_test2',time_min=59590)

    plt.figure('ccf')
    dust['rv'].plot(color=None)
    dust2['rv'].plot(color=None)

    tab = pd.DataFrame(np.array([dust['rv'].x, dust['rv'].y, dust['rv'].yerr, dust['contrast'].y, dust['fwhm'].y,np.hstack([couleur1,couleur2])]).T,columns=['jdb','rv','rv_std','contrast','fwhm','color'])
    tab.to_csv('/Users/cretignier/Desktop/YARARA_public_release/HD73344/HD73344_rassine.csv')



    