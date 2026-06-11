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
ins = 'ESPRESSO19'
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
drs_version = '3.2.5'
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

if len(drs_version.split('.'))>2:
    drs_version = 'new'
else:
    drs_version = 'old'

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
# BEGINNING OF THE TRIGGER
# =============================================================================

myr.print_iter(verbose)

obs_loc = astrocoord.EarthLocation(lat=-24.627622*u.deg, lon=-70.405075*u.deg, height=2635) #ESPRESSO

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
    
    #in topython terminal, change the Trigger file 
    myf.launch_os('python Rassine_trigger.py -s %s -i %s -a %s -b %s -d %s -l 0.01 -o %s'%(star, [instrument,'ESPRESSO'][drs_version!='old'], str(rassine_full_auto), str(bin_length), ins, directory_rassine+'/'))
    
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
    #file_test = sts.import_spectrum()
    sts.planet = bool(len(directory_workspace.split('_planet'))>1)
    sts.instrument = ins
    
    print('------------------------\n STAR LOADED : %s \n------------------------'%(sts.starname))
    
    if fast:
        print('\n [INFO] %s analysis %s %s reference spectrum launched...\n'%(['Fast','Super fast'][fast-1],ins,['with','without'][int(reference is None)]))
    else:
        print('\n [INFO] Complete analysis %s %s reference spectrum launched...\n'%(ins,['with','without'][int(reference is None)]))

    sts.yarara_analyse_summary()
    bin_length = sts.yarara_get_bin_length()
    p_min = sts.pmin_periodogram
    
    products=['s1d']
    
except:
    print('\n [ERROR] No files found')
    if stage>=0:
        stage = 9999

    
if stage==777: #to rerun the pipeline automatically from the last step in case of a crash (however pickle may be corrupted...)
    sts.import_dico_tree()
    sts.import_material()
    last_dico = np.array(sts.dico_tree['dico'])[-1]
    if 'reference_spectrum_backup' in sts.material.keys():
        reference='master'
    else:
        reference=None
        stage_break = 14
    vec = {'matching_diff':1,'matching_cosmics':2,'matching_fourier':3,'matching_telluric':4,'matching_oxygen':5,'matching_pca':6,
           'matching_activity':7,'matching_ghost_a':8,'matching_stitching':9,'matching_ghost_b':10,'matching_thar':11,'matching_berv':11,
           'matching_smooth':12,'matching_mad':13,'matching_brute':14,'matching_morpho':25,'matching_shell':27,'matching_color':27,'matching_empca':28}
    stage = vec[last_dico]+1
    
        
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
    #sts.yarara_check_fwhm()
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
    yv0['rv'].export_to_dace(sts.dir_root+'KEPLERIAN/'+sts.starname+'_magicat_timeseries.rdb',species=['ESPRESSO19']*len(sts.table))
    #sts.export_to_dace(yv0['rv'],ext='_magicat',ccf_dico='matching_diff')  
    harps_mask = sts.yarara_ccf(sub_dico='matching_diff', mask=sts.mask_harps, ccf_oversampling=1, plot=True, save=True, rv_range=None) 
    sts.yarara_statistic(sub_dico='matching_diff',ext_num='X',rv_label='YV0',ccf_mask='CCF_'+sts.mask_harps,match_drs_ylim=False)
    harps_mask['rv'].rms_w()
    sts.yarara_star_info(RV_rms=['RV0',np.round(harps_mask['rv'].rms,2)])

    snr = myc.tableXY(sts.table.jdb,sts.table.snr)
    snr.y = 1/np.sqrt(1/5000**2+1/snr.y**2)
    sts.yarara_obs_info(kw=['SNR_computed',snr.y])

    sts.supress_weird_snr(ext='0')

    sts.scale_cmap()
    
    sts.yarara_supress_doubtful_spectra(supress=False, sup105=0.06)
            
    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'preprocessing', time_step)

        
if stage==1:
    #STATISTICS
    #sts.yarara_star_info(sp_type='K1V', Mstar=1.0, Rstar=1.0)
    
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
    sts.yarara_cut_spectrum(wave_min=3900,wave_max=7860.00)

    sts.yarara_get_seasons(Plot=False,airmass_max=1.5)

    if close_figure:
        plt.close('all')
        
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
        sts.yarara_median_master(sub_dico = 'matching_cosmics', 
                         continuum = 'linear',
                         method = 'mean')
        
        sts.yarara_telluric(sub_dico = 'matching_cosmics', 
                            continuum = 'linear',
                            reference='norm',
                            ratio=True)
        
        sts.yarara_master_ccf(sub_dico='matching_cosmics',name_ext='_telluric',rvs = np.array(sts.table['berv'])*1000)

        sts.yarara_median_master(sub_dico = 'matching_cosmics', 
                                 continuum = 'linear',
                                 method = 'mean')

    sts.yarara_temperature_variation(plot = True, sub_dico = 'matching_cosmics')
    sts.yarara_iron_lines()
    sts.yarara_atmos_xgb_spectroscopy()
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
# OXYGEN BANDS
# =============================================================================
    
if stage==3:
    #CORRECT OXYGEN BANDS
    
    sts.yarara_telluric(sub_dico = 'matching_cosmics', 
                mask='o2',
                continuum = 'linear',
                reference='norm',
                ratio=True,
                normalisation='left')  
    

    sts.yarara_correct_oxygen_bands(sub_dico='matching_cosmics', 
                                    berv_shift = 'berv', 
                                    berv_offset=sts.berv_offset,
                                    continuum='linear',
                                    debug_plot=False,
                                    iteration=3,
                                    percentile = 50, 
                                    step_flux = 0.05)
        
    if close_figure:
        plt.close('all')
                
    stage, time_step = break_func(stage, 'matching_oxy_bands', time_step)

    
    
# =============================================================================
# TELLURIC WATER
# =============================================================================

if stage==4:
    #CORRECT TELLURIC WATER
    
    sb = sts.import_dico_root('matching_oxy_bands')  

    if reference is None:
        #MEDIAN MASTER FOR TELLURIC CORRECTION
        sts.yarara_median_master(sub_dico = sb, 
                                 continuum = 'linear',
                                 method = 'mean')

    sts.yarara_telluric(sub_dico = sb, 
                        mask='telluric',
                        continuum = 'linear',
                        reference=True,
                        ratio=True,
                        normalisation='left')   


    if reference is None:
        #MEDIAN MASTER FOR TELLURIC CORRECTION
        sts.yarara_median_master(sub_dico = sb, 
                                 continuum = 'linear',
                                 method = 'mean')


    sts.yarara_telluric(sub_dico = sb, 
                        mask='h2o',
                        continuum = 'linear',
                        reference=True,
                        ratio=True,
                        normalisation='left',
                        wave_min=None,
                        wave_max=None)   
    
    
    #CORRECT WATER TELLURIC WITH CCF
    sts.yarara_correct_telluric_proxy(sub_dico = sb,
                                      sub_dico_output='telluric',
                                      reference = 'master',
                                      proxies_corr = ['h2o_depth','h2o_fwhm'], 
                                      wave_min_correction = 4400,
                                      wave_max_correction = 7450,
                                      min_r_corr = None,
                                      smooth_corr=5,
                                      percent_max=25,
                                      sigma_ext=2)

    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'matching_telluric', time_step)



# =============================================================================
# TELLURIC OXYGEN
# =============================================================================

if stage==5:
    #CORRECT OXYGEN WATER    
    
    if reference is None:
        #MEDIAN MASTER FOR TELLURIC CORRECTION
        sts.yarara_median_master(sub_dico = 'matching_oxy_bands', 
                                 continuum = 'linear',
                                 method = 'mean')

    sts.yarara_telluric(sub_dico = 'matching_oxy_bands', 
                        mask='o2',
                        continuum = 'linear',
                        reference=True,
                        ratio=True,
                        normalisation='left',
                        wave_min=None,
                        wave_max=6800) 

    
    #CORRECT WATER TELLURIC WITH CCF
    sts.yarara_correct_telluric_proxy(sub_dico = 'matching_telluric',
                                      sub_dico_output='oxygen',
                                      reference = 'master',
                                      proxies_corr = ['h2o_depth','h2o_fwhm','o2_depth','o2_fwhm'], 
                                      wave_min_correction = 4400,
                                      min_r_corr = None,
                                      percent_max=25,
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
# CORRECT BERV LINES
# =============================================================================
    
if stage==6:
    #CORRECT BERV LINES
        
    sts.yarara_correct_berv_line(sub_dico = 'matching_oxygen',
                             continuum = 'linear',
                             reference = 'median',
                             jdb_range=[[0,100000,2,4]], 
                             method='weighted',wave_min=5000,wave_max=5200)
    
    if close_figure:
        plt.close('all')
                
    stage, time_step = break_func(stage, 'matching_berv', time_step)


# =============================================================================
# TELLURIC PCA
# =============================================================================

if stage==7:
    #CORRECT TELLURIC WITH PCA    

    dic_ref = 'matching_cosmics' 
    
    if reference is None:
        sts.yarara_median_master(sub_dico = 'matching_berv', 
                                 continuum = 'linear',
                                 method = 'mean' #if smt else than max, the classical weighted average of v1.0
                                 )
    
    sts.yarara_correct_telluric_gradient(sub_dico_detection = dic_ref,
                                         sub_dico_correction = 'matching_berv', 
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
# CONTINUUM
# =============================================================================
      
if stage==8:    
    #CORRECT CONTINUUM 
    file_test = sts.import_spectrum()

    sub_dico = 'matching_pca' 
    
    sts.yarara_correct_smooth(sub_dico=sub_dico,
                           continuum='linear',
                           reference='median',
                           window_ang = 3)
  
    if reference is None:
        sts.yarara_retropropagation_correction(correction_map='matching_smooth',
                                    sub_dico='matching_cosmics',
                                    continuum='linear')

    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'matching_smooth', time_step)
 


# =============================================================================
# CCF MOMENTS
# =============================================================================   

ref = ['master','median'][reference is None]

# =============================================================================
# CCF MOMENTS
# =============================================================================
    
if stage==9:
    #CORRECT ACTIVITY WITH PROXIES + CCF MOMENT

    #ACTIVITY
    print('\n Compute activity proxy')
    sts.yarara_iron_lines()
    sts.yarara_atmos_xgb_spectroscopy()
    sts.yarara_vcat(sub_dico='matching_pca')
    sts.yarara_compute_vsini()
    sts.yarara_activity_index(sub_dico='matching_pca', continuum = 'linear')

    sts.yarara_ccf(mask = sts.mask_harps, plot = True, sub_dico = 'matching_pca', ccf_oversampling = 1, rv_range = None)     
    proxy_vec = sts.yarara_determine_optimal_Sindex(sub_dico='matching_cosmics', pca_iteration=3)

    proxy = ['CaII','CaII'][reference is None] #sts.yarara_determine_optimal_Sindex()
    print('\n Optimal proxy of activity : %s'%(proxy))
    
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
# FOURIER
# =============================================================================
    
if stage==10:
    #CORRECT INTERFERENCE PATTERN

    sub_dico = sts.import_dico_root('matching_activity')

    #MEDIAN MASTER
    if reference is None:        
        sts.yarara_median_master(sub_dico = sub_dico, 
                                 continuum = 'linear',
                                 method = 'mean', #if smt else than max, the classical weighted average of v1.0
                                 jdb_range=[0,100000,1])
    

    for pattern_freq in [[2,2.5],[3,3.5],[6.3,6.6],[2,2.5],[3,3.5],[6.3,6.6]]:
        #CORRECT PATTERN IN FOURIER SPACE
        sts.yarara_correct_pattern(sub_dico = sub_dico, 
                                   continuum = 'linear', 
                                   reference = 'master', 
                                   correct_blue = True, 
                                   correct_red = True,
                                   width_range=pattern_freq,
                                   jdb_range=[0,100000]) #all the time a pattern on ESPRESSO
        
        sub_dico = 'matching_fourier'

    
    if close_figure:
        plt.close('all')
                
    stage, time_step = break_func(stage, 'matching_fourier', time_step)
        
    
# =============================================================================
# MAD
# =============================================================================
      
if stage==11:
    #CORRECT MAD
    sub_dico = sts.import_dico_root('matching_fourier')
    
    sts.yarara_correct_mad(sub_dico=sub_dico,
                           continuum='linear',
                           k_sigma = 2,
                           k_mad = 0.5,
                           n_iter = 1,
                           ext=['1','2'][int(reference=='master')])

    spectrum_removed = (sts.counter_mad_removed>[0.55,0.55][int(reference=='master')])
    if (sum(spectrum_removed)*100/len(spectrum_removed))<20:
       sts.supress_time_spectra(liste=spectrum_removed,comment_line='matching_mad_rejection')
    
    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range=None) 
    
    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'matching_mad', time_step)

   
    
# =============================================================================
# BRUTE
# =============================================================================
    
if stage==12:

    sts.yarara_correct_borders_pxl(pixels_to_reject=np.hstack([np.arange(1,6), np.arange(9100,9108)]))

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
# STELLAR ATMOS
# =============================================================================
      
if stage==13:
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
    
    sts.yarara_cut_spectrum(wave_min=3811, wave_max=7859)
    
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
        sts.yarara_snr_curve(sub_dico='matching_mad',snr_flat=3500)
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
# KITCAT
# =============================================================================

if stage==14:
    #KITCAT MASK

    if os.path.exists(sts.dir_root+'CCF_MASK/CCF_kitcat_mask_'+sts.starname+'.fits'):
        os.system('rm '+sts.dir_root+'CCF_MASK/CCF_kitcat_mask_'+sts.starname+'.fits')
    if os.path.exists(sts.dir_root+'CCF_MASK/CCF_kitcat_cleaned_mask_'+sts.starname+'.fits'):
        os.system('rm '+sts.dir_root+'CCF_MASK/CCF_kitcat_cleaned_mask_'+sts.starname+'.fits')
    
    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range=None) 
    
    sts.import_telluric(ext='')
    
    command_line = sts.yarara_preprocess_mask(sub_dico_ref='matching_diff', sub_dico='matching_mad', method='stack', 
                                              plot=True, template_telluric=True, shift_spectrum=np.array(sts.table.ccf_rv))
    
    myf.make_sound('Kitcat will be launched in a few seconds')
    #take the line code printed by yarara
    os.system(command_line)#+' -g 1') #g=generic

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
    
if stage==15:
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

    sts.yarara_vsin(fwhm_star=sts.fwhm, fwhm_inst=2.8, vmicro=None)
    sts.yarara_compute_vsini()
    sts.yarara_gyrochro()
    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'stellar_atmos2', time_step)

        
# =============================================================================
# ACTIVITY PROXY
# =============================================================================

if stage==16:
    #WB ACTIVITY
    sts.import_table()
    sts.yarara_activity_index(sub_dico='matching_psf', continuum = 'linear', substract_map=['ghost_a','ghost_b','thar','mad','smooth'])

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
            mask_ccf='auto')


    ccf_output = sts.yarara_ccf(mask = 'kitcat_cleaned_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', save=False, ccf_oversampling=3) 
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

if stage==17:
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

    v = sts.import_ccf_timeseries('CCF_kitcat_mask_%s'%(sts.starname),'matching_mad','rv')
    sts.keplerian_get_component()
    v.y += sts.keplerian_full.y
    sts.export_to_dace(v,ext='_v1_ccf',ccf_dico='matching_mad')

    sts.update_basis_fitted()

    stage, time_step = break_func(stage, 'all_ccf', time_step)

 
# =============================================================================
# ALL MAP
# =============================================================================       

if stage==18:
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
    sts.yarara_comp_all(analysis='o2_2')
    sts.yarara_comp_all(analysis='o2_3')
    sts.yarara_comp_all(analysis='ha')

    if close_figure:
        plt.close('all')  


    stage, time_step = break_func(stage, 'all_map', time_step)

        
    
# =============================================================================
# LBL
# =============================================================================
    
if stage==19:
    #COMPUTE LBL
    sts.yarara_lbl(
        kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', 
        all_dico=['all','light','minimum'][int(fast)],
        calib_std=1e-3)
    
    sts.yarara_lbl_iter(
        kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', 
        calib_std=1e-3, 
        flux_max=0.95, 
        oversampling=10, 
        normalised=False, 
        all_dico=['all','light','minimum'][int(fast)],
        rm_outliers=False)
        
    stage, time_step = break_func(stage, 'lbl', time_step)
    
    sts.instrument = ins
    sts.kitcat_statistic_lbl(clean=False,telluric_tresh=1)              
    
if fast:
    dicos = ['matching_mad']
else:
    dicos = ['matching_mad','matching_pca','matching_diff']

# =============================================================================
# DBD
# =============================================================================

if stage==20:    
    #COMPUTE DBD
    sts.yarara_dbd(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, all_dico=dicos)
    
    stage, time_step = break_func(stage, 'dbd', time_step)


# =============================================================================
# ABA
# =============================================================================
    
if stage==21:
    #COMPUTE ABA
    sts.yarara_aba(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, all_dico=dicos)
    
    stage, time_step = break_func(stage, 'aba', time_step)


# =============================================================================
# BT
# =============================================================================
    
if stage==22:
    #COMPUTE BT
    if False: #no more used since useless and crash on lesta because of memory issue (division by 0 ?)
        sts.yarara_bt(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, all_dico=dicos)    
    
    stage, time_step = break_func(stage, 'bt', time_step)


# =============================================================================
# WBW
# =============================================================================
     
if stage==23:
    #COMPUTE WBW
    if False:
        sts.yarara_wbw(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std = 1e-3, treshold_sym=0.40, treshold_asym=0.40, all_dico=dicos)

    stage, time_step = break_func(stage, 'wbw', time_step)


# =============================================================================================================================
# End of the flux corrections from YARARA V1 | YARARA V2 is beginning RV corrections
# =============================================================================================================================

# =============================================================================
# CORRECTION LINE MORPHO + SUPRESSION 1Y LINE
# =============================================================================

if stage==24:
    sts.yarara_lbl(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, all_dico=['matching_mad'])
    sts.yarara_lbl_iter(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, flux_max=0.95, oversampling=10, all_dico=['matching_mad'], normalised=False, rm_outliers=False)
    
    sts.lbl_fit_base('matching_morpho', sub_dico='matching_mad', kw_dico='lbl', proxies=['dbd_0','aba_6','aba_7'], time_detrending=0, add_step=0, save_info=True)
    sts.lbl_fit_base('matching_morpho', sub_dico='matching_mad', kw_dico='lbl_iter', proxies=['dbd_0','aba_6','aba_7'], time_detrending=0, add_step=0, save_info=True)
    
    sts.lbl_supress_1year(sub_dico='matching_morpho', kw_dico='lbl', fap=1, p_min=0, add_step=0)
    sts.lbl_supress_1year(sub_dico='matching_morpho', kw_dico='lbl_iter', fap=1, p_min=0, add_step=0)
    
    sts.lbl_polar_1year(kw_dico='lbl',sub_dico='matching_morpho') 
    sts.lbl_polar_1year(kw_dico='lbl_iter',sub_dico='matching_morpho') 
    
    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'matching_morpho', time_step)


# =============================================================================
# FINAL PLOT
# =============================================================================       

if stage==25:
    
    sts.copy_spectrum()
    
    sts.yarara_curve_rv(poly_deg=0, metric='gaussian')
    plt.close('all')

    sts.yarara_plot_all_rv('CCF_'+sts.mask_harps, 'matching_morpho', ofac=10, photon_noise=0.7, deg_detrending=2, p_min=p_min, method='iterative')
    plt.close('all')

    
    sts.yarara_plot_all_rv('CCF_kitcat_mask_'+sts.starname, 'matching_morpho', ofac=10, photon_noise=0.4, deg_detrending=2, p_min=p_min, method='iterative')

    if close_figure:
        plt.close('all')
    
    stage, time_step = break_func(stage, 'final_plot_v1', time_step)


        
# =============================================================================
# POST RV CORRECTION (CA,WB,BIS)
# =============================================================================       

if stage==26:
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

if stage==27:    
    sub_dico1 = 'matching_mad'
                    
    # =============================================================================
    # shell correction 
    # =============================================================================

    sts.yarara_correct_shell(sub_dico='matching_mad', 
                            reduction='pca', 
                            reference='master',
                            continuum='linear',
                            substract_map=[],
                            add_map=[],
                            continuum_absorption=True,
                            velocity_unit=True,
                            wave_min=None, 
                            wave_max=6800, 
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
                          z_crit=0.25, time_detrending=0, rm_keplerian=True,
                          grid_simu=['fine','large','large'][int(fast)])

    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'matching_shell', time_step)


if stage==28:
    sub_dico1 = 'matching_shell'
                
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
    
    sts.yarara_correct_v2(base, base_std, sub_dico1, 2, 
                          kw_sub_dico='color', DBD=True, product=product_v2, 
                          kw_dico='lbl_iter', min_r_percentile=25, alpha_crit=1, 
                          z_crit=0.25, time_detrending=0,condition_satisfied=sts.component_detected,
                          grid_simu=['fine','large','large'][int(fast)])

    if close_figure:
        plt.close('all')

    stage, time_step = break_func(stage, 'matching_color', time_step)


if stage==29:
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

    sts.yarara_correct_v2(base2, base2_std, sub_dico1, 3, 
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

    stage, time_step = break_func(stage, 'matching_empca', time_step)


if stage==30:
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
                                    sub_dico2='matching_shell',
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

    stage, time_step = break_func(stage, 'statistic_v2', time_step)

# =============================================================================
# PERIODOGRAM L1
# =============================================================================

if stage==31:
    sts.import_table()
    sts.import_lbl_iter()
    rv_std_sg = 0#sts.star_info['SG']['ARVE']
    rv_std_oscgran = np.array(sts.table.rv_texp_std)
    rv_std_ins = np.sqrt(0.50**2 + rv_std_sg**2 + rv_std_oscgran**2) 
    sts.keplerian_push_candidates()

    p_min = 2
    deg = 0

    vec_shell = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_shell','rv')    
    vec_color = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_color','rv')    
    vec_lbl2 = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_empca','rv')
    vec_lbl = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_mad','rv')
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


if stage==32:
    sts.import_table()
    sts.import_lbl_iter()
    rv_std_sg = 0#sts.star_info['SG']['ARVE']
    rv_std_oscgran = np.array(sts.table.rv_texp_std)
    rv_std_ins = np.sqrt(0.50**2 + rv_std_sg**2 + rv_std_oscgran**2) 
    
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
            sts.periodogram_kep(ts[name], photon_noise=rv_std_ins, jitter=0.0, fap=fap, name_ext='_'+name, deg=0, p_min=p_min, periods=list(true_p), name_pre='injected_', fit_ecc=False, periodic=0.25)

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

    stage, time_step = break_func(stage, 'gls_periodogram', time_step,offset=1)


# =============================================================================
# PRODUCE QC FILE YARARA
# =============================================================================

if stage==35:  
    try:
        os.system('touch '+root+'/Yarara/'+star+'/data/s1d/YARARA_LOGS/'+ins+'/yarara_finished.txt')
    except:
        print(' [WARNING] Cannot save the qc file yarara \n')
    
# =============================================================================
# MOON CONTAMINATION (IN DEV)
# =============================================================================

if stage==50:
    #27.318678820987667
    sts.yarara_get_moon_rv(obs_loc)
    sts.import_table()
    moon2 = np.array(sts.table.rv_moon)
    berv = np.array(sts.table.berv)
    sts.yarara_time_variations(wave_min=5500,wave_max=5600,sub_dico='matching_thar',berv_shift=moon2)
    

# =============================================================================
# MERGE INSTRUMENT
# =============================================================================

if stage==51:
    sts.yarara_plot_all_rv('LBL_kitcat_mask_'+sts.starname, 'matching_mad', ofac=10, photon_noise=0.3)
    plt.close('all')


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
    sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, pmax=100, rhk=1, ca2=0, ha=1, h=0, wb=0, mg1=0, nad=0, bis=0, cb=0, fwhm=1, vspan=1, rv=1)
    mag = sts.yarara_finch(proxy_name='MHK_cleaned2',load_archive = 'proxy_mhk',trend_degree=0,automatic_fit=False,offset_instrument='no!',predict='today')
    sts.yarara_ID_card()

if stage==55:
    sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, rhk=1, ca2=0, ha=1, h=0, wb=1, mg1=0, nad=0, bis=1, rv=1)
    #sts.yarara_curve_rv(poly_deg=2, metric='gaussian')

if stage==57:
    sts.update_basis_fitted()  

if stage==41:
    if len(glob.glob(sts.dir_root+'WORKSPACE/RASSINE*.p')):
        sts.yarara_analyse_summary(rm_old=True)
    
if stage==42:
    sts.yarara_merge_instrument(main_ins=None)
    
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
    sts.yarara_activity_mhk(sub_dico='matching_cosmics',fit_model='amp')

if stage==62:
    sts.yarara_ca2_cleaned2()
    sts.yarara_activity_mhk(fit_model='amp')
    
if stage==63:
    sts.yarara_activity_index(sub_dico='matching_psf', continuum = 'linear', substract_map=['ghost_a','ghost_b','thar','mad','stitching','smooth'])
    sts.yarara_stellar_atmos(sub_dico='matching_diff', reference='master', continuum='linear') #sub_dico only for errorbars
    sts.yarara_teff_spectroscopic(sub_dico='matching_mad',master='master')
    sts.yarara_activity_mhk()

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
    
if stage==98:
    output = sts.yarara_ccf(mask=sts.mask_harps, 
                            sub_dico='matching_diff', 
                            ccf_oversampling=1, 
                            plot=True, 
                            save=True, 
                            rv_range=None, 
                            save_ccf_profile=True) 
    
    sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p',
                plot = False,
                sub_dico = 'matching_mad',
                save = True, 
                rv_range = None,  
                ccf_oversampling = 1, 
                add_map = ['activity'],
                save_ccf_profile = True,
                ccf_name = 'matching_instrument')

if stage==99:
    systems = ['example1.csv','example2.csv','example3.csv']
    for i in systems:
        sts.yarara_inject_planet(system=i)
    print('python run_database_yarara.py -t yarara -i %s -s '%(sts.instrument)+','.join(['%s_planet-%s'%(sts.starname,i) for i in systems]))
 
if stage==101:
    systems = ['Sun1.csv','Sun2.csv','Sun3.csv']
    for i in systems:
        sts.yarara_inject_planet(system=i)
    print('python run_database_yarara.py -t yarara -i %s -s '%(sts.instrument)+','.join(['%s_planet-%s'%(sts.starname,i) for i in systems]))
 
if stage==102:
    systems = ['TauCeti1.csv','TauCeti2.csv','TauCeti3.csv']
    for i in systems:
        sts.yarara_inject_planet(system=i)
    print('python run_database_yarara.py -t yarara -i %s -s '%(sts.instrument)+','.join(['%s_planet-%s'%(sts.starname,i) for i in systems]))
 

if stage==666:
    sts.reset_yarara()

if stage==999:
    sts.import_table()
    sts.import_material()
    sts.import_star_info()
    sts.import_telluric()
    sts.import_telluric_oxygen()
    sts.star_spec = sts.spectrum(norm=True,num=np.argmax(sts.table.snr))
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
    
    sts.lbl_fit_sinus_all(365.25, season=0, good_morpho=False, kw_dico = 'lbl', col = 0, color_axis='line_depth')
    
    #sts.lbl_fit_sinus_periodogram_simu(seasons=[0], frequency = np.linspace(1/400,1/8,4000), period = myf.my_ruler(8,400,0.1,1), 
    #                              good_morpho=False, kw_dico = 'lbl', col = 0, sub_dico=['matching_pca','matching_brute','matching_CaWCaY'], num_sim=1)
    
    sts.lbl_fit_sinus_periodogram('matching_brute_0_lbl_0_pmin_3_pmax_1000.p')

    sts.lbl_fit_sinus(36.5, 
                       sub_dico='matching_', season=3, good_morpho=False, kw_dico='dbd', col=0, deg=0,
                       color_axis='K', radial_axis='r_corr', cmax=None, 
                       fit_lbl=True, hist=72, kde=False)    
    
    sts.lbl_fit_sinus_film(period = myf.my_ruler(6,400,0.05,0.1), frequency = np.linspace(1/400,1/10,2000), 
                       sub_dico=['matching_pca','matching_morpho'], seasons=[3], good_morpho=False, kw_dico='lbl', col=0,
                       color_axis='K', radial_axis='r_corr', cmax=None, 
                       fit_lbl=True, loop=0, delay=10, planet = [0,26,np.pi],circle=[0.0,'r','-',2], hist=72, kde=True)
    
    # planet test 
    planet_p = np.array([26.89, 36.41, 49.40]) 
    planet_k = np.array([1.5])
    
    k,p = np.meshgrid(planet_k,planet_p)
    k = np.ravel(k) ; p = np.ravel(p)
    
    
    for kp, pp in zip(k,p):
        ext = '_planet_%.0f_%.1f'%(pp,kp)
        sts.lbl_fit_sinus_periodogram_simu(seasons=[0], period = myf.my_ruler(3,400,0.01,2), planet=[kp,pp,0],
                                           kw_dico = 'lbl', col = 0, sub_dico=['matching_brute'], num_sim=1) 

    
    
    
    
    
    
    
    