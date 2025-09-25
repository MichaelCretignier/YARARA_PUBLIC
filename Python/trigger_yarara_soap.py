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

import astropy.coordinates as astrocoord
import matplotlib.pylab as plt
import numpy as np
import pandas as pd
from astropy import units as u

import my_classes as myc
import my_functions as myf
import my_rassine_tools as myr

# =============================================================================
# PARAMETERS
# =============================================================================

"""
python run_database_yarara.py -t rassine -s solar_90_tot -i SOAP -D 1000 -c 1
python run_database_yarara.py -t yarara -s solar_90_tot -i SOAP -D 1000 -c 1

python run_database_yarara.py -t rassine -s Harps_eps_eri_tot -i SOAP -D 1000 -c 1
python run_database_yarara.py -t yarara -s Harps_eps_eri_tot -i SOAP -D 1000 -c 1


"""

star = 'K2-100'
ins = 'UNDEF'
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
drs_version = 'new'
sub_dico_to_analyse = 'matching_diff'
snr_simu = 0
m_clipping = 1
product_v2 = 's1d' 

if len(sys.argv)>1:
    optlist,args =  getopt.getopt(sys.argv[1:],'s:i:b:e:c:p:a:l:r:f:d:v:k:D:S:m:P:')
    for j in optlist:
        if j[0] == '-s':
            star = j[1]
        elif j[0] == '-i':
            trash = j[1]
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
            snr_simu = int(j[1])   
        elif j[0] == '-m':
            m_clipping = int(j[1])
        elif j[0] == '-P':
            product_v2 = j[1]   

if stage_break<stage:
    stage = 1000

cwd = os.getcwd()
root = '/'.join(cwd.split('/')[:-1])
directory_yarara = root+'/Yarara/'            
directory_to_dace = directory_yarara + star + '/data/s1d/spectroDownload'
directory_rassine = '/'.join(directory_to_dace.split('/')[0:-1])+'/'+ins
directory_reduced_rassine = directory_rassine + '/STACKED/'
directory_workspace = directory_rassine + '/WORKSPACE/'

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
# BEGINNING OF THE TRIGGER
# =============================================================================

obs_loc = astrocoord.EarthLocation(lat=28.754000*u.deg, lon=-17.889055*u.deg, height=2387.2) #HARPN

begin = time.time()
all_time= [begin]
time_step = {'begin':0}
button = 0
instrument = ins[0:5]

def get_time_step(step):
    now = time.time()
    time_step[step] = now - all_time[-1]
    all_time.append(now)

def break_func(stage):
    button = 1
    if stage>=stage_break:
        return 99
    else:
        if cascade:
            return stage + 1
        else:
            return stage
    
if stage==-2:
    
    # =============================================================================
    # EXTRACT INFORMATION IF IMPORTED FROM DACE
    # =============================================================================
    
    os.system('python produce_soap_summary.py -s %s -i UNDEF -c %.0f -D %s -f 1 -o 1'%(star, m_clipping ,drs_version))

    plt.close('all')
    get_time_step('dace_extraction')
    stage = break_func(stage)

if stage==-1:
    
    # =============================================================================
    # RUN RASSINE TRIGGER
    # =============================================================================
    
    #in topython terminal, change the Trigger file 
    print(' python Rassine_trigger.py -s %s -i %s -a %s -b %s -d %s -l 0.01 -o %s'%(star, 'UNDEF', str(rassine_full_auto), str(bin_length), ins, directory_rassine+'/'))
    os.system('python Rassine_trigger.py -s %s -i %s -a %s -b %s -d %s -l 0.01 -o %s'%(star, 'UNDEF', str(rassine_full_auto), str(bin_length), ins, directory_rassine+'/'))

    reduced_files = glob.glob(directory_reduced_rassine+'RASSINE*.p')

    if len(reduced_files):   
        if not os.path.exists(directory_workspace):
            os.system('mkdir '+directory_workspace)
            
        for k in reduced_files:
            os.system('cp '+k+' '+directory_workspace)              

    os.system('rm -rf '+directory_reduced_rassine)

    stage = break_func(stage)

# =============================================================================
# RUN YARARA
# =============================================================================

try:
    sts = myr.spec_time_series(directory_workspace)
    sts.planet = planet_activated
    sts.instrument = ins
    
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

    bin_length = sts.yarara_get_bin_length()
    p_min = sts.pmin_periodogram

except:
    print('\n [ERROR] No files found')
    if stage>=0:
        stage = 9999
    
# =============================================================================
# LOAD DATA IN YARARA
# =============================================================================

if stage==0:
    #sts.yarara_inject_planet()
    sts.yarara_simbad_query()

    sts.import_dace_table_rv(bin_length=bin_length,dbin=0)
    sts.import_table()
    
    sts.flux_error(ron=11)
    sts.continuum_error()
    
    sts.yarara_exploding_pickle()

    sts.yarara_check_rv_sys()
    sts.yarara_check_fwhm()
    plt.close('all')
    
    sts.yarara_ccf(mask=sts.mask_harps, ccf_oversampling=1, plot=True, save=True, rv_range=None) 

    sts.scale_cmap()

    if close_figure:
        plt.close('all')
    
    get_time_step('preprocessing')        
    stage = break_func(stage)
        
if stage==1:
    #STATISTICS
    sts.yarara_simbad_query()
    
    sts.yarara_add_step_dico('matching_diff',0,sub_dico_used='matching_anchors') #sts.yarara_add_step_dico('matching_brute',0,chain=True)
    
    #COLOR TEMPLATE
    print('\n Compute bolometric constant')
    sts.yarara_flux_constant()
    sts.yarara_color_template()
    
    sts.yarara_map_1d_to_2d(instrument = 'HARPN')
    
    #ERROR BARS ON FLUX AND CONTINUUM
    print('\n Add flux errors')
    sts.yarara_non_zero_flux()
    sts.flux_error(ron=11)
    sts.continuum_error()
    sts.yarara_exploding_pickle()

    #BERV SUMMARY
    sts.yarara_berv_summary(sub_dico='matching_diff', continuum='linear', dbin_berv = 3, nb_plot=2)

    #ACTIVITY
    print('\n Compute activity proxy')
    sts.yarara_activity_index(sub_dico='matching_diff', continuum = 'linear')
    
    #table
    sts.yarara_obs_info(kw=['instrument',[ins]])

    rv_ccf = sts.import_ccf_timeseries('CCF_G2','matching_diff','rv')
    sts.yarara_obs_info(kw=['rv_dace',rv_ccf.y])
    sts.yarara_obs_info(kw=['rv_dace_std',rv_ccf.yerr])

    sts.import_table()
    
    print('\n Make SNR statistics figure')    
    sts.snr_statistic()
    print('\n Make DRS RV summary figure')
    sts.dace_statistic()

    sts.yarara_transit_def(period=100000,T0=0,duration=0.0001)
    
    print('\n Crop spectra')    
    
    if close_figure:
        plt.close('all')
    
    bin_length = sts.yarara_get_bin_length()

    sts.yarara_get_first_wave()
    sts.yarara_cut_spectrum(wave_min=3900,wave_max=6865.00)
    
    sts.yarara_correct_borders_pxl(pixels_to_reject=np.hstack([np.arange(1,2), np.arange(4096,4097)]))

    sts.yarara_inject_planet(sub_dico='matching_diff', amp=[0.01], period=[15.536], phase=[0])

    sts.yarara_snr_curve(sub_dico='matching_diff')
    sts.snr_statistic(version=2)
    
    sts.import_snr_curve()    
    sts.table_snr['snr_curve'] *= 0
    sts.table_snr['snr_curve'] += 10000
    pickle.dump(sts.table_snr,open(sts.directory+'Analyse_snr.p','wb'))

    sts.yarara_correct_cosmics(sub_dico = 'matching_diff',
                               continuum = 'linear',
                               k_sigma = 5)

    get_time_step('statistics')        
    stage = break_func(stage)

# =============================================================================
# COSMICS
# =============================================================================

# run trigger_yarara_soap.py -s SOAP -b 2 -e 28 -p 1

sts.planet = True

if stage==2:
    #CORRECT COSMICS    
    sts.change_directory_name(sts.starname+'_SNR_%.0f'%(snr_simu),copy=True)

    if snr_simu:
        sts.yarara_add_noise('matching_cosmics',noise=1/snr_simu)

    if close_figure:
        plt.close('all')

    get_time_step('matching_cosmics')            
    stage = break_func(stage)
    
# =============================================================================
# CCF MOMENTS
# =============================================================================
    
if stage==3:
    #CORRECT ACTIVITY WITH PROXIES + CCF MOMENT

    #ACTIVITY
    print('\n Compute activity proxy')
    sts.yarara_activity_index(sub_dico='matching_cosmics', continuum = 'linear')

    sts.yarara_ccf(mask = sts.mask_harps, plot = True, sub_dico = 'matching_cosmics', ccf_oversampling = 1, rv_range = None)     
    
    proxy_vec = sts.yarara_determine_optimal_Sindex(sub_dico='matching_cosmics')
    psf_vec = sts.yarara_determine_optimal_psf(sub_dico='matching_cosmics',f_cut=0.04)
    
    if psf_vec is None:
        psf_vec = [sts.ccf_fwhm.y,sts.ccf_contrast.y]
    
    sts.yarara_correct_activity(sub_dico = 'matching_cosmics', 
                                proxy_corr = [proxy_vec],
                                psf_corr = psf_vec,
                                smooth_corr=1, 
                                reference = 'median')

    if close_figure:
        plt.close('all')
    
    get_time_step('matching_activity')                   
    stage = break_func(stage)
   
# =============================================================================
# CONTINUUM
# =============================================================================
      
if stage==4:
    #CORRECT CONTINUUM 
    sb = sts.import_dico_root('matching_activity')

    sts.yarara_correct_smooth(sub_dico=sb,
                           continuum='linear',
                           reference='median',
                           window_ang = 5)
  
    if close_figure:
        plt.close('all')

    get_time_step('matching_smooth')            
        
    stage = break_func(stage) 
        
# =============================================================================
# MAD
# =============================================================================
      
if stage==5:
    #CORRECT MAD
    sts.yarara_correct_mad(sub_dico='matching_smooth',
                           continuum='linear',
                           k_sigma = 2,
                           k_mad = 2,
                           n_iter = 1,
                           ext='0')

    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range=None) 

    if close_figure:
        plt.close('all')
        
    get_time_step('matching_mad')                   
    stage = break_func(stage)
    
# =============================================================================
# STELLAR ATMOS
# =============================================================================
      
if stage==6:
    #TEMPERATURE + MODEL FIT   
        
    sts.yarara_temperature_variation(sub_dico = 'matching_cosmics', plot = True)
    
    sts.yarara_median_master(sub_dico = 'matching_mad', 
                             continuum = 'linear',
                             method = 'median', #if smt else than max, the classical weighted average of v1.0
                             supress_telluric=False,
                             shift_spectrum=False)
    
    sts.import_material()
    load = sts.material

    load['reference_spectrum_backup'] = load['reference_spectrum'].copy()
    myf.pickle_dump(load,open(sts.directory+'Analyse_material.p','wb'))
    
    sts.yarara_cut_spectrum(wave_min=None, wave_max=6834)
    
    sts.yarara_stellar_atmos(sub_dico='matching_diff', reference='master', continuum='linear')
    
    sts.yarara_correct_continuum_absorption(model=None, T=None, g=None)

    sts.yarara_activity_rhk()

    sts.yarara_ccf(mask = sts.mask_harps, plot = True, sub_dico = 'matching_psf', ccf_oversampling = 1, rv_range = None)     
    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range=None) 

    #sts.yarara_kernel_caii(contam=True, mask='CaII_HD128621', power_snr=None, noise_kernel='unique', wave_max=None, doppler_free=False)
    
    if close_figure:
        plt.close('all')
         
    get_time_step('stellar_atmos1')                   
    stage = break_func(stage)
    
# =============================================================================
# BRUTE
# =============================================================================
    
if stage==7:
    #CORRECT BRUTE    

    sts.import_material()
    sts.material['mask_brute'] = 0
    sts.update_material()

    if close_figure:
        plt.close('all')
        
    get_time_step('matching_brute')                   
    stage = break_func(stage)

# =============================================================================
# KITCAT
# =============================================================================

if stage==8:
    #KITCAT MASK
    if os.path.exists(sts.dir_root+'CCF_MASK/CCF_kitcat_mask_'+sts.starname+'.fits'):
        os.system('rm '+sts.dir_root+'CCF_MASK/CCF_kitcat_mask_'+sts.starname+'.fits')
    if os.path.exists(sts.dir_root+'CCF_MASK/CCF_kitcat_cleaned_mask_'+sts.starname+'.fits'):
        os.system('rm '+sts.dir_root+'CCF_MASK/CCF_kitcat_cleaned_mask_'+sts.starname+'.fits')    
    
    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range=None) 
    
    sts.import_telluric(ext='')
    
    command_line = sts.yarara_preprocess_mask(sub_dico_ref='matching_cosmics', sub_dico='matching_mad', method='stack', 
                                              plot=True, template_telluric=False, shift_spectrum=True)
    
    myf.make_sound('Kitcat will be launched in a few seconds')
    #take the line code printed by yarara
    os.system(command_line)
        
    sts.import_kitcat() ; cut = np.min(sts.kitcat['catalogue']['wave']) + 0.5*(np.max(sts.kitcat['catalogue']['wave']) - np.min(sts.kitcat['catalogue']['wave']))
    sts.yarara_detector(wave_cut=[cut])

    sts.kitcat_match_spectrum(windows='large',clean=False)

    sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range = None) 
    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range = None) 
    
    sts.yarara_kitcat_plot(wave_min=4435,wave_max=4445, nb_bins=30, sub_dico='matching_mad')

    sts.kitcat_statistic_telluric(clean=False,telluric_ext='')
    
    if close_figure:
        plt.close('all')
    
    get_time_step('kitcat')                   
    stage = break_func(stage)
    
# =============================================================================
# STELLAR ATMOS2
# =============================================================================
    
if stage==9:
    #COMPUTE MORE ATMOS PARAM
    ccf_output = sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', save=False, rv_range = None, delta_window=5, ccf_oversampling=3)     
    sts.yarara_master_ccf(sub_dico='matching_mad',name_ext='_mask_HARPS')
    
    ccf_output = sts.yarara_ccf(mask = 'kitcat_cleaned_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', save=False, rv_range = None, delta_window=5, ccf_oversampling=3)
    sts.yarara_master_ccf(sub_dico='matching_mad')    
    sts.yarara_metallicity(continuum_tresh=0.95)
    
    if close_figure:
        plt.close('all')

    get_time_step('stellar_atmos2')                   
    stage = break_func(stage)
        
# =============================================================================
# ACTIVITY PROXY
# =============================================================================

if stage==10:
    #WB ACTIVITY    
    sts.yarara_wb_ca2(sub_dico = 'matching_cosmics', substract_proxy='CaII', optimize='both', window_extraction = None, window_core = None,  substract_map=[])
    
    ccf_output = sts.yarara_ccf(mask = 'kitcat_cleaned_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', save=False, rv_range = None,  ccf_oversampling=3) 
    bis_pca = sts.yarara_ccf_bis(ccf_output,sub_dico='matching_mad',reduction='pca')
    
    bis = bis_pca[0] #ccf_output['vspan']
    bis2 = bis_pca[1]
    sts.yarara_obs_info(kw=['BIS',bis.y])
    sts.yarara_obs_info(kw=['BIS_std',bis.yerr])
    sts.yarara_obs_info(kw=['BIS2',bis2.y])
    sts.yarara_obs_info(kw=['BIS2_std',bis2.yerr])
    
    ccf_output['rv'].yerr+=0.7
    
    sts.yarara_kde_mask()
    sts.yarara_cb(sub_dico_rv='matching_mad', vec_corr=ccf_output['rv'], sig1=1.5, sig2=2.5)
    
    #sts.yarara_kernel_caii(contam=True, mask='CaII_HD128621', power_snr=None, noise_kernel='unique', wave_max=None, doppler_free=False)
    #sts.yarara_kernel_wb(contam=False, mask='WB_HD128621', power_snr=None, noise_kernel='unique', wave_max=None, doppler_free=True)
    #sts.yarara_kernel_wb(contam=False, mask='WB_intersection', power_snr=None, noise_kernel='unique', wave_max=None, doppler_free=True)
    

    if close_figure:
        plt.close('all')  

    get_time_step('activity proxy')                   

    stage = break_func(stage)

# =============================================================================
# ALL CCF
# =============================================================================

if stage==11:
    #COMPUTE ALL DICTIONNARY CCF        
    
    for mask_ccf in [sts.mask_harps,'kitcat_mask_'+sts.starname+'.p']:
        sts.yarara_ccf_all(continuum='linear', 
                           mask = mask_ccf, 
                           rv_range =  None, 
                           ccf_oversampling=1, 
                           dicos = ['matching_diff','matching_cosmics','matching_activity','matching_smooth','matching_mad'])

    sts.yarara_ccf_replace_nan()

    get_time_step('all_ccf')                   
    
    stage = break_func(stage)
 
    rv_ccf = sts.import_ccf_timeseries('CCF_G2','matching_cosmics','rv')
    sts.yarara_obs_info(kw=['rv_dace',rv_ccf.y])
    sts.yarara_obs_info(kw=['rv_dace_std',rv_ccf.yerr])   
 
# =============================================================================
# ALL MAP
# =============================================================================       

if stage==12:
    print('\n')
    sts.yarara_map_all(wave_min=3920, wave_max=3980)
    plt.close('all') 

    sts.yarara_map_all(wave_min=5730, wave_max=5800)
    plt.close('all') 
    
    if close_figure:
        plt.close('all')

    get_time_step('all_map')                   

    stage = break_func(stage)
      
# =============================================================================
# LBL
# =============================================================================
    
if stage==13:
    #COMPUTE LBL
    sts.yarara_lbl(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3)

    sts.yarara_lbl_iter(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, flux_max=0.95, oversampling=10, normalised=False, rm_outliers=False)

    sts.kitcat_statistic_lbl(sub_dico='matching_diff', clean=False, telluric_tresh=1, produce_mask=False)  
    
    get_time_step('lbl')                   
    
    stage = break_func(stage)
              

dicos = ['matching_mad','matching_cosmics','matching_diff']
    
# =============================================================================
# DBD
# =============================================================================

if stage==14:    
    #COMPUTE DBD
    sts.yarara_dbd(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, all_dico=dicos)

    get_time_step('dbd')                   
    
    stage = break_func(stage)

# =============================================================================
# ABA
# =============================================================================
    
if stage==15:
    #COMPUTE ABA
    sts.yarara_aba(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, all_dico=dicos)

    get_time_step('aba')                   
        
    stage = break_func(stage)

# =============================================================================
# BT
# =============================================================================

if stage==16:
    #COMPUTE BT
    if False: #no more used since useless and crash on lesta because of memory issue (division by 0 ?)
        sts.yarara_bt(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, all_dico=dicos)
    
    get_time_step('bt') 
    
    stage = break_func(stage)

# =============================================================================
# WBW
# =============================================================================
     
if stage==17:
    #COMPUTE WBW
    if False:
        sts.yarara_wbw(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std = 1e-3, treshold_sym=0.40, treshold_asym=0.40, all_dico=dicos)
    
    if close_figure:
        plt.close('all')
    
    get_time_step('wbw')                   
    
    stage = break_func(stage)

# =============================================================================
# End of the flux corrections from YARARA V1 | YARARA V2 is beginning RV corrections
# =============================================================================

# =============================================================================
# CORRECTION LINE MORPHO
# =============================================================================

if stage==18:
    
    sts.yarara_lbl(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, all_dico=['matching_mad'])

    sts.yarara_lbl_iter(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, flux_max=0.95, oversampling=10, all_dico=['matching_mad'], normalised=False, rm_outliers=False)
    
    sts.lbl_fit_base('matching_morpho', sub_dico='matching_mad', kw_dico='lbl', proxies=['dbd_0','aba_6','aba_7'], time_detrending=0, add_step=0, save_info=True)
    sts.lbl_fit_base('matching_morpho', sub_dico='matching_mad', kw_dico='lbl_iter', proxies=['dbd_0','aba_6','aba_7'], time_detrending=0, add_step=0, save_info=True)
 
    sts.lbl_supress_1year(sub_dico='matching_morpho', kw_dico='lbl', fap=1, p_min=0, add_step=0)
    sts.lbl_supress_1year(sub_dico='matching_morpho', kw_dico='lbl_iter', fap=1, p_min=0, add_step=0)
    
    sts.lbl_polar_1year(kw_dico='lbl',sub_dico='matching_morpho') 
    sts.lbl_polar_1year(kw_dico='lbl_iter',sub_dico='matching_morpho') 

    sts.yarara_sas(sub_dico='matching_morpho', kw_dico='lbl_iter', g1=[['line_depth','<',0.5]],g2=[['line_depth','>',0.5]],Plot=False)
    
    get_time_step('matching_morpho')                   

    if close_figure:
        plt.close('all')
    
    stage = break_func(stage)  
    
# =============================================================================
# FINAL PLOT
# =============================================================================       

if stage==19:
    
    sts.copy_spectrum()
    
    sts.yarara_curve_rv(poly_deg=0, metric='gaussian',last_dico='matching_1y')
    
    if close_figure:
        plt.close('all')
    
    sts.yarara_plot_all_rv('CCF_kitcat_mask_'+sts.starname, 'matching_morpho', ofac=10, photon_noise=0.7, deg_detrending=2, p_min=0, method='iterative')

    if close_figure:
        plt.close('all')
    
    get_time_step('final_plot_v1')                   
    
    stage = break_func(stage)

        
# =============================================================================
# POST RV CORRECTION (CA,WB,BIS)
# =============================================================================       

if stage==20:        

    print('\n Determine rotationnal period')
    #sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, rhk=1, ca2=0, ha=1, h=0, wb=1, mg1=0, nad=0, bis=1, cb=1, rv=1)
    #sts.yarara_star_info(Pmag=['YARARA',np.round(sts.Pmag,1)])

    sts.yarara_median_master(sub_dico = 'matching_mad',
             continuum = 'linear',
             method = 'median', #if smt else than max, the classical weighted average of v1.0
             supress_telluric=False,
             shift_spectrum=True,
             mask_percentile = [None,50])

    if close_figure:
        plt.close('all')

    get_time_step('matching_wb')                   

    stage = break_func(stage)  
    
       
# =============================================================================
# TIME-DOMAIN    
# =============================================================================

if stage==21:    
    sub_dico1 = 'matching_mad'
                    
    # =============================================================================
    # shell correction 
    # =============================================================================
    
    for comp_kept in [5]:    
        sts.yarara_correct_shell(sub_dico='matching_mad', 
                                reduction='pca', 
                                reference='master', 
                                continuum='linear', 
                                substract_map=[], 
                                add_map=[], 
                                continuum_absorption=True, 
                                velocity_unit=False,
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


    sts.yarara_obs_info(kw=['shell_fitted',sts.shell_composite.y])
    
    base_shell = list(sts.shell_coeff[:,1:].T)
    base_shell_std = list(0*sts.shell_coeff[:,1:].T)
    
    sts.yarara_correct_v2(base_shell, base_shell_std, sub_dico1, 1, 
                          kw_sub_dico='shell', DBD=True, product=product_v2, 
                          kw_dico='lbl_iter', min_r_percentile=25, alpha_crit=1, 
                          z_crit=0.25, time_detrending=0)

    if close_figure:
        plt.close('all')

    get_time_step('matching_empca')                   
    
    stage = break_func(stage) 

if stage==22:
    file_test = sts.import_spectrum()

    sub_dico1 = 'matching_mad' 
        
    if False:
        
        # =============================================================================
        # long wavelength contamination
        # =============================================================================
                
        base_slice = sts.lbl_slice(reduction='pca', sub_dico=sub_dico1, kw_dico='lbl_iter', col=0, nb_comp_kept=5, nb_comp=5, 
                         ext='_slice', contam_training=True, kernel_file='manual', nb_slice_split=10, nb_slice=3)
        
        base = [b for b in base_slice]
        
        kw = pd.DataFrame(np.array(base).T,columns=['pca_slice_v%.0f'%(j+1) for j in range(0,len(base))])
        
        sts.yarara_obs_info(kw=kw)
                
        if DBD:
            sts.lbl_fit_vec('matching_slice', sub_dico = 'matching_mad', kw_dico = 'dbd', base_vec = base, time_detrending = 0, add_step = 1, save_database=False, col=0)
            sts.lbl_kolmo_cat(base, sub_dico='matching_slice', kw_dico = 'dbd', alpha_kolmo=alpha_crit, z_lim = z_crit, ext='matching_slice', depth_var = 'depth_rel')
            sts.lbl_xgb_cat(sub_dico='matching_slice', kw_dico = 'dbd', analysis='morpho-atomic-pixel', var='r', percentile=20, Plot=True, my_dpi=192, min_r_percentile=min_r_percentile) 
            sts.lbl_xgb_cat(sub_dico='matching_slice', kw_dico = 'dbd', analysis='morpho-atomic-pixel', var='s', percentile=20, Plot=True, my_dpi=192, min_r_percentile=min_r_percentile)
            plt.close('all')
                
        sts.yarara_ccf_fit('matching_slice', sub_dico = sub_dico1, proxies = base, time_detrending = 0)
        sts.lbl_fit_vec('matching_slice', sub_dico = sub_dico1, kw_dico = kw_dico, base_vec = base, time_detrending = 0, add_step = 0, save_database=False)
        sts.lbl_kolmo_cat(base, sub_dico='matching_slice', kw_dico = kw_dico, alpha_kolmo=alpha_crit, z_lim = z_crit, ext='matching_slice', depth_var = 'depth_rel')
        sts.lbl_xgb_cat(sub_dico='matching_slice', kw_dico=kw_dico, analysis='morpho-atomic-pixel', var='r', percentile=20, Plot=True, my_dpi=192, min_r_percentile=min_r_percentile) 
        sts.lbl_xgb_cat(sub_dico='matching_slice', kw_dico=kw_dico, analysis='morpho-atomic-pixel', var='s', percentile=20, Plot=True, my_dpi=192, min_r_percentile=min_r_percentile) 
        plt.close('all')
        
        #base = base + ['CaII',sub_dico.split('_')[1].upper()]
        base_tot = file_base_vec[sub_dico1] + base
        file_base_vec['matching_slice'] = base_tot
        myf.pickle_dump(file_base_vec,open(sts.dir_root+'KEPLERIAN/Vectors_fitted.p','wb'))
        
        sts.lbl_fit_vec('matching_slice', sub_dico = 'matching_mad', kw_dico = kw_dico, base_vec = base_tot, time_detrending = 0, add_step = 2)
        sts.lbl_fit_base('matching_slice', sub_dico='matching_mad', kw_dico = 'lbl', proxies = base_tot + ['dbd_0','aba_6','aba_7'], time_detrending=0, add_step=2)
        sts.lbl_fit_base('matching_slice', sub_dico='matching_mad', kw_dico = 'lbl_iter', proxies = base_tot + ['dbd_0','aba_6','aba_7'], time_detrending=0, add_step=2)
        plt.close('all')
    
        sts.simu['slice'] = sts.planet_fit_base(base_tot, time_detrending=0, substract_rv=True, p=nb_period)
        sts.planet_simu_absorption()

    if close_figure:
        plt.close('all')

    get_time_step('matching_slice')                   
    
    stage = break_func(stage) 

if stage==23:
    file_test = sts.import_spectrum()

    sub_dico1 = 'matching_shell'
                
    # =============================================================================
    # long wavelength contamination
    # =============================================================================
            
    sts.lbl_pca(reduction='pca', sub_dico=sub_dico1, kw_dico='lbl_iter', col=0, nb_comp_kept='auto', ordering='var_lbl',
                ext='_color', color_residues='k', contam_training=True, recenter=True, standardize=True, wave_bins=4, depth_bins=0,
                cross_validation=True, cv_percent_rm=20, cv_sim=100, cv_frac_affected=0.01, nb_comp=10, 
                snr_min=0.5, treshold_percent=95, treshold_z=1.5)    
            
    base = sts.base_vec_pca.T
    base_std = sts.base_vec_pca_std.T
    
    sts.yarara_correct_v2(base, base_std, sub_dico1, 4, 
                          kw_sub_dico='color', DBD=True, product=product_v2, 
                          kw_dico='lbl_iter', min_r_percentile=25, alpha_crit=1, 
                          z_crit=0.25, time_detrending=0,condition_satisfied=sts.component_detected)

    if close_figure:
        plt.close('all')

    get_time_step('matching_empca')                   
    
    stage = break_func(stage) 

if stage==24:
    file_test = sts.import_spectrum()

    sub_dico1 = 'matching_color'
        
    # =============================================================================
    # final correction 
    # =============================================================================
    
    sts.lbl_pca(reduction='pca', sub_dico=sub_dico1, kw_dico='lbl_iter', col=0, nb_comp_kept='auto', ordering='var_lbl',
                ext='_empca', color_residues='k', contam_training=True, recenter=True, standardize=True, wave_bins=0, depth_bins=0,   
                cross_validation=True, cv_percent_rm=20, cv_sim=100, nb_comp=10, 
                snr_min=0.5,treshold_percent=95,treshold_z=1.5)   
            
    base2 = sts.base_vec_pca.T
    base2_std = sts.base_vec_pca_std.T

    sts.yarara_correct_v2(base2, base2_std, sub_dico1, 5, 
                          kw_sub_dico='empca', DBD=True, product=product_v2, 
                          kw_dico='lbl_iter', min_r_percentile=25, alpha_crit=1, 
                          z_crit=0.25, time_detrending=0,condition_satisfied=sts.component_detected)

    if close_figure:
        plt.close('all')

    get_time_step('matching_empca')                   
    
    stage = break_func(stage) 

if stage==25:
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
    
    stage = break_func(stage) 

if stage==26:
    
    sts.lbl_treshold_blue(sub_dicos=['matching_diff','matching_morpho','matching_empca'],wave_bins=10)    
    #sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, rhk=1, kernel_rhk=0, ca2=0, ha=1, h=0, wb=1, mg1=0, nad=0, bis=1, cb=1, rv=1)
    #sts.yarara_star_info(Pmag=['YARARA',np.round(sts.Pmag,1)])
    sts.yarara_statistic(sub_dico='matching_mad',ext_num='2',product=product_v2)
    sts.yarara_statistic(sub_dico='matching_empca',ext_num='3',product=product_v2)

    sts.copy_spectrum()

    sts.yarara_curve_rv(poly_deg=0, metric='gaussian')
    sts.plot_basis_fitted(product=product_v2)

    if close_figure:
        plt.close('all')

    get_time_step('matching_empca')                   
    
    stage = break_func(stage) 


# =============================================================================
# PERIODOGRAM L1
# =============================================================================

if stage==27:
    v2_dico = 'matching_empca'
    
    sts.import_table()
    
    mask2 = sts.yarara_get_best_mask(sub_dico=v2_dico,poly_deg=2)
    mask1 = sts.yarara_get_best_mask(sub_dico=['matching_mad','matching_morpho'],poly_deg=2)

    sb_dico = ['matching_mad','matching_morpho'][int(mask1[0]=='L')]

    #vec_bis = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_bis','rv')
    vec_shell = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_shell','rv')
    vec_color = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_color','rv')
    vec_lbl2 = sts.import_ccf_timeseries(mask2,v2_dico,'rv')
    vec_lbl = sts.import_ccf_timeseries(mask1,['matching_mad','matching_morpho'][int(mask1[0]=='L')],'rv')
    vec_ref = sts.import_dace_sts(substract_model=False)
    
    for v in [vec_ref, vec_lbl, vec_lbl2, vec_shell, vec_color]:
        v.species_recenter(species=sts.table['ins'],ref=0)
    
    #sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, rhk=1, ca2=0, ha=1, h=0, wb=1, mg1=0, nad=0, bis=1, cb=1, rv=vec_lbl2)
    
    vec_lbl2.rms_w()

    for name,v in zip(['drs','yarara_v1_lbl','yarara_v2_lbl','yarara_shell','yarara_color'],[vec_ref, vec_lbl, vec_lbl2, vec_shell, vec_color]):
        sts.periodogram_l1(v, name_ext='_'+name, photon_noise=0.3, sort_val='period', p_min=2, fap_min=-2, species=sts.table['ins'])
        plt.close('all')
        
    signal_periods = np.array(vec_lbl2.l1_table['period'])
    
    sts.keplerian_clean()   

    for name,v in zip(['drs','yarara_v1_lbl','yarara_v2_lbl','yarara_shell','yarara_color'],[vec_ref, vec_lbl, vec_lbl2, vec_shell, vec_color]):
        sts.periodogram_kep(v, photon_noise=0.2, jitter=0.2, fap=1, name_ext='_'+name, deg=1, p_min=2, periods=list(v.l1_table['period']), name_pre='l1_', fit_ecc=True, species=sts.table['ins'], periodic=0.25)
    
    myf.pickle_dump(sts.planet_fitted, open(sts.dir_root+'KEPLERIAN/Planets_fitted_table_l1.p','wb'))
    
    sts.keplerian_draw_model(name_ext='_l1')
    
    sts.yarara_plot_comp_dace_v2(mask1, 
                                 sub_dico=['matching_mad','matching_morpho'][int(mask1[0]=='L')], 
                                 photon_noise=0.7, p_min=p_min,
                                 zorder1=3,
                                 zorder2=3,
                                 deg=2,
                                 axis_y_var='p',
                                 substract_model = False)
     
    sts.yarara_plot_comp_dace_v3(mask2,
                                 sub_dico1='matching_mad', 
                                 sub_dico2=v2_dico,
                                 photon_noise=0.7, p_min=p_min,
                                 zorder1=3,
                                 zorder2=3,
                                 m_out=2,
                                 reference='DRS',
                                 axis_y_var='K') 

    sts.yarara_plot_comp_dace_v2('CCF_kitcat_mask_'+sts.starname, 
                                 sub_dico='matching_mad', p_min=p_min, 
                                 photon_noise=0.7,
                                 zorder1=3,
                                 zorder2=3)
    
    sts.yarara_plot_comp_dace_v3('CCF_kitcat_mask_'+sts.starname,
                                sub_dico1='matching_mad', 
                                sub_dico2=v2_dico,
                                photon_noise=0.7, p_min=p_min,
                                zorder1=3,
                                zorder2=3,
                                m_out=2,
                                reference='DRS',
                                axis_y_var='K') 
    
    if close_figure:
        plt.close('all')
    
    get_time_step('l1_perio_v1')
    
    stage = break_func(stage)

if stage==28:
    v2_dico = 'matching_empca'

    sts.import_table()
    
    mask2 = sts.yarara_get_best_mask(sub_dico=v2_dico,poly_deg=2)
    mask1 = sts.yarara_get_best_mask(sub_dico=['matching_mad','matching_morpho'],poly_deg=2)

    sb_dico = ['matching_mad','matching_morpho'][int(mask1[0]=='L')]
    
    vec_shell = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_shell','rv')
    vec_color = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_color','rv')
    vec_lbl2 = sts.import_ccf_timeseries(mask2,v2_dico,'rv')
    vec_lbl = sts.import_ccf_timeseries(mask1,['matching_mad','matching_morpho'][int(mask1[0]=='L')],'rv')
    vec_ref = sts.import_dace_sts(substract_model=False) #True do not work anymore

    for v in [vec_ref, vec_lbl, vec_lbl2, vec_shell, vec_color]:
        v.species_recenter(species=sts.table['ins'],ref=0) 
    
    sts.keplerian_clean()

    for name,v in zip(['drs','yarara_v1_lbl','yarara_v2_lbl','yarara_shell','yarara_color'],[vec_ref, vec_lbl, vec_lbl2, vec_shell, vec_color]):
        sts.periodogram_kep(v, photon_noise=0.2, p_min=2, jitter=0.2, fap=1, name_ext='_'+name, deg=0, fit_ecc=False, species=sts.table['ins'], periodic=0.25)
        

    vec_lbl2.planet_fitted = sts.planet_fitted['yarara_v2_lbl'].sort_values(by='k',ascending=False)
    signal_periods = np.array(vec_lbl2.planet_fitted['p'])
    
    sts.planet_simu_absorption(planet=signal_periods)

    myf.pickle_dump(sts.planet_fitted, open(sts.dir_root+'KEPLERIAN/Planets_fitted_table_iter.p','wb'))
    
    sts.keplerian_draw_model()
            
    for name,v in zip(['_v1','_v2','_shell','_color'],[vec_lbl, vec_lbl2, vec_shell, vec_color]):
        sts.export_to_dace(v,ext=name, substract_model=True)

    if sts.planet:
        sts.keplerian_clean()
        file_test = sts.import_spectrum()
        true_p = file_test['parameters']['planet_injected']['period']
        
        for name,v in zip(['drs','yarara_v1_lbl','yarara_v2_lbl','yarara_shell','yarara_color'],[vec_ref, vec_lbl, vec_lbl2, vec_shell, vec_color]):
            sts.periodogram_kep(v, photon_noise=0.2, jitter=0.2, fap=1, name_ext='_'+name, deg=0, p_min=2, periods=list(true_p), name_pre='injected_', fit_ecc=False, species=sts.table['ins'], periodic=0.25)

        sts.yarara_periodogram_map(mask=None, p_min=0.7, ofac=10, planet=true_p, alias = None, period_split=7, fap=1, photon_noise=0.3, vmax=1, plot_1day=False)
        
        sts.yarara_keplerian_chain(mask2, time_detrending=0) #auto detection of p in the function                         

    sts.yarara_add_keplerians()

    sts.yarara_plot_all_rv('LBL_kitcat_mask_'+sts.starname, v2_dico, ofac=10, photon_noise=0.7, deg_detrending=2, p_min=0, method='tree')
    
    sts.lbl_treshold_blue(sub_dicos=['matching_diff','matching_morpho',v2_dico])
    for sb,name in zip(['matching_diff','matching_morpho','matching_empca'],['_YARARA_V0','_YARARA_V1','_YARARA_V2']):
        sts.lbl_color_investigation(sub_dico=sb, kw_dico='lbl_iter', col=0, m=2, contam_training=True, wave_bins=5, ext=name)
    
        
    if close_figure:
        plt.close('all')

    get_time_step('fit_keplerian')                   

    stage = break_func(stage)

if stage==36:
    
    sts.plot_basis_fitted()
    
    fap = 1
    p_min = 2

    mask2 = sts.yarara_get_best_mask(sub_dico='matching_bis',poly_deg=2)
    mask1 = sts.yarara_get_best_mask(sub_dico=['matching_mad','matching_morpho'],poly_deg=2)
    sb_dico = ['matching_mad','matching_morpho'][int(mask1[0]=='L')]

    vec_shell = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_shell','rv')    
    vec_color = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_color','rv')    
    vec_lbl2 = sts.import_ccf_timeseries(mask2, 'matching_empca', 'rv')
    vec_lbl = sts.import_ccf_timeseries(mask1, sb_dico, 'rv')
    vec_ref = sts.import_dace_sts(substract_model=False) #True do not work anymore

    for simu in [1,0]:
        sub_dico_test, vec_kep = [('matching_bis','matching_bis'),
                                  ('matching_mad','matching_mad')][simu]
        
        vec = {'drs':vec_ref, 
               'matching_mad':vec_lbl, 
               'matching_shell':vec_shell, 
               'matching_color':vec_color,
               'matching_bis':vec_lbl2}[vec_kep]
        
        #check if planetary signals are the same for all the stellar lines
        
        sts.periodogram_kep(vec, photon_noise=0.7, jitter=0.2, 
                        fap=fap, name_ext='_planet_'+vec_kep.split('_')[-1], deg=1, 
                        p_min=p_min, fit_ecc=False, species=sts.table['ins'], 
                        periodic=0.25,m_out=5,supress_outliers=False)
        
        signal_periods = np.array(vec.model_periods)
        
        if len(signal_periods):
            base = [v.y for v in vec.model_keplerian_i]
            
            sts.yarara_ccf_fit('matching_planet', sub_dico =  sub_dico_test, proxies = base, time_detrending = 0, rm_keplerian=False)
            sts.lbl_fit_vec('matching_planet', sub_dico =  sub_dico_test, kw_dico = 'lbl_iter', base_vec = base, time_detrending = 0, add_step = 0, save_database=False, standardize=False)
            sts.lbl_kolmo_cat(base, sub_dico='matching_planet', kw_dico = 'lbl_iter', alpha_kolmo=1, z_lim = 0.25, ext='matching_planet', depth_var = 'depth_rel')
            sts.lbl_xgb_cat(sub_dico='matching_planet', kw_dico='lbl_iter', analysis='morpho-atomic-pixel', var='r', percentile=20, Plot=True, my_dpi=192, min_r_percentile=25) 
            sts.lbl_xgb_cat(sub_dico='matching_planet', kw_dico='lbl_iter', analysis='morpho-atomic-pixel', var='s', percentile=20, Plot=True, my_dpi=192, min_r_percentile=25) 
            
            sts.lbl_planet(sub_dico='matching_planet', kw_dico='lbl_iter', periods = signal_periods, ext='_kep_'+vec_kep.split('_')[-1]+'_fit_'+sub_dico_test.split('_')[-1], photon_noise=0.7)
            
        plt.close('all')

    stage = break_func(stage)
    

if stage==37:
    sts.yarara_supress_dico('matching_fourier',only_continuum=True)
    sts.yarara_supress_dico('matching_telluric',only_continuum=True)
    sts.yarara_supress_dico('matching_contam',only_continuum=True)
    sts.yarara_supress_dico('matching_oxygen',only_continuum=True)
    sts.yarara_supress_dico('matching_ghost_a',only_continuum=True)
    sts.yarara_supress_dico('matching_ghost_b',only_continuum=True)    
    sts.yarara_supress_dico('matching_smooth',only_continuum=True)    

    stage = break_func(stage)

# =============================================================================
# PRODUCE QC FILE YARARA
# =============================================================================

if stage==38:    
    try:
        os.system('touch '+root+'/Yarara/'+star+'/data/s1d/YARARA_LOGS/'+ins+'/yarara_finished.txt')
    except:
        print(' [WARNING] Cannot save the qc file yarara \n')
     
# =============================================================================
# MERGE INSTRUMENT
# =============================================================================

if stage==47:
    sts.import_material()
    load = sts.material
    myf.pickle_dump(load,open(sts.directory+'Analyse_material.p','wb'))

if stage==48:
    sts.yarara_simbad_query()

if stage==49:
    sts.yarara_plot_all_rv('LBL_kitcat_mask_'+sts.starname, 'matching_mad', ofac=10, photon_noise=0.3)
    plt.close('all')
    
if stage==50:
    sts.snr_statistic()
    sts.dace_statistic()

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
    plt.savefig('/Users/cretignier/Documents/Yarara/database/%s/PCA_%s_%s_%s.png'%(sts.instrument,sub_dico2,sts.starname,spec))
    
if stage==52:
    #activity_indicators
    sts.yarara_stellar_atmos(sub_dico='matching_diff', reference='master', continuum='linear')
    sts.yarara_correct_continuum_absorption(model=None, T=None, g=None)
    sts.yarara_activity_index(sub_dico='matching_pca', continuum = 'linear', substract_map=['ghost_a','ghost_b','mad','fourier'])

if stage==53:
    sts.ccf_order_per_order('kitcat_mask_'+sts.starname+'.p',sub_dico='matching_diff',color=0)
    sts.ccf_order_per_order(sts.mask_harps,sub_dico='matching_diff',color=1)
    sts.ccf_order_per_order('kitcat_mask_'+sts.starname+'.p',sub_dico='matching_mad',color=2) 
    plt.show()
    plt.savefig(sts.dir_root+'IMAGES/CCF_order_by_order.png')

if stage==54:
    sts.yarara_stellar_rotation(windows=100, min_nb_points=25, prot_max=100, rhk=1, ca2=0, ha=1, h=0, wb=1, mg1=0, nad=0, bis=1, rv=1)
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
    
if stage==69:
    sts.pickle_protocol(to_protocol=3)


if stage==100:
    sts.import_table()
    sts.import_star_info()
    sts.import_telluric()
    sts.star_spec = sts.spectrum(norm=True,num=np.argmax(sts.table.snr))
    try:
        sts.import_kitcat()
    except:
        pass
   
# =============================================================================
# SAVE INFO TIME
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
    
    sts.lbl_pca(reduction='pca', sub_dico='matching_shell', kw_dico='lbl_iter', col=0, nb_comp_kept=5, nb_comp=5, ordering='var_lbl',
            ext='_color', color_residues='k', contam_training=True, recenter=True, standardize=True, wave_bins=0, depth_bins=0, 
            kernel_num=1, kernel_file='manual',nb_kernel_split=50)
    
    sts.lbl_pca(reduction='pca', sub_dico='matching_shell', kw_dico='lbl_iter', col=0, nb_comp_kept=5, ordering='var_lbl',
            ext='_color', color_residues='k', contam_training=True, recenter=True, standardize=True, wave_bins=4, depth_bins=0, kernel_num=0)

    sts.lbl_pca(reduction='pca', sub_dico='matching_shell', kw_dico='lbl_iter', col=0, nb_comp_kept=5, ordering='var_lbl',
            ext='_color', color_residues='k', contam_training=True, recenter=True, standardize=True, wave_bins=0, depth_bins=0, kernel_num=0)
        
    
    # =============================================================================
    # MORE analysis
    # =============================================================================
            
    sts.yarara_lbl(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, all_dico=['matching_pca'], substract_map=['ghost','stitching','contam','mad'])
    sts.yarara_dbd(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, all_dico=['matching_pca'], substract_map=['ghost','stitching','contam','mad'] )
    sts.yarara_aba(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, all_dico=['matching_pca'], substract_map=['ghost','stitching','contam','mad'] )
    sts.yarara_wbw(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, all_dico=['matching_pca'], substract_map=['ghost','stitching','contam','mad'] )

    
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
    
    

    # planet test 
    planet_p = np.array([26.89, 36.41, 49.40]) 
    planet_k = np.array([1.5])
    
    k,p = np.meshgrid(planet_k,planet_p)
    k = np.ravel(k) ; p = np.ravel(p)
    
    
    for kp, pp in zip(k,p):
        ext = '_planet_%.0f_%.1f'%(pp,kp)
        sts.lbl_fit_sinus_periodogram_simu(seasons=[0], period = myf.my_ruler(3,400,0.01,2), planet=[kp,pp,0],
                                           kw_dico = 'lbl', col = 0, sub_dico=['matching_brute'], num_sim=1) 

    
    
    
    
    
    
    
    