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

pickle.DEFAULT_PROTOCOL = 3
pickle.HIGHEST_PROTOCOL = 3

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
# PARAMETERS
# =============================================================================

star = 'HD21693'
ins = 'HARPS03'
input_product = 's1d'

stage = 28          #begin at 1 when data are already processed 
stage_break = 28    #break included
cascade = True
close_figure = True
planet_activated = False
rassine_full_auto = 0
bin_length = 0
fast = False
reference = None
verbose=2
prefit_planet = False
drs_version = 'old'
sub_dico_to_analyse = 'matching_diff'
m_clipping = 3
product_v2 = 's1d' 
check_qc = 1

if len(sys.argv)>1:
    optlist,args =  getopt.getopt(sys.argv[1:],'s:i:b:e:c:p:a:l:r:f:d:v:k:D:S:m:P:Q:')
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
            bin_length = int(j[1])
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
            sub_dico_to_analyse = j[1]         
        elif j[0] == '-m':
            m_clipping = int(j[1])
        elif j[0] == '-P':
            product_v2 = j[1]               
        elif j[0] == '-Q':
            check_qc = int(j[1])   

cwd = os.getcwd()
root = '/'.join(cwd.split('/')[:-1])
directory_yarara = root+'/Yarara/'    
directory_to_dace = directory_yarara + star + '/data/'+input_product+'/spectroDownload'
directory_rassine = '/'.join(directory_to_dace.split('/')[0:-1])+'/'+ins
directory_reduced_rassine = directory_rassine + '/STACKED/'
directory_workspace = directory_rassine + '/WORKSPACE/'

# =============================================================================
# BEGINNING OF THE TRIGGER
# =============================================================================

myr.print_iter(verbose)

begin = time.time()
all_time= [begin]

time_step = {'begin':0}
button=0
instrument = ins[0:5]

def get_time_step(step):
    now = time.time()
    time_step[step] = now - all_time[-1]
    all_time.append(now)

def break_func(stage):
    button=1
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
    
    myr.move_extract_dace(directory_to_dace, instrument=instrument)
    
    if not os.path.exists('/'.join(directory_to_dace.split('/')[0:-1])+'/'+instrument):
        os.system('mkdir '+'/'.join(directory_to_dace.split('/')[0:-1])+'/'+instrument)
    
    myr.extract_table_dace(star, instrument=[instrument], update_table=False, auto_trend=True, m=m_clipping, degree_max=None, prefit_planet=prefit_planet, drs_version=drs_version, check_qc=check_qc)
    if os.path.exists('/'.join(directory_to_dace.split('/')[0:-1])+'/'+instrument+'/DACE_TABLE/Dace_extracted_table.csv'):
        if not os.path.exists(pd.read_csv('/'.join(directory_to_dace.split('/')[0:-1])+'/'+instrument+'/DACE_TABLE/Dace_extracted_table.csv',index_col=0)['fileroot'][0]):
            error = sys.exit()
    else:
        error = sys.exit()
    
    myr.split_instrument('/'.join(directory_to_dace.split('/')[0:-1])+'/'+instrument+'/', instrument=instrument)
    
    if not len(glob.glob('/'.join(directory_to_dace.split('/')[0:-1])+'/'+instrument+'/*.fits')):
        os.system('rm -rf '+'/'.join(directory_to_dace.split('/')[0:-1])+'/'+instrument+'/'+' 2>/dev/null')

    plt.close('all')
    get_time_step('dace_extraction')
    stage = break_func(stage)

if stage==-1:
    
    # =============================================================================
    # RUN RASSINE TRIGGER
    # =============================================================================
    
    #in topython terminal, change the Trigger file 
    print(' python Rassine_trigger.py -s %s -i %s -a %s -b %s -d %s -l 0.01 -o %s'%(star, [instrument,'ESPRESSO'][drs_version!='old'], str(rassine_full_auto), str(bin_length), ins, directory_rassine+'/'))
    os.system('python Rassine_trigger.py -s %s -i %s -a %s -b %s -d %s -l 0.01 -o %s'%(star, [instrument,'ESPRESSO'][drs_version!='old'], str(rassine_full_auto), str(bin_length), ins, directory_rassine+'/'))
    get_time_step('rassine')
    
    reduced_files = glob.glob(directory_reduced_rassine+'RASSINE*.p')

    if len(reduced_files):   
        if not os.path.exists(directory_workspace):
            os.system('mkdir '+directory_workspace)
            
        for k in reduced_files:
            os.system('cp '+k+' '+directory_workspace)              

    stage = break_func(stage)


# =============================================================================
# RUN YARARA
# =============================================================================

try:
    sts = myr.spec_time_series(directory_workspace)
    #file_test = sts.import_spectrum()
    sts.planet = planet_activated
    sts.instrument = ins

    bin_length = sts.yarara_get_bin_length()

    print('------------------------\n STAR LOADED : %s \n------------------------'%(sts.starname))
    
    if fast:
        print('\n [INFO] Fast analysis %s %s reference spectrum launched...\n'%(ins,['with','without'][int(reference is None)]))
    else:
        print('\n [INFO] Complete analysis %s %s reference spectrum launched...\n'%(ins,['with','without'][int(reference is None)]))
    
    
except:
    if stage>=0:
        print('\n [ERROR] No files found')
        stage = 9999

# =============================================================================
# LOAD DATA IN YARARA
# =============================================================================

if stage==0:
    #sts.yarara_inject_planet()
    #sts.yarara_simbad_query()

    sts.yarara_simbad_query()
    sts.import_dace_table_rv(bin_length=bin_length, dbin=0)
    sts.import_table()
    
    snr = myc.tableXY(sts.table.jdb,sts.table.snr)
    plt.figure() ; snr.myscatter()
    plt.axhline(y=np.nanpercentile(snr.y,25),color='k')
    plt.axhline(y=np.nanpercentile(snr.y,50),color='k')
    plt.axhline(y=np.nanpercentile(snr.y,75),color='k')

    sts.flux_error(ron=11)
    sts.continuum_error()
    
    sts.yarara_exploding_pickle()

    #COLOR TEMPLATE
    sts.yarara_add_step_dico('matching_diff',0,sub_dico_used='matching_anchors') #sts.yarara_add_step_dico('matching_brute',0,chain=True)
    sts.yarara_flux_constant()
    sts.yarara_color_template()
    
    sts.yarara_transit_def(period=100000,T0=0,duration=0.0001,auto=True) 
    
    sts.yarara_check_rv_sys()
    sts.yarara_check_fwhm()
    sts.yarara_ccf_delta_window(sts.mask_harps, Plot=True, sub_dico='matching_diff')
    sts.yarara_check_fwhm(delta_window=sts.ccf_delta_window)    
    
    plt.close('all')
    
    sts.yarara_ccf(mask=sts.mask_harps, ccf_oversampling=1, plot=True, save=True, rv_range=None) 
    
    sts.yarara_correct_secular_acc(update_rv=True)    
    
    sts.yarara_supress_doubtful_spectra(supress=False)
    
    #sts.supress_time_spectra(num_min=None, num_max=None)
                
    if close_figure:
        plt.close('all')
    
    get_time_step('preprocessing')        
    stage = break_func(stage)
        
if stage==1:
    #STATISTICS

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

    #table
    sts.yarara_obs_info(kw=['instrument',[ins]])
    sts.import_table()
    
    print('\n Make SNR statistics figure')    
    sts.snr_statistic()
    print('\n Make DRS RV summary figure')
    sts.dace_statistic()
        
    print('\n Crop spectra')   
    sts.yarara_get_first_wave()
    sts.yarara_cut_spectrum(wave_min=3900,wave_max=6865.00)

    borders = {'HARPS03':[np.arange(1,6), np.arange(4092,4097)],
               'HARPS15':[np.arange(1,6), np.arange(4092,4097)],
               'HARPN':[np.arange(1,6), np.arange(4092,4097)],
               'CORALIE14':[np.arange(1,30), np.arange(1922,1952)],
               'ESPRESSO18':[np.arange(1,6), np.arange(9107,9112)],
               'ESPRESSO19':[np.arange(1,6), np.arange(9107,9112)]
               }[sts.instrument]
    
    telluric_fwhm = {'HARPS03':3.5,
               'HARPS15':3.5,
               'HARPN':3.5,
               'CORALIE14':5,
               'ESPRESSO18':3,
               'ESPRESSO19':3
               }[sts.instrument]   
    
    sts.yarara_obs_info(kw=['telluric_fwhm',telluric_fwhm])  
            
    sts.yarara_correct_borders_pxl(pixels_to_reject=np.hstack(borders))
    
    sts.yarara_exploding_pickle()

    if close_figure:
        plt.close('all')
        
    get_time_step('statistics')        

    stage = break_func(stage)
     
# =============================================================================
# COSMICS
# =============================================================================

if stage==2:
    #CORRECT COSMICS
    sts.yarara_correct_cosmics(sub_dico = 'matching_diff', 
                               continuum = 'linear', 
                               k_sigma = 5)

    #MEDIAN MASTER
    sts.yarara_median_master(sub_dico = 'matching_cosmics', 
                             continuum = 'linear',
                             method = 'mean', #if smt else than max, the classical weighted average of v1.0
                             bin_berv = 10, 
                             bin_snr = 1000,
                             smooth_box=1)
                
    if close_figure:
        plt.close('all')

    get_time_step('matching_cosmics')            
    
    stage = break_func(stage)
    
# =============================================================================
# ACTIVITY_PROXY
# =============================================================================
    
if stage==3:
    #ACTIVITY
    print('\n Compute activity proxy')
    sts.yarara_activity_index(sub_dico='matching_cosmics', continuum = 'linear')

    sts.yarara_ccf(mask = sts.mask_harps, plot = True, sub_dico = 'matching_cosmics', ccf_oversampling = 1, rv_range = None)     
        
    proxy_vec = sts.yarara_determine_optimal_Sindex(sub_dico='matching_cosmics')
    psf_vec = sts.yarara_determine_optimal_psf(sub_dico='matching_cosmics',f_cut=0.04)
    
    if psf_vec is None:
        psf_vec = [sts.ccf_fwhm.y,sts.ccf_contrast.y]

    plt.close('all')
    
    sts.yarara_correct_activity(sub_dico = 'matching_cosmics', 
                                proxy_corr = [proxy_vec],
                                psf_corr = psf_vec,
                                smooth_corr = 1, 
                                reference = 'median')

    if close_figure:
        plt.close('all')

    get_time_step('matching_activity')            
    
    stage = break_func(stage)
   
# =============================================================================
# MAD
# =============================================================================
      
if stage==4:
    #CORRECT MAD
    sts.yarara_correct_mad(sub_dico=sts.import_dico_root('matching_activity'),
                           continuum='linear',
                           k_sigma = 2,
                           k_mad = 2,
                           n_iter = 1,
                           ext=['0','1'][int(reference=='master')])

    # spectrum_removed = (sts.counter_mad_removed>[0.15,0.15][int(reference=='master')])
    # sts.supress_time_spectra(liste=spectrum_removed)
    
    if close_figure:
        plt.close('all')

    get_time_step('matching_mad')            
        
    stage = break_func(stage)
   
    
# =============================================================================
# STELLAR ATMOS
# =============================================================================
      
if stage==5:
    #TEMPERATURE + MODEL FIT

    sts.yarara_temperature_variation(plot = True, sub_dico = 'matching_mad')
    
    sts.yarara_median_master(sub_dico = 'matching_mad',
                             continuum = 'linear',
                             method = 'median', #if smt else than max, the classical weighted average of v1.0
                             supress_telluric=False,
                             shift_spectrum=True)

            
    sts.yarara_stellar_atmos(sub_dico='matching_mad', reference='master', continuum='linear') #sub_dico only for errorbars
    
    sts.yarara_correct_continuum_absorption(model=None, T=None, g=None)
    
    sts.yarara_snr_curve()
    sts.snr_statistic(version=2)
    #sts.yarara_kernel_caii(contam=True, mask='CaII_HD128621', sub_dico='matching_activity', power_snr=None, noise_kernel='unique', wave_max=None, doppler_free=False)

    if close_figure:
        plt.close('all')
        
    get_time_step('stellar_atmos1')            
    
    stage = break_func(stage)   
    
# =============================================================================
# BRUTE
# =============================================================================
    
if stage==6:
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

    get_time_step('matching_brute')            
        
    stage = break_func(stage)

# =============================================================================
# KITCAT
# =============================================================================

if stage==7:
    #KITCAT MASK

    if os.path.exists(sts.dir_root+'CCF_MASK/CCF_kitcat_mask_'+sts.starname+'.fits'):
        os.system('rm '+sts.dir_root+'CCF_MASK/CCF_kitcat_mask_'+sts.starname+'.fits')
    if os.path.exists(sts.dir_root+'CCF_MASK/CCF_kitcat_cleaned_mask_'+sts.starname+'.fits'):
        os.system('rm '+sts.dir_root+'CCF_MASK/CCF_kitcat_cleaned_mask_'+sts.starname+'.fits')
    
    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', ccf_oversampling=1, rv_range=None, rv_borders=None) 
    
    FWHM = [np.nanpercentile(sts.ccf_fwhm.y,2.5),np.nanpercentile(sts.ccf_fwhm.y,50),np.nanpercentile(sts.ccf_fwhm.y,97.5)] ; print(' FWHM of the CCF : ',FWHM)
    sts.fwhm = np.round(FWHM[1],1)
    sts.yarara_star_info(Fwhm=['YARARA',sts.fwhm])
    
    sts.import_telluric(ext='')
    
    nb,snr = sts.yarara_transit_properties()

    if snr[1]>100:
        snr = snr[1]
        transit_out= True
    else:
        transit_out = False
        snr = np.sqrt(snr[0]**2+snr[1]**2)

    kernel_smooth = 15  
    if snr>350:
        kernel_smooth = 5
    elif snr>100:
        kernel_smooth = 10
    
    if sts.fwhm>=50:
        kernel_smooth=50
        
    command_line = sts.yarara_preprocess_mask(sub_dico_ref='matching_diff', sub_dico='matching_mad', method='stack', 
                                              plot=True, template_telluric=True, shift_spectrum=True, transit_out=transit_out, kernel_smooth=kernel_smooth)
    
    myf.make_sound('Kitcat will be launched in a few seconds')
    os.system(command_line)
    
    sts.import_kitcat() ; cut = np.min(sts.kitcat['catalogue']['wave']) + 0.5*(np.max(sts.kitcat['catalogue']['wave']) - np.min(sts.kitcat['catalogue']['wave']))
    sts.yarara_detector(wave_cut=[cut])
    
    sts.kitcat_match_spectrum(windows='large',clean=False)
    
    sts.yarara_ccf_delta_window('kitcat_mask_'+sts.starname+'.p',Plot=True)
    
    sts.yarara_ccf(mask = 'kitcat_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_diff', ccf_oversampling=1,  rv_range=None, rv_borders=None) 
    sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_diff', ccf_oversampling=1,  rv_range=None, rv_borders=None) 
    
    sts.yarara_kitcat_plot(wave_min=4435,wave_max=4445, nb_bins=30)
   
    sts.kitcat_statistic_telluric(clean=False,telluric_ext='',mask_col='weight_rv_sym')
    
    if False:
        sts.kitcat_produce_generic_mask(telluric_tresh=0.01,weight_col='weight_rv',clean=False,rv_sys=None)    

    if close_figure:
        plt.close('all')

    get_time_step('kitcat')            
    
    stage = break_func(stage)
        
# =============================================================================
# STELLAR ATMOS2
# =============================================================================
    
if stage==8:
    #COMPUTE MORE ATMOS PARAM
    ccf_output = sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', save=False, rv_range = None, delta_window=5)     
    sts.yarara_master_ccf(sub_dico='matching_mad',name_ext='_mask_HARPS')
    
    ccf_output = sts.yarara_ccf(mask = 'kitcat_cleaned_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', save=False, rv_range = None, delta_window=5) 
    FWHM = [np.nanpercentile(sts.ccf_fwhm.y,2.5),np.nanpercentile(sts.ccf_fwhm.y,50),np.nanpercentile(sts.ccf_fwhm.y,97.5)] ; print(' FWHM of the CCF : ',FWHM)
    ccf_output = sts.yarara_ccf(mask = sts.mask_harps, plot=True, sub_dico='matching_mad', save=False, rv_range = None, delta_window=5, ccf_oversampling=3)     
    sts.yarara_master_ccf(sub_dico='matching_mad',name_ext='_mask_HARPS')
    
    ccf_output = sts.yarara_ccf(mask = 'kitcat_cleaned_mask_'+sts.starname+'.p', plot=True, sub_dico='matching_mad', save=False, rv_range = None, delta_window=5, ccf_oversampling=3)
    sts.yarara_master_ccf(sub_dico='matching_mad')
    
    sts.import_table()
    sts.yarara_vsin(fwhm_star=sts.fwhm, fwhm_inst=telluric_fwhm, vmicro=None)
    sts.yarara_metallicity(continuum_tresh=0.95)
    
    if close_figure:
        plt.close('all')

    get_time_step('stellar_atmos2') 

    stage = break_func(stage)
            
# =============================================================================
# ALL CCF
# =============================================================================

if stage==9:
    #COMPUTE ALL DICTIONNARY CCF    
    for mask_ccf in [sts.mask_harps,'kitcat_mask_'+sts.starname+'.p']:
        sts.yarara_ccf_all(continuum='linear', 
                           mask = mask_ccf, 
                           rv_range = None, 
                           ccf_oversampling=1, 
                           dicos = ['all','light'][int(fast)])
        
    sts.yarara_ccf_replace_nan()
            
    get_time_step('all_ccf')                   
     
    stage = break_func(stage)
 
# =============================================================================
# ALL MAP
# =============================================================================       

if stage==10:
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
    
if stage==11:
    #COMPUTE LBL
    sts.yarara_lbl(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3)
    
    sts.yarara_lbl_iter(kitcat=sts.dir_root+'KITCAT/kitcat_mask_'+sts.starname+'.p', calib_std=1e-3, flux_max=[0.95,0.99][int(sts.fwhm>15)], oversampling=10, normalised=False, rm_outliers=False)
 
    sts.instrument = ins
    sts.kitcat_statistic_lbl(clean=False, telluric_tresh=0.03, mask_col='weight_rv_sym', produce_mask=0.10)      
 
    get_time_step('lbl')
    
    stage = break_func(stage)
              
# =============================================================================
# 
# =============================================================================

if stage==37:
    sts.snr_statistic()
    sts.dace_statistic()

if stage==38:
    #activity_indicators
    sts.yarara_stellar_atmos(sub_dico='matching_diff', reference='master', continuum='linear')
    sts.yarara_correct_continuum_absorption(model=None, T=None, g=None)
    sts.yarara_activity_index(sub_dico='matching_pca', continuum = 'linear', substract_map=['ghost_a','ghost_b','thar','mad','stitching','smooth'])
    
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
    
if stage==100:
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
    


if False:     
    # =============================================================================
    # MORE analysis
    # =============================================================================

    sts.import_table()
    species=np.array(sts.table['ins'])
    
    v2_dico = 'matching_bis'
    v1_dico = 'matching_morpho'
    
    mask2 = sts.yarara_get_best_mask(sub_dico=v2_dico,poly_deg=2)
    mask1 = sts.yarara_get_best_mask(sub_dico=['matching_mad','matching_morpho'],poly_deg=2)

    sb_dico = ['matching_mad','matching_morpho'][int(mask1[0]=='L')]

    vec_shell_all = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_shell7','rv')    
    vec_shell = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_shell','rv')    
    vec_color = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,'matching_color','rv')    
    vec_lbl2 = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,v2_dico,'rv')
    vec_lbl = sts.import_ccf_timeseries('LBL_ITER_kitcat_mask_'+sts.starname,v1_dico,'rv')
    vec_ref = sts.import_dace_sts()

    for v in [vec_ref, vec_lbl, vec_lbl2, vec_shell, vec_shell_all, vec_color]:
        v.species_recenter(species=species,ref=0) 
    
    vec_perso = vec_lbl2.copy()
    vec_perso.yerr[sts.table.ins=='ESPRESSO18'] = vec_lbl.yerr[sts.table.ins=='ESPRESSO18']
    vec_perso.y[sts.table.ins=='ESPRESSO18'] = vec_lbl.y[sts.table.ins=='ESPRESSO18']
    vec_perso.yerr[sts.table.ins=='ESPRESSO19'] = vec_lbl.yerr[sts.table.ins=='ESPRESSO19']
    vec_perso.y[sts.table.ins=='ESPRESSO19'] = vec_lbl.y[sts.table.ins=='ESPRESSO19']
    
    for name,v in zip(['_handmade'],[vec_perso]):
        sts.export_to_dace(v,ext=name)
    
    vec_perso.yerr[sts.table.ins=='CORALIE14'] = np.sqrt(vec_perso.yerr[sts.table.ins=='CORALIE14']**2+2.5**2) 
    vec_perso.yerr[sts.table.ins=='HARPS03'] = np.sqrt(vec_perso.yerr[sts.table.ins=='HARPS03']**2+0.5**2) 
    vec_perso.yerr[sts.table.ins=='HARPS15'] = np.sqrt(vec_perso.yerr[sts.table.ins=='HARPS15']**2+0.5**2) 
    vec_perso.yerr[sts.table.ins=='ESPRESSO18'] = np.sqrt(vec_perso.yerr[sts.table.ins=='ESPRESSO18']**2+0.3**2) 
    vec_perso.yerr[sts.table.ins=='ESPRESSO19'] = np.sqrt(vec_perso.yerr[sts.table.ins=='ESPRESSO19']**2+0.3**2) 
    
    ins_rejected = ['.','HARPS03','HARPS15','CORALIE14','ESPRESSO18','ESPRESSO19'][0]
    species2 = species.copy()
    for rejected in ins_rejected:
        vec_perso.masked(np.array(species2!=rejected))
        species2=species2[np.array(species2!=rejected)]

    for name,v in zip(['yarara_perso_e0'],[vec_perso]):
        sts.periodogram_kep(v, photon_noise=0.3, jitter=0.5, 
                            fap=1, name_ext='_'+name, deg=1, 
                            p_min=2, fit_ecc=False, species=species2, 
                            periodic=0.25)
        
    for name,v in zip(['yarara_perso'],[vec_perso]):
        sts.periodogram_kep(v, photon_noise=0.3, jitter=0.5, 
                            fap=1, name_ext='_'+name, deg=1, 
                            p_min=2, fit_ecc=True, species=species2, 
                            periodic=0.25)

    
        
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
    
        sts.periodogram_kep(vec_lbl2, photon_noise=0.3, jitter=0.7, 
                            fap=10, name_ext='_transit', deg=1, 
                            p_min=2, fit_ecc=False, species=sts.table['ins'], 
                             periodic=0.25, transits=[56482.194])    
        
    
    