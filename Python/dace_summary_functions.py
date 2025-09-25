#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 16 10:24:29 2020

@author: cretignier
"""

import glob as glob
import os
import sys

import matplotlib.pylab as plt
import numpy as np
import pandas as pd
from scipy.linalg import solve_banded

# =============================================================================
# FUNCTIONS
# =============================================================================

def find_nearest(array,value,dist_abs=True,closest='abs'):
    if type(array)!=np.ndarray:
        array = np.array(array)
    if type(value)!=np.ndarray:
        value = np.array([value])
    
    array[np.isnan(array)] = 1e16

    dist = array-value[:,np.newaxis]
    if closest=='low':
        dist[dist>0] = -np.inf
    elif closest=='high':
        dist[dist<0] = np.inf
    idx = np.argmin(np.abs(dist),axis=1)
    
    distance = abs(array[idx]-value) 
    if dist_abs==False:
        distance = array[idx]-value
    return idx, array[idx], distance

def label_int(vec):
    new_vec = np.zeros(len(vec)).astype('int')
    for k,n in enumerate(np.unique(vec)):
        new_vec[np.where(vec==n)[0]] = k
    return new_vec.astype('int')

def solve_tridiagonal(A, D):
    # Find the diagonals
    ud = np.insert(np.diag(A,1), 0, 0) # upper diagonal
    d = np.diag(A) # main diagonal
    ld = np.insert(np.diag(A,-1), len(d)-1, 0) # lower diagonal
    ab = np.matrix([ud,d,ld])
    return solve_banded((1, 1), ab, D )

def mad(array,axis=0,sigma_conv=True):
    """"""
    if axis == 0:
        step = abs(array-np.nanmedian(array,axis=axis))
    else:
        step = abs(array-np.nanmedian(array,axis=axis)[:,np.newaxis])
    return np.nanmedian(step,axis=axis)*[1,1.48][int(sigma_conv)]

def IQ(array, axis=None):
    return np.nanpercentile(array, 75, axis=axis)-np.nanpercentile(array, 25, axis=axis)

def rm_outliers(array, m=1.5, kind='sigma',axis=0, return_borders=False,Plot=False):
    if type(array)!=np.ndarray:
        array=np.array(array)
    
    if m!=0:
        array[array==np.inf] = np.nan
        #array[array!=array] = np.nan
        
        if kind == 'inter':
            interquartile = np.nanpercentile(array, 75, axis=axis) - np.nanpercentile(array, 25, axis=axis)
            inf = np.nanpercentile(array, 25, axis=axis)-m*interquartile
            sup = np.nanpercentile(array, 75, axis=axis)+m*interquartile            
            mask = (array >= inf)&(array <= sup)
        if kind == 'sigma':
            sup = np.nanmean(array, axis=axis) + m * np.nanstd(array, axis=axis)
            inf = np.nanmean(array, axis=axis) - m * np.nanstd(array, axis=axis)
            mask = abs(array-np.nanmean(array, axis=axis)) <= m * np.nanstd(array, axis=axis)
        if kind =='mad':
            median = np.nanmedian(array, axis=axis)
            mad = np.nanmedian(abs(array-median), axis=axis)
            sup = median+m * mad * 1.48
            inf = median-m * mad * 1.48
            mask = abs(array-median) <= m * mad * 1.48
    else:
        mask = np.ones(len(array)).astype('bool')
    
    if Plot:
        plt.plot(array)
        plt.plot(np.arange(len(array))[mask],array[mask])

    if return_borders:
        return mask,  array[mask], sup, inf        
    else:
        return mask,  array[mask]

def sinus(x, amp, period, phase, a, b, c):
    return amp * np.sin(x * 2 * np.pi/period + phase) + a*x**2 + b*x + c

def pickle_dump(obj,obj_file,protocol=None):
    if protocol is None:
        protocol = 3
    pickle.dump(obj, obj_file, protocol=protocol)

def touch_dir(path):
    if not os.path.exists(path):
        os.system('mkdir -p '+path)

def touch_pickle(filename):
    if not os.path.exists(filename):
        pickle_dump({},open(filename,'wb'))
        return {}
    else:
        return pd.read_pickle(filename)

def convert_to_dace(star, instrument, drs_version, instrument_mode, path):
    file = glob.glob(path+'comparison_'+star+'_rv_old_versus_new_'+instrument_mode.lower()+'drs02.csv')[0]
    dataframe = pd.read_csv(file)
    
    if instrument == 'HARPS03':
        range_jdb=[0,57161.5]
    elif instrument == 'HARPS15':
        range_jdb=[57161.5,100000]    
    
    dataframe = dataframe.loc[(dataframe['jdb']<range_jdb[1])&(dataframe['jdb']>range_jdb[0])]
    
    new = {
             'texp':dataframe['exptime'], #not needed
             'texp_err':dataframe['exptime']*0, #not needed
             'bispan':dataframe['new_bis_span'],
             'bispan_err':dataframe['new_sig_bis_span'],
             'drift_noise':dataframe['new_sig_vrad'], #not needed
             'drift_noise_err':dataframe['new_sig_vrad']*0, #not needed
             'rjd':dataframe['new_bjd']-2400000,
             'rjd_err':dataframe['new_jdb']*0, #not needed
             'cal_therror':dataframe['th_cal_error'], #not needed
             'cal_therror_err':dataframe['th_cal_error']*0, #not needed
             'fwhm':1000*(dataframe['new_fwhm']),
             'fwhm_err':1000*(dataframe['new_sig_fwhm']),
             'rv':1000*(dataframe['new_vrad']),
             'rv_err':1000*(dataframe['new_sig_vrad']),
             'berv':dataframe['new_berv'],
             'berv_err':dataframe['new_berv']*0, #not needed
             'ccf_noise':dataframe['new_vrad'], #not needed
             'ccf_noise_err':dataframe['new_sig_vrad'], #not needed
             'rhk':dataframe['rhk'], #not needed
             'rhk_err':dataframe['sig_rhk'], #not needed
             'contrast':dataframe['new_contrast'],
             'contrast_err':dataframe['new_sig_contrast'],
             'cal_thfile':dataframe['new_th_file'], #not needed
             'spectroFluxSn50':dataframe['new_sn50'],
             'spectroFluxSn50_err':dataframe['new_sn50']*0, #not needed
             'protm08':dataframe['prot_m08'], #not needed
             'protm08_err':dataframe['sig_prot_m08'], #not needed
             'caindex':dataframe['s_mw'], #not needed
             'caindex_err':dataframe['sig_s'], #not needed
             'pub_reference':['']*len(dataframe), #not needed
             'drs_qc':dataframe['new_qc'].astype('bool'),
             'haindex':dataframe['s_mw'], #not needed
             'haindex_err':dataframe['sig_s'], #not needed
             'protn84':dataframe['prot_n84'], #not needed
             'protn84_err':dataframe['sig_prot_n84'], #not needed
             'naindex':dataframe['s_mw'], #not needed
             'naindex_err':dataframe['sig_s'], #not needed
             'snca2':dataframe['sn_CaII'], #not needed
             'snca2_err':dataframe['sn_CaII']*0, #not needed
             'mask':dataframe['mask'], #not needed
             'public':[False]*len(dataframe), #not needed
             'spectroFluxSn20':dataframe['new_sn20'], #not needed
             'spectroFluxSn20_err':dataframe['new_sn20']*0, #not needed
             'sindex':dataframe['s_mw'],
             'sindex_err':dataframe['sig_s'],
             'drift_used':dataframe['new_drift_ccf'],
             'drift_used_err':dataframe['new_sig_drift_ccf'], #not needed
             'ccf_asym':dataframe['new_bis_span'], #not needed
             'ccf_asym_err':dataframe['new_sig_bis_span'], #not needed
             'date_night':dataframe['night'], 
             'raw_file':'r.'+dataframe['file_root']+'.fits'
           }
    
    return new

def fileroot_format(vec,code):
    if code=='0':
        return vec
    if code=='1':
        vec = np.array([string.split('T')[0]+'T'+string.split('T')[1].replace('-',':') for string in vec])
        return vec
