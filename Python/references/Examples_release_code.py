#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Aug  4 13:10:47 2021

@author: cretignier
"""

import pandas as pd 
import numpy as np 
import matplotlib.pylab as plt 
import os
import glob as glob

cwd = os.getcwd()

# =============================================================================
# IMPORT THE WORKSPACE
# =============================================================================

table = pd.read_pickle(cwd+'/UTILITIES/Analyse_summary.p')
material = pd.read_pickle(cwd+'/UTILITIES/Analyse_material.p')
kitcat = pd.read_pickle(cwd+'/UTILITIES/Analyse_kitcat.p')
ccfs = pd.read_pickle(cwd+'/UTILITIES/Analyse_ccf.p')
star_info = pd.read_pickle(glob.glob(cwd+'/UTILITIES/Stellar_info*.p')[0])

ccfs_mask = list(ccfs.keys())

correction_maps = {i.split('matching_')[1].split('.p')[0]:pd.read_pickle(i)['correction_map']*np.array(material['correction_factor'])[:,np.newaxis].T for i in glob.glob(cwd+'/CORRECTION_MAP/*.p')}

rv_sys = star_info['Rv_sys']['fixed'] #rv_sys in km/s in case the user needs to move in laboratory restframe

# =============================================================================
# FUNCTIONS
# =============================================================================

def import_spectrum(num=0, add_map=[], substract_map=[]):
    filename = table.loc[num,'filename']
    spectrum_file = pd.read_pickle(cwd+'/S1D/'+filename)
    
    for m in add_map:
        if m in correction_maps:
            spectrum_file['flux']+=correction_maps[m][num]*spectrum_file['continuum']

    for m in substract_map:
        if m in correction_maps:
            spectrum_file['flux']-=correction_maps[m][num]*spectrum_file['continuum']
            
    return spectrum_file

def import_sts(add_map=[], substract_map=[], reference=False):
    sts = {}
    flux = []
    flux_err = []
    continuum = []
    for num in range(len(table)):
        spec = import_spectrum(num=num, add_map=add_map, substract_map=substract_map)
        flux.append(spec['flux'])
        flux_err.append(spec['flux_err'])
        continuum.append(spec['continuum'])
    sts['wave'] = spec['wave']
    sts['flux'] = np.array(flux)
    sts['flux_err'] = np.array(flux_err)
    sts['continuum'] = np.array(continuum)
    
    if reference:
        sts['flux'] -= sts['continuum']*np.array(material['reference_spectrum'][:,np.newaxis]).T
    
    return sts

def change_color(spectrum,color):
    factor = color/np.nanmean(color)
    new_spectrum = spectrum/material['color_template']*factor
    return new_spectrum

def axis_label(norm=0):
    plt.xlabel(r'Wavelength [$\AA$]',fontsize=14)
    plt.ylabel(['Flux','Flux normalised'][norm],fontsize=14)
    
# =============================================================================
# EXAMPLES
# =============================================================================

wave = np.array(material['wave'])

window_ang = int(50/0.01) #window in ang for the plot
rloc = np.random.choice(np.arange(len(wave)-window_ang-1),1)[0] #random wavelength location
rspec = np.random.choice(np.arange(len(table)),1)[0] #random spectrum  

#load spectrum 

spectrum = import_spectrum(num=rspec)

#plot of normalised spectrum and master spectrum

plt.figure(figsize=(20,5))
plt.title('Visualisation of Kit-Cat mask',fontsize=14)
plt.plot(wave,spectrum['flux']/spectrum['continuum'], label='Individual spectrum (SNR=%.0f)'%(table.loc[rspec,'snr']))
plt.plot(wave,material['reference_spectrum'],color='k',label='Master spectrum')
kitcat_mask = kitcat.loc[kitcat['valid']]
for j in kitcat_mask['wave_fitted']:
    plt.plot([j,j],[0,1],color='g',alpha=0.2)
plt.plot([j,j],[0,1],color='g',alpha=0.2,label='Kit-Cat line list')
plt.legend(loc=4)
axis_label(norm=1)

#change of the reference color template (here with the master_snr_curve)

plt.figure()
plt.title('Change of the reference color template',fontsize=14)
plt.plot(wave,spectrum['flux'],alpha=0.5)
plt.plot(wave,change_color(spectrum['flux'],material['master_snr_curve']),alpha=0.5)
axis_label(norm=0)

#plot of the CCFs

plt.figure()
plt.title('Visualisation of the CCFs',fontsize=14)
plt.plot(ccfs[ccfs_mask[0]]['ccf_vrad'],ccfs[ccfs_mask[0]]['ccf_flux'])
plt.xlabel('RV [m/s]',fontsize=14)
plt.ylabel('CCF [flux]',fontsize=14)

#plot of the CCFs moments

plt.figure(figsize=(15,8))
for m,mask in enumerate(ccfs_mask):
    table_ccfs = ccfs[mask]['table']
    for n,kw in enumerate(['rv','contrast','fwhm','bisspan']):
        plt.subplot(2,2,n+1)
        plt.errorbar(table_ccfs['jdb'],table_ccfs[kw],table_ccfs[kw+'_std'],fmt=['ko','ro','bo','go'][m],label=mask)
        plt.xlabel('Time jdb - 2,400,000 [days]')
        plt.ylabel(kw.upper())
        if not n:
            plt.legend()
plt.subplots_adjust(hspace=0.35,wspace=0.35)

#load of the spectra timeseries

sts = import_sts(reference=False)

#plot of the spectra timeseries

plt.figure(figsize=(21,5))
plt.title('Spectra time-series',fontsize=14)
plt.axes([0.1,0.35,0.8,0.6])
plt.imshow(sts['flux'][:,rloc:rloc+window_ang]/sts['continuum'][:,rloc:rloc+window_ang],aspect='auto')
plt.axes([0.1,0.10,0.8,0.25],)
plt.plot(wave[rloc:rloc+window_ang],material['reference_spectrum'][rloc:rloc+window_ang],color='k',label='Master spectrum')
plt.xlim(wave[rloc],wave[rloc+window_ang])
axis_label(norm=1)

#load of the residual spectra timeseries

sts = import_sts(reference=True,add_map=['activity'])

#plot of the spectra timeseries

plt.figure(figsize=(21,5))
plt.title('Residual spectra time-series',fontsize=14)
plt.axes([0.1,0.35,0.8,0.6])
plt.imshow(sts['flux'][:,rloc:rloc+window_ang]/sts['continuum'][:,rloc:rloc+window_ang],aspect='auto',cmap='plasma') 
plt.axes([0.1,0.10,0.8,0.25],)
plt.plot(wave[rloc:rloc+window_ang],material['reference_spectrum'][rloc:rloc+window_ang],color='k',label='Master spectrum')
plt.xlim(wave[rloc],wave[rloc+window_ang])
axis_label(norm=1)



