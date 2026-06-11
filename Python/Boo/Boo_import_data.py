import glob as glob
import pickle

import Boo_functions as byf
import numpy as np
import pandas as pd
from astropy.io import fits
from tqdm import tqdm

# IMPORT DATA

def old_drs_wave(header,order):
    wave_matrix = []
    for o in order:
        kw = ['ESO DRS CAL TH COEFF LL%.0f'%(i+4*o) for i in np.arange(0,4)]
        wave = np.arange(4096).astype('float')
        wave = np.sum([float(header[kw[j]])*wave**j for j in range(4)],axis=0)
        wave_matrix.append(wave)
    wave_matrix = np.array(wave_matrix)
    return wave_matrix

def import_rawfrm(
        output_dir = '',
        table = pd.DataFrame(np.array([])), #table containing the fileroot of the raw file name 'fileroot','jdb','berv','rv_shift' entry
        instrument = '', #HARPS03,HARPS15 or HARPN
        drs = 'new',
        rv_sys = 0.00, # Stellar systemic velocity in kms
        bin_length = 1.00, #binning length in days 
        extraction = ['X:200-300_Y:500-600'], #pixels extraction on the raw science
        wave_orders = []):

    #HARPN 4112 X 4296 and S2D extracted on [7,4102]
    #HARPS 4096 X 4096 and S2D extracted on [1,4096]
    detoff = 0
    if instrument=='HARPN':
        detoff = 10

    save_all = {
        'rv_sys':rv_sys,
        }
    
    save_all_wave = {}
    save_all_flux = {}        

    print(' [INFO] Reading of the raw frames...')
    for region in extraction:
        save_all[region] = [] 
        save_all_wave[region] = [] 
        save_all_flux[region] = [] 

    if bin_length>0:
        index = (table['jdb']/bin_length).astype('int')
    else:
        index = np.array(table.index)

    jdbs = []
    bervs = []
    rv_shifts = []
    nb_files = []

    for i in tqdm(np.unique(index)):
        stacked = {}
        stacked_wave = {}
        stacked_flux = {}
        for region in extraction:
            stacked[region] = []
            stacked_wave[region] = []
            stacked_flux[region] = []
        
        jdb = np.array(table.loc[index==i,'jdb'])
        berv = np.array(table.loc[index==i,'berv'])
        rv_shift = np.array(table.loc[index==i,'rv_shift'])
        files1 = np.array(table.loc[index==i,'fileroot_raw'])
        files2 = np.array(table.loc[index==i,'fileroot_s2d'])
        
        for fr,f2,bv in zip(files1,files2,berv):                  
            
            for region in extraction:
                x = np.array(region.split('X:')[1].split('_')[0].split('-')).astype('int')
                y = np.array(region.split('Y:')[1].split('_')[0].split('-')).astype('int')
                matrix = fits.open(fr)[1].data[x[0]:x[1]][:,y[0]:y[1]]
                stacked[region].append(matrix)

            if len(wave_orders):
                filename = glob.glob(f2)[0]
                s2d = fits.open(filename)
                if drs=='new':
                    for region in extraction:
                        x = np.array(region.split('X:')[1].split('_')[0].split('-')).astype('int')
                        wave = s2d[5].data[wave_orders]  
                        flux = s2d[1].data[wave_orders]
                        length = np.shape(wave)[1]-1
                        wave = wave[:,length-x[1]+detoff+1:length-x[0]+detoff+1]  #inverse compare to raw frame
                        flux = flux[:,length-x[1]+detoff+1:length-x[0]+detoff+1]  
                        stacked_wave[region].append(wave)
                        stacked_flux[region].append(flux)
                else:
                    for region in extraction:
                        x = np.array(region.split('X:')[1].split('_')[0].split('-')).astype('int')
                        flux = s2d[0].data[wave_orders]  
                        wave = old_drs_wave(s2d[0].header,wave_orders)   
                        wave = np.array([byf.doppler_r(w,1000*bv)[0] for w in wave]) #wavelength not in the barycentric restframe
                        length = np.shape(wave)[1]-1
                        flux = flux[:,length-x[1]+detoff+1:length-x[0]+detoff+1] #inverse compare to raw frame
                        wave = wave[:,length-x[1]+detoff+1:length-x[0]+detoff+1]
                        stacked_wave[region].append(wave)
                        stacked_flux[region].append(flux)
        
        for region in extraction:
            stacked[region] = np.sum(stacked[region],axis=0).astype('int')
            save_all[region].append(stacked[region])

            weights = np.sum(np.sum(stacked_flux[region],axis=1),axis=1)
            weights = weights/np.sum(weights)

            s1 = np.sum(stacked_wave[region]*weights[:,np.newaxis][:,:,np.newaxis],axis=0) 
            save_all_flux[region].append(np.sum(stacked_flux[region],axis=0))
            save_all_wave[region].append(s1)
        
        jdbs.append(np.sum(jdb*weights))
        bervs.append(np.sum(berv*weights))
        rv_shifts.append(np.sum(rv_shift*weights))
        nb_files.append(np.sum(index==i))

    jdbs = np.array(jdbs)
    bervs = np.array(bervs)
    rv_shifts = np.array(rv_shifts)
    nb_files = np.array(nb_files)

    save_all['jdb'] = jdbs
    save_all['berv'] = bervs
    save_all['rv_shift'] = rv_shifts  
    save_all['nb_files'] = nb_files
    pickle.dump(save_all,open(output_dir+'raw_ghost.p','wb'))
    
    save_all2 = save_all.copy()
    for region in extraction:
        save_all2[region] = {'wave':np.array(save_all_wave[region]), 'flux':np.array(save_all_flux[region])}
    pickle.dump(save_all2,open(output_dir+'s2d.p','wb'))
    