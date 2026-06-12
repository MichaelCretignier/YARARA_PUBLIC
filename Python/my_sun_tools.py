#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 24 23:18:59 2022

@author: cretignier
"""

import datetime
import glob as glob
import os
import pickle
import time
from inspect import getcoroutinelocals

import matplotlib.cm as cmx
import matplotlib.colors as mplcolors
import matplotlib.pylab as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from PIL import Image
from scipy.interpolate import griddata, interp1d
from tqdm import tqdm
from typing_extensions import Self

import my_classes as myc
import my_functions as myf
import my_variables as myv

cwd = os.getcwd()
root = '/'.join(cwd.split('/')[:-1])
directory = root+'/Sun_fits'

db_sun = pd.read_csv(directory+'/horizons_results_inclination.csv',index_col=0)
veq_sun = 2
sun_carrington = 27.27
borders_long = [55021.59,55032.86] #calibrated with t_ref = 55000 and 27.27

material = pd.read_pickle('/Users/cretignier/Documents/Python/Material/Analyse_material_sun.p')
master_harpn = myc.tableXY(material['wave'],material['reference_spectrum']*material['correction_factor'])
        

# =============================================================================
# 
# =============================================================================

def mua(bv,wave): #from Gray book + 2D polyfit DocPost(year1)/Calibration_CLV.pdf
    return 1.1690 + 0.5325*bv - 0.1152*bv**2 - 0.9019*(wave/5000) - 0.0772*bv*(wave/5000) + 0.2243*(wave/5000)**2

def lcb(sp='G', bv=None, wave=5500):
    mu = np.arange(0,1.01,0.05)
    
    if sp=='F':
        a = 0.5; b = 0.4 #khaled
    if sp=='G':
        a = 0.35; b = 0.55 #khaled
    if sp=='G2':
        a = 0.29 ; b = 0.34 #Claret2011. Oshagh2013
    if sp=='K':
        a = 0.6; b = 0.4 #khaled    
    if sp=='M':
        a = 0.25; b = 0.40 #khaled   
    
    if bv is not None: #from Gray book + 2D polyfit DocPost(year1)/Calibration_CLV.pdf
        b = 0
        a = mua(bv,wave)

    calib_lcb = myc.tableXY(mu,1-a*(1-mu)-b*(1-mu)**2)

    return calib_lcb

def dteff_spot_mu(mu):
    dt_spot = -663 * np.ones(len(mu))
    return dt_spot

def dteff_plage_mu(mu):
    dt_plage = 250.9 - 407.7 * mu + 190.9 * mu**2 #dumusque 2014
    #dt_plage = 250 * np.ones(len(mu))
    return dt_plage

def get_times(times,dt=1):
    times = myf.conv_time(times)[0]
    if len(times)==2:
        times = np.arange(times[0],times[1]+0.5,dt).astype('float')    
    return times

TeffNorm  = mplcolors.Normalize(vmin=4000, vmax=9000)
scalarMap = cmx.ScalarMappable(norm=TeffNorm, cmap='jet_r') 

sun = plt.imread(cwd+'/images/Sun_surface.png')
ref_sun_dim = len(sun)/2
radius_sun_image_ref = 0.84*ref_sun_dim
x,y = np.meshgrid((np.arange(len(sun))-ref_sun_dim)/radius_sun_image_ref,(np.arange(len(sun))-ref_sun_dim)/radius_sun_image_ref)
mu = 1-np.sqrt(x**2+y**2)
mu[mu<-0.01]=1
mu[mu<0]=1.01

sun_pil = Image.open(cwd+'/images/Sun_surface.png')


def zero():
    image = np.zeros((np.shape(sun[0])[0],np.shape(sun[0])[0],4),dtype=np.uint8)
    return Image.fromarray(image)

def plot_sun_image(Teff=5500,tresh=0.8,power_law=1.5,crop_corona=False,limb=False,angle=0):
    background = np.reshape(list(scalarMap.to_rgba(Teff))*((np.shape(sun)[0])*np.shape(sun)[1]),np.shape(sun))

    image_shadow = sun.copy()
    granulation = sun.copy()
    if angle:
        granulation = zero()
        granu = sun_pil.rotate(int(np.random.rand(1)*360))
        granulation.paste(granu,(0,0))
        granulation = np.array(granulation)/255.
        granulation[:,:,-1][mu==1]=0

    image_shadow[image_shadow>tresh] = tresh ; image_shadow/=tresh
    granulation[granulation>tresh] = tresh ; granulation/=tresh

    intensity = 1-np.mean(sun[:,:,0:-1],axis=2)
    image_shadow[:,:,-1] = intensity**(power_law)
    intensity2 = 1-np.mean(granulation[:,:,0:-1],axis=2)
    granulation[:,:,-1] = intensity2**(power_law)

    shadow = 0*image_shadow
    shadow[:,:,-1] = 0

    if Teff<4000:
        Teff==4000
    if Teff>9000:
        Teff==9000

    if limb:
        sp_num = int((Teff-3800)//750)
        sp = ['M','K','G','F'][np.min([sp_num,3])]
        limb = lcb(sp=sp)
        limb.fit_poly()
        mu2 = abs(np.min([mu,mu*0+1],axis=0))
        shadow[:,:,-1] = 1-(limb.poly_coefficient[0]*mu2**2+limb.poly_coefficient[1]*mu2+limb.poly_coefficient[2])

    granulation[:,:,-1][mu>0.99]=0
    if crop_corona:
        shadow[:,:,-1][mu==1]=1

    plt.figure(figsize=(5,5))
    plt.axis('equal')
    plt.imshow(background,aspect='auto',origin='lower')
    plt.imshow(image_shadow,aspect='auto',origin='lower')
    plt.imshow(granulation,aspect='auto',origin='lower')
    plt.imshow(shadow,aspect='auto',origin='lower')
    myf.only_axis(color='white')
    plt.subplots_adjust(left=0.06,right=0.97,top=0.98,bottom=0.04)


def filter_config(filt):

    filt = filt.split('-')[0]

    if filt=='SDO_AI1700':
        config = {
            'tresh_seg_spot':-25,
            'tresh_seg_plage':25,
            'tresh_seg_network':999,
            'tresh_seg_filament':-999,
            'tresh_seg_fibril':999,
            'recenter_image':False,
            'recenter_wave':False,
            'type_data':'images',
            'ext':'jpg',
            'act_mu_min':0.3,
            'act_pole_max':0.7,
            'act_pixel_min':1,
            'dist_tresh_pxl':1, 
            'min_area_pxl':10
            }
    if filt=='MEUDON_Ha':
        config = {
            'tresh_seg_spot':-15,
            'tresh_seg_plage':15,
            'tresh_seg_network':999,
            'tresh_seg_filament':-20,
            'tresh_seg_fibril':999,
            'recenter_image':True,
            'recenter_wave':True,
            'type_data':'datacubes',
            'ext':'fits',
            'act_mu_min':0.2,
            'act_pole_max':0.9,
            'act_pixel_min':10,
            'dist_tresh_pxl':1, 
            'min_area_pxl':3
            }
    if filt=='MEUDON_CaIIK':
        config = {
            'tresh_seg_spot':-25,
            'tresh_seg_plage':125,
            'tresh_seg_network':125,
            'tresh_seg_filament':-999,
            'tresh_seg_fibril':999,
            'recenter_image':True,
            'recenter_wave':True,
            'type_data':'datacubes',
            'ext':'fits',
            'act_mu_min':0.30, 
            'act_pole_max':0.7,
            'act_pixel_min':1,
            'dist_tresh_pxl':1, 
            'min_area_pxl':3
            }    
    if filt=='MEUDON_CaIIH':
        config = {
            'tresh_seg_spot':-25,
            'tresh_seg_plage':125,
            'tresh_seg_network':125,
            'tresh_seg_filament':-999,
            'tresh_seg_fibril':999,
            'recenter_image':True,
            'recenter_wave':True,
            'type_data':'datacubes',
            'ext':'fits',
            'act_mu_min':0.30, 
            'act_pole_max':0.7,
            'act_pixel_min':1,
            'dist_tresh_pxl':1, 
            'min_area_pxl':3
            }
    return config


def sun_rotation(lat, synodic=True):
    diff_rotation = (14.713 - 2.396 * np.sin(lat*np.pi/180)**2 - 1.787 * np.sin(lat*np.pi/180)**4) #wiki in degree per day
    diff_rotation = 360/diff_rotation
    if synodic:
        diff_rotation = (1/diff_rotation-1/365.25)**-1
    return diff_rotation
    

def plot_circle(x,y,r,color='k',alpha=0.2):
    angle = np.linspace(0,2*np.pi,36)
    plt.plot(x+r*np.sin(angle),y+r*np.cos(angle),color=color,alpha=alpha)


def reduce_mask_pixel(mask,axis=None):
    if axis is None:
        roll_mask = (np.roll(mask,1,axis=0)|np.roll(mask,-1,axis=0)|np.roll(mask,1,axis=1)|np.roll(mask,-1,axis=1))
    else:
        roll_mask = (np.roll(mask,1,axis=axis)|np.roll(mask,-1,axis=axis))
    return roll_mask


def kcluster(array,tresh_dist):
    k_indices = []
    length = len(array)
    indices = np.arange(length)
    while len(indices):
        indice = [np.array([0,1]), np.array([indices[0]])]
        while len(indice[-1])!=len(indice[-2]):
            new_indice = np.where(np.min(array[indice[-1]],axis=0)<=tresh_dist)[0]
            indice.append(new_indice)
        k_indices.append(new_indice)
        indices = indices[~np.in1d(indices,new_indice)]
    return k_indices

def rotation(pos,tiltx=0,tilty=0,tiltz=0):
    cf=np.pi/180
    if tiltx:
        rot = np.array([[np.cos(tiltx*cf),0,np.sin(tiltx*cf)],[0,1,0],[-np.sin(tiltx*cf),0,np.cos(tiltx*cf)]])
        pos = np.dot(pos,rot)
    if tilty:
        rot2 = np.array([[np.cos(tilty*cf),np.sin(tilty*cf),0],[-np.sin(tilty*cf),np.cos(tilty*cf),0],[0,0,1]])
        pos = np.dot(pos,rot2)
    if tiltz:
        rot3 = np.array([[1,0,0],[0,np.cos(tiltz*cf),np.sin(tiltz*cf)],[0,-np.sin(tiltz*cf),np.cos(tiltz*cf)]])
        pos = np.dot(pos,rot3)
    return pos

def active_flows(mu,ref='Hathaway+15'):
    if ref=='Hathaway+15':
        law_quiet = np.polyval(np.array([ 17917.4745236 , -47198.09420082,  46414.39273401, -19888.24878318,3928.33229324,   -571.26832162,   -603.19012939]),1-mu)
        law_active = np.polyval(np.array([ 4025.96095042, -3861.62101996 ,-350.12834551, 986.49150234, 407.43054178, -935.12611716, -273.14317469]),1-mu)
    if ref =='Bauer+18F3':
        law_quiet = 0*mu
        law_active = np.polyval(np.array([  9088.16568039, -34315.8334991,   55895.0973246,  -47746.2094992, 19244.67444633,   -335.2711081,   -1050.3058781]),mu)
    if ref =='Bauer+18G2':
        law_quiet = 0*mu
        law_active = np.polyval(np.array([-16886.63419592, 54006.13411124, -63846.6218036,   31974.17315896, -4191.94533156,   -601.47267145,   -155.82769587]),mu)
    if ref =='Bauer+18K5':
        law_quiet = 0*mu
        law_active = np.polyval(np.array([-4310.48640168, 9876.09358064, -6781.04582527, 375.36274646, 826.60742781,    62.19638842,    25.40447856]),mu)
            
    if ref=='Title+89':
        law_quiet = -370*mu
        law_active = -125*mu

    if ref=='Palumbo+24':
        law_quiet = np.polyval(np.array([-6645.68331489,23028.03539363, -30789.05271023, 19192.77377644,-4231.30109246, -926.17977438, 396.9071802 ]),mu)
        law_active = np.polyval(np.array([-9787.96049794,32059.20798845, -40352.53061379, 23590.99050879,-5001.2284521, -580.51928297, 267.32400128]),mu)        

    dv = law_active-law_quiet
    return dv



def SOAP_create_spot(f=1,ngrid=512,i=90,lat=0,phase=np.arange(0,360,10),Plot=False):

    r0 = np.sqrt(f/100)
    dx = 1/ngrid

    x = np.arange(-r0,r0,dx)
    x,y = np.meshgrid(x,x)
    r = np.sqrt(x**2+y**2)

    x = np.ravel(x[r<r0])
    y = np.ravel(y[r<r0])
    z = np.sqrt(1-x**2-y**2)

    pos = np.array([x,y,z]).T
    pos = rotation(pos,tiltx=0,tilty=0,tiltz=-lat)
    pos_tilted = np.array([rotation(pos,tiltx=j,tilty=0,tiltz=90-i) for j in phase])

    vis_hemi = pos_tilted[:,:,2]>0
    pos_tilted[~vis_hemi] = np.nan

    surf = -pos_tilted[:,:,0]*(1+0j) + pos_tilted[:,:,1]*(0+1j) #negative sign to angular vector to the top
    surf.real = (surf.real//dx)*dx
    surf.imag = (surf.imag//dx)*dx

    final_surf = [np.unique(i) for i in surf]
    final_surf = [i[~np.isnan(i)]*0.5+(0.5+0.5j) for i in final_surf]

    for c in np.arange(len(final_surf)):
        k = final_surf[c]
        if len(k):
            surface = np.zeros((ngrid,ngrid)).astype('bool')
            surface[(k.imag*ngrid).astype('int'),(k.real*ngrid).astype('int')] = True
            s = np.where(reduce_mask_pixel(surface.astype('bool')))
            final_surf[c] = s[1]/ngrid*(1+0j) + s[0]/ngrid*(0+1j)

    if Plot:
        plt.figure(figsize=(8,8))
        for i,j in enumerate(final_surf):
            surface = np.zeros((ngrid,ngrid,4))
            surface[(j.imag*ngrid).astype('int'),(j.real*ngrid).astype('int'),-1] = 1
            plt.imshow(surface,aspect='auto',cmap='Greys_r',origin='lower',alpha=i/len(final_surf))
        plt.plot((0.5*np.sin(np.linspace(0,2*np.pi))+0.5)*ngrid,(0.5*np.cos(np.linspace(0,2*np.pi))+0.5)*ngrid,color='k')    
        plt.xlim(-0.1*ngrid,1.1*ngrid)
        plt.ylim(-0.1*ngrid,1.1*ngrid)

    return final_surf

def SOAP_starsim(final_surf,ngrid=512):
    for i,j in enumerate(final_surf):
        surface = np.zeros((ngrid,ngrid,4))
        surface[(j.imag*ngrid).astype('int'),(j.real*ngrid).astype('int'),-1] = 1  

def SOAP_create_db(ngrid=512):
    db = myf.touch_pickle('/Users/cretignier/Documents/Python/Yamori/YAMORI_SOAP_loc.p')

    for i in np.arange(0,91,15):
        sdb = {}
        for f in tqdm([0.1,0.5,1,3,5,10]):
            ssdb = {}
            for lat in np.arange(-90,91,10):
                loc = SOAP_create_spot(lat=lat,i=i,Plot=False,f=f,phase=np.arange(0,360,5),ngrid=ngrid)
                ssdb['L%.0f'%(lat)] = loc
            sdb['F%.1f'%(f)] = ssdb
        db['I%.0f'%(i)] = sdb
        print('\n [INFO] Inclination %.0f finished'%(i))
        pickle.dump(db,open('/Users/cretignier/Documents/Python/Yamori/YAMORI_SOAP_loc.p','wb'))


soap_yamori = myf.touch_pickle('/Users/cretignier/Documents/Python/Yamori/YAMORI_SOAP_loc.p')  

def SOAP_read_db(i,lat, f, phase):
    
    inclinations = np.array([float(kw[1:]) for kw in soap_yamori.keys()])
    i_kw = list(soap_yamori.keys())[myf.find_nearest(inclinations,i)[0][0]]
    dico = soap_yamori[i_kw]

    fillings = np.array([float(kw[1:]) for kw in dico.keys()])
    f_kw = list(dico.keys())[myf.find_nearest(fillings,f)[0][0]]
    dico2 = dico[f_kw]

    latitudes = np.array([float(kw[1:]) for kw in dico2.keys()])
    l_kw = list(dico2.keys())[myf.find_nearest(latitudes,lat)[0][0]]
    dico3 = dico2[l_kw]

    print(np.shape(dico3))
    final_config = np.roll(dico3,int(np.round(phase/360*len(dico3),0)))

    return final_config

def SOAP_create_config(i=45,lat=[70,50,30], fill=[1,3,10], phase=[120,130,150]):
    final_surf = None
    f_tot = 0
    for l,f,p in zip(lat,fill,phase):
        f_tot += f
        final = SOAP_read_db(i, l, f, p)
        if final_surf is None:
            final_surf = [[]]*len(final)
        final_surf = [np.hstack([f1,f2]) for f1,f2 in zip(final_surf,final)]
    final_surf = [np.unique(f1) for f1 in final_surf]
    
    return final_surf, f_tot

def SOAP_random_simu(i=45,lat_max=90,nb_region=8,seed=4,nb_phase=1,mosaic=True,filling=[0.5,1,3]):
    
    rng = np.random.default_rng(seed=seed)

    latitudes = rng.random(nb_region)
    latitudes = latitudes*2*lat_max-lat_max
    
    phases = rng.random(nb_region)*360
    fillings = rng.choice(filling,nb_region)
    pos, f_tot = SOAP_create_config(i=i,lat=latitudes, fill=fillings, phase=phases)
    
    SOAP_plot(pos,f_tot=f_tot, nimage=512, inclination=i,mosaic=mosaic,nb_phase=nb_phase)


def life_window(time,
        lifetime = np.array([70]),
        t_center = np.array([500]),
        t_grow = np.array([2])):
    k = np.pi**2/(3*t_grow)
    time2 = time-(t_center+lifetime/2)[:,np.newaxis]
    time2 = -abs(time2)+(t_center+lifetime/2)[:,np.newaxis]
    window =  (1+np.exp(-k[:,np.newaxis]*(time2-t_center[:,np.newaxis])))**-1
    return window

def SOAP_simu(
        nb_obs = 2000, #days,
        baseline = 7,  #years
        pmag = 10,     #years
        i = 45,
        prot = 36,
        fill = [0.5,1,3],
        latitude_max=40,
        butterfly=False,
        nb_region = 100,
        lifetime_region = [70,20], # mean and std in days
        growth_time = 5, #days
        seed = 4,
        config=None
        ):
        
        
    time = np.linspace(0,baseline*365.25,nb_obs)
    if (butterfly)&(latitude_max<90):
        latitude_max += 10

    if config is not None:
        parameters = config

        all_pos = []
        for l,f in zip(np.array(parameters['lat']),np.array(parameters['f'])):
            pos = SOAP_read_db(i, l, f, 0) 
            all_pos.append(pos)
        
        nb_phase = len(pos)
        lifetime_rd = parameters['tau']
        loc_rd = parameters['t_center']
        t_grow_rd = parameters['t_grow']
        phase_rd = parameters['phase']    
        nb_region = len(config)  
        
    else:
        all_pos = []
        parameters = []

        latitudes = np.arange(-latitude_max,latitude_max+1,10)
        for l in latitudes[np.argsort(abs(latitudes))[::-1]]:
            for f in fill:
                pos = SOAP_read_db(i, l, f, 0) 
                all_pos.append(pos)
                parameters.append([l,f])
        parameters=np.array(parameters)
        nb_phase = len(pos)

        rng = np.random.default_rng(seed=seed)

        mag = np.round((np.sin(2*np.pi/(pmag*365)*time-np.pi/2)+1)*4+2,0).astype('int')
        vec_loc = np.hstack([[i]*j for i,j in enumerate(mag**2)])
        vec_loc = time[vec_loc]

        lifetime_rd = rng.random(nb_region)*2*lifetime_region[1]+lifetime_region[0]-lifetime_region[1]
        t_grow_rd = growth_time*np.ones(nb_region)
        loc_rd = rng.choice(vec_loc,nb_region,replace=True)
        phase_rd = rng.choice(np.arange(nb_phase),nb_region,replace=True)

        phase_cycle = loc_rd/(pmag*365.25)

        if not butterfly:
            region_rd = rng.choice(np.arange(len(all_pos)),nb_region,replace=True)
        else:
            region_rd = (phase_cycle*(len(parameters)-2*len(fill))+len(fill)).astype('int')+(rng.random(nb_region)*len(fill)*2).astype('int')
            region_rd = region_rd%len(parameters)
            #region_rd = rng.choice(np.arange(len(all_pos)),nb_region,replace=True)

        parameters = parameters[region_rd]
        all_pos = [all_pos[r] for r in region_rd]

        parameters = pd.DataFrame(parameters,columns=['lat','f'])
        parameters['tau'] = lifetime_rd
        parameters['t_center'] = loc_rd
        parameters['t_grow'] = t_grow_rd
        parameters['phase'] = phase_rd
        parameters['phase_cycle'] = phase_cycle

    dt = prot/(nb_phase+1)
    time_grid = np.arange(0,np.max(time)+dt,dt)
    loc = myf.find_nearest(time_grid,time)[0]
    time_phase = loc%nb_phase
    time_grid = time_grid[loc]

    #time_phase = np.round(((time%prot)/prot*(nb_phase)),0).astype('int')
    #time_phase[time_phase==len(pos)] = 0

    window_rd = life_window(time,lifetime=lifetime_rd,t_center=loc_rd,t_grow=t_grow_rd)
    window_rd = np.round(100*window_rd,0)

    final_surf = [[]]*len(time)
    for c in tqdm(np.arange(nb_region)):
        p = phase_rd[c]
        w = window_rd[c]
        final = [[]]*len(time)
        region = np.roll(all_pos[c],p)
        for i3 in np.arange(len(time))[w!=0]:
            if len(region[time_phase[i3]]):
                final[i3] = np.random.choice(region[time_phase[i3]],int(w[i3]*len(region[time_phase[i3]])/100),replace=False)
        final_surf = [np.hstack([f1,f2]) for f1,f2 in zip(final_surf,final)]
    final_surf = [np.unique(f1) for f1 in final_surf]

    simu_param = {
        'time':time,
        'time_grid':time_grid,
        'nb_obs':nb_obs,
        'baseline':baseline,
        'pmag':pmag,
        'prot':prot,
        'fill':fill,
        'latitude_max':latitude_max,
        'nb_region':nb_region,
        'growth_time':growth_time,
        'lifetime_region':lifetime_region,
        }

    return final_surf, parameters, simu_param


def SOAP_statistic(final_surf,simu_par=None,nimage=512,Plot=False,nb_bins=20,flow_ref='Hathaway+15'):

    bins = np.linspace(0,1,nb_bins+1)
    bins_center = 0.5*(bins[0:-1]+bins[1:])
    mu = np.array([np.sqrt(1-(2*f.real-1)**2-(2*f.imag-1)**2) for f in final_surf])

    filling = np.array([len(f)/int(np.pi*(nimage/2)**2)*100 for f in final_surf])
    v_mean = np.array([np.nanmean(2*f.real-1) for f in final_surf])
    mu_mean = np.array([np.nanmean(f) for f in mu])
    mu_std = np.array([np.nanstd(f) for f in mu])
    mu_dist = np.array([np.histogram(f,bins=bins)[0] for f in mu])
    mu_dist = mu_dist/np.sum(mu_dist,axis=1)[:,np.newaxis]
    
    #rv = np.array([np.nansum(active_flows(mui,ref=flow_ref)*mui**2)/(np.pi*(nimage/2)**2) for mui in mu])
    rv = np.array([np.nansum(active_flows(mui,ref=flow_ref))/(np.pi*(nimage/2)**2) for mui in mu])
    #rv = rv/np.sqrt(abs(rv)/np.max(abs(rv))) #not sure why but needed to work with single spot and mu*f approx
    #rv = rv/(filling/np.nanmax(filling)) # because active flows per unit area
    rv[rv!=rv] = 0

    if simu_par is not None:
        filling = interp1d(simu_par['time_grid'], filling, kind = 'linear', bounds_error = False, fill_value = np.nan)(simu_par['time'])
        mu_mean = interp1d(simu_par['time_grid'], mu_mean, kind = 'linear', bounds_error = False, fill_value = np.nan)(simu_par['time'])
        v_mean = interp1d(simu_par['time_grid'], v_mean, kind = 'linear', bounds_error = False, fill_value = np.nan)(simu_par['time'])
        mu_std = interp1d(simu_par['time_grid'], mu_std, kind = 'linear', bounds_error = False, fill_value = np.nan)(simu_par['time'])
        rv = interp1d(simu_par['time_grid'], rv, kind = 'linear', bounds_error = False, fill_value = 'extrapolate')(simu_par['time'])
        time = simu_par['time']
    else:
        time = np.arange(0,len(final_surf))

    mu_mat = myc.table(mu_dist)
    mu_mat.fit_unique_base(np.array([bins_center**i for i in range(2)]))

    mu_gradient = mu_mat.coeff_fitted[:,1]

    if Plot:
        plt.figure(figsize=(10,8))
        plt.subplot(5,1,1)
        plt.plot(time,filling,lw=1)
        plt.ylabel(r'$f_{tot}$ [%]')
        plt.ylim(0,None)
        ax = plt.gca()
        plt.subplot(5,1,2,sharex=ax)
        plt.plot(time,mu_mean,lw=1)
        plt.ylim(0,1)
        plt.ylabel(r'<$\mu^{1}$>')
        plt.xlabel('Time')
        plt.subplot(5,1,3,sharex=ax)
        plt.plot(time,mu_std,lw=1)
        plt.ylim(0,np.sqrt(2)/2)
        plt.ylabel(r'<$\mu^{2}$>')
        plt.xlabel('Time')
        plt.subplot(5,1,4,sharex=ax)
        plt.plot(time,v_mean,lw=1)
        plt.ylabel(r'v [v sin i]')
        plt.xlabel('Time')
        plt.axhline(y=0,ls=':',color='k')
        plt.ylim(-1,1)
        plt.subplot(5,1,5,sharex=ax)
        plt.plot(time,rv,lw=1)
        plt.ylabel(r'RV [m/s]')
        plt.xlabel('Time')
        ax = plt.gca()
        ax1 = ax.twinx()
        ax1.spines['right'].set_color('gray')
        ax1.tick_params(axis='y', colors='gray')
        ax1.yaxis.label.set_color('gray')
        plt.plot(time,filling*mu_mean,lw=1,color='gray')
        plt.ylabel(r'$f_{tot} \cdot <\mu^{1}$>')
        plt.subplots_adjust(hspace=0.45,top=0.97,bottom=0.08,left=0.08)


    return filling,mu_mean,mu_std,v_mean,rv

def SOAP_plot_surface(final_surf,nimage=512,f_network=0):
    hf = nimage/2
    dstep = np.max([len(final_surf)//9,1])
    images = final_surf[::dstep][0:9]

    surfaces = []
    for i,k in enumerate(images):
        surface = np.ones((nimage,nimage))
        surface[(k.imag*nimage).astype('int'),(k.real*nimage).astype('int')] = 0
        if f_network:
            n = int(f_network*np.pi*(nimage/2)**2)
            network = np.random.rand(n,2)
            network = (1+0j)*network[:,0]+(0+1j)*network[:,1]
            network = network[np.abs(network-(0.5+0.5j))<0.5]
            surface[(network.imag*nimage).astype('int'),(network.real*nimage).astype('int')] = 0
        surface = np.transpose(np.array([surface]*4),(1,2,0))
        surface[:,:,-1] = 1-surface[:,:,-1]
        surfaces.append(surface)
    return surfaces



def SOAP_plot(final_surf, nimage=512, simu_par=None, dstep=6, f_tot=None, inclination=None, mosaic=False, nb_phase=1, f_network = 0):

    hf = nimage/2

    plt.figure(figsize=(5,8))

    plt.axes([0.13,0.44,0.70,0.50])
    myf.only_axis()
    if inclination is not None:
        plt.title(r'$i=%.0f^{\circ}$'%(inclination),fontsize=15)

    if mosaic:
        dstep = np.max([len(final_surf)//9,1])
        images = final_surf[::dstep][0:9]
    else:
        images = final_surf[::dstep]
        f_network=0
    

    for i,k in enumerate(images):
        if mosaic:
            dx = 0.70/3
            dy = 0.50/3
            plt.axes([0.13+dx*(i%3),0.94-dy*(i//3+1),dx,dy])
            myf.only_axis()
            #if i:
                #plt.imshow(surface,aspect='auto',cmap='Greys',origin='lower',alpha=0.2)
        surface = np.ones((nimage,nimage))
        surface[(k.imag*nimage).astype('int'),(k.real*nimage).astype('int')] = 0
        alpha = 1
        if not mosaic:
            alpha = 0.2+0.8*i/len(final_surf)*dstep
        if f_network:
            n = int(f_network*np.pi*(nimage/2)**2)
            network = np.random.rand(n,2)
            network = (1+0j)*network[:,0]+(0+1j)*network[:,1]
            network = network[np.abs(network-(0.5+0.5j))<0.5]
            surface[(network.imag*nimage).astype('int'),(network.real*nimage).astype('int')] = 0
        surface = np.transpose(np.array([surface]*4),(1,2,0))
        surface[:,:,-1] = 1-surface[:,:,-1]

        plt.imshow(surface,aspect='auto',cmap='Greys',origin='lower',alpha=alpha)
    
        plt.plot((0.5*np.sin(np.linspace(0,2*np.pi))+0.5)*nimage,(0.5*np.cos(np.linspace(0,2*np.pi))+0.5)*nimage,color='k')    
        if inclination is not None:
            ang = inclination*np.pi/180
            plt.scatter(hf,hf+hf*np.sin(ang),color='k',s=10,marker='x')
            plt.plot(np.arange(0,nimage),hf-hf*np.cos(ang)*np.sqrt(1-((np.arange(0,nimage)-hf)/hf)**2),ls='-.',alpha=0.2,color='k')
        plt.xlim(-0.1*nimage,1.1*nimage)
        plt.ylim(-0.1*nimage,1.1*nimage)

    filling,mu_mean,mu_std,v_mean,rv = SOAP_statistic(final_surf,nimage=nimage,simu_par=simu_par)

    phase_plot = np.arange(len(final_surf)*nb_phase)/len(final_surf)

    f_plot = np.hstack([filling]*nb_phase)
    mumean_plot = np.hstack([mu_mean]*nb_phase)
    mustd_plot = np.hstack([mu_std]*nb_phase)

    if f_tot is not None:
        f_tot = np.min([100,f_tot*1.1])

    plt.axes([0.13,0.32,0.70,0.12])
    plt.plot(phase_plot,f_plot,color='C0')
    plt.ylim(0,f_tot)
    plt.ylabel(r'$f_{tot}$ [%]',fontsize=15)
    plt.tick_params(labelbottom=False)
    ax = plt.gca()
    ax.spines['left'].set_color('C0')
    ax.tick_params(axis='y', colors='C0')
    ax.yaxis.label.set_color('C0')
    for i in np.arange(nb_phase):
        plt.axvline(x=i,color='k',ls='-.',alpha=0.4)
    
    plt.axes([0.13,0.20,0.70,0.12],sharex=ax)
    plt.plot(phase_plot,f_plot,color='C0',alpha=0.3)
    plt.ylim(0,f_tot)
    plt.xlabel('Phase',fontsize=15)
    plt.tick_params(labelbottom=False,labelleft=False)
    ax = plt.gca()
    ax.spines['left'].set_color('C0')
    ax.tick_params(axis='y', colors='C0')
    ax.yaxis.label.set_color('C0')
    ax1 = ax.twinx()
    plt.plot(phase_plot,mumean_plot,color='C1')
    plt.ylim(0,1)
    plt.xlim(0,nb_phase)
    for i in np.arange(nb_phase):
        plt.axvline(x=i,color='k',ls='-.',alpha=0.4)
    plt.ylabel(r'$<\mu^{1}>$',fontsize=15)
    ax1.spines['right'].set_color('C1')
    ax1.tick_params(axis='y', colors='C1')
    ax1.yaxis.label.set_color('C1')

    plt.axes([0.13,0.08,0.70,0.12],sharex=ax)
    plt.tick_params(labelleft=False)
    plt.plot(phase_plot,f_plot,color='C0',alpha=0.3)
    plt.ylim(0,f_tot)
    plt.xlabel('Phase',fontsize=15)
    ax = plt.gca()
    ax.spines['left'].set_color('C0')
    ax.tick_params(axis='y', colors='C0')
    ax.yaxis.label.set_color('C0')
    ax1 = ax.twinx()
    plt.plot(phase_plot,mustd_plot,color='C2')
    plt.ylim(0,np.sqrt(2)/2)
    plt.xlim(0,nb_phase)
    for i in np.arange(nb_phase):
        plt.axvline(x=i,color='k',ls='-.',alpha=0.4)
    plt.axhline(y=0,ls=':',alpha=0.8,color='C2')
    plt.ylabel(r'$<\mu^{2}>$',fontsize=15)
    ax1.spines['right'].set_color('C2')
    ax1.tick_params(axis='y', colors='C2')
    ax1.yaxis.label.set_color('C2')

def SOAP_film(final_surf,nimage=512,nb_phase=1):
    filling = np.array([len(f)/int(np.pi*nimage**2)*100 for f in final_surf])
    filling_mean = np.array([np.nanmean(np.sqrt(1-(2*f.real-1)**2-(2*f.imag-1)**2)) for f in final_surf])

    phase_plot = np.arange(len(final_surf)*nb_phase)/len(final_surf)
    f_plot = np.hstack([filling]*nb_phase)
    fmean_plot = np.hstack([filling_mean]*nb_phase)

    plt.axes([0.13,0.2,0.73,0.1])
    plt.plot(phase_plot,f_plot,color='C0')
    if f_tot is not None:
        plt.ylim(0,np.min([100,f_tot]))
    else:
        plt.ylim(0,None)
    plt.ylabel(r'$f_{tot}$ [%]',fontsize=15)
    plt.tick_params(labelbottom=False)
    ax = plt.gca()
    ax.spines['left'].set_color('C0')
    ax.tick_params(axis='y', colors='C0')
    ax.yaxis.label.set_color('C0')

    plt.axes([0.13,0.1,0.73,0.1],sharex=ax)
    ax = plt.gca()
    plt.tick_params(labelleft=False)
    plt.xlabel('Phase',fontsize=15)
    ax1 = ax.twinx()
    plt.plot(phase_plot,fmean_plot,color='C1')
    plt.ylim(0,1)
    plt.xlim(0,nb_phase)
    for i in np.arange(nb_phase):
        plt.axvline(x=i,color='k',ls=':')
    plt.ylabel(r'$<\mu>$',fontsize=15)
    ax1.spines['right'].set_color('C1')
    ax1.tick_params(axis='y', colors='C1')
    ax1.yaxis.label.set_color('C1')

def tilt_coordinate(tilt, tilty=0, tiltz=0, long=None, lat=None, Plot=False, cmap_var='lat', visible_hemisphere=True):
    cf=np.pi/180

    tilt=tilt%180    #put the branching point in 0 (-85° = 95° NP not visible)
    tilt=tilt-90
    
    if lat is None:
        lat = np.arange(-90,91,1)
    else:
        if type(lat)==int:
            lat = np.arange(-90,91,lat)   
    
    if long is None:
        long = np.arange(0,360,1)
    else:
        if type(long)==int:
            long = np.arange(0,360,long)
        
    lat,long = np.meshgrid(lat.astype('float'),long.astype('float'))
    lat = np.ravel(lat) ; long = np.ravel(long)
    
    pos = np.array([np.cos(lat*cf)*np.cos(long*cf),np.cos(lat*cf)*np.sin(long*cf),np.sin(lat*cf)*np.ones(len(long))]).T 
    dpos = rotation(pos,tiltx=0,tilty=1,tiltz=0)

    vrad = (pos - dpos)/0.017452 #to obtain 1kms unit for a vsini=0 and 1degree dangle
    
    pos_tilted = rotation(pos,tiltx=tilt,tilty=tilty,tiltz=tiltz)
    vrad = rotation(vrad,tiltx=tilt,tilty=tilty,tiltz=tiltz)[:,0]
    
    vis_hemi_tilted = pos_tilted[:,0]>0
    
    long=(long+180)%360 #to define the branching point on the non visible hemisphere
    
    pos_tilted = np.roll(pos_tilted,-1,axis=1) #to get an x,y,z classical image
    
    if Plot:
        plt.figure()
        if cmap_var=='vrad':
            plt.scatter(pos_tilted[vis_hemi_tilted,0],pos_tilted[vis_hemi_tilted,1],c=vrad[vis_hemi_tilted],vmin=-1,vmax=1,cmap='seismic')
            plt.colorbar()
        elif cmap_var=='long':
            plt.scatter(pos_tilted[vis_hemi_tilted,0],pos_tilted[vis_hemi_tilted,1],c=long[vis_hemi_tilted],cmap='brg')            
        else:
            plt.scatter(pos_tilted[vis_hemi_tilted,0],pos_tilted[vis_hemi_tilted,1],c=lat[vis_hemi_tilted],cmap='brg') 
        poles = abs(lat[vis_hemi_tilted])==90
        if sum(poles):
            plt.scatter(pos_tilted[vis_hemi_tilted,0][poles][0],pos_tilted[vis_hemi_tilted,1][poles][0],color='k',s=5,marker='o')
            plt.scatter(pos_tilted[vis_hemi_tilted,0][poles][-1],pos_tilted[vis_hemi_tilted,1][poles][-1],color='k',s=5,marker='o')
        plt.axis('equal')
    
    if visible_hemisphere:
        return lat[vis_hemi_tilted], long[vis_hemi_tilted], pos_tilted[vis_hemi_tilted], vrad[vis_hemi_tilted]
    else:
        lat[vis_hemi_tilted] = np.nan
        long[vis_hemi_tilted] = np.nan
        pos_tilted[vis_hemi_tilted] = np.nan
        vrad[vis_hemi_tilted] = np.nan
        return lat, long, pos_tilted, vrad

def lat_circle(tilt, lat, long=np.arange(0,360,5), tilty=0, tiltz=0, Plot=False, visible_hemisphere=True, sun_image=[0,0.8,1.5,True,True]):
    lat, long, pos, v_flux = tilt_coordinate(tilt,lat=np.array([lat]),long = long, tilty=tilty, tiltz=tiltz, visible_hemisphere=visible_hemisphere)
    
    mu_region = np.sqrt(1-pos[:,0]**2-pos[:,1]**2)
    v_conv = mu_region
    
    #v_flux = np.sin(tilt*np.pi/180)*vrad
    
    if Plot:
        radius=1
        offset=0
        if sun_image[0]:
            p=sun_image
            plot_sun_image(tresh=p[1],Teff=p[0],power_law=p[2],crop_corona=p[3],limb=p[4])
            radius = radius_sun_image_ref
            offset = ref_sun_dim
        plt.plot(radius*np.sin(np.linspace(0,2*np.pi,100))+offset,radius*np.cos(np.linspace(0,2*np.pi,100))+offset,color='k')
        plt.scatter(radius*pos[:,0]+offset,radius*pos[:,1]+offset,c=v_flux,cmap='seismic',vmin=-1,vmax=1,s=v_conv*70,ec='k',lw=0.5)
        plt.axis('equal')        
    return lat, long, pos, v_flux, v_conv, mu_region

def carrington_ref(lat,long,time,time_ref=55000):
    lat = np.array(lat)
    long = np.array(long)
    time = np.array(time)
    time-=time_ref

    #rot_period = sun_rotation(lat,synodic=True)
    rot_period = sun_carrington
    deg_per_day = 360/rot_period
    long_carrington = (long-deg_per_day*time)%360
    return long_carrington

def active_region_RV(tilt, lat, fill_f=0.01, sp='G2', v_eq=2, v_cb=0.300, teff=5775):
    lcb_law = lcb(sp=sp)
    
    lat, long, pos, v_flux, v_conv, mu_region = lat_circle(tilt, lat, Plot=False,long=np.arange(-180,180,5))
    
    lcb_law.interpolate(new_grid=mu_region,replace=False)
    lcb_region = lcb_law.y_interp
    ct_region1 =  (teff + dteff_plage_mu(mu_region))**4 / (teff**4)
    ct_region2 =  (teff + dteff_spot_mu(mu_region))**4 / (teff**4)        
    
    v_flux*=v_eq
    v_conv*=v_cb
    
    rv_conv = v_conv * mu_region * fill_f * lcb_region
    rv_flux_plage = v_flux * np.sign(ct_region1-1) * mu_region * fill_f * (1-ct_region1) * lcb_region 
    rv_flux_spot = v_flux * np.sign(ct_region2-1) * mu_region * fill_f * (1-ct_region2) * lcb_region
    
    rv_conv*=1000
    rv_flux_spot*=1000
    rv_flux_plage*=1000
    
    plt.figure()
    plt.subplot(2,2,1)
    plt.plot(long,rv_conv)
    plt.subplot(2,2,2)
    plt.title('Plage')
    plt.plot(long,rv_flux_plage)    
    plt.subplot(2,2,3)
    plt.plot(long,rv_conv)
    plt.subplot(2,2,4)
    plt.title('Spot')
    plt.plot(long,rv_flux_spot) 

def create_database_ISS(filt, dlambda=0.005,debug=None):
    files = np.sort(glob.glob(directory+'/'+filt+'/spec/*.fts'))
    
    if filt=='ISS_CaIIH':
        wmin = 3966.17
        wmax = 3970.02
        wave_center,window,dust,dust,dust = myv.Ca2H
        line = 'H'
        flux_min_bg = 0.1
    elif filt=='ISS_CaIIK':
        wmin = 3931.20
        wmax = 3936.13
        wave_center,window,dust,dust,dust = myv.Ca2K
        line = 'K'
        flux_min_bg = 0.1

    line_name = filt.split('_')[1]

    kw_kept = [
        'DATE-AVG',
        'EPH_B0','EPH_L0','EPH_RA','EPH_DEC','EPH_ALT',
        '%s3V'%(line),'%s3E'%(line),
        'LAMBDA%sV'%(line),'LAMBDA%sE'%(line),
        'EMI1V','EMI1E',
        'EMIHV','EMIHE']

    kw_new = [
        'EPH_B0','EPH_L0','EPH_RA','EPH_DEC','EPH_ALT',
        '%s3'%(line),'%s3_std'%(line),
        'LAMBDA%s'%(line),'LAMBDA%s_std'%(line),
        '%sEMI1'%(line),'%sEMI1_std'%(line),
        '%sEMIH'%(line),'%sEMIH_std'%(line)]

    table_summary = []
    all_spectra = [] 
    all_spectra_std = [] 
    for f in tqdm(files):
        file_read = fits.open(f)
        header = file_read[0].header
        data = file_read[0].data
        infos = [header[kw] for kw in kw_kept]
        time_conv = myf.conv_time([infos[0]])
        jdb = time_conv[0]
        ut = time_conv[2][0:10]
        table_summary.append(list(jdb)+list(ut)+infos[1:])
        spec = myc.tableXY(data[0]*10,data[1],data[2])
        spec.interpolate(new_grid=np.arange(wmin,wmax,dlambda),method='linear',fill_value='nan')
        all_spectra.append(spec.y)
        all_spectra_std.append(spec.yerr)            
    all_spectra = np.array(all_spectra)
    all_spectra_std = np.array(all_spectra_std)
    table_summary = pd.DataFrame(table_summary,columns=['jdb','UT']+kw_new)
    wave = spec.x
    jdb = np.array(table_summary.jdb)

    table_sdo = pd.read_csv(directory+'/SDO_AI1700/database_filled.csv',index_col=0)
    table_sdo = table_sdo[np.array(table_sdo['jdb'])>55421].reset_index(drop=True)
    
    match = myf.match_nearest(table_sdo['jdb'],table_summary['jdb'])
    i1 = match[:,0].astype('int')
    i2 = match[:,1].astype('int')

    idx_center = myf.find_nearest(wave,wave_center)[0][0]
    s1 = (table_sdo['plage_fill']+table_sdo['spot_fill'])[i1]
    s2 = all_spectra[i1][:,idx_center]
    s1 = myf.transform_min_max(s1)
    s2 = myf.transform_min_max(s2)
    ref_quiet = np.argsort(s1*s2)[0:int(len(all_spectra)/40)]

    med_spec = np.nanmedian(all_spectra[ref_quiet],axis=0)

    order = np.argsort(np.array(table_summary['jdb']))
    all_spectra = all_spectra[order]
    all_spectra_std = all_spectra_std[order]
    table_summary = table_summary.sort_values(by='jdb')

    i1 = myf.find_nearest(wave,wave_center-window)[0][0]
    i2 = myf.find_nearest(wave,wave_center+window)[0][0]

    all_spectra_res = all_spectra - med_spec
    all_spectra_res2 =  all_spectra_res.copy()
    all_spectra_res2_std =  0*all_spectra_res2.copy()

    #correction of the background scatter line by parabola fit 
    coeff = np.zeros((len(all_spectra_res),3))
    coeff_std = np.zeros((len(all_spectra_res),3))
    rms = np.zeros(len(all_spectra_res))

    if debug is None:
        all_indices = np.arange(len(all_spectra_res))
    else:
        all_indices = [debug]

    for i in tqdm(all_indices):
        s = all_spectra_res[i]
        calib = myc.tableXY(med_spec,s)
        calib.clip(min=[flux_min_bg,None])
        calib.rm_outliers(m=2,kind='sigma')
        calib.yerr = calib.yerr*np.sqrt(calib.x/calib.x[0])
        calib.fit_poly(Draw=False)
        curve = np.polyval(calib.poly_coefficient,calib.x)
        mask_out = myf.rm_outliers(calib.y-curve,m=2,kind='inter')[0]
        calib.masked(mask_out)

        xmean = np.mean(calib.x)
        ymean = np.mean(calib.y)

        calib.x-=xmean
        calib.y-=ymean

        calib.fit_poly(Draw=False)
        p = calib.poly_coefficient
        p_std = calib.err
        curve = np.polyval(p,calib.x)
        rms[i] = np.std(calib.y-curve)
        model = np.polyval(p,med_spec-xmean)+ymean
        all_spectra_res2[i] = s - model
        coeff[i] = p
        coeff_std[i] = p_std

        med_spec2 = med_spec-xmean
        curve = (med_spec2**2)*(p[0]+np.random.randn(1000)*p_std[0])[:,np.newaxis] + med_spec2*(p[1]+np.random.randn(1000)*p_std[1])[:,np.newaxis] + (p[2]+np.random.randn(1000)*p_std[2])[:,np.newaxis] 
        all_spectra_res2_std[i] = np.std(curve,axis=0)

        if debug is not None:
            plt.figure()
            print(rms[i])
            plt.subplot(2,1,1)
            plt.tick_params(top=True,direction='in',labelbottom=False)
            plt.scatter(med_spec,s,color='gray')
            plt.plot(med_spec,model,color='r',zorder=1000)
            plt.plot(med_spec,curve.T+ymean,alpha=0.01,color='k')
            plt.axvline(x=flux_min_bg,color='k',ls=':')
            plt.xlabel(r'$I_{ref}(\lambda)$',fontsize=14)
            plt.ylabel(r'$I_{obs}(\lambda) - I_{ref}(\lambda)$',fontsize=14)
            plt.subplot(2,1,2)
            plt.tick_params(top=True,direction='in')
            plt.axhline(y=0,color='r')
            plt.axvline(x=flux_min_bg,color='k',ls=':')
            plt.scatter(med_spec,s-model,color='gray')
            plt.xlabel(r'$I_{ref}(\lambda)$',fontsize=14)
            plt.ylabel(r'$I_{obs}(\lambda) - I_{ref}(\lambda)$',fontsize=14)
            plt.subplots_adjust(left=0.15,hspace=0,top=0.95,right=0.97)
            plt.savefig('/Users/cretignier/Documents/Sun_fits/ISS_CaIIK/correction.pdf')
            pouet

    coeff = np.array(coeff)
    coeff_std = np.array(coeff_std)

    mask = abs(all_spectra_res2/myf.mad(all_spectra_res2,axis=0))

    all_spectra_res2[mask>4] = np.nan
    for i in tqdm(np.arange(len(all_spectra_res))):
        s = all_spectra_res2[i]
        calib = myc.tableXY(wave,s)
        calib.supress_nan()
        calib.interpolate(new_grid=wave,method='linear')
        all_spectra_res2[i] = calib.y

    mask = abs(all_spectra_res2/myf.mad(all_spectra_res2,axis=0))
    all_spectra_res2[mask>4] = 0

    all_spectra_corrected = all_spectra_res2 + med_spec

    all_spectra_std = np.hstack([all_spectra_res2[:,0:i1],all_spectra_res2[:,i2:]])
    all_spectra_std[all_spectra_std==0] = np.nan
    all_spectra_std = myf.mad(all_spectra_std,axis=1)
    all_spectra_res2_std/=np.min(all_spectra_res2_std,axis=1)[:,np.newaxis]
    all_spectra_res2_std*=all_spectra_std[:,np.newaxis]

    all_spectra_std = (all_spectra_std*np.ones(np.shape(all_spectra_corrected)[1])[:,np.newaxis]).T


    match = myf.find_nearest(np.array(table_sdo['jdb']),np.array(table_summary['jdb']))[0]
    filling = np.array(table_sdo['plage_fill'])[match]
    
    i1 = myf.find_nearest(wave,wave_center-window)[0][0]
    i2 = myf.find_nearest(wave,wave_center+window)[0][0]

    proxy = np.nansum(all_spectra[:,i1:i2],axis=1)
    new_proxy = np.nansum(all_spectra_corrected[:,i1:i2],axis=1)
    new_proxy_std = np.sqrt(np.nansum(all_spectra_res2_std[:,i1:i2]**2,axis=1))
    new_proxy_std = new_proxy_std*4000/300000/np.diff(wave)[0]

    vec1p = myc.tableXY(table_sdo['jdb'],table_sdo['plage_fill']) ; vec1p.null()
    vec1s = myc.tableXY(table_sdo['jdb'],table_sdo['spot_fill']) ; vec1s.null()
    vec1 = myc.tableXY(table_sdo['jdb'],table_sdo['plage_fill']+0*table_sdo['spot_fill']) ; vec1.null()

    vec2 = myc.tableXY(np.array(table_summary['jdb']),proxy,new_proxy_std)
    vec3 = myc.tableXY(np.array(table_summary['jdb']),new_proxy,new_proxy_std)

    match2 = myf.match_nearest(vec1.x,vec2.x)
    j1 = match2[:,0].astype('int')
    j2 = match2[:,1].astype('int')


    calib = myc.tableXY(vec3.y[j2],vec1p.y[j1])
    calib.fit_line(offset=True,recenter=False)

    vec2.y*=calib.lin_slope_w
    vec2.y+=calib.lin_intercept_w
    vec3.y*=calib.lin_slope_w
    vec3.y+=calib.lin_intercept_w
    vec2.yerr*=calib.lin_slope_w
    vec3.yerr*=calib.lin_slope_w


    #crop
    ic = myf.find_nearest(wave,wave_center)[0][0]
    wind = np.min([abs(len(wave)-ic),ic])-1
    mask = abs(np.arange(len(wave))-ic)<wind

    all_spectra_corrected = all_spectra_corrected[:,mask]
    all_spectra_std = all_spectra_std[:,mask]
    all_spectra = all_spectra[:,mask]
    med_spec = med_spec[mask]
    wave = wave[mask]

    plt.figure(figsize=(18,8))
    plt.subplot(1,2,1) ; plt.title('Raw spectra',fontsize=14)
    t = myc.table(all_spectra-med_spec)
    t.plot(x=wave,color=filling,new=False,alpha=0.1)
    plt.xlabel(r'Wavelength $\lambda$ [$\AA$]',fontsize=14)
    plt.ylabel(r'$Flux - Flux_{quiet}$',fontsize=14)
    ax = plt.gca()
    plt.subplot(1,2,2,sharex=ax,sharey=ax) ; plt.title('Spectra corrected',fontsize=14)
    t = myc.table(all_spectra_corrected-med_spec)
    t.plot(x=wave,color=filling,new=False,alpha=0.1)
    plt.xlabel(r'Wavelength $\lambda$ [$\AA$]',fontsize=14)
    plt.ylabel(r'$Flux - Flux_{quiet}$',fontsize=14)
    plt.xlim(np.min(wave),np.max(wave))
    plt.subplots_adjust(left=0.07,right=0.97,top=0.96,bottom=0.12)
    plt.savefig(directory+'/'+filt+'/Comparison_spectra.png')
    
    times = np.hstack([np.array(table_sdo['jdb']),np.array(table_summary['jdb'])])

    plt.figure(figsize=(20,8))
    plt.subplot(3,1,3)
    #plt.plot(vec1s.x,vec1s.y,color='b',lw=1,label='spot')
    #plt.plot(vec1p.x,vec1p.y,color='r',lw=1,label='plage')
    plt.plot(vec1.x,vec1.y,color='k',lw=1)
    #plt.legend()
    plt.ylabel(r'$f_{plage}$ SDO [%]',fontsize=16)
    plt.xlabel('Jdb - 2,400,000 [days]',fontsize=16)
    ax = plt.gca()
    plt.subplot(3,1,1,sharex=ax,sharey=ax)
    plt.plot(vec2.x,vec2.y,color='k',lw=1)
    plt.ylabel(r'$S_{index}$ ISS',fontsize=16)
    plt.subplot(3,1,2,sharex=ax,sharey=ax)
    plt.plot(vec3.x,vec3.y,color='k',lw=1)
    plt.ylabel(r'$S_{index}$ ISS corrected',fontsize=16)
    plt.xlim(np.min(times),np.max(vec3.x))
    plt.ylim(-1,None)
    plt.subplots_adjust(left=0.07,right=0.97,top=0.96,bottom=0.12)
    plt.savefig(directory+'/'+filt+'/Comparison_S_index.pdf')

    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)
    calib = myc.tableXY(vec1.y[j1],vec2.y[j2])
    plt.scatter(calib.x,calib.y,c=vec1.x[j1],cmap='brg',alpha=0.2)
    ax = plt.colorbar(pad=0)
    ax.ax.set_ylabel('jdb - 2,400,000')
    calib.fit_line(offset=True,recenter=False,info_printed=['r'],Draw=True)
    plt.legend()
    plt.xlabel(r'$f_{plage}$ SDO',fontsize=14)
    plt.ylabel(r'$S_{index}$ ISS',fontsize=14)
    plt.subplot(1,2,2)
    calib = myc.tableXY(vec1.y[j1],vec3.y[j2])
    plt.scatter(calib.x,calib.y,c=vec1.x[j1],cmap='brg',alpha=0.2)
    ax = plt.colorbar(pad=0)
    ax.ax.set_ylabel('jdb - 2,400,000')
    calib.fit_line(offset=True,recenter=False,info_printed=['r'],Draw=True)
    plt.legend()
    plt.ylabel(r'$S_{index}$ ISS corrected',fontsize=14)
    plt.xlabel(r'$f_{plage}$ SDO',fontsize=14)
    plt.subplots_adjust(left=0.07,right=0.97,top=0.96,bottom=0.12)
    plt.savefig(directory+'/'+filt+'/Correlation_plage_filling.png')

    table_summary.to_csv(directory+'/'+filt+'/database_%s.csv'%(filt))

    dico = {
        'wave':wave,
        'reference_spectrum':med_spec,
        'spectra_raw':all_spectra,
        'spectra':all_spectra_corrected,
        'spectra_std':all_spectra_std}
    


    pickle.dump(dico,open(directory+'/'+filt+'/%s_spectra.p'%(filt),'wb'))

    calib = myc.tableXY(vec1.y[j1],vec2.y[j2])


def read_data(file,instrument,filter):
    if instrument=='SDO':
        return plt.imread(file), None
    elif instrument=='MEUDON':
        data = fits.open(file)[0].data
        header = fits.open(file)[0].header
        wave = header['WAVELNTH'] + (np.arange(len(data))-len(data)/2)*header['CDELT3']
        data = data.transpose(1,2,0)[::-1,:,:] #put the wavelength on the third axis as rgb images
        return data, wave

def preprocess_meudon():
    name = {'Ha':'ha','CaIIK':'Cak','CaIIH':'Cah'}
    for filt in ['Ha','CaIIH','CaIIK']:
        root = directory+'/MEUDON_'+filt+'/datacubes/'
        files = np.sort(glob.glob(root+'*'))
        for f in files:
            if (os.path.isfile(f))&(f[-4:]!='fits'):
                file_fits = fits.open(f)
                date = file_fits[0].header['DATE_OBS']
                date_fmt = date.replace(':','-').replace('-','').replace('T','_')[0:15]
                new_name = 'spectro_obspm_fullprofile_'+name[filt]+'_3D_'+date_fmt+'.fits'
                if os.path.exists(root+new_name):
                    os.system('rm '+root+new_name)
                file_fits.writeto(root+new_name)
                print('\n [INFO] file %s created'%(new_name))
                os.system('rm '+f)


def create_database_filter(filt, size=512, max_gap=0.9, check_goodness=True):
    
    config = filter_config(filt)
    type_data = config['type_data']
    ext = config['ext']

    instrument = filt.split('_')[0]
    filter = filt.split('_')[1].split('-')[0]

    files = np.sort(glob.glob(directory+'/'+filt+'/'+type_data+'/*.'+ext))

    try:
        db = pd.read_csv(directory+'/'+filt+'/database.csv',index_col=0)
        files = np.setdiff1d(files, np.array(db['name']))
        print(' [INFO] %.0f new files found'%(len(files)))
        old_db_found=True
    except:
        old_db_found=False

    if len(files):
        myf.touch_dir(directory+'/'+filt+'/'+type_data+'/excluded')
        
        mask_size = []
        for f in tqdm(files):
            file_read, wave_read = read_data(f,instrument,filter)
            if np.shape(np.mean(file_read,axis=2))[0]!=size:
                mask_size.append(False)
            else:
                mask_size.append(True)
        mask_size = np.array(mask_size)

        print('\n [INFO] Following files have not the good size : \n\n',files[~mask_size])
        for f in files[~mask_size]:
            os.system('mv '+f+' '+directory+'/'+filt+'/'+type_data+'/excluded')
        
        files = files[mask_size]

        ut_times = []
        for f in files:
            if instrument=='SDO':
                f = f.split('/')[-1][0:-4]
                ut_times.append(f[0:4]+'-'+f[4:6]+'-'+f[6:8]+'T'+f[9:11]+':'+f[11:13]+':'+f[13:15])
            elif instrument=='MEUDON':
                file_fits = fits.open(f)
                ut_times.append(file_fits[0].header['DATE_OBS'])

        ut_times = np.array(ut_times)
        jdb, deci, ut = myf.conv_time(ut_times)
        
        new_db = pd.DataFrame(np.array([ut,deci,jdb,files]).T,columns=['UT','decimal','jdb','name'])

        if check_goodness:
            std = []
            for i in tqdm(np.arange(len(files)-1)):
                f1 = files[i]
                f2 = files[i+1]

                im1,w1 = read_data(f1,instrument,filter)
                im2,w2 = read_data(f2,instrument,filter)
                
                a = np.mean(im1,axis=2)
                b = np.mean(im2,axis=2)
                if np.shape(a)[0]!=size:
                    a = np.zeros((size,size))
                if np.shape(b)[0]!=size:
                    b = np.zeros((size,size))
                diff = a-b
                diff[diff==0] = np.nan
                std.append(np.nanstd(diff))
            
            std = np.array(std)
            std = np.hstack([std[0],std])
            
            std2 = myc.tableXY(np.arange(len(std)),std)
            std2.y -= std2.rolling_quantile(25,quantile=0.5)
            q3 = std2.rolling_quantile(25,quantile=0.75)
            q1 = std2.rolling_quantile(25,quantile=0.25)
            sup = q3+(q3-q1)*2
            
            mask = std2.y>sup
            
            val,borders = myf.clustering(mask,0.5,0.5)
            val = np.array([np.product(v) for v in val])
            borders = borders[val==1]
            borders[:,1]-=1
            mask = myf.flat_clustering(len(files)-1,borders)==1
            mask = np.hstack([mask,False])
            mask_excluded = files[mask]
            print('\n [INFO] Following files excluded : \n\n',mask_excluded)
            for f in mask_excluded:
                os.system('mv '+f+' '+directory+'/'+filt+'/'+type_data+'/excluded')
        
            new_db = new_db[~mask].reset_index(drop=True)

        if old_db_found:
            new_db = pd.concat([db,new_db])

        new_db['jdb'] = new_db['jdb'].astype('float')
        new_db['decimal'] = new_db['decimal'].astype('float')
        new_db = new_db.sort_values(by='jdb').reset_index(drop=True)
        new_db.to_csv(directory+'/'+filt+'/database.csv')

        vec_time = np.arange(np.round(float(np.min(new_db.jdb)),0),np.round(float(np.max(new_db.jdb)),0)+1)
        nearest = myf.find_nearest(np.array(new_db.jdb).astype('float'),vec_time)
        mask = (nearest[-1]>max_gap)
        print('\n [INFO] There are gaps larger than %.1f days :\n\n'%(max_gap), myf.conv_time(vec_time[mask])[-1])



def long_left(times):
    slope = -360/sun_carrington
    offset = 180 - slope*borders_long[0]
    long_left = (offset+slope*times)%360
    return long_left

def long_right(times):
    slope = -360/sun_carrington
    offset = 180 - slope*borders_long[1]
    long_right = (offset+slope*times)%360
    return long_right
            
def match_crop(image,diff_size):
    half_size = int(diff_size/2)
    if diff_size>0:
        image = image[half_size:-half_size,half_size:-half_size]
        return image
    elif diff_size<0:
        vx = image[0]*0
        vx = np.array([vx]*half_size)
        image = np.concatenate((vx,image,vx),axis=0)
        vy = image[:,0]*0
        vy = np.array([vy]*half_size).transpose(1,0,2)
        image = np.concatenate((vy,image,vy),axis=1)
        return image
    else:
        return image



# =============================================================================
# SIT CLASS
# =============================================================================

class sun_images_timeseries():        
    def __init__(self, times, dt=1, filt='SDO_AI1700', check_database=True):            
        
        self.directory = directory+'/'
        self.path = directory+'/'+filt
        self.cmap = 'plasma'
        self.times = get_times(times,dt=dt)
        self.filter = filt
        self.instrument = filt.split('_')[0]
        self.filter_config = filter_config(filt)
        self.master_flat = 1    
        self.master_ref = None   
        self.sun_rot = sun_carrington
        self.verbose = False
        self.grid_v = np.linspace(-2,2,9) 
        self.grid_mu = np.linspace(0,1,6)

        col = ['f','x_mean','y_mean','f_norm','x_norm','y_norm','mu_mean','mu_std_sup','mu_std_inf','z_mean','lat','long','v_mean','w_mean']
        self.empty_table = pd.DataFrame(np.zeros((1,len(col)))*np.nan,columns=col)

        database = pd.read_csv(self.path+'/database.csv',index_col=0)
        match = myf.match_nearest(np.array(database['jdb']),self.times,random=False)
        #match = np.array([m for m in match]).T #if find_nearest is used

        loc = match[:,0].astype('int')
        loc = loc[abs(match[:,-1])<dt]

        database = database[['UT','jdb','name']]
        database['radii'] = 0
        database['sizes'] = 0
        database['center_x'] = 0
        database['center_y'] = 0
        database['center_wave'] = 0
        database['nb_pixels'] = 0
        database['bolometric'] = 0.0
        database['already_processed'] = 0

        db = database.loc[loc].reset_index(drop=True)

        if check_database:
            if os.path.exists(self.path+'/database_filled.csv'):
                db_filled = pd.read_csv(self.path+'/database_filled.csv',index_col=0)
                print('\n [INFO] Pre-existing database found with %.0f frames'%(len(db_filled)))
                obs_missing = np.in1d(np.array(db_filled['name']),np.array(db['name'])) 
                db_filled = db_filled[obs_missing]
                print('\n [INFO] Pre-existing database cleaned of %.0f frames'%(sum(~obs_missing)))
                mapping = []
                cumsum = np.cumsum(obs_missing.astype('int'))
                for i in np.arange(len(obs_missing)):
                    if obs_missing[i]:
                        mapping.append([i,cumsum[i]-1])
                    else:
                        mapping.append([i,np.nan])
                mapping = np.array(mapping)

                not_reduced = ~np.in1d(np.array(db['name']),np.array(db_filled['name']))
                if sum(not_reduced):
                    print('\n [INFO] %.0f frames detected as unprocessed'%(sum(not_reduced)))
                    missing = db[not_reduced].copy()
                    for kw in np.setdiff1d(db_filled.keys(),db.keys()):
                        missing[kw] = 0
                    new_time_index = np.arange(len(not_reduced))[~not_reduced]
                    mapping2 = np.hstack([mapping,np.nan*np.ones(len(mapping))[:,np.newaxis]])
                    for i in np.arange(len(new_time_index)):
                        mapping2[np.where(mapping2[:,1]==i)[0][0],2] = new_time_index[i]
                    mapping = mapping2.copy()
                
                    db = pd.concat([db_filled,missing])
                else:
                    mapping = np.hstack([mapping,mapping[:,1][:,np.newaxis]])
                    db = db_filled.copy()
            
            if os.path.exists(self.path+'/database_active_regions.p'):
                db_region = pd.read_pickle(self.path+'/database_active_regions.p')
                
                self.plage_all = db_region['plage'].copy()
                new_index = [mapping[int(i),2] for i in np.array(db_region['plage']['time_index'])]
                self.plage_all['time_index'] = np.array(new_index)
                self.plage_all = self.plage_all.dropna()

                self.spot_all = db_region['spot'].copy()
                new_index = [mapping[int(i),2] for i in np.array(db_region['spot']['time_index'])]
                self.spot_all['time_index'] = np.array(new_index)
                self.spot_all = self.spot_all.dropna()

                mask = np.in1d(np.array(db_region['spot_table']['spot_nb']), np.array(self.spot_all['spot_nb']))
                self.spot_table = db_region['spot_table'][mask].copy()
                
                print('\n [INFO] Table successfully loaded from the existing database')
            else:
                all_plage = self.empty_table.copy() ; all_plage['time'] = np.nan ; all_plage['time_index'] = np.nan
                all_spot = self.empty_table.copy() ; all_spot['time'] = np.nan ; all_spot['time_index'] = np.nan
                self.plage_all = all_plage
                self.spot_all = all_spot

            if os.path.exists(self.path+'/datacube_active_regions.p'):
                self.datacube_table = pd.read_pickle(self.path+'/datacube_active_regions.p')
            else:
                self.datacube_table = {}

        if len(db):
            print('\n [INFO] %.0f frames founded on the %.0f dates selected.'%(len(loc),len(self.times)))
            self.table = db
            self.table = self.table.reset_index(drop=True)

            self.times = np.array(self.table['jdb'])
            self.radii = np.array(self.table['radii'])
            self.sizes = np.array(self.table['sizes'])
            self.center_x = np.array(self.table['center_x'])
            self.center_y = np.array(self.table['center_y'])
            self.center_wave = np.array(self.table['center_wave'])
            self.nb_pixels = np.array(self.table['nb_pixels'])
            self.bolometric = np.array(self.table['bolometric'])
            self.median_flat()
            
            print('\n [INFO] First date : %s'%(myf.conv_time([self.times[0]])[2][0][0:10]))
            print(' [INFO] Last date : %s'%(myf.conv_time([self.times[-1]])[2][0][0:10]))

            unprocessed = (self.table['already_processed']==0)

            if sum(unprocessed):
                for kw in ['dist','np_dist','sini','sini_signed','angle','NH_vis']:
                    vec = myc.tableXY(db_sun['jdb'], db_sun[kw])
                    vec.interpolate(new_grid=self.times[unprocessed],replace=False,method='linear')
                    self.table.loc[unprocessed,kw] = vec.y_interp

                self.table['NH_vis'] = (self.table['NH_vis']>0.5).astype('float')
                self.table.loc[self.table.sini>1,'sini'] = 1
                inclination = 180-np.arcsin(self.table.sini)*180/np.pi*(1-self.table.NH_vis)+np.arcsin(self.table.sini)*180/np.pi*self.table.NH_vis
                inclination[np.isnan(inclination)] = 90            
                self.table['inclination'] = inclination%180 
        else:
            print('\n [ERROR] No frames found for the specified date : ',times)
            print('\n [INFO] Date found : ',match[:,2])
            self.table = np.array([])

    def get_long_max(self):
        self.table['long_car_left'] = long_left(self.table['jdb'])
        self.table['long_car_right'] = long_right(self.table['jdb'])
    
    def long_visibility(self):
        pass
    
    def reset_processed(self,index1=None,index2=None):
        if index1 is None:
            index1 = 0
        if index2 is None:
            index2 = len(self.table)
        
        self.table['already_processed'][index1:index2+1] = 0
        self.table.to_csv(directory+'/'+self.filter+'/database_filled.csv')

    def flat_rdb(self,filename):
        self.filename = filename
        self.index = self.table.loc[self.table['name']==filename].index[0]
        self.time = self.table.loc[self.index,'jdb']
        self.inclination = self.table.loc[self.index,'inclination']
        self.image_raw, self.image_wave = read_data(filename,self.instrument,self.filter)

        if (self.filter == 'MEUDON_Ha'):
            self.image = self.image_raw[:,:,int(np.shape(self.image_raw)[2]/2)].astype('float')        
        else:
            self.image = np.sum(self.image_raw,axis=2).astype('float')
        
        if self.instrument=='SDO':
            self.image_raw = None
        
        if self.verbose:
            print('\n [INFO] Image loaded')

    def get_radius(self, read_table=False):
        if read_table:
            pass
        else:
            image = self.image
            size = len(image)

            val,bins = np.histogram(np.ravel(image[image!=0]),bins=100)
            bins = 0.5*(bins[0:-1]+bins[1:])
            val = np.cumsum(val) 
            val = val/np.max(val)

            curve = myc.tableXY(bins,abs(np.gradient(np.gradient(val))))
            curve.find_min()
            treshold = curve.x_min[1]

            radius = sum(image[int(size/2)]>treshold)/2

            #print(treshold,radius)
            #treshold = np.nanmedian(image[image!=0])/7  #01.01.2023 updated for meudon images
            #radius = sum(image[int(size/2)]>treshold)/2
            #print(treshold,radius)

            if self.verbose:
                print('\n [INFO] Radius : %.0f'%(radius))

            self.radii[self.index] = radius
            self.sizes[self.index] = size
            self.nb_pixels[self.index] = int(np.pi*radius**2)


    def save_recentered(self):
        index = self.index
        filename = self.table.loc[index,'name']
        if abs(self.center_y[index])+abs(self.center_x[index]):
            f = fits.open(filename)
            data2 = np.roll(np.roll(f[0].data,self.center_y[index],axis=2),-self.center_x[index],axis=1) #minus size since image inverted in read_data for sdo convention
            f[0].data = data2
            f.writeto(filename,overwrite=True)
            print('\n [INFO] File %s recentered saved'%(filename.split('/')[-1]))
        else:
            print('\n [INFO] File %s already sp. centered'%(filename.split('/')[-1]))

    def save_reshifted(self):
        index = self.index
        filename = self.table.loc[index,'name']

        if self.center_wave[index]:
            f = fits.open(filename)
            data = f[0].data

            data2 = np.roll(data,self.center_wave[index],axis=0)
            f[0].data = data2
            f.writeto(filename,overwrite=True)
            print('\n [INFO] File %s reshifted saved'%(filename.split('/')[-1]))
        else:
            print('\n [INFO] File %s already wv. centered'%(filename.split('/')[-1]))

    def get_center_wave(self,save=True):
        if filter_config(self.filter)['recenter_wave']:
            index = self.index
            master_profile = self.mu1_raw
            center = int(len(master_profile)/2)
            shift = center - np.argmin(master_profile)
            self.center_wave[self.index] = shift

            self.image_raw = np.roll(self.image_raw,shift,axis=2)
            self.limb_law_raw = np.roll(self.limb_law_raw,shift,axis=2)
            self.mu1_raw = np.roll(self.mu1_raw,shift)

            if self.verbose:
                print('\n [INFO] Shift centering finished')

            if save:
                self.save_reshifted()

    def get_center(self, max_iter=100, Plot=False, save=True, read_table=False):
        """max_iter : maximum iteration to find the center = maximum expected offset distance in pxl"""
        if filter_config(self.filter)['recenter_image']:
            image = self.image.copy()
            radius = self.radii[self.index]
            size = self.sizes[self.index]
            r = (np.arange(size)-size/2)
            crop_circle = np.sqrt(r**2 + r[:,np.newaxis]**2)
            angle = np.arctan2(r,r[:,np.newaxis])/np.pi*180+180
            angle = (angle+5)%360
            angle = angle//10

            crop_circle[crop_circle>radius*1.05] = np.nan
            crop_circle[crop_circle<radius*0.95] = np.nan
            crop_circle[~np.isnan(crop_circle)] = 1
            crop_circle*=angle

            image2 = image.copy()
            all_pos = [[0,0]]
            #debug = []
            for k in tqdm(np.arange(max_iter)):
                arcs = np.array([np.sum(image2[crop_circle==i]) for i in range(36)])
                arcs2 = myf.smooth(arcs,box_pts=3,shape='rectangular')
                half_arcs = arcs2[0:18]-arcs2[18:]
                #debug.append(half_arcs)
                val = np.argmax(abs(half_arcs))
                angle = val*10+(1-np.sign(half_arcs[val]))/2*180
                xs = int(np.round(np.sin(angle/180*np.pi),0))
                ys = int(np.round(np.cos(angle/180*np.pi),0))
                image2 = np.roll(image2,ys,axis=0)
                image2 = np.roll(image2,xs,axis=1)
                all_pos.append([xs,ys])
                if len(all_pos)>1:
                    p = np.cumsum(all_pos,axis=0)
                    p = p[:,0]*(1+0j)+p[:,1]*(0+1j) #create imaginary number for the xy plan
                    if np.product(np.array(all_pos[-1])==-np.array(all_pos[-2])):
                        break
                    if len(p)>len(np.unique(p)): #turn in round
                        break
            all_pos = np.array(all_pos)
            pos = np.sum(all_pos,axis=0)
            self.center_x[self.index] = pos[1]
            self.center_y[self.index] = pos[0]

            self.image = np.roll(np.roll(image,pos[1],axis=0),pos[0],axis=1)
            self.get_radius(read_table=read_table) #rerun radius recipe since radius assumed centered image

            if self.verbose:
                print('\n [INFO] Recentering finished')

            if Plot:
                plt.figure(figsize=(16,8))
                plt.subplot(1,2,1) ; plt.title('Before centering')
                plt.imshow(image,aspect='auto')
                plt.axhline(y=size/2,color='k',ls=':')
                plt.axvline(x=size/2,color='k',ls=':')
                plt.plot(size/2-np.cumsum(all_pos,axis=0)[:,0],size/2-np.cumsum(all_pos,axis=0)[:,1],color='k',lw=1)
                ax = plt.gca() 
                plt.subplot(1,2,2,sharex=ax,sharey=ax) ; plt.title('After centering')
                plt.imshow(self.image,aspect='auto')
                plt.axhline(y=size/2,color='k',ls=':')
                plt.axvline(x=size/2,color='k',ls=':')

            if save:
                self.save_recentered()
        

    def get_mu_map(self):
        size = self.sizes[self.index]
        radius = self.radii[self.index]
        r1 = (np.arange(size)-size/2)
        r = np.sqrt(r1**2 + r1[:,np.newaxis]**2)
        r[r>radius] = np.nan
        mu = np.sqrt(1-(r/radius)**2)
        self.mu_map = mu
        self.r_map = r
        v_map = r1/radius*np.ones(len(r1))[:,np.newaxis]*veq_sun*np.sin(self.table.loc[self.index,'inclination']*np.pi/180) #assuming solar image pole vertical
        v_map[np.isnan(r)] = np.nan
        self.v_map = v_map
        if self.verbose:
            print('\n [INFO] Mu map obtained')

    def crop_image(self):
        r = self.r_map
        image = self.image
        mask = r.copy()
        mask[mask==mask] = 1
        image*=mask
        self.image = image
        self.nb_pixels[self.index] = np.nansum(mask)
        if self.verbose:
            print('\n [INFO] Image cropped')

    def load_master_ref(self):
        master = master_harpn.copy()

        if self.filter.split('_')[0]=='MEUDON':
            wc = np.mean(self.image_wave)
            master.clip(min=[wc-30,None],max=[wc+30,None])
            master.instrumental_broadening(18000,replace=True)
            master.null()
    
        self.master_ref = master.copy()

    def scale_flux_units(self):
        
        sub = (self.image_raw/self.limb_law_raw)
        med = np.array([np.nanmedian(sub[:,:,i]) for i in range(np.shape(sub)[2])])
        del sub 

        mean_profile = self.limb_law_raw*med
        master_meudon = myc.tableXY(self.image_wave,np.array([np.nanmean(mean_profile[:,:,i]) for i in range(np.shape(mean_profile)[2])]))

        master_ref = self.master_ref.copy()
        master_ref.interpolate(new_grid=master_meudon.x,replace=True)

        min_flux = np.nanmin(mean_profile)

        calib = myc.tableXY(master_meudon.y,master_ref.y)
        calib.yerr=0*calib.yerr+0.001

        calib.x -= min_flux
        base = np.array([calib.x,calib.x**2])
        calib.fit_base(base)      
        #calib.vec_residues.plot()
        mask = calib.vec_residues.rm_outliers(replace=False)      
        calib.masked(calib.vec_residues.mask)
        base = np.array([calib.x,calib.x**2])
        calib.fit_base(base)      

        #calib.plot()
        #allx =  np.linspace(0,10000,100)
        #plt.plot(calib.x,np.sum(base*calib.coeff_fitted[:,np.newaxis],axis=0))
        #plt.plot(allx,np.sum(np.array([allx])*calib.coeff_fitted[:,np.newaxis],axis=0))

        #calib.plot()
        #t = np.linspace(np.nanmin(mean_profile),np.nanmax(mean_profile),100)
        #plt.plot(t,t*calib.lin_slope_w+calib.lin_intercept_w)

        self.image_raw = self.image_raw.astype('float')
        self.image_raw = np.array([calib.coeff_fitted[0]*(self.image_raw[:,:,i].T-min_flux) + calib.coeff_fitted[1]*(self.image_raw[:,:,i].T-min_flux)**2 for i in range(np.shape(mean_profile)[2])]).T
        self.limb_law_raw = np.array([calib.coeff_fitted[0]*(mean_profile[:,:,i].T-min_flux) + calib.coeff_fitted[1]*(mean_profile[:,:,i].T-min_flux)**2 for i in range(np.shape(mean_profile)[2])]).T

        self.limb_law_raw[self.limb_law_raw<0.01] = 0.01



    def get_limb_law(self, nb=15, poly_deg_contam=10, poly_deg_limb=5):
        mu = self.mu_map

        image = self.image
        limb = np.linspace(0,1,nb)
        limb_darkning = [np.nanmedian(image[(mu<=i)&(mu>=j)]) for i,j in zip(limb[1:],limb[:-1])]
        calib = myc.tableXY(limb[:-1]+np.diff(limb)*0.5,limb_darkning)
        calib.interpolate(new_grid=np.ravel(mu))
        limb_law = np.reshape(calib.y,np.shape(image))
        limb_law/=np.nanmax(limb_law)
        self.limb_law = limb_law

        del image

        dimx = np.shape(mu)[0]
        dimy = np.shape(mu)[1]

        if self.image_raw is not None:
            
            x,y = np.meshgrid(np.arange(dimx).astype('float'),np.arange(dimy).astype('float'))
            #r = np.sqrt((x-dimx/2)**2+(y-dimy/2)**2)/float(self.radii[self.index])
            #phi = np.arctan2(x-dimx/2,y-dimy/2)
            #group,bins,nb_group = myf.ndim_binning(array=np.array([np.ravel(r),np.ravel(phi)]),bins=[np.linspace(0,1,21),np.linspace(-np.pi+0.01,np.pi-0.01,21)],Plot=False)

            group,bins,nb_group = myf.ndim_binning(array=np.array([np.ravel(x),np.ravel(y)]),bins=[np.linspace(0,dimx,21),np.linspace(0,dimy,21)],Plot=False)
            group = np.reshape(group,np.shape(mu))
            group[np.isnan(mu)] = np.nan

            im_bin_raw = np.array([np.nanmedian(self.image_raw[group==j],axis=0) for j in np.arange(nb_group)]).T
            im_bin_raw_std = np.array([np.nanstd(self.image_raw[group==j],axis=0) for j in np.arange(nb_group)]).T
            x_bin = np.array([np.nanmean(x[group==j]) for j in np.arange(nb_group)])
            y_bin = np.array([np.nanmean(y[group==j]) for j in np.arange(nb_group)])
            mu_bin = np.array([np.nanmean(mu[group==j]) for j in np.arange(nb_group)])

            mask_nan = ~np.isnan(mu_bin)

            def return_base(x,y,mu):
                x_bin2 = (x/dimx-0.5)*2
                y_bin2 = (y/dimy-0.5)*2

                mu_base = np.array([np.array(mu)**i for i in range(0,poly_deg_limb+1)])

                poly_base = []
                for i in range(0,poly_deg_contam):
                    for j in range(0,poly_deg_contam):
                        if (i+j)<10:
                            if (i%2==0)&(j==0):
                                pass
                            elif (j%2==0)&(i==0):
                                pass
                            else:
                                poly_base.append((x_bin2**i)*(y_bin2**j))
                poly_base = np.array(poly_base)
                
                #poly_base = poly_base-np.mean(poly_base,axis=1)[:,np.newaxis]
                
                #test = myc.table(mu_base)
                #test.fit_unique_base(poly_base) 

                return mu_base,poly_base
            
            mu_base,poly_base = return_base(x_bin[mask_nan],y_bin[mask_nan],mu_bin[mask_nan])
            base = np.vstack([mu_base,poly_base])

            print('\n [INFO] Polynomial base with %.0f components on %.0f points\n'%(len(base),np.sum(mask_nan)))

            im_bin_raw_std[im_bin_raw_std==0] = np.nanmean(im_bin_raw_std[im_bin_raw_std>0])

            tab = myc.table(im_bin_raw[:,mask_nan])
            #tab.fit_unique_base(base)
            tab.fit_base(base,1/im_bin_raw_std[:,mask_nan]**2)

            print(' [INFO] Polynomial base fitted ! \n')

            x[np.isnan(mu)] = np.nan
            y[np.isnan(mu)] = np.nan

            mu_base,poly_base = return_base(x,y,mu)
            base_full = np.vstack([mu_base,poly_base])  
            base_full = np.transpose(base_full,(1,0,2))       
            
            del x
            del y

            print(' [INFO] Extraction of contam and limb law... \n')

            limb_law_raw = np.zeros((len(tab.coeff_fitted),dimx,dimy))
            bin1 = np.linspace(0,dimx,5).astype('int')
            bin2 = np.linspace(0,dimy,5).astype('int')
            for i in tqdm(range(len(bin1)-1)):
                i0,i1 = bin1[i],bin1[i+1]
                for j0,j1 in zip(bin2[0:-1],bin2[1:]):
                    limb_law_raw[:,i0:i1,j0:j1] = np.dot(tab.coeff_fitted[:,0:len(mu_base)],base_full[i0:i1,0:len(mu_base),j0:j1])

            print('\n [INFO] Limb law extracted ! \n')

            contam_raw = np.zeros((len(tab.coeff_fitted),dimx,dimy))
            bin1 = np.linspace(0,dimx,11).astype('int')
            bin2 = np.linspace(0,dimy,11).astype('int')
            for i in tqdm(range(len(bin1)-1)):
                i0,i1 = bin1[i],bin1[i+1]
                for j0,j1 in zip(bin2[0:-1],bin2[1:]):
                    contam_raw[:,i0:i1,j0:j1] = np.dot(tab.coeff_fitted[:,len(mu_base):],base_full[i0:i1,len(mu_base):,j0:j1])
            contam_raw = contam_raw.transpose(1,2,0)

            print('\n [INFO] Contam extracted ! \n')

            del base_full

            self.image_raw = self.image_raw - contam_raw
            del contam_raw

            maxi = np.array([np.nanmax(i) for i in limb_law_raw])
            norm = np.max(maxi)
            mu1_raw = np.array(maxi)/norm
            limb_law_raw = limb_law_raw.transpose(1,2,0)
            limb_law_raw = limb_law_raw/maxi
            
            self.mu1_raw = mu1_raw
            self.limb_law_raw = limb_law_raw
        else:
            self.limb_law_raw = None
        
        if self.verbose:
            print('\n [INFO] Limb darkening law fitted')

    def flat_image(self):
        image = self.image
        image = image/self.limb_law
        image = image/self.master_flat
        image = image/np.nanmedian(image)*100
        self.image_flat = image
        self.bolometric[self.index] = np.nanmean(self.image_flat.astype('float')*np.where((self.mu_map<0.1)|(self.mu_map!=self.mu_map),np.nan,1))

        if self.image_raw is not None:
            print('\n [INFO] Flat image of the raw processing...')
            image = self.image_raw
            image = image/self.limb_law_raw
            bolo = np.nanmedian(image)
            self.bolometric[self.index] = bolo
            image = image/bolo*100
            #med = np.nanmedian(image,axis=2) #recentering by the wavelength axis wrong for spot
            #image = image/med[:,:,np.newaxis]*100
            self.image_flat_raw = image
        
        if self.verbose:
            print('\n [INFO] Flat image obtained')

    def flat_background(self,mu_cut=0.1,nb_grid=10,debug=None,method='poly2d'):
        sx = np.shape(self.image_flat_raw)[0]
        sy = np.shape(self.image_flat_raw)[1]
        sz = np.shape(self.image_flat_raw)[2]
        
        self.debug = []
        
        if debug is not None:
            liste = [debug]
        else:
            liste = range(sz)

        for j in tqdm(liste):
            im_cut = self.image_flat_raw[:,:,j].astype('float').copy()
            im_cut[self.mu_map<mu_cut] = np.nan

            mask,vec,sup,inf = myf.rm_outliers(im_cut[~np.isnan(im_cut)],m=2,kind='mad',return_borders=True)
            im_cut[(im_cut>sup)|(im_cut<inf)] = np.nan

            grid = np.linspace(0,len(im_cut),nb_grid+1).astype('int')
            gridx,gridy = np.meshgrid(np.arange(np.shape(im_cut)[0]),np.arange(np.shape(im_cut)[1]))
            vecx = np.ravel(gridx)
            vecy = np.ravel(gridy)
            tab,dust = myf.grid_binning_slow(grid,grid,vecx,vecy,np.ravel(im_cut),Draw=False)
            tab = tab.loc[tab['nb']!=0]
            background = myc.tableXY(tab['binx']/sx,tab['biny']/sy)
            if method=='gp':
                background.gp_interp2d(tab['binz']-100,Plot=False,x_grid=np.linspace(0,1,sx),y_grid=np.linspace(0,1,sy))
                flat_background = np.reshape(background.gp_model[:,2],np.shape(im_cut)).T
            if method=='poly2d':
                background.fit_poly2d(tab['binz']-100, expo1=3, expo2=3, maximum=True, x_grid=np.linspace(0,1,sx), y_grid=np.linspace(0,1,sy))
                flat_background = np.reshape(background.poly2d_model[:,2],np.shape(im_cut)).T
            self.debug.append(flat_background)
            self.image_flat_raw[:,:,j] = self.image_flat_raw[:,:,j].astype('float') - flat_background

    def flat_rays_filter(self,debug=False,angle_rot=None):
        sx = np.shape(self.image_flat_raw)[0]
        sy = np.shape(self.image_flat_raw)[1]
        sz = np.shape(self.image_flat_raw)[2]
        x = np.arange(sx)

        if angle_rot is None:    
            print('\n [INFO] Searching for the angle... Wait... (~ 1 minute)')
            image = self.image_flat_raw[:,:,0].astype('float').copy() #use the bluest wavelength to find angle
            image[self.mu_map<0.2] = np.nan
            image[image<50] = np.nan

            combi = [-88,88,2] #angle range and angle step
            for iteration in range(4):
                metric = [] 
                angle_rotation=np.arange(combi[0],combi[1],combi[2])
                for theta in angle_rotation:
                    y = np.round(np.tan(theta*np.pi/180)*x,0).astype('int')+int(sy/2)
                    v = []
                    for offset in range(sy):
                        line = (y+offset)%sy
                        v.append(np.nanmedian(image[line,x]))
                    v = np.array(v) - myf.smooth(v,box_pts=30,shape='rectangular')
                    metric.append(v)
                metric = np.array(metric)
                metric_mad = myf.mad(metric,axis=1)
                if debug:
                    plt.plot(angle_rotation,metric_mad,marker='o')
                angle = np.argmax(metric_mad)
                combi[2]/=2
                combi[0] = angle_rotation[angle]-combi[2]*20
                combi[1] = angle_rotation[angle]+combi[2]*20
            angle_rot = angle_rotation[angle]
            print('\n [INFO] Rotation angle detected at %.2f'%(angle_rot))
            if debug:
                y = np.round(np.tan(angle_rot*np.pi/180)*x,0).astype('int')+int(sy/2)
                image2 = image.copy()
                for offset in range(sy)[::20]:
                    line = (y+offset)%sy
                    image2[line,x] = offset%20
                
                plt.imshow(image2)
                plt.scatter(x,y)

        for j in tqdm(range(sz)):
            image = self.image_flat_raw[:,:,j].astype('float').copy()-100.0
            image_corr = image.copy()
            y = np.round(np.tan(angle_rot*np.pi/180)*x,0).astype('int')+int(sy/2)
            for offset in range(sy):
                line = (y+offset)%sy  
                image_corr[line,x] -= np.nanmedian(image[line,x])   

            if np.nanstd(image_corr)<np.nanstd(image):      
                self.image_flat_raw[:,:,j] = image_corr.copy()+100
            else:
                print(' [WARNING] Residuals are larger than primary image')
            


    def segmentation(self, tresh1=None, tresh2=None, tresh3=None, tresh4=None, tresh5=None, min_p=None, pole_cut=None, mu_cut=None):
        """tresh1=spot, tresh2=plage,tresh3=filament,tresh4=fibril"""
        if self.instrument == 'MEUDON':
            center = np.argmin(self.mu1_raw)
            continuum = np.argmax(self.mu1_raw)
            image_flat = [self.image_flat_raw[:,:,center],self.image_flat_raw[:,:,continuum],np.mean(self.image_flat_raw[:,:,center-2:center+3],axis=2)]
        else:
            image_flat = [self.image_flat,self.image_flat,self.image_flat]

        mu = self.mu_map

        if tresh1 is None:        
            tresh1 = self.filter_config['tresh_seg_spot']
        if tresh2 is None:
            tresh2 = self.filter_config['tresh_seg_plage']
        if tresh3 is None:        
            tresh3 = self.filter_config['tresh_seg_filament']
        if tresh4 is None:
            tresh4 = self.filter_config['tresh_seg_fibril']
        if tresh5 is None:
            tresh5 = self.filter_config['tresh_seg_network']

        if mu_cut is None:
            mu_cut = self.filter_config['act_mu_min']
        if pole_cut is None:
            pole_cut = self.filter_config['act_pole_max']
        if min_p is None:
            min_p = self.filter_config['act_pixel_min']

        v = np.ravel(image_flat[2])

        mask_spot = image_flat[1] < (100+tresh1)
        mask_plage = (image_flat[0] > (100+tresh2))&(image_flat[1] > 95)
        #mask_network = (image_flat[0] < (100+tresh5))&(image_flat[1] > 95)&(image_flat[0] > np.nanmedian(v)+3*(np.nanmedian(v)-np.nanpercentile(v,16)))
        mask_network = (image_flat[0] < (100+tresh5))&(image_flat[1] > 95)&(image_flat[2] > np.nanmedian(v)+3*(np.nanmedian(v)-np.nanpercentile(v,16)))
        mask_filament = image_flat[0] < (100+tresh3)
        mask_fibril = image_flat[1] > (100+tresh4)
        
        del v


        if self.filter.split('_')[1]!='Ha':
            mask_filament *= False 
            mask_fibril *= False

        #plt.imshow(mask_spot,alpha=0.2,cmap='Blues')
        #plt.imshow(mask_filament,alpha=0.2,cmap='Reds')

        for j in range(min_p):
            if np.sum(mask_plage):
                roll_plage = reduce_mask_pixel(mask_plage,axis=0)&reduce_mask_pixel(mask_plage,axis=1)
                mask_plage = mask_plage&roll_plage
            if np.sum(mask_spot):
                roll_spot = reduce_mask_pixel(mask_spot,axis=0)&reduce_mask_pixel(mask_spot,axis=1)
                mask_spot = mask_spot&roll_spot
            if np.sum(mask_filament):
                roll_filament = reduce_mask_pixel(mask_filament,axis=0)&reduce_mask_pixel(mask_filament,axis=1)
                mask_filament = mask_filament&roll_filament
            if np.sum(mask_fibril):
                roll_fibril = reduce_mask_pixel(mask_fibril,axis=0)&reduce_mask_pixel(mask_fibril,axis=1)
                mask_fibril = mask_fibril&roll_fibril

        for j in range(min_p):
            if np.sum(mask_plage):
                roll_plage = reduce_mask_pixel(mask_plage,axis=None)
                mask_plage = mask_plage|roll_plage
            if np.sum(mask_spot):
                roll_spot = reduce_mask_pixel(mask_spot,axis=None)
                mask_spot = mask_spot|roll_spot    
            if np.sum(mask_filament):
                roll_filament = reduce_mask_pixel(mask_filament,axis=None)
                mask_filament = mask_filament|roll_filament
            if np.sum(mask_fibril):
                roll_fibril = reduce_mask_pixel(mask_fibril,axis=None)
                mask_fibril = mask_fibril|roll_fibril  

        image_flat = image_flat[1]

        size = np.cumsum(np.nansum(image_flat,axis=0)!=0)
        size = abs(size-np.max(size)/2)/(np.max(size)/2)
        mask_pole = (np.ones(len(image_flat))*(size<pole_cut).astype('int')[:,np.newaxis]).astype('bool')
        mask_mu = (mu>mu_cut)

        mask_spot = mask_spot&mask_mu&mask_pole
        mask_plage = mask_plage&mask_mu&mask_pole&(~mask_spot)
        mask_filament = mask_filament&mask_mu&(~mask_spot)
        mask_network = mask_network&mask_mu&mask_pole&(~mask_spot)&(~mask_plage)


        self.mask_spot = mask_spot
        self.mask_plage = mask_plage
        self.mask_filament = mask_filament
        self.mask_fibril = mask_fibril
        self.mask_network = mask_network

        self.mask_quiet = (~(self.mask_fibril|self.mask_filament|self.mask_spot|self.mask_plage|self.mask_network))&(mu>0.05)
        
        if self.verbose:
            print('\n [INFO] Segmentation finished')
    
    
    def numbered_regions(self, mask_image, dist_tresh_pxl=None, min_area_pxl=None):
        
        if dist_tresh_pxl is None:        
            dist_tresh_pxl = self.filter_config['dist_tresh_pxl']
        if min_area_pxl is None:
            min_area_pxl = self.filter_config['min_area_pxl']

        mu = self.mu_map
        limb_law = self.limb_law
        radius = np.float64(self.radii[self.index])
        size = np.float64(self.sizes[self.index])
        
        normalisation = np.nansum(limb_law)
        
        center = size/2
        min_area_pxl*=(radius/200)**2 #200 reference radius size for a 512x512 SDO image
        
        x,y = np.where(mask_image==1)
        dist = abs(x-x[:,np.newaxis])+abs(y-y[:,np.newaxis])
        
        k_indices = kcluster(dist, dist_tresh_pxl)
        
        basis = []
        for idx in k_indices:
            if len(idx)>min_area_pxl:
                
                xmean = np.mean(x[idx])
                ymean = np.mean(y[idx])
                sub_mu = mu[y[idx],x[idx]]
                mu_mean = np.median(sub_mu)
                mu_std_sup = np.percentile(sub_mu,84) - mu_mean
                mu_std_inf = mu_mean - np.percentile(sub_mu,16)

                #mu_mean = mu[int(ymean),int(xmean)]

                zmean = 0
                for i in idx: 
                    zmean += self.image_flat[x[i],y[i]]
                zmean/=len(idx)
                
                wmean = 0
                for i in idx: 
                    wmean += limb_law[x[i],y[i]]
                wmean/=(normalisation/100)
                
                
                basis.append(np.hstack([len(idx), ymean, xmean, len(idx)*100/self.nb_pixels[self.index],(ymean-center)/radius, -(xmean-center)/radius, mu_mean, mu_std_sup, mu_std_inf, zmean, wmean])) #nb_pxl, xmean, -ymean (because convention of tilt_coordinate), nb_pxl/angdist, xmean/radius, ymean/radius, mu, mu_sup, mu_inf, zmean, lum_weight
        basis = np.array(basis)
        if len(basis):
            basis = basis[np.argsort(basis[:,0])[::-1]]
            lat, long, pos, v_flux = tilt_coordinate(self.inclination, tilty=0, tiltz=0,Plot=False,cmap_var='lat',lat=1,long=1)
            v_flux*=veq_sun*1000
            idx = myf.find_nearest_ndim(pos[:,0:2].T, basis[:,4:6].T)[0]
            basis = np.hstack([basis,lat[idx][:,np.newaxis],long[idx][:,np.newaxis],v_flux[idx][:,np.newaxis]])
        else:
            basis = self.empty_table  

        if self.verbose:
            print('\n [INFO] Numerotation and location finished')

        basis = pd.DataFrame(basis,columns=['f','x_mean','y_mean','f_norm','x_norm','y_norm','mu_mean','mu_std_sup','mu_std_inf','z_mean','w_mean','lat','long','v_mean']) #invert the role of x and y because raw vs column
        return basis
    
    def spot_numerotation(self, di=2, dlong=3, dlat=3, supress_single=True, Plot=True):
        """
        dlong, treshold acceptation for the next longitude (+/- dlong)
        dlat, treshold acceptation for the next latitude (+/- dlat)
        di, check the next di images to detect the spot (di=1, no error accepted, di=2, one time disappearance accepted)
        """
        table = self.spot_all.copy()
        tab_obs = self.table.copy()
        table['selected'] = 0
        table['spot_nb'] = 0
        table['last_frame'] = 0
        table['first_frame'] = 0
        table['f_norm']/=0.02 #mean filling of spot
        
        spot_nb = 1
        
        spot_i0 = table.loc[table['selected']==0].index[0]
        table.loc[spot_i0,'selected'] = 1
        table.loc[spot_i0,'spot_nb'] = spot_nb
        spot = table.loc[spot_i0]
        time_index = spot['time_index']
        
        while True: #1-np.product(table['selected']):            
            condition_time = (table['time_index']<=time_index+di)&(table['time_index']>time_index)    
            condition_selected = (table['selected']==0)
            condition_lat = (table['lat']<=spot['lat']+dlat)&(table['lat']>=spot['lat']-dlat)
            condition_long = (table['long_car']<=spot['long_car']+dlong)&(table['long_car']>=spot['long_car']-dlong)
            #print(spot_nb,time_index)
            sub_table = table.loc[condition_time&condition_lat&condition_long&condition_selected]
            if len(sub_table):
                sub_table = sub_table.loc[sub_table['time_index']==np.min(sub_table['time_index'])].reset_index().copy()
                loc = myf.find_nearest_ndim(myf.myarray(sub_table[['lat','long_car','f_norm']]).T, myf.myarray(spot[['lat','long_car','f_norm']]).T,znorm=False)[0][0]
                spot_i0 = sub_table.loc[loc,'index']
                table.loc[spot_i0,'selected'] = 1
                table.loc[spot_i0,'spot_nb'] = spot_nb
                spot = table.loc[spot_i0]
                time_index = spot['time_index']
            else:
                check=1
                for i in np.arange(time_index+1,time_index+1+di):
                    i = np.min([i,np.max(tab_obs.index)])
                    long_pred = spot['long']+360/sun_carrington*(tab_obs.loc[i,'jdb']-spot['time'])
                    long_pred = np.arange(long_pred-dlong,long_pred+dlong+1)-180 #0 define at middle in tilt_coordinate input
                    lat_pred = np.arange(spot['lat']-dlat,spot['lat']+dlat+1)
                    pos = tilt_coordinate(tab_obs.loc[i,'inclination'], tilty=0, tiltz=0, Plot=False, lat=lat_pred, long=long_pred)[2]
                    if not len(pos):
                        check *= 0
                    else:
                        check *= np.product(np.cos(np.sqrt(pos[:,0]**2+pos[:,1]**2)*np.pi/2)>0.1) #check if all the element of the small ball are visible
                
                if time_index+di>np.max(table['time_index']): 
                    check=1
                                
                if not check: #part of the small ball is not visible, shift the block by one index
                    time_index = time_index + 1
                else:
                    i0 = np.min([time_index+di,np.max(tab_obs.index)]) #avoid spot at the end
                    time_max = np.array(tab_obs.loc[i0,'jdb']-spot['time'])                    
                    if time_max<(sun_carrington/2):
                        table.loc[spot_i0,'last_frame'] = 1 
                        #print(spot)
                    
                    if np.product(table['selected']):
                        break
                        
                    spot_nb += 1
                    spot_i0 = table.loc[table['selected']==0].index[0]
                    table.loc[spot_i0,'selected'] = 1
                    table.loc[spot_i0,'spot_nb'] = spot_nb
                    spot = table.loc[spot_i0]
                    time_index = spot['time_index']
        
        self.spot_all['spot_nb'] = table['spot_nb']
        self.spot_all['last_frame'] = table['last_frame']

        #detect first emerging frame
        for sp_num in np.unique(table['spot_nb']):
            spot_i0 = table.loc[table['spot_nb']==sp_num].index[0]
            spot = table.loc[spot_i0]
            time_index = spot['time_index']
            
            check=1
            for i in np.arange(time_index-di,time_index):
                i = np.max([i,0])
                long_pred = spot['long']+360/sun_carrington*(tab_obs.loc[i,'jdb']-spot['time'])
                long_pred = np.arange(long_pred-dlong,long_pred+dlong+1)-180 #0 define at middle in tilt_coordinate input
                lat_pred = np.arange(spot['lat']-dlat,spot['lat']+dlat+1)
                pos = tilt_coordinate(tab_obs.loc[i,'inclination'], tilty=0, tiltz=0, Plot=False, lat=lat_pred, long=long_pred)[2]
                if not len(pos):
                    check *= 0
                else:
                    check *= np.product(np.cos(np.sqrt(pos[:,0]**2+pos[:,1]**2)*np.pi/2)>0.1) #check if all the element of the small ball are visible
            
            if time_index-di<np.min(table['time_index']): 
                check=1        
                  
            if not check: #part of the small ball is not visible, shift the block by one index
                time_index = time_index - 1            
            else:
                i0 = np.max([time_index-di,0]) #avoid spot at the beginning
                time_max = np.array(tab_obs.loc[i0,'jdb']-spot['time'])
                if time_max<(sun_carrington/2):
                    table.loc[spot_i0,'first_frame'] = 1 
                    #print(spot)        

        self.spot_all['first_frame'] = table['first_frame']
        table = self.spot_all.copy()
        
        if supress_single:
            single_index = (table['spot_nb'].value_counts()==1)
            single_index = np.array(single_index[single_index].index)
            table = table[~np.in1d(np.array(table['spot_nb']),single_index)]
            table['spot_nb'] = myf.map_unique(table['spot_nb'])+1
        
        if Plot:
            spots = myc.tableXY(table['time'],table['long_car'])
            spots.myscatter(num=False,liste=table['spot_nb'])
        
        self.spot_all = table.copy()
        
    def spot_lifetime(self, Plot=True, extra_projection=0.95, delta_reconnection=10):
        """Compute the lifetime of sunspot after spot_numerotation method called"""
        table = self.spot_all.copy()
        all_times = np.array(self.table['jdb'])
        dico = []
        for nb_spot in np.unique(table['spot_nb']):
            sub_table = table.loc[table['spot_nb']==nb_spot]
            
            nb_pts = len(np.array(sub_table['time']))
            coeff1 = np.polyfit(np.array(sub_table['time']),np.array(sub_table['long_car']),1)
            coeff2 = np.polyfit(np.array(sub_table['time']),np.array(sub_table['lat']),1)
            
            if np.sum(sub_table['first_frame']):
                t_first = sub_table.loc[sub_table['first_frame']==1,'time'].values[0]
                i0 =  myf.find_nearest(all_times,t_first)[0][0]
                i0 = np.max([i0,1])
                dt_first = (all_times[i0] - all_times[i0-1])
            else:
                t_first = np.min(sub_table['time']) - sun_carrington/(4-extra_projection) #a quarter of rotation + extra due to mu (tune by hand such that region reconnect)
                dt_first = sun_carrington/2

            if np.sum(sub_table['last_frame']):
                t_last = sub_table.loc[sub_table['last_frame']==1,'time'].values[0]
                i1 =  myf.find_nearest(all_times,t_first)[0][0]
                i1 = np.min([i1,len(all_times)-1])
                dt_last = (all_times[i1+1] - all_times[i1])
            else:
                t_last = np.max(sub_table['time']) + sun_carrington/(4-extra_projection)
                dt_last = sun_carrington/2  
            
            #print(nb_spot,nb_pts,np.round(coeff1[0],2),np.round(coeff2[0],2))
            
            if nb_pts<4:
                if np.abs(coeff1[0])>1.3: #if longitudinal drift larger than 1.3° per day and less than 4 points, value not believed and set to 0
                    coeff1[0] = 0
                    coeff1[1] = np.mean(sub_table['long_car'])
                if np.abs(coeff2[0])>1.3: 
                    coeff2[0] = 0
                    coeff2[1] = np.mean(sub_table['lat'])

            long_first = coeff1[1] + coeff1[0]*t_first
            long_last = coeff1[1] + coeff1[0]*t_last

            lat_first = coeff2[1] + coeff2[0]*t_first
            lat_last = coeff2[1] + coeff2[0]*t_last
            
            dico.append([nb_spot, t_first, t_last, dt_first, dt_last, long_first, long_last, lat_first, lat_last])
        dico = np.array(dico)
        dico = pd.DataFrame(dico,columns=['spot_nb','time_first','time_last','time_first_std','time_last_std','long_car_first','long_car_last','lat_first','lat_last'])

        if delta_reconnection:
            links = []
            for nb_spot in np.unique(dico['spot_nb']):
                spot_i0 = dico.loc[dico['spot_nb']==nb_spot].index[0]
                spot = dico.loc[spot_i0]
                dtime = np.abs(np.array(dico['time_first']) - spot['time_last'])
                dtime[spot_i0] = 100
                sub_dico = dico.loc[(dtime<2)&(np.array(dico['time_first_std'])==(sun_carrington/2))]
                if len(sub_dico):
                    dangle = myf.angular_separation_sphere(np.array(sub_dico['long_car_first']), np.array(sub_dico['lat_first']), spot['long_car_last'], spot['lat_last'],conv_input='deg')
                    spot_number = np.array(sub_dico['spot_nb'])
                    #print(np.min(dangle))
                    if np.min(dangle)<delta_reconnection:
                        links.append([int(nb_spot), int(spot_number[np.argmin(dangle)]), np.round(np.min(dangle),2)])
                 
            #remove if two parent regions connect to the same child
            links = np.array(links).copy()
            links2 = np.hstack([np.arange(len(links))[:,np.newaxis],links])
            
            for l in links2:
                if np.sum(links2[:,2]==l[2])!=1:
                    sub_links = links2[links2[:,2]==l[2]]
                    if l[0]!=sub_links[np.argmin(sub_links[:,3]),0]:    
                        l[0] = np.nan
            links = links2[~np.isnan(links2[:,0]),1:]

            print('[INFO] %.0f spots relinked together : \n'%(len(links)),links)

            
            for l in links[::-1]:
                loc1 = dico['spot_nb']==l[1]
                loc0 = dico['spot_nb']==l[0]
                dico.loc[loc0,'lat_last'] = dico.loc[loc1,'lat_last'].values
                dico.loc[loc0,'long_car_last'] = dico.loc[loc1,'long_car_last'].values
                dico.loc[loc0,'time_last'] = dico.loc[loc1,'time_last'].values
                dico.loc[loc0,'time_last_std'] = dico.loc[loc1,'time_last_std'].values
                dico.loc[loc1,'spot_nb'] = np.nan
                
                table.loc[table['spot_nb']==l[1],'first_frame'] = 0
                table.loc[table['spot_nb']==l[0],'last_frame'] = 0
                table.loc[table['spot_nb']==l[1],'spot_nb'] = int(l[0])

            dico = dico.dropna()                
            table['spot_nb'] = myf.map_unique(table['spot_nb'])+1
            dico['spot_nb'] = myf.map_unique(dico['spot_nb'])+1

        self.spot_table = dico
        self.spot_all = table
        
        if Plot:
            for num, time_i0, time_i1, long_i0, long_i1 in zip(dico['spot_nb'],dico['time_first'],dico['time_last'],dico['long_car_first'],dico['long_car_last']):
                segment = myc.tableXY([time_i0,time_i1],[long_i0,long_i1])
                segment.null()
                segment.myscatter(num=False,liste=[int(num)]*2,alpha=0,factor=500)
                segment.plot(color='k',fmt='kx-.',alpha=0.5)        
    
    def process_all_images(self,indexes=None,min_p=1,mu_cut=None,region_loc=True,nb_max_region=5,segmentation=True,extract_datacube=True,check_table=True,force_reduction=False):
        
        if indexes is None:
            indexes = np.arange(len(self.table))
        
        for n in indexes:
            
            process_image = True
            if check_table:
                if not np.array(self.table['already_processed'])[n]:
                    process_image = True
                else:
                    process_image = False
            
            if process_image:
                self.process_image(
                    index=n, 
                    Plot=False, 
                    plot_grid=False, 
                    min_p=min_p, 
                    mu_cut=mu_cut, 
                    region_loc=region_loc, 
                    segmentation=segmentation, 
                    extract_datacube=extract_datacube,
                    force_reduction=force_reduction,
                    nb_max_region=nb_max_region,
                    save_seg=True
                    )

                self.save_database()
            else:
                print(' [INFO] %s already processed (%.0f/%.0f)'%(self.table['UT'][n],n+1,len(self.table)))

    def process_image(self, index=0, times=None, Plot=False, title=None, min_p=None, mu_cut=None, tresh1=None, tresh2=None, tresh3=None, tresh4=None, tresh5=None, region_loc=True, segmentation=True, extract_datacube=True, nb_max_region=5, plot_grid=False, force_reduction=False, segmentation_mask={}, save_seg=True, new_fig=True):
        
        if times is not None:
            time_selected = myf.conv_time(times)[0]
            index = myf.find_nearest(self.table['jdb'],time_selected)[0][0]

        self.flat_rdb(self.table['name'][index])
        self.get_radius(read_table=(self.radii[index]!=0))
        self.get_center(read_table=(self.instrument!='SDO'))
        self.get_mu_map()
        self.crop_image()
        #self.load_closest_sdo(index=self.index,segmentation_mask=segmentation_mask)
        self.get_limb_law(poly_deg_limb=8)

        if self.master_ref is None:
            self.load_master_ref()

        if self.instrument!='SDO':
            self.scale_flux_units()
        self.get_center_wave()
        self.flat_image()
        if self.instrument=='MEUDON':
            #self.flat_background() # no more useful since done in limb law
            self.flat_rays_filter()
            self.image_flat = self.image_flat_raw[:,:,int(np.shape(self.image_raw)[2]/2)].astype('float')        

        loc_spot = self.empty_table.copy()
        loc_plage = self.empty_table.copy()

        loc_filament = self.empty_table.copy()
        loc_fibril = self.empty_table.copy()

        if (segmentation|region_loc):
            self.segmentation(min_p=min_p, mu_cut=mu_cut, tresh1=tresh1, tresh2=tresh2, tresh3=tresh3, tresh4=tresh4, tresh5=tresh5)
        
        if region_loc:

            if (self.filter == 'MEUDON_Ha'):
                loc_filament = self.numbered_regions(self.mask_filament, dist_tresh_pxl=None, min_area_pxl=None)    
                loc_fibril = self.numbered_regions(self.mask_fibril, dist_tresh_pxl=None, min_area_pxl=None)

                self.loc_filament = loc_filament
                self.loc_fibril = loc_fibril
            else:
                loc_spot = self.numbered_regions(self.mask_spot, dist_tresh_pxl=None, min_area_pxl=None)
                loc_plage = self.numbered_regions(self.mask_plage, dist_tresh_pxl=None, min_area_pxl=None)
                
                self.loc_spot = loc_spot
                self.loc_plage = loc_plage
            
            #if self.instrument=='SDO':
            #    self.statistic_mu(nb_bins=20)

            
        if (Plot|save_seg): 
            if new_fig:
                plt.figure(figsize=(8,8))
            plt.imshow(self.image_flat, vmin=75,vmax=125,alpha=0.7,cmap='seismic')
            if np.sum(self.mask_plage):
                plt.imshow(self.mask_plage, alpha=0.8,cmap='Reds')
            if np.sum(self.mask_spot):
                plt.imshow(self.mask_spot, alpha=0.7,cmap='Blues')
            if np.sum(self.mask_network):
                plt.imshow(self.mask_network, alpha=0.5,cmap='Greens')
            if np.sum(self.mask_filament):
                plt.imshow(self.mask_filament, alpha=0.2,cmap='Greens')
            if np.sum(self.mask_fibril):
                plt.imshow(self.mask_fibril, alpha=0.2,cmap='Greys')
            fp = 100*np.nansum(self.mask_plage)/self.nb_pixels[self.index]
            fs = 100*np.nansum(self.mask_spot)/self.nb_pixels[self.index]
            fn = 100*np.nansum(self.mask_network)/self.nb_pixels[self.index]
            plt.axvspan(0,1,0,0.01,color='r',alpha=0.4,label=r'$f_{plage}$=%.2f %%'%(fp))
            plt.axvspan(0,1,0,0.01,color='b',alpha=0.4,label=r'$f_{spot}$=%.2f %%'%(fs))
            plt.axvspan(0,1,0,0.01,color='g',alpha=0.4,label=r'$f_{network}$=%.2f %%'%(fn))
            plt.legend(loc=1,fontsize=13)
            plt.title('%s'%(self.table.UT[self.index]))
            plt.scatter([self.sizes[self.index]/2],[self.sizes[self.index]/2],marker='x',color='k')
            plt.xlabel('Pixels [pxl]',fontsize=14)
            plt.ylabel('Pixels [pxl]',fontsize=14)
            if save_seg:
                plt.savefig(self.directory+self.filter+'/segmentation/Segmentation_%s.png'%(str(self.index).zfill(4)))
            if not Plot:
                plt.close('all')

            if region_loc:
                for i in np.arange(np.min([len(self.loc_plage),nb_max_region])):
                    plt.scatter(self.loc_plage.loc[i,'x_mean'], self.loc_plage.loc[i,'y_mean'], color='r',alpha=0.2,edgecolor='k',lw=1)
                    plot_circle(self.loc_plage.loc[i,'x_mean'], self.loc_plage.loc[i,'y_mean'], np.sqrt(self.loc_plage.loc[i,'f']/np.pi),color='k',alpha=0.5)
                
                plt.scatter(self.loc_spot['x_mean'],self.loc_spot['y_mean'],color='b',alpha=0.2,edgecolor='k',lw=1)
                
            if plot_grid:
                lat, long, pos, v_flux = tilt_coordinate(self.inclination, tilty=0, tiltz=0, Plot=False, cmap_var='lat',lat=1,long=1)
                pos[:,0] = pos[:,0]*self.radii[self.index]+self.sizes[self.index]/2
                pos[:,1] = pos[:,1]*self.radii[self.index]+self.sizes[self.index]/2
                
                for l in np.unique(lat)[::10]:
                    plt.scatter(pos[lat==l,0],pos[lat==l,1],color=['k','g'][int(l==0)],s=1,marker='.')

                for l in np.unique(long)[::10]:
                    plt.scatter(pos[long==l,0],pos[long==l,1],color=['k','g'][int(l==180)],s=1,marker='.')
            
            if title is not None:
                plt.title(title)
        
        if (self.filter_config['type_data']=='datacubes')&(extract_datacube):
            self.extract_spectra_datacube(force_reduction=force_reduction)

    def median_flat(self, save=False):
        
        try:
            self.master_flat = pd.read_pickle(self.path+'/master_flat.p')['master']
            print('\n [INFO] Master flat image found')
        except:
            print('\n [INFO] Master flat image Unfound')
            if save:
                all_product = []
                for i in tqdm(np.arange(len(self.table))):
                    self.process_image(index=i, region_loc=False)
                    all_product.append([self.image_flat])
                master_flat = np.array(all_product)
                flat_master = np.nanmedian(master_flat,axis=0)[0]/100
                print('\n [INFO] Saving master flat image...')
                pickle.dump({'master':flat_master}, open(self.path+'/master_flat.p','wb'))
                self.master_flat = flat_master

        
    def extract_regions(self,Plot=True):
        
        self.get_long_max()
        
        f_plage_weighted = []
        f_spot_weighted = []
        
        f_plage = []
        f_spot = []
        f_network = []
        
        all_plage = self.plage_all.copy()
        all_spot = self.spot_all.copy()

        index_table = np.array(self.table.loc[self.table['already_processed']==0].index)
        all_plage = all_plage[~np.in1d(all_plage['time_index'],index_table)]
        all_spot = all_spot[~np.in1d(all_spot['time_index'],index_table)]

        for i in tqdm(index_table):
            
            self.process_image(index=i, region_loc=True, Plot=False)

            f_plage_weighted.append(100*np.nansum(self.loc_plage['f']/self.loc_plage['mu_mean'])/self.nb_pixels[i])
            f_spot_weighted.append(100*np.nansum(self.loc_spot['f']/self.loc_spot['mu_mean'])/self.nb_pixels[i])

            f_plage.append(np.nansum(self.loc_plage['f_norm']))
            f_spot.append(np.nansum(self.loc_spot['f_norm']))

            f_network.append(100*np.nansum(self.mask_network)/self.nb_pixels[i])
            
            self.loc_spot['time'] = self.time
            self.loc_plage['time'] = self.time

            self.loc_spot['time_index'] = self.index
            self.loc_plage['time_index'] = self.index

            all_plage = pd.concat([all_plage, self.loc_plage])
            all_spot = pd.concat([all_spot, self.loc_spot])
        
        all_plage['long_car'] = carrington_ref(all_plage['lat'],all_plage['long'],all_plage['time'])
        all_spot['long_car'] = carrington_ref(all_spot['lat'],all_spot['long'],all_spot['time'])

        self.plage_all = all_plage.dropna(subset=['f']).sort_values(by='time_index').reset_index(drop=True)
        self.spot_all = all_spot.dropna(subset=['f']).sort_values(by='time_index').reset_index(drop=True)
        
        self.table.loc[index_table,'plage_fill'] =  np.array(f_plage)
        self.table.loc[index_table,'plage_fill_w'] = np.array(f_plage_weighted)

        self.table.loc[index_table,'spot_fill'] =  np.array(f_spot)
        self.table.loc[index_table,'spot_fill_w'] = np.array(f_spot_weighted)
        
        self.table.loc[index_table,'network_fill'] =  np.array(f_network)
        self.table.loc[index_table,'network_fill_w'] =  np.array(f_network)

        self.statistic_regions()
        self.spot_numerotation(supress_single=True,Plot=False)
        self.spot_lifetime(Plot=False,delta_reconnection=0)

        spot_removed = np.in1d(np.array(self.table['jdb']),np.array(self.spot_all['time']))
        self.table.loc[~spot_removed,['spot_fill','spot_fill_w']] = 0
        
        self.table.loc[index_table,'already_processed'] = 1

        if Plot:
            self.plot_regions()

    def vmu_binning(self,Plot=False):
        grid_v = self.grid_v
        grid_mu = self.grid_mu
        
        v = np.ravel(self.v_map)
        mu = np.ravel(self.mu_map)
        
        group,bins,total = myf.ndim_binning(np.array([v,mu]),bins=[grid_v,grid_mu])
        group2d = np.reshape(group,np.shape(self.mask_spot))
        
        gridv,gridmu = np.meshgrid(grid_v[1:]-np.diff(grid_v)*0.5,grid_mu[1:]-np.diff(grid_mu)*0.5)
        gridv = np.ravel(gridv)
        gridmu = np.ravel(gridmu)

        vec = []        
        for c,mask in enumerate([self.mask_spot, self.mask_plage, self.mask_quiet, self.mask_filament, self.mask_fibril]):
            inter = np.zeros((len(grid_v)-1)*(len(grid_mu)-1))
            if np.sum(mask):
                group2_region = np.unique(group2d*mask)
                group2_region = group2_region[~np.isnan(group2_region)]
                group2_region = group2_region[group2_region!=0]
                for g in tqdm(np.unique(group2_region)):
                    mask_loc = (group2d==g)
                    mask_tot = mask&mask_loc
                    inter[int(g)-1] = np.sum(mask_tot)/np.sum(mask_loc)*100
            vec.append(inter)
        vec = np.array(vec)
        somme = np.nansum(vec,axis=0)/100
        vec_norm = vec/(somme+1e-8)

        loc_max = np.argmax(vec_norm,axis=1)

        bary = []
        for i in range(2):
            dv = np.nansum((gridv-gridv[loc_max[i]])*vec_norm[i])/np.nansum(vec_norm[i])
            dmu = np.nansum((gridmu-gridmu[loc_max[i]])*vec_norm[i])/np.nansum(vec_norm[i])
            bary.append([gridv[loc_max[i]],gridmu[loc_max[i]],dv,dmu])
        bary = np.array(bary)
        print(bary)

        if Plot:
            plt.figure(figsize=(15,7))
            plt.scatter(v,mu,alpha=0.01)
            myf.plot_grid_binning([grid_v,grid_mu])
            for x,y,s in zip(gridv,gridmu,vec_norm[0]):
                if s!=0:
                    plt.text(x,y+0.05,'%.2f %%'%(s),ha='center',va='center',color='b')
            for x,y,s in zip(gridv,gridmu,vec_norm[1]):
                if s!=0:
                    plt.text(x,y-0.05,'%.2f %%'%(s),ha='center',va='center',color='r')
            for i in range(2):
                plt.scatter([gridv[loc_max[i]]],[gridmu[loc_max[i]]],color=['b','r'][i])
                plt.scatter([gridv[loc_max[i]]+bary[i][2]],gridmu[loc_max[i]]+bary[i][3],color=['b','r'][i],marker='x')
            plt.xlabel(r'$v$ [km/s]',fontsize=15)
            plt.ylabel(r'$\mu$',fontsize=15)
        return bary


    def statistic_regions(self):
        
        table_plage = self.plage_all.copy()
        table_spot = self.spot_all.copy()
        
        counts_plage = table_plage['time_index'].value_counts()
        self.table['plage_tot'] = 0
        for i,j in zip(counts_plage.index,counts_plage.values):
            self.table.loc[i,'plage_tot'] = j

        counts_spot = table_spot['time_index'].value_counts()
        self.table['spot_tot'] = 0
        for i,j in zip(counts_spot.index,counts_spot.values):
            self.table.loc[i,'spot_tot'] = j     
            
        plage_bary = []
        spot_bary = []
            
        for t in tqdm(np.arange(len(self.table.jdb))):
            sub_table = table_plage.loc[table_plage['time_index']==t]
            sub_table = sub_table.sort_values(by='f',ascending=False).reset_index(drop=True)
            
            if len(sub_table):
                mu_mean = np.sum(sub_table['w_mean']*sub_table['mu_mean'])/np.sum(sub_table['w_mean'])
                v_mean = np.sum(sub_table['w_mean']*sub_table['v_mean'])/np.sum(sub_table['w_mean'])
                
                dmu_bary = mu_mean - sub_table.loc[0,'mu_mean']
                dv_bary = v_mean - sub_table.loc[0,'v_mean']
                
                plage_bary.append([sub_table.loc[0,'v_mean']/1000, sub_table.loc[0,'mu_mean'], dv_bary/1000, dmu_bary])
            else:
                plage_bary.append([np.nan]*4)
            
            sub_table = table_spot.loc[table_spot['time_index']==t]
            sub_table = sub_table.sort_values(by='f',ascending=False).reset_index(drop=True)
            
            if len(sub_table):
                mu_mean = np.sum(sub_table['w_mean']*sub_table['mu_mean'])/np.sum(sub_table['w_mean'])
                v_mean = np.sum(sub_table['w_mean']*sub_table['v_mean'])/np.sum(sub_table['w_mean'])
                
                dmu_bary = mu_mean - sub_table.loc[0,'mu_mean']
                dv_bary = v_mean - sub_table.loc[0,'v_mean']
                
                spot_bary.append([sub_table.loc[0,'v_mean']/1000, sub_table.loc[0,'mu_mean'], dv_bary/1000, dmu_bary])
            else:
                spot_bary.append([np.nan]*4)  
            
        plage_bary = np.array(plage_bary)
        spot_bary = np.array(spot_bary)
        
        self.table[['plage_bary_v','plage_bary_mu','plage_bary_dv','plage_bary_dmu']] = plage_bary 
        self.table[['spot_bary_v','spot_bary_mu','spot_bary_dv','spot_bary_dmu']] = spot_bary
        
    def plot_fill_mu(self,bins=5):
        
        if type(bins)==int:
            bins=np.linspace(0,1,bins+1)
        else:
            bins = np.array(bins)

        tab = self.table
        plage_all = self.plage_all
        spot_all = self.spot_all

        stack_plage = []
        stack_spot = []
        for i in tqdm(np.arange(len(tab))):
            for df,save in zip([plage_all,spot_all],[stack_plage,stack_spot]):
                df = df.loc[df['time_index']==i]
                if len(df):
                    mu_std = 0.5*(df['mu_std_sup']+df['mu_std_inf'])
                    mu_mean = np.hstack([[float(i)]*int(j) for i,j in zip(df['mu_mean'],df['f'])])
                    mu_std = np.hstack([[float(i)]*int(j) for i,j in zip(mu_std,df['f'])])
                    mu = np.random.randn(len(mu_mean))
                    mu*=mu_std
                    mu+=mu_mean
                    stat,dust = np.histogram(mu,bins=bins)
                else:
                    stat = np.zeros(len(bins)-1)
                save.append(stat)
        stack_plage=np.array(stack_plage)
        stack_spot=np.array(stack_spot)

        stack_plage = stack_plage*100/(np.pi*np.array(tab['radii'])**2)[:,np.newaxis]
        stack_spot = stack_spot*100/(np.pi*np.array(tab['radii'])**2)[:,np.newaxis]

        ftot_plage = np.sum(stack_plage,axis=1)
        ftot_spot = np.sum(stack_spot,axis=1)

        plt.figure(figsize=(18,7))
        plt.subplot(2,1,1)
        plt.plot(stack_plage,lw=1)
        plt.plot(ftot_plage,color='k',lw=1.5)
        plt.ylim(-0.01,None)
        ax = plt.gca()

        plt.subplot(2,1,2,sharex=ax)
        plt.plot(stack_spot,lw=1)
        plt.plot(ftot_spot,color='k',lw=1.5)
        plt.ylim(-0.01,None)

        plt.figure(figsize=(13,6))
        plt.subplot(1,2,1)
        plt.plot(0.5*(bins[0:-1]+bins[1:]),np.sum(stack_plage,axis=0)/np.sum(stack_plage)*100,marker='o',color='r',label='Plage')
        plt.plot(0.5*(bins[0:-1]+bins[1:]),np.sum(stack_spot,axis=0)/np.sum(stack_spot)*100,marker='o',color='b',label='Spot')
        plt.xlabel(r'$\mu$',fontsize=16)
        plt.ylabel('P [%]',fontsize=16)
        plt.xlim(-0.05,1.05)
        plt.legend()
        plt.grid()
        plt.subplot(1,2,2)
        plt.plot(0.5*(bins[0:-1]+bins[1:]),np.cumsum(np.sum(stack_plage,axis=0)/np.sum(stack_plage)*100),marker='o',color='r',label='Plage')
        plt.plot(0.5*(bins[0:-1]+bins[1:]),np.cumsum(np.sum(stack_spot,axis=0)/np.sum(stack_spot)*100),marker='o',color='b',label='Spot')
        plt.xlabel(r'$\mu$',fontsize=16)
        plt.ylabel('P [%]',fontsize=16)
        plt.xlim(-0.05,1.05)
        plt.legend()
        plt.grid()
        
        return stack_plage, stack_spot

                    
    def plot_dist_spatial(self,index=0,times=None,plage_visible=True,spot_visible=True):
        table_plage = self.plage_all.copy()
        table_spot = self.spot_all.copy()

        if times is not None:
            index = myf.find_nearest(self.table.jdb,myf.conv_time([times])[0])[0][0]

        plt.figure(figsize=(18,6))

        plt.scatter(table_plage.v_mean,table_plage.mu_mean,s=table_plage.w_mean*100,color='grey',alpha=0.1)
        plt.scatter(table_spot.v_mean,table_spot.mu_mean,s=table_spot.w_mean*1000,color='k',alpha=0.5)
        
        #plages
        sub_table = table_plage.loc[table_plage['time_index']==index]
        sub_table = sub_table.sort_values(by='f',ascending=False).reset_index(drop=True)
        


        if len(sub_table):
            mu_mean = np.sum(sub_table['w_mean']*sub_table['mu_mean'])/np.sum(sub_table['w_mean'])
            v_mean = np.sum(sub_table['w_mean']*sub_table['v_mean'])/np.sum(sub_table['w_mean'])
            
            for mu,v in zip(np.array(sub_table['mu_mean']),np.array(sub_table['v_mean'])):
                plt.plot([v_mean,v],[mu_mean,mu],color='r',zorder=2,alpha=0.4)
            
            plt.plot([v_mean,sub_table.loc[0,'v_mean']],[mu_mean,sub_table.loc[0,'mu_mean']],color='orange',lw=4,marker='o',zorder=1,label='largest plage')
        
            plt.scatter([v_mean],[mu_mean],color='r',zorder=10,ec='k',label='plage bary')

        #spot
        sub_table = table_spot.loc[table_spot['time_index']==index]
        sub_table = sub_table.sort_values(by='f',ascending=False).reset_index(drop=True)
        
        if len(sub_table):
            mu_mean = np.sum(sub_table['w_mean']*sub_table['mu_mean'])/np.sum(sub_table['w_mean'])
            v_mean = np.sum(sub_table['w_mean']*sub_table['v_mean'])/np.sum(sub_table['w_mean'])
        
            for mu,v in zip(np.array(sub_table['mu_mean']),np.array(sub_table['v_mean'])):
                plt.plot([v_mean,v],[mu_mean,mu],color='b',zorder=2,alpha=0.4)
            
            plt.plot([v_mean,sub_table.loc[0,'v_mean']],[mu_mean,sub_table.loc[0,'mu_mean']],color='cyan',lw=4,marker='o',zorder=1,label='largest spot')
            
            plt.scatter([v_mean],[mu_mean],color='b',zorder=10,ec='k',label='spot bary')

        plt.xlabel('Velocity [km/s]',fontsize=15)
        plt.ylabel(r'$\mu$ angle',fontsize=15)
        plt.legend()

    def plot_regions(self):
        plt.figure(figsize=(18,6))
        plt.scatter(self.plage_all['time'],self.plage_all['long_car'],c=self.plage_all['mu_mean'],cmap='brg',alpha=0.3) 
        plt.scatter(self.spot_all['time'],self.spot_all['long_car'],c=self.spot_all['lat'],cmap='seismic',ec='k',vmin=-40,vmax=40,s=self.spot_all['f'],zorder=500) ; ax = plt.colorbar(pad=0)
        
        time = np.linspace(np.min(self.table['jdb']),np.max(self.table['jdb']),20000)
        
        for j in np.array(self.table['jdb']):
            
            plt.plot([j,j],[0,360],color='k',alpha=0.05)
        
        plt.scatter(time,long_left(time),color='k',marker='o',s=1)
        plt.scatter(time,long_right(time),color='k',marker='o',s=1)
        #plt.scatter(self.table['jdb'],self.table['long_car_right'],color='k',marker='s')
        
        try:
            dico = self.spot_table
            for num, time_i0, time_i1, long_i0, long_i1 in zip(dico['spot_nb'],dico['time_first'],dico['time_last'],dico['long_car_first'],dico['long_car_last']):
                segment = myc.tableXY([time_i0,time_i1],[long_i0,long_i1])
                segment.null()
                segment.myscatter(num=False,liste=[int(num)]*2,alpha=0,factor=500)
                segment.plot(color='k',fmt='kx-.',alpha=0.5)
        except:
            pass
        
        plt.xlabel('Jdb - 2,400,000 [days]',fontsize=15)
        plt.ylabel('Carrington longitude [°]',fontsize=15)
        plt.ylim(0-2,360+2)
        plt.xlim(np.min(self.table.jdb)-2,np.max(self.table.jdb)+2)
        
        ax.ax.set_ylabel('Spot latitude [°]',fontsize=15)
        plt.subplots_adjust(left=0.05,right=1.1,top=0.95,bottom=0.1)
        plt.savefig('/Users/cretignier/Documents/Sun_fits/SDO_AI1700/Regions_SDO.png')
        

    def stack_images(self,index=None,times=None):
        
        if (index is None)&(times is None):
            liste = np.arange(len(self.table))
        elif (times is not None):
            if type(index)==list:
                times = get_times(times)
            liste = myf.find_nearest(np.array(self.table.jdb),times)[0]
        else:
            if type(index)==list:
                liste = np.arange(index[0],index[1],1)
            else:
                liste = index
        
        sub_table = self.table.loc[liste]

        all_product = []
        for i in tqdm(liste):
            self.process_image(index=i, region_loc=False)
            all_product.append([self.image, self.limb_law, self.image_flat, self.mask_spot, self.mask_plage])
        all_product = np.array(all_product)

        jdb = np.array(sub_table.jdb)
        ut = np.array(sub_table.UT)
        
        image =  all_product[:,0,:,:]
        limb_law =  all_product[:,1,:,:]
        image_flat =  all_product[:,2,:,:]
        mask_spot =  all_product[:,3,:,:]
        mask_plage =  all_product[:,4,:,:]
        
        med_flat = np.nanmedian(image_flat,axis=0)/100
        image_flat /= med_flat
        
        self.all_product = all_product
        
        mask_star = (med_flat==med_flat).astype('float')
        mask_star[mask_star==0] = np.nan
        
        im = image_flat*limb_law
        
        plt.figure(figsize=(10,12))
        plt.subplot(2,2,1)
        plt.imshow(np.mean(mask_plage,axis=0)*mask_star)  
        plt.title('N = %.0f | %.0f - %.0f'%(len(jdb),jdb[0],jdb[-1]))
        myf.only_axis()
        plt.subplot(2,2,2)
        plt.title('%s - %s'%(ut[0][0:10],ut[-1][0:10]))
        plt.imshow(np.mean(mask_spot,axis=0)*mask_star)  
        myf.only_axis()

        maxi1 = np.argmax(np.std(np.std(mask_plage,axis=1),axis=1))
        maxi2 = np.argmax(np.std(np.std(mask_spot,axis=1),axis=1))

        print(' [INFO] Maxi plages detected at : %s'%(ut[maxi1]))
        print(' [INFO] Maxi spots detected at : %s'%(ut[maxi2]))
        
        plt.subplot(2,2,3)
        self.process_image(index=liste[maxi1],Plot=True)
        plt.title(ut[maxi1])
        myf.only_axis()

        plt.subplot(2,2,4)
        self.process_image(index=liste[maxi2],Plot=True)
        plt.title(ut[maxi2])
        myf.only_axis()

        plt.subplots_adjust(hspace=0.2,wspace=0,left=0.06,right=0.96,top=0.96,bottom=0.06)
        
        
    def plot_images(self, spot_nb=None, plage_nb=None):
        liste = np.arange(len(self.table))
        ut = np.array(self.table.UT)
        
        plt.figure(figsize=(20,20))
        for i in tqdm(liste):
            if i<15:
                plt.subplot(4,4,i+1)
                self.process_image(index=i, Plot=True, title=ut[i][0:10])
        plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05,hspace=0.40)

    def zones(self, cutoff1=0.1, cutoff2=0.0001,cutoff3=2.3,cutoff4=2,cutoff5=2.8,cutoff6=17.5):#marina functions
        
        limit1=self.table.plage_fill
        limit2=100*self.table.spot_fill/(self.table.spot_fill_w+self.table.plage_fill)
        self.quiet =  np.array(self.table.jdb[(limit2<cutoff2)&(limit1<cutoff1)])
        self.plage_dom=  np.array(self.table.jdb[(limit1<cutoff3)&(limit2<cutoff4) &(limit2>cutoff2)])
        self.spot_dom =  np.array(self.table.jdb[(limit1<cutoff5)&(limit2<cutoff6) &(limit2>cutoff4)])

    def create_groups(self, cutoff1=2.5, cutoff2=0.5):
        
        limit1 = self.table.plage_fill
        limit2 = 100*self.table.spot_fill/(self.table.spot_fill+self.table.plage_fill)

        self.quiet =  np.array(self.table.jdb[(limit1<cutoff1)&(limit2<cutoff2)])
        self.plage_dom=  np.array(self.table.jdb[limit1>cutoff1])
        self.spot_dom =  np.array(self.table.jdb[limit2>cutoff2])

    def sub_groups(self,treshold_plage=0.50,treshold_spot=0.05): #marina functions
        
        properties = []
        for t in np.unique(self.plage_dom):
            if len(self.plage_all['time']==t)!=0: 
                sub_table = self.plage_all.loc[self.plage_all['time']==t]
                sub_table = sub_table.reset_index(drop=True)
                largest_fill=sub_table['f'][0]
                
                sum_plage_fill=np.sum(self.plage_all.loc[self.plage_all['time']==t]['f'])
                sum_spot_fill=np.sum(self.spot_all.loc[self.spot_all['time']==t]['f'])
                criterion= largest_fill/(sum_plage_fill+sum_spot_fill)
                if criterion>treshold_plage:
                    vmean_plage=np.array(sub_table['v_mean'])[0]
                    mumean_plage=np.array(sub_table['mu_mean'])[0]
                    properties.append([vmean_plage,mumean_plage])      
                else:
                    properties.append([np.nan,np.nan])
            else:
                print('No active region for this date')
                    
        vmean_plage,mumean_plage = np.array(properties).T
        right_vboundary=np.nanmax(vmean_plage)/2
        left_vboundary=np.nanmin(vmean_plage)/2
            
        self.plage_left=np.array(self.plage_dom[(vmean_plage<left_vboundary)])
        self.plage_right=np.array(self.plage_dom[(vmean_plage>right_vboundary)])
        self.plage_center=np.array(self.plage_dom[(vmean_plage>=left_vboundary)& (vmean_plage<=right_vboundary)])

        properties_spot=[]
                
        for t in np.unique(self.spot_dom):
            if len(self.spot_all['time']==t)!=0: 
                sub_table = self.spot_all.loc[self.spot_all['time']==t]
                sub_table = sub_table.reset_index(drop=True)
                largest_fill=sub_table['f'][0]
                
                sum_plage_fill=np.sum(self.plage_all.loc[self.plage_all['time']==t]['f'])
                sum_spot_fill=np.sum(self.spot_all.loc[self.spot_all['time']==t]['f'])
                criterion= largest_fill/(sum_plage_fill+sum_spot_fill)
                if criterion>treshold_spot:
                    vmean_spot=np.array(sub_table['v_mean'])[0]
                    mumean_spot=np.array(sub_table['mu_mean'])[0]
                    properties_spot.append([vmean_spot,mumean_spot])      
                else:
                    properties_spot.append([np.nan,np.nan])
            else:
                print('No active region for this date')
            
        vmean_spot,mumean_spot = np.array(properties_spot).T

        right_sboundary=np.nanmax(vmean_spot)/2
        left_sboundary=np.nanmin(vmean_spot)/2
        
        self.spot_left=np.array(self.spot_dom[(vmean_spot<left_sboundary) ])
        self.spot_right=np.array(self.spot_dom[(vmean_spot>right_sboundary)])
        self.spot_center=np.array(self.spot_dom[(vmean_spot>=left_sboundary)&(vmean_spot<=right_sboundary)])

    def north_south_computation(self):

        plage = self.plage_all.copy()
        spot = self.spot_all.copy()

    def load_yarara(self,ins='HARPN'):
        table_yarara = pd.read_pickle(root+'/Yarara/Sun/data/s1d/'+ins+'/WORKSPACE/Analyse_summary.p')
        table_yarara_activity = pd.read_pickle(root+'/Yarara/Sun/data/s1d/'+ins+'/WORKSPACE/Analyse_activity_proxy.p')

        match = myf.match_nearest(self.table.jdb,np.array(table_yarara['jdb'])-0.5)
        self.table_yarara = table_yarara.loc[match[:,1].astype('int')].reset_index(drop=True)
        self.table_yarara['index_sdo'] = match[:,0].astype('int')
        sub_table = self.table.loc[match[:,0].astype('int')].reset_index(drop=True)
        sub_table['jdb_sdo'] = sub_table['jdb']
        sub_table = sub_table.drop(columns=['jdb'])

        self.table_yarara = pd.concat([self.table_yarara,sub_table],axis=1)

        if False:
            self.yarara_ca2k = table_yarara_activity['CaIIK']['flux']
            med_ca2k = np.median(self.yarara_ca2k,axis=0)

            self.yarara_ca2h = table_yarara_activity['CaIIH']['flux']
            med_ca2h = np.median(self.yarara_ca2h,axis=0)


    def save_database(self):

        self.table['radii'] = self.radii
        self.table['sizes'] = self.sizes
        self.table['center_y'] = self.center_y
        self.table['center_x'] = self.center_x
        self.table['nb_pixels'] = self.nb_pixels
        self.table['bolometric'] = self.bolometric
        self.table.to_csv(directory+'/'+self.filter+'/database_filled.csv')

        if len(self.plage_all.dropna()):
            pickle.dump({
                'plage':self.plage_all,
                'spot':self.spot_all,
                'spot_table':self.spot_table},
                open(directory+'/'+self.filter+'/database_active_regions.p','wb'))
        
        if len(self.datacube_table):
            pickle.dump(self.datacube_table,
                open(directory+'/'+self.filter+'/datacube_active_regions.p','wb'))

        print(' [INFO] Database %s saved !'%(self.filter))

    def load_closest_sdo(self, index=0, max_diff=3, filt='SDO_AI1700', stretch=True, segmentation_mask={}):
        if self.instrument!='SDO':
            jdb = self.table.loc[index,'jdb']
            self.sdo = sun_images_timeseries([jdb-0.1,jdb+0.1], filt=filt, dt=1, check_database=False)
            self.sdo.verbose = self.verbose

            if len(self.sdo.table):
                self.sdo.process_image(index=0,Plot=False,region_loc=False)
                delta_time = self.times[index] - np.array(self.sdo.table['jdb'])

                radius1 = self.radii[index]
                radius2 = self.sdo.radii[0]

                delta_pix = int(np.round(2*radius1/(27.27/2)*delta_time,0))

                if stretch:
                    stretching = radius1/radius2
                    new_size = int(self.sdo.sizes[0]*stretching)
                    new_size = int(new_size/2)*2 #even number
                    diff = new_size - self.sizes[index]
                    
                    im = Image.fromarray(np.array([255*self.sdo.mask_plage.astype('int')]*4,dtype=np.uint8).transpose(1,2,0))
                    im = np.array(im.resize((new_size,new_size)))
                    mask_plage_resized = match_crop(im[:,:,0],diff).astype('bool')

                    im = Image.fromarray(np.array([255*self.sdo.mask_spot.astype('int')]*4,dtype=np.uint8).transpose(1,2,0))
                    im = np.array(im.resize((new_size,new_size)))
                    mask_spot_resized = match_crop(im[:,:,0],diff).astype('bool')

                    self.mask_plage = np.roll(mask_plage_resized,delta_pix,axis=1)*(~np.isnan(self.r_map))
                    self.mask_spot = np.roll(mask_spot_resized,delta_pix,axis=1)*(~np.isnan(self.r_map))
                
                mask_quiet = ~((self.mask_spot)|(self.mask_plage))
                mask_quiet[self.mu_map<0.1] = 0
                intersection = self.mask_spot&self.mask_plage
                self.mask_spot = self.mask_spot&(~intersection)
                self.mask_plage = self.mask_plage&(~intersection)
                self.mask_quiet = mask_quiet
                print('\n [INFO] SDO segmentation loaded')
            else:
                self.mask_plage = np.zeros(np.shape(self.image)).astype('bool')
                self.mask_spot = np.zeros(np.shape(self.image)).astype('bool')
                self.mask_quiet = np.zeros(np.shape(self.image)).astype('bool')
                print('\n [ERROR] SDO segmentation not loaded')
            
            self.mask_filament = self.mask_quiet*0
            self.mask_fibril = self.mask_quiet*0

            for kw in segmentation_mask.keys():
                if kw=='spot':
                    self.mask_spot = segmentation_mask['spot']
                if kw=='plage':
                    self.mask_plage = segmentation_mask['plage']
                if kw=='fibril':
                    self.mask_fibril = segmentation_mask['fibril']
                if kw=='filament':
                    self.mask_filament = segmentation_mask['filament']
        
    
    def extract_spectra_datacube(self, quiet_vbin=np.linspace(-2,2,9), quiet_mubin=np.linspace(0,1,11), force_reduction=False):
        
        time = self.time
        ut = self.table.loc[self.index,'UT']
        grid_v = quiet_vbin
        grid_mu = quiet_mubin

        if (ut not in list(self.datacube_table.keys()))|(not force_reduction):
            v = np.ravel(self.v_map)
            mu = np.ravel(self.mu_map)

            group,binned,total = myf.ndim_binning(np.array([v,mu]),bins=[grid_v,grid_mu])
            group2d = np.reshape(group,np.shape(self.mask_spot))
            
            table = []
            flat_spectra = []
            spectra = []

            for c,mask in enumerate([self.mask_spot, self.mask_plage, self.mask_quiet, self.mask_filament, self.mask_fibril, self.mask_network]):
                mask_type = ['S','P','Q','F','B','N'][c]
                mask_label = ['spot','plage','quiet','filament','fibril','network'][c] 
                if np.sum(mask):
                    if mask_type=='Q':
                        group2_region = np.unique(group2d*mask)
                        group2_region = group2_region[~np.isnan(group2_region)]
                        group2_region = group2_region[group2_region!=0]
                        for g in tqdm(np.unique(group2_region)):
                            mask_loc = (group2d==g)
                            mask_tot = mask&mask_loc
                            nb = np.nansum(mask_tot)
                            y,x = np.where(mask_tot)
                            y_m = np.nanmean(y)
                            x_m = np.nanmean(x)
                            r_m = np.nanmean(self.r_map[mask_tot])
                            v_m = np.nanmean(self.v_map[mask_tot])
                            mu_m = np.nanmean(self.mu_map[mask_tot])
                            
                            table.append(np.array([nb, mask_type, time, v_m, mu_m, x_m, y_m, r_m])[:,np.newaxis].T)
                            flat_spectra.append(np.sum(self.image_flat_raw[mask_tot],axis=0))
                            spectra.append(np.sum(self.image_raw[mask_tot],axis=0))
                    else:
                        nb = np.ones(np.sum(mask))
                        mask_type_m = [mask_type]*np.sum(mask)
                        time_m = [time]*np.sum(mask)
                        x_m,y_m = np.where(mask)
                        r_m = self.r_map[mask]
                        v_m = self.v_map[mask]
                        mu_m = self.mu_map[mask]

                        flat_spectra.append(self.image_flat_raw[mask])
                        spectra.append(self.image_raw[mask])
                        table.append(np.array([nb, mask_type_m, time_m, v_m, mu_m, x_m, y_m, r_m]).T)

                print('\n [INFO] Datacube spectra %s extracted'%(mask_label))
            
            if len(table):
                table = np.vstack(table)
                flat_spectra = np.vstack(flat_spectra)/(table[:,0].astype('float'))[:,np.newaxis]
                spectra = np.vstack(spectra)/(table[:,0].astype('float'))[:,np.newaxis]

                flat_spectra = flat_spectra.astype('float32')
                spectra = spectra.astype('float32')

                self.datacube_table[ut] = {'table':table,'flat_spectra':flat_spectra,'spectra':spectra,'metadata':{'creation_date':datetime.datetime.now().isoformat()}}
                self.table.loc[self.index,'already_processed'] = 1

                print(' [INFO] Nb spectra with spots extracted : %.0f'%(np.sum(table[:,1]=='S')))
                print(' [INFO] Nb spectra with plages extracted : %.0f'%(np.sum(table[:,1]=='P')))
                print(' [INFO] Nb spectra with filaments extracted : %.0f'%(np.sum(table[:,1]=='F')))
                print(' [INFO] Nb spectra with network extracted : %.0f'%(np.sum(table[:,1]=='N')))

        else:
            print('\n [INFO] Extraction already found in the database')
    
    def merge_table_datacube(self):

        print(' [INFO] Merging of the datacube table %s'%(self.filter))

        #table info
        stacked_table = []
        if os.path.exists(directory+'/'+self.filter+'/datacube_active_regions_table.p'):
            old_stacked_table = pd.read_pickle(directory+'/'+self.filter+'/datacube_active_regions_table.p')
            old_stacked_table = np.array(old_stacked_table)
        else:
            old_stacked_table = []

        for t in list(self.datacube_table.keys()):
            if 'table' in list(self.datacube_table[t]):
                stacked_table.append(self.datacube_table[t]['table'])
                del self.datacube_table[t]['table']
        stacked_table = np.vstack(stacked_table)

        if len(old_stacked_table):
            mask_update = np.ones(len(old_stacked_table)).astype('bool')
            for t in np.unique(stacked_table[:,2]):
                mask_update = mask_update&(old_stacked_table[:,2].astype('float')!=float(t))

            stacked_table = np.vstack([old_stacked_table[mask_update],stacked_table])
        else:
            mask_update = None

        tab = pd.DataFrame(stacked_table, columns=['nb','code','jdb','v','mu','x','y','r'])
        tab['nb'] = tab['nb'].astype('float').astype('int')
        tab['x'] = tab['x'].astype('float').astype('int')
        tab['y'] = tab['y'].astype('float').astype('int')
        tab['r'] = tab['r'].astype('float').astype('int')
        tab['jdb'] = tab['jdb'].astype('float')
        tab['v'] = tab['v'].astype('float')
        tab['mu'] = tab['mu'].astype('float')

        print(' [INFO] Number of spectra collected with spots : %.0f'%(np.sum(tab['code']=='S')))
        print(' [INFO] Number of spectra collected with plages : %.0f'%(np.sum(tab['code']=='P')))
        print(' [INFO] Number of spectra collected with network : %.0f'%(np.sum(tab['code']=='N')))

        pickle.dump(tab,open(directory+'/'+self.filter+'/datacube_active_regions_table.p','wb'))


        #spectra
        if os.path.exists(directory+'/'+self.filter+'/datacube_active_regions_spectra.npy'):
            stacked_spec = np.load(directory+'/'+self.filter+'/datacube_active_regions_spectra.npy')
            if mask_update is not None:
                stacked_spec = stacked_spec[mask_update]
            stacked_spec = list(stacked_spec)
        else:
            stacked_spec = []

        for t in list(self.datacube_table.keys()):
            if 'spectra' in list(self.datacube_table[t].keys()):
                stacked_spec.append(self.datacube_table[t]['spectra'])
                del self.datacube_table[t]['spectra']
        self.datacube_stacked_spectra = np.vstack(stacked_spec)
        np.save(directory+'/'+self.filter+'/datacube_active_regions_spectra.npy',self.datacube_stacked_spectra.astype('float32'))

        #spectra flat
        if os.path.exists(directory+'/'+self.filter+'/datacube_active_regions_flat_spectra.npy'):
            stacked_spec_flat = np.load(directory+'/'+self.filter+'/datacube_active_regions_flat_spectra.npy')
            if mask_update is not None:
                stacked_spec_flat = stacked_spec_flat[mask_update]
            stacked_spec_flat = list(stacked_spec_flat)
        else:
            stacked_spec_flat = []

        for t in list(self.datacube_table.keys()):
            if 'flat_spectra' in list(self.datacube_table[t].keys()):
                stacked_spec_flat.append(self.datacube_table[t]['flat_spectra'])
                del self.datacube_table[t]['flat_spectra']
        self.datacube_stacked_flat_spectra = np.vstack(stacked_spec_flat)    
        np.save(directory+'/'+self.filter+'/datacube_active_regions_flat_spectra.npy',self.datacube_stacked_flat_spectra.astype('float32'))

        #save the empty datacube table 
        pickle.dump(self.datacube_table,open(directory+'/'+self.filter+'/datacube_active_regions.p','wb'))
        

    def stack_spectra_datacube(self,bins_v=1,bins_mu=10,mu_min=0.0,ordering='mu',file_ext='flat',reference='quiet',rotation_removed=False,fignum=1):

        header = fits.open(glob.glob(directory+'/'+self.filter+'/datacubes/spectro*')[0])[0].header
        table = pd.read_pickle(directory+'/'+self.filter+'/datacube_active_regions_table.p')
        spectra_flat = np.load(directory+'/'+self.filter+'/datacube_active_regions_flat_spectra.npy')
        spectra = np.load(directory+'/'+self.filter+'/datacube_active_regions_spectra.npy')
        filter_spec = self.filter.split('_')[-1]

        tab = {}
        spec = {}
        spec_flat = {}

        types = np.array(['Q','S','P','F','N'])

        for c in types:
            mask = (table['code']==c)
            if sum(mask):
                tab[c] = table[mask]
                spec[c] = spectra[mask]
                spec_flat[c] = spectra_flat[mask]
        del spectra_flat,spectra,table,mask

        bin_mu = np.linspace(0,1,bins_mu+1)
        bin_v = np.linspace(-2,2,bins_v+1)

        ref = 1
        nb = len(spec['Q'][0])
        wave_center = header['WAVELNTH']
        dwave = {'MEUDON_CaIIK':0.093,'MEUDON_CaIIH':0.093,'MEUDON_Ha':0.155,'MEUDON_Hb':0.116}[self.filter]
        wavelength = np.linspace(wave_center-nb/2*dwave,wave_center+nb/2*dwave,nb)

        self.debug = {}

        types = types[np.in1d(types,list(tab.keys()))]

        for n,c in enumerate(types):

            if ordering=='v':
                group,matrix,tot = myf.ndim_binning(
                    array=np.array([tab[c]['mu'],tab[c]['v']]),
                    bins=[bin_mu,bin_v],
                    border='left'
                    )            
            else:
                group,matrix,tot = myf.ndim_binning(
                    array=np.array([tab[c]['v'],tab[c]['mu']]),
                    bins=[bin_v,bin_mu],
                    border='left',
                    )
            spec_stacked = []
            spec_stacked_std = []

            for counter,g in enumerate(np.sort(np.unique(group))):
                if (file_ext!='')&(c!='Q'):
                    sub = myc.table(spec_flat[c][group==g])
                else:
                    sub = myc.table(spec[c][group==g])

                if rotation_removed:
                    shift = np.array(tab[c][group==g]['v']/3e5*wave_center)
                    print(' [INFO] Group mu = %.2f (%.2f/%.2f)'%(matrix[counter][1],np.mean(shift),np.std(shift)))
                    sub.interp1d(wavelength,shift,replace=True)
                
                spec_stacked.append(np.nanmean(sub.table.astype('float64'),axis=0))
                spec_stacked_std.append(myf.mad(sub.table.astype('float64'),axis=0))

            spec_stacked = np.array(spec_stacked)
            spec_stacked_std = np.array(spec_stacked_std)

            if (c=='Q'):
                #continuum = {'Ha':17.0,'CaIIH':4.0,'CaIIK':3.5}[filter_spec]
                #ref = (1/continuum)*np.min(spec_stacked[np.argmax(matrix[:,1])]) #bottom of CaII at 3% of the continuum
                ref = (1/100)
            else:
                ref = 100
                spec_stacked[matrix[:,1]<mu_min] = np.nan
                spec_stacked_std[matrix[:,1]<mu_min] = np.nan

            self.debug[c] = {'spec':spec_stacked,'spec_std':spec_stacked_std}
            
            spec_stacked/=ref
            spec_stacked_std/=ref

            dw = 2.3

            plt.figure(int(fignum),figsize=(18,12))

            test = myc.table(spec_stacked)
            ax = plt.gca()
            plt.subplot(3,len(types),n+1)
            plt.title('%s (spatial mean)'%({'P':'plage','S':'spot','Q':'quiet','F':'filament','N':'network'}[c]),fontsize=14)
            plt.xlim(header['WAVELNTH']-dw,header['WAVELNTH']+dw)
            test.plot(x=wavelength,color=matrix[:,1],cmap='copper',new=False,vmin=0,vmax=1,color_label=r'$\mu$',fontsize=14)
            if c=='Q':
                plt.ylabel(r'$I_{quiet}(\lambda,\mu)$ [%]',fontsize=14)
                plt.ylim(0,[130,20][filter_spec!='Ha'])
                plt.tick_params(axis='both', labelsize=12)  
                #plt.ylim(0,continuum*3)
            else:
                plt.ylabel(r'$I(\lambda,\mu)$ / $I_{quiet}(\lambda,\mu)$',fontsize=14)
                plt.ylim(0,[1.3,4.3][filter_spec!='Ha'])
                plt.axhline(y=1,color='k',ls=':')
                plt.tick_params(axis='both', labelsize=12)  
            plt.xlabel(r'Wavelength $\lambda$ [$\AA$]',fontsize=14)

            test = myc.table(spec_stacked_std)
            ax = plt.gca()
            plt.subplot(3,len(types),n+1+len(types))
            plt.title('%s (spatial disp.)'%({'P':'plage','S':'spot','Q':'quiet','F':'filament','N':'network'}[c]),fontsize=14)
            plt.xlim(header['WAVELNTH']-dw,header['WAVELNTH']+dw)
            test.plot(x=wavelength,color=matrix[:,1],cmap='copper',new=False,vmin=0,vmax=1,color_label=r'$\mu$',fontsize=14)
            if c=='Q':
                plt.ylabel(r'$I_{quiet}(\lambda,\mu)$ [%]',fontsize=14)
                plt.ylim(0,[130,np.sqrt(20)][filter_spec!='Ha'])
                plt.tick_params(axis='both', labelsize=12)  
            else:
                plt.ylabel(r'$I(\lambda,\mu)$ / $I_{quiet}(\lambda,\mu)$',fontsize=14)
                plt.ylim(0,[1.3,4.3][filter_spec!='Ha'])
                plt.axhline(y=1,color='k',ls=':')
                plt.tick_params(axis='both', labelsize=12)  
            plt.xlabel(r'Wavelength $\lambda$ [$\AA$]',fontsize=14)

            if c!='Q':
                test = myc.table((spec_stacked-1)/spec_stacked_std)
                plt.subplot(3,len(types),n+1+len(types)*2)
                plt.title('%s'%({'P':'plage','S':'spot','Q':'quiet','F':'filament','N':'network'}[c]),fontsize=14)
                plt.xlim(header['WAVELNTH']-dw,header['WAVELNTH']+dw)
                test.plot(x=wavelength,color=matrix[:,1],cmap='copper',new=False,vmin=0,vmax=1,color_label=r'$\mu$',fontsize=14)
                plt.axhline(y=0,ls=':',color='k')
                plt.ylabel('mean/disp.',fontsize=14)
                plt.tick_params(axis='both', labelsize=12)  
                plt.xlabel(r'Wavelength $\lambda$ [$\AA$]',fontsize=14)
            

            plt.subplots_adjust(left=0.06,right=0.97,hspace=0.45,wspace=0.45,bottom=0.08,top=0.95)
            plt.savefig(directory+'/'+self.filter+'/Profiles_%s_mu.pdf'%(self.filter.split('_')[-1]))

            all_profiles = {'flux':spec_stacked,'flux_std':spec_stacked_std,'wave':wavelength,'mu':matrix[:,1]}

            pickle.dump(all_profiles, open(directory+'/'+self.filter+'/Stacked_profiles_%s.p'%({'P':'plage','S':'spot','Q':'quiet','F':'filament','N':'network'}[c]),'wb'))

            amp = []
            wid = []
            norm = [] 
            offset = [] 
            center = []
            for s,err_s in zip(spec_stacked,spec_stacked_std):
                test = myc.tableXY((wavelength-wave_center)*3e5/wave_center,s,err_s[0]*np.ones(len(s)))
                test.clip(min=[-150,None],max=[150,None])
                if c=='Z':
                    if not np.random.choice([0,1,2,3]):
                        self.debug = test
                        pouet
                if not len(test.x):
                    norm.append(np.nan)
                    amp.append([np.nan,np.nan])
                    wid.append([np.nan,np.nan])
                    offset.append([np.nan,np.nan])
                    center.append([np.nan,np.nan])
                else:
                    norm.append(np.nanmax(test.y))
                    test.yerr/=norm[-1]
                    test.y/=norm[-1]
                    test.fit_gaussian(guess=[1,0,5,0.5],maxi=[None,None,None,None],Plot=False)
                    off = np.mean(np.hstack([test.y[0:5],test.y[-5:]]))
                    off_suz, amp_suz, cen_suz, wid_suz = test.fit_moments()

                    if test.params['amp'].stderr is not None:
                        if True: #asked by suzanne
                            amp.append([amp_suz,abs(0.01*amp_suz)])
                            wid.append([wid_suz,abs(0.01*wid_suz)])
                            offset.append([off_suz,abs(0.01*off_suz)])
                            center.append([cen_suz,abs(0.01*cen_suz)])
                        else:
                            amp.append([test.params['amp'].value,int(c!='Q')*test.params['amp'].stderr])
                            wid.append([test.params['wid'].value,int(c!='Q')*test.params['wid'].stderr])
                            offset.append([off,int(c!='Q')*test.params['offset'].stderr])
                            center.append([test.params['cen'].value,int(c!='Q')*test.params['cen'].stderr])
                    else:
                        amp.append([np.nan,np.nan])
                        wid.append([np.nan,np.nan])
                        offset.append([np.nan,np.nan])
                        center.append([np.nan,np.nan])

            norm = np.array(norm)
            amp = (np.array(amp)*norm[:,np.newaxis]).T
            wid = (np.array(wid)*2.355).T
            offset = (np.array(offset)*norm[:,np.newaxis]).T
            center = (np.array(center)).T

            if c=='Q':
                wid*=np.nan
                center*=np.nan
                amp*=np.nan
                offset*=np.nan

            amp = myc.tableXY(1-matrix[:,1],amp[0],amp[1])
            wid = myc.tableXY(1-matrix[:,1],wid[0],wid[1])
            offset = myc.tableXY(1-matrix[:,1],offset[0]-1,offset[1])
            center = myc.tableXY(1-matrix[:,1],center[0],center[1])
            
            amp.supress_nan()
            wid.supress_nan()
            offset.supress_nan()
            center.supress_nan()

            if c!='Q':
                plt.figure(int(fignum+1),figsize=(18,4))
                
                plt.subplot(1,4,2) ; plt.title('Amplitude',fontsize=16)
                axi = plt.gca()
                amp.fit_line(Draw=True,color={'P':'r','S':'b','Q':'k','F':'g','N':'g'}[c],info_printed=[],recenter=False)
                label = '%s%.2f %s %.2f $\cdot$ $(1-\mu)$'%(['$-$','','+'][1+int(np.sign(amp.lin_intercept_w))],abs(amp.lin_intercept_w),['$-$','','+'][1+int(np.sign(amp.lin_slope_w))],abs(amp.lin_slope_w))
                amp.plot(color={'P':'r','S':'b','Q':'k','F':'g','N':'g'}[c],label=label)
                plt.legend()
                plt.xlabel(r'$1-\mu$',fontsize=16)
                plt.ylabel(r'$I_{core}$ / $I_{quiet} - 1$',fontsize=16)
                plt.axhline(y=0,color='k',ls=':',alpha=0.1)
                plt.legend(fontsize=12)
                plt.xlim(0,0.7)
                plt.tick_params(axis='both', labelsize=16)  
                
                plt.subplot(1,4,3,sharex=axi) ; plt.title('Width',fontsize=16)
                wid.fit_line(Draw=True,color={'P':'r','S':'b','Q':'k','F':'g','N':'g'}[c],info_printed=[],recenter=False)
                label = '%s%.1f %s %.1f $\cdot$ $(1-\mu)$'%(['$-$','','+'][1+int(np.sign(wid.lin_intercept_w))],abs(wid.lin_intercept_w),['$-$','','+'][1+int(np.sign(wid.lin_slope_w))],abs(wid.lin_slope_w))
                wid.plot(color={'P':'r','S':'b','Q':'k','F':'g','N':'g'}[c],label=label)
                plt.xlabel(r'$1-\mu$',fontsize=16)
                plt.ylabel(r'FWHM [km/s]',fontsize=16)
                plt.legend(fontsize=12)
                plt.xlim(0,0.7)
                plt.tick_params(axis='both', labelsize=16)  
                
                plt.subplot(1,4,1,sharex=axi) ; plt.title('Offset',fontsize=16)
                plt.axhline(y=0,color='k',ls=':',alpha=0.1)
                offset.fit_line(Draw=True,color={'P':'r','S':'b','Q':'k','F':'g','N':'g'}[c],info_printed=[],recenter=False)
                label = '%s%.2f %s %.2f $\cdot$ $(1-\mu)$'%(['$-$','','+'][1+int(np.sign(offset.lin_intercept_w))],abs(offset.lin_intercept_w),['$-$','','+'][1+int(np.sign(offset.lin_slope_w))],abs(offset.lin_slope_w))
                offset.plot(color={'P':'r','S':'b','Q':'k','F':'g','N':'g'}[c],label=label)
                plt.xlabel(r'$1-\mu$',fontsize=16)
                plt.ylabel(r'$I_{wings}$ / $I_{quiet}  - 1$',fontsize=16)
                plt.legend(fontsize=12)
                plt.xlim(0,0.7)
                plt.tick_params(axis='both', labelsize=16)  
                
                plt.subplot(1,4,4,sharex=axi) ; plt.title('Center',fontsize=16)
                plt.axhline(y=0,color='k',ls=':',alpha=0.1)
                center.fit_line(Draw=True,color={'P':'r','S':'b','Q':'k','F':'g','N':'g'}[c],info_printed=[],recenter=False)
                label = '%s%.2f %s %.2f $\cdot$ $(1-\mu)$'%(['$-$','','+'][1+int(np.sign(center.lin_intercept_w))],abs(center.lin_intercept_w),['$-$','','+'][1+int(np.sign(center.lin_slope_w))],abs(center.lin_slope_w))
                center.plot(color={'P':'r','S':'b','Q':'k','F':'g','N':'g'}[c],label=label)
                plt.xlabel(r'$1-\mu$',fontsize=16)
                plt.ylabel(r'$\Delta v$ [km/s]',fontsize=16)
                plt.legend(fontsize=12)
                plt.xlim(0,0.7)
                plt.tick_params(axis='both', labelsize=16)  
                
                plt.subplots_adjust(wspace=0.3+0.1*int(filter_spec=='Ha'),left=0.06,right=0.98,bottom=0.15)
                plt.savefig(directory+'/'+self.filter+'/Gaussian_%s_mu.pdf'%(self.filter.split('_')[-1]))

    def SOAP_like(self, f=0.01, veq=2, ngrid=880, poly_deg_quiet=4, poly_deg_facula=4, poly_deg_spot=4, line='MEUDON_CaIIK',phase_step=20, var=[0]):

        
        quiet = pd.read_pickle(directory+'/'+line+'/Stacked_profiles_quiet.p')
        facula = pd.read_pickle(directory+'/'+line+'/Stacked_profiles_facula.p')
        spot = pd.read_pickle(directory+'/'+line+'/Stacked_profiles_spot.p')
        
        interp = []
        coeffs_quiet = []
        coeffs_facula = []
        coeffs_spot = []
        new_mu = np.linspace(0,1,50)
        for w in np.arange(len(quiet['wave'])):
            test1 = myc.tableXY(quiet['mu'],quiet['flux'][:,w],quiet['flux_std'][:,w])
            test1.fit_poly(d=poly_deg_quiet)
            test2 = myc.tableXY(facula['mu'],facula['flux'][:,w],facula['flux_std'][:,w])
            test2.fit_poly(d=poly_deg_facula)
            test3 = myc.tableXY(spot['mu'],spot['flux'][:,w],spot['flux_std'][:,w])
            test3.fit_poly(d=poly_deg_spot)
            #plt.figure()
            #test3.plot()
            #plt.plot(new_mu,np.polyval(test3.poly_coefficient,new_mu))
            test1.interpolate(new_grid=new_mu)
            interp.append(test1.y)
            coeffs_quiet.append(test1.poly_coefficient)
            coeffs_facula.append(test2.poly_coefficient)
            coeffs_spot.append(test3.poly_coefficient)
        interp = np.array(interp).T
        coeffs_quiet = np.array(coeffs_quiet)
        coeffs_facula = np.array(coeffs_facula)
        coeffs_spot = np.array(coeffs_spot)
        spectra_interp  = {'wave':quiet['wave'],'mu':new_mu, 'flux':interp}
        
        wc = {'CaIIK':myv.Ca2K[0],'CaIIH':myv.Ca2H[0]}[line.split('_')[1]]
        wave = spectra_interp['wave']

        def gen_quiet(mu):
            mu_power = np.array([mu**i for i in range(poly_deg_quiet+1)])
            profile = np.dot(coeffs_quiet[:,::-1],mu_power)/100
            return profile

        def gen_faculae(mu,Plot=False):
            mu_power = np.array([mu**i for i in range(poly_deg_facula+1)])
            profile = np.dot(coeffs_facula[:,::-1],mu_power)
            return profile

        def gen_spot(mu,Plot=False):
            mu_power = np.array([mu**i for i in range(poly_deg_spot+1)])
            profile = np.dot(coeffs_spot[:,::-1],mu_power)
            return profile

        def faculae_gauss(mu,Plot=False):
            mu = mu[:,np.newaxis]
            profile = myf.gaussian(
                (wave-wc)*3e5/wc,
                1.59-0.23*(1-mu),
                84.84+14.83*(1-mu),
                8.57-2.59*(1-mu),
                (42.91+11.86*(1-mu))/2.355)+100
            if Plot:
                plt.plot(wave,profile.T)
            
            return profile.T

        def spot_gauss(mu,Plot=False):
            mu = mu[:,np.newaxis]
            profile = myf.gaussian(
                (wave-wc)*3e5/wc,
                1.76+0.28*(1-mu),
                68.56+85.12*(1-mu),
                -24.53-15.63*(1-mu),
                (33.81+4.06*(1-mu))/2.355)+100
            if Plot:
                plt.plot(wave,profile.T)
            
            return profile.T
        
        g = np.linspace(-1,1,ngrid)
        x,y = np.meshgrid(g,g)
        x = np.ravel(x)
        y = np.ravel(y)
        mask = np.sqrt(x**2+y**2)<1
        x = x[mask]
        y = y[mask]
        mu = np.sqrt(1-x**2-y**2)
        v = np.sign(x)*np.cos(np.arccos(abs(x)))*veq

        quiet_photosphere = gen_quiet(mu)

        def rotation_profile(spec1,vel):
            spec = myc.table(spec1.T)
            spec.interp1d(wave,-vel/3e5*wc,replace=False)

            spec2 = spec.table_interp.T
            spec2[np.isnan(spec2)] = spec1[np.isnan(spec2)]
            return spec2

        quiet_photosphere = rotation_profile(quiet_photosphere,v)

        norm_area = (np.pi*(ngrid/2)**2)

        ref_spectrum = np.sum(quiet_photosphere,axis=1)/norm_area
        ref_spectrum2 = myc.tableXY(wave,np.mean(quiet_photosphere,axis=1))

        mask_line_core = abs(wave-wc)<1
        mask_line_wings = (abs(wave-wc)>0.75)&(abs(wave-wc)<3)

        self.profiles = []

        phase = np.arange(0,81,phase_step)


        c=0
        plt.figure(figsize=(16,5))
        maxi = np.max([len(phase),len(var)])
        for j in phase:
            for frac in var:
                
                c+=1
                xrot = np.sin(j*np.pi/180)
                yrot = 0

                r0 = np.sqrt(f)/np.sqrt(int([1,7][frac>0]))

                loc = np.sqrt(((x-xrot)/np.cos(j*np.pi/180))**2+(y-yrot)**2)<r0
                for k in np.arange(0,2*np.pi,2*np.pi/6)+np.pi/6:
                    mask = np.sqrt(((x-np.sin(k)*frac))**2+(y-np.cos(k)*frac)**2)<r0
                    loc[mask] = True

                if abs(j)>90:
                    loc = loc&False
                xi = x[loc]
                yi = y[loc]
                mui = np.sqrt(1-xi**2-yi**2)
                vi = np.sign(xi)*np.cos(np.arccos(abs(xi)))*veq
                
                if len(mui):
                    faculae_region = gen_faculae(mui)
                    spot_region = gen_spot(mui)

                    faculae_region = rotation_profile(faculae_region,vi)
                    spot_region = rotation_profile(spot_region,vi)

                faculae_integrated = quiet_photosphere.copy()
                faculae_integrated[:,loc] = faculae_integrated[:,loc]*faculae_region
                faculae_integrated = np.sum(faculae_integrated,axis=1)/norm_area

                spot_integrated = quiet_photosphere.copy()
                spot_integrated[:,loc] = spot_integrated[:,loc]*spot_region
                spot_integrated = np.sum(spot_integrated,axis=1)/norm_area
                
                plt.subplot(2,maxi,c)
                plt.title(r'$<\mu>=$%.2f'%(np.mean(mui)),fontsize=16)
                plt.plot(np.cos(np.linspace(0,2*np.pi,100)),np.sin(np.linspace(0,2*np.pi,100)),color='k')
                plt.scatter(xi,yi,color='k',s=1)
                plt.axis('equal')
                plt.tick_params(labelleft=False,labelbottom=False,left=False,bottom=False)
                if c==1:
                    plt.subplot(2,maxi,c+maxi)
                    plt.xlabel(r'Wavelength [$\AA$]',fontsize=16)
                    plt.ylabel(r'$\Delta$ I [%]',fontsize=16)
                    ax = plt.gca()
                else:
                    plt.subplot(2,maxi,c+maxi,sharex=ax,sharey=ax)

                ax1 = plt.gca()
                ax1.tick_params(axis='both', which='major', labelsize=14)

                calib = myc.tableXY(faculae_integrated,ref_spectrum,0*ref_spectrum+5e-7)
                calib.masked(mask_line_wings)
                calib.fit_line(recenter=False)
                faculae_integrated_norm = calib.lin_intercept_w + (faculae_integrated)*calib.lin_slope_w

                calib = myc.tableXY(spot_integrated,ref_spectrum,0*ref_spectrum+5e-7)
                calib.masked(mask_line_wings)
                calib.fit_line(recenter=False)
                spot_integrated_norm = calib.lin_intercept_w + (spot_integrated)*calib.lin_slope_w

                fac_tot = faculae_integrated_norm-ref_spectrum
                spot_tot = spot_integrated_norm-ref_spectrum

                quiet_tot = ref_spectrum-ref_spectrum

                t = myc.tableXY((wave-wc)/wc*3e5,fac_tot*100)
                t.y = 1-t.y
                t.fit_gaussian(Plot=False,guess=[-0.1,0,30,1])

                t2 = myc.tableXY((wave-wc)/wc*3e5,spot_tot*100)
                t2.y = 1-t2.y
                t2.fit_gaussian(Plot=False,guess=[-0.1,0,30,1])

                print(100*(t2.params['wid'].value-t.params['wid'].value)/t.params['wid'].value)

                plt.plot(wave,fac_tot*100,color='r',label='A=%.3f | F=%.1f'%(-t.params['amp'].value,2.355*t.params['wid'].value))
                plt.plot(wave,spot_tot*100,color='b',label='A=%.3f | F=%.1f'%(-t2.params['amp'].value,2.355*t2.params['wid'].value))
                plt.plot(wave,quiet_tot*100,color='k',alpha=0.2,lw=1)
                plt.xlim(wc-3,wc+3)
                plt.ylim(-0.09,0.16)
                plt.legend(loc=3,fontsize=12)
                plt.tick_params(direction='inout',right=True,top=True,labelleft=(c==1))

                self.profiles.append([wave,fac_tot,spot_tot])


        plt.subplots_adjust(left=0.07,right=0.97,hspace=0,wspace=0,top=0.93,bottom=0.15)
        plt.savefig(directory+'/'+line+'/SOAP_like_%s_f%.0f.pdf'%(line,f*100))

        return ref_spectrum2


    def plot_mu_v_profile(self):
        v_grid = self.datacube_table['v_grid']
        mu_grid = self.datacube_table['mu_grid']

        summary = self.datacube_summary
        spectra = self.datacube_flat_spectra

        plt.figure(figsize=(18,12))
        for j in range(1,1+(len(v_grid)-1)*(len(mu_grid)-1)):
            if j==1:
                plt.subplot(len(mu_grid)-1,len(v_grid)-1,j)
                ax = plt.gca()
            else:
                plt.subplot(len(mu_grid)-1,len(v_grid)-1,j,sharex=ax,sharey=ax)

            plt.tick_params(labelleft=False,labelbottom=False)
            loc = (summary['code'].str[-2:].astype('int')==j)
            if sum(loc):
                subtable = summary[loc]
                index = subtable.index
                code = subtable['code'].str[0]
                for i,c in zip(index,code):
                    plt.plot(spectra[i],color={'S':'b','P':'r','Q':'k','F':'g'}[c])
        plt.subplots_adjust(hspace=0,wspace=0,left=0.03,right=0.97,bottom=0.03,top=0.97)


    def plot_timeseries(self,save=False,components=['plage','spot','network'],histo=False,low_pass_hist=100):
        jdb  = np.array(self.table['jdb'])
        time = myf.conv_time(jdb)[1]

        plt.figure(figsize=(20,5+2*(len(components)-1)))

        for i,c in enumerate(components):
            v = myc.tableXY(time,self.table[c+'_fill'])
            v.order()
            if histo:
                low = np.zeros(len(v.x))
                if low_pass_hist>1:
                    low = myf.smooth(self.table[c+'_fill'],box_pts=low_pass_hist,shape='savgol')
                a,b, = np.histogram(self.table[c+'_fill']-low,bins=50,density=True)
                plt.axes([0.88,0.63-0.28*i,0.10,0.28])
                plt.tick_params(right=True,direction='inout',labelleft=False)
                ax1 = plt.gca()
                plt.plot(a,0.5*(b[1:]+b[0:-1]),color='k',lw=1)

            if not i:
                if histo:
                    plt.axes([0.08,0.63,0.8,0.28],sharey=ax1)
                else:
                    plt.axes([0.08,0.63,0.9,0.28])
            else:
                if histo:
                    plt.axes([0.08,0.63-0.28*i,0.8,0.28],sharex=ax,sharey=ax1)
                else:
                    plt.axes([0.08,0.63-0.28*i,0.9,0.28],sharex=ax)
            
            v.plot(color='k',ls='-',lw=1)
            if c.split('_')[-1]=='corrected':
                plt.plot(time,self.table[c.split('_')[0]+'_fill'],alpha=0.0,color='k',ls='-')

            c = c.split('_')[0]
            plt.fill_between(v.x,v.y*0,v.y,color='gray',alpha=0.35)
            plt.xlim(np.min(v.x),np.max(v.x))
            if i==(len(components)-1):
                plt.ylim(0,None)
            else:
                plt.ylim(0.001,None)
            plt.ylabel(r'$f_{%s}$'%(c)+' [%]',fontsize=17)
            plt.tick_params(top=True,direction='inout',which='both',right=True)
            plt.yticks(fontsize=17)

            if c!='spot':
                plt.axhline(y=np.nanpercentile(self.table['network_corrected_fill'],100),color='C0',ls='-.')
                plt.axhline(y=np.nanpercentile(self.table['network_corrected_fill'],0),color='C0',ls='-.')

            if not i:
                ax = plt.gca()
                myf.plot_copy_time(ax1=None,fmt='jdb',time='x',ticksize=17,label='Jdb - 2,400,000 [days]')
        
        plt.xlabel('Time [years]',fontsize=16)
        plt.xticks(fontsize=17)

        plt.subplots_adjust(left=0.07,hspace=0,right=0.98,top=0.89+0.03*(len(components)-2),bottom=0.11)
        if save:
            #plt.savefig('/Users/cretignier/Documents/LaTeX/Thesis/Figures/SDO_solar_cycle.png')
            plt.savefig('/Users/cretignier/Documents/Sun_fits/'+self.filter+'/SDO_solar_cycle.pdf')

    def fit_smooth_radius(self,offset_date=[56019,58209],save=False):
        offset_date = [np.min(self.table.jdb)]+offset_date+[np.max(self.table.jdb)]
        new_radii = self.table.radii.copy()
        for i,j in zip(offset_date[0:-1],offset_date[1:]):
            mask = (self.table.jdb>=i)&(self.table.jdb<=j)
            test = myc.tableXY(self.table.dist[mask],self.table.radii[mask])
            test.fit_line()
            fitted_radii = np.round(test.y-test.vec_res.y+np.median(test.vec_res.y),0).astype('int')
            new_radii[mask] = fitted_radii
        plt.plot(self.table.radii)
        plt.plot(new_radii)
        if save:
            self.radii = new_radii
            self.nb_pixels = (np.pi*new_radii**2).astype('int')
            self.table.radii = new_radii
            self.table.nb_pixels = (np.pi*new_radii**2).astype('int')
            self.table.to_csv(directory+'/'+self.filter+'/database_filled.csv')
            print('Database radius updated !')

    def clean_network(self,gap_disc=20,m_disc=3,m_spike=3):
        x = self.table.dist-1
        y = self.table.network_fill
        test = myc.tableXY(x,y)
        test.fit_line(recenter=False)
        mask = myf.rm_outliers(test.vec_res.y,m=2)[0]
        test.masked(mask)
        test.fit_line(recenter=False)
        new = y-test.lin_slope_w*x


        test.x = self.table.jdb
        test.y = new
        test.yerr = np.zeros(len(new))

        test.flag_discontinuity(gap_disc,m=m_disc,degree=0,Plot=False)
        test.flag_spikes(Plot=False,m=m_spike)
        new = test.y

        self.table['network_corrected_fill'] = new

    def sun_tomography(self,path='/Users/cretignier/Documents/Yarara/Sun/data/s1d/HARPN/FILM/DopplerImaging2_CaII_cleaned_3900_6800_ccf_mask_auto'):
        all_images = np.sort(glob.glob(path+'/image*.png'))
        all_timestamps = [name.split('obs_')[1].split('_')[0] for name in all_images]

        table1 = np.array(self.table['jdb'])
        table2 = myf.conv_time(all_timestamps)[0]-0.5

        match = myf.match_nearest(table2,table1)

        i1 = match[:,0].astype('int')
        i2 = match[:,1].astype('int')

        im1 = all_images[i1]
        im2 = np.array(self.table['name'])[i2]

        myf.touch_dir(self.directory+'/DopplerImaging')
        
        for c in tqdm(np.arange(len(match))):
            i,j,n1,n2 = i1[c],i2[c],im1[c],im2[c]
            rad,mu,v,f = self.table.loc[j,['radii','plage_bary_mu','plage_bary_v','plage_fill']]
            v = v*1000
            ref_name = n1.split('/')[-1]
            plt.figure(figsize=(18,5))
            plt.axes([0.00,0.05,0.55,0.9])
            myf.only_axis(color='white')
            a1 = plt.imread(n1)
            plt.imshow(a1)
            plt.axes([0.55,0.08,0.22,0.9])
            myf.only_axis()
            plt.title('Index MYS = %.0f'%(j))
            a2 = plt.imread(n2)
            plt.imshow(a2)
            plt.axes([0.55+0.22,0.08,0.22,0.9])
            self.process_image(index=j, region_loc=True, Plot=True, new_fig=False)
            plt.axvline(x=512/2,ls=':',color='k')
            plt.axvline(x=512/2-rad,ls='-.',color='k')
            plt.axvline(x=512/2+rad,ls='-.',color='k')
            myf.only_axis()
            plt.xlabel('')
            plt.ylabel('')
            plt.scatter([0],[0],alpha=0,label='mu=%.2f | v=%.0f m/s | f=%.2f %%'%(mu,v,f))
            plt.legend(loc=3)
            plt.savefig(self.directory+'/DopplerImaging/'+ref_name)
            plt.close()



# =============================================================================
# 
# =============================================================================



if False: 

    #to run the first time to configure the workspace (or TBD : Make a change path functions)
    import my_sun_tools as mys
    mys.create_database_filter('SDO_AI1700', size=512, max_gap=0.9)
    sdo = mys.sun_images_timeseries(['2010-08-12','2026-01-01'],filt='SDO_AI1700',dt=1)
    mask = sdo.table.already_processed.copy()
    sdo.extract_regions(Plot=False)
    sdo.plot_timeseries(save=True,components=['plage','spot','network'])
    sdo.save_database()

    sdo.table.already_processed = mask
    sdo.fit_smooth_radius(offset_date=[56019,58209],save=True) # if a table already exist 
    sdo.extract_regions(Plot=False)
    sdo.clean_network()
    sdo.spot_lifetime(Plot=True)
    #sdo.plot_regions()
    sdo.plot_timeseries(save=True,components=['plage','spot','network_corrected'])
    sdo.save_database()


    if False:
        mys.create_database_filter('SDO_AI1700-201709', size=512, max_gap=0.9)
        sdo = mys.sun_images_timeseries(['2017-08-12','2017-10-01'],filt='SDO_AI1700-201709',dt=0.01)
        sdo.reset_processed()
        sdo.extract_regions(Plot=False)
        sdo.plot_timeseries(save=True)
        sdo.save_database()
        sdo.process_image(index=33,region_loc=False,Plot=True)
        plt.savefig('/Users/cretignier/Documents/Sun_fits/SDO_AI1700/Segmentation_example_new.pdf')
        m1 = mys.sun_images_timeseries(['2010-01-01','2023-01-01'],filt='MEUDON_CaIIK',dt=0.01)
        config = mys.filter_config('MEUDON_CaIIK')        
        m1.process_image(index=4, Plot=True, region_loc=False, save_seg=True)
        plt.savefig('/Users/cretignier/Documents/Sun_fits/MEUDON_CaIIK/Segmentation_example_new2.pdf')

    sdo = mys.sun_images_timeseries(['2010-08-12','2025-01-01'],filt='SDO_AI1700',dt=1)
    sdo.clean_network()
    sdo.plot_timeseries(save=True,components=['plage','spot','network_corrected'])

    #to the first time to configure Meudon datacube 
    import my_sun_tools as mys

    for filters in ['CaIIK','CaIIH','Ha'][0:1]:
        mys.create_database_filter('MEUDON_'+filters, size=2048, max_gap=0.9, check_goodness=False)
        meudon = mys.sun_images_timeseries(['2010-01-01','2023-01-01'],filt='MEUDON_'+filters,dt=0.01)
        config = mys.filter_config('MEUDON_'+filters)
        
        meudon.process_all_images(region_loc=False, segmentation=True, extract_datacube=True, check_table=True)
        meudon.merge_table_datacube() #push the spectra into the table 
        #meudon.save_database()

    #to run to generate ISS database 

    mys.create_database_ISS('ISS_CaIIK', dlambda=0.005, debug = 4953)
    mys.create_database_ISS('ISS_CaIIH', dlambda=0.005)
    
    sdo.plot_timeseries(save=True,components=['plage','spot'])

    #to run once databases have been created  
    import my_sun_tools as mys
    sdo = mys.sun_images_timeseries(['2010-08-12','2026-01-01'],filt='SDO_AI1700',dt=1)
    sdo.process_all_images(region_loc=False,check_table=False)



    plage_mu,spot_mu = sdo.plot_fill_mu(bins=np.arange(0.3,1.01,0.1))
    plage_mu,spot_mu = sdo.plot_fill_mu(bins=[0,0.8,1.0]) #0.8 cut in half the weight of the filling factor

    meudon_ha = mys.sun_images_timeseries(['2010-01-01','2023-01-01'],filt='MEUDON_Ha',dt=0.01)
    m1 = mys.sun_images_timeseries(['2010-01-01','2023-01-01'],filt='MEUDON_CaIIK',dt=0.01)
    m2 = mys.sun_images_timeseries(['2010-01-01','2023-01-01'],filt='MEUDON_CaIIH',dt=0.01)
    meudon_ca2h = mys.sun_images_timeseries(['2010-01-01','2023-01-01'],filt='MEUDON_CaIIH',dt=0.01)

    config = mys.filter_config('MEUDON_CaIIK')
    m1.process_image(
        index=17,
        Plot=True, 
        min_p=config['act_pixel_min'],
        mu_cut=config['act_mu_min'], 
        tresh1=config['tresh_seg_spot'], 
        tresh2=config['tresh_seg_plage'], 
        tresh5=config['tresh_seg_network'], 
        region_loc=False, 
        segmentation=True, 
        extract_datacube=True,
        force_reduction=False,
        save_seg=True)

    im0 = m2.image_flat_raw[:,:,47]
    im2 = np.nanmean(m2.image_flat_raw[:,:,45:50],axis=2)

    m1.mask_plage[:,500:] = False
    p1 = m1.image_flat_raw[m1.mask_plage]
    p1_quiet1 = m1.image_raw[1024,1024,:]
    p1_quiet2 = m1.mu1_raw
    plt.plot(np.mean(p1,axis=0))

    m2.process_image(
        index=9,
        Plot=True, 
        min_p=config['act_pixel_min'],
        mu_cut=config['act_mu_min'], 
        tresh1=config['tresh_seg_spot'], 
        tresh2=config['tresh_seg_plage'], 
        region_loc=False, 
        segmentation=True, 
        extract_datacube=True,
        force_reduction=False,
        save_seg=True)

    m2.mask_plage[:,500:] = False
    p2 = m2.image_flat_raw[m2.mask_plage]
    p2_quiet1 = m2.image_raw[1024,1024,:]
    p2_quiet2 = m2.mu1_raw
    plt.plot(np.mean(p2,axis=0))

    #to launch the tomography direct image counter part plot
    sdo = mys.sun_images_timeseries(['2010-08-12','2024-01-01'],filt='SDO_AI1700',dt=1)
    sdo.sun_tomography()

    #meudon analysis
    meudon_ca2k = mys.sun_images_timeseries(['2010-01-01','2023-01-01'],filt='MEUDON_CaIIK',dt=0.01)
    config = mys.filter_config('MEUDON_CaIIK')    
    meudon_ca2k.stack_spectra_datacube(
        bins_v=1, 
        bins_mu=10,
        mu_min=0.3,
        file_ext='flat',
        rotation_removed=True)

    meudon_ca2k.SOAP_like(
        f=0.01,
        phase_step=20,
        veq=0,
        ngrid=880, 
        poly_deg_quiet=2, 
        poly_deg_facula=2, 
        poly_deg_spot=2, 
        line='MEUDON_CaIIK')

    meudon_ca2k.SOAP_like(
        f=0.01,
        phase_step=90,
        var=[0.0,0.2,0.4,0.6,0.8],
        veq=0,
        ngrid=880, 
        poly_deg_quiet=2, 
        poly_deg_facula=2, 
        poly_deg_spot=2, 
        line='MEUDON_CaIIK')

    meudon_ca2h = mys.sun_images_timeseries(['2010-01-01','2023-01-01'],filt='MEUDON_CaIIH',dt=0.01)
    config = mys.filter_config('MEUDON_CaIIH')    
    meudon_ca2h.stack_spectra_datacube(
        bins_v=1, 
        bins_mu=10,
        mu_min=0.3,
        file_ext='flat',
        rotation_removed=True)

    meudon_ca2k.SOAP_like(
        f=0.01,
        veq=0,
        ngrid=880, 
        poly_deg_quiet=2, 
        poly_deg_facula=2, 
        poly_deg_spot=2, 
        line='MEUDON_CaIIH')

    meudon_ca2k.plot_mu_v_profile()

    #d
    sdo.load_yarara()
    plt.subplot(4,1,1) ; plt.plot(sdo.table_yarara.jdb,sdo.table_yarara.plage_fill,'k.-')
    ax = plt.gca()
    plt.subplot(4,1,2,sharex=ax) ; plt.plot(sdo.table_yarara.jdb,sdo.table_yarara.spot_fill,'k.-')
    plt.subplot(4,1,3,sharex=ax) ; plt.plot(sdo.table_yarara.jdb,sdo.table_yarara.CaII_cleaned,'k.-')
    plt.subplot(4,1,4,sharex=ax) ; plt.plot(sdo.table_yarara.jdb,sdo.table_yarara.WB_cleaned,'k.-')

    #d
    plt.figure()
    plt.subplot(1,2,1) ; mys.tilt_coordinate(90,lat=np.array([0,45]),long=np.array([0,89,180,271]),Plot=True)
    save = mys.lat_circle(90-7,np.array([10,20,30]),Plot=True,long=np.arange(0,360,5))
    x = save[2][:,0] ; y = save[2][:,1] ; v = save[3]

    output = myf.ndim_binning(np.array([x,y]),bins=[np.arange(-1,1.01,0.05),np.arange(-1,1.01,0.05)],independent_var=v)
    mat_v = myf.ndim_grid_map(output)
    plt.contour(mat_v)

    plt.subplot(1,2,2) ; mys.tilt_coordinate(90+7,Plot=True)
    save2 = mys.lat_circle(90+7,30,Plot=True,long=np.arange(0,360,5))
    
    plt.figure()
    plt.subplot(1,2,1)
    plt.plot(save[1],save[3])
    plt.plot(save2[1],save2[3])
    plt.subplot(1,2,2)
    plt.plot(save[1],save[4])
    plt.plot(save2[1],save2[4])
    
    tilt = 30 ; lat = 50 ; tiltz=0
    mys.tilt_coordinate(tilt, tiltz=tiltz, Plot=True)
    save = mys.lat_circle(tilt, lat, tiltz=tiltz, Plot=True, long=np.arange(0,360,5))
    
    mys.active_region_RV(tilt, lat, v_eq=2)
    
    plt.figure()
    tilt = 83
    mys.tilt_coordinate(tilt, tiltz=0, Plot=True)
    save2 = mys.lat_circle(tilt, 0, tiltz=0, Plot=True, long=np.arange(0,360,5))
    save2 = lat_circle(tilt, 30, tiltz=0, Plot=True, long=np.arange(0,360,5))
    save2 = lat_circle(tilt+7, 0, tiltz=0, Plot=True, long=np.arange(0,360,5))
    save2 = lat_circle(tilt+7, 30, tiltz=0, Plot=True, long=np.arange(0,360,5))
    save2 = lat_circle(tilt+14, 0, tiltz=0, Plot=True, long=np.arange(0,360,5))
    save2 = lat_circle(tilt+14, 30, tiltz=0, Plot=True, long=np.arange(0,360,5))

    save2 = mys.lat_circle(30, 30, tiltz=0, Plot=True, long=np.arange(0,360,5))

    save2 = mys.lat_circle(30, [20,40], tiltz=0, Plot=True, 
    long=np.arange(0,360,5),
    visible_hemisphere=True,
    sun_image=[5200,0.8,1.5,False,True])

    plt.plot(save2[3])
    plt.plot(save2[5])

    pos1, f_tot = mys.SOAP_create_config(i=90,lat=[0],fill=[1],phase=[180]) 
    output = mys.SOAP_statistic(pos1,Plot=True,flow_ref='Title+89')
    output = mys.SOAP_statistic(pos1,Plot=True,flow_ref='Hathaway+15')

    vis_all = []
    for i in [90,75,60,45]:
        vis = []
        for l in [0,10,20,30,40,50,60,70,80,90]:
            pos1, f_tot = mys.SOAP_create_config(i=i,lat=[l],fill=[1],phase=[180]) 
            output = mys.SOAP_statistic(pos1,Plot=True,flow_ref='Title+89')
            vis.append([i,l,100-100*sum(output[0]==0)/len(output[0])]) 
        vis_all.append(vis)
    vis_all = np.vstack(np.array(vis_all))
    plt.close('all')
    plt.scatter(vis_all[:,1],vis_all[:,2],c=vis_all[:,0],vmin=45,vmax=90)

    pos1, f_tot = mys.SOAP_create_config(i=75,lat=[50],fill=[1],phase=[180]) 
    mys.SOAP_plot(pos1,f_tot=f_tot, nimage=512, inclination=75,mosaic=True,nb_phase=3)
    output = mys.SOAP_statistic(pos1,Plot=True,flow_ref='Title+89')
    lc = output[0]*(output[1]*0.3+0.7)
    lc[lc!=lc] = 0
    lc = 1-lc
    
    plt.plot(np.arange(0,360,5)/360*7.88,lc)


    for i in [90,45,15,0]:
        pos1, f_tot = mys.SOAP_create_config(i=i,lat=[45],fill=[3],phase=[90]) 
        mys.SOAP_plot(pos1,f_tot=f_tot, nimage=512, inclination=i,mosaic=True,nb_phase=1)

    for i in [90,45,15,0]:
        pos1, f_tot = mys.SOAP_create_config(i=i,lat=[40,20],fill=[3,3],phase=[90,270]) 
        mys.SOAP_plot(pos1,f_tot=f_tot, nimage=512, inclination=i,mosaic=True,nb_phase=1)

    for i in [90,45,15,0]:
        pos2,f_tot = mys.SOAP_create_config(i=i,lat=[20,40,-20], fill=[10,3,1], phase=[180,200,160])
        mys.SOAP_plot(pos2,f_tot=f_tot,nimage=512, inclination=i, mosaic=True,nb_phase=1)

    for i in [90,45,15,0]:
        pos3,f_tot = mys.SOAP_create_config(i=i,lat=[20,40,30], fill=[10,3,3], phase=[0,120,180])
        mys.SOAP_plot(pos3,f_tot=f_tot,nimage=512, inclination=i, mosaic=True,nb_phase=3)
    
    mys.SOAP_random_simu(i=90,lat_max=30,nb_region=5,seed=4,nb_phase=1,mosaic=True,filling=[1,3])
    mys.SOAP_random_simu(i=15,lat_max=30,nb_region=300,seed=4,nb_phase=1,mosaic=False,filling=[1])
    
    pos,config,simu_param = mys.SOAP_simu(
        nb_obs = 200, 
        baseline = 10, 
        pmag = 10, 
        i = 45, 
        prot = 36,
        fill = [0.5,1,3],
        nb_region = 300,
        lifetime_region = [70,20],
        seed = 4)
    
    mys.SOAP_plot(pos,f_tot=f_tot,nimage=512, inclination=90, mosaic=True,nb_phase=1)


    pos,f_tot = mys.SOAP_create_config(i=90,lat=[20], fill=[3], phase=[180])
    mys.SOAP_plot(pos,f_tot=f_tot,nimage=512, inclination=90, mosaic=True,nb_phase=3)
    

    output1 = mys.SOAP_statistic(pos,Plot=True,flow_ref='Title+89')
    output2 = mys.SOAP_statistic(pos,Plot=True,flow_ref='Hathaway+15')
    output3 = mys.SOAP_statistic(pos,Plot=True,flow_ref='Bauer+18G2')
    output4 = mys.SOAP_statistic(pos,Plot=True,flow_ref='Palumbo+24')

    final_surf = mys.SOAP_create_spot(f=3,ngrid=512,i=45,lat=20,phase=np.arange(0,360,10),Plot=False)
    mys.SOAP_plot(final_surf,nimage=512, inclination=90, mosaic=True)
    output = mys.SOAP_statistic(final_surf,Plot=True)

    import my_sun_tools as mys
    sdo = mys.sun_images_timeseries(['2010-01-01','2024-01-01'],filt='SDO_AI1700',dt=1)



    plt.subplot(2,3,1) ; plt.imshow(np.max(a,axis=0))
    plt.subplot(2,3,4) ; plt.imshow(np.min(a,axis=0))
    plt.subplot(2,3,2) ; plt.imshow(np.mean(a,axis=0))
    plt.subplot(2,3,5) ; plt.imshow(np.std(a,axis=0))
    plt.subplot(2,3,3) ; plt.imshow(a[45])
    plt.subplot(2,3,6) ; plt.imshow(a[0])

    plt.figure()
    plt.plot(a[:,1077,1027])
    plt.plot(a[:,1069,1012])
    plt.plot(a[:,1077,728])
    plt.plot(a[:,1116,909])

    for t in list(meudon.datacube_table.keys()):
        table = meudon.datacube_table[t]['table']
        mask_s = (table[:,1]=='S')
        mask_p = (table[:,1]=='P')
        mask_q = (table[:,1]=='Q')
        #plt.plot(table[mask_s,4].astype('float'))
        plt.scatter(table[mask_p,3].astype('float'),table[mask_p,4].astype('float'),alpha=0.1)
        #plt.scatter(table[mask_s,3].astype('float'),table[mask_s,4].astype('float'),alpha=0.1)


    cavalini_flows =  np.array([
    [0.9942583732057417, 3.3532219570405726],
    [0.9818181818181819, 0.8424821002386631],
    [0.95311004784689, 2.15035799522673],
    [0.8641148325358852, 0.6992840095465391],
    [0.6631578947368421, -0.9904534606205253],
    [0.4574162679425836, -1.171837708830549],
    [0.9942583732057417, 3.7923627684964196],
    [0.983732057416268, 0.9952267303102622],
    [0.9511961722488039, 1.0620525059665864],
    [0.8631578947368421, 0.06921241050119331],
    [0.6526315789473685, -1.1050119331742252],
    [0.4612440191387559, -0.49403341288782787],
    [0.9961722488038278, 1.1097852028639617],
    [0.9818181818181819, 1.3293556085918854],
    [0.9550239234449761, 0.5274463007159902],
    [0.8650717703349282, 0.3747016706443915],
    [0.8315789473684212, -0.5799522673031028],
    [0.722488038277512, -0.5608591885441525],
    [0.661244019138756, -1.2386634844868736],
    [0.4593301435406698, -0.885441527446301],
    ])



    flow_cava = myc.tableXY(cavalini_flows[:,0],cavalini_flows[:,1])
    flow_cava.y = flow_cava.y*0.001/6300*3e8

    hathaway_quiet =  np.array([
        [0.0010010010010009784, -604],
        [0.07107107107107102, -628],
        [0.1391391391391391, -643],
        [0.19619619619619616, -661],
        [0.2562562562562562, -678],
        [0.3143143143143143, -687],
        [0.36136136136136127, -694],
        [0.4114114114114114, -694],
        [0.4644644644644644, -691],
        [0.5105105105105106, -683],
        [0.5605605605605604, -669],
        [0.6086086086086084, -647],
        [0.6456456456456454, -623],
        [0.6856856856856857, -597],
        [0.7197197197197196, -561],
        [0.7547547547547546, -532],
        [0.7887887887887886, -491],
        [0.8218218218218216, -442],
        [0.8538538538538536, -402],
        [0.8868868868868867, -359],
        [0.9219219219219217, -301],
        [1,0],
        ])

    hathaway_active = np.array([
        [0.003003003003002991, -276],
        [0.06106106106106102, -329],
        [0.1401401401401401, -394],
        [0.2252252252252252, -456],
        [0.28928928928928926, -494],
        [0.34634634634634637, -523],
        [0.40440440440440434, -543],
        [0.4594594594594594, -583],
        [0.5285285285285284, -607],
        [0.5735735735735736, -622],
        [0.6276276276276276, -638],
        [0.6826826826826826, -654],
        [0.7487487487487485, -646],
        [0.7937937937937938, -612],
        [0.8418418418418419, -563],
        [0.8708708708708708, -502],
        [0.9019019019019017, -440],
        [0.9239239239239239, -371],
        [1,0],
        ])

    all_plot = True
    if all_plot:
        plt.figure(figsize=(5,15))
        plt.subplot(3,1,1)
    hatha_quiet = myc.tableXY(hathaway_quiet[:,0],hathaway_quiet[:,1],10+0*hathaway_quiet[:,0])
    hatha_quiet.interpolate(np.linspace(0,1,10),method='linear')
    hatha_quiet.fit_poly(Draw=False,d=6,color='k')
    plt.scatter(1-hatha_quiet.x,hatha_quiet.y,label='Quiet (Hathaway+15)',color='k')
    print(hatha_quiet.poly_coefficient)
    law_quiet = np.polyval(np.array([ 17917.4745236 , -47198.09420082,  46414.39273401, -19888.24878318,
         3928.33229324,   -571.26832162,   -603.19012939]),np.linspace(0,1,100))
    plt.plot(1-np.linspace(0,1,100),law_quiet,color='k')
    plt.legend()

    hatha_active = myc.tableXY(hathaway_active[:,0],hathaway_active[:,1],10+0*hathaway_active[:,0])
    hatha_active.interpolate(np.linspace(0,1,10),method='linear')
    hatha_active.fit_poly(Draw=False,d=6,color='k')
    plt.scatter(1-hatha_active.x,hatha_active.y,label='Active (Hathaway+15)',color='r')
    print(hatha_active.poly_coefficient)
    law_active = np.polyval(np.array([ 4025.96095042, -3861.62101996 ,-350.12834551,986.49150234, 407.43054178, -935.12611716, -273.14317469]),np.linspace(0,1,100))
    plt.plot(1-np.linspace(0,1,100),law_active,color='r')
    plt.plot([1,0],[245,0],label='ICB (Title+89)',color='k',ls='-.')
    plt.xlim(1,0)
    plt.ylim(None,600)
    plt.xlabel(r'$\mu$',fontsize=14)
    plt.ylabel(r'RV [m/s]',fontsize=14)
    plt.axhline(y=0,color='k',ls=':',alpha=0.2)
    plt.plot(1-np.linspace(0,1,100),law_active-law_quiet,color='orange',label='ICB (Hathaway+15)')
    plt.legend()

    if not all_plot:
        plt.savefig('/Users/cretignier/Documents/Sun_fits/YAMORI/CB_Flow_Hathaway.pdf')

    bauer_active_g2 = np.array([
    [0.9961722488038278, 296],
    [0.8966507177033494, 238],
    [0.7971291866028709, 170],
    [0.6976076555023925, 96],
    [0.597129186602871, 22],
    [0.5004784688995216, -91],
    [0.4009569377990433, -159],
    [0.3033492822966509, -244],
    [0.1980861244019141, -296],
    [0.10143540669856477, -228],
    ])

    bauer_active_f3 = np.array([
        [0.99904, 779.10],
        [0.90048, 669.96],
        [0.79426, 577.07],
        [0.70239, 495.79],
        [0.59809, 377.36],
        [0.50526, 193.90],
        [0.40191, -35.994],
        [0.30048, -310.01],
        [0.20096, -660.67],
        [0.12249, -890.57],
        [-0.0019139, -1053.1],
    ])

    bauer_active_k5 = np.array([
        [0.99713, 75.472],
        [0.89856, 117.27],
        [0.79713, 124.24],
        [0.69761, 131.20],
        [0.60096, 128.88],
        [0.49569, 121.92],
        [0.40287, 124.24],
        [0.30144, 98.694],
        [0.19904, 59.216],
        [0.10431, 42.961],
    ])

    if all_plot:
        plt.subplot(3,1,3)
    c=-1
    for mat in [bauer_active_f3,bauer_active_g2,bauer_active_k5]:
        c+=1
        sp = ['F3','G2','K5'][c]
        bauer_active = myc.tableXY(mat[:,0],mat[:,1],10+0*mat[:,0])
        bauer_active.interpolate(np.linspace(0,1,10),method='linear')
        bauer_active.fit_poly(Draw=False,d=6,color='k')
        plt.scatter(bauer_active.x,bauer_active.y,label='ICB %s (Bauer+18)'%(sp),color='C%.0f'%(c))
        print(bauer_active.poly_coefficient)
        law_active = np.polyval(bauer_active.poly_coefficient,np.linspace(0,1,100))
        plt.plot(np.linspace(0,1,100),law_active,color='C%.0f'%(c))
    plt.plot([1,0],[245,0],label='ICB Sun (Title+89)',color='k',ls='-.')
    plt.legend()
    plt.xlim(1,0)
    plt.xlabel(r'$\mu$',fontsize=14)
    plt.ylabel(r'RV [m/s]',fontsize=14)
    plt.axhline(y=0,color='k',ls=':',alpha=0.2)
    plt.subplots_adjust(left=0.13)

    if not all_plot:
        plt.savefig('/Users/cretignier/Documents/Sun_fits/YAMORI/CB_Flow_Bauer.pdf')


    pallumbo_quiet =  np.array([
            [0.9538, 10.5263],
            [0.7511, -42.1053],
            [0.8516, -22.5564],
            [0.6505, -48.1203],
            [0.5533, -42.1053],
            [0.4544, -22.5564],
            [0.3522, 19.5489],
            [0.2516, 94.7368],
            [0.1527, 213.5338]
        ])

    pallumbo_active = np.array([
            [0.9521, 171],
            [0.8516, 120],
            [0.7527, 68],
            [0.6521, 35],
            [0.5533, 9],
            [0.4527, 0],
            [0.3522, 4],
            [0.2516, 42],
            [0.1511, 132],
        ])

    if all_plot:
        plt.subplot(3,1,2)
    pallumbo_quiet = myc.tableXY(pallumbo_quiet[:,0],pallumbo_quiet[:,1],10+0*pallumbo_quiet[:,0])
    plt.scatter(pallumbo_quiet.x,pallumbo_quiet.y,label='Quiet (Palumbo+24)',color='k')
    pallumbo_quiet.interpolate(np.linspace(0,1,10),method='linear')
    pallumbo_quiet.fit_poly(Draw=False,d=6,color='k')
    print(pallumbo_quiet.poly_coefficient)
    law_quiet = np.polyval(np.array([  -6645.68331489,  23028.03539363, -30789.05271023,  19192.77377644,
        -4231.30109246,   -926.17977438,    396.9071802 ]),np.linspace(0,1,100))
    plt.plot(np.linspace(0,1,100),law_quiet,color='k')
    plt.legend()

    pallumbo_active = myc.tableXY(pallumbo_active[:,0],pallumbo_active[:,1],10+0*pallumbo_active[:,0])
    plt.scatter(pallumbo_active.x,pallumbo_active.y,label='Active (Palumbo+24)',color='r')
    pallumbo_active.interpolate(np.linspace(0,1,10),method='linear')
    pallumbo_active.fit_poly(Draw=False,d=6,color='k')
    print(pallumbo_active.poly_coefficient)
    law_active = np.polyval(np.array([-9787.96049794,32059.20798845, -40352.53061379, 23590.99050879,
                                      -5001.2284521, -580.51928297, 267.32400128]),np.linspace(0,1,100))
    plt.plot(np.linspace(0,1,100),law_active,color='r')
    plt.plot([1,0],[245,0],label='ICB (Title+89)',color='k',ls='-.')
    plt.xlim(1,0)
    plt.ylim(-400,600)
    plt.xlabel(r'$\mu$',fontsize=14)
    plt.ylabel(r'RV [m/s]',fontsize=14)
    plt.axhline(y=0,color='k',ls=':',alpha=0.2)
    plt.plot(np.linspace(0,1,100),law_active-law_quiet,color='orange',label='ICB (Palumbo+24)')
    plt.legend()

    if not all_plot:
        plt.savefig('/Users/cretignier/Documents/Sun_fits/YAMORI/CB_Flow_Palumbo.pdf')
    else:
        plt.subplots_adjust(left=0.18,top=0.96,bottom=0.07,right=0.91)
        plt.savefig('/Users/cretignier/Documents/Sun_fits/YAMORI/CB_Flow_All.pdf')



    param = []
    for i in tqdm(np.arange(0,91,2.5)):
        for lmax in np.arange(10,91,2.5):
            save = mys.lat_circle(i,np.arange(-lmax,lmax+1,0.1),Plot=False,long=np.arange(0,360,0.1))
            x = save[2][:,0]
            y = save[2][:,1]
            dg = 0.01
            x_bin = (x//dg)*dg
            y_bin = (y//dg)*dg
            coord = np.unique(np.array([x_bin*(1+0j)+y_bin*(0+1j)]))
            x_uni = coord.real
            y_uni = coord.imag
            mu_uni = np.sqrt(1-x_uni**2-y_uni**2)
            mu_max = np.nanmax(mu_uni)
            mu_mean = np.nanmean(mu_uni)
            param.append([i,lmax,mu_mean,mu_max])
    param = np.array(param)
    df = pd.DataFrame(param,columns=['i','lmax','mu_mean','mu_max'])
    df.to_csv('/Users/cretignier/Documents/Sun_fits/YAMORI/Statistic_mu_mean.csv')
    nb_i = len(np.unique(df['i']))
    nb_lmax = len(np.unique(df['lmax']))
    
    mat_i = np.array([np.array(df['i'])[nb_lmax*k:nb_lmax*(k+1)] for k in range(nb_i)]).T
    mat_lmax = np.array([np.array(df['lmax'])[nb_lmax*k:nb_lmax*(k+1)] for k in range(nb_i)]).T
    mat_mu_mean = np.array([np.array(df['mu_mean'])[nb_lmax*k:nb_lmax*(k+1)] for k in range(nb_i)]).T
    mat_mu_max = np.array([np.array(df['mu_max'])[nb_lmax*k:nb_lmax*(k+1)] for k in range(nb_i)]).T

    plt.figure(figsize=(15,7))
    plt.subplot(1,2,1)  ; plt.title(r'$\mu_{mean}$')                
    myf.my_colormesh(np.unique(df['i']),np.unique(df['lmax']),mat_mu_mean) ; ax=plt.colorbar(pad=0)
    ax.ax.set_ylabel(r'$\mu_{mean}$')
    cs = plt.contour(mat_i,mat_lmax,mat_mu_mean,levels=15,colors='k')
    plt.clabel(cs, inline=1, fontsize=10)
    plt.xlabel('Stellar inclination')
    plt.ylabel('Latitude max $\lambda_{max}$')
    plt.axhline(y=30,ls=':',color='k')
    plt.subplot(1,2,2)  ; plt.title(r'$\mu_{max}$')           
    myf.my_colormesh(np.unique(df['i']),np.unique(df['lmax']),mat_mu_max) ; ax = plt.colorbar(pad=0)
    ax.ax.set_ylabel(r'$\mu_{max}$')
    cs = plt.contour(mat_i,mat_lmax,mat_mu_max,levels=15,colors='k')
    plt.clabel(cs, inline=1, fontsize=10)
    plt.xlabel('Stellar inclination')
    plt.ylabel('Latitude max $\lambda_{max}$')
    plt.axhline(y=30,ls=':',color='k')
    plt.subplots_adjust(left=0.05,right=0.98)
    plt.savefig('/Users/cretignier/Documents/Sun_fits/YAMORI/Statistic_mu_mean.pdf')

    plt.plot([-0.5*(6310+6730)+6200,-0.5*(5300+5460)+5610,-0.5*(4930+4910)+5000],[0.0,0.8,2.0],label='plage')
    plt.plot([-0.5*(6310+6730)+6460,-0.5*(5300+5460)+5960,-0.5*(4930+4910)+5390],[0.0,0.8,2.0],label='network')
    plt.axhspan(0,1,alpha=0.2,label='photosphere')
    plt.axhspan(1,4,alpha=0.2,label='chromosphere',color='gray')
    plt.axvline(x=0,ls=':',color='k')
    plt.axhline(y=2,ls='-',color='b',label='K1')
    plt.axhline(y=3.8,ls='-.',color='b',label='K3')
    plt.xlabel(r'$\Delta T= T_{AR} - T_{Q}$ [K]',fontsize=15)
    plt.ylabel(r'- $\log (\tau)$',fontsize=15)
    plt.legend()
    plt.title('Buehler+19')
    plt.savefig('/Users/cretignier/Documents/Sun_fits/YAMORI/Statistic_Teff.pdf')


    def calib_sdo():
        ai1700 = plt.imread('/Users/cretignier/Documents/Sun_fits/SDO_calib/AI1700.jpg')
        hdiif = plt.imread('/Users/cretignier/Documents/Sun_fits/SDO_calib/HMIIF.png')
        hdiib = plt.imread('/Users/cretignier/Documents/Sun_fits/SDO_calib/HMIIB.png')

        ai1700 = np.sum(ai1700,axis=2).astype('float')
        hdiif = np.mean(hdiif,axis=2)
        hdiib = np.mean(hdiib,axis=2)

        x,y = np.meshgrid(np.arange(len(hdiib)),np.arange(len(hdiib)))
        r = np.sqrt((x-215)**2+(y-215)**2)
        r[r>=194] = np.nan
        r/=np.nanmax(r)
        mu = np.sqrt(1-r**2)
        ynorm = abs(y-215)/194

        nb_pxl = np.nansum(r==r)

        ai1700[np.isnan(r)] = np.nan
        hdiib[np.isnan(r)] = np.nan
        hdiif[np.isnan(r)] = np.nan

        def clv(image):
            calib = myc.tableXY(np.ravel(r),np.ravel(image))
            calib.supress_nan()
            calib.binned_scatter(20,Show=False,alpha_p=0.01)
            calib.binned_data.interpolate(new_grid=calib.x,replace=False)

            norm = np.ones(len(np.ravel(r)))
            norm[~np.isnan(np.ravel(r))] = calib.binned_data.y_interp
            norm = np.reshape(norm,np.shape(image))
            return norm

        norm = clv(ai1700)
        ai1700/=norm
        ai1700*=100

        norm2 = clv(hdiif)
        hdiif/=norm2

        hdiib = abs(hdiib-0.5)

        vecb = np.ravel(hdiib)
        vecb = vecb[~np.isnan(vecb)]

        veci = np.ravel(hdiif)
        veci = veci[~np.isnan(veci)]

        vec = np.ravel(ai1700)
        vec = vec[~np.isnan(vec)]

        sig_i = np.percentile(veci,86) - np.percentile(veci,50)
        crit_i = np.percentile(veci,50)-3*sig_i

        sig_i2 = np.percentile(vec,50) - np.percentile(vec,3)
        crit_i2 = np.percentile(vec,50)+sig_i2

        sig_i2 = np.percentile(vec,50) - np.percentile(vec,16)
        crit_i2 = np.percentile(vec,50)+2*sig_i2

        mask_spot = (ai1700<=75)&(ynorm<0.70)&(mu>0.30)
        mask_plage = (ai1700>=125)&(ynorm<0.70)&(mu>0.30)
        mask_network = (ai1700>=crit_i2)&(ynorm<0.70)&(mu>0.30)

        for j in range(1):
            roll_plage = mys.reduce_mask_pixel(mask_plage,axis=0)&mys.reduce_mask_pixel(mask_plage,axis=1)
            mask_plage = mask_plage&roll_plage
            roll_spot = mys.reduce_mask_pixel(mask_spot,axis=0)&mys.reduce_mask_pixel(mask_spot,axis=1)
            mask_spot = mask_spot&roll_spot

        for j in range(1):
            roll_plage = mys.reduce_mask_pixel(mask_plage,axis=None)
            mask_plage = mask_plage|roll_plage
            roll_spot = mys.reduce_mask_pixel(mask_spot,axis=None)
            mask_spot = mask_spot|roll_spot   

        mask_plage = mask_plage&(~mask_spot)
        mask_network = mask_network&(~mask_spot)&(~mask_plage)
        plt.figure() ; plt.imshow(mask_network) ; plt.title('%.2f%%'%(100*np.sum(mask_network)/nb_pxl))

        f_plage = 100*np.sum(mask_plage)/nb_pxl
        f_spot = 100*np.sum(mask_spot)/nb_pxl
        f_network = 100*np.sum(mask_network)/nb_pxl

        plt.subplot(2,3,1)
        plt.imshow(mask_plage) ; plt.title('%.2f%%'%(f_plage))
        plt.subplot(2,3,2)
        plt.imshow(mask_spot) ; plt.title('%.2f%%'%(f_spot))
        plt.subplot(2,3,3)
        plt.imshow(mask_network) ; plt.title('%.2f%%'%(f_network))

        mask_spot_sdo = (hdiif<crit_i*0+0.90)&(ynorm<0.70)&(mu>0.30)
        mask_plage_sdo = (hdiib>0.15)&(ynorm<0.70)&(mu>0.30)
        mask_network_sdo = (hdiib<=0.15)&(ynorm<0.70)&(mu>0.30)&(hdiib>0.10)

        f_spot2 = 100*np.sum(mask_spot_sdo)/nb_pxl
        f_plage2 = 100*np.sum(mask_plage_sdo)/nb_pxl
        f_network2 = 100*np.sum(mask_network_sdo)/nb_pxl

        plt.subplot(2,3,4)
        plt.imshow(mask_plage_sdo) ; plt.title('%.2f%%'%(f_plage2))
        plt.subplot(2,3,5)
        plt.imshow(mask_spot_sdo) ; plt.title('%.2f%%'%(f_spot2))
        plt.subplot(2,3,6)
        plt.imshow(mask_network_sdo) ; plt.title('%.2f%%'%(f_network2))

        mask_diff = mask_spot_sdo&(~mask_spot)
        plt.subplot(3,1,1)
        plt.hist(np.ravel(hdiif[mask_spot_sdo]),bins=np.arange(0,1,0.01))
        plt.subplot(3,1,2)
        plt.hist(np.ravel(hdiif[mask_diff]),bins=np.arange(0,1,0.01))
        plt.subplot(3,1,3)
        plt.hist(np.ravel(hdiif[mask_spot]),bins=np.arange(0,1,0.01))

        plt.hist(np.ravel(hdiif[mask_diff]),bins=np.arange(0,1,0.01),cumulative=True,density=True)


        plt.savefig('/Users/cretignier/Documents/Sun_fits/SDO_calib/calib.png')




    liste = []
    #with open("/Users/cretignier/Documents/Sun_fits/MgII/MgII.rtf") as infile:
    with open("/Users/cretignier/Documents/Sun_fits/MgII/Bremen.rtf") as infile:
        for line in infile:
            splited = line.split(', ')
            liste.append([s.split("\\")[0].split('}')[0] for s in splited])
    liste = np.array(liste[10:])
    #liste[:,0] -= 2400000
    liste[:,0] = myf.conv_time(liste[:,0])[0]
    liste = liste.astype('float')

    mg2 = pd.DataFrame(liste,columns=['jdb','mgii'])
    mg2.to_csv("/Users/cretignier/Documents/Sun_fits/MgII/Bremen.csv")

    mg2 = pd.read_csv("/Users/cretignier/Documents/Sun_fits/MgII/Bremen.csv")
    sdo = pd.read_csv('/Users/cretignier/Documents/Sun_fits/SDO_AI1700/database_filled.csv',index_col=0)

    match = myf.match_nearest(np.array(sdo['jdb']),np.array(mg2['jdb']))[:,0:2].astype('int')

    calib = myc.tableXY(np.array(mg2.loc[match[:,1],'mgii'])-0.26370,np.array(sdo.loc[match[:,0],'plage_fill'])+np.array(sdo.loc[match[:,0],'network_corrected_fill']))
    calib.yerr *= 0.0 
    calib.yerr += 0.1
    calib.plot()
    calib.fit_line(recenter=False,offset=True,Draw=True)

    mg2['plage_fill'] = (mg2['mgii']-0.26370)*calib.lin_slope_w+calib.lin_intercept_w

    mg2['deciyear'] = myf.conv_time(np.array(mg2['jdb']))[1]
    sdo['deciyear'] = myf.conv_time(np.array(sdo['jdb']))[1]

    kpn87 = myf.conv_time(['1980-11-23','1981-06-22'])[1]
    kpw11 = myf.conv_time(['1989-10-01','1989-10-02'])[1]
    kpw11_bis = myf.conv_time(['1981-06-22','1981-06-22'])[1]
    iag = myf.conv_time(['2014-02-01','2014-06-30'])[1]
    iag24 = myf.conv_time(['2020-04-08','2020-08-07'])[1]
    harpn = myf.conv_time(['2019-04-24','2020-05-12'])[1]
    molaro = myf.conv_time(['2010-11-23','2010-11-25'])[1]
    harpn2 = myf.conv_time(['2015-06-01','2015-12-12'])[1]
    pepsi = myf.conv_time(['2016-11-15','2016-11-17'])[1]


    a = pd.read_csv('/Users/cretignier/Documents/Yarara/Sun/data/s1d/HARPN/WORKSPACE/Analyse_summary.csv',index_col=0)
    qs_times = myf.conv_time(a.loc[a['CaII_cleaned']<0.1301089709163967,'jdb'])[1]

    a = pd.read_pickle('/Users/cretignier/Documents/Yarara/Sun/data/s1d/HARPN/EXPORT/Atlas_HARPN_YARARA.p')
    qs_times = myf.conv_time(a['jdb_low'])[1]
    as_times = myf.conv_time(a['jdb_high'])[1]

    kpn2 = myf.conv_time(["1981-06-22",
                        "1981-06-21",
                        "1981-06-22",
                        "1980-11-23",
                        "1981-03-24",
                        "1981-03-25",
                        "1981-03-25",
                        "1981-05-11"])[1]

    kpw112 = myf.conv_time(["1989-10-13",
        "1989-10-01",
        "1989-10-13",
        "1989-10-14",
        "1981-06-22"])[1]

    iag2 = myf.conv_time([
    "2014-03-07",
    "2014-03-10",
    "2014-04-16",
    "2014-04-17",
    "2014-04-20",
    "2014-07-11",
    "2014-07-17",
    "2014-07-22",
    "2014-07-23",
    "2014-02-24",
    "2014-03-14",
    "2014-03-20",
    "2014-03-27",
    "2014-06-06",
    "2014-06-07"])[1]

    iag3 = myf.conv_time(list(np.hstack([
    ["2020-04-08"]*9,
    ["2020-04-16"]*2,
    ["2020-04-17"]*5,
    ["2020-04-19"]*6,
    ["2020-04-20"]*14,
    ["2020-04-21"]*8,
    ["2020-04-22"]*13,
    ["2020-04-23"]*17,
    ["2020-05-07"]*9,
    ["2020-06-23"]*3,
    ["2020-06-24"]*4,
    ["2020-07-13"]*7,
    ["2020-07-30"]*16,
    ["2020-07-31"]*5,
    ["2020-08-06"]*4,
    ["2020-08-07"]*1,
    ["2021-05-31"]*17,
    ["2021-06-14"]*13,
    ["2021-06-17"]*1,
    ["2021-06-18"]*12,]))
    )[1]


    plt.figure(figsize=(18,4))
    #plt.plot(mg2['deciyear'],mg2['mgii'],color='k',lw=1)
    plt.plot(mg2['deciyear'],mg2['plage_fill'],color='k',lw=1) ; plt.ylim(0,None)
    #plt.ylabel('Bremen Composite MgII index',fontsize=16)
    plt.ylabel('Filling factor [%]',fontsize=16)
    plt.xlabel('Date [year]',fontsize=16)
    for s in kpn2:
        plt.axvline(x=s,color='b',alpha=0.1,lw=1)
    plt.axvspan(xmin=kpn87[0],xmax=kpn87[0],color='b',alpha=0.3,label='KPN87')
    plt.axvspan(xmin=kpw11[0],xmax=kpw11[1],color='g',alpha=0.3,label='KPW11')
    plt.axvspan(xmin=molaro[0],xmax=molaro[1]+0.01,color='r',alpha=0.3,label='LFC13')
    for s in kpw112:
        plt.axvline(x=s,color='g',alpha=0.1,lw=2)
    plt.axvspan(xmin=kpw11_bis[0],xmax=kpw11_bis[1],color='k',alpha=0.3)
    for s in iag2:
        plt.axvline(x=s,color='limegreen',alpha=0.1,lw=1)
    plt.axvspan(xmin=iag[0],xmax=iag[0],color='limegreen',alpha=0.3,label='IAG16')
    for s in iag3:
        plt.axvline(x=s,color='cyan',alpha=0.1,lw=1)
    plt.axvspan(xmin=iag24[0],xmax=iag24[0],color='cyan',alpha=0.3,label='IAG23')
    for s in pepsi:
        plt.axvline(x=s,color='k',alpha=0.5,lw=1)
    plt.axvspan(xmin=pepsi[0],xmax=pepsi[-1],color='k',alpha=0.3,label='PEP18')
    for s in qs_times:
        plt.axvline(x=s,color='C1',alpha=0.1,lw=1)
    plt.axvspan(xmin=harpn[1],xmax=harpn[1],color='C1',alpha=0.3,label='QS')
    for s in as_times:
        plt.axvline(x=s,color='purple',alpha=0.1,lw=1)
    plt.axvspan(xmin=harpn2[1],xmax=harpn2[1],color='purple',alpha=0.3,label='MA')
    plt.legend(ncol=3,fontsize=12)
    plt.subplots_adjust(left=0.06,right=0.98,top=0.98,bottom=0.13)
    plt.xlim(1980,2025)
    plt.savefig('/Users/cretignier/Documents/Sun_fits/Atlas.pdf')

    
    load = pd.read_pickle('/Users/cretignier/Documents/Yarara/Sun/data/s1d/HARPN/WORKSPACE/Analyse_material.p')
    qs = myc.tableXY(load['wave'],load['reference_spectrum'],0*load['wave'])
    a = pd.read_pickle('/Users/cretignier/Documents/Yarara/Sun/data/s1d/HARPN/EXPORT/Atlas_HARPN_YARARA.p')
    qs = myc.tableXY(a['wave'],a['flux_low'],0*a['wave'])    
    qs_times = myf.conv_time(a['jdb_low'])[1]
    act = myc.tableXY(a['wave'],a['flux_high'],0*a['wave'])    

    kitcat = pd.read_pickle('/Users/cretignier/Documents/Yarara/Sun/data/s1d/HARPN/KITCAT/kitcat_spectrum.p')
    telluric = myc.tableXY(kitcat['wave'],kitcat['flux_telluric'],0*kitcat['wave'])
    telluric.find_min(vicinity=5)

    qs.plot()
    telluric.plot(color='b')

    qs2 = qs.copy()

    mask_telluric = telluric.y_min<0.95
    xt,yt = telluric.x_min[mask_telluric],telluric.y_min[mask_telluric]
    xt = xt[np.argsort(yt)]
    yt = yt[np.argsort(yt)]

    for xi in tqdm(xt):
        mask = abs(qs.x-xi)/xi*3e5<4
        plt.plot(qs.x[mask],qs.y[mask],color='r')
        qs2.masked(~mask,replace=True)
        qs2.interpolate(new_grid=qs.x,method='cubic')
    plt.scatter(xt,yt)

    mask_telluric = (telluric.y_min>0.95)&(telluric.y_min<0.99)
    xt,yt = telluric.x_min[mask_telluric],telluric.y_min[mask_telluric]
    xt = xt[np.argsort(yt)]
    yt = yt[np.argsort(yt)]

    for xi in tqdm(xt):
        mask = abs(qs.x-xi)/xi*3e5<2
        plt.plot(qs.x[mask],qs.y[mask],color='r')
        qs2.masked(~mask,replace=True)
        qs2.interpolate(new_grid=qs.x,method='cubic')
    qs2.plot(color='g')
    plt.scatter(xt,yt)
    telluric.plot(color='b')

    qs2.y[qs2.y<qs.y] = qs.y[qs2.y<qs.y]
    plt.plot(qs.x,qs.y-qs2.y+1,color='k')

    a['flux_low_corrected'] = qs.y - (qs.y - qs2.y)
    a['flux_high_corrected'] = act.y - (qs.y - qs2.y)

    pickle.dump(a,open('/Users/cretignier/Documents/Yarara/Sun/data/s1d/HARPN/EXPORT/Atlas_HARPN_YARARA.p','wb'))

    
    ellwarth_wav, ellwarth_int = fits.getdata('/Users/cretignier/Downloads/atlascheck/AtlasData/solarspectrum_mu1.00.fits')

    reiners_wav = np.flip(1/fits.open('/Users/cretignier/Downloads/atlascheck/AtlasData/iag_telfree_111219.fits')[1].data['v'] * 10e7) #Convert wavenumber to angstrom
    reiners_int = np.flip(fits.open('/Users/cretignier/Downloads/atlascheck/AtlasData/iag_telfree_111219.fits')[1].data['s'])
    reiners_wav_air = myf.conv_void_air(reiners_wav)

    qs2 = pd.read_pickle('/Users/cretignier/Downloads/atlascheck/AtlasData/Analyse_material_new.p')


    df3 = pd.read_csv('/Users/cretignier/Downloads/atlascheck/AtlasData/meftah_data.txt', delim_whitespace=True)
    selected_columns = df3[['wave', 'normed_flux']]
    meftah_wav = selected_columns['wave']
    meftah_int = selected_columns['normed_flux']

    meftah_wav = meftah_wav.to_numpy()
    meftah_int = meftah_int.to_numpy()
    meftah_wav_air = myf.conv_void_air(meftah_wav)

    molaro_a = pd.read_csv('/Users/cretignier/Downloads/atlascheck/AtlasData/molaro_table_a.txt')
    molaro_wav_a = molaro_a['wave']
    molaro_int_a = molaro_a['normed_flux']

    molaro_wav_a = molaro_wav_a.to_numpy()
    molaro_int_a = molaro_int_a.to_numpy()

    molaro_b = pd.read_csv('/Users/cretignier/Downloads/atlascheck/AtlasData/molaro_table_b.txt')
    molaro_wav_b = molaro_b['wave']
    molaro_int_b = molaro_b['normed_flux']

    molaro_wav_b = molaro_wav_b.to_numpy()
    molaro_int_b = molaro_int_b.to_numpy()

    df2 = pd.read_csv('/Users/cretignier/Downloads/atlascheck/AtlasData/filtered_wallace_data.txt', delim_whitespace=True)

    wallace_wave = df2['wave']
    wallace_int = df2['flux']

    wallace_wave = wallace_wave.to_numpy()
    wallace_int = wallace_int.to_numpy()

    wallace_wave = myf.conv_void_air(wallace_wave)

    df1 = pd.read_csv('/Users/cretignier/Downloads/atlascheck/AtlasData/neckel_data.txt', delim_whitespace=True)

    neckel_wave = df1['wave']
    neckel_int = df1['intensity']

    neckel_wave = neckel_wave.to_numpy()
    neckel_int = neckel_int.to_numpy()

    qs = myc.tableXY(qs2['wave'],qs2['reference_spectrum']*qs2['correction_factor'],0*qs2['wave'])
    iag16 = myc.tableXY(reiners_wav_air,reiners_int,0*reiners_wav)
    hrs23 = myc.tableXY(meftah_wav_air,meftah_int,0*meftah_int)
    lfc13a = myc.tableXY(molaro_wav_a, molaro_int_a,0*molaro_wav_a)
    lfc13b = myc.tableXY(molaro_wav_b, molaro_int_b,0*molaro_wav_b)
    kpw11 = myc.tableXY(wallace_wave, wallace_int, 0*wallace_wave)
    kpw87 = myc.tableXY(neckel_wave, neckel_int, 0*neckel_wave)

    qs.order()
    iag16.order()
    hrs23.order()
    lfc13a.order()
    lfc13b.order()
    kpw11.order()
    kpw87.order()

    telluric = pd.read_pickle('/Users/cretignier/Documents/Python/Material/model_telluric.p')
    tel = myc.tableXY(telluric['wave'],telluric['flux_norm']+0.1,telluric['wave']*0)

    qs.plot()
    iag16.plot(color='g')
    hrs23.plot(color='purple')
    kpw11.plot(color='pink')
    kpw87.plot(color='orange')
    lfc13a.plot(color='r')
    lfc13b.plot(color='b')
    tel.plot()

    G2 = np.loadtxt('/Users/cretignier/Documents/Python/MASK_CCF/G2.txt')

    tel.clip(min=[5800,None],max=[6800,None])
    tel.find_min()
    mini = tel.x_min[(1.1-tel.y_min)>0.01]

    mask_tel = np.zeros(len(tel.x)).astype('bool')
    for m in mini:
        mask_tel[abs(tel.x-m)/m*3e5<3] = True

    ref = hrs23.copy()
    ref.interpolate(new_grid=tel.x,replace=True)
    ref.ccf(G2)
    rv0 = ref.ccf_params['cen'].value

    metrics = {}
    dico = {'QS':qs,'AIG16':iag16,'KPW11':kpw11,'KPW87':kpw87}
    for m in ['QS','AIG16','KPW11','KPW87']:
        spec = dico[m].copy()
        spec.clip(min=[5800,None],max=[6800,None])
        spec.reject_twin()
        spec.interpolate(new_grid=ref.x,replace=True)
        spec.ccf(G2)
        rv =  spec.ccf_params['cen'].value
        print(rv,rv-rv0)

        spec.rv_shift(-(rv-rv0)/1000)

        metric = spec.y/ref.y
        mask_line = ref.y<0.98
        continuum = np.median(metric[(~mask_line)&(~mask_tel)])
        metric[(mask_line)|(~mask_tel)] = np.nan
        metrics[m] = metric/continuum

        plt.figure()
        tel.plot()
        ref.plot(color='g')
        spec.plot(color='b')
        plt.plot(ref.x,metric,color='r')
    
    plt.figure(figsize=(6,12))
    for i,m in enumerate(['QS','AIG16','KPW11','KPW87']):
        plt.subplot(4,1,i+1)
        m2 = 100*(np.nanmedian(metrics[m])-1)
        m1 = 100*(np.nanmedian(metrics[m])-1) - 100*(np.nanpercentile(metrics[m],16)-1)
        m3 = 100*(np.nanpercentile(metrics[m],84)-1) - 100*(np.nanmedian(metrics[m])-1)

        plt.hist(metrics[m],bins=np.linspace(0.9,1.02,50),label='Med = %.2f %% + %.2f - %.2f %%'%(m2,m3,m1))
        plt.axvline(x=1,color='k')
        plt.legend()
        plt.xlabel('%s / HRS23 '%(m))
    plt.subplots_adjust(hspace=0.35,top=0.97,bottom=0.10,right=0.97)



    if False:

        import astropy.units as u
        import sunpy.map
        from sunpy.net import Fido
        from sunpy.net import attrs as a

        # Define the time range and wavelength for AIA 1700 Å images
        start_time = '2025-01-13T00:00:00'
        end_time = '2025-01-18T01:00:00'
        wavelength = 1700 * u.angstrom
        nth = 42

        # Search for data with the specified attributes:
        result = Fido.search(a.Time(start_time, end_time),
                            a.Instrument('AIA'),
                            a.Wavelength(wavelength))

        selected_result = result[0][::nth]
        print(f"Selected every {nth}th observation:")
        print(selected_result)

        # Download the files from the selected search results
        downloaded_files = Fido.fetch(selected_result)
        print("Downloaded files:")
        for file in downloaded_files:
            print(file)

        # Process each file: load as SunPy map and resample to 512x512 pixels
        rebinned_files = []
        for file in downloaded_files:
            # Load the full-resolution image as a SunPy map
            aia_map = sunpy.map.Map(file)
            
            # Resample to 512x512 pixels
            map_512 = aia_map.resample((512, 512))
            
            # Save the rebinned map (optional)
            new_filename = file.replace('.fits', '_512.fits')
            map_512.save(new_filename)
            rebinned_files.append(new_filename)

        print("Rebinned (512x512) files saved:")
        for file in rebinned_files:
            print(file)


    download_aia(day=1, month=1, year=2025, size=1024, bin_time=0.01)

    def download_aia(
            day = 1,
            month = 1,
            year = 2025,
            raw_dir = '/Users/cretignier/Documents',
            output = '/Users/cretignier/Documents/Sun_fits/SDO_AI1700/images', 
            size = 1024, 
            bin_time = 0.01):
        
        os.system('cd %s'%(raw_dir))
        m = str(month).zfill(2)
        d = str(day).zfill(2)
        for j in np.arange(0,2300,100):
            j = str(j).zfill(4)
            print('wget -r -np -A "*1700.fits" http://jsoc2.stanford.edu/data/aia/synoptic/%.0f/%s/%s/H%.0f/'%(year,m,d,j))
            os.system('wget -r -np -A "*1700.fits" http://jsoc2.stanford.edu/data/aia/synoptic/%.0f/%s/%s/H%s/'%(year,m,d,j))

            all_files = np.sort(glob.glob('%s/jsoc2.stanford.edu/data/aia/synoptic/%.0f/%s/%s/H%.0f/*1700.fits'%(raw_dir,year,m,d,j)))
            stack = []
            jdbs = []
            for f in tqdm(all_files):
                file_open = fits.open(f)
                time0 = file_open[1].header['DATE-OBS']
                jdb = myf.conv_time([time0])[0][0]
                data = file_open[1].data
                flux = np.ravel(data)
                binned = data - np.min(flux)
                maxi = np.nanpercentile(binned,99)
                binned = binned / maxi                    
                stack.append(binned)
                jdbs.append(jdb)
            stack = np.array(stack)
            jdbs = np.array(jdbs)  
            jdbs0 = jdbs - np.min(jdbs) 
            index = myf.ndim_binning(
                array=jdbs0[:,np.newaxis].T, 
                bins=[np.arange(0, np.max(jdbs0)+bin_time, bin_time)])[0]
            
            for i in np.unique(index):
                loc = (index==i)
                j = np.mean(jdbs[loc])
                s = np.mean(stack[loc],axis=0)
                tt = myf.conv_time([j])[2][0]
                name = tt[0:4]+tt[5:7]+tt[8:10]+'_'+tt[11:13]+tt[14:16]+tt[17:19]+'_1024_1700.png'

                s = s.reshape(np.shape(s)[0]//2, 2, np.shape(s)[1]//2, 2, 1).mean(axis=(1, 3))
                s = s[:,:,0]

                plt.figure(figsize=(size*0.01,size*0.01))
                plt.axes([0,0,1,1])
                plt.imshow(s,cmap='grey',vmin=0,vmax=1.00,aspect='auto')
                plt.axis('equal')
                plt.savefig(output+'/'+name)
                plt.close('all')

        #os.system('rm -rf %s/jsoc2.stanford.edu/'%(raw_dir))
                















