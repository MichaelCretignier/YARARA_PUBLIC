"""
@author: Cretignier Michael 
@university University of Geneva
"""

import datetime
import glob as glob
import json
import math
import multiprocessing as multicpu
import os
import pickle
import sys
import threading
import time
import warnings
from functools import reduce
from itertools import combinations, compress, product
from tkinter import FALSE

import astropy.coordinates as astrocoord
import astropy.time as Time
import astropy.visualization.hist as astrohist
import matplotlib.pylab as plt
import numpy as np
import pandas as pd
import psutil
import scipy.special as sse
import scipy.stats as stats
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, Galactic, SkyCoord, get_sun

try:
    from astropy.coordinates import get_moon
except:
    from astropy.coordinates import get_body
    def get_moon(time,location):
        return get_body('moon', time, location)

from astropy.io import fits
from astropy.modeling.models import Voigt1D
from astroquery.simbad import Simbad
from colorama import Fore
from matplotlib.ticker import AutoMinorLocator, FormatStrFormatter, MultipleLocator
from matplotlib.widgets import Button, RadioButtons, Slider
from mpl_toolkits.mplot3d import Axes3D
from PyAstronomy import pyasl
from scipy import ndimage, signal
from scipy.interpolate import interp1d
from scipy.linalg import solve_banded
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
from scipy.spatial import Delaunay
from scipy.special import gamma, legendre
from scipy.stats import boxcox, norm
from tqdm import tqdm

import arve
import my_variables as myv
import SG_G_P_SIM
import SG_G_P_SIM_EXPO
#import SG_G_P_SIM_JAX

try:
    np.warnings.filterwarnings('ignore', category=RuntimeWarning)
except:
    warnings.filterwarnings('ignore', category=RuntimeWarning)

import astroquery

simbad_version = astroquery.__version__
if simbad_version=='0.4.3':
    simbad_ids = 'IDS'
    simbad_kws = myv.simbad_kws['0.4.3']
    gaia_kws = myv.gaia_kws['0.4.3']
else:
    simbad_ids = 'ids'
    simbad_kws = myv.simbad_kws['0.4.10']
    gaia_kws = myv.gaia_kws['0.4.10']

pickle_protocol_version = 5

#astronomical units

udeg = 1*u.deg 
uarcmin = 1*u.arcmin 

#astronomical constant 

Mass_sun = 1.99e30
Mass_earth = 5.97e24
Mass_jupiter = 1.89e27

radius_sun = 696343*1000
radius_earth = 6352*100
G_cst = 6.67e-11
au_m = 149597871*1000

cwd = os.getcwd()
root = '/'.join(cwd.split('/')[:-1])

table_star = pd.read_csv(root+'/Python/database/STARNAME/athyg_v24.csv',index_col=0,low_memory=False)
table_star_small = pd.read_csv(root+'/Python/database/STARNAME/athyg_24_reduced_m10.csv',index_col=0,low_memory=False)

prop_cycle = plt.rcParams['axes.prop_cycle']
colors_cycle_mpl = prop_cycle.by_key()['color']

# statistical

def print_ram_available():
    os.system(
        'echo "CPU cores: $(sysctl -n hw.ncpu)"; '
        'vm_stat | awk \'/Pages free/ {gsub("\\\\.","",$3); '
        'print "Free memory: " $3 * 4096 / 1048576 " MB"}\''
    )

def print_ram(step=''):
    process = psutil.Process(os.getpid())
    mem_usage = process.memory_info().rss / (1024 * 1024)/1000  # Conversion en Mo

    print(Fore.CYAN +"\n [COMP] RAM used now (%s) : %.2f Go"%(step,mem_usage),Fore.RESET+'')


def mass_format(mass):
    """mass provided in Earth-mass by default"""
    codesname = ['Me','Mn','Mj','Ms']
    codeslatex = ['$M_{\\oplus}$','$M_{Nep}$','$M_{Jup}$','$M_{\\odot}$']
    mass2 = mass/np.array([1.00,17.15,317.83,333000])
    loc = np.where(mass2<15)[0][0]
    code = '%.2f:%s:%s'%(mass2[loc],codeslatex[loc],codesname[loc])
    code2 = r'%s %s'%(code.split(':')[0],code.split(':')[1])
    return code2


def find_turbulence(teff, logg):
    """From Bruntt+10 """
    
    if logg>4.0:
        DT = teff-5700

        vmac = 2.26 + 2.90e-3*DT + 5.86e-7*DT**2  #Eq 9  (5000-6500K + log<4.0) 
        vmic = 1.01 + 4.56e-4*DT + 2.75e-7*DT**2  #Eq 10 (5000-6500K + log<4.0)

        if teff<4750:
            vmac = 0.5
            vmin = 1.0
        if teff>6500:
            vmin = 1.5
            vmac = 4.5
    else:
        vmic = 1.0
        vmac = 1.0

    return vmic,vmac

def find_stellar_mass_radius_MS(Teff, logg,samples=1000):
    samples_T = np.random.randn(samples)*75+Teff
    samples_g = np.random.randn(samples)*0.07+logg

    samples_m = (samples_T/5772)**(4/3)*(10**(samples_g-4.437))**(-1/3)
    mass = np.median(samples_m)
    mass_std = mad(samples_m)

    samples_m = samples_m[samples_m>0]

    samples_R = 0.5*(4.437+np.log10(samples_m)-samples_g) #Smette 2005
    radius = np.median(10**samples_R)
    radius_std = mad(10**samples_R)

    return mass, mass_std, radius, radius_std, samples_m, samples_R

def find_stellar_mass_radius(Teff, sp_type='G2V'):
    """Habets 1981 calibration curve"""
    lim=0
    for k in sp_type[::-1]:
        try:
            int(k)
            break
        except:
            lim+=1
    
    class_lum = sp_type[len(sp_type)-lim:]
    if class_lum=='':
        class_lum='V'    
    if class_lum!='V':
        class_lum='IV'
    calib = pd.read_pickle(root+'/Python/Material/logT_logM_logR.p')[class_lum]

    m = interp1d(10**calib['log(T)'],10**calib['log(M/Ms)'], kind='linear', bounds_error=False, fill_value='extrapolate')(np.array([Teff]))
    r = interp1d(10**calib['log(T)'],10**calib['log(R/Rs)'], kind='linear', bounds_error=False, fill_value='extrapolate')(np.array([Teff]))

    log_g = 2+np.log10(6.67e-11*(m*1.98e30)/(r*696342000)**2)
    return m[0], r[0], log_g[0]


def sort_hd(names):
    number = [n[2:] for n in names]
    for n in np.arange(len(number)):
        try:
            int(number[n][-1])
        except:
            number[n] = number[n][:-1]
    number = np.array(number).astype('int')
    sort = np.argsort(number)
    return names[sort],sort

def readlines(filename,bytes_list=[[0,6],[79,85]]):
    fin=open(filename,'r')
    lines = fin.readlines()
    output = []
    for l in lines:
        output.append([l[b[0]:b[1]].replace(' ','') for b in bytes_list])
    return np.array(output)

def sexagesimal_to_decimal(coord_str):
    """
    Convert a sexagesimal coordinate string like '+37 43 07.240'
    to decimal degrees.
    """
    sign = -1 if coord_str.strip().startswith('-') else 1
    parts = coord_str.strip().replace('+', '').replace('-', '').split()

    degrees = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2])

    decimal = degrees + minutes / 60 + seconds / 3600
    return sign * decimal

def conv_star_coordinates(ra,dec):
    if type(np.array(ra)[0])==str:
        ra = np.array(ra)
        dec = np.array(dec)

        ra = np.array([sexagesimal_to_decimal(r) for r in ra])
        dec = np.array([sexagesimal_to_decimal(d) for d in dec])

    return ra,dec


def plot_galactic_position(ra,dec,pc,lim=50,file_ref='Star_coordinates.csv'):
    
    star = SkyCoord(ra,dec,pc, unit=(u.hourangle, u.deg, u.pc))
    stars = pd.read_csv('./database/STAR_INFO/'+file_ref,index_col=0)
    stars = SkyCoord(np.array(stars['ra']),np.array(stars['dec']),np.array(stars['dist']), unit=(u.hourangle, u.deg, u.pc)) 

    fig, ax = plt.subplots(2,1,figsize=(8, 8), 
                           subplot_kw=dict(projection="aitoff"))
    ax[0].set_title('                                                    %s | %s '%(ra,dec))
    
    sph = stars.spherical
    ax[0].scatter(-sph.lon.wrap_at(180*u.deg).radian,
                    sph.lat.radian,s=5,
                    color='k')

    sph2 = star.spherical
    ax[0].scatter(-sph2.lon.wrap_at(180*u.deg).radian,
                    sph2.lat.radian,s=50,
                    color='r')

    ax[0].grid()
    ax[0].set_xlabel('RA [deg]')
    ax[0].set_ylabel('Dec [deg]')

    plt.subplot(2,2,3) ; ax1 = plt.gca()
    plt.axhline(y=0,color='k',lw=1)
    plt.axvline(x=0,color='k',lw=1)
    plt.xlim(-lim,lim)
    plt.ylim(-lim,lim)
    plt.plot([0,star.cartesian.x.value],[0,star.cartesian.y.value],color='r',marker='.')
    plt.scatter(stars.cartesian.x.value,stars.cartesian.y.value,color='k',marker='.',alpha=0.1)
    plt.xlabel('X [pc]')
    plt.ylabel('Y [pc]')
    plt.plot(25*np.cos(np.linspace(0,2*np.pi,100)),25*np.sin(np.linspace(0,2*np.pi,100)),color='k',ls='--')

    distance = np.sqrt(star.cartesian.x.value**2+star.cartesian.y.value**2+star.cartesian.z.value**2)
    distance_ly = distance*3.26

    plt.subplot(2,2,4,sharey=ax1)
    plt.title('Dist = %.1f pc (%.0f ly)'%(distance,distance_ly))
    plt.axhline(y=0,color='k',lw=1)
    plt.axvline(x=0,color='k',lw=1)
    plt.xlim(-lim,lim)
    plt.ylim(-lim,lim)

    plt.plot([0,star.cartesian.x.value],[0,star.cartesian.z.value],color='r',marker='.')
    plt.scatter(stars.cartesian.x.value,stars.cartesian.z.value,color='k',marker='.',alpha=0.1)
    plt.plot(25*np.cos(np.linspace(0,2*np.pi,100)),25*np.sin(np.linspace(0,2*np.pi,100)),color='k',ls='--')
    plt.xlabel('X [pc]')
    plt.ylabel('Z [pc]')
    plt.subplots_adjust(wspace=0.35)


def solar_vsini(jdb):

    year,coeff = (365.256363,np.array([ 1.99593166e+00, -1.59271519e-02, -1.70094617e-02,  2.13570994e-02, 2.89620347e-02,  1.09877610e-03,  1.50833994e-04])) #365.256363
    #year,coeff = (365.242190,np.array([ 1.99593024e+00, -1.65829263e-02, -1.63717163e-02,  2.35615276e-02, 2.71994635e-02,  1.10845043e-03,  2.26158639e-05])) #365.242190

    base_vec = np.array([
        np.ones(len(jdb)),
        np.sin(2*np.pi*jdb/year),np.cos(2*np.pi*jdb/year),
        np.sin(2*np.pi*jdb/(year/2)),np.cos(2*np.pi*jdb/(year/2)),
        np.sin(2*np.pi*jdb/(year/3)),np.cos(2*np.pi*jdb/(year/3)),
        ])

    model = np.dot(coeff[:,np.newaxis].T,base_vec)[0]

    return model

def split_compiler(filename,max_size_mb=45,axis='X'):
    
    size_bytes = os.path.getsize(filename)
    size_mb = size_bytes / (1024**2)
    nb_split = int(np.ceil(size_mb/max_size_mb))
    a = np.load(filename)

    fileroot = '/'.join(filename.split('/')[0:-1])
    fileroot = '/'.join(filename.split('/')[0:-1])
    filename = filename.split('/')[-1]

    tp = a[0,0]
    count = 0

    if axis=='X':
        length = np.linspace(0,np.shape(a)[1],nb_split+1).astype('int')
        length[-1] = length[-1]+1 
        for i1,i2 in zip(length[0:-1],length[1:]):
            count+=1
            np.save(fileroot+'/compile_split_'+axis+'_N'+str(count)+'_of_file_'+filename,a[:,i1:i2].astype(tp))

    if axis=='Y':
        length = np.linspace(0,np.shape(a)[0],nb_split+1).astype('int')  
        length[-1] = length[-1]+1 
        for i1,i2 in zip(length[0:-1],length[1:]):
            count+=1
            np.save(fileroot+'/compile_split_'+axis+'_N'+str(count)+'_of_file_'+filename,a[i1:i2].astype(tp))

    

def get_info_lvl2(file,kw1,kw2):
    try:
        value = file[kw1][kw2]
    except:
        value = np.nan
    return value

def gp_activity_components(sptype='G2', Teff=None, Log_g=None, Ms=1.00, Rs=None, FeH=0.0, tspan=10, tstep=1, Plot=True, binning=0, white_noise=0, rv_range=7, figname='ACT_COMP_PSD', code='old'):

    if Ms<0.2:
        Ms=0.2

    if (Rs is None)&(Log_g is not None):
        Rs = np.sqrt(Ms*10**(4.437-Log_g))

    if code=='old':
        t = np.arange(0,tspan,tstep/(24*60)) #in minutes
        rv_test, rv_G, rv_SG, rv_P, params_fish, params_all, params_osc = SG_G_P_SIM.comp_sim(t, ['SG', 'G', 'P'], Ms, Rs, Teff,  wn = 0.0)
    else:
        texp_code = binning*60 #in minutes
        t = np.arange(0,tspan,tstep/(24*60)) #in minutes
        rv_test, rv_G, rv_SG, rv_P, params_fish = SG_G_P_SIM_EXPO.comp_sim(t, ['SG', 'G', 'P'], Ms, Rs, Teff, texp_code, wn = None)

    vrad_comp = {}
    vrad_comp["time_val"] = t*24*60
    vrad_comp["Oscillations"] = rv_P
    vrad_comp["Granulation"] = rv_G
    vrad_comp["Supergranulation"] = rv_SG
    vrad_comp["Total"] = (rv_P + rv_G + rv_SG)
    vrad_comp["White"] = np.random.randn(len(t))*white_noise

    if (binning)&(code=='old'):
        vrad_comp_bin = vrad_comp.copy() 
        index = np.array_split(np.arange(len(t)),int(len(t)/binning))
        for kw in list(vrad_comp_bin.keys()):
            vrad_comp_bin[kw] = np.array([np.mean(vrad_comp_bin[kw][i]) for i in index])
    else:
        vrad_comp_bin = vrad_comp.copy() 
        for kw in list(vrad_comp_bin.keys()):
            vrad_comp_bin[kw] = vrad_comp_bin[kw]
        vrad_comp_bin['time_val'] = vrad_comp['time_val']
    vrad_comp_bin['White'] = np.random.randn(len(vrad_comp_bin['time_val']))*white_noise

    if Plot:
        plt.figure(figname,figsize=(6,9))
        if binning:
            plt.suptitle('GP | texp = %.0f min'%(binning*tstep))
        else:
            plt.suptitle('GP')
        plt.subplot(5,1,1) ; ax = plt.gca()
        plt.title(r'$M_s$ = %.2f | $T_{eff}$ = %.0f | Logg = %.2f | FeH = %.2f'%(Ms,Teff,Log_g,FeH))
        plt.ylabel('RV WN [m/s]')
        plt.plot(vrad_comp['time_val']/60,vrad_comp['White'],label=r'rms = %.2f m/s'%(white_noise))
        plt.plot(vrad_comp_bin['time_val']/60,vrad_comp_bin['White'],marker='.',markersize=3,color='k',label=r'rms = %.2f m/s'%(np.std(vrad_comp_bin['White'])))
        plt.legend(loc=1,ncol=2)
        plt.subplot(5,1,2,sharey=ax,sharex=ax)
        plt.plot(vrad_comp['time_val']/60,vrad_comp['Oscillations'],label=r'rms = %.2f m/s'%(np.std(vrad_comp['Oscillations'])))
        plt.plot(vrad_comp_bin['time_val']/60,vrad_comp_bin['Oscillations'],marker='.',markersize=3,color='k',label=r'rms = %.2f m/s'%(np.std(vrad_comp_bin['Oscillations'])))
        plt.legend(loc=1,ncol=2)
        plt.ylabel('RV Osc. [m/s]')
        plt.tick_params(top=True,direction='inout')
        plt.subplot(5,1,3,sharey=ax,sharex=ax)
        plt.plot(vrad_comp['time_val']/60,vrad_comp['Granulation'],label=r'rms = %.2f m/s'%(np.std(vrad_comp['Granulation'])))
        plt.plot(vrad_comp_bin['time_val']/60,vrad_comp_bin['Granulation'],marker='.',markersize=3,color='k',label=r'rms = %.2f m/s'%(np.std(vrad_comp_bin['Granulation'])))
        plt.legend(loc=1,ncol=2)
        plt.ylabel('RV Gran. [m/s]')
        plt.tick_params(top=True,direction='inout')
        plt.subplot(5,1,4,sharey=ax,sharex=ax)
        plt.plot(vrad_comp['time_val']/60,vrad_comp['Supergranulation'],label=r'rms = %.2f m/s'%(np.std(vrad_comp['Supergranulation'])))
        plt.plot(vrad_comp_bin['time_val']/60,vrad_comp_bin['Supergranulation'],marker='.',markersize=3,color='k',label=r'rms = %.2f m/s'%(np.std(vrad_comp_bin['Supergranulation'])))
        plt.legend(loc=1,ncol=2)
        plt.ylabel('RV SGran. [m/s]')
        plt.tick_params(top=True,direction='inout')
        plt.subplot(5,1,5,sharey=ax,sharex=ax)
        plt.plot(vrad_comp['time_val']/60,vrad_comp['Total']+vrad_comp['White'],label=r'rms = %.2f m/s'%(np.std(vrad_comp['Total']+vrad_comp['White'])))
        plt.plot(vrad_comp_bin['time_val']/60,vrad_comp_bin['Total']+vrad_comp_bin['White'],marker='.',markersize=3,color='k',label=r'rms = %.2f m/s'%(np.std(vrad_comp_bin['Total']+vrad_comp_bin['White'])))
        plt.legend(loc=1,ncol=2)
        plt.ylabel('RV Tot. [m/s]')
        plt.xlabel('Time [hours]')
        if rv_range:
            plt.ylim(-rv_range,rv_range)
        else:
            plt.ylim(np.min(vrad_comp['Total']),np.max(vrad_comp['Total']))
        plt.tick_params(top=True,direction='inout')
        plt.xlim(1,np.max(vrad_comp["time_val"])/60)
        plt.subplots_adjust(hspace=0,bottom=0.06,top=0.90)

    return vrad_comp


def arve_activity_components(sptype='G2', Ms=None, Rs=None, Teff=None, Log_g=None, FeH=None, tspan=10, tstep=1, Plot=False, binning=0, white_noise=0, SG=True, rv_range=7, figname='ACT_COMP_ARVE', xvar='h', col=[1,1], plot_wn=True, indicate=['ms','teff','logg','feh']):
    """tspan in days, tstep in minutes"""

    system = arve.ARVE()
    system.id = "Test"
    system.star.stellar_parameters = {"sptype": sptype}
    system.star.get_stellar_parameters()

    if Teff is not None:
        system.star.stellar_parameters['Teff'] = np.round(Teff,0)
    if Log_g is not None:
        system.star.stellar_parameters['logg'] = np.round(Log_g,2)
    if FeH is not None:
        system.star.stellar_parameters['Fe_H'] = np.round(FeH,2)
    if Ms is not None:
        system.star.stellar_parameters['M'] = np.round(Ms,2)
    if Rs is not None:
        system.star.stellar_parameters['R'] = np.round(Rs,2)

    system.star.add_vpsd_components()
    system.star.simulate_vrad_from_vpsd_components(time_start=0, time_stop=tspan, time_step=tstep/(24*60))
    vrad_comp = system.data.vrad["vrad_comp"] # 'time_val', 'Oscillations', 'Granulation', 'Supergranulation', 'Total', 'Total_without_noise'
    vrad_comp["time_val"] = vrad_comp["time_val"]*24*60
    vrad_comp["Oscillations"] = vrad_comp["Oscillations"]*1000
    vrad_comp["Granulation"] = vrad_comp["Granulation"]*1000
    vrad_comp["Total"] = vrad_comp["Total"]*1000 - vrad_comp["Supergranulation"]*(1-int(SG))*1000
    vrad_comp["Supergranulation"] = vrad_comp["Supergranulation"]*1000*int(SG)
    vrad_comp["White"] = np.random.randn(len(vrad_comp["time_val"]))*white_noise

    if bool(binning)&bool(Plot):
        vrad_comp_bin = vrad_comp.copy() 
        index = np.array_split(np.arange(len(vrad_comp["time_val"])),int(len(vrad_comp["time_val"])/binning))
        for kw in list(vrad_comp_bin.keys()):
            vrad_comp_bin[kw] = np.array([np.mean(vrad_comp_bin[kw][i]) for i in index])
    else:
        vrad_comp_bin = vrad_comp.copy() 
        for kw in list(vrad_comp_bin.keys()):
            vrad_comp_bin[kw] = vrad_comp_bin[kw]*0
        vrad_comp_bin['time_val'] = vrad_comp['time_val']
    vrad_comp_bin['White'] = np.random.randn(len(vrad_comp_bin['time_val']))*white_noise

    norm = 1
    if xvar=='h':
        norm = 60
    else:
        norm = 1
    
    if Plot:
        nrows = 4 + int(plot_wn)
        row = 0
        plt.figure(figname,figsize=(6,9))
        if binning:
            plt.suptitle('ARVE | texp = %.0f min'%(binning*tstep))
        else:
            plt.suptitle('ARVE')
        plt.subplot(nrows,col[0],row*col[0] + col[1]) ; ax = plt.gca()
        row += 1
        title = ''
        for i in indicate:
            if i=='ms':
                title+=r'$M_s$ = %.2f | '%(Ms)
            if i=='teff':
                title+=r'$T_{eff}$ = %.0f | '%(Teff)
            if i=='logg':
                title+=r'Logg = %.2f | '%(Log_g)
            if i=='feh':
                title+=r'FeH = %.2f'%(FeH)
        plt.title(title,fontsize=14)
        plt.plot(vrad_comp['time_val']/norm,vrad_comp['Oscillations'],label=r'rms = %.2f m/s'%(np.std(vrad_comp['Oscillations'])))
        if binning!=0:
            plt.plot(vrad_comp_bin['time_val']/norm,vrad_comp_bin['Oscillations'],marker='.',markersize=3,color='k',label=r'rms = %.2f m/s'%(np.std(vrad_comp_bin['Oscillations'])))
        plt.legend(loc=1,ncol=1)
        plt.ylabel('Osc. [m/s]',fontsize=14)
        plt.tick_params(top=True,direction='inout')
        plt.subplot(nrows,col[0],row*col[0] + col[1],sharey=ax,sharex=ax)
        row += 1
        plt.plot(vrad_comp['time_val']/norm,vrad_comp['Granulation'],label=r'rms = %.2f m/s'%(np.std(vrad_comp['Granulation'])))
        if binning!=0:
            plt.plot(vrad_comp_bin['time_val']/norm,vrad_comp_bin['Granulation'],marker='.',markersize=3,color='k',label=r'rms = %.2f m/s'%(np.std(vrad_comp_bin['Granulation'])))
        plt.legend(loc=1,ncol=1)
        plt.ylabel('Gran. [m/s]',fontsize=14)
        plt.tick_params(top=True,direction='inout')
        plt.subplot(nrows,col[0],row*col[0] + col[1],sharey=ax,sharex=ax)
        row += 1
        plt.plot(vrad_comp['time_val']/norm,vrad_comp['Supergranulation'],label=r'rms = %.2f m/s'%(np.std(vrad_comp['Supergranulation'])))
        if binning!=0:
            plt.plot(vrad_comp_bin['time_val']/norm,vrad_comp_bin['Supergranulation'],marker='.',markersize=3,color='k',label=r'rms = %.2f m/s'%(np.std(vrad_comp_bin['Supergranulation'])))
        plt.legend(loc=1,ncol=1)
        plt.ylabel('SGran. [m/s]',fontsize=14)
        plt.tick_params(top=True,direction='inout')
        
        if plot_wn:
            plt.subplot(nrows,col[0],row*col[0] + col[1],sharey=ax,sharex=ax)
            row += 1
            plt.ylabel('WN [m/s]',fontsize=14)
            plt.plot(vrad_comp['time_val']/norm,vrad_comp['White'],label=r'rms = %.2f m/s'%(white_noise))
            if binning!=0:
                plt.plot(vrad_comp_bin['time_val']/norm,vrad_comp_bin['White'],marker='.',markersize=3,color='k',label=r'rms = %.2f m/s'%(np.std(vrad_comp_bin['White'])))
            plt.legend(loc=1,ncol=1)
        plt.subplot(nrows,col[0],row*col[0] + col[1],sharey=ax,sharex=ax)
        plt.plot(vrad_comp['time_val']/norm,vrad_comp['Total']+vrad_comp['White'],label=r'rms = %.2f m/s'%(np.std(vrad_comp['Total']+vrad_comp['White'])))
        if binning!=0:
            plt.plot(vrad_comp_bin['time_val']/norm,vrad_comp_bin['Total']+vrad_comp_bin['White'],marker='.',markersize=3,color='k',label=r'rms = %.2f m/s'%(np.std(vrad_comp_bin['Total']+vrad_comp_bin['White'])))
        plt.legend(loc=1,ncol=1)
        plt.ylabel('Tot. [m/s]',fontsize=14)
        if xvar=='h':
            plt.xlabel('Time [hours]',fontsize=14)
        else:
            plt.xlabel('Time [min]',fontsize=14)
        if rv_range:
            plt.ylim(-rv_range,rv_range)
        else:
            plt.ylim(np.min(vrad_comp['Total']),np.max(vrad_comp['Total']))
        plt.xlim(1,np.max(vrad_comp["time_val"])/norm)
        plt.tick_params(top=True,direction='inout')
        plt.subplots_adjust(hspace=0,bottom=0.06,top=0.90)

    return vrad_comp


def rv_budget(jdb_raw, texp_raw, Teff=5775, Log_g=4.44, FeH=0.0, Ms=1.0, Rs=1.0, Plot=False, code='ARVE', niter=100):
    """texp in sec"""
    
    if code=='ARVE':
        vrad_comp = arve_activity_components(Teff = Teff, Log_g = Log_g, Ms = Ms, Rs = Rs,
            FeH = FeH, tspan = 7, Plot = False, tstep = 1/6, binning=0, white_noise=0)   #tstep is the sampling + integration element here

    elif code=='GP':
        vrad_comp = gp_activity_components(Teff = Teff, Log_g = Log_g, Ms = Ms, Rs = Rs,
            FeH = FeH, tspan = 7, Plot = False, tstep = 1/6, binning=0, white_noise=0)   #tstep is the sampling element here

    print(vrad_comp.keys())

    vt = vrad_comp['Total']
    v1 = vrad_comp['Oscillations']
    v2 = vrad_comp['Granulation']
    v3 = vrad_comp['Supergranulation']
    v4 = vrad_comp['Oscillations']+vrad_comp['Granulation']
    
    windows = night_windows(jdb_raw, texp_raw, dt_sec=10)
    windows2 = np.zeros((len(windows),len(vt)))
    windows2[:,0:np.shape(windows)[1]] = windows
    windows2[windows2==0] = np.nan

    shift_max = np.max(np.where(windows2==windows2)[1])
    shift_max = len(vt)-shift_max-1

    niter = np.min([niter,shift_max])

    V = np.array([(np.ones(len(windows2))*v[:,np.newaxis]).T for v in [vt,v1,v2,v3,v4]])
    binned = []
    for r in tqdm(np.linspace(0,shift_max,niter).astype('int')):
        binned.append(np.nanmean(V*np.roll(windows2,r,axis=1),axis=2))
    binned = np.array(binned)
    RMS = np.nanstd(binned,axis=0)
    
    return RMS



def inject_2D_outliers(data,nb_bad_pixel,value=None,std=None):
    lenx = np.shape(data)[0]
    leny = np.shape(data)[1]
    allx = np.random.choice(np.arange(lenx),nb_bad_pixel)
    ally = np.random.choice(np.arange(leny),nb_bad_pixel)
    if value is not None:
        allz = value*np.ones(nb_bad_pixel)
    if std is not None:
        allz = std*np.random.randn(nb_bad_pixel)       

    new_data = data.copy()
    for xi,yi,zi in zip(allx,ally,allz):
        new_data[xi,yi] = zi

    return new_data



def extract_files_from_nights(path,glob_kw='S1D_A'):
    all_files = np.sort(glob.glob(path+'/*/*%s*'%(glob_kw)))
    for f in tqdm(all_files):
        os.system('mv %s %s'%(f,path))

def simbag_get_coords(star_names):
    
    Simbad.add_votable_fields('ids')
    results = Simbad.query_objects(star_names)
    
def simbad_cone_search(ra,dec,arcsec=10):
    coord = SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame="icrs")
    Simbad.add_votable_fields('sp', 'flux(V)')

    for j in range(30):
        print(arcsec)
        res = Simbad.query_region(coord, radius=arcsec*u.arcsec)
        vmag = np.array(res['V'])
        if sum(vmag==vmag)!=0:
            break
        arcsec*=1.5

    vmag = np.array(res['V'])
    name = np.array(res['main_id'])
    name = name[vmag==vmag]
    vmag = vmag[vmag==vmag]
    name = name[np.argsort(vmag)]



# Function to get HD name
def simbad_get_main_names(star_names,star_ra=None,star_dec=None):
    # Enable VOTable fields for identifiers
    Simbad.add_votable_fields('ids')
    results = Simbad.query_objects(star_names)
    if results is None:
        return None
    
    star_names2 = star_names.copy()
    for m,n in enumerate(star_names):
        new_name = n.replace(' ','')
        if n[0:2]=='BD':
            if n[-1].isdigit():
                new_name = n[0:3]+str(int(n[3:].replace(' ',''))).replace('0','')
            else:
                new_name = n[0:3]+str(int(n[3:-1].replace(' ',''))).replace('0','')+n[-1]
        elif n[0:2]=='CD':
            if n[-1].isdigit():
                new_name = n[0:3]+str(int(n[3:].replace(' ',''))).replace('0','')
            else:
                new_name = n[0:3]+str(int(n[3:-1].replace(' ',''))).replace('0','')+n[-1]
        elif n[0:2]=='GJ':
            if n[-1].isdigit():
                if len(n[2:].split('.'))==1:
                    new_name = 'GJ'+str(int(n[2:]))
                else:
                    new_name = 'GJ'+str(float(n[2:]))
            else:
                if len(n[2:-1].split('.'))==1:
                    new_name = 'GJ'+str(int(n[2:-1]))+n[-1]
                else:
                    new_name = 'GJ'+str(float(n[2:-1]))+n[-1]
        elif n[0:2]=='LP':
            new_name = new_name+''
        else:
            new_name.replace('-','')
        star_names2[m] = new_name

    ra = np.array(results[simbad_kws['RA']])
    dec = np.array(results[simbad_kws['DEC']])

    export = []
    for ids in results[simbad_ids]:
        export.append(ids.split('|'))

    for m in np.arange(len(export)):
        for i,n in enumerate(export[m]):
            n = n.replace(' ','')
            new_name = n
            if (n[0:2]=='BD')&(n[0:3]!='BDS'):
                if n[-1].isdigit():
                    new_name = n[0:3]+str(int(n[3:])).replace('0','')
                else:
                    new_name = n[0:3]+str(int(n[3:-1])).replace('0','')+n[-1]
            elif n[0:2]=='CD':
                if n[-1].isdigit():
                    new_name = n[0:3]+str(int(n[3:])).replace('0','')
                else:
                    new_name = n[0:3]+str(int(n[3:-1])).replace('0','')+n[-1]
            elif n[0:2]=='LP':
                new_name = new_name+''
            else:
                new_name.replace('-','')
            export[m][i] = new_name

    matching = []
    for i in tqdm(np.arange(len(star_names2))):
        s = star_names2[i]
        looping = np.arange(len(export))
        if star_ra is not None:
            dra = ra-star_ra[i]
            ddec = dec-star_dec[i]
            dist = np.abs(dra)+np.abs(ddec)
            if np.sum(dist<3)!=0:
                looping = np.where(dist<3)[0]

        matching.append('')
        for j in looping:
            s2 = export[j]
            test,test2 = string_contained_in(np.array(s2),s)
            if np.sum(test):
                matching[-1] = '|'.join(s2)
                if s==test2[0]:
                    break

    names = {'HD':[],'HIP':[],'HR':[],'GJ':[],'TIC':[],'TOI':[],'GaiaDR3':[]}
    for n in names.keys():
        for s in matching:
            ids_list = s.split('|')
            hd = next((id_.strip() for id_ in ids_list if id_.strip().startswith(n)), None)
            if hd is not None:
                hd = hd.replace(' ','')
                if n=='GaiaDR3':
                    hd = hd[7:]
            else:
                hd = np.nan
            names[n].append(hd)
    names = pd.DataFrame(names)

    names["GAIA"] = np.where(
        names["GaiaDR3"].notna(),
        "Gaia DR3 " + names["GaiaDR3"].astype(str),
        np.nan
    )

    del names['GaiaDR3']

    names['INPUT'] = star_names
    priority = ["HD", "HIP", "TIC", "TOI", "GAIA", "HR", "GJ", "INPUT"]
    names["PRIMARY"] = names[priority].bfill(axis=1).iloc[:, 0]
    
    results2 = Simbad.query_objects(list(names['PRIMARY']))
    ra = np.array(results2[simbad_kws['RA']])
    dec = np.array(results2[simbad_kws['DEC']])
    names['RA'] = ra
    names['DEC'] = dec
    return names[['INPUT','PRIMARY','HD','HIP','HR','GJ','TIC','TOI','GAIA','RA','DEC']]

def simbad_starinfo(starname,ra=None,dec=None,mv=None,min_radius=0.3,dm=1):
    
    kws = simbad_kws
    
    table_simbad = pd.read_pickle(root+'/Python/database/SIMBAD/table_stars.p')
    if starname not in table_simbad.keys():
        print(' [INFO] Star not found in the static SIMBAD table, updating...')
        customSimbad = Simbad()
        customSimbad.add_votable_fields('sp', 'sptype', 'velocity', 'plx','fe_h', 'flux(U)','flux(B)','flux(V)','flux(R)','pmdec','pmra')
        
        if ra is None:
            query = customSimbad.query_objects([starname])
            simbad_name = starname
        else:
            position = SkyCoord([ra], [dec], unit=(udeg, udeg),frame='icrs')
            query = customSimbad.query_region(position, radius=min_radius * uarcmin)
            if query is not None:
                n = 0
                if len(query)>1:
                    if mv is not None:
                        n = np.where((abs(query[kws['FLUX_V']]-mv)<dm).data)[0][0]
                    else:
                        loc1 = np.where(np.array(query[kws['FLUX_V']])==np.array([i+0 for i in query[kws['FLUX_V']]]))[0] # take the entry with a specified magnitude
                        loc2 = np.where(np.array(query[kws['FLUX_R']])==np.array([i+0 for i in query[kws['FLUX_R']]]))[0] # take the entry with a specified magnitude
                        if len(loc1):
                            n = loc1[0]
                        elif len(loc2):
                            n = loc2[0]
                query = query[n:n+1]
                simbad_name = str(np.array(query[kws['MAIN_ID']][0])).replace(' ','')
            else:
                print(' [ERROR] No star detected in a %.1f arcmin radius'%(min_radius))

        if query is None:
            pass
        else:
            if len(query)>1:
                query = query[:1]
            
            if simbad_version=='0.4.3':
                ra = str(np.array(query[kws['RA']][0]))
                dec = str(np.array(query[kws['DEC']][0]))
            else:
                ra_deg = np.array(query[kws['RA']][0])
                dec_deg = np.array(query[kws['DEC']][0])
                coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame='icrs')
                ra = coord.ra.to_string(unit=u.hour, sep=' ', precision=4, pad=True)
                dec = coord.dec.to_string(unit=u.deg, sep=' ', precision=3, alwayssign=True, pad=True)

            sp = str(np.array(query[kws['SP_TYPE']][0]).astype('str')) 
            
            sp = sp.replace('+','').replace('-','').replace(':','')
            sp = sp.split('V')
            sp = sp[0]+'V'*(len(sp)>1)   
            
            if sp=='':
                sp = 'Unfound'
                    
            rv = np.round(float(query[kws['RVZ_RADVEL']][0]),2)
            if rv!=rv:
                rv=0.0

            uu = np.round(float(np.array(query[kws['FLUX_U']])),2)
            b = np.round(float(np.array(query[kws['FLUX_B']])),2)
            v = np.round(float(np.array(query[kws['FLUX_V']])),2)
            r = np.round(float(np.array(query[kws['FLUX_R']])),2)
            dist_pc = np.round(float(1/np.array(query[kws['PLX_VALUE']])*1000),2)
            dist_pc = [dist_pc,0.0][int(dist_pc!=dist_pc)]

            t = int(np.array(query[kws['Fe_H_Teff']])[0])
            g = np.round(float(np.array(query[kws['Fe_H_log_g']])[0]),2)
            feh = np.round(float(np.array(query[kws['Fe_H_Fe_H']])[0]),2)
            pmd = np.array(query[kws['PMDEC']])[0]
            pma = np.array(query[kws['PMRA']])[0]
                    
            pmd = [pmd,0.0][int(pmd!=pmd)]
            pma = [pma,0.0][int(pma!=pma)]

            bv = np.round(b-v,2)
            
            if t<=0:
                t = np.nan
            if g<=0:
                g = np.nan
            if feh<=-3:
                feh = np.nan

            M=1; R=1
            if not np.isnan(t):
                M, R, logg = find_stellar_mass_radius(t, sp_type=sp)
            
            if np.isnan(np.round(b-v,2)):
                bv = -3.684*np.log10(t) + 14.551 #http://www.isthe.com/chongo/tech/astro/HR-temp-mass-table-byhrclass.html
                if np.isnan(v)&(not np.isnan(b)):
                    v = np.round(b - bv,2)
                if np.isnan(b)&(not np.isnan(v)):
                    b = np.round(bv + v,2)        

            if np.isnan(t):
                t = np.round(10**((bv - 14.551)/(-3.684)),0) #http://www.isthe.com/chongo/tech/astro/HR-temp-mass-table-byhrclass.html
            
            dico = {}
            dico['Simbad_name'] = {'fixed':simbad_name}
            dico['Sp_type'] = {'fixed':sp}
            dico['Rstar'] = {'fixed':np.round(R,2)}
            dico['Mstar'] = {'fixed':np.round(M,2)}
            dico['magU'] = {'fixed':uu}
            dico['magB'] = {'fixed':b}
            dico['magV'] = {'fixed':v}
            dico['magR'] = {'fixed':r}
            dico['UB'] = {'fixed':np.round(uu-b,2)}
            dico['BV'] = {'fixed':np.round(bv,2)}
            dico['VR'] = {'fixed':np.round(v-r,2)}
            dico['Dist_pc'] = {'fixed':dist_pc}
            dico['Teff'] = {'fixed':t}
            dico['Log_g'] = {'fixed':g}
            dico['FeH'] = {'fixed':feh}
            dico['Pmd'] = {'fixed':pmd}
            dico['Pma'] = {'fixed':pma}
            dico['Dec'] = {'fixed':dec}
            dico['Ra'] = {'fixed':ra}
            dico['Rv_sys'] = {'fixed':rv}
            
            print('\nValue after SIMBAD query')
            print('----------------\n')
            
            dataframe = pd.DataFrame([dico[i]['fixed'] for i in dico.keys()],index=[i for i in dico.keys()], columns=[starname])
            print(dataframe)

            dico['Name'] = starname
            
            table_simbad = pd.read_pickle(root+'/Python/database/SIMBAD/table_stars.p')
            table_simbad[starname] = dico
            pickle_dump(table_simbad, open(root+'/Python/database/SIMBAD/table_stars.p','wb'))
            print(' [INFO] Simbad database updated !')
    else:
        dico = table_simbad[starname]
        names = np.array(list(dico.keys()))[~np.in1d(list(dico.keys()),['Name'])]
        dataframe = pd.DataFrame([dico[i]['fixed'] for i in names],index=[i for i in names], columns=[starname])
        print('\nValue without SIMBAD query')
        print('----------------\n')
        print(dataframe)
        print(' [INFO] Simbad database entry found.')        
    return dico

def simbad_change_name(old_name,new_name):
    table_simbad = pd.read_pickle(root+'/Python/database/SIMBAD/table_stars.p')
    table_simbad[new_name] = table_simbad[old_name]
    del table_simbad[old_name]
    pickle_dump(table_simbad, open(root+'/Python/database/SIMBAD/table_stars.p','wb'))

def check_phase_completness(jdb):
    period = 10**np.linspace(0,2,10000) # between 1 and 100 days
    time = jdb  - np.min(jdb)
    mod = (time%period[:,np.newaxis])/period[:,np.newaxis]
    bins = np.array([np.histogram(m,np.arange(0,1.1,0.1))[0] for m in mod])/len(time)
    metric = np.std(bins,axis=1)
    plt.plot(period,metric)
    plt.xscale('log')
    plt.ylim(0,None)

def current_time():
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())

def days_from_now(array):
    array = np.array(array)
    noww = current_time()
    
    dt = []
    for i in array:
        if type(i)==str:
            dt.append(Time.Time(noww,format='isot').mjd - Time.Time(i,format='isot').mjd)
        else:
            dt.append(np.nan)
    dt = np.array(dt)
    return dt
            

def pickle_dump(obj,obj_file,protocol=None):
    if protocol is None:
        protocol = pickle_protocol_version
    pickle.dump(obj, obj_file, protocol=protocol)

def kernel(x,a,b,cen,amp,offset,wid):
    vec = (1-(abs(x-cen)/wid)**a)**b
    vec[((x-cen)<-wid)|((x-cen)>wid)] = 0
    vec = vec/np.nansum(vec)
    return amp*vec+offset

def parabole(x, a, b, c):
    return a+b*x+c*x**2

def find_prime(number):
    liste = np.where((np.array([number])%np.arange(1,number+1))==0)[0]+1
    return liste

def scale_profile(profile, amp1, shift1, amp2=0, shift2=0, offset=0, drift=0, quad=0):
    x = np.arange(len(profile))
    
    if shift1!=0:
        new_profile1 = interp1d(x+shift1,profile, kind='linear', bounds_error=False, fill_value='extrapolate')(x)
    else:
        new_profile1 = profile.copy()
    new_profile1*=amp1

    if shift2!=0:
        new_profile2 = interp1d(x+shift2,profile, kind='linear', bounds_error=False, fill_value='extrapolate')(x)
    else:
        new_profile2=profile.copy()
    new_profile2*=amp2

    new_profile = new_profile1 + new_profile2 + offset + drift*(x-np.mean(x)) + quad*(x-np.mean(x))**2

    return new_profile





def current_memory():
    process = psutil.Process(os.getpid())
    value = process.memory_info().rss
    order = int(np.log10(value)//3)
    units = ['b','kb','Mb','Gb'][order]
    val = value/(10**3)**(order)
    print('\n [INFO] Current memory usage : %.2f %s\n'%(val,units))  # in bytes
    return val/(10**3)**(3-order)

def mad(array,axis=0,sigma_conv=True):
    """"""
    if axis == 0:
        step = abs(array-np.nanmedian(array,axis=axis))
    else:
        step = abs(array-np.nanmedian(array,axis=axis)[:,np.newaxis])
    return np.nanmedian(step,axis=axis)*[1,1.48][int(sigma_conv)]

def fit_expnorm(x,y):
    def fit_func(x, l, s, m):
        return 0.5*l*np.exp(0.5*l*(2*m+l*s*s-2*x))*sse.erfc((m+l*s*s-x)/(np.sqrt(2)*s)) # exponential gaussian

    popt, pcov = curve_fit(fit_func, x, y)
    plt.plot(fit_func(x,popt[0],popt[1],popt[2]))
    plt.scatter(x,y)
    return popt

def transform_cumu(x,limites=30,inv=False):
    if type(limites)==int:
        limites = np.linspace(np.min(x),np.max(x),limites)
    cumu = np.sum(np.sign(0.5-int(inv))*(x-limites[:,np.newaxis])<=0,axis=1)
    return limites,cumu


def compute_var_exp(coeff, base, model):
    """coeff = 300 x 3, base = 3 x 1802, model = 300 x 1802"""
    comp = np.shape(base)[0]
    map_physics = np.array([coeff[:,i]*base[i][:,np.newaxis] for i in range(comp)])
    map2 = np.cumsum(map_physics,axis=0)
    res = np.array([m - model.T for m in map2])


    variance_exp = 1-np.array([np.std(np.ravel(res[i]))**2/np.std(np.ravel(model))**2 for i in range(comp)])
    variance_exp = np.hstack([np.zeros(1),variance_exp])
    variance_exp = np.round(np.diff(variance_exp),4)

    return variance_exp*100

def rm_diagonal(array,k=0,put_nan=False):
    diag = np.diag(np.ones(len(array)-abs(k)),k=k)
    if put_nan:
        diag[diag==1] = np.nan
    mat = np.ones(np.shape(array)) - diag
    return array*mat

def rm_sym_diagonal(array2,k,put_nan=False):
    array = array2.copy()
    for j in range(abs(k)+1):
        if not j:
            array = rm_diagonal(array,k=j,put_nan=put_nan)
            array = rm_diagonal(array,k=-j,put_nan=put_nan)
        else:            
            array = rm_diagonal(array,k=j,put_nan=put_nan)
    return array

def transform_prim(x,y):
    x = np.array(x)
    y = np.array(y)
    y -= np.nanmin(y)
    y /= np.nansum(y)
    x = x[np.argsort(y)]
    y = np.cumsum(np.sort(y))
    y = y[np.argsort(x)]
    x = np.sort(x)
    return x,y
    
def transform_min_max(y):
    y = np.array(y).astype('float')
    y -= np.nanmin(y)
    y /= np.nanmax(y)
    return y    

def transform_logi(y, mu=0.5, sig=0):
    if sig<0:
        sig=0
    if sig>100:
        sig=100
    return sigmoid(y, mu, 10+sig)
    
def homogenenity(array):
    diff = np.gradient(array)
    


all_alias = np.array([-2-1/365.25, 2+1/365.25,
                       -2, 2,
                       -1-1/365.25, 1+1/365.25,
                       -1, 1,
                       -1/365.25, 1/365.25,
                       -1/(2*365.25), 1/(2*365.25)])

def optimal_plot_axis(x,y,percent=10):
    percent/=100
    int_x = np.max(x) - np.min(x)
    int_y = np.max(y) - np.min(y)
    
    return (np.min(x)-percent*int_x, np.max(x)+percent*int_x), (np.min(y)-percent*int_y, np.max(y)+percent*int_y)

def create_base_offset(array):
    base = np.array([array==i for i in np.unique(array)]).astype('float')
    return base

def create_base_harm(t,period,nb_harm=1,deg=0):
    if nb_harm<1:
        nb_harm=1
    sin = np.sin(2*np.pi/(period/np.arange(1,nb_harm+1+1)[:,np.newaxis])*t)
    cos = np.cos(2*np.pi/(period/np.arange(1,nb_harm+1+1)[:,np.newaxis])*t)
    drift = np.array([(t)**i for i in range(deg+1)])

    base = np.vstack([sin,cos,drift])
    return base

def night_windows(jdb,texp,dt_sec=10,absolute=False):

    windows = np.zeros((len(jdb),int(24*3600/dt_sec)))
    n=-1
    for j,t in zip(jdb,texp):
        n+=1
        j = np.array(j)
        t = np.array(t)
        jdb2 = ((j - np.min(j))*24*3600/dt_sec).astype('int')
        texp2 = np.round(t/dt_sec,0).astype('int')
        texp2[texp2==0] = 1
        for j2,t2 in zip(jdb2,texp2):
            windows[n][int(j2+1):int(j2+t2+1)] = 1
    if absolute:
        shift = np.array([(np.min(j)-int(np.min(j)))*24*3600/dt_sec for j in jdb]).astype('int')
        for n,w in enumerate(windows):
            windows[n] = np.roll(w,shift[n])
    return windows


def format_number(nb,digit=3):
    nb_log = int(np.round(np.log10(nb)-0.5,0))
    nb_digit = digit-nb_log
    if nb_digit<0:
        nb_digit=0
    
    output = ['%.0f'%(nb),'%.1f'%(nb),'%.2f'%(nb),'%.3f'%(nb),'%.4f'%(nb),'%.5f'%(nb),'%.6f'%(nb)][nb_digit]
    
    return output
    
def touch_dir(path):
    if not os.path.exists(path):
        os.system('mkdir -p '+path)

def touch_pickle(filename):
    if not os.path.exists(filename):
        pickle_dump({},open(filename,'wb'))
        return {}
    else:
        return pd.read_pickle(filename)

def touch_npy(filename):
    if not os.path.exists(filename):
        arr = np.array([]) 
        np.save(filename, arr)
        return arr
    else:
        return np.load(filename)

def kurtosis(array,axis=0):
    k = stats.kurtosis(array,axis=axis)
    return k

def calculate_alias(x):
    if type(x)!=np.ndarray:
        x = np.array([x])
    return abs(1/(all_alias+1/x[:,np.newaxis]))

def calculate_peaks_that_gives_this_alias(x):
    if type(x)!=np.ndarray:
        x = np.array([x])
    return 1/(-all_alias+1/x[:,np.newaxis])

def boxcox_transformation(array,Draw=False):
    if Draw:
        plt.subplot(1,2,1)
        plt.hist(array,bins=100)
    transformed_array, lambdaa  = boxcox(array)
    if Draw:
        plt.subplot(1,2,2)
        plt.hist(transformed_array,bins=100)
    return transformed_array,lambdaa
        

def polar_err(phi,r,phi_err,r_err, color='k',marker='o'):
    plt.errorbar(phi*np.pi/180, r,yerr=r_err, capsize=0, color=color,marker=marker)
    for th,  _r in zip([phi], [r]):
        local_theta = np.linspace(-phi_err, phi_err, 72) + th
        local_r = np.ones(72) * _r
        plt.plot(local_theta*np.pi/180, local_r, color=color, marker='')
    return local_theta

def detect_outliers_horn(array,Draw=False):
    shift = np.min(array)
    if shift<0:
        iq = np.nanpercentile(array,75) - np.nanpercentile(array,25)
        array -= (shift - iq/5) #to be positive
    transformed_array, lambdaa  = boxcox(array)
    Q1 = np.nanpercentile(transformed_array,25)
    Q3 = np.nanpercentile(transformed_array,75)
    IQ = Q3-Q1
    mask_outliers = (transformed_array>Q3+1.5*IQ)|(transformed_array<Q1-1.5*IQ)
    left = np.min(array[~mask_outliers])
    right = np.max(array[~mask_outliers])
    if Draw:
        plt.subplot(2,1,1)
        plt.hist(array,bins=100)
        plt.axvline(x=left)
        plt.axvline(x=right)
        plt.subplot(2,1,2)
        plt.hist(transformed_array,bins=100)
    return mask_outliers

def plot_diagonal(ls='--',color='k',alpha=0.5):
    ax = plt.gca()
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    plt.plot(xlim,ylim,ls=ls,color=color,alpha=alpha)


def multiprocess(nthreads,liste,functions):
    """def functions(liste):
           save = []
           for j in liste:
               save.append([j, j**2])
           return save"""
    
    if nthreads >= multicpu.cpu_count():
        print('Your number of cpu (%s) is smaller than the number your entered (%s), enter a smaller value please'%(multicpu.cpu_count(),nthreads))
    else:
        chunks = np.array_split(liste,nthreads)
        pool = multicpu.Pool(processes=nthreads)
        res = pool.map(functions, chunks)
        return res

def voigt(x, amp, cen, wid, wid2):
    func = Voigt1D(x_0=cen, amplitude_L=2, fwhm_L=wid2, fwhm_G=wid)(x)
    return 1 + amp*func/func.max()

def combination(items):
    output = sum([list(map(list, combinations(items, i))) for i in range(len(items) + 1)], []) 
    return output

def local_max(spectre,vicinity):
    vec_base = spectre[vicinity:-vicinity]
    maxima = np.ones(len(vec_base))
    for k in range(1,vicinity):
        maxima *= 0.5*(1+np.sign(vec_base - spectre[vicinity-k:-vicinity-k]))*0.5*(1+np.sign(vec_base - spectre[vicinity+k:-vicinity+k]))
    
    index = np.where(maxima==1)[0]+vicinity
    if len(index)==0:
        index = np.array([0,len(spectre)-1])
    flux = spectre[index]       
    return np.array([index,flux])


def maximum2d(spectre,vicinity):
    index = [] ; flux = []
    for j in tqdm(range(np.shape(spectre)[0]-vicinity-1)):
        for i in range(np.shape(spectre)[1]-vicinity-1):

            maxi = np.product(spectre[j+vicinity//2,i+vicinity//2]>=spectre[j:j+vicinity+1,i:i+vicinity+1])
            if maxi: #local maxima in 5 points vicinity
                index.append([i+vicinity//2,j+vicinity//2])
                flux.append(spectre[i+vicinity//2,j+vicinity//2])
    index, flux = np.array(index), np.array(flux)
    return index,flux



def divergence(G):
    return np.nansum(np.gradient(G),axis=0)
    

def laplacien(G):
    return np.gradient(np.gradient(G)[1])[1]+np.gradient(np.gradient(G)[0])[0]

def norm_laplacien(laplacien):
    vec = np.ravel(laplacien)
    vec = vec[~np.isnan(vec)]
    vec = rm_outliers(vec,m=3,kind='inter')[1]
    return np.nanmean(abs(vec))
    

def plot_warmup():
    CCD_warmups = ['2014-06-18','2014-10-17','2015-02-03','2015-02-19','2015-02-23',
                '2015-05-19', '2015-10-13', '2016-03-31', '2016-10-26',
                 '2017-04-11', '2017-11-14', '2018-04-23', '2018-10-21',
                 '2019-03-12', '2019-07-19', '2019-12-22', '2020-05-28', 
                 '2020-12-07','2021-04-13','2021-10-10','2022-05-08']
    
    focus_change = ['2014-03-22', '2020-02-19', '2020-06-01']

    CCD_warmups_jdb = np.array([Time.Time(i, format='iso').jd-2400000 for i in CCD_warmups])
    focus_jdb = np.array([Time.Time(i, format='iso').jd-2400000 for i in focus_change])
    
    for j in CCD_warmups_jdb:
        plt.axvline(x=j,color='b',alpha=0.5)

    for j in focus_jdb:
        plt.axvline(x=j,color='r',alpha=0.5)

def plot_labels(fontsize=15):
    plt.xlabel("Jdb - 2'400'000 [days]",fontsize=fontsize)
    plt.ylabel("RV [m/s]",fontsize=fontsize)

def plot_TH_changed(color='b',ls='-',alpha=1,time=None):
    
    focus_change = ['2003-10-30', '2007-07-31', '2012-08-29', '2015-05-24', '2015-10-07', '2018-11-28']

    focus_jdb = np.array([Time.Time(i, format='iso').jd-2400000 for i in focus_change])
    
    if time is None:
        time = np.array([np.min(focus_jdb),np.max(focus_jdb)])
    for j in focus_jdb:
        if (j>=np.min(time))&(j<=np.max(time)):
            plt.axvline(x=j,color=color,alpha=alpha,ls=ls)

def conv_iso_mjd(time,fmt='isot'):
    time = time.reset_index(drop=True)
    time2 = time.dropna()
    t = np.array([Time.Time(i, format=fmt).jd-2400000 for i in time2])
    new_time = np.array(time)
    new_time[list(time2.index)] = t
    return new_time

def rm_name_extension(array):
    new = np.array(['.'.join(i.split('.')[0:-1]) for i in array])
    return new

def find_iso_in_filename(filename,output='jdb'):
    out = {'jdb':0,'deci':1,'iso':2}
    all_cut = [filename[i:i+23] for i in range(len(filename)-22)]
    t = 0
    candidates = []
    for string in all_cut:
        candidates.append(string[10]=='T')
        try:
            t = conv_time([string])[out[output]][0]
        except ValueError:
            pass
    candidates = np.array(candidates)
    if not t:
        if sum(candidates)==1:
            t = all_cut[np.where(candidates)[0][0]]
    return t


def conv_area(area):
    factors = np.array([1.0, 3.0437, 1/10000, 32*60+32])


def conv_time(time):    
    time = np.array(time)
    if (type(time[0])==np.float64)|(type(time[0])==np.int64):
        fmt='mjd'
        if time[0]<2030:
            fmt='decimalyear'
        elif np.mean(time)<20000:
            time+=50000
        if fmt=='mjd':
            t0 = time
            t1 = np.array([Time.Time(i, format=fmt).decimalyear for i in time])
            t2 = np.array([Time.Time(i, format=fmt).isot for i in time])
        else:
            t0 = np.array([Time.Time(i, format=fmt).mjd for i in time])
            t1 = time
            t2 = np.array([Time.Time(i, format=fmt).isot for i in time])            
    elif type(time[0])==np.str_:
        fmt='isot'
        t0 = np.array([Time.Time(i, format=fmt).jd-2400000 for i in time]) 
        t1 = np.array([Time.Time(i, format=fmt).decimalyear for i in time])
        t2 = time  
    return t0,t1,t2
    
def today(verbose=False):
    today = datetime.datetime.now().isoformat()
    jdb = Time.Time(today, format='isot').jd-2400000
    if verbose:
        print(today)
        print(jdb)
    return jdb
    
def best_grid_size(length):
    square = math.ceil(np.sqrt(length))
    l2 = math.ceil(length/square)
    return square,l2
    
def produce_transparent(images, val1=0, val2=0, val3=0, val4=0):
    alpha = np.zeros((np.shape(images)[0],np.shape(images)[1],4)).astype('int')
    if val1:
        alpha[:,:,0] = int(val1)
    if val2:
        alpha[:,:,1] = int(val2)
    if val3:
        alpha[:,:,2] = int(val3)
    if val4:
        alpha[:,:,3] = int(val4)
    return alpha

def first_transgression(array,treshold,relation=1):
    nb_comp = 0
    for j in array:
        if j*relation>=treshold*relation:
            nb_comp+=1
        else:
            break
    return nb_comp

def kcluster(array,tresh_dist):
    k_indices = []
    length = len(array)
    indices = np.arange(length)
    while len(indices):
        indice = [np.array([0,1]), np.array([indices[0]])]
        while len(indice[-1])!=len(indice[-2]):
            new_indice = np.where(np.min(array[indice[-1]],axis=0)<tresh_dist)[0]
            indice.append(new_indice)
        k_indices.append(new_indice)
        indices = indices[~np.in1d(indices,new_indice)]
    return k_indices
    


def block_matrix(array,r_min=0,offset=0,debug=False):
    matrix = array.copy()
    old_order = np.arange(len(matrix))
    for j in range(len(matrix)-1-offset):
        if np.max(np.abs(matrix[j,j+1+offset:]))>=r_min:
            order = np.argsort(np.abs(matrix[j,j+1+offset:]))[::-1]
            matrix[j+1+offset:] = matrix[j+1+offset:][order]
            matrix[:,j+1+offset:] = matrix[:,j+1+offset:][:,order]
            old_order[j+1+offset:] = old_order[j+1+offset:][order]
    
    if debug:
        binary_matrix = abs(array[old_order][:,old_order])>r_min
        cluster_loc = []
        for j in range(1,len(binary_matrix)):
            if not np.sum(binary_matrix[j,0:j]):
                cluster_loc.append(j)
                    
        cluster_loc = [0]+cluster_loc+[len(binary_matrix)]    
    else:
        cluster_loc=None
        
    return old_order,cluster_loc

def block_matrix2(array,debug=False):
    matrix = array.copy()
    old_order = np.arange(len(matrix))
        
    matrix = abs(matrix)
    order_row = np.argsort(matrix,axis=1)[:,::-1]
    order_col = np.argsort(matrix,axis=0)[::-1]
    
    new_order = [0]
    for j in range(len(matrix)-1):
        i=0
        if j%2:
            while True:
                if order_row[new_order[-1]][i] not in new_order:
                    new_order.append(order_row[new_order[-1]][i])
                    break
                else:
                    i+=1                
        else:
            while True:
                if order_col[:,new_order[-1]][i] not in new_order:
                    new_order.append(order_col[:,new_order[-1]][i])
                    break
                else:
                    i+=1                  
    
    new_order = np.array(new_order)
    new_order = np.hstack([new_order,np.setdiff1d(old_order,new_order)])
            
    if debug:
        v1 = new_order[:-1:2]
        v2 = new_order[1::2]
        
        all_x = np.hstack([[i,i] for i in v1]+[v1[-1]])
        all_y = np.hstack([v1[0]]+[[i,i] for i in v2])

        plt.figure(99)
        for m,n in enumerate([2,3,4,len(matrix)]):
            plt.subplot(2,3,m+1)
            plt.title('Iteration=%.0f'%(n-1))
            plt.imshow(matrix)
            plt.plot(all_x[0:n],all_y[0:n],'r.-')
        
        plt.subplot(2,3,5)
        plt.title('Matrix ordered',fontsize=13)
        plt.imshow(matrix[new_order][:,new_order])
        
        plt.figure(100)
        for n,i in enumerate(new_order):
            if n%2:
                plt.plot(matrix[:,i]+n)
                if n!=(len(new_order)-1):
                    plt.scatter(new_order[n+1],matrix[new_order[n],i]+n)
            else:
                plt.plot(matrix[i]+n)
                if n!=(len(new_order)-1):
                    plt.scatter(new_order[n+1],matrix[i,new_order[n]]+n)        
    
    return new_order,0


def smooth(y, box_pts, shape='rectangular'): #rectangular kernel for the smoothing
    box2_pts = int(2*box_pts-1)
    if type(shape)==int:
        y_smooth = np.ravel(pd.DataFrame(y).rolling(box_pts,min_periods=1,center=True).quantile(shape/100))
    
    elif shape=='savgol':
        if box2_pts>=5:
            y_smooth = savgol_filter(y, box2_pts, 3)
        else:
            y_smooth = y
    else:
        if shape=='rectangular':
            box = np.ones(box2_pts)/box2_pts
        if shape == 'gaussian':
            vec = np.arange(-25,26)
            box = norm.pdf(vec,scale=(box2_pts-0.99)/2.35)/np.sum(norm.pdf(vec,scale = (box2_pts-0.99)/2.35))
        y_smooth = np.convolve(y, box, mode='same')
        y_smooth[0:int((len(box)-1)/2)] = y[0:int((len(box)-1)/2)]
        y_smooth[-int((len(box)-1)/2):] = y[-int((len(box)-1)/2):]
    return y_smooth

def smooth2d(y,box_pts,borders=True,mode='same'):
    if box_pts>1:
        box = 1/(box_pts**2)*np.ones(box_pts)*np.ones(box_pts)[:,np.newaxis]
        y_smooth = signal.convolve2d(y,box,mode=mode)
        if borders:
            y_smooth[0:int(box_pts/2+1),:] = y_smooth[int(box_pts/2+2),:]
            y_smooth[-int(box_pts/2+1):,:] = y_smooth[-int(box_pts/2+2),:]
            y_smooth[:,0:int(box_pts/2+1)] = y_smooth[:,int(box_pts/2+2)][:,np.newaxis]
            y_smooth[:,-int(box_pts/2+1):] = y_smooth[:,-int(box_pts/2+2)][:,np.newaxis]
        else:
            y_smooth[0:int(box_pts/2+1),:] = y[0:int(box_pts/2+1),:]
            y_smooth[-int(box_pts/2+1):,:] = y[-int(box_pts/2+1):,:]
            y_smooth[:,0:int(box_pts/2+1)] = y[:,0:int(box_pts/2+1)]
            y_smooth[:,-int(box_pts/2+1):] = y[:,-int(box_pts/2+1):]
    else:
        y_smooth = y.copy()
    return y_smooth

def sort_order(arr):
    # Get the sorted indices
    sorted_indices = sorted(range(len(arr)), key=lambda i: arr[i])
    # Create a sort order by mapping each index to its position in the sorted array
    order = [0] * len(arr)
    for pos, index in enumerate(sorted_indices):
        order[index] = pos
    return np.array(order)

def Amp_kurtosis_limit(sig=0.75,N=500,Plot=True,projection=True,color='k'):

    fap = np.linspace(0,np.log10(50),30)
    sigma = np.log10(sig)
    cf = np.array([ 0.69085665,  0.00670666, -0.18255597,  1.0030224 , -0.0020899 , -0.00343777])
    offset = cf[0] + cf[1]*fap + cf[2]*fap**2 + cf[3]*sigma + cf[4]*sigma**2 + cf[5]*fap*sigma
    curve = 10**(offset-0.5*np.log10(N))

    if Plot:
        plt.plot(10**fap,curve,label=r'$\sigma$ = %.2f m/s | N=%.0f | $K_{1}$=%.0f cm/s'%(sig,N,curve[0]*100),color=color,lw=2)
        if projection:
            curve2 = 10**(offset-0.5*(np.log10(N+100)))
            curve3 = 10**(offset-0.5*(np.log10(N*2)))
            plt.plot(10**fap,curve2,label=r'$\sigma$ = %.2f m/s | N=$N_0$+100 | $K_{1}$=%.0f cm/s'%(sig,curve2[0]*100),color=color,lw=1)
            plt.plot(10**fap,curve3,label=r'$\sigma$ = %.2f m/s | N=$2\cdot N_0$ | $K_{1}$=%.0f cm/s'%(sig,curve3[0]*100),color=color,lw=1,ls=':')
        plt.xscale('log')
        plt.ylabel('K [m/s]')
        plt.xlabel('FAP [%]')
        plt.legend()
        plt.ylim(0,None)

    return curve[0]

def smooth_axis(y,box_pts,shape='rectangular',axis=0):
    """ Y matrix with dimension T x W (YARARA map) for a smoothing along W axis"""
    if box_pts>1:
        box2_pts = int(2*box_pts-1)
        if shape=='rectangular':
            box = np.ones(box2_pts)/box2_pts
        if shape == 'gaussian':
            vec = np.arange(-25,26)
            box = norm.pdf(vec,scale=(box2_pts-0.99)/2.35)/np.sum(norm.pdf(vec,scale = (box2_pts-0.99)/2.35))
        box_signal = box[:,np.newaxis].T

        y_smooth = signal.convolve2d(y, box_signal, mode='same')
        y_smooth[:,0:int((len(box)-1)/2)] = y[:,0:int((len(box)-1)/2)]
        y_smooth[:,-int((len(box)-1)/2):] = y[:,-int((len(box)-1)/2):]
    else:
        y_smooth = y
    return y_smooth


def import_dace_keplerian(filename, Mstar=1):
    fin=open(filename,'r')
    lines = fin.readlines()
    parameters = []
    parameters_err = []
    mass = []
    while len(lines[-1].split('KEPLERIAN'))>1:
        sub = []
        sub_err = []
        for j in range(5):
            sub.append(lines[-j-1].split('\t')[1])
            sub_err.append(lines[-j-1].split('\t')[2])
        mass.append(lines[-6].split(' = ')[1][:-2])
        parameters.append(sub)
        parameters_err.append(sub_err)
        lines = lines[:-7]
    
    mass = np.array(mass).astype('float')
    parameters = np.array(parameters).astype('float')
    parameters_err = np.array(parameters_err).astype('float')
    parameters = parameters[:,::-1]
    parameters_err = parameters_err[:,::-1]

    parameters_err = parameters_err.T  
    parameters = parameters.T
    periods = parameters[0]
    
    parameters = np.vstack([parameters,(Mstar*(periods/365.25)**2)**(1/3),mass,0*mass])
    
    dico = {k:a for k,a in zip(['p','k','e','peri','long','a','mass','i'],parameters)}
    dico_err_inf = {k:a for k,a in zip(['p_std_inf','k_std_inf','e_std_inf','peri_std_inf','long_std_inf'],parameters_err)}
    dico_err_sup = {k:a for k,a in zip(['p_std_sup','k_std_sup','e_std_sup','peri_std_sup','long_std_sup'],parameters_err)}

    dico = pd.DataFrame(dico)
    dico_err_sup = pd.DataFrame(dico_err_sup)
    dico_err_inf = pd.DataFrame(dico_err_inf)

    dico = pd.concat([dico,dico_err_sup,dico_err_inf],axis=1)
    
    dico = dico.sort_values(by='p')
    dico = dico.reset_index(drop=True)
    
    return dico 

def format_keplerian_dace_table(planets=[[365.25, 0.10, 0, 0, 123, 0,'P']]):
    """[period,semi-amplitude,eccentricity,periastron,ascending node,t0,status]"""
    matrix = np.array(planets)
    table = pd.DataFrame(matrix,columns=['p','k','e','peri','long','t0','status'],index=['planet %.0f'%(i) for i in np.arange(len(matrix))+1])
    return table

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
    


def convert_bib_morgane(filename):
    fin = open(filename,'r')
    lines = fin.readlines()
    nb = []
    type_doc = ''
    for n in np.arange(len(lines)):
        l = lines[n]
        
        if l[0]=='@':
            line1 = l.split('{')
            type_doc=line1[0][1:]
            nb.append(len(line1))
            if len(line1[1].split('_'))>2:
                name = '_'.join(line1[1].split('_')[0:-2])
                new_name = name[0].upper()+name[1:]
                lines[n] = line1[0]+'{'+new_name+'_'+line1[1].split('_')[-1]
        elif l[0:5]=='\tdate':
            lines[n] = '\tyear = {%s},\n'%(l[9:13])
        elif l[0:5]=='\tnote':
            if type_doc=='article':
                lines[n] = '\t\n'
        # elif l[0:4]=='\tdoi':
        #     if type_doc=='article':
        #         lines[n] = '\t\n'
        elif l[0:9]=='\tlocation':
            if type_doc!='article':
                lines[n] = l.replace('\tlocation','\taddress')

        else:
            lines[n] = l.replace('\tjournaltitle','\tjournal')
                
    for k,n in enumerate(lines):
         with open(filename.split('.bib')[0]+'_new.bib', "a") as f:
             f.writelines(n)
        
def balance_string_list(liste,add_space='r'):
    length = np.max([len(l) for l in liste])
    new_liste = [l+' '*(length-len(l)) for l in liste]
    return new_liste

def import_dace_mcmc_gael(filename,sigma=1):
    fin = open(filename,'r')
    lines = fin.readlines()
    name_parameters = []
    parameters = []
    parameters_err = []
    parameters_err_sup = []
    parameters_err_inf = []
    mass = []
    string = []
    
    loc = np.where(np.array([len(i.split('textbf')) for i in lines])==2)[0]
    sections =[i.split('\\textbf{')[1].split('}')[0] for i in np.array(lines)[loc]]
    loc = np.array(list(loc)+[len(lines)-4])
    
    nb_planet = 0
    all_lines = []
    for begin,end,section in zip(loc[:-1],loc[1:],sections):
        if (section != 'Star') & (section != 'Offset') & (section != 'Drift') & (section != 'Noise') & (section != 'Activity cycle'):
            nb_planet+=1
            string.append(section)
        paragraph = lines[begin+2:end-1]
        
        l0 = [] ; l1 = [] ; l2 = [] ; l3 = [] ; l4 = []
    
        for l in np.arange(len(paragraph)):
            l0.append(paragraph[l].split(' & ')[0])
            l1.append(paragraph[l].split(' & ')[6])
            l2.append(paragraph[l].split(' & ')[5])
            bracket = paragraph[l].split(' & ')[7+sigma-1]
            bracket = bracket[1:-1]
            nb1 = len(bracket.split('--'))-1
            nb2 = len(bracket.split('-'))-1
            if (nb1==0)&(nb2==1):
                l3.append(bracket.split('-')[0])
                l4.append(bracket.split('-')[1])
            if (nb1==0)&(nb2==2):
                l3.append('-'+bracket.split('-')[1])
                l4.append(bracket.split('-')[2])
            if (nb1==1)&(nb2==2):
                l3.append(bracket.split('--')[0])
                l4.append('-'+bracket.split('--')[2])
            if (nb1==1)&(nb2==3):
                l3.append('-'+bracket.split('-')[1])
                l4.append('-'+bracket.split('--')[1])
    
        name_parameters.append(l0)
        parameters.append(l1)
        parameters_err.append(l2)
        parameters_err_inf.append(l3)
        parameters_err_sup.append(l4)
    
        all_lines.append([paragraph,l0,l1,l2,l3,l4])
    
    cols = []
    dico = {}
    dico_err = {}
    dico_err_sup = {}
    dico_err_inf = {}
    dico_kep = pd.DataFrame({})
    dico_kep_err = pd.DataFrame({})
    dico_kep_err_sup = pd.DataFrame({})
    dico_kep_err_inf = pd.DataFrame({})
    pla_name = list(string)#[1:1+nb_planet]
    pla_itr = 0
    for i,section in enumerate(sections):
        paragraph,name_parameters,parameters,parameters_err,parameters_err_inf,parameters_err_sup = all_lines[i]
        
        parameters = np.array(parameters).astype('float')
        parameters_err = np.array(parameters_err).astype('float')
        parameters_err_sup = np.array(parameters_err_sup).astype('float')
        parameters_err_inf = np.array(parameters_err_inf).astype('float')
        
        parameters_err_sup = parameters_err_sup - parameters
        parameters_err_inf = parameters - parameters_err_inf
    
        if section == 'Star':
            name = ['m_star','plx']
            dico_temp = {k:[a] for k,a in zip(name,parameters)}
            dico_err_temp = {k:[a] for k,a in zip([n+'_std' for n in name],parameters_err)}
            dico_err_sup_temp = {k:[a] for k,a in zip([n+'_std_sup' for n in name],parameters_err_sup)}
            dico_err_inf_temp = {k:[a] for k,a in zip([n+'_std_inf' for n in name],parameters_err_inf)}
            cols += name
        elif section == 'Offset':
            name = ['offset_'+i.split('\\gamma_{\\mathrm{')[1].split('}')[0] for i in name_parameters]
            dico_temp = {k:[a] for k,a in zip(name,parameters)}
            dico_err_temp = {k:[a] for k,a in zip([n+'_std' for n in name],parameters_err)}
            dico_err_sup_temp = {k:[a] for k,a in zip([n+'_std_sup' for n in name],parameters_err_sup)}
            dico_err_inf_temp = {k:[a] for k,a in zip([n+'_std_inf' for n in name],parameters_err_inf)}
            cols += name
        elif section == 'Drift':
            name = ['drift_'+str(i+1) for i in range(len(parameters))]
            dico_temp = {k:[a] for k,a in zip(name,parameters)}
            dico_err_temp = {k:[a] for k,a in zip([n+'_std' for n in name],parameters_err)}
            dico_err_sup_temp = {k:[a] for k,a in zip([n+'_std_sup' for n in name],parameters_err_sup)}
            dico_err_inf_temp = {k:[a] for k,a in zip([n+'_std_inf' for n in name],parameters_err_inf)}
            cols += name
        elif section == 'Activity cycle':
            name = name_parameters
            dico_temp = {k:[a] for k,a in zip(name,parameters)}
            dico_err_temp = {k:[a] for k,a in zip([n+'_std' for n in name],parameters_err)}
            dico_err_sup_temp = {k:[a] for k,a in zip([n+'_std_sup' for n in name],parameters_err_sup)}
            dico_err_inf_temp = {k:[a] for k,a in zip([n+'_std_inf' for n in name],parameters_err_inf)}
            cols += name
        elif section == 'Noise':
            name = ['noise_'+i.split('\\sigma_{\\mathrm{')[1].split('}')[0] for i in name_parameters]
            dico_temp = {k:[a] for k,a in zip(name,parameters)}
            dico_err_temp = {k:[a] for k,a in zip([n+'_std' for n in name],parameters_err)}
            dico_err_sup_temp = {k:[a] for k,a in zip([n+'_std_sup' for n in name],parameters_err_sup)}
            dico_err_inf_temp = {k:[a] for k,a in zip([n+'_std_inf' for n in name],parameters_err_inf)}
            cols += name
        else:
            if '\\log P' in paragraph[0]:        
                del_indice = [11,12]
                #pp = ['logP','logK','sqrt(e)cosw','sqrt(e)sinw','L0','a_s','a','e','K','w','m_p','P','Tc','Tp']
                pp = ['logP','logK','sqrt(e)cosw','sqrt(e)sinw','long','a_s','a','e','k','peri','mass','p','Tc','Tp']
            elif '\\lambda_0' in paragraph[0]: 
                del_indice = [7,8]
                #pp = ['L0','a_s','a','e','K','w','m_p','P','Tc','Tp']
                pp = ['long','a_s','a','e','k','peri','mass','p','Tc','Tp']
            else:
                if '$e$' in paragraph[2]:
                    del_indice = [8,9]
                    #pp = ['P','K','e','w','L0','a_s','a','m_p','Tc','Tp']
                    pp = ['p','k','e','peri','long','a_s','a','mass','Tc','Tp']
                elif '\\lambda_0' in paragraph[2]: 
                    del_indice = [8,9]
                    #pp = ['P','K','L0','a_s','a','e','w','m_p','Tc','Tp']
                    pp = ['p','k','long','a_s','a','e','peri','mass','Tc','Tp']
            
            cols_kep = ['planet']+['p','k','e','long','peri','Tc','Tp','mass','a_s','a']
            parameters = np.delete(parameters,del_indice).T
            parameters_err = np.delete(parameters_err,del_indice).T
            parameters_err_sup = np.delete(parameters_err_sup,del_indice).T
            parameters_err_inf = np.delete(parameters_err_inf,del_indice).T

            dico_temp = pd.DataFrame({k:[a] for k,a in zip(['planet']+[p for p in pp],np.append(np.array([pla_name[pla_itr]]),parameters))})
            dico_err_temp = pd.DataFrame({k:[a] for k,a in zip(['planet']+[p+'_std' for p in pp],np.append(np.array([pla_name[pla_itr]]),parameters_err))})
            dico_err_sup_temp = pd.DataFrame({k:[a] for k,a in zip(['planet']+[p+'_std_sup' for p in pp],np.append(np.array([pla_name[pla_itr]]),parameters_err_sup))})
            dico_err_inf_temp = pd.DataFrame({k:[a] for k,a in zip(['planet']+[p+'_std_inf' for p in pp],np.append(np.array([pla_name[pla_itr]]),parameters_err_inf))})
    
        if (section == 'Star') | (section == 'Offset') | (section == 'Drift') | (section == 'Noise') | (section == 'Activity cycle'):
            dico.update(dico_temp)
            dico_err.update(dico_err_temp)
            dico_err_sup.update(dico_err_sup_temp)
            dico_err_inf.update(dico_err_inf_temp)
    
        else:
            dico_kep = dico_kep.append(dico_temp)
            dico_kep_err = dico_kep_err.append(dico_err_temp)
            dico_kep_err_sup = dico_kep_err_sup.append(dico_err_sup_temp)
            dico_kep_err_inf = dico_kep_err_inf.append(dico_err_inf_temp)
    
            pla_itr +=1
    
    # dico = pd.DataFrame(dico)
    # dico_err = pd.DataFrame(dico_err)
    # dico_err_sup = pd.DataFrame(dico_err_sup)
    # dico_err_inf = pd.DataFrame(dico_err_inf)
    
    # print(dico)
    # idx = get_column_index(dico, cols)
    # dico = dico[dico.columns[idx]]
    # dico_err = dico_err[dico_err.columns[idx]]
    # dico_err_sup = dico_err_sup[dico_err_sup.columns[idx]]
    # dico_err_inf = dico_err_inf[dico_err_inf.columns[idx]]
    
    # dico = pd.concat([dico, dico_err, dico_err_sup, dico_err_inf],axis=1)
    # idxtot = []
    # for i in range(len(cols)):
    #     idxtot.extend([i,i+len(cols),i+2*len(cols),i+3*len(cols)])
    # dico = dico[dico.columns[idxtot]]
    # dico = dico.reset_index(drop=True)
    
    #idx = get_column_index(dico_kep, cols_kep)
    # dico_kep = dico_kep[cols_kep]
    # dico_kep_err = dico_kep_err[cols_kep]
    # dico_kep_err_sup = dico_kep_err_sup[cols_kep]
    # dico_kep_err_inf = dico_kep_err_inf[cols_kep]
        
    dico_kep = pd.concat([dico_kep, dico_kep_err, dico_kep_err_sup, dico_kep_err_inf],axis=1)
    idxtot = []
    for i in range(len(cols_kep)):
        idxtot.extend([i,i+len(cols_kep),i+2*len(cols_kep),i+3*len(cols_kep)])
    
    #dico_kep = dico_kep[dico_kep.columns[idxtot]]
    dico_kep = dico_kep.loc[:,~dico_kep.columns.duplicated()]
    dico_kep = dico_kep.reset_index(drop=True)
    dico_kep.index = dico_kep['planet']
    dico_kep = dico_kep.drop(columns=['planet'])
    dico_kep = dico_kep.astype('float')
    dico_kep = dico_kep.sort_values(by='p')
    dico_kep.index = ['planet %.0f'%(i) for i in range(1,1+len(dico_kep))]
    dico_kep['i'] = 0
    dico_kep['t0'] = 55500
    dico_kep['Tc'] -= 2400000
    dico_kep['Tc'] -= dico_kep['p']*(1+(dico_kep['Tc']-55500)//dico_kep['p'])
    dico_kep['Tp'] -= 2400000
    dico_kep['Tp'] -= dico_kep['p']*(1+(dico_kep['Tp']-55500)//dico_kep['p'])
    dico_kep['long'] %= 360
    dico_kep['peri'] %= 360
    return dico_kep


def import_dace_mcmc(filename):
    fin=open(filename,'r')
    lines = fin.readlines()
    parameters = []
    parameters_err_sup = []
    parameters_err_inf = []
    mass = []
    
    loc = np.where([i=='          \\hline\n' for i in lines])[0]
    loc = np.array([0]+list(loc)+[len(lines)-5])
    star = loc[0:2]
    planets = loc[2:]
    
    nb_planet = 0
    for begin,end in zip(planets[::2],planets[1::2]):
        nb_planet+=1
        paragraph = lines[begin+1:end]
        l1 = []
        l2 = []
        l3 = []
        for l in np.arange(len(paragraph)):
            l1.append(paragraph[l].split(' & ')[6])
            bracket = paragraph[l].split(' & ')[7]
            bracket = bracket[1:-1]
            nb1 = len(bracket.split('--'))-1
            nb2 = len(bracket.split('-'))-1
            if (nb1==0)&(nb2==1):
                l2.append(bracket.split('-')[0])
                l3.append(bracket.split('-')[1])
            if (nb1==0)&(nb2==2):
                l2.append('-'+bracket.split('-')[1])
                l3.append(bracket.split('-')[2])
            if (nb1==1)&(nb2==2):
                l2.append(bracket.split('--')[0])
                l3.append('-'+bracket.split('--')[2])
            if (nb1==1)&(nb2==3):
                l2.append('-'+bracket.split('-')[1])
                l3.append('-'+bracket.split('--')[1])
            
        
        parameters.append(l1)
        parameters_err_inf.append(l2)
        parameters_err_sup.append(l3)
                   
    parameters = np.array(parameters).astype('float')
    parameters_err_sup = np.array(parameters_err_sup).astype('float')
    parameters_err_inf = np.array(parameters_err_inf).astype('float')
    
    parameters_err_sup = parameters_err_sup - parameters
    parameters_err_inf = parameters - parameters_err_inf
    
    parameters = np.delete(parameters,[5,8,9,11],axis=1).T
    parameters_err_sup = np.delete(parameters_err_sup,[5,8,9,11],axis=1).T
    parameters_err_inf = np.delete(parameters_err_inf,[5,8,9,11],axis=1).T
    
    parameters = np.vstack([parameters,0*parameters[0]])
    
    dico = {k:a for k,a in zip(['p','k','e','peri','long','a','mass','tc','i'],parameters)}
    dico_err_sup = {k:a for k,a in zip(['p_std_sup','k_std_sup','e_std_sup','peri_std_sup','long_std_sup','a_std_sup','mass_std_sup','tc_std_sup'],parameters_err_sup)}
    dico_err_inf = {k:a for k,a in zip(['p_std_inf','k_std_inf','e_std_inf','peri_std_inf','long_std_inf','a_std_inf','mass_std_inf','tc_std_inf'],parameters_err_inf)}

    dico = pd.DataFrame(dico)
    dico_err_sup = pd.DataFrame(dico_err_sup)
    dico_err_inf = pd.DataFrame(dico_err_inf)

    dico = pd.concat([dico, dico_err_sup, dico_err_inf],axis=1)
    
    dico = dico.sort_values(by='p')
    dico = dico.reset_index(drop=True)
    
    return dico 
    
def extract_berv_fits(directory):
    """produce the average or flux weighted average of a parameter in s1d header"""
    all_files = np.sort(glob.glob(directory+'*.fits'))
    save = []
    for j in tqdm(all_files):
        header = fits.getheader(j) # load the fits header
        spectre = fits.getdata(j).astype('float64') # the flux of your spectrum
        bolo = np.sum(spectre)
        berv = header['HIERARCH ESO DRS BERV']
        mjd = header['MJD-OBS']
        save.append([bolo,berv,mjd])
    save = np.array(save)
    return save

def read_str_angle(array):
    array = np.array(array)
    new_array = []
    for i in array:
        if type(i)==str:
            val = [np.float64(j)/60**k for k,j in zip(np.arange(len(i.split(' '))),i.split(' '))]
            new_array.append(np.sum(val))
        else:
            new_array.append(np.nan)
    return np.array(new_array)

def average_weight(array, weights, axis=0):
    if axis==1:
        array=array.T ; weights=weights.T
    new_array = [] ; new_weights =  []
    for j in range(np.shape(array)[0]):
        if np.sum(weights[:, j])==0:
            new_weights.append(0)
            new_array.append(0)
        else:
            new_weights.append(np.sum(weights[:, j]))
            new_array.append(np.sum(array[:, j]*weights[:, j])/np.sum(weights[:, j]))
    new_array = np.array(new_array) ;  new_weights = np.array(new_weights) 
    return new_array,  new_weights

def sigmoid2(x, x0, amp, sig, c):
     y = amp / (1 + np.exp(-sig*(x-x0))) + c
     return y

def conv_smw_mhk(smw,teff):
    teff[teff>6100] = 6100
    teff[teff<3000] = 3000
    slope = 100*hinge_soft(teff/5778, -0.41346, 0.25300, 28.2320, 0.78761, 20.9049)
    intercept = 100*hinge_soft(teff/5778, 35.520, 6.71928, -6.4585, -0.00794, 2.8009)
    return smw*slope + intercept

def conv_rhk_prot(log_rhk, bv):
    """From Noyes 1984 and Mamajek 2008"""
    x = 1 - bv
    y = log_rhk+5
    log_t = int(x>0)*(1.362 - 0.166*x + 0.025*x**2 - 5.323*x**3) + int(x<0)*(1.362 - 0.14*x)
    log_p = log_t + 0.324 - 0.4*y - 0.283*y**2 - 1.325*y**3
    
    prot_n84 = 10**log_p
    sig_prot_n84 = np.log(10)*0.08*prot_n84

    prot_m08 = (0.808-2.966*(log_rhk+4.52))*10**log_t
    sig_prot_m08 = 4.4*bv*1.7-1.7
    
    if (prot_m08 > 0.) & (bv >= 0.50):
        age_m08 = 1e-3*(prot_m08/0.407/(bv-0.495)**0.325)**(1./0.566)
        sig_age_m08 = 0.05*np.log(10)*age_m08
    else:
        age_m08 = 0.0
        sig_age_m08 = 0.0
    
    return prot_n84, sig_prot_n84, prot_m08, sig_prot_m08, age_m08, sig_age_m08

def line_equation_2p(p1,p2):
    slope = (p1[1]-p2[1])/(p1[0]-p2[0])
    intercept = p1[1]-slope*p1[0]
    return slope, intercept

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

    calib_lcb = (mu,1-a*(1-mu)-b*(1-mu)**2)

    return calib_lcb


def plot_weight(y,yerr='none',normed=False,bin_method='scott',alpha=0.6,color='b'):
    if normed:
        alpha1=0
    else:
        alpha1=alpha
    val = astrohist(y, bins=bin_method, color=color, alpha=alpha1, ec='black')
    if type(yerr)!=str:
        errors = [] ; mean = []
        for j in range(len(val[1])-1):
            up = val[1][j+1]
            low = val[1][j]
            errors.append(np.sum((norm.cdf(up,y,yerr)-norm.cdf(low,y,yerr))*(1-(norm.cdf(up,y,yerr)-norm.cdf(low,y,yerr)))))
            mean.append(np.sum(norm.cdf(up,y,yerr)-norm.cdf(low,y,yerr)))
    else:
        errors = np.sqrt(val[0]) ; mean=0
    normalisation = 1
    if normed:
        val2 = astrohist(y, bins=bin_method, color=color, alpha=alpha, ec='black', density=True)
        normalisation = np.nanmedian(val[0]/val2[0])
        plt.ylim(0,np.max(val[0]/normalisation)+0.25*(np.max(val[0]/normalisation)))
    errors = np.array(errors)
    mean = np.array(mean)
    plt.errorbar(np.diff(val[1])/2+val[1][0:-1],val[0]/normalisation,yerr=errors/normalisation,color='k')
    return np.diff(val[1])/2+val[1][0:-1], val[0]/normalisation, errors/normalisation 

def transit_maxi(p,Rs=1,Ms=1):
    imax = np.arccos(
        Rs * myv.Radius_sun /
        ((myv.G_cst * Ms * myv.Mass_sun * (p * 86400)**2) / (4 * np.pi**2))**(1/3)) * 180 / np.pi
    return imax

def transit_proba(p,Rs=1,Ms=1):
    a = (Ms*Mass_sun*G_cst*(p*24*3600)**2/(4*np.pi**2))**(1/3)
    #print('Distance Au : %.2f'%(a/au_m))
    proba = Rs*radius_sun/a
    return proba*100 

def transit_circular_dt(p,Rs=1,Ms=1):
    """Period in days, return dt in hours"""
    velocity =  (2*np.pi*G_cst*Mass_sun*Ms/(p*24*3600))**(1/3)
    dt = 2*Rs*radius_sun/(velocity)
    return dt/3600.
    

def show_Tc_transits(transits,P_planet,epoch_rjd=0):
    if transits is not None:
        if '0.0' in transits.keys():
            for color_trans,trans in zip(['r','g','b',
                                            'purple','olive','cyan',
                                            'pink','lime','navy',
                                            'brown','gold','teal','k'][0:len(transits['0.0'])],transits['0.0']):
                plt.axvline(x=((trans-epoch_rjd)%P_planet)/P_planet,color=color_trans,alpha=0.8,lw=2,zorder=1001)   
            transits2 = transits.copy()
            del transits2['0.0']
        else:
            transits2 = transits
        
        if (type(transits2)==dict)&(len(transits2)!=0):
            all_p = np.array(list(transits2.keys()))
            p_detect = all_p[find_nearest(all_p.astype('float'),P_planet)[0][0]]
            if (transits2[p_detect][0] is not None)&(abs(float(p_detect)/P_planet-1)<0.1):
                jdb_transit = transits2[p_detect]
                for trans in jdb_transit:
                    plt.axvline(x=((trans-epoch_rjd)%P_planet)/P_planet,color='k',alpha=0.8,lw=2,zorder=1001)
                                                

def transit_draw(period,T0,duration=0):
    
    if type(period)!=np.ndarray:
        period = np.array([period])
    if type(T0)!=np.ndarray:
        T0 = np.array([T0])
    if type(duration)!=np.ndarray:
        duration = np.array([duration])

    c=-1
    for P,t0,dt in zip(period,T0,duration):
        c+=1
        ax = plt.gca()
        x1 = ax.get_xlim()[0]
        x2 = ax.get_xlim()[1]
        n1 = int((x1-t0)/P)
        n2 = int((x2-t0)/P)
        if n2<n1:
            n1,n2 = n2,n1
        for j in np.arange(n1,n2+1):
            plt.axvline(x=j*P+t0,color='C%.0f'%(c),alpha=0.7)
            
            if dt is not None:
                plt.axvspan(xmin=j*P+t0-dt/2,xmax=j*P+t0+dt/2,color='C%.0f'%(c),alpha=0.4)  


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

def find_nearest_ram_friendly(array1,array2,delta,extra_search=1000):

    closest_indice = []
    for i in array2: #to spare RAM memory because of find_nearest algo
        estimated = int((i-np.min(array1))/delta)
        cut_left = np.max([0,estimated-extra_search])
        cut_right = np.min([estimated+extra_search,len(array1)])
        closest_indice.append(cut_left+find_nearest(array1[cut_left:cut_right],i)[0][0])
    closest_indice = np.array(closest_indice)

    return closest_indice


def find_nearest_ndim(array, value, znorm=True):
    if type(array)!=np.ndarray:
        array = np.array(array)
    if type(value)!=np.ndarray:
        value = np.array([value])
    
    array[np.isnan(array)] = 1e16
    
    array1 = array.copy()
    array2 = value.copy()
    
    if znorm:
        med_vec = np.median(array1,axis=1)[:,np.newaxis]
        mad_vec = mad(array1,axis=1)[:,np.newaxis]
    else:
        med_vec = np.zeros(len(array1)).astype(type(array1[0]))[:,np.newaxis]
        mad_vec = np.ones(len(array1)).astype(type(array1[0]))[:,np.newaxis]
        
    array1 = array1 - med_vec
    array2 = array2 - med_vec
    
    array1/= mad_vec
    array2/= mad_vec
    
    
    dist = np.sum([abs(array1[j]-array2[j][:,np.newaxis]) for j in np.arange(len(array1))],axis=0)
    idx = np.argmin(dist,axis=1)    
        
    distance = np.array([np.sum(abs(array1[:,i1]-array2[:,i2])) for i1,i2 in zip(idx,np.arange(len(array2.T)))])
    
    return idx, array1[:,idx], distance

def find_nearest_kitcat(kitcat,kernel,cut_percentile=10):
    """Provide the closest element in a kernel file of a kitcat line in a multidimensionnal space with variable specified in the kernel"""

    table = kernel['var']
    
    if np.product(np.in1d(list(table.keys()),list(kitcat.keys()))):
        standardization = table.describe().loc['std']
        sub_kitcat = kitcat[list(table.keys())]
        matrix_dist = np.zeros((len(table),len(kitcat)))
        for v in table.keys():
            matrix_dist+=abs(np.array(sub_kitcat[v]) - np.array(table[v])[:,np.newaxis])/standardization[v]
        
        indices = np.argmin(matrix_dist,axis=0)
        strength = kernel['strength'][indices]        
        indices = indices.astype('float')
        
        classes = np.zeros(len(strength))

        for j in range(0,101-cut_percentile,cut_percentile):
            classes[strength>=np.nanpercentile(strength,j)]+=1
        
        matching = np.array([indices,strength,classes]).T
        matching[np.isnan(np.sum(np.array(sub_kitcat),axis=1))] = np.nan
        
        return matching
    else:
        print('[WARNING] The two table contains different keyword')
        print(np.setdiff1d(list(table.keys()),list(kitcat.keys())))
        

def count_windows(time_array, window, nb_per_window='auto', Plot=False):
    nb = int((np.nanmax(time_array) - np.nanmin(time_array))/window*10)
    all_t0 = np.linspace(np.nanmin(time_array),np.nanmax(time_array)-window,nb)
    all_t1 =  all_t0+window
    all_t = np.array([all_t0,all_t1])

    mask = (time_array>=all_t[0][:,np.newaxis])&(time_array<=all_t[1][:,np.newaxis])
    array = time_array*np.ones(len(all_t0))[:,np.newaxis]
    mask = np.where(mask,1,np.nan)
    array = array*mask
    stats = np.vstack([np.nanmin(array,axis=1), np.nanmax(array,axis=1), np.nansum(~np.isnan(array),axis=1)]).T
    stats = pd.DataFrame(stats,columns=['min','max','nb']).dropna().reset_index(drop=True)
    stats.index = stats['min'].astype('str')+'-'+stats['max'].astype('str')
    stats = stats.drop_duplicates().reset_index(drop=True)

    stats2 = []
    for mini in np.unique(stats['min']):
        sub_stats = np.array(stats.loc[stats['min']==mini])
        stats2.append(np.array(sub_stats[np.argmax(sub_stats[:,1])]))
    stats2 = pd.DataFrame(stats2,columns=['min','max','nb'])

    stats3 = []
    for maxi in np.unique(stats2['max']):
        sub_stats = np.array(stats2.loc[stats2['max']==maxi])
        stats3.append(np.array(sub_stats[np.argmin(sub_stats[:,0])]))
    stats3 = pd.DataFrame(stats3,columns=['min','max','nb'])

    if nb_per_window=='auto':
        plt.figure('hist')
        histo = plt.hist(np.array(stats3['nb']),bins=100,cumulative=True,density=True)
        nb_per_window = histo[1][find_nearest(histo[0],0.75)[0][0]]
        print('[INFO] nb_per_window fixed to',nb_per_window)
        plt.close('hist')
    stats3 = stats3.loc[stats3['nb']>=nb_per_window].reset_index(drop=True)

    stats3['dt'] = stats3['max'] - stats3['min']
    nb_max = np.nanmax(stats3['nb'])

    if Plot:
        plt.figure()
        plt.scatter(time_array,np.ones(len(time_array)))
        for m,n in enumerate(np.array(stats3)):
            plt.plot([n[0],n[1]],[1+0.01*(m+1),1+0.01*(m+1)],lw=5*n[2]/nb_max)

    return stats3

def unique_indexing(array):
    array = np.array(array)
    if type(array[0])==str:
        array = np.array([np.log10(abs(hash(i))) for i in array])
    return find_nearest(np.unique(array),array)[0]


def IQ(array, axis=None):
    return np.nanpercentile(array, 75, axis=axis)-np.nanpercentile(array, 25, axis=axis)

def supSigma(array, axis=None):
    return np.nanpercentile(array, 84, axis=axis)-np.nanpercentile(array, 50, axis=axis)
    
def infSigma(array, axis=None):
    return np.nanpercentile(array, 50, axis=axis)-np.nanpercentile(array, 16, axis=axis)

def sinus(x, amp, period, phase, a, b, c):
    return amp * np.sin(x * 2 * np.pi/period + phase) + a*x**2 + b*x + c

def get_phase(array,period):
    if len(array)>1:
        new_array = np.sort((array%period))
        j0 = np.min(new_array)+(period-np.max(new_array))
        diff = np.diff(new_array)
        if np.max(diff)>j0:
            return 0.5*(new_array[np.argmax(diff)]+new_array[np.argmax(diff)+1])
        else:
            return 0
    else:
        return 0

def sigmoid(x,mu,sig):
    return (1+np.exp(-sig*(x-mu)))**-1

def bands_binning(gridx,vecx,vecy,vecyerr=None,binning='mean'):
    
    gridx = np.sort(gridx)
    
    m1 = (vecx<gridx[1:][:,np.newaxis])*(vecx>gridx[0:-1][:,np.newaxis])
    m = (m1).astype('float')
    m[m==0] = np.nan
    
    if vecyerr is None:
        vecyerr= np.ones(np.shape(vecy))
    
    w = np.nansum(m/vecyerr**2,axis=1)
    w[w==0] = np.inf 
    
    if binning=='mean':
        medx = np.nansum(m*vecx/vecyerr**2,axis=1)/w
        medy = np.nansum(m*vecy/vecyerr**2,axis=1)/w
    if binning=='sum':
        medx = np.nansum(m*vecx/vecyerr**2,axis=1)
        medy = np.nansum(m*vecy/vecyerr**2,axis=1)
    elif binning=='median':
        medx = np.nanmedian(m*vecx,axis=1)
        medy = np.nanmedian(m*vecy,axis=1) 
    else:
        medx = np.nanmedian(m*vecx,axis=1)
        medy = np.nanpercentile(m*vecy,binning,axis=1) 
        
    nb = np.nansum(m,axis=1)

    all_val = [np.ravel(medx),np.ravel(medy),np.ravel(nb)]
    
    all_val = np.array(all_val).T
    table_flat = pd.DataFrame(all_val,columns=['x','y','nb'])

    return table_flat

def equidistant_vec(center,nb_element,dstep, grid='symmetric'):
    """either symmetric or centered grid"""
    
    if grid=='symmetric':
        v = []
        offset=dstep/2
    else:
        v = [center]
        offset=0
    
    for nb in np.arange(1,nb_element+1):
        v.append(center-nb*dstep+offset)
        v.append(center+nb*dstep-offset)

    vec = np.sort(np.array(v))

    return vec  

def find_borders_old(matrix,cluster_min_size,r_min=0): #21.6.21
    binary_matrix = (abs(matrix)>r_min).astype('int')
    borders = []
    mask_cluster = np.zeros(len(binary_matrix)) 
    i = 0
    for j in np.arange(1,len(binary_matrix)):
        if np.sum(binary_matrix[j,i:j])<(j-i)*0.5:
            if (j-i)>cluster_min_size:
                borders.append([i,j])
                mask_cluster[i:j] = 1
            i = j     
    borders.append([borders[-1][1],len(binary_matrix)-1])
    cluster_loc = np.unique(np.hstack(borders))
    mask_cluster = mask_cluster.astype('bool')
    return borders,cluster_loc,mask_cluster

def grid_binning_slow(gridx,gridy,vecx,vecy,vecz,Draw=True,cmap='plasma'):
    gridx = np.sort(gridx)
    gridy = np.sort(gridy)
    median = np.nanmedian(vecz)

    nb = []
    z = []
    z_err = []
    nan_vec = vecz*0+1
    for gx1,gx2 in zip(gridx[0:-1],gridx[1:]):
        for gy1,gy2 in zip(gridy[0:-1],gridy[1:]):
            mask = (vecx<=gx2)*(vecx>=gx1)*(vecy<=gy2)*(vecy>=gy1)
            nb.append(np.nansum(mask*nan_vec))
            z.append(np.nanmedian(vecz[mask]))
            z_err.append(mad(vecz[mask]))
    
    nb = np.array(nb)
    z = np.array(z)
    z_err = np.array(z_err)
    x,y = np.meshgrid(0.5*(gridx[1:] + gridx[0:-1]),0.5*(gridy[1:] + gridy[0:-1]))    
    z[nb==0] = median
    z = np.reshape(z,np.shape(x))
    z_err = np.reshape(z_err,np.shape(x))

    all_val = [np.ravel(x),np.ravel(y),np.ravel(x),np.ravel(y),np.ravel(z),np.ravel(z_err),np.ravel(nb)]
    
    all_val = np.array(all_val).T
    limite = np.nanpercentile(all_val[all_val[:,-1]!=0,-1],5)
    table_flat = pd.DataFrame(all_val,columns=['x','y','binx','biny','binz','binzerr','nb'])
    table = np.array([x,y,z,z])
    
    if Draw:
        vmin = np.nanpercentile(vecz,16)
        vmax = np.nanpercentile(vecz,84)
        plt.subplot(1,2,1)
        plt.scatter(vecx,vecy,c=vecz,vmin=vmin,vmax=vmax,cmap=cmap)
        ax = plt.gca()
        plt.subplot(1,2,2,sharex=ax,sharey=ax)
        plt.xlim(np.min(gridx),np.max(gridx))
        plt.ylim(np.min(gridy),np.max(gridy))
        my_colormesh(np.unique(table_flat['x']),np.unique(table_flat['y']),z,vmin=vmin,vmax=vmax,cmap=cmap)
    return table_flat,table    

def grid_binning(gridx,gridy,vecx,vecy,vecz,veczerr=None,Draw=True,cmap='plasma'):
    
    gridx = np.sort(gridx)
    gridy = np.sort(gridy)
    median = np.nanmedian(vecz)
    
    m1 = (vecx<gridx[1:][:,np.newaxis])*(vecx>gridx[0:-1][:,np.newaxis])
    m2 = (vecy<gridy[1:][:,np.newaxis])*(vecy>gridy[0:-1][:,np.newaxis])
    m = (m1*m2[:,np.newaxis]).astype('float')
    m[m==0] = np.nan
    
    if veczerr is None:
        veczerr= np.ones(np.shape(vecz))
    
    w = np.nansum(m/veczerr**2,axis=2)
    w[w==0] = np.inf 
    
    z = np.nansum(m*vecz/veczerr**2,axis=2)/w
    zerr = 1/np.sqrt(w)
    medx = np.nansum(m*vecx/veczerr**2,axis=2)/w
    medy = np.nansum(m*vecy/veczerr**2,axis=2)/w
    nb = np.nansum(m,axis=2)
    
    x,y = np.meshgrid(0.5*(gridx[1:] + gridx[0:-1]),0.5*(gridy[1:] + gridy[0:-1]))

    
    z[nb==0] = median
    medy[nb==0] = y[nb==0]
    medx[nb==0] = x[nb==0]

    all_val = [np.ravel(x),np.ravel(y),np.ravel(medx),np.ravel(medy),np.ravel(z),np.ravel(zerr),np.ravel(nb)]
    
    all_val = np.array(all_val).T
    limite = np.nanpercentile(all_val[all_val[:,-1]!=0,-1],5)
    #print('Minimum number of element required : ',limite)
    table_flat = pd.DataFrame(all_val,columns=['x','y','binx','biny','binz','binzerr','nb'])
    table_flat.loc[table_flat['nb']<=limite,'binz'] = median #remove the 5percent distribution with lowest count for the statistic
    #x,y = np.meshgrid(np.unique(table_flat['x']),np.unique(table_flat['y']))
    #z = np.reshape(np.array(table_flat['binz']),np.shape(x))
    table = np.array([x,y,z,zerr])
    
    if Draw:
        vmin = np.nanpercentile(vecz,16)
        vmax = np.nanpercentile(vecz,84)
        plt.subplot(1,2,1)
        plt.scatter(vecx,vecy,c=vecz,vmin=vmin,vmax=vmax,cmap=cmap)
        ax = plt.gca()
        plt.subplot(1,2,2,sharex=ax,sharey=ax)
        plt.xlim(np.min(gridx),np.max(gridx))
        plt.ylim(np.min(gridy),np.max(gridy))
        my_colormesh(np.unique(table_flat['x']),np.unique(table_flat['y']),z,vmin=vmin,vmax=vmax,cmap=cmap)
    return table_flat,table

def voxel_binning(gridx,gridy,gridz,vecx,vecy,vecz,vech,vecherr=None,Draw=True,cmap='plasma',alpha=0.3):
    
    vecx = np.array(vecx)
    vecy = np.array(vecy)
    vecz = np.array(vecz)
    vech = np.array(vech)
    
    if type(gridx):
        gridx = np.linspace(np.nanmin(vecx),np.nanmax(vecx),gridx)
    if type(gridy):
        gridy = np.linspace(np.nanmin(vecy),np.nanmax(vecy),gridy)
    if type(gridz):
        gridz = np.linspace(np.nanmin(vecz),np.nanmax(vecz),gridz)
        
    gridx = np.sort(gridx)
    gridy = np.sort(gridy)
    gridz = np.sort(gridz)
    median = np.nanmedian(vech)
    
    m1 = (vecx<gridx[1:][:,np.newaxis])*(vecx>gridx[0:-1][:,np.newaxis])
    m2 = (vecy<gridy[1:][:,np.newaxis])*(vecy>gridy[0:-1][:,np.newaxis])
    m3 = (vecz<gridz[1:][:,np.newaxis])*(vecz>gridz[0:-1][:,np.newaxis])

    m = (m3*m1[:,np.newaxis]*m2[:,np.newaxis][:,:,np.newaxis]).astype('float')
    m[m==0] = np.nan
    
    if vecherr is None:
        vecherr= np.ones(np.shape(vech))
    
    w = np.nansum(m/vecherr**2,axis=3)
    w[w==0] = np.inf 
    
    h = np.nansum(m*vech/vecherr**2,axis=3)/w
    herr = 1/np.sqrt(w)
    medx = np.nansum(m*vecx/vecherr**2,axis=3)/w
    medy = np.nansum(m*vecy/vecherr**2,axis=3)/w
    medz = np.nansum(m*vecz/vecherr**2,axis=3)/w
    nb = np.nansum(m,axis=3)
    
    x,y,z = np.meshgrid(0.5*(gridx[1:] + gridx[0:-1]), 0.5*(gridy[1:] + gridy[0:-1]), 0.5*(gridz[1:] + gridz[0:-1]))
    
    h[nb==0] = np.nan
    medz[nb==0] = z[nb==0]
    medy[nb==0] = y[nb==0]
    medx[nb==0] = x[nb==0]

    all_val = [np.ravel(x),np.ravel(y),np.ravel(z),np.ravel(medx),np.ravel(medy),np.ravel(medz),np.ravel(h),np.ravel(herr),np.ravel(nb)]
    
    all_val = np.array(all_val).T
    limite = np.nanpercentile(all_val[all_val[:,-1]!=0,-1],5)
    #print('Minimum number of element required : ',limite)
    table_flat = pd.DataFrame(all_val,columns=['x','y','z','binx','biny','binz','binh','binherr','nb'])
    table_flat.loc[table_flat['nb']<=limite,'binh'] = np.nan #remove the 5percent distribution with lowest count for the statistic
    #x,y = np.meshgrid(np.unique(table_flat['x']),np.unique(table_flat['y']))
    #z = np.reshape(np.array(table_flat['binz']),np.shape(x))
    table = np.array([x,y,z,h,herr])
    
    if Draw:
        vmin = np.nanpercentile(vech,16)
        vmax = np.nanpercentile(vech,84)
        fig = plt.figure(figsize=(6,6))
        ax = Axes3D(fig)
        
        ax.scatter(vecx,vecy,vecz,c=vech,vmin=vmin,vmax=vmax,cmap=cmap, alpha=alpha)
        plt.xlim(np.nanmin(gridx),np.nanmax(gridx))
        plt.ylim(np.nanmin(gridy),np.nanmax(gridy))

        fig = plt.figure(figsize=(6,6))
        ax = Axes3D(fig)
        ax.scatter(table_flat['x'],table_flat['y'],table_flat['z'],c=table_flat['binh'],vmin=vmin,vmax=vmax,cmap=cmap, alpha=alpha)
        plt.xlim(np.nanmin(gridx),np.nanmax(gridx))
        plt.ylim(np.nanmin(gridy),np.nanmax(gridy))        

        fig = plt.figure(figsize=(6,6))
        ax = Axes3D(fig)
        ax.scatter(table_flat['binx'],table_flat['biny'],table_flat['binz'],c=table_flat['binh'],vmin=vmin,vmax=vmax,cmap=cmap, alpha=alpha)
        plt.xlim(np.nanmin(gridx),np.nanmax(gridx))
        plt.ylim(np.nanmin(gridy),np.nanmax(gridy))   
        
    return table_flat,table
         
def poly2D_basis(x, y, deg=3, basis='legendre', Draw=False):
   
    if basis=='legendre': #orthogonal between -1 and 1
        z = np.polynomial.legendre.legvander2d(x,y,[deg,deg])
    elif basis=='laguerre': #orthogonal between 0 and inf
        z = np.polynomial.laguerre.lagvander2d(x,y,[deg,deg])
    elif basis=='chebyshev': #orthogonal between -1 and 1 for sqrt(1-x**2) weighting
        z = np.polynomial.chebyshev.chebvander2d(x,y,[deg,deg])
    elif basis=='hermite': #orthogonal between -inf and inf
        z = np.polynomial.hermite.hermvander2d(x,y,[deg,deg])
    elif basis=='polynomial': 
        z = np.polynomial.polynomial.polyvander2d(x,y,[deg,deg])
    elif basis=='zernike':
        z = []
        for j in np.arange((deg+1)**2):
            coeff = np.zeros((deg+1)**2)
            coeff[j] = 1
            z.append(poly2D_zernike_square(x,y,coeff))
        z = np.array(z).T
    else:
        pass

    c = z.T
    c /= np.sum(c**2,axis=1)[:,np.newaxis]
    
    if Draw:
        plt.figure(figsize=(20,10))
        for j in range((deg+1)**2):
            plt.subplot(deg+1,deg+1,j+1)
            plt.scatter(x,y,c=c[j],cmap='seismic')
        plt.subplots_adjust(left=0.08,right=0.97,top=0.96,bottom=0.08,hspace=0.3,wspace=0.3)
        plt.figure()
        plt.imshow(np.sum(c*c[:,np.newaxis],axis=2))

    return c       
        
    
def poly2D_zernike_square(x2,y2,params):
    """from http://nopr.niscair.res.in/bitstream/123456789/24377/1/IJPAP%2051%2812%29%20837-843.pdf"""

    x = x2.copy()
    y = y2.copy()

    f = np.sqrt(np.pi)/2

    x -= np.nanmin(x) ; y -= np.nanmin(y)        
    x /= np.nanmax(x)/np.sqrt(np.pi) ; y /= np.nanmax(y)/np.sqrt(np.pi)
    x -= np.sqrt(np.pi)/2 ; y -= np.sqrt(np.pi)/2        
    
    r = np.sqrt(x**2+y**2)
    
    z1 = (1 + 0*x)
    z2 = (1.95 * x)
    z3 = (1.95 * y)
    z4 = (-1.59) + (3.02 * r**2)
    z5 = (3.82 * x * y)
    z6 = 3.03 * (x**2 - y**2)
    z7 = (-4.58 * x) + (6.24 * x * r**2)
    z8 = (-4.58 * y) + (6.24 * y * r**2)
    z9 = (1.90) - (9.36 * r**2) + (7.8 * r**4)
    z10 = (5.5 * x**2 * y) - (7.06 * y**3) + (1.9 * y)
    z11 = (7.11 * x**3) - (5.53 * y**2 * x) - (1.91 * x)
    z12 = 13.1 * x * y *(x**2 - y**2)
    z13 = 14.9 * (x**4 - y**4) - 10 * (x**2 - y**2)
    z14 = (13.2*r**2 - 12.4) * x * y
    z15 = (13 * x**4) + 4.39 * (-1.44 - 2.16 * y**2) * x**2 - (5.97 * y**2) + (12.6 * y ** 4) + 0.71
    z16 = (18.1 * x**4 * y) - 36.2 * (x**2 * y**3) + (3.62 * y**5) - (2.92 * y) + (4.81 * x**2 * y) + (6.23 * y**3)
    z17 = (11.1 * x**5) - 22.2 * (x**3 * y**2) - (3.84 * x**3) + (33 * y**2 * x) - (33.3 * x * y**4) - (2.9 * x)
    z18 = (7.21 * y) - 29.2 * (x**2 * y) - (24.6 * y**3) + (32.1 * x**4 * y) + (16.8 * x**2 * y**3) + (22.7 * y**5)
    #z19 = (7.9 * x) - (3.72 * x**3) - (6.77 * x * y**2) + (34.8 * x**5) + (16.4 * x**3 * y**2) - (8.4 * x * y**4) #function not ortthogonal
    z19 = (8.36 * (x*f)) - (42.6 * (x*f)**3) - (11 * (x*f) * (y/f)**2) + (43.2 * (x*f)**5) + (39.1 * (x*f)**3 * (y/f)**2) - (3.76 * (x*f) * (y/f)**4)
    #z19 = (7.55 * (x/f)) - (28.1 * (x/f)**3) - (11.2 * (x/f) * (y*f)**2) + (21.5 * (x/f)**5) + (20.1 * (x/f)**3 * (y*f)**2) - (1.58 * (x/f) * (y*f)**4)
    z20 = (-11.6 * x**2 * y) + 37 * (y**3) + (14.2 * x**4 * y) + (3.75 * x**2 * y**3) - (42.9 * y**5) - (5.22 * y)
    z21 = (30 * x**5) - (21.4 * x**3 * y**2) + (24.8 * x * y**4) + (3.07 * x) - (20.6 * x**3) - (6.59 * y**2 * x)
    
    z = [z1,z2,z3,z4,z5,z6,z7,z8,z9,z10,z11,z12,z13,z14,z15,z16,z17,z18,z19,z20,z21]

    model = np.sum([p*z for p,z in zip(params,z)],axis=0)

    return model
 


def make_poly2D(n,m,maxi=False):
    matrix = np.reshape(np.ones((n+1)*(m+1)),(m+1,n+1))
    matrix_all = np.reshape(np.arange((n+1)*(m+1)),(m+1,n+1)).astype('float')
    matrix_cx,matrix_cy = np.meshgrid(np.arange(n+1),np.arange(m+1))
    
    if maxi:
        x_power = np.arange(n+1)
        y_power = np.arange(m+1)
        matrix2 = x_power+y_power[:,np.newaxis]
        maximum= np.max([n,m])
        matrix[matrix2>maximum]=0
        matrix_all[matrix2>maximum]=np.nan
        matrix_all = matrix_all[~np.isnan(matrix_all)]
    nb_params = int(np.sum(matrix))
    matrix_all = np.ravel(matrix_all).astype('int')
    matrix_cx = np.ravel(matrix_cx)
    matrix_cy = np.ravel(matrix_cy)
    
    def Surface_test(X, *params):
        x,y = X
        if len(params)!=nb_params:
            print('wrong number of parameters')
        x1 = np.array([x**p for p in range(n+1)])
        y1 = np.array([y**p for p in range(m+1)])
        
        z1 = np.zeros(np.shape(x1)[1])
        for num,j in enumerate(matrix_all):
            z1 = z1 + params[num]*x1[matrix_cx[j],:]*y1[matrix_cy[j],:]
        return z1
    
    def S_test(X, Y, params):
        if len(params)!=nb_params:
            print('wrong number of parameters')
        x1 = np.array([X**p for p in range(n+1)])
        y1 = np.array([Y**p for p in range(m+1)])
        
        z1 = np.zeros((np.shape(x1)[1],np.shape(x1)[2]))
        for num,j in enumerate(matrix_all):
            z1 = z1 + params[num]*x1[matrix_cx[j]]*y1[matrix_cy[j]]
        return z1
    return nb_params, Surface_test, S_test

def print_poly2d_equation(par,expo1,expo2,maximum,fmt):

    par_round = np.round(par,int(fmt[-2])-2)

    printable = ''
    c = -1
    for i in np.arange(expo2+1):
        for j in np.arange(expo1+1):
            if maximum: 
                if i+j<=np.max([expo1,expo2]):
                    c+=1
                    if par_round[c]:
                        printable+= ' %s '%(['','+','-'][int(np.sign(par[c]))])+fmt%(abs(par[c]))
                        if j>1:
                            printable+=' X^%.0f'%(j)
                        if j==1:
                            printable+=' X' 
                        if i>1:
                            printable+=' Y^%.0f'%(i)
                        if i==1:
                            printable+=' Y'
            else:
                c+=1
                if par_round[c]:
                    printable+= ' %s '%(['','+','-'][int(np.sign(par[c]))])+fmt%(abs(par[c]))
                    if j>1:
                        printable+=' X^%.0f'%(j)
                    if j==1:
                        printable+=' X' 
                    if i>1:
                        printable+=' Y^%.0f'%(i)
                    if i==1:
                        printable+=' Y'
    return printable

def make_sound(sentence,voice='Victoria'):
    if True:
        try: 
            os.system('say -v %s "'%(voice)+sentence+'"')
        except:
            print('\7')
    else:
        print('\7')

def plot_copy_time(ax1=None,fmt='isot',time='x',split=0,label='',labelsize=16, ticksize=12):
    if ax1 is None:
        ax1 = plt.gca()
    if time=='x':
        x = ax1.get_xticks()[1:-1]
    else:
        x0 = Time.Time(ax1.get_xticks()[0],format='mjd').decimalyear
        x1 = Time.Time(ax1.get_xticks()[-1],format='mjd').decimalyear
        tm = np.round(x1-x0,0)
        
        x = int(ax1.get_xticks()[0])+365.25/(12/tm)*np.arange(13)
    
    ax2 = ax1.twiny()
    
    ax2.set_xlim(ax1.get_xlim())
    ax2.set_xticks(x)
    if fmt=='deci':
        new_labels = Time.Time(x,format='mjd').decimalyear
        new_labels = ['%.2f'%(i) for i in new_labels]
    elif fmt=='isot':
        new_labels = Time.Time(x,format='mjd').isot
        new_labels = [i.split('T')[split] for i in new_labels]     
    elif fmt=='jdb':
        new_labels = conv_time(x)[0]
        new_labels = ['%.0f'%(i) for i in new_labels]        
    ax2.set_xticks(x)
    ax2.set_xticklabels(new_labels,fontsize=ticksize)
    ax2.set_xlabel(label,fontsize=labelsize,labelpad=10)
    plt.sca(ax1)

    return ax1

def my_colormesh(x,y,z,cmap='seismic',vmin=None,vmax=None,zoom=1,shading='auto', return_output=False, order=3, smooth_box=1, alpha=1, grid=False):
    
    dx = x[-1] - x[-2] 
    dy = y[-1] - y[-2] 
    x,y = np.meshgrid(x,y)

    x = np.hstack([x,x[:,-1][:,np.newaxis]+dx])
    x = np.vstack([x,x[-1,:]])

    y = np.hstack([y,y[:,-1][:,np.newaxis]])
    y = np.vstack([y,y[-1,:]+dy])
    
    z = np.hstack([z,z[:,-1][:,np.newaxis]])
    z = np.vstack([z,z[-1,:]])
    
    z = smooth2d(z,smooth_box,borders=False)
    
    if zoom!=1:
        Z = ndimage.zoom(z, zoom, order=order)
    else:
        Z = z
    X = ndimage.zoom(x, zoom, order=order)
    Y = ndimage.zoom(y, zoom, order=order)
    
    if return_output:
        return X,Y,Z
    else:
        plt.pcolormesh(X,Y,Z,shading=shading,cmap=cmap,vmin=vmin,vmax=vmax,alpha=alpha) 
        if grid:
            for yi in np.unique(y)[1:]-dy/2:
                plt.axhline(y=yi,color='k',alpha=0.2,lw=1)
            for xi in np.unique(x)[1:]-dx/2:
                plt.axvline(x=xi,color='k',alpha=0.2,lw=1)

def random_subset(array,frac=0.10):
    if len(np.shape(array))<2:
        array = array[:,np.newaxis].T
    nb = np.shape(array)[1]
    indice = np.random.choice(np.arange(nb),int(nb*frac),replace=False)
    return array[:,indice]
    
def randomly_shuffle_dataframe(dataframe,sort=0,axis=0):
    vec = np.ravel(dataframe.values)
    new_vec = np.random.choice(vec,len(vec),replace=False)
    new_matrix = np.reshape(new_vec,np.shape(dataframe))
    
    if sort==1:
        new_matrix=np.sort(new_matrix,axis=axis)
    
    if sort==-1:
        new_matrix=np.sort(new_matrix,axis=axis)
        if axis:
            new_matrix = new_matrix[:,::-1]
        else:
            new_matrix = new_matrix[::-1]
    
    new_dataframe = pd.DataFrame(new_matrix,columns=list(dataframe.keys()))
    
    return new_dataframe


def clustering(array, tresh, num):
    difference = abs(np.diff(array))
    cluster = (difference<tresh)
    if len(cluster)>0:
        indice = np.arange(len(cluster))[cluster]
        
        j = 0
        border_left = [indice[0]]
        border_right = []
        while j < len(indice)-1:
            if indice[j]==indice[j+1]-1:
                j+=1
            else:
                border_right.append(indice[j])
                border_left.append(indice[j+1])
                j+=1
        border_right.append(indice[-1])        
        border = np.array([border_left,border_right]).T
        border = np.hstack([border,(1+border[:,1]-border[:,0])[:,np.newaxis]])
        
        kept = []
        for j in range(len(border)):
            if border[j,-1]>=num:
                kept.append(array[border[j,0]:border[j,1]+2])
        return kept, border
    else:
        print('no cluster found with such treshhold')

def merge_borders(cluster_output):
    matrix1 = cluster_output.copy()
    for j in range(10): #to converge
        matrix = matrix1.copy()
        c = matrix[0,1]
        n=0
        while matrix[n+1,0]!=cluster_output[-1,0]:
            if matrix[n+1,0]<c:
                matrix[n,1] = matrix[n+1,1]
                matrix = np.delete(matrix,n+1,axis=0)
            else:
                n+=1
                c = matrix[n,1]
        matrix[:,-1] = matrix[:,1] - matrix[:,0] + 1
        matrix1 = matrix.copy()
    return matrix1

def recenter_transit(matrix, transit_species, mask_time=None, ref_transit=None):
    """matrix T x W, mask_time Tx1"""
    species = transit_species.astype('int')
    if len(matrix)!=len(species):
        matrix = matrix.T
    
    if mask_time is None:
        mask_time = np.ones(len(species)).astype('bool')

    if ref_transit is None:
        counter = pd.DataFrame(np.array(species),columns=['species'])
        ref_transit = counter.value_counts().sort_values(ascending=False).keys()[0][0]
    
    mean_matrix = {}
    for s in np.unique(species):
        values = np.nanmean(matrix[mask_time&(species==s)],axis=0)
        mean_matrix[s] = values
    
    offset = np.array([mean_matrix[s] for s in species])
    if ref_transit in mean_matrix.keys():
        offset -= mean_matrix[ref_transit]

    return offset


def extend_clustering(array,extended):
    val,borders = clustering(array,0.5,0.5)
    v = [np.product(va) for va in val]
    borders = borders[np.array(v)==1]
    output = flat_clustering(len(array),borders,extended=extended)
    return output

def flat_clustering(length,cluster_output,extended=0,elevation=1):
    vec_init = np.arange(length)
    if type(elevation)==int:
        elevation = np.ones(len(cluster_output))*elevation

    total = length*len(cluster_output)
    total_cut = np.max([1,int(total/(300000*100))]) #a classical STS YARARA

    if True: #RAM user friendly
        vecs = np.array_split(vec_init,total_cut)
    else: #old recipe
        vecs = [vec_init]
    
    flat = []
    for vec in vecs:
        larger = (vec >= (cluster_output[:,0][:,np.newaxis]-extended)).astype('int')*elevation[:,np.newaxis]
        smaller = (vec <= (cluster_output[:,1][:,np.newaxis]+1+extended)).astype('int')*elevation[:,np.newaxis]
        flat.append(np.sqrt(np.sum(larger*smaller,axis=0)))
    flat = np.hstack(flat)
    return flat
    

def bij_modulo(ang,tresh=3):
    offset = np.zeros(len(ang))
    for i in range(len(ang)-1):
        if ang[i]-ang[i+1]>tresh:
            offset[i+1:] = offset[i+1:] - 1
        elif ang[i]-ang[i+1]<-tresh:
            offset[i+1:] = offset[i+1:] + 1

    return ang-offset*2*np.pi
         
def bij_modulo_merge(ang, max_cut = 11, offset = np.pi):
    max_cut = 2*int(max_cut/2)+1
    shift = max_cut//2
    for i in range(len(ang)-1):
        all_ang = ang[i+1] + offset*np.arange(-shift,shift+1)
        dist = ang[i] - all_ang
        min_idx = np.argmin(abs(dist))
        ang[i+1:] = ang[i+1:] + offset*np.arange(-shift,shift+1)[min_idx]
    return ang
   
def create_transit_list(planet_fitted,transit_table):
    p1 = np.array(planet_fitted['p'])
    if type(transit_table)==list:
        return [transit_table]*len(p1)
    else:
        liste = list(transit_table.keys())
        p2 = np.array(liste).astype('float')
        return [transit_table[liste[i]] for i in match_nearest(p1,p2)[:,1].astype('int')]

def plot_keplerian_sigma(time,all_keplerian_curve,sigma=[0,1,2,3]):

    if 1 in sigma:
        plt.plot(time,np.percentile(all_keplerian_curve,16,axis=0),color='k',lw=2,label=r'1$\sigma$')
        plt.plot(time,np.percentile(all_keplerian_curve,84,axis=0),color='k',lw=2)
    if 2 in sigma:
        plt.plot(time,np.percentile(all_keplerian_curve,2.5,axis=0),color='k',lw=1,label=r'2$\sigma$')
        plt.plot(time,np.percentile(all_keplerian_curve,97.5,axis=0),color='k',lw=1)
    if 3 in sigma:
        plt.plot(time,np.percentile(all_keplerian_curve,0.5,axis=0),color='k',lw=1,label=r'3$\sigma$',ls=':')
        plt.plot(time,np.percentile(all_keplerian_curve,99.5,axis=0),color='k',lw=1,ls=':')
    if 0 in sigma:
        plt.plot(time,np.percentile(all_keplerian_curve,50,axis=0),color='grey',lw=1.5,label=r'median')


def myarray(array):
    array = np.array(array)
    if len(np.shape(array))<2:
        array = np.array([array])
    return array

def angular_separation_sphere(alpha1,delta1,alpha2,delta2,conv_input='rad'):
    cf = 180/np.pi
    if conv_input!='rad':
        alpha1 = alpha1/cf
        alpha2 = alpha2/cf
        delta1 = delta1/cf
        delta2 = delta2/cf

    numerator = np.sqrt((np.cos(delta2)*np.sin(alpha2-alpha1))**2+(np.cos(delta1)*np.sin(delta2)-np.sin(delta1)*np.cos(delta2)*np.cos(alpha2-alpha1))**2)
    denomi = np.sin(delta1)*np.sin(delta2)+np.cos(delta1)*np.cos(delta2)*np.cos(alpha2-alpha1)
    
    angle = cf*np.arctan2(numerator,denomi)
    return angle

def dist_modulo(ang1,ang2,conv_input='rad'):
    "for ang1 and ang2 in radian, output the angle in degree"
    
    if conv_input=='rad':
        ang1 = ang1*180/np.pi
        ang2 = ang2*180/np.pi
    ang1 = ang1%360-180
    ang2 = ang2%360-180
    a = ang1 - ang2
    a = (a + 180) % 360 - 180
    return abs(a)
    
def map_unique(array):
    array = np.array(array)
    values = np.unique(array)
    values_int = np.arange(len(values))
    
    new_index = array.copy()
    for i,j in zip(values_int,values):
        new_index[np.where(array==j)[0]] = i
        
    return new_index.astype('int')

def identify_nearest_deprecated(array1,array2):
    """identify the closest elements in array2 of array1"""
    array1 = np.sort(array1)
    array2 = np.sort(array2)
    
    identification = []
    
    begin=0
    for value in tqdm(array1):
        begin2 = find_nearest(array2[begin:],value)[0]
        identification.append(begin2+begin)
        begin=int(begin2)
    return np.ravel(identification)
    
def identify_nearest(array1, array2):
    array1 = np.sort(array1)
    array2 = np.sort(array2)

    # Find insertion positions
    idx = np.searchsorted(array2, array1)

    # Clip to valid range
    idx = np.clip(idx, 1, len(array2) - 1)

    # Compare left and right neighbors
    left = array2[idx - 1]
    right = array2[idx]

    idx -= array1 - left < right - array1

    return idx

def fill_hole_mean(matrix,def_hole=0,axis=0):
    new_matrix = matrix.copy()
    matrix2 = np.roll(matrix,1,axis=axis)
    matrix1 = np.roll(matrix,-1,axis=axis)
    
    mask = (matrix==def_hole)
    
    new_matrix[mask] = 0.5*(matrix2[mask]+matrix1[mask])
    
    mask = (matrix2*matrix1)==0
    new_matrix[mask] = matrix[mask]
    
    return new_matrix

def detect_obs_season(time,min_gap=40):
    loc = np.where(np.diff(time)>min_gap)[0]
    loc = np.sort(np.array([0]+list(loc)+list(loc+1)+[len(time)-1]))
    borders =  np.array([loc[::2],loc[1::2]]).T
    
    return borders
    
def compute_obs_season(time,t0):
    s_num = (time-t0)//365.25
    s_num-= (np.min(s_num)-1)
    loc = []
    for s in np.sort(np.unique(s_num)):
        loc.append([np.where(s_num==s)[0][0],np.where(s_num==s)[0][-1]])
    borders =  np.array(loc)
    return borders

def my_ruler(mini,maxi,dmini,dmaxi):
    """make a list from mini to maxi with initial step dmini linearly growing to dmaxi"""
    m = (dmaxi-dmini)/(maxi-mini)
    p = dmini - m*mini
    
    a = [mini]
    b = mini
    while b<maxi:
        b = a[-1]+(p+m*a[-1])
        a.append(b)
    a = np.array(a)
    a[-1] = maxi
    return a

def match_unique_closest(array1, array2):
    """return a table [idx1,idx2,num1,num2,distance] matching the closest element from an array to the other, each pair is unique. Remark : algorithm very slow by conception if the arrays are too large."""
    if type(array1)!=np.ndarray:
        array1 = np.array(array1)
    if type(array2)!=np.ndarray:
        array2 = np.array(array2)    
    if not (np.product(~np.isnan(array1))*np.product(~np.isnan(array2))):
        print('there is a nan value in your list, remove it first to be sure of the algorithme reliability')
    index1 = np.arange(len(array1))[~np.isnan(array1)] ; index2 = np.arange(len(array2))[~np.isnan(array2)]  
    array1 = array1[~np.isnan(array1)] ;  array2 = array2[~np.isnan(array2)]
    liste1 = np.arange(len(array1))[:,np.newaxis]*np.hstack([np.ones(len(array1))[:,np.newaxis],np.zeros(len(array1))[:,np.newaxis]])
    liste2 = np.arange(len(array2))[:,np.newaxis]*np.hstack([np.ones(len(array2))[:,np.newaxis],np.zeros(len(array2))[:,np.newaxis]])
    liste1 = liste1.astype('int') ; liste2 = liste2.astype('int')
    
    if len(array1)>1:
        dmin = np.diff(np.sort(array1)).min()
    else:
        dmin=0
    if len(array2)>1:
        dmin2 = np.diff(np.sort(array2)).min()
    else:
        dmin2=0
    array1_r = array1 + 0.001*dmin*np.random.randn(len(array1))
    array2_r = array2 + 0.001*dmin2*np.random.randn(len(array2))

    m = array2_r-array1_r[:,np.newaxis]
    m_line = np.ones(len(array2_r))*np.arange(len(array1_r))[:,np.newaxis]
    m_col = np.arange(len(array2_r))*np.ones(len(array1_r))[:,np.newaxis]
    
    
    save = []
    
    for j in range(np.min([len(array1_r),len(array2_r)])):
        line,col = np.where(m==np.nanmin(abs(m)))
        if len(line):
            line = line[0]
            col = col[0]
            save.append([m_line[line][col], m_col[line][col], array1_r[line],  array2_r[col], m[line][col]])
            
            m = np.delete(m,line,axis=0)
            m = np.delete(m,col,axis=1)
    
            m_col = np.delete(m_col,line,axis=0)
            m_col = np.delete(m_col,col,axis=1)    
    
            m_line = np.delete(m_line,line,axis=0)
            m_line = np.delete(m_line,col,axis=1)    
        else:
            break
    
    save = np.array(save)
    
    return save     
    
def round_down_to(array, rounding=0.5, origin=0.0, maximum=None, extrapolate=False, border='both'):
    
    if border=='both':
        epsilon=0
    elif border=='left':
        epsilon=-1e-12
    elif border=='right':
        epsilon=1e-12

    new = (array-origin+epsilon)//rounding 
    if not extrapolate:
        new[new<0] = np.nan
        if maximum is not None:
            new[array>maximum] = np.nan
    new = new + 1
    return new

def ndim_binning_fast(
    array = 2*np.random.randn(2,5000), 
    bins = [np.linspace(-2,2,5),np.linspace(-2,2,2)]
    ):

    # Digitize each dimension
    indices = np.vstack([
        np.digitize(vec, b)
        for vec, b in zip(array, bins)
    ])

    # Encode multidimensional bin indices into a single integer
    dims = [len(b) + 1 for b in bins]
    code = np.ravel_multi_index(indices, dims)

    # Compress to consecutive labels
    _, final_index = np.unique(code, return_inverse=True)

    return final_index

def ndim_binning(
    array = 2*np.random.randn(2,5000), 
    bins = [np.linspace(-2,2,5),np.linspace(-2,2,2)], 
    border = 'both',
    method='mean',
    verbose=True,
    independent_var=None,
    Plot = False
    ):
    """ Compute index for binning with evenly spaced bins 
    Examples : 
    1D : ndim_binning(array = 2*np.random.randn(1,5000), bins = [np.arange(-2,2.1,1)], Plot = True)
    2D : ndim_binning(array = 2*np.random.randn(2,5000), bins = [np.arange(-2,2.1,1),np.arange(-2,2.1,2)], Plot = True)
    3D : ndim_binning(array = 2*np.random.randn(3,5000), bins = [np.arange(-2,2.1,1),np.arange(-2,2.1,2),np.arange(-2,2.1,2)], Plot = True)
    """
    dim = np.shape(array)[0]
    if dim==len(bins):
        factor = np.cumprod(np.array([1]+[len(b)-1 for b in bins]))

        db = [np.round(np.unique(np.diff(b))[0],6) for b in bins] #round to avoid 1/10 numerical error
        b0 = [b[0] for b in bins]
        b1 = [b[-1] for b in bins]

        index = np.array([round_down_to(a,rounding=r, origin=o, maximum=m, extrapolate=False, border=border) for a,r,o,m in zip(array,db,b0,b1)])
        index -= 1
        index_bin = np.sum(index*factor[0:dim,np.newaxis],axis=0)+1
        total_nb_bins = int(np.nanmax(index_bin))
        index_bin_no_nan = np.unique(index_bin)
        index_bin_no_nan = index_bin_no_nan[index_bin_no_nan==index_bin_no_nan]
        if verbose:
            print('\n [INFO] Nb groups = %.0f'%(total_nb_bins))
            print('\n [INFO] Nb groups populated = %.0f'%(len(index_bin_no_nan)))
            print('\n [INFO] Nb elements with a group = %.0f'%(np.sum(~np.isnan(index_bin))))

        if total_nb_bins>(np.product([len(i)-1 for i in bins])):
            print('\n [WARNING] Error in the binning, number of groups larger than grid size')

        if Plot&(dim==1):
            plt.scatter(array[0],np.ones(len(array[0])),color='k',alpha=0.2)
            plt.scatter(array[0],np.ones(len(array[0])),c=index_bin,cmap='tab20')
        if Plot&(dim==2):
            plt.figure(figsize=(12,10))
            minx = np.nanmin(array[0]) ; maxx = np.nanmax(array[0])
            miny = np.nanmin(array[1]) ; maxy = np.nanmax(array[1])
            plt.plot(np.array([[minx]*len(bins[1]),[maxx]*len(bins[1])]), np.array([bins[1],bins[1]]),color='k',ls='-.',alpha=0.4)
            plt.plot(np.array([bins[0],bins[0]]),np.array([[miny]*len(bins[0]),[maxy]*len(bins[0])]),color='k',ls='-.',alpha=0.4)
            plt.scatter(array[0],array[1],color='k',alpha=0.2)
            plt.scatter(array[0],array[1],c=index_bin,cmap='tab20') ; plt.colorbar()
            plt.xlim(minx,maxx)
            plt.ylim(miny,maxy)
        if Plot&(dim==3):
            fig = plt.figure(figsize=(6,6))
            ax = Axes3D(fig)
            ax.scatter(array[0],array[1],array[2],color='k',alpha=0.1)
            ax.scatter(array[0],array[1],array[2],c=index_bin,cmap='tab20')

        binned_values = []
        if independent_var is not None:
            binned_indep = []

        for g in np.unique(index_bin[~np.isnan(index_bin)]):
            if method=='mean':
                binned_values.append([np.mean(a[index_bin==g]) for a in array])
                if independent_var is not None:
                    binned_indep.append([np.mean(independent_var[index_bin==g])])
            else:
                binned_values.append([np.median(a[index_bin==g]) for a in array])
                if independent_var is not None:
                    binned_indep.append([np.median(independent_var[index_bin==g])])
            binned_values[-1] = binned_values[-1]+[g]

        binned_values = np.array(binned_values)
        if independent_var is not None:
            binned_index = np.array([(bv/d).astype('int') for bv,d in zip(binned_values.T,db)]).T
            binned_index = binned_index - np.min(binned_index,axis=0)
            binned_indep = np.array(binned_indep)
            binned_values = np.hstack([binned_values,binned_indep,binned_index])

        
        return index_bin, binned_values, total_nb_bins
    else:
        print('Binning shape (%.0f) not the same size that the matrix (%.0f)'%(len(bins),len(array)))
        return None, None, None

def ndim_grid_map(output_ndim):
    ndim = int((len(output_ndim[1].T)-1)/2)
    matrix = np.nan*np.zeros(tuple([int(np.max(output_ndim[1][:,-n])+1) for n in range(1,1+ndim)]))
    for l in output_ndim[1][:,-ndim-1:]:
        matrix[tuple(l[1:].astype('int'))] = l[0]
    matrix = matrix.T
    return matrix
    
def match_nearest(array1, array2,fast=True,max_dist=None,random=True):
    """return a table [idx1,idx2,num1,num2,distance] matching the closest element from two arrays. Remark : algorithm very slow by conception if the arrays are too large."""
    if type(array1)!=np.ndarray:
        array1 = np.array(array1)
    if type(array2)!=np.ndarray:
        array2 = np.array(array2)    
    if not (np.product(~np.isnan(array1))*np.product(~np.isnan(array2))):
        print('there is a nan value in your list, remove it first to be sure of the algorithme reliability')
    index1 = np.arange(len(array1))[~np.isnan(array1)] ; index2 = np.arange(len(array2))[~np.isnan(array2)]  
    array1 = array1[~np.isnan(array1)] ;  array2 = array2[~np.isnan(array2)]
    liste1 = np.arange(len(array1))[:,np.newaxis]*np.hstack([np.ones(len(array1))[:,np.newaxis],np.zeros(len(array1))[:,np.newaxis]])
    liste2 = np.arange(len(array2))[:,np.newaxis]*np.hstack([np.ones(len(array2))[:,np.newaxis],np.zeros(len(array2))[:,np.newaxis]])
    liste1 = liste1.astype('int') ; liste2 = liste2.astype('int')
    
    if fast:
        #ensure that the probability for two close value to be the same is null
        if len(array1)>1:
            dmin = np.diff(np.sort(array1)).min()
        else:
            dmin=0
        if len(array2)>1:
            dmin2 = np.diff(np.sort(array2)).min()
        else:
            dmin2=0
        array1_r = array1 + int(random)*0.001*dmin*np.random.randn(len(array1))
        array2_r = array2 + int(random)*0.001*dmin2*np.random.randn(len(array2))
        #match nearest
        m = abs(array2_r-array1_r[:,np.newaxis])
        arg1 = np.argmin(m,axis=0)
        arg2 = np.argmin(m,axis=1)
        mask = (np.arange(len(arg1)) == arg2[arg1])
        liste_idx1 = arg1[mask]
        liste_idx2 = arg2[arg1[mask]]
        array1_k = array1[liste_idx1]
        array2_k = array2[liste_idx2]

        liste_idx1 = index1[liste_idx1]
        liste_idx2 = index2[liste_idx2] 
        
        mat = np.hstack([liste_idx1[:,np.newaxis],liste_idx2[:,np.newaxis],
                          array1_k[:,np.newaxis],array2_k[:,np.newaxis],(array1_k-array2_k)[:,np.newaxis]]) 
        
        if max_dist is not None:
           mat = mat[(abs(mat[:,-1])<max_dist)]
        
        return mat
             
    else:
        for num,j in enumerate(array1):
            liste1[num,1] = int(find_nearest(array2,j)[0])
        for num,j in enumerate(array2):
            liste2[num,1] = int(find_nearest(array1,j)[0])
            
        save = liste2[:,0].copy()
        liste2[:,0] = liste2[:,1].copy()
        liste2[:,1] = save.copy() 
        
        liste1 = np.vstack([liste1,liste2])
        liste = []
        for j in np.unique(liste1,axis=0):
            if np.sum(np.product(liste1 == j.astype(tuple),axis=1))==2:
                liste.append(j)
        liste = np.array(liste)
        distance = []
        for j in liste[:,0]:
            distance.append(find_nearest(array2,array1[j],dist_abs=False)[2])
        
        liste_idx1 = index1[liste[:,0]]
        liste_idx2 = index2[liste[:,1]] 
        
        mat = np.hstack([liste_idx1[:,np.newaxis],liste_idx2[:,np.newaxis],array1[liste[:,0],np.newaxis],array2[liste[:,1],np.newaxis],np.array(distance)[:,np.newaxis]])
        
        if max_dist is not None:
            mat = mat[(abs(mat[:,-1])<max_dist)]
        
        return mat
  
def match_nearest_ndim(array1, array2, max_dist=None, znorm=False):
    """return a table [idx1,idx2,num1,num2,distance] matching the closest element from two arrays. Remark : algorithm very slow by conception if the arrays are too large."""
    
    if type(array1)!=np.ndarray:
        array1 = np.array(array1)
    if type(array2)!=np.ndarray:
        array2 = np.array(array2)    
    if not (np.product(~np.isnan(array1))*np.product(~np.isnan(array2))):
        print('there is a nan value in your list, remove it first to be sure of the algorithme reliability')
    
    if len(np.shape(array1))<2:
        array1 = array1[:,np.newaxis].T

    if len(np.shape(array2))<2:
        array2 = array2[:,np.newaxis].T

    len1 = len(array1.T)
    len2 = len(array2.T)
    
    mask_na1 = (1-np.sum(np.isnan(array1),axis=0)).astype('bool')
    mask_na2 = (1-np.sum(np.isnan(array2),axis=0)).astype('bool')
    
    index1 = np.arange(len1)[mask_na1] ; index2 = np.arange(len2)[mask_na2]  
    array1 = array1[:,mask_na1] ;  array2 = array2[:,mask_na2]
    liste1 = np.arange(len1)[:,np.newaxis]*np.hstack([np.ones(len1)[:,np.newaxis],np.zeros(len1)[:,np.newaxis]])
    liste2 = np.arange(len2)[:,np.newaxis]*np.hstack([np.ones(len2)[:,np.newaxis],np.zeros(len2)[:,np.newaxis]])
    liste1 = liste1.astype('int') ; liste2 = liste2.astype('int')
    
    if znorm:
        med_vec = np.median(np.hstack([array1,array2]),axis=1)[:,np.newaxis]
        mad_vec = mad(np.hstack([array1,array2]),axis=1)[:,np.newaxis]
    else:
        med_vec = np.zeros(len(array1)).astype(type(array1[0]))[:,np.newaxis]
        mad_vec = np.ones(len(array1)).astype(type(array1[0]))[:,np.newaxis]
        
    array1 = array1 - med_vec
    array2 = array2 - med_vec
    
    array1/= mad_vec
    array2/= mad_vec
    
    #ensure that the probability for two close value to be the same is null
    if len(array1.T)>1:
        dmin = np.min(np.diff(np.sort(array1,axis=-1),axis=-1),axis=-1)
    else:
        dmin = np.zeros(len(array1))
    if len(array2.T)>1:
        dmin2 = np.min(np.diff(np.sort(array2,axis=-1),axis=-1),axis=-1)
    else:
        dmin2 = np.zeros(len(array2))
        
    array1_r = array1 + 0.001*np.random.randn(len(array1.T))*dmin[:,np.newaxis]
    array2_r = array2 + 0.001*np.random.randn(len(array2.T))*dmin2[:,np.newaxis]
    #match nearest
    m = np.sum([abs(array2_r[j]-array1_r[j][:,np.newaxis]) for j in np.arange(len(array1_r))],axis=0)
    arg1 = np.argmin(m,axis=0)
    arg2 = np.argmin(m,axis=1)
    mask = (np.arange(len(arg1)) == arg2[arg1])
    liste_idx1 = arg1[mask]
    liste_idx2 = arg2[arg1[mask]]
    array1_k = array1[:,liste_idx1]
    array2_k = array2[:,liste_idx2]
    
    array1_k *= mad_vec
    array2_k *= mad_vec

    array1_k += med_vec
    array2_k += med_vec    

    liste_idx1 = index1[liste_idx1]
    liste_idx2 = index2[liste_idx2]    
 
    mat = np.hstack([liste_idx1[:,np.newaxis],liste_idx2[:,np.newaxis],
                      array1_k.T,array2_k.T,(array1_k-array2_k).T]) 
    
    if max_dist is not None:
       mat = mat[(abs(mat[:,-1])<max_dist)]
    
    return mat  
  
def map_rnr(array, val_max=None, n=2):
    """val_max must be strictly larger than all number in the array, n smaller than 10 """ 
    if type(array)!=np.ndarray:
        array = np.hstack([array])
    
    if val_max is not None:
        if sum(array>val_max):
            print('The array cannot be higher than %.s'%(str(val_max)))
        
        #sort = np.argsort(abs(array))[::-1]
        #array = array[sort]
        array = (array/val_max).astype('str')
        min_len = np.max([len(k.split('.')[-1]) for k in array])
        array = np.array([k.split('.')[-1] for k in array])
        array = np.array([k+'0'*(min_len-len(k)) for k in array])
        if len(array)<n:
            array = np.hstack([array,['0'*min_len]*(n-len(array))])
        
        new = ''
        for k in range(min_len):
            for l in range(len(array)):
                new+=array[l][k]
        
        concat = str(n)+str(val_max)+'.'+new
        
        return np.array([concat]).astype('float64')
    else:
        decoded = []
        for i in range(len(array)):
            string = str(array[i])
            code, num = string.split('.')
            n = int(code[0])
            val_max = np.float64(code[1:])
            vec = []
            for k in range(n):
                vec.append('0.'+num[k::n])
            vec = np.array(vec).astype('float')
            vec *= val_max
            #vec = np.sort(vec)
            decoded.append(vec)
        decoded = np.array(decoded)
        return decoded
    

        

def In_sigma(array, value):
    if (value<np.percentile(array, 84))&(value>np.percentile(array, 16)):
        return 1
    if (value<np.percentile(array, 97.5))&(value>np.percentile(array, 2.5)):
        return 2
    if (value<np.percentile(array, 99.5))&(value>np.percentile(array, 0.5)):
        return 3
    else:
        return 99 
#

def weighted_sigma(data, weights, Bessel=True):
    std=[]
    if np.ndim(weights) == 1:
        weights = np.reshape(weights, (len(weights), 1))
    if np.ndim(data) == 1:
        data = np.reshape(data, (len(data), 1))    
    for j in range(np.shape(weights)[1]):
        nonzeros = len(np.where(weights[:, j]!=0)[0])
        if Bessel ==True:
            coeff = (nonzeros-1)/nonzeros
        else : 
            coeff = 1
        denominateur = coeff*np.sum(weights[:, j])
        weighted_average =  np.average(data, axis=0, weights=weights)
        nominateur = np.sum(weights[:, j] * (data[:, j] - weighted_average[j])**2)
        std.append(np.sqrt(nominateur/denominateur))
    return np.array(std)

def weighted_moments(data,weights):
    
    N2 = np.sum(weights>0)
    N = np.sum(~np.isnan(weights))
    
    mean_w = np.nansum(weights*data)/np.nansum(weights)
    std_w = np.sqrt(np.nansum(weights*(data-mean_w)**2)/(np.nansum(weights)*(N2-1)/N2))

    return mean_w,std_w
#

def planck_function(wave,Teff):
    y = 2*myv.h_planck*myv.c_lum/wave**5*(np.exp(myv.h_planck*myv.c_lum/(myv.k_boltz*Teff*wave*1e-10))-1)**-1
    return y


def black_body_ratio(T0,teff,wave):
    if type(teff)==np.ndarray:
        planck_factor = (np.exp(myv.h_planck*myv.c_lum/(myv.k_boltz*T0*wave*1e-10))-1)/(np.exp(myv.h_planck*myv.c_lum/(myv.k_boltz*teff[:,np.newaxis]*wave*1e-10))-1)
    else:
        planck_factor = (np.exp(myv.h_planck*myv.c_lum/(myv.k_boltz*T0*wave*1e-10))-1)/(np.exp(myv.h_planck*myv.c_lum/(myv.k_boltz*teff*wave*1e-10))-1)
    return planck_factor

def plot_diff_contrast(T0,T2=None):
    if T2 is None:
        teff = np.arange(3000,7001,250)
    else:
        teff = np.array([T2])
    wave = np.arange(3800,6800,1)
    planck_factor = black_body_ratio(T0,teff,wave)
    
    for c in np.arange(len(teff)):
        plt.plot(wave,planck_factor[c],label='%.0f'%(teff[c]))
    plt.legend()

    
def compute_CCF(l, spe, mask_ll, mask_W, RV_table, bin_width, normalize, excluded_ll, excluded_range, instrument='HARPS',rescale=0):

   """
   Compute the Cross Correlation Function for a given set of radial velocities and an 'observed spectrum'.

   The CCF is computed with an arbitrary binary mask rather than with a complete theoretical model. This apporach allows to build an
   average profile of the lines naturally because of the binarity of the mask (RV_table, CCF). It is average, because for each fixed
   RV you sum on all the lines in the line list.
   In the other approach (a la Snellen), the interpretation of the shape of (RV_table, CCF) is more complicated since it depends on 
   the shape of the lines in the models we use for the cross-correlation.
   """

   # l, spe: spe(l) is the observed spectrum at wavelength l;
   # mask_ll: the line list (wavelength);
   # mask_W: weight of the single line (Pepe+, 2002). In transmission spectroscopy this is delicate, and thus set to 1 for every line.
   # RV_table: the table of radial velocities of the star behind the planet. Corresponds to a shift in the mask. Max CCF = true RV (theoretically)
   #           for HARPS, use -20/+20 km/sec in the planetary rest frame.
   # bin_width: the width of the mask bin in radial velocity space (= 1 pixel HARPS; too big: bending lines you lose information; too small: ????)
   #            Rs = 115000; dv_FWHM = c/Rs ~ 2.607 km/sec; dv_pix = dv_FWHM/sampling = 2.607/3.4 km/sec = 0.76673 km/sec
   # normalize: just for telluric correction. 1 = True
   # excluded_ll: used to exclude specific contaminating wavelengths; e.g. O2
   # excluded_range: same as before but with a range in the wavelength space
   #                 NOT SURE ABOUT THIS. From the code, it seems that a line in the 'excluded_ll' is rejected only if it falls inside this region.
   #                 I guess you may want to exclude the lines for a certain element only in certain regions of the spectrum, while you may want to
   #                 include them in others.
   # instrument: only important for HARPS, that has a gap between the CCDs
   # rescale: ????

   # This is just the spacing between the wavelengths, and a nice way to that by the way.
   dl = l[1:]-l[:-1]
   dl = np.concatenate((dl,np.array([dl[-1]])))

   # Centers of the wavelength bins (there is a reason for this, I don't remember which).
   l2 = l-dl/2.

   # CCF contains the CCF for each radial velocity (thus has the size of RV_table)
   CCF = np.zeros(len(RV_table),'d')
   rejected = 0

   # Cycle on the line list
   for j in range(len(mask_ll)):
       dCCF = np.zeros(len(RV_table),'d')
           # Jump the gap between the CCDs if the data comes from HARPS
       if (instrument == 'HARPS') & (mask_ll[j] > 5299.) & (mask_ll[j] < 5342.):
           continue
           # 2.99792458e5 = c in km/sec
           # Exclude polluters.
       #if abs(excluded_ll-mask_ll[j]).min() < (mask_ll[j]*excluded_range/2.99792458e5):
       if np.min(abs(excluded_ll-mask_ll[j])) < (mask_ll[j]*excluded_range/2.99792458e5):

           rejected = rejected+1
           continue
       # Compute the width of the mask in the wavelength space.
       # lambda/delta_lambda = c/delta_v ---> delta_lambda = lambda * delta_v /c
       mask_width = mask_ll[j]*bin_width/2.99792458e5
           # For each line in the line list, cycle on the RVs and compute the contribution to the CCF.
       for k in range(len(RV_table)):
           # The planet moves with respect to the star. It absorbs in its rest frame, thus it is the 'observer' in this case -> Doppler formula with the plus.
           # Check: positive velocity is away from the star; negative is towards the star. In fact:
           # When the planet moves towards th star, RV < 0, thus the wavelength at which is absorbs is bluer than the original.
           lstart = mask_ll[j]*(1.+RV_table[k]/2.99792458e5)-mask_width/2.
           lstop  = mask_ll[j]*(1.+RV_table[k]/2.99792458e5)+mask_width/2.

               # index1 is the index of the element in l2 such that if I insert lstart on its left the order is preserved. Thus, it is the index of the first wavelength
               # bin contained in the mask.
               # index2 is the index of the first wavelength bin not completely covered by the mask.
           index1 = np.searchsorted(l2,lstart)
           index2 = np.searchsorted(l2,lstop)

               # First term: all the bins completely contained in the mask. Second term: I have to add a piece of bin on the left of index1 which has been excluded in the
               # first term. Third term: the last bin contributes to the CCF only partially, remove the excess.
           dCCF[k] = sum(spe[index1:index2]) + spe[index1-1]*(l2[index1]-lstart)/dl[index1-1] - spe[index2-1]*(l2[index2]-lstop)/dl[index2-1]

       if normalize == 1:
           index = len(RV_table)/5
#               slope = (dCCF[-index:].mean()-dCCF[:index].mean())/(RV_table[-index:].mean()-RV_table[:index].mean())
#               c = dCCF[:index].mean() + slope*(RV_table-RV_table[:index].mean())
           c = np.concatenate((dCCF[:index],dCCF[-index:])).mean()
           if (dCCF.min() <= 0.) | (c <= 0.): continue
           dCCF = np.log(dCCF/c)
       if rescale == 1:
           index = np.searchsorted(l,mask_ll[j])
           dCCF  = dCCF*dl[index]/mask_width

       # Sum the weighted contribution of each line to the CCF.
       CCF = CCF + mask_W[j]*dCCF
   if excluded_range > 0.:
       print('Rejected %i/%i lines in excluded wavelength range'%(rejected,len(mask_ll)))        
   if rescale==1:
       CCF = CCF/len(mask_ll)
   return CCF




def ccf2(wave,spec1,wave2,spec2,rv_max=30):
    "CCF for a equidistant grid in log wavelength spec1 = spectrum, spec2 =  binary mask"   
    dwave = wave2[1]-wave2[0]
    dv = (10**(dwave)-1)*299.792e6/1000
    
    shift = np.arange(0,rv_max,dv)
    all_rv = np.hstack([-shift[::-1][:-1] ,shift])
    all_shift = np.hstack([-np.arange(len(shift))[::-1][:-1] ,np.arange(len(shift))])
    
    convolution = []
    for j in tqdm(all_shift):
        new_spec = interp1d(wave2,np.roll(spec2,j), kind='linear', bounds_error=False, fill_value='extrapolate')(wave)
        convolution.append(np.sum(new_spec*spec1))
    return all_rv, np.array(convolution)

def display_line(dataframe,wave,kw='wave'):
    idx = find_nearest(np.array(dataframe[kw]),wave)[0]
    return dataframe.index[idx]

def flux_norm_std(flux, flux_std, continuum, continuum_std):
    flux_norm = flux/continuum
    flux_norm_std = np.sqrt((flux_std/continuum)**2+(flux*continuum_std/continuum**2)**2)
    mask = flux_norm_std>flux_norm
    mask_null = (flux_norm==0)
    flux_norm_std[(mask)&(~mask_null)] = abs(flux_norm[(mask)&(~mask_null)]) #impossible to get larger error than the point value
    return flux_norm, flux_norm_std 
    
    
def ccf_deprecated(wave, spec1, spec2, extended=1500, rv_range=45, oversampling=10, spec1_std=None):
    "CCF for a equidistant grid in log wavelength spec1 = spectrum, spec2 =  binary mask"   
    dwave = np.median(np.diff(wave))
    
    if spec1_std is None:
        spec1_std = np.zeros(np.shape(spec1))
    
    if len(np.shape(spec1))==1:
        spec1 = spec1[:,np.newaxis].T
    if len(np.shape(spec1_std))==1:
        spec1_std = spec1_std[:,np.newaxis].T
    #spec1 = np.hstack([np.ones(extended),spec1,np.ones(extended)])
    
    spec1 = np.hstack([np.ones((len(spec1),extended)),spec1,np.ones((len(spec1),extended))])
    spec2 = np.hstack([np.zeros(extended),spec2,np.zeros(extended)])
    spec1_std = np.hstack([np.zeros((len(spec1_std),extended)), spec1_std, np.zeros((len(spec1_std),extended))])
    wave = np.hstack([np.arange(-extended*dwave+wave.min(),wave.min(),dwave),wave,np.arange(wave.max()+dwave,(extended+1)*dwave+wave.max(),dwave)])
    shift = np.linspace(0,dwave,oversampling+1)[:-1]
    shift_save = []
    sum_spec = np.nansum(spec2)
    convolution = []
    convolution_std = []
    
    rv_max = int(np.log10((rv_range/299.792e3)+1)/dwave)
    for j in tqdm(shift):
        new_spec = interp1d(wave+j,spec2,kind='cubic', bounds_error=False, fill_value='extrapolate')(wave)
        for k in np.arange(-rv_max,rv_max+1,1):
            new_spec2 = np.hstack([new_spec[-k:],new_spec[:-k]])
            convolution.append(np.nansum(new_spec2*spec1,axis=1)/sum_spec)
            convolution_std.append(np.sqrt(np.abs(np.nansum(new_spec2*spec1_std**2,axis=1)))/sum_spec)
            shift_save.append(j+k*dwave)
    shift_save = np.array(shift_save)
    sorting = np.argsort(shift_save)
    return (299.792e6*10**shift_save[sorting])-299.792e6, np.array(convolution)[sorting], np.array(convolution_std)[sorting]


def ccf(wave, spec1, spec2, extended=1500, rv_range=45, oversampling=3, spec1_std=None, method='cubic'):
    "CCF for a equidistant grid in log wavelength spec1 = spectrum, spec2 =  binary mask"   

    dwave = np.median(np.diff(wave))
        
    if len(np.shape(spec1))==1:
        spec1 = spec1[:,np.newaxis].T
    #spec1 = np.hstack([np.ones(extended),spec1,np.ones(extended)])
    
    spec1 = np.hstack([np.ones((len(spec1),extended)),spec1,np.ones((len(spec1),extended))])
    spec2 = np.hstack([np.zeros(extended),spec2,np.zeros(extended)])
    wave = np.hstack([np.arange(-extended*dwave+wave.min(),wave.min(),dwave),wave,np.arange(wave.max()+dwave,(extended+1)*dwave+wave.max(),dwave)])
    #shift = np.linspace(0, dwave, oversampling + 1)[:-1]
    shift = np.linspace(0, dwave, 2)[:-1] #oversample the product now

    shift_save = []
    sum_spec = np.nansum(spec2)
    convolution = []

    new_spec = np.array([interp1d(wave+j,spec2,kind='linear', bounds_error=False, fill_value='extrapolate')(wave) for j in shift])

    spec1[spec1!=spec1] = 0
    new_spec[new_spec!=new_spec] = 0

    rv_max = int(np.log10((rv_range/299.792e3)+1)/dwave)
    rv_shift = np.arange(-rv_max,rv_max+1,1)
    for k in tqdm(rv_shift):
        new_spec2 = np.hstack([new_spec[:,-k:],new_spec[:,:-k]])
        result = spec1 @ new_spec2.T
        result /= sum_spec
        convolution.append(result)
    convolution = np.hstack(np.array(convolution)).T

    shift_save = (shift[None, :] + rv_shift[:, None] * dwave).ravel()
    velocity = (299.792e6*10**shift_save)-299.792e6

    if oversampling!=1:
        vel_oversamp = np.arange(0,np.max(velocity)+0.001,np.diff(velocity)[0]/oversampling)
        vel_oversamp = np.array(list(-vel_oversamp[1:][::-1])+list(vel_oversamp))
        convolution = np.array([interp1d(velocity,conv,kind=method, bounds_error=False, fill_value='extrapolate')(vel_oversamp) for conv in convolution.T]).T
        velocity = vel_oversamp

    conv_std = np.zeros(np.shape(convolution))

    return velocity, convolution, conv_std

def gauss_vincent(x, cen, cen2, amp, amp2, offset, wid, wid2):
    return amp * np.exp(-0.5*(x-cen)**2 / (2*wid**2)) + amp2 * np.exp(-0.5*(x-cen2)**2 / (2*wid2**2)) + offset

def GND(x,cen,amp,offset,wid,beta):
    """Based on Heitzmann+21"""
    return amp*np.exp(-0.5*np.abs((x-cen)/wid)**(beta))+offset

def gaussian(x, cen, amp, offset, wid):
    """width the classical sigma (FWHM=2.355*sigma)"""
    return amp * np.exp(-(x-cen)**2 / (2*wid**2))+offset    

def gaussian2(x, cen, amp, offset, wid, cen2, amp2, offset2, wid2):
    g1 = gaussian(x, cen, amp, offset, wid)
    g2 = gaussian(x, cen2, amp2, offset2, wid2)
    return g1 + g2

def gaussian3(x, cen, amp, offset, wid, cen2, amp2, offset2, wid2, cen3, amp3, offset3, wid3):
    g1 = gaussian(x, cen, amp, offset, wid)
    g2 = gaussian(x, cen2, amp2, offset2, wid2)
    g3 = gaussian(x, cen3, amp3, offset3, wid3)
    return g1 + g2 + g3

def hinge_soft(x, slope, offset, slope2, x0, lamb):
    return offset + slope*x + (slope2-slope) * np.log(1+np.exp(lamb*(x-x0)))/lamb

def norm_abs_max(array):
    max_index = np.argmax(abs(array))
    return array/array[max_index]

def legendre_poly(x,degree):
    """x between -1 and 1 """

    v = []
    for deg in np.arange(degree+1):
        all_coeff = np.array(legendre(deg))
        all_power = np.array([x**d for d in np.arange(deg+1)[::-1]])
        v.append(np.dot(all_coeff[:,np.newaxis].T,all_power)[0])
    matrix = np.array(v)
    
    return matrix


def lorentzian(x, amp, cen, offset, wid):
    return amp*wid**2/((x-cen)**2+wid**2)+offset

def checking(array1, array2, tresh=0.05):
    """checking(array1,array2,tresh) check if the items in array1 are in array2 inside a treshold and return the corresponding mask"""
    check = []
    for item in array1:
        if find_nearest(array2, item)[2]<=tresh:
            check.append(True)
        else:
            check.append(False)
    return np.array(check) 
#
def substract_model(x, y, *par):
    if np.shape(par[0])==(): 
        a, b = par[0], par[1]
    else:
        a, b = par[0]
    model = a*x+b
    return y-model
#

def string_contained_in(array,string,inv=False,exclusion=[]):
    array = np.array(array)
    split = np.array([len(i.split(string))-1 for i in array])
    mask = split.astype('bool')
    if inv:
        mask = ~mask

    for exclu in exclusion:
        split = np.array([len(i.split(exclu))-1 for i in array])
        mask = mask&(~split.astype('bool'))

    return mask, array[mask]
    

def scatter(x,y,c,s=25,cmap='plasma'):
    plt.scatter(x,y,s=s,c=c,cmap=cmap,vmin=np.nanpercentile(c,16),vmax=np.nanpercentile(c,84))


def n_sigma_gaussian(dim,sigma=1.0,nb_point=1e8):
    a = np.random.randn(int(nb_point),dim)
    return np.sum(np.sqrt(np.sum(a**2,axis=1))<=1.0*sigma)/nb_point
    

def asym_outliers(vec,percentile=0.86):
    output = np.histogram(vec,bins=100)
    mode = np.argmax(output[0])
    cumu = np.cumsum(output[0])/(2*np.sum(output[0][:mode]))
    return output[1][find_nearest(cumu,percentile)[0][0]]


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
            if axis==0:        
                mask = (array >= inf)&(array <= sup)
            else:
                mask = (array.T >= inf)&(array.T <= sup)
                mask = mask.T
        if kind == 'sigma':
            sup = np.nanmean(array, axis=axis) + m * np.nanstd(array, axis=axis)
            inf = np.nanmean(array, axis=axis) - m * np.nanstd(array, axis=axis)
            mask = abs(array-np.nanmean(array, axis=axis)) <= m * np.nanstd(array, axis=axis)
        if kind =='mad':
            median = np.nanmedian(array, axis=axis)
            mad = np.nanmedian(abs(array-median), axis=axis)
            sup = median+m * mad * 1.48
            inf = median-m * mad * 1.48
            if axis==0:        
                mask = (array >= inf)&(array <= sup)
            else:
                mask = (array.T >= inf)&(array.T <= sup)
                mask = mask.T            
    else:
        mask = np.ones(len(array)).astype('bool')
    
    if Plot:
        plt.plot(array)
        plt.plot(np.arange(len(array))[mask],array[mask])

    if return_borders:
        return mask,  array[mask], sup, inf        
    else:
        return mask,  array[mask]


def cross_ax(ls=':',color='k',alpha=0.5):
    plt.axhline(y=0,ls=ls,alpha=alpha,color=color)
    plt.axvline(x=0,ls=ls,alpha=alpha,color=color)

#
def fit_line(x, y):
    return stats.linregress(x, y)[0],  stats.linregress(x, y)[1]

def conv_void_air(wave):
    s2 = 1e4/wave
    n = 1 + 0.0000834254 + 0.02406147 / (130 - s2) + 0.00015998 / (38.9 - s2)
    return wave/n

def conv_air_void(wave):
    s2 = 1e4/wave
    n = 1 + 0.00008336624212083 + 0.02408926869968 / (130.1065924522 - s2) + 0.0001599740894897 / (38.92568793293 - s2)
    return wave*n

#
def slippery_filter(x, y, box=20, sigma=False):
    """Slippery median to filter a signal (flattening). slippery(x, y, box=size, sigma=val)."""
    grille = range(box, len(y)-box)
    slippery = np.array([np.median(y[j-box:j+box]) for j in grille])
    if sigma!=False:
        enveloppe = np.array([np.std(y[j-box:j+box])*sigma for j in grille])
        return x[grille],  slippery, enveloppe
    else :
        return x[grille], slippery
           
def gaus(x,x0,sigma,norm=False):
    if not norm:
        return np.sqrt(2.0*np.pi*sigma**2)*np.exp(-(x-x0)**2/(2*sigma**2))
    if norm:
        return np.sqrt(2.0*np.pi*sigma**2)*np.exp(-(x-x0)**2/(2*sigma**2))/np.max(np.sqrt(2.0*np.pi*sigma**2)*np.exp(-(x-x0)**2/(2*sigma**2)))

def rand_unif(mini,maxi):
    return np.random.rand(1)*(maxi-mini)+mini

def gen_gaus(grid,number,xmin,xmax,sig_min,sig_max,amp_min,amp_max):
    synthetic = np.ones(len(grid))
    for j in range(number):
        synthetic*= (1-rand_unif(amp_min,amp_max)*gaus(grid,rand_unif(xmin,xmax),rand_unif(sig_min,sig_max),norm=True))
    return synthetic
   

def life_window(time,
        lifetime = np.array([70]),
        t_center = np.array([500]),
        t_grow = np.array([2])):
    k = np.pi**2/(3*t_grow)
    time2 = time-(t_center+lifetime/2)[:,np.newaxis]
    time2 = -abs(time2)+(t_center+lifetime/2)[:,np.newaxis]
    window =  (1+np.exp(-k[:,np.newaxis]*(time2-t_center[:,np.newaxis])))**-1
    return window

def ratio_line(l1, l2, grid, spectrei, continuum, window=3):
    """index  of the  grid element ofline  1,2 plus the  grid the spectrumand the continuum"""
    
    subgrid1 = grid[l1-window:l1+window+1] ; subgrid2 = grid[l2-window:l2+window+1] 
    subspectre1 = spectrei[l1-window:l1+window+1] ; subspectre2 = spectrei[l2-window:l2+window+1] 
    subcont1 = continuum[l1-window:l1+window+1] ; subcont2 = continuum[l2-window:l2+window+1] 
    
    coeff = np.polyfit(subgrid1-np.mean(subgrid1),subspectre1/subcont1,2)
    coeff2 = np.polyfit(subgrid2-np.mean(subgrid2),subspectre2/subcont2,2)
    d1 = 1-np.polyval(coeff,-coeff[1]*0.5/coeff[0])
    d2 = 1-np.polyval(coeff2,-coeff2[1]*0.5/coeff2[0])
    
    mini1 = np.argmin(subspectre1)
    mini2 = np.argmin(subspectre2)
    
    std_d1 = np.sqrt(subspectre1[mini1]*(1+(subspectre1[mini1]/subcont1[mini1])**2))/subcont1[mini1]
    std_d2 = np.sqrt(subspectre2[mini2]*(1+(subspectre2[mini2]/subcont2[mini2])**2))/subcont2[mini2]
    
    l3,l4 = np.min([l1,l2]),np.max([l1,l2])
    std_cont = 1/np.sqrt(np.percentile(spectrei[l3-8*window:l4+8*window],95)) 
    
    return d1, d2, std_d1, std_d2, d1/d2, std_cont*np.sqrt(2+(1./(1-d1))**2+(1./(1-d2))**2), np.sqrt((std_d1/d2)**2+(std_d2*d1/d2**2)**2)



def broadGaussFast(x, y, sigma, edgeHandling=None, maxsig=None):
    dxs = x[1:] - x[0:-1]
    if maxsig is None:
        lx = len(x)
    else:
        lx = int(((sigma * maxsig) / dxs[0]) * 2.0) + 1
    nx = (np.arange(lx, dtype=int) - sum(divmod(lx, 2)) + 1) * dxs[0]
    e = gaus(nx,0,sigma)
    e /= np.sum(e)
    if edgeHandling == "firstlast":
        nf = len(y)
        y = np.concatenate((np.ones(nf) * y[0], y, np.ones(nf) * y[-1]))
        result = np.convolve(y, e, mode="same")[nf:-nf]
    elif edgeHandling is None:
        result = np.convolve(y, e, mode="same")
    return result

def instrBroadGaussFast(wvl, flux, resolution, edgeHandling=None, fullout=False, maxsig=None):
    meanWvl = np.mean(wvl)
    fwhm = 1.0 / float(resolution) * meanWvl
    sigma = fwhm / (2.0 * np.sqrt(2. * np.log(2.)))

    result = broadGaussFast(
        wvl, flux, sigma, edgeHandling=edgeHandling, maxsig=maxsig)

    if not fullout:
        return result
    else:
        return (result, fwhm)    


def label_int(vec):
    new_vec = np.zeros(len(vec)).astype('int')
    for k,n in enumerate(np.unique(vec)):
        new_vec[np.where(vec==n)[0]] = k
    return new_vec.astype('int')

## Useful tools ##

def clip_vector(vectors,lower=None,upper=None):
    if lower is not None:
        mask1 = (vectors>lower)
    else:
        mask1 = np.ones(len(vectors)).astype('bool')
    if upper is not None:
        mask2 = (vectors<upper)
    else:
        mask2 = np.ones(len(vectors)).astype('bool')
    mask = mask1&mask2
    return mask
    

def savefits(data1,data2,modele,name):
    new_hdul = fits.HDUList()
    new_hdul.append(fits.PrimaryHDU(header=modele[0].header))
    new_hdul.append(fits.ImageHDU(data1, header=modele[1].header, name=modele[1].name))
    new_hdul.append(fits.ImageHDU(data2, header=modele[2].header, name=modele[2].name))
    new_hdul.writeto(name, clobber=True)

def auto_axis(vec,axis='y',m=3):
    iq = IQ(vec)
    q1 = np.nanpercentile(vec,25)
    q3 = np.nanpercentile(vec,75)
    ax = plt.gca()
    if axis=='y':
        val1 = [ax.get_ylim()[0],q1-m*iq][q1-m*iq>ax.get_ylim()[0]]
        val2 = [ax.get_ylim()[1],q3+m*iq][q3+m*iq<ax.get_ylim()[1]]
        plt.ylim(val1,val2)
    else:
        val1 = [ax.get_xlim()[0],q1-m*iq][q1-m*iq>ax.get_xlim()[0]]
        val2 = [ax.get_xlim()[1],q3+m*iq][q3+m*iq<ax.get_xlim()[1]]
        plt.xlim(val1,val2)
    
def axis_lim(vec,axis='y',scale=0.05):
    mini = np.nanmin(vec)
    maxi = np.nanmax(vec)
    length = maxi - mini
    if axis=='y':
        plt.ylim(mini-scale*length, maxi+scale*length)
    else:
        plt.xlim(mini-scale*length, maxi+scale*length)


def sphinx(sentence,rep=None,s2=''):
    answer='-99.9'
    print(' ______________ \n\n --- SPHINX --- \n\n TTTTTTTTTTTTTT \n\n Question : '+sentence+'\n\n [Deafening silence ...] \n\n ______________ \n\n --- OEDIPE --- \n\n XXXXXXXXXXXXXX \n ')
    if rep != None:
        while answer not in rep:
            answer = input('Answer : '+s2)
    else:
        answer = input('Answer : '+s2)
    return answer
    
def savetxt(pathname, data, header, *format):
    """savetxt(pathname, data, header(as a string), format(as a list))"""
    underscore = ''
    for num, char in enumerate(header):
        if char != ' ':
            underscore+='_'
        else :
            underscore+=char
    
    header = header + '\n' + underscore +'\n'
    if format==():
        np.savetxt(pathname, data, header = header, delimiter = ' | ')
    elif (len(format)==1)&(format[0]=="%s"):
        np.savetxt(pathname, data, header = header, fmt = "%s", delimiter = ' | ')
    else :
        np.savetxt(pathname, data, header = header, fmt =format[0], delimiter = ' | ')



def dataframe_intersection(dataframes, by):
    set_index = [d.set_index(by) for d in dataframes]
    index_intersection = reduce(pd.Index.intersection, [d.index for d in set_index])
    intersected = [df.loc[index_intersection].reset_index() for df in set_index]
    return intersected

## console interactions ##
    
def launch_os(code):
    print(Fore.GREEN + '\n [CODE LINE] '+code+Fore.RESET)
    os.system(code)

def print_pourcent(value, total):
    pourcentage=value*100/total
    return print(np.str(value)+'/'+np.str(total)+' ['+np.str(int(pourcentage))+' %]',  end ='\r')
#

def mytqdm(array): #because of issue on lesta with tqdm
    return array

def print_warning():
    return print('\n ------ LOOK AT THERE ! ------- \n')

def print_box(sentence):
    print('\n')
    print('L'*len(sentence))
    print(sentence)
    print('T'*len(sentence))
    print('\n')

#

def hist(x,bins=None,color='C0',alpha=0.5,cumulative=False,label=None):
    plt.hist(x,bins=bins,color=color,alpha=alpha,cumulative=cumulative,label=label)
    plt.hist(x,bins=bins,color=color,histtype='step',cumulative=cumulative)


def blockPrint():
    """Disable the ability for the console to print something. Don't forget to restore it with the enablePrint function below."""
    sys.stdout = open(os.devnull, 'w')
#
def enablePrint():
#
    """Restore the ability for the terminal to print"""
    sys.stdout = sys.__stdout__

def writing_line(file, lenght=35):
    return file.write('\n'+'_'*30+'\n') 
    
## Useful mathematical functions ## 

#

def doppler_old(lamb,v):
    """Relativistic Doppler. Take (wavelength, velocity[m/s]) and return lambda observed and lambda source"""
    c= 299.792e6
    factor=np.sqrt((1+v/c)/(1-v/c))
    lambo=lamb*factor
    lambs=lamb*(factor**(-1))
    return lambo, lambs


def move_extract_dace(path):
    listOfFiles = [x[0] for x in os.walk(path)]
    for j in listOfFiles:
        os.system('mv '+j+'/*.fits '+path)
    
def plot_grid_binning(bins,color='k',alpha=0.4):
    if len(bins)==1:
        for b in bins:
            plt.axvline(x=b,color=color,alpha=alpha)
    else:
        x1 = np.min(bins[0]) 
        x2 = np.max(bins[0]) 
        y1 = np.min(bins[1]) 
        y2 = np.max(bins[1]) 
        for b in bins[0]:
            plt.plot([b,b],[y1,y2],color=color,alpha=alpha)
        for b in bins[1]:
            plt.plot([x1,x2],[b,b],color=color,alpha=alpha)


def plot_color_box(color='r',font='bold',lw=2):
    ax = plt.gca()
    for axis in ['top','bottom','left','right']:
        ax.spines[axis].set_linewidth(lw)
        ax.spines[axis].set_color(color)

    ax.tick_params(axis='x', which='both', colors=color)
    ax.tick_params(axis='y', which='both', colors=color)
    
    if font=='bold':
        for tick in ax.xaxis.get_major_ticks():
            tick.label1.set_fontweight('bold')

        for tick in ax.yaxis.get_major_ticks():
            tick.label1.set_fontweight('bold')   
            
def read_entry(dico,kw,default=0,kw_kw=None):
    try:
        if kw_kw is not None:
            value = dico[kw][kw_kw]
        else:
            value = dico[kw]
    except:
        value = default 
    return value

def doppler_r(lamb,v):
    """Relativistic Doppler. Take (wavelength, velocity in [m/s]) and return lambda observed and lambda source"""
    c= 299.792e6
    button=False
    factor=np.sqrt((1+v/c)/(1-v/c))
    if type(factor)!=np.ndarray:
        button=True
        factor=np.array([factor])
    lambo=lamb*factor[:,np.newaxis]
    lambs=lamb*(factor**(-1))[:,np.newaxis]
    if button:
        return lambo[0],lambs[0]
    else:
        return lambo, lambs
#

def produce_dace_simbad_table():
    with open("/Users/cretignier/Documents/Python/Material/HARPN.json") as f:
        data_harpn = json.load(f)
    with open("/Users/cretignier/Documents/Python/Material/HARPS.json") as f:
        data_harps = json.load(f)
        
    data_harps = data_harps['values']
    data_harpn = data_harpn['values']
    
    table = []
    
    for j in np.arange(len(data_harps)):
        for k in data_harps[j]['obj_id_catname']:
            table.append([k,data_harps[j]['obj_id_basename']])

    for j in np.arange(len(data_harpn)):
        for k in data_harpn[j]['obj_id_catname']:
            table.append([k,data_harpn[j]['obj_id_basename']])  
            
    table = np.array(table)
    
    pickle_dump(pd.DataFrame(table,columns=['dace','simbad']),open(root+'/Python/Material/Dace_to_simbad.p','wb'))    

def get_star_info_ramirez2013(starname):
    """Give a dace starname"""
    table = pd.read_pickle(root+'/Python/Material/Dace_to_simbad.p')
    tab_ram = pd.read_pickle(root+'/Python/Material/Atmos_ramirez_2013.p')

    names = table.loc[table['dace']==starname].values
    names = np.intersect1d(names,np.array(tab_ram['starname']))
    if len(names):
        info = tab_ram.loc[tab_ram['starname']==names[0]]
        return info 
    else:
        return None
        
def check_folding(jdb,modulo=365.25, nb_bins=20, Plot=False):
    
    jdb_mod = np.sort(jdb%modulo)
    dphi_loc = np.argsort(np.gradient(jdb_mod))[-2:]
    dphi=0
    if np.max(np.diff(jdb_mod))>(modulo/5):
        dphi = np.mean(jdb_mod[dphi_loc])
    jdb_mod = (jdb-dphi)%modulo #substract dphi by convention
    jdb_q = (jdb-dphi)//modulo
    jdb_q -= np.min(jdb_q)
    jdb_mod -= np.min(jdb_mod)
    jdb_mod /= np.max(jdb_mod)
    
    c_balanced=[]
    chuncks = np.array_split(np.argsort(jdb_mod),nb_bins)
    
    for i in np.arange(len(chuncks)):
        chunck = chuncks[i]
        c_balanced.append([len(jdb_q[chunck]),len(np.unique(jdb_q[chunck]))])
    c_balanced = np.array(c_balanced)

    c_equi=[]
    borders = np.linspace(0,1,nb_bins+1)
    chuncks = [np.arange(len(jdb_mod))[(jdb_mod>=i)&(jdb_mod<=j)] for i,j in zip(borders[0:-1],borders[1:])]
        
    for i in np.arange(len(chuncks)):
        chunck = chuncks[i]
        c_equi.append([len(jdb_q[chunck]),len(np.unique(jdb_q[chunck]))])
    c_equi = np.array(c_equi)  
        
    if Plot:
        plt.plot(c_equi[:,1],label='equi')
        plt.plot(c_balanced[:,1],label='balanced')
        plt.legend()
    
    criterion_equi = np.sum(c_equi[:,1]>1)>(nb_bins/2)
    criterion_balanced = np.sum(c_balanced[:,1]>1)>(nb_bins/2)
    
    return criterion_balanced, criterion_equi
    
    
def get_star_info_gray2006(starname):
    """Give a dace starname"""
    table = pd.read_pickle(root+'/Python/Material/Dace_to_simbad.p')
    tab_ram = pd.read_pickle(root+'/Python/Material/Atmos_gray_2006.p')

    names = table.loc[table['dace']==starname].values
    names = np.intersect1d(names,np.array(tab_ram['starname_hip']))
    if len(names):
        info = tab_ram.loc[tab_ram['starname_hip']==names[0]]
        return info 
    else:
        return None

def find_starname(starname,fast=False): # https://astronexus.com/hyg
    if starname!=starname:
        starname='UNKNOWN'
        fast=True

    if fast:
        table = table_star_small
    else:
        table = table_star

    entry = []
    if starname[0:2]=='HD':
        if (starname[-1]=='A')|(starname[-1]=='B')|(starname[-1]=='C')|(starname[-1]=='D'):
            entry = table.loc[table['hd']==float(starname[2:-1])]
        else:
            entry = table.loc[table['hd']==float(starname[2:])]
    elif starname[0:2]=='HR':
        entry = table.loc[table['hr']==float(starname[2:])]
    elif starname[0:3]=='HIP':
        if (starname[-1]=='A')|(starname[-1]=='B')|(starname[-1]=='C')|(starname[-1]=='D'):
            entry = table.loc[table['hip']==float(starname[3:-1].replace(' ','')  )]        
        else:
            entry = table.loc[table['hip']==float(starname[3:].replace(' ','')  )]
    elif starname[0:2]=='Gl':
        entry = table.loc[table['gl']=='Gl '+starname[2:]]
    elif starname[0:2]=='GJ':
        entry = table.loc[table['gl']=='GJ '+starname[2:]]
    elif starname[0:2]=='BD':
        entry = table.loc[table['bd']==starname]
    elif starname[0:2]=='CD':
        entry = table.loc[table['bd']==starname]
    elif starname[0:4]=='Gaia':
        entry = table.loc[table['gaia']==float(starname[9:])]
    
    names = [np.nan]*7
    if starname[0:2]=='HD':
        names[1] = starname.replace(' ','')
    if starname[0:3]=='HIP':
        names[2] = starname.replace(' ','')

    if len(entry):
        entry = entry[['hd','hip','gl','hr','gaia','spect']]
        names = ['ATHYG%.0f'%(entry.index[0])]
        for i,j,col in zip(np.array(entry)[0],['HD','HIP','','HR','',''],['hd','hip','gl','hr','gaia','spect']):
            if i==i:
                if (col=='gl')|(col=='spect'):
                    names.append(i.replace(' ',''))
                else:
                    names.append((j+'%.0f'%(i)).replace(' ',''))
            else:
                names.append(np.nan)
    return names

def find_starnames(starnames,fast=False):
    liste = []
    for s in tqdm(np.array(starnames)):
        liste.append([s]+find_starname(s,fast=fast))
    liste = np.array(liste)
    liste = pd.DataFrame(liste,columns=['input','name_ATHYG','name_hd','name_hip','name_gl','name_hr','name_gaia','sp'])
    for k in liste.keys():
        liste.loc[liste[k]=='nan',k] = np.nan
    return liste

def crossmatch_dace_simbad(starname,direction='simbad'):
    table = pd.read_pickle(root+'/Python/Material/Dace_to_simbad.p')
    
    if direction=='simbad':
        name = np.array(table.loc[table['dace']==starname,'simbad'])
    elif direction=='dace':
        name = np.array(table.loc[table['simbad']==starname,'dace'])
    else:
        return None
    
    if len(name):
        return name[0]
    else:
        return None

def vec_oversamp(vec):
    return np.linspace(np.min(vec),np.max(vec),100*len(vec))

def conv_angle_corr(angle,angle_std=None):
    if angle_std is None:
        angle_std = np.zeros(np.shape(angle))
    
    angle = np.array(angle)
    angle_std = np.array(angle_std)

    
    angle_min = (angle - angle_std)%(2*np.pi)
    angle_max = (angle + angle_std)%(2*np.pi)
    angle_mean = (angle)%(2*np.pi)

    
    angle_min = (angle_min + np.pi/2)%(2*np.pi)-np.pi
    angle_max = (angle_max + np.pi/2)%(2*np.pi)-np.pi
    angle_mean = (angle_mean + np.pi/2)%(2*np.pi)-np.pi
    
    angle_min = (angle_min<=0).astype('int')
    angle_max = (angle_max<=0).astype('int')
    angle_mean = (angle_mean<=0).astype('int')
    
    r = 2*((angle_min+angle_max+angle_mean)/3-0.5)
    r[abs(r)!=1] = 0
    return r

def find_night_of_file(file,dn=1):
    obs_directory = '/'.join(file.split('/')[:-2])+'/'
    filename = file.split('/')[-1]
    split = file.split('T')
    timestamp = split[0][-10:]+'T'+split[1][0:12]
    night = conv_time(conv_time([timestamp])[0]+np.arange(-dn,dn+1))[2]
    file_try = [obs_directory+n[0:10]+'/'+filename for n in night]
    file_exist = []
    for f in file_try:
        if os.path.exists(f):
            file_exist.append(f)

    if len(file_exist):
        return file_exist[0]
    else:
        print(' [ERROR] No file has been found for the neighbouring nights and reference file %s'%(filename))
        return None


def conv_equa_ecliptic(alpha,delta,epsilon=23): #https://en.wikipedia.org/wiki/Astronomical_coordinate_systems#Equatorial_.E2.86.90.E2.86.92_ecliptic
    cf = np.pi/180
    
    alpha = alpha*cf
    delta = delta*cf
    epsilon = epsilon*cf
    
    lamb = np.arctan2(np.sin(alpha)*np.cos(epsilon)+np.tan(delta)*np.sin(epsilon), np.cos(alpha))
    beta = np.arcsin(np.sin(delta)*np.cos(epsilon) - np.cos(delta)*np.sin(epsilon)*np.sin(alpha))

    return beta/cf,lamb/cf


def AmpStar(ms, mp, periode, amplitude, i=90, e=0, code='Sun-Earth'):
    """(mass_star , mass_planet, period, amplitude , i=90 , e=0,[code]) return the unknown from vecteur (value fixed at 0) of the RV signal giving the star mass (solar mass) ans the period (year) amplitude in (meter/seconde). Mass can be given in solar, earth and jupitar mass with the code option Sun-Earth and Sun-Jupiter"""    
    periode = periode/365.25
    ms = Mass_sun*ms
    if type(mp)==int:
        if mp==0:
            periode = periode ; amplitude = amplitude
            time = periode*365.25*24*3600
            coeff = np.power((ms**2*np.power(1-e**2, 1.5)*time*amplitude**3/(2*np.pi*6.67e-11)), 1/3.)
            if code=='Sun-Earth':
                return coeff/Mass_earth
            if code=='Sun-Jupiter':
                return coeff/Mass_jupiter
    if type(periode)==int:    
        if periode==0:
            mp = mp ; amplitude = amplitude
            if code=='Sun-Earth':
                mp = Mass_earth*mp
            if code=='Sun-Jupiter':
                mp = Mass_jupiter*mp
            mass_proj = mp*np.sin(i*np.pi/180)
            coeff = (mass_proj**3*2*np.pi*6.67e-11)/(ms**2*amplitude**3*np.power(1-e**2, 1.5))
            time = coeff/(365.25*24*3600)
            return time
    if type(amplitude)==int:
        if amplitude==0:
            mp = mp ; periode = periode
            if code=='Sun-Earth':
                mp = Mass_earth*mp
            if code=='Sun-Jupiter':
                mp = Mass_jupiter*mp
            mass_proj = mp*np.sin(i*np.pi/180)
            time = periode*365.25*24*3600
            coeff = (mass_proj**3*2*np.pi*6.67e-11)/(ms**2*time*np.power(1-e**2, 1.5))
            return np.power(coeff, 1/3.)    

def AmpStar_exact(Mp_guess=1.0, Ms=1.0, P=365, i=90, K=5000, e=0, Plot=False):

    if type(P)!=np.ndarray:
        Mp_guess = np.array([Mp_guess])
        P = np.array([P])
        K = np.array([K])
        e = np.array([e])
    
    values = Mp_guess
    j = -1
    for mpi,Pi,Ki,ei in zip(Mp_guess,P,K,e):
        j += 1

        M_star = Ms*myv.Mass_sun
        sin_i = np.sin(i*np.pi/180)
        P_sec = Pi * 24 * 3600

        def f(Mp):
            term1 = Mp * sin_i
            term2 = (Ki * np.sqrt(1 - ei**2) * P_sec**(1/3) * (M_star + Mp)**(2/3)) / (2 * np.pi * myv.G_cst)**(1/3)
            return term1 - term2
        
        initial_guess = mpi * myv.Mass_earth
        grid = np.linspace(0.3*(initial_guess), 3*initial_guess,10000)
        curve = f(grid)

        if Plot:
            plt.plot(grid/myv.Mass_earth,abs(curve))

        loc = np.argmin(abs(curve))
        value = grid[loc]/myv.Mass_earth
        values[j] = value
    
    return values

def PeriodSolarRV(period, code='day', position='inwards'):
    """Return the sinodyc period of a planet inside the Solar system see from the earth giving its period [days] (period, code='day')"""
    if code =='day':
        Earth_sidereal = 365.25
    if code=='year':
        Earth_sidereal = 1
    if position=='inwards':
        return abs(Earth_sidereal*period)/(Earth_sidereal-period)
    if position=='outwards':
        return abs(Earth_sidereal*period)/(period-Earth_sidereal)

def get_hill(a,e,mp,ms):
    return a*(1-e)*((mp*Mass_earth)/(3*ms*Mass_sun))**(1/3)

def axis_square():
    ax = plt.gca()
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    v = np.array([xlim[0],xlim[1],ylim[0],ylim[1]])
    v = np.max(np.abs(v))
    print(v)
    plt.xlim(-1,1)
    plt.ylim(-1,1)

def found_plan(p1,p2,p3):
    v1 = np.array(p1)-np.array(p2)
    v2 = np.array(p1)-np.array(p3)
    n = np.cross(v1,v2)
    n/=np.sqrt(np.sum(n**2))
    d = -np.dot(n,p1)
    return np.hstack([n,d])

def intersect_plan(p1,p2):
    return np.cross(p1[0:3],p2[0:3])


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


def rotation_matrix_from_vectors(vec1, vec2):
    """ Find the rotation matrix that aligns vec1 to vec2
    :param vec1: A 3d "source" vector
    :param vec2: A 3d "destination" vector
    :return mat: A transform matrix (3x3) which when applied to vec1, aligns it with vec2.
    """
    a, b = (vec1 / np.linalg.norm(vec1)).reshape(3), (vec2 / np.linalg.norm(vec2)).reshape(3)
    v = np.cross(a, b)
    c = np.dot(a, b)
    s = np.linalg.norm(v)
    kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    rotation_matrix = np.eye(3) + kmat + kmat.dot(kmat) * ((1 - c) / (s ** 2))
    return rotation_matrix

def fit_planet(table, legend=True, alpha=1, time_liste='unique', last_point=True, ls=None, planet_idx=None, tc_direction=True,t_offset=0):
    curves = []

    if False:
        if 'P' in table.keys():
            table['p'] = table['P']
        if 'K' in table.keys():
            table['k'] = table['K']
        if 'w' in table.keys():
            table['peri'] = table['w']
        if 'L0' in table.keys():
            table['long'] = table['L0']    
        if 'm_p' in table.keys():
            table['mass'] = table['m_p']   
    
    t0 = np.array(table['t0'])[0]
    p_min = np.min(table['p'])
    p_max = np.max(table['p'])
    #t = np.arange(0, 3*p_max, p_min/72)
    color = -1

    liste = table.index
    if planet_idx is not None:
        liste = [np.array(liste)[planet_idx]]
        color = planet_idx-1

    for planet in liste:
        color+=1
        semi_axis = table.loc[planet,'a']
        period = table.loc[planet,'p']
        ecc = table.loc[planet,'e']
        periastron = table.loc[planet,'peri']
        tau = table.loc[planet,'Tp']
        i = table.loc[planet,'i']
        val = table.loc[planet,'mass']

        if type(time_liste)==str:
            if (time_liste=='unique')&(len(liste)>1):
                t = np.arange(0, p_max, p_min/36)
            else:
                t = np.arange(0, period, period/360)
            ls='-'
            marker=''
        else:
            t = np.array(time_liste)
            ls = ''
            marker='o'
            alpha=0.4
        t+=t_offset

        if int(val)>9999.9:
            val = 9999.9

        ke = pyasl.KeplerEllipse(semi_axis, period, ecc, Omega=0, i=i, w=periastron, tau=tau)
        pos = ke.xyzPos(t)

        #plan_ellipse = found_plan(pos[0],pos[1],pos[2])
        #plan_sun = np.array([1,0,0,0])
        #line = intersect_plan(plan_ellipse,plan_sun)
        #matrix_rot = rotation_matrix_from_vectors(line, np.array([0,-1,0]))
        #pos2 = np.dot(pos,matrix_rot)

        pos[:,1]*=-1 #for transit at the bottom of the plot
        if legend:
            plt.plot(pos[:,0],pos[:,1],label='%.1f $M_{\\oplus}$ (%.1f days)'%(val,period),alpha=alpha,color=colors_cycle_mpl[color],ls=ls,marker=marker,lw=1)
        else:
            plt.plot(pos[:,0],pos[:,1],alpha=alpha,color=colors_cycle_mpl[color],ls=ls,marker=marker,lw=1)            
        plt.axis('equal')
        plt.scatter(0,0,marker='*',color='yellow',ec='k',s=100)
        #plt.scatter(0,0,marker='x',color='k')
        plt.xlabel('X [AU]',fontsize=14)
        plt.ylabel('Y [AU]',fontsize=14)
        
        if last_point:
            l, = plt.plot(pos[-1,0],pos[-1,1],'ko')

        curves.append(pos)
    if legend:
        plt.legend(loc=1)
    
    if tc_direction:
        ax = plt.gca()
        ylim = ax.get_ylim()
        plt.plot([0,0],[ylim[0],0],ls=':',color='k',alpha=0.4)
    curves = np.array(curves)    
    return curves

def plot_hz(ms=1, ls_inf='-.', ls_sup=':', color_inf='r', color_sup='b', color_alpha='g', alpha=0.3, shape='circular'):
    """Kopparapu(2013)"""
    tab = pd.read_pickle(cwd+'/Material/HZ.p')
    index = find_nearest(tab['Ms'],ms)[0]
    hz_min = tab['HZ_inf'][index]
    hz_max = tab['HZ_sup'][index]
    if shape=='circular':
        plt.plot(hz_min*np.sin(np.linspace(0,2*np.pi,100)),hz_min*np.cos(np.linspace(0,2*np.pi,100)), color=color_inf, ls=ls_inf, label=r'$HZ_{inf}$')
        plt.plot(hz_max*np.sin(np.linspace(0,2*np.pi,100)),hz_max*np.cos(np.linspace(0,2*np.pi,100)), color=color_sup, ls=ls_sup, label=r'$HZ_{sup}$')
    elif shape=='area':
        p_max = np.sqrt(hz_min**3/(ms))*365.25
        p_min = np.sqrt(hz_max**3/(ms))*365.25
        plt.axvspan(p_min,p_max,alpha=alpha,color=color_alpha)
    else:
        p_max = np.sqrt(hz_min**3/(ms))*365.25
        p_min = np.sqrt(hz_max**3/(ms))*365.25
        plt.axvline(x=p_min,alpha=alpha,color=color_alpha)        
        plt.axvline(x=p_max,alpha=alpha,color=color_alpha)        
    
def format_df_nan(df,col):
    save = []
    for val in df[col]:
        try:
            save.append(float(val))
        except:
            save.append(np.nan)
    save = np.array(save)
    df[col] = save
    return df

def holman_stability(m1,m2,e,P):
    """Return Acrit in AU and Pcrit in years"""
    M = m1+m2
    mu = m2/(m1+m2)
    acrit = (0.464 - 0.380*mu - 0.631*e + 0.586*mu*e + 0.150*e**2 - 0.198*mu*e**2)*(M*P**2)**(1/3)
    pcrit = np.sqrt(acrit**3/m1)
    return acrit,pcrit


def plot_hill(x,y,hill_radius,color='k',ls=':',zorder=1):
    """Kopparapu(2013)"""

    plt.plot(x+hill_radius*np.sin(np.linspace(0,2*np.pi,100)),y+hill_radius*np.cos(np.linspace(0,2*np.pi,100)), color=color, ls=ls, zorder=zorder)

def plot_color_box(color='r',font='bold',lw=2,ax=None,side='all',ls='-'):
    if ls=='-':
        ls='solid'
        
    if ax is None:
        ax = plt.gca()
    if side=='all':
        side = ['top','bottom','left','right']
    else:
        side = [side]
    for axis in side:
        ax.spines[axis].set_linewidth(lw)
        ax.spines[axis].set_color(color)
        if ax.spines[axis].get_linestyle()!=ls:#to win a but of time
            ax.spines[axis].set_linestyle(ls)

    ax.tick_params(axis='x', which='both', colors=color)
    ax.tick_params(axis='y', which='both', colors=color)
    
    if font=='bold':
        for tick in ax.xaxis.get_major_ticks():
            tick.label1.set_fontweight('bold')

        for tick in ax.yaxis.get_major_ticks():
            tick.label1.set_fontweight('bold')  

def only_axis(color=None,lw=2,ax=None,side='all',ls='-'):
    plt.tick_params(left=False,bottom=False,labelleft=False,labelbottom=False)  
    if color is not None:
        plot_color_box(color=color, lw=lw, ax=ax, side=side,ls=ls)


def divide_0_0(a,b):
    eps = np.zeros(np.shape(a))
    eps[(a==0)&(b==0)] = 1  
    return a/(b+eps)
        

def PolyArea(x,y):
            return 0.5*np.abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1)))


def alpha_shape(points, alpha, only_outer=True):
    """
    Compute the alpha shape (concave hull) of a set of points.
    :param points: np.array of shape (n,2) points.
    :param alpha: alpha value.
    :param only_outer: boolean value to specify if we keep only the outer border
    or also inner edges.
    :return: set of (i,j) pairs representing edges of the alpha-shape. (i,j) are
    the indices in the points array.
    """
    def add_edge(edges, i, j):
        """
        Add a line between the i-th and j-th points,
        if not in the list already
        """
        if (i, j) in edges or (j, i) in edges:
            # already added
            assert (j, i) in edges, "Can't go twice over same directed edge right?"
            if only_outer:
                # if both neighboring triangles are in shape, it's not a boundary edge
                edges.remove((j, i))
            return
        edges.add((i, j))

    tri = Delaunay(points)
    edges = set()
    # Loop over triangles:
    # ia, ib, ic = indices of corner points of the triangle
    for ia, ib, ic in tri.vertices:
        pa = points[ia]
        pb = points[ib]
        pc = points[ic]
        # Computing radius of triangle circumcircle
        # www.mathalino.com/reviewer/derivation-of-formulas/derivation-of-formula-for-radius-of-circumcircle
        a = np.sqrt((pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2)
        b = np.sqrt((pb[0] - pc[0]) ** 2 + (pb[1] - pc[1]) ** 2)
        c = np.sqrt((pc[0] - pa[0]) ** 2 + (pc[1] - pa[1]) ** 2)
        s = (a + b + c) / 2.0
        area = np.sqrt(s * (s - a) * (s - b) * (s - c))
        circum_r = a * b * c / (4.0 * area)
        if circum_r < alpha:
            add_edge(edges, ia, ib)
            add_edge(edges, ib, ic)
            add_edge(edges, ic, ia)
    return edges    

def compute_photon_noise_std(snr_continuum,kw='RV'):
    """From Photon_noise_CCF.py simulation """
    
    dico = {'RV': [-0.9855573935046936, 0.2468210415895288],
     'Contrast': [-0.9765543442021598, -0.28227045485691565],
     'FWHM': [-0.9711086236761048, 0.32090083929671553],
     'Center': [-0.984651864233478, 0.49249441550671685],
     'Depth': [-0.9886403129578759, -0.2867164726734603],
     'EW': [-0.9808989674771276, -0.15466576617812083],
     'VSPAN': [-0.9839009757995953, 0.36998843415242944]}
    
    
    
    snr = np.log10(snr_continuum)
    coeff = dico[kw]
    
    return 10**(coeff[0]*snr+coeff[1])
    

    
    

def calc_Teff(t, sig):
  """
  Compute the effective time series length
  from the measurements times and errors.
  """
  w = 1.0/(sig*sig)
  w /= np.sum(w)
  wt = w*t
  tm = np.sum(wt)
  t2m = np.sum(wt*t)
  return(2.0*np.sqrt(np.pi*(t2m-tm*tm)))

def fap(zmax, t, sig, freq_max, p0=1, Teff=None):
  """
  Compute the FAP at level zmax (highest periodogram peak),
  for a periodogram computed up to the frequency freq_max
  and with a base model with p0 parameters.

  If not provided, the effective time series length is computed
  with calc_Teff.
  """

  Nh = t.size - p0
  Nk = Nh - 2
  if Teff is None:
    Teff = calc_Teff(t, sig)
  W = freq_max * Teff
  chi2ratio = 1.0 - zmax
  if chi2ratio>0:
      FapSingle = chi2ratio**(Nk/2.0)
      tau = W * FapSingle * np.sqrt(Nh*zmax/(2.0*chi2ratio))
      Fap = FapSingle + tau
      if Fap > 1e-5:
        Fap = 1.0 - (1.0 - FapSingle) * np.exp(-tau)
      return(Fap)
  else:
      return 1

def merge_orders(wave, flux, flux_std, continuum=None, dwave=0.01, method='cubic'):
    wave_min  = np.min(wave)
    wave_max  = np.max(wave)
    new_wave = np.arange(wave_min,wave_max,dwave)
    
    nb_orders = np.shape(wave)[0]
    
    new_flux =  np.zeros((nb_orders,len(new_wave)))
    new_flux_std  = np.zeros((nb_orders,len(new_wave)))
    new_continuum =  np.zeros((nb_orders,len(new_wave)))
    
    for j in range(nb_orders):
        flux_order = flux[j]
        flux_order[0:2] = 0
        flux_order[-2:] = 0

        flux_order_std = flux_std[j]
        flux_order_std[0:2] = 0
        flux_order_std[-2:] = 0

        flux2 = interp1d(wave[j], flux_order, kind = method, bounds_error = False, fill_value = 'extrapolate')(new_wave)
        new_flux[j] =  flux2


        flux2_std = interp1d(wave[j], flux_order_std, kind = method, bounds_error = False, fill_value = 'extrapolate')(new_wave)
        new_flux_std[j] =  flux2_std  

        if continuum is not None:
            
            continuum_order = continuum[j]
            continuum_order[0:2] = 0
            continuum_order[-2:] = 0
        
            continuum2 = interp1d(wave[j], continuum_order, kind = method, bounds_error = False, fill_value = 'extrapolate')(new_wave)
            new_continuum[j] =  continuum2


        
    new_flux[new_flux_std==0] = np.nan
    new_continuum[new_flux_std==0] = np.nan
    new_flux_std[new_flux_std==0] = np.nan
    new_weight = 1/new_flux_std**2
    
    merged = np.nansum(new_flux*new_weight,axis=0)/np.nansum(new_weight,axis=0)
    merged[np.isnan(merged)] = 0
    
    merged_std = 1/np.sqrt(np.nansum(new_weight,axis=0))
    merged_std[np.isnan(merged_std)] = np.nanmax(merged_std)

    merged_continuum = np.nansum(new_continuum*new_weight,axis=0)/np.nansum(new_weight,axis=0)
    merged_continuum[np.isnan(merged_continuum)] = 0
    
    i=0
    count = 0
    while i==0:
        i = merged[count]
        count+=1
    
    new_wave = new_wave[count:]
    merged = merged[count:]
    merged_std = merged_std[count:]
    merged_continuum = merged_continuum[count:]
    
    i=0
    count = -1
    while i==0:
        i = merged[count]
        count-=1
    
    new_wave = new_wave[:count]
    merged = merged[:count]
    merged_std = merged_std[:count]    
    merged_continuum = merged_continuum[:count]
    merged_continuum[merged==0] = 1
    
    return new_wave, merged, merged_std, merged_continuum

def observatory(instrument='HARPS'):
    
    if instrument=='HARPS':
        obs_loc = astrocoord.EarthLocation(lat=-29.260972*u.deg, lon=-70.731694*u.deg, height=2400) 
        utcoffset = 0*u.hour
    elif instrument=='HARPS03':
        obs_loc = astrocoord.EarthLocation(lat=-29.260972*u.deg, lon=-70.731694*u.deg, height=2400) 
        utcoffset = 0*u.hour
    elif instrument=='HARPS15':
        obs_loc = astrocoord.EarthLocation(lat=-29.260972*u.deg, lon=-70.731694*u.deg, height=2400) 
        utcoffset = 0*u.hour
    elif instrument=='HARPN':
        obs_loc = astrocoord.EarthLocation(lat=28.754000*u.deg, lon=-17.889055*u.deg, height=2387.2) 
        utcoffset = 0*u.hour
    elif instrument=='ESPRESSO':
        obs_loc = astrocoord.EarthLocation(lat=-24.627622*u.deg, lon=-70.405075*u.deg, height=2635)
        utcoffset = 0*u.hour
    elif instrument=='ESPRESSO18':
        obs_loc = astrocoord.EarthLocation(lat=-24.627622*u.deg, lon=-70.405075*u.deg, height=2635) 
        utcoffset = 0*u.hour
    elif instrument=='ESPRESSO19':
        obs_loc = astrocoord.EarthLocation(lat=-24.627622*u.deg, lon=-70.405075*u.deg, height=2635)
        utcoffset = 0*u.hour
    elif instrument=='EXPRES':
        obs_loc = astrocoord.EarthLocation(lat=34.74444*u.deg, lon=-68.578056*u.deg, height=2360.0)
        utcoffset = 0*u.hour        
    elif instrument=='CARMENES':
        obs_loc = astrocoord.EarthLocation(lat=37.223611*u.deg, lon=2.546111*u.deg, height=2168.0)
        utcoffset = 0*u.hour                 
    elif instrument=='Geneva':
        obs_loc = astrocoord.EarthLocation(lat=46.204391*u.deg, lon=6.143158*u.deg, height=300)
        utcoffset = 0*u.hour
    elif instrument=='CORALIE14':
        obs_loc = astrocoord.EarthLocation(lat=-29.260972*u.deg, lon=-70.731694*u.deg, height=2400) 
        utcoffset = 0*u.hour
    elif instrument=='CORALIE07':
        obs_loc = astrocoord.EarthLocation(lat=-29.260972*u.deg, lon=-70.731694*u.deg, height=2400) 
        utcoffset = 0*u.hour
    elif instrument=='CORALIE98':
        obs_loc = astrocoord.EarthLocation(lat=-29.260972*u.deg, lon=-70.731694*u.deg, height=2400) 
        utcoffset = 0*u.hour
    elif instrument=='SOPHIE':
        obs_loc = astrocoord.EarthLocation(lat=43.930833*u.deg, lon=5.713333*u.deg, height=650) 
        utcoffset = 0*u.hour
    elif instrument=='PEPSI':
        obs_loc = astrocoord.EarthLocation(lat=32.701388*u.deg, lon=-109.889166*u.deg, height=3221) 
        utcoffset = 0*u.hour
    elif instrument=='UVES':
        obs_loc = astrocoord.EarthLocation(lat=-24.627622*u.deg, lon=-70.405075*u.deg, height=2635)
        utcoffset = 0*u.hour
    elif instrument=='ESPADONS':
        obs_loc = astrocoord.EarthLocation(lat=19.8256*u.deg, lon=-155.4681*u.deg, height=4204)
        utcoffset = 0*u.hour
    elif instrument=='NEID':
        obs_loc = astrocoord.EarthLocation(lat=31.9584*u.deg, lon=-111.5987*u.deg, height=2096)
        utcoffset = 0*u.hour
    elif instrument=='KPF':
        obs_loc = astrocoord.EarthLocation(lat=19.8261*u.deg, lon=-155.4700*u.deg, height=4145)
        utcoffset = 0*u.hour
    
    return obs_loc,utcoffset

def star_berv(ra, dec, jdb, instrument='HARPS'):
    
    ut = conv_time(jdb-0.5)[2]
    obs_loc,utoffset = observatory(instrument=instrument)

    star = SkyCoord(ra,dec, unit=(u.hourangle, u.deg)) 

    barycorr = star.radial_velocity_correction(obstime=Time.Time(ut), location=obs_loc).value/1000
    return np.array(barycorr)


def star_airmass(ra,dec,jdb,instrument='HARPS',units='hourangle'):
    obs_loc,utcoffset = observatory(instrument=instrument)
    if units=='hourangle':
        star = SkyCoord(ra,dec, unit=(u.hourangle, u.deg)) 
    else:
        star = SkyCoord(ra,dec, unit=(u.deg, u.deg)) 
    ut = conv_time(jdb-0.5)[2]

    altazframe = AltAz(obstime=ut, location=obs_loc)
    airmass = star.transform_to(altazframe).secz
    return np.array(airmass)

def star_year_observability(ra, dec, instrument='HARPS', Plot=False, airmass_max=2,new=True, nb_night=365, nb_pts=100, oversampling=5, return_curve=False, alt_sun_max=-12, year0=2021):
    
    obs_loc,utcoffset = observatory(instrument=instrument)

    m33 = SkyCoord(ra,dec, unit=(u.hourangle, u.deg)) 
    
    t = np.linspace(year0,year0+1,nb_night)

    midnight = Time.Time(t,format='decimalyear') - utcoffset
        
    nb = np.linspace(-12, 12, nb_pts)
    delta_midnight = nb*u.hour
    times = midnight + delta_midnight[:,np.newaxis]
    altazframe = AltAz(obstime=times, location=obs_loc)
    sunaltazs = get_sun(times).transform_to(altazframe) 
    m33altazs = m33.transform_to(altazframe)

    def val(obj):
        mask = obj.alt.deg<=0
        airmass = obj.secz
        airmass[mask] = 10
        return airmass

    star_airmass = val(m33altazs)
        
    #star_airmass[~mask] = 10

    dust, dust, sun_elev = my_colormesh(t,
                         nb,
                         np.array(sunaltazs.alt),
                         zoom=oversampling,
                         return_output=True,
                         vmin=1,
                         vmax=2,
                         order=1)
    
    new_t, new_nb, star_air = my_colormesh(t,
                         nb,
                         star_airmass,
                         zoom=oversampling,
                         return_output=True,
                         vmin=1,
                         vmax=2,
                         order=1)

    new_t = new_t[0]
    new_nb = new_nb[:,0]
    
    mask = (sun_elev < alt_sun_max)
    
    star_air[~mask] = 5
    star_air[star_air>=5] = 5
    
    min_airmass = np.min(star_air,axis=0)

    if Plot:
        if new:
            plt.figure()
        plt.title('Instrument : %s\nObs time (Airmass<%.1f) : %.1f %%'%(instrument,airmass_max,np.sum(min_airmass<airmass_max)*100/len(new_t)))
        plt.plot(new_t,min_airmass)
        plt.ylim(3,1)
        plt.axhline(y=airmass_max,color='r')
        all_x = np.argsort(abs(min_airmass-airmass_max))[0:5]
        minx = new_t[np.min(all_x)]
        maxx = new_t[np.max(all_x)]
        if min_airmass[0]<airmass_max:
            plt.fill_betweenx(np.linspace(1,3,10),minx, x2=maxx, color='r', alpha=0.3)  
        else:
            plt.fill_betweenx(np.linspace(1,3,10),year0,x2=minx, color='r', alpha=0.3)  
            plt.fill_betweenx(np.linspace(1,3,10),maxx, x2=year0+1, color='r', alpha=0.3)  
            
        for terms in [0.25,0.50,0.75]:
            plt.axvline(x=terms+year0,color='k',lw=0.5,ls=':')

        plt.xlabel('Time [year]',fontsize=14)
        plt.ylabel('Min Airmass',fontsize=14)
        plt.xlim(year0,year0+1)

    if return_curve:
        return min_airmass,new_t
    else:
        return np.sum(min_airmass<airmass_max)*100/len(new_t) 
        

def star_observability(ra, dec, utc_time='2020-9-16T00:00:00', instrument='HARPS', Plot=True, t_samp=100, y_var='airmass',alt_sun_max=-12, return_curve=False, moon_plot=False, new_fig=True):
    obs_loc,utcoffset = observatory(instrument)
    
    m33 = SkyCoord(ra,dec, unit=(u.hourangle, u.deg)) 

    if type(utc_time)==str:
        midnight = Time.Time(utc_time,format='isot') - utcoffset
    elif type(utc_time)==float:
        midnight = Time.Time(utc_time,format='decimalyear') - utcoffset
        
    delta_midnight = np.linspace(-12, 12, t_samp)*u.hour
    times = midnight + delta_midnight
    altazframe = AltAz(obstime=times, location=obs_loc)
    sunaltazs = get_sun(times).transform_to(altazframe) 
    moonaltazs = get_moon(times).transform_to(altazframe) 
    moon = get_moon(times,location=obs_loc)
    
    moon_dec = np.array(astrocoord.Angle(moon.dec).degree)
    moon_ra = np.array(astrocoord.Angle(moon.ra).degree)
    m33_dec = np.array(astrocoord.Angle(m33.dec).degree)
    m33_ra = np.array(astrocoord.Angle(m33.ra).degree)

    # Spherical law of cosines
    cos_theta = (np.sin(moon_dec*np.pi/180) * np.sin(m33_dec*np.pi/180) +
                np.cos(moon_dec*np.pi/180) * np.cos(m33_dec*np.pi/180) * np.cos(moon_ra*np.pi/180 - m33_ra*np.pi/180))
    
    # Clamp result to [-1,1] to avoid domain errors in arccos
    #cos_theta = np.min(1.0, max(-1.0, cos_theta))
    dist = np.arccos(cos_theta)*180/np.pi

    m33altazs = m33.transform_to(altazframe)

    def val(obj):
        if y_var=='airmass':
            mask = obj.alt.deg<=0
            airmass = obj.secz
            airmass[mask] = 10
            return airmass
        else:
            return obj.alt
    
    if Plot:
        if new_fig:
            plt.figure(figsize=(8,6))
        plt.title('Instrument : %s\nObstime : %s\nElevation : %.2f°\nAirmass : %.2f'%(instrument,utc_time,m33.transform_to(AltAz(obstime=midnight, location=obs_loc)).alt.deg,m33.transform_to(AltAz(obstime=midnight, location=obs_loc)).secz))
        plt.plot(delta_midnight, val(sunaltazs), color='y', label='Sun', zorder=10)     

        plt.plot(delta_midnight, val(moonaltazs), color='r', label='Moon', zorder=10)     
        plt.fill_between(delta_midnight.to('hr').value, 0, 90, sunaltazs.alt < -0*u.deg, color='b', alpha=0.3)  
        plt.fill_between(delta_midnight.to('hr').value, 0, 90, sunaltazs.alt < alt_sun_max*u.deg, color='darkblue', alpha=0.5) 
        plt.plot(delta_midnight, val(m33altazs), color='k',lw=7)
        plt.scatter(delta_midnight, val(m33altazs), c=dist, label='Star', lw=0, s=8, cmap='YlOrRd_r', vmax=45, vmin=15, zorder=10)
        ax = plt.colorbar()
        ax.ax.set_ylabel('Sky moon dist [°]')
        if y_var=='airmass':
            plt.ylabel('Airmass',fontsize=12)
            plt.ylim(2.5,1)
        else:
            plt.ylabel('Elevation [°]',fontsize=12)
            plt.ylim(0,90)
        plt.xlabel('Time - Obstime [hours]',fontsize=12)
        plt.legend(loc=3)
        plt.xlim(-12,12)
        plt.axvline(x=0,color='k')
        ax = plt.gca()
        ax.xaxis.set_major_locator(MultipleLocator(2))
        plt.grid()
        plt.subplots_adjust(left=0.09,right=0.99,top=0.85,bottom=0.08)

        if moon_plot:
            plt.figure('moon')
            plt.scatter(m33.ra,m33.dec,color='k',marker='x')
            plt.plot(moon.ra,moon.dec,color='k',ls='-',marker='.')
            plt.scatter(moon.ra,moon.dec,c=dist,cmap='YlOrRd_r', vmax=45, vmin=15, zorder=10,marker='o')
            plt.text(np.mean(moon_ra),np.mean(moon_dec),utc_time.split('-')[2].split('T')[0],color='k',zorder=100)
    
    if return_curve:
        return delta_midnight, val(m33altazs), sunaltazs.alt



def sun_elevation(instrument = 'HARPS'):
    
    nb_pts = 24*60+1
    timess = np.linspace(2021,2022,365)
    
    if instrument=='HARPS':
        obs_loc = astrocoord.EarthLocation(lat=-29.260972*u.deg, lon=-70.731694*u.deg, height=2400) #HARPN
        utcoffset = 0*u.hour
    elif instrument=='HARPN':
        obs_loc = astrocoord.EarthLocation(lat=28.754000*u.deg, lon=-17.889055*u.deg, height=2387.2) #HARPN
        utcoffset = 0*u.hour
    elif instrument=='ESPRESSO':
        obs_loc = astrocoord.EarthLocation(lat=-24.627622*u.deg, lon=-70.405075*u.deg, height=2635) #ESPRESSO
        utcoffset = 0*u.hour
    elif instrument=='EXPRES':
        obs_loc = astrocoord.EarthLocation(lat=34.74444*u.deg, lon=-68.578056*u.deg, height=2360.0) #LDT
        utcoffset = 0*u.hour        
    elif instrument=='CARMENES':
        obs_loc = astrocoord.EarthLocation(lat=37.223611*u.deg, lon=2.546111*u.deg, height=2168.0) #Calar Alto
        utcoffset = 0*u.hour                 
    elif instrument=='Geneva':
        obs_loc = astrocoord.EarthLocation(lat=46.204391*u.deg, lon=6.143158*u.deg, height=300) #Geneva
        utcoffset = 0*u.hour
        
        
    midnight = Time.Time(timess, format='decimalyear') - utcoffset
    
    nb = np.linspace(-12, 12, nb_pts)
    delta_midnight = nb*u.hour
    times = midnight + delta_midnight[:,np.newaxis]
    altazframe = AltAz(obstime=times, location=obs_loc)
    sunaltazs = get_sun(times).transform_to(altazframe) 
    
    dico = {'time':timess,'hours':nb,'elevation':np.array(sunaltazs.alt)}
    
    pickle_dump(dico,open('/Users/cretignier/Documents/Python/Material/Sun_elevation_'+instrument+'.p','wb'))
            

def star_instrument_sky_observability(instrument='HARPS', z_max=1.5, d_delta=5, d_alpha=1, alt_sun_max=-12, texp=18):
    """texp = exposure time in minutes"""
    oversampling=10
    nb_night=122
    nb_pts=144    

    if instrument=='HARPS':
        lat = -29.260972
        obs_loc = astrocoord.EarthLocation(lat=lat*u.deg, lon=-70.731694*u.deg, height=2400) #HARPN
        utcoffset = 0*u.hour
    elif instrument=='HARPN':
        lat = 28.754000
        obs_loc = astrocoord.EarthLocation(lat=lat*u.deg, lon=-17.889055*u.deg, height=2387.2) #HARPN
        utcoffset = 0*u.hour
    elif instrument=='ESPRESSO':
        lat = -24.627622
        obs_loc = astrocoord.EarthLocation(lat=lat*u.deg, lon=-70.405075*u.deg, height=2635) #ESPRESSO
        utcoffset = 0*u.hour
    elif instrument=='EXPRES':
        lat = 34.74444
        obs_loc = astrocoord.EarthLocation(lat=34.74444*u.deg, lon=-68.578056*u.deg, height=2360.0) #LDT
        utcoffset = 0*u.hour        
    elif instrument=='CARMENES':
        lat = 37.223611      
        obs_loc = astrocoord.EarthLocation(lat=37.223611*u.deg, lon=2.546111*u.deg, height=2168.0) #Calar Alto
        utcoffset = 0*u.hour                 
    elif instrument=='Geneva':
        lat = 46.204391
        obs_loc = astrocoord.EarthLocation(lat=46.204391*u.deg, lon=6.143158*u.deg, height=300) #Geneva
        utcoffset = 0*u.hour
        
    lat_min = int(np.round((lat-60),0))
    lat_max = int(np.round((lat+60),0))
    lat_min = int(np.round((lat_min*2+1)/2,0))
    lat_max = int(np.round((lat_max*2+1)/2,0))
    
    lat_min = [-90,lat_min][int(lat_min>-90)]
    lat_max = [90,lat_max][int(lat_max<90)]
    
    deltas = np.arange(lat_min, lat_max, d_delta)
    if d_alpha:
        alphas = np.arange(0, 24, d_alpha)
    else:
        alphas = [0]
    air_lim = z_max+1
    
    t = np.linspace(2021,2022,365)[::int(np.round(365/nb_night,0))]
    nb = np.linspace(-12, 12, nb_pts)
    midnight = Time.Time(t,format='decimalyear') - utcoffset
    
    delta_midnight = nb*u.hour
    
    times = midnight + delta_midnight[:,np.newaxis]
    altazframe = AltAz(obstime=times, location=obs_loc)

    sun = pd.read_pickle('/Users/cretignier/Documents/Python/Material/Sun_elevation_'+instrument+'.p')
    sun_elev = sun['elevation']
    sun_t = sun['time']
    sun_nb = sun['hours']
    mask_sun = (sun_elev<alt_sun_max).astype('int')
    mask_sun2 = mask_sun.copy()
    
    for j in range(np.shape(mask_sun)[1]):
        v = mask_sun[:,j]
        val,borders = clustering(v,0.5,0.5)
        val2 = [np.product(i) for i in val]
        borders = borders[np.array(val2)==1]
        mask_sun[:,j] = flat_clustering(len(v),borders,extended=-texp)
    mask_sun[0:texp,:] = mask_sun2[0:texp,:]
    mask_sun[-texp:,:] = mask_sun2[-texp:,:]

    def val(obj):
        mask = obj.alt.deg<=0
        airmass = obj.secz
        airmass[mask] = 10
        return airmass

    visibility = []
    for delta in tqdm(deltas):
        visi = []
        for alpha in alphas:
            m33 = SkyCoord(alpha,delta, unit=(u.hourangle, u.deg)) 
            m33altazs = m33.transform_to(altazframe)
            star_airmass = val(m33altazs)
            visi.append(star_airmass)
        visibility.append(visi)
    
    visibility2 = []
    for i in tqdm(range(len(deltas))):
        visi2 = []
        for j in range(len(alphas)):
            new_t, new_nb, star_air = my_colormesh(t,
                                 nb,
                                 visibility[i][j],
                                 zoom=oversampling,
                                 return_output=True,
                                 vmin=1,
                                 vmax=2,
                                 order=1)
                    
            if (not i)&(not j):
        
                new_t = new_t[0]
                new_nb = new_nb[:,0]
                
                loc1 = find_nearest(sun_nb,new_nb)[0]
                loc2 = find_nearest(sun_t,new_t)[0]
                
                mask_sun3 = mask_sun[loc1][:,loc2]

            star_air[star_air>5] = 5                
            star_air[mask_sun3==0] = 5
            
            curve = np.min(star_air,axis=0)
            
            curve = np.array(curve)
            curve[curve>air_lim-1e-6] = air_lim-1e-6
            airmass,cumu = transform_cumu(curve,limites=np.linspace(1,air_lim,int(1000*(air_lim-1)+1)))
            visi2.append(cumu*100/len(curve))
        visibility2.append(visi2)
    
    vis = np.array(visibility2)
        
    def elev_airmass(airmass):
        return 180*np.arcsin(1/airmass)/np.pi
        
    for j in range(len(alphas)):
        visi = vis[:,j,:]
        plt.figure(figsize=(7,7))
        plt.title('Star visibility for %s'%(instrument),fontsize=14)
        my_colormesh(airmass,deltas,visi,zoom=1,vmin=0,vmax=100,cmap='jet')
        plt.xlabel(r'$Z$ Airmass',fontsize=13)
        plt.ylabel(r' $\delta$ [°]',fontsize=13)
        plt.axvline(x=z_max,label=r'max $Z$',color='k',ls='-.')
        plt.axhline(y=lat,color='k',ls=':')
    
        ax = plt.colorbar()
        ax.ax.set_ylabel(r'Yearly number of nights with $Zi>Z$ [%]',fontsize=13)
        plt.grid()
    
        air_matrix,delta_matrix  = np.meshgrid(airmass,deltas)
        cs = plt.contour(air_matrix,delta_matrix,visi,colors='k',levels=[50,60,70,80])
        cs.levels = ['%.0f%%'%(val2) for val2 in cs.levels]
        plt.clabel(cs, cs.levels, inline=True, fontsize=10)
        plt.legend()
        
        ax1 = plt.gca()
        ax2 = ax1.twiny()
        ax2.set_xlabel('Elevation [°]',fontsize=13)
        ticks = ax1.get_xticks()
        ticks = ticks[ticks>ax1.get_xlim()[0]]
        ticks = ticks[ticks<ax1.get_xlim()[1]]
        pos = (ticks-ax1.get_xlim()[0])/(ax1.get_xlim()[1]-ax1.get_xlim()[0])
        lab = ['%.0f'%(i) for i in elev_airmass(ticks)]
        ax2.set_xticks(pos)
        ax2.set_xticklabels(lab)
        
        plt.subplots_adjust(top=0.90,right=0.97)
    
    if len(alphas):
        c=0
        for j in [1.3,1.5,1.7,1.9]:
            c+=1
            loc = find_nearest(airmass,j)[0][0]
            plt.subplot(2,2,c)
            my_colormesh(alphas,deltas,vis[:,:,loc],vmin=50,vmax=80,cmap='viridis',zoom=5)
            plt.colorbar()
            plt.title('Z_lim = %.1f'%(j))
        plt.subplots_adjust(hspace=0.3,wspace=0.3)
    
    dico = {'delta':deltas,'alpha':alphas,'airmass':airmass,'visibility':vis}
    pickle_dump(dico,open('/Users/cretignier/Documents/Python/Material/Visibility_declination_'+instrument+'.p','wb'))


def getDuplicateColumns(df):
    '''
    Get a list of duplicate columns.
    It will iterate over all the columns in dataframe and find the columns whose contents are duplicate.
    :param df: Dataframe object
    :return: List of columns whose contents are duplicates.
    '''
    duplicateColumnNames = set()
    # Iterate over all the columns in dataframe
    for x in range(df.shape[1]):
        # Select column at xth index.
        col = df.iloc[:, x]
        # Iterate over all the columns in DataFrame from (x+1)th index till end
        for y in range(x + 1, df.shape[1]):
            # Select column at yth index.
            otherCol = df.iloc[:, y]
            # Check if two columns at x 7 y index are equal
            if col.equals(otherCol):
                duplicateColumnNames.add(df.columns.values[y])
    return list(duplicateColumnNames)

def symmetric_cut_functions(break_loc=0.5,length=100):
    alpha = np.zeros(length)
    cut_alpha = int(length*break_loc)-1

    alpha[0:cut_alpha] = 1-np.arange(cut_alpha)/cut_alpha
    alpha[length-cut_alpha:] = (np.arange(length-cut_alpha,length)-(length-cut_alpha))/cut_alpha
    return alpha

def film_change_variable(x,y,x2,y2,z=None,z2=None,cmap='jet',figsize=(10,10),animation_time=3,break_label=0.5, xlabel='Old X var',xlabel2='New X var',ylabel='Old Y var',ylabel2='New Y var',zlabel='',zlabel2='',fontsize=15, lineplot=True):
    """for a scatter plot morphing animation"""
    
    dir_output = '/Users/cretignier/Documents/Python/temp_film/'

    if z is None:
        z = np.ones(len(x))
        cmap='Greys'
        vmin = 0
        vmax = 1
    else:
        vmin = np.nanpercentile(z,25)
        vmax = np.nanpercentile(z,75)
    
    if z2 is None:
        z2 = z.copy()
    
    grad_x = x2-x
    grad_y = y2-y
    grad_z = z2-z
    
    nb_frames = animation_time*25

    alphas = symmetric_cut_functions(break_loc=break_label, length=nb_frames)
    
    for j in np.arange(nb_frames):
        alpha = alphas[j]
        new_x = x+(grad_x)*j/nb_frames
        new_y = y+(grad_y)*j/nb_frames
        new_z = z+(grad_z)*j/nb_frames
        
        fig = plt.figure(j+1,figsize=figsize)
        if lineplot:
            plt.plot(new_x, new_y,color='k')
        plt.scatter(new_x, new_y, c=new_z,cmap=cmap,zorder=10,vmin=vmin,vmax=vmax) 
        if j<(nb_frames/2):
            plt.xlabel(xlabel,fontsize=fontsize,alpha=alpha)
            plt.ylabel(ylabel,fontsize=fontsize,alpha=alpha)
        else:
            plt.xlabel(xlabel2,fontsize=fontsize,alpha=alpha)
            plt.ylabel(ylabel2,fontsize=fontsize,alpha=alpha)    
        plt.savefig(dir_output+'images'+str(j).zfill(4)+'.png')
        plt.close(fig)
    
    value = int(np.random.uniform(low=1,high=9999))
    os.system('convert -delay 1 -quality 100 '+dir_output+'images*.png '+dir_output+'film_%s.mpeg'%(value))
    print('Film saved in : %s'%(dir_output+'film_%s.mpeg'%(value)))
    os.system('rm '+dir_output+'images*.png')
        
def compile_film(dir_output, delay=1, quality=100, ext='gif', loop=1):
    if ext=='gif':
        os.system('convert -alpha Associate -delay %.0f -quality %.0f -loop %.0f '%(delay,quality,loop)+dir_output+'image*.png '+dir_output+'film.%s'%(ext))
    else:
        os.system('convert -delay %.0f -quality %.0f '%(delay,quality)+dir_output+'image*.png '+dir_output+'film.%s'%(ext))
    print('Film saved in : %s'%(dir_output+'film.'+ext))

# =============================================================================
# cross validation functions
# =============================================================================

def highlight_comp(var,nb_comp,legend=False,Plot=False,cluster=None,alpha=0.5):
    var = np.array(var)
    l = [np.where(var=='v%.0f'%(i))[0][0] for i in np.arange(1,nb_comp+1)]
    l_comp = var[l]
    l_comp = [int(v[1:])-1 for v in l_comp]
    
    if Plot:
        for n,p in enumerate(l):
            plt.axvline(x=p,color='r',alpha=alpha)
            plt.axhline(y=p,color='r',alpha=alpha)
            plt.scatter(p,p,color=None,label='%.0f'%(n+1),zorder=100,edgecolor='k')
        if legend:
            plt.legend(loc=1)
    
    if cluster is not None:
        comp_inside_cluster = []
        clusters = []
        for j,k in zip(cluster[0:-1]-0.5,cluster[1:]-0.5):
            components = np.where((l>j)&(l<k))[0]
            if len(components):
                m,n = int(j+0.5),int(k+0.5)
                clusters.append([m,n])
                comp_inside_cluster.append(list(components))   
        return l,l_comp,clusters,comp_inside_cluster
    else:
        return l,l_comp

def find_borders(matrix, cross_valid_size, frac_affected, r_min=0, Draw=False, loc_comp=None,alpha=0):

    cluster_min_size = np.round(cross_valid_size*frac_affected,0)

    binary_matrix = (abs(matrix)>r_min).astype('int')
    borders = []
    mask_cluster = np.zeros(len(binary_matrix)) 
    i = 0
    for j in np.arange(1,len(binary_matrix)):
        if (j-i)>cluster_min_size:
            if np.nansum(binary_matrix[j,i:j])<(j-i)*0.5:
                borders.append([i,j])
                mask_cluster[i:j] = 1
                i = j     
    borders.append([borders[-1][1],len(binary_matrix)])
    cluster_loc = np.unique(np.hstack(borders))
    mask_cluster = mask_cluster.astype('bool')
    
    if Draw:
        for j,k in zip(cluster_loc[0:-1]-0.5,cluster_loc[1:]-0.5):
            plt.plot([j,j],[j,k],color='w')
            plt.plot([k,k],[j,k],color='w')
            plt.plot([j,k],[j,j],color='w')
            plt.plot([j,k],[k,k],color='w')  
            if alpha:
                plt.axvline(x=j,color='white',alpha=alpha)
                plt.axvline(x=k,color='white',alpha=alpha)
                plt.axhline(y=j,color='white',alpha=alpha)
                plt.axhline(y=k,color='white',alpha=alpha)
        
    med_cluster = []
    inside = []
    for i,j in zip(cluster_loc[0:-1],cluster_loc[1:]):
        med_cluster.append(np.nanmedian(abs(matrix)[i:j,i:j]))
        if loc_comp is None:
            inside.append(1)
        else:
            inside.append(len(np.where((loc_comp>i-0.5)&(loc_comp<j-0.5))[0]))
    
    med_cluster = np.array(med_cluster)
    inside = np.array(inside)
        
    return borders,cluster_loc,mask_cluster,med_cluster,inside

def find_borders_it(matrix, cross_valid_size, frac_affected, cv_rm, Draw=True, selection=20, tresh_complete=0.25, loc_comp=None):
    
    cluster_min_size = np.round(cross_valid_size*frac_affected,0)

    vecs = []
    for rcorr in np.arange(0.5,0.91,0.05):
        borders, cluster_loc, mask_cluster, med_cluster, inside = find_borders(matrix, cross_valid_size, frac_affected, r_min=rcorr, loc_comp=loc_comp)
        #vecs.append((np.sum(abs(cross_valid_size-np.diff(cluster_loc))==0),1-rcorr))
        criterion1 = abs(cross_valid_size-np.diff(cluster_loc))<=cross_valid_size*cv_rm/100*tresh_complete
        criterion2 = med_cluster>np.nanmax(med_cluster)/2
        criterion3 = inside==1
        vecs.append((np.sum(criterion1&criterion2&criterion3),np.round(rcorr,2)))
    vecs.sort()
    print('Best combination for cluster detection : ',vecs[-1])
    borders, cluster_loc, mask_cluster, med_cluster, inside = find_borders(matrix, cross_valid_size, frac_affected, r_min=np.round(vecs[-1][-1],2), loc_comp=loc_comp) 
        
    cluster_complete = abs(cross_valid_size-(np.diff(cluster_loc)-1))<cross_valid_size*cv_rm/100*tresh_complete
    order_complete = np.where(cluster_complete)[0]
    mask_cluster_complete = np.zeros(len(matrix)).astype('bool')
    for i,j,k in zip(cluster_loc[0:-1],cluster_loc[1:],cluster_complete):
        if k:
            mask_cluster_complete[i:j+1] = True
    
    if Draw:
        plt.imshow(matrix)
    med_cluster = []
    for j,k in zip(cluster_loc[0:-1]-0.5,cluster_loc[1:]-0.5):
        if (k-j)>cluster_min_size:
            med_cluster.append(np.nanmedian(abs(matrix)[int(j+0.5):int(k+0.5),int(j+0.5):int(k+0.5)]))
      
    signi = [(i,j,k) for i,j,k in zip(1-np.isnan(med_cluster).astype(int),med_cluster,np.arange(len(med_cluster)))]
    signi.sort()
    nb = [len(signi),selection][int(selection<len(signi))]
    
    order_signi = np.array([s[-1] for s in signi[::-1][0:selection]])
    cluster_signi = np.zeros(len(signi)).astype('bool')
    cluster_signi[order_signi] = True

    if Draw:
        for j,k,i in zip(cluster_loc[0:-1]-0.5,cluster_loc[1:]-0.5,cluster_signi):
            if i:
                plt.plot([j,j],[j,k],color='w')
                plt.plot([k,k],[j,k],color='w')
                plt.plot([j,k],[j,j],color='w')
                plt.plot([j,k],[k,k],color='w')  
    
    cluster_signi[order_complete] = False
    
    return borders, cluster_loc, mask_cluster, med_cluster, cluster_signi, mask_cluster_complete

def block_matrix_iter(coeff, cross_valid_size, frac_affected, cv_rm, var_kept, selection, loc_comp):
        
    cluster_min_size = np.round(cross_valid_size*frac_affected,0)
    
    borders, cluster_loc, mask_cluster, med_cluster, cluster_signi, mask_cluster_complete = find_borders_it(coeff.matrix_corr.copy(),cross_valid_size, frac_affected,cv_rm,Draw=True,selection=selection,loc_comp=loc_comp)
    
    var_classified = coeff.name_liste[mask_cluster_complete]
    print('Variable classified : %.0f'%(len(var_classified)))
    
    mapping = np.arange(len(coeff.matrix_corr.copy()))[mask_cluster]
    new_borders = find_nearest(mapping,np.array(borders)[:,0])[0]
    
    mask_cluster_signi = np.zeros(len(mapping)).astype('bool')
    for j,k,i in zip(cluster_loc[0:-1]-0.5,cluster_loc[1:]-0.5,cluster_signi):
        if (k-j)>cluster_min_size:
            if i:
                mask_cluster_signi[int(j+0.5):int(k+0.5)] = 1
                
    mask_cluster_signi = mask_cluster_signi.astype('bool')
    mapping2 = np.arange(len(mapping))[mask_cluster_signi]
    new_borders = np.unique(find_nearest(mapping2,new_borders)[0])
    coeff.r_matrix(name=var_kept[mask_cluster][mask_cluster_signi],absolute=True,Plot=False,rm_diagonal=True)   
    
    x,y = np.meshgrid(np.arange(len(mapping2)),np.arange(len(mapping2))) ; x = np.ravel(x) ; y = np.ravel(y)
    z = np.ravel(abs(coeff.matrix_corr))
    save = grid_binning_slow(new_borders,new_borders,x,y,z,Draw=False)
    
    block_order2,dust = block_matrix2(save[1][2].copy())
    
    vec_ordered = var_kept[mask_cluster][mask_cluster_signi]
    
    new_vec_ordered = []
    for j in block_order2:
        new_vec_ordered.append(vec_ordered[new_borders[j]:new_borders[j+1]])
    new_vec_ordered = np.hstack(new_vec_ordered)
    new_vec_ordered = np.hstack([var_classified,new_vec_ordered])
    final_vec_ordered = np.hstack([new_vec_ordered,var_kept[~np.in1d(var_kept,new_vec_ordered)]])
    
    coeff.r_matrix(name=final_vec_ordered,absolute=True,Plot=False,rm_diagonal=True) 
    
    return coeff, final_vec_ordered

def convert_to_fits(files, ins='HARPN',kw_wave='wave', kw_flux='flux', kw_flux_err = None, ref='air', snr_ref=300):
    reference = fits.open('/Users/cretignier/Documents/Python/Material/r.ESPRESSO_S1D_A_REFERENCE.fits')
    files = np.sort(glob.glob(files))
    directory = '/'.join(files[0].split('/')[:-1])
    last_dir = directory.split('/')[-1]
    
    nb_files = len(files)
    print('Number of files detected : %.0f'%(nb_files))

    os.system('mkdir '+directory.replace(last_dir,ins))    
    os.system('mkdir '+directory.replace(last_dir,ins+'/DACE_TABLE'))
    
    zero = np.zeros(nb_files)
    reference2 = pd.read_csv('/Users/cretignier/Documents/Python/Material/Dace_extracted_table.csv',index_col=0)
    zero = zero*np.ones(len(np.array(reference2.columns)))[:,np.newaxis]
    new_tab = pd.DataFrame(zero.T,columns=reference2.columns)
    
    counter=-1
    for f in tqdm(files):
        counter+=1
        ext = f.split('.')[-1]
        if ext=='csv':
            file = pd.read_csv(f)            
            wave = file[kw_wave]
            flux = file[kw_flux]
            if kw_flux_err is not None:
                flux_err = file[kw_flux_err]  
            else:
                flux_err = np.sqrt(abs(flux))
        
        elif ext=='npz':
            file = np.load(f)
            wave = file[kw_wave]
            flux = file[kw_flux]
            if kw_flux_err is not None:
                flux_err = file[kw_flux_err]  
            else:
                flux_err = np.sqrt(abs(flux))
                flux_err[flux<1] = 1

        elif ext=='p':
            file = pd.read_pickle(f) 
            wave = file[kw_wave]
            flux = file[kw_flux]
            if kw_flux_err is not None:
                flux_err = file[kw_flux_err]  
            else:
                flux_err = np.sqrt(abs(flux))
        
        elif ext=='txt':
            file = np.loadtxt(f)
            wave = file[:,kw_wave]
            flux = file[:,kw_flux]
            
            if kw_flux_err is not None:
                flux_err = file[:,kw_flux_err]  
            else:
                flux_err = np.sqrt(abs(flux)) 
        
        if ref=='air':
            wave_air = wave
            wave_void = conv_air_void(wave_air)
        else:
            wave_void = wave
            wave_air = conv_void_air(wave_void)

        data = np.rec.array([(i1,i2,i3,i4,i5) for i1,i2,i3,i4,i5 in zip(wave_void,wave_air,flux,flux_err,np.zeros(len(flux)))],
                            formats='float64,float64,float64,float64,float32',
                            names='wavelength,wavelength_air,flux,error,quality')
        
        reference[1] = fits.BinTableHDU(data, header=reference[1].header, name=reference[1].name)
        
        reference.writeto(f.replace('.'+ext,'.fits'), overwrite=True)

        new_name = f.replace('.'+ext,'.fits').replace(last_dir,last_dir+'/fits_output')
        
        new_tab.loc[counter,'raw_file'] = new_name.split('/')[-1]
        new_tab.loc[counter,'fileroot'] = new_name
        new_tab.loc[counter,'rjd'] = counter
        new_tab.loc[counter,'mjd'] = counter
    
    os.system('mkdir '+directory+'/fits_output')
    
    os.system('mv '+directory+'/*.fits '+directory+'/fits_output')
    new_tab.to_csv(directory.replace(last_dir,ins+'/DACE_TABLE')+'/Dace_extracted_table.csv')
    
def filter_harmonics(table,treshold=0.05,verbose=True):
    periods = np.array(table['period'])
    vec = np.arange(len(periods))
    harm = vec[1:]+1

    save = {}
    for v in vec:
        mask = (vec==v)
        ref_p = periods[mask]
        other = periods[~mask]
        nb_h=0
        for h in harm:
            if sum(abs(ref_p/h-other)/other<treshold):
                nb_h+=1
            else:
                break
        save[ref_p[0]] = nb_h

    nb_harm = list(save.values())
    if np.sum(nb_harm):
        loc = np.argmax(nb_harm)
        match = match_nearest(periods,list(save.keys())[loc]/np.arange(2,np.max(nb_harm)+2))
        remove_raw = np.zeros(len(vec)).astype('bool')
        remove_raw[match[:,0].astype('int')] = True
        kept_raw = ~remove_raw
        if verbose:
            print('\n [INFO] planets :\n')
            print(table[remove_raw])
            print('\n detected as harmonics of :\n')
            print(table.iloc[[loc]])
        table = table[kept_raw]
    table.index = np.array(['peak%.0f'%(i) for i in np.arange(1,1+len(table))])
    return table
                
def mytqdm(array): #because of issue on lesta with tqdm
    return array

def show_transits(T0,period,color='k'):
    ax = plt.gca()
    xlim = ax.get_xlim()

    all_T0 =  T0 + np.arange(-10000,10000)*period
    all_T0 = all_T0[(all_T0>xlim[0])&(all_T0<xlim[1])]

    for t in all_T0:
        plt.axvline(x=t,lw=1,color=color)


def indicate_transit(seasons_species, transit_in, jdb_t0, color='k',ls=['-','-.',':'],orientation='h'):
    val,borders = clustering(seasons_species,0.5,0.5)
    val,borders2 = clustering(transit_in,0.5,0.5)

    for b in borders[:-1,1]:
        if orientation=='h':
            plt.axhline(y=b,color='k',ls=ls[0])
        else:
            plt.axvline(x=b,color='k',ls=ls[0])

    for b2 in borders2[:-1,1]:
        if orientation=='h':
            plt.axhline(y=b2,color='k',ls=ls[1])
        else:
            plt.axvline(x=b2,color='k',ls=ls[1])

def text_search_and_replace(text, search, replace, pre=' = ', after='#'):
    loc,dust = string_contained_in(text,search)
    if np.sum(loc)!=1:
        print(' [ERROR] This element appear more than once in the text')
        print(dust)
    else:
        l = np.where(loc)[0][0]
        old_text = text[l].split(pre)[-1].split(after)[0]
        text[l] = text[l].replace(old_text,replace)
    return text


def perc(array,percentile):
    return np.nanpercentile(np.ravel(array),percentile)


def git_push(repo_path, commit_message="Auto-commit from script"):
    original_cwd = os.getcwd()
    try:
        os.chdir(repo_path)
        os.system("git add .")
        os.system(f'git commit -m "{commit_message}"')
        os.system("git push")
        print("[OK] Git push complete.")
    except:
        pass
    
    os.chdir(original_cwd)

def git_fetch_and_pull(repo_path):
    original_cwd = os.getcwd()
    try:
        os.chdir(repo_path)
        os.system("git fetch")
        os.system("git pull")
        print("[OK] Git fetch and pull completed.")
    except:
        pass
    
    os.chdir(original_cwd)

def rsync_FINCH(commit_message="Auto-commit from script"):
    os.system('cp -rf /Users/cretignier/Documents/Python/FINCH /Users/cretignier/Documents/GitHub/')
    git_push('/Users/cretignier/Documents/GitHub/FINCH/',commit_message=commit_message)

def rsync_SNAKY(commit_message="Auto-commit from script"):
    
    os.system('cp -rf /Users/cretignier/Documents/Python/SNAKY /Users/cretignier/Documents/GitHub/')
    #split_compiler('/Users/cretignier/Documents/GitHub/SNAKY/Material_snaky/template_star_ATLAS_3800_7000.npy',axis='Y')
    os.system('rm /Users/cretignier/Documents/GitHub/SNAKY/Material_snaky/*.*')
    os.system('rm -r /Users/cretignier/Documents/GitHub/SNAKY/Material_snaky/MASK_CCF/')
    
    with open("/Users/cretignier/Documents/GitHub/SNAKY/Material_snaky/README.txt", "w") as f:
        f.write("Download the repository from https://doi.org/10.5281/zenodo.20659152 \n\nor \n\nrun the snaky_install.py code.\n")

    git_push('/Users/cretignier/Documents/GitHub/SNAKY/',commit_message=commit_message)

def rsync_YARARA_public(commit_message="Auto-commit from script"):

    os.makedirs('/Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/', exist_ok=True)

    files = [
        'Animation_ID.py',
        'trigger*.py',
        'dace*py',
        #'Finch*.py',
        'import_main*.py',
        'KitCat.py',
        'my_*.py',
        'Rassine_*.py',
        'setup_*.py',
        #'THE_TCS*.py',
        'SG_G_P_SIM*.py',
        'yarara_compile.py',
        'yarara_tree.py',
        'yarara_install.py']

    for f in files:
        os.system('cp /Users/cretignier/Documents/GitHub/YARARA/Python/'+f+' /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/')

    for f in ['my_audio_tools.py','my_photometric_tools.py']:
        os.system('rm /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/'+f)
    
    directories = [
        'ardent',
        'arve',
        'Bezier',
        'Boo',
        'VALD',
        'l1periodogram',
        'build',
        'MASK_CCF',
        'waipy',
        'jadeR',
        'references',
        'SNAKY',
        'TACS',
        'FINCH',
        'Material_compile',
    ]

    for d in directories:
        os.system('cp -rf /Users/cretignier/Documents/GitHub/YARARA/Python/'+d+' /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/')

    for d in ['l1periodogram']:
        os.system('cp -rf /Users/cretignier/Documents/Python/'+d+' /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/')

    os.system('rm -rf /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/Material')

    os.system('rm -rf /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/SNAKY/Snaky_data/')
    os.system('rm -rf /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/SNAKY/Material_snaky')
    os.system('rm -rf /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/SNAKY/src_snaky/__pycache__')

    os.system('rm -rf /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/TACS/THE_TCS*.py')
    os.system('rm -rf /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/TACS/TACS_Material/PRIVATE*.csv')
    os.system('rm -rf /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/TACS/TACS_Material/SNAKY*.csv')
    os.system('rm -rf /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/TACS/TACS_Material/THE_Master_table_v*.csv')
    os.system('rm -rf /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/TACS/TACS_Material/SNAKY*.npy')
    os.system('rm -rf /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/TACS/TACS_Material/Lightcurves*.npz')
    os.system('rm -rf /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/TACS/TACS_Material/RV_stars*.csv')

    os.makedirs('/Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/database/KEPLERIAN/', exist_ok=True)
    os.makedirs('/Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/database/SIMBAD/', exist_ok=True)

    table1 = {'TOI4499':pd.read_pickle('/Users/cretignier/Documents/Python/database/KEPLERIAN/table_keplerians.p')['TOI4499']}
    pickle.dump(table1,open('/Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/database/KEPLERIAN/table_keplerians.p','wb'))

    table2 = {'TOI4499':pd.read_pickle('/Users/cretignier/Documents/Python/database/KEPLERIAN/table_transits.p')['TOI4499']}
    pickle.dump(table2,open('/Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/database/KEPLERIAN/table_transits.p','wb'))

    table3 = {'TOI4499':pd.read_pickle('/Users/cretignier/Documents/Python/database/SIMBAD/table_stars.p')['TOI4499']}
    pickle.dump(table3,open('/Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/database/SIMBAD/table_stars.p','wb'))

    os.system('cp /Users/cretignier/Documents/Python/calculate_RV_line_by_line3.cpython-313-darwin.so /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python')
    os.system('cp /Users/cretignier/Documents/Python/periodogram_new3.cpython-313-darwin.so /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python')
    os.system('cp /Users/cretignier/Documents/Python/periodogram_new.c /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python')
    os.system('cp /Users/cretignier/Documents/Python/calculate_RV_line_by_line_Bouchy.c /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python')
    os.system('rm /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/Python/l1periodogram/l1_periodogram_tutorial_I.ipynb')

    os.system('rm /Users/cretignier/Documents/GitHub/YARARA_PUBLIC/.DS_Store')

    git_push('/Users/cretignier/Documents/GitHub/YARARA_PUBLIC/')

def rsync_YARARA(commit_message="Auto-commit from script"):

    files = ['run_*.s']

    for f in files:
        os.system('cp /Users/cretignier/Documents/Python/'+f+' /Users/cretignier/Documents/GitHub/YARARA/Python/')

    directories = [
        'ardent',
        'arve',
        'Bezier',
        'Boo',
        'VALD',
        'l1periodogram',
        'build',
        'MASK_CCF',
        'waipy',
        'jadeR',
        'references',
        'Material_compile',
        'SNAKY',
        'FINCH',
        'TACS',
    ]

    for d in directories:
        os.system('cp -rf /Users/cretignier/Documents/Python/'+d+' /Users/cretignier/Documents/GitHub/YARARA/Python/')

    split_compiler('/Users/cretignier/Documents/GitHub/YARARA/Python/SNAKY/Material_snaky/template_star_ATLAS_3800_7000.npy',axis='Y')
    os.system('rm /Users/cretignier/Documents/GitHub/YARARA/Python/SNAKY/Material_snaky/template_star_ATLAS_3800_7000.npy')

    os.system('cp /Users/cretignier/Documents/Python/*.py /Users/cretignier/Documents/GitHub/YARARA/Python')
    os.system('cp -rf /Users/cretignier/Documents/Python/Material_compile /Users/cretignier/Documents/GitHub/YARARA/Python')
    git_push('/Users/cretignier/Documents/GitHub/YARARA/',commit_message=commit_message)

def pull_YARARA():
    git_fetch_and_pull('/Users/cretignier/Documents/GitHub/YARARA/')
    
    files2 = glob.glob('/Users/cretignier/Documents/GitHub/YARARA/Python/*.py')    
    for f in files2:
        os.system('cp '+f+' /Users/cretignier/Documents/Python/')
    
    os.system('cp /Users/cretignier/Documents/GitHub/YARARA/Python/run_*.s /Users/cretignier/Documents/Python/')

    files2 = glob.glob('/Users/cretignier/Documents/GitHub/YARARA/Python/Material_compile/*')
    for f in files2:
        os.system('cp '+f+' /Users/cretignier/Documents/Python/Material_compile')

    directories = [
        'FINCH',
        'SNAKY',
        'TACS',
        'ardent',]
    
    for d in directories:
        os.system('rm -rf /Users/cretignier/Documents/Python/'+d)
        os.system('cp -rf /Users/cretignier/Documents/GitHub/YARARA/Python/'+d+' /Users/cretignier/Documents/Python/')

    #build
    os.chdir('/Users/cretignier/Documents/Python/SNAKY/src_snaky/')
    os.system('python snaky_build.py')
    os.chdir('/Users/cretignier/Documents/Python/')

def rsync_TACS(private=True,commit_message="Auto-commit from script"):    
    os.system('cp -rf /Users/cretignier/Documents/Python/TACS /Users/cretignier/Documents/GitHub')
    
    for i in ['THE_DACE','THE_YARARA','THE_EXPRES']:
        a = pd.read_csv('/Users/cretignier/Documents/GitHub/TACS/TACS_Material/'+i+'.csv',index_col=0)
        a[0:2].to_csv('/Users/cretignier/Documents/GitHub/TACS/TACS_Material/'+i+'.csv')

    if private:
        os.system('rm -f /Users/cretignier/Documents/GitHub/TACS/TACS_Material/*PRIVATE*')
    
    os.system('rm -f /Users/cretignier/Documents/GitHub/TACS/TACS_OUTPUT/TAB_SCHEDULER/*.csv')
    os.system('rm -f /Users/cretignier/Documents/GitHub/TACS/TACS_OUTPUT/TAB_SCHEDULER/*.png')
    
    git_push('/Users/cretignier/Documents/GitHub/TACS/',commit_message=commit_message)

#def rsync_from_lesta(path_lesta='/hpcstorage/cretigni/Yarara/HD666/data/s1d/YARARA_LOGS', path_output=None, entry1='1', entry2='1'):
def rsync_from_lesta(path_lesta='/srv/scratch/cretigni/Yarara/HD666/data/s1d/YARARA_LOGS', path_output=None, entry1='1', entry2='1'):
    if path_output is None:
        path_output = '.'
    #os.system('rsync -av --progress -e "ssh -A cretigni@login0'+str(entry1) +'.astro.unige.ch ssh" cretigni@lesta0'+str(entry2)+':'+path_lesta+' '+path_output)
    os.system('rsync -av --progress -e "ssh -A cretigni@login0'+str(entry1) +'.astro.unige.ch ssh" cretigni@bonsai0'+str(entry2)+':'+path_lesta+' '+path_output)

def rsync_from_oxford(path_lesta='/mnt/zfsusers/cretigni/AU_mic', path_output=None):
    os.system('ping -c 2 -s 999 glamdring.physics.ox.ac.uk')
    if path_output is None:
        path_output = '.'
    os.system('rsync -av --progress cretigni@glamdring.physics.ox.ac.uk:'+path_lesta+' '+path_output)


def get_correlation_sign(vec1,vec2):
    coeff = np.polyfit(vec1,vec2,1)
    return int(np.sign(coeff[0]))

def matrix_inverse(M):
    return np.linalg.pinv(M)
#http://caeinaction.wordpress.com/2009/11/02/solving-banded-matrices-with-scipy-part-i/

def solve_tridiagonal(A, D):
    # Find the diagonals
    ud = np.insert(np.diag(A,1), 0, 0) # upper diagonal
    d = np.diag(A) # main diagonal
    ld = np.insert(np.diag(A,-1), len(d)-1, 0) # lower diagonal
    ab = np.matrix([ud,d,ld])
    return solve_banded((1, 1), ab, D )

def read_fits(files):
    """ESPRESSO format"""
    matrix = []
    for f in files:
        f_open = fits.open(f)
        matrix.append(f_open[1].data)
    matrix = np.array(matrix)
    return matrix

def read_fits_blaze(files):
    """ESPRESSO format"""
    matrix = []
    for f in files:
        f_open = fits.open(f)
        matrix.append(f_open[1].data)
    matrix = np.array(matrix)
    return matrix

def read_fits_fspectrum(files):
    """ESPRESSO format"""
    matrix = []
    matrix_std = []
    for f in files:
        f_open = fits.open(f)
        matrix.append(f_open[1].data)
        matrix_std.append(f_open[2].data)
    matrix = np.array(matrix)
    matrix_std = np.array(matrix_std)
    return matrix, matrix_std

def read_fits_order_profile(files):
    """ESPRESSO format"""
    matrix = []
    for f in files:
        f_open = fits.open(f)
        matrix.append(f_open[1].data)
    matrix = np.array(matrix)
    return matrix

def read_fits_wave_matrix(files):
    """ESPRESSO format"""
    matrix = []
    for f in files:
        f_open = fits.open(f)
        matrix.append(f_open[1].data)
    matrix = np.array(matrix)
    return matrix

def read_fits_dll(files):
    """ESPRESSO format"""
    matrix = []
    for f in files:
        f_open = fits.open(f)
        matrix.append(f_open[1].data)
    matrix = np.array(matrix)
    return matrix


def gray_rotation(vl=1,epsilon=0.6,color='k', Plot=False, vgrid=None):
    """Rotational broadening kernel for linear CLV law"""
    if vgrid is None:
        vgrid = np.linspace(-1,1,201)*vl
    c1 = (2*(1-epsilon))/(np.pi*vl*(1-epsilon/3))
    c2 = (0.5*np.pi*(epsilon))/(np.pi*vl*(1-epsilon/3))

    profile1 = c1*(1-(vgrid/vl)**2)**(0.5)
    profile2 = c2*(1-(vgrid/vl)**2)

    profile1[abs(vgrid)>vl] = 0
    profile2[abs(vgrid)>vl] = 0

    norm = np.sum(profile1+profile2)

    if Plot:
        plt.figure('kernel_rot')
        plt.plot(vgrid,profile1,color=color,ls='--')
        plt.plot(vgrid,profile2,color=color,ls=':')
        plt.plot(vgrid,profile1+profile2,color=color,ls='-')

    return (profile1+profile2)/norm

def _flatten_dict(d, parent_key=""):
    items = {}
    for k, v in d.items():
        new_key = f"{parent_key}/{k}" if parent_key else k
        if isinstance(v, dict):
            items.update(_flatten_dict(v, new_key))
        else:
            items[new_key] = v
    return items

def _unflatten_dict(d):
    result = {}
    for key, value in d.items():
        parts = key.split("/")
        cur = result
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = value
    return result

def save_nested_dict_npz(d, filename):
    flat = _flatten_dict(d)
    np.savez(filename, **flat)

def load_nested_dict_npz(filename):
    data = np.load(filename, allow_pickle=True)
    return _unflatten_dict({k: data[k] for k in data.files})

if False:
    #decorateur

    def chronometre(func):
        def wrapper(*args, **kwargs):
            start = time.time()
            result = func(*args, **kwargs)
            end = time.time()
            print(f"Durée : {end - start:.4f} secondes")
            return result
        return wrapper

    @chronometre
    def traitement_lourd():
        time.sleep(2)  # Simule un calcul lourd
        print("Traitement terminé !")


