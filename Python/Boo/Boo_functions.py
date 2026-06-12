"""
@author: Cretignier Michael 
@university University of Geneva
"""

import os
import pickle
import time

import astropy.time as Time
import Boo_variables as byv
import matplotlib.pylab as plt
import numpy as np
import pandas as pd
import psutil
from astropy import units as u
from colorama import Fore
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
import warnings

try:
    np.warnings.filterwarnings('ignore', category=RuntimeWarning)
except:
    warnings.filterwarnings('ignore', category=RuntimeWarning)

pickle_protocol_version = 5

#astronomical units

udeg = 1*u.deg 
uarcmin = 1*u.arcmin 

prop_cycle = plt.rcParams['axes.prop_cycle']
colors_cycle_mpl = prop_cycle.by_key()['color']

#monitoring

def print_ram(step=''):
    process = psutil.Process(os.getpid())
    mem_usage = process.memory_info().rss / (1024 * 1024)/1000  # Conversion en Mo

    print(Fore.CYAN +"\n [INFO] RAM used now (%s) : %.2f Go"%(str(step),mem_usage),Fore.RESET+'')

# statistical

def black_body_ratio(T0,teff,wave):
    if type(teff)==np.ndarray:
        planck_factor = (np.exp(byv.h_planck*byv.c_lum/(byv.k_boltz*T0*wave*1e-10))-1)/(np.exp(byv.h_planck*byv.c_lum/(byv.k_boltz*teff[:,np.newaxis]*wave*1e-10))-1)
    else:
        planck_factor = (np.exp(byv.h_planck*byv.c_lum/(byv.k_boltz*T0*wave*1e-10))-1)/(np.exp(byv.h_planck*byv.c_lum/(byv.k_boltz*teff*wave*1e-10))-1)
    return planck_factor

def tick_params(b=1,t=1,l=0,r=0):
    plt.tick_params(direction='inout',labelleft=l,labelright=r,labeltop=t,labelbottom=b,right=True,top=True)
    if r==1:
        ax = plt.gca()
        ax.yaxis.set_label_position("right")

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

def mad(array,axis=0,sigma_conv=True):
    """"""
    if axis == 0:
        step = abs(array-np.nanmedian(array,axis=axis))
    else:
        step = abs(array-np.nanmedian(array,axis=axis)[:,np.newaxis])
    return np.nanmedian(step,axis=axis)*[1,1.48][int(sigma_conv)]

def touch_dir(path):
    if not os.path.exists(path):
        os.system('mkdir -p '+path)

def pickle_dump(obj,obj_file,protocol=None):
    if protocol is None:
        protocol = pickle_protocol_version
    pickle.dump(obj, obj_file, protocol=protocol)

def touch_pickle(filename):
    if not os.path.exists(filename):
        pickle_dump({},open(filename,'wb'))
        return {}
    else:
        return pd.read_pickle(filename)

def string_contained_in(array,string,inv=False):
    array = np.array(array)
    split = np.array([len(i.split(string))-1 for i in array])
    mask = split.astype('bool')
    if inv:
        mask = ~mask
    return mask, array[mask]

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

def doppler_r(lamb,v):
    """Relativistic Doppler. Take (wavelength, velocity in [m/s]) and return lambda observed and lambda source"""
    button = False
    factor=np.sqrt((1+v/byv.c_lum)/(1-v/byv.c_lum))
    if type(factor)!=np.ndarray:
        button=True
        factor=np.array([factor])
    lambo=lamb*factor[:,np.newaxis]
    lambs=lamb*(factor**(-1))[:,np.newaxis]
    if button:
        return lambo[0],lambs[0]
    else:
        return lambo, lambs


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

def ndim_binning(
    array = 2*np.random.randn(2,5000), 
    bins = [np.linspace(-2,2,5),np.linspace(-2,2,2)], 
    border = 'both',
    method='mean',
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
        print('\n [INFO] Nb groups = %.0f'%(total_nb_bins))
        index_bin_no_nan = np.unique(index_bin)
        index_bin_no_nan = index_bin_no_nan[index_bin_no_nan==index_bin_no_nan]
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


def fit_line(matrice, x=[0,1000],y=[0,1000],width=10):
    mask = np.zeros(np.shape(matrice))
    slope = (y[1]-y[0])/(x[1]-x[0])
    offset = y[0]-slope*x[0]

    x2 = np.arange(np.shape(matrice)[1])
    for xi in x2:
        yi = xi*slope+offset
        ymin = int(yi-width*0.5)
        ymax = int(yi+width*0.5)
        if ymin<0:
            ymin=0
        if ymax>np.shape(matrice)[0]:
            ymax = np.shape(matrice)[0]
        if ymax<0:
            ymax=0
        mask[ymin:ymax,xi] = 1.0


    return mask
