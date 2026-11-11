#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 23 09:22:27 2024

@author: Michael Cretignier
"""

# =============================================================================
# Importing packages
# =============================================================================

import matplotlib.pylab as plt
import numpy as np
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA


def gaussian(x, cen, amp, offset, wid):
    """width the classical sigma (FWHM=2.355*sigma)"""
    return amp * np.exp(-(x-cen)**2 / (2*wid**2))+offset    

def mad(array,axis=0,sigma_conv=True):
    """"""
    if axis == 0:
        step = abs(array-np.nanmedian(array,axis=axis))
    else:
        step = abs(array-np.nanmedian(array,axis=axis)[:,np.newaxis])
    return np.nanmedian(step,axis=axis)*[1,1.48][int(sigma_conv)]

def fit_base_linear(tab, base_vec, ortho_to=None, offset=False):
    
    if len(base_vec):
        nb_vec = len(base_vec)
        if ortho_to is not None:
            base_vec = np.vstack([base_vec,ortho_to])
        if offset:
            base_vec = np.vstack([base_vec,np.ones(len(base_vec[0]))])

        coeff = np.linalg.lstsq(base_vec.T, tab,rcond=None)[0].T
        vec_fitted = np.dot(coeff,base_vec)

        if ortho_to is not None:
            coeff = coeff[:,0:nb_vec]
            base_vec = base_vec[0:nb_vec]
        
        vec_fitted = np.dot(coeff,base_vec)
    else:
        coeff = np.array([])
        vec_fitted = np.zeros(len(tab)) 

    return coeff,vec_fitted

def minmax(profile):
    profile -= np.min(profile)
    profile /= np.max(profile)
    profile -= np.mean(profile) 
    return profile

def transform_min_max(y):
    y = np.array(y).astype('float')
    y -= np.nanmin(y)
    y /= np.nanmax(y)
    return y    

def knee_detection(x,y): #from Satopaa et al., 2011 [2] https://towardsdatascience.com/detecting-knee-elbow-points-in-a-graph-d13fc517a63c
    
    x = transform_min_max(x)
    y = transform_min_max(y)
    
    if y[0]>y[-1]:
        y = 1-y
    
    d1 = abs(y - x)
    d2 = abs(x-y)/np.sqrt(2)
    
    diff_curve = d1-d2
    knee = np.argmax(diff_curve)
    
    return knee, x[knee]

def auto_smooth(vector):
    box = np.arange(5,len(vector)/5,2).astype('int')
    res = np.array([vector-savgol_filter(vector, b, 3) for b in box])

    s = box[knee_detection(box,np.std(res,axis=1))[0]]
    print('[INFO] Smoothing : %.0f'%(s))
    return savgol_filter(vector, s, 3)

def shift1d(profiles, x, shift):
    """shift values should be in units of x and x should be equidistant grid"""

    y = np.array(profiles).copy()
    rv = shift.copy()
    dx = np.median(np.diff(x))

    indices = np.arange(len(x))

    shift = np.round(rv/dx,0).astype('int')
    shift_res = rv-shift*dx

    mask_rv = abs(shift)>=len(x)
    y[mask_rv] = np.nan

    if sum(abs(shift)):
        indices2 = np.array([np.roll(indices,-s) for s in shift])
        y = np.array([np.roll(vec,-s) for vec,s in zip(y,shift)])

        mask = np.array([indices2>indices,indices2!=indices2,indices2<indices])
        del indices2

        mask_nan = np.array([mask[l][n] for n,l in enumerate(np.sign(shift)+1)])
        y[mask_nan] = np.nan
        del mask_nan,shift

    newx = x-shift_res[:,np.newaxis]
    shift_pos = shift_res>0
    shift_neg = shift_res<0

    del shift_res

    y[shift_pos] = np.hstack([(y[shift_pos,1:]-y[shift_pos,0:-1])/(newx[shift_pos,1:]-newx[shift_pos,0:-1])*(x[0:-1]-newx[shift_pos,1:])+y[shift_pos,1:],np.nan*np.ones(sum(shift_pos))[:,np.newaxis]])
    y[shift_neg] = np.hstack([np.nan*np.ones(sum(shift_neg))[:,np.newaxis],(y[shift_neg,1:]-y[shift_neg,0:-1])/(newx[shift_neg,1:]-newx[shift_neg,0:-1])*(x[1:]-newx[shift_neg,1:])+y[shift_neg,1:]])

    del newx

    return y

def template_matching(profiles, smooth=False, trend_degree=0, ddf=True):
    """First profile available from profiles[0] """
    profiles_minmax = profiles-np.min(profiles,axis=1)[:,np.newaxis]
    profiles_minmax = profiles_minmax/np.max(profiles_minmax,axis=1)[:,np.newaxis]

    pca = PCA(n_components=3, whiten=False)

    R = profiles_minmax.T
    pca.fit(R)
    vec = pca.components_.T     
    components = pca.transform(R).T 

    pca_profile = components[0]/np.mean(vec[:,0])
    pca_profile = minmax(pca_profile)

    dpca_profile = np.gradient(pca_profile)
    ddpca_profile = np.gradient(dpca_profile)
    if smooth:
        dpca_profile = auto_smooth(dpca_profile)
        pca_profile = minmax(np.cumsum(dpca_profile))

    trend = minmax(np.arange(len(pca_profile)).astype('float'))

    base_profile = [pca_profile, dpca_profile, ddpca_profile]
    if not ddf:
        base_profile = base_profile[0:-1]
    base_trend = [(trend)**i for i in range(trend_degree+1)]
    base_vec = np.array(base_profile+base_trend)
    coeff,vec_fitted = fit_base_linear(profiles.T, base_vec)

    shifts = coeff[:,1]/coeff[:,0]

    return coeff,vec_fitted,base_vec,shifts

def tiravel(profiles, smooth=False, trend_degree=0, ddf=True, Plot=False, iterations=3):
    if np.shape(profiles)[0]:
        profiles2 = profiles.copy()
        shifts_iter = np.zeros(len(profiles2))
        vmin = np.nanpercentile(profiles2,5)
        vmax = np.nanpercentile(profiles2,95)
        if Plot:
            plt.figure('tiravel',figsize=(10,8))
        for iteration in range(iterations):
            coeff, vec_fitted, base_vec, shifts = template_matching(profiles2, smooth=smooth, trend_degree=trend_degree, ddf=ddf)
            shifts_iter += shifts
            if Plot:
                plt.subplot(2,iterations,1+iteration)
                plt.imshow(profiles2,aspect='auto',vmin=vmin,vmax=vmax)
                plt.subplot(4,iterations,2*iterations+1+iteration)
                plt.plot(profiles2.T,alpha=0.1)
                plt.plot(vec_fitted.T,alpha=0.01,color='k')
                if not iteration:
                    plt.subplot(4,iterations,3*iterations+1+iteration) ; ax = plt.gca()
                else:
                    plt.subplot(4,iterations,3*iterations+1+iteration,sharey=ax)
                plt.plot((profiles2-vec_fitted).T,alpha=0.01,color='k')
            profiles2 = shift1d(profiles2,np.arange(np.shape(profiles)[1]),-shifts)
            mask_nan = profiles2!=profiles2
            profiles2[mask_nan] = profiles[mask_nan].copy()
            coeff,vec_fitted = fit_base_linear(profiles2.T, base_vec)
            profiles2[mask_nan] = vec_fitted[mask_nan]
        
        vec_fitted = shift1d(vec_fitted,np.arange(np.shape(profiles)[1]),shifts_iter)
        
        mean_coeff = np.mean(coeff,axis=0)
        med_coeff = np.median(coeff,axis=0)
        mod_coeff = []
        for c in coeff.T:
            a,b = np.histogram(c,bins=30)
            b = 0.5*(b[1:]+b[0:-1])
            mod_coeff.append(b[np.argmax(a)])
        mod_coeff = np.array(mod_coeff)
        
        if Plot:
            plt.figure('tiravel2')
            plt.plot(profiles.T,color='k',alpha=0.01)
            plt.plot(base_vec[0]*mean_coeff[0] + mean_coeff[2+int(ddf)])
            plt.plot(base_vec[0]*med_coeff[0] + med_coeff[2+int(ddf)])
            plt.plot(base_vec[0]*mod_coeff[0] + mod_coeff[2+int(ddf)])
        
        master_profile = base_vec[0]*mod_coeff[0] + mod_coeff[2+int(ddf)]

        return coeff,vec_fitted,base_vec,shifts_iter,master_profile
    else:
        return np.zeros(np.shape(profiles)[1])*np.nan


if False:

    profile = cluster_means['E']
    p = profile[10:-10]
    p = minmax(p)

    p = gaussian(np.arange(-10,10.1,0.1),0,1,0,2)

    def affine(p2,x0=0,y0=0,sy=1):
        p = p2.copy()
        p *= sy
        p = np.roll(p,-x0)
        p += y0
        return p

    y0 = np.random.randn(1000)*0.5
    vm = 10
    x0 = np.random.choice(np.arange(-vm,vm+1),1000,replace=True)
    sy = np.random.rand(1000)*4+2

    profiles = np.array([affine(p,x0=a,y0=b,sy=c) for a,b,c in zip(x0,y0,sy)])
    profiles += np.random.randn(np.shape(profiles)[0],np.shape(profiles)[1])*0.01

    #profiles = act_profiles[labels=='E']
    #coeff, vec_fitted, base_vec, shifts = template_matching(profiles, smooth=False, trend_degree=0, ddf=True)
    coeff, vec_fitted, base_vec, shifts, comp1 = tiravel(profiles, smooth=False, trend_degree=0, ddf=True, Plot=True)

    plt.figure(figsize=(6,12))
    plt.subplot(len(base_vec),1,1)
    plt.plot(minmax(np.mean(profiles,axis=0)),color='k')
    for n,p in enumerate(base_vec):
        plt.plot(p)
        if n!=(len(base_vec)-1):
            plt.subplot(len(base_vec),1,n+2)

    plt.figure(figsize=(6,10))
    plt.subplot(2,1,1)
    plt.title('Profiles = (%.0f x %.0f) computed in %.0f ms'%(np.shape(profiles)[0],np.shape(profiles)[1],204))
    plt.plot(profiles.T,alpha=0.3)
    plt.plot(vec_fitted.T,color='k',alpha=0.1)
    plt.plot(comp1,color='r',lw=2)
    plt.subplot(2,1,2)
    plt.plot((profiles-vec_fitted).T,color='k',alpha=0.01)

    plt.figure(figsize=(14,5))
    plt.subplot(1,3,1) ; plt.scatter(x0,shifts-x0,alpha=0.4,c=coeff[:,2],cmap='jet') ; plt.grid() ; plt.title('Shift') ; plt.xlabel('Injected') ; plt.ylabel('Recovered - Injected') ; plt.axhline(y=-np.mean(x0),color='k')
    plt.subplot(1,3,2) ; plt.scatter(y0,coeff[:,-1]-y0,alpha=0.4,c=sy,cmap='jet') ; plt.grid() ; plt.title('Offset') ; plt.xlabel('Injected') ; plt.ylabel('Recovered - Injected') ; plt.axhline(y=0,color='k')
    plt.subplot(1,3,3) ; plt.scatter(sy,coeff[:,0]-sy,alpha=0.4,c=sy,cmap='jet') ; plt.grid() ; plt.title('Amplitude') ; plt.xlabel('Injected') ; plt.ylabel('Recovered - Injected') ; plt.axhline(y=0,color='k')
    plt.subplots_adjust(left=0.06,right=0.96,wspace=0.35)

