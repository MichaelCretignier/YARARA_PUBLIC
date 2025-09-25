#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 16 10:24:29 2020

@author: cretignier
"""

import os
import sys

import matplotlib.pylab as plt
import numpy as np
import pandas as pd
from kepmodel import rv as rvm
from lmfit import Model, Parameters
from scipy.interpolate import interp1d

import dace_summary_functions as syf

rvmodel = rvm.RvModel  
from kepmodel import tools as ktools
from spleaf import term

spleaf_version = 'new'

# =============================================================================
# tableXY
# =============================================================================

class tableXY(object):
    def __init__(self, x, y, *yerr):
        self.stats = pd.DataFrame({},index=[0])
        self.y = np.array(y)  #vector of y

        if x is None:# for a fast table initialisation
            x = np.arange(len(y))
        self.x = np.array(x)  #vector of x
        
        try:
            np.sum(self.y) 
        except: #in case of None
            self.y = np.zeros(len(self.x))
            yerr = [np.ones(len(self.y))]
                
        if len(x)!=len(y):
            print('X et Y have no the same lenght')

        if len(yerr)!=0:
            if len(yerr)==1:
                self.yerr = np.array(yerr[0])
                self.yerr[self.yerr<0] = np.nan
                self.xerr =  np.zeros(len(self.x))
            elif len(yerr)==2:
                self.xerr = np.array(yerr[0])
                self.xerr[self.xerr<0] = np.nan
                self.yerr = np.array(yerr[1])
                self.yerr[self.yerr<0] = np.nan                
        else :
            if sum(~np.isnan(self.y.astype('float'))):
                self.yerr = np.ones(len(self.x))*syf.mad(syf.rm_outliers(self.y.astype('float'),m=2,kind='sigma')[1])
                if not np.sum(abs(self.yerr)):
                    self.yerr = np.ones(len(self.x))
            else:
                self.yerr = np.ones(len(self.x))
            self.xerr =  np.zeros(len(self.x))
    
    def recenter(self, who='both',weight=False):
        if (who=='X')|(who=='both')|(who=='x'):
            self.xmean = np.nanmean(self.x)
            self.x = self.x - np.nanmean(self.x)
        if (who=='Y')|(who=='both')|(who=='y'):
            self.ymean = np.nanmean(self.y)
            self.y = self.y - np.nanmean(self.y)    
    
    def copy(self):
        return tableXY(self.x.copy(),self.y.copy(),self.xerr.copy(),self.yerr.copy())

    def null(self):
        self.yerr = 0*self.yerr

    def not_null(self):
        if sum(abs(self.yerr)):
            self.yerr[self.yerr==0] = np.min(self.yerr[self.yerr!=0])
        else:
            self.yerr+=1

    def rm_outliers(self, who='Y', m=2, kind='inter', bin_length=0, replace=True):
        vec = self.copy()
        if bin_length:
            self.night_stack(bin_length=bin_length,replace=False)
            vec_binned = self.stacked.copy()
        else:
            vec_binned = self.copy()
            
        if who=='Xerr':
            mask = syf.rm_outliers(self.xerr, m=m, kind=kind)[0]
            vec_binned = vec_binned.xerr
            vec = vec.xerr
        if who=='Yerr':
            mask = syf.rm_outliers(self.yerr, m=m, kind=kind)[0]
            vec_binned = vec_binned.yerr
            vec = vec.yerr
        if who=='Y':
            mask = syf.rm_outliers(self.y, m=m, kind=kind)[0]
            vec_binned = vec_binned.y
            vec = vec.y
        if who=='X':
           mask = syf.rm_outliers(self.x, m=m, kind=kind)[0]
           vec_binned = vec_binned.x
           vec = vec.x
         
        if bin_length:
            outputs = syf.rm_outliers(vec_binned,m=m,kind=kind,return_borders=True)
            mask = (vec>=outputs[-1])&(vec<=outputs[-2])
           
        if who =='both':
            mask = syf.rm_outliers(self.x, m=m, kind=kind)[0] & syf.rm_outliers(self.y, m=m, kind=kind)[0] 
        self.mask = mask
        if replace:
            self.x = self.x[mask]
            self.y = self.y[mask]
            self.yerr = self.yerr[mask]
            self.xerr = self.xerr[mask]

    def masked(self,mask,replace=True):
        if replace:
            self.x = self.x[mask]
            self.y = self.y[mask]
            self.xerr = self.xerr[mask]
            self.yerr = self.yerr[mask]
        else:
            return tableXY(self.x[mask],self.y[mask],self.xerr[mask],self.yerr[mask])
        
    def binning(self, bin_width, db=0, replace=False, debug = False):
        self.yerr[self.yerr==np.inf] = 1000*self.yerr[self.yerr!=np.inf].max()
        mini = self.x.min() ; maxi =self.x.max() 
        binning = np.arange(mini+db,maxi,bin_width)
        if debug:
            print(binning,bin_width)
        self.binx = binning+bin_width/2
        t = (self.x[:,np.newaxis]<self.binx+bin_width/2.)*(self.x[:,np.newaxis]>self.binx-bin_width/2.)
        Y = self.y[:,np.newaxis]*t ; Yerr = self.yerr[:,np.newaxis]*t
        Yerr[Yerr==0] = np.inf ; Wy = 1/Yerr**2
        
        summing = np.sum(Wy,axis=0)
        summing[summing==0] = np.nan
        new_y = np.sum(Y*Wy,axis=0)/summing
        new_yerr = 1/np.sqrt(summing)

        nb_per_bin = np.sum(t,axis=0)

        self.binnb = np.array(nb_per_bin)
        self.binxerr = np.ones(len(self.binx))*bin_width/2. 
        self.biny = new_y
        self.binyerr = new_yerr


        mask = ~np.isnan(self.binx)&~np.isnan(self.biny)&~np.isnan(self.binyerr)&~np.isnan(self.binxerr)
        self.binx = self.binx[mask]
        self.biny = self.biny[mask]
        self.binxerr = self.binxerr[mask]
        self.binyerr = self.binyerr[mask]
        
        self.binned = tableXY(self.binx,self.biny,self.binxerr,self.binyerr)
        
        if replace==True:
            self.x_backup = self.x.copy()
            self.y_backup = self.y.copy()
            self.xerr_backup = self.xerr.copy()
            self.yerr_backup = self.yerr.copy()
            self.x = self.binx
            self.y = self.biny
            self.xerr = self.binxerr
            self.yerr = self.binyerr

    def interpolate(self, new_grid = 'auto', method = 'cubic', replace = True, interpolate_x=True, fill_value='extrapolate'):
        
        if type(new_grid)==str:
            new_grid = np.linspace(self.x.min(),self.x.max(),10*len(self.x))
        if type(new_grid)==int:
            new_grid = np.linspace(self.x.min(),self.x.max(),new_grid*len(self.x))

        warning = 0
        if len(self.x)==len(new_grid):
            if np.sum(new_grid!=self.x)==0:
                warning = 1
        
        if warning!=1:
            if replace:
                self.x_backup = self.x.copy()
                self.y_backup = self.y.copy()
                self.xerr_backup = self.xerr.copy()
                self.yerr_backup = self.yerr.copy()  
                self.y = interp1d(self.x, self.y, kind = method, bounds_error = False, fill_value = fill_value)(new_grid)
                if np.sum(abs(self.yerr)):
                    self.yerr = interp1d(self.x, self.yerr, kind = method, bounds_error = False, fill_value = fill_value)(new_grid)
                else:
                    self.yerr = np.zeros(len(new_grid))
                if (interpolate_x)&(bool(np.sum(abs(self.xerr)))):
                    self.xerr = interp1d(self.x, self.xerr, kind = method, bounds_error = False, fill_value = fill_value)(new_grid)  
                else:
                    self.xerr = np.zeros(len(new_grid))
                self.x = new_grid

            else:
                self.y_interp = interp1d(self.x, self.y, kind = method, bounds_error = False, fill_value = fill_value)(new_grid)
                if np.sum(abs(self.yerr)):
                    self.yerr_interp = interp1d(self.x, self.yerr, kind = method, bounds_error = False, fill_value = fill_value)(new_grid)
                else:
                    self.yerr_interp = np.zeros(len(new_grid))
                if (interpolate_x)&(bool(np.sum(abs(self.xerr)))):
                    self.xerr_interp = interp1d(self.x, self.xerr, kind = method, bounds_error = False, fill_value = fill_value)(new_grid)        
                else:
                    self.xerr_interp = np.zeros(len(new_grid))
                self.x_interp = new_grid
                self.interpolated = tableXY(self.x_interp,self.y_interp,self.xerr_interp,self.yerr_interp)


    def night_stack(self,db=0,bin_length=1,replace=False):
        
        jdb = self.x
        vrad = self.y
        vrad_std = self.yerr.copy()

        if not np.sum(vrad_std): #to avoid null vector
            vrad_std+=1    

        vrad_std[vrad_std==0] = np.nanmax(vrad_std[vrad_std!=0]*10)    
        
        weights = 1/(vrad_std)**2

        if bin_length:
            groups = ((jdb-db)//bin_length).astype('int')
            groups -= groups[0]
            group = np.unique(groups)
        else:
            group = np.arange(len(jdb))
            groups = np.arange(len(jdb))
            
        mean_jdb = []
        mean_vrad = []
        mean_svrad = []
        
        for j in group:
            g = np.where(groups==j)[0]
            mean_jdb.append(np.sum(jdb[g]*weights[g])/np.sum(weights[g]))
            mean_svrad.append(1/np.sqrt(np.sum(weights[g])))
            mean_vrad.append(np.sum(vrad[g]*weights[g])/np.sum(weights[g]))
            
        mean_jdb = np.array(mean_jdb)
        mean_vrad = np.array(mean_vrad)
        mean_svrad = np.array(mean_svrad)
        
        if replace:
            self.x, self.y, self.xerr,self.yerr = mean_jdb, mean_vrad ,0*mean_svrad, mean_svrad
        else:
            self.stacked = tableXY(mean_jdb,mean_vrad,mean_svrad)

    
    def substract_polyfit(self, deg, replace=False, Draw=False):
        model = None
        self.replace_nan()
        
        if sum(self.yerr):
            w = 1/(self.yerr+np.max(self.yerr[self.yerr!=0])*100)**2
            if len(np.unique(self.yerr))==1:
                w = np.ones(len(self.yerr))
        else:
            if np.nanstd(self.y):
                w = 1/(np.nanstd(self.y)/2+self.y*0)**2
            else:
                 model = 1+self.y*0                         
        
        if model is None:
            self.poly_coefficient = np.polyfit(self.x, self.y, deg, w = np.sqrt(w))
            model = np.polyval(self.poly_coefficient, self.x)
        sub_model = self.y-model
        self.detrend_poly = tableXY(self.x,sub_model,self.xerr,self.yerr)
        
        if Draw==True:
            plt.plot(self.x,model)
        if replace:
            self.x_backup = self.x.copy()
            self.y_backup = self.y.copy()
            self.xerr_backup = self.xerr.copy()
            self.yerr_backup = self.yerr.copy()
            self.y = sub_model
        else :
            self.sub_model = sub_model  
        self.poly_curve = model
        self.model = model

    def substract_polymorceau(self, cut, degree=0, replace=False, Draw=False):
        sub_model = self.fit_par_morceau(cut,degree=degree,Draw=Draw)
        self.detrend_polymorceau = tableXY(self.x,sub_model,self.xerr,self.yerr)
        self.model = self.y - sub_model
        
        if replace:
            self.x_backup = self.x.copy()
            self.y_backup = self.y.copy()
            self.xerr_backup = self.xerr.copy()
            self.yerr_backup = self.yerr.copy()
            self.y = sub_model
        else :
            self.sub_model = sub_model  

    def low_pass_filter(self, frequency_cut=0.035, Draw=False, Plot=False, color='orange',axis_y_var='p'): #see Rybicki_1995 “Class of Fast Methods for Processing Irregularly Sampled or Otherwise Inhomogeneous One-Dimensional Data”, Phys. Rev. Lett. 74, 1060-1063 (1995)

        jdb = self.x
        signal = self.y
        mean_signal = np.mean(signal)
        signal -= mean_signal

        #K_low = 5.53807 #pour un filtre passe bas, see Rybicki_1995
        #K_high = 3.56427 #pour un filtre passe haut, see Rybicki_1995
        K_high = 1
        
        W = []
        w = K_high * (1+1j) * frequency_cut #* eval('K_'+highlow)
        
        for i in np.arange(len(jdb)-1):
            W = np.append(W, w * (jdb[i+1]-jdb[i]))
        r = np.exp(-W)
        e = (r**(-1.) - r)**(-1)

        Tij = np.zeros(len(jdb)*len(jdb),'complex')
        Tij = np.mat(Tij.reshape(len(jdb),len(jdb)))
        Tij[0,0] =  1 + r[0]*e[0]
        Tij[len(jdb)-1,len(jdb)-1] = 1 + r[len(jdb)-2]*e[len(jdb)-2]
        for i in np.arange(0,len(jdb)-1,1):
            Tij[i,i+1] = -e[i]
        for j in np.arange(0,len(jdb)-1,1):
            Tij[j+1,j] = -e[j]
        for i in np.arange(1,len(jdb)-1):
            Tij[i,i] = 1 + r[i]*e[i] + r[i-1]*e[i-1]
        B = []
        for i in np.arange(len(jdb)):
            if i == 0:
                B = np.append(B,(signal[0]-signal[1])/W[0])
            elif i == len(jdb)-1 :
                B = np.append(B,(signal[len(jdb)-1]-signal[len(jdb)-2])/W[len(jdb)-2])
            else:
                B = np.append(B,(signal[i]-signal[i+1])/W[i] + (signal[i]-signal[i-1])/W[i-1])
                        
        s = syf.solve_tridiagonal(Tij,np.mat(1/2.*np.array(B)).T)
        self.low_pass = tableXY(jdb, signal - np.real(np.array(s.T)[0]))
        self.high_pass = tableXY(jdb, np.real(np.array(s.T)[0]))
        if Draw:
            plt.plot(self.x,self.low_pass.y+mean_signal,color=color)
        if Plot:
            plt.figure()
            plt.subplot(2,1,1)
            self.plot()
            plt.plot(self.x,self.low_pass.y,color=color)
            plt.scatter(self.x,self.high_pass.y)
            plt.subplot(2,1,2)
            self.periodogram(Norm=True,axis_y_var=axis_y_var)
            self.low_pass.periodogram(Norm=True,color='r',axis_y_var=axis_y_var)
            self.high_pass.periodogram(Norm=True,color='b',axis_y_var=axis_y_var)

    def plot(self, Show=False, color='k', label='', ls='', lw=2, offset=0, mask=None, capsize=3, fmt='o', markersize=6, zorder=1, species=None, alpha=1, modulo=None, modulo_norm=False, cmap=None, new=False, phase_mod=0, periodic=False, frac=1, yerr=True,xerr=True, sp=None,cmin=None,cmax=None):
        
        '''For the mask give either the first and last index in a list [a,b] or the mask boolean'''
        
        if modulo==100000: #default value in YARARA
            modulo=None
        
        if (modulo is not None)&(cmap is None):
            try:
                cmap = {'k':'viridis','b':'Blues','r':'Reds','g':'Greens'}[color]
            except:
                cmap = 'viridis'
        if (len(self.x)>25000)&(ls=='')&(modulo is None):
            ls='-'
        
        if species is None:
            species = np.ones(len(self.x))

        if len(np.unique(species))==1:
            colors_species = [color]
        else:
            colors_species = ['k']+['C%.0f'%(i) for i in range(1,1+len(np.unique(species)))]

        for num, selection in enumerate(np.unique(species)):
            
            color = colors_species[num]
            
            if len(np.unique(species))>1:
                label = selection

            if mask is None:
                mask2 = np.ones(len(self.x)).astype('bool')
            else:
                if not len(mask):
                    mask2 = np.ones(len(self.x)).astype('bool')
                elif type(mask[0])==int:
                    mask2 = np.zeros(len(self.x)).astype('bool')
                    mask2[mask[0]:mask[1]]=True
                else:
                    mask2 = mask

            loc = np.where(species[mask2]==selection)[0]
            
            sel = np.arange(len(loc))
            if frac!=1:
                sel = np.random.choice(np.arange(len(loc)),size=int(frac*len(loc)),replace=False)
                
            if new:
                plt.figure()
                
            if sp is not None:
                plt.subplot(sp)
            
            if ls!='':
                if color is not None:
                    plt.plot(self.x[mask2][loc][sel],self.y[mask2][loc][sel]+offset,ls=ls,lw=lw,zorder=zorder,label=label,color=color,alpha=alpha)
                else:
                    plt.plot(self.x[mask2][loc][sel],self.y[mask2][loc][sel]+offset,ls=ls,lw=lw,zorder=zorder,label=label,color=color,alpha=alpha)
            else:
                if modulo is not None:
                    norm = ((1-modulo_norm)+modulo_norm*modulo)
                    new_x = ((self.x[mask2][loc]-phase_mod)%modulo)/norm
                    plt.errorbar(new_x[sel], self.y[mask2][loc][sel]+offset, xerr=self.xerr[mask2][loc][sel], yerr=self.yerr[mask2][loc][sel]*int(yerr), fmt=fmt, color=color, alpha=alpha, capsize=capsize, label=label, markersize=markersize,zorder=zorder)
                    plt.scatter(new_x[sel], self.y[mask2][loc][sel]+offset, marker='o', c=self.x[mask2][loc][sel], cmap=cmap, s=markersize,zorder=zorder*100,vmin=np.nanpercentile(self.x[mask2][loc][sel],16),vmax=np.nanpercentile(self.x[mask2][loc][sel],84))
                    if periodic:
                        for i in range(int(np.float64(periodic))):
                            plt.errorbar(new_x[sel] - (i+1)*modulo/norm, self.y[mask2][loc][sel]+offset, xerr=self.xerr[mask2][loc][sel], yerr=self.yerr[mask2][loc][sel], fmt=fmt, color=color, alpha=0.3, capsize=capsize, markersize=markersize, zorder=zorder)
                            plt.errorbar(new_x[sel] + (i+1)*modulo/norm, self.y[mask2][loc][sel]+offset, xerr=self.xerr[mask2][loc][sel], yerr=self.yerr[mask2][loc][sel], fmt=fmt, color=color, alpha=0.3, capsize=capsize, markersize=markersize, zorder=zorder)
                else:
                    plt.errorbar(self.x[mask2][loc][sel], self.y[mask2][loc][sel]+offset, xerr=self.xerr[mask2][loc][sel]*int(xerr), yerr=self.yerr[mask2][loc][sel]*int(yerr), fmt=fmt, color=color, alpha=alpha, capsize=capsize, label=label, markersize=markersize,zorder=zorder)
        if Show==True:
            plt.legend()
            plt.show()

    def evaluate_keplerian(self, planet_fitted, epoch_rjd=None):   

        params2 = ['P', 'la0', 'K', 'ecosw', 'esinw','t0'] #don't change this list
        
        table_param = planet_fitted.copy()

        if 'status' in table_param.keys():
            table_param = table_param.drop(columns=['status']).astype('float')

        table_param['ecosw'] = table_param['e']*np.cos(table_param['peri']*np.pi/180)
        table_param['esinw'] = table_param['e']*np.sin(table_param['peri']*np.pi/180)
        table_param['P'] =  table_param['p']
        table_param['K'] =  table_param['k']
        table_param['la0'] =  table_param['long']*np.pi/180
        
        table_keplerian = table_param[params2].copy()

        if len(self.x)<5:
            warning = len(self.x)
            missing = 5-len(self.x)
            x = np.round(np.hstack([self.x,self.x[-1]+np.arange(1,1+missing)]),0)
            y = np.hstack([self.y,[self.y[-1]]*missing])
            yerr = np.hstack([self.yerr,[self.yerr[-1]]*missing])
        else:
            x = self.x
            y = self.y
            yerr = self.yerr
            warning = 0

        jitter=0.7
        species = np.zeros(len(x)).astype('int')
        species_id = syf.label_int(species)
        
        yerr_rv = term.Error(yerr)
        instjit = {}
        instruments = np.unique(species)    
        for inst in instruments:
            instjit[f'inst_jit_{inst}'] = term.InstrumentJitter(species==inst, jitter)
        rv_model = rvmodel(x, y, err=yerr_rv, **instjit)            
        
        model_keplerian = np.zeros(len(x))
        nkep=0
        for kpla in table_keplerian.index:
            nkep+=1
            period = table_keplerian.loc[kpla,'P']
            if epoch_rjd is None:
                try:
                    t0 = table_keplerian.loc[kpla,'t0']
                except:
                    t0 = np.mean(x)
            else:
                t0 = epoch_rjd
                
            rv_model.add_keplerian_from_period(period)
            rv_model.set_keplerian_param(f'{rv_model.nkep-1}', param=params2[:-1])
            rv_model.set_param(np.array(table_keplerian.loc[kpla][params2[:-1]]), rv_model.fit_param)
            model_keplerian += rv_model.keplerian['0'].rv(x - t0) 

        if warning:
            model_keplerian = model_keplerian[0:warning]

        self.model_keplerian = model_keplerian
        self.keplerian = tableXY(self.x,model_keplerian,0*self.x)
        self.keplerian.null()


    def fit_par_morceau(self, cut, degree=1, Draw=False):
        model = np.zeros(len(self.x))
        residues = np.zeros(len(self.x))
        cut = np.sort(np.array(cut))
        x_fine = np.linspace(self.x.min(),self.x.max(),1000)
        y_fine = np.nan*np.zeros(len(x_fine))
        
        cut = cut[(cut>np.min(self.x))&(cut<np.max(self.x))]
        cut = np.insert(cut,0,self.x.min()-1)
        cut = np.insert(cut,len(cut),self.x.max()+1)

        k=0
        for j in range(len(cut)-1):
            self.clip(min=[cut[j],None],max=[cut[j+1],None],replace=False)
            self.clipped.substract_polyfit(degree, replace=False)
            left = syf.find_nearest(x_fine,self.clipped.x.min())[0]
            right = syf.find_nearest(x_fine,self.clipped.x.max())[0]
            y_fine[int(left):int(right)+1] = np.polyval(self.clipped.poly_coefficient,x_fine[int(left):int(right)+1])
            
            res = self.clipped.sub_model
            sub_model = self.clipped.y - res
            
            model[k:k+len(self.clipped.x)] = sub_model
            residues[k:k+len(self.clipped.x)] = res
            
            k+=len(self.clipped.x)
        
        if Draw:
            plt.plot(x_fine,y_fine,color='r')
        return residues

    def clip(self, min=[None,None], max=[None,None], replace=True, invers=False):
        """This function seems sometimes to not work without any reason WARNING"""
        min2 = np.array(min).copy() ; max2 = np.array(max).copy()
        masky = np.ones(len(self.y)).astype('bool')
        maskx = np.ones(len(self.x)).astype('bool')

        if (min2[1] != None)|(max2[1] != None):
            if min2[1] == None:
                min2[1] = np.nanmin(self.y)-1
            if max2[1] == None:
                max2[1] = np.nanmax(self.y)+1
            masky = (self.y<=max2[1])&(self.y>=min2[1])
        
        if (min2[0] != None)|(max2[0] != None):
            if min2[0] == None:
                min2[0] = np.nanmin(self.x)-1
            if max2[0] == None:
                max2[0] = np.nanmax(self.x)+1
            maskx = (self.x<=max2[0])&(self.x>=min2[0])

        mask = maskx&masky
        try:
            self.clip_mask = self.clip_mask&mask
        except:    
            self.clip_mask = mask

        if invers:
            mask = ~mask
        self.clipped = tableXY(self.x[mask],self.y[mask],self.xerr[mask],self.yerr[mask])
        if replace==True:
            self.x = self.x[mask] ; self.y = self.y[mask] ; self.yerr = self.yerr[mask] ; self.xerr= self.xerr[mask]
        else:
            self.clipx = self.x[mask] ; self.clipy=self.y[mask] ; self.clipyerr = self.yerr[mask] ; self.clipxerr=self.xerr[mask]

    def replace_nan(self,value=None):
        if value is None:
            self.y[np.isnan(self.y)] = np.random.randn(sum(np.isnan(self.y)))
            self.x[np.isnan(self.x)] = np.random.randn(sum(np.isnan(self.x)))
            self.yerr[np.isnan(self.yerr)] = np.random.randn(sum(np.isnan(self.yerr)))
            self.xerr[np.isnan(self.xerr)] = np.random.randn(sum(np.isnan(self.xerr)))
        else:
            self.y[np.isnan(self.y)] = value
            self.x[np.isnan(self.x)] = value
    
    def supress_nan(self):
        mask = ~np.isnan(self.x)&~np.isnan(self.y)&~np.isnan(self.yerr)&~np.isnan(self.xerr)
        if sum(~mask)==len(mask):
            self.replace_nan()
        else:
            self.mask_not_nan = mask
            self.x = self.x[mask]
            self.y = self.y[mask]
            self.xerr = self.xerr[mask]
            self.yerr = self.yerr[mask]

    def fit_sinus(self, Draw=False, d=0, guess=[0,1,0,0,0,0], p_max=500, report=False, c='r'):
        gmodel = Model(syf.sinus)
        fit_params = Parameters()
        fit_params.add('amp',value=guess[0])
        fit_params.add('period', value=guess[1], min=0, max=p_max)
        fit_params.add('phase', value=guess[2], min=-0.1, max=np.pi+0.1)
        fit_params.add('c',value=guess[3])
        fit_params.add('a',value=guess[4]) ; fit_params['a'].vary = False
        fit_params.add('b',value=guess[5]) ; fit_params['b'].vary = False
        if d==1:
            fit_params['b'].vary = True
        if d>1:
            fit_params['b'].vary = True
            fit_params['a'].vary = True
        
        result2 = gmodel.fit(self.y, fit_params, x=self.x)
        
        if Draw:
            newx = np.linspace(self.x.min(),self.x.max(),1000)
            y_fit = gmodel.eval(result2.params, x=newx)
            plt.plot(newx,y_fit,color=c)
        
        if report:
            print(result2.fit_report())    
        self.sinus_fitted = gmodel.eval(result2.params, x=self.x)
        
        self.lmfit = result2
        self.params = result2.params

    def baseline_oversampled(self,oversampling=1000,ext=0):
        m1 = np.nanmin(self.x)
        m2 = np.nanmax(self.x)
        newx = np.linspace(m1-(m2-m1)*ext,m2+(m2-m1)*ext,oversampling)
        return tableXY(newx,np.zeros(len(newx)))
