"""
@author: Cretignier Michael 
@university University of Geneva
"""

import os
import sys

cwd = os.getcwd()
root = '/'.join(cwd.split('/')[:-1])

import warnings

import Boo_functions as byf
import Boo_variables as byv

#import corner
import matplotlib
import matplotlib.pylab as plt
import numpy as np
import pandas as pd
import scipy.odr as odr
import scipy.stats as stats
import statsmodels.api as sm
from lmfit import Model, Parameters
from matplotlib.collections import LineCollection
from scipy.interpolate import griddata, interp1d
from scipy.optimize import curve_fit, minimize
from scipy.signal import argrelextrema
from scipy.stats import gaussian_kde, kde
from scipy.stats import norm as norm_gauss
from sklearn.decomposition import PCA, FastICA, KernelPCA
from statsmodels.stats.weightstats import DescrStatsW
from tqdm import tqdm
from wpca import EMPCA
from wpca import PCA as PCA_BACK
from wpca import WPCA

try:
    np.warnings.filterwarnings('ignore', category=RuntimeWarning)
except:
    warnings.filterwarnings('ignore', category=RuntimeWarning)

plt_version = float(''.join(matplotlib.__version__.split('.')))

#import fit3 as fit3


#import statsmodels.formula.api as sm

#exec(open('import_libraries.py').read())
    
class table(object):
    """this classe has been establish with pandas DataFrame"""
    
    def __init__(self, array):
        self.table = array
        self.dim = np.shape(array)
    
    def copy(self):
        new_table = table(np.array(self.table).copy())
        return new_table
    
    def transpose(self):
        new_tab = self.table.T
        self.table = new_tab
        

    def fit_poly(self,deg_detrend,vec_x,replace=False,ref_time=None):
        if ref_time is None:
            vec_x-=np.nanmedian(vec_x)
        else:
            vec_x=vec_x-ref_time
        vec_x /= np.std(vec_x)

        new_tab = table(np.array(self.table).T)
        new_tab.fit_unique_base(np.array([vec_x**i for i in range(deg_detrend+1)]))
        if replace:
            if type(self.table) == pd.core.frame.DataFrame:
                self.table.values = pd.DataFrame(new_tab.vec_residues.T,columns=self.table.keys())
            else:
                self.table = new_tab.vec_residues.T
        else:
            if type(self.table) == pd.core.frame.DataFrame:
                self.table_poly_detrended = pd.DataFrame(new_tab.vec_residues.T,columns=self.table.keys())
            else:
                self.table_poly_detrended = new_tab.vec_residues.T

    def low_pass_filter(self,time_vec,Plot=False,frequency_cut=0.035):
        mat_low_pass = []
        mat_high_pass = []
        for v in tqdm(self.table):
            vec = tableXY(time_vec,v)
            vec.low_pass_filter(frequency_cut=frequency_cut)
            mat_low_pass.append(vec.low_pass.y)
            mat_high_pass.append(vec.high_pass.y)
        self.low_pass = np.array(mat_low_pass)
        self.high_pass = np.array(mat_high_pass)

        if Plot:
            vmin = np.nanpercentile(self.table,16)
            vmax = np.nanpercentile(self.table,84)
            plt.subplot(1,3,1) ; plt.imshow(self.table,aspect='auto')
            plt.subplot(1,3,2) ; plt.imshow(self.low_pass,aspect='auto')
            plt.subplot(1,3,3) ; plt.imshow(self.high_pass,aspect='auto')
    
    def r_matrix(self,name=None, absolute=True, cmap='seismic',vmin=None, vmax=None, light_plot=False, angle=45, Plot=True, rm_diagonal=False, paper_plot=False, unit=1, deg_detrend=0, vec_x=None, plot_colorbar=True):

        if deg_detrend:
            if vec_x is None:
                vec_x = np.arange(len(self.table))
            vec_x-=np.nanmedian(vec_x)
            try:
                self.fit_base(np.array([vec_x**i for i in range(deg_detrend+1)]))
            except IndexError:
                inter = table(np.array(self.table).T)
                inter.fit_base(np.array([vec_x**i for i in range(deg_detrend+1)]))
                self.vec_residues = inter.vec_residues.T
                
            matrix = self.vec_residues
        else:
            matrix = self.table
        if type(matrix)==pd.core.frame.DataFrame:
            if name is None:
                name = list(matrix.columns)
            matrix = matrix[name]
            matrix = np.array(matrix)
            
            self.name_liste = name
        else:
            pass
            #if (len(matrix.T)>6)&(len(matrix)<6):
            #    matrix = matrix.T
        
        if name is None:
            name = np.arange(len(matrix.T))
            
        r_matrix = np.array(pd.DataFrame(matrix,columns=name,dtype='float').corr())
        
        if absolute:
            self.matrix_corr = abs(r_matrix.copy())
        else:
            self.matrix_corr = r_matrix.copy()            

        if rm_diagonal:
            self.matrix_corr = byf.rm_sym_diagonal(self.matrix_corr,k=0,put_nan=True)

        self.matrix_corr_clean = pd.DataFrame(np.round(self.matrix_corr,2))
        self.matrix_corr_clean.columns = name
        self.matrix_corr_clean.index = name

        if Plot:
            if len(r_matrix)>20:
                light_plot=True
            
            if absolute:
                cmap='Reds'
                r_matrix = abs(r_matrix)
            
            if vmin is None:
                vmin = -1+int(absolute)
            
            if vmax is None:
                vmax=1
                    
            plt.imshow(r_matrix,vmin=vmin,vmax=vmax,cmap=cmap)
            if plot_colorbar:
                ax = plt.colorbar(pad=[0.05,0][int(light_plot)])
                ax.ax.set_ylabel(r'$\mathcal{R}_{pearson}$',fontsize=[15,20][int(paper_plot)])
                if absolute:
                    ax.ax.set_yticklabels(np.round(np.arange(0,1.1,0.2),2), fontsize=[15,20][int(paper_plot)])
            plt.xticks(ticks=np.arange(len(r_matrix)), labels=list(name), rotation=[angle,90][int(paper_plot)], fontsize=[14,18][int(paper_plot)])
            plt.yticks(ticks=np.arange(len(r_matrix)), labels=list(name), fontsize=[14,18][int(paper_plot)])     
            plt.subplots_adjust(left=0.2,right=0.95,top=0.95,bottom=0.20)
            
            for i in range(len(r_matrix)):
                for j in range(len(r_matrix)):
                    if not light_plot:
                        if unit==1:
                            plt.annotate('%.2f'%(r_matrix[i,j]),(i,j),fontsize=[13,16][int(paper_plot)],va='center',ha='center')
                        else:
                            plt.annotate('%.0f'%(r_matrix[i,j]*100),(i,j),fontsize=[13,16][int(paper_plot)],va='center',ha='center')                            
                    else:
                        if (abs(r_matrix[i,j])>0.4)&(r_matrix[i,j]!=1):
                            plt.annotate('%.0f'%(abs(r_matrix[i,j])*100),(i-0.25,j),fontsize=8,va='center')                        

        
    def gram_schimdt_modified(self,vector,base_std=None,Plot=True):
        """Insert a new vector in a basis already orthogonal, the new vector become the reference"""
        
        tab = self.table
        
        if len(vector)==len(tab.T):
            old_table = table(np.vstack([vector,tab]))

            new_basis = [vector]
            if base_std is None:
                base_std = np.ones(np.shape(tab))
            for j in np.arange(len(tab)):
                base_to_fit = np.vstack([np.ones(len(vector)),new_basis])
                a = tableXY(np.arange(len(vector)),tab[j],base_std[j])
                
                a.fit_base(base_to_fit)
                new_basis.append(a.vec_residues.y)

            new_table = table(np.array(new_basis))
                        
            if Plot:
                plt.figure(figsize=(18,6))
                plt.subplot(1,2,1)
                plt.title('Before Gram-schimdt')
                old_table.transpose()
                old_table.r_matrix()
                plt.subplot(1,2,2)
                plt.title('After Gram-schimdt')
                new_table.transpose()
                new_table.r_matrix()       

                old_table.transpose()
                new_table.transpose()

            return new_table.table[1:]
            
        else:
            print('Shape of the vector (%.0f) is different from the basis shape (%.0f)'%(len(vector),len(self.table.T)))
        
    
    def rms_w(self, weights, axis=1):
        average = np.average(self.table, weights=weights,axis=axis)
        
        if axis==1:
            data_recentered = self.table-average[:,np.newaxis]
        if axis==0:
            data_recentered = (self.table.T-average[:,np.newaxis]).T
            
        variance = np.average((data_recentered)**2, weights=weights, axis=axis)
        self.rms = np.sqrt(variance)                
    

    def PCA(self, weight = None, m=2, kind='inter', num_sim=3000, comp_max=None, abs_coeff = False, verbose=True):
        """For the PCA enter a n x m array, with n the number of observations and m 'time' axis"""
        
        #self.replace_outliers(m=m, kind=kind)
        #scaler = StandardScaler()
        
        Signal = self.table
        if weight is None:
            w = np.ones(np.shape(Signal))
        else:
            w = weight
        
        #mean_vec = np.sum(Signal*w,axis=1)/np.sum(w,axis=1)
        #Signal = Signal - mean_vec[:,np.newaxis]
        
        #scaler.fit(Signal)
        #Signal = scaler.transform(Signal)
        
        R = Signal.copy()

        if weight is None:
            pca = PCA(n_components=comp_max, whiten=False)

            if False:#old version which was wrong (producing good result but the model cannot be applied on other test sample, I keep it until other algo as ICA and UMPCA are corrected in a same way)        
                pca.fit(R.T)
                self.components = pca.components_                    #coefficient of the pca fit
                self.vec = pca.transform(self.table.T)               #vector basis
            else:
                if verbose:
                    print(' [INFO] PCA on %.0f x %.0f data'%(np.shape(R)[0],np.shape(R)[1]))
                pca.fit(R)
                self.vec = pca.components_.T                            #vector basis
                self.components = pca.transform(self.table).T               #coefficient of the pca fit
            self.vec_fitted = np.dot(self.vec,self.components).T #sample projected on the basis
            
            self.var = pca.explained_variance_                   #variance explained of the pca fit
            self.var_ratio = pca.explained_variance_ratio_       #variance_ratio explained of the pca fit
            self.s_values = pca.singular_values_                 #s values explained of the pca fit
            
            norm = np.sign(np.nanmedian(self.vec, axis=0))
            self.vec = self.vec/norm
            self.components = self.components*norm[:,np.newaxis]
            
            components = abs_coeff*abs(self.components)+(1-abs_coeff)*self.components
            
            self.phi_components = np.sum(components<0, axis=1)/len(components.T)
            self.zscore_components = np.mean(components,axis=1)/np.std(components,axis=1)
            self.pca_model= pca
        else:  
            #PCA with error bars following the Paper Tamuz, Mazeh 2013
            a_save = [] ; c_save=[] ; chi2 = [np.sum(w*R**2)]
            a = R[0,:] # initial guess for the correlation
            
            if comp_max==None:
                max_c = len(R)
            else:
                max_c = comp_max
            for i in tqdm(range(max_c)):
                for j in range(num_sim):
                    c = np.nansum(w*R*a,axis=1)/np.nansum(w*a**2,axis=1)
                    c = c[:,np.newaxis]
                    c = c/np.sqrt(np.sum(c**2))
                    a = np.nansum(w*R*c,axis=0)/np.nansum(w*c**2,axis=0)
                    if np.nanmean(c)<0: #leave degeneracy +/- for the vector direction
                        c *=-1
                        a *=-1
                    #c = c * (2*(np.sum(np.sign(a))>=0)-1)
                    #a =  a * (2*(np.sum(np.sign(a))>=0)-1)
                    a2 = a.copy()
                    a = a+np.random.randn(len(a))*0.1#fix the liberty degree of c*a by posing the std of a at 1
                chi2.append(np.sum(w*(R-a2*c)**2))
                a_save.append(a2)
                c_save.append(c)
                R = R - a2*c
                R = R - np.mean(R,axis=1)[:,np.newaxis]
            
            a = np.array(a_save).T
            c = np.array(c_save).T 
            chi2 = np.array(chi2)
            
            self.my_vec = a
            self.chi = chi2
            self.coeff = c[0]
            self.coeff = self.coeff.T

            self.phi_coeff = np.sum(self.coeff<0, axis=1)/len(self.coeff.T)
            self.zscore_coeff = np.mean(self.coeff,axis=1)/np.std(self.coeff,axis=1)


    def WPCA(self, pca, weight=None, comp_max=None, m=2, kind='inter', verbose=True):
        """from https://github.com/jakevdp/wpca/blob/master/WPCA-Example.ipynb
        enter which pca do yo want either 'pca', 'wpca' or 'empca'
        empca slower than wpca
        
        """

        #self.replace_outliers(m=m, kind=kind)
    
        Signal = self.table
        
        R = Signal.copy()

        if pca=='pca':
            ThisPCA = PCA_BACK
        elif pca=='wpca':
            ThisPCA = WPCA
        elif pca=='empca':
            ThisPCA = EMPCA
        elif pca=='pca_backup':
            #ThisPCA = PCA
            pass
        
        if (weight is None)|(pca=='pca'):
            kwds = {}
        else:
            kwds = {'weights': np.sqrt(weight)} # defined as 1/sigma 
        
        if comp_max==None:
            comp_max = len(R.T)
        
        # Compute the PCA vectors & variance
        if verbose:
            print(' [INFO] WPCA on %.0f x %.0f data'%(np.shape(R)[0],np.shape(R)[1]))
        pca = ThisPCA(n_components=comp_max).fit(R, **kwds)
    
        # Reconstruct the data using the PCA model
        self.components = ThisPCA(n_components=comp_max).fit_transform(R, **kwds).T
        self.vec_fitted = ThisPCA(n_components=comp_max).fit_reconstruct(R, **kwds)
        self.vec = pca.components_.T
        
        norm = np.sign(np.nanmedian(self.vec, axis=0))
        self.vec = self.vec/norm
        self.components = self.components*norm[:,np.newaxis]
                    
        #self.s_values = pca.singular_values_            

        #components = abs_coeff*abs(self.components)+(1-abs_coeff)*self.components

        self.phi_components = np.sum(self.components<0, axis=1)/len(self.components.T)
        self.zscore_components = np.mean(self.components,axis=1)/np.std(self.components,axis=1)
        
        self.var = pca.explained_variance_
        self.var_ratio = pca.explained_variance_ratio_

        self.wpca_model= pca


    def dim_reduction(self, reduction, nb_comp, weights, verbose=True,mask_time=None):
        """The matrix should be format as S x D where S is the number of examples and D the dimension axis of the samples. Example : For 1000 sinusoid (random phase and amplitudes) sampled on a grid of 50 time elements, M = 1000 x 50"""
        matrix = self
        if weights is None:
            w = np.ones(np.shape(self.table))
        else:
            w = weights.copy()

        if mask_time is not None:
            backup_table = matrix.table.copy()
            matrix.table = matrix.table[:,mask_time]
            w = w[:,mask_time]
        else:
            mask_time = np.ones(np.shape(matrix.table)[1]).astype('bool')

        if reduction=='pca_scikit':
            matrix.PCA(comp_max = nb_comp, verbose=verbose)
            zscore = matrix.zscore_components
            phi = matrix.phi_components
            base_vec = matrix.vec
            
        elif reduction=='pca':
            matrix.WPCA('pca', comp_max = nb_comp, verbose=verbose)
            zscore = matrix.zscore_components
            phi = matrix.phi_components
            base_vec = matrix.vec
            
        elif reduction=='wpca':
            matrix.WPCA('wpca', comp_max = nb_comp, weight = w, verbose=verbose) 
            zscore = matrix.zscore_components
            phi = matrix.phi_components
            base_vec = matrix.vec
            
        elif reduction=='empca':
            matrix.WPCA('empca', comp_max = nb_comp, weight = w, verbose=verbose)
            zscore = matrix.zscore_components
            phi = matrix.phi_components
            base_vec = matrix.vec

        else:
            print('\n [ERROR] This algorithm of dimensionnal reduction does not exist\n')
            byf.make_sound('Error')
            zscore = None
            phi = None
            base_vec = None 
            
        if base_vec is not None:
            base_vec_output = (np.ones(len(mask_time))*np.array([np.mean(v) for v in base_vec.T])[:,np.newaxis]).T
            base_vec_output[mask_time] = base_vec
        else:
            base_vec_output = None

        if np.sum(~mask_time):
            self.table = backup_table

        return zscore, phi, base_vec_output
        
    
    def fit_base(self, base_vec, weight=None, num_sim = 1, base_vec_std=None, mask=None, ortho_to=None,offset=False):
        """ weights define as 1/sigma**2 self.table = MxT, base_vec = NxT, N the number of basis element"""
        
        if offset:
            base_vec = np.vstack([base_vec,np.ones(len(base_vec[0]))])

        nb_vec = len(base_vec)
        if ortho_to is not None:
            if len(np.shape(base_vec))==3:
                ortho_to = np.array([ortho_to for i in range(np.shape(base_vec)[1])])
                ortho_to = np.transpose(ortho_to,(1,0,2))
            base_vec = np.vstack([base_vec,ortho_to])

        if np.shape(base_vec)[1] != np.shape(self.table)[0]:
            base_vec = np.array([base_vec[i]*np.ones(np.shape(self.table)[0])[:,np.newaxis] for i in range(len(base_vec))])
        
        if (np.shape(self.table)[0]==np.shape(self.table)[1])&(len(np.shape(self.table))==2):
            base_vec = np.array([base_vec[i]*np.ones(np.shape(self.table)[0])[:,np.newaxis] for i in range(len(base_vec))])
        
        if weight is None :
            weight = np.ones(np.shape(self.table))
        

        if mask is None:
            mask = np.ones(np.shape(self.table)[1]).astype('bool')

        table = self.table.copy()

        base_vec = base_vec.copy()[:,:,mask]
        weight = weight.copy()[:,mask]
        table = table.copy()[:,mask]

        coeff = np.array([np.linalg.lstsq(base_vec[:,i,:].T*np.sqrt(weight[i])[:,np.newaxis], (table[i])*np.sqrt(weight[i]),rcond=None)[0] for i in range(len(table))])
        
        vec_bootstrap = np.array([(table[i]+np.random.randn(num_sim,len(weight[i]))/np.sqrt(weight[i])) for i in range(len(table))])
        
        coeff_test = np.array([np.linalg.lstsq(base_vec[:,i,:].T*np.sqrt(weight[i])[:,np.newaxis], (vec_bootstrap[i]*np.sqrt(weight[i])).T,rcond=None)[0] for i in range(len(self.table))])
                
        vec_fitted = np.array([np.sum(coeff[j]*base_vec[:,j,:].T,axis=1) for j in range(len(table))])
        all_vec_fitted = np.array([coeff[j]*base_vec[:,j,:].T for j in range(len(table))])

        if ortho_to is not None:
            vec_ortho = np.array([np.sum(coeff[j][nb_vec:]*base_vec[nb_vec:,j,:].T,axis=1) for j in range(len(table))])
            
            coeff = coeff[:,0:nb_vec]
            coeff_test = coeff_test[:,0:nb_vec,:]
            all_vec_fitted = all_vec_fitted[:,:,0:nb_vec]

            vec_fitted -= vec_ortho
            base_vec = base_vec[0:nb_vec]
        else:
            vec_ortho = 0*coeff[:,0]

        self.vec_ortho = vec_ortho 

        coeff_mean = np.mean(coeff_test,axis=2)
        coeff_std = np.std(coeff_test,axis=2)

        self.vec_resampling = vec_bootstrap
        self.coeff_resampling = coeff_test
        self.coeff_mean = coeff_mean
        self.coeff_std = coeff_std

        vec_fitted_std = 0*vec_fitted
        all_vec_fitted_std = 0*all_vec_fitted

        if base_vec_std is not None:
            if np.shape(base_vec_std)[1] != np.shape(table)[0]:
                base_vec_std = np.array([base_vec_std[i]*np.ones(np.shape(table)[0])[:,np.newaxis] for i in range(len(base_vec_std))])
            
            if (np.shape(self.table)[0]==np.shape(table)[1])&(len(np.shape(table))==2):
                base_vec_std = np.array([base_vec_std[i]*np.ones(np.shape(table)[0])[:,np.newaxis] for i in range(len(base_vec_std))])
            
            base_vec_std = base_vec.copy()[:,:,mask]
            vec_fitted_std = np.sqrt(np.array([np.sum((coeff[j]*base_vec_std[:,j,:].T)**2,axis=1) for j in range(len(table))]))
            all_vec_fitted_std = np.array([coeff[j]*base_vec_std[:,j,:].T for j in range(len(table))])

        self.coeff_fitted = coeff
        self.vec_fitted = vec_fitted
        self.vec_fitted_std = vec_fitted_std
        self.all_vec_fitted = all_vec_fitted
        self.all_vec_fitted_std = all_vec_fitted_std
        vec_residues = table - vec_fitted
        vec_residues[table==0] = 0
        
        std1 = np.std(table,axis=1)
        self.rcorr_approx = np.std(vec_fitted,axis=1)/np.where(std1==0,np.nan,std1)
        
        self.vec_residues = vec_residues
        #self.vec_residues_std = np.sqrt((vec_fitted_std)**2+()**2)
        self.weights = weight
        coeff_fitted_std = []
        for i in range(len(table)):
            X = np.mat(base_vec[:,i,:]).T
            XX = np.linalg.inv(X.T*X)
            V = np.mat(np.diag(weight[i]**-1))
            cov = XX * X.T * V * X * XX
            coeff_fitted_std.append(np.sqrt(np.diag(cov)))
        
        self.coeff_fitted_std = np.array(coeff_fitted_std)
        
        self.chi2 = np.sum(vec_residues**2*weight,axis=1)
        coeff_pos = coeff*np.sign(np.median(coeff,axis=0))
        mean_coeff = np.mean(coeff_pos,axis=0)
        if sum(mean_coeff!=0):
            epsilon = 1e-6*np.min(abs(mean_coeff[mean_coeff!=0]))
        else:
            epsilon = 1e-6
        self.zscore_base = mean_coeff/(np.std(coeff_pos,axis=0)+epsilon)
        self.phi_base = np.sum(coeff_pos<0, axis=0)/len(coeff_pos)

    def fit_unique_base(self, base_vec, weight=None, ortho_to=None, offset=False, perm=1, iteration=0):
        """ weights define as 1/sigma**2 """
                
        nb_vec = len(base_vec)
        if ortho_to is not None:
            base_vec = np.vstack([base_vec,ortho_to])
        if offset:
            base_vec = np.vstack([base_vec,np.ones(len(base_vec[0]))])

        tab = self.table.T

        empirical = False
        if weight is None :
            empirical = True
            weight = np.ones(np.shape(tab))
            weight_x = np.ones(np.shape(tab)[0])
        else:
            if len(np.shape(weight))>1: #if a 2D map of noise is provided
                weight_x = np.mean(weight,axis=0)
            else:
                weight_x = weight

        self.debug = []
        for itrt in range(iteration+1):
            coeff = np.linalg.lstsq(base_vec.T*np.sqrt(weight_x)[:,np.newaxis], tab*np.sqrt(weight_x)[:,np.newaxis],rcond=None)[0].T
            coeff_std = np.zeros(np.shape(coeff))

            vec_fitted = np.dot(coeff,base_vec)
            vec_residues = self.table - vec_fitted
            self.debug.append(vec_fitted)
            if iteration:
                mask_res = ~byf.rm_outliers(vec_residues,m=2,kind='inter',axis=1)[0]
                w = np.where(mask_res)
                vec_residues[w[0],w[1]] = 0
                tab = (vec_residues+vec_fitted).T

        dim1 = np.shape(tab)[0]
        dim2 = np.shape(tab)[1]

        if empirical:
            weight = np.ones(np.shape(self.table))
            mad = byf.mad(np.ravel(vec_residues))
            weight /= mad**2
            #weight = 1

        if perm>1: #bootstrap uncertainties
            noise = np.random.randn(dim1,dim2*perm)/np.sqrt(np.hstack([weight.T]*perm))
            tab = np.hstack([tab]*perm)+noise
            
            coeff = np.linalg.lstsq(base_vec.T, tab,rcond=None)[0].T
            coeff_std=np.array([np.std(coeff[i::dim2],axis=0) for i in range(dim2)])
            coeff=np.array([np.median(coeff[i::dim2],axis=0) for i in range(dim2)])

        if ortho_to is not None:
            coeff = coeff[:,0:nb_vec]
            base_vec = base_vec[0:nb_vec]
            coeff_std = coeff_std[:,0:nb_vec]

        vec_fitted = np.dot(coeff,base_vec)

        self.coeff_fitted = coeff
        self.coeff_fitted_std = coeff_std
        self.vec_fitted = vec_fitted
        vec_residues = self.table - vec_fitted
        vec_residues[self.table==0] = 0
        self.vec_residues = vec_residues

        rslope = np.median((self.table-np.mean(self.table,axis=1)[:,np.newaxis])/((self.vec_fitted-np.mean(self.vec_fitted,axis=1)[:,np.newaxis])),axis=1)
        self.rms_w(weight,axis=1)
        rcorr = rslope*np.std(self.vec_fitted,axis=1)/(self.rms+1e-8) # need good weighting of the proxy and the flux
        self.r_coeff_fitted = rcorr
        
        self.chi2 = np.sum(vec_residues**2*weight,axis=1)
        coeff_pos = coeff*np.sign(np.median(coeff,axis=0))
        mean_coeff = np.mean(coeff_pos,axis=0)
        if sum(mean_coeff!=0):
            epsilon = 1e-6*np.min(abs(mean_coeff[mean_coeff!=0]))
        else:
            epsilon = 1e-6
        self.zscore_base = mean_coeff/(np.std(coeff_pos,axis=0)+epsilon)
        self.phi_base = np.sum(coeff_pos<0, axis=0)/len(coeff_pos)
        
    

    def interp1d(self,x,shift,replace=True):
        """shift values should be in units of x and x should be equidistant grid"""

        y = np.array(self.table).copy()
        rv = shift.copy()
        dx = np.median(np.diff(x))

        if len(rv)==len(y):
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

            if replace:
                self.table = y
            else:
                self.table_interp = y
        else:
            print('[ERROR] Shapes of data and RVs are uncompatible')

    def pairplot(self, cycle=0, cols=None, nbins=70, bins_method='scott', 
                 fraction=1., xline=None, yline=None, edgecolor=None, s=10, 
                 n_levels=['2d', [1, 2]], col_species=None, kde_plot=True, fontsize=14,
                 liste=["Blues", "Greens", "Reds","Greys","Purples","Oranges"], ax_labels='diag',
                 color_liste = ['b', 'g', 'r', 'k', 'purple', 'orange'], identity=False,
                 contour_color='k', alpha_c=0.8, alpha_h=0.6, alpha_s=0.9, color_param = None):
        """for a table MxN with M the number of dots, N the number of parameters, cycle=0,1,.. to change the order of plots if species      cols ['k' or 'r', [name1,name2]] column of the table to display      nbins=40 for the kde resampling      fraction=[0,1] fraction of data point display randomly    col_species='name' column for the species"""
        
        if type(self.table)==np.ndarray:
            self.table = pd.DataFrame(self.table)
        
        self.table_backup = self.table
        
        species = [np.ones(len(self.table[self.table.keys()[0]])).astype('bool')]
        keys_table = self.table.keys()
        
        if cols is not None:
            if cols[0]=='k':
                key = np.array(cols[1])
            if cols[0]=='r':
                key= np.array([])
                for name in keys_table:
                    if name not in cols[1]:
                        key=np.append(key, name)
            keys_table = key

        matrix_index = np.arange(1, 1+len(keys_table)**2)
        matrix_index= matrix_index.reshape(len(keys_table), len(keys_table))
        self.keys_table = keys_table
        self.table = self.table[keys_table.tolist()]
        if col_species is not None:
            self.table = self.table.dropna()
        self.index_kept = self.table.index
        
        self.table = self.table_backup.loc[self.index_kept].copy()

        if col_species is not None:
            if type(col_species)!=str:
                species_name = col_species[1]
                col_species = col_species[0]
            else:
                species_name = np.unique(self.table[col_species])
            species = []
            for j in species_name:
                species.append(self.table[col_species]==j)
            keys_table = self.keys_table[self.keys_table!=col_species]
            matrix_index = np.arange(1, 1+len(keys_table)**2)
            matrix_index= matrix_index.reshape(len(keys_table), len(keys_table))
            histo_label = species_name.astype('str').tolist()
        else:
            self.table['dustbin']='trash'
            col_species = 'dustbin'
            histo_label = None
            species_name=np.array(['trash'])
            species = [np.ones(len(self.table)).astype('bool')]
            
        self.table = self.table[keys_table.tolist()+[col_species]]
        self.species = species
        self.histo_label = histo_label
        self.matrix_index = matrix_index
        
        x_limites=[]

        for i, j in enumerate(keys_table):
            table1=[self.table[j].loc[species[items]].dropna() for items in range(len(species))]
            Histo = histo(table1, histo=histo_label, xlabel=r''+str(j),bins=bins_method)
            plt.subplot(len(keys_table), len(keys_table), np.diagonal(matrix_index)[i])
            colors = np.array(color_liste)[np.arange(len(species)).tolist()]
            Histo.plotmany(np.arange(len(species)).tolist(), alpha=alpha_h, colors=colors, normed=True, Show=False, fontsize=fontsize)
            plt.tick_params(labelleft=False, left=False,labelbottom=(ax_labels=='diag'))
            if ax_labels!='diag':
                plt.xlabel('')
            histo_label = ['']*len(species_name)
            ax = plt.gca()
            x_limites.append(ax.get_xlim())

        
        for i,  j in enumerate(matrix_index[np.triu_indices(len(keys_table), 1)]):
            plt.subplot(len(keys_table), len(keys_table), j)
            indices= np.arange(len(species)).tolist()
            save= j.copy()
            for it in range(cycle):
                indices = indices[1:] + [indices[0]]
            for idx in indices:
                kw_sel1 = keys_table[np.triu_indices(len(keys_table), 1)[1][i]]
                kw_sel2 = keys_table[np.triu_indices(len(keys_table), 1)[0][i]]
                if ax_labels!='diag':
                    if kw_sel2==keys_table[0]:
                        plt.title(r''+kw_sel1,fontsize=fontsize)
                        plt.tick_params(labeltop=True)
                    if kw_sel1==keys_table[-1]:
                        plt.tick_params(labelright=True)
                        plt.ylabel(r''+kw_sel2,fontsize=fontsize)
                        ax1 = plt.gca()
                        ax1.yaxis.set_label_position("right")
                x = self.table[kw_sel1].loc[species[idx]]
                DX = x.max()-x.min()
                y = self.table[kw_sel2].loc[species[idx]]
                DY= y.max()-y.min()
                if (kde_plot)&(len(np.unique(x))!=1)&(len(np.unique(y))!=1):
                    nbins=nbins
                    k = kde.gaussian_kde(np.array([x, y]))
                    xi1, yi1 = np.mgrid[x.min()-0.5*DX:x.max()+0.5*DX:nbins*1j, y.min()-0.5*DY:y.max()+0.5*DY:nbins*1j]
                    z = k(np.vstack([xi1.flatten(), yi1.flatten()]))
                    self.z = z
                    if type(n_levels)!=int:
                        if n_levels[0]=='1d':
                            niveaux = np.sort([np.hstack(z)[np.hstack(z).argsort()[::-1][byf.find_nearest(np.cumsum(np.sort(np.hstack(z))[::-1]),(1-2*(1-norm_gauss.cdf(j)))*np.sum(z))[0]]] for j in n_levels[1]])
                        elif n_levels[0]=='2d':
                            niveaux = np.sort([np.hstack(z)[np.hstack(z).argsort()[::-1][byf.find_nearest(np.cumsum(np.sort(np.hstack(z))[::-1]),(1-np.exp(-0.5*j**2))*np.sum(z))[0]]] for j in n_levels[1]])
                        niveaux = np.hstack(niveaux)
                        niveaux = np.sort(niveaux)
                        niveaux = np.append(niveaux, z.max())
                        nlevel=10
                    else:
                        nlevel=n_levels
                        niveaux=None
                    plt.contourf(xi1, yi1, z.reshape(xi1.shape), nlevel, cmap=liste[idx], levels=niveaux, alpha=alpha_c)
                    plt.contour(xi1, yi1, z.reshape(xi1.shape), n_levels, colors=contour_color, levels=niveaux, linewidths=1)
                
                color = np.array(color_liste)[idx]                
                sample = np.random.choice(np.arange(len(x)), np.int(fraction*len(x)), replace=False)
                if color_param is not None:
                    color =  np.array(self.table[color_param].iloc[sample])
                    iq = byf.IQ(color)
                    color[color>np.percentile(color,75)+1.5*iq] = np.percentile(color,75)+1.5*iq
                    color[color<np.percentile(color,25)-1.5*iq] = np.percentile(color,25)-1.5*iq


                plt.scatter(x.iloc[sample], y.iloc[sample], c=color, s=s, edgecolor=edgecolor, alpha=alpha_s,zorder=3)
                if identity:
                    plt.plot(x,x,color='k',zorder=100)
                plt.tick_params(axis='x', direction='in', labelbottom=False, top=True)
                plt.tick_params(axis='y', direction='in', labelleft=False, right=True)
                if xline is not None:
                    plt.axvline(x=xline,color='k')
                if yline is not None:
                    plt.axhline(y=yline,color='k')
            plt.xlim(x_limites[(save-1)%len(keys_table)]); plt.ylim(x_limites[(save-1)//len(keys_table)])
        plt.subplots_adjust(hspace=0, top=0.99, left=0.01, right=0.99, bottom=0.09)
        self.table = self.table_backup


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
            print('X et Y have no the same lenght (%.0f vs %.0f)'%(len(x),len(y)))

        if len(yerr)!=0:
            if len(yerr)==1:
                self.yerr = np.array(yerr[0])
                self.xerr =  np.zeros(len(self.x))
            elif len(yerr)==2:
                self.xerr = np.array(yerr[0])
                self.yerr = np.array(yerr[1])
        else :
            if sum(~np.isnan(self.y.astype('float'))):
                self.yerr = np.ones(len(self.x))*byf.mad(byf.rm_outliers(self.y.astype('float'),m=2,kind='sigma')[1])
                if not np.sum(abs(self.yerr)):
                    self.yerr = np.ones(len(self.x))
            else:
                self.yerr = np.ones(len(self.x))
            self.xerr =  np.zeros(len(self.x))
        
        self.mask_qc = np.ones(len(self.x)).astype('bool')
            
    def rms_w(self):
        if len(self.x[self.mask_qc])>1:
            self.rms = DescrStatsW(self.y[self.mask_qc],weights=1./self.yerr[self.mask_qc]**2).std
            self.weighted_average = DescrStatsW(self.y[self.mask_qc],weights=1./self.yerr[self.mask_qc]**2).mean
            self.stats['rms'] = self.rms
        else:
            self.rms=0
            self.weighted_average = self.y[0]

    def copy(self):
        new_table = tableXY(self.x.copy(),self.y.copy(),self.xerr.copy(),self.yerr.copy())
        new_table.mask_qc = self.mask_qc
        return new_table
    
    def switch(self):
        self.x, self.y = self.y, self.x
        self.xerr, self.yerr = self.yerr, self.xerr
    
    def reverse(self):
        self.x, self.y = self.x[::-1], self.y[::-1]
        self.xerr, self.yerr = self.xerr[::-1], self.yerr[::-1]

    def stack(self):
        self.x = np.hstack(self.x)
        self.y = np.hstack(self.y)
    
    def order(self, order=None):
        if order is None:
            order = self.x.argsort()
        self.order_liste = order
        self.x = self.x[order]
        self.y = self.y[order]
        self.xerr = self.xerr[order]
        self.yerr = self.yerr[order]
    
    def null(self):
        self.yerr = 0*self.yerr
        
    def not_null(self):
        if sum(abs(self.yerr)):
            self.yerr[self.yerr==0] = np.min(self.yerr[self.yerr!=0])
        else:
            self.yerr+=1
            
    def rv_shift(self,rv,method='linear',xmin=None,xmax=None,replace=True,fill_value='extrapolate',x_grid=None):
        """rv in kms, x wavelength in [\AA]"""
        vec = self.copy()

        if x_grid is None:
            change_grid = False
            x_grid = vec.x.copy()
            i1 = 0 ; i2 = len(self.x)
        else:
            change_grid = True
            replace = False
            i1 = 0 ; i2 = len(x_grid)
            xmin = None
            xmax = None

        vec.x = byf.doppler_r(vec.x,rv*1000)[0]
        vec.interpolate(new_grid=x_grid, method=method, fill_value=fill_value)
        
        if xmin is not None:
            i1 = byf.find_nearest(vec.x,xmin)[0][0]

        if xmax is not None:
            i2 = byf.find_nearest(vec.x,xmax)[0][0]      
        
        if replace:
            self.y[i1:i2] = vec.y[i1:i2]
        else:
            if change_grid :
                self.shifted = vec.copy()
            else:
                self.shifted = self.copy()
            self.shifted.y[i1:i2] = vec.y[i1:i2]
            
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
        self.clipped.mask_qc = self.mask_qc[mask]
        if replace==True:
            self.x = self.x[mask] ; self.y = self.y[mask] ; self.yerr = self.yerr[mask] ; self.xerr= self.xerr[mask] ; self.mask_qc = self.mask_qc[mask]
        else:
            self.clipx = self.x[mask] ; self.clipy=self.y[mask] ; self.clipyerr = self.yerr[mask] ; self.clipxerr=self.xerr[mask]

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
            self.mask_qc = self.mask_qc[mask]

    def supress_zero(self):
        mask = ~(self.x==0)&~(self.y==0)
        if sum(~mask)==len(mask):
            self.replace_zero()
        else:
            self.mask_not_zero = mask
            self.x = self.x[mask]
            self.y = self.y[mask]
            self.xerr = self.xerr[mask]
            self.yerr = self.yerr[mask]
            self.mask_qc = self.mask_qc[mask]

    def replace_nan(self,value=None):
        if value is None:
            self.y[np.isnan(self.y)] = np.random.randn(sum(np.isnan(self.y)))
            self.x[np.isnan(self.x)] = np.random.randn(sum(np.isnan(self.x)))
            self.yerr[np.isnan(self.yerr)] = np.random.randn(sum(np.isnan(self.yerr)))
            self.xerr[np.isnan(self.xerr)] = np.random.randn(sum(np.isnan(self.xerr)))
        else:
            self.y[np.isnan(self.y)] = value
            self.x[np.isnan(self.x)] = value

    def supress_inf(self):
        mask = ~(abs(self.x)==np.inf)&~(abs(self.y)==np.inf)&~(abs(self.yerr)==np.inf)&~(abs(self.xerr)==np.inf)
        self.mask_not_inf = mask
        self.x = self.x[mask]
        self.y = self.y[mask]
        self.xerr = self.xerr[mask]
        self.yerr = self.yerr[mask]
        self.mask_qc = self.mask_qc[mask]

    def supress_mask(self,mask):
        self.x = self.x[mask]
        self.y = self.y[mask]
        self.xerr = self.xerr[mask]
        self.yerr = self.yerr[mask]  
        self.mask_qc = self.mask_qc[mask]  
    
    def recenter(self, who='both',weight=False):
        if (who=='X')|(who=='both')|(who=='x'):
            self.xmean = np.nanmean(self.x)
            self.x = self.x - np.nanmean(self.x)
        if (who=='Y')|(who=='both')|(who=='y'):
            self.ymean = np.nanmean(self.y)
            self.y = self.y - np.nanmean(self.y)
    
    def backup(self):
        self.x = self.x_backup.copy()
        self.y = self.y_backup.copy()
        self.xerr = self.xerr_backup.copy()
        self.yerr = self.yerr_backup.copy()
    
    def scatter(self,c = 'none',alpha=np.ones(1),cmap='viridis',zorder=100,vmin=None,vmax=None,edgecolor=None):
        if type(c)!=str:
            c = np.array(c)[self.x.argsort()]
        else: 
            c = np.arange(len(self.x))
        
        c1 = c.copy()
        c1[c1<np.nanpercentile(c1,16)] = np.nanpercentile(c1,16)
        c1[c1>np.nanpercentile(c1,84)] = np.nanpercentile(c1,84)
        c1 -= c1.min()
        c1 = c1/(c1.max()-c1.min())

        if cmap=='viridis':   
            c1 = plt.cm.viridis(c1) # must be a number between 0 and 1000
        elif cmap=='seismic':
            c1 = plt.cm.seismic(c1)     
        if len(alpha)!=1:
            c1[:,-1] = alpha
            plt.scatter(self.x[self.x.argsort()], self.y[self.x.argsort()], c = c1, zorder=zorder)
        else:
            if vmin is None:
                vmin = np.nanpercentile(c,16)
            if vmax is None:
                vmax = np.nanpercentile(c,84)
            plt.scatter(self.x[self.x.argsort()], self.y[self.x.argsort()], c = c, cmap=cmap, zorder=zorder, vmin=vmin, vmax=vmax, edgecolor=edgecolor)

    def myscatter(self,num=True, liste=None, factor=30,color='b', alpha=1, x_offset=0, y_offset=0, color_text='k',modulo=None,fontsize=9):
        n = np.arange(len(self.x)).astype('str')  
        if modulo is not None:
            newx = self.x%modulo
        else:
            newx = self.x
        plt.scatter(np.array(newx), np.array(self.y),color=color,alpha=alpha)
        ax = plt.gca()
        dx = (ax.get_xlim()[1]-ax.get_xlim()[0])/factor
        dy = (ax.get_ylim()[1]-ax.get_ylim()[0])/factor
        if num:
            for i, txt in enumerate(n):
                plt.annotate(txt, (np.array(newx)[i]+x_offset, np.array(self.y)[i]+y_offset),color=color_text,fontsize=fontsize)
        if liste is not None:
            for i, txt in enumerate(liste):
                plt.annotate(txt, (np.array(newx)[i]+dx+x_offset, np.array(self.y)[i]+dy+y_offset),color=color_text,fontsize=fontsize)           
            
    def plot(self, Show=False, color='k', label='', ls='', lw=2, offset=0, mask=None, capsize=0, fmt='o', markersize=6, zorder=1, species=None, alpha=1, modulo=None, modulo_norm=False, cmap=None, new=False, phase_mod=0, shift_mod=0, periodic=False, frac=1, yerr=True, xerr=True, sp=None, highlight_seasons=False, cmin=None, cmax=None, transit_table=None):
        
        '''For the mask give either the first and last index in a list [a,b] or the mask boolean'''
        
        mask_qc = self.mask_qc

        if modulo==100000: #default value in YARARA
            modulo=None
        
        if transit_table is not None:
            modulo=1 #
        
        if (modulo is not None)&(cmap is None):
            try:
                cmap = {'k':'viridis','b':'Blues','r':'Reds','g':'Greens'}[color]
            except:
                cmap = 'viridis'
        if (len(self.x)>25000)&(ls=='')&(modulo is None):
            ls='-'
        
        if species is None:
            species = np.ones(len(self.x))

        if highlight_seasons:
            self.split_seasons(min_gap=highlight_seasons,Plot=False)
            species = self.seasons_species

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
            elif type(mask[0])==int:
                mask2 = np.zeros(len(self.x)).astype('bool')
                mask2[mask[0]:mask[1]]=True
            else:
                mask2 = mask

            loc = np.where(species[mask2]==selection)[0]
            
            sel = np.arange(len(loc))
            if frac!=1:
                sel = np.random.choice(np.arange(len(loc)),size=int(frac*len(loc)),replace=False)

            self.debug = mask_qc,mask2,loc,sel

            qc = mask_qc[mask2][loc][sel]

            if new:
                plt.figure()
                
            if sp is not None:
                plt.subplot(sp)
            
            if ls!='':
                if color is not None:
                    if len(color)==len(self.x):
                        points   = np.array([self.x, self.y]).T.reshape(-1, 1, 2)
                        segments = np.concatenate([points[:-1], points[1:]], axis=1)
                        if cmin is None:
                            cmin = np.nanpercentile(color,5)
                        if cmax is None:
                            cmax = np.nanpercentile(color,95)
                        norm = plt.Normalize(cmin, cmax)    
                        lc = LineCollection(segments, cmap=cmap, norm=norm,lw=lw)
                        lc.set_array(color)
                        line = plt.gca().add_collection(lc)
                        #axc = fig.colorbar(line, ax=plt.gca())
                    else:
                        plt.plot(self.x[mask2][loc][sel],self.y[mask2][loc][sel]+offset,ls=ls,lw=lw,zorder=zorder,label=label,color=color,alpha=alpha)
                else:
                    plt.plot(self.x[mask2][loc][sel],self.y[mask2][loc][sel]+offset,ls=ls,lw=lw,zorder=zorder,label=label,color=color,alpha=alpha)
            else:
                if modulo is not None:
                    if transit_table is not None:
                        self.convert_transit(transit_table,dtime=5,replace=False,Plot=True,fmt=fmt,color=color)
                    else:
                        norm = ((1-modulo_norm)+modulo_norm*modulo)
                        new_x = ((self.x[mask2][loc]-phase_mod)%modulo)/norm-shift_mod
                        plt.errorbar(new_x[sel], self.y[mask2][loc][sel]+offset, xerr=self.xerr[mask2][loc][sel], yerr=self.yerr[mask2][loc][sel]*int(yerr), fmt=fmt, color=color, alpha=alpha, capsize=capsize, label=label, markersize=markersize,zorder=zorder)
                        cmapvalue = np.arange(len(self.x))[mask2][loc][sel]
                        plt.scatter(new_x[sel], self.y[mask2][loc][sel]+offset, marker='o', c=cmapvalue, cmap=cmap, s=markersize,zorder=zorder*100,vmin=np.nanpercentile(cmapvalue,16),vmax=np.nanpercentile(cmapvalue,84))
                        if periodic:
                            for i in range(int(np.float(periodic))):
                                plt.errorbar(new_x[sel] - (i+1)*modulo/norm, self.y[mask2][loc][sel]+offset, xerr=self.xerr[mask2][loc][sel], yerr=self.yerr[mask2][loc][sel], fmt=fmt, color=color, alpha=0.3, capsize=capsize, markersize=markersize, zorder=zorder)
                                plt.errorbar(new_x[sel] + (i+1)*modulo/norm, self.y[mask2][loc][sel]+offset, xerr=self.xerr[mask2][loc][sel], yerr=self.yerr[mask2][loc][sel], fmt=fmt, color=color, alpha=0.3, capsize=capsize, markersize=markersize, zorder=zorder)
                else:
                    plt.errorbar(self.x[mask2][loc][sel][qc], self.y[mask2][loc][sel][qc]+offset, xerr=self.xerr[mask2][loc][sel][qc]*int(xerr), yerr=self.yerr[mask2][loc][sel][qc]*int(yerr), fmt=fmt, color=color, alpha=alpha, capsize=capsize, label=label, markersize=markersize,zorder=zorder)
                    plt.errorbar(self.x[mask2][loc][sel][~qc], self.y[mask2][loc][sel][~qc]+offset, xerr=self.xerr[mask2][loc][sel][~qc]*int(xerr), yerr=self.yerr[mask2][loc][sel][~qc]*int(yerr), fmt='x', color=color, alpha=alpha, capsize=capsize, markersize=markersize,zorder=zorder)
        if Show==True:
            if label!='':
                plt.legend()
            plt.show()
            
    def find_max(self, vicinity = 3, sort=False):
        self.index_max, self.y_max = byf.local_max(self.y,vicinity = vicinity)
        self.index_max = self.index_max.astype('int') 
        self.x_max = self.x[self.index_max.astype('int')]
        if sort:
            ordering = np.argsort(self.y_max)
            self.y_max = self.y_max[ordering]
            self.x_max = self.x_max[ordering]
        self.max_extremum = tableXY(self.x_max,self.y_max)

    def find_min(self, vicinity = 3, sort=False):
        self.index_min, self.y_min = byf.local_max(-self.y,vicinity = vicinity)
        self.index_min = self.index_min.astype('int') 
        self.y_min *=-1
        self.x_min = self.x[self.index_min.astype('int')]
        if sort:
            ordering = np.argsort(self.y_min)
            self.y_min = self.y_min[ordering]
            self.x_min = self.x_min[ordering]
        self.min_extremum = tableXY(self.x_min,self.y_min)
    
    def smooth(self,box_pts = 5,shape='rectangular',replace=True):
        self.y_smoothed = byf.smooth(self.y,box_pts,shape=shape)
        
        self.smoothed = tableXY(self.x,self.y_smoothed,self.xerr,self.yerr)
        
        if replace:
            self.x_backup = self.x.copy()
            self.y_backup = self.y.copy()
            self.xerr_backup = self.xerr.copy()
            self.yerr_backup = self.yerr.copy()
            self.y = self.y_smoothed
        
    def masked(self,mask,replace=True):
        if replace:
            self.x = self.x[mask]
            self.y = self.y[mask]
            self.xerr = self.xerr[mask]
            self.yerr = self.yerr[mask]
            self.mask_qc = self.mask_qc[mask]
        else:
            new_table = tableXY(self.x[mask],self.y[mask],self.xerr[mask],self.yerr[mask])
            new_table.mask_qc = self.mask_qc[mask]
            return new_table
    
    def substract_rolling(self, windows, replace=False, Draw=False,color='r',color_p='k',lw=1.5,alpha_p=0.5,zorder=10,quantile=0.5):
        model = np.ravel(pd.DataFrame(self.y).rolling(windows,center=True,min_periods=1).quantile(quantile))
        sub_model = self.y-model
        
        self.detrend_roll = tableXY(self.x,sub_model,self.xerr,self.yerr)
        
        if Draw:
            self.plot(color=color_p,alpha=alpha_p)
            plt.plot(self.x,model,color=color,lw=lw,zorder=zorder)
        if replace:
            self.x_backup = self.x.copy()
            self.y_backup = self.y.copy()
            self.xerr_backup = self.xerr.copy()
            self.yerr_backup = self.yerr.copy()
            self.y = sub_model
        else :
            self.sub_model = sub_model

    def substract_line(self, replace=False, weight=True, Draw=False, param=False):
        ''''current model line(a,b)'''
        if param is not False:
            par = param
        else:
            if weight:
                self.fit_line_weighted(Draw=Draw)
                par = [self.lin_slope_w, self.lin_intercept_w]
            else :
                par = self.fit_line(Draw=Draw) 
                par = [self.lin_slope, self.lin_intercept]
        a, b = par[0], par[1]
        model = np.polyval([a, b], self.x)
        sub_model = self.y-model
        self.detrend_line = tableXY(self.x,sub_model,self.xerr,self.yerr)
        
        if replace:
            self.x_backup = self.x.copy()
            self.y_backup = self.y.copy()
            self.xerr_backup = self.xerr.copy()
            self.yerr_backup = self.yerr.copy()
            self.y = sub_model
        else :
            self.sub_model = sub_model
    
    def substract_polydisc(self, cut, degree=0, replace=False, Draw=False):
        self.fit_discontinuity(cut,degree=degree,Draw=Draw)
        sub_model = self.y - self.discontinuity_fitted
        self.detrend_polydisc = tableXY(self.x,sub_model,self.xerr,self.yerr)
        self.model = self.y - sub_model

        if replace:
            self.x_backup = self.x.copy()
            self.y_backup = self.y.copy()
            self.xerr_backup = self.xerr.copy()
            self.yerr_backup = self.yerr.copy()
            self.y = sub_model
        else :
            self.sub_model = sub_model  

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
    
    def substract_polyenv(self,deg,envelop,replace=False, Draw=False,iteration=30,m=2,frac_max_rm=0.50,debug=False):
        
        self.fit_polyenv(
            envelop=envelop,
            deg=deg,
            iteration=iteration,
            m=m,
            frac_max_rm=frac_max_rm,
            Plot=Draw,
            debug=debug)
        
        self.model = self.polyenv_model
        sub_model = self.y - self.model
        self.detrend_polyenv = tableXY(self.x,sub_model,self.xerr,self.yerr)

        if replace:
            self.x_backup = self.x.copy()
            self.y_backup = self.y.copy()
            self.xerr_backup = self.xerr.copy()
            self.yerr_backup = self.yerr.copy()
            self.y = sub_model
        else :
            self.sub_model = sub_model  

    def substract_polyfit(self, deg, replace=False, Draw=False, mask=None):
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
        
        if mask is None:
            mask = np.ones(len(self.x)).astype('bool')

        if model is None:
            self.poly_coefficient = np.polyfit(self.x[mask], self.y[mask], deg, w = np.sqrt(w))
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

    def substract_model(self, *par,replace=False):
        """current model line(a,b)"""
        try: 
            a, b = par[0], par[1]
        except IndexError:
            a, b = par[0]
        model = np.polyval([a, b], self.x)
        sub_model = self.y-model
        
        self.detrend_model = tableXY(self.x,sub_model,self.xerr,self.yerr)
        
        if replace == True:
            self.x_backup = self.x.copy()
            self.y_backup = self.y.copy()
            self.xerr_backup = self.xerr.copy()
            self.yerr_backup = self.yerr.copy()
            self.y = sub_model
        if replace == False:
            self.sub_model = sub_model

    def fit_spearman(self):
        self.rho_spearman, self.pval_spearman = stats.spearmanr(self.x,self.y)
        self.r_pearson, self.pval_pearson = stats.pearsonr(self.x,self.y)
        self.tau_kendall, self.pval_kendall = stats.kendalltau(self.x,self.y)
        
        self.stats['r_pearson'] = self.r_pearson
        self.stats['pval_pearson'] = self.pval_pearson
        self.stats['rho_spearman'] = self.rho_spearman
        self.stats['pval_spearman'] = self.pval_spearman
        self.stats['tau_kendall'] = self.tau_kendall
        self.stats['pval_kendall'] = self.pval_kendall
    
    def fit_base(self,base_vec,Plot=False,num_sim=1,base_vec_std=None,mask=None,ortho_to=None,flag=None):
        new = table(self.y[:,np.newaxis].T)
        if mask is None:
            mask = np.ones(len(self.x)).astype('bool')
        
        weights = (1/self.yerr[:,np.newaxis].T)**2
        if flag is not None:
            weights[:,flag.astype(bool)] = np.min(weights)/1000 #arbitrary since 0 crash on lesta numpy version
        
        new.fit_base(base_vec, weight=weights, num_sim=num_sim, base_vec_std=base_vec_std, mask=mask, ortho_to=ortho_to)
        
        self.vec_ortho = new.vec_ortho 

        self.coeff_fitted_std = new.coeff_fitted_std[0]
        self.coeff_fitted = new.coeff_fitted[0]
        self.coeff_fitted_std2 = new.coeff_std
        self.coeff_fitted2 = new.coeff_mean
        if np.sum(abs(new.vec_fitted_std[0])):
            self.vec_fitted = tableXY(self.x[mask],new.vec_fitted[0],new.vec_fitted_std[0])
        else:
            self.vec_fitted = tableXY(self.x[mask],new.vec_fitted[0],0*self.x[mask])
        self.all_vec_fitted = new.all_vec_fitted[0]
        self.all_vec_fitted_std = new.all_vec_fitted_std[0]


        self.vec_residues = tableXY(self.x[mask],new.vec_residues[0],np.sqrt(self.yerr[mask]**2+new.vec_fitted_std[0]**2))
        if Plot:
            self.plot()
            plt.plot(self.x,self.vec_fitted.y,color='r')
            
    def rolling(self,window=1,quantile=None,median=True,iq=True):
        if median:
            self.roll_median = np.ravel(pd.DataFrame(self.y).rolling(window,min_periods=1,center=True).quantile(0.50))
        if iq:
            self.roll_Q1 = np.ravel(pd.DataFrame(self.y).rolling(window,min_periods=1,center=True).quantile(0.25))
            self.roll_Q3 = np.ravel(pd.DataFrame(self.y).rolling(window,min_periods=1,center=True).quantile(0.75))
            self.roll_IQ = self.roll_Q3-self.roll_Q1
        if quantile is not None:
            self.roll = np.ravel(pd.DataFrame(self.y).rolling(window,min_periods=1,center=True).quantile(quantile))

    def rolling_quantile(self,window=1, quantile=0.50):        
        return np.ravel(pd.DataFrame(self.y).rolling(window,min_periods=1,center=True).quantile(quantile))
    
    def fit_line(self, perm=1000, Draw=False, color='k', info=False, fontsize=13, label=True, compute_r=True, offset=True, recenter=True, info_printed=['r','s','i','rms'],loc_legend=0,ls='-.',s_end_point=0):
        k = perm
        self.yerr[self.yerr==0] = [np.min(self.yerr),0.1][np.min(self.yerr)==0] #to avoid 0 value
        
        w = 1/self.yerr**2    
        if offset:    
            A = np.array([(self.x-np.mean(self.x)*int(recenter)),np.ones(len(self.x))]).T
        else:
            A = np.array([self.x]).T

        A = A *np.sqrt(w)[:,np.newaxis]
        B = np.array([self.y]*(k+1)).T
        noise = np.random.randn(np.shape(B)[0],np.shape(B)[1])/np.sqrt(w)[:,np.newaxis] ; noise[:,0] = 0
        B = B + noise
        Bmean = np.sum(B*w[:,np.newaxis],axis=0)/np.sum(w)*int(recenter)
        Brms = np.sqrt(np.sum(((B-Bmean)**2*w[:,np.newaxis]),axis=0)/np.sum(w))
        B = B*np.sqrt(w)[:,np.newaxis]
        Cmean = np.sum(self.x*w,axis=0)/np.sum(w)*int(recenter)
        Crms = np.sqrt(np.sum(((self.x-Cmean)**2*w),axis=0)/np.sum(w))

        self.s = np.linalg.lstsq(A,B,rcond=None)[0][0]
        if offset:
            self.i = np.linalg.lstsq(A,B,rcond=None)[0][1]      
        else:
            self.i = self.s*0

        self.lin_slope_w = np.mean(self.s)
        self.lin_errslope_w = np.std(self.s)
        
        self.lin_intercept_w = np.mean(self.i)
        self.lin_errintercept_w = np.std(self.i)

        self.stats['lin_slope_w'] = self.lin_slope_w
        self.stats['lin_slope_w_std'] = self.lin_errslope_w
        self.stats['lin_intercept_w'] = self.lin_intercept_w
        self.stats['lin_intercept_w_std'] = self.lin_errintercept_w     

        if compute_r:
            self.r = self.s*Crms/Brms        
            self.r_pearson_w = np.mean(self.r)
            self.r_errpearson_w = np.std(self.r)
        else:
            self.r_pearson_w = np.inf
            self.r_errpearson_w = np.inf
            
        self.stats['r_pearson_w'] = self.r_pearson_w
        self.stats['r_pearson_w_std'] = self.r_errpearson_w
        
        
        temp = tableXY(self.x, self.y-((self.x-np.mean(self.x)*int(recenter))*self.lin_slope_w+self.lin_intercept_w), self.yerr)
        temp.rms_w()
        self.vec_res = temp
        self.fit_line_rms = temp.rms
        self.chi2 = np.sum((temp.y**2/temp.yerr**2)[self.x!=0])/(sum(self.x!=0)-2)
        self.chi2_h0 = np.sum((self.y**2/self.yerr**2)[self.x!=0])/(sum(self.x!=0)-2)
        
        if Draw:
            if label:
                lbl = ''
                if perm==1:
                    symb = '|'
                    lbl = ' $\\mathcal{R}$=%.2f %s S=%.2f %s I=%.2f %s rms=%.2f'%(self.r_pearson_w,symb,self.lin_slope_w,symb,self.lin_intercept_w,symb,temp.rms)
                else:
                    symb = '\n'
                    txt = {
                        'r':['$\\mathcal{R}$',self.r_pearson_w, self.r_errpearson_w],
                        's':['S',self.lin_slope_w, self.lin_errslope_w],
                        'i':['I',self.lin_intercept_w, self.lin_errintercept_w],
                        'rms':['rms',temp.rms,0]}
                    for n,prin in enumerate(info_printed):
                        l1,l2,l3 = txt[prin]
                        if n!=0:
                            lbl = lbl+'%s'%(symb)
                        if l3!=0:
                            lbl = lbl+' '+l1+' = %.2f $\\pm$ %.2f'%(l2,l3)
                        else:
                            lbl = lbl+' '+l1+' = %.2f'%(l2)

                plt.plot(self.x,(self.x-np.mean(self.x)*int(recenter))*self.lin_slope_w+self.lin_intercept_w,color=color,ls=ls,label=lbl)
            else:
                plt.plot(self.x,(self.x-np.mean(self.x)*int(recenter))*self.lin_slope_w+self.lin_intercept_w,color=color,ls=ls)
            if s_end_point:
                x1 = np.nanmin(self.x)
                x2 = np.nanmax(self.x)
                y1 = (x1-np.mean(self.x)*int(recenter))*self.lin_slope_w+self.lin_intercept_w
                y2 = (x2-np.mean(self.x)*int(recenter))*self.lin_slope_w+self.lin_intercept_w
                plt.scatter([x1,x2],[y1,y2],s=s_end_point,ec='k',color=color,zorder=100)
        if info&Draw:
            plt.legend(fontsize=fontsize,loc=loc_legend)
    
    
    
    def fit_line_weighted(self, Draw=False, Infos=False,color='k'):
        X = self.x ; Y = self.y
        X = sm.add_constant(X)
        if sum(1/self.yerr**2)==0: #arbitrar weights uniform if no error bar
            if np.std(self.y)!=0:
                self.yerr = np.std(self.y)*np.ones(len(self.yerr))
            else:
                self.yerr = np.ones(len(self.yerr))
        wls_model = sm.WLS(Y, X, weights=1/self.yerr**2)
        results = wls_model.fit()
        self.lin_slope_w = results.params[1] ; self.lin_intercept_w = results.params[0]
        self.r_pearson_w = np.sqrt(results.rsquared)*np.sign(results.params[1])
        self.p_val_w = results.pvalues[1]
        self.lin_errslope_w = results.bse[1] ;  self.lin_errintercept_w = results.bse[0]
        self.rms_w() ; rms1 = self.rms ; rms2 = np.std(self.x)
        self.r_err_w = self.lin_errslope_w*rms2/rms1
        if Draw==True:
            plt.plot([np.min(self.x), np.max(self.x)], [self.lin_intercept_w+self.lin_slope_w*np.min(self.x), self.lin_intercept_w+self.lin_slope_w*np.max(self.x)], 
                     linestyle='-.', color=color, linewidth=1,label=r'S = %.2f $\pm$ %.2f'%(self.lin_slope_w,self.lin_errslope_w)+ '\n'+ r'$\mathcal{R}$ = %.2f '%(self.r_pearson_w))
        if Infos==True:
            print(results.summary())
            plt.legend()
    
    def fit_line_odr(self, Draw=False, Infos=False,color='r'):
        def line_func(p, x):
             m, c = p
             return m*x + c

        quad_model = odr.Model(line_func)
        data = odr.RealData(self.x, self.y, sx=self.xerr, sy=self.yerr)
        model = odr.ODR(data, quad_model, beta0=[0., 1.])
        out = model.run()   
        
        self.odr_slope, self.odr_intercept = out.beta
        self.odr_errslope, self.odr_errintercept = out.sd_beta
        self.odr_res_var = out.res_var
        
        if Draw:
            x_fit = np.linspace(np.min(self.x), np.max(self.x), 1000)
            y_fit = line_func(out.beta, x_fit)
            self.plot()
            plt.plot(x_fit, y_fit, color=color,zorder=10)
            

    def fit_poly(self, Draw = False, d = 2, color='r',cov=True):
        if np.sum(self.yerr)!=0:
            weights=self.yerr
        else :
            weights =np.ones(len(self.x))
        if cov:
            coeff, V = np.polyfit(self.x, self.y, d, w=1/weights,cov=cov)
            self.cov = V
            self.err = np.sqrt(np.diag(V))
        else:
            coeff= np.polyfit(self.x, self.y, d, w=1/weights,cov=cov)
        self.poly_coefficient = coeff
        self.vec_fitted = np.polyval(coeff, self.x)
        self.chi2 = np.sum((self.y-np.polyval(coeff,self.x))**2)/np.sum(self.yerr**2)
        self.bic = self.chi2+(d+1)*np.log(len(self.x))
        if Draw==True:
            new_x = np.linspace(self.x.min(),self.x.max(),10000)
            plt.plot(new_x, np.polyval(coeff, new_x), linestyle='-.', color=color, linewidth=1)
            #uncertainty = np.sqrt(np.sum([(err[j]*new_x**j)**2 for j in range(len(err))],axis=0))
            #plt.fill_between(new_x,np.polyval(coeff, new_x)-uncertainty/2,np.polyval(coeff, new_x)+uncertainty/2,alpha=0.4,color=color)

    def fit_poly2d(self,z,zerr=None,expo1=3,expo2=3,maximum=True,Draw=False,cmap='seismic',ax_label = '',vmin=None,vmax=None,alpha_p=1,x_grid=None,y_grid=None,fmt='%.3e',print_equation=False,pad=0,verbose=True):
        """make the 2d map of the sum_i,j x**i*y**j maximum cut the mixed coefficient such i+j<max(i,j)"""
        self.z = z
        if zerr is not None:
            self.zerr= zerr
        else:
            self.zerr=np.ones(len(self.z))
        nb_par, Surface_test, S_test = byf.make_poly2D(expo1,expo2,maxi=maximum)
        p0 = np.zeros(nb_par)
        par, popt = curve_fit(Surface_test,(self.x,self.y),z,p0)
        self.poly2_coefficient = par
        self.poly_model = S_test
        self.z_fitted = np.ravel(S_test(self.x[:,np.newaxis],self.y[:,np.newaxis],par))
        self.z_res = self.z - self.z_fitted
        self.chi2 = np.sum(self.z_res**2/self.zerr**2)
        self.bic = self.chi2+len(popt)*np.log(len(self.z))
        
        self.z_all_fitted = np.array([np.ravel(S_test(self.x[:,np.newaxis],self.y[:,np.newaxis],np.where(par==i,par,0))) for i in par])

        if x_grid is None:
            x_grid = np.linspace(self.x.min(),self.x.max(),200)
        if y_grid is None:
            y_grid = np.linspace(self.y.min(),self.y.max(),200)

        X,Y = np.meshgrid(x_grid,y_grid)
        Z_fit = S_test(X,Y,par)
        self.poly2d_model = np.array([X.flatten(),Y.flatten(),Z_fit.flatten()]).T

        if verbose:
            printable = byf.print_poly2d_equation(par,expo1,expo2,maximum,fmt)
            print(printable)

        if Draw:
            if vmin is None:
                vmin=z.min()
            if vmax is None:
                vmax=z.max()

            if plt_version >330:
                plt.pcolor(X,Y,Z_fit,shading='auto',vmin=vmin,vmax=vmax,cmap=cmap)
            else:
                plt.pcolor(X,Y,Z_fit,vmin=vmin,vmax=vmax,cmap=cmap)                
            ax = plt.colorbar(pad=pad)
            ax.ax.set_ylabel(ax_label,fontsize=14)
            plt.scatter(self.x,self.y,c=z,edgecolor='k',vmin=vmin,vmax=vmax,cmap=cmap,alpha=alpha_p)
            if print_equation:
                plt.title(r'$'+printable+'$')

    def rm_out(self, who='Y', m=2, kind='inter', bin_length=0, replace=True):
        vec = self.copy()
        if bin_length:
            self.night_stack(bin_length=bin_length,replace=False)
            vec_binned = self.stacked.copy()
        else:
            vec_binned = self.copy()
            
        if who=='Xerr':
            mask = byf.rm_outliers(self.xerr, m=m, kind=kind)[0]
            vec_binned = vec_binned.xerr
            vec = vec.xerr
        if who=='Yerr':
            mask = byf.rm_outliers(self.yerr, m=m, kind=kind)[0]
            vec_binned = vec_binned.yerr
            vec = vec.yerr
        if who=='Y':
            mask = byf.rm_outliers(self.y, m=m, kind=kind)[0]
            vec_binned = vec_binned.y
            vec = vec.y
        if who=='X':
           mask = byf.rm_outliers(self.x, m=m, kind=kind)[0]
           vec_binned = vec_binned.x
           vec = vec.x
         
        if bin_length:
            outputs = byf.rm_outliers(vec_binned,m=m,kind=kind,return_borders=True)
            mask = (vec>=outputs[-1])&(vec<=outputs[-2])
           
        if who =='both':
            mask = byf.rm_outliers(self.x, m=m, kind=kind)[0] & byf.rm_outliers(self.y, m=m, kind=kind)[0] 
        self.mask = mask
        if replace:
            self.x = self.x[mask]
            self.y = self.y[mask]
            self.yerr = self.yerr[mask]
            self.xerr = self.xerr[mask]
            self.mask_qc = self.mask_qc[mask]
        
        
    def replace_outliers(self, m=2, kind='inter',mask=None):
        if mask is None:
            mask = byf.rm_outliers(self.y, m=m, kind=kind)[0]
        self.mask = mask
        num = np.arange(len(self.x))[~mask]
        for j in num:
            if j==0:
                self.y[0] = 2*self.y[1]-self.y[2]
            elif j == len(self.x)-1:
                self.y[-1] = 2*self.y[-2]-self.y[-3]
            else:
                self.y[j] = 0.5*(self.y[j+1]+self.y[j-1])
    
    def corr(self,tablexy,new=False,detrend=0,color='k',cmap=None,capsize=3,fontsize=13, recenter=True, Draw=True,info=True,label=True,info_printed=['r','s','i','rms'],loc_legend=0,alpha=1,ls='-.',s_end_point=0):
        
        table = self.copy()
        if type(tablexy)==np.ndarray:
            table2 = tableXY(table.x,tablexy)
            table2.null()
        else:
            table2 = tablexy.copy()
        if detrend:
            table.substract_polyfit(detrend,replace=True)
            table2.substract_polyfit(detrend,replace=True)
        
        n = tableXY(table2.y, table.y, table2.yerr, table.yerr)
        if Draw:
            n.plot(new=new,color=color,capsize=capsize,alpha=alpha)
            if cmap is not None:
                plt.scatter(n.x, n.y, c=self.x, cmap=cmap, zorder=10)        
        n.fit_spearman()
        n.fit_line(info=info,Draw=Draw,fontsize=fontsize,color=color,recenter=recenter,label=label,info_printed=info_printed,loc_legend=loc_legend,ls=ls,s_end_point=s_end_point)
        
        return n
        
    
    def night_stack(self,db=0,bin_length=1,replace=False):
        
        jdb = self.x
        vrad = self.y
        vrad_std = self.yerr.copy()

        if not np.sum(vrad_std): #to avoid null vector
            vrad_std+=1    

        vrad_std[vrad_std==0] = np.nanmax(vrad_std[vrad_std!=0]*10)    
        
        weights = 1/(vrad_std)**2
        weights[weights!=weights] = np.nanmin(weights)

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
        
    def match_x(self,table_xy,replace=False):
        match = byf.match_nearest(self.x,table_xy.x)[:,0:2].astype('int')
        if replace:
            self.x, self.y, self.xerr, self.yerr = self.x[match[:,0]], self.y[match[:,0]], self.xerr[match[:,0]], self.yerr[match[:,0]]
            table_xy.x, table_xy.y, table_xy.xerr, table_xy.yerr = table_xy.x[match[:,1]], table_xy.y[match[:,1]], table_xy.xerr[match[:,1]], table_xy.yerr[match[:,1]]
        else:
            v1 = tableXY(self.x[match[:,0]], self.y[match[:,0]], self.xerr[match[:,0]], self.yerr[match[:,0]])
            v2 = tableXY(table_xy.x[match[:,1]], table_xy.y[match[:,1]], table_xy.xerr[match[:,1]], table_xy.yerr[match[:,1]])
            return v1,v2
    
    def interpolate(self, new_grid = 'auto', method = 'cubic', replace = True, interpolate_x=True, fill_value='extrapolate', scale='lin'):
        
        if scale!='lin':
            self.inv()
        
        if type(new_grid)==str:
            new_grid = np.linspace(self.x.min(),self.x.max(),10*len(self.x))
        if type(new_grid)==int:
            new_grid = np.linspace(self.x.min(),self.x.max(),new_grid*len(self.x))

        if len(self.x)==len(new_grid):
            if np.sum(new_grid!=self.x)!=0:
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
                    self.mask_qc = np.ones(len(new_grid)).astype('bool')
                    
                    if scale!='lin':
                        self.inv()
        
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

                    if scale!='lin':
                        self.interpolated.inv()
                        self.inv()

    def interpolate2d(self, z, new_grid = 'auto', method = 'linear', replace = True, fill_value = 'extrapolate'):
        
        if type(new_grid)==str:
            X, Y = np.meshgrid(np.linspace(self.x.min(),self.x.max(),50),np.linspace(self.y.min(),self.y.max(),50))
        elif type(new_grid)==int:
            X, Y = np.meshgrid(np.linspace(self.x.min(),self.x.max(),new_grid),np.linspace(self.y.min(),self.y.max(),new_grid))
        else:
            X,Y = new_grid


        if replace:
            self.x_backup = self.x.copy()
            self.y_backup = self.y.copy()
            self.z_backup = z.copy()
 
            self.z = np.ravel(griddata((self.x, self.y), z, (X, Y), method=method))
            self.x = np.ravel(X)
            self.y = np.ravel(Y)
  
        else:
            self.z_interp = griddata((self.x, self.y), z, (X, Y), method=method)
            self.x_interp = X
            self.y_interp = Y

            self.interpolated = tableXY(self.x_interp,self.y_interp,self.z_interp,self.z_interp)
      