#
#  funtions_Wayne.py
#  
#
#  Created by Dumusque Xavier on 18/01/2017.
#  Copyright (c) 2010 Private. All rights reserved.
#

import sys,string,glob
from numpy import *
import random
import periodogram_new3

"""
def compute_periodogram_new
def calculate_fap
def bootstrap
"""

## Le GLS de Zechmeister 2009
def periodogram(x,y,sig_y=0,number_of_night=1,ofac=1.,hifac=0,win_func='no',test_freq=None,all_outputs='no',median_step=0,normalization=False,min_P=0):

    ## x and y must be float vectors and time should be monotonically increasing
    index_sort = argsort(x)
    x = array(x)[index_sort]*1.
    y = array(y)[index_sort]*1.
    
    if type(sig_y) == int:
        weight=ones(len(x))/len(x)*1.
        W = sum(weight)
    else:
        W = sum(1./array(sig_y)**2)
        weight=1./W * 1./array(sig_y)**2
        weight = weight[index_sort]
    
    if median_step == 0 :
        median_step=median(x[1:]-x[:-1])
    
    if hifac == 0:
        hifac = median_step
    
    if min_P > 0:
        xdiff = abs(x.max()-x.min())
        hifac = xdiff*ofac / (2 * (1./min_P*xdiff*ofac + 1))
        
    xdif = max(x)-min(x)
    nb_freq = xdif*ofac/(2.*hifac)-1
           
    freq,power,phi,a_cos,b_sin,c_cte,fmax,fap,z0,z01,variance = periodogram_new3.periodogram(x,y,weight,ofac,hifac,number_of_night)
    chi0_2 = W * (sum(weight*(y-mean(y))**2) - sum(weight*(y-mean(y)))**2) # chi0**2 used for normalization. See Zechmeister 2009 and the "periodogram_new.c" program
    
    if win_func == 'yes':
        freq_step=1./(xdif*ofac)        #normally 1/(total observation time)
        if test_freq == None:
            freq_start = freq_step                     #normally just the step in frequency
            freq_end = freq_step*nb_freq            #normally 1/(2*median_of_the_measure_samplig)
            test_freq = (freq_end-freq_start)/2.        #helpfull to calculate the window function, normally just the middle of all the frequency to observe all the allias at the side of the central peak
        
        data_win_func1=sin(2*pi*test_freq*x)
        data_win_func2=cos(2*pi*test_freq*x)
      
        freq_win_func1,power_win_func1,phi_win_func1,a_cos_win_func1,b_sin_win_func1,c_cte_win_func1,fmax,fap,z0,z01,variance = periodogram_new3.periodogram(x,data_win_func1,weight,ofac,hifac,number_of_night)
        freq_win_func2,power_win_func2,phi_win_func2,a_cos_win_func2,b_sin_win_func2,c_cte_win_func2,fmax,fap,z0,z01,variance = periodogram_new3.periodogram(x,data_win_func2,weight,ofac,hifac,number_of_night)


        power_win_func=0.5*(power_win_func1+power_win_func2)[int(ofac)-1:]
        freq_win_func=freq_win_func1[int(ofac)-1:]
        
        sum_power_win_func=sum(power_win_func)
        aire_win_func=sum_power_win_func*freq_step

    
    if all_outputs == 'no' and win_func == 'no':
        if normalization == True:
            return freq,power,phi,chi0_2
        else:
            return freq,power,phi
    elif all_outputs == 'no' and win_func == 'yes':
        if normalization == True:
            return freq,power,phi,chi0_2,freq_win_func,power_win_func,sum_power_win_func,aire_win_func,test_freq
        else:
            return freq,power,phi,freq_win_func,power_win_func,sum_power_win_func,aire_win_func,test_freq
    elif all_outputs == 'yes' and win_func == 'no':  
        if normalization == True:
            return freq,power,phi,chi0_2,a_cos,b_sin,c_cte,fmax,fap,z0,z01,variance
        else:
            return freq,power,phi,a_cos,b_sin,c_cte,fmax,fap,z0,z01,variance
    else:  
        if normalization == True:
            return freq,power,phi,chi0_2,a_cos,b_sin,c_cte,fmax,fap,z0,z01,variance,freq_win_func,power_win_func,sum_power_win_func,aire_win_func,test_freq
        else:
            return freq,power,phi,a_cos,b_sin,c_cte,fmax,fap,z0,z01,variance,freq_win_func,power_win_func,sum_power_win_func,aire_win_func,test_freq
        
            
                

        
#******************************************************************************************************************************************
          
            
def calculate_fap(x,y,sig_y=0,level=0.99,nb_perm=1000,ofac=1.,hifac=0,verbose=0,sort_max_power=0,median_step=0,min_P=0):

        
    #Do the bootstrap
    max_power_vect = []
    for i in arange(nb_perm):
        if verbose != 0 and i%verbose == 0 : print(i),' over ',nb_perm
        
        y_boot,bootstrap_index = bootstrap(y)
        if type(sig_y) == int:
            sig_y_boot = 0
        else:
            sig_y_boot = sig_y[bootstrap_index]
    
        freq,power,phi = periodogram(x,y_boot,sig_y_boot,win_func='no',all_outputs='no',ofac=ofac,hifac=hifac,median_step=median_step,min_P=min_P)
        
        max_power_vect.append(max(power))

    #Calculate the fap
    fap = sort(array(max_power_vect))[int(nb_perm*level)]
    
    if sort_max_power==0:
        return fap
    else:
        return fap,sort(array(max_power_vect))

        
#******************************************************************************************************************************************
    
def bootstrap(vecteur1):

    vecteur1 = array(vecteur1)
    
    bootstrap_index = array([random.randint(0,len(vecteur1)-1) for i in arange(len(vecteur1))])
    
    vecteur1_boot = vecteur1[bootstrap_index]
        
    return vecteur1_boot,bootstrap_index
    
    
def bootstrap_chunk(vecteur1):
    
    bootstrap_index = array([random.randint(0,len(vecteur1)-1) for i in arange(len(vecteur1))])
        
    return bootstrap_index
    
#******************************************************************************************************************************************
    
def permutation(vecteur1):
    index_perm = []
    temp_vect = arange(len(vecteur1))
    while len(temp_vect)>=1:
        index = int(len(temp_vect)*random.random())
        if index == len(temp_vect): index = len(temp_vect)-1
        if index == 0:
            index_perm.append(temp_vect[index])
            temp_vect = temp_vect[1:]
        else:
            index_perm.append(temp_vect[index])
            temp_vect[index] = temp_vect[0]
            temp_vect = temp_vect[1:]
    return vecteur1[index_perm],index_perm
    
