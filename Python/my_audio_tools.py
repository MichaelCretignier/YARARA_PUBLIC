#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug 13 16:44:05 2021

@author: cretignier
"""

from __future__ import print_function
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import soundfile as sf

import matplotlib.pylab as plt 
from scipy.io import wavfile as wav
import scipy.signal as scp
import scipy.fftpack as fftpk
import numpy as np 
import my_functions as myf 
import my_classes as myc 
from tqdm import tqdm

conversion = (3*60+54)/10333440

def conv_sec_to_min(value):
    return '%.0f:%.0f'%(value//60,value%60), value//60+(value %60)/60

def conv_min_to_sec(value):
    sp = value.split(':')
    return int(sp[0])*60+int(sp[1])

def mad(array,axis=0,sigma_conv=True):
    """"""
    if axis == 0:
        step = abs(array-np.nanmedian(array,axis=axis))
    else:
        step = abs(array-np.nanmedian(array,axis=axis)[:,np.newaxis])
    return np.nanmedian(step,axis=axis)*[1,1.48][int(sigma_conv)]

def scale_min_max(array,scale='log'):
    maxi = np.max(array)
    
    values = array/maxi
    if scale=='log':
        std = mad(np.ravel(values))
        values = np.log10(values+std/10)
        values-=np.min(values)
    
    return values

def make_mask_voice(liste, time_vec_min, voice=True):
    mask = np.zeros(len(time_vec_min))
    for l in liste:
        begin = conv_min_to_sec(l.split('-')[0])
        end = conv_min_to_sec(l.split('-')[1])
        mask[(time_vec_min>=begin)&(time_vec_min<=end)] = 1
    
    if voice:
        mask = (1-mask).astype('bool')
    else:
        mask = mask.astype('bool')
    return mask
        
def add_ext(name,ext):
    return name.replace('.wav',ext+'.wav')

def produce_delta_comb(time_vec,delta):
    comb = np.zeros(len(time_vec))
    time_peak = np.arange(np.min(time_vec)+delta/2,np.max(time_vec),delta)
    index = myf.match_nearest(time_vec,time_peak)[:,0].astype('int')
    comb[index] = 1
    return comb

def phase_corr(signal,kernel):
    all_phase_signal = np.array([np.roll(signal,-i)[0:len(kernel)] for i in range(len(signal))]).T
    
    rslope = np.median((all_phase_signal-np.mean(all_phase_signal,axis=0))/((kernel-np.mean(kernel))[:,np.newaxis]),axis=0)
    rcorr = rslope*np.std(kernel)/np.std(all_phase_signal,axis=0) #old version unweighted
    rcorr[np.isnan(rcorr)] = 0
    
    return rcorr

# =============================================================================
# 
# =============================================================================



print('Librosa version',librosa.__version__)

conversion = (3*60+54)/10333440

class spectrogram(object):
    def __init__(self, music, directory='/Users/cretignier/Documents/KanJoy/utilities/', audio=None, spectrogram=None, stretch_time=1):   

        print('Music : %s'%(music))
        music_name = directory+music
        self.music_name = music_name
        
        if audio is None:
            rate,data = wav.read(music_name)
        else:
            data,rate = audio
        total_time = len(data)*conversion/stretch_time
        
        self.duration = total_time
        self.correction_map = {}
        
        print('Time of the music : ', conv_sec_to_min(total_time)[0])
         
        if audio is None:
            self.audio, self.sr = librosa.load(music_name, duration=int(self.duration))
            save = scp.spectrogram(self.audio,nperseg=int(256*10),fs=1/(self.duration/len(self.audio)))
            self.S_full_bis = save[2]
            self.time_vec = save[1]
        else:
            self.audio, self.sr = audio
        
        if spectrogram is None:
            self.S_full, self.phase = librosa.magphase(librosa.stft(self.audio))
            self.plot_segment(length_s=self.duration,nb_segment=1,colorbar=False)
            ax = plt.gca()
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            self.time_vec = np.linspace(xlim[0],xlim[1],len(self.S_full.T))
            self.freq = np.linspace(ylim[0],ylim[1],len(self.S_full))
        else:
            self.S_full, self.phase = spectrogram
        
    def export_sound(self,correction_map=[],ext='_splited'):
        
        spectro = self.S_full.copy()
        
        if type(correction_map)==str:
            correction_map = list(self.correction_map.keys())
        
        for m in correction_map:
            spectro -= self.correction_map[m]
        
        spectro*=self.mask_human.astype('int')[:,np.newaxis]
        
        new_y = librosa.istft(spectro*self.phase)
        sf.write(add_ext(self.music_name,ext), new_y, self.sr, 'PCM_24')

        new_y = librosa.istft((self.S_full.copy()-spectro)*self.phase)
        sf.write(add_ext(self.music_name,'_music'), new_y, self.sr, 'PCM_24')

        print(' [INFO] Music %s saved !'%(add_ext(self.music_name,ext)))

        vmin = np.percentile(self.S_full.copy(),5)
        vmax = np.percentile(self.S_full.copy(),95)

        plt.figure(figsize=(18,6))
        plt.subplot(3,1,1) ; ax = plt.gca()
        self.plot_imshow(spectro=self.S_full.copy(),vmin=vmin,vmax=vmax,new=False)
        plt.subplot(3,1,2,sharex=ax,sharey=ax) 
        self.plot_imshow(spectro=self.S_full.copy()-spectro,vmin=vmin,vmax=vmax,new=False)
        plt.subplot(3,1,3,sharex=ax,sharey=ax) 
        self.plot_imshow(spectro=spectro,vmin=vmin,vmax=vmax,new=False)
        
    def conv_spectro_audio(self,spectro):
        return  librosa.istft(spectro*self.phase)
    
    def stationnary_features(self,smooth_box=3,correction_map=[]):
        matrix2 = self.S_full.copy()
        
        if type(correction_map)==str:
            correction_map = list(self.correction_map.keys())
        
        for m in correction_map:
            matrix2 -= self.correction_map[m]
        
        matrix = matrix2#-np.median(matrix2,axis=0)
        grad_freq = abs(np.gradient(matrix,axis=0))
        grad_time = abs(np.gradient(matrix,axis=1))
        
        matrix_prime2 = np.reshape(myf.transform_prim(np.arange(len(np.ravel(matrix))),np.ravel(matrix))[1],np.shape(matrix))
        grad_freq_prime2 = np.reshape(myf.transform_prim(np.arange(len(np.ravel(matrix))),np.ravel(grad_freq))[1],np.shape(matrix))
        grad_time_prime2 = np.reshape(myf.transform_prim(np.arange(len(np.ravel(matrix))),np.ravel(grad_time))[1],np.shape(matrix))
        
        matrix_prime = matrix_prime2# - np.median(matrix_prime2,axis=0)
        grad_freq_prime3 = grad_freq_prime2 - np.median(grad_freq_prime2,axis=0)
        grad_time_prime3 = grad_time_prime2 - np.median(grad_time_prime2,axis=0)
        
        grad_time_prime = myf.smooth2d(grad_time_prime3,smooth_box)
        grad_freq_prime = myf.smooth2d(grad_freq_prime3,smooth_box)
        
        classification = -(grad_time_prime-grad_freq_prime)*(grad_time_prime+grad_freq_prime)
        
        plt.figure(figsize=(18,12))
        plt.subplot(4,1,1) ; ax=plt.gca()
        plt.imshow(matrix_prime,aspect='auto')
        plt.subplot(4,1,2,sharex=ax,sharey=ax)
        plt.imshow(grad_freq_prime,aspect='auto')
        plt.subplot(4,1,3,sharex=ax,sharey=ax)
        plt.imshow(grad_time_prime,aspect='auto')
        plt.subplot(4,1,4,sharex=ax,sharey=ax)
        plt.imshow(classification,aspect='auto',cmap='seismic',vmin=-1,vmax=1)        

        self.voice_map = classification
        mask = myf.sigmoid(classification,0,20)
        
        vmax = np.percentile(matrix2,95)
        plt.figure(figsize=(18,12))
        plt.subplot(3,1,1) ; ax=plt.gca()
        plt.imshow(matrix2,aspect='auto',vmax=vmax)
        plt.subplot(3,1,2,sharex=ax,sharey=ax)
        plt.imshow(matrix2*mask,aspect='auto',vmax=vmax)        
        plt.subplot(3,1,3,sharex=ax,sharey=ax)
        plt.imshow(matrix2*(1-mask),aspect='auto',vmax=vmax)          

    def plot_segment(self, length_s = 30, nb_segment = 4, y_axis='log',x_axis='time',colorbar=True, correction_map=[]):
        
        spectro = self.S_full.copy()
        for m in correction_map:
            spectro -= self.correction_map[m]
        
        cut = np.arange(0,self.duration+1,length_s)
        if len(cut)>nb_segment+1:
            cut = cut[0:nb_segment+1]

        plt.figure(figsize=(20, 2+3*(len(cut)-1)))
        n=0
        for i,j in zip(cut[0:-1],cut[1:]): 
            n+=1
            plt.subplot(len(cut)-1,1,n)
            idx = slice(*librosa.time_to_frames([i, j], sr=self.sr))
            spectrogram = librosa.amplitude_to_db(spectro[:, idx], ref=np.min)
            librosa.display.specshow(spectrogram, y_axis=y_axis, x_axis=x_axis, sr=self.sr)
            if colorbar:
                plt.colorbar()
            plt.tight_layout()
            
    def plot_imshow(self,spectro=None, yscale='log',vmin=None,vmax=None,new=True):
        if new:
            plt.figure()
        
        if spectro is None:
            spectro = self.S_full
        
        if vmin is None:
            vmin = np.percentile(spectro, 5)
        if vmax is None:
            vmax = np.percentile(spectro, 95)
        
        plt.imshow(spectro,extent=[self.time_vec[0]/60,self.time_vec[-1]/60,self.freq[-1],self.freq[0]], aspect='auto', cmap='plasma', vmin = vmin, vmax = vmax)
        plt.ylim(10,self.freq[-1])    
        plt.yscale('log')
        
    def def_range_voice(self, Hz_min=100, Hz_max=5000):
        self.mask_human = (self.freq>Hz_min)&(self.freq<Hz_max)
    
    def def_range_time_voice(self, no_voice):
        self.mask_voice = make_mask_voice(no_voice,self.time_vec)

    def get_instruments(self,reduction='pca_scikit', nb_comp='auto', correction_map=[], mask_voice=True, mask_stationary=False):
        freq = self.freq
        time_vec = self.time_vec
        spectro = self.S_full.copy()        

        if type(correction_map)==str:
            correction_map = list(self.correction_map.keys())
        
        for m in correction_map:
            spectro -= self.correction_map[m]
            
        if mask_stationary:
            mask = myf.sigmoid(self.voice_map,0,20)
            spectro*=mask
            
        if mask_voice:
            matrix = myc.table(spectro[:,~self.mask_voice].T)
        else:
            matrix = myc.table(spectro.T)
            

        if nb_comp=='auto':
            nb_comp = 30
            zscore,phi,base_vec = matrix.dim_reduction(reduction, nb_comp, None)
            
            var_ratio = matrix.var_ratio        
            nb_comp_fitted = np.argmax(np.gradient(np.gradient(var_ratio)))+1
            print(' [INFO] %.0F components selected'%(nb_comp_fitted))
            
            plt.figure()
            plt.subplot(2,1,1)
            plt.plot(np.arange(1,len(var_ratio)+1),var_ratio,marker='o')
            plt.axvline(x=nb_comp_fitted+0.5,color='k',ls=':')
            plt.subplot(2,1,2)
            plt.plot(np.arange(1,len(var_ratio)+1),np.cumsum(var_ratio),marker='o')
        else:
            nb_comp_fitted = nb_comp
        
        zscore,phi,base_vec = matrix.dim_reduction(reduction, nb_comp_fitted, None)
        base_fitted = np.hstack([base_vec]).T
        
        matrix2 = myc.table(spectro.T)       
        matrix2.fit_unique_base(base_fitted)
        
        correction_map = matrix2.vec_fitted.T
        
        if 'instrument' in self.correction_map.keys():
            self.correction_map['instrument'] += correction_map       
        else:
            self.correction_map['instrument'] = correction_map
        
        vmin = np.percentile(self.S_full,5)
        vmax = np.percentile(self.S_full,95)
        
        plt.figure(figsize=(18,6))
        plt.subplot(3,1,1) ; ax = plt.gca()
        self.plot_imshow(spectro=spectro,vmin=vmin,vmax=vmax,new=False)
        plt.subplot(3,1,2,sharex=ax,sharey=ax) 
        self.plot_imshow(spectro=correction_map,vmin=vmin,vmax=vmax,new=False)
        plt.subplot(3,1,3,sharex=ax,sharey=ax) 
        self.plot_imshow(spectro=spectro-correction_map,vmin=vmin,vmax=vmax,new=False)                

    def get_chords(self,reduction='pca_scikit', nb_comp='auto', correction_map=[]):
        freq = self.freq
        time_vec = self.time_vec
        spectro = self.S_full.copy()        

        if type(correction_map)==str:
            correction_map = list(self.correction_map.keys())
        
        for m in correction_map:
            spectro -= self.correction_map[m]

        matrix = myc.table(spectro.T)

        if nb_comp=='auto':
            nb_comp = 30
            zscore,phi,base_vec = matrix.dim_reduction(reduction, nb_comp, None)
            
            var_ratio = matrix.var_ratio        
            nb_comp_fitted = np.argmax(np.gradient(np.gradient(var_ratio)))+1
            print(' [INFO] %.0F components selected'%(nb_comp_fitted))
            
            plt.figure()
            plt.subplot(2,1,1)
            plt.plot(np.arange(1,len(var_ratio)+1),var_ratio,marker='o')
            plt.axvline(x=nb_comp_fitted+0.5,color='k',ls=':')
            plt.subplot(2,1,2)
            plt.plot(np.arange(1,len(var_ratio)+1),np.cumsum(var_ratio),marker='o')
        else:
            nb_comp_fitted = nb_comp
        
        zscore,phi,base_vec = matrix.dim_reduction(reduction, nb_comp_fitted, None)
        base_fitted = np.hstack([base_vec]).T
        
        matrix2 = myc.table(spectro)       
        matrix2.fit_unique_base(base_fitted)
        
        correction_map = matrix2.vec_fitted.T
        
        
        self.correction_map['instrument'] = correction_map
        
        vmin = np.percentile(self.S_full,5)
        vmax = np.percentile(self.S_full,95)
        
        plt.figure(figsize=(18,6))
        plt.subplot(3,1,1) ; ax = plt.gca()
        self.plot_imshow(spectro=spectro,vmin=vmin,vmax=vmax,new=False)
        plt.subplot(3,1,2,sharex=ax,sharey=ax) 
        self.plot_imshow(spectro=correction_map,vmin=vmin,vmax=vmax,new=False)
        plt.subplot(3,1,3,sharex=ax,sharey=ax) 
        self.plot_imshow(spectro=spectro-correction_map,vmin=vmin,vmax=vmax,new=False)     
        
        

    def get_beat(self, correction_map=[], perio_max = 10, bpm_max=180, freq_max = 150, window_s=2, reduction='pca_scikit', nb_comp='auto', debug=False, r_min=0.8, r_max=1.2):
        freq = self.freq
        time_vec = self.time_vec
        mask_bass = freq<freq_max
        
        spectro = self.S_full.copy()
        
        if type(correction_map)==str:
            correction_map = list(self.correction_map.keys())
        
        for m in correction_map:
            spectro -= self.correction_map[m]
        
        power = np.sum(spectro[mask_bass,:],axis=0)
        self.beat = myc.tableXY(time_vec,power)
        ds = np.median(np.diff(time_vec))
        window = int(window_s/ds)
        
        self.beat_lower_hull = self.beat.rolling_quantile(window=window,quantile=0.01)
        self.beat_upper_hull = self.beat.rolling_quantile(window=window,quantile=0.99)
        #self.beat.y-=self.beat_lower_hull
        
        self.beat.fft(Plot=False)
        self.beat.sig_fft.clip(min=[60/bpm_max,None],max=[perio_max,None])
        
        beat_pattern = self.beat.sig_fft.x[np.argmax(self.beat.sig_fft.y)]
        
        plt.figure(figsize=(15,5))
        self.beat.sig_fft.plot(ls='-',color=None) ; plt.xscale('log')

        
        print('\n [INFO] Beat pattern found at %.2f seconds (%.0f BPM)\n'%(beat_pattern,60/beat_pattern))
        self.beat_pattern = beat_pattern
        half_window_feature = int(beat_pattern/ds/2)
        print('Half window : ',half_window_feature)
        
        if False:
            detection_vector = self.beat
        else:            
            comb = produce_delta_comb(time_vec,beat_pattern)
            norm = np.convolve(np.ones(len(comb)),comb,mode='full')
            ccf = np.convolve(self.beat.y,comb,mode='full')/(norm+np.min(norm[norm!=0])/10)
            loc = np.argmax(ccf)
            
            kernel = ccf[loc-half_window_feature:loc+half_window_feature+1]
            kernel-=np.min(kernel)
            self.debug = self.beat,kernel
            rcorr = phase_corr(self.beat.y,kernel)
            rcorr = myf.smooth(rcorr,box_pts=int(len(kernel)/3),shape='savgol')
                      
            folding = np.array([np.ravel(self.beat.y[l-half_window_feature:l+half_window_feature+1]) for l in np.arange(half_window_feature,len(time_vec)-half_window_feature)])            

            matrix = myc.table(folding)   
            matrix.fit_corr(kernel)
            matrix.fit_unique_base(np.hstack([np.ones(len(kernel))[:,np.newaxis],kernel[:,np.newaxis]]).T)
            rcorr2 = matrix.rpearson
            rcorr[half_window_feature:-half_window_feature] = rcorr2
            
            plt.figure(figsize=(18,6))
            plt.subplot(3,1,1)
            self.beat.plot(ls='-')
            plt.plot(time_vec,self.beat_lower_hull)
            plt.plot(time_vec,self.beat_upper_hull)
            ax = plt.gca()
            plt.subplot(3,1,2,sharex=ax)
            plt.plot(time_vec,np.convolve(kernel,comb,mode='same'),color='k')
            plt.subplot(3,1,3,sharex=ax)
            detection_vector = myc.tableXY(time_vec,np.roll(rcorr,np.argmax(kernel)))
            detection_vector.plot(ls='-',alpha=0.4)
            rcorr[rcorr<r_min] = 0
            rcorr[rcorr>r_max] = 0
            detection_vector = myc.tableXY(time_vec,np.roll(rcorr,np.argmax(kernel)))
            detection_vector.plot(ls='-',color='k')
            plt.axhline(y=r_min)
            plt.axhline(y=r_max)

        detection_vector.find_max(vicinity=int(half_window_feature))
        detection_vector.max_extremum.clip(min=[time_vec[0]+beat_pattern,None], max=[time_vec[-1]-beat_pattern,None])
        location = myf.match_nearest(detection_vector.max_extremum.x,time_vec)[:,1].astype('int')

        pca_training = np.array([np.ravel(self.S_full[:,l-half_window_feature:l+half_window_feature+1]) for l in location])
        med = np.median(pca_training,axis=0)
                
        med_comp = np.reshape(med,(len(freq),len(med)//len(freq)))
                
        matrix = myc.table(pca_training)        

        if nb_comp=='auto':
            nb_comp = 30
            zscore,phi,base_vec = matrix.dim_reduction(reduction, nb_comp, None)
            
            var_ratio = matrix.var_ratio        
            nb_comp_fitted = np.argmax(np.gradient(np.gradient(var_ratio)))+1
            print(' [INFO] %.0F components selected'%(nb_comp_fitted))
            
            plt.figure()
            plt.subplot(2,1,1)
            plt.plot(np.arange(1,len(var_ratio)+1),var_ratio,marker='o')
            plt.axvline(x=nb_comp_fitted+0.5,color='k',ls=':')
            plt.subplot(2,1,2)
            plt.plot(np.arange(1,len(var_ratio)+1),np.cumsum(var_ratio),marker='o')
        else:
            nb_comp_fitted = nb_comp
        
        zscore,phi,base_vec = matrix.dim_reduction(reduction, nb_comp_fitted, None)
        shell = [np.reshape(comp,(len(freq),len(med)//len(freq))) for comp in base_vec.T]
                
        zscore,phi,base_vec2 = matrix.dim_reduction('ica',nb_comp_fitted,np.ones(np.shape(matrix.table)))
        shell2 = [np.reshape(comp,(len(freq),len(med)//len(freq))) for comp in base_vec2.T]        
        
        if debug:
            plt.subplot(3,nb_comp_fitted,1)
            j = med_comp
            plt.imshow(j[mask_bass],aspect='auto',vmin=np.percentile(j[mask_bass],5),vmax=np.percentile(j[mask_bass],95))
            plt.title('Median')
            
            for i,j in enumerate(shell[0:nb_comp_fitted]):
                plt.subplot(3,nb_comp_fitted,i+nb_comp_fitted+1)
                plt.imshow(j[mask_bass],aspect='auto',vmin=np.percentile(j[mask_bass],16),vmax=np.percentile(j[mask_bass],84))
                if i<nb_comp_fitted:
                    plt.title('Components %.0f'%(i+1))
            
            for i,j in enumerate(shell2[0:nb_comp_fitted]):
                plt.subplot(3,nb_comp_fitted,i+2*nb_comp_fitted+1)
                plt.imshow(j[mask_bass],aspect='auto',vmin=np.percentile(j[mask_bass],16),vmax=np.percentile(j[mask_bass],84))
                if i<nb_comp_fitted:
                    plt.title('Components %.0f'%(i+1))      
                
        base_fitted = np.hstack([med[:,np.newaxis],base_vec]).T
        
        matrix2 = myc.table(pca_training)       
        matrix2.fit_unique_base(base_fitted)
                
        shell_fitted = [np.reshape(comp,(len(freq),len(med)//len(freq))) for comp in matrix2.vec_fitted]
        
        correction_map = np.zeros(np.shape(self.S_full))
        for m,l in enumerate(location):
            correction_map[:,l-half_window_feature:l+half_window_feature+1] = shell_fitted[m]
        
        self.correction_map['beat_%.2f'%(beat_pattern)] = correction_map
        
        spectro = self.S_full.copy()
        vmin = np.percentile(spectro,5)
        vmax = np.percentile(spectro,95)
        
        plt.figure(figsize=(18,6))
        plt.subplot(3,1,1) ; ax = plt.gca()
        self.plot_imshow(spectro=spectro,vmin=vmin,vmax=vmax,new=False)
        plt.subplot(3,1,2,sharex=ax,sharey=ax) 
        self.plot_imshow(spectro=correction_map,vmin=vmin,vmax=vmax,new=False)
        plt.subplot(3,1,3,sharex=ax,sharey=ax) 
        self.plot_imshow(spectro=spectro-correction_map,vmin=vmin,vmax=vmax,new=False)                

        