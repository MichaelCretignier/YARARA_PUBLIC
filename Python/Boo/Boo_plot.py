import os
import pickle

import Boo_classes as myc
import Boo_functions as byf
import Boo_variables as byv
import matplotlib.pylab as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from tqdm import tqdm


def draw_ghost_loc(ghost):

    l1 = np.where(ghost[0]==1)[0]
    l2 = np.where(ghost[:,0]==1)[0]
    l3 = np.where(ghost[:,-1]==1)[0]
    l4 = np.where(ghost[-1]==1)[0]

    if len(l1):
        p1 = [l1[0],0]
    else:
        p1 = [np.shape(ghost)[1],l3[0]]

    if len(l2):
        p2 = [0,l2[0]]
    else:
        p2 = [l4[0],p.shape(ghost)[0]]
    
    return p1,p2

def plot_summary(nbs,N,plot1,val,contam,val1,val1_std,SD1,master_spec1,val1_contam):
    N+=1
    plt.subplot(nbs*2,3,(6*N+1)) ; byf.tick_params(b=0,t=0,l=0,r=0)
    plt.imshow(plot1,aspect='auto',vmin=0,vmax=0.10)
    plt.subplot(nbs*2,3,(6*N+1)+1)  ; byf.tick_params(b=0,t=0,l=0,r=0)
    plt.imshow(contam,aspect='auto',vmin=0,vmax=0.10)
    plt.subplot(nbs*2,3,(6*N+1)+2)  ; byf.tick_params(b=0,t=0,l=0,r=0)
    plt.imshow(val,aspect='auto',vmin=0,vmax=0.10)
    plt.subplot(nbs*2,3,(6*N+1)+4) ; byf.tick_params(b=int(N==nbs),t=0,l=1,r=0)
    plt.plot(np.arange(len(val1)),val1_contam*100,color='C0')
    plt.plot([0,len(val1)],[0,0],color='r',ls=':',zorder=10)
    plt.ylim(-1.0,3.0)
    plt.plot([len(val1)*0.5,len(val1)*0.5],[-1,3],color='k',alpha=0.1)
    plt.subplot(nbs*2,3,(6*N+1)+5)  ; byf.tick_params(b=int(N==nbs),t=0,l=1,r=0)
    plt.errorbar(np.arange(len(val1)),(val1-master_spec1)*100,yerr=val1_std*100,capsize=0,color='k')
    plt.plot([0,len(val1)],[0,0],color='r',ls=':',zorder=10)
    plt.errorbar(np.arange(len(val1)),val1*100,yerr=val1_std*100,capsize=0,color='C0')
    plt.plot(master_spec1*100,color='k',lw=1,zorder=10)
    plt.ylim(-5,20)
    plt.plot([len(val1)*0.5,len(val1)*0.5],[-5,20],color='k',alpha=0.1)
    plt.xlim(0,np.shape(val)[1])
    plt.subplot(nbs*2,3,(6*N+1)+3)  ; byf.tick_params(b=int(N==nbs),t=0,l=1,r=0)
    plt.errorbar(np.arange(len(val1)),(SD1-master_spec1)*100,yerr=val1_std*100,capsize=0,color='k')
    plt.plot([0,len(val1)],[0,0],color='r',ls=':',zorder=10)
    plt.plot(np.arange(len(val1)),SD1*100,color='C0')
    plt.plot(master_spec1*100,color='k',lw=1,zorder=10)
    plt.ylim(-5,20)
    plt.plot([len(val1)*0.5,len(val1)*0.5],[-5,20],color='k',alpha=0.1)
    plt.xlim(0,np.shape(val)[1])
    return N

def plot_light(nbs,count,N,val1,val1_std,SD1,master_spec1,val1_contam):
    N+=1
    plt.subplot(nbs,1,N+1) ; byf.tick_params(b=int(N==nbs),t=0,l=1,r=0)
    plt.plot(np.arange(len(val1)),val1_contam*100,color='k',zorder=10)
    plt.plot([0,len(val1)],[0,0],color='r',ls='-',zorder=10)
    plt.plot([0,len(val1)],[5,5],color='r',ls='-',zorder=10)
    plt.errorbar(np.arange(len(val1)),(val1-master_spec1)*100+5,yerr=val1_std*100,capsize=0,color='C0')
    plt.errorbar(np.arange(len(val1)),(SD1-master_spec1)*100,yerr=val1_std*100,capsize=0,color='b')
    plt.ylim(-3,13)
    plt.plot([len(val1)*0.5,len(val1)*0.5],[-5,10],color='k',alpha=0.1)
    plt.xlim(0,len(val1))
    return N

def plot_results(output_dir, fig_ca2 = True, fig_science = True):

    raw = pd.read_pickle(output_dir+'raw_ghost.p')
    output = pd.read_pickle(output_dir+'Extracted_data.p')
    extracted_corrected = pd.read_pickle(output_dir+'extracted_corrected_ghost.p')
    spectra_corrected = pd.read_pickle(output_dir+'spectra_corrected_ghost.p')
    jdb = np.array(spectra_corrected['jdb'])
    rv_sys = np.array(spectra_corrected['rv_sys'])*1000
    rv_shift = np.array(spectra_corrected['rv_shift'])*1000
    ut = byf.conv_time(jdb)[2]

    byf.touch_dir(output_dir+'FILM_CA2/')
    byf.touch_dir(output_dir+'FILM_RAW/')

    kws = list(spectra_corrected.keys())
    kws = byf.string_contained_in(kws,'Y:')[-1]

    nbs = 0
    for kw in kws:
        nbs += len(spectra_corrected[kw]['flux'].keys())

    for count in tqdm(np.arange(len(jdb))):
        if (fig_ca2)|(fig_science):
            fig = plt.figure('ca2',figsize=(15,10))
            fig.suptitle('%s'%(ut[count][0:10]))
            plt.subplots_adjust(left=0.06,right=0.96,top=0.96,bottom=0.06,hspace=0.0,wspace=0.1)

            fig2 = plt.figure('ca2_light',figsize=(8,10))
            fig2.suptitle('%s'%(ut[count][0:10]))
            plt.subplots_adjust(left=0.06,right=0.96,top=0.96,bottom=0.06,hspace=0.0,wspace=0.1)

            N=-1 ; M=-1
            for kw in kws:
                Z1 = output[kw]['zero_point']
                B1 = output[kw]['bias'][count]
                E1 = output[kw]['bolo'][count]
                m1 = (raw[kw][count].copy()/raw['nb_files'][count]).T - Z1
                m = (m1 - B1)/E1
                
                f1 = extracted_corrected[kw]['data']
                c1 = extracted_corrected[kw]['contam']
                s1 = spectra_corrected[kw]['flux']
                s1_contam = spectra_corrected[kw]['flux_contam']
                s1_std = spectra_corrected[kw]['flux_std_white']
                s1_rstd = spectra_corrected[kw]['flux_std_red']
                s2d1 = spectra_corrected[kw]['flux_drs_s2d']
                s2d1w = spectra_corrected[kw]['wave_drs_s2d']
                master_spec1 = spectra_corrected[kw]['master']
                blaze = spectra_corrected[kw]['blaze']

                for kw1 in f1.keys():
                    Dim1 = np.shape(f1[kw1][count])[0]
                    Dim2 = np.shape(f1[kw1][count])[1]
                    xa = int(kw1.split('-')[0][1:]) - Dim2*0.5
                    ya = int(kw1.split('-')[1].split('_')[0][1:]) - Dim1*0.5
                    plot1 = np.roll(np.roll(m,-int(xa),axis=1),-int(ya),axis=0)[0:Dim1,0:Dim2]

                    if fig_ca2:
                        plt.figure('ca2')
                        N = plot_summary(
                            nbs,
                            N,
                            plot1/blaze[kw1],
                            f1[kw1][count],
                            c1[kw1][count],
                            s1[kw1][count],
                            s1_std[kw1][count],
                            s2d1[kw1][count],
                            master_spec1[kw1].y[::-1],
                            s1_contam[kw1][count]
                            )

                    if fig_science:
                        plt.figure('ca2_light')
                        M = plot_light(
                            nbs,
                            count,
                            M,
                            s1[kw1][count],
                            s1_std[kw1][count],
                            s2d1[kw1][count],
                            master_spec1[kw1].y[::-1],
                            s1_contam[kw1][count]
                            )

            if fig_science:
                plt.savefig(output_dir+'FILM_CA2/Science_%s.png'%(str(count).zfill(4)))
                plt.close()

            if fig_ca2:
                plt.figure('ca2')
                plt.savefig(output_dir+'FILM_RAW/CaII_%s.png'%(str(count).zfill(4)))
                plt.close()

def plot_Mindex(output_dir):

    plt.close('Mindex')
    output_dir_im = output_dir+'FILM_MIDX'
    byf.touch_dir(output_dir_im)

    summary = pd.read_pickle(output_dir+'Mindex_summary.p')
    output_s2d = pd.read_pickle(output_dir+'Mindex_S2D.p')
    output_raw = pd.read_pickle(output_dir+'Mindex_RAW.p')

    jdb = summary['S2D']['jdb']
    ut = byf.conv_time(jdb)[2]
    teff = summary['S2D']['Teff']
    teff_model = summary['S2D']['Teff_model']
    vel_factor = summary['S2D']['Vel_factor']
    
    lines = list(output_s2d.keys())
    print(lines)

    ymin = np.nanmin(summary['RAW']['M-idx']) - 1
    ymax = np.nanmax(summary['RAW']['M-idx'])*1.3
    ymax = np.nanmax([ymax,abs(ymin)])

    if ymax<0:
        ymax = 3

    fig = plt.figure('Mindex',figsize=(18,10))
    plt.subplot(1+len(lines),2,1)
    plt.title('Teff = %.0f K (%.0f K) --- Vel factor. = %.2f --- S2D DRS'%(teff,teff_model,np.mean(vel_factor)))
    plt.errorbar(jdb,summary['S2D']['M-idx'],summary['S2D']['M-idx_err'],marker='o',ls='',color='k',label='Weighted av.',alpha=0.3)
    plt.grid()
    plt.xlabel('Jdb - 2,400,000 [days]',fontsize=14)
    plt.ylabel('M-index [%]',fontsize=14)
    plt.axhline(y=0,color='r',ls='-')
    plt.legend()
    plt.ylim(ymin,ymax)

    for N,k in enumerate(lines):
        plt.subplot(1+len(lines),2,2*(N+1)+1)
        for w,f in zip(output_s2d[k]['wave'][::10],output_s2d[k]['flux'][::10]):
            plt.plot(w,f,alpha=0.05,color='k')
            plt.ylim(-5,ymax)
        plt.xlim(-75,75)
        plt.axvline(x=0,color='k',ls=':')
        plt.axhline(y=0,color='r',ls='-')
        plt.ylabel(r'$I$ - $I_{Q}$ [%]',fontsize=13)
        plt.xlabel(r'$\Delta$ $\lambda$ / $\lambda$ [km/s]',fontsize=13)

    plt.subplot(1+len(lines),2,2)
    plt.title('Teff = %.0f K (%.0f K) --- Vel factor. = %.2f --- RAW Corrected'%(teff,teff_model,np.mean(vel_factor)))
    plt.errorbar(jdb,summary['RAW']['M-idx'],summary['RAW']['M-idx_err'],marker='o',ls='',color='k',label='Weighted av.',alpha=0.3)
    plt.grid()
    plt.xlabel('Jdb - 2,400,000 [days]',fontsize=14)
    plt.ylabel('M-index [%]',fontsize=14)
    plt.axhline(y=0,color='r',ls='-')
    plt.legend()
    plt.ylim(ymin,ymax)

    for N,k in enumerate(lines):
        plt.subplot(1+len(lines),2,2*(N+1)+2)
        for w,f in zip(output_raw[k]['wave'][::10],output_raw[k]['flux'][::10]):
            plt.plot(w,f,alpha=0.05,color='k')
            plt.ylim(-5,ymax)
        plt.xlim(-75,75)
        plt.axvline(x=0,color='k',ls=':')
        plt.axhline(y=0,color='r',ls='-')
        plt.xlabel(r'$\Delta$ $\lambda$ / $\lambda$ [km/s]',fontsize=13)
    
    plt.subplots_adjust(left=0.07, right=0.97, top=0.94, bottom=0.07, hspace=0.15)
    
    g = [] 
    g2 = []
    for count in tqdm(np.arange(len(jdb))):
        fig.suptitle('%s'%(ut[count][0:10]))
        for m,out in enumerate([output_s2d,output_raw]):
            kw1 = ['S2D','RAW'][m]
            if count==0:
                plt.subplot(1+len(lines),2,m+1)
                s2 = plt.errorbar(jdb[count], summary[kw1]['M-idx'][count], yerr=summary[kw1]['M-idx_err'][count], fmt='o',color='r',markeredgecolor='k',zorder=10)
                g2.append(s2)
            else:
                x = jdb[count] ; y = summary[kw1]['M-idx'][count] ; yerr = summary[kw1]['M-idx_err'][count]
                g2[m][0].set_data(x,y)
                g2[m][2][0].set_paths([[(xi,yi-e),(xi,yi+e)] for xi,yi,e in zip([x],[y],[yerr])])

            for n,k in enumerate(lines):
                if count==0:
                    plt.subplot(1+len(lines),2,2*(n+1)+m+1)
                    l1, = plt.plot(out[k]['wave'][0], out[k]['model'][0], color='k',zorder=20)
                    linf, = plt.plot(out[k]['wave'][0], out[k]['model_inf'][0], color='k',zorder=20)
                    lsup, = plt.plot(out[k]['wave'][0], out[k]['model_sup'][0], color='k',zorder=20)
                    s = plt.errorbar(out[k]['wave'][0], out[k]['flux'][0], yerr=out[k]['flux_err'][0], fmt='.',color='r',markeredgecolor='k',zorder=10)
                    g.append([l1,linf,lsup,s])
                else:
                    x = out[k]['wave'][count] ; y = out[k]['flux'][count] ; yerr = out[k]['flux_err'][count]
                    g[len(lines)*m+n][0].set_data(x,out[k]['model'][count])
                    g[len(lines)*m+n][1].set_data(out[k]['wave'][count],out[k]['model_inf'][count])
                    g[len(lines)*m+n][2].set_data(out[k]['wave'][count],out[k]['model_sup'][count])
                    g[len(lines)*m+n][3][0].set_data(x,y)
                    g[len(lines)*m+n][3][2][0].set_paths([[(xi,yi-e),(xi,yi+e)] for xi,yi,e in zip(x,y,yerr)])

        plt.savefig(output_dir_im+'/Mindex_%s.png'%(str(count).zfill(4)))


def plot_detector(output_dir):
    if False:
        raw = pd.read_pickle(output_dir+'raw_ghost.p')
        output = pd.read_pickle(output_dir+'Extracted_data.p')
        raw_corrected = pd.read_pickle(output_dir+'raw_corrected_ghost.p')
        jdb = np.array(raw_corrected['jdb'])
        rv_sys = np.array(raw_corrected['rv_sys'])*1000
        rv_shift = np.array(raw_corrected['rv_shift'])*1000
        ut = byf.conv_time(jdb)[2]

        output_dir_im = output_dir+'FILM_DET/'
        byf.touch_dir(output_dir_im)

        kws = list(spectra_corrected.keys())
        kws = byf.string_contained_in(kws,'Y:')[-1]

        nbs = 0
        for kw in kws:
            nbs += len(spectra_corrected[kw]['flux'].keys())

        g11,g12 = draw_ghost_loc(ghost1)
        g21,g22 = draw_ghost_loc(ghost2)

        for count in tqdm(np.arange(len(jdb))):

            dpxl = pxl_shift[count]

            if fig_det:
                scale = 1.35
                m1[0:int(40*scale),0:int(np.shape(m1)[1]*0.25)] = (matrix1[count][0:int(40*scale),0:int(np.shape(m1)[1]*0.25)].astype('float') - Z1)/S1
                m2[0:int(30*scale),0:int(np.shape(m2)[1]*0.15)] = (matrix2[count][0:int(30*scale),0:int(np.shape(m2)[1]*0.15)].astype('float') - Z2)/S2

                m1[int(40*scale):,0:int(np.shape(m1)[1]*0.25)] = (matrix1[count][int(40*scale):,0:int(np.shape(m1)[1]*0.25)].astype('float') - Z1 - B1)/S1
                m2[int(30*scale):,0:int(np.shape(m2)[1]*0.15)] = (matrix2[count][int(30*scale):,0:int(np.shape(m2)[1]*0.15)].astype('float') - Z2 - B2)/S2

                m1[:,int(np.shape(m1)[1]*0.50):] = r1[count][:,int(np.shape(m1)[1]*0.50):]
                m2[:,int(np.shape(m2)[1]*0.50):] = r2[count][:,int(np.shape(m2)[1]*0.50):]

                plt.figure(figsize=(18,5))
                plt.axes([0.04,0.10,0.26,0.8])
                plt.imshow(m1,aspect='auto',vmin=0,vmax=1.5)
                plt.plot([np.shape(m1)[1]*0.5,np.shape(m1)[1]*0.5],[0,np.shape(m1)[0]],color='white')
                plt.plot([np.shape(m1)[1]*0.25,np.shape(m1)[1]*0.25],[0,np.shape(m1)[0]],color='white')
                plt.plot([0,np.shape(m1)[1]*0.25],[40*scale,40*scale],color='white')
                plt.plot([g11[0],g12[0]],[g11[1],g12[1]],color='white',alpha=0.3,lw=2)

                for xa,ya in zip(ca2_g1[0],ca2_g1[1]):
                    plt.arrow(xa+dpxl,ya+5,0,-1,color='white',width=0.5)

                plt.title('%.0f'%(jdb[count]))
                plt.ylim(np.shape(m1)[0]-1,0)
                plt.xlim(0,np.shape(m1)[1]-1)

                plt.axes([0.35,0.10,0.6,0.8])
                plt.imshow(m2,aspect='auto',vmin=0,vmax=1.5)
                plt.plot([np.shape(m2)[1]*0.5,np.shape(m2)[1]*0.5],[0,np.shape(m2)[0]],color='white')
                plt.plot([np.shape(m2)[1]*0.15,np.shape(m2)[1]*0.15],[0,np.shape(m2)[0]],color='white')
                plt.plot([0,np.shape(m2)[1]*0.15],[30*scale,30*scale],color='white')
                plt.plot([g21[0],g22[0]],[g21[1],g22[1]],color='white',alpha=0.3,lw=2)
                plt.ylim(np.shape(m2)[0]-1,0)
                plt.xlim(0,np.shape(m2)[1]-1)
                for xa,ya in zip(ca2_g2[0],ca2_g2[1]):
                    plt.arrow(xa+dpxl,ya+5,0,-1,color='white',width=0.5)

                plt.title('%s'%(ut[count][0:10]))
                plt.savefig(output_dir_im+'Full_%s.png'%(str(count).zfill(4)))
                plt.close()



def plot_gif(output_dir):
    star = output_dir.split('Yarara/')[1].split('/')[0]
    delay = 2
    quality = 100
    loop = 1
    ext = 'gif'

    try:
        os.system('convert -delay %.0f -quality %.0f -loop %.0f '%(delay,quality,loop)+output_dir+'FILM_MIDX/Mindex_*.png '+output_dir+'FILM_MIDX/film_mindex_%s.%s'%(star,ext))
    except:
        pass

    try:
        os.system('convert -delay %.0f -quality %.0f -loop %.0f '%(delay,quality,loop)+output_dir+'FILM_RAW/Full_*.png '+output_dir+'FILM_RAW/film_full_%s.%s'%(star,ext))
    except:
        pass

    try:
        os.system('convert -delay %.0f -quality %.0f -loop %.0f '%(delay,quality,loop)+output_dir+'FILM_RAW/CaII_*.png '+output_dir+'FILM_RAW/film_ca2_%s.%s'%(star,ext))
    except:
        pass

    try:
        os.system('convert -delay %.0f -quality %.0f -loop %.0f '%(delay,quality,loop)+output_dir+'FILM_CA2/Science_*.png '+output_dir+'FILM_CA2/film_science_%s.%s'%(star,ext))
    except:
        pass

