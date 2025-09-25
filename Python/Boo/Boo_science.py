import os
import pickle

import Boo_classes as byc
import Boo_functions as byf
import Boo_variables as byv
import matplotlib.pylab as plt
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from tqdm import tqdm

cwd = os.getcwd()

def extract_index(output_dir,teff,vel_factor=1.0):

    print('\n --- RECIPE --- MINDEX EXTRACTION \n')

    plt.close('score')
    plt.close('bias')

    print(' [INFO] M-index recipe launched with Teff = %.0f K'%(teff))

    extracted_corrected = pd.read_pickle(output_dir+'extracted_corrected_ghost.p')   #TBD tofit on the raw
    spectra_corrected = pd.read_pickle(output_dir+'spectra_corrected_ghost.p')
    
    jdb = np.array(spectra_corrected['jdb'])
    rv_sys = np.array(spectra_corrected['rv_sys'])*1000
    rv_shift = np.array(spectra_corrected['rv_shift'])*1000
    berv = np.array(spectra_corrected['berv'])*1000

    kws = list(spectra_corrected.keys())
    kws = byf.string_contained_in(kws,'Y:')[-1]

    dimT = len(jdb)

    nbs = 0
    for kw in kws:
        nbs += len(spectra_corrected[kw]['flux'].keys())

    if type(vel_factor)!=np.ndarray:
        vel_factor = np.ones(nbs)*vel_factor

    #M-index computation

    phot = pd.read_pickle(cwd+'/Boo/Material/Photospheric_profiles_V.p')
    modelk = byf.find_nearest(phot['CaIIK']['teff'],teff)[0][0]
    modelh = byf.find_nearest(phot['CaIIH']['teff'],teff)[0][0]
    teff_found = phot['CaIIK']['teff'][modelk]
    print(' [INFO] Fitting of the M-index with the E1 profiles (Teff = %.0f K)...'%(teff_found))

    ca2k_quiet = byc.tableXY(phot['CaIIK']['wave'],phot['CaIIK']['model'][modelk],0*phot['CaIIK']['wave'])
    ca2h_quiet = byc.tableXY(phot['CaIIH']['wave'],phot['CaIIH']['model'][modelh],0*phot['CaIIK']['wave'])
    ca2k_quiet.x = (ca2k_quiet.x-byv.Ca2K[0])/byv.Ca2K[0]*byv.c_lum/1000
    ca2h_quiet.x = (ca2h_quiet.x-byv.Ca2H[0])/byv.Ca2H[0]*byv.c_lum/1000
    quiet = {'K':ca2k_quiet,'H':ca2h_quiet}

    chrom = pd.read_pickle(cwd+'/Boo/Material/Chromospheric_profiles_V.p')
    modelk = byf.find_nearest(chrom['CaIIK']['teff'],teff)[0][0]
    modelh = byf.find_nearest(chrom['CaIIH']['teff'],teff)[0][0]
    ca2k_E1 = byc.tableXY(chrom['CaIIK']['vel'],chrom['CaIIK']['model'][modelk],0*chrom['CaIIK']['vel'])
    ca2h_E1 = byc.tableXY(chrom['CaIIH']['vel'],chrom['CaIIH']['model'][modelh],0*chrom['CaIIK']['vel'])
    E1 = {'K':ca2k_E1,'H':ca2h_E1}

    conversion_filling = {
        'K':byf.black_body_ratio(5775,teff,byv.Ca2K[0])/(0.14),
        'H':byf.black_body_ratio(5775,teff,byv.Ca2H[0])/(0.14)}#*0.90)}

    metric1 = {}
    metric2 = {}
    output_s2d = {}
    output_raw = {}
    N=-1
    plt.figure('score',figsize=(16,12))
    plt.figure('bias',figsize=(8,12)) 
    for kw in kws:
        master = spectra_corrected[kw]['master']
        for name in master.keys():
            N+=1
            print('\n [INFO] Analysis of the line %s... '%(name))
            print(' [INFO] Velocity broadening factor = %.2f \n'%(vel_factor[N]))

            line = name[-1]

            wave = spectra_corrected[kw]['wave_drs_s2d'][name]
            flux = spectra_corrected[kw]['flux'][name]
            flux_s2d = spectra_corrected[kw]['flux_drs_s2d'][name]
            flux_err_white = spectra_corrected[kw]['flux_std_white'][name]        
            flux_err_red = spectra_corrected[kw]['flux_std_red'][name] 
            flux_contam = spectra_corrected[kw]['flux_contam'][name]

            w0 = {'K':byv.Ca2K[0],'H':byv.Ca2H[0]}[line]

            m = master[name].copy()
            m.x = (m.x-byf.doppler_r(w0,rv_sys)[0])/byf.doppler_r(w0,rv_sys)[0]*byv.c_lum/1000
            
            kernel = E1[line].copy()
            kernel.x *= vel_factor[N] # to reduce/increase plage width profile
            squiet = quiet[line].copy()
            cvf = conversion_filling[line]*100

            squiet.interpolate(new_grid=m.x,replace=False,fill_value=np.nan)
            ref_level = byc.tableXY(m.x,m.y/squiet.y_interp,0*m.y)
            ref_level.supress_nan()
            ref_level.masked((ref_level.x<-25)|(ref_level.x>25))
            poly_bias = np.polyfit(ref_level.x,ref_level.y,4)

            plt.figure('bias')
            if N==0:
                plt.subplot(nbs,1,N+1) ; ax2 = plt.gca()
            else:
                plt.subplot(nbs,1,N+1,sharex=ax2,sharey=ax2)                
            squiet.plot(ls='-',color='C0',lw=2,label='quiet ref (%.0f K)'%(teff_found))
            m.plot(color='k',ls='-.',label='master spec.')
            plt.plot(m.x,m.y/np.polyval(poly_bias,m.x),color='k',label='scaled. master')
            plt.xlabel(r'$\Delta$ $\lambda$ / $\lambda$ [km/s]',fontsize=14)
            plt.ylabel('Normalised flux',fontsize=14)
            plt.xlim(-120,120)
            plt.ylim(0.0,0.25)
            plt.subplots_adjust(top=0.97,hspace=0.30,bottom=0.08)

            save1 = []
            save2 = []
            output1 = {'wave':[],'flux':[],'flux_err':[],'model':[],'model_inf':[],'model_sup':[]}
            output2 = {'wave':[],'flux':[],'flux_err':[],'model':[],'model_inf':[],'model_sup':[]}
            for count in tqdm(np.arange(len(flux))):
                for save,output,flux_spec in zip([save1,save2],[output1,output2],[flux_s2d[count],flux[count]]):
                    s = byc.tableXY(wave[count],flux_spec,flux_err_white[count])
                    #contam = byc.tableXY(wave[count],flux_contam[count],flux_err_white[count])
                    wc = byf.doppler_r(w0,rv_sys+rv_shift[count])[0]

                    s.x = (s.x-wc)/wc*byv.c_lum/1000
                    #contam.x = (contam.x-wc)/wc*byv.c_lum/1000

                    kernel.interpolate(new_grid=s.x,method='linear',fill_value=0,replace=False)
                    squiet.interpolate(new_grid=s.x,method='linear',fill_value=np.nan,replace=False)
                    #contam.interpolate(new_grid=contam.x,method='linear',fill_value=np.nan,replace=False)

                    output['wave'].append(s.x)

                    s.y = s.y/np.polyval(poly_bias,s.x)
                    #contam.y = contam.y/np.polyval(poly_bias,contam.x)

                    s.y = s.y-squiet.y_interp

                    outfit = (abs(s.x)>25)&(abs(s.x)<75)
                    std1 = byf.mad(s.y[outfit])
                    mean_err_white = np.nanmean(flux_err_white[count][outfit])
                    mean_err_red = np.nanmean(flux_err_red[count][outfit])
                    mean_err = np.sqrt(mean_err_white**2+mean_err_red**2)

                    std_factor = std1/mean_err

                    white_noise = np.nanmean(flux_err_white[count][kernel.y_interp!=0])*cvf*std_factor
                    red_noise = np.nanmean(flux_err_red[count][kernel.y_interp!=0])*cvf*std_factor

                    s.y *= cvf ; s.yerr *= cvf*std_factor   # to work in filling factor percent units
                    #contam.y *= cvf ; contam.yerr *= cvf

                    output['flux'].append(s.y)
                    output['flux_err'].append(s.yerr)

                    calib = byc.tableXY(kernel.y_interp,s.y,s.yerr)
                    calib.supress_nan()
                    calib.fit_line(perm=1000,recenter=False,offset=False)
                    chi2 = calib.chi2 
                    chi2_h0 = calib.chi2_h0 
                    if (chi2_h0-chi2)<-99.9:
                        print(chi2_h0-chi2, chi2, chi2_h0, count)

                    #print(count, chi2)

                    amplitude1 = calib.lin_slope_w
                    amplitude1_std = calib.lin_errslope_w

                    vgrid = np.arange(0,30,np.mean(abs(np.diff(s.x))))
                    vgrid = np.hstack([-vgrid[::-1],vgrid[1:]])
                    s.supress_nan()
                    s.interpolate(new_grid=vgrid,replace=False)
                    Sindex1 = np.nanmean(s.y_interp)

                    output['model'].append(amplitude1*kernel.y_interp) 
                    output['model_inf'].append((amplitude1-amplitude1_std)*kernel.y_interp) 
                    output['model_sup'].append((amplitude1+amplitude1_std)*kernel.y_interp) 

                    save.append([amplitude1, amplitude1_std, np.sqrt(amplitude1_std**2+red_noise**2), red_noise, white_noise, chi2, chi2_h0, Sindex1])


            for kys in output1.keys():
                output1[kys] = np.array(output1[kys])
                output2[kys] = np.array(output2[kys])

            save1 = pd.DataFrame(np.array(save1),columns=['Mindex','Mindex_err_white','Mindex_err_red','Err_red','Err_white','Chi2_res','Chi2_H0','Sindex'])
            save2 = pd.DataFrame(np.array(save2),columns=['Mindex','Mindex_err_white','Mindex_err_red','Err_red','Err_white','Chi2_res','Chi2_H0','Sindex'])
            metric1[name] = save1
            metric2[name] = save2
            output_s2d[name] = output1
            output_raw[name] = output2
            
            proxy = np.array(save2['Mindex'])
            print('\n [INFO] Number of incorrect fit : %.0f / %.0f'%(np.sum(np.isnan(proxy)),len(proxy)))
            mask_nan = ~np.isnan(proxy)

            plt.figure('score')
            raw = extracted_corrected[kw]['data'][name]

            matrice_flatten = np.vstack(np.transpose(raw,(1,2,0)))
            matrice = byc.table(matrice_flatten[:,mask_nan])
            matrice.fit_unique_base(np.array([np.ones(dimT),proxy])[:,mask_nan])
            score_r = matrice.r_coeff_fitted
            score_s = matrice.coeff_fitted[:,1]
            score_r = np.reshape(score_r,(np.shape(raw)[1],np.shape(raw)[2]))
            score_s = np.reshape(score_s,(np.shape(raw)[1],np.shape(raw)[2]))
            
            if N==0:
                plt.subplot(nbs,2,2*N+1) ; ax1 = plt.gca()
                plt.title('Teff = %.0f K (%.0f K)'%(teff,teff_found))
            else:
                plt.subplot(nbs,2,2*N+1,sharex=ax1,sharey=ax1)                
            plt.errorbar(jdb,save2['Mindex'],yerr=save2['Mindex_err_red'],fmt='ko')
            plt.scatter(jdb,save1['Mindex'],color='C0',alpha=0.3)
            plt.scatter(jdb,save2['Mindex']-save1['Mindex'],color='r',marker='.',zorder=10)
            plt.grid()
            plt.ylabel('M-index [%]')

            plt.subplot(2*nbs,2,4*N+2)
            plt.imshow(score_s,aspect='auto',cmap='seismic')
            byf.tick_params(l=1,b=0,t=0,r=0)
            plt.colorbar(pad=0)

            plt.subplot(2*nbs,2,4*N+4)
            plt.imshow(score_r,aspect='auto',vmin=0.2,vmax=0.6,cmap='seismic')
            byf.tick_params(l=1,b=1,t=0,r=0)
            ax = plt.colorbar(pad=0) ; ax.ax.set_ylabel(r'$R_{pearson}$')
            plt.title(name)

    plt.subplots_adjust(left=0.06,right=1.00,top=0.97,bottom=0.07)
    plt.savefig(output_dir+'M-index_score.png')

    plt.figure('bias')
    plt.legend()
    plt.savefig(output_dir+'M-index_Master_correction.png')

    sun = pd.read_csv(cwd+'/Boo/Material/Solar_Mg2.csv',index_col=0)

    summary = {}
    count = 0
    plt.figure('Final_plot',figsize=(18,6))
    plt.subplots_adjust(hspace=0,left=0.07,right=0.97,top=0.95,bottom=0.10)
    for metric,name in zip([metric1,metric2],['S2D','RAW']):
        count+=1
        line_info = list(metric.keys())
        merged = {}
        for columns in metric[line_info[0]].keys():
            merged[columns] = []
            for l in line_info:
                merged[columns].append(np.array(metric[l][columns]))
            merged[columns] = np.vstack(np.array(merged[columns]))

        signal = merged['Mindex']
        weights = 1/merged['Mindex_err_red']**2
        Mindex = np.nansum(signal*weights,axis=0)/np.nansum(weights,axis=0)
        Mindex_std = 1/np.sqrt(np.nansum(weights,axis=0))
        
        merged['Mindex'] = merged['Mindex'] - (np.nanmedian(merged['Mindex'] -  Mindex,axis=1))[:,np.newaxis]

        ref_line = np.argmin(np.nanmean(merged['Mindex_err_red'],axis=1))
        print(' [INFO] Ref line: %s'%(line_info[ref_line]))
        for l in np.setdiff1d(np.arange(len(merged['Mindex'])),ref_line):
            calib = byc.tableXY(merged['Mindex'][ref_line],merged['Mindex'][l],merged['Mindex_err_red'][ref_line],merged['Mindex_err_red'][l])
            calib.supress_nan()
            calib.fit_line(recenter=False)
            print(' [INFO] Scaling coeff: %.2f'%(calib.lin_slope_w))
            if 100*abs(calib.lin_slope_w-1)>25: 
                calib.lin_slope_w = 1.0
                calib.lin_intercept_w = 0.0
            merged['Mindex'][l] = (merged['Mindex'][l]-calib.lin_intercept_w)/calib.lin_slope_w
            merged['Mindex_err_red'][l] = merged['Mindex_err_red'][l]/calib.lin_slope_w
            merged['Mindex_err_white'][l] = merged['Mindex_err_white'][l]/calib.lin_slope_w

        signal = merged['Mindex']
        weights = 1/merged['Mindex_err_red']**2
        Mindex = np.nansum(signal*weights,axis=0)/np.nansum(weights,axis=0)
        Mindex_std = 1/np.sqrt(np.nansum(weights,axis=0))

        merged['M-idx'] = Mindex
        merged['M-idx_err'] = Mindex_std
        merged['jdb'] = jdb

        def mhk_rhk_conv(mhk,mhk_std):
            #M-index conversion   
            c1 = -4.04840205e+01        #calibration with RHK DRS
            c2 = 3927259.0994665725
            MHK_RHK = np.array(np.log10((mhk-c1)/c2))
            MHK_RHK_std = abs(mhk_std/(np.log(10)*(c1-mhk)))
            return MHK_RHK,MHK_RHK_std
    
        rhk, rhk_std = mhk_rhk_conv(merged['Mindex'],merged['Mindex_err_red'])
        merged['logRHKi'] = rhk
        merged['logRHKi_err_red'] = rhk_std

        rhk, rhk_std = mhk_rhk_conv(merged['M-idx'],merged['M-idx_err'])
        merged['logRHK'] = rhk
        merged['logRHK_err'] = rhk_std

        if count==1:
            plt.subplot(2,2,count*2-1) ; axm = plt.gca()
            plt.title(r'$T_{eff}$ = %.0f | $V_{factor}$ =  %.2f'%(teff_found,vel_factor))
            byf.tick_params(b=0,t=0,l=1)
        else:
            plt.subplot(2,2,count*2-1,sharex=axm)
        for k in np.arange(len(line_info)):
            plt.errorbar(merged['jdb'],merged['Mindex'][k],yerr=merged['Mindex_err_red'][k],alpha=0.1,fmt='o',ls='')
        plt.errorbar(jdb,Mindex,Mindex_std,color='k',fmt='.')
        plt.grid()
        y1 = np.nanpercentile(Mindex,50)
        plt.ylim(y1-7.5,y1+7.5)
        plt.axhline(y=0,color='r')
        plt.ylabel('M-index '+name+' [%]') ; plt.xlabel(' Jdb - 2,400,000 [days]')
        
        if count==1:
            plt.subplot(2,2,count*2) ; axr = plt.gca()
        else:
            plt.subplot(2,2,count*2,sharex=axr,sharey=axr)
        
        for k in np.arange(len(line_info)):
            plt.errorbar(merged['jdb'],merged['logRHKi'][k],yerr=merged['logRHKi_err_red'][k],alpha=0.1,fmt='o',ls='')
        plt.errorbar(jdb,merged['logRHK'],merged['logRHK_err'],color='k',fmt='.')
        plt.grid()
        plt.ylim(-5.09,-4.41)
        plt.ylabel(r'$\log R^{\prime}_{HK}$ '+name+' [dex]') ; plt.xlabel(' Jdb - 2,400,000 [days]')

        plt.plot(sun['jdb'],sun['rhk'],alpha=0.3,lw=1,color='k')

        merged['Teff'] = teff
        merged['Teff_model'] = teff_found
        merged['Vel_factor'] = vel_factor

        summary[name] = merged
        plt.savefig(output_dir+'RHK_score.png')

    pickle.dump(summary,open(output_dir+'Mindex_summary.p','wb'))
    pickle.dump(output_s2d,open(output_dir+'Mindex_S2D.p','wb'))
    pickle.dump(output_raw,open(output_dir+'Mindex_RAW.p','wb'))
