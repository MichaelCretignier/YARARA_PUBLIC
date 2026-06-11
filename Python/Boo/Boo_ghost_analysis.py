import getopt
import glob as glob
import os
import pickle
import sys

import Boo_classes as byc
import Boo_functions as byf
import Boo_variables as byv
import matplotlib.pylab as plt
import numpy as np
import pandas as pd
from lmfit import Model, Parameters
from scipy.interpolate import interp1d
from sklearn.cluster import DBSCAN
from tqdm import tqdm

cwd = os.getcwd()
root = '/'.join(cwd.split('/')[:-1])

def fit_bias(matrix):
    matrix_flatten = np.array([np.ravel(m) for m in matrix]).astype('float')
    Q1 = np.nanpercentile(matrix_flatten,25,axis=1)
    Q2 = np.nanpercentile(matrix_flatten,50,axis=1)
    sup = np.ones(np.shape(matrix_flatten)[1])*(Q2+2*(Q2-Q1)*1.5)[:,np.newaxis]
    matrix_flatten[matrix_flatten>sup] = np.nan
    bias = np.nanpercentile(matrix_flatten,50,axis=1)
    return bias

def find_order(matrix,vicinity=10):
    x = []
    y = []
    for i in np.arange(0,np.shape(matrix)[0],10):
        vec = byf.local_max(matrix[i].astype('float'),vicinity=vicinity)[0]
        x.append(np.ones(len(vec))*i)
        y.append(vec)
    x = np.hstack(x)
    y = np.hstack(y)

    X = np.array([x,y])
    return X


def fit_clustering(X, draw=False):
    x = X[0].copy()
    y = X[1].copy()
    x /= np.max(x)
    y /= np.max(y)
    dist = np.sqrt((x-x[:,np.newaxis])**2+(y-y[:,np.newaxis])**2)
    if draw:
        plt.figure()
    clusters = foaming(dist,x,y,tresh=0.05, draw=draw)
    return clusters

def foaming(dist,x,y,tresh=0.05, draw=False):
    nb = len(dist)
    sample = np.arange(nb)
    clusters = []
    while len(sample)>0:
        s0 = np.array(np.random.choice(sample,1))
        for i in range(100):
            loc = np.unique(np.where(dist[s0]<tresh)[1])
            if len(loc)!=len(s0):
                s0 = loc
            else:
                break
        clusters.append(s0)
        sample = np.setdiff1d(sample,s0)
        if draw:
            plt.scatter(x[s0],y[s0])
    return clusters

def fit_order(matrice, X, width=10, draw=False):
    clusters = fit_clustering(X, draw=draw)
    lengths = np.array([len(c) for c in clusters])
    length_min = 0.33*np.max(lengths)

    masks = []
    if draw:
        plt.figure()
    
    main_order = np.argsort(lengths)[-1]
    mask = np.zeros(np.shape(matrice))
    x = X[0][clusters[main_order]]
    y = X[1][clusters[main_order]]
    
    coeff = np.polyfit(x,y,2)

    x = np.arange(np.shape(matrice)[1])
    y = np.polyval(coeff,x).astype('int')
    if draw:
        plt.scatter(x,y,color='k',marker='.')

    for xi,yi in zip(x,y):
        ymin = int(yi - width*0.5)
        ymax = int(yi + width*0.5)
        if ymin<0:
            ymin=0
        if ymax>np.shape(matrice)[0]:
            ymax = np.shape(matrice)[0]
        mask[ymin:ymax,xi] = 1.0
    return mask,coeff

def fit_orders(matrice, mask_order, coeff, width=10, ref_order=None, draw=False, orders=None, inter_orders=None):
    ref_offset = coeff[-1]
    matrice_data = np.zeros((np.shape(matrice)[0]+40,np.shape(matrice)[1]))
    mask_order_data = np.zeros((np.shape(matrice)[0]+40,np.shape(matrice)[1]))

    matrice_data[20:-20] = matrice
    mask_order_data[20:-20] = mask_order

    shifts = np.arange(len(matrice_data)) - int(ref_offset+20)
    summed = []
    for s in shifts:
        summed.append(np.mean(np.roll(mask_order_data,s,axis=0)*matrice_data))
    summed = np.array(summed)
    if draw:
        plt.figure()
        plt.plot(shifts+ref_offset,summed)

    if orders is None:
        orders = byf.local_max(summed,vicinity=5)[0]
        #print(orders-20)
    if inter_orders is None:
        inter_orders = byf.local_max(-summed,vicinity=5)[0]
        #print(inter_orders-20)

    mask_orders = []
    x = np.arange(np.shape(matrice_data)[1])
    for offset in orders:
        coeff2 = coeff.copy()
        coeff2[-1] = offset
        mask = np.zeros(np.shape(matrice_data))
        y = np.polyval(coeff2,x).astype('int')
        for xi,yi in zip(x,y):
            ymin = int(yi - width*0.5)
            ymax = int(yi + width*0.5)
            if ymin<0:
                ymin=0
            if ymax>np.shape(matrice_data)[0]:
                ymax = np.shape(matrice_data)[0]
            mask[ymin:ymax,xi] = 1.0
        mask_orders.append(mask[20:-20])
    mask_orders = np.array(mask_orders)

    mask_inter = []
    x = np.arange(np.shape(matrice_data)[1])
    for offset in inter_orders:
        coeff2 = coeff.copy()
        coeff2[-1] = offset
        mask = np.zeros(np.shape(matrice_data))
        y = np.polyval(coeff2,x).astype('int')
        for xi,yi in zip(x,y):
            ymin = int(yi - width*0.5)
            ymax = int(yi + width*0.5)
            if ymin<0:
                ymin=0
            if ymax>np.shape(matrice_data)[0]:
                ymax = np.shape(matrice_data)[0]
            mask[ymin:ymax,xi] = 1.0
        mask_inter.append(mask[20:-20])
    mask_inter = np.array(mask_inter)
    mask_inter = np.array(np.sum(mask_inter,axis=0)!=0)

    center = np.array([np.mean(np.where(m[:,0]==1)[0]) for m in mask_orders])

    if ref_order is not None:
        main_order = byf.find_nearest(center,ref_order)[0][0]
        mask_main = mask_orders[main_order]
    else:
        mask_main = mask_order

    return mask_orders, mask_main, mask_inter



def extract_flux(matrice, mask_keep, mask_rejected, shift=None, sig_k=3.0, clipping='sym', draw=False):
    mask = (mask_keep*(1-mask_rejected)).astype('float')

    extracted = mask*matrice.astype('float')
    flux = extracted[extracted!=0]
    Q1 = np.nanpercentile(flux,25)
    Q2 = np.nanpercentile(flux,50)
    Q3 = np.nanpercentile(flux,75)

    if clipping=='sym':
        sup = Q3+(Q3-Q1)*sig_k
    else:
        sup = Q2+(Q2-Q1)+2*(Q2-Q1)*sig_k

    extracted[extracted>sup] = 0.0
    if draw:
        plt.imshow(extracted,aspect='auto',vmax=20,vmin=-1)
    value = np.nanmean(extracted[extracted!=0])
    return value

def fit_cosmics(matrix, ksig=2.5, draw=False):

    outliers = []
    for m in tqdm(np.arange(np.shape(matrix)[1])):
        matrix_flatten = matrix[:,m,:]
        median = np.median(matrix_flatten,axis=0)
        matrix_flatten = matrix_flatten - median*np.ones(np.shape(matrix_flatten)[0])[:,np.newaxis]

        Q3 = np.nanpercentile(matrix_flatten,75,axis=0)
        Q1 = np.nanpercentile(matrix_flatten,25,axis=0)
        IQ = Q3 - Q1

        #Nsigma = 5*byf.mad(matrix_flatten,axis=0)
        Nsigma2 = (Q3+ksig*IQ)
        
        #outliers = matrix_flatten>(Nsigma*np.ones(np.shape(matrix_flatten)[0])[:,np.newaxis])
        outliers2 = matrix_flatten>(Nsigma2*np.ones(np.shape(matrix_flatten)[0])[:,np.newaxis])

        outliers.append(outliers2)
    outliers = np.array(outliers)
    outliers = np.transpose(outliers,(1,0,2))
    
    if draw:
        plt.imshow(np.sum(outliers,axis=0),vmin=0,vmax=10,aspect='auto')

    median = np.median(matrix,axis=0)
    
    for n,mask in enumerate(outliers):
        matrix[n][mask] = median[mask]
    
    return matrix


def fit_polymad(x,y,deg,xi,draw=False):
    #x between 0 and 1 and y in a limited range as well
    medx = np.median(x)
    base = np.array([(x-medx)**i for i in range(deg+1)])
    center = np.zeros(deg+1)
    center[0] = np.median(y[0:5])
    center[1] = np.median(np.gradient(y)/np.gradient(x))
    radius = np.ones(deg+1)*2
    for j in range(10):
        coeff = np.random.rand(deg+1,10000)*2*radius[:,np.newaxis]-radius[:,np.newaxis]+center[:,np.newaxis]
        model = np.dot(coeff.T,base)
        res = y - model
        metric = byf.mad(res,axis=1)
        kept = metric<np.percentile(metric,5)
        best_coeff = coeff[:,kept]
        best_coeff[0] = best_coeff[0] + np.median(res[kept],axis=1)
        model_kept = np.dot(best_coeff.T,base)
        if draw:
            plt.subplot(5,2,j+1)
            plt.plot(y)
            plt.plot(model_kept.T,color='k',alpha=0.1)
        center = np.mean(best_coeff,axis=1)
        radius = np.std(best_coeff,axis=1)*2
        #print(radius,center)

    base2 = np.array([(xi-medx)**i for i in range(deg+1)])
    final_model = np.dot(center[:,np.newaxis].T,base2)[0]
    return final_model

    def model(xi):
        base = np.array([(xi-np.median(x))**i for i in range(deg+1)])

        return 

def ghost_profile_model(mat1_norm, G, O1_all, L, ghost_kw, output_dir, deg=4):
    dimX = np.shape(mat1_norm)[1]
    dimY = np.shape(mat1_norm)[2]
    dimT = np.shape(mat1_norm)[0]

    mask = G*(1-O1_all)
    mask[mask==0] = np.nan
    mask[np.nansum(mask,axis=1)<np.nanmax(np.nansum(mask,axis=1))*0.5]= np.nan
    ghost_master = np.mean(mat1_norm*mask,axis=0)
    ghost_profile = ghost_master.copy()
    
    plt.figure()
    for n,gp in enumerate(ghost_profile):
        rolling = np.mean(np.where(L[n]==1)[0])
        if rolling==rolling:
            ghost_profile[n] = np.roll(gp,-int(np.round(rolling-np.shape(mask)[1]*0.5,0)))
        plt.plot(ghost_profile[n],alpha=0.2)
    
    off = np.nanmin(ghost_profile,axis=1)
    profiles_off = (ghost_profile-off[:,np.newaxis])
    profiles_off2 = profiles_off.copy()
    for n,p in enumerate(profiles_off):
        p2 = p[p==p]
        if len(p2):
            p2 = np.array(pd.DataFrame(p2).rolling(7,min_periods=1,center=True).quantile(0.5)).T[0]
            profiles_off2[n][p==p] = p2
    
    amp = np.nanmean(profiles_off2,axis=1)
    profiles_norm = profiles_off2/amp[:,np.newaxis]
    mad1 = byf.mad(profiles_norm,axis=0)
    out = (profiles_norm-np.nanmedian(profiles_norm,axis=0))/mad1
    profiles_off2[out>3] = np.nan
    profiles_off2 = (profiles_off2+off[:,np.newaxis])

    metric = np.nanmean(profiles_off2,axis=1)
    rejected = metric>5*byf.mad(metric)
    profiles_off2[rejected] = np.nan

    model1 = []
    for p in profiles_off2.T:
        model = np.nan*np.ones(dimX)
        if sum(p==p)>4:
            coeff = np.polyfit(np.arange(dimX)[p==p],p[p==p],deg=deg)
            model = np.polyval(coeff,np.arange(dimX))
        model1.append(model)
    Gprofile = np.array(model1).T
    B0 = np.nanmin(Gprofile)
    Gprofile -= B0

    profile = np.nanmean(profiles_norm,axis=0)
    profile = (profile-np.nanmin(profile))/(np.nanmax(profile)-np.nanmin(profile))
    ghost_profile_std = np.ones(np.shape(ghost_profile))*0.01
    ghost_profile_std[ghost_profile!=ghost_profile] = 10
    ghost_profile[ghost_profile!=ghost_profile] = 0
    ghost_profile = ghost_profile[:,profile==profile]
    ghost_profile_std = ghost_profile_std[:,profile==profile]
    profile = profile[profile==profile]
    base = np.array([np.ones(len(profile)),profile])
    test = byc.table(ghost_profile)
    test.fit_base(base,weight=1/ghost_profile_std**2)
    amp = test.coeff_fitted[:,1]
    calib = byc.tableXY(np.arange(len(amp)),amp,0*amp)
    calib.clip(min=[None,0.001],max=[None,0.45])

    plt.figure(figsize=(16,4))
    plt.subplot(1,4,2)
    calib.plot()
    calib.fit_poly(d=3,Draw=True)
    amp = np.polyval(calib.poly_coefficient,np.arange(np.shape(mat1_norm)[1]))
    amp[np.arange(dimX)<np.min(calib.x)] = calib.y[0]
    amp[np.arange(dimX)>np.max(calib.x)] = calib.y[-1]
    plt.plot(amp)

    #Gprofile = np.ones(np.shape(G))*np.nan
    #model1 = amp*profile[:,np.newaxis]
    for n,gp in enumerate(Gprofile):
        rolling = np.mean(np.where(L[n]==1)[0])
        if rolling==rolling:
            Gprofile[n] = np.roll(gp,int(np.round(rolling-np.shape(mask)[1]*0.5,0)))
    Gprofile = Gprofile*G
    Gprofile[Gprofile!=Gprofile] = 0

    plt.subplot(1,4,1)
    plt.imshow((ghost_master-B0)/np.nanmax(Gprofile),aspect='auto',vmax=1,vmin=0)
    plt.subplot(1,4,3)
    plt.imshow(Gprofile/np.nanmax(Gprofile),aspect='auto',vmax=1,vmin=0)
    plt.subplot(1,4,4)
    plt.imshow((ghost_master-B0-Gprofile)/np.nanmax(Gprofile),aspect='auto',vmax=1,vmin=0)
    plt.subplots_adjust(left=0.06,right=0.97)
    plt.savefig(output_dir+'Flux_Profile_Ghost_%s.png'%(ghost_kw.replace(':',''))) 

    return Gprofile

def wavelength_solution(x,shift0,shift1,blaze0,blaze1,blaze2):
    x2 = np.arange(len(x))
    xnorm = x2/len(x2)
    spec2 = interp1d(x2+shift0+shift1*xnorm, x, kind='linear', bounds_error=False, fill_value='extrapolate')(x2)
    blaze = blaze0 + blaze1*xnorm + blaze2*xnorm**2
    return spec2/blaze

def fit_wavesol(
        spec, 
        abs_ref, 
        guess_shift=0,
        vary={'shift0':True,'shift1':True,'blaze0':True,'blaze1':True,'blaze2':True}):

    gmodel = Model(wavelength_solution)
    fit_params = Parameters()

    fit_params.add('shift0', value=guess_shift, min=guess_shift-10, max=guess_shift+10)
    fit_params.add('shift1', value=0, min=-10, max=10)
    fit_params.add('blaze0', value=1, min=0, max=10)
    fit_params.add('blaze1', value=0, min=-10, max=10)
    fit_params.add('blaze2', value=-0.1, min=-10, max=0)

    for v1,v2 in zip(vary.keys(),vary.values()):
        fit_params[v1].vary = v2

    result1 = gmodel.fit(abs_ref, fit_params, 1/np.ones(len(abs_ref)), x=spec)
    lmfit = result1
    params = result1.params
    model_spec = gmodel.eval(result1.params, x=spec)
    plt.figure()
    plt.plot(abs_ref,color='k')
    plt.plot(model_spec)
    res = abs_ref - model_spec
    
    x = np.arange(len(abs_ref))/len(abs_ref)
    blaze = params['blaze0'].value + params['blaze1'].value*x + params['blaze2'].value*x**2

    return params, blaze

def process_s2d(s2d, kw, line='K', line_loc=0, rv_sys=0.0, master_ref=None, rv_shift=0):

    CA2K = byf.doppler_r(byv.Ca2K[0],rv_sys*1000)[0][0]
    CA2H = byf.doppler_r(byv.Ca2H[0],rv_sys*1000)[0][0]

    master_wave = np.mean(s2d[kw]['wave'],axis=0)
    cond1 = np.min(abs(master_wave-{'K':CA2K,'H':CA2H}[line]),axis=1)<0.05
    pxl_loc = np.argmin(abs(master_wave-{'K':CA2K,'H':CA2H}[line]),axis=1)
    cond2 = abs(pxl_loc-line_loc)<50
    #print(' [INFO] CaII K (%.2f) & CaIIH (%.2f)'%(CA2K,CA2H))
    #print(' [INFO] Cond1 :',cond1)
    #print(' [INFO] pxl_guess = %.0f'%(line_loc),pxl_loc)
    #print(' [INFO] Cond2 : ',cond2)
    diff = np.where(cond1&cond2)[0]
    if len(diff):
        for d in diff:
            print(' [INFO] Line detected on the S2D order ',d)
            wave = s2d[kw]['wave'][:,d,:]
            spec = s2d[kw]['flux'][:,d,:]
            factors = []
            pxl_loc = []
            for count in np.arange(len(wave)):
                master = master_ref[line].copy()
                master.interpolate(new_grid=wave[count],fill_value=np.nan)
                factor = np.nanmedian(spec[count]/master.y)
                spec[count] = spec[count]/factor
                factors.append(factor)
                
                w0 = {'K':CA2K,'H':CA2H}[line]
                calib = byc.tableXY(wave[count]-byf.doppler_r(w0,rv_shift[count]*1000)[0][0],np.arange(np.shape(wave)[1]),0*wave[count])
                calib.interpolate(new_grid=np.array([0]))
                pxl_loc.append(calib.y[0])
            
            wavesol = np.mean(np.array(wave),axis=0)
            
            info = {
                'wave':wave, 
                'flux':spec,
                'factor':np.array(factors),
                'pxl':len(wavesol) - np.array(pxl_loc),
                'wavesol':wavesol}
    else:
        print(' [INFO] The line was not detected on any S2D order ')
        print(cond1)
        print(cond2)
        print(pxl_loc)
        
    return info


##### MAIN CODE

# IMPORT DATA

def process_raw(output_dir,instrument, extraction_hw=250):

    file = output_dir+'raw_ghost.p'
    file2 = output_dir+'s2d.p'
    output_dir = file.replace('raw_ghost.p','')

    raw3 = pd.read_pickle(file) #flux on detector (berv + ins_drift + rv_shift)
    s2d = pd.read_pickle(file2) #spec s2d (berv + rv_shift)

    jdb = raw3['jdb']
    rv_sys = raw3['rv_sys']
    berv = raw3['berv']
    rv_shift = raw3['rv_shift']
    nb_files = raw3['nb_files']

    print(' [INFO] Processing star with RV_sys = %.2f km/s'%(rv_sys))

    #pxl_shift = ( -rv_sys + berv - rv_shift)*0 #coefficient handtuned to match raw frame

    # EXTRACTION MAIN PRODUCTS

    kws = list(raw3.keys())
    kws = byf.string_contained_in(kws,'Y:')[-1]
    kws = np.hstack(['',kws])

    byf.print_ram(step=0)

    if instrument=='HARPN':
        zero_point = 330
        kw_g1 = 'Y:50-200_X:500-1500'
        kw_g2 = 'Y:130-260_X:2100-3750'
        matrix1 = np.transpose(raw3[kws[1]],(0,2,1))
        matrix2 = np.transpose(raw3[kws[2]],(0,2,1))
        ghost1 = byf.fit_line(matrix1[0],x=[969,20],y=[36,101],width=14) 
        ghost2 = byf.fit_line(matrix2[0],x=[1368,303],y=[21,92],width=14) 
        line1 = byf.fit_line(matrix1[0],x=[969,20],y=[36,101],width=1) 
        line2 = byf.fit_line(matrix2[0],x=[1368,303],y=[21,92],width=1)
        ca2_g1 = [[462],[78]]
        ca2_g2 = [[406,1210],[83,42]]
        id_g1 = ['K']
        id_g2 = ['H','K']
        ref_order = [None,103,115]
        dist_order = 36
        orders = [[14,33,49,69,86,106,122,144],[9,25,46,62,82,99]]
        inter_orders = [[6,23,42,59,77,95,114,132],[18,35,54,72,91]]
        poly_deg = [2,4]
        Static_Gprofile = True
        Static_Loc = True
        Static_DLLDX = False
    elif instrument=='HARPS03':
        zero_point = 250
        kw_g1 = 'Y:115-300_X:0-2650'
        kw_g2 = 'Y:220-370_X:2000-3750'
        matrix1 = np.transpose(raw3[kws[1]],(0,2,1))
        matrix2 = np.transpose(raw3[kws[2]],(0,2,1))
        ghost1 = byf.fit_line(matrix1[0],x=[2530,510],y=[7,141],width=14) 
        ghost2 = byf.fit_line(matrix2[0],x=[1700,550],y=[5,123],width=14) 
        line1 = byf.fit_line(matrix1[0],x=[2530,510],y=[7,141],width=1) 
        line2 = byf.fit_line(matrix2[0],x=[1700,550],y=[5,123],width=1) 
        ca2_g1 = [[1113,117],[126,144]]
        ca2_g2 = [[1450,650],[56,99]]
        id_g1 = ['K','H']
        id_g2 = ['K','H']
        ref_order = [None,73,135]
        dist_order = 36
        orders = [[21,39,55,74,90,109,126,145,162],[9,29,46,65,82,101,118,137]]
        inter_orders = [[13,29,48,64,83,99,118,135,154],[19,38,55,73,90,110,126]]
        poly_deg = [4,4]
        Static_Gprofile = True
        Static_Loc = True
        Static_DLLDX = False
    elif instrument=='HARPS15':
        zero_point = 250
        kw_g1 = 'Y:115-300_X:0-2650'
        kw_g2 = 'Y:220-370_X:2000-3750'
        matrix1 = np.transpose(raw3[kws[1]],(0,2,1))
        matrix2 = np.transpose(raw3[kws[2]],(0,2,1))
        ghost1 = byf.fit_line(matrix1[0],x=[2423,843],y=[7,112],width=14) 
        ghost2 = byf.fit_line(matrix2[0],x=[1465,550],y=[27,121],width=14) 
        line1 = byf.fit_line(matrix1[0],x=[2423,843],y=[7,112],width=1) 
        line2 = byf.fit_line(matrix2[0],x=[1465,550],y=[27,121],width=1) 
        ca2_g1 = [[1143,157],[128,149]]
        ca2_g2 = [[1450,650],[52,99]]
        id_g1 = ['K','H']
        id_g2 = ['K','H']
        ref_order = [None,73,135]
        dist_order = 36
        orders = [[21,39,55,74,90,109,126,145,162],[7,29,46,65,82,101,118,137]]
        inter_orders = [[13,29,48,64,83,99,118,135,154],[19,38,55,73,90,110,126]]
        poly_deg = [4,4]
        Static_Gprofile = True
        Static_Loc = True
        Static_DLLDX = False

    master_spectrum = pd.read_pickle(output_dir.replace('EXPORT/','WORKSPACE/Analyse_material.p'))
    master_spectrum = byc.tableXY(master_spectrum['wave'],master_spectrum['reference_spectrum']*master_spectrum['correction_factor'],0*master_spectrum['wave'])
    sys_rv = raw3['rv_sys']*1000

    ca2k = master_spectrum.copy() ; ca2k.clip(min=[byf.doppler_r(3930.75,sys_rv)[0],None],max=[byf.doppler_r(3936.50,sys_rv)[0],None])
    ca2h = master_spectrum.copy() ; ca2h.clip(min=[byf.doppler_r(3965.25,sys_rv)[0],None],max=[byf.doppler_r(3971.75,sys_rv)[0],None])
    ca2_profile = {'K':ca2k,'H':ca2h}

    kws = ['',kw_g1,kw_g2]

    print(' [INFO] Extracting the products...')
    output = {}
    raw_corrected = raw3.copy() ; del raw_corrected[kws[2]] ; del raw_corrected[kws[1]]
    extracted_corrected = raw3.copy() ; del extracted_corrected[kws[2]] ; del extracted_corrected[kws[1]]
    spectra_corrected = raw3.copy() ; del spectra_corrected[kws[2]] ; del spectra_corrected[kws[1]]

    for k in kws:
        spectra_corrected[k] = {'flux':[],'flux_contam':[],'flux_std_white':[],'flux_std_red':[],'flux_drs_s2d':[],'wave_drs_s2d':[],'blaze':[]}
    for k in kws:
        extracted_corrected[k] = {'data':[],'contam':[],'profiles':[]}

    byf.print_ram(step=1)

    for ghost_selected in [1,2]:
        static = byf.touch_pickle(cwd+'/Boo/Material/RAW_Ghost_model_%s_%s.p'%(instrument,kws[ghost_selected].replace(':','')))
        
        matrix = [0,matrix1.copy(),matrix2.copy()][ghost_selected]
        G = [0,ghost1.copy(),ghost2.copy()][ghost_selected]
        L = [0,line1.copy(),line2.copy()][ghost_selected]
        Ca2 = [0,ca2_g1,ca2_g2][ghost_selected]
        name = [0,id_g1,id_g2][ghost_selected]
        kw = kws[ghost_selected]
        deg = poly_deg[ghost_selected-1]

        matrix = matrix/nb_files[:,np.newaxis][:,:,np.newaxis] # divide by the number of files used in the stacking
        try:
            static_dead = byf.touch_pickle(cwd+'/Boo/Material/RAW_Dead_pixel_%s_%s.p'%(instrument,kws[ghost_selected].replace(':','')))['dead_pixel']
        except:
            static_dead = matrix[0]*0
        
        static_dead = 1-static_dead
        static_dead[static_dead==0] = np.nan

        nanx,nany = np.where(np.isnan(static_dead))
        for nx, ny in zip(nanx,nany):
            matrix[:,nx,ny] = 0.5*(matrix[:,nx+1,ny]+matrix[:,nx-1,ny])

        #matrix = matrix*(static_dead*np.ones(dimT)[:,np.newaxis][:,:,np.newaxis]) # no more used since interpolation

        dimT = np.shape(matrix)[0]
        dimY = np.shape(matrix)[1]
        dimX = np.shape(matrix)[2]

        print(' [INFO] Analysis of the %.0f x %.0f RAW images (%.0f times)'%(dimX,dimY,dimT))

        mat1 = np.array(matrix.copy()).astype('float') - zero_point
        byf.print_ram(step=2)

        bias0 = fit_bias(mat1)
        bias1_matrix = bias0*np.ones(np.shape(matrix[0]))[:,:,np.newaxis]
        bias1_matrix = np.transpose(bias1_matrix,(2,0,1))
        mat1 = mat1 - bias1_matrix
        del bias1_matrix

        print(' [INFO] Orders localisation...')
        mm1 = np.nanmedian(mat1,axis=0)
        X1 = find_order(mm1.T,vicinity=12)
        O1,coeff = fit_order(mm1, X1, width=10)
        if Static_Loc:
            O1i = static['O1i'] ; O1 = static['O1'] ; D1 = static['D1']
        else:
            print(' [INFO] Creation of the static localisation map...')
            O1i,O1,D1 = fit_orders(mm1, O1, coeff, width=10, ref_order=ref_order[ghost_selected])
            static['O1i'] = O1i.astype('int') ; static['O1'] = O1.astype('int') ; static['D1'] = D1.astype('int')
            
            pickle.dump(static,open(cwd+'/Boo/Material/RAW_Ghost_model_%s_%s.p'%(instrument,kws[ghost_selected].replace(':','')),'wb'))

        O1_all = (np.nansum(O1i,axis=0)!=0).astype('float')
        D1_all = (D1)*(1-G)

        mask_main = O1.copy()
        mask_main[mask_main!=1] = np.nan

        metric = []
        shifts = np.arange(-5,6,1)
        for s in shifts:
            val = np.nanmean(np.vstack(np.transpose(mat1*np.roll(mask_main,s,axis=0),(1,2,0))),axis=0)
            metric.append(val)
        metric = np.array(metric)
        metric = metric/np.nanmax(metric,axis=0)

        base = np.array([shifts**i for i in [0,1,2]])
        table = byc.table(metric.T)
        table.fit_unique_base(base)
        shift2 = np.arange(-5,5.01,0.01)
        base2 = np.array([shift2**i for i in [0,1,2]])
        model = np.dot(table.coeff_fitted,base2)
        offsets = shift2[np.argmax(model,axis=1)]
        offsets -= np.median(offsets)
        
        rolling = np.round(offsets,0).astype('int')
        for n,r in enumerate(rolling):
            mat1[n] = np.roll(mat1[n],-r,axis=0)

        ref_frame = 0 
        fig = plt.figure('plot_G%s'%(ghost_selected),figsize=(15,10))
        gs = fig.add_gridspec(5, 5)

        fig.add_subplot(gs[0,0]) ; plt.ylabel('Raw') ; byf.tick_params(b=0,t=0,l=0,r=0)
        plt.imshow(mat1[ref_frame],vmax=20,aspect='auto')
        fig.add_subplot(gs[1,0]) ; plt.ylabel('Background') ; byf.tick_params(b=0,t=0,l=0,r=0)
        bias1 = extract_flux(mat1[ref_frame], D1, G, sig_k=1.5, clipping='asym', draw=True)
        fig.add_subplot(gs[2,0]) ; plt.ylabel('Spectrum') ; byf.tick_params(b=0,t=0,l=0,r=0)
        bolo1 = extract_flux(mat1[ref_frame], O1, G, sig_k=5, clipping='sym', draw=True)
        fig.add_subplot(gs[3,0]) ; plt.ylabel('Ghost') ; byf.tick_params(b=0,t=0,l=0,r=0)
        
        contam1 = extract_flux(np.roll(mat1[ref_frame],int(np.round(offsets[ref_frame],0)),axis=0), G*D1, 0*G, sig_k=5, clipping='sym', draw=True)

        byf.print_ram(step=3)

        #EXTRACTION

        print(' [INFO] Extraction of the different raw frame components...')
        mat1_norm = mat1.copy()
        #second iteration with cosmics cleaned
        bias2 = np.array([extract_flux(m, D1, G, sig_k=2.5, clipping='asym') for m in mat1_norm])
        mat1_norm = mat1_norm - bias2[:,np.newaxis][:,:,np.newaxis]
        bolo2 = np.array([extract_flux(m, O1, G, sig_k=5, clipping='sym') for m in mat1_norm])
        mat1_norm = mat1_norm/bolo2[:,np.newaxis][:,:,np.newaxis]
        contam2 = np.array([extract_flux(np.roll(m,int(np.round(offsets[ref_frame],0)),axis=0), G*D1, 0*G, sig_k=5, clipping='sym') for s,m in zip(offsets,mat1_norm)])
        #scaling2 = bolo2/np.median(bolo2)

        fig.add_subplot(gs[0,1:]) ; plt.ylabel('Y-loc [pxl]') ; plt.plot(offsets,color='k') ; plt.axhline(y=0,ls=':',color='k',alpha=0.2) ; byf.tick_params(b=0,t=0,l=0,r=1)
        fig.add_subplot(gs[1,1:]) ; plt.ylabel('Bias [#e-]') ; plt.plot(bias0+bias2,color='k') ; plt.axhline(y=0,ls=':',color='k',alpha=0.2) ; byf.tick_params(b=0,t=0,l=0,r=1)
        fig.add_subplot(gs[2,1:]) ; plt.ylabel('Star Continuum [#e-]') ; plt.plot(bolo2,color='k') ; byf.tick_params(b=0,t=0,l=0,r=1)
        fig.add_subplot(gs[3,1:]) ; plt.ylabel('Ghost [#e-]') ; plt.plot(contam2*np.median(bolo2),color='k') ; byf.tick_params(b=0,t=0,l=0,r=1)

        meshX,meshY = np.meshgrid(np.arange(dimX),np.arange(dimY))
        index,bins,ncat = byf.ndim_binning(
            array=np.array([np.ravel(meshX),np.ravel(meshY)]),
            bins=[np.linspace(0,dimX,6),np.linspace(0,dimY,6)],
            method='mean')

        byf.print_ram(step=4)

        print(' [INFO] Fitting of the background...')
        for i in tqdm(range(dimT)):
            frame = mat1_norm[i]*D1_all
            frame[frame==0] = np.nan
            frame[frame>(byf.mad(np.ravel(frame))*10)] = np.nan
            Z = []
            for j in np.arange(1,ncat+1):
                Z.append(np.nanmean(np.ravel(frame)[index==j]))
            Z = np.array(Z)
            background = byc.tableXY(bins[Z==Z,0],bins[Z==Z,1])
            background.fit_poly2d(Z[Z==Z],expo1=2,expo2=2,Draw=False,vmin=-0.05,vmax=0.05,x_grid=np.arange(dimX),y_grid=np.arange(dimY),verbose=False)
            background_fitted = background.poly2d_model[:,-1].reshape(dimY,dimX)
            mat1_norm[i] = mat1_norm[i] - background_fitted

        print(' [INFO] Fitting of the ghost...')
        #ghost extraction with ghost_profile
        if not Static_Gprofile:
            print(' [INFO] Creation of the static ghost profile...')
            Gprofile = ghost_profile_model(mat1_norm, G, O1_all, L, kws[ghost_selected], output_dir, deg=deg)
            static['Gprofile'] = Gprofile
            pickle.dump(static,open(cwd+'/Boo/Material/RAW_Ghost_model_%s_%s.p'%(instrument,kws[ghost_selected].replace(':','')),'wb'))
        else:
            Gprofile = static['Gprofile']

        plt.figure('plot_G%s'%(ghost_selected))

        byf.print_ram(step=5)

        print(' [INFO] Correction map production...')
        X,Y = np.meshgrid(np.arange(dimX),np.arange(dimY))
        Y = Y*G
        mask = Gprofile*(1-O1_all)
        mask[mask==0] = np.nan
        base = np.array([Y[mask==mask]**0,Y[mask==mask]**1,Gprofile[mask==mask]])

        coeff_fitted =  np.zeros((dimT,len(base)))
        for time_index in tqdm(np.array_split(np.arange(dimT),dimT//50+1)): #to be RAM friendly
            to_be_fitted = np.array([np.roll(m,int(np.round(s,0)),axis=0) for s,m in zip(offsets[time_index],mat1_norm[time_index])])
            tofit = byc.table(to_be_fitted[:,mask==mask])
            sigma = (byf.mad(tofit.table,axis=1)*10*np.ones(np.nansum(mask==mask))[:,np.newaxis]).T
            med = ((np.nanmean(tofit.table,axis=1))*np.ones(np.nansum(mask==mask))[:,np.newaxis]).T
            tofit.table[tofit.table>(med+sigma)] = med[tofit.table>(med+sigma)]
            tofit.fit_unique_base(base)
            coeff_fitted[time_index] =  tofit.coeff_fitted
                
        fig.add_subplot(gs[4,1:]) ; plt.ylabel('Contamination [%]') ; plt.plot(coeff_fitted[:,-1],color='k') ; plt.axhline(y=0,ls=':',color='k',alpha=0.2) ; byf.tick_params(b=1,t=0,l=0,r=1)
        plt.xlabel('Time index')
        plt.subplots_adjust(top=0.96,bottom=0.05,left=0.02,right=0.94,wspace=0.00,hspace=0.0)
        plt.savefig(output_dir+'Extraction_components_G%.0f.png'%(ghost_selected))     

        correction_map = []
        for i in range(dimT):
            maps = coeff_fitted[i,0]*Y**0 + coeff_fitted[i,1]*Y + coeff_fitted[i,2]*Gprofile 
            maps[Gprofile==0] = 0
            maps = np.roll(maps,-int(np.round(offsets[i],0)),axis=0)
            correction_map.append(maps)
        correction_map = np.array(correction_map)

        raw_corrected[kws[ghost_selected]] = mat1_norm - correction_map
        mm1 = np.nanmedian(mat1_norm - correction_map,axis=0)
        del correction_map
        
        byf.print_ram(step=6)

        print(' [INFO] Extraction of the CaII order...')
        #extraction curved
        data = {}
        output_contam = {}
        output_blaze = {}
        output_master_ref = {}
        output_order_profile = {}
        spec_export = {}
        spec_contam = {}
        spec_wstd_export = {} 
        spec_rstd_export = {}
        spec_s2d = {}
        wave_s2d = {}
        Xmesh,Ymesh = np.meshgrid(np.arange(dimX),np.arange(dimY))

        line_rejected = (abs(np.array(Ca2[0])-int(rv_sys/0.8))<extraction_hw)|(abs(np.array(Ca2[0])-int(rv_sys/0.8))>(dimX-extraction_hw))
        for na in np.where(line_rejected)[0]:
            value = np.array(Ca2[0])[na]-int(rv_sys/0.8)
            print(' [INFO] Line CaII %s rejected because too close of detector border (0,%.0f,%.0f)'%(name[na],value,dimX))    
        
        name = np.array(name)[~line_rejected]
        Ca2[0] = list(np.array(Ca2[0])[~line_rejected])
        Ca2[1] = list(np.array(Ca2[1])[~line_rejected])

        for xa,ya,na in zip(Ca2[0],Ca2[1],name):
            print(' [INFO] Analysis of the CaII %s line (%.0f,%.0f)'%(na,xa,ya))
            xa = xa - int(rv_sys/0.8)
            info_s2d = process_s2d(s2d, kw, line=na, line_loc=dimX-xa, rv_sys=rv_sys, master_ref=ca2_profile, rv_shift=rv_shift)

            metric = np.array([np.nanmin(abs(Xmesh*m-xa)/dimX + abs(Ymesh*m-ya)/dimY) for m in O1i])
            loc_ca2_order = np.argmin(metric)
            ref_ca2_order = O1i[loc_ca2_order]
            ref_ca2 = 1-(1-ref_ca2_order)*(1-np.roll(ref_ca2_order,7,axis=0))*(1-np.roll(ref_ca2_order,-7,axis=0))
            locy = np.nanmean(Ymesh*np.where(ref_ca2==0,np.nan,ref_ca2),axis=0)
            coeff = np.polyfit(np.arange(dimX),locy,2)
            yloc = np.polyval(coeff,np.arange(dimX))
            spec = (ref_ca2*mm1).T
            profiles_order = []
            for s,r in zip(spec,yloc):
                curve = byc.tableXY(np.arange(dimY)-r+dimY*0.5,s,0*s)
                curve.supress_nan()
                curve.interpolate(np.arange(dimY),method='cubic',replace=True)
                profiles_order.append(curve.y)
                #curve.plot(ls='-',color=None)
            profiles_order = np.array(profiles_order)
            p = byc.table(profiles_order)
            dust,dust,base = p.dim_reduction(reduction='pca_scikit',nb_comp=2,weights=None)
            profile = base[:,0]
            if abs(np.min(profile))>abs(np.max(profile)):
                profile*=-1
            profile = np.roll(profile,-int(np.round(np.argmax(profile)-dimY*0.5,0)))
            locy2 = []
            for s,r in zip(spec,yloc):
                conv = byc.tableXY(np.arange(dimY)-r,np.convolve(s,profile,mode='same'),0*s)
                conv.clip(min=[-20,None],max=[20,None])
                conv.interpolate(new_grid=100)
                locy2.append(conv.x[np.argmax(conv.y)]+r)
            locy2 = np.array(locy2)-0.5
            coeff2 = np.polyfit(np.arange(dimX),locy2,2)
            yloc2 = np.polyval(coeff2,np.arange(dimX))
            codename = 'X%.0f-Y%.0f_CaII%s'%(xa,yloc2[xa],na)

            loc_linex = info_s2d['pxl'].copy()
            loc_liney = np.polyval(coeff2,loc_linex)
            xloc2 = np.arange(-extraction_hw,extraction_hw+1)+int(np.mean(loc_linex))

            plt.figure(figsize=(10,10))
            plt.imshow(mm1,aspect='auto',vmax=1)
            plt.scatter([np.mean(loc_linex)],[np.mean(loc_liney)],color='r',marker='x',alpha=0.5)
            plt.scatter(np.arange(len(yloc2)),yloc2,marker='.',color='k',alpha=0.01)
            plt.scatter(xloc2,yloc2[xloc2],marker='.',color='k',alpha=0.08)
            plt.savefig(output_dir+'Extraction_order_G%.0f_%s.png'%(ghost_selected,codename)) 

            unknown_offset = {'HARPN':0,'HARPS03':0,'HARPS15':0} #+1 missing somewhere perhaps an inclusive border
            u0 = unknown_offset[instrument] 

            #centering and blaze
            frame = raw_corrected[kws[ghost_selected]].copy()
            frame2 = mat1_norm.copy() - frame
            loca = O1i.copy()
            count = -1
            for yi in tqdm(yloc2):
                count+=1
                w0 = 1 - (yi-int(yi))
                w1 = 1 - w0
                if dimY%2==0:
                    s = int(np.round((yi-0.5-dimY*0.5),0))
                else:
                    s = int(np.round((yi-dimY*0.5),0))
                frame[:,:,count] = w0*np.roll(frame[:,:,count],-s,axis=1) + w1*np.roll(frame[:,:,count],-s-1,axis=1)
                frame2[:,:,count] = w0*np.roll(frame2[:,:,count],-s,axis=1) + w1*np.roll(frame2[:,:,count],-s-1,axis=1)
                loca[:,:,count] = w0*np.roll(loca[:,:,count],-s,axis=1) + w1*np.roll(loca[:,:,count],-s-1,axis=1)
            loca[loca!=0] = 1
            loca = loca.astype('bool')
            dark = (1-np.sum(loca,axis=0)).astype('bool')
            yloc2 = (yloc2 - (yloc2-dimY*0.5).astype('int')).astype('int')
            
            extracted_s2df = info_s2d['flux'].copy()[:,::-1]
            extracted_s2dw = info_s2d['wave'].copy()[:,::-1]

            count = -1
            shifts = (loc_linex-dimX*0.5)
            shifts_int = (shifts-np.mean(shifts)).astype('int')
            for s in shifts_int:
                count+=1
                extracted_s2df[count] = np.roll(extracted_s2df[count],-s-u0)
                extracted_s2dw[count] = np.roll(extracted_s2dw[count],-s-u0)
                frame[count,:,:] = np.roll(frame[count,:,:],-s,axis=1)
                frame2[count,:,:] = np.roll(frame2[count,:,:],-s,axis=1)

            profiles2 = np.nanmedian(frame,axis=2)
            master_profiles2 = np.nanmean(profiles2,axis=0)
            #plt.figure() ; plt.plot(profiles2[0:10].T)
            autocorr = np.array([np.sum(profiles2*np.roll(master_profiles2,i),axis=1) for i in [-2,-1,0,1,2]])
            base_poly = np.array([np.array([-2,-1,0,1,2])**j for j in [0,1,2]])
            autocorr2 = byc.table(autocorr.T)
            autocorr2.fit_unique_base(base_poly)
            autocorr_cen = -0.5*autocorr2.coeff_fitted[:,1]/autocorr2.coeff_fitted[:,2]
            #plt.figure() ; plt.plot(autocorr_cen)

            count = -1
            for s in tqdm(autocorr_cen):
                count+=1
                if s<0:
                    sr = 1+s ; sp = -s ; sm = 0
                else:
                    sr = 1-s ; sp = 0 ; sm = s
                frame[count,:,:] = sr*frame[count,:,:] + sp*np.roll(frame[count,:,:],1,axis=0) + sm*np.roll(frame[count,:,:],-1,axis=0)
                frame2[count,:,:] = sr*frame2[count,:,:] + sp*np.roll(frame2[count,:,:],1,axis=0) + sm*np.roll(frame2[count,:,:],-1,axis=0)

            master_frame = np.mean(frame,axis=0)

            dt = np.zeros(np.shape(frame))*np.nan
            ddt = frame[1:,:,:] - frame[0:-1,:,:]
            dt[1:-1] = (ddt[0:-1] - ddt[1:])
            del ddt

            dx = np.zeros(np.shape(frame))*np.nan
            ddx = frame[:,1:,:] - frame[:,0:-1,:]
            dx[:,1:-1,:] = ddx[:,0:-1,:] - ddx[:,1:,:]
            del ddx

            dy = np.zeros(np.shape(frame))*np.nan
            ddy = frame[:,:,1:] - frame[:,:,0:-1]
            dy[:,:,1:-1] = ddy[:,:,0:-1] - ddy[:,:,1:]
            del ddy
            
            #frame_copy = frame.copy()*0
            print(' [INFO] Outliers cleaning...')
            for l in tqdm(np.vstack([loca,np.transpose(dark[:,:,np.newaxis],(2,0,1))])):
                
                tempt = dt[:,l]
                tempt = (tempt-np.nanmedian(tempt,axis=0))/byf.mad(tempt,axis=0)
                tempx = dx[:,l]
                tempx = (tempx-np.nanmedian(tempx,axis=0))/byf.mad(tempx,axis=0)
                tempy = dy[:,l]
                tempy = (tempy-np.nanmedian(tempy,axis=0))/byf.mad(tempy,axis=0)
                score = 0.33*(tempt+abs(tempx)+abs(tempy))
                outliers = (score>6)  #5-sigma clipping
                fraction = np.round(np.sum(outliers,axis=1)*100/np.shape(outliers)[1],2)
                #print(fraction.astype('str'))
                xi,yi = np.where(l)          
                xi = [xi[n] for n in outliers]
                yi = [yi[n] for n in outliers]
                for n in np.arange(dimT):
                    frame[n,xi[n],yi[n]] = np.nan
                    #frame_copy[n,xi[n],yi[n]] = score[n][outliers[n]]
            
            del dt,dx,dy
            del tempx,tempy,tempt
            
            cut = np.max(abs(shifts_int)) # remove berv border change
            extracted_s2dw = extracted_s2dw[:,cut:-cut-1]
            extracted_s2df = extracted_s2df[:,cut:-cut-1]
            frame = frame[:,:,cut:-cut-1]
            frame2 = frame2[:,:,cut:-cut-1]
            master_frame = np.mean(frame,axis=0)
            loc_linex = loc_linex-cut-shifts_int
            posx = int(np.round(np.mean(loc_linex),0))
            posy = int(np.median(yloc2))

            extracted = frame[:,posy-13:posy+13,:] #put an even number on y
            extracted_contam = frame2[:,posy-13:posy+13,:] #put an even number on y
            mask_science = np.ones(26).astype('bool') ; mask_science[0:7] = False ; mask_science[-7:] = False
            final_bias = np.array([np.nanmean(m[~mask_science]) for m in extracted])
            extracted = extracted - final_bias[:,np.newaxis][:,:,np.newaxis]

            profiles = np.nanmean(extracted,axis=2) #profiles obtained on the full order
            profiles[:,~mask_science] = 0
            profiles[profiles<0] = 0   
            profiles = profiles/np.nansum(profiles,axis=1)[:,np.newaxis]

            extracted = extracted[:,:,posx-extraction_hw:posx+extraction_hw+1]
            extracted_contam = extracted_contam[:,:,posx-extraction_hw:posx+extraction_hw+1]
            extracted_s2dw = extracted_s2dw[:,posx-extraction_hw:posx+extraction_hw+1]
            extracted_s2df = extracted_s2df[:,posx-extraction_hw:posx+extraction_hw+1]

            final_bias = np.array([np.nanmean(m[~mask_science]) for m in extracted])

            wavesol = np.mean(extracted_s2dw,axis=0)
            wavesol = byc.tableXY(np.arange(len(wavesol)),wavesol,0*wavesol)

            noise = np.hstack(np.transpose(extracted[:,~mask_science,:],(1,0,2)))
            noise = byf.mad(noise,axis=1)
            
            smooth = []
            for i in tqdm(range(np.shape(extracted)[2])):
                smooth.append(np.nanmedian(np.roll(extracted,-i,axis=2)[:,:,0:8],axis=2))
            smooth = np.transpose(np.array(smooth),(1,2,0))
            smooth = np.roll(smooth,4,axis=2)

            nsigma = (extracted-smooth)
            nsigma = nsigma/noise[:,np.newaxis][:,:,np.newaxis]
            extracted[extracted!=extracted] = smooth[extracted!=extracted]
            #extracted[nsigma>5] = smooth[nsigma>5]


            centers =[]
            for count in tqdm(np.arange(dimT)):
                #profile = np.nanmedian(extracted[count],axis=1)
                profile = profiles[count]
                test = byc.tableXY(np.arange(len(profile)),profile,0*profile)
                test.interpolate(new_grid=100,method='cubic')
                centers.append(test.x[np.argmax(test.y)])
                profile[~mask_science] = 0
                spectrum = np.nanmean(extracted[count]*profile[:,np.newaxis],axis=0)
                if np.sum(spectrum!=spectrum):
                    spectrum = byc.tableXY(np.arange(2*extraction_hw+1),spectrum,0*spectrum)
                    spectrum.supress_nan()
                    spectrum.interpolate(new_grid=np.arange(2*extraction_hw+1),method='linear')
                    spectrum = spectrum.y
                t = extracted[count]
                t[t!=t] = np.nanmean(t)
                test = byc.table(t)
                test.fit_unique_base(np.array([spectrum]))
                mask_outliers = test.vec_residues/noise[count]>10
                extracted[count][mask_outliers] = test.vec_fitted[mask_outliers]
            centers = np.array(centers) - (len(profile)-1)*0.5

            profiles = profiles*np.ones(np.shape(extracted)[2])[:,np.newaxis][:,:,np.newaxis]
            profiles = np.transpose(profiles,(1,2,0))
            profiles[extracted!=extracted] = np.nan
            norm = np.nansum(profiles,axis=1)
            profiles = np.transpose(np.transpose(profiles,(0,2,1))/norm[:,:,np.newaxis],(0,2,1))

            #profiles = profiles[:,:,np.newaxis]

            spectrum = np.nansum(extracted*profiles,axis=1)
            spectrum_contam = np.nansum(extracted_contam*profiles,axis=1)

            wn = []
            rn = []
            for image in tqdm(extracted):
                mask = np.ones(len(image)).astype('bool')
                noise2 = np.ravel(image[~mask_science])
                smooth  = np.array(pd.DataFrame(noise2).rolling(50,min_periods=1,center=True).quantile(0.50))[:,0]
                res = noise2 - smooth
                wn.append(byf.mad(res))
                rn.append(byf.mad(smooth))
            wn = np.array(wn)
            rn = np.array(rn)

            extracted_std = np.random.randn(np.shape(extracted[0])[0],np.shape(extracted[0])[1])*wn[:,np.newaxis][:,:,np.newaxis]
            spectrum_wstd = np.nansum(extracted_std*profiles,axis=1)
            spectrum_wstd = np.nanstd(spectrum_wstd,axis=1)
            del extracted_std
            spectrum_wstd = spectrum_wstd*np.ones(np.shape(spectrum)[1])[:,np.newaxis]
            spectrum_rstd = rn*np.ones(np.shape(spectrum)[1])[:,np.newaxis]

            spectra_interp = spectrum

            master = np.nanmean(spectra_interp,axis=0)
            res = byc.table(spectra_interp/master)
            vec = np.arange(len(master))/len(master)
            #TBD : add the weights to unweight the core of the line
            res.fit_unique_base(np.array([vec**i for i in range(3)]))
            spectra_interp = spectra_interp/res.vec_fitted

            print(' [INFO] Wavelength solution...')
            master = np.nanmean(spectra_interp,axis=0)
            
            ref = ca2_profile[na].copy()
            ref.interpolate(new_grid=wavesol.y[::-1],method='linear')
            calib = byc.tableXY(np.arange(len(master)),master/ref.y[::-1],master*0)
            calib.masked(abs(np.arange(len(master))-extraction_hw)>50)
            calib.fit_poly(d=2)
            blaze = np.polyval(calib.poly_coefficient,np.arange(len(master)))

            #params, blaze = fit_wavesol(master,ref.y[::-1],vary={'shift0':False,'shift1':False,'blaze0':True,'blaze1':True,'blaze2':True})

            master_s2d = np.nanmean(extracted_s2df,axis=0)
            res_s2d = byc.table(extracted_s2df/master_s2d)
            res_s2d.fit_unique_base(np.array([vec**i for i in range(3)]))
            extracted_s2df = extracted_s2df/res_s2d.vec_fitted
            calib = byc.tableXY(np.arange(len(master_s2d)),master_s2d/ref.y[::-1],master*0)
            calib.masked(abs(np.arange(len(master_s2d))-extraction_hw)>50)
            calib.fit_poly(d=3)
            blaze_s2d = np.polyval(calib.poly_coefficient,np.arange(len(master_s2d)))

            plt.figure(figsize=(16,8))
            plt.subplot(1,2,2)
            plt.imshow(spectra_interp/blaze,aspect='auto',vmax=0.13,vmin=0.0)
            ax = plt.gca()
            plt.subplot(1,2,1,sharex=ax,sharey=ax)
            plt.imshow(extracted_s2df/blaze_s2d,aspect='auto',vmax=0.13,vmin=0.0)
            plt.savefig(output_dir+'CaII%s_G%.0f_%s.png'%(na,ghost_selected,codename)) 
            
            mask_core = np.arange(np.shape(extracted)[2])
            mask_core = abs(mask_core-extraction_hw)>50

            master_profile = np.nanmean(profiles[:,:,0],axis=0)
            master_map = (master_profile*ref.y[::-1][:,np.newaxis]).T

            extracted = extracted/blaze

            print('\n [INFO] Replacing NaN by the median...')
            master = np.nanmean(extracted,axis=0)
            for count in np.arange(dimT):
                frame = extracted[count]
                frame[frame!=frame] = master[frame!=frame]
                extracted[count] = frame
            
            output_blaze[codename] = blaze
            data[codename] = extracted
            output_contam[codename] = extracted_contam/blaze
            output_order_profile[codename] = profiles[:,:,0]
            output_master_ref[codename] = ref
            spec_export[codename] = spectra_interp/blaze
            spec_contam[codename] = spectrum_contam/blaze
            spec_wstd_export[codename] = spectrum_wstd.T/blaze
            spec_rstd_export[codename] = spectrum_rstd.T/blaze
            spec_s2d[codename] = extracted_s2df/blaze_s2d
            wave_s2d[codename] = extracted_s2dw

        extracted_corrected[kws[ghost_selected]]['data'] = data
        extracted_corrected[kws[ghost_selected]]['contam'] = output_contam
        extracted_corrected[kws[ghost_selected]]['profiles'] = output_order_profile

        spectra_corrected[kws[ghost_selected]]['master'] = output_master_ref
        spectra_corrected[kws[ghost_selected]]['blaze'] = output_blaze
        spectra_corrected[kws[ghost_selected]]['flux'] = spec_export
        spectra_corrected[kws[ghost_selected]]['flux_contam'] = spec_contam
        spectra_corrected[kws[ghost_selected]]['flux_std_white'] = spec_wstd_export
        spectra_corrected[kws[ghost_selected]]['flux_std_red'] = spec_rstd_export
        spectra_corrected[kws[ghost_selected]]['flux_drs_s2d'] = spec_s2d
        spectra_corrected[kws[ghost_selected]]['wave_drs_s2d'] = wave_s2d

        products = {
            'jdb':jdb,
            'zero_point':zero_point,
            'offsets':offsets,
            'bias':bias0+bias2,
            'bolo':bolo2,
            'contam':contam2*np.median(bolo2),
            'contam_rel':contam2*100,
            'contam_fitted':tofit.coeff_fitted}#,
            #'master_frame':master}

        output[kws[ghost_selected]] = products

    pickle.dump(output,open(output_dir+'Extracted_data.p','wb'))
    pickle.dump(raw_corrected,open(output_dir+'raw_corrected_ghost.p','wb'))
    pickle.dump(extracted_corrected,open(output_dir+'extracted_corrected_ghost.p','wb'))
    pickle.dump(spectra_corrected,open(output_dir+'spectra_corrected_ghost.p','wb'))
