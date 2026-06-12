#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 16 10:24:29 2020

@author: cretignier
"""

import getopt
import os
import sys

import matplotlib.pylab as plt
import numpy as np
import pandas as pd

try:
    import dace_query
    from dace_query.spectroscopy import Spectroscopy
    from dace_query.sun import Sun
except:
    from dace.spectroscopy import Spectroscopy
    from dace.sun import Sun

import glob as glob

from astropy.io import fits
from tqdm import tqdm

import dace_summary_classes as syc
import dace_summary_functions as syf

cwd = os.getcwd()
root = '/'.join(cwd.split('/')[:-1])

# =============================================================================
# 
# =============================================================================

instrument = 'HARPS03'
drs_versions = None
instrument_modes = None
DRS_version = 'old'
force_reduction = False
raw_directory = True

star = 'HD20794'
import_raw = 's1d'
sigma_clipping = 3
check_qc = 1
texp  = 0

if len(sys.argv)>1:
    optlist,args =  getopt.getopt(sys.argv[1:],'s:i:d:m:c:D:f:o:Q:T:')
    for j in optlist:
        if j[0] == '-s':
            star = j[1]
        elif j[0] == '-i':
            instrument = j[1]
        elif j[0] == '-m':
            instrument_modes = [j[1]]     
        elif j[0] == '-d':
            drs_versions = j[1]
        elif j[0] == '-c':
            sigma_clipping = float(j[1])
        elif j[0] == '-D':
            DRS_version = j[1]
        elif j[0] == '-f':
            force_reduction = bool(int(j[1]))   
        elif j[0] == '-o':
            raw_directory = bool(int(j[1]))   
        elif j[0] == '-Q':
            check_qc = int(j[1]) 
        elif j[0] == '-T':
            texp = int(j[1])*60 #texp provided in minutes

print('\n [INFO] Parameters used : star(%s), instrument(%s), sig_clipping(%.1f), DRS(%s)'%(star, instrument, sigma_clipping, DRS_version))

disk_out = '/hpcstorage/cretigni'
disk_out = '/srv/scratch/cretigni'

if len(DRS_version.split('.'))>2:
    DRS_version = 'new'
else:
    DRS_version = 'old'

#also change the import_dace_query function inside YARARA <----
dico_path = {
    'new':{'HARPS03':[instrument,['HARPS'],['3.3.6'],'/projects/astro/HARPSNEWDRS/DRS-3.3.6/reduced','r.','_'+import_raw.upper()+'_A.fits','0'],
            'HARPS15':[instrument,['HARPS','HARPS+NIRPS'],['3.3.6','3.3.6'],'/projects/astro/HARPSNEWDRS/DRS-3.3.6/reduced','r.','_'+import_raw.upper()+'_A.fits','0'],
            #'HARPN':[instrument,'HARPN','2.3.5','/projects/astro/HARPNNEWDRS/DRS-2.3.5/reduced','r.','_'+import_raw.upper()+'_A.fits','0'],
            'HARPN':[instrument,['HARPN'],['3.3.12'],'/projects/astro/HARPNNEWDRS/DRS-3.3.12/reduced','r.','_'+import_raw.upper()+'_A.fits','0'],
            'ESPRESSO18':[instrument,['SINGLEHR11','SINGLEHR21'],['3.3.1-HR11','3.3.1-HR21'],disk_out+'/ESPRESSO_3.3.1/reduced','r.','_'+import_raw.upper()+'_A.fits','0'],
            'ESPRESSO19':[instrument,['SINGLEHR11','SINGLEHR21'],['3.3.1-HR11','3.3.1-HR21'],disk_out+'/ESPRESSO_3.3.1/reduced','r.','_'+import_raw.upper()+'_A.fits','0'],
            'CORALIE98':[instrument,['CORALIE'],['3.3'],disk_out+'/CORALIE/reduced','r.','_'+import_raw.upper()+'_A.fits','0'],
            'CORALIE07':[instrument,['CORALIE'],['3.4'],disk_out+'/CORALIE/reduced','r.','_'+import_raw.upper()+'_A.fits','0'],
            'CORALIE14':[instrument,['CORALIE'],['3.8'],disk_out+'/CORALIE/reduced','r.','_'+import_raw.upper()+'_A.fits','0']
            },
    'old':{'HARPS03':[instrument,['HARPS'],['3.5'],'/projects/astro/HARPSDRS/DRS-3.5/reduced','','_'+import_raw+'_A.fits','0'],
            'HARPS15':[instrument,['HARPS','HARPS+NIRPS'],['3.5','3.5'],'/projects/astro/HARPSDRS/DRS-3.5/reduced','','_'+import_raw+'_A.fits','0'],
            'HARPN':[instrument,['HARPN'],['3.7'],'/projects/astro/HARPNDRS/DRS-3.7/reduced','','_'+import_raw+'_A.fits','0'],
            'CORALIE98':[instrument,['CORALIE'],['3.3'],disk_out+'/coralie98/DRS-3.3/reduced','','_'+import_raw+'_A.fits','0'],
            'CORALIE07':[instrument,['CORALIE'],['3.4'],disk_out+'/coralie07/DRS-3.4/reduced','','_'+import_raw+'_A.fits','0'],
            'CORALIE14':[instrument,['CORALIE'],['3.8'],disk_out+'/coralie14/DRS-3.8/reduced','','_'+import_raw+'_A.fits','0']
            }}

#instrument mode HARPS+NIRPS also exist now for HARPS15

dico = dico_path[DRS_version]

if DRS_version=='new':
    use_drift = 0

elif DRS_version!='new':
    use_drift = 1

instrument_dace = dico[instrument][0]

if instrument_modes is None:
    instrument_modes = dico[instrument][1]

if drs_versions is None:
    drs_versions = dico[instrument][2]

if raw_directory:
    raw_directory = dico[instrument][3]
else:
    raw_directory = root+'/Yarara/'+star+'/data/'+import_raw+'/spectroDownload'
pre_ext = dico[instrument][4]
post_ext = dico[instrument][5]
replace_code = dico[instrument][6]
    
directory_to_yarara = root+'/Yarara/'+star+'/data/'+import_raw+'/'

if not os.path.exists(root+'/Yarara/'+star):
    os.system('mkdir '+root+'/Yarara/'+star)

if not os.path.exists(root+'/Yarara/'+star+'/data/'):
    os.system('mkdir '+root+'/Yarara/'+star+'/data/')

if not os.path.exists(root+'/Yarara/'+star+'/data/'+import_raw+'/'):
    os.system('mkdir '+root+'/Yarara/'+star+'/data/'+import_raw+'/')

if not os.path.exists(root+'/Yarara/'+star+'/data/'+import_raw+'/'+instrument+'_'+drs_versions[0].split('-')[0]+'/'):
    os.system('mkdir '+root+'/Yarara/'+star+'/data/'+import_raw+'/'+instrument+'_'+drs_versions[0].split('-')[0]+'/')

if not os.path.exists(root+'/Yarara/'+star+'/data/'+import_raw+'/'+instrument+'_'+drs_versions[0].split('-')[0]+'/DACE_TABLE/'):
    os.system('mkdir '+root+'/Yarara/'+star+'/data/'+import_raw+'/'+instrument+'_'+drs_versions[0].split('-')[0]+'/DACE_TABLE/')

previous_table = {}
if os.path.exists(root+'/Yarara/'+star+'/data/'+import_raw+'/'+instrument+'_'+drs_versions[0].split('-')[0]+'/DACE_TABLE/Dace_extracted_table.csv'):
    previous_table = pd.read_csv(root+'/Yarara/'+star+'/data/'+import_raw+'/'+instrument+'_'+drs_versions[0].split('-')[0]+'/DACE_TABLE/Dace_extracted_table.csv',index_col=0)

old_star = star

night_selected = None
if len(star.split('_N'))>1:
    night_selected = star.split('_N')[1]
    night_selected = night_selected[0:4]+'-'+night_selected[4:6]+'-'+night_selected[6:]
    star = star.split('_N')[0]
    print('\n[INFO] Night %s selected to be reduce for the star %s !'%(night_selected,star))

first_time = None
if len(old_star.split('_B'))>1:
    first_time = float(old_star.split('_B')[1].split('_E')[0]) #in jdb
    star = old_star.split('_B')[0]
    print('\n[INFO] First jdb %s selected to be reduce for the star %s !'%(first_time,star))

last_time = None
if len(old_star.split('_E'))>1:
    last_time = float(old_star.split('_E')[1].split('_')[0]) #in jdb
    if len(old_star.split('_B'))>1:
        star = old_star.split('_B')[0]
    else:
        star = old_star.split('_E')[0]
    print('\n[INFO] Last jdb %s selected to be reduce for the star %s !'%(last_time,star))

nnights = None
if len(old_star.split('_n'))>1:
    nnights = int(old_star.split('_n')[1].split('_')[0])

star = star.replace('£',' ') 

stardaces = [star]
table_names = pd.read_csv(root+'/Python/database/STARNAME/dacename.csv',index_col=0)
table_names = table_names.loc[table_names['starname']==star]
if len(table_names):
    stardaces = np.array(table_names['dacename'])[0].replace('!',' & ')
    print(' [INFO] Star known as %s in Dace'%(stardaces))
    stardaces = stardaces.split(' & ')


print('------------------------------------------------\n STAR LOADED FROM DACE : %s (%s)\n------------------------------------------------'%(star,instrument))

reduction_mode = 'query'
stc_table = False
if os.path.exists(root+'/Python/database/OBSERVATIONS/'+star+'.csv'):
    stc_table = True
    static_table = pd.read_csv(root+'/Python/database/OBSERVATIONS/'+star+'.csv',index_col=0)
    static_table = static_table.loc[static_table['code']==(instrument+'_'+drs_versions[0][0:5])]
    static_table = static_table.loc[static_table['qc2']==1].reset_index(drop=True)
    #mask_exists = np.array([os.path.exists(f) for f in static_table['fileroot']])
    #print(' [INFO] %.0f observations found on the %.0f static table'%(np.sum(mask_exists),len(mask_exists)))
    
    #file_path = root+'/Yarara/'+star+'/data/s1d/'+instrument+'_'+drs_version+'/DACE_TABLE/Dace_extracted_table.csv'
    #os.makedirs(os.path.dirname(file_path), exist_ok=True)
    #static_table.to_csv(file_path)
    data_extract = static_table.copy()
    data_extract['drs_qc'] = True
    sigma_clipping = 0
else:
    if star=='Sun':  
        if  len(old_star.split('_T'))!=1:
            texp = int(old_star.split('_T')[1].split('_')[0]) #in minutes
        if texp==0:
            texp = 15
        instrument_mode = instrument_modes[0]
        drs_version = drs_versions[0]
        y1=365.25 
        if False:
            print(' [INFO] Read the dynamic solar table by DACE query')
            data_extract = Sun.get_timeseries()
            data_extract = pd.DataFrame(data_extract)
        else:
            data_extract = pd.read_csv(root+'/Python/Material/Sun_table_%s.csv'%(instrument),index_col=0)
            data_extract = data_extract.loc[data_extract['rejected']==0]
            print(' [INFO] Read the static solar table!')

        if (old_star=='Sun_B57000_E61000')|(old_star=='Sun_B57001_E61001')|(old_star=='Sun_B57002_E61002'):
            data_challenge = True

        data_extract['sindex'] = data_extract['smw']
        data_extract['sindex_err'] = data_extract['smw_err']
        data_extract['drs_qc'] = data_extract['obs_quality']>0.90 # useless since 0.95 in the table
        data_extract['spectroFluxSn50'] = data_extract['sn_order_50']
        data_extract['rjd'] = data_extract['date_bjd'] + 0.5
        data_extract['bispan'] = data_extract['bis_span']
        data_extract['mask'] = 'G2'

        data_extract = data_extract.loc[data_extract['obs_quality']>0.90]
        data_extract = data_extract.loc[data_extract['airmass']<2.25] #correction <= 1m/s due to extinction

        data_challenge = False
        
        if False:
            
            list_solar_chunck = [
                #'B57200_E57500',
                'B57450_E57700',
                'B57700_E58000',
                'B58150_E58400',
                'B58400_E58650',
                'B58570_E58820',
                'B59000_E59250',
                'B59250_E59500',
                'B59500_E59750',
                'B59750_E60000',
                'B60000_E60250',
                'B60520_E60770'
            ]

            query = [['Sun_'+l + '_T%.0f_n120' % t for t in [5, 10, 15, 20, 60]]
                for l in list_solar_chunck]
            
            query = ','.join(list(np.hstack(query)))

            for l in list_solar_chunck:
                sub = data_extract.loc[(data_extract['rjd']>int(l.split('_')[0][1:]))&(data_extract['rjd']<int(l.split('_')[1][1:]))].copy()
                print(len(np.unique(sub['date_night'])),len(sub))

        if data_challenge|(len(old_star.split('_T'))!=1):
            code = int(old_star[-1])
            data_extract = data_extract.loc[1000*abs(data_extract['diff_ext_corr'])<0.05]
            rjd = ((data_extract['rjd']%y1+(y1/2-35))%y1-(y1/2))/(y1/12)
            if data_challenge:
                data_extract = data_extract.loc[abs(rjd)>(4/2+code*0.25)] #3.5 month gap
            data_extract = data_extract.loc[data_extract['rjd']>57000]
            data_extract = data_extract.loc[data_extract['obs_quality']>0.90]
            dt = np.diff(data_extract['rjd'])
            mask_dt = np.where((dt[1:]<0.007)&(dt[0:-1]<0.007))[0]+1
            data_extract = data_extract.reset_index(drop=True)
            nights = data_extract.loc[mask_dt,'date_night']
            counts = nights.value_counts()
            all_index0 = np.array([nights.loc[nights==n].index[np.random.choice(np.arange(counts[n]),1)[0]] for n in counts.keys()])
            
            all_index = all_index0.copy()
            for j in [0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7][1:texp//5]:
                all_index = np.hstack([all_index,all_index0+j])
            all_index = np.sort(all_index)
            all_index = all_index[all_index>=0]
            all_index = all_index[all_index<len(data_extract)]

            data_extract = data_extract.loc[all_index]
            if (code!=0)&(data_challenge):
                unique_day = np.unique(data_extract['date_night'])
                nights_preserved = np.random.choice(unique_day,int(len(unique_day)*(1-0.15*int(old_star[-1]))),replace=False)
                data_extract = data_extract.loc[np.in1d(data_extract['date_night'],nights_preserved)]

        if night_selected is not None:
            mask = np.array(data_extract['date_night']==night_selected)
            size = np.min([len(mask),5*sum(mask)])
            np.random.seed(4)
            outside_night = np.random.choice(np.where(~mask)[0],size,replace=False)
            mask[outside_night] = True
            data_extract = data_extract.loc[mask]
            star = old_star 
            
        if instrument=='HARPN':
            data_extract['filename'] = np.array([i.replace(':','-') for i in np.array(data_extract['filename'])])
        data_extract['raw_file'] = data_extract['filename']
        
        if 'model' not in data_extract.keys():
            data_extract['model'] = 0

        for k in ['drift_used','haindex','haindex_err','naindex','naindex_err','caindex','caindex_err','bispan_err']:
            data_extract[k] = 0
        data_extract = data_extract.reset_index(drop=True)
    else:
        if os.path.exists(root+'/Yarara/'+star+'/data/'+import_raw+'/'+instrument+'/RAW/Table_information.csv'):
            print(" [INFO] Information table found in a RAW directory")
            data_extract = pd.read_csv(root+'/Yarara/'+star+'/data/'+import_raw+'/'+instrument+'/RAW/Table_information.csv',index_col=0)
            reduction_mode = 'raw'
        else:
            df = {}
            for stardace in stardaces:
                for instrument_mode,drs_version in zip(instrument_modes,drs_versions):
                    print(" [INFO] Query command line launched : Spectroscopy.get_timeseries('%s')['%s']['%s']['%s']"%(stardace,instrument_dace,drs_version,instrument_mode))
                    for j in range(10):
                        try:
                            data_extract = Spectroscopy.get_timeseries(stardace)[instrument_dace][drs_version][instrument_mode]
                        except KeyError:
                            continue
                        if len(data_extract):
                            break
                    
                    if len(data_extract)==0:
                        print(" [ERROR] No observations founded\n")        

                    for kw in list(data_extract.keys()): #some new exotic error with DACE query... 16.11.21
                        if type(kw)==tuple:
                            del data_extract[kw]

                    if instrument[0:7]=='CORALIE': #download the files via the API 
                        print('[INFO] Loading spectra...')
                        liste = pd.DataFrame(data_extract)['raw_file']
                        nights = np.array([l.split('/')[-2] for l in liste])
                        name = np.array([l.split('/')[-1].split('.fits')[0] for l in liste])

                        root_names = [instrument.lower()+'/DRS-'+drs_version+'/reduced/'+n2+'/'+n1+'.fits' for n1,n2 in zip(name,nights)]

                        Spectroscopy.download_files(root_names, file_type='s1d', output_directory=raw_directory+'/')
                        os.system('tar -xvpf '+raw_directory+'/spectroscopy_download.tar.gz -C '+raw_directory+'/')
                        os.system('rm '+raw_directory+'/spectroscopy_download.tar.gz')

                    data_extract = pd.DataFrame(data_extract)
                    if len(data_extract):
                        print(' [INFO] %.0f observations found with instrument mode %s'%(len(data_extract),instrument_mode))
                        if len(df):
                            df = pd.concat([df,data_extract])
                        else:
                            df = data_extract
            
            data_extract = data_extract.drop_duplicates(subset='raw_file',keep='first')
            data_extract = df.sort_values(by='rjd').reset_index(drop=True)
            print('\n',data_extract,'\n')
            if night_selected is not None:
                data_extract = data_extract.loc[data_extract['date_night']==night_selected].reset_index(drop=True)
                star = old_star 
                if not len(data_extract):
                    print(' [ERROR] No observation for the night %s'%(night_selected))

            data_extract = data_extract[['rjd','berv','raw_file','drs_qc','spectroFluxSn50','drift_used',
                            'rv','rv_err','fwhm','fwhm_err','contrast','contrast_err','bispan','bispan_err','rhk','rhk_err',
                            'sindex','sindex_err','mask','texp','date_night']] #,'haindex','haindex_err','naindex','naindex_err','caindex','caindex_err']]

        data_extract['model'] = 0
        data_extract['drs_qc'] = (data_extract['drs_qc']==1) #convert in bool

        if np.mean(data_extract['spectroFluxSn50'])>50:
            data_extract = data_extract.loc[data_extract['spectroFluxSn50']>5].reset_index(drop=True) #remove SNR smaller than 5
        
        if texp>0:
            nights = data_extract['date_night']
            counts = nights.value_counts()
            all_index = []
            print(' [INFO] Selecting observation for an effective exposure time of %.0f secondes'%(texp))
            for n in tqdm(counts.keys()):
                sub = data_extract.loc[data_extract['date_night']==n].copy()
                sub['rank'] = abs(sub['rjd'] - np.mean(sub['rjd']))*24*60
                if (len(sub)>2):
                    if (not len(sub)%2):
                        sub['rank'] = abs(sub['rjd'] - np.median(sub['rjd'][1:]))*24*60
                sub = sub.sort_values(by='rank')
                t_cum = np.cumsum(sub['texp'])
                nb = np.where(t_cum<texp)[0]
                if len(nb):
                    nb = nb[-1]+1
                else:
                    nb=0
                all_index.append(list(sub.index[0:nb+1]))
            all_index = np.sort(np.hstack(all_index))
            print(' [INFO] %.0f observations selected on the pool of %.0f'%(len(all_index),len(data_extract)))
            data_extract = data_extract.loc[all_index].reset_index(drop=True)

        data_extract = data_extract.drop_duplicates(subset=['rjd']).reset_index(drop=True)

table_keplerian = syf.touch_pickle(root+'/Python/database/KEPLERIAN/table_keplerians.p')
if star in table_keplerian.keys():
    tab_keplerian = table_keplerian[star]
    tab_keplerian = tab_keplerian.loc[tab_keplerian['status']=='P']
else:
    tab_keplerian = []

if len(tab_keplerian):
    print(' [INFO] The Keplerian solution below was found and will be removed:')
    print(tab_keplerian)
    jdb_dace = np.array(data_extract['rjd'])    
    vector = syc.tableXY(jdb_dace,0*jdb_dace,0*jdb_dace)
    vector.evaluate_keplerian(tab_keplerian)
    model = vector.keplerian.y
    data_extract['model'] = model

    baseline = np.max(jdb_dace) - np.min(jdb_dace)
    model_trend = tab_keplerian.loc[tab_keplerian['p'].astype('float')>baseline]

drs_version = drs_version.split('-')[0]

if len(data_extract):

    if first_time is not None:
        data_extract = data_extract.loc[data_extract['rjd']>=first_time].reset_index(drop=True)

    if last_time is not None:
        data_extract = data_extract.loc[data_extract['rjd']<=last_time].reset_index(drop=True)

    if nnights is not None:
        nights = data_extract['date_night']
        unique_day = np.unique(nights)
        if nnights<len(unique_day):
            np.random.seed(42)
            nights_preserved = np.random.choice(unique_day,nnights,replace=False)
            data_extract = data_extract.loc[np.in1d(data_extract['date_night'],nights_preserved)].reset_index(drop=True)
            print(' [INFO] %s nights selected randomly on the pool of %s nights'%(nnights,len(unique_day)))
        else:
            print(' [INFO] The number of nights requested is larger than the number of nights available (%.0f)'%(len(unique_day)))

    nzp = root+'/Python/Material/NZP_%s_%s.csv'%(instrument,drs_versions[0])
    if os.path.exists(nzp)&(star.split('_')[0]!='Sun'):
        print(' [INFO] A NZP model has been found!')
        nzp = pd.read_csv(nzp,index_col=0)
        nzp = syc.tableXY(np.array(nzp['jdb']),np.array(nzp['NZP']),np.array(nzp['NZP_err']))
        nzp.interpolate(new_grid=np.array(data_extract['rjd']), replace=True, method='linear')
        data_extract['model'] = data_extract['model']+nzp.y
        data_extract['NZP'] = nzp.y
    else:
        print(' [INFO] No NZP model found')
        data_extract['NZP'] = 0

    print(' [INFO] Total number of files found : %.0f'%(len(data_extract)))
    print(' [INFO] K-IQ clipping will be performed with k = %.1f'%(sigma_clipping))
    
    if len(data_extract)<8:
        sigma_clipping=0

    data_extract['raw_file'] = np.array([i.split('/')[-1] for i in data_extract['raw_file']])
    first = np.where(np.array([i for i in data_extract['raw_file'][0]])=='.')[0]
    
    if DRS_version=='new':
        b1 = first[0]+1
        b2 = first[1]+1
    else:
        b1 = 0
        b2 = first[0]+1
    data_extract['dace_data'] = data_extract['raw_file'].str[b1:-5]        

    print(' [INFO] Raw file example : %s'%(data_extract['raw_file'][0]))

    time_raw = data_extract['raw_file'].str[b2:b2+23]

    # Remove 0.5 days, so that even after midnight, keeps the same night (works in Chile only, not HARPN)
    
    if instrument=='HARPN':
        time_raw = np.array([i.split('T')[0]+'T'+i.split('T')[1].replace('-',':') for i in time_raw])
        data_extract['berv'] = np.array(data_extract['berv'])/1000 

    data_extract['night'] = pd.to_datetime(time_raw) - pd.Timedelta(24*3600*1e9*0.5)
    data_extract['night'] = np.array([str(i)[:10] for i in data_extract['night']])
    data_extract = data_extract.loc[~data_extract.duplicated('dace_data')].reset_index(drop=True)
    nights = np.sort(np.array(data_extract['night']))
    print(' [INFO] Raw First night : %s, Last night : %s'%(nights[0],nights[-1]))

    if instrument == 'HARPS03':
        jdb_min = 52500 #53200 Update 12.01.24
        if (sum(data_extract['rjd']>jdb_min)*100/len(data_extract['rjd']))>33: #more than one third of the observations
            data_extract = data_extract.loc[data_extract['rjd']>jdb_min].reset_index(drop=True)
            print(' [INFO] removing any observation before JDB = %.0f'%(jdb_min))
        
    # =============================================================================
    # supression of data doubtful
    # =============================================================================
    ccf_masks = pd.DataFrame(data_extract['mask']).value_counts().index
    ccf_mask = ccf_masks[0][0]
    mask_ccf = (data_extract['mask']==ccf_mask)
    rv0 = np.mean(data_extract.loc[data_extract['mask']==ccf_mask,'rv']-data_extract.loc[data_extract['mask']==ccf_mask,'model'])
    print(' [INFO] CCF mask : %s (%.0f/%.0f)'%(ccf_mask,sum(mask_ccf),len(mask_ccf)))
    if sum(mask_ccf)!=len(mask_ccf):
        for c in ccf_masks[1:]:
            rv1 = np.mean(data_extract.loc[data_extract['mask']==c[0],'rv']-data_extract.loc[data_extract['mask']==c[0],'model'])
            dv = rv1 - rv0
            data_extract.loc[data_extract['mask']==c[0],'rv'] = data_extract.loc[data_extract['mask']==c[0],'rv'] - dv 
            print(' [INFO] ',c,dv)

    index_spectrum = np.arange(len(data_extract))
    if len(data_extract)<10:
        sigma_clipping=0
    index = np.zeros((len(index_spectrum),9))
    main_mask = data_extract['mask']
        
    def index_selection(col='rv',Plot=False):
        index2 = np.arange(len(data_extract))

        mod = 0
        skip = False
        if np.median(data_extract[col].astype('float'))==0:
            skip = True
        
        if col=='rv':
            mod = np.array(data_extract['model'])
        vec = syc.tableXY(data_extract['rjd'],data_extract[col].astype('float')-mod)

        vec.masked(mask_ccf)

        vec.y[np.isnan(vec.y)] = np.random.randn(sum(np.isnan(vec.y)))
        vec.yerr[vec.yerr==0] = 10*np.nanmax(vec.yerr)
        vec.recenter(who='Y')

        dust,dust,sup,inf = syf.rm_outliers(vec.y,kind='sigma',m=5,return_borders=True)
        vec.masked((vec.y<=sup)&(vec.y>=inf))

        if star!='Sun':
            vec.low_pass_filter(Draw=False,frequency_cut=0.2)
            
            vec.high_pass.night_stack(bin_length=1,replace=False)

            if len(vec.high_pass.stacked.y)>5:
                dust,dust,sup,inf = syf.rm_outliers(vec.high_pass.stacked.y,kind='mad',m=10,return_borders=True)
                vec.masked((vec.high_pass.y<=sup)&(vec.high_pass.y>=inf))

        baseline = (np.max(vec.x) - np.min(vec.x))/365.25
        degree_poly = np.round(baseline,0)/2
        if degree_poly<1:
            degree_poly = 1
        if degree_poly>5:
            degree_poly = 5

        vec.night_stack(bin_length=30,replace=False)
        if (sum(abs(vec.stacked.y))!=0)&(len(vec.stacked.y)>1):
            if instrument!='HARPN':
                vec.stacked.substract_polyfit(degree_poly, replace=False, Draw=False)
            else:
                vec.stacked.substract_polymorceau([56737,59500], degree=3, replace=False, Draw=False)            
            model = syc.tableXY(vec.stacked.x,vec.stacked.model)
            model.interpolate(new_grid=np.array(vec.x),method='linear')
            vec.y-=model.y
            mask,dust = syf.rm_outliers(vec.y,kind='inter',m=5)
            vec.masked(mask)
            vec.y += model.y[mask]
        
        trend = np.zeros(len(data_extract['rjd']))
        if sum(abs(vec.y)):
            for j in range(2): #two iteration
                if (instrument!='HARPN')|(col=='rv')|(col=='rv_err')|(col=='sindex')|(col=='sindex_err'):
                    vec.substract_polyfit([degree_poly,1][int(col[-2:]=='rr')], replace=False, Draw=False)
                else:
                    vec.substract_polymorceau([56737,59500], degree=3, replace=False, Draw=False)
                model = syc.tableXY(vec.x,vec.model)
                vec.y-=model.y
                model.interpolate(new_grid=np.array(data_extract['rjd']),method='linear')
                trend+=model.y
                vec.rm_outliers(kind='inter',m=5)


        vec = syc.tableXY(data_extract['rjd'],data_extract[col].astype('float')-mod)
        vec.y[np.isnan(vec.y)] = np.random.randn(sum(np.isnan(vec.y)))
        vec.y -= trend

        Z = abs(vec.y-np.nanmedian(vec.y))/syf.mad(vec.y)

        vec.night_stack(bin_length=1,replace=False)
        if len(vec.stacked.y)>5:
            dust,dust,sup,inf = syf.rm_outliers(vec.stacked.y,kind='inter',m=5,return_borders=True)
            mask_out = (vec.y<=sup)&(vec.y>=inf)
            vec.masked(mask_out)
            index2 = index2[mask_out]

        vec.rm_outliers(kind='inter',m=sigma_clipping)
        
        #vec.y += vec.sub_model[vec.mask]
        index2 = index2[vec.mask]
        if Plot:
            trend = syc.tableXY(data_extract['rjd'],trend)
            vec = syc.tableXY(data_extract['rjd'],data_extract[col].astype('float')-mod)
            vec.y[np.isnan(vec.y)] = np.random.randn(sum(np.isnan(vec.y)))
            shift = np.nanmedian(vec.y[index2]-trend.y[index2])
            trend.interpolate(replace=True)
            vec.plot(color='gray',capsize=0)
            vec.plot(mask=index2,capsize=0)
            trend.y += shift
            trend.plot(color='r',ls='-',zorder=10)
            iq = syf.IQ(vec.y)
            if not iq:
                iq=1

            y1_min = np.nanpercentile(vec.y,25)-5*iq
            y2_min = np.nanmin(trend.y)-0.1*(np.nanmax(trend.y)-np.nanmin(trend.y))
            y1_max = np.nanpercentile(vec.y,25)+5*iq
            y2_max = np.nanmax(trend.y)+0.1*(np.nanmax(trend.y)-np.nanmin(trend.y))

            plt.ylim(np.nanmin([y1_min,y2_min]),np.nanmax([y1_max,y2_max]))
            plt.ylabel(col)
            plt.xlabel('Time')
        
        if skip:
            return np.arange(len(data_extract)), np.zeros(len(data_extract))
        else:
            return index2, Z
    
    if sigma_clipping:
        Plot = True
        Z = [np.zeros(len(index))]
        plt.figure('selection',figsize=(12,10))
        plt.subplot(6,2,1) ; index_rv,Zm = index_selection('rv',Plot=Plot) ; Z.append(Zm)
        plt.subplot(6,2,2) ; index_rv_std,Zm = index_selection('rv_err',Plot=Plot) ; Z.append(Zm)
        plt.subplot(6,2,3) ; index_fwhm,Zm = index_selection('fwhm',Plot=Plot) ; Z.append(Zm)
        plt.subplot(6,2,4) ; index_fwhm_std,Zm = index_selection('fwhm_err',Plot=Plot) ; Z.append(Zm)
        plt.subplot(6,2,5) ; index_contrast,Zm = index_selection('contrast',Plot=Plot) ; Z.append(Zm)
        plt.subplot(6,2,6) ; index_contrast_std,Zm = index_selection('contrast_err',Plot=Plot) ; Z.append(Zm)
        plt.subplot(6,2,7) ; index_sindex,Zm = index_selection('sindex',Plot=Plot) ; Z.append(Zm)
        plt.subplot(6,2,8) ; index_sindex_std,Zm = index_selection('sindex_err',Plot=Plot) ; Z.append(Zm)
        Z = np.array(Z)
        Zm = np.nanmean(Z,axis=0)

        index[index_rv,0] = 1
        index[index_rv_std,1] = 1
        index[index_sindex,6] = 1
        index[index_sindex_std,7] = 1
        
        index[index_fwhm,2] = 1
        index[index_fwhm_std,3] = 1
        index[index_contrast,4] = 1
        index[index_contrast_std,5] = 1
        
        index[:,5] = 1
        index[:,7] = 1
        index[:,8] = 1 #30.12.12 Modified 
        if star=='Sun': #not using the s-index
            index[:,6] = 1

        index[~mask_ccf,:] = 1 #all wrong mask ccf kept by default

        mask_index = np.product(index,axis=1).astype('bool')
        
        night1 = np.unique(data_extract.loc[mask_index,'night'])
        night2 = np.unique(data_extract.loc[~mask_index,'night'])
        night_removed = np.setdiff1d(night2,night1)
        if len(night_removed):
            mask_index[np.in1d(np.array(data_extract['night']),night_removed)&(Zm<3)] = True

        plt.figure('Z')
        plt.hist(Zm[mask_index],label='kept',bins=np.arange(0,10.01,0.25),alpha=0.7,density=True)
        plt.hist(Zm[~mask_index],label='rejected',bins=np.arange(0,10.01,0.25),alpha=0.5,density=True)
        plt.legend()
        plt.xlabel('Z-score total')
        plt.savefig(directory_to_yarara+'/Selections_observations_%s_Z.jpg'%(instrument))
        
        index_kept = index_spectrum[mask_index]

        plt.figure('selection')
        plt.subplot(6,2,12)
        plt.scatter(data_extract['rjd'],Zm,color='gray')
        plt.scatter(data_extract['rjd'][mask_index],Zm[mask_index],color='k')
        plt.ylim(0.1,10)

    else:
        print(' [INFO] Sigma clipping skipped')
        index_kept = index_spectrum
    
    if not stc_table:
        if not os.path.exists(directory_to_yarara+'/ALL_OBSERVATIONS'):
            os.system('mkdir '+directory_to_yarara+'/ALL_OBSERVATIONS')
        data_extract.to_csv(directory_to_yarara+'/ALL_OBSERVATIONS/All_observations_%s_%s_DRS-%s.rdb'%(star,instrument,drs_version.replace('.','-')),sep='\t',index=False, float_format='%.6f')

    data_extract_selected = data_extract.loc[index_kept].copy()
    print(' [INFO] %.0f files pass the QC check (%.0f rejected)'%(np.sum(data_extract['drs_qc']),len(data_extract)-np.sum(data_extract['drs_qc'])))
    if check_qc:
        print(' [INFO] QC check condition triggered')
        data_extract_selected = data_extract_selected.loc[data_extract['drs_qc']]
    else:        
        print(' [INFO] QC check condition not triggered')
        
    
    print(' [INFO] %.0f spectrum selected as valid on the pool of %.0f spectra'%(len(index_kept),len(index_spectrum)))
    
    snr_sts = syc.tableXY(data_extract['rjd'].astype('float'),data_extract['spectroFluxSn50'].astype('float'))
    plt.subplot(6,2,9) ; snr_sts.null() ; snr_sts.plot(color='gray') 
    snr_sts = syc.tableXY(data_extract_selected['rjd'].astype('float'),data_extract_selected['spectroFluxSn50'].astype('float'))    
    snr_sts.null() ; snr_sts.plot(color='k') ; plt.ylabel('SNR')

    rv = syc.tableXY(data_extract['rjd'],data_extract['rv']-data_extract['model'],data_extract['rv_err'])
    plt.subplot(6,2,10)
    rv.plot(color='gray',label='all(%.0f-%.0fn)'%(len(data_extract),len(np.unique(data_extract['night']))),capsize=0)
    rv = syc.tableXY(data_extract_selected['rjd'],data_extract_selected['rv']-data_extract_selected['model'],data_extract_selected['rv_err'])
    rv.plot(color='k',label='kept(%.0f-%.0fn)'%(len(data_extract_selected),len(np.unique(data_extract_selected['night']))),capsize=0)
    iq = syf.IQ(rv.y)
    if len(data_extract_selected)>10:
        plt.ylim(np.nanpercentile(rv.y,25)-5*iq, np.nanpercentile(rv.y,75)+5*iq)
    plt.subplots_adjust(left=0.08,right=0.95,top=0.95,bottom=0.09,hspace=0.3,wspace=0.3)
    plt.legend()
    plt.savefig(directory_to_yarara+'/Selections_observations_%s.jpg'%(instrument+'_'+drs_version))
    
    # =============================================================================
    # check temporal baseline and berv span
    # =============================================================================
    
    treshold = 1
    nights = np.sort(np.unique(data_extract_selected['night']))
    nb_night = len(nights)
    nb_files = len(data_extract_selected)
    if (nb_files<treshold)&(not force_reduction):
        print(' [ERROR] Not enough days of observations for the star : %s, current value of %.0f(%.0f) is below the treshold of %.0f days'%(star,nb_files,nb_night,treshold))
    else:
        print(' [INFO] %.0f days of observations (%.0f) for the star : %s'%(nb_night,nb_files,star))
        print(' [INFO] First night : %s, Last night : %s'%(nights[0],nights[-1]))
        berv = syc.tableXY(data_extract_selected['rjd'],data_extract_selected['berv'].astype('float'))
        rv = syc.tableXY(data_extract_selected['rjd'],data_extract_selected['rv'].astype('float'),data_extract_selected['rv_err'].astype('float'))
        fwhm = syc.tableXY(data_extract_selected['rjd'],data_extract_selected['fwhm'].astype('float'),data_extract_selected['fwhm_err'].astype('float'))
        contrast = syc.tableXY(data_extract_selected['rjd'],data_extract_selected['contrast'].astype('float'),data_extract_selected['contrast_err'].astype('float'))
        rhk = syc.tableXY(data_extract_selected['rjd'],data_extract_selected['rhk'].astype('float'),data_extract_selected['rhk_err'].astype('float'))
        acti = r'$\log R\prime_{HK}$'
        
        if not np.nansum(abs(rhk.y)):
            acti = 'S-index'
            rhk = syc.tableXY(data_extract_selected['rjd'],data_extract_selected['sindex'].astype('float'),data_extract_selected['sindex_err'].astype('float'))
        
        rv.supress_nan() ; rv.not_null() 
        fwhm.supress_nan() ; fwhm.not_null() 
        contrast.supress_nan() ; contrast.not_null()
        rhk.supress_nan() ; rhk.not_null()
        
        
        rv.binning(bin_width=1)
        fwhm.binning(bin_width=1)
        contrast.binning(bin_width=1)
        rhk.binning(bin_width=1)
        
        plt.figure(figsize=(18,9))
        plt.subplot(2,2,1)
        plt.ylabel('RV [m/s]',fontsize=16)
        rv.binned.plot(capsize=0)
        plt.subplot(2,2,2)
        plt.ylabel('FWHM [km/s]',fontsize=16)
        fwhm.binned.plot(capsize=0)
        plt.subplot(2,2,3)
        plt.ylabel('Contrast [arb.unit]',fontsize=16)
        contrast.binned.plot(capsize=0)
        plt.subplot(2,2,4)
        plt.ylabel(acti,fontsize=16)
        rhk.binned.plot(capsize=0)    
        plt.subplots_adjust(left=0.06,right=0.93,top=0.93,bottom=0.08,hspace=0.3,wspace=0.3)
        plt.savefig(directory_to_yarara+'/Summary_observations_CCF_%s.pdf'%(instrument+'_'+drs_version))
        
        if len(rv.x)>5:
            berv.fit_sinus(guess=[30,365.25,0,0,0,0],report=False)
            berv_amplitude = abs(berv.params['amp'].value)
            berv_span = np.max(berv.y) - np.min(berv.y)
            rv_span = np.nanpercentile(rv.y,97.5) - np.nanpercentile(rv.y,2.5)
        else:
            berv_span = 0
            rv_span = 0
    
        if berv_span<3:
            print(' [WARNING] BERV span unsufficiently covered for the star : %s, current value of %.1f km/s is below the treshold of 3 km/s'%(star,berv_span))
        else:
            print(' [INFO] BERV span of %.1f km/s for the star : %s'%(berv_span,star))
    
        if rv_span>50:
            print(' [WARNING] RV span too large (binary?,large amplitude planet?, transit?) for the star : %s, current value of %.1f m/s'%(star,rv_span))
        


        data_extract_selected = data_extract_selected.rename(columns={'rv':'vrad',
                                                                      'rv_err':'svrad',
                                                                      'fwhm_err':'sig_fwhm',
                                                                      'contrast_err':'sig_contrast',
                                                                      'rhk_err':'sig_rhk',
                                                                      'sindex':'s_mw',
                                                                      'sindex_err':'sig_s',
                                                                      #'haindex':'ha',
                                                                      #'haindex_err':'sig_ha',
                                                                      #'naindex':'na',
                                                                      #'naindex_err':'sig_na',
                                                                      #'caindex':'ca',
                                                                      #'caindex_err':'sig_ca',
                                                                      'bispan':'bis_span',
                                                                      'bispan_err':'sig_bis_span',
                                                                      'drift_used':'drift_used'
                                                                      })
        
        kw = ['rjd', 'vrad', 'svrad', 'fwhm', 'sig_fwhm', 'bis_span', 'sig_bis_span', 'contrast', 'sig_contrast', 's_mw', 'sig_s', 
        #'ha', 'sig_ha', 'na', 'sig_na', 'ca', 'sig_ca', 
        'rhk', 'sig_rhk', 'berv','drift_used']

        data_extract_selected = data_extract_selected.reset_index(drop=True)
        data_extract_selected['drift_used'] = data_extract_selected['drift_used'].astype('float')*use_drift
        data_extract_selected = data_extract_selected[kw+list(np.setdiff1d(np.array(list(data_extract_selected.keys())),np.array(kw)))]
        
        kw_rm = []
        for i in data_extract_selected.keys():
            try:
                if sum(np.isnan(data_extract_selected[i].astype('float'))):
                    kw_rm.append(i)
                    data_extract_selected[i] = 0 #update 3.12.20
                else:
                    data_extract_selected[i] = np.round(data_extract_selected[i].astype('float'),6)
            except:
                pass
        
        #data_extract_selected = data_extract_selected.drop(columns=kw_rm) #update 3.12.20
        
        n = np.array(data_extract_selected['night'])
        f = np.array(data_extract_selected['dace_data'])
        
        f = syf.fileroot_format(f,replace_code)
        complete_fileroot = raw_directory+'/'+n+'/'+pre_ext+f+post_ext
        for number in np.arange(len(complete_fileroot)):
            if os.path.exists(complete_fileroot[number].replace(import_raw.upper(),import_raw.upper()+'_SKYSUB')):
                complete_fileroot[number] = complete_fileroot[number].replace(import_raw.upper(),import_raw.upper()+'_SKYSUB')
        
        if reduction_mode=='query':
            data_extract_selected['fileroot'] = complete_fileroot
        
        #TBD static ?

        file_exist = []
        night_saved = []
        fileroot_saved = []
        counter = 0
        #for index in tqdm(np.array(data_extract_selected.index)):
        for f,old_night,index in zip(np.array(data_extract_selected['fileroot']),np.array(data_extract_selected['night']),np.array(data_extract_selected.index)):
            #f = data_extract_selected.loc[index,'fileroot']
            #counter+=1 ; print(counter)
            if os.path.exists(f):
                file_exist.append(True)
                night_saved.append(old_night)
                fileroot_saved.append(f)
            else:
                if (instrument[0]=='E'): #for espresso copy the data on the machine
                    if not os.path.exists(raw_directory+'/'+old_night+'/'):
                        os.system('mkdir '+raw_directory+'/'+old_night+'/')
                    error = os.system('scp espresso_drs@espressodrs:/data/ESPRESSODRS/DRS-3.3.1/reduced/'+old_night+'/'+f.split('/')[-1]+' '+raw_directory+'/'+old_night+'/')
                    if not error:
                        print('File %s copied'%(f.split('/')[-1]))
                        fileroot_saved.append(f)
                        file_exist.append(True)
                        night_saved.append(old_night)
                    else:
                        file_exist.append(False) 
                        night_saved.append(old_night)
                        fileroot_saved.append(f)       
                                                
                else: # for solar observations
                    # old_night = data_extract_selected.loc[index,'night']
                    new_night = str(pd.to_datetime(old_night)+pd.Timedelta(24*3600*1e9))[0:10]
                    f2 = f.replace(old_night,new_night)
                    if os.path.exists(f2):
                        file_exist.append(True)
                        night_saved.append(new_night)
                        fileroot_saved.append(f2)
                    else:
                        file_exist.append(False) 
                        night_saved.append(old_night)
                        fileroot_saved.append(f)
                        #print(old_night,f)

        file_exist = np.array(file_exist)                    
        night_saved = np.array(night_saved)
        fileroot_saved = np.array(fileroot_saved)

        data_extract_selected['fileroot'] = fileroot_saved
        data_extract_selected['night'] = night_saved
        file_missing = np.array(data_extract_selected['fileroot'])[np.array(~file_exist)]
        
        print(' [INFO] %.0f file(s) not found on the pool of %.0f files'%(sum(~file_exist),len(file_exist)))
        if len(file_missing)>0:
            np.savetxt(directory_to_yarara+'/Files_not_founded.txt',file_missing,fmt='%s') 
            print(' [INFO] file(s) not found saved in %s'%(directory_to_yarara+'/Files_not_founded_%s.txt'%(instrument)))
        data_extract_selected = data_extract_selected.loc[file_exist].reset_index(drop=True)
        print(' [INFO] %.0f file(s) can be reduced in the pipeline'%(len(data_extract_selected)))
        
        data_extract_selected = data_extract_selected.drop(columns=['dace_data'])
        
        fileroots = np.array(data_extract_selected['fileroot'])

        db = data_extract_selected.copy()

        data_extract_selected.loc[-1] = data_extract_selected.loc[0].copy()
        
        for i in data_extract_selected.keys():
            data_extract_selected.loc[-1,i] = '-'*len(i)
            
        data_extract_selected.index = data_extract_selected.index + 1
        
        data_extract_selected = data_extract_selected.sort_index()
        
        data_extract_selected.to_csv(directory_to_yarara+'/%s_%s_DRS-%s.rdb'%(star,instrument,drs_version.replace('.','-')),sep='\t',index=False, float_format='%.6f')
        print(' [INFO] file saved %s'%(directory_to_yarara+'/%s_%s_DRS-%s.rdb'%(star,instrument,drs_version.replace('.','-'))))
        db.loc[np.abs(db['vrad'])>400000,'vrad'] = 0.0
        db['mjd'] = db['rjd']-0.5
        rv_sys = np.median(db['vrad'].astype('float')-db['model'].astype('float'))
        db['model'] = db['model'] + rv_sys + db['drift_used'] #add drift used for CORALIE
        db['model'] = np.round(db['model']/1000,6) #0.1 cm/s
        db['comment'] = ''
        db['already_processed'] = 0
        db['lamp_offset'] = 0

        if len(previous_table):
            frt1 = np.array(db['fileroot'])
            frt2 = np.array(previous_table['fileroot'])
            mask = np.in1d(frt1,frt2)
            db = pd.concat([previous_table,db[~mask]])
            db = db.sort_values(by='rjd').reset_index(drop=True)
            print('\n [INFO] Old DACE table found. Number of new observations = %.0f \n'%(sum(~mask)))

        print(' [INFO] Checking spectra already processed...')
        f1 = np.array([f.split('/')[-1][0:-5] for f in np.array(db['fileroot'])])
        f1 = np.sort(f1)
        f2 = []
        files_detected = glob.glob(root+'/Yarara/'+old_star+'/data/s1d/%s/WORKSPACE/*RASSINE*.p'%(instrument+'_'+drs_version.split('-')[0]))
        if len(files_detected):
            for f in np.array(files_detected):
                f2.append(pd.read_pickle(f)['parameters']['arcfiles'])
            f2 = np.hstack(f2)
            f2 = np.array([f.split('/')[-1][0:-2] for f in f2])
            f2 = np.sort(f2)
            db['already_processed'] = np.in1d(f1,f2).astype('int')
        print(' [INFO] %.0f new spectra unprocessed on the %.0f \n'%(np.sum(1-db['already_processed']),len(db)))

        db.to_csv(directory_to_yarara+'/%s/DACE_TABLE/Dace_extracted_table.csv'%(instrument+'_'+drs_version.split('-')[0]))

        print(' [INFO] file saved %s'%(directory_to_yarara+'/%s/DACE_TABLE/Dace_extracted_table.csv'%(instrument+'_'+drs_version.split('-')[0])))

        #Proper motion trend removed

        star_info = syf.touch_pickle(root+'/Python/database/SIMBAD/table_stars.p')
        if star in star_info.keys():
            pma = star_info[star]['Pma']['fixed']
            pmd = star_info[star]['Pmd']['fixed']
            dist = star_info[star]['Dist_pc']['fixed']
            if dist != dist: # in case of nan in simbad
                dist = 0 

            distance_m = dist*3.08567758e16
            mu_radps = np.sqrt(pma**2+pmd**2)*2*np.pi/(360.0*1000.0*3600.0*86400.0*365.25)
            acc_sec = distance_m*86400.0*mu_radps**2 # rv secular drift in m/s per days
            rv_sec = (np.array(db['rjd']) -55000)*acc_sec
            rv_sec -= np.nanmean(rv_sec)
        else:
            rv_sec = 0*np.array(db['rjd'])

        nb_keplerian = 0
        nb_binary = 0
        nb_candidates = 0
        table_keplerian = syf.touch_pickle(root+'/Python/database/KEPLERIAN/table_keplerians.p')
        if star in table_keplerian.keys():
            table_candidates = table_keplerian[star].loc[table_keplerian[star]['status']=='C']
            table_keplerian = table_keplerian[star].loc[table_keplerian[star]['status']=='P']

            if len(table_keplerian):
                print(' [INFO] Keplerians found!')
                baseline = np.max(jdb_dace) - np.min(jdb_dace)
                jdb_dace = np.array(db['rjd'])    
                vector = syc.tableXY(jdb_dace,0*jdb_dace,0*jdb_dace)
                vector = vector.baseline_oversampled(oversampling=1000)
                vector.evaluate_keplerian(table_keplerian)
                model_plot = vector.keplerian.y
                nb_keplerian = len(table_keplerian)
                pmax = np.nanmax(table_keplerian['p'].astype('float'))
                if pmax>baseline:
                    print(' [INFO] Long trend model:\n')
                    print(model_trend)
                    nb_binary=1
                    if np.max(model_trend['p'].astype('float'))>4000:
                        long_epochs = np.linspace(47892,66154,1000) #1990 to 2040
                    else:
                        long_epochs = np.linspace(53371,60676,1000) #2005 to 2025
                    vector2 = syc.tableXY(long_epochs,0*long_epochs,0*long_epochs)
                    vector2.evaluate_keplerian(model_trend)

            if len(table_candidates):
                print(' [INFO] Candidates found!')
                jdb_dace = np.array(db['rjd'])    
                vectorc = syc.tableXY(jdb_dace,0*jdb_dace,0*jdb_dace)
                vectorc = vectorc.baseline_oversampled(oversampling=1000)
                vectorc.evaluate_keplerian(table_candidates)
                model_plot = vectorc.keplerian.y
                nb_candidates = len(table_candidates)

        mask_ccf = np.array(db['mask']==ccf_mask)
        db = db.loc[mask_ccf]
        rv_sec = rv_sec[mask_ccf]

        plt.figure()
        plt.axes([0.17,0.35,0.8,0.57])
        plt.title('%.0f-Kep & %.0f-Cand'%(nb_keplerian,nb_candidates))
        sts = syc.tableXY(
            np.array(db['rjd'].astype('float')),
            np.array(db['vrad'].astype('float'))-rv_sec,
            np.array(db['svrad'].astype('float')))
        
        sts.plot(markersize=3,capsize=0,label=r'$RV_{sys}$=%.2f km/s'%(rv_sys/1000),zorder=10)
        plt.scatter(db['rjd'].astype('float'),db['model'].astype('float')*1000-db['drift_used'],color='r',s=5,zorder=20)
        #plt.plot(jdb_dace,rv_sec+rv_sys,color='g',zorder=20)
        if nb_keplerian:
            plt.plot(vector.keplerian.x,vector.keplerian.y+rv_sys,color='r',lw=1,zorder=1,alpha=0.9)
        if nb_candidates:
            plt.plot(vectorc.keplerian.x,vectorc.keplerian.y+rv_sys,color='b',ls='-',lw=1,alpha=0.6,zorder=2)
        plt.ylabel('RV [m/s]')
        plt.tick_params(labelbottom=False)

        if nb_binary:
            sts2 = sts.copy()
            slope = np.sign(np.median(np.diff(vector.keplerian.y)))
            plt.axes([0.75-0.56*int(slope>0),0.7,0.2,0.2]) # left or right side depending on slope
            plt.axhline(y=rv_sys,label=r'$RV_{sys}$=%.2f km/s'%(rv_sys/1000),color='k',ls='-.')
            plt.plot(vector2.keplerian.x,vector2.keplerian.y+rv_sys,color='r')        
            ax_plot = plt.gca() ; ylim = ax_plot.get_ylim()
            sts2.y[sts2.y>ylim[1]] = ylim[1]
            sts2.y[sts2.y<ylim[0]] = ylim[0]
            sts2.plot(markersize=3,capsize=0)
            plt.ylim(ylim)
            plt.legend(fontsize=8)
            plt.tick_params(labelbottom=False,bottom=False,labelleft=False,left=False)
        else:
            plt.legend(fontsize=8)

        plt.axes([0.17,0.15,0.8,0.2])
        plt.axhline(y=0,color='r',ls='-',alpha=0.7,lw=1)
        plt.axhspan(ymin=-np.nanmedian(sts.yerr),ymax=np.nanmedian(sts.yerr),alpha=0.2,color='r')

        sts.y -= np.array(db['model'].astype('float')*1000-db['drift_used'])
        sts.plot(markersize=3,capsize=0,label='rms = %.2f m/s'%(np.nanstd(sts.y)))
        if nb_candidates:
            plt.plot(vectorc.keplerian.x,vectorc.keplerian.y,color='b',ls='-',lw=1,alpha=0.6,zorder=2)
        plt.ylabel('Residuals [m/s]')
        plt.xlabel('Jdb - 2,400,000 [days]')
        plt.legend(fontsize=8)

        plt.savefig(directory_to_yarara+'/RV_model_%s.pdf'%(instrument+'_'+drs_version.split('-')[0]))



    plt.close('all')
else:
    print(' No data found for %s with %s instrument'%(star,instrument+'_'+drs_version.split('-')[0]))


####OLD YARARA METHOD DISPLACED HERE
# myr.extract_table_dace(star, instrument=[instrument], update_table=False, auto_trend=True, degree_max=None, m=m_clipping, prefit_planet=prefit_planet, drs_version=drs_version, check_qc=check_qc)

