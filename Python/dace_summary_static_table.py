

import getopt
import glob as glob
import os
import sys

import matplotlib.pylab as plt
import numpy as np
import pandas as pd
from colorama import Fore
from dace_query.spectroscopy import Spectroscopy

if len(sys.argv)>1:
    optlist,args =  getopt.getopt(sys.argv[1:],'i:')
    for j in optlist:
        if j[0] == '-i':
            ins = j[1]

for query in [
    [['HARPN'],['HARPN'],['3.0.1']],
    [['HARPS03'],['HARPS'],['3.5']],
    [['HARPS03'],['HARPS'],['3.2.5']],
    [['HARPS15'],['HARPS'],['3.5']],
    [['HARPS15'],['HARPS'],['3.2.5']],
    [['ESPRESSO18'],['HR11','HR21'],['3.3.1']],
    [['ESPRESSO19'],['HR11','HR21'],['3.3.1']],
    [['CORALIE14'],['CORALIE'],['3.8']],
    [['CORALIE07'],['CORALIE'],['3.4']],
]:
    out = []
    banned_names = [] 
    warning = 0
    for name in ["HD10","HD11","HD12","HD13","HD14","HD15","HD16","HD17","HD18","HD1","HD2","HD9","HD8","HD7","HD6","HD5","HD4","HD3","HD0","HD","HIP","TOI","BD","CD","K2","K0","MASC","TIC","KELT","KP","KOI","WASP","GJ","EP","Gl","HR","YO","AT","NGC","OC","M",""]:
        new_banned_names = []
        for j in range(5):
            spectroscopy_data = pd.DataFrame(Spectroscopy.query_database(
                filters={"ins_name":{"contains":query[0]},
                        "obj_id_catname":{"contains":[name],"notContains":banned_names+new_banned_names}, 
                        "ins_mode":{"contains":query[1]},
                        "ins_drs_version":{"contains":query[2]}
                        },
                        sort={}, limit=10000))

            if len(spectroscopy_data):
                sub = spectroscopy_data[['obj_id_catname','date_night','obj_date_bjd','ins_drs_version','ins_mode','obj_id_daceid']]
                print(sub)
                sub['id'] = sub['obj_id_catname']+'!'+sub['ins_drs_version']
                tab = sub['id'].value_counts()
                stars = tab.index.tolist()
                output = pd.DataFrame(np.array([stars,np.array(tab)]).T,columns=['star','nb_spec'])
                nb_night = np.array([len(np.unique(sub.loc[sub['id']==s,'date_night'])) for s in output['star']])
                output['nb_night'] = nb_night
                output = output.sort_values(by='nb_night',ascending=False)
                timespan = np.array([np.max(sub.loc[sub['id']==s,'obj_date_bjd']) - np.min(sub.loc[sub['id']==s,'obj_date_bjd']) for s in output['star']])
                timespan = timespan/365.25
                output['timespan'] = timespan
                output['drs_version'] = np.array([s.split('!')[-1] for s in output['star']])
                output['star'] = np.array([s.split('!')[0] for s in output['star']])
                output['dace_id'] = np.array([np.unique(sub.loc[sub['obj_id_catname']==s,'obj_id_daceid'].values)[0] for s in np.array(output['star'])])

                output = output.reset_index(drop=True)
                output['nb_spec'] = output['nb_spec'].astype('int')
                output['nb_night'] = output['nb_night'].astype('int')
                output['ins'] = query[0][0]

                out.append(output)
                if len(sub)==10000:
                    new_banned_names = new_banned_names+list(np.unique(output.sort_values(by='nb_spec',ascending=False)[0:20]['star']))
                    print(new_banned_names)
                    if j==4:
                        print(Fore.YELLOW + ' [WARNING] Stars are perhaps still missing!' + Fore.RESET)
                        warning = 1
                else:
                    break
            else:
                break
        banned_names = banned_names+[name]
        print(banned_names)
    if warning:
        print(Fore.RED + ' [WARNING] Stars are perhaps still missing with %s!'%(query[0]) + Fore.RESET)
    else:
        print(Fore.GREEN + ' [OKAY] Stars all obtained with %s!'%(query[0]) + Fore.RESET)

    out = pd.concat(out).sort_values(by='nb_night',ascending=False).reset_index(drop=True)
    out.to_csv('/srv/scratch/cretigni/Yarara/database/SUMMARY/DACE_summary_%s_%s.csv'%(query[0][0],query[2][0]))



if False:
    files = glob.glob('/Users/cretignier/Documents/Python/DACE_summary_*.csv')    
    merged = []
    for f in files:
        a = pd.read_csv(f,index_col=0)
        if len(merged):
            merged = pd.concat([a,merged],axis=0)
        else:
            merged = a.copy()
    a = merged.copy()

    a['yarara_name'] = ''
    a['dace_name'] = ''

    search = np.unique(a.loc[a['dace_name']=='','dace_id'])
    for ids in tqdm(search):
        all_names = np.unique(merged.loc[merged['dace_id']==ids,'star'])
        HD_name = myf.string_contained_in(all_names,'HD')[-1]
        if len(HD_name):
            HD_name = HD_name[np.argmin([len(b) for b in HD_name])]
            HD_name = HD_name.replace('HD-','HD')
            HD_name = HD_name.replace('HD0','HD')
            HD_name = HD_name.replace('HD00','HD')
            a.loc[a['dace_id']==ids,'yarara_name'] = HD_name
            a.loc[a['dace_id']==ids,'dace_name'] = '!'.join(all_names)
        else:
            for name_kw in ["HIP","CD-","BD-","TOI-","toi-","WASP-","Wasp-","wasp-","HAT","GJ","Gl","TIC","TYC"]:
                HD_name = myf.string_contained_in(all_names,name_kw)[-1]
                if len(HD_name):
                    break
            if len(HD_name):
                HD_name = HD_name[0].upper()
                a.loc[a['dace_id']==ids,'yarara_name'] = HD_name
                a.loc[a['dace_id']==ids,'dace_name'] = '!'.join(all_names)
            else:
                pass

    a.to_csv('/Users/cretignier/Documents/Python/All_DACE_summary.csv')

    for ins in np.unique(a['ins']):
        search = np.array(a.loc[(a['dace_name']=='')&(a['ins']==ins),['dace_id','star']])
        nb = len(search)//250+1
        print(' [INFO] %.0f stars to search %s'%(len(search),ins))
        for ids in np.array_split(search,nb):
            print(ids[:,1])
            count = 0
            names = myf.simbad_get_main_names(ids[:,1])
            names['Gaia DR3'] = np.nan
            for i in range(len(names)):
                name = np.array(names.loc[i])
                name = name[name==name]
                if len(name):
                    name = name[0]
                    count+=1
                    print(ids[i][1],name)
                else:
                    name = ids[i][1]
                a.loc[a['dace_id']==ids[i][0],'yarara_name'] = name
                a.loc[a['dace_id']==ids[i][0],'yarara_name'] = name
                all_names = np.unique(a.loc[a['dace_id']==ids[i][0],'star'])
                a.loc[a['dace_id']==ids[i][0],'dace_name'] = '!'.join(all_names)

            print('[INFO] %.0f stars found on %.0f'%(count,len(names)))

    a.to_csv('/Users/cretignier/Documents/Python/All_DACE_summary.csv')

        



