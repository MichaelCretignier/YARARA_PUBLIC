#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 18 09:55:36 2020

@author: cretignier
"""

#########

import getopt
import glob as glob
import os
import sys

import matplotlib.cm as cmx
import matplotlib.colors as mplcolors
import matplotlib.pylab as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import my_classes as myc
import my_functions as myf
import my_variables as myv

cwd = os.getcwd()
root = '/'.join(cwd.split('/')[:-1])

#os.system('run trigger_yarara_harpn.py -s HD144579 -b 1000')

animation = 0

if len(sys.argv)>1:
    optlist,args =  getopt.getopt(sys.argv[1:],'s:t:i:a:')
    for j in optlist:
        if j[0] == '-s':
            star = j[1]
        elif j[0] == '-i':
            ins = j[1]
        elif j[0] == '-a':
            animation = int(j[1])
        
def try_field(table,kw,default_flt=0,default_len=4):
    try:
        field = table[kw]
        if field==field:
            field = ['%.0f'%(field),'%.1f'%(field),'%.2f'%(field),'%.3f'%(field)][default_flt]
        else:
            pouet
    except:
        if (default_len==default_flt)|(default_flt==0):
            field = '‒'*default_len
        else:
            field = '‒.'+'‒'*default_flt
    return field


def closest_2d(p1,k1,p2,k2):

    if p1[0]==0:
        return np.arange(len(p2)).astype('int')
    else:
        x1 = np.log10(p1)/np.log10(1.5)
        x2 = np.log10(p2)/np.log10(1.5)
        y1 = k1 ; y2 = k2
        
        vec1 = np.array([a*(1+0j)+b*(1+0j) for a,b in zip(x1,y1)])
        vec2 = np.array([a*(1+0j)+b*(1+0j) for a,b in zip(x2,y2)])

        dv = abs(vec1-vec2[:,np.newaxis])*100/abs(vec1)
        closest = np.argmin(dv,axis=0).astype('float')
        value = np.min(dv,axis=0)
        
        closest[value>10] = np.nan
        closest = closest[closest==closest]
        closest = np.hstack([closest,np.setdiff1d(np.arange(len(p2)),closest)])

        return np.argsort(closest).astype('int')
    
myf.touch_dir(root+'/Yarara/%s/data/s1d/%s/FILM/ID'%(star,ins))

#compute keplerian 


star_info = pd.read_pickle(root+'/Yarara/%s/data/s1d/%s/STAR_INFO/Stellar_info_%s.p'%(star,ins,star))
ccf = pd.read_csv(root+'/Yarara/%s/data/s1d/%s/STAR_INFO/CCF_RV_SYS.csv'%(star,ins),index_col=0)

random_phase = np.random.randn(20)*0.5

try:
    gaia_id = star_info['Simbad_name']['GAIA']
except:
    gaia_id = ''

texte1 = ' %s \n%s \n\n %s \n %s \n\n $RV_{sys}$ = %.2f km/s \n mV = %s (%s) ‒ %s \n\n'%(
    star_info['Simbad_name']['fixed'],
    gaia_id,
    star_info['Ra']['fixed'][:-1],
    star_info['Dec']['fixed'],
    star_info['Rv_sys']['YARARA'],
    try_field(star_info['magV'],'YARARA',default_flt=2,default_len=4),
    try_field(star_info['magV'],'fixed',default_flt=2,default_len=4),
    star_info['Sp_type']['fixed'])

texte1 = texte1 + '       %s | %s  | %s | %s  \n'%('MASS','TEFF','logg',' FEH')
texte1 = texte1 + '      ---------------------------------------\n'
for kw in list(star_info['FeH'].keys()):
    t = try_field(star_info['Teff'],kw,default_flt=0,default_len=4)
    g = try_field(star_info['Log_g'],kw,default_flt=2,default_len=4)
    f = try_field(star_info['FeH'],kw,default_flt=2,default_len=4)
    ms = try_field(star_info['Mstar'],kw,default_flt=2,default_len=4)
    if f[0]!='-':
        f = '+'+f
    if kw=='YARARA':
        texte1 = texte1 + '      ---------------------------------------\n'
    
    texte1 = texte1 + '%s : %s  | %s  | %s | %s \n'%([kw,'SIMBAD'][int(kw=='fixed')],ms,t,g,f)
    
    if kw=='YARARA':
        texte1 = texte1 + '      ---------------------------------------\n'

    if kw=='SNAKY':
        texte1 = texte1 + '      ---------------------------------------\n'

bv = star_info['BV']['YARARA']
Ts = star_info['Teff']['YARARA']
Rs = star_info['Rstar']['YARARA']
Ms = star_info['Mstar']['YARARA']

try:
    vsini = try_field(star_info['Vsini'],'SNAKY',default_flt=1,default_len=3)
except:
    vsini = try_field(star_info['Vsini'],'YARARA',default_flt=1,default_len=3)

rhk_print = try_field(star_info['RHK'],'YARARA',default_flt=2,default_len=4)
rhk_inf = try_field(star_info['RHK'],'YARARA_INF',default_flt=2,default_len=4)
rhk_sup = try_field(star_info['RHK'],'YARARA_SUP',default_flt=2,default_len=4)
Pmag = try_field(star_info['Pmag'],'FINCH_GP',default_flt=2,default_len=4)
Prot0 = try_field(star_info['Prot'],'VSINI',default_flt=1,default_len=4)
Prot1 = try_field(star_info['Prot'],'YARARA',default_flt=1,default_len=4)
Prot2 = try_field(star_info['Prot'],'YARARA_ISLAND',default_flt=1,default_len=4)
Prot3 = try_field(star_info['Prot'],'FINCH',default_flt=1,default_len=4)
SB2 = try_field(star_info['SB2'],'fixed',default_flt=0,default_len=1)

try:
    rhk = float(rhk_sup)
except:
    rhk = -5.00

texte2 = " $v\\, \\sin\\, i$ = %s km/s (%s days) \n $P_{rot}$ = %s | %s (%s) days \n $P_{mag}$ = %s years \n $R^{'}_{HK}$ = %s [%s / %s]"%(vsini, Prot0, Prot2, Prot3, Prot1, Pmag, rhk_print,rhk_inf,rhk_sup)

RV_phot = try_field(star_info['RV_rms'],'photon',default_flt=2,default_len=4)
RV_star = try_field(star_info['RV_rms'],'ARVE',default_flt=2,default_len=4)
RV_RV0 = try_field(star_info['RV_rms'],'RV0',default_flt=2,default_len=4)
RV_YV1 = try_field(star_info['RV_rms'],'YV1',default_flt=2,default_len=4)
RV_YV2 = try_field(star_info['RV_rms'],'YV2',default_flt=2,default_len=4)

try:
    rv_span = 3*float(RV_RV0)
    if rv_span<4:
        rv_span = 4
except:
    rv_span = 4

texte3 = " $RV_{\\gamma}$ = %s m/s \n $RV_{*}$ = %s m/s \n $RV_{YV0}$ = %s m/s  \n $RV_{YV1}$ res. = %s m/s \n $RV_{YV2}$ res. = %s m/s"%(RV_phot,RV_star,RV_RV0,RV_YV1,RV_YV2)

tab = pd.read_pickle(root+'/Python/Material/HZ.p')
index = myf.find_nearest(tab['Ms'],Ms)[0][0]
hz_min = tab['HZ_inf'][index]
hz_max = tab['HZ_sup'][index]

phz_min = 365*hz_min**(3/2)/Ms**(0.5)
phz_max = 365*hz_max**(3/2)/Ms**(0.5)

try:
    kep_table = pd.read_pickle(root+'/Yarara/%s/data/s1d/%s/KEPLERIAN/table_keplerians.p'%(star,ins))
    p,k,ecc = np.array(kep_table[['p','k','e']].astype('float')).T
    status = np.array(kep_table['status'])
    m = np.array([np.round(myf.AmpStar(Ms, 0, pi, ki, i=90, e=ei, code='Sun-Earth'),1) for pi,ki,ei in zip(p,k,ecc)])
    m = np.array([np.round(myf.AmpStar_exact(Mp_guess=mi, Ms=Ms, P=pi, K=ki, i=90, e=ei),1) for pi,ki,ei,mi in zip(p,k,ecc,m)])
    index = np.arange(len(p))
except:
    p = np.array([0])
    k = np.array([0])
    m = np.array([0])
    ecc = np.array([0])
    index = np.array([0])
    status = np.array([''])

try:
    kep_fit = pd.read_pickle(root+'/Yarara/%s/data/s1d/%s/KEPLERIAN/Planets_fitted_table_iter.p'%(star,ins))['yarara_empca']
    #kep_fit = pd.read_pickle(root+'/Yarara/%s/data/s1d/%s/KEPLERIAN/Planets_fitted_table_merged.p'%(star,ins))['MERGED']
    p2,k2,ecc2 = np.array(kep_fit[['p','k','e']].astype('float')).T
    m2 = np.array([np.round(myf.AmpStar(Ms, 0, pi, ki, i=90, e=ei, code='Sun-Earth'),1) for pi,ki,ei in zip(p2,k2,ecc2)])
    m2 = np.array([np.round(myf.AmpStar_exact(Mp_guess=mi, Ms=Ms, P=pi, K=ki, i=90, e=ei),1) for pi,ki,ei,mi in zip(p2,k2,ecc2,m2)])
    index2 = closest_2d(p,k,p2,k2)
    p_forbid_low = (p2*(1-ecc2)**(3/2))*0.995
    p_forbid_high = (p2*(1+ecc2)**(3/2))*1.005
    loc = np.where(m2/330000>0.01)[0]
    if len(loc):
        loc = loc[0]
        acrit, pcrit = myf.holman_stability(Ms, m2[loc]/330000, ecc2[loc], p2[loc]/365.25)
        pcrit *= 365.25
        p_forbid_high = np.insert(p_forbid_high,0,p_forbid_high[loc])
        p_forbid_low = np.insert(p_forbid_low,0,pcrit)
except:
    p2 = np.array([0])
    k2 = np.array([0])
    m2 = np.array([0])
    ecc2 = np.array([0])
    index2 = np.array([0])
    p_forbid_low = np.array([])
    p_forbid_high = np.array([])

try:
    transit_table = pd.read_pickle(root+'/Yarara/%s/data/s1d/%s/KEPLERIAN/table_transits.p'%(star,ins))
    period = np.array([i.split('-R')[0] for i in list(transit_table.keys())]).astype('float')
    r = np.array([i.split('-R')[-1] for i in list(transit_table.keys())]).astype('float')
except:
    r = np.array([0])
    period = np.array([0])

wien = 2898/Ts*1000
cNorm2  = mplcolors.Normalize(vmin=120, vmax=730)
scalarMap2 = cmx.ScalarMappable(norm=cNorm2, cmap='jet') 
color = scalarMap2.to_rgba(wien)
color = [int(255*c) for c in color]

backgrounds = plt.imread(root+'/Python/Images/star_background_long2.jpg')
xoffset = 1165

def zero(alpha=0):
    image = np.zeros((np.shape(backgrounds)[0],np.shape(backgrounds)[1],4),dtype=np.uint8)
    image[:,:,3] = alpha
    return Image.fromarray(image)

length = np.shape(backgrounds)[1]
height = np.shape(backgrounds)[0]
trend = np.exp(-(0.5*length-abs(np.arange(length)-0.5*length))/length*4)[::-1]-0.2
trend[trend>1] = 1 ; trend[trend<0] = 0

table_black = np.array(zero())
table_black[:,:,3] = (255*trend*np.ones(height)[:,np.newaxis]).astype('int')

#logo = Image.open(root+'/Python/Images/yarara_logo.png')
#logo = logo.resize((int(np.shape(logo)[1]*0.25),int(np.shape(logo)[0]*0.25)))
#im_logo = zero()
#im_logo.paste(logo,(1500,0))

sun_white = Image.open(root+'/Python/Images/Sun_surface_alpha.png')
if rhk<=-4.95:
    sun_activity = Image.open(root+'/Python/Images/Sun_surface_alpha_null_activity.png')
elif rhk<-4.85:
    sun_activity = Image.open(root+'/Python/Images/Sun_surface_alpha_low_activity.png')
elif rhk<-4.65:
    sun_activity = Image.open(root+'/Python/Images/Sun_surface_alpha_med_activity.png')
else:
    sun_activity = Image.open(root+'/Python/Images/Sun_surface_alpha_high_activity.png')

sun_activity = np.array(sun_activity)
sun_activity[:,:,1] = (sun_activity[:,:,0].astype('float')*color[1]/255).astype('int')
sun_activity[:,:,2] = (sun_activity[:,:,0].astype('float')*color[2]/255).astype('int')
sun_activity[:,:,0] = (sun_activity[:,:,0].astype('float')*color[0]/255).astype('int')
sun_activity = Image.fromarray(sun_activity, mode="RGBA")

sun_reverse = np.array(Image.open(root+'/Python/Images/Sun_surface_alpha_reverse.png'))
sun_reverse[:,:,1] = (sun_reverse[:,:,0].astype('float')*color[1]/255).astype('int')
sun_reverse[:,:,2] = (sun_reverse[:,:,0].astype('float')*color[2]/255).astype('int')
sun_reverse[:,:,0] = (sun_reverse[:,:,0].astype('float')*color[0]/255).astype('int')
sun_reverse = Image.fromarray(sun_reverse, mode="RGBA")

sun = np.array(Image.open(root+'/Python/Images/Sun_surface_alpha.png'))
sun[:,:,1] = (sun[:,:,0].astype('float')*color[1]/255).astype('int')
sun[:,:,2] = (sun[:,:,0].astype('float')*color[2]/255).astype('int')
sun[:,:,0] = (sun[:,:,0].astype('float')*color[0]/255).astype('int')
sun = Image.fromarray(sun, mode="RGBA")

X,Y = np.meshgrid(np.arange(np.shape(sun)[0]),np.arange(np.shape(sun)[1]))
X = X - np.shape(sun)[0]/2
Y = Y - np.shape(sun)[1]/2
R = np.sqrt(X**2+Y**2)/900
mu = np.sqrt(1-R**2)
mu[mu!=mu] = 0

wave=wien*10
a = 1.1690 + 0.5325*bv - 0.1152*bv**2 - 0.9019*(wave/5000) - 0.0772*bv*(wave/5000) + 0.2243*(wave/5000)**2

clv = np.array(Image.open(root+'/Python/Images/Sun_surface_alpha.png'))
clv[:,:,0] = 0 ; clv[:,:,1] = 0 ; clv[:,:,2] = 0 ; clv[:,:,3] = 0
clv[:, :, 3][mu>0.0] = 255  
clv[:,:,3] = clv[:,:,3]*(a*(1-mu))
clv = Image.fromarray(clv, mode="RGBA")

colors = np.array(Image.open(root+'/Python/Images/Sun_surface_alpha.png'))
colors[:,:,0] = color[0] ; colors[:,:,1] = color[1] ; colors[:,:,2] = color[2]
colors[:, :, 3][R<1] = 125 ; colors[:, :, 3][R>1] = 0
colors = Image.fromarray(colors, mode="RGBA")

factor = np.min([1,Ts/10000])

glow = np.array(Image.open(root+'/Python/Images/star_glow.png'))
glow[:,:,1] = (glow[:,:,0].astype('float')*color[1]/255).astype('int')
glow[:,:,2] = (glow[:,:,0].astype('float')*color[2]/255).astype('int')
glow[:,:,0] = (glow[:,:,0].astype('float')*color[0]/255).astype('int')
glow[:,:,0] = (glow[:,:,0].astype('float')*color[0]/255).astype('int')
glow = Image.fromarray(glow, mode="RGBA")

glow2 = np.array(Image.open(root+'/Python/Images/star_glow.png'))
glow2[:,:,1] = (glow2[:,:,0].astype('float')*color[1]/255).astype('int')
glow2[:,:,2] = (glow2[:,:,0].astype('float')*color[2]/255).astype('int')
glow2[:,:,0] = (glow2[:,:,0].astype('float')*color[0]/255).astype('int')
glow2[:,:,0] = (glow2[:,:,0].astype('float')*color[0]/255).astype('int')
glow2[:,:,3] = (glow2[:,:,3].astype('float')*factor).astype('int')
glow2 = Image.fromarray(glow2, mode="RGBA")

x0 = 850

size = int(1068*Rs)
sun_white = sun_white.resize((size,size))
sun_reverse = sun_reverse.resize((size,size))
sun_activity = sun_activity.resize((size,size))
sun = sun.resize((size,size))
clv = clv.resize((size,size))
colors = colors.resize((size,size))
glow2 = glow2.resize((size*2,size*2))
glow = glow.resize((200,200))
im_clv = zero()
im_clv.paste(clv,(int(800-500*Rs)+xoffset,int(800-500*Rs)))
im_activity = zero()
im_activity.paste(sun_activity,(int(800-500*Rs)+xoffset,int(800-500*Rs)))
im_color = zero()
im_color.paste(colors,(int(800-500*Rs)+xoffset,int(800-500*Rs)))
im_glow = zero()
im_glow.paste(glow,(x0-100,800-100-400))
im_glow.paste(glow,(x0-100,800-100+400))
im_glow2 = zero(alpha=0)
im_glow2.paste(glow2,(int(800-500*Rs*2)+xoffset,int(800-500*Rs*2)))

color_liste = {
    'HARPS03':'C0',
    'HARPS15':'C1',
    'ESPRESSO18':'C2',
    'HARPN':'C3',
    'ESPRESSO19':'C4',
    'CORALIE14':'C5',
    'CORALIE98':'C6',
    'CORALIE07':'C7',
    'Xlum':'C8',
    'Sidx':'C9',
    'HIRES-1':'gold',
    'HIRES-2':'pink',
    'HKP-1':'cyan',
    'HKP-2':'limegreen',
    'SOPHIE':'coral',
    'NEID':'tan',
    'DUST':'k'}

def draw_star(angle,alpha=0.0):
    im_star = zero()

    im_star.paste(sun,(int(800-500*Rs)+xoffset,int(800-500*Rs)))
    im_star = np.array(im_star)
    plt.imshow(im_star,aspect='auto')

    im_star = zero()
    rot = sun_white.rotate(angle)
    im_star.paste(rot,(int(800-500*Rs)+xoffset,int(800-500*Rs)))
    im_star = np.array(im_star)
    im_star[:,:,3] = (im_star[:,:,3]*alpha).astype('int')
    plt.imshow(im_star,aspect='auto')

def draw_star2(angle,alpha=0.0):
    im_star = zero()

    im_star.paste(sun,(int(800-500*Rs)+xoffset,int(800-500*Rs)))
    im_star = np.array(im_star)
    plt.imshow(im_star,aspect='auto')

    im_star = zero()
    im_star.paste(sun_reverse,(int(800-500*Rs)+xoffset,int(800-500*Rs)))
    im_star = np.array(im_star)
    im_star[:,:,3] = (im_star[:,:,3]*alpha).astype('int')
    plt.imshow(im_star,aspect='auto')

#FINAL PLOT

Hmin = np.log10(phz_min)*200
Hmax = np.log10(phz_max)*200

hmax = myc.tableXY(Hmax*np.cos(np.linspace(0,np.pi,100)),np.sin(np.pi/6)*Hmax*np.sin(np.linspace(0,np.pi,100)))
hmin = myc.tableXY(Hmin*np.cos(np.linspace(0,np.pi,100)),np.sin(np.pi/6)*Hmin*np.sin(np.linspace(0,np.pi,100)))
hmin.interpolate(new_grid=hmax.x,fill_value=0,method='linear',replace=True)

if animation:
    time = np.linspace(0,1,300)[::1]
else:
    time = np.array([0])

for product in ['s1d']:
    print('\n [INFO] Checking %s products...'%(product))
    files_yv0 = glob.glob(root+'/Yarara/%s/data/'%(star)+product+'/*/KEPLERIAN/RV_YV0.csv')
    print('\n [INFO] YV0 reduction:')
    for offset,f in enumerate(files_yv0):
        instrument = f.split('/'+product+'/')[1].split('/')[0]
        print(' [INFO] Instrument %s found for YV0'%(instrument))

    files_yv1 = glob.glob(root+'/Yarara/%s/data/'%(star)+product+'/*/KEPLERIAN/RV_YV1.csv')
    print('\n [INFO] YV1 reduction:')
    for offset,f in enumerate(files_yv1):
        instrument = f.split('/'+product+'/')[1].split('/')[0]
        print(' [INFO] Instrument %s found for YV1'%(instrument))

    files_yv2 = glob.glob(root+'/Yarara/%s/data/'%(star)+product+'/*/KEPLERIAN/RV_YV2.csv')
    print('\n [INFO] YV2 reduction:')
    for offset,f in enumerate(files_yv2):
        instrument = f.split('/'+product+'/')[1].split('/')[0]
        print(' [INFO] Instrument %s found for YV2'%(instrument))

number=-1
for t in tqdm(time):
    number+=1
    plt.close('ID')
    plt.figure('ID',figsize=(372/241*9,9))
    plt.axes([0,0,1,1])
    plt.text(2010,150,'YARARA ID card:\n%s%s'%(star,['',' (SB2!)'][int(SB2)]),color='white',ha='center',fontsize=16)
    plt.imshow(backgrounds)
    plt.imshow(im_glow)
    
    plt.text(70,400+350,' INPUT',color='white',ha='left',va='center',fontsize=14)
    plt.text(70,1200+350,' OUTPUT',color='white',ha='left',va='center',fontsize=14)

    plt.fill_between(hmax.x+x0,hmin.y+800-400,hmax.y+800-400,alpha=0.2,color='g')
    plt.fill_between(hmax.x+x0,-hmax.y+800-400,-hmin.y+800-400,alpha=0.2,color='g')

    plt.plot(-np.log10([1,10,100,1000,10000])*200+x0,[800-400]*5,marker='|',ls='-',color='white',alpha=0.3)
    plt.plot(-np.log10([1,10,100,1000,10000])*200+x0,[800+400]*5,marker='|',ls='-',color='white',alpha=0.3)

    #prefit
    counter = 0
    for mi,pi,ei,sti in zip(m,p,ecc,status):
        if pi!=0:
            idx = index[counter]
            idp = np.where(np.sort(p)==pi)[0][0]
            color = 'C%.0f'%(idx)

            pim = pi*(1-ei)**(3/2)
            pip = pi*(1+ei)**(3/2)

            am = np.log10(pim)*200
            ap = np.log10(pip)*200
            
            a_earth = np.log10(365.25)*200

            foyer = (ap-am)*0.5
            a = (ap+am)*0.5
            b = a*np.sqrt(1-0*ei**2) #not use ei such that curve do not cross each other

            idpi = idp*(0.25*np.pi/8*8)/len(p) + 9.5*np.pi/8
            pi_text = ['%.0f d'%(pi),'%.1f yr'%(pi/365.25)][int(pi>1000)]
            plt.text(a*np.cos(idpi)+x0+foyer,np.sin(np.pi/6)*b*np.sin(idpi)+800-400,pi_text,color='white',ha='right')
            phi = np.linspace(0,2*np.pi,100)
            if mi>2000:
                phase = 6
                si = 200   
                color='white'
                phi = np.linspace(0,2*np.pi,100)[30:-30]
                mi = mi/332946  
                mprint= '%.2f'%(np.round(mi,2))           
            elif mi>50:
                phase = 17
                si = 200
                mi = mi/318       
                mprint= '%.1f'%(np.round(mi,1))  
            elif mi>10:
                phase = 14
                si = 80
                mi = mi/17       
                mprint= '%.1f'%(np.round(mi,1))  
            else:
                phase = 12
                si = 20
                mprint= '%.0f'%(np.round(mi,0))      

            #plt.plot(a_earth*np.cos(phi)+x0,np.sin(np.pi/6)*a_earth*np.sin(phi)+800-400,color='g',lw=1.5)
            plt.plot(a*np.cos(phi)+x0+foyer,np.sin(np.pi/6)*b*np.sin(phi)+800-400,color='black',lw=2)
            if sti=='P':
                plt.plot(a*np.cos(phi)+x0+foyer,np.sin(np.pi/6)*b*np.sin(phi)+800-400,color='white',lw=1,ls='-',alpha=0.7)            
            else:
                plt.plot(a*np.cos(phi)+x0+foyer,np.sin(np.pi/6)*b*np.sin(phi)+800-400,color='white',lw=1,ls=':',alpha=0.7)
            
            if mi<2000:
                phase += random_phase[idx]

            phase += 16*t*(10/pi)

            xp = a*np.cos(phase*np.pi/8)+x0+foyer
            yp = np.sin(np.pi/6)*b*np.sin(phase*np.pi/8)+800-400
            xs = (a+si*0.07)*np.cos(phase*np.pi/8)+x0+foyer
            ys = np.sin(np.pi/6)*(b+si*0.07)*np.sin(phase*np.pi/8)+800-400
            
            if color!='white':
                plt.scatter([xs],[ys],marker='o',s=si,zorder=100+[-1,1][(phase%16)<8],color='k',alpha=1.0)
            plt.scatter([xp],[yp],marker='o',s=si,zorder=100,color=color,ec='white')
            plt.text(xp,yp-20,mprint,va='bottom',color='white',ha='center',zorder=101)
            counter+=1

    #yarara system

    plt.fill_between(hmax.x+x0,hmin.y+800+400,hmax.y+800+400,alpha=0.2,color='g')
    plt.fill_between(hmax.x+x0,-hmax.y+800+400,-hmin.y+800+400,alpha=0.2,color='g')

    counter = 0
    for mi,pi,ei in zip(m2,p2,ecc2):
        if pi!=0:
            new_signal = np.product((abs(pi-p)*100/pi)>10)
            idx = index2[counter]
            idp = np.where(np.sort(p2)==pi)[0][0]
            color = 'C%.0f'%(idx)

            pim = pi*(1-ei)**(3/2)
            pip = pi*(1+ei)**(3/2)

            am = np.log10(pim)*200
            ap = np.log10(pip)*200
            
            foyer = (ap-am)*0.5
            a = (ap+am)*0.5
            b = a*np.sqrt(1-0*ei**2) #not use ei such that curve do not cross each other

            idpi = idp*(0.25*np.pi/8*8)/len(p) + 9.5*np.pi/8
            pi_text = ['%.0f d'%(pi),'%.1f yr'%(pi/365.25)][int(pi>1000)]

            plt.text(a*np.cos(idpi)+x0+foyer,np.sin(np.pi/6)*b*np.sin(idpi)+800+400,pi_text,color='white',ha='right')
            phi = np.linspace(0,2*np.pi,100)
            if mi>2000:
                phase = 6
                si = 200       
                color='white'  
                phi = np.linspace(0,2*np.pi,100)[30:-30]
                mi = mi/332946 
                mprint= '%.2f'%(np.round(mi,2))      
            elif mi>50:
                phase = 17
                si = 200
                mi = mi/318       
                mprint= '%.1f'%(np.round(mi,1))      
            elif mi>10:
                phase = 14
                si = 80
                mi = mi/17       
                mprint= '%.1f'%(np.round(mi,1))      
            else:
                phase = 12
                si = 20
                mprint= '%.0f'%(np.round(mi,0))      

            #plt.plot(a_earth*np.cos(phi)+x0,np.sin(np.pi/6)*a_earth*np.sin(phi)+800+400,color='g',lw=1.5)
            plt.plot(a*np.cos(phi)+x0+foyer,np.sin(np.pi/6)*b*np.sin(phi)+800+400,color='black',lw=2)
            plt.plot(a*np.cos(phi)+x0+foyer,np.sin(np.pi/6)*b*np.sin(phi)+800+400,color='white',lw=1,ls=[':','-.'][new_signal],alpha=[0.7,0.85][new_signal])

            if mi<2000:
                phase += random_phase[idx]

            phase += 16*t*(10/pi)

            xp = a*np.cos(phase*np.pi/8)+x0+foyer
            yp = np.sin(np.pi/6)*b*np.sin(phase*np.pi/8)+800+400
            xs = (a+si*0.07)*np.cos(phase*np.pi/8)+x0+foyer
            ys = np.sin(np.pi/6)*(b+si*0.07)*np.sin(phase*np.pi/8)+800+400

            if color!='white':
                plt.scatter([xs],[ys],marker='o',s=si,zorder=100+[-1,1][(phase%16)<8],color='k',alpha=1.0)
            plt.scatter([xp],[yp],marker='o',s=si,zorder=100,color=color,ec='white')
            plt.text(xp,yp-20,mprint,va='bottom',ha='center',color='white',zorder=101)
            counter+=1

    #transit
    counter=0
    for ri,pi in zip(r,period):
        if ri!=0:
            y = 830+100*counter*Rs
            x = 2000-50*counter*Rs

            h = myf.transit_circular_dt(pi)

            x += 300*t*(3.9/h)

            if ri>8:
                plt.scatter([x],[y],color='k',marker='o',s=1000)
            elif ri>4:
                plt.scatter([x],[y],color='k',marker='o',s=500)
            elif ri>2:
                plt.scatter([x],[y],color='k',marker='o',s=100)
            else:
                plt.scatter([x],[y],color='k',marker='o',s=20)
            plt.plot([2000-size/2,2000+size/2],[y,y],color='k',ls=':')
            pi_text = ['%.0f d'%(pi),'%.1f y'%(pi/365.25)][int(pi>1000)]
            plt.text(x+30,y-30,pi_text,color='white',ha='left',va='center')
            #plt.text(x,y,'%.0f'%(ri),color='white',ha='center',va='center',fontsize=9)
            counter+=1
            
    
    #draw_star(np.sin(t*2*np.pi/0.5)*90,alpha=0.5)
    draw_star2(0,alpha=np.sin(t*2*np.pi/0.5)*0.5+0.5)
    plt.imshow(im_clv)
    plt.plot(450*np.cos(np.linspace(0,2*np.pi,100))+830+xoffset,450*np.sin(np.linspace(0,2*np.pi,100))+830,color='black',lw=2)
    plt.plot(450*np.cos(np.linspace(0,2*np.pi,100))+830+xoffset,450*np.sin(np.linspace(0,2*np.pi,100))+830,color='white',lw=1,ls='--')
    plt.imshow(table_black)
    plt.imshow(im_glow2)
    plt.imshow(im_activity)
    #plt.imshow(im_logo)
    plt.text(2500+xoffset,75,r""+texte1,color='white',fontsize=13,va='top',ha='right', family='monospace')
    plt.text(1700+xoffset,2350,r""+texte2,color='white',fontsize=15,va='bottom',ha='left')
    plt.text(70,2350,r""+texte3,color='white',fontsize=15,va='bottom',ha='left')
    plt.axis('off')

    plt.plot([830+xoffset,830+xoffset],[830-450,830+450],color='k',alpha=0.3,lw=1,ls='--')

    if os.path.exists(root+'/Snaky/%s/data/s1d/%s/WORKSPACE/Analyse_samples.csv'%(star,ins)): 
        samples_table = pd.read_csv(root+'/Snaky/%s/data/s1d/%s/WORKSPACE/Analyse_samples.csv'%(star,ins),index_col=0)
        iby,ibx = np.histogram(np.arcsin(samples_table['sini'])*180/np.pi,bins=np.arange(0,180,1),density=True)
        ibx = 0.5*(ibx[1:]+ibx[0:-1])
        iby = iby/np.sum(iby)
        iby = myf.smooth(iby,box_pts=5,shape='savgol')

        theta = ibx*np.pi/180 ; r = 450 + 3000 * iby
        X = r * np.cos(theta) ; Y = r * np.sin(theta)
        Y = Y[X>0] ; X = X[X>0]
        plt.plot(-X+830+xoffset, -Y+830, ls='-',color='white')

        sinc = np.random.choice(samples_table['sini'],10000)
        r = np.random.randn(10000)*30+450
        plt.scatter(-np.sqrt(1-sinc**2)*r+830+xoffset,-sinc*r+830,color='white',marker='.',alpha=0.05,s=20)
        for perc,lw in zip([16,50,84],[1,2,1]):
            x = np.sqrt(1-np.nanpercentile(sinc,perc)**2)*450
            y = np.nanpercentile(sinc,perc)*450
            plt.plot([830+xoffset,-x+830+xoffset],[830,-y+830],color='k',lw=lw,ls=['-','-.'][int(lw==1)])
            plt.text(830+xoffset-x*1.3,-y*1.3+830,'%.0f°'%(np.arcsin(y/450)*180/np.pi),color='white')

    try:
        finch_table = pd.read_csv(root+'/Yarara/%s/data/s1d/INS_MERGED/WORKSPACE/Finch_MHK_cleaned2.csv'%(star),index_col=0)
        finch_model = pd.read_csv(root+'/Yarara/%s/data/s1d/INS_MERGED/WORKSPACE/Finch_MHK_cleaned2_GP_model.csv'%(star),index_col=0)
    except:
        jdb_dust = np.array([50000,60001])
        finch_table = pd.DataFrame({'jdb':jdb_dust,'proxy':jdb_dust*0,'proxy_std':jdb_dust*0+0.1,'species':['DUST']*2})
        finch_model = finch_table.copy()
    finch_model['deciyear'] = myf.conv_time(np.array(finch_model['jdb']))[1]
    min_mag = np.min([0,np.min(finch_model['proxy']-finch_model['proxy_std'])])
    max_mag = np.max([10,np.max(finch_model['proxy']+finch_model['proxy_std'])])
    span_mag = max_mag-min_mag+4
    mean_mag = 0.5*(max_mag+min_mag)

    solar_cycle = pd.read_csv(root+'/Python/Material/Solar_Mg2.csv',index_col=0)
    sun_mag = myc.tableXY(solar_cycle['deciyear'],solar_cycle['plage_fill'],0*solar_cycle['deciyear'])
    sun_mag.smooth(box_pts=100,shape='savgol')

    ax = plt.axes([0.01,0.24,0.74,0.12])
    plt.fill_between(finch_model['deciyear'],finch_model['proxy']-finch_model['proxy_std'],finch_model['proxy']+finch_model['proxy_std'],color='white',alpha=0.2)
    plt.fill_between(sun_mag.x,0,sun_mag.y,color='gold',alpha=0.1)
    plt.plot(sun_mag.x,sun_mag.y,color='gold',alpha=0.4)
    plt.plot(finch_model['deciyear'],finch_model['proxy'],color='white',alpha=0.4)

    plt.xlim(1965,2030)
    plt.ylim(min_mag-2,max_mag+2)
    plt.plot([1965,2030],[0,0],color='white',alpha=0.5)
    plt.plot([1965,1965],[min_mag-2,max_mag+2],color='white',alpha=0.5)
    for i in [1970,1975,1980,1985,1990,1995,2000,2005,2010,2015,2020,2025,2030]:
        plt.plot([i,i],[0-span_mag*0.05,0+span_mag*0.05],color='white',alpha=0.5)
    plt.axis('off')

    instruments = np.unique(finch_table['species'])
    ins_std = [np.median(finch_table.loc[finch_table['species']==i,'proxy_std']) for i in instruments]
    instruments = instruments[np.argsort(ins_std)[::-1]]
    for instrument in instruments:
        if instrument.split('_')[0] in color_liste:
            color = color_liste[instrument.split('_')[0]]
        else:
            color = 'k'
        file_finch = finch_table.loc[finch_table['species']==instrument]
        file_finch['deciyear'] = myf.conv_time(np.array(file_finch['jdb']))[1]
        vec = myc.tableXY(np.array(file_finch['deciyear']),np.array(file_finch['proxy']),np.array(file_finch['proxy_std']))
        ax.set_facecolor('none')
        plt.scatter(vec.x,vec.y,s=10,alpha=0.6,color=color)
        
    ax = plt.axes([0.65,0.8,0.15,0.15])
    plt.plot(ccf['vrad'],ccf['ccf'],color='k',lw=2)
    plt.plot(ccf['vrad'],ccf['ccf'],color='white',lw=1.5)
    plt.axvline(x=0,color='white',alpha=0.4,lw=1)
    plt.axis('off')

    ax = plt.axes([0.78,0.24,0.20,0.12])
    plt.ylim(-1,1)
    plt.xlim(-2.0,2.0)
    plt.plot([-2.0,2.0],[0,0],color='white',alpha=0.5)
    plt.plot([-2.0,-2.0],[-1,1],color='white',alpha=0.5)
    plt.axis('off')

    finch_island = glob.glob(root+'/Yarara/%s/data/s1d/INS_MERGED/WORKSPACE/Finch_prot_island*.p'%(star))
    island = []
    for f in finch_island:
        f2 = pd.read_pickle(f)
        island.append([f2[i] for i in ['p','t0','v']])
    island = np.array(island)
    if len(island):
        island = island[np.argsort(island[:,-1])[::-1]]
        island_t0 = island[0][1]
        island_p = island[0][0]
        jdb_prot = (finch_table['jdb']-island_t0)/island_p
        mask = abs(jdb_prot)<2.0
        y_prot = finch_table['proxy'][mask]
        yerr_prot = finch_table['proxy_std'][mask]
        yerr_prot /= np.max(y_prot)-np.min(y_prot)
        y_prot -= np.min(y_prot)
        y_prot /= np.max(y_prot)
        y_prot -= 0.5
        plt.errorbar(jdb_prot[mask], y_prot, yerr_prot, marker='.', ls='', color='white')
    else:
        island_t0 = None
    
    files_yv2 = glob.glob(root+'/Yarara/%s/data/s1d/*/KEPLERIAN/RV_residual_YV2.csv'%(star))
    ax = plt.axes([0.20,0.12,0.55,0.12])
    ax.set_facecolor('none')
    plt.xlim(2000,2030)
    plt.ylim(-rv_span,rv_span)
    plt.plot([2000,2030],[0,0],color='white',alpha=0.5)
    plt.plot([2000,2000],[-rv_span*0.75,rv_span*0.75],color='white',alpha=0.5)
    for i in [2005,2010,2015,2020,2025,2030]:
        plt.plot([i,i],[-rv_span/8,rv_span/8],color='white',alpha=0.5)
    plt.axis('off')

    save = []
    for offset,f in enumerate(files_yv2):
        instrument = f.split('/s1d/')[1].split('/')[0]
        color = {
            'HARPS03':'C0',
            'HARPS15':'C1',
            'ESPRESSO18':'C2',
            'HARPN':'C3',
            'ESPRESSO19':'C4',
            'CORALIE14':'C5',
            'SOPHIE':'C6',
            'EXPRES':'C7',
            'NEID':'C8'
            }[instrument.split('_')[0]]
        file_yv2 = pd.read_csv(f,index_col=0)
        file_yv2['deciyear'] = myf.conv_time(np.array(file_yv2['jdb']))[1]
        vec = myc.tableXY(np.array(file_yv2['deciyear']),np.array(file_yv2['rv']),np.array(file_yv2['rv_std']))
        vec.recenter(who='Y')

        plt.scatter(vec.x,vec.y,s=10,alpha=0.6,color=color)
        plt.text(np.min(vec.x),rv_span*0.75,'N=%.0f'%(len(np.unique(np.array(file_yv2['jdb']).astype('int')))),color=color,ha='center')
        save.append([np.array(file_yv2['jdb']),vec.y,vec.yerr,offset*np.ones(len(vec.y))])
    
    if len(save):
        save = np.hstack(save)
        ax2 = plt.axes([0.20,0.00,0.55,0.15])
        ax2.set_facecolor('none')
        plt.axis('off')
        s = myc.tableXY(save[0]+np.random.randn(len(save[0]))*0.00001,save[1],save[2])
        if len(s.x)>10:
            s.periodogram(Norm=True,norm_val=True,Plot=False)
            plt.plot(np.log10(1/s.freq[::-1]),s.power[::-1]/s.fap,color='white',alpha=0.5,lw=1)
            plt.plot([np.log10(2),np.log10(5000)],[1,1],color='white',alpha=0.8)
            
            pmax = 1/s.freq[np.argmax(s.power)]
            kmax = s.fit_planet(P=pmax,species=save[-1])
            mmax = np.round(myf.AmpStar(Ms, 0, pmax, kmax, i=90, e=0, code='Sun-Earth'),1)

            plt.arrow(np.log10(pmax),1.3,0,-0.15,color='white',width=0.005)
            plt.text(np.log10(pmax),1.6,'%.1f days\n%.2f m/s | %.1f $M_{\\oplus}$'%(pmax,kmax,mmax),color='white',ha='center',va='center')

            for i in [1,2,3]:
                plt.plot([i,i],[0.9,1.1],color='white',alpha=0.5)
            plt.xlim(np.log10(2),np.log10(5000))
            plt.ylim(0,2)

            plt.axvspan(xmin=np.log10(float(365)*0.95),xmax=np.log10(float(365)*1.05),ymin=0.45,ymax=0.50,color='r',alpha=0.3,zorder=10)
            plt.axvspan(xmin=np.log10(float(365)*0.95*0.5),xmax=np.log10(float(365)*1.05*0.5),ymin=0.45,ymax=0.50,color='r',alpha=0.3,zorder=10)

            plt.plot([np.log10(phz_min),np.log10(phz_max)],[1.0,1.0],color='g',alpha=0.7,zorder=10)

            try:
                plt.axvspan(xmin=np.log10(float(Prot2)*0.9),xmax=np.log10(float(Prot2)*1.1),ymin=0.45,ymax=0.50,color='r',alpha=0.3,zorder=10)
                plt.axvspan(xmin=np.log10(float(Prot2)*0.9*0.5),xmax=np.log10(float(Prot2)*1.1*0.5),ymin=0.45,ymax=0.50,color='r',alpha=0.3,zorder=10)
            except:
                pass

            for p1m,p1p in zip(p_forbid_low,p_forbid_high):
                if p1m<5000:
                    if p1p>5000:
                        p1p=5000
                    plt.axvspan(xmin=np.log10(p1m),xmax=np.log10(p1p),ymin=0.50,ymax=0.55,color='r',alpha=0.3,zorder=10)
    plt.show(block=False)

    if number==0:
        plt.savefig(root+'/Yarara/%s/data/s1d/%s/STAR_INFO/ID_card.pdf'%(star,ins))
        plt.savefig(root+'/Yarara/%s/data/s1d/%s/STAR_INFO/ID_card.png'%(star,ins))

    if animation:
        plt.savefig(root+'/Yarara/%s/data/s1d/%s/FILM/ID/ID_card_%s.png'%(star,ins,str(number).zfill(3)))


if animation:
    dir_output = root+'/Yarara/%s/data/s1d/%s/FILM/ID/'%(star,ins)
    delay=2
    quality=100
    loop=1
    ext='gif'
    os.system('convert -delay %.0f -quality %.0f -loop %.0f '%(delay,quality,loop)+dir_output+'*.png '+dir_output+'film.%s'%(ext))
    os.system('rm '+dir_output+'*.png')


if False:
    cp60 = np.array([
    [2015.0061019534726, 0.6556006610449595],
    [2016.008347811348, 0.6624280689859741],
    [2017.047777448197, 0.6622941650069919],
    [2018.0576507479132, 0.6523089961439045],
    [2018.9944912920039, 0.6603042501800924],
    [2019.9769058010934, 0.6468443578117717],
    [2021.0277766007034, 0.6414915886266368],
    [2021.993792109835, 0.6581787363871351],
    [2022.9905080723759, 0.6881952625111234],
    [2023.9965676511717, 0.6666163820500869],
    ])

    cp40 = np.array([
    [2015.0177565797035, 0.6],
    [2016.054878749569, 0.6064935064935065],
    [2016.9970118377198, 0.6051948051948052],
    [2018.0020687277324, 0.5909090909090909],
    [2019.012987012987, 0.5987012987012986],
    [2020.0204574186876, 0.5935064935064933],
    [2021.070509136881, 0.5987012987012987],
    [2022.0400528674866, 0.6506493506493507],
    [2023.062693943225, 0.7025974025974024],
    [2024.0618894379957, 0.6662337662337662],
    ])

    cp20 = np.array([
    [2015.0233305914903, 0.6407662204940302],
    [2016.0157780602708, 0.6392582068346668],
    [2016.992522246317, 0.6191031680749769],
    [2017.9544604800717, 0.5870809342206933],
    [2018.9462349510206, 0.5804880480570301],
    [2019.92432513273, 0.5705027543059394],
    [2020.947506169147, 0.6012039183429297],
    [2021.961713901144, 0.6641067823225901],
    [2023.0272938009423, 0.7151549141304618],
    [2024.0143572870709, 0.6729679204367007],
    ])

    c0 = np.array([
    [2014.9867452135493, 0.5916666666666667],
    [2015.9543446244477, 0.6008333333333333],
    [2016.9882179675994, 0.5983333333333333],
    [2017.9558173784978, 0.5791666666666666],
    [2018.9896907216496, 0.5708333333333333],
    [2019.9705449189985, 0.5624999999999999],
    [2020.9779086892488, 0.5675],
    [2021.9985272459498, 0.585],
    [2022.9661266568482, 0.6166666666666667],
    [2023.9867452135493, 0.6308333333333334],
    ])

    cm20 = np.array([
    [2015, 0.657051939513478],
    [2015.9756213017752, 0.6175726495726495],
    [2016.9656804733727, 0.5870190664036816],
    [2017.9455621301774, 0.5796817882971729],
    [2019.0312426035503, 0.5705378040762649],
    [2019.988402366864, 0.5917764628533857],
    [2020.9330177514794, 0.6183747534516766],
    [2022.0137278106508, 0.6717317554240632],
    [2023.000946745562, 0.7197501643655488],
    [2023.9732544378699, 0.6552715318869166],
    ])

    cm40 = np.array([
    [2014.9867647058823, 0.6304629156010231],
    [2016.019117647059, 0.6247323103154305],
    [2016.985294117647, 0.6149394714407501],
    [2017.964705882353, 0.6086257459505541],
    [2019.0102941176472, 0.6115916453537935],
    [2020.0029411764706, 0.6162932651321397],
    [2021.0088235294118, 0.623314578005115],
    [2022.014705882353, 0.6459880647911339],
    [2022.9941176470588, 0.6530076726342711],
    [2024, 0.6287246376811594]
    ])

    cm60= np.array([[2014.9956782713086, 0.6722448979591837],
    [2015.9977791116446, 0.6979591836734693],
    [2016.9882653061225, 0.6812244897959183],
    [2018.0046818727492, 0.6853061224489796],
    [2019.9915966386554, 0.6828571428571428],
    [2019.0054321728692, 0.6730612244897959],
    [2020.978031212485, 0.6922448979591836],
    [2021.9790516206483, 0.6995918367346938],
    [2022.9924969987994, 0.6881632653061225],
    [2023.9821728691477, 0.6926530612244898]]) #-60


    plt.subplot(4,1,1)
    plt.plot(cm60[:,0],cm60[:,1],label=r'$l=-60°$ (CM=0.37)',color='b',marker='o')
    plt.plot(cp60[:,0],cp60[:,1],label=r'$l=+60°$ (CM=0.37)',color='r',marker='o')
    plt.legend(loc=2)

    plt.subplot(4,1,2)
    plt.plot(cm40[:,0],cm40[:,1],label=r'$l=-40°$ (CM=0.37)',color='b',marker='o')
    plt.plot(cp40[:,0],cp40[:,1],label=r'$l=+40°$ (CM=0.37)',color='r',marker='o')
    plt.legend(loc=2)

    plt.subplot(4,1,3)
    plt.plot(cm20[:,0],cm20[:,1],label=r'$l=-20°$ (CM=0.37)',color='b',marker='o')
    plt.plot(cp20[:,0],cp20[:,1],label=r'$l=+20°$ (CM=0.37)',color='r',marker='o')
    plt.legend(loc=2)

    plt.subplot(4,1,4)
    plt.plot(c0[:,0],c0[:,1],label=r'$l=0°$ (CM=0.37)',color='k',marker='o')
    plt.legend(loc=2)
