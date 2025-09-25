#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct 28 15:43:11 2019

@author: cretignier
"""

# NEVER TOUCH THIS FILE !

# =============================================================================
# ACTIVITY PROXY
# =============================================================================

#[center, half-window, hole_size, half-window-continuum,database_kw, subplot]
Ca2H =  [3968.47, 0.45, 0, 1.5, 'CaIIH']
Ca2K =  [3933.66, 0.45, 0, 1.5, 'CaIIK']
Ca1 =   [4226.72, 1.50, 0, 1.5, 'CaI']
Mg10 =  [4571.32, 0.50, 0, 1.5, 'MgI']
Mg1a =  [5167.32, 0.50, 0, 1.5, 'MgIa']
Mg1b =  [5172.68, 0.50, 0, 1.5, 'MgIb']
Mg1c =  [5183.60, 0.50, 0, 1.5, 'MgIc']
NaDl =  [5889.95, 0.50, 0, 0, 'NaD1']
NaDr =  [5895.92, 0.50, 0, 0, 'NaD2']
NaDC =  [5893.85, 0.65, 0, 0, 'NaDC'] #in between continuum
Ha =    [6562.79, 0.50, 0, 0, 'Ha']
Hb =    [4861.35, 0.50, 0, 1.5, 'Hb']
Hc =    [4340.47, 0.50, 0, 1.5, 'Hc']
Hd =    [4101.73, 0.20, 0, 1.5, 'Hd']
Heps =  [3970.01, 0.20, 0, 1.5, 'Heps']
Hzeta = [3889.06, 0.10, 0, 1.5, 'Hzeta'] 
He1D3 = [5875.62, 0.15, 0, 0, 'HeID3'] 
CaIIa = [8498.00, 0.15, 0, 0, 'CaIIa']
CaIIb = [8542.00, 0.15, 0, 0, 'CaIIb']
CaIIc = [8662.00, 0.15, 0, 0, 'CaIIc']

list_proxies = [Ca2H, Ca2K, Ca1, Mg1a, Mg1b, Mg1c, NaDl, NaDr, Ha, Hb, Hc, Hd, Heps, He1D3, CaIIa, CaIIb, CaIIc]

photospheric_lines = [

    [3913.46,'A','TiII','LaBonte+86'],
    [3914.51,'A','FeII','LaBonte+86'],
    [4246.83,'A','?',''],
    [4337.91,'A','TiII?',''],
    [4441.21,'A','VI','Thompson+17'],
    [4443.81,'A','TiII','Thompson+17'],
    [4468.49,'A','TiII?',''],
    [4501.28,'A','VI/TiII?',''],
    [4533.97,'A','TiII?',''],
    [4563.76,'A','TiII?',''],
    [4571.98,'A','TiII?',''],
    [5381.03,'A','TiII','Cabrera+05'],

    [4646.17,'A','CrI?',''],
    [5247.56,'A','CrI','Koza+10'],
    [5781.75,'A','CrI','Kuckein+21'],
    [5783.06,'A','CrI','Kuckein+21'],
    [5783.85,'A','CrI','Kuckein+21'],

    [4607.33,'A','SrI','Zeuner+24,Barklem+00'],
    [4215.53,'A','SrII','Barklem+00'],
    [4077.71,'A','SrII','Barklem+00'],

    [4863.6,'A','FeI','Chapman+68'],
    [4923.93,'A','FeII?',''],
    [5018.44,'A','FeII?',''],
    [5123.7,'A','FeI','Chapman+68,Sistla+70'],
    [5247.05,'A','FeI','Koza+10'],
    [5250.21,'A','FeI','Cabrera+05,Brandt+90,Chapman+68'],
    [5264.8,'U','FeII','Chapman+68'],
    [5269.50,'A','FeI','Chapman+68'],
    [5393.17,'U','FeI','Malanushenko+04'],
    [5395.21,'U','FeI','Malanushenko+04'],
    [5434.52,'A','FeI','Koza+10,Chapman+68,Sistla+70'],
    [5576.09,'A','FeI','Koza+10,Cabrera+05,Tritschler+04,Brandt+90,Chapman+68,Sistla+70'],
    [5691.50,'A','FeI','Cabrera+05,Chapman+68,Sistla+70'],
    [6247.6,'U','FeII','Chapman+68'],
    [6302.49,'A','FeI','Koza+10,Cabrera+05,Chapman+68,Kuridze+24'],
    [6336.80,'A','FeI','Chapman+68'],

    [5123.73,'U','FeI','Sistla+70'],
    [5434.53,'U','FeI','Sistla+70'],
    [5576.09,'U','FeI','Sistla+70'],
    [5691.50,'U','FeI','Sistla+70'],
    [5713.90,'U','TiI','Sistla+70'],
    [5859.25,'U','FeI','Sistla+70'],
    [6613.83,'U','FeI','Sistla+70'],

    [5394.67,'A','MnI','Malanushenko+04,Vince+05,Vitas+09'],
    [5420.35,'A','MnI','Malanushenko+04,Vince+05'],
    [5421.17,'A','SiI','Malanushenko+04'],

    [4554.03,'A','BaII','Koza+10,Stodilka+16'],
    [4934.07,'A','BaII',''],
    [5853.68,'A','BaII',''],
    [6141.72,'A','BaII',''],
    [6496.90,'A','BaII','Koza+10'],

    [4226.7,'A','CaI','Chapman+68'],
    [6102.7,'A','CaI','Chapman+68'],
    [6122.49,'A','CaI',''],
    [6490.80,'A','?',''],
    [6492.90,'A','?',''],
]

c_lum = 299.792e6   # m * s^-1
h_planck = 6.62e-34 # J * s
k_boltz = 1.38e-23  # J * K^-1
Mass_sun = 1.989e30
Mass_earth = 5.97e24
Mass_jupiter = 1.89e27

Radius_sun = 6.957e8
Radius_earth = 6352*100
G_cst = 6.6743e-11
au_m = 149597871*1000

coeff_water = 0.06420728869571635 #reference depth for water telluric (cenB)
coeff_oxygen = 0.19207933933570465 #reference depth for oxygen telluric (cenB)

ins_std = {
    'HARPS03':0.70,
    'HARPS15':0.70,
    'HARPN':0.70,
    'ESPRESSO18':0.50,
    'ESPRESSO19':0.50,
    'CORALIE98':5.00,
    'CORALIE07':5.00,
    'CORALIE14':3.00,
    'SOPHIE':3.00,
    }

ins_code = {
    'HARPS03':'H03',
    'HARPS15':'H15',
    'HARPN':'HN',
    'ESPRESSO18':'E18',
    'ESPRESSO19':'E19',
    'CORALIE98':'C98',
    'CORALIE07':'C07',
    'CORALIE14':'C14',
    'SOPHIE':'SPH',    
    }
simbad_kws = {
    '0.4.3':
          {'FLUX_V':'FLUX_V',
           'FLUX_R':'FLUX_R',
           'FLUX_B':'FLUX_B',
           'FLUX_U':'FLUX_U',
           'MAIN_ID':'MAIN_ID',
           'RA':'RA',
           'DEC':'DEC',
           'SP_TYPE':'SP_TYPE',
           'RVZ_RADVEL':'RVZ_RADVEL',
           'PLX_VALUE':'PLX_VALUE',
           'Fe_H_Teff':'Fe_H_Teff',
           'Fe_H_log_g':'Fe_H_log_g',
           'Fe_H_Fe_H':'Fe_H_Fe_H',
           'PMDEC':'PMDEC',
           'PMRA':'PMRA',
           },
    '0.4.10':
        {'FLUX_V':'V',
           'FLUX_R':'R',
           'FLUX_B':'B',
           'FLUX_U':'U',
           'MAIN_ID':'main_id',
           'RA':'ra',
           'DEC':'dec',
           'SP_TYPE':'sp_type',
           'RVZ_RADVEL':'rvz_radvel',
           'PLX_VALUE':'plx_value',
           'Fe_H_Teff':'mesfe_h.teff',
           'Fe_H_log_g':'mesfe_h.log_g',
           'Fe_H_Fe_H':'mesfe_h.fe_h',
           'PMDEC':'pmdec',
           'PMRA':'pmra',
           },
          }

gaia_kws = {
    '0.4.3':{'SOURCE_ID':'SOURCE_ID'},
    '0.4.10':{'SOURCE_ID':'source_id'}}