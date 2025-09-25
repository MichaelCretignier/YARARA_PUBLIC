#!/usr/bin/env python

import numpy as np
import matplotlib.pyplot as plt
from celerite2 import terms, GaussianProcess
from numpy.fft import fftfreq, ifft
from scipy.optimize import minimize
from scipy.interpolate import interp1d
from astropy.timeseries import LombScargle
from astropy import units as u
import emcee
import corner
import scipy.integrate as quad
import scipy.integrate as integrate

################################
# Code to simulate time-series #
################################

def get_GP(params, components, t, log = True):
    '''
     Create GP object with desired kernel and parameters

    Inputs: 
    ----------
    params: parameters, array of floats
    components: types of kernels, list of strings
                Supported types: SHO_periodic, SHO_aperiodic, Rotation
    t: times, array of floats
    log: data is logged or not, booleon 

    Outputs:
    ----------
    gp:  Cholesky factorization of the GP covariance matrix, celerite object 
    kernel: kernel term, celerite object 
    '''
    if log:
        params_not_log = np.exp(params)
    else:
        params_not_log = np.copy(params)
    n_comp = len(components)
    i = 0
    for i_comp in range(n_comp):
        S0 = params_not_log[i]
        w0 = params_not_log[i+1]
        if components[i_comp] == 'P' or components[i_comp] == 'G' or components[i_comp] == 'SG':
            if components[i_comp] == 'P':
                Q = params_not_log[i+2]
                i += 3
            elif components[i_comp] == 'G' or components[i_comp] == 'SG':
                Q = 1.0 / np.sqrt(2)
                i += 2
            kernel_comp = terms.SHOTerm(S0 = S0,
                                    w0 = w0,
                                    Q = Q)
        else:
            stop('Error: not set up for this type of component yet: ',
                  components[i_comp])
            

        if i_comp == 0: 
            kernel = kernel_comp
        else:
            kernel += kernel_comp
    gp = GaussianProcess(kernel)
    # white noise
    if len(params) == i:
        # no jitter term in parameter array, just [optional] known uncertainties
        gp.compute(t)
    else:
        # parameter array includes jitter term 
        wnV = params_not_log[-1]**2
        gp.compute(t, diag = wnV)
    return gp, kernel 

 
def simulate_GP(t, components, params, log = False):
    '''
     Simulate nsim samples from GP with specified components and 
     parameters over time array t

    Inputs: 
    ----------
    t: times, array of floats
    components: types of kernels, list of strings
                Supported types: SHO_periodic, SHO_aperiodic, Rotation
    params: parameters, array of floats
    nsim:  Number of simulations to do, int 
    log: data is logged or not, booleon 

    Outputs:
    ----------
    samples: n_sim number of samples of length t, array(len(t), n_sim)
    '''
    
    gp, ker = get_GP(params, components, t,log = log)
    samples = gp.sample()
    return samples


def add_wn(samples, sig):
    '''
    Add white noise to samples

    Inputs: 
    ----------
    samples: y samples from GP, array of floats
    sig: standard deviation of white noise, possitive  float

    Outputs:
    ----------
    samples + noise = array of floats, same size as samples 
    '''
    rng = np.random.default_rng()
    noise = rng.normal(0, 1, samples.shape) * sig
    return samples + noise

#################################################
# Granulation and Supergranulation Scaling Laws #
#################################################


def convert_omega(tau):
    omega = (2*np.pi)/(tau)
    return omega

def convert_A(tau, sigma):
    omega = 2*np.pi/tau
    A = np.sqrt(2)*(sigma)**2/omega
    return A

def time_scale(grav, temp):
    tau = (grav**(-1) * temp**(0.5) )
    return tau

def sig_con(temp, mass, radius):
    sig = (temp**(3/2) * radius/mass)
    return sig

def gran_scaling(t, mass, radius, teff, g, tau_solar, sig_solar):
    
    #ref https://academic.oup.com/princeton-scholarship-online/book/16367/chapter/171518437
    
    grav_const = 6.67430 * 10**(-11)
    solar_mass = 1.898 * 10**30
    solar_temp = 5777
    solar_radius = 696000000
    solar_g = grav_const * solar_mass/solar_radius**2
    
    solar_sig_prop = sig_con(solar_temp, solar_mass, solar_radius)
    solar_tau_prop = time_scale(solar_g, solar_temp) 
    tau_fac = tau_solar / solar_tau_prop
    sig_fac =  sig_solar / solar_sig_prop
    
    sig = sig_con(teff, mass * solar_mass , radius*solar_radius ) * sig_fac
    tau = time_scale(g , teff) * tau_fac
    
    A_g = convert_A(tau, sig)
    w_g = convert_omega(tau)
    
    par_true = [A_g, w_g]
    
    rv_sims = simulate_GP(t, ['G'], par_true)
    
    return rv_sims, A_g, w_g
    
    
#################################################
# P-Mode Scaling Laws #
#################################################

def p_mod_freq(teff, mass, radius, nu_sun):
    
    #ref: https://iopscience.iop.org/article/10.3847/1538-3881/ab0c01/pdf
   
    teff_solar = 5777
    teff_ratio = (teff/teff_solar)**(-0.5)
    #print('teff_ratio_nu', teff_ratio)
    m_ratio = mass
    r_ratio = (radius)**(-2)
    
    v = nu_sun * m_ratio*r_ratio*teff_ratio
    
    return v 


    
def p_mod_A_max(teff, mass, radius, S_sun, Q_sun, nu_sun, nu_max):
    
    #ref: https://iopscience.iop.org/article/10.3847/1538-3881/ab0c01/pdf
    #https://pureadmin.qub.ac.uk/ws/files/167170503/Chaplin_2019_AJ_157_163.pdf
    
    teff_solar = 5777
    teff_ratio = (teff/teff_solar)**(4)
    m_ratio = (mass)**(-1)
    r_ratio = (radius)**(2)

    
    FWHM_sun = p_mode_FWHM(Q_sun, nu_sun)
    AH_0 = p_mode_AH_0(S_sun, FWHM_sun, nu_sun)
 
    
    A_max = AH_0 * m_ratio*r_ratio*teff_ratio #m/s
    A_max_day = A_max / (86400) 
    
    
    return  A_max_day

def p_mod_FWHM(nu_max, Q_sun, nu_sun):
    
    #ref https://www.aanda.org/articles/aa/pdf/2012/01/aa17352-11.pdf
    #https://iopscience.iop.org/article/10.3847/1538-4365/aaedbc/pdf
    # ref https://academic.oup.com/princeton-scholarship-online/book/16367/chapter/171518437
    
    
    FWHM_sun = p_mode_FWHM(Q_sun, nu_sun)
    
    FWHM  = FWHM_sun * (nu_max/nu_sun)**0.88
    
                                
    return   FWHM #24.9696

def p_mode_S(amp, FWHM, nu):
    
    S = amp*FWHM**2/(nu**2)
    
    return S

def p_mode_Q(FWHM, nu):
    
    Q = nu/(2*FWHM)
    
    return Q

def p_mode_FWHM(Q, nu):
    
    FWHM = nu/(2*Q)
    
    return FWHM

def p_mode_AH_0(S, FWHM, nu):
    
    A = S * nu**2/FWHM**2
    
    return A

def p_scaling(t, mass, radius, teff, nu_sun, Q_sun, S_sun):
    

    p_v = p_mod_freq(teff, mass, radius, nu_sun)
    p_a = p_mod_A_max(teff, mass, radius, S_sun, Q_sun, nu_sun, p_v)
    p_fw = p_mod_FWHM(p_v, Q_sun, nu_sun)
    #print('nu_max', (p_v) )
    p_s = p_mode_S(p_a, p_fw, p_v)
    p_Q = p_mode_Q(p_fw, p_v)
    
    par_true = [p_s, p_v * 2 * np.pi, p_Q]
    rv_sims = simulate_GP(t, ['P'], par_true)
    #print(p_Q, 'Q')
    #print(p_s, 'S')
    
    return rv_sims, p_s, p_v * 2 * np.pi, p_Q, p_a, p_fw

#######################################
# Main Function #
#######################################

def comp_sim(t, components, mass, radius, teff,  wn = None):
    
    # mass and radius in solar units 
    
    grav_const = 6.67430 * 10**(-11)
    solar_mass = 1.898 * 10**30
    solar_radius = 696000000
    
    tau1 = 0.03172716039422788
    tau2 = 1.0526823143934547
    sig1 =  0.32897928376431523
    sig2 = 0.7519654995360336
    
    Q_sun = np.exp(2.43825647)
    S_sun = np.exp(-10.77462203) *  86400
    nu_sun = np.exp(7.44024772)/(2*np.pi)
    
    #nu_sun = (1/(3.66*10**(-3)))
    
    
    g = grav_const * mass*solar_mass/(radius*solar_radius)**2
    
    n_comp = len(components)
    i = 0
    sims_rv = np.zeros(len(t))
    G_sims =  np.zeros(len(t))
    SG_sims =  np.zeros(len(t))
    P_sims =  np.zeros(len(t))
    params_fish, params_all = [], []
    params_osc = []
    for i_comp in range(n_comp):
        if components[i_comp] == 'P':
            sims_P = p_scaling(t, mass, radius, teff, nu_sun, Q_sun, S_sun )
            sims_rv += sims_P[0]
            P_sims += sims_P[0]
            params_all.append(sims_P[1])
            params_all.append(sims_P[2])
            params_all.append(sims_P[3])
            
            params_osc.append(sims_P[4])
            params_osc.append(sims_P[5])
        if components[i_comp] == 'SG':
            sims_SG = gran_scaling(t, mass, radius, teff, g, tau2, sig2)
            sims_rv += sims_SG[0]
            SG_sims += sims_SG[0]
            params_all.append(sims_SG[1])
            params_all.append(sims_SG[2])
            params_fish.append(sims_SG[1])
            params_fish.append(sims_SG[2])
        if components[i_comp] == 'G':
            sims_G = gran_scaling(t, mass, radius, teff, g, tau1, sig1)
            sims_rv += sims_G[0]
            G_sims += sims_G[0]
            params_all.append(sims_G[1])
            params_all.append(sims_G[2])
            params_fish.append(sims_G[1])
            params_fish.append(sims_G[2])
            
           
           
           

    
    if wn:
        sims_rv = add_wn(sims_rv, wn)
        params_all.append(wn)
    params_all = np.array(params_all)
    params_fish = np.array(params_fish)
    return sims_rv, G_sims, SG_sims, P_sims, params_fish, params_all, params_osc



            
















