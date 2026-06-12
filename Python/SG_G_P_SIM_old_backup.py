#!/usr/bin/env python

import corner
import emcee
import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.timeseries import LombScargle
from celerite2 import GaussianProcess, terms
from numpy.fft import fftfreq, ifft
from scipy.interpolate import interp1d
from scipy.optimize import minimize

################################
# Code to simulate time-series #
################################

grav_const = 6.67430 * 10**(-11)
solar_mass = 1.898 * 10**30
solar_temp = 5772
solar_radius = 696000000
solar_g = grav_const * solar_mass/solar_radius**2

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

def convert_tau(omega):
    tau = 24*60*60/(omega)
    return tau

def convert_sig(omega, A):
    sigma = np.sqrt(A * omega)
    return sigma

def convert_omega(tau):
    omega = 24*60*60/(tau)
    return omega

def convert_A(tau, sigma):
    omega = 24*60*60/tau
    A = (sigma)**2/omega
    return A

def time_scale(grav, temp):
    tau = (grav**(-1) * temp**(0.5) )
    return tau

def sig_con(temp, mass, radius):
    sig = (temp**(3/2) * radius/mass)
    return sig

def gran_scaling(t, mass, radius, teff, g, omega_s, S_s):
    
    solar_g = grav_const * solar_mass/solar_radius**2
   
    tau_solar = convert_tau(omega_s)
    sig_solar = convert_sig(omega_s, S_s)
    
    solar_sig_prop = sig_con(solar_temp, solar_mass, solar_radius)
    solar_tau_prop = time_scale(solar_g, solar_temp) 
    tau_fac = tau_solar / solar_tau_prop
    sig_fac =  sig_solar / solar_sig_prop
    
    sig = sig_con(teff, mass, radius) * sig_fac
    tau = time_scale(g , teff) * tau_fac
    
    A_g = convert_A(tau, sig)
    w_g = convert_omega(tau)
    
    par_true = [A_g, w_g]
    
    rv_sims = simulate_GP(t, ['G'], par_true)
    
    return rv_sims
   
#################################################
# P-Mode Scaling Laws #
#################################################

def p_mod_freq(teff, mass, radius):
    
    solar_g = grav_const * solar_mass/solar_radius**2
    
    teff_ratio = (teff/solar_temp)**(-0.5)
    m_ratio = mass/solar_mass
    r_ratio = (radius/solar_radius)**(-2)
    
    v = (1/(3.66*10**(-3))) * m_ratio*r_ratio*teff_ratio
    
    return v 
    
def p_mod_A_max(teff, mass, radius):
    
    teff_ratio = (teff/solar_temp)**(3.5)
    m_ratio = (mass/solar_mass)**(-1)
    r_ratio = (radius/solar_radius)**(2)

    A_0 = 1.25 * 10**3 / (86400) # units of (m/s)^2 day
    
    ratio = m_ratio*r_ratio*teff_ratio
    A_max = A_0 * ratio

    return A_max

def p_mod_FWHM(nu_max):
    
    nu_max_hz = nu_max/86400
    nu_max_small = nu_max_hz/(10 ** (-6))
   
    nu_max_scale = (nu_max_small)  ** (0.88)
    
    FWHM = 0.66 * nu_max_scale * 10 ** (-6) * 86400
                                
    return FWHM/2

def p_mode_S(amp, FWHM, nu):
    
    S = amp*FWHM**2/(nu**2)
    
    return S

def p_mode_Q(FWHM, nu):
    
    Q = nu/(2*FWHM)
    
    return Q

def p_scaling(t, mass, radius, teff, g):
    
    p_v = p_mod_freq(teff, mass, radius)
    p_a = p_mod_A_max(teff, mass, radius)
    p_fw = p_mod_FWHM(p_v)
    
    p_s = p_mode_S(p_a, p_fw, p_v)
    p_Q = p_mode_Q(p_fw, p_v)
    
    par_true = [p_s, p_v * 2 * np.pi, p_Q]
    
    rv_sims = simulate_GP(t, ['P'], par_true)
    
    return rv_sims

#######################################
# Main Function #
#######################################

def comp_sim(t, components, mass, teff, logg,  wn = None):
    """mass in solar mass, logg in cgs"""

    radius = np.exp(0.5*(np.log(mass) - logg + 4.437))

    mass *= solar_mass
    radius *= solar_radius
    g = grav_const * mass/radius**2

    omega1 =  np.exp(5.248620211991181)
    omega2 = np.exp(1.601292198594762)
    S1 = np.exp(-7.104646476798926)
    S2 = np.exp(-1.6416463083985244)

    tau1 = convert_tau(omega1)
    tau2 = convert_tau(omega2)
    sig1 = convert_sig(omega1, S1)
    sig2 = convert_sig(omega2, S2)
    
    n_comp = len(components)
    i = 0
    sims_rv = np.zeros(len(t))
    G_sims =  np.zeros(len(t))
    SG_sims =  np.zeros(len(t))
    P_sims =  np.zeros(len(t))
    for i_comp in range(n_comp):
        if components[i_comp] == 'G':
            sims_G = gran_scaling(t, mass, radius, teff, g, omega1, S1)
            sims_rv += sims_G
            G_sims += sims_G
        if components[i_comp] == 'SG':
            sims_SG = gran_scaling(t, mass, radius, teff, g, omega2, S2)
            sims_rv += sims_SG
            SG_sims += sims_SG
        if components[i_comp] == 'P':
            sims_P = p_scaling(t, mass, radius, teff, g)
            sims_rv += sims_P
            P_sims += sims_P
    
    if wn:
        sims_rv = add_wn(sims_rv, wn)
    return sims_rv, G_sims, SG_sims, P_sims



            
















