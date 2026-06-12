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
from scipy.spatial import distance

################################
# Code to simulate time-series #
################################

#RYAN'S CODE

__version__ = '0.1'


def latent_process( eta, S, w, Q, tau):
        """
        Latent kernel for given time difference tau
        """
        k = np.cos(eta * w * tau) + 1 / (2 * eta * Q) * np.sin(
            eta * w * tau
        )
        sig = np.sqrt(S * w * Q)
        damp = 2*Q/w
        return sig**2 * np.exp(-tau /damp) * k


def I0(a, y):
        """helper function for single integral (Eq. 11)"""
        return np.exp(-a * y) * (
            (1 - a**2) * np.sin(y) - 2 * a * np.cos(y)
        )

def I1(a, eta, w,  lower, upper):
        """helper function for double integrals (Eq.14)"""

        def f1(y):
            num = (
                np.exp(-a * y)
                * (1 - a**2)
                * (np.cos(y) + a * np.sin(y))
            )
            den = eta * w * (1 + a**2)
            return num / den

        return f1(upper) - f1(lower)

def I2(a, eta, w, lower, upper):
        """helper function for double integrals (Eq. 15)"""

        def f2(y):
            num = (
                -2 * a * np.exp(-a * y) * (np.sin(y) - a * np.cos(y))
            )
            den = eta * w * (1 + a**2)
            return num / den

        return f2(upper) - f2(lower)

def integrated_separate(eta, a,  S, Q, w, tau, delta):
        """
        The double integral for two non-overlapping observations.
        Depends on the time-lag (tay) and the exposure time (delta)

        Eq. 11 in Luhn et al. (2025, in prep)
        """
        # Bounds of integrals
        y1 = eta * w * (tau + delta)  # Eq. 12
        y2 = eta * w * (tau)  # Eq. 12
        #y3 = eta * w * (tau)  # Eq. 12
        y4 = eta * w * (tau - delta)  # Eq. 12

        pre = (S * Q) / (delta**2  * eta * (1 + a**2))
        return pre * (
            I1(a, eta, w, y1, y2) - I2(a, eta, w, y1, y2) - I1(a, eta, w,  y2, y4) + I2(a, eta, w, y2, y4)
        )




def integral(tau,S, w, Q, k ):
        """
        A simple harmonic oscillator (SHO)
        kernel integrated over an exposure

        Details in Luhn et al. 2025 (in prep)

        Parameters
        ----------
        S : jax.Array | float
            Power at characteristic frequency (m^2/rad/s)
        w : jax.Array | float
            Characteristic frequency (rad/s)
        Q : jax.Array | float
            Quality factor (dimensionless).
        unit: unxt.Unit
            Covariance unit (default: m^2/s^2)
        tunit: unxt.Unit
            Time unit (default: s)

        Alternatively, one can give a more physical parameterization
        ----------
            rho : jax.Array | float
                Undamped period of the oscillator (s).
            tau : jax.Array | float
                Damping timescale of the process (s).
            sig : jax.Array | float
                Standard deviation of the process (m/s).
        """


        eta = np.sqrt(np.abs(1 - 1 / (4 * Q**2)))  # damping factor
        a = 1 / (2 * Q *eta)  # common quantity in integrals
        val = integrated_separate(eta, a,  S, Q, w,  tau, k)

        return val 

def exposed_kernel(t, k,  S, w, Q):
    
    tau = np.zeros((len(t), len(t)))
    cov = np.zeros((len(t), len(t)))
    for i in range(len(t)):
        for j in range(len(t)):
            tau[i, j] = abs(t[i] - t[j]) #integral(t[i], t[j] , S, w, Q, k)
           # cov[i, j] = integral(abs(t[i] - t[j]), S, w, Q, k)   
    cov =   integral(tau, S, w, Q, k)   
    #print(cov)
    
    return cov

def get_GP_exposure(params, components, t, exposure, log = True):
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
            
            kernel_comp = exposed_kernel(t, exposure,  S0, w0, Q)
            
            #kernel_comp = terms.SHOTerm(S0 = S0,
                                    #w0 = w0,
                                    #Q = Q)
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
        return kernel
    else:
        # parameter array includes jitter term 
        wnV = params_not_log[-1]**2
        kernel = kernel + np.diag(wnV)
    return kernel 


 
def simulate_GP(t, components, params, exposure, log = False):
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
    
    ker = get_GP_exposure(params, components, t, exposure, log = log)
    #plt.figure('Kernel')
    #plt.imshow(ker)
    #print(ker)
    mean =  np.zeros(len(t))
    
    samples = np.random.multivariate_normal(mean, ker)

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

def gran_scaling(t, mass, radius, teff, g, exposure,  tau_solar, sig_solar):
    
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
    
    rv_sims = simulate_GP(t, ['G'], par_true, exposure)
    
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
    A_max_day = A_max #/ (86400) 
    
    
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


def p_scaling(t, mass, radius, teff,  exposure, nu_sun, Q_sun, S_sun):
    

    p_v = p_mod_freq(teff, mass, radius, nu_sun)
    p_a = p_mod_A_max(teff, mass, radius, S_sun, Q_sun, nu_sun, p_v)
    p_fw = p_mod_FWHM(p_v, Q_sun, nu_sun)
    #print('nu_max', (p_v) )
    p_s = p_mode_S(p_a, p_fw, p_v)
    p_Q = p_mode_Q(p_fw, p_v)
    
    par_true = [p_s, p_v * 2 * np.pi, p_Q]
    rv_sims = simulate_GP(t, ['P'], par_true,  exposure)
    #print(p_s, 'S')
    #print(p_Q, 'Q')
    #print(1/p_v, 'nu')
    
    return rv_sims, p_s, p_v * 2 * np.pi, p_Q, p_a, p_fw

#######################################
# Main Function #
#######################################

def comp_sim(t, components, mass, radius, teff, exposure,  wn = None):
    
    # mass and radius in solar units 
    
    grav_const = 6.67430 * 10**(-11)
    solar_mass = 1.898 * 10**30
    solar_radius = 696000000
    
    tau1 = 0.03172716039422788
    tau2 = 1.0526823143934547
    sig1 =  0.32897928376431523
    sig2 = 0.7519654995360336
    
    Q_sun = 5.47#np.exp(2.43825647)
    S_sun =  0.00012#np.exp(-10.77462203) #*  86400
    nu_sun =  273.22#np.exp(7.44024772)/(2*np.pi)
    
    #nu_sun = (1/(3.66*10**(-3)))
    
    exposure = exposure / 86400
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
            sims_P = p_scaling(t, mass, radius, teff, exposure, nu_sun, Q_sun, S_sun )
            sims_rv += sims_P[0]
            P_sims += sims_P[0]
            params_all.append(sims_P[1])
            params_all.append(sims_P[2])
            params_all.append(sims_P[3])
            
            params_osc.append(sims_P[4])
            params_osc.append(sims_P[5])
        if components[i_comp] == 'SG':
            sims_SG = gran_scaling(t, mass, radius, teff, g,  exposure, tau2, sig2)
            sims_rv += sims_SG[0]
            SG_sims += sims_SG[0]
            params_all.append(sims_SG[1])
            params_all.append(sims_SG[2])
            params_fish.append(sims_SG[1])
            params_fish.append(sims_SG[2])
        if components[i_comp] == 'G':
            sims_G = gran_scaling(t, mass, radius, teff, g,  exposure, tau1, sig1)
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
    return sims_rv, G_sims, SG_sims, P_sims, params_fish

def run_test(texp=300):
    tspan = 2 # days
    tstep = 1 # minutes
    t = np.arange(0,tspan,tstep/(24*60)) #in minutes
    v_test, rv_G, rv_SG, rv_P, params_fish = comp_sim(t, ['SG', 'G', 'P'], 1.0, 1.0, 5775, texp, wn = None)
    print(np.std(rv_G),'G')
    print(np.std(rv_SG),'SG')
    print(np.std(rv_P),'p')













