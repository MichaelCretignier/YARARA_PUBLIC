import numpy as np 
import scipy.optimize as op
#import emcee
#import corner
import matplotlib.pylab as plt
from scipy.interpolate import interp1d
import my_functions as myf 

"""The following function allows to compute the best fitting for a candidate function as well as the 
uncertainties with MCMC process. First enter your function in my_func and fix the different parameters. 
Then run the MCMC function. Eventually launch the FinalPlot function. You can also use the BestChi to find 
a fitting throught a chi^2 minimizing."""

directory_sample = 'Master/GraphiquesMCMC/'
#name_plot='vrad' #name needed for the txt and boxplot
name_txt =  'Planets'
savetxt = False

nwalkers = 10
chain_length = 100
param_file = 'guess_param_planet.txt'

ylabel = r'log $R^{\prime}_{HK}$'
xlabel = 'jdb'


def my_func(x, par):
    if np.shape(par[0])==(): 
        jitter, a, b, c = par[0], par[1], par[2], par[3]
    else:
        jitter, a, b, c = par[0]
    function = a*np.sin(2*np.pi*x/b+c)
    return function

def line(x, par):
    if np.shape(par[0])==(): 
        jitter, a, b = par[0], par[1], par[2]
    else:
        jitter, a, b = par[0]
    function=a*x+b
    return function

def gauss(x, *par):
    if np.shape(par[0])==(): 
        mu, sigma, amp, shift = par[0], par[1], par[2], par[3]
    else:
        mu, sigma, amp, shift = par[0]
    return amp*np.exp(-(x-mu)**2/(2*sigma**2))+shift

def Chicarre(par, x, y, yerr, name_func):
    yerr = np.where(yerr==0, 0.01, yerr) #arbitrar value to account if no errorbar precised
    sn_2 = yerr**2+par[0]**2
    Chi2 = (y-name_func(x, par))**2/sn_2+np.log(sn_2)
    return np.sum(Chi2)

def BestChi(x, y, yerr, name_func, Draw=True,guess_par=None):
    """Make a plot of the best paramater for my func in def_function.py and return the said parameters as first argument"""
    if guess_par == None:
        guess_par = np.loadtxt(param_file, delimiter=' | ', usecols=1)
    result = op.minimize(Chicarre, guess_par, args=(x, y, yerr, name_func), method='Powell')
    result2 = op.minimize(Chicarre, guess_par, args=(x, y, yerr, name_func), method='SLSQP')
    if result['fun']<result2['fun']: 
        ParChi = result["x"]
    else : 
        ParChi = result2["x"]
    if Draw==True:
        plt.errorbar(x, y, yerr=yerr, fmt='ko')
        xspace = np.linspace(np.min(x), np.max(x), 100)
        plt.plot(xspace, name_func(xspace, ParChi))
        plt.plot(xspace, name_func(xspace, guess_par), label=['initial guess'])
        plt.legend(loc=1)
    return ParChi

def Likelihood(x, y, yerr, par, name_func):
    Chi2 = Chicarre(par,  x,  y,  yerr, name_func)
    Lnlike = -0.5*Chi2
    return Lnlike

def lnprior(par, Prior):
    if all([Prior[2*j] < par[j] < Prior[2*j+1] for j in range(len(par))]):
        return 0.0
    return -np.inf

def lnprob(par, x, y, yerr, Prior, name_func):
    lp = lnprior(par, Prior)
    if not np.isfinite(lp):
        return -np.inf
    return lp + Likelihood(x, y, yerr, par, name_func)

def MCMC(x, y, yerr, name_func, True_param = '', name = '', infos = False, savegraph = True, color = 'b', output_dir = None):
    if output_dir == None:
        output_dir = directory_sample
    guess_par = np.loadtxt(param_file, delimiter=' | ', usecols=1)
    name_par = np.genfromtxt(param_file, delimiter=' | ', usecols=0, dtype='str')
    ParChi = BestChi(x, y, yerr, name_func, Draw=False)
    ParChi[0] = abs(ParChi[0])
    if ParChi[1]<0:
        ParChi[3] = ParChi[3]+np.pi ; ParChi[1]=abs(ParChi[1])
    if ParChi[2]<0:
        ParChi[3] = np.pi-ParChi[3] ; ParChi[2]=abs(ParChi[2])
    ParChi[3] = np.mod(ParChi[3], 2*np.pi)
    pri = np.loadtxt(param_file, delimiter=' | ', usecols=[2, 3])
    Prior=np.hstack(pri)
    
    ndim = len(guess_par)
    pos = [ParChi*np.exp(1e-2*np.random.randn(ndim)) for i in range(nwalkers)]
    
    sampler = emcee.EnsembleSampler(nwalkers, ndim, lnprob, args=(x, y, yerr, Prior, name_func))
    sampler.run_mcmc(pos, chain_length)
    samples = sampler.chain[:, int(chain_length/5):, :].reshape((-1, ndim))
    
    if infos==True:
        print('median : '+np.str(np.round(np.median(samples, axis=0), 2)))
        print('up(1sig) : +'+np.str(np.round(np.percentile(samples,84, axis=0)-np.percentile(samples, 50, axis=0), 2)))
        print('down(1sig) : -'+np.str(np.round(np.percentile(samples,50, axis=0)-np.percentile(samples, 16, axis=0), 2)))
        print('up(2sig) : +'+np.str(np.round(np.percentile(samples,97.5, axis=0)-np.percentile(samples, 50, axis=0), 2)))
        print('down(2sig) : -'+np.str(np.round(np.percentile(samples,50, axis=0)-np.percentile(samples, 2.5, axis=0), 2)))
    
    if savetxt==True:
        myf.savetxt(output_dir+'params_MCMC_'+name_txt+'.txt', samples, ' '.join(list(name_par)), ['%.4e']*len(guess_par))
    if savegraph==True:
        if True_param=='':
            fig = corner.corner(samples, labels = name_par, quantiles = [0.16, 0.5, 0.84], show_titles = True, title_kwargs = {"fontsize": 12})
        else:
            fig = corner.corner(samples, labels = name_par, truth_color = color, truths = True_param, quantiles=[0.16, 0.5, 0.84], show_titles = True, title_kwargs = {"fontsize": 12})
        fig.savefig(output_dir+name+"boxplot.png")
    plt.close()
    return samples

def FinalPlot(x, y, yerr, name_func, kind = 'samples', color='r', name='', mean=0):
    samples_par = np.loadtxt(directory_sample+'params_MCMC_'+name_txt+'.txt', delimiter = ' | ')
    xspace = np.linspace(np.min(x), np.max(x), 10*len(x))
    curves = np.array([name_func(xspace, samples_par[j, :]) for j in range(np.shape(samples_par)[0])])
    cubic_interp = interp1d(x, y, kind='cubic')
    cubic_results = cubic_interp(xspace)
    
    #residual fit
    
    plt.axes([0.10, 0.15, 0.85, 0.2])
    #plt.plot(xspace, cubic_results-np.median(np.array(curves), axis=0), color='k', alpha=0.7)
    plt.errorbar(x+mean, y - np.array([np.median(curves, axis=0)[myf.find_nearest(xspace, item)[0]] for item in x]), yerr=yerr,  fmt='ko', capsize=3)
    plt.axhline(y=0, xmin=np.min(xspace), xmax=np.max(xspace), linestyle=':', color='k')
    plt.tick_params(axis='x', direction='inout', top='on', length=7)
    plt.xlabel(xlabel, fontsize=14)
    plt.ylabel(r'$\mathcal{R}$', fontsize=14)
    ax =plt.gca()
    #main fit
    
    plt.axes([0.10, 0.35, 0.85, 0.6], sharex=ax)
    if kind == 'samples':
        for param in samples_par[np.random.randint(0, np.shape(samples_par)[0], 100), :]:
            plt.plot(xspace+mean, name_func(xspace, param), alpha=0.09, color='r')
    if kind == 'fill1':
        plt.fill_between(xspace, np.percentile(curves, 84, axis=0), np.percentile(curves, 16, axis=0), color = color, alpha = 0.4)
    if kind == 'fill2':
        plt.fill_between(xspace, np.percentile(curves, 97.5, axis=0), np.percentile(curves, 2.5, axis=0), color = color, alpha = 0.4)
    plt.plot(xspace+mean, np.median(curves, axis=0) , color='k', alpha=0.7)
    plt.errorbar(x+mean, y, yerr=yerr, fmt='ko', capsize=3)
    plt.tick_params(axis='x', direction='in', length=7, top='on', bottom='off', labelbottom='off')
    plt.ylabel(ylabel, fontsize=14)
    plt.savefig(directory_sample+name+"MCMCplot"+".png")
    
