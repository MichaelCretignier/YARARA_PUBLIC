import os
import pickle
import sys

import matplotlib.pylab as plt
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from tqdm import tqdm
from xgboost import XGBRegressor

import my_functions as myf

cwd = os.getcwd()

os.makedirs(cwd+'/database/ATMOS', exist_ok=True)

#YARARA ATMOSPHERIC MODELS

X3 = pd.read_csv(cwd+'/Material_compile/XGB_train_atmos.csv',index_col=0)

means = np.mean(X3,axis=0)
X3 -= means
stds = np.std(X3,axis=0)
X3 /= stds

undersample = np.array(X3.loc[(X3['teff']*stds['teff']+means['teff']>7500)|(X3['feh']*stds['feh']+means['feh']<-0.75)])
randval = np.random.randn(5,np.shape(undersample)[1])*0.03
rando = pd.DataFrame(np.vstack([u+randval for u in undersample]),columns=X3.keys())

X3 = pd.concat([X3,rando],axis=0).reset_index(drop=True)

def fit_xgb(
        ft=['teff','feh','logg'], 
        tg=['Ha EW','NaD EW','MgI EW','Hb EW','FeIU EW','FeIS EW','FeIIS EW','TiI EW','VI EW','MnI EW','NdII EW','TiII EW','CaH EW'], 
        save=[], 
        max_depths=np.arange(1,10), 
        n_estimators=np.arange(10,101,10), 
        learning_rates=[0.1], 
        kmeans_n=5,
        Plot=False, 
        model='Regressor',
        save_model=False,
        random_state=42,
        mask = None,
        save_model_ext=''):

    features = X3[tg].copy()
    targets = X3[ft].copy()

    if mask is not None:
        features = features[mask]
        targets = targets[mask]

    X_train, X_test, y_train, y_test = train_test_split(features, targets, test_size=0.25, random_state=random_state)

    print(np.shape(X_train),np.shape(X_test))

    for max_depth in tqdm(max_depths):
        for n_estimator in n_estimators:
            for learning_rate in learning_rates:
                if model=='Regressor':
                    xgb_regressor = XGBRegressor(tree_method='hist',max_depth=max_depth, n_estimators=n_estimator, learning_rate=learning_rate)
                    multioutput_regressor = MultiOutputRegressor(xgb_regressor)
                elif model=='GP':
                    xgb_regressor = GaussianProcessRegressor()
                    multioutput_regressor = MultiOutputRegressor(xgb_regressor)
                elif model=='Kmeans':
                    multioutput_regressor = KNeighborsRegressor(n_neighbors=kmeans_n)
                multioutput_regressor.fit(X_train, y_train)

                y_pred = multioutput_regressor.predict(X_test)
                y_pred = pd.DataFrame(y_pred,columns=ft)

                y_pred2 = multioutput_regressor.predict(X_train)
                y_pred2 = pd.DataFrame(y_pred2,columns=ft)

                p = []
                for n,f in enumerate(ft):
                    std1 = myf.mad(np.array(y_pred[f])-np.array(y_test[f]))
                    std2 = myf.mad(np.array(y_pred2[f])-np.array(y_train[f]))       
                    p.append(np.round(std1,3))
                    p.append(np.round(std2,3))
                p.append(np.round(max_depth,3))
                p.append(np.round(n_estimator,3))
                p.append(np.round(learning_rate,3))
                save.append(np.hstack(p))
                if Plot:
                    y_pred*=stds ; y_pred2*=stds ; y_test*=stds ; y_train*=stds
                    y_pred+=means ; y_pred2+=means ; y_test+=means ; y_train+=means
                    fig = plt.figure(figsize=(6*len(ft),6))
                    if model=='Regressor':
                        fig.suptitle('# Tree = %.0f | Depth = %.0f | Eta = %.3f'%(n_estimator,max_depth,learning_rate))
                    elif model=='Kmeans':
                        fig.suptitle('# N_closest = %.0f'%(kmeans_n))

                    for n,f in enumerate(ft):
                        std1 = myf.mad(np.array(y_pred[f])-np.array(y_test[f]))

                        plt.subplot(1,len(ft),n+1)
                        plt.scatter(np.array(y_test[f]),np.array(y_pred[f]),label='test')
                        plt.scatter(np.array(y_train[f]),np.array(y_pred2[f]),s=10,label='train')
                        ax = plt.gca()
                        xlim = ax.get_xlim()
                        ylim = ax.get_ylim()
                        plt.plot([xlim[0],ylim[1]],[xlim[0],ylim[1]],color='k')

                        plt.title(r'$\Delta$'+f+' = %.3f'%(std1))
                        plt.xlabel(f+'_literature')
                        plt.ylabel(f+'_pred')
                        plt.legend(loc=2)

    # Assuming model has been fitted and X_test, y_test are the test sets
    if model=='Regressor':
        perm_importances = [permutation_importance(est, X_test, np.array(y_test)[:, i]) for i, est in enumerate(multioutput_regressor.estimators_)]
        perm_importances = [p['importances_mean'] for p in perm_importances]

        feature_importances = [est.feature_importances_ for est in multioutput_regressor.estimators_]
        plt.figure(figsize=(18,6))
        plt.subplot(2,1,1)
        plt.plot(np.array(feature_importances).T)
        plt.xticks(np.arange(len(tg)),tg)
        plt.subplot(2,1,2)
        plt.plot(np.array(perm_importances).T)
        plt.xticks(np.arange(len(tg)),tg)

    if save_model:
        plt.savefig(cwd+'/database/ATMOS/YARARA_atmospheric_uncertainties%s.pdf'%(save_model_ext))
        model = {'model':multioutput_regressor,'mean':means,'std':stds}
        pickle.dump(model,open(cwd+'/Material/xgb_model_yarara_atmos%s.p'%(save_model_ext),'wb'))
        print('\n [INFO] Static product %s created! \n'%(cwd+'/Material/xgb_model_yarara_atmos%s.p'%(save_model_ext)))

    t = pd.concat([y_test,y_train])
    t2 = pd.concat([y_pred,y_pred2])
    t = t-np.array(t2)
    t /= np.std(t,axis=0)
    mask = np.sum(abs(t)>3,axis=1)
    mask = mask<1
    mask = np.array(mask.sort_index())

    return save, mask

tg = ['Ha EW','NaD EW','MgI EW','Hb EW','FeIU EW','FeIS EW','FeIIS EW','TiI EW','VI EW','MnI EW','NdII EW','TiII EW','CaH EW','Z EW']
tg_phot = ['FeIU EW','FeIS EW','FeIIS EW','TiI EW','VI EW','MnI EW','NdII EW','TiII EW','CaH EW','Z EW']

#final selected_model

dust,mask = fit_xgb(model='Kmeans', kmeans_n=10, max_depths = [3], n_estimators = [60], learning_rates = [0.1], ft=['teff','feh','logg'], Plot=True, save_model=False, tg = tg, random_state=42)
dust = fit_xgb(mask=mask, model='Kmeans', kmeans_n=10, max_depths = [3], n_estimators = [60], learning_rates = [0.1], ft=['teff','feh','logg'], Plot=True, save_model=True, tg = tg, random_state=42)

dust,mask = fit_xgb(model='Kmeans',kmeans_n=10, max_depths = [3], n_estimators = [60], learning_rates = [0.1], ft=['teff','feh','logg'], Plot=True, save_model=False, tg = tg_phot,save_model_ext='_phot', random_state=42)
dust = fit_xgb(mask=mask, model='Kmeans',kmeans_n=10, max_depths = [3], n_estimators = [60], learning_rates = [0.1], ft=['teff','feh','logg'], Plot=True, save_model=True, tg = tg_phot,save_model_ext='_phot', random_state=42)


#####

df = pd.read_csv(cwd+'/Material_compile/XGB_train_atmos_FluxD.csv',index_col=0)
ft = ['teff','feh']
tg = ['FluxD_P05','FluxD_P10','FluxD_P15','FluxD_P20','FluxD_P25']

features = df[tg].copy()
targets = df[ft].copy()
X_train, X_test, y_train, y_test = train_test_split(features, targets, test_size=0.1, random_state=42)
multioutput_regressor = KNeighborsRegressor(n_neighbors=10)
multioutput_regressor.fit(X_train, y_train)
y_pred = multioutput_regressor.predict(X_test)
y_pred = pd.DataFrame(y_pred,columns=ft)
y_pred2 = multioutput_regressor.predict(X_train)
y_pred2 = pd.DataFrame(y_pred2,columns=ft)
#plt.scatter(np.array(y_test),np.array(y_pred))

model = {'model':multioutput_regressor}
pickle.dump(model,open(cwd+'/Material/xgb_model_yarara_atmos_FluxD.p','wb'))
print('\n [INFO] Static product %s created! \n'%(cwd+'/Material/xgb_model_yarara_atmos_fluxD.p'))


