import os
import sys
from distutils.core import Extension, setup

import numpy

gsl_1_include_dir = ['/home/astro/cretigni/Python/fit_lbl/gsl_lib/include/']
gsl_1_lib_dir = ['/home/astro/cretigni/Python/fit_lbl/gsl_lib/lib/']

gsl_1_include_dir = ['/srv/scratch/cretigni/Python/fit_lbl/gsl_lib/include/']
gsl_1_lib_dir = ['/srv/scratch/cretigni/Python/fit_lbl/gsl_lib/lib/']

gsl_1_include_dir = ['/home/astro/dumusque/uni/phd/DRS/install/include/'] #used because other did not work 26.07.24
gsl_1_lib_dir = ['/home/astro/dumusque/uni/phd/DRS/install/lib/']         #used because other did not work 26.07.24

gsl_1_include_dir = ['/Users/cretignier/Documents/Python/fit_lbl/gsl_lib/include/']
gsl_1_lib_dir = ['/Users/cretignier/Documents/Python/fit_lbl/gsl_lib/lib/']

if (sys.version_info > (3, 0)):
    print(3)
    macosx_python_include_dir = ['/Users/cretignier/opt/anaconda3/lib/python3.8/site-packages/numpy/core/include/numpy/']
    linux_python_include_dir = ['/Users/cretignier/opt/anaconda3/lib/python3.8/site-packages/numpy/core/include/numpy/']
    module1 = Extension('calculate_RV_line_by_line3',
            include_dirs = ['.',numpy.get_include()] + gsl_1_include_dir + macosx_python_include_dir + linux_python_include_dir,
            library_dirs = gsl_1_lib_dir,
            libraries = ['gsl','gslcblas'],
            sources = ['calculate_RV_line_by_line_Bouchy.c'])
else:
    macosx_python_include_dir = ['/System/Library/Frameworks/Python.framework/Versions/2.7/Extras/lib/python/numpy/core/include/numpy/','/Library/Python/2.7/site-packages/numpy/core/include/numpy/']
    linux_python_include_dir = ['/usr/lib64/python2.7/site-packages/numpy/core/include/','/usr/lib64/python2.6/site-packages/numpy/core/include/numpy/','/usr/lib/python2.3/site-packages/numpy/core/include/numpy/']
    module1 = Extension('calculate_RV_line_by_line',
            include_dirs = ['.'] + macosx_python_include_dir + linux_python_include_dir + gsl_1_include_dir,
            library_dirs = gsl_1_lib_dir,
            libraries = ['gsl','gslcblas'],
            sources = ['calculate_RV_line_by_line_Bouchy.c'])


setup (name = 'Calculate the RV of a line using the Bouchy method with a spectral line master',
        version = '1.0',
        description = '',
        ext_modules = [module1])
