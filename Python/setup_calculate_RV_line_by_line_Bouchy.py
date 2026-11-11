import os
import sys
from distutils.core import Extension, setup

gsl_path = sys.prefix

import numpy as np

gsl_include = os.path.join(gsl_path, "include")
gsl_lib = os.path.join(gsl_path, "lib")

gsl_1_include_dir = [gsl_include]
gsl_1_lib_dir = [gsl_lib]

if (sys.version_info > (3, 0)):
    print(3)
    module1 = Extension('calculate_RV_line_by_line3',
            include_dirs = ['.',np.get_include()+'/numpy/'] + gsl_1_include_dir,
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
