from distutils.core import setup, Extension
import os,sys

#python_include_dir = '/Library/Python/2.6/site-packages/numpy/core/include/numpy'

if (sys.version_info > (3, 0)):
    python_include_dir = '/Users/cretignier/opt/anaconda3/lib/python3.8/site-packages/numpy/core/include/numpy/'
    #python_include_dir = '/home/astro/cretigni/anaconda3/lib/python3.8/site-packages/numpy/core/include/numpy/'
    module1 = Extension('periodogram_new3',
            include_dirs = [python_include_dir],
            libraries = ['m'],
            sources = ['periodogram_new.c'])
else:
    python_include_dir = '/System/Library/Frameworks/Python.framework/Versions/2.7/Extras/lib/python/numpy/core/include/numpy/'
    module1 = Extension('periodogram_new',
                        include_dirs = [python_include_dir],
                        libraries = ['m'],
                        sources = ['periodogram_new.c'])

setup (name = 'Lomb-Scargle periodogram',
        version = '1.0',
        description = '',
        ext_modules = [module1])
