from distutils.core import setup, Extension
import os,sys
import numpy as np
import glob as glob

if (sys.version_info > (3, 0)):
    #python_include_dir = '/opt/miniconda3/envs/yarara/lib/python3.13/site-packages/numpy/core/include/numpy/'
    python_include_dir = np.get_include()+'/numpy/'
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

for file_to_remove in glob.glob('./periodogram_new3*.so'):
     os.remove(file_to_remove)
file_created = glob.glob('./build/*/periodogram_new3*.so')
os.system('mv '+file_created[0]+' ./')

print('\n\n [INFO] periodogram_new module successfully built.\n')