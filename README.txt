[Install]

YARARA can be quite complex to install since it is based on several Python Libraries + C code compilation. 
It's recommended to create a Python environment since library versioning will likely break your main install or won't run at all.

[CONDA Environment] 

--OLD INSTALL (Intel Chip)-- 
conda create -n yarara python=3.8.8 \
conda activate yarara \

--NEW INSTALL (Mac M4 Chip)-- 
conda create -n yarara python=3.13.5 \
conda activate yarara \

[IPython]

YARARA has been designed and thought to be launched in IPython and not the Python shell.
This guarantees an easier debugging of the code.

Be sure you have:

Ipython 7.22.0 (for an old Python 3.8.8, old Mac Intel Chip)
Ipython 9.5.0 (for a new Python 3.13.5, new Mac M4 Chip)

The versioning of the libraries can be found in: 
	
	1) requirement_3.8.8.txt (for an old Python 3.8.8, old Mac Intel Chip)
	1) requirement_3.13.5.txt (for a new Python 3.13.5, new Mac M4 Chip)

Do not install them all in one with the requirement.txt command line, 
but rather follows the steps below.

Here is a step-by-step guide.


Open an IPython shell and launch the following code one after the next,
until all the libraries are downloaded:

1) run my_functions.py
2) run TCS_main.py
3) run my_classes.py
4) run my_rassine_tools.py

Finally, some static products of the code need to be produced with your local installation:

5) run yarara_compile.py

[Special libraries C compilation]

Two libraries are C (GLS periodogram and LBL RVs) that require an C compilation. 
Without it, these lines of code won't work:

import functions_py3 as f3
import calculate_RV_line_by_line3 as calculate_RV_line_by_line

1) Change the path to point to your numpy directory:
	a) setup_periodogram_new.py
	b) setup_calculate_RV_line_by_line_Bouchy.py

In a terminal:

2) python setup_periodogram_new.py build
3) Move the ./build/*/periodogram_new3.cpython*.so file created in the Python directory

Repeat 2 and 3 for the LBL RVs. 


[Acknowledgements]

YARARA was developed and explained in Cretignier et al. 2021
Further development of the code was explained in Stalport et al. 2023
The Stellar atmospheric parameters retrieval was developed in Cretignier et al. 2024

As described in Cretignier et al. 2023:
	- Products obtained by correcting the spectra are called YARARA V1 (YV1) 
	- Products obtained by correcting spectra + time-domain are called YARARA V2 (YV2) 

YARARA included several other codes that have been linked to it:
Users don't need to install them since most are stand-alone directories already saved in YARARA.


1) ARDENT (Stalport et al. 2025)

2) ARVE (Al Moullah et al. 2025) [https://pypi.org/project/arve/]

3) GPRV (O'Sullivan et al. 2026) 

4) Kepmodel (Delisle et al. 2016) [https://www.astro.unige.ch/~delisle/kepmodel/doc/]

5) KITCAT (Cretignier et al. 2020a)

6) LBL RVs (Dumusque 2018)

7) L1 periodogram (Hara et al. ?) [https://github.com/nathanchara/l1periodogram]

8) RASSINE (Cretignier et al. 2020b)


