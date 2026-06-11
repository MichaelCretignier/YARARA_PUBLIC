# YARARA (Yet Another RAssine Related Arborescence) v3.1415

<p align="center">
  <img src="logo.png" alt="Project logo" width="400">
</p>


## ① Contact Me

If you have any problem, please contact me at: michael.cretignier@physics.ox.ac.uk

## ② Description

YARARA is a code to process spectra time-series from S1D order-merged data level. 

The code includes the corrections of:

1) Stellar continuum (RASSINE)
2) Cosmics rays
3) Telluric lines
4) PSF variations
5) Ghosts
6) Interference pattern
7) Stellar activity 

The codes automatically provide: 

1) Clean spectra time-series
2) Clean CCFs
3) Curated tailored line selection (KitCat)
4) LBL RVs 
5) Clean RV time-series
6) Iterated GLS Keplerian fit
7) Stellar atmospheric parmeters (Teff, Logg, FeH, activity level - MHK)

As described in Cretignier et al. 2023:
	- Products obtained by correcting the spectra are called YARARA V1 (YV1) 
	- Products obtained by correcting spectra + time-domain are called YARARA V2 (YV2) 
	- Products obtained by correcting the spectra with activity injected back are called YARARA VA (YVA) 

YARARA includes:

1) a packaged version of [RASSINE](https://github.com/MichaelCretignier/Rassine_public)
2) a packaged version of [SNAKY](https://github.com/MichaelCretignier/SNAKY)
3) a packaged version of [FINCH](https://github.com/MichaelCretignier/FINCH)
4) a packaged version of [ARVE](https://pypi.org/project/arve/) (Al Moullah et al. 2025)
5) a packaged version of [L1 periodogram](https://github.com/nathanchara/l1periodogram) (Hara et al. 2017)
6) a packaged version of [Kepmodel](https://www.astro.unige.ch/~delisle/kepmodel/doc/) (Delisle et al. 2016)

## ③ Installation

YARARA can be quite complex to install since it is based on several Python Libraries + C code compilation. 
It is recommended to create a Python environment since library versioning will likely break your main install or won't run at all.

YARARA has been designed and thought to be launched in IPython and not the Python shell.
This guarantees an easier debugging of the code.

Be sure you have:

Ipython 7.22.0 (for an old Python 3.8.8, old Mac Intel Chip) \
Ipython 9.5.0 (for a new Python 3.13.5, new Mac M4 Chip)

The versioning of the libraries can be found in: 
	
	1) requirement_3.8.8.txt (for an old Python 3.8.8, old Mac Intel Chip)
	2) requirement_3.13.5.txt (for a new Python 3.13.5, new Mac M4 Chip)

Do not install them all in one with the requirement.txt command line, 
but rather follows the steps below.

Here is a step-by-step guide.

Move into the directory `Python/` and open an IPython shell:

```bash
cd ../YARARA_PUBLIC/Python/
ipython
```

Launch the following codes one after the next, and install the required library asked after each crash. until all the libraries are downloaded:


```python
run my_functions.py
run TCS_main.py
run my_classes.py
run my_rassine_tools.py
```

Finally, some static products of the code need to be produced with your local installation:


```python
run yarara_compile.py
```

## ④ Code C compilation

Two libraries are C (GLS periodogram and LBL RVs) that require an C compilation. 
Without it, these lines of code won't work:

```python
import functions_py3 as f3
import calculate_RV_line_by_line3 as calculate_RV_line_by_line
```

Change the path in `setup_periodogram_new.py` and `setup_calculate_RV_line_by_line_Bouchy.py` to point to your numpy directory.

Once path modified, run a terminal:

```bash
python setup_periodogram_new.py build
```

And move `./build/*/periodogram_new3.cpython*.so` file created in the Python directory

Repeat previous steps for `setup_calculate_RV_line_by_line_Bouchy.py`.


## ⑤ Citations

Please cite the relevant works:

- **YARARA (V2)** — [Cretignier et al. 2024] (https://ui.adsabs.harvard.edu/abs/2023A%26A...678A...2C/abstract)

- **YARARA (V1)** — [Cretignier et al. 2021] (https://ui.adsabs.harvard.edu/abs/2021A%26A...653A..43C/abstract)

- **RASSINE** — [Cretignier et al. 2020b] (https://ui.adsabs.harvard.edu/abs/2021A%26A...653A..43C/abstract)

- **Atmospheric parameters** — [Cretignier et al. 2024b](https://ui.adsabs.harvard.edu/abs/2024MNRAS.535.2562C/abstract)

- **MHK activity index** — [Cretignier et al. 2024a](https://ui.adsabs.harvard.edu/abs/2024MNRAS.527.2940C/abstract) + [Cretignier et al. 2024b](https://ui.adsabs.harvard.edu/abs/2024MNRAS.535.2562C/abstract)

- **VSINI** — Cretignier et al. (in prep.)