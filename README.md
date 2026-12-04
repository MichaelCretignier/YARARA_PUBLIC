# YARARA v3.14153

<p align="center">
  <img src="logo.png" alt="Project logo" width="400">
</p>


YARARA (Yet Another RAssine Related Arborescence) is a code to process spectra time-series from S1D order-merged data level. The code has been mainly optimized for HARPS and HARPS-N spectra, but can also work on other spectrograph such as ESPRESSO, SOPHIE, CORALIE to some extend.

## ① Contact Me

If you have any problem, please contact me at: michael.cretignier@physics.ox.ac.uk


Please cite the relevant works:

- **YARARA (V2)** — [Cretignier et al. 2024](https://ui.adsabs.harvard.edu/abs/2023A%26A...678A...2C/abstract)

- **YARARA (V1)** — [Cretignier et al. 2021](https://ui.adsabs.harvard.edu/abs/2021A%26A...653A..43C/abstract)

- **RASSINE** — [Cretignier et al. 2020b](https://ui.adsabs.harvard.edu/abs/2021A%26A...653A..43C/abstract)

- **Atmospheric parameters** — [Cretignier et al. 2024b](https://ui.adsabs.harvard.edu/abs/2024MNRAS.535.2562C/abstract)

- **MHK activity index** — [Cretignier et al. 2024a](https://ui.adsabs.harvard.edu/abs/2024MNRAS.527.2940C/abstract) + [Cretignier et al. 2024b](https://ui.adsabs.harvard.edu/abs/2024MNRAS.535.2562C/abstract)

- **VSINI** — Cretignier et al. (in prep.)

YARARA includes:

1) a packaged version of [RASSINE](https://github.com/MichaelCretignier/Rassine_public)
2) a packaged version of [SNAKY](https://github.com/MichaelCretignier/SNAKY)
3) a packaged version of [FINCH](https://github.com/MichaelCretignier/FINCH)
4) a packaged version of [ARVE](https://pypi.org/project/arve/) (Al Moullah et al. 2025)
5) a packaged version of [L1 periodogram](https://github.com/nathanchara/l1periodogram) (Hara et al. 2017)
6) a packaged version of [Kepmodel](https://www.astro.unige.ch/~delisle/kepmodel/doc/) (Delisle et al. 2016)
7) a packaged version of [ARDENT](https://github.com/manustalport/ardent) (Stalport et al. 2025)


## ② Description

<p align="center">
  <img src="ID_card.png" alt="Project logo" width="800">
</p>
<p align="center">
  <em>Example of the YARARA ID card for a star (TOI4499)</em>
</p>


The code includes the corrections at the spectral level of:

1) Stellar continuum (RASSINE)
2) Cosmics rays
3) Telluric lines
4) PSF variations
5) Ghosts
6) ThAr bleeding
7) Interference pattern
8) Stellar activity 

The codes automatically provides as output: 

1) Clean spectra time-series
2) Curated tailored line selection (KitCat)
3) Clean CCFs (Standards mask + KitCat)
4) LBL RVs 
5) Clean RV time-series (CCF + LBL)
6) Keplerian fit and planetary candidates with an iterated GLS
7) Stellar atmospheric parameters (Teff, Logg, FeH, Vsini, activity level - MHK)

All the informations being automatically summarized in the YARARA ID card.

As described in Cretignier et al. 2023:\
	- Products obtained by DRS and input of the pipeline are called YARARA V0 (YV0) \
	- Products obtained by correcting the spectra are called YARARA V1 (YV1) \
	- Products obtained by correcting spectra + time-domain are called YARARA V2 (YV2) \
	- Products obtained by correcting the spectra with activity injected back are called YARARA VA (YVA) \

## ③ Installation

### a) Download the code

*Git Clone / Download this GitHub repository on your own machine and move in the directory.*

```bash
cd .../GitHub/YARARA_PUBLIC/
```

### b) Download the Material repositories

*Download the `Material/` repository required for the code to run on Zenodo for [YARARA](https://zenodo.org/records/20662204) and [SNAKY](https://zenodo.org/records/20659152) using the install python code `yarara_install.py`*:

```bash
cd .../GitHub/YARARA_PUBLIC/Python/
python yarara_install.py
```

### c) Download the dependencies

*YARARA is based on several Python Libraries + C code compilation. 
It is recommended to create a Python environment since library versioning will likely break your main install or will not run at all.*

*YARARA has been designed and thought to be launched in `IPython` and not the Python shell.
This guarantees an easier debugging of the code.*

*Tested versions of the pipelines are:*

`Ipython 7.22.0` (for an old `Python 3.8.8`, old Mac Intel Chip) \
`Ipython 9.5.0` (for a new `Python 3.13.5`, new Mac M4 Chip)

*The versioning of the libraries can be found in:* 
	
	1) requirement_3.8.8.txt (for an old Python 3.8.8, old Mac Intel Chip)
	2) requirement_3.13.5.txt (for a new Python 3.13.5, new Mac M4 Chip)

*Start by creating a YARARA Conda environment:*

```bash
conda create -n yarara python=3.13.5
conda activate yarara
```

*Check if the `yarara` environment exists and is active:*

```bash
conda env list
```

*You can try to install all the libraries with the requirement.txt files, e.g.:* 

```bash
pip install -r requirements_3.13.5.txt
```

*After the dependencies installed, some static products of the code need to be produced with your local installation:*

```python
python yarara_compile.py
```

## ④ Code C compilation

<a id="flag_compile"></a>

*Two libraries are C (GLS periodogram and LBL RVs) that require a C code compilation. 
Without it, these lines of code won't work:*

```python
import functions_py3 as f3
import calculate_RV_line_by_line3 as calculate_RV_line_by_line
```

*Install GSL to compile the C codes later on*

```bash
conda install -c conda-forge gsl
```

*To create the .so file in the `/Python` directory, run in a terminal:*

```bash
python setup_periodogram_new.py build
```

```bash
python setup_calculate_RV_line_by_line_Bouchy.py build
```

## ⑤ Check the installation

*You can check that the code is fully installed launching the following `trigger_test.py` code (install any missing required library asked after each crash or complain of the code), until all the libraries are downloaded (check [C compilation](#flag_compile) for `ModuleNotFoundError: No module named` error):*


```bash
cd .../GitHub/YARARA_PUBLIC/Python/
ipython
```

```python
run trigger_test.py
```


## ⑥ Directory tree-architecture 

*YARARA uses a specific file tree architecture that can't be changed 
It follows a star → instrument nesting.*

*In Yarara, an instrument is considered as a spectrograph + a DRS versioning (see below):*

```bash
Yarara/
├── TOI4499/                 (e.g.)
├── HD128621/                (e.g.)
└── STARNAME/
    └── data/
        ├── e2ds/
        └── s1d/
            ├── HARPS03_3.5/     (e.g.)
            ├── HARPS03_3.3.6/   (e.g.)
            ├── HARPN_3.0.1/     (e.g.)
            └── SPECTRO_DRS/
                ├── DACE_TABLE/
                │   └── Dace_extracted_table.csv
                └── RAW/
                    └── *.fits
```

*The directory tree can be created using the following command line from `yarara_tree.py` with your `STARNAME` and yours `SPECTRO_DRS`:*

```bash
python yarara_tree.py -s STARNAME -i SPECTRO_DRS
```

## ⑦ Tutorial 

*The process is initialized by the input table `Dace_extracted_table.csv` that should be located in `Yarara/STARNAME/data/s1d/SPECTRO_DRS/DACE_TABLE/Dace_extracted_table.csv` and contains the minimal information required.*

*Those minimal informations are usually provided by standard DRS and extracted from the CCF.fits header including: 1) fileroots of spectra to process, 2) jdb time, 3) CCF RVs, 4) BERV, 5) RV Doppler shift to apply and so on (see the example with TOI4499).* 

*Open the DACE table of the TOI4499 dataset and update the path of the 'fileroot' columns to point correctly on your local machine*

```python
import pandas as pd
import os

cwd = os.getcwd()


file = pd.read_csv(cwd.replace('Python','')+'/Yarara/TOI4499/data/s1d/HARPN_3.0.1/DACE_TABLE/Dace_extracted_table.csv',index_col=0)

file['fileroot'] = [cwd.replace('Python','Yarara')+i.split('/Yarara')[-1] for i in file.fileroot.values]
file['already_processed'] = 0

file.to_csv(cwd.replace('Python','')+'/Yarara/TOI4499/data/s1d/HARPN_3.0.1/DACE_TABLE/Dace_extracted_table.csv')

```

*In principle, the `RAW/` does not need to be in `Yarara/` and can be everywhere, but I recommend it to make easier to share the data and code.*  

*Open a terminal and launch an IPython shell.* 

```bash
cd ../YARARA_PUBLIC/Python/
ipython
```

*YARARA is made of four steps:*

	1) The reading and processing of all the S1D *.fits spectra using RASSINE
	2) The YARARA initialisation (YV0)
	3) The creation of a master quiet spectrum by calling YV1 once
	4) The second iteration loop of YV1 followed by YV2

*Each step of this sequence are performed via a `trigger_INSTRUMENT.py` code inside `Python/`:*

```python
run trigger_yarara_INSTRUMENT.py -s STARNAME -b START_STAGE -e END_STAGE -D DRS
```

*A step cannot be launched without the previous ones.* 
*And all of them have to be launched individually (not packed in a single "main.py" python file)*

*As an example for the benchmark star:*

1) RASSINE:

```python
run trigger_yarara_harpn.py -s TOI4499 -b -1 -e -1 -D 3.0.1 -l 1
# -l options values (0 = unbinned, 1 = daily binned, 0.01 = 15 min binned)
```

2) YARARA initialisation:

```python
run trigger_yarara_harpn.py -s TOI4499 -b 0 -e 1 -D 3.0.1
```

3) YARARA first iterative loop:

```python
run trigger_yarara_harpn.py -s TOI4499 -b 2 -e 14 -D 3.0.1
```

4) YARARA second loop (main loop) with the `-r master` option specify to the code that the master spectrum (created in STAGE=14) has to be used. Start to `-b 3` and not `-b 2`:

```python
run trigger_yarara_harpn.py -s TOI4499 -b 3 -e 40 -D 3.0.1 -r master
```

*The second iteration loop start on stage 3 and not 2 since stage 2 is erasing the master spectrum produced in the first iteration loop.*

## ⑧ Updating the Keplerian signals, transit information and iterative processing

*In YARARA, large RV shift signals induced by massive planets or binaries have to be prefitted prior to YARARA since their signature on the spectra can become the dominant sources of dflux variations in the spectra time-series.*

*Once you are convinced a RV signal is induced by companions, this latter should be included in the static dictionary table `Python/database/KEPLERIAN/table_keplerians.p` of planetary signals by specifying its Keplerian parameters in a `pd.DataFrame`:*

```python
table_keplerians.p = {
  'TOI4499':                  p        k        e     peri        long     t0 status
    planet 1  145.7191  129.292  0.35529  295.548      38.355  55500      P
    planet 2  3.490212      2.0        0        0  296.046407  55500      C
    planet 3  5.538772      1.5        0        0   95.551365  55500      C
}
```

*The status is used to distinguish confirmed planetary-like signals (P) from candidates (C). Confirmed (P) signals will be used to shifts the spectra and those signals will therefore be missing from the spectra time series and CCFs. Candidates (C) are only used to be preserved in time-domain fit by including them in the vector basis.*


*Similarly, transit information can be provided to the dictionary table `Python/database/KEPLERIAN/table_transits.p` in order to display the information in the relevant plots.*

```python
table_transits.p = {'TOI4499': {'3.49-R2.1': [60338.925724], '5.54-R2.1': [60335.262371]}}
```

A transiting planet around the star X with period 3.49 days, 2.1 earth radius and observed T0 at 60338.925724 and 60342.415724 should be specified as `'X':{'3.49-R2.1': [60338.925724,60342.415724]}`.

## ⑩ Output files

1) `WORKSPACE/Analyse_ccf_saved.p` (CCF profiles)
2) `WORKSPACE/Analyse_libe_by_line_iter.p` (LBL RVs)
3) `WORKSPACE/Analyse_spectroscopy.p` (Master spectrum)
4) `WORKSPACE/FLUX/Flux_flux.p` (spectrum time-series)
5) `WORKSPACE/CONTINUUM/*.p` (yarara continuum time-series)
6) `STAR_INFO/ID_Card.png` (YARARA summary ID card)
7) `KEPLERIAN/STARNAME_*_timeseries.rdb` (final RV timeseries DACE compatible)

## Uninstall

<a id="flag_uninstall"></a>

*You can delete the yarara Python environment with:*

```bash
conda remove --name yarara --all
```
