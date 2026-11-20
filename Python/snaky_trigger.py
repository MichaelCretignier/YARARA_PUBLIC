"""
SNAKY — Spectroscopic Novel Analysis Kit of Yarara
"""

import getopt
import sys
import glob as glob
import pandas as pd
import os 
import numpy as np

cwd = os.getcwd()
root = '/'.join(cwd.split('/')[:-1])

if root+'/Python/SNAKY' not in sys.path:
    sys.path.append(root+'/Python/SNAKY') #Until SNAKY is pip installable
if root+'/Python/FINCH' not in sys.path:
    sys.path.append(root+'/Python/FINCH') #Until SNAKY is pip installable


def ram_variables():
    try:
        from pympler import asizeof

        sizes = []

        for name, obj in globals().items():
            try:
                size = asizeof.asizeof(obj)
                sizes.append((name, size))
            except:
                pass

        # sort largest → smallest
        sizes = sorted(sizes, key=lambda x: x[1], reverse=True)
        
        total = sum(size for _, size in sizes)

        print(f"\nTotal memory (locals): {total/1e6:.3f} MB\n")

        # Only first 15
        for name, size in sizes[:15]:
            percent = 100 * size / total if total > 0 else 0
            print(f"{name:30s} {size/1e6:10.3f} MB   ({percent:6.2f}%)")
    except:
        pass

ins = 'HARPS15_3.3.6'
star = 'HD128621'
sub_dico = 'matching_diff'
begin = 1
end = 14
debug = False
rs = None
prot = None
ra = 0.0
dec = 0.0
atmos_db = False
automatic_db = False
fig_ext = ''
nb_files_max = None

if len(sys.argv)>1:
    optlist,args =  getopt.getopt(sys.argv[1:],'i:s:b:e:H:S:a:A:P:R:f:r:d:N:')
    for j in optlist:
        if j[0] == '-s':
            star = j[1]     
        elif j[0] == '-S':
            sub_dico = j[1]
        elif j[0] == '-i':
            ins = j[1]
        elif j[0] == '-b':
            begin = int(j[1])
        elif j[0] == '-e':
            end = int(j[1])
        elif j[0] == '-H':
            debug = int(j[1])
        elif j[0] == '-a':
            atmos_db = bool(int(j[1]))
        elif j[0] == '-A':
            automatic_db = bool(int(j[1]))
        elif j[0] == '-P':
            prot = float(j[1])
        elif j[0] == '-R':
            rs = float(j[1])
        elif j[0] == '-f':
            fig_ext = j[1]
        elif j[0] == '-r':
            ra = float(j[1])
        elif j[0] == '-d':
            dec = float(j[1])
        elif j[0] == '-N':
            nb_files_max = int(j[1])

import src_snaky.run as snaky
from astropy.coordinates import SkyCoord

version = snaky.mym.__version__

output_dir = '/'.join(snaky.myv.ROOT_DIR.split('/')[0:-2])

files_yarara = glob.glob(output_dir+'/Yarara/'+star+'/data/s1d/'+ins+'/WORKSPACE/RASSINE_*.p')
files_snaky = glob.glob(output_dir+'/Snaky/'+star+'/data/s1d/'+ins+'/WORKSPACE/RASSINE_*.p')

if nb_files_max is not None:
    files_yarara = files_yarara[:nb_files_max]
    files_snaky = files_snaky[:nb_files_max]

if len(files_yarara)!=0:
    if not os.path.exists(output_dir+'/Yarara/'+star+'/data/s1d/'+ins+'/WORKSPACE/Analyse_summary.csv'):
        files_snaky = files_yarara.copy()
        files_yarara = []

print(' [INFO] %.0f spectra found in YARARA (%s,%s)'%(len(files_yarara),star,ins))
print(' [INFO] %.0f spectra found in SNAKY (%s,%s)'%(len(files_snaky),star,ins))

if (len(files_yarara)==0)&(len(files_snaky)!=0):
    files = files_snaky
    if ra==0.0:
        try:
            dace_table = pd.read_csv('/'.join(files[0].split('/')[:-2])+'/DACE_TABLE/Dace_extracted_table.csv',index_col=0)
            ra = np.nanmedian(dace_table['RA'])
            dec = np.nanmedian(dace_table['DEC'])
        except:
            coord = SkyCoord.from_name(star)
            ra = coord.ra.deg
            dec = coord.dec.deg
        print(' [INFO] %s stellar coordinates found: DEC=%.4f | RA = %.4f'%(star,dec,ra))
elif (len(files_yarara)!=0)&(len(files_snaky)==0):
    files = files_yarara
    os.system('rm -f '+output_dir+'/Snaky/'+star+'/data/s1d/'+ins+'/WORKSPACE/RASSINE_*.p')
else:
    files = []

snaky.myv.DEV = False
if debug==2:
    snaky.myv.DEV = True
    debug = False
    output_dir = output_dir+'/Snaky_test'
    print('\n ------ [PIPELINE] Pipeline launched in dev mode ------ \n')
elif debug==1:
    debug = True
    if fig_ext=='':
        snaky.myv.PRD_EXT = '_debug'
    output_dir = output_dir+'/Snaky_debug'
    print('\n ------ [PIPELINE] Pipeline launched in debug mode ------ \n')
else:
    debug = False
    output_dir = output_dir+'/Snaky'
    print('\n ------ [PIPELINE] Pipeline launched in user mode ------ \n')

os.makedirs(output_dir+'/database/%s/to_process_logs/'%(version), exist_ok=True)
os.makedirs(output_dir+'/database/%s/reduced/'%(version), exist_ok=True)

if (len(files_yarara)+len(files_snaky))!=0:
    if (end==14)&(begin==1):
        os.system('touch '+output_dir+'/database/%s/to_process_logs/%s_%s.txt'%(version,star,ins))

files = np.sort(files)

job = snaky.start()
job.set_output_dir(output_dir)
job.set_dataset(star, ins, files, sub_dico=sub_dico) 

job.set_star(ra=ra, dec=dec, prot=prot, rs=rs)

if (end==14)&(begin==1):
    job.warning_printed = 1
    job.reset(suppression='minimal')

job.reduce(
    begin = begin, 
    end = end, 
    automatic_db = automatic_db,
    atmos_db = atmos_db,
    copy_rassine_files = debug)

os.system('mv '+output_dir+'/database/%s/to_process_logs/%s_%s.txt'%(version,star,ins)+' '+output_dir+'/database/%s/reduced'%(version))