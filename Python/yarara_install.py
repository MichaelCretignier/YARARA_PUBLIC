import os

dir_root = os.getcwd()

file_to_check_snaky = 'template_star_ATLAS_3800_7000.npy'
file_to_check_yarara = 'model_telluric.p'

check1 = False
check2 = False
check3 = False

#LOADING SNAKY

if not os.path.exists(dir_root+'/SNAKY/'):
    print('\n[ERROR] SNAKY/ directory is missing from your YARARA Python/ folder.\n')
    pouet

if os.path.exists(dir_root+'/Material_snaky/'+file_to_check_snaky):
    print('\n[INFO] SNAKY Material_snaky directory already exists. Delete it first to download it again.\n')
else:
    print('\n[INFO] Loading SNAKY Material_snaky directory (0.30Gb) from the Zenodo repository... Wait... ( ~ 1 min )\n')

    os.system("curl -L https://zenodo.org/records/20659152/files/Material_snaky.zip -o Material_snaky.zip && unzip -o Material_snaky.zip")

    os.system('rm -r __MACOSX/')
    if os.path.exists(dir_root+'/Material_snaky/'+file_to_check_snaky):
        os.system('rm Material_snaky.zip')
        os.system('mv Material_snaky/ SNAKY/')
        check1 = True
    else:
        print(' [ERROR] Unzip did not work for SNAKY Material. Unzip the directory by yourself and move it inside SNAKY/')

#LOADING YARARA

#Material.zip
if os.path.exists(dir_root+'/Material/'+file_to_check_yarara):
    print('\n[INFO] YARARA Material directory already exists. Delete it first to download it again.\n')
else:
    print('\n[INFO] Loading YARARA Material directory (4.76Gb) from the Zenodo repository... Wait... ( ~ 10 min )\n')
    
    os.system("curl -L https://zenodo.org/records/20662204/files/Material.zip -o Material.zip && unzip -o Material.zip")

    os.system('rm -r __MACOSX/')
    if os.path.exists(dir_root+'/Material/'+file_to_check_yarara):
        os.system('rm Material.zip')
        check2 = True
    else:
        print(' [ERROR] Unzip did not work for YARARA Material. Unzip the directory by yourself and move it inside YARARA/')

#STARNAME.zip
if os.path.exists(dir_root+'/Material/database/STARNAME'):
    print('\n[INFO] YARARA Material/database/STARNAME directory already exists. Delete it first to download it again.\n')
else:
    print('\n[INFO] Loading YARARA  Material/database/STARNAME directory (0.24Gb) from the Zenodo repository... Wait... ( ~ 1 min )\n')
    
    os.system("curl -L https://zenodo.org/records/20662204/files/STARNAME.zip -o STARNAME.zip && unzip -o STARNAME.zip")

    os.system('rm -r __MACOSX/')
    os.system('mv STARNAME/ database/')
    
    if os.path.exists(dir_root+'/database/STARNAME'):
        os.system('rm STARNAME.zip')
        check3 = True
    else:
        print(' [ERROR] Unzip did not work for YARARA STARNAME. Unzip the directory by yourself and move it inside YARARA/')


#ATMOS.zip
if os.path.exists(dir_root+'/Material/database/ATMOS'):
    print('\n[INFO] YARARA Material/database/ATMOS directory already exists. Delete it first to download it again.\n')
else:
    print('\n[INFO] Loading YARARA  Material/database/ATMOS directory (0.63Gb) from the Zenodo repository... Wait... ( ~ 1 min )\n')
    
    os.system("curl -L https://zenodo.org/records/24399703/files/ATMOS.zip -o ATMOS.zip && unzip -o ATMOS.zip")

    os.system('rm -r __MACOSX/')
    os.system('mv ATMOS/ database/')
    
    if os.path.exists(dir_root+'/database/ATMOS'):
        os.system('rm ATMOS.zip')
        check4 = True
    else:
        print(' [ERROR] Unzip did not work for YARARA ATMOS. Unzip the directory by yourself and move it inside YARARA/')


#FINAL CHECK AND LOG

if check1&check2&check3:
    print('\n[INFO] Material directories successfully installed!\n')
else:
    print('\n[ERROR] Material directories not installed.\n')

