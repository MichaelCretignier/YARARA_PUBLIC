import os
import sys
import getopt

dir_root = os.getcwd()
dir_root = '/'.join(dir_root.split('/')[:-1])

starname = ''
instrument = ''

if len(sys.argv)>1:
    optlist,args =  getopt.getopt(sys.argv[1:],'s:i:')
    for j in optlist:
        if j[0] == '-s':
            starname = j[1]
        if j[0] == '-i':
            instrument = j[1]

if starname=='':
    print('[ERROR] Starname was not specified')
else:
    if instrument=='':
        print('[ERROR] Instrument was not specified')        
    else:
        path = dir_root+'/Yarara/%s/data/s1d/%s'%(starname,instrument)

        os.makedirs(path+'/DACE_TABLE',exist_ok=True)
        os.makedirs(path+'/RAW',exist_ok=True)

