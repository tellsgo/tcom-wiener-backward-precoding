import sys,hashlib,numpy as np,glob,os,json
out={}
for p in sorted(glob.glob(sys.argv[1]+'/*.npz')):
    b=np.load(p); out[os.path.basename(p)]={k:hashlib.sha256(np.ascontiguousarray(b[k]).tobytes()).hexdigest() for k in ['H','Htest','C00','C10','unitary','phase']}
print(json.dumps(out))
