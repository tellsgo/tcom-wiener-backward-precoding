import json,pathlib,hashlib,os
import numpy as np
R=pathlib.Path(__file__).resolve().parents[1]
C=json.loads((R/'configs/config.json').read_text())
def dump(p,x):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(p)
def gen(seed,role):
    role=int.from_bytes(hashlib.sha256(role.encode()).digest()[:4],'little')
    return np.random.Generator(np.random.Philox(np.random.SeedSequence(C['master_entropy'],spawn_key=(int(seed),role))))
def tseed(seed,role):return int(gen(seed,role).integers(0,2**62))
def freeze_check():
    for p,h in json.loads((R/'freeze.json').read_text())['hashes'].items():
        assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
