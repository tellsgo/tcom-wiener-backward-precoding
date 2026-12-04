import os,math
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from common import C
class Block(nn.Module):
    def __init__(s,i,o,st):
        super().__init__();s.c1=nn.Conv2d(i,o,3,st,1,bias=False);s.b1=nn.BatchNorm2d(o);s.c2=nn.Conv2d(o,o,3,1,1,bias=False);s.b2=nn.BatchNorm2d(o)
        s.sh=nn.Sequential() if st==1 and i==o else nn.Sequential(nn.Conv2d(i,o,1,st,bias=False),nn.BatchNorm2d(o))
    def forward(s,x):return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x)))))+s.sh(x))
class Device(nn.Module):
    def __init__(s):
        super().__init__();s.stem=nn.Sequential(nn.Conv2d(3,64,3,1,1,bias=False),nn.BatchNorm2d(64),nn.ReLU())
        L=[];i=64
        for o,st in [(64,1),(64,1),(128,2),(128,1),(256,2),(256,1),(512,2),(512,1)]:L.append(Block(i,o,st));i=o
        s.layers=nn.Sequential(*L);s.fc=nn.Linear(512,2*C['nt']*C['uses'])
    def forward(s,x):
        z=s.fc(F.adaptive_avg_pool2d(s.layers(s.stem(x)),1).flatten(1)).view(-1,C['uses'],C['nt'],2)
        c=torch.complex(z[...,0],z[...,1]);n=c.flatten(1).norm(dim=1).clamp_min(1e-8)[:,None,None]
        return c/n*math.sqrt(C['uses'])
class Receiver(nn.Module):
    def __init__(s):super().__init__();s.net=nn.Sequential(nn.Linear(2*C['nt']*C['uses'],256),nn.ReLU(),nn.Linear(256,10))
    def forward(s,sh):return s.net(torch.cat([sh.real,sh.imag],-1).flatten(1))
class EnergyReceiver(nn.Module):
    """CSI-free terminal: per-antenna, per-use received energies only."""
    def __init__(s):super().__init__();s.net=nn.Sequential(nn.Linear(C['nr']*C['uses'],256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,10))
    def forward(s,y):return s.net(torch.log1p(y.abs()**2).flatten(1))
def cifar(root):
    z=np.load(os.path.join(root,'cifar10.npz'))
    x=np.concatenate([z['train_x'],z['test_x']]).astype(np.float32)/255;y=np.concatenate([z['train_y'],z['test_y']])
    m=x[:50000].mean((0,2,3),keepdims=True);sd=x[:50000].std((0,2,3),keepdims=True);x=(x-m)/sd
    return x[:50000],y[:50000],x[50000:],y[50000:]
def augment(xb,g):
    B=xb.shape[0];pad=F.pad(xb,(4,4,4,4),mode='reflect');i=torch.randint(0,9,(B,),generator=g,device=xb.device);j=torch.randint(0,9,(B,),generator=g,device=xb.device)
    idx=torch.arange(32,device=xb.device);rows=(i[:,None]+idx)[:,:,None];cols=(j[:,None]+idx)[:,None,:]
    out=pad[torch.arange(B,device=xb.device)[:,None,None],:,rows,cols].permute(0,3,1,2)
    flip=torch.rand(B,generator=g,device=xb.device)<.5;out[flip]=out[flip].flip(-1);return out
