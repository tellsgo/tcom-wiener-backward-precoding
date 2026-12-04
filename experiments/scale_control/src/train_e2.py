import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,json,math,time,sys,hashlib
import numpy as np,torch,torch.nn.functional as F
from common import C,R,dump,tseed,freeze_check
from base import Device,Receiver,cifar,augment
MODE={'ideal':False}
class OTA(torch.autograd.Function):
    @staticmethod
    def forward(ctx,s,hf,hr,nb,m,ideal):
        ctx.save_for_backward(hf,hr,nb,m);ctx.ideal=ideal
        return s@hf.T
    @staticmethod
    def backward(ctx,gy):
        hf,hr,nb,m=ctx.saved_tensors
        if ctx.ideal or MODE['ideal']:gx=gy@hf.conj()
        else:
            tx=gy@m.T;n=tx.flatten(1).norm(dim=1).clamp_min(1e-30)[:,None,None]
            gx=((tx/n)@hr.conj()+nb)*n
        return gx,None,None,None,None,None

def mmse(h,y,s2):
    hh=h.conj().T;m=torch.linalg.solve(hh@h+s2*torch.eye(4,device=h.device,dtype=h.dtype),hh)
    return y@m.T

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);ap.add_argument('--cell',required=True);ap.add_argument('--arm',required=True);ap.add_argument('--stage',required=True);ap.add_argument('--lr',type=float,default=None);ap.add_argument('--norm',default='spec',choices=['spec','frob']);ap.add_argument('--log_every',type=int,default=25);ap.add_argument('--bank_prefix',default='MOB');a=ap.parse_args()
    freeze_check();torch.set_num_threads(2);torch.backends.cudnn.benchmark=True
    # Original source did not enable TF32/mixed precision. Preserve FP32 training.
    seed=a.seed;dev='cuda';lr=a.lr if a.lr is not None else C['lr'];tag=f'{a.cell}_{seed}_{a.arm}_lr{lr:g}_{a.norm}';dest=R/'results'/a.stage;dest.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(tseed(seed,'init'));xt,yt,xv,yv=cifar(os.path.expanduser('~/data/cifar10_hf'))
    X=torch.tensor(xt,device=dev);Y=torch.tensor(yt,device=dev);V=torch.tensor(xv,device=dev);W=torch.tensor(yv,device=dev)
    bankpath=R/'results'/'banks'/f'{a.bank_prefix}_{seed}.npz'
    with np.load(bankpath) as bank:
        H=torch.tensor(bank['H'],device=dev);HX=torch.tensor(bank['Hx'],device=dev) if 'Hx' in bank.files else None;HT=torch.tensor(bank['Htest'],device=dev)
        MB=torch.tensor(bank['M_'+a.arm],device=dev,dtype=torch.complex64)
        if a.norm=='frob':
            fn=torch.linalg.matrix_norm(MB,ord='fro').clamp_min(1e-30)[:,None,None];MB=MB*(math.sqrt(MB.shape[-1])/fn)  # energy-matched: E||M delta||^2 = ||delta||^2 for isotropic delta, direction unchanged
        WB=bank['W_'+a.arm].astype(int).tolist()
    dv=Device().to(dev).to(memory_format=torch.channels_last);rx=Receiver().to(dev)
    init_hash=hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in list(dv.state_dict().values())+list(rx.state_dict().values()))).hexdigest()
    params=list(dv.parameters())+list(rx.parameters());opt=torch.optim.SGD(params,lr=lr,momentum=C['momentum'],weight_decay=C['weight_decay'])
    nbatch=50000//C['batch'];sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=C['epochs']*nbatch,pct_start=.15)
    def tg(role):
        g=torch.Generator(device=dev);g.manual_seed(tseed(seed,role));return g
    gb,ga,gn,gw=[tg(role) for role in ['batches','aug','fnoise','bnoise']]
    def cn(shape,std,g):return torch.complex(torch.randn(shape,generator=g,device=dev),torch.randn(shape,generator=g,device=dev))*(std/math.sqrt(2))
    def evaluate():
        dv.eval();rx.eval();gt=tg('test_noise');correct=0
        with torch.no_grad():
            for k,i in enumerate(range(0,10000,500)):
                h=HT[k];s=dv(V[i:i+500]);y=s@h.T+cn((len(s),C['uses'],4),.1,gt)
                correct+=(rx(mmse(h,y,.01)).argmax(1)==W[i:i+500]).sum().item()
        dv.train();rx.train();return correct/10000
    log=dict(bank_prefix=a.bank_prefix,stage=a.stage,cell=a.cell,seed=seed,arm=a.arm,lr=lr,norm=a.norm,log_every=a.log_every,epochs=[],init_hash=init_hash,bank=str(bankpath.relative_to(R)),torch=torch.__version__,gpu=torch.cuda.get_device_name(),pid=os.getpid())
    t0=time.time();k=0
    for ep in range(40):
        perm=torch.randperm(50000,generator=gb,device=dev);losses=[]
        for b in range(nbatch):
            ix=perm[b*128:(b+1)*128];xb=augment(X[ix],ga).contiguous(memory_format=torch.channels_last);yb=Y[ix]
            blk=k//C['block_updates'];m=MB[blk];hf=H[k,0];hr=(HX[k] if WB[blk] else H[k,1]) if a.arm=='wait_best' else H[k,2 if WB[blk] else 1];s=dv(xb)
            nb=cn((128,8,4),.03,gw);y=OTA.apply(s,hf,hr,nb,m,a.arm=='CSI')+cn((128,8,4),.1,gn)
            loss=F.cross_entropy(rx(mmse(hf,y,.01)),yb);opt.zero_grad(set_to_none=True)
            if a.arm!='CSI' and k%a.log_every==0:
                dp=list(dv.parameters());gh=torch.autograd.grad(loss,dp,retain_graph=True);MODE['ideal']=True
                try:gt=torch.autograd.grad(loss,dp,retain_graph=True)
                finally:MODE['ideal']=False
                ip=sum((u*v).sum() for u,v in zip(gt,gh)).item();nt=math.sqrt(sum((u*u).sum() for u in gt).item());nh=math.sqrt(sum((v*v).sum() for v in gh).item())
                with (dest/f'{tag}.align.jsonl').open('a') as f:f.write(json.dumps(dict(k=k,blk=blk,ip=ip,nt=nt,nh=nh,cos=ip/max(nt*nh,1e-30),loss=loss.item()))+'\n')
            loss.backward();opt.step();sched.step();k+=1
            if b%20==0:losses.append(loss.item())
        acc=evaluate();row=dict(epoch=ep+1,updates=k,test_acc=acc,train_loss_sampled=float(np.mean(losses)),wall_s=time.time()-t0)
        log['epochs'].append(row);print(json.dumps(row),flush=True)
        with (dest/f'{tag}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        assert all(torch.isfinite(p).all() for p in params),'nonfinite parameters'
        dump(dest/f'{tag}.partial.json',log)
    log.update(final_acc=acc,wall_s=time.time()-t0,epoch80=next((x['epoch'] for x in log['epochs'] if x['test_acc']>=.8),None),epoch90=next((x['epoch'] for x in log['epochs'] if x['test_acc']>=.9),None))
    dump(dest/f'{tag}.json',log)
    torch.save({'device':dv.state_dict(),'receiver':rx.state_dict(),'seed':seed,'cell':a.cell,'arm':a.arm},dest/f'{tag}.pt')
if __name__=='__main__':main()
