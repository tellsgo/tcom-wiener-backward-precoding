"""Batch 3 (2026-11-22, round-2 JUDGED M2.2): scale and learning-rate control for precoders from 64 estimated pilot pairs.
Writes figures/scale_control_est.json. Usage: python3 scale_control_est_summary.py <results/e2 dir>"""
import pathlib as _pl; ROOT = _pl.Path(__file__).resolve().parents[1]; from pathlib import Path
import pathlib

import sys, json, os, numpy as np
from scipy.stats import wilcoxon, t
D = sys.argv[1]
def acc(s, a, lr, n): return 100 * json.load(open(f'{D}/MOB_{s}_{a}_lr{lr}_{n}.json'))['final_acc']
def rms(s, a, lr, n):
    x = [json.loads(l) for l in open(f'{D}/MOB_{s}_{a}_lr{lr}_{n}.align.jsonl')]
    return float(np.sqrt(sum(v['nh'] ** 2 for v in x) / sum(v['nt'] ** 2 for v in x)))
def cmp(x, y):
    d = np.array(x) - np.array(y); h = t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(diff=float(d.mean()), ci=[float(d.mean() - h), float(d.mean() + h)], wins=int((d > 0).sum()), n=len(d), p=float(wilcoxon(d).pvalue))
S16, S8 = range(51024101, 51024117), range(51024109, 51024117)
out = {}
wf = [acc(s, 'wiener_est64', '0.05', 'frob') for s in S16]; mf = [acc(s, 'pred_mf_est64', '0.05', 'frob') for s in S16]
us = [acc(s, 'unitary_stat_est64', '0.05', 'spec') for s in S16]
out['frob'] = dict(wiener=float(np.mean(wf)), matched=float(np.mean(mf)), unitary=float(np.mean(us)), W_minus_M=cmp(wf, mf), W_minus_U=cmp(wf, us),
                   rms_ratio=dict(wiener=float(np.mean([rms(s, 'wiener_est64', '0.05', 'frob') for s in S16])), matched=float(np.mean([rms(s, 'pred_mf_est64', '0.05', 'frob') for s in S16]))))
for lr in ['0.025', '0.05', '0.1']:
    W, M, U = ([acc(s, a, lr, 'spec') for s in S8] for a in ['wiener_est64', 'pred_mf_est64', 'unitary_stat_est64'])
    out[f'lr{lr}'] = dict(wiener=float(np.mean(W)), matched=float(np.mean(M)), unitary=float(np.mean(U)), W_minus_M=cmp(W, M), W_minus_U=cmp(W, U))
json.dump(out, open(os.path.join(os.path.dirname(__file__), '..', 'out', 'scale_control_est.json'), 'w'), indent=1); print(json.dumps(out, indent=1)[:600])
