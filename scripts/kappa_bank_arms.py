"""kappa (true statistics, sigma_b^2 = 0.0072) of the precoders stored in MOB2 banks, update-weighted, seeds 101-116.
Run from the gpu-host-2 experiment root: python kappa_bank_arms.py"""
import pathlib as _pl; ROOT = _pl.Path(__file__).resolve().parents[1]; from pathlib import Path
import pathlib

import sys, json, numpy as np
sys.path.insert(0, 'src')
from scipy.special import j0
from common import C, R
from mobility import trajectory
from channels import cdl_geometry, tdl_cov
lam = C['light_speed_mps'] / C['carrier_hz']; n = C['epochs'] * (50000 // C['batch']); nf = (n + 99) // 100; s2 = 8 * C['backward_noise_std'] ** 2
arms = ['wiener', 'pred_mf', 'unitary_stat', 'phase_stat', 'wiener_est64', 'pred_mf_est64', 'unitary_stat_est64', 'wait_best', 'none']
acc = {a: [] for a in arms}; ee = {a: [] for a in arms}; W = []
for seed in range(51024101, 51024117):
    z = np.load(R / 'results' / 'banks' / f'MOB2_{seed}.npz'); st = json.load(open(R / 'results' / 'banks' / f'MOB2_{seed}_stats.json'))['blocks']
    v, th, env = trajectory(seed, nf); geo = {p: cdl_geometry(seed, p) for p in 'ABC'}; ctdl = tdl_cov()
    for b in range(nf):
        def cov(dd):
            if env[b] == 'TDL': return ctdl, j0(2 * np.pi * dd) * ctdl
            g = geo[env[b]]; nu = g['nu_x'] * np.cos(th[b]) + g['nu_y'] * np.sin(th[b])
            return (g['ar'] * g['pr']) @ g['ar'].conj().T, (g['ar'] * (g['pr'] * np.exp(2j * np.pi * dd * nu))) @ g['ar'].conj().T
        c00, c10 = cov(st[b]['d_lambda']); W.append(st[b]['updates'])
        for a in arms:
            M = z['M_' + a][b]
            if a == 'wait_best' and z['W_wait_best'][b]: c00_, c10_ = cov(st[b]['dstar_lambda'])
            else: c00_, c10_ = c00, c10
            e = np.real(np.trace(M.conj().T @ (c00_ + s2 * np.eye(4)) @ M))
            ee[a].append(float(np.sqrt(e / np.trace(c00_).real)))
            acc[a].append(float(np.real(np.trace(c10_.conj().T @ M)) / np.sqrt(np.trace(c00_).real * e)))
W = np.array(W, float); out = {a: round(float(np.average(acc[a], weights=W)), 3) for a in arms}
out['sqrt_e'] = {a: round(float(np.average(ee[a], weights=W)), 3) for a in arms}
print(json.dumps(out)); json.dump(out, open(pathlib.Path(__file__).resolve().parents[1]/'out'/'kappa_bank_arms.json', 'w'))
