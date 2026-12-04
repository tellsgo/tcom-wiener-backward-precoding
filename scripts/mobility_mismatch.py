"""Statistics-only checks for the TCOM v29 blind review (JUDGED M5a, M3d), 16 mobility trajectories.
Usage: python3 mobility_mismatch.py <ext16 src dir>
M5a: kappa under the TRUE statistics of precoders designed from perturbed speed, perturbed heading,
     or sample covariances of N forward/backward pilot pairs (N independent channel columns per segment).
M3d: delay with the best phase and time inside a latency budget: max over d' in (d, d+v*L/lambda] of R(d').
All averages are update-weighted over segments, as in fig_mobility.py."""
import pathlib as _pl; ROOT = _pl.Path(__file__).resolve().parents[1]; from pathlib import Path
import pathlib

import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
from scipy.special import j0
from common import C
from mobility import trajectory
from channels import cdl_geometry, tdl_cov
lam = C['light_speed_mps'] / C['carrier_hz']; n = C['epochs'] * (50000 // C['batch']); nf = (n + 99) // 100
s2 = 8 * C['backward_noise_std'] ** 2                                  # effective per-use backward variance, 0.0072
rng = np.random.default_rng(20261121)
def stats(env, g, ctdl, v_kmh, th, d_extra=0.0):
    d = v_kmh / 3.6 * C['tau_s'] / lam + d_extra
    if env == 'TDL': return ctdl, j0(2 * np.pi * d) * ctdl
    nu = g['nu_x'] * np.cos(th) + g['nu_y'] * np.sin(th)
    return (g['ar'] * g['pr']) @ g['ar'].conj().T, (g['ar'] * (g['pr'] * np.exp(2j * np.pi * d * nu))) @ g['ar'].conj().T
def kappa(c00, c10, M):
    e = np.real(np.trace(M.conj().T @ (c00 + s2 * np.eye(4)) @ M))
    return 0.0 if e <= 0 else float(np.real(np.trace(c10.conj().T @ M)) / np.sqrt(np.trace(c00).real * e))
def designs(c00, c10):
    u, _, vh = np.linalg.svd(c10); A = c10 @ np.linalg.inv(c00)
    return dict(phase=np.exp(1j * np.angle(np.trace(c10))) * np.eye(4), unitary=u @ vh, matched=A,
                wiener=np.linalg.solve(c00 + s2 * np.eye(4), c10))
def sample(c00, c10, N):
    J = np.block([[c00, c10.conj().T], [c10, c00]]); w, V = np.linalg.eigh((J + J.conj().T) / 2)
    L = V * np.sqrt(np.maximum(w, 0)); z = (rng.standard_normal((8, N)) + 1j * rng.standard_normal((8, N))) / np.sqrt(2)
    x = L @ z; hf, hb = x[:4], x[4:]
    hb = hb + np.sqrt(0.01 / 2) * (rng.standard_normal(hb.shape) + 1j * rng.standard_normal(hb.shape))  # pilot noise, 20 dB
    hf = hf + np.sqrt(0.01 / 2) * (rng.standard_normal(hf.shape) + 1j * rng.standard_normal(hf.shape))
    return hf @ hf.conj().T / N, hb @ hf.conj().T / N
cases = ['true', 'speed+5%', 'speed+10%', 'heading+10deg', 'heading+20deg', 'pilots16', 'pilots64', 'pilots256']
K = {c: {k: [] for k in ['phase', 'unitary', 'matched', 'wiener']} for c in cases}; W = []
budgets = [0.025, 0.05]; DL = {b: [] for b in budgets}; Pl = []; Rl = []
ctdl = tdl_cov()
for seed in C['seeds']:
    v, th, env = trajectory(seed, nf); geo = {p: cdl_geometry(seed, p) for p in 'ABC'}
    st = json.load(open(str(ROOT/'results/mobility8/banks'/f'MOB_{seed}_stats.json')))['blocks']
    for b in range(nf):
        g = geo.get(env[b]); c00, c10 = stats(env[b], g, ctdl, v[b], th[b]); W.append(st[b]['updates'])
        for c in cases:
            if c == 'true': d00, d10 = c00, c10
            elif c.startswith('speed'): d00, d10 = stats(env[b], g, ctdl, v[b] * (1 + int(c[6:-1]) / 100), th[b])
            elif c.startswith('heading'): d00, d10 = stats(env[b], g, ctdl, v[b], th[b] + np.deg2rad(int(c[8:-3])))
            else: d00, d10 = sample(c00, c10, int(c[6:]))
            for k, M in designs(d00, d10).items(): K[c][k].append(kappa(c00, c10, M))
        Pl.append(np.linalg.svd(c10, compute_uv=False).sum() / np.trace(c00).real); Rl.append(abs(np.trace(c10)) / np.trace(c00).real)
        for B in budgets:
            ext = np.linspace(0, v[b] / 3.6 * B / lam, 400)[1:]
            DL[B].append(max(abs(np.trace(stats(env[b], g, ctdl, v[b], th[b], e)[1])) / np.trace(c00).real for e in ext))
W = np.array(W, float); avg = lambda x: float(np.average(np.array(x), weights=W))
out = {c: {k: round(avg(K[c][k]), 3) for k in K[c]} for c in cases}
out['delay_best_phase_within_budget'] = {f'{int(B*1e3)}ms': round(avg(DL[B]), 3) for B in budgets}
out['zero_delay'] = {'R': round(avg(Rl), 3), 'P': round(avg(Pl), 3)}
print(json.dumps(out, indent=1))
