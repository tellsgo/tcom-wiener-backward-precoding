"""Batch 2 for the TCOM v29 blind review (JUDGED M3d, M5a). Builds MOB2_<seed>.npz = the original MOB bank
(H, M_*, W_* bit-identical, asserted) plus
  Hx[k]           : backward channel at d* (best |rho| within a 25 ms latency budget), for arm wait_best
  M/W_wait_best   : phase-only precoder exp(j arg rho(d*)) I, waits iff d* > d
  M_<arm>_est64   : wiener / unitary_stat / pred_mf designed from 64 noisy forward/backward pilot pairs per segment
TDL slot d* is sampled conditionally on the three existing slots with a separate random stream, so H is untouched."""
import numpy as np
from scipy.special import j0
from common import C, gen, dump
from channels import cdl_geometry, tdl_cov, root
import mobility as mb
BUDGET_S = 0.025; NPIL = 64; PIL_NOISE = 0.01
EXTRA = ['wait_best', 'wiener_est64', 'unitary_stat_est64', 'pred_mf_est64']
def psd_root(a):
    w, v = np.linalg.eigh((a + a.conj().T) / 2); assert w.min() > -1e-6 * max(1.0, w.max()), w.min()
    return (v * np.sqrt(np.maximum(w, 0))) @ v.conj().T
def norm2(x): n = np.linalg.norm(x, 2); return x / n if n > 0 else np.eye(4, dtype=complex)
def make_bank_mob2(seed, dest, orig_bank):
    dest.mkdir(parents=True, exist_ok=True); path = dest / f'MOB2_{seed}.npz'
    if path.exists(): return path
    O = dict(np.load(orig_bank))
    n = C['epochs'] * (50000 // C['batch']); block = C['block_updates']; nf = (n + block - 1) // block
    lam = C['light_speed_mps'] / C['carrier_hz']
    v_kmh, th, env = mb.trajectory(seed, nf)
    geo = {p: cdl_geometry(seed, p) for p in ['A', 'B', 'C']}
    ctdl = tdl_cov(); ftdl = root(ctdl)
    f = gen(seed, 'mob_fields'); fx = gen(seed, 'mob_wait_best'); fp = gen(seed, 'mob_pilots')
    H = np.empty((n, 3, 4, 4), complex); Hx = np.empty((n, 4, 4), complex)
    M = {a: np.empty((nf, 4, 4), complex) for a in EXTRA}; W = {a: np.zeros(nf, bool) for a in EXTRA}
    rows = []
    def cn(rr, shape): return (rr.normal(size=shape) + 1j * rr.normal(size=shape)) / np.sqrt(2)
    for b in range(nf):
        L = min(block, n - b * block); vms = v_kmh[b] / 3.6
        d = vms * C['tau_s'] / lam; step = vms * C['cycle_s'] / lam
        if env[b] == 'TDL':
            c00 = ctdl; c10 = j0(2 * np.pi * d) * c00
            rho = lambda x: float(j0(2 * np.pi * x)); drho = lambda x, h=1e-7: (j0(2 * np.pi * (x + h)) - j0(2 * np.pi * (x - h))) / (2 * h)
            rhoc = lambda x: complex(j0(2 * np.pi * x))
        else:
            g = geo[env[b]]; nu = g['nu_x'] * np.cos(th[b]) + g['nu_y'] * np.sin(th[b]); pr = g['pr']; ar = g['ar']
            c00 = (ar * pr) @ ar.conj().T; c10 = (ar * (pr * np.exp(2j * np.pi * d * nu))) @ ar.conj().T
            rho = lambda x, nu=nu, pr=pr: float(np.sum(pr * np.cos(2 * np.pi * x * nu)))
            drho = lambda x, nu=nu, pr=pr: float(-2 * np.pi * np.sum(pr * nu * np.sin(2 * np.pi * x * nu)))
            rhoc = lambda x, nu=nu, pr=pr: complex(np.sum(pr * np.exp(2j * np.pi * x * nu)))
        dw = mb.first_neg_min(rho, drho, d); dd = dw if dw is not None else d
        # best phase and time within the budget (d itself = no wait)
        grid = d + np.linspace(0, vms * BUDGET_S / lam, 801)
        mags = np.array([abs(rhoc(x)) for x in grid]); i = int(np.argmax(mags)); ds = float(grid[i])
        M['wait_best'][b] = np.exp(1j * np.angle(rhoc(ds))) * np.eye(4); W['wait_best'][b] = i > 0
        # estimated statistics from NPIL noisy pilot pairs
        J = np.block([[c00, c10.conj().T], [c10, c00]]); w, V = np.linalg.eigh((J + J.conj().T) / 2)
        x = (V * np.sqrt(np.maximum(w, 0))) @ cn(fp, (8, NPIL)); x = x + np.sqrt(PIL_NOISE) * cn(fp, (8, NPIL))
        hf, hb = x[:4], x[4:]; d00 = hf @ hf.conj().T / NPIL; d10 = hb @ hf.conj().T / NPIL
        u, _, vh = np.linalg.svd(d10); A = d10 @ np.linalg.inv(d00)
        M['wiener_est64'][b] = norm2(np.linalg.solve(d00, d10)); M['unitary_stat_est64'][b] = u @ vh; M['pred_mf_est64'][b] = norm2(A)
        # channels: identical draws to mobility.make_bank_mob, plus slot d*
        if env[b] == 'TDL':
            times = (np.arange(block)[:, None] * step + np.array([0, d, dd])).reshape(-1)
            tf = root(j0(2 * np.pi * (times[:, None] - times)))
            z = cn(f, (block * 3, 4, 4)); a = np.einsum('tu,uij->tij', tf, z)
            tx = np.arange(block) * step + ds
            K11 = j0(2 * np.pi * (times[:, None] - times)); K21 = j0(2 * np.pi * (tx[:, None] - times)); K22 = j0(2 * np.pi * (tx[:, None] - tx))
            G = K21 @ np.linalg.pinv(K11, rcond=1e-10, hermitian=True); Sc = K22 - G @ K21.T
            ax = np.einsum('tu,uij->tij', G, a) + np.einsum('tu,uij->tij', psd_root(Sc), cn(fx, (block, 4, 4)))
            H[b * block:b * block + L] = np.einsum('ri,tij->trj', ftdl, a).reshape(block, 3, 4, 4)[:L]
            Hx[b * block:b * block + L] = np.einsum('ri,tij->trj', ftdl, ax)[:L]
        else:
            ph = f.uniform(-np.pi, np.pi, len(nu))
            loc = np.arange(L)[:, None] * step + np.array([0, d, dd])[None, :]
            H[b * block:b * block + L] = np.einsum('tkr,rij->tkij', np.exp(1j * (ph + 2 * np.pi * loc[..., None] * nu)), g['kernel'])
            locx = np.arange(L) * step + ds
            Hx[b * block:b * block + L] = np.einsum('tr,rij->tij', np.exp(1j * (ph + 2 * np.pi * locx[:, None] * nu)), g['kernel'])
        rows.append(dict(block=b, updates=L, env=env[b], d_lambda=float(d), dstar_lambda=ds, extra_wait_s=float((ds - d) * lam / vms),
                         rho_abs_star=float(mags[i]), rho_abs_d=float(mags[0])))
    err = np.abs(H.astype(np.complex64) - O['H']).max()
    assert err <= 1e-5 * max(1.0, np.abs(O['H']).max()), ('H differs from original bank', err)
    dump(dest / f'MOB2_{seed}_stats.json', dict(seed=seed, budget_s=BUDGET_S, npil=NPIL, pilot_noise=PIL_NOISE, H_max_abs_diff=float(err), blocks=rows))
    np.savez_compressed(path, Hx=Hx.astype(np.complex64), **{k: v for k, v in O.items()},
                        **{f'M_{a}': M[a] for a in EXTRA}, **{f'W_{a}': W[a] for a in EXTRA})
    return path
