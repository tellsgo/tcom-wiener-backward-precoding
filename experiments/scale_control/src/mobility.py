"""Random-mobility channel bank for CIFAR-10 over-the-air split learning.

Per block of `block_updates` updates the terminal has a motion state (speed, heading)
from a Gauss-Markov mobility model and an environment (TDL-A-like separable field or
3GPP CDL-A/B/C) from a sticky Markov chain. Within a block the terminal moves along its
heading. Each block redraws the small-scale field (new local area), as in the cell runs.
For every block and arm we store the correction M and whether the backward slot waits.
"""
import numpy as np
from scipy.special import j0
from scipy.optimize import brentq
from common import C, gen, dump
from channels import root, cdl_geometry, tdl_cov, stats

MOB = dict(alpha=0.7, mean_kmh=15.0, std_kmh=10.0, vmin_kmh=1.0, vmax_kmh=40.0,
           turn_std_rad=np.pi / 3, envs=['TDL', 'A', 'B', 'C'], stay=0.8,
           R0=0.5, G0=0.1)
ARMS = ['none', 'phase_stat', 'unitary_stat', 'wait', 'proposed', 'ceiling', 'pred_mf', 'pred_zf', 'wiener', 'CSI']


def first_neg_min(rho, drho, d):
    grid = np.linspace(d, d + 3, C['wait_search_points'])
    der = np.array([drho(x) for x in grid])
    ix = np.where((der[:-1] < 0) & (der[1:] >= 0))[0]
    roots = [brentq(drho, grid[i], grid[i + 1], xtol=1e-13) for i in ix]
    valid = [x for x in roots if rho(x) < 0]
    return valid[0] if valid else None


def trajectory(seed, nf):
    r = gen(seed, 'mobility')
    v = np.empty(nf); th = np.empty(nf); env = []
    a = MOB['alpha']; s = np.sqrt(1 - a * a)
    v[0] = np.clip(r.normal(MOB['mean_kmh'], MOB['std_kmh']), MOB['vmin_kmh'], MOB['vmax_kmh'])
    th[0] = r.uniform(-np.pi, np.pi); e = MOB['envs'][r.integers(4)]; env.append(e)
    for b in range(1, nf):
        v[b] = np.clip(a * v[b - 1] + (1 - a) * MOB['mean_kmh'] + s * MOB['std_kmh'] * r.normal(),
                       MOB['vmin_kmh'], MOB['vmax_kmh'])
        th[b] = th[b - 1] + MOB['turn_std_rad'] * r.normal()
        if r.uniform() > MOB['stay']:
            others = [x for x in MOB['envs'] if x != e]; e = others[r.integers(3)]
        env.append(e)
    return v, np.angle(np.exp(1j * th)), env


def make_bank_mob(seed, dest):
    dest.mkdir(parents=True, exist_ok=True); path = dest / f'MOB_{seed}.npz'
    if path.exists():
        return path
    n = C['epochs'] * (50000 // C['batch']); block = C['block_updates']; nf = (n + block - 1) // block
    lam = C['light_speed_mps'] / C['carrier_hz']
    v_kmh, th, env = trajectory(seed, nf)
    geo = {p: cdl_geometry(seed, p) for p in ['A', 'B', 'C']}
    ctdl = tdl_cov(); ftdl = root(ctdl)
    f = gen(seed, 'mob_fields'); te = gen(seed, 'mob_test')
    H = np.empty((n, 3, 4, 4), complex)
    M = {a: np.empty((nf, 4, 4), complex) for a in ARMS}
    W = {a: np.zeros(nf, bool) for a in ARMS}
    rows = []
    I = np.eye(4, dtype=complex)

    def cn(rr, shape):
        return (rr.normal(size=shape) + 1j * rr.normal(size=shape)) / np.sqrt(2)

    for b in range(nf):
        L = min(block, n - b * block); vms = v_kmh[b] / 3.6
        d = vms * C['tau_s'] / lam; step = vms * C['cycle_s'] / lam
        if env[b] == 'TDL':
            c00 = ctdl; c10 = j0(2 * np.pi * d) * c00
            rho = lambda x: float(j0(2 * np.pi * x))
            drho = lambda x, h=1e-7: (j0(2 * np.pi * (x + h)) - j0(2 * np.pi * (x - h))) / (2 * h)
        else:
            g = geo[env[b]]
            # nu_r: projection of the ray arrival direction on the heading (array along y)
            nu = g['nu_x'] * np.cos(th[b]) + g['nu_y'] * np.sin(th[b])
            pr = g['pr']; ar = g['ar']
            c00 = (ar * pr) @ ar.conj().T
            c10 = (ar * (pr * np.exp(2j * np.pi * d * nu))) @ ar.conj().T
            rho = lambda x, nu=nu, pr=pr: float(np.sum(pr * np.cos(2 * np.pi * x * nu)))
            drho = lambda x, nu=nu, pr=pr: float(-2 * np.pi * np.sum(pr * nu * np.sin(2 * np.pi * x * nu)))
        dw = first_neg_min(rho, drho, d)
        info, mu, mp = stats(c00, c10)
        R, P = info['R'], info['P']; G = P - R
        # arms
        M['none'][b] = I; M['CSI'][b] = I
        M['phase_stat'][b] = mp; M['unitary_stat'][b] = mu
        # prediction-based precoders, A = C10 C00^{-1}: matched to A, and inverting A^H; both scaled to ||M||_2 = 1
        Ap = c10 @ np.linalg.inv(c00); zf = np.linalg.pinv(Ap.conj().T, rcond=1e-6)
        M['pred_mf'][b] = Ap / np.linalg.norm(Ap, 2) if np.linalg.norm(Ap) > 0 else I
        M['pred_zf'][b] = zf / np.linalg.norm(zf, 2) if np.linalg.norm(zf) > 0 else I
        # normalized-alignment optimum: max Re tr(C10^H M) / sqrt(tr(M^H C00 M))  ->  M ∝ C00^{-1} C10
        wn = np.linalg.solve(c00, c10)
        M['wiener'][b] = wn / np.linalg.norm(wn, 2) if np.linalg.norm(wn) > 0 else I
        if dw is not None:
            M['wait'][b] = -I; W['wait'][b] = True
        else:
            M['wait'][b] = mu  # fallback: correction with the larger ceiling
        if R >= MOB['R0']:
            choice = 'phase'; M['proposed'][b] = mp
        elif G >= MOB['G0']:
            choice = 'unitary'; M['proposed'][b] = mu
        elif dw is not None:
            choice = 'wait'; M['proposed'][b] = -I; W['proposed'][b] = True
        else:
            choice = 'unitary_fallback'; M['proposed'][b] = mu
        # ceiling rule (Proposition 2): largest of the three ceilings, the cheapest
        # repair within 10% of the best (cost order: delay 0, phase N_r U, unitary N_r^2 U)
        cw = abs(rho(dw)) if dw is not None else -1.0
        best = max(R, P, cw)
        if cw >= 0.9 * best:
            cchoice = 'wait'; M['ceiling'][b] = -I; W['ceiling'][b] = True
        elif R >= 0.9 * best:
            cchoice = 'phase'; M['ceiling'][b] = mp
        else:
            cchoice = 'unitary'; M['ceiling'][b] = mu
        dd = dw if dw is not None else d
        # channels
        if env[b] == 'TDL':
            times = (np.arange(block)[:, None] * step + np.array([0, d, dd])).reshape(-1)
            tf = root(j0(2 * np.pi * (times[:, None] - times)))
            z = cn(f, (block * 3, 4, 4)); a = np.einsum('tu,uij->tij', tf, z)
            a = np.einsum('ri,tij->trj', ftdl, a)
            H[b * block:b * block + L] = a.reshape(block, 3, 4, 4)[:L]
        else:
            ph = f.uniform(-np.pi, np.pi, len(nu))
            loc = np.arange(L)[:, None] * step + np.array([0, d, dd])[None, :]
            z = np.exp(1j * (ph + 2 * np.pi * loc[..., None] * nu))
            H[b * block:b * block + L] = np.einsum('tkr,rij->tkij', z, g['kernel'])
        rows.append(dict(block=b, start_update=b * block, updates=L, env=env[b], speed_kmh=float(v_kmh[b]),
                         heading_rad=float(th[b]), d_lambda=float(d),
                         wait_d_lambda=None if dw is None else float(dw),
                         extra_wait_s=None if dw is None else float((dw - d) * lam / vms),
                         R=R, P=P, G=G, rho_at_wait=None if dw is None else rho(dw),
                         proposed=choice, ceiling=cchoice))
    # test channels: environment drawn uniformly
    Ht = np.empty((20, 4, 4), complex); tenv = []
    for t in range(20):
        e = MOB['envs'][te.integers(4)]; tenv.append(e)
        if e == 'TDL':
            Ht[t] = ftdl @ cn(te, (4, 4))
        else:
            g = geo[e]; ph = te.uniform(-np.pi, np.pi, len(g['pr']))
            Ht[t] = np.einsum('r,rij->ij', np.exp(1j * ph), g['kernel'])
    dump(dest / f'MOB_{seed}_stats.json', dict(mobility=MOB, seed=seed, blocks=rows, test_env=tenv))
    np.savez_compressed(path, H=H.astype(np.complex64), Htest=Ht.astype(np.complex64),
                        **{f'M_{a}': M[a] for a in ARMS}, **{f'W_{a}': W[a] for a in ARMS})
    return path
