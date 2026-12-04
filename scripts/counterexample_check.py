"""Reviewer's two-antenna counterexample (TCOM v29 Sec. III-A), exact conditional moments, no Monte Carlo.
N_t=1, N_r=2, C00=I, C10=diag(0.9,0.1), sigma_b=0. Linear encoder s=w at w=1 (no forward noise), loss 1/2||h_f s - t||^2, t=(2,-9).
Backward signal h = h_b^H M delta (eq. 3 with sigma_b=0); E[h_b | h_f] = A h_f, A = C10 C00^{-1}; encoder update g_hat = h (J = identity)."""
import numpy as np
C00 = np.eye(2); C10 = np.diag([0.9, 0.1]); A = C10 @ np.linalg.inv(C00)
hf = np.array([1.0, 1.0]); t = np.array([2.0, -9.0]); s = 1.0
delta = hf * s - t                       # 2 dL/dy* for the squared loss = y - t
g = hf.conj() @ delta                    # true encoder gradient, h_f^H delta
def kappa(M): return np.real(np.trace(C10.conj().T @ M)) / np.sqrt(np.trace(C00).real * np.real(np.trace(M.conj().T @ C00 @ M)))
for name, M in [('identity M=I', np.eye(2)), ('Wiener M=C00^-1 C10', np.linalg.solve(C00, C10))]:
    mean_update = (A @ hf).conj() @ M @ delta        # E[h_b^H M delta | h_f]
    print(f'{name:22s} kappa {kappa(M):.4f}  E[g_hat|h_f] {mean_update:+.4f}  <g, E[g_hat]> {np.real(np.conj(g) * mean_update):+.4f}')
print('delta', delta, 'true gradient', g)
