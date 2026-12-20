"""
physics.py — the figure-eight solution of the three-body problem.

Three equal masses chase each other around one figure-eight curve forever
(Moore 1993; proved by Chenciner & Montgomery 2000). Initial conditions from
Simó. Because every body runs the same curve a third of a period apart, the
configuration repeats every T/3 with the bodies relabelled, which is what makes
a perfect, seamless animation loop possible.
"""
import numpy as np
from scipy.integrate import solve_ivp

T_PERIOD = 6.3259139829  # Simó
X1 = np.array([0.97000436, -0.24308753])
V3 = np.array([-0.93240737, -0.86473146])


def _rhs(t, s):
    p = s[:6].reshape(3, 2)
    v = s[6:].reshape(3, 2)
    a = np.zeros_like(p)
    for i in range(3):
        for j in range(3):
            if i != j:
                d = p[j] - p[i]
                a[i] += d / np.linalg.norm(d) ** 3
    return np.concatenate([v.ravel(), a.ravel()])


def orbit(n_samples=2048):
    """Positions of body 0 over one full period, sampled uniformly in time."""
    p0 = np.array([X1, -X1, [0.0, 0.0]])
    v0 = np.array([-V3 / 2, -V3 / 2, V3])
    s0 = np.concatenate([p0.ravel(), v0.ravel()])
    ts = np.linspace(0, T_PERIOD, n_samples, endpoint=False)
    sol = solve_ivp(_rhs, (0, T_PERIOD), s0, t_eval=ts, rtol=1e-12, atol=1e-12,
                    method="DOP853")
    return sol.y[:2].T.copy()  # (n, 2) body 0's path


_PATH = None


def bodies(phase):
    """Positions of the three bodies at loop phase in [0, 1).

    phase 0 -> 1 advances the system by T/3: one full visual cycle.
    Choreography: body k sits on the shared curve offset by k/3 of a period.
    """
    global _PATH
    if _PATH is None:
        _PATH = orbit()
    n = len(_PATH)
    out = []
    for k in range(3):
        u = ((phase + k) / 3.0) % 1.0 * n
        i0 = int(np.floor(u)) % n
        f = u - np.floor(u)
        out.append(_PATH[i0] * (1 - f) + _PATH[(i0 + 1) % n] * f)
    return np.array(out)


def curve():
    global _PATH
    if _PATH is None:
        _PATH = orbit()
    return _PATH
