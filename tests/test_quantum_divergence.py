"""Deterministic test suite verifying Theorems 2.1, 3.1, 4.1, and 5.1 of ARR-2026-370BZRF4269PGV5C."""

import math
import numpy as np

from src.quantum_divergence import (
    belavkin_staszewski,
    depolarizing_channel,
    g_alpha,
    g_zero,
    h_chi2,
    h_hellinger,
    modular_spectral_bounds,
    operator_ratio_bounds,
    petz_chi2,
    quantum_hellinger_sq,
    rank_split_purity_bound,
    symmetric_chi2,
    trace_distance,
    uhlmann_fidelity,
    umegaki_relative_entropy,
    wyd_skew_divergence,
)


def _rand_state(rng: np.random.Generator, d: int, min_eig: float = 0.05) -> np.ndarray:
    X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = X @ X.conj().T + min_eig * np.eye(d)
    return H / np.trace(H)


def test_theorem_2_1_modular_petz_and_hellinger_sandwiches():
    """Verify two-sided Petz chi^2 and quantum Hellinger sandwiches for Umegaki D(rho||sigma)."""
    rng = np.random.default_rng(20261300)
    for _ in range(400):
        d = int(rng.integers(2, 6))
        rho = _rand_state(rng, d, 0.04)
        sig = _rand_state(rng, d, 0.04)
        km, kp = modular_spectral_bounds(rho, sig)
        D = umegaki_relative_entropy(rho, sig)
        c2 = petz_chi2(rho, sig)
        H2 = quantum_hellinger_sq(rho, sig)
        T = trace_distance(rho, sig)
        assert h_chi2(kp) * c2 - 1e-9 <= D <= h_chi2(km) * c2 + 1e-9
        assert h_chi2(km) * c2 <= c2 + 1e-9
        assert h_hellinger(km) * H2 - 1e-9 <= D <= h_hellinger(kp) * H2 + 1e-9
        assert H2 <= 2.0 * T + 1e-9


def test_theorem_3_1_belavkin_staszewski_and_chi2_ordering():
    """Verify tighter operator-ratio [m, M] sandwich for D_BS and chi^2_sym <= chi^2_Petz."""
    rng = np.random.default_rng(20261301)
    for _ in range(400):
        d = int(rng.integers(2, 6))
        rho = _rand_state(rng, d, 0.04)
        sig = _rand_state(rng, d, 0.04)
        km, kp = modular_spectral_bounds(rho, sig)
        m, M = operator_ratio_bounds(rho, sig)
        assert km - 1e-10 <= m <= M <= kp + 1e-10
        D_bs = belavkin_staszewski(rho, sig)
        D_um = umegaki_relative_entropy(rho, sig)
        c_sym = symmetric_chi2(rho, sig)
        c_petz = petz_chi2(rho, sig)
        assert c_sym <= c_petz + 1e-10
        assert D_um <= D_bs + 1e-9
        assert h_chi2(M) * c_petz - 1e-9 <= D_bs <= h_chi2(m) * c_petz + 1e-9
        assert D_um <= h_chi2(m) * c_petz + 1e-9


def test_theorem_4_1_symmetry_ratio_and_wyd_alpha_interpolation():
    """Verify g_0(1/x)=1/g_0(x), logarithmic symmetry ratio, and WYD alpha-family for alpha in (0,1)."""
    for x in (0.1, 0.25, 0.5, 2.0, 5.0, 20.0):
        assert abs(g_zero(x) * g_zero(1.0 / x) - 1.0) < 1e-12
    rng = np.random.default_rng(20261302)
    for _ in range(300):
        d = int(rng.integers(2, 6))
        rho = _rand_state(rng, d, 0.05)
        sig = _rand_state(rng, d, 0.05)
        km, kp = modular_spectral_bounds(rho, sig)
        D_rs = umegaki_relative_entropy(rho, sig)
        D_sr = umegaki_relative_entropy(sig, rho)
        assert g_zero(km) * D_sr - 1e-9 <= D_rs <= g_zero(kp) * D_sr + 1e-9
        for alpha in (0.25, 0.5, 0.75):
            Ia = wyd_skew_divergence(rho, sig, alpha)
            assert g_alpha(km, alpha) * Ia - 1e-9 <= D_rs <= g_alpha(kp, alpha) * Ia + 1e-9


def test_theorem_5_1_rank_split_purity_and_doeblin_compression():
    """Verify exact rank-split purity tightening vs Fuchs-van de Graaf and Doeblin channel compression."""
    # Rank-2 perturbation of maximally mixed state (exact attainment!)
    d = 8
    eps = 0.02
    rho = (1.0 - eps) * np.eye(d, dtype=complex) / d + eps * np.diag([1.0] + [0.0] * (d - 1))
    sig = (1.0 - eps) * np.eye(d, dtype=complex) / d + eps * np.diag([0.0, 1.0] + [0.0] * (d - 2))
    T = trace_distance(rho, sig)
    bnd, r_p, r_m = rank_split_purity_bound(rho, sig)
    fvg = math.sqrt(max(0.0, 1.0 - uhlmann_fidelity(rho, sig) ** 2))
    assert r_p == 1 and r_m == 1
    assert abs(T - eps) < 1e-12
    assert abs(bnd - eps) < 1e-12
    assert fvg / bnd > 1.9  # approaches sqrt(d/2) = 2.0 as eps -> 0

    # Doeblin channel on orthogonal pure states (D(rho||sigma) = +inf, output D finite & bounded)
    psi0 = np.diag([1.0, 0.0, 0.0, 0.0]).astype(complex)
    psi1 = np.diag([0.0, 1.0, 0.0, 0.0]).astype(complex)
    gamma = 0.2
    omega = np.diag([0.4, 0.3, 0.2, 0.1]).astype(complex)
    out0 = depolarizing_channel(psi0, gamma, omega)
    out1 = depolarizing_channel(psi1, gamma, omega)
    assert trace_distance(out0, out1) <= (1.0 - gamma) * trace_distance(psi0, psi1) + 1e-12
    D_out = umegaki_relative_entropy(out0, out1)
    cap = 2.0 * (1.0 - gamma) * h_hellinger(1.0 / (gamma * 0.1)) * trace_distance(psi0, psi1)
    assert D_out <= cap + 1e-9
