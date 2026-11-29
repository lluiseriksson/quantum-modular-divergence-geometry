"""Relative-modular quantum divergence sandwiches, WYD alpha-interpolation, and Doeblin contraction.

Reference verification code for ARR-2026-370BZRF4269PGV5C (Track AZ).
Author: Lluis Eriksson (Independent Researcher, Ostersund, Sweden).
License: MIT.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.linalg import inv, logm, sqrtm


# ---------------------------------------------------------------------------
# Scalar Moduli from Lemma 2.1 (Double Monotone Ratio Lemma)
# ---------------------------------------------------------------------------

def h_chi2(x: float) -> float:
    """Strictly decreasing modulus h(x) = (x ln x - (x - 1)) / (x - 1)^2, h(0)=1, h(1)=1/2."""
    if x <= 0.0:
        return 1.0
    if abs(x - 1.0) < 1e-8:
        t = x - 1.0
        return 0.5 - t / 6.0 + (t * t) / 12.0
    return (x * math.log(x) - (x - 1.0)) / ((x - 1.0) ** 2)


def h_hellinger(x: float) -> float:
    """Strictly increasing modulus h_tilde(x) = (x ln x - (x - 1)) / (sqrt(x) - 1)^2, h_tilde(0)=1, h_tilde(1)=2."""
    if x <= 0.0:
        return 1.0
    if abs(x - 1.0) < 1e-8:
        t = x - 1.0
        return 2.0 + t / 3.0 - (t * t) / 18.0
    return (x * math.log(x) - (x - 1.0)) / ((math.sqrt(x) - 1.0) ** 2)


def g_zero(x: float) -> float:
    """Strictly increasing symmetry modulus g_0(x) = (x ln x - (x - 1)) / ((x - 1) - ln x), g_0(1)=1."""
    if x <= 0.0:
        return 0.0
    if abs(x - 1.0) < 1e-8:
        t = x - 1.0
        return 1.0 + t / 3.0 - (t * t) / 18.0
    return (x * math.log(x) - (x - 1.0)) / ((x - 1.0) - math.log(x))


def g_alpha(x: float, alpha: float) -> float:
    """Strictly increasing WYD alpha-modulus g_alpha(x) for alpha in (0, 1), g_alpha(0)=alpha, g_alpha(1)=1."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    if x <= 0.0:
        return alpha
    if abs(x - 1.0) < 1e-8:
        t = x - 1.0
        return 1.0 + ((1.0 - alpha) / 3.0) * t
    num = x * math.log(x) - (x - 1.0)
    den = (1.0 - (x ** alpha) + alpha * (x - 1.0)) / (alpha * (1.0 - alpha))
    return num / den


# ---------------------------------------------------------------------------
# Quantum Divergences & Modular Spectral Ratios
# ---------------------------------------------------------------------------

def _hermitian_eigh(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    H = 0.5 * (A + A.conj().T)
    vals, vecs = np.linalg.eigh(H)
    return np.maximum(vals, 0.0), vecs


def _matrix_power_psd(A: np.ndarray, p: float) -> np.ndarray:
    vals, vecs = _hermitian_eigh(A)
    return (vecs * (vals ** p)) @ vecs.conj().T


def modular_spectral_bounds(rho: np.ndarray, sigma: np.ndarray) -> Tuple[float, float]:
    """Return (kappa_-, kappa_+) = (lambda_min(rho)/lambda_max(sigma), lambda_max(rho)/lambda_min(sigma))."""
    er, _ = _hermitian_eigh(rho)
    es, _ = _hermitian_eigh(sigma)
    return float(er[0] / es[-1]), float(er[-1] / es[0])


def operator_ratio_bounds(rho: np.ndarray, sigma: np.ndarray) -> Tuple[float, float]:
    """Return (m, M) = (lambda_min, lambda_max) of X = sigma^{-1/2} rho sigma^{-1/2}."""
    s_inv_half = _matrix_power_psd(sigma, -0.5)
    X = s_inv_half @ rho @ s_inv_half
    eX, _ = _hermitian_eigh(X)
    return float(eX[0]), float(eX[-1])


def umegaki_relative_entropy(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Umegaki quantum relative entropy D(rho || sigma) = Tr(rho (ln rho - ln sigma))."""
    vr, ur = _hermitian_eigh(rho)
    vs, us = _hermitian_eigh(sigma)
    log_r = (ur * np.where(vr > 1e-15, np.log(np.maximum(vr, 1e-300)), 0.0)) @ ur.conj().T
    log_s = (us * np.log(vs)) @ us.conj().T
    return float(np.real(np.trace(rho @ (log_r - log_s))))


def petz_chi2(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Petz quantum chi^2-divergence Tr(rho^2 sigma^{-1}) - 1."""
    s_inv = _matrix_power_psd(sigma, -1.0)
    return float(np.real(np.trace(rho @ rho @ s_inv)) - 1.0)


def symmetric_chi2(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Symmetric quantum chi^2-divergence Tr(rho sigma^{-1/2} rho sigma^{-1/2}) - 1."""
    s_inv_half = _matrix_power_psd(sigma, -0.5)
    return float(np.real(np.trace(rho @ s_inv_half @ rho @ s_inv_half)) - 1.0)


def belavkin_staszewski(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Belavkin-Staszewski relative entropy D_BS(rho || sigma) = Tr(sigma X ln X), X = sigma^{-1/2} rho sigma^{-1/2}."""
    s_inv_half = _matrix_power_psd(sigma, -0.5)
    X = s_inv_half @ rho @ s_inv_half
    vX, uX = _hermitian_eigh(X)
    xlogx = (uX * np.where(vX > 1e-15, vX * np.log(np.maximum(vX, 1e-300)), 0.0)) @ uX.conj().T
    return float(np.real(np.trace(sigma @ xlogx)))


def quantum_hellinger_sq(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Squared quantum Hellinger distance H^2(rho, sigma) = 2(1 - Tr(sqrt(rho) sqrt(sigma)))."""
    sr = _matrix_power_psd(rho, 0.5)
    ss = _matrix_power_psd(sigma, 0.5)
    return float(2.0 * (1.0 - np.real(np.trace(sr @ ss))))


def wyd_skew_divergence(rho: np.ndarray, sigma: np.ndarray, alpha: float) -> float:
    """Wigner-Yanase-Dyson skew divergence I_alpha(rho || sigma) = (1 - Tr(rho^alpha sigma^{1-alpha})) / (alpha(1-alpha))."""
    ra = _matrix_power_psd(rho, alpha)
    sb = _matrix_power_psd(sigma, 1.0 - alpha)
    return float((1.0 - np.real(np.trace(ra @ sb))) / (alpha * (1.0 - alpha)))


def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Trace distance T(rho, sigma) = (1/2) ||rho - sigma||_1."""
    diff = 0.5 * ((rho - sigma) + (rho - sigma).conj().T)
    ev = np.linalg.eigvalsh(diff)
    return float(0.5 * np.sum(np.abs(ev)))


def uhlmann_fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Uhlmann fidelity F(rho, sigma) = ||sqrt(rho) sqrt(sigma)||_1."""
    sr = _matrix_power_psd(rho, 0.5)
    ss = _matrix_power_psd(sigma, 0.5)
    svals = np.linalg.svd(sr @ ss, compute_uv=False)
    return float(min(1.0, np.sum(svals)))


def rank_split_purity_bound(rho: np.ndarray, sigma: np.ndarray, tol: float = 1e-12) -> Tuple[float, int, int]:
    """Exact rank-split purity upper bound sqrt(r_+ r_- / (r_+ + r_-)) ||rho - sigma||_2."""
    diff = 0.5 * ((rho - sigma) + (rho - sigma).conj().T)
    ev = np.linalg.eigvalsh(diff)
    r_p = int(np.sum(ev > tol))
    r_m = int(np.sum(ev < -tol))
    if r_p == 0 or r_m == 0:
        return 0.0, r_p, r_m
    hs = float(np.linalg.norm(diff, "fro"))
    return float(math.sqrt((r_p * r_m) / (r_p + r_m)) * hs), r_p, r_m


def depolarizing_channel(rho: np.ndarray, gamma: float, omega: np.ndarray | None = None) -> np.ndarray:
    """Doeblin-minorized replacement channel Phi(rho) = (1 - gamma) rho + gamma omega."""
    d = rho.shape[0]
    if omega is None:
        omega = np.eye(d, dtype=complex) / d
    return (1.0 - gamma) * rho + gamma * omega
