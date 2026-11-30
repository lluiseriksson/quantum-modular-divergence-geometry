"""Deterministic benchmarks and publication figures for ARR-2026-370BZRF4269PGV5C (Track AZ)."""

from __future__ import annotations

import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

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


def main() -> None:
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    rng = np.random.default_rng(20261300)

    # --- Benchmark 1: Reverse Quantum Pinsker vs Audenaert-Eisert across condition numbers ---
    # Explicit noncommuting qubit family: rho = U diag(1-p, p) U^*, sigma = diag(1-q, q), theta = pi/6
    th = math.pi / 6.0
    U = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=complex)
    qs = [0.25, 0.10, 0.03, 0.01, 0.003, 0.001]
    rev_rows = []
    for q in qs:
        p = 0.20
        rho = U @ np.diag([1.0 - p, p]) @ U.conj().T
        sig = np.diag([1.0 - q, q])
        km, kp = modular_spectral_bounds(rho, sig)
        D = umegaki_relative_entropy(rho, sig)
        c2 = petz_chi2(rho, sig)
        H2 = quantum_hellinger_sq(rho, sig)
        T = trace_distance(rho, sig)
        ae_lin = (2.0 / q) * (T * T)  # Quadratic reverse Pinsker 2 T^2 / lambda_min(sigma)
        hb_T = -(T * math.log(T) + (1.0 - T) * math.log(1.0 - T)) if 0.0 < T < 1.0 else 0.0
        ae_log = T * math.log(1.0 / q) + hb_T  # Audenaert-Eisert (2005) logarithmic continuity ceiling
        fo_log = (2.0 + math.log(kp)) * H2  # Flammia-O'Donnell (2024, Thm. 2.32): (2 + D_Ren^infty)*H^2 (here D_Ren^infty = ln kappa_+)
        ours_h2 = h_hellinger(kp) * H2
        ours_t = 2.0 * h_hellinger(kp) * T
        rev_rows.append({
            "q": q,
            "kappa_plus": kp,
            "M": operator_ratio_bounds(rho, sig)[1],
            "D": D,
            "lower_H2": h_hellinger(km) * H2,
            "upper_H2": ours_h2,
            "upper_2hT": ours_t,
            "fo_log": fo_log,
            "ae_log": ae_log,
            "ae_linear": ae_lin,
            "petz_chi2": c2,
            "upper_chi2_h": h_chi2(km) * c2,
            "gain_vs_fo": fo_log / ours_h2,
            "gain_vs_ae_log": ae_log / ours_h2,
            "gain_vs_ae": ae_lin / ours_h2,
        })

    # --- Benchmark 2: Belavkin-Staszewski [m, M] vs Modular [kappa_-, kappa_+] on 4x4 noncommuting pair ---
    # Explicit 4x4 state pair with aligned dominant eigenvectors
    V4 = np.array([
        [0.98, 0.14, 0.14, 0.0],
        [-0.14, 0.98, 0.0, 0.14],
        [-0.14, 0.0, 0.98, -0.14],
        [0.0, -0.14, 0.14, 0.98],
    ], dtype=complex)
    # Orthonormalize via QR
    V4, _ = np.linalg.qr(V4)
    sig4 = np.diag([0.55, 0.25, 0.15, 0.05]).astype(complex)
    rho4 = V4 @ np.diag([0.50, 0.28, 0.14, 0.08]).astype(complex) @ V4.conj().T
    km4, kp4 = modular_spectral_bounds(rho4, sig4)
    m4, M4 = operator_ratio_bounds(rho4, sig4)
    D_um4 = umegaki_relative_entropy(rho4, sig4)
    D_bs4 = belavkin_staszewski(rho4, sig4)
    csym4 = symmetric_chi2(rho4, sig4)
    cpetz4 = petz_chi2(rho4, sig4)

    # --- Benchmark 3: Symmetry Ratio D(rho||sigma)/D(sigma||rho) vs Naive kappa_+ & WYD alpha-curve ---
    sym_qs = [0.25, 0.10, 0.03, 0.01, 0.003, 0.001]
    sym_rows = []
    for q in sym_qs:
        rho = U @ np.diag([0.85, 0.15]) @ U.conj().T
        sig = np.diag([1.0 - q, q])
        km, kp = modular_spectral_bounds(rho, sig)
        D_rs = umegaki_relative_entropy(rho, sig)
        D_sr = umegaki_relative_entropy(sig, rho)
        sym_rows.append({
            "q": q,
            "kappa_plus": kp,
            "ratio_exact": D_rs / D_sr,
            "g0_kp": g_zero(kp),
            "g0_km": g_zero(km),
            "naive_kp": kp,
            "gain_vs_naive": kp / g_zero(kp),
        })

    # WYD alpha-interpolation curve on (rho4, sig4)
    alphas = [0.1, 0.25, 0.5, 0.75, 0.9]
    wyd_rows = []
    for a in alphas:
        Ia = wyd_skew_divergence(rho4, sig4, a)
        wyd_rows.append({
            "alpha": a,
            "I_alpha": Ia,
            "lower": g_alpha(km4, a) * Ia,
            "D_um": D_um4,
            "upper": g_alpha(kp4, a) * Ia,
        })

    # --- Benchmark 4: Rank-Split Purity vs Fuchs-van de Graaf across dimension d & Doeblin Compression ---
    d_grid = [4, 8, 16, 32, 64, 128]
    eps_mix = 0.002
    purity_rows = []
    for d_mix in d_grid:
        rm = (1.0 - eps_mix) * np.eye(d_mix, dtype=complex) / d_mix + eps_mix * np.diag([1.0] + [0.0] * (d_mix - 1))
        sm = (1.0 - eps_mix) * np.eye(d_mix, dtype=complex) / d_mix + eps_mix * np.diag([0.0, 1.0] + [0.0] * (d_mix - 2))
        T = trace_distance(rm, sm)
        bnd, r_p, r_m = rank_split_purity_bound(rm, sm)
        fvg = math.sqrt(max(0.0, 1.0 - uhlmann_fidelity(rm, sm) ** 2))
        purity_rows.append({
            "d": d_mix,
            "eps": eps_mix,
            "T_exact": T,
            "rank_split": bnd,
            "fvg_upper": fvg,
            "gain_vs_fvg": fvg / bnd,
            "asymp_sqrt_d_over_2": math.sqrt(d_mix / 2.0),
        })

    # Doeblin replacement channel on orthogonal pure states in d=4
    psi0 = np.diag([1.0, 0.0, 0.0, 0.0]).astype(complex)
    psi1 = np.diag([0.0, 1.0, 0.0, 0.0]).astype(complex)
    omega4 = np.diag([0.4, 0.3, 0.2, 0.1]).astype(complex)
    gamma = 0.2
    out0 = depolarizing_channel(psi0, gamma, omega4)
    out1 = depolarizing_channel(psi1, gamma, omega4)
    doeblin = {
        "gamma": gamma,
        "lambda_min_omega": 0.1,
        "T_out": trace_distance(out0, out1),
        "T_bound": 1.0 - gamma,
        "D_out": umegaki_relative_entropy(out0, out1),
        "D_bound": 2.0 * (1.0 - gamma) * h_hellinger(1.0 / (gamma * 0.1)),
    }

    summary = {
        "seed": 20261300,
        "reverse_pinsker_qubit": rev_rows,
        "bs_4x4": {
            "km": km4, "kp": kp4, "m": m4, "M": M4,
            "D_um": D_um4, "D_bs": D_bs4,
            "chi2_sym": csym4, "chi2_petz": cpetz4,
            "bs_lower_M": h_chi2(M4) * cpetz4, "bs_upper_m": h_chi2(m4) * cpetz4,
            "um_lower_kp": h_chi2(kp4) * cpetz4, "um_upper_km": h_chi2(km4) * cpetz4,
        },
        "symmetry_ratio": sym_rows,
        "wyd_alpha": wyd_rows,
        "rank_split_purity": purity_rows,
        "doeblin_channel": doeblin,
    }
    with open(os.path.join(ROOT, "results", "benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # ---------------- Publication Figures (300 DPI) ----------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # Figure 1: (a) Reverse Quantum Pinsker vs baselines; (b) Symmetry ratio g_0(kappa_+) vs naive kappa_+
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8), dpi=300)
    kps = [r["kappa_plus"] for r in rev_rows]
    ax1.loglog(kps, [r["ae_linear"] for r in rev_rows], "s--", color="#b91c1c", lw=1.6, ms=4.5, label=r"Quadratic $2T^2/\lambda_{\min}(\sigma)$")
    ax1.loglog(kps, [r["ae_log"] for r in rev_rows], "d-.", color="#9333ea", lw=1.4, ms=4.3, label=r"Fannes-Audenaert log $T\,\ln(1/\lambda_{\min})+h_2(T)$")
    ax1.loglog(kps, [r["fo_log"] for r in rev_rows], "v:", color="#d97706", lw=1.5, ms=4.5, label=r"Flammia-O'Donnell $(2+D_{\mathrm{Ren}}^\infty)H^2$")
    ax1.loglog(kps, [r["upper_H2"] for r in rev_rows], "o-", color="#2563eb", lw=1.9, ms=5.0, label=r"Thm. 2.2(b) $\tilde{h}(\kappa_+) H^2(\rho,\sigma)$")
    ax1.loglog(kps, [r["D"] for r in rev_rows], "k:", lw=1.8, label=r"Exact $D(\rho\|\sigma)$")
    ax1.loglog(kps, [r["lower_H2"] for r in rev_rows], "^-", color="#059669", lw=1.5, ms=4.3, label=r"Thm. 2.2(b) lower $\tilde{h}(\kappa_-) H^2$")
    ax1.set_xlabel(r"Modular spectral upper ratio $\kappa_+ = \lambda_{\max}(\rho)/\lambda_{\min}(\sigma)$")
    ax1.set_ylabel(r"Relative entropy / enclosure (log)")
    ax1.set_title(r"(a) Logarithmic Reverse Pinsker vs. Baselines")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.7)

    skps = [r["kappa_plus"] for r in sym_rows]
    ax2.loglog(skps, [r["naive_kp"] for r in sym_rows], "s--", color="#b91c1c", lw=1.7, ms=5, label=r"Linear spectral ratio $\kappa_+$")
    ax2.loglog(skps, [r["g0_kp"] for r in sym_rows], "o-", color="#2563eb", lw=1.9, ms=5.2, label=r"Thm. 4.1(a) $g_0(\kappa_+) \sim \ln \kappa_+$")
    ax2.loglog(skps, [r["ratio_exact"] for r in sym_rows], "k:", lw=1.8, label=r"Exact $D(\rho\|\sigma) / D(\sigma\|\rho)$")
    ax2.set_xlabel(r"Modular spectral upper ratio $\kappa_+$")
    ax2.set_ylabel(r"Asymmetry ratio ceiling (log)")
    ax2.set_title(r"(b) Quantum Relative-Entropy Symmetry Ratio")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "fig1_modular_symmetry.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(ROOT, "figures", "fig1_modular_symmetry.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: (a) WYD alpha-interpolation sandwich on 4x4 pair; (b) Rank-split purity vs Fuchs-van de Graaf
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8), dpi=300)
    ax1.plot(alphas, [r["upper"] for r in wyd_rows], "s--", color="#b91c1c", lw=1.7, ms=5, label=r"Thm. 4.1(b) upper $g_\alpha(\kappa_+) I_\alpha$")
    ax1.plot(alphas, [r["I_alpha"] for r in wyd_rows], "^-.", color="#d97706", lw=1.5, ms=4.8, label=r"WYD skew divergence $I_\alpha(\rho\|\sigma)$")
    ax1.axhline(D_um4, color="k", ls=":", lw=1.8, label=rf"Exact $D(\rho\|\sigma) = {D_um4:.4f}$")
    ax1.plot(alphas, [r["lower"] for r in wyd_rows], "o-", color="#059669", lw=1.7, ms=5, label=r"Thm. 4.1(b) lower $g_\alpha(\kappa_-) I_\alpha$")
    ax1.set_xlabel(r"Interpolation parameter $\alpha \in (0, 1)$")
    ax1.set_ylabel(r"Divergence value ($d=4$ noncommuting pair)")
    ax1.set_title(r"(a) Unified WYD $\alpha$-Interpolation Envelope")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    ds = [r["d"] for r in purity_rows]
    ax2.loglog(ds, [r["fvg_upper"] for r in purity_rows], "s--", color="#b91c1c", lw=1.7, ms=5, label=r"Fuchs-van de Graaf $\sqrt{1-F^2} \approx \sqrt{d/2}\,\varepsilon$")
    ax2.loglog(ds, [r["rank_split"] for r in purity_rows], "o-", color="#2563eb", lw=2.0, ms=5.5, label=r"Thm. 5.1(a) Rank-split purity (exact $= \varepsilon$)")
    ax2.loglog(ds, [r["T_exact"] for r in purity_rows], "k:", lw=1.8, label=r"Exact $T(\rho,\sigma) = \varepsilon = 0.002$")
    ax2.set_xlabel(r"Hilbert-space dimension $d$ (rank-2 mixed perturbation)")
    ax2.set_ylabel(r"Trace distance / upper bound (log)")
    ax2.set_title(r"(b) Dimension Scaling: $\sqrt{d/2}$ Gain vs. FvdG")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "fig2_wyd_purity.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(ROOT, "figures", "fig2_wyd_purity.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("BENCHMARK_TRACK_AZ_OK")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
