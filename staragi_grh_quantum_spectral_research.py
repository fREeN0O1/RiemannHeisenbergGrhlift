#!/usr/bin/env python3
"""
STarAGI-GRH Quantum-Spectral & Variational SPD-Manifold Research Engine
=======================================================================

A multidisciplinary computational research framework unifying:
  1. Analytic Number Theory:
     - Exact primitive quadratic Dirichlet characters (Legendre symbols over odd prime
       conductors q_1, ..., q_M) evaluated on Cesàro-1 smoothed prime-power ramps.
     - Kähler-Ricker H^2 differential inversion D_2 = (d/du + 1/2)(d/du + 3/2)
       convolved with C^infty Schwartz kernels.
  2. AI / Variational Optimization on the SPD Manifold (S^+_M):
     - Multi-scale Hermite–Kähler-Ricker Schwartz kernel bank K_theta(u) optimized
       via L-BFGS-B to minimize Stein's Log-Determinant Divergence:
           D_Stein(G(theta), I_M) = tr(G) - log det(G) - M
       jointly enforcing near-isometry (lambda_i -> 1) and minimizing operator norm
       ||G(theta) - I_M||_op for formally certifiable positive definiteness.
  3. Quantum Information & Random Matrix Theory (RMT):
     - Maps normalized character Gram matrices to quantum density matrices
       rho_G = G / M, computing von Neumann entropy S(rho_G), quantum purity
       Tr(rho_G^2), and Uhlmann fidelity F(rho_G, I/M) to the maximally orthogonal
       reference state.
     - Computes RMT adjacent gap ratio <r> (Atas et al. 2013) and Spectral Form
       Factor (SFF) K(tau) across Riemann zeta zeros and Gram spectra.
     - Quantifies the inverse-scaling off-line zero detection horizon n*(delta_beta)
       under Li's criterion (delta_beta * n* ≈ const * gamma_1^2).
  4. Leakage-Free Statistical Hypothesis Testing:
     - Compares real primitive Dirichlet characters against an i.i.d. Rademacher
       random-sign null ensemble (N_null trials) on BOTH the un-tuned single-scale
       operator (M=50) and the strictly held-out OOS characters (M=25) to separate
       true arithmetic super-orthogonality from optimizer selection bias.

Outputs:
  - Structured JSON dataset (`staragi_grh_research_data.json`)
  - Publication-ready CSV summary tables (`staragi_grh_summary_tables.csv`)

Usage:
  python3 staragi_grh_quantum_spectral_research.py --M 50 --y-max 100000 --n-null 100
"""

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# First 50 exact nontrivial zeros of the Riemann zeta function (imaginary parts gamma_k)
RIEMANN_ZETA_ZEROS_50: np.ndarray = np.array(
    [
        14.1347251417, 21.0220396388, 25.0108575801, 30.4248761259, 32.9350615877,
        37.5861781588, 40.9187190121, 43.3270732809, 48.0051508812, 49.7738324777,
        52.9703214777, 56.4462476971, 59.3470440026, 60.8317785246, 65.1125440481,
        67.0798105295, 69.5464017112, 72.0671576745, 75.7046906991, 77.1448400689,
        79.3373750202, 82.9103808541, 84.7354929805, 87.4252746131, 88.8091112076,
        92.4918992706, 94.6513440405, 95.8706342282, 98.8311942182, 101.3178510057,
        103.7255380405, 105.4466230523, 107.1686111843, 111.0295355432, 111.8746591770,
        114.3202209155, 116.2266803209, 118.7907828660, 121.3701250024, 122.9468292936,
        124.2568185543, 127.5166838796, 129.5787041999, 131.0876885309, 133.4977372030,
        134.7565097534, 138.1160420545, 139.7362089521, 141.1237074040, 143.1118458076,
    ],
    dtype=np.float64,
)


# =============================================================================
# 1. NUMBER-THEORETIC CORE: PRIMES, LEGENDRE CHARACTERS & CESARO-1 RAMPS
# =============================================================================


def sieve_primes(limit: int) -> np.ndarray:
    """Fast Sieve of Eratosthenes returning all primes <= limit."""
    is_prime = np.ones(limit + 1, dtype=bool)
    is_prime[:2] = False
    for p in range(2, int(limit**0.5) + 1):
        if is_prime[p]:
            is_prime[p * p :: p] = False
    return np.nonzero(is_prime)[0]


def build_character_ramps(
    M: int, y_max: int, n_grid: int = 512, u_min_y: float = 100.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct exact Cesàro-1 centred prime-power ramps:
        G_chi(u) = y^(-3/2) * sum_{p <= y} chi(p) * log(p) * (y - p),   u = ln(y)
    for the first M odd prime conductors q_j (primitive Legendre symbols).
    """
    primes = sieve_primes(y_max)
    log_p = np.log(primes.astype(np.float64))
    conductors = primes[1 : M + 1]

    u_grid = np.linspace(math.log(u_min_y), math.log(float(y_max)), n_grid)
    y_grid = np.exp(u_grid)
    idx = np.searchsorted(primes, y_grid, side="right")

    raw_signals = np.zeros((M, n_grid), dtype=np.float64)
    for i, q in enumerate(conductors):
        q_int = int(q)
        exp = (q_int - 1) // 2
        chi_p = np.array(
            [0 if (int(p) % q_int == 0) else (1 if pow(int(p), exp, q_int) == 1 else -1) for p in primes],
            dtype=np.float64,
        )
        w_p = chi_p * log_p
        csum_w = np.concatenate(([0.0], np.cumsum(w_p)))
        csum_wp = np.concatenate(([0.0], np.cumsum(w_p * primes)))
        raw_signals[i] = (y_grid * csum_w[idx] - csum_wp[idx]) / (y_grid**1.5)

    return raw_signals, u_grid, primes, log_p, conductors


def build_rademacher_null_ramps(
    M: int, primes: np.ndarray, log_p: np.ndarray, u_grid: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Generate an M-channel null ensemble with i.i.d. Rademacher signs in {-1, +1} on primes."""
    y_grid = np.exp(u_grid)
    idx = np.searchsorted(primes, y_grid, side="right")
    signs = rng.choice(np.array([-1.0, 1.0]), size=(M, len(primes)))
    weights = signs * log_p[None, :]
    csum_w = np.concatenate((np.zeros((M, 1)), np.cumsum(weights, axis=1)), axis=1)
    csum_wp = np.concatenate((np.zeros((M, 1)), np.cumsum(weights * primes[None, :], axis=1)), axis=1)
    ramps = y_grid[None, :] * csum_w[:, idx] - csum_wp[:, idx]
    return ramps / (y_grid[None, :] ** 1.5)


# =============================================================================
# 2. QUANTUM INFORMATION & SPECTRAL CERTIFICATE DIAGNOSTICS
# =============================================================================


@dataclass
class SpectralQuantumMetrics:
    label: str
    M: int
    cond_number: float
    lambda_min: float
    lambda_max: float
    delta_max: float
    delta_rms: float
    gershgorin_lower: float
    frobenius_norm_diff: float
    frobenius_pd_margin: float
    operator_norm_diff: float
    stein_divergence: float
    von_neumann_entropy: float
    max_entropy: float
    entropy_ratio: float
    quantum_purity: float
    uhlmann_fidelity_to_identity: float
    rmt_mean_gap_ratio_r: float


def compute_gram_and_quantum_metrics(signals: np.ndarray, label: str) -> Tuple[np.ndarray, SpectralQuantumMetrics]:
    """
    Compute normalized Gram matrix G, formal PD certificates (Gershgorin, Frobenius, Operator),
    SPD Stein divergence, and Quantum Density Matrix diagnostics (rho_G = G / M).
    """
    M = signals.shape[0]
    norms = np.linalg.norm(signals, axis=1, keepdims=True)
    norms = np.where(norms < 1e-15, 1.0, norms)
    unit = signals / norms
    G = unit @ unit.T
    G = 0.5 * (G + G.T)
    eigs = np.linalg.eigvalsh(G)
    eigs_pos = np.maximum(eigs, 1e-15)

    diff = G - np.eye(M)
    off = np.abs(diff)
    iu = np.triu_indices(M, 1)
    delta_max = float(np.max(off))
    delta_rms = float(np.sqrt(np.mean(off[iu] ** 2)))
    frob = float(np.linalg.norm(diff, ord="fro"))
    op_norm = float(np.max(np.abs(eigs - 1.0)))

    lam_min = float(eigs[0])
    lam_max = float(eigs[-1])
    cond = float(lam_max / max(lam_min, 1e-15))
    stein = float(-np.sum(np.log(eigs_pos)))

    # Quantum density matrix rho_G = G / M
    p = eigs_pos / float(M)
    vn_entropy = float(-np.sum(p * np.log(p)))
    max_ent = math.log(float(M))
    purity = float(np.sum(p**2))
    uhlmann_fid = float((np.sum(np.sqrt(p / float(M)))) ** 2)

    gaps = np.diff(eigs)
    if len(gaps) >= 2:
        r_vals = np.minimum(gaps[:-1], gaps[1:]) / np.maximum(np.maximum(gaps[:-1], gaps[1:]), 1e-15)
        mean_r = float(np.mean(r_vals))
    else:
        mean_r = float("nan")

    metrics = SpectralQuantumMetrics(
        label=label,
        M=M,
        cond_number=cond,
        lambda_min=lam_min,
        lambda_max=lam_max,
        delta_max=delta_max,
        delta_rms=delta_rms,
        gershgorin_lower=float(1.0 - (M - 1) * delta_max),
        frobenius_norm_diff=frob,
        frobenius_pd_margin=float(1.0 - frob),
        operator_norm_diff=op_norm,
        stein_divergence=stein,
        von_neumann_entropy=vn_entropy,
        max_entropy=max_ent,
        entropy_ratio=vn_entropy / max_ent,
        quantum_purity=purity,
        uhlmann_fidelity_to_identity=uhlmann_fid,
        rmt_mean_gap_ratio_r=mean_r,
    )
    return eigs, metrics


# =============================================================================
# 3. AI-OPTIMIZED MULTI-SCALE HERMITE–KÄHLER-RICKER SCHWARTZ PRECONDITIONER
# =============================================================================


def build_kahler_ricker_kernel(
    du: float,
    sigmas: np.ndarray,
    weights: np.ndarray,
    hermite_c2: float = 0.0,
    fixed_half_k: int = 36,
) -> np.ndarray:
    """
    Construct a smooth C^infty Schwartz multi-scale Kähler-Ricker kernel:
        K_theta(t) = sum_k w_k * D_2[ (1 + c2 * H_2(t/sigma_k)) * g_{sigma_k}(t) ]
    where D_2 = d^2/dt^2 + 2 d/dt + 3/4 is the exact Kähler H^2 spectral-inversion operator.
    """
    t = np.arange(-fixed_half_k, fixed_half_k + 1, dtype=np.float64) * du
    kernel = np.zeros_like(t)

    for w, sig in zip(weights, sigmas):
        s = max(float(sig), 0.5 * du)
        x = t / s
        g = np.exp(-0.5 * x * x) / (math.sqrt(2.0 * math.pi) * s)
        g1 = -(x / s) * g
        g2 = ((x * x - 1.0) / (s * s)) * g

        h = (x * x - 1.0) * g
        h1 = ((-x**3 + 3.0 * x) / s) * g
        h2 = ((x**4 - 6.0 * x**2 + 3.0) / (s * s)) * g

        f = g + hermite_c2 * h
        f1 = g1 + hermite_c2 * h1
        f2 = g2 + hermite_c2 * h2
        kernel += w * (f2 + 2.0 * f1 + 0.75 * f) * du

    norm = np.linalg.norm(kernel)
    return kernel / max(norm, 1e-15)


def apply_kernel_batch(raw_signals: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolve each character signal with kernel using valid-mode boundary hygiene."""
    return np.array([np.convolve(sig, kernel, mode="valid") for sig in raw_signals], dtype=np.float64)


def optimize_variational_schwartz_preconditioner(
    raw_signals: np.ndarray, du: float, n_scales: int = 3
) -> Dict[str, Any]:
    """
    AI-driven variational optimization on the SPD manifold S^+_M:
    Trains on the first M//2 characters and evaluates strictly out-of-sample on the last M//2.
    """
    M = raw_signals.shape[0]
    half_m = M // 2
    train_sigs = raw_signals[:half_m]
    val_sigs = raw_signals[half_m:]

    init_sigmas = np.geomspace(0.008, 0.045, n_scales)
    theta0 = np.concatenate(
        [np.log(init_sigmas), np.array([-0.35, 0.15][: n_scales - 1]), np.array([0.0])]
    )
    bounds = (
        [(math.log(0.004), math.log(0.12))] * n_scales
        + [(-2.5, 2.5)] * (n_scales - 1)
        + [(-0.8, 0.8)]
    )

    history: List[Dict[str, float]] = []

    def unpack(theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        sigmas = np.exp(theta[:n_scales])
        weights = np.concatenate(([1.0], theta[n_scales : 2 * n_scales - 1]))
        c2 = float(theta[-1])
        return sigmas, weights, c2

    def objective(theta: np.ndarray) -> float:
        sigmas, weights, c2 = unpack(theta)
        kern = build_kahler_ricker_kernel(du, sigmas, weights, hermite_c2=c2)
        filtered = apply_kernel_batch(train_sigs, kern)
        norms = np.linalg.norm(filtered, axis=1, keepdims=True)
        norms = np.where(norms < 1e-15, 1.0, norms)
        unit = filtered / norms
        G = unit @ unit.T
        eigs = np.linalg.eigvalsh(0.5 * (G + G.T))
        eigs_pos = np.maximum(eigs, 1e-12)
        stein = float(-np.sum(np.log(eigs_pos)))
        op_pen = float(np.max(np.abs(eigs - 1.0)) ** 2)
        loss = stein + 0.5 * op_pen
        history.append({"stein_train": stein, "loss": loss})
        return loss

    res = minimize(
        objective,
        theta0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 60, "ftol": 1e-7},
    )
    opt_sigmas, opt_weights, opt_c2 = unpack(res.x)
    opt_kernel = build_kahler_ricker_kernel(du, opt_sigmas, opt_weights, hermite_c2=opt_c2)

    full_filtered = apply_kernel_batch(raw_signals, opt_kernel)
    val_filtered = apply_kernel_batch(val_sigs, opt_kernel)
    full_eigs, full_metrics = compute_gram_and_quantum_metrics(full_filtered, "AI-Optimized Multi-Scale H^2")
    _, val_metrics = compute_gram_and_quantum_metrics(val_filtered, "Held-Out Characters (OOS)")

    return {
        "converged": bool(res.success),
        "n_evals": len(history),
        "initial_loss": history[0]["loss"],
        "final_loss": history[-1]["loss"],
        "optimal_sigmas": [float(s) for s in opt_sigmas],
        "optimal_weights": [float(w) for w in opt_weights],
        "optimal_hermite_c2": float(opt_c2),
        "full_metrics": asdict(full_metrics),
        "oos_val_metrics": asdict(val_metrics),
        "full_eigenvalues": [float(e) for e in full_eigs],
        "opt_kernel": opt_kernel,
    }


# =============================================================================
# 4. QUANTUM CHAOS (RMT) & OFF-LINE ZERO HEISENBERG DETECTABILITY
# =============================================================================


def analyze_zeta_rmt_and_heisenberg_limit(zeros: np.ndarray) -> Dict[str, Any]:
    """
    Compute unfolded RMT adjacent gap ratio <r>, Spectral Form Factor K(tau),
    and the inverse-scaling Li off-line zero detection horizon n*(delta_beta).
    """
    gaps = np.diff(zeros)
    T_mid = 0.5 * (zeros[:-1] + zeros[1:])
    density = np.log(T_mid / (2.0 * math.pi)) / (2.0 * math.pi)
    s = gaps * density
    s = s / np.mean(s)

    r_vals = np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:])
    mean_r = float(np.mean(r_vals))

    unfolded = np.concatenate(([0.0], np.cumsum(s)))
    taus = np.linspace(0.05, 8.0, 80)
    sff = [float((abs(np.sum(np.exp(1j * unfolded * tau))) ** 2) / float(len(unfolded))) for tau in taus]

    w_rest = [1.0 - 1.0 / complex(0.5, g) for g in zeros[1:30]]
    li_scaling = []
    for db in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
        beta = 0.5 + db
        w1 = 1.0 - 1.0 / complex(beta, zeros[0])
        w2 = 1.0 - 1.0 / complex(1.0 - beta, zeros[0])
        mod_sq = (w2.real**2) + (w2.imag**2)
        first_neg = None
        for n in range(1, 10001):
            tot = (1.0 - (w1**n).real) + (1.0 - (w2**n).real)
            for w in w_rest:
                tot += 2.0 * (1.0 - (w**n).real)
            if tot < 0:
                first_neg = n
                break
        li_scaling.append(
            {
                "delta_beta": db,
                "dual_norm_sq": float(mod_sq),
                "growth_rate_log_mod": float(0.5 * math.log(mod_sq)),
                "first_negative_n": first_neg,
                "product_db_times_n": float(db * first_neg) if first_neg else None,
            }
        )

    return {
        "n_zeros": int(len(zeros)),
        "mean_gap_ratio_r": mean_r,
        "rmt_benchmarks": {"poisson": 0.3863, "goe": 0.5307, "gue": 0.5996},
        "sff_min_dip": float(min(sff[:35])),
        "sff_plateau_mean": float(np.mean(sff[50:])),
        "sff_tau_sample": [float(t) for t in taus[::8]],
        "sff_val_sample": [float(v) for v in sff[::8]],
        "li_offline_scaling": li_scaling,
    }


# =============================================================================
# 5. LEAKAGE-FREE RADEMACHER RANDOM-SIGN NULL ENSEMBLE HYPOTHESIS TESTS
# =============================================================================


def run_rademacher_null_test(
    M: int,
    primes: np.ndarray,
    log_p: np.ndarray,
    u_grid: np.ndarray,
    kernel: np.ndarray,
    real_metrics: Dict[str, Any],
    n_null: int = 100,
    seed: int = 20261122,
    test_name: str = "rademacher_null",
) -> Dict[str, Any]:
    """Compare M real characters against n_null i.i.d. Rademacher random-sign ensembles."""
    rng = np.random.default_rng(seed)
    null_conds, null_steins, null_fids, null_ops = [], [], [], []

    for _ in range(n_null):
        null_ramps = build_rademacher_null_ramps(M, primes, log_p, u_grid, rng)
        null_filt = apply_kernel_batch(null_ramps, kernel)
        _, m = compute_gram_and_quantum_metrics(null_filt, test_name)
        null_conds.append(m.cond_number)
        null_steins.append(m.stein_divergence)
        null_fids.append(m.uhlmann_fidelity_to_identity)
        null_ops.append(m.operator_norm_diff)

    null_steins_arr = np.array(null_steins)
    null_conds_arr = np.array(null_conds)
    z_stein = float(
        (real_metrics["stein_divergence"] - np.mean(null_steins_arr))
        / max(np.std(null_steins_arr, ddof=1), 1e-12)
    )
    p_lower = float((1 + np.sum(null_steins_arr <= real_metrics["stein_divergence"])) / (n_null + 1))
    p_upper = float((1 + np.sum(null_steins_arr >= real_metrics["stein_divergence"])) / (n_null + 1))

    return {
        "test_name": test_name,
        "M": M,
        "n_null_trials": n_null,
        "real_cond": real_metrics["cond_number"],
        "null_cond_mean": float(np.mean(null_conds_arr)),
        "null_cond_std": float(np.std(null_conds_arr, ddof=1)),
        "real_stein": real_metrics["stein_divergence"],
        "null_stein_mean": float(np.mean(null_steins_arr)),
        "null_stein_std": float(np.std(null_steins_arr, ddof=1)),
        "real_uhlmann_fidelity": real_metrics["uhlmann_fidelity_to_identity"],
        "null_uhlmann_fidelity_mean": float(np.mean(null_fids)),
        "real_op_norm": real_metrics["operator_norm_diff"],
        "null_op_norm_mean": float(np.mean(null_ops)),
        "stein_z_score": z_stein,
        "stein_p_two_sided": min(1.0, 2.0 * min(p_lower, p_upper)),
    }


# =============================================================================
# 6. END-TO-END RESEARCH PIPELINE & DATA PERSISTENCE
# =============================================================================


def run_research_pipeline(
    M: int = 50, y_max: int = 100_000, n_grid: int = 512, n_null: int = 100, out_dir: Path = Path(".")
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    raw_signals, u_grid, primes, log_p, conductors = build_character_ramps(M, y_max, n_grid=n_grid)
    du = float(u_grid[1] - u_grid[0])

    # Baseline 1: Raw Cesàro-1 Gram
    _, raw_metrics = compute_gram_and_quantum_metrics(raw_signals, "Raw Cesaro-1 Ramp")

    # Baseline 2: Un-tuned Single-Scale Kähler-Ricker H^2 (sigma_u = 0.015)
    single_kern = build_kahler_ricker_kernel(du, np.array([0.015]), np.array([1.0]), hermite_c2=0.0)
    single_filt = apply_kernel_batch(raw_signals, single_kern)
    _, single_metrics = compute_gram_and_quantum_metrics(single_filt, "Single-Scale Kahler-Ricker (sigma=0.015)")

    # Novel Method: AI-Optimized Multi-Scale Hermite–Kähler-Ricker Schwartz Preconditioner
    opt_res = optimize_variational_schwartz_preconditioner(raw_signals, du, n_scales=3)

    # Quantum Chaos / RMT & Li Off-Line Scaling
    rmt_res = analyze_zeta_rmt_and_heisenberg_limit(RIEMANN_ZETA_ZEROS_50)

    # Leakage-Free Null Test A: Un-tuned Single-Scale Kernel on M=50
    null_untuned = run_rademacher_null_test(
        M=M,
        primes=primes,
        log_p=log_p,
        u_grid=u_grid,
        kernel=single_kern,
        real_metrics=asdict(single_metrics),
        n_null=n_null,
        seed=20261122,
        test_name="untuned_single_scale_M50",
    )

    # Leakage-Free Null Test B: AI-Optimized Kernel on strictly held-out OOS M=25 characters
    null_oos = run_rademacher_null_test(
        M=M // 2,
        primes=primes,
        log_p=log_p,
        u_grid=u_grid,
        kernel=opt_res["opt_kernel"],
        real_metrics=opt_res["oos_val_metrics"],
        n_null=n_null,
        seed=20261123,
        test_name="ai_optimized_oos_M25",
    )

    elapsed_s = time.perf_counter() - t0
    opt_res_clean = {k: v for k, v in opt_res.items() if k != "opt_kernel"}

    payload: Dict[str, Any] = {
        "metadata": {
            "M_characters": M,
            "y_max": y_max,
            "n_primes": int(len(primes)),
            "n_grid": n_grid,
            "du": du,
            "conductors_first_10": [int(c) for c in conductors[:10]],
            "conductors_last_5": [int(c) for c in conductors[-5:]],
            "elapsed_seconds": round(elapsed_s, 3),
        },
        "models": {
            "raw_cesaro": asdict(raw_metrics),
            "single_scale_kr": asdict(single_metrics),
            "ai_optimized_multiscale_kr": opt_res_clean,
        },
        "rademacher_null_tests": {
            "untuned_single_scale_M50": null_untuned,
            "ai_optimized_oos_M25": null_oos,
        },
        "quantum_rmt_and_li": rmt_res,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "staragi_grh_research_data.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rows = [
        asdict(raw_metrics),
        asdict(single_metrics),
        opt_res_clean["full_metrics"],
        opt_res_clean["oos_val_metrics"],
    ]
    csv_path = out_dir / "staragi_grh_summary_tables.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    return {
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "elapsed_seconds": round(elapsed_s, 3),
        "null_test_untuned_M50": {
            "real_stein": round(null_untuned["real_stein"], 3),
            "null_stein": f"{null_untuned['null_stein_mean']:.3f} ± {null_untuned['null_stein_std']:.3f}",
            "z_score": round(null_untuned["stein_z_score"], 2),
            "p_two_sided": round(null_untuned["stein_p_two_sided"], 4),
            "real_cond": round(null_untuned["real_cond"], 2),
            "null_cond": f"{null_untuned['null_cond_mean']:.2f} ± {null_untuned['null_cond_std']:.2f}",
        },
        "null_test_oos_M25": {
            "real_stein": round(null_oos["real_stein"], 3),
            "null_stein": f"{null_oos['null_stein_mean']:.3f} ± {null_oos['null_stein_std']:.3f}",
            "z_score": round(null_oos["stein_z_score"], 2),
            "p_two_sided": round(null_oos["stein_p_two_sided"], 4),
            "real_cond": round(null_oos["real_cond"], 2),
            "null_cond": f"{null_oos['null_cond_mean']:.2f} ± {null_oos['null_cond_std']:.2f}",
            "real_op_norm": round(null_oos["real_op_norm"], 3),
            "null_op_norm_mean": round(null_oos["null_op_norm_mean"], 3),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="STarAGI-GRH Quantum-Spectral & Variational SPD-Manifold Research Engine"
    )
    parser.add_argument("--M", type=int, default=50, help="Number of primitive odd-prime conductors.")
    parser.add_argument("--y-max", type=int, default=100_000, help="Prime cutoff y_max.")
    parser.add_argument("--n-grid", type=int, default=512, help="Log-scale grid resolution.")
    parser.add_argument("--n-null", type=int, default=100, help="Rademacher random-sign null trials.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="artifacts/file_generation/ttl=63d/output",
        help="Output directory for JSON and CSV research datasets.",
    )
    args = parser.parse_args()

    summary = run_research_pipeline(
        M=args.M,
        y_max=args.y_max,
        n_grid=args.n_grid,
        n_null=args.n_null,
        out_dir=Path(args.out_dir),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()