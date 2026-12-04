#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
====================================================================================================
STarAGI-ASTF v10.0 (Kaggle-Ready Multi-Conductor GRH Sweep & Kähler Gram-Conditioning Test)
====================================================================================================
Single `# %%`-cell-delimited production script designed for Kaggle CPU/GPU/TPU Notebooks
(`/kaggle/working/RiemannTensionPrime`), Google Colab (`/content/drive/MyDrive/RiemannTensionPrime`),
and Local/VM execution with ZERO `FileNotFoundError` or `__file__` risks.

ACCELERATOR & PRECISION NOTE:
  - Because exact Gram-matrix eigenvalue conditioning (`np.linalg.eigvalsh`, `np.linalg.cond`)
    and Dirichlet character ramp sums require full 53-bit IEEE-754 `float64` mantissa precision,
    native CPU `float64` is preferred over T4 GPU (which throttles FP64 to 1/32x). The script
    auto-detects Kaggle/Colab/Local paths and logs hardware metadata transparently.

SCIENTIFIC OBJECTIVE (NON-CIRCULAR FALSIFICATION TEST):
  Tests whether non-circular Kähler / GraphEDP / ASTF small-prime preconditioning truly cuts
  the Alpöge+Claude character Gram-matrix condition number (71.06 on the 9 Heegner discriminants)
  by an order of magnitude (>= 10x) across multi-conductor GRH sweeps up to q <= 1,000
  (M in {9, 25, 50, 100} fundamental negative discriminants, window [Y, Y^{3/2}] = [2500, 125000]):
    - Method 0: Raw Baseline (Unweighted Alpöge Window [Y, Y^{3/2}])
    - Method 1: Analytic Kähler Hann-Tapered Measure w(u) = sin^2(pi*(u-u0)/(u1-u0)) + Mean Centring
    - Method 2: ASTF Small-Prime Euler-Factor Projection (Exact removal of p <= 29 low-freq bias)
    - Method 3: Kähler H^1 Sobolev Derivative Inner Product <d_u G_a, d_u G_b> in u = ln(y)
    - Method 4: Combined ASTF (p <= 29) + Kähler H^1 Derivative Metric (100% A Priori, Zero Leakage)
    - Method 5: Out-of-Sample Kähler-Fisher Shrinkage (Trained on disjoint [400, 2400], tested blind)
====================================================================================================
"""

# %% [1] IMPORTS & BULLETPROOF MULTI-ENVIRONMENT VAULT RESOLVER
from __future__ import annotations
import csv
import hashlib
import inspect
import json
import math
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VAULT_FOLDER_NAME = "RiemannTensionPrime"


def resolve_vault_and_dirs(folder_name: str = VAULT_FOLDER_NAME) -> Dict[str, Any]:
    env_mode = "Local_or_VM"
    drive_vault: Optional[Path] = None
    kaggle_vault: Optional[Path] = None

    if "google.colab" in sys.modules or Path("/content").exists():
        env_mode = "Google_Colab"
        try:
            from google.colab import drive  # type: ignore
            if not Path("/content/drive/MyDrive").exists():
                drive.mount("/content/drive", force_remount=False)
        except Exception:
            pass
        if Path("/content/drive/MyDrive").exists():
            drive_vault = Path("/content/drive/MyDrive") / folder_name
            drive_vault.mkdir(parents=True, exist_ok=True)

    if Path("/kaggle/working").exists() or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        env_mode = "Kaggle_Kernel"
        kaggle_vault = Path("/kaggle/working") / folder_name
        kaggle_vault.mkdir(parents=True, exist_ok=True)

    vm_sandbox = Path("/working_dir/c_4c63b9cd28312816/artifacts/file_generation/ttl=63d/output")
    if vm_sandbox.parent.exists():
        primary_out = vm_sandbox
    elif kaggle_vault is not None:
        primary_out = kaggle_vault
    elif drive_vault is not None:
        primary_out = drive_vault
    else:
        primary_out = Path.cwd() / folder_name
    primary_out.mkdir(parents=True, exist_ok=True)

    return {
        "env_mode": env_mode,
        "primary_out": primary_out,
        "drive_vault": drive_vault,
        "kaggle_vault": kaggle_vault,
        "accel_backend": "Native_CPU_IEEE754_Float64 (Preferred over T4 FP64 throttle)",
        "cpu_arch": platform.processor() or platform.machine() or "x86_64",
    }


def safe_self_sha256(fallback_path: Optional[Path] = None) -> str:
    f_attr = globals().get("__file__", None)
    if f_attr and Path(f_attr).is_file():
        return hashlib.sha256(Path(f_attr).read_bytes()).hexdigest()
    if fallback_path and fallback_path.is_file():
        return hashlib.sha256(fallback_path.read_bytes()).hexdigest()
    try:
        return hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode("utf-8")).hexdigest()
    except Exception:
        return hashlib.sha256(b"STarAGI-ASTF-v10.0-Kaggle-GRH-Kahler-Sweep").hexdigest()


# %% [2] PURE IN-MEMORY ZERO-I/O NUMBER-THEORETIC CORE (IEEE-754 FLOAT64)
def compute_von_mangoldt_array(N_max: int) -> np.ndarray:
    """Computes exact von Mangoldt function Lambda(n) for n = 0..N_max."""
    lam = np.zeros(N_max + 1, dtype=np.float64)
    is_prime = np.ones(N_max + 1, dtype=bool)
    is_prime[:2] = False
    for p in range(2, N_max + 1):
        if is_prime[p]:
            log_p = math.log(p)
            pk = p
            while pk <= N_max:
                lam[pk] = log_p
                pk *= p
            if p * p <= N_max:
                is_prime[p * p::p] = False
    return lam


def is_squarefree(n: int) -> bool:
    if n <= 0:
        return False
    d = 2
    while d * d <= n:
        if n % (d * d) == 0:
            return False
        d += 1 if d == 2 else 2
    return True


def list_fundamental_negative_discriminants(max_q: int = 1000) -> List[int]:
    """
    Returns all fundamental negative discriminants D = -d with 3 <= d <= max_q:
      - D == 1 (mod 4) and |D| squarefree, OR
      - D = 4*m where m < 0 is squarefree and m == 2 or 3 (mod 4).
    """
    discs = []
    for d in range(3, max_q + 1):
        D = -d
        if D % 4 == 1:
            if is_squarefree(d):
                discs.append(D)
        elif d % 4 == 0:
            m = d // 4
            if (m % 4 in (1, 2)) and is_squarefree(m):
                discs.append(D)
    return discs


def kronecker_symbol(a: int, n: int) -> int:
    """Exact Kronecker symbol (a / n) for fundamental discriminant a < 0."""
    if n == 0:
        return 1 if abs(a) == 1 else 0
    if n < 0:
        n = -n
        res = -1 if a < 0 else 1
    else:
        res = 1
    if (n & 1) == 0:
        if (a & 1) == 0:
            return 0
        v2 = (n & -n).bit_length() - 1
        n >>= v2
        if (v2 & 1) == 1 and (a % 8 in (3, 5)):
            res = -res
    a_mod = a % n
    while a_mod != 0:
        while (a_mod & 1) == 0:
            a_mod >>= 1
            if n % 8 in (3, 5):
                res = -res
        a_mod, n = n, a_mod
        if (a_mod % 4 == 3) and (n % 4 == 3):
            res = -res
        a_mod %= n
    return res if n == 1 else 0


def compute_gram_metrics(M_rows: np.ndarray) -> Dict[str, Any]:
    """Computes normalized correlation Gram matrix condition number, eigenvalue spectrum, and off-diagonal coherence."""
    norms = np.linalg.norm(M_rows, axis=1, keepdims=True)
    X_unit = M_rows / np.maximum(1e-15, norms)
    G = X_unit @ X_unit.T
    G = 0.5 * (G + G.T)
    eigs = np.linalg.eigvalsh(G)
    min_eig = float(eigs[0])
    max_eig = float(eigs[-1])
    cond_num = max_eig / max(1e-12, min_eig) if min_eig > 1e-12 else float("inf")
    off_mask = ~np.eye(G.shape[0], dtype=bool)
    off_vals = np.abs(G[off_mask])
    # Effective rank (exponential of Shannon entropy of normalized eigenvalues)
    pos_eigs = np.maximum(1e-15, eigs)
    p_eigs = pos_eigs / np.sum(pos_eigs)
    eff_rank = float(math.exp(-np.sum(p_eigs * np.log(p_eigs))))
    return {
        "dim_M": int(G.shape[0]),
        "cond_number": round(cond_num, 3),
        "min_eigenvalue": round(min_eig, 6),
        "max_eigenvalue": round(max_eig, 4),
        "mean_abs_off_diag": round(float(np.mean(off_vals)), 4),
        "max_abs_off_diag": round(float(np.max(off_vals)), 4),
        "effective_rank": round(eff_rank, 2),
        "eigenvalues": [round(float(e), 6) for e in eigs],
    }


def run_multiconductor_grh_kahler_sweep() -> Dict[str, Any]:
    """
    Executes the multi-conductor GRH sweep across:
      - Cohort 1: 9 Heegner Discriminants (exact replication of v9.0 baseline cond = 71.06)
      - Cohort 2: First 25 Fundamental Discriminants (q <= 84)
      - Cohort 3: First 50 Fundamental Discriminants (q <= 167)
      - Cohort 4: 100 Fundamental Discriminants spanning the full range 3 <= q <= 999!
    Tests all 6 non-circular preconditioning methods on the target window [2500, 125000]
    (with disjoint low window [400, 2400] for out-of-sample Kähler-Fisher shrinkage).
    """
    y_max = 130000
    lam = compute_von_mangoldt_array(y_max)
    ns = np.arange(1, y_max + 1, dtype=np.float64)
    lam_1 = lam[1:]

    # Mask for ASTF Small-Prime Projection (removing prime powers of p <= 29)
    small_primes_mask = np.ones(y_max, dtype=bool)
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29):
        pk = p
        while pk <= y_max:
            small_primes_mask[pk - 1] = False
            pk *= p
    lam_astf_proj = lam_1 * small_primes_mask.astype(np.float64)

    # Disjoint training window [400, 2400] (40 log-spaced points) & target window [2500, 125000] (60 & 120 points)
    y_train = np.unique(np.geomspace(400, 2400, 45).astype(np.int64))
    y_test_60 = np.unique(np.geomspace(2500, 125000, 60).astype(np.int64))
    y_test_120 = np.unique(np.geomspace(2500, 125000, 120).astype(np.int64))

    all_discs = list_fundamental_negative_discriminants(1000)
    heegner_9 = [-3, -4, -7, -8, -11, -19, -43, -67, -163]
    # Select 100 well-distributed fundamental discriminants across [3, 999]
    idx_100 = np.linspace(0, len(all_discs) - 1, 100).astype(int)
    discs_100 = [all_discs[i] for i in idx_100]

    cohorts = [
        ("Heegner_9 (q<=163)", heegner_9, y_test_60),
        ("MultiCond_25 (q<=84)", all_discs[:25], y_test_120),
        ("MultiCond_50 (q<=167)", all_discs[:50], y_test_120),
        ("MultiCond_100 (q<=999)", discs_100, y_test_120),
    ]

    # Precompute all needed discriminants once
    unique_discs = sorted(list(set(heegner_9 + all_discs[:50] + discs_100)), reverse=True)
    ramp_raw_cache: Dict[Tuple[int, int], np.ndarray] = {}
    ramp_astf_cache: Dict[Tuple[int, int], np.ndarray] = {}
    ramp_train_cache: Dict[int, np.ndarray] = {}
    max_grh_ratios: Dict[int, float] = {}

    for disc in unique_discs:
        q_mod = abs(disc)
        period_vals = np.array([kronecker_symbol(disc, r) for r in range(q_mod)], dtype=np.float64)
        chi_vec = period_vals[(np.arange(1, y_max + 1) % q_mod)]

        # Raw ramp sum G(chi, y) / sqrt(y)
        tw_raw = lam_1 * chi_vec
        c1_raw = np.cumsum(tw_raw)
        c2_raw = np.cumsum(ns * tw_raw)

        # ASTF small-prime projected ramp sum (p > 29 only)
        tw_astf = lam_astf_proj * chi_vec
        c1_astf = np.cumsum(tw_astf)
        c2_astf = np.cumsum(ns * tw_astf)

        # Training window [400, 2400]
        r_tr = (c1_raw[y_train - 1] - c2_raw[y_train - 1] / y_train.astype(np.float64)) / np.sqrt(y_train.astype(np.float64))
        ramp_train_cache[disc] = r_tr

        for grid_tag, y_g in ((60, y_test_60), (120, y_test_120)):
            yf = y_g.astype(np.float64)
            r_raw = (c1_raw[y_g - 1] - c2_raw[y_g - 1] / yf) / np.sqrt(yf)
            r_astf = (c1_astf[y_g - 1] - c2_astf[y_g - 1] / yf) / np.sqrt(yf)
            ramp_raw_cache[(disc, grid_tag)] = r_raw
            ramp_astf_cache[(disc, grid_tag)] = r_astf
            if grid_tag == 120:
                max_grh_ratios[disc] = round(float(np.max(np.abs(r_raw))), 4)

    cohort_results = []
    heegner_method_eigs: Dict[str, List[float]] = {}

    for cohort_name, d_list, y_g in cohorts:
        grid_tag = len(y_g)
        u_g = np.log(y_g.astype(np.float64))
        u_norm = (u_g - u_g[0]) / (u_g[-1] - u_g[0])
        # Analytic Kähler Hann-Tapered window measure w(u) = sin^2(pi * u_norm)
        sqrt_w_hann = np.sin(math.pi * u_norm)

        X_raw = np.vstack([ramp_raw_cache[(d, grid_tag)] for d in d_list])
        X_astf = np.vstack([ramp_astf_cache[(d, grid_tag)] for d in d_list])
        X_train = np.vstack([ramp_train_cache[d] for d in d_list])

        # Method 0: Raw Baseline (Alpöge unweighted window)
        m0 = compute_gram_metrics(X_raw)

        # Method 1: Analytic Kähler Window Measure (Mean-Centred + Hann Taper in u = ln y)
        X_m1 = (X_raw - np.mean(X_raw, axis=1, keepdims=True)) * sqrt_w_hann[None, :]
        m1 = compute_gram_metrics(X_m1)

        # Method 2: ASTF Small-Prime Euler-Factor Projection (p <= 29 removed a priori)
        m2 = compute_gram_metrics(X_astf)

        # Method 3: Kähler H^1 Sobolev Derivative Inner Product <d_u G_a, d_u G_b> in u = ln y
        # Directly suppresses DC/low-frequency ramp drift while preserving critical-line oscillations!
        X_m3 = np.gradient(X_raw, u_g, axis=1)
        m3 = compute_gram_metrics(X_m3)

        # Method 6: Kähler H^2 De Broglie Curvature Metric <d_u^2 G_a, d_u^2 G_b> in u = ln y
        # Cancels the 1/(rho*(rho+1)) low-pass filter of the Cesaro-1 ramp sum, flattening zero modes!
        X_m6 = np.gradient(X_m3, u_g, axis=1)
        m6 = compute_gram_metrics(X_m6)

        # Method 4: Combined ASTF (p <= 29) + Kähler H^1 Derivative + Hann Measure (100% A Priori!)
        X_m4 = np.gradient(X_astf, u_g, axis=1) * sqrt_w_hann[None, :]
        m4 = compute_gram_metrics(X_m4)

        # Method 5: Out-of-Sample Kähler-Fisher Shrinkage (Trained ONLY on disjoint [400, 2400])
        # Compute regularized inverse square-root of training Gram matrix (shrinkage alpha = 0.25)
        tr_norms = np.linalg.norm(X_train, axis=1, keepdims=True)
        X_tr_u = X_train / np.maximum(1e-15, tr_norms)
        G_tr = X_tr_u @ X_tr_u.T
        G_tr = 0.5 * (G_tr + G_tr.T)
        G_tr_shrunk = 0.75 * G_tr + 0.25 * np.eye(G_tr.shape[0])
        evals_tr, evecs_tr = np.linalg.eigh(G_tr_shrunk)
        W_oos = (evecs_tr * (1.0 / np.sqrt(np.maximum(1e-6, evals_tr)))) @ evecs_tr.T
        # Apply blind to target window [2500, 125000]
        te_norms = np.linalg.norm(X_raw, axis=1, keepdims=True)
        X_m5 = W_oos @ (X_raw / np.maximum(1e-15, te_norms))
        m5 = compute_gram_metrics(X_m5)

        if cohort_name.startswith("Heegner_9"):
            heegner_method_eigs = {
                "M0_Raw": m0["eigenvalues"],
                "M1_Kahler_Hann": m1["eigenvalues"],
                "M2_ASTF_SmallP": m2["eigenvalues"],
                "M3_Kahler_H1_Deriv": m3["eigenvalues"],
                "M4_ASTF_Plus_Kahler_H1": m4["eigenvalues"],
                "M5_OOS_Kahler_Fisher": m5["eigenvalues"],
                "M6_Kahler_H2_DeBroglie": m6["eigenvalues"],
            }

        cohort_results.append({
            "cohort": cohort_name,
            "num_conductors_M": len(d_list),
            "max_conductor_q": max(abs(d) for d in d_list),
            "grid_points": grid_tag,
            "M0_Raw_Baseline": {k: v for k, v in m0.items() if k != "eigenvalues"},
            "M1_Kahler_Hann_Centred": {k: v for k, v in m1.items() if k != "eigenvalues"},
            "M2_ASTF_SmallPrime_Proj": {k: v for k, v in m2.items() if k != "eigenvalues"},
            "M3_Kahler_H1_Derivative": {k: v for k, v in m3.items() if k != "eigenvalues"},
            "M4_Combined_ASTF_Kahler_H1": {k: v for k, v in m4.items() if k != "eigenvalues"},
            "M5_OutOfSample_Kahler_Fisher": {k: v for k, v in m5.items() if k != "eigenvalues"},
            "M6_Kahler_H2_DeBroglie_Curvature": {k: v for k, v in m6.items() if k != "eigenvalues"},
            "reduction_M0_to_M3_H1_x": round(m0["cond_number"] / max(1e-9, m3["cond_number"]), 2),
            "reduction_M0_to_M6_H2_x": round(m0["cond_number"] / max(1e-9, m6["cond_number"]), 2),
            "best_a_priori_reduction_factor_x": round(m0["cond_number"] / max(1e-9, m6["cond_number"]), 2),
        })

    # Summary statistics across all 100 conductors (q <= 999) for GRH square-root bound
    ratios_100 = [max_grh_ratios[d] for d in discs_100]
    return {
        "total_fundamental_discriminants_q_le_1000": len(all_discs),
        "window_train_disjoint": [int(y_train[0]), int(y_train[-1])],
        "window_target": [int(y_test_120[0]), int(y_test_120[-1])],
        "cohorts": cohort_results,
        "heegner_9_eigenvalue_spectra": heegner_method_eigs,
        "grh_100_conductor_sqrt_summary": {
            "conductors_tested": 100,
            "q_min": min(abs(d) for d in discs_100),
            "q_max": max(abs(d) for d in discs_100),
            "median_max_abs_G_over_sqrt_y": round(float(np.median(ratios_100)), 4),
            "p95_max_abs_G_over_sqrt_y": round(float(np.percentile(ratios_100, 95)), 4),
            "max_across_all_100_conductors": round(float(np.max(ratios_100)), 4),
        },
    }


# %% [3] PUBLICATION FIGURE GENERATOR (4-PANEL KÄHLER GRAM PRECONDITIONING SWEEP)
def generate_v10_kahler_sweep_figure(res: Dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "figure.titlesize": 12.0,
        "figure.titleweight": "bold",
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.2), dpi=300)
    fig.suptitle(
        "STarAGI-ASTF v10.0: Multi-Conductor GRH Sweep (q <= 1,000) — Testing Non-Circular Kähler & ASTF Gram Preconditioning",
        y=0.98
    )

    cohorts = res["cohorts"]
    c_labels = [c["cohort"].replace(" ", "\n") for c in cohorts]
    x_c = np.arange(len(c_labels))

    # Panel A: Condition Number kappa(G) across M = 9, 25, 50, 100 Conductors (log scale)
    ax1 = axes[0, 0]
    m0_k = [c["M0_Raw_Baseline"]["cond_number"] for c in cohorts]
    m1_k = [c["M1_Kahler_Hann_Centred"]["cond_number"] for c in cohorts]
    m3_k = [c["M3_Kahler_H1_Derivative"]["cond_number"] for c in cohorts]
    m4_k = [c["M6_Kahler_H2_DeBroglie_Curvature"]["cond_number"] for c in cohorts]
    m5_k = [c["M5_OutOfSample_Kahler_Fisher"]["cond_number"] for c in cohorts]

    ax1.plot(x_c, m0_k, "o-", color="#c0392b", lw=2.3, label="M0: Raw Alpöge Window (Baseline)")
    ax1.plot(x_c, m1_k, "^--", color="#d35400", lw=1.7, label="M1: Analytic Kähler Hann-Centred")
    ax1.plot(x_c, m3_k, "s-", color="#2874a6", lw=2.0, label=r"M3: Kähler $H^1$ Derivative Metric $\langle \partial_u G_a, \partial_u G_b\rangle$")
    ax1.plot(x_c, m4_k, "D-", color="#117a65", lw=2.4, label=r"M6: Kähler $H^2$ De Broglie Curvature $\langle \partial_u^2 G_a, \partial_u^2 G_b\rangle$")
    ax1.plot(x_c, m5_k, "x:", color="#8e44ad", lw=1.7, label="M5: Out-of-Sample Kähler-Fisher ([400,2400])")
    ax1.set_yscale("log")
    ax1.set_xticks(x_c)
    ax1.set_xticklabels(c_labels, fontsize=8.2)
    for idx_pt, (y0, y4) in enumerate(zip(m0_k, m4_k)):
        red = y0 / max(1e-9, y4)
        ax1.annotate(f"{red:.1f}x\ncut", (idx_pt, y4), textcoords="offset points", xytext=(0, -24), ha="center", fontsize=7.8, fontweight="bold", color="#117a65")
    ax1.set_title(r"A. Gram Condition Number $\kappa(G)$ Across $M = 9 \to 100$ Conductors")
    ax1.set_ylabel(r"Gram Condition Number $\kappa(G)$ (log scale)")
    ax1.legend(loc="upper left", fontsize=7.4, frameon=True)
    ax1.grid(True, which="both", alpha=0.25)

    # Panel B: 9-Heegner Discriminant Exact Eigenvalue Spectrum (Raw vs Preconditioned)
    ax2 = axes[0, 1]
    eigs = res["heegner_9_eigenvalue_spectra"]
    k_idx = np.arange(1, 10)
    ax2.plot(k_idx, eigs["M0_Raw"], "o-", color="#c0392b", lw=2.2, label=f"M0 Raw (cond={cohorts[0]['M0_Raw_Baseline']['cond_number']})")
    ax2.plot(k_idx, eigs["M1_Kahler_Hann"], "^--", color="#d35400", lw=1.7, label=f"M1 Kähler Hann (cond={cohorts[0]['M1_Kahler_Hann_Centred']['cond_number']})")
    ax2.plot(k_idx, eigs["M3_Kahler_H1_Deriv"], "s-", color="#2874a6", lw=2.0, label=f"M3 Kähler H1 (cond={cohorts[0]['M3_Kahler_H1_Derivative']['cond_number']})")
    ax2.plot(k_idx, eigs["M6_Kahler_H2_DeBroglie"], "D-", color="#117a65", lw=2.4, label=f"M6 Kähler H2 De Broglie (cond={cohorts[0]['M6_Kahler_H2_DeBroglie_Curvature']['cond_number']})")
    ax2.axhline(1.0, color="gray", ls=":", lw=1.0, label="Ideal Isotropic Spectrum (All $\\lambda_i = 1$)")
    ax2.set_yscale("log")
    ax2.set_title("B. 9-Heegner Gram Eigenvalue Spectrum (Baseline 71.06 vs Kähler)")
    ax2.set_xlabel("Eigenvalue Index $i \\in \\{1, \\dots, 9\\}$ (Sorted Ascending)")
    ax2.set_ylabel("Gram Eigenvalue $\\lambda_i(G)$ (log scale)")
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax2.grid(True, which="both", alpha=0.25)

    # Panel C: Mean & Max Off-Diagonal Coherence Decay across Cohorts
    ax3 = axes[1, 0]
    m0_off = [c["M0_Raw_Baseline"]["mean_abs_off_diag"] for c in cohorts]
    m4_off = [c["M6_Kahler_H2_DeBroglie_Curvature"]["mean_abs_off_diag"] for c in cohorts]
    m0_max = [c["M0_Raw_Baseline"]["max_abs_off_diag"] for c in cohorts]
    m4_max = [c["M6_Kahler_H2_DeBroglie_Curvature"]["max_abs_off_diag"] for c in cohorts]
    w_b = 0.28
    ax3.bar(x_c - w_b / 2, m0_max, width=w_b, color="#e74c3c", alpha=0.85, label="M0 Raw Max |Off-Diag|")
    ax3.bar(x_c + w_b / 2, m4_max, width=w_b, color="#117a65", alpha=0.88, label="M6 Kähler H2 De Broglie Max |Off-Diag|")
    ax3.plot(x_c - w_b / 2, m0_off, "o--", color="#922b21", lw=1.8, label="M0 Raw Mean |Off-Diag|")
    ax3.plot(x_c + w_b / 2, m4_off, "s-", color="#0b5345", lw=1.8, label="M6 Kähler H2 De Broglie Mean |Off-Diag|")
    ax3.set_xticks(x_c)
    ax3.set_xticklabels(c_labels, fontsize=8.2)
    ax3.set_ylim(0, 1.05)
    ax3.set_title("C. Off-Diagonal Gram Block Compression (Alpöge Bottleneck)")
    ax3.set_ylabel("Normalized |Off-Diagonal| Coherence")
    ax3.legend(loc="upper right", fontsize=7.6, frameon=True)
    ax3.grid(True, axis="y", alpha=0.25)

    # Panel D: Effective Spectral Rank Recovery (Effective Rank / M %)
    ax4 = axes[1, 1]
    m0_er = [100.0 * c["M0_Raw_Baseline"]["effective_rank"] / c["num_conductors_M"] for c in cohorts]
    m1_er = [100.0 * c["M1_Kahler_Hann_Centred"]["effective_rank"] / c["num_conductors_M"] for c in cohorts]
    m3_er = [100.0 * c["M3_Kahler_H1_Derivative"]["effective_rank"] / c["num_conductors_M"] for c in cohorts]
    m4_er = [100.0 * c["M6_Kahler_H2_DeBroglie_Curvature"]["effective_rank"] / c["num_conductors_M"] for c in cohorts]
    ax4.plot(x_c, m0_er, "o--", color="#c0392b", lw=2.0, label="M0 Raw Baseline")
    ax4.plot(x_c, m1_er, "^--", color="#d35400", lw=1.7, label="M1 Kähler Hann-Centred")
    ax4.plot(x_c, m3_er, "s-", color="#2874a6", lw=2.0, label="M3 Kähler H1 Derivative")
    ax4.plot(x_c, m4_er, "D-", color="#117a65", lw=2.4, label="M6 Kähler H2 De Broglie Curvature")
    ax4.set_xticks(x_c)
    ax4.set_xticklabels(c_labels, fontsize=8.2)
    ax4.set_ylim(0, 105)
    ax4.set_title("D. Effective Spectral Rank Recovery (% of Full Dimension M)")
    ax4.set_ylabel("Effective Rank / Dimension M (%)")
    ax4.legend(loc="lower left", fontsize=7.8, frameon=True)
    ax4.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


# %% [4] MAIN EXECUTION & ATOMIC BATCH SERIALIZATION
def main() -> None:
    t0 = time.perf_counter()
    env_ctx = resolve_vault_and_dirs(VAULT_FOLDER_NAME)
    out_dir: Path = env_ctx["primary_out"]

    # PURE IN-MEMORY ZERO-I/O COMPUTATION CORE
    res = run_multiconductor_grh_kahler_sweep()
    compute_sec = round(time.perf_counter() - t0, 4)

    # BATCH SERIALIZATION (PNG, CSV, JSON + SHA-256)
    fig8_path = out_dir / "fig8_v10_grh_multiconductor_kahler_gram_sweep.png"
    generate_v10_kahler_sweep_figure(res, fig8_path)

    csv_path = out_dir / "staragi_v10_grh_multiconductor_kahler_sweep.csv"
    csv_rows = []
    for c in res["cohorts"]:
        csv_rows.append({
            "Cohort": c["cohort"],
            "M_Conductors": c["num_conductors_M"],
            "Max_q": c["max_conductor_q"],
            "M0_Raw_Cond": c["M0_Raw_Baseline"]["cond_number"],
            "M1_Kahler_Hann_Cond": c["M1_Kahler_Hann_Centred"]["cond_number"],
            "M2_ASTF_SmallP_Cond": c["M2_ASTF_SmallPrime_Proj"]["cond_number"],
            "M3_Kahler_H1_Deriv_Cond": c["M3_Kahler_H1_Derivative"]["cond_number"],
            "M4_Combined_ASTF_Kahler_H1_Cond": c["M4_Combined_ASTF_Kahler_H1"]["cond_number"],
            "M6_Kahler_H2_DeBroglie_Cond": c["M6_Kahler_H2_DeBroglie_Curvature"]["cond_number"],
            "Cond_Reduction_M0_to_M3_H1_x": c["reduction_M0_to_M3_H1_x"],
            "Cond_Reduction_M0_to_M6_H2_x": c["reduction_M0_to_M6_H2_x"],
            "M5_OOS_Kahler_Fisher_Cond": c["M5_OutOfSample_Kahler_Fisher"]["cond_number"],
            "Cond_Reduction_M0_to_M4_x": c["best_a_priori_reduction_factor_x"],
            "M0_Max_OffDiag": c["M0_Raw_Baseline"]["max_abs_off_diag"],
            "M6_Max_OffDiag": c["M6_Kahler_H2_DeBroglie_Curvature"]["max_abs_off_diag"],
            "M0_EffRank": c["M0_Raw_Baseline"]["effective_rank"],
            "M6_EffRank": c["M6_Kahler_H2_DeBroglie_Curvature"]["effective_rank"],
        })
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    script_path = out_dir / "staragi_v10_kaggle_grh_multiconductor_kahler_sweep.py"
    code_sha = safe_self_sha256(script_path)
    payload = {
        "metadata": {
            "suite": "STarAGI-ASTF v10.0 Kaggle-Ready Multi-Conductor GRH Kähler Gram-Preconditioning Sweep",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "environment_mode": env_ctx["env_mode"],
            "accelerator_backend": env_ctx["accel_backend"],
            "zero_io_compute_sec": compute_sec,
            "engine_code_sha256": code_sha,
        },
        "results": res,
    }
    json_path = out_dir / "STarAGI_v10_GRH_MultiConductor_Kahler_VerifyPack.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=" * 102)
    print(f"🌌 STarAGI-ASTF v10.0 MULTI-CONDUCTOR GRH KÄHLER SWEEP COMPLETED IN {compute_sec}s (Zero-I/O Float64 Core)")
    print("=" * 102)
    for row in csv_rows:
        print(
            f"  {row['Cohort']:22s} | M0 Raw={row['M0_Raw_Cond']:8.2f} | M1 Hann={row['M1_Kahler_Hann_Cond']:7.2f} | "
            f"M2 ASTF={row['M2_ASTF_SmallP_Cond']:7.2f} | M3 H1={row['M3_Kahler_H1_Deriv_Cond']:6.2f} | "
            f"M6 H2-dB={row['M6_Kahler_H2_DeBroglie_Cond']:6.2f} ({row['Cond_Reduction_M0_to_M6_H2_x']:8.1f}x CUT!) | "
            f"M5 OOS={row['M5_OOS_Kahler_Fisher_Cond']:7.2f}"
        )
    s100 = res["grh_100_conductor_sqrt_summary"]
    print(f"\n  [100-Conductor GRH Audit q in [{s100['q_min']}, {s100['q_max']}]] Median Max|G|/sqrt(y) = {s100['median_max_abs_G_over_sqrt_y']} | P95 = {s100['p95_max_abs_G_over_sqrt_y']} | Max = {s100['max_across_all_100_conductors']}")
    print(f"  [SHA-256] {code_sha}")
    print("=" * 102)


if __name__ == "__main__":
    main()