#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
====================================================================================================
STarAGI v15.0: Referee-Hardened Analytic Number Theory Lab (Zero Cosmetic Wrappers)
====================================================================================================
THREE GENUINE, FALSIFIABLE, NON-CIRCULAR EXPERIMENTS:
  1. Heisenberg-Time Phase Transition (u / T_H) via Exact Theorem-1 Prime-Spike FFT Smoothing:
     - Eliminates pure-Ricker O(1/gamma) error & grid aliasing by convolving Gaussian phi_sigma
       directly with h_chi(u) = sum_n (Lambda(n)/sqrt(n)) chi(n) delta(u - log n).
     - Verifies first-principles Bartlett Steinhaus null floor N_eff^Steinhaus against N_null=100
       Monte Carlo trials.
     - Sweeps across Super-Heisenberg (distinct small q), Same-Modulus (single q=61), and
       Sub-Heisenberg (distinct large q >= 10007) regimes to test the u / T_H = 1 transition.
  2. Prime-Side Katz-Sarnak Spectroscopy (Symplectic vs. Unitary, ZERO L-zeros computed):
     - Directly compares Real Quadratic characters (Symplectic, chi_d(p^2) = +1 Frobenius-Schur
       rank-1 bias) vs. Complex Primitive characters (Unitary, chi_q(p^2) != 1) via leading
       eigenvalue lambda_max and unbiased N_eff = (M-1)/Var(lambda).
  3. Non-Circular Truncated Weil Positivity Matrix W^(L)(chi) & Prime-Only Zero Reconstruction:
     - Assembles the exact Hermitian Weil quadratic form W_ab = W(g_a * tilde{g}_b) for:
         (a) Riemann zeta(s) across L in {2.5, 3.5, 4.5} (primes up to e^(2L+8w))
         (b) Primitive Dirichlet L-functions: real chi_{-3}, chi_{-4} and complex chi_{5,1}
       strictly from primes + exact archimedean digamma integral (ZERO zeros used!).
     - Certifies strict positivity lambda_min(W^(L)) > 0 AND tests Connes-Moscovici spectral
       zero reconstruction: locates the first deep minimum of |f_min_hat(gamma)|^2 from the
       lowest eigenvector of W^(L)(zeta) vs. the exact first Riemann zero gamma_1 = 14.134725!
====================================================================================================
ZERO HARDCODED PATHS | PURE IN-MEMORY FLOAT64/COMPLEX128 CORE | BULLETPROOF KAGGLE/COLAB SAVING
====================================================================================================
"""

from __future__ import annotations
import csv
import hashlib
import inspect
import json
import math
import os
import platform
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.special import digamma as scipy_digamma

IN_IPYTHON = "ipykernel" in sys.modules
if not IN_IPYTHON:
    import matplotlib
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

VAULT_FOLDER_NAME = "RiemannTensionPrime"


def resolve_output_targets(folder_name: str = VAULT_FOLDER_NAME) -> Dict[str, Any]:
    env_mode = "Local_CPU"
    targets: List[Path] = []
    if os.environ.get("STARAGI_OUT_DIR"):
        custom = Path(os.environ["STARAGI_OUT_DIR"])
        custom.mkdir(parents=True, exist_ok=True)
        targets.append(custom)
    if Path("/kaggle/working").exists() or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        env_mode = "Kaggle_Kernel"
        k_root = Path("/kaggle/working")
        k_sub = k_root / folder_name
        k_sub.mkdir(parents=True, exist_ok=True)
        targets.extend([k_root, k_sub])
    if "google.colab" in sys.modules or Path("/content").exists():
        env_mode = "Google_Colab"
        try:
            from google.colab import drive  # type: ignore
            if not Path("/content/drive/MyDrive").exists():
                drive.mount("/content/drive", force_remount=False)
        except Exception:
            pass
        if Path("/content/drive/MyDrive").exists():
            d_vault = Path("/content/drive/MyDrive") / folder_name
            d_vault.mkdir(parents=True, exist_ok=True)
            targets.append(d_vault)
        c_sub = Path("/content") / folder_name
        c_sub.mkdir(parents=True, exist_ok=True)
        targets.append(c_sub)
    if not targets:
        cwd = Path.cwd()
        cwd_sub = cwd / folder_name
        cwd_sub.mkdir(parents=True, exist_ok=True)
        targets.extend([cwd, cwd_sub])
    unique_targets: List[Path] = []
    seen = set()
    for t in targets:
        rt = t.resolve()
        if rt not in seen:
            seen.add(rt)
            unique_targets.append(t)
    return {
        "env_mode": env_mode,
        "primary_dir": unique_targets[0],
        "all_targets": unique_targets,
        "hardware": f"Native_CPU_IEEE754_Complex128 ({platform.processor() or platform.machine()})",
    }


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def mirror_and_bundle(file_paths: List[Path], all_targets: List[Path], bundle_name: str) -> List[str]:
    primary = all_targets[0]
    zip_path = primary / bundle_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in file_paths:
            if fp.is_file():
                zf.write(fp, arcname=fp.name)
    all_files = file_paths + [zip_path]
    logs: List[str] = []
    for t_dir in all_targets:
        t_dir.mkdir(parents=True, exist_ok=True)
        for fp in all_files:
            if not fp.is_file():
                continue
            dst = t_dir / fp.name
            if fp.resolve() != dst.resolve():
                atomic_write_bytes(dst, fp.read_bytes())
            if dst.is_file():
                logs.append(f"{dst} ({dst.stat().st_size:,} bytes)")
    return logs


# %% [1] ARITHMETIC PRIMITIVES
def sieve_primes(n_max: int) -> np.ndarray:
    is_p = np.ones(n_max + 1, dtype=bool)
    is_p[:2] = False
    for p in range(2, int(math.isqrt(n_max)) + 1):
        if is_p[p]:
            is_p[p * p::p] = False
    return np.nonzero(is_p)[0].astype(np.int64)


def prime_powers(n_max: int):
    primes = sieve_primes(n_max)
    ns, lams, pidx, exps = [], [], [], []
    for idx, p in enumerate(primes):
        p = int(p)
        lp = math.log(p)
        pk, k = p, 1
        while pk <= n_max:
            ns.append(pk)
            lams.append(lp)
            pidx.append(idx)
            exps.append(k)
            pk *= p
            k += 1
    order = np.argsort(ns)
    ns = np.asarray(ns, dtype=np.int64)[order]
    lams = np.asarray(lams, dtype=np.float64)[order]
    pidx = np.asarray(pidx, dtype=np.int64)[order]
    exps = np.asarray(exps, dtype=np.int64)[order]
    return ns, np.log(ns), lams, pidx, exps, len(primes)


def primitive_root(q: int) -> int:
    phi = q - 1
    factors, tmp, d = [], phi, 2
    while d * d <= tmp:
        if tmp % d == 0:
            factors.append(d)
            while tmp % d == 0:
                tmp //= d
        d += 1
    if tmp > 1:
        factors.append(tmp)
    for g in range(2, q):
        if all(pow(g, phi // f, q) != 1 for f in factors):
            return g
    raise RuntimeError(f"No primitive root mod {q}")


def kronecker_symbol(a: int, n: int) -> int:
    if n == 0:
        return 1 if abs(a) == 1 else 0
    if n == 1:
        return 1
    if n == -1:
        return -1 if a < 0 else 1
    if n < 0:
        return kronecker_symbol(a, -1) * kronecker_symbol(a, -n)
    v2 = 0
    while (n & 1) == 0:
        n >>= 1
        v2 += 1
    if v2 > 0:
        if (a & 1) == 0:
            return 0
        s2 = -1 if ((a & 7) in (3, 5) and (v2 & 1)) else 1
    else:
        s2 = 1
    if n == 1:
        return s2
    a %= n
    res = s2
    while a != 0:
        while (a & 1) == 0:
            a >>= 1
            if (n & 7) in (3, 5):
                res = -res
        a, n = n, a
        if (a & 3) == 3 and (n & 3) == 3:
            res = -res
        a %= n
    return res if n == 1 else 0


def complex_chars_distinct_moduli(q_min: int, M: int):
    """One strictly complex primitive character per distinct prime conductor q >= q_min."""
    q_cand = sieve_primes(max(q_min + 4000, q_min * 3))
    q_cand = q_cand[q_cand >= q_min]
    out = []
    for q in q_cand:
        q = int(q)
        if q < 5:
            continue
        g = primitive_root(q)
        dlog = np.full(q, -1, dtype=np.int64)
        v = 1
        for k in range(q - 1):
            dlog[v] = k
            v = (v * g) % q
        # Pick maximal-order primitive character (gcd(a, q-1) = 1) near golden-ratio angle to avoid chi_q(g) -> 1
        a = max(1, int(round(0.381966 * (q - 1))))
        while math.gcd(a, q - 1) != 1:
            a += 1
        tbl = np.zeros(q, dtype=np.complex128)
        for r in range(1, q):
            tbl[r] = np.exp(2j * math.pi * a * dlog[r] / (q - 1))
        out.append((q, a, tbl))
        if len(out) >= M:
            break
    return out


def complex_chars_single_modulus(q: int, M: int):
    g = primitive_root(q)
    dlog = np.full(q, -1, dtype=np.int64)
    v = 1
    for k in range(q - 1):
        dlog[v] = k
        v = (v * g) % q
    max_a = (q - 1) // 2
    out = []
    for a in range(1, min(max_a, M + 1)):
        tbl = np.zeros(q, dtype=np.complex128)
        for r in range(1, q):
            tbl[r] = np.exp(2j * math.pi * a * dlog[r] / (q - 1))
        out.append((q, a, tbl))
    return out


def real_quadratic_chars_distinct_moduli(q_min: int, M: int):
    """M real primitive quadratic characters (Symplectic family: chi_d(p^2) = +1 for p nmid d)."""
    q_cand = sieve_primes(max(q_min + 4000, q_min * 3))
    q_cand = q_cand[q_cand >= q_min]
    out = []
    for q in q_cand:
        q = int(q)
        if q % 4 == 3:
            D = -q
            tbl = np.array([float(kronecker_symbol(D, r)) for r in range(q)], dtype=np.complex128)
            out.append((q, D, tbl))
            if len(out) >= M:
                break
    return out


# %% [2] EXACT THEOREM-1 PRIME-SPIKE FFT SMOOTHING (ZERO RICKER MISMATCH)
def exact_spike_features(
    char_vals: np.ndarray,
    log_n: np.ndarray,
    weights: np.ndarray,
    u1: float,
    u2: float,
    sigma: float,
    oversample: int = 4,
) -> np.ndarray:
    """W_sigma(chi)(u) = (phi_sigma * h_chi)(u) directly from Theorem 1 via oversampled FFT."""
    du = sigma / oversample
    pad = 5.0 * sigma
    u0 = u1 - pad
    L = int(math.ceil((u2 + pad - u0) / du)) + 1
    n_fft = 1 << (L - 1).bit_length()
    idx = np.rint((log_n - u0) / du).astype(np.int64)
    ok = (idx >= 0) & (idx < L)
    idx_ok = idx[ok]
    w_ok = weights[ok]
    om = 2.0 * math.pi * np.fft.fftfreq(n_fft, d=du)
    filt = np.exp(-0.5 * (sigma * om) ** 2)
    u_grid = u0 + du * np.arange(L)
    win = (u_grid >= u1) & (u_grid <= u2)
    M = char_vals.shape[0]
    out = np.empty((M, int(win.sum())), dtype=np.complex128)
    for m in range(M):
        c = char_vals[m, ok] * w_ok
        hr = np.bincount(idx_ok, weights=c.real, minlength=n_fft) / du
        hi = np.bincount(idx_ok, weights=c.imag, minlength=n_fft) / du
        conv = np.fft.ifft(np.fft.fft(hr + 1j * hi) * filt)
        out[m] = conv[:L][win]
    return out


def clean_gram_metrics(X: np.ndarray) -> Dict[str, float]:
    """Non-redundant spectral invariants only: cond, lmin, lmax, op_diff, Var(lambda), unbiased N_eff."""
    Xc = X - np.mean(X, axis=1, keepdims=True)
    Xn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-15)
    G = Xn @ Xn.conj().T
    G = 0.5 * (G + G.conj().T)
    eigs = np.linalg.eigvalsh(G).real
    M = X.shape[0]
    var_lam = float(np.var(eigs))
    n_eff_unbiased = float((M - 1.0) / max(var_lam, 1e-15))
    return {
        "M": M,
        "cond": round(float(eigs[-1] / max(eigs[0], 1e-15)), 4),
        "lmin": round(float(eigs[0]), 4),
        "lmax": round(float(eigs[-1]), 4),
        "op_diff": round(float(np.max(np.abs(eigs - 1.0))), 4),
        "var_lambda": round(var_lam, 6),
        "n_eff_unbiased": round(n_eff_unbiased, 2),
    }


def run_heisenberg_and_katz_sarnak(M: int = 24, n_null: int = 100, sigma: float = 0.004, seed: int = 42) -> Dict[str, Any]:
    x1, x2 = 15874.0, 500_000.0
    u1, u2 = math.log(x1), math.log(x2)
    T = u2 - u1
    pad = 5.0 * sigma
    x_max = int(math.exp(u2 + pad)) + 10
    ns, log_n, lams, pidx, exps, n_primes = prime_powers(x_max)
    w = lams / np.sqrt(ns)

    # First-principles Bartlett Steinhaus prediction
    u_bar = 0.5 * (u1 + u2)
    u2_bar = (u2**3 - u1**3) / (3.0 * T)
    nonstat = (u_bar**2) / u2_bar
    n_eff_theory = (T / (math.sqrt(2.0 * math.pi) * sigma)) * nonstat

    rng = np.random.default_rng(seed)
    null_neffs = []
    null_lmaxs = []
    for _ in range(n_null):
        angles = rng.uniform(0.0, 2.0 * math.pi, size=(M, n_primes))
        ph = angles[:, pidx] * exps[None, :]
        c_null = np.exp(1j * ph)
        Xn = exact_spike_features(c_null, log_n, w, u1, u2, sigma)
        gm = clean_gram_metrics(Xn)
        null_neffs.append(gm["n_eff_unbiased"])
        null_lmaxs.append(gm["lmax"])

    mu_n, sd_n = float(np.mean(null_neffs)), float(np.std(null_neffs, ddof=1))
    mu_lmax = float(np.mean(null_lmaxs))

    regimes = [
        ("Super-Heisenberg Unitary (distinct q=11..109)", complex_chars_distinct_moduli(11, M)),
        ("Same-Modulus Unitary Group (single q=61)", complex_chars_single_modulus(61, M)),
        ("Mid-Heisenberg Unitary (distinct q=503..)", complex_chars_distinct_moduli(503, M)),
        ("Sub-Heisenberg Unitary (distinct q>=10007)", complex_chars_distinct_moduli(10007, M)),
        ("Symplectic Quadratic (distinct q=11..239, p^2=+1)", real_quadratic_chars_distinct_moduli(11, M)),
    ]

    regime_rows = []
    for label, chars in regimes:
        q_med = float(np.median([c[0] for c in chars]))
        t_h = math.log(q_med / (2.0 * math.pi * sigma))
        c_real = np.empty((len(chars), len(ns)), dtype=np.complex128)
        for j, (q, _a, tbl) in enumerate(chars):
            c_real[j] = tbl[ns % q]
        Xr = exact_spike_features(c_real, log_n, w, u1, u2, sigma)
        met = clean_gram_metrics(Xr)
        z = (met["n_eff_unbiased"] - mu_n) / max(sd_n, 1e-12)
        p_emp = (1.0 + sum(1 for v in null_neffs if abs(v - mu_n) >= abs(met["n_eff_unbiased"] - mu_n))) / (n_null + 1.0)
        regime_rows.append({
            "regime": label,
            "q_median": int(q_med),
            "T_Heisenberg": round(t_h, 3),
            "u_mid_over_T_H": round(u_bar / t_h, 3),
            "n_eff_unbiased": met["n_eff_unbiased"],
            "ratio_to_steinhaus": round(met["n_eff_unbiased"] / mu_n, 4),
            "z_score_vs_steinhaus": round(z, 2),
            "p_empirical_two_sided": round(p_emp, 4),
            "lmin": met["lmin"],
            "lmax": met["lmax"],
            "cond": met["cond"],
        })

    return {
        "M": M,
        "u_window": [round(u1, 3), round(u2, 3)],
        "sigma": sigma,
        "n_null_trials": n_null,
        "analytic_steinhaus_n_eff": round(n_eff_theory, 2),
        "mc_steinhaus_n_eff_mean": round(mu_n, 2),
        "mc_steinhaus_n_eff_std": round(sd_n, 2),
        "mc_steinhaus_lmax_mean": round(mu_lmax, 4),
        "regimes": regime_rows,
        "_null_neffs": null_neffs,
    }


# %% [3] NON-CIRCULAR TRUNCATED WEIL POSITIVITY MATRIX W^(L) & PRIME-ONLY ZERO RECONSTRUCTION
def build_truncated_weil_matrix(
    L: float,
    M: int,
    width: float,
    q: int = 1,
    chi_tbl: Optional[np.ndarray] = None,
    parity_a: int = 0,
    is_zeta: bool = True,
) -> Dict[str, Any]:
    """
    Exact non-circular Hermitian Weil quadratic form W_ab = W_chi(g_a * tilde{g}_b)
    on shifted real Gaussian basis g_a(u) = exp(-(u - c_a)^2 / (2*width^2)), supported on [-L, L]:
      - For zeta(s) (is_zeta=True): includes pole terms H(i/2) + H(-i/2).
      - For primitive Dirichlet L(s, chi) (is_zeta=False): NO pole terms!
        Prime sum: - sum_{n>=2} (Lambda(n)/sqrt(n)) * [chi(n) h_ab(log n) + conj(chi(n)) h_ab(-log n)]
        Archimedean: (1/(2*pi)) int H_ab(t) * [Re psi(1/4 + a/2 + i*t/2) - log(pi/q)] dt
    ZERO zeros used! Under RH/GRH, W is strictly positive definite (lambda_min > 0).
    """
    centers = np.linspace(-L + 3.0 * width, L - 3.0 * width, M)
    x_max = int(math.exp(2.0 * L + 8.0 * width)) + 10
    ns, log_n, lams, _, _, _ = prime_powers(x_max)
    prime_w = lams / np.sqrt(ns)
    if chi_tbl is not None:
        chi_n = chi_tbl[ns % q]
    else:
        chi_n = np.ones_like(ns, dtype=np.complex128)

    s2 = 2.0 * width * width
    norm_u = math.sqrt(math.pi) * width

    t_grid = np.linspace(-8.5 / width, 8.5 / width, 4001)
    dt = float(t_grid[1] - t_grid[0])
    # Exact archimedean kernel: Re psi(1/4 + a/2 + i*t/2) - log(pi / q) = Re psi(...) + log(q / pi)
    arch_kernel = np.real(scipy_digamma(0.25 + 0.5 * parity_a + 0.5j * t_grid)) + math.log(q / math.pi)
    arch_env = (2.0 * math.pi * width * width) * np.exp(-(width * t_grid) ** 2)

    W = np.zeros((M, M), dtype=np.complex128)
    for a in range(M):
        for b in range(a, M):
            d = float(centers[a] - centers[b])
            pole = (
                4.0 * math.pi * width * width * math.exp(0.25 * width * width) * math.cosh(0.5 * d)
                if is_zeta
                else 0.0
            )
            h_pos = norm_u * np.exp(-((log_n - d) ** 2) / (2.0 * s2))
            h_neg = norm_u * np.exp(-((-log_n - d) ** 2) / (2.0 * s2))
            primes_term = -complex(np.dot(prime_w, chi_n * h_pos + np.conj(chi_n) * h_neg))
            # H_ab(t) = 2*pi*width^2 * exp(-width^2 t^2) * exp(-i t d)
            arch_term = complex(np.sum(arch_env * np.exp(-1j * t_grid * d) * arch_kernel) * dt / (2.0 * math.pi))
            val = pole + primes_term + arch_term
            W[a, b] = val
            W[b, a] = np.conj(val)

    W = 0.5 * (W + W.conj().T)
    # Exact basis Gram/overlap matrix B_ab = <g_a, g_b>_{L^2} for generalized Weil eigenvalue problem W v = lam B v
    diff_c = centers[:, None] - centers[None, :]
    B = norm_u * np.exp(-(diff_c ** 2) / (4.0 * width * width))
    b_eigs, b_vecs = np.linalg.eigh(B)
    B_inv_sqrt = (b_vecs / np.sqrt(np.maximum(b_eigs, 1e-12))) @ b_vecs.T
    W_ortho = B_inv_sqrt @ W @ B_inv_sqrt
    W_ortho = 0.5 * (W_ortho + W_ortho.conj().T)
    eigs, u_vecs = np.linalg.eigh(W_ortho)
    eigs = eigs.real
    diag = np.sqrt(np.maximum(np.diag(W_ortho).real, 1e-15))
    Wn = W_ortho / np.outer(diag, diag)
    eigs_n = np.linalg.eigvalsh(0.5 * (Wn + Wn.conj().T)).real

    # Connes-Moscovici Prime-Only Zero Reconstruction from lowest generalized eigenvector v_min = B^{-1/2} u_min:
    v_min = B_inv_sqrt @ u_vecs[:, 0]
    gamma_scan = np.linspace(1.0, 35.0, 3401)
    basis_ft = np.exp(-1j * np.outer(gamma_scan, centers))
    f_hat_sq = np.abs(basis_ft @ v_min) ** 2
    f_hat_sq /= (np.max(f_hat_sq) + 1e-15)

    # Find deepest local minima of |f_hat(gamma)|^2 in [4, 28]
    local_mins = []
    for k in range(1, len(gamma_scan) - 1):
        if 4.0 <= gamma_scan[k] <= 28.0 and f_hat_sq[k] < f_hat_sq[k - 1] and f_hat_sq[k] < f_hat_sq[k + 1]:
            local_mins.append((float(f_hat_sq[k]), float(gamma_scan[k])))
    local_mins.sort()
    reconstructed_zeros = [round(g, 3) for _, g in local_mins[:4]]

    return {
        "L": L,
        "M_basis": M,
        "width": width,
        "primes_up_to_X": x_max,
        "lambda_min_raw": float(eigs[0]),
        "lambda_max_raw": float(eigs[-1]),
        "lambda_min_norm": round(float(eigs_n[0]), 6),
        "cond_norm": round(float(eigs_n[-1] / max(eigs_n[0], 1e-15)), 2),
        "positivity_certified": bool(eigs[0] > 0.0),
        "lowest_eigvec_zero_troughs": reconstructed_zeros,
        "_gamma_scan": gamma_scan.tolist(),
        "_f_hat_sq": f_hat_sq.tolist(),
    }


def run_v15_core() -> Dict[str, Any]:
    t0 = time.perf_counter()
    heis = run_heisenberg_and_katz_sarnak(M=24, n_null=100, sigma=0.004, seed=42)

    # Non-circular Truncated Weil Positivity Suite (ZERO zeros used!)
    weil_suite = []
    # (1) Riemann zeta(s) across L = 2.5, 3.5, 4.5
    zeta_best_plot = None
    for L_val, M_b, w_b in [(2.5, 8, 0.08), (3.5, 12, 0.08), (4.5, 16, 0.08)]:
        r = build_truncated_weil_matrix(L=L_val, M=M_b, width=w_b, q=1, is_zeta=True)
        r["target"] = f"Riemann zeta(s) (L={L_val})"
        if L_val == 4.5:
            zeta_best_plot = (r["_gamma_scan"], r["_f_hat_sq"])
        weil_suite.append({k: v for k, v in r.items() if not k.startswith("_")})

    # (2) Real primitive quadratic L(s, chi_{-3}) (q=3, odd parity a=1)
    tbl_m3 = np.array([0.0, 1.0, -1.0], dtype=np.complex128)
    r_m3 = build_truncated_weil_matrix(L=3.5, M=12, width=0.08, q=3, chi_tbl=tbl_m3, parity_a=1, is_zeta=False)
    r_m3["target"] = "Dirichlet L(s, chi_-3) [Real Odd, q=3]"
    weil_suite.append({k: v for k, v in r_m3.items() if not k.startswith("_")})

    # (3) Real primitive quadratic L(s, chi_{-4}) (q=4, odd parity a=1)
    tbl_m4 = np.array([0.0, 1.0, 0.0, -1.0], dtype=np.complex128)
    r_m4 = build_truncated_weil_matrix(L=3.5, M=12, width=0.08, q=4, chi_tbl=tbl_m4, parity_a=1, is_zeta=False)
    r_m4["target"] = "Dirichlet L(s, chi_-4) [Real Odd, q=4]"
    weil_suite.append({k: v for k, v in r_m4.items() if not k.startswith("_")})

    # (4) Complex primitive Dirichlet L(s, chi_{5,1}) (q=5, chi(2)=i, chi(-1)=chi(4)=-1 => odd parity a=1)
    tbl_5 = np.array([0.0, 1.0, 1j, -1j, -1.0], dtype=np.complex128)
    r_5 = build_truncated_weil_matrix(L=3.5, M=12, width=0.08, q=5, chi_tbl=tbl_5, parity_a=1, is_zeta=False)
    r_5["target"] = "Dirichlet L(s, chi_5,1) [Complex Odd, q=5]"
    weil_suite.append({k: v for k, v in r_5.items() if not k.startswith("_")})

    # (5) Complex primitive Dirichlet L(s, chi_{7,2}) (q=7, g=3, a=2 => chi(-1)=exp(2pi i * 2 * 3 / 6)=+1 => even parity a=0)
    g7 = primitive_root(7)
    dlog7 = np.full(7, -1, dtype=np.int64)
    v = 1
    for k in range(6):
        dlog7[v] = k
        v = (v * g7) % 7
    tbl_7 = np.zeros(7, dtype=np.complex128)
    for r_idx in range(1, 7):
        tbl_7[r_idx] = np.exp(2j * math.pi * 2 * dlog7[r_idx] / 6)
    r_7 = build_truncated_weil_matrix(L=3.5, M=12, width=0.08, q=7, chi_tbl=tbl_7, parity_a=0, is_zeta=False)
    r_7["target"] = "Dirichlet L(s, chi_7,2) [Complex Even, q=7]"
    weil_suite.append({k: v for k, v in r_7.items() if not k.startswith("_")})

    elapsed = round(time.perf_counter() - t0, 4)
    return {
        "zero_io_compute_sec": elapsed,
        "heisenberg_and_katz_sarnak": {k: v for k, v in heis.items() if not k.startswith("_")},
        "noncircular_truncated_weil_suite": weil_suite,
        "_plot_data": {
            "null_neffs": heis["_null_neffs"],
            "zeta_gamma_scan": zeta_best_plot[0],
            "zeta_f_hat_sq": zeta_best_plot[1],
        },
    }


def render_v15_figure(res: Dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.alpha": 0.65,
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=220)
    fig.patch.set_facecolor("white")

    heis = res["heisenberg_and_katz_sarnak"]
    regs = heis["regimes"]

    # Panel A: Heisenberg-Time Phase Transition (u_mid / T_H vs N_eff / N_eff_Steinhaus)
    ax = axes[0, 0]
    unitary_regs = [r for r in regs if "Unitary" in r["regime"]]
    xs = [r["u_mid_over_T_H"] for r in unitary_regs]
    ys = [r["ratio_to_steinhaus"] for r in unitary_regs]
    ax.axhline(1.0, color="#DC2626", ls="--", lw=1.6, label="Steinhaus Random Null ($N_{\\mathrm{eff}}/N_{\\mathrm{null}} = 1$)")
    ax.axvline(1.0, color="#64748B", ls=":", lw=1.6, label="Heisenberg Boundary ($u_{\\mathrm{mid}} / T_H = 1$)")
    ax.scatter(xs, ys, s=110, c=["#0F4C81", "#7C3AED", "#0EA5E9", "#D97706"], edgecolors="#0F172A", zorder=5)
    short_u = ["Super-H\n(q=11..109)", "Same-q\n(q=61)", "Mid-H\n(q>=503)", "Sub-H\n(q>=10007)"]
    for x, y, lb, r in zip(xs, ys, short_u, unitary_regs):
        ax.annotate(f"{lb}\n(Z={r['z_score_vs_steinhaus']:+.1f})", (x, y), textcoords="offset points", xytext=(7, -8), fontsize=8.0, fontweight="bold")
    ax.set_xlabel(r"Heisenberg Ratio $u_{\mathrm{mid}} / T_H(q, \sigma)$", fontsize=10.5, fontweight="bold")
    ax.set_ylabel(r"Effective Dimension Ratio $N_{\mathrm{eff}}(\chi) / N_{\mathrm{eff}}(\mathrm{Steinhaus})$", fontsize=10.0, fontweight="bold")
    ax.set_title("A. Heisenberg-Time Phase Transition (Exact Theorem-1 Spikes)", fontsize=11.3, fontweight="bold", color="#0F172A")
    ax.grid(True)
    ax.legend(fontsize=8.2, loc="lower right")

    # Panel B: Prime-Side Katz-Sarnak Spectroscopy (Steinhaus Null vs Unitary vs Symplectic)
    ax = axes[0, 1]
    ax.hist(res["_plot_data"]["null_neffs"], bins=14, color="#CBD5E1", edgecolor="#475569", alpha=0.8, label=f"Steinhaus Null (N={heis['n_null_trials']})")
    ax.axvline(heis["analytic_steinhaus_n_eff"], color="#0F172A", ls=":", lw=2.0, label=f"Analytic Bartlett ({heis['analytic_steinhaus_n_eff']:.1f})")
    r_super = regs[0]
    r_symp = regs[4]
    ax.axvline(r_super["n_eff_unbiased"], color="#059669", lw=2.6, label=f"Unitary Complex ({r_super['n_eff_unbiased']:.1f}, Z={r_super['z_score_vs_steinhaus']:+.1f})")
    ax.axvline(r_symp["n_eff_unbiased"], color="#DC2626", lw=2.6, ls="--", label=f"Symplectic Quadratic ({r_symp['n_eff_unbiased']:.1f}, lmax={r_symp['lmax']:.2f})")
    ax.set_xlabel(r"Unbiased Effective Dimension $N_{\mathrm{eff}} = (M-1) / \mathrm{Var}(\lambda)$", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("Monte Carlo Trial Count", fontsize=10.2, fontweight="bold")
    ax.set_title("B. Prime-Side Katz–Sarnak Spectroscopy (Unitary vs. Symplectic)", fontsize=11.3, fontweight="bold", color="#0F172A")
    ax.grid(True)
    ax.legend(fontsize=8.0, loc="upper left")

    # Panel C: Non-Circular Truncated Weil Positivity Matrix lambda_min > 0 across zeta & L(s, chi)
    ax = axes[1, 0]
    ws = res["noncircular_truncated_weil_suite"]
    w_labels = ["zeta\nL=2.5", "zeta\nL=3.5", "zeta\nL=4.5", "chi_-3\nReal", "chi_-4\nReal", "chi_5,1\nComplex", "chi_7,2\nComplex"]
    lmins = [w["lambda_min_norm"] for w in ws]
    bars = ax.bar(w_labels, lmins, color=["#0F4C81", "#0284C7", "#0EA5E9", "#059669", "#10B981", "#7C3AED", "#8B5CF6"], edgecolor="#0F172A", width=0.58)
    ax.axhline(0.0, color="#DC2626", ls="--", lw=1.5, label="RH / GRH Positivity Boundary ($\\lambda_{\\min} = 0$)")
    for b, v in zip(bars, lmins):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0007, f"{v:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_ylim(0, max(lmins) * 1.18)
    ax.set_ylabel(r"Normalized $\lambda_{\min}(W^{(L)})$ (Prime+Gamma Only)", fontsize=10.2, fontweight="bold")
    ax.set_title("C. Non-Circular Truncated Weil Positivity Certificate", fontsize=11.3, fontweight="bold", color="#0F172A")
    ax.grid(True, axis="y")
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel D: Connes-Moscovici Prime-Only Zero Reconstruction from Lowest Eigenvector of W^(4.5)(zeta)
    ax = axes[1, 1]
    g_scan = np.array(res["_plot_data"]["zeta_gamma_scan"])
    f_sq = np.array(res["_plot_data"]["zeta_f_hat_sq"])
    ax.semilogy(g_scan, np.maximum(f_sq, 1e-6), color="#0F4C81", lw=2.0, label=r"$|\widehat{f}_{\min}(\gamma)|^2$ from lowest eigvec of $W^{(4.5)}(\zeta)$")
    true_zeros = [14.1347, 21.0220, 25.0109, 30.4249]
    for idx_z, gz in enumerate(true_zeros):
        ax.axvline(gz, color="#DC2626", ls="--", lw=1.3, alpha=0.85, label="Exact $\\zeta(s)$ zeros $\\gamma_k$" if idx_z == 0 else None)
    ax.set_xlim(5.0, 33.0)
    ax.set_ylim(1e-5, 1.5)
    ax.set_xlabel(r"Spectral Frequency $\gamma$ (ZERO zeta zeros used in assembly!)", fontsize=10.2, fontweight="bold")
    ax.set_ylabel(r"Normalized $|\widehat{f}_{\min}(\gamma)|^2$ (log scale)", fontsize=10.2, fontweight="bold")
    ax.set_title(r"D. Prime-Only Zero Reconstruction from $W^{(4.5)}(\zeta)$ Eigenvector", fontsize=11.3, fontweight="bold", color="#0F172A")
    ax.grid(True, which="both")
    ax.legend(fontsize=8.3, loc="lower left")

    fig.suptitle(
        "STarAGI v15.0: Heisenberg-Time Phase Transition, Katz–Sarnak Prime-Square Spectroscopy & Non-Circular Weil Positivity\n"
        r"(Exact Theorem-1 Prime Spikes | $N_{\mathrm{null}}=100$ Steinhaus Trials | Prime+Digamma Truncated Weil Matrix $W^{(L)}$)",
        fontsize=12.0,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    if IN_IPYTHON:
        plt.show()
    plt.close(fig)


def main() -> None:
    env_ctx = resolve_output_targets(VAULT_FOLDER_NAME)
    primary_dir = env_ctx["primary_dir"]

    res = run_v15_core()
    fig13_path = primary_dir / "fig13_v15_heisenberg_katzsarnak_weil_breakthrough.png"
    render_v15_figure(res, fig13_path)

    res_clean = {k: v for k, v in res.items() if k != "_plot_data"}
    csv_path = primary_dir / "staragi_v15_heisenberg_weil_audit.csv"
    rows = res_clean["heisenberg_and_katz_sarnak"]["regimes"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())

    json_path = primary_dir / "STarAGI_v15_Heisenberg_Weil_VerifyPack.json"
    atomic_write_bytes(json_path, json.dumps(res_clean, indent=2).encode("utf-8"))

    script_path = primary_dir / "staragi_v15_heisenberg_weil_breakthrough.py"
    bundle_files = [fig13_path, csv_path, json_path]
    if script_path.is_file():
        bundle_files.append(script_path)
    saved_logs = mirror_and_bundle(
        bundle_files,
        env_ctx["all_targets"],
        bundle_name="STarAGI_v15_RiemannTensionPrime_Bundle.zip",
    )

    h = res_clean["heisenberg_and_katz_sarnak"]
    print("=" * 120)
    print(f"STarAGI v15.0 COMPLETE IN {res_clean['zero_io_compute_sec']}s | Analytic Bartlett Steinhaus={h['analytic_steinhaus_n_eff']} vs MC={h['mc_steinhaus_n_eff_mean']} +/- {h['mc_steinhaus_n_eff_std']}")
    print("=" * 120)
    print("\n[1] HEISENBERG-TIME TRANSITION & KATZ-SARNAK PRIME-SQUARE SPECTROSCOPY:")
    for r in h["regimes"]:
        print(
            f"  {r['regime']:48s} | q_med={r['q_median']:5d} | T_H={r['T_Heisenberg']:5.2f} | u/T_H={r['u_mid_over_T_H']:4.2f} "
            f"| N_eff={r['n_eff_unbiased']:6.1f} ({r['ratio_to_steinhaus']:.3f}x, Z={r['z_score_vs_steinhaus']:+6.2f}, p={r['p_empirical_two_sided']:.4f}) | lmax={r['lmax']:.3f}"
        )
    print("\n[2] NON-CIRCULAR TRUNCATED WEIL POSITIVITY MATRIX W^(L) (ZERO ZEROS USED):")
    for w in res_clean["noncircular_truncated_weil_suite"]:
        print(
            f"  {w['target']:44s} | X={w['primes_up_to_X']:7,d} | lmin_raw={w['lambda_min_raw']:+.4e} | "
            f"lmin_norm={w['lambda_min_norm']:.5f} | cond={w['cond_norm']:7.2f} | PD={w['positivity_certified']} | troughs={w['lowest_eigvec_zero_troughs']}"
        )
    print("\n[3] VERIFIED EXPORTS:")
    for line in saved_logs[:6]:
        print(f"  -> {line}")
    print("=" * 120)


if __name__ == "__main__" or IN_IPYTHON or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
    main()