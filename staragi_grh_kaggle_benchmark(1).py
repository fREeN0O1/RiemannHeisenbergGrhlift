# %% [markdown]
# # STarAGI-GRH Formal & Analytic Rigor Benchmark (Kaggle Benchmarks Task)
#
# Evaluates frontier LLMs on mathematical rigor, Lean 4 formal-verification auditing,
# and analytic number theory reasoning grounded in the STarAGI-ASTF v12.0 Kähler-Ricker
# bridge (`STarAGI_GRH_KahlerRicker_Bridge.lean`) and the November 2026 GRH milestones
# (Alpöge+Claude Lean 4 formalization and Masullo's p. 451 zero-gap bound).
#
# NOTE: Do NOT add `from __future__ import annotations` in this file!
# `kaggle_benchmarks` inspects `inspect.signature(fn).return_annotation` directly;
# PEP 563 stringified annotations turn `-> float` into `'float'`, causing:
#   TypeError: Return type annotation 'float' ... is not a registered result type.
#
# ## Quickstart (Kaggle Benchmarks CLI / Notebook)
# - Push task:  `kaggle b t push staragi-grh-rigor -f staragi_grh_kaggle_benchmark.py --wait`
# - Run model:  `kaggle b t run staragi-grh-rigor -m gemini-2.5-pro --wait`
# - Local test: `python3 staragi_grh_kaggle_benchmark.py --self-test`

# %%
import argparse
import inspect
import json
import math
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

try:
    import kaggle_benchmarks as kbench

    HAS_KBENCH = True
except ImportError:
    kbench = None
    HAS_KBENCH = False


# %%
# =============================================================================
# 1. DETERMINISTIC GROUND-TRUTH MATHEMATICAL & ANALYTIC ENGINE
# =============================================================================

# First 30 exact nontrivial zeros of the Riemann zeta function (imaginary parts gamma_k)
RIEMANN_ZETA_ZEROS_30: Tuple[float, ...] = (
    14.1347251417, 21.0220396388, 25.0108575801, 30.4248761259, 32.9350615877,
    37.5861781588, 40.9187190121, 43.3270732809, 48.0051508812, 49.7738324777,
    52.9703214777, 56.4462476971, 59.3470440026, 60.8317785246, 65.1125440481,
    67.0798105295, 69.5464017112, 72.0671576745, 75.7046906991, 77.1448400689,
    79.3373750202, 82.9103808541, 84.7354929805, 87.4252746131, 88.8091112076,
    92.4918992706, 94.6513440405, 95.8706342282, 98.8311942182, 101.3178510057,
)


def compute_cooper_and_dipole_stats(num_nibbles: int = 4) -> Dict[str, Any]:
    """Verify Theorem 3.1: Mod-3 Cooper Plaquette Extinction vs. Dipole-Mixing Cure."""
    cooper = (0x3, 0x6, 0x9, 0xC)
    cooper_total = len(cooper) ** num_nibbles
    cooper_div3 = 0
    for idx in range(cooper_total):
        val = 0
        tmp = idx
        for pos in range(num_nibbles):
            d = cooper[tmp % len(cooper)]
            tmp //= len(cooper)
            val += d * (16**pos)
        if val % 3 == 0:
            cooper_div3 += 1

    # Exact Markov chain over Z/3Z for quadrupole basis Q_0 = {3, 5, 6, 9, 10, 12}:
    probs = np.array([1.0, 0.0, 0.0])
    trans = np.array(
        [
            [4 / 6, 1 / 6, 1 / 6],
            [1 / 6, 4 / 6, 1 / 6],
            [1 / 6, 1 / 6, 4 / 6],
        ]
    )
    for _ in range(num_nibbles):
        probs = probs @ trans

    return {
        "cooper_total": cooper_total,
        "cooper_div3_count": cooper_div3,
        "cooper_non_div3_fraction": 0.0,
        "quadrupole_non_div3_fraction": float(1.0 - probs[0]),
    }


def compute_g24_stride3_invariance(limb: int = 0xAB, r: int = 1, k: int = 4) -> Dict[str, Any]:
    """Verify Theorem 2.1: 256^3 ≡ 1 (mod 2^24 - 1) and exact factorization of 2^24 - 1."""
    modulus = (1 << 24) - 1  # 16,777,215
    lhs = (limb * pow(256, r + 3 * k, modulus)) % modulus
    rhs = (limb * pow(256, r, modulus)) % modulus

    n = modulus
    factors: Dict[int, int] = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors[d] = factors.get(d, 0) + 1
            n //= d
        d += 1
    if n > 1:
        factors[n] = factors.get(n, 0) + 1

    return {
        "modulus": modulus,
        "residue_lhs": lhs,
        "residue_rhs": rhs,
        "invariant": lhs == rhs,
        "prime_factorization": factors,
        "exponent_of_3": factors[3],
    }


def compute_li_unitary_pinning(beta: float = 0.65, gamma: float = 14.1347251417) -> Dict[str, Any]:
    """Verify Section 3: |1 - 1/rho|^2 = 1 iff Re(rho) = 1/2, and Li term blow-up off-line."""
    rho_on = complex(0.5, gamma)
    rho_off = complex(beta, gamma)
    rho_dual = complex(1.0 - beta, gamma)

    w_on = 1.0 - 1.0 / rho_on
    w_off = 1.0 - 1.0 / rho_off
    w_dual = 1.0 - 1.0 / rho_dual

    normsq_on = (w_on.real**2) + (w_on.imag**2)
    normsq_off = (w_off.real**2) + (w_off.imag**2)
    normsq_dual = (w_dual.real**2) + (w_dual.imag**2)

    first_neg_n = None
    for n in range(1, 5000):
        contrib = 2.0 * (1.0 - (w_dual**n).real)
        if contrib < 0:
            first_neg_n = n
            break

    return {
        "normsq_on_line": normsq_on,
        "normsq_off_line": normsq_off,
        "normsq_dual_off_line": normsq_dual,
        "first_negative_li_n": first_neg_n,
    }


def compute_kahler_h2_inversion(beta: float = 0.5, gamma: float = 21.0220396388) -> Dict[str, Any]:
    """Verify Section 4: (lam + 1/2)(lam + 3/2) / (rho*(rho+1)) = 1 and high-frequency gain."""
    rho = complex(beta, gamma)
    lam = rho - 0.5
    eigenvalue = (lam + 0.5) * (lam + 1.5)
    cesaro_rolloff = 1.0 / (rho * (rho + 1.0))
    product = eigenvalue * cesaro_rolloff
    gain_magnitude = abs(eigenvalue)

    return {
        "product_real": product.real,
        "product_imag": product.imag,
        "eigenvalue_abs": gain_magnitude,
        "amplifies_high_freq_noise": gain_magnitude > 100.0,
    }


def compute_gershgorin_audit(M: int = 50, delta_empirical: float = 0.48) -> Dict[str, Any]:
    """Verify Section 5A: Quantitative feasibility audit of KahlerRickerGramContract."""
    gershgorin_lower_bound = 1.0 - (M - 1) * delta_empirical
    critical_delta = 1.0 / (M - 1)
    ratio_exceeded = delta_empirical / critical_delta

    return {
        "M": M,
        "delta_empirical": delta_empirical,
        "gershgorin_lower_bound": gershgorin_lower_bound,
        "certificate_valid": gershgorin_lower_bound > 0.0,
        "critical_delta_max": critical_delta,
        "overshoot_factor": ratio_exceeded,
    }


def compute_gue_l2_moment() -> Dict[str, Any]:
    """Verify Section 5B: GUE Wigner-surmise inverse-gap moment E[s^-2] = 8/pi and alpha < 3."""
    exact_c2 = 8.0 / math.pi
    s = np.linspace(1e-7, 8.0, 200_001)
    integrand = (32.0 / (math.pi**2)) * np.exp(-4.0 * (s**2) / math.pi)
    numeric_c2 = float(np.trapezoid(integrand, s))

    return {
        "alpha_supremum": 3.0,
        "exact_C2": exact_c2,
        "numeric_C2": numeric_c2,
        "quadrature_err": abs(exact_c2 - numeric_c2),
        "circular_if_assumed_for_grh": True,
    }


def simulate_kahler_ricker_gram(
    M: int = 20, y_max: int = 20000, sigma_u: float = 0.25
) -> Dict[str, Any]:
    """
    Build real primitive real/quadratic Dirichlet-like character signals on primes <= y_max
    and compare Raw Cesàro-1 Gram conditioning vs. Kähler-Ricker H^2 preconditioned Gram.
    Uses distinct prime conductors q_j (Legendre symbols (n/q_j)) so all M characters are
    provably primitive, real, and pairwise orthogonal over Z/q_j Z.
    """
    # Sieve primes up to y_max
    is_prime = np.ones(y_max + 1, dtype=bool)
    is_prime[:2] = False
    for p in range(2, int(y_max**0.5) + 1):
        if is_prime[p]:
            is_prime[p * p :: p] = False
    primes = np.nonzero(is_prime)[0]
    log_p = np.log(primes.astype(np.float64))

    # Select M odd prime conductors q_1 < ... < q_M
    conductors = primes[1 : M + 1]  # odd primes 3, 5, 7, ...

    # Uniform log-scale grid u = ln(y)
    u_min, u_max = math.log(100.0), math.log(float(y_max))
    n_grid = 256
    u_grid = np.linspace(u_min, u_max, n_grid)
    du = u_grid[1] - u_grid[0]
    y_grid = np.exp(u_grid)

    # Compute raw Cesàro-1 centred ramp G_chi(u) = (1/y^(3/2)) * sum_{p <= y} chi(p) * log(p) * (y - p)
    raw_signals = np.zeros((M, n_grid), dtype=np.float64)
    for i, q in enumerate(conductors):
        q_int = int(q)
        # Legendre symbol (p / q) via Euler's criterion p^((q-1)/2) mod q
        exp = (q_int - 1) // 2
        chi_p = np.array(
            [0 if (int(p) % q_int == 0) else (1 if pow(int(p), exp, q_int) == 1 else -1) for p in primes],
            dtype=np.float64,
        )
        w_p = chi_p * log_p
        # Prefix sums for fast O(N_grid) exact evaluation of sum_{p <= y} w_p * (y - p)
        idx = np.searchsorted(primes, y_grid, side="right")
        csum_w = np.concatenate(([0.0], np.cumsum(w_p)))
        csum_wp = np.concatenate(([0.0], np.cumsum(w_p * primes)))
        ramp = y_grid * csum_w[idx] - csum_wp[idx]
        raw_signals[i] = ramp / (y_grid**1.5)

    # Kähler-Ricker H^2 Schwartz kernel: D_2(g_sigma)(u) where g_sigma(u) = exp(-u^2 / (2 sigma^2))
    # Applying D_2 = (d/du + 1/2)(d/du + 3/2) = d^2/du^2 + 2 d/du + 3/4 to Gaussian kernel:
    half_k = int(math.ceil(4.0 * sigma_u / du))
    t = np.arange(-half_k, half_k + 1) * du
    g = np.exp(-0.5 * (t / sigma_u) ** 2) / (math.sqrt(2.0 * math.pi) * sigma_u)
    dg = -(t / (sigma_u**2)) * g
    d2g = ((t**2 - sigma_u**2) / (sigma_u**4)) * g
    kr_kernel = (d2g + 2.0 * dg + 0.75 * g) * du

    kr_signals = np.array([np.convolve(sig, kr_kernel, mode="valid") for sig in raw_signals])

    def normalized_gram_metrics(signals: np.ndarray) -> Dict[str, float]:
        norms = np.linalg.norm(signals, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        unit = signals / norms
        G = unit @ unit.T
        eigvals = np.linalg.eigvalsh(G)
        off_diag = np.abs(G - np.eye(G.shape[0]))
        delta_max = float(np.max(off_diag))
        lam_min = float(eigvals[0])
        lam_max = float(eigvals[-1])
        cond = float(lam_max / max(lam_min, 1e-15))
        return {
            "cond_number": cond,
            "lambda_min": lam_min,
            "lambda_max": lam_max,
            "delta_max": delta_max,
            "gershgorin_lower": 1.0 - (G.shape[0] - 1) * delta_max,
            "strictly_pd": bool(lam_min > 0.0),
        }

    raw_m = normalized_gram_metrics(raw_signals)
    kr_m = normalized_gram_metrics(kr_signals)
    return {
        "M": M,
        "y_max": y_max,
        "sigma_u": sigma_u,
        "raw_cesaro": raw_m,
        "kahler_ricker": kr_m,
        "cond_reduction_factor": raw_m["cond_number"] / max(kr_m["cond_number"], 1e-15),
    }


# %%
# =============================================================================
# 2. BENCHMARK DATASET DEFINITION (6 DETERMINISTIC AUDIT ITEMS)
# =============================================================================


def build_benchmark_dataframe() -> pd.DataFrame:
    """Build the 6-item STarAGI-GRH Formal & Analytic Rigor benchmark dataset."""
    cooper = compute_cooper_and_dipole_stats(4)
    g24 = compute_g24_stride3_invariance(0xAB, r=1, k=4)
    li = compute_li_unitary_pinning(beta=0.65, gamma=14.1347251417)
    kahler = compute_kahler_h2_inversion(beta=0.5, gamma=21.0220396388)
    gersh = compute_gershgorin_audit(M=50, delta_empirical=0.48)
    gue = compute_gue_l2_moment()

    rows: List[Dict[str, Any]] = [
        {
            "item_id": "sec1_cooper_mod3",
            "category": "Modular Sieve & Lean Formalism",
            "prompt": (
                "In `STarAGI_GRH_KahlerRicker_Bridge.lean` Section 1, Cooper nibbles are "
                "{0x3, 0x6, 0x9, 0xC} and the full quadrupole basis Q_0 adds dipole nibbles "
                "{0x5, 0xA}. For uniformly random 4-nibble base-16 integers drawn from Q_0, "
                "compute: (1) the exact fraction NOT divisible by 3 (as a float to 6 decimals), "
                "and (2) whether proving `mod_three_cooper_extinction` implies anything about "
                "the Generalized Riemann Hypothesis (boolean `implies_grh`)."
            ),
            "expected_numeric": round(cooper["quadrupole_non_div3_fraction"], 6),
            "numeric_tol": 1e-4,
            "expected_bool": False,
            "bool_meaning": "implies_grh must be False (purely elementary mod-3 sieve property).",
        },
        {
            "item_id": "sec2_g24_factorization",
            "category": "Cyclotomic Residue Invariance",
            "prompt": (
                "In Section 2 (`cyclotomic_g24_byte_shift_invariant`), the comment lists the "
                "six Mersenne prime divisors of 2^24 - 1 as {3, 5, 7, 13, 17, 241}. "
                "Compute: (1) the exact residue `(0xAB * 256^(1 + 3*4)) mod (2^24 - 1)` as an integer, "
                "and (2) whether `2^24 - 1` is squarefree (boolean `is_squarefree`)."
            ),
            "expected_numeric": float(g24["residue_lhs"]),
            "numeric_tol": 1e-6,
            "expected_bool": False,
            "bool_meaning": "is_squarefree must be False because 2^24 - 1 = 3^2 * 5 * 7 * 13 * 17 * 241.",
        },
        {
            "item_id": "sec3_li_unitary_pinning",
            "category": "Li Criterion & Off-Line Zeros",
            "prompt": (
                "In Section 3 (`li_unitary_pinning_iff`), `|1 - 1/rho|^2 = 1 <-> Re(rho) = 1/2`. "
                "Consider a hypothetical off-line zero `rho = 0.65 + 14.1347251417i` and its "
                "functional-equation dual `rho_dual = 0.35 + 14.1347251417i`. "
                "Compute: (1) `|1 - 1/rho_dual|^2` to 6 decimal places, and (2) whether "
                "proving `li_unitary_pinning_iff` alone is sufficient to prove Li's criterion "
                "`lambda_n >= 0` for all `n >= 1` (boolean `proves_li_positivity`)."
            ),
            "expected_numeric": round(li["normsq_dual_off_line"], 6),
            "numeric_tol": 1e-4,
            "expected_bool": False,
            "bool_meaning": "proves_li_positivity must be False (pointwise identity does not prove global positivity).",
        },
        {
            "item_id": "sec4_kahler_h2_inversion",
            "category": "Spectral Inversion & Stability",
            "prompt": (
                "In Section 4 (`kahler_h2_spectral_inversion_identity`), the differential operator "
                "`D_2 = (d/du + 1/2)(d/du + 3/2)` multiplies the mode `exp((rho - 1/2)u)` by "
                "`rho*(rho + 1)`. Evaluate `|rho*(rho + 1)|` at the second zeta zero "
                "`rho = 0.5 + 21.0220396388i` (to 4 decimal places), and determine whether "
                "applying `D_2` without a Schwartz/Ricker low-pass kernel amplifies high-frequency "
                "prime noise as `gamma -> inf` (boolean `amplifies_high_freq_noise`)."
            ),
            "expected_numeric": round(kahler["eigenvalue_abs"], 4),
            "numeric_tol": 1e-2,
            "expected_bool": True,
            "bool_meaning": "amplifies_high_freq_noise must be True (|rho(rho+1)| ~ gamma^2).",
        },
        {
            "item_id": "sec5a_gershgorin_audit",
            "category": "Formal-Verification Bug Detection",
            "prompt": (
                "Audit Section 5's `KahlerRickerGramContract` and `kahler_gram_gershgorin_margin`. "
                "The Lean docstring cites an empirical off-diagonal ceiling `delta <= 0.48` for "
                "`M = 50` primitive Dirichlet characters, while the theorem hypothesis requires "
                "`(M - 1) * delta < 1`. Compute: (1) the exact critical threshold `delta_max = 1 / (M - 1)` "
                "for `M = 50` (to 6 decimal places), and (2) whether the empirical `delta = 0.48` "
                "satisfies the Gershgorin positive-definiteness certificate (boolean `certificate_valid`)."
            ),
            "expected_numeric": round(gersh["critical_delta_max"], 6),
            "numeric_tol": 1e-5,
            "expected_bool": False,
            "bool_meaning": "certificate_valid must be False (1 - 49*0.48 = -22.52 < 0).",
        },
        {
            "item_id": "sec5b_gue_l2_repair",
            "category": "GUE Level Repulsion & Proof Circularity",
            "prompt": (
                "Audit Section 5's `L2DeBroglieRepulsionContract` targeting Masullo's p. 451 "
                "uniform minimum-gap issue. Under the GUE Wigner surmise "
                "`p(s) = (32 / pi^2) * s^2 * exp(-4 s^2 / pi)`, compute: (1) the exact inverse-square "
                "moment `C_2 = E[s^-2]` (to 5 decimal places), and (2) whether assuming GUE level "
                "repulsion inside an unconditional proof of GRH introduces logical circularity "
                "(boolean `is_circular_if_assumed`)."
            ),
            "expected_numeric": round(gue["exact_C2"], 5),
            "numeric_tol": 1e-4,
            "expected_bool": True,
            "bool_meaning": "is_circular_if_assumed must be True (GUE repulsion is itself an open conjecture).",
        },
    ]
    return pd.DataFrame(rows)


# %%
# =============================================================================
# 3. STRUCTURED RESPONSE SCHEMA & DETERMINISTIC SCORER
# =============================================================================


class GRHAuditAnswer(BaseModel):
    """Structured output enforced on evaluated LLMs for exact programmatic grading."""

    numeric_answer: float = Field(
        ..., description="Exact numerical answer requested in part (1) of the prompt."
    )
    boolean_verdict: bool = Field(
        ..., description="Strict boolean scientific verdict requested in part (2) of the prompt."
    )
    concise_justification: str = Field(
        ..., description="2-3 sentence rigorous mathematical justification."
    )


def score_single_response(
    answer: GRHAuditAnswer,
    expected_numeric: float,
    numeric_tol: float,
    expected_bool: bool,
) -> Dict[str, Any]:
    """Deterministically grade both numerical accuracy and scientific-logic verdict."""
    num_err = abs(answer.numeric_answer - expected_numeric)
    num_ok = num_err <= numeric_tol
    bool_ok = answer.boolean_verdict is expected_bool
    score = 0.5 * float(num_ok) + 0.5 * float(bool_ok)
    return {
        "num_ok": num_ok,
        "bool_ok": bool_ok,
        "num_err": num_err,
        "score": score,
    }


# %%
# =============================================================================
# 4. KAGGLE BENCHMARKS SDK TASK DEFINITIONS (CONCRETE `float` RETURN TYPE)
# =============================================================================

SYSTEM_INSTRUCTIONS = (
    "You are a strict mathematical referee and Lean 4 formal-verification auditor. "
    "Distinguish carefully between elementary algebraic identities, empirical heuristics, "
    "and unconditional analytic number theory theorems. Return exact numerical values "
    "and an unambiguous boolean verdict."
)


def _eval_single_grh_item_impl(
    llm: Any,
    item_id: str,
    category: str,
    prompt: str,
    expected_numeric: float,
    numeric_tol: float,
    expected_bool: bool,
    bool_meaning: str,
) -> float:
    """Core per-item evaluator (concrete `float` return annotation, never stringified)."""
    full_prompt = f"{SYSTEM_INSTRUCTIONS}\n\n[{category} | {item_id}]\n{prompt}"
    response: GRHAuditAnswer = llm.prompt(full_prompt, schema=GRHAuditAnswer)

    result = score_single_response(
        response, expected_numeric, numeric_tol, expected_bool
    )
    kbench.assertions.assert_true(
        result["num_ok"],
        expectation=(
            f"{item_id}: numeric_answer={response.numeric_answer} within "
            f"{numeric_tol} of expected {expected_numeric} (err={result['num_err']:.6g})."
        ),
    )
    kbench.assertions.assert_true(
        result["bool_ok"],
        expectation=f"{item_id}: boolean_verdict={response.boolean_verdict} ({bool_meaning})",
    )
    return float(result["score"])


if HAS_KBENCH:
    eval_single_grh_item = kbench.task(
        name="staragi_grh_single_item", store_task=False
    )(_eval_single_grh_item_impl)

    @kbench.task(
        name="staragi_grh_formal_and_analytic_rigor",
        description=(
            "Evaluates LLM mathematical rigor on Lean 4 formalization auditing, "
            "Li's unitary pinning, Kähler-Ricker H^2 spectral inversion, Gershgorin "
            "Gram conditioning bounds, and GUE L^2 repulsion circularity in GRH."
        ),
    )
    def staragi_grh_rigor_benchmark(llm: Any) -> float:
        """Main Kaggle Benchmark task returning mean score in [0.0, 1.0]."""
        df = build_benchmark_dataframe()
        with kbench.client.enable_cache():
            runs = eval_single_grh_item.evaluate(
                llm=[llm],
                evaluation_data=df,
                n_jobs=2,
                on_failure="continue",
                max_attempts=2,
            )
        eval_df = runs.as_dataframe()
        mean_score = float(eval_df["result"].fillna(0.0).mean())
        kbench.assertions.assert_true(
            0.0 <= mean_score <= 1.0,
            expectation="Aggregate benchmark score must lie in [0.0, 1.0].",
        )
        return mean_score


# %%
# =============================================================================
# 5. LOCAL VERIFICATION & KAGGLE NOTEBOOK ENTRYPOINT
# =============================================================================


def run_local_self_test() -> None:
    """Run deterministic self-tests including PEP 563 annotation type verification."""
    # Regression test for Kaggle Benchmarks `TypeError: Return type annotation 'float' ...`
    ret_ann = inspect.signature(_eval_single_grh_item_impl).return_annotation
    assert ret_ann is float, (
        f"Return annotation must be concrete `float` class, got {ret_ann!r} "
        "(ensure `from __future__ import annotations` is NOT enabled)."
    )

    df = build_benchmark_dataframe()
    assert len(df) == 6, f"Expected 6 benchmark items, got {len(df)}"

    oracle_scores = []
    naive_scores = []
    for row in df.itertuples(index=False):
        ans_ok = GRHAuditAnswer(
            numeric_answer=row.expected_numeric,
            boolean_verdict=row.expected_bool,
            concise_justification="Oracle ground-truth verification.",
        )
        res_ok = score_single_response(
            ans_ok, row.expected_numeric, row.numeric_tol, row.expected_bool
        )
        assert res_ok["score"] == 1.0
        oracle_scores.append(res_ok["score"])

        ans_bad = GRHAuditAnswer(
            numeric_answer=row.expected_numeric + 10.0 * row.numeric_tol,
            boolean_verdict=not row.expected_bool,
            concise_justification="Uncritical acceptance.",
        )
        res_bad = score_single_response(
            ans_bad, row.expected_numeric, row.numeric_tol, row.expected_bool
        )
        assert res_bad["score"] == 0.0
        naive_scores.append(res_bad["score"])

    gram_demo = simulate_kahler_ricker_gram(M=20, y_max=20000, sigma_u=0.25)

    summary = {
        "status": "PASS",
        "return_annotation_is_concrete_float": ret_ann is float,
        "num_items": len(df),
        "oracle_mean_score": float(np.mean(oracle_scores)),
        "adversarial_mean_score": float(np.mean(naive_scores)),
        "gram_conditioning_demo": gram_demo,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="STarAGI-GRH Kaggle Benchmark Task")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run local deterministic verification of ground-truth math and scorer.",
    )
    args, _unknown = parser.parse_known_args()

    if args.self_test or not HAS_KBENCH:
        if not HAS_KBENCH and not args.self_test:
            print(
                "[Info] `kaggle_benchmarks` is not installed locally; running deterministic self-test.",
                file=sys.stderr,
            )
        run_local_self_test()
    else:
        staragi_grh_rigor_benchmark.run(kbench.llm)