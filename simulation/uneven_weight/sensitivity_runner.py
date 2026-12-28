"""Run the sensitivity grid for uneven-weight settings.

Runs all simulation settings in a grid and saves
combined results to a single CSV + LaTeX summary.

Tables:
  Table 1: matched sparsity scaling
  Table 2: beta effect size
  Table 3: number of visits J
"""
import argparse
import itertools
import os
import time
import hashlib
import numpy as np
import pandas as pd
from scipy import linalg,stats


import lhimed_method as method
import simulation_dgp as base

from copy import deepcopy
from multiprocessing import Pool

OUTPUT_BASE_DIR = os.environ.get(
    "LONGHDM_OUTPUT_BASE_DIR",
    "results",
)




def default_args():
    """Base args shared across all sensitivity settings."""
    args = method.parse_args()

    # Core dimensions
    args.n = 300
    args.J = 4
    args.K = 1000

    # Signal sparsity / overlap
    args.n_true = 10
    args.n_alpha_only = 6
    args.n_beta_only = 6

    # Stage 1 signal strength
    args.alpha_min = 0.2
    args.alpha_max = 0.2
    args.sigma_a = 0.5#0.5
    args.sigma_b = 0.3
    args.sigma_u = 0.3
    args.rho = 0.5
    args.mu_m = 0.0
    args.delta_min = 0.1 #0.1
    args.delta_max = 0.3 #0.3
    args.gamma_c = 0.5 #0.5

    # Stage 2 signal / outcome model
    args.beta_min = 0.3
    args.beta_max = 0.3
    args.table2_beta_grid = [(0.1, 0.1), (0.2, 0.2), (0.3, 0.3)]
    args.sigma_e = 0.5
    args.y_type = "continuous"
    args.gamma_0 = 0.0
    args.gamma_x = 0.5

    # Simulation controls

    args.R = int(os.environ.get("LONGHDM_R", 10))
    args.q = 0.05
    args.n_pilot = 50
    args.seed = 42
    args.n_cores = int(os.environ.get("LONGHDM_N_CORES", 4))

    # Weight / optimization
    args.dgp_weight = "uneven"
    args.bcd_iters = 30
    args.bcd_tol = 1e-4


    # Logistic Stage 2 tuning
    args.logit_c_min = -0.0
    args.logit_c_max = 2.0
    args.logit_c_num = 10

    args.perm_B = 2000

    # Legacy weight parameter for DGP builders / scalar checks.
    # DGP and BCD weights use negative-to-eps projection, then rescale to sum 1.
    args.w_c = 1.5

    # Stage 1 screening rule
    args.stage1_method = "bonferroni"
    args.stage1_max_screen = None
    args.stage1_alpha_bonf = None


    # Output directory
    args.outdir = "."

    return args



def stable_seed(*parts, base=42):
    key = "|".join(map(str, parts))
    h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(h, "little") + int(base)) % (2**31 - 1)


def sparsity_key(args):
    return (
        args.y_type,
        args.n_true,
        args.n_alpha_only,
        args.n_beta_only,
        args.alpha_min,
        args.alpha_max,
    )


def make_rep_seeds(args, key):
    tag = getattr(args, "replicate_seed_tag", None)
    seed_parts = ("rep_chain", *key) + ((tag,) if tag else ())
    seed0 = stable_seed(*seed_parts, base=args.seed)
    rng = np.random.default_rng(seed0)
    return rng.integers(0, 2**31, size=args.R)


def make_dgp_seed(args, key):
    return stable_seed("dgp", *key, base=args.seed)


def make_fixed_dgp(args, seed=123):
    rng = np.random.default_rng(seed)
    return base.setup_dgp(args, rng)


def adapt_fixed_dgp(args, template_dgp):
    """
    Adapt a template DGP to the current args while keeping active sets
    and effect signs fixed.

    This is mainly for beta-sensitivity and J-sensitivity tables.

    Important:
    - alpha_0 is generated independently of the analysis weight.
    - For active alpha mediators, alpha_{jk} = sign_k * alpha_abs.
    - beta_k = sign_k * beta_abs.
    """
    dgp = deepcopy(template_dgp)

    K = args.K
    J = args.J

    A_true = np.asarray(template_dgp["A_true"], dtype=int)
    A_alpha = np.asarray(template_dgp["A_alpha"], dtype=int)
    A_beta = np.asarray(template_dgp["A_beta"], dtype=int)

    # Recover fixed signs from the template.
    # For alpha, use the first nonzero visit in the template alpha_0.
    alpha_sign = np.zeros(K)
    old_alpha = np.asarray(template_dgp["alpha_0"])

    for k in A_alpha:
        vals = old_alpha[k, :]
        nz = vals[np.abs(vals) > 1e-12]
        if len(nz) > 0:
            alpha_sign[k] = np.sign(nz[0])
        else:
            alpha_sign[k] = 1.0

    beta_sign = np.zeros(K)
    old_beta = np.asarray(template_dgp["beta"])

    for k in A_beta:
        if abs(old_beta[k]) > 1e-12:
            beta_sign[k] = np.sign(old_beta[k])
        else:
            beta_sign[k] = 1.0

    # Rebuild alpha_0 for current J.
    # No weight used in true alpha generation.
    alpha_abs = args.alpha_min
    alpha_0 = np.zeros((K, J))

    for k in A_alpha:
        alpha_0[k, :] = alpha_sign[k] * alpha_abs

    # Rebuild beta for current beta magnitude.
    beta_abs = args.beta_min
    beta = np.zeros(K)

    for k in A_beta:
        beta[k] = beta_sign[k] * beta_abs

    # Rebuild confounder effect delta for current J.
    # Keep sign from template if possible, but use current magnitude range.
    # Rebuild confounder effect delta for current J.
    # If J is unchanged, keep the original template delta exactly so
    # overlapping baseline rows match across tables.
    old_delta_common = np.asarray(template_dgp.get("delta_common", np.ones(1)))

    if len(old_delta_common) == J:
        delta_common = old_delta_common.copy()
    else:
        delta_sign = np.sign(old_delta_common[np.argmax(np.abs(old_delta_common))])
        if delta_sign == 0:
            delta_sign = 1.0

        # Deterministic grid avoids adding new randomness when J changes.
        if args.delta_min == args.delta_max:
            delta_common = np.repeat(delta_sign * args.delta_min, J)
        else:
            delta_common = delta_sign * np.linspace(args.delta_min, args.delta_max, J)

    delta = np.tile(delta_common, (K, 1))


    # Rebuild J-dependent covariance pieces.
    w_dgp = base.build_weight(J, args.dgp_weight, c=args.w_c)
    AR1_true = base.ar1_cov(J, args.rho)
    L_true = linalg.cholesky(AR1_true, lower=True)

    # True effective mediators under current analysis weight.
    ie_proj = np.abs(alpha_0 @ w_dgp)
    A_true_eff = np.where(
        (ie_proj > 0.1 * args.alpha_min) & (np.abs(beta) > 1e-10)
    )[0]

    dgp.update(
        A_true=A_true,
        A_alpha=A_alpha,
        A_beta=A_beta,
        A_true_eff=A_true_eff,
        alpha_0=alpha_0,
        beta=beta,
        delta=delta,
        delta_common=delta_common,
        w_dgp=w_dgp,
        AR1_true=AR1_true,
        L_true=L_true,
    )

    return dgp


def run_setting(args, label, table, fixed_dgp=None, seed_key=None, dgp_seed=None):
    """Run one simulation setting and return one summary row."""
    print(f"\n{'=' * 60}")
    print(f"Running: {label}")
    print(f"{'=' * 60}")

    args = deepcopy(args)
    args.outdir = f"{OUTPUT_BASE_DIR}/{label}"
    os.makedirs(args.outdir, exist_ok=True)
    args.dataset_dir = f"{getattr(args, 'dataset_root', OUTPUT_BASE_DIR)}/{label}/replicate_data"
    args.dgp_seed = int(dgp_seed if dgp_seed is not None else make_dgp_seed(args, seed_key if seed_key is not None else sparsity_key(args)))

    if seed_key is None:
       seed_key = sparsity_key(args)

    if dgp_seed is None:
       dgp_seed = make_dgp_seed(args, seed_key)

    if fixed_dgp is None:
       dgp_rng = np.random.default_rng(dgp_seed)
       dgp = base.setup_dgp(args, dgp_rng)
    else:
       dgp = adapt_fixed_dgp(args, fixed_dgp)

    dgp_path = f"{args.outdir}/dgp.npz"
    dgp_temp = f"{dgp_path}.tmp"
    with open(dgp_temp, "wb") as handle:
       np.savez(handle, **dgp)
    os.replace(dgp_temp, dgp_path)

    seeds = make_rep_seeds(args, seed_key)
    saved = pd.read_csv(args.saved_seeds)
    if len(saved) != args.R or not np.array_equal(saved["seed"].to_numpy(), seeds):
       raise ValueError(f"Saved replicate seeds differ: {args.saved_seeds}")
    print(f"seed_key={seed_key}")
    print(f"dgp_seed={dgp_seed}")
    print(f"rep_seed_head={seeds[:5]}")


    tasks = [(args, dgp, int(s)) for s in seeds]
    t0 = time.time()
    all_results = []

    def print_rep(r, res, elapsed):
        eta = elapsed / r * (args.R - r)

        line = (
            f"w_hat={res['w_hat']} "
            f"Rep {r:>3}/{args.R} "
            f"| S1 TPR={res['s1_tpr']:.3f} FDR={res['s1_fdr']:.3f} n={res['s1_n']:>3} "
            f"| S2 TPR={res['s2_tpr']:.3f} FDR={res['s2_fdr']:.3f} n={res['s2_n']:>3} "
            f"| IE pmax TPR={res['ie_tpr']:.3f} FDR={res['ie_fdr']:.3f} n={res['ie_n']:>3} "
            f"| IE scalar diag TPR={res.get('ie_sca_tpr', np.nan):.3f} FDR={res.get('ie_sca_fdr', np.nan):.3f} "
            f"| mean S2 TPR={res.get('mean_s2_tpr', np.nan):.3f} FDR={res.get('mean_s2_fdr', np.nan):.3f} "
            f"| mean IEv TPR={res.get('mean_ie_tpr_v', np.nan):.3f} FDR={res.get('mean_ie_fdr_v', np.nan):.3f} "
            f"| sim={res['w_corr']:+.3f} "
            f"| iter={res['n_bcd']} delta={res['last_delta']:.2e}"
        )

        line += f" | {elapsed:.0f}s ETA={eta:.0f}s"
        print(line, flush=True)

    if args.n_cores > 1:
        with Pool(args.n_cores) as pool:
            for r, res in enumerate(
                pool.imap(method.run_one_replicate, tasks),
                start=1,
            ):
                all_results.append(res)
                print_rep(r, res, time.time() - t0)
    else:
        for r, task in enumerate(tasks, start=1):
            res = method.run_one_replicate(task)
            all_results.append(res)
            print_rep(r, res, time.time() - t0)

    df = pd.DataFrame(all_results)
    df.to_csv(f"{args.outdir}/results.csv", index=False)

    def m(col):
        return df[col].mean() if col in df.columns else np.nan

    def s(col):
        return df[col].std() if col in df.columns else np.nan

    row = dict(
        table=table,
        label=label,
        y_type=args.y_type,
        n=args.n,
        J=args.J,
        K=args.K,
        q=args.q,
        seed_key=str(seed_key),
        dgp_seed=int(dgp_seed),
        dgp_weight=args.dgp_weight,
        alpha_min=args.alpha_min,
        alpha_max=args.alpha_max,
        beta_min=args.beta_min,
        beta_max=args.beta_max,
        gamma_0=args.gamma_0,
        gamma_x=args.gamma_x,
        n_true=args.n_true,
        n_alpha_only=args.n_alpha_only,
        n_beta_only=args.n_beta_only,
        s_alpha=args.n_true + args.n_alpha_only,
        s_beta=args.n_true + args.n_beta_only,
        overlap_alpha=args.n_true / max(args.n_true + args.n_alpha_only, 1),
        overlap_beta=args.n_true / max(args.n_true + args.n_beta_only, 1),

        s1_tpr=m("s1_tpr"),
        s1_tpr_sd=s("s1_tpr"),
        s1_fdr=m("s1_fdr"),
        s1_fdr_sd=s("s1_fdr"),
        s1_n=m("s1_n"),

        # Backward-compatible primary Stage 2 columns:
        # these should be mapped to revised post-Lasso BH in run_one_replicate().
        s2_tpr=m("s2_tpr"),
        s2_tpr_sd=s("s2_tpr"),
        s2_fdr=m("s2_fdr"),
        s2_fdr_sd=s("s2_fdr"),
        s2_n=m("s2_n"),

        mean_s2_tpr=m("mean_s2_tpr"),
        mean_s2_tpr_sd=s("mean_s2_tpr"),
        mean_s2_fdr=m("mean_s2_fdr"),
        mean_s2_fdr_sd=s("mean_s2_fdr"),
        mean_s2_n=m("mean_s2_n"),

        # Primary final method: vector-alpha IU pmax after revised post-Lasso BH.
        ie_tpr=m("ie_tpr"),
        ie_tpr_sd=s("ie_tpr"),
        ie_fdr=m("ie_fdr"),
        ie_fdr_sd=s("ie_fdr"),
        ie_n=m("ie_n"),

        # Backward-compatible aliases to the same vector-alpha IU pmax result.
        ie_tpr_v=m("ie_tpr_v"),
        ie_tpr_v_sd=s("ie_tpr_v"),
        ie_fdr_v=m("ie_fdr_v"),
        ie_fdr_v_sd=s("ie_fdr_v"),
        ie_n_v=m("ie_n_v"),

        # Scalar weighted-alpha IU retained only as a diagnostic comparator.
        ie_sca_tpr=m("ie_sca_tpr"),
        ie_sca_tpr_sd=s("ie_sca_tpr"),
        ie_sca_fdr=m("ie_sca_fdr"),
        ie_sca_fdr_sd=s("ie_sca_fdr"),
        ie_sca_n=m("ie_sca_n"),

        mean_ie_tpr_v=m("mean_ie_tpr_v"),
        mean_ie_tpr_v_sd=s("mean_ie_tpr_v"),
        mean_ie_fdr_v=m("mean_ie_fdr_v"),
        mean_ie_fdr_v_sd=s("mean_ie_fdr_v"),
        mean_ie_n_v=m("mean_ie_n_v"),

        d_s2_tpr=m("d_s2_tpr"),
        d_s2_fdr=m("d_s2_fdr"),
        d_ie_tpr_v=m("d_ie_tpr_v"),
        d_ie_fdr_v=m("d_ie_fdr_v"),

        # Raw Lasso candidate family before BH.
        lasso_tpr=m("lasso_tpr"),
        lasso_tpr_sd=s("lasso_tpr"),
        lasso_fdr=m("lasso_fdr"),
        lasso_fdr_sd=s("lasso_fdr"),
        lasso_n=m("lasso_n"),

        # Stage 2 old vs revised BH families.
        s2_screen_tpr=m("s2_screen_tpr"),
        s2_screen_tpr_sd=s("s2_screen_tpr"),
        s2_screen_fdr=m("s2_screen_fdr"),
        s2_screen_fdr_sd=s("s2_screen_fdr"),
        s2_screen_n=m("s2_screen_n"),

        s2_lasso_tpr=m("s2_lasso_tpr"),
        s2_lasso_tpr_sd=s("s2_lasso_tpr"),
        s2_lasso_fdr=m("s2_lasso_fdr"),
        s2_lasso_fdr_sd=s("s2_lasso_fdr"),
        s2_lasso_n=m("s2_lasso_n"),

        # Weighted-alpha IU IE old vs revised BH families.
        ie_screen_tpr=m("ie_screen_tpr"),
        ie_screen_tpr_sd=s("ie_screen_tpr"),
        ie_screen_fdr=m("ie_screen_fdr"),
        ie_screen_fdr_sd=s("ie_screen_fdr"),
        ie_screen_n=m("ie_screen_n"),

        ie_lasso_tpr=m("ie_lasso_tpr"),
        ie_lasso_tpr_sd=s("ie_lasso_tpr"),
        ie_lasso_fdr=m("ie_lasso_fdr"),
        ie_lasso_fdr_sd=s("ie_lasso_fdr"),
        ie_lasso_n=m("ie_lasso_n"),

        # Vector-alpha IU IE old vs revised BH families.
        ie_v_screen_tpr=m("ie_v_screen_tpr"),
        ie_v_screen_tpr_sd=s("ie_v_screen_tpr"),
        ie_v_screen_fdr=m("ie_v_screen_fdr"),
        ie_v_screen_fdr_sd=s("ie_v_screen_fdr"),
        ie_v_screen_n=m("ie_v_screen_n"),

        ie_v_lasso_tpr=m("ie_v_lasso_tpr"),
        ie_v_lasso_tpr_sd=s("ie_v_lasso_tpr"),
        ie_v_lasso_fdr=m("ie_v_lasso_fdr"),
        ie_v_lasso_fdr_sd=s("ie_v_lasso_fdr"),
        ie_v_lasso_n=m("ie_v_lasso_n"),

        w_corr=m("w_corr"),
        w_corr_sd=s("w_corr"),
        w_l1=m("w_l1"),
        w_mse=m("w_mse"),
        w_mse_sd=s("w_mse"),
        w_sum=m("w_sum"),
        w_min=m("w_min"),
        w_eps=m("w_eps"),
        w_err_init=m("w_err_init"),
        w_err_final=m("w_err_final"),
        w_improved=m("w_improved"),
        n_bcd=m("n_bcd"),

        theta_sa2=m("theta_sa2"),
        theta_sb2=m("theta_sb2"),
        theta_su2=m("theta_su2"),
        theta_rho=m("theta_rho"),

        elapsed=time.time() - t0,
    )

    print(
        f"\nSetting: y_type={args.y_type}, n={args.n}, J={args.J}, K={args.K}, "
        f"true={args.n_true}, alpha_only={args.n_alpha_only}, "
        f"beta_only={args.n_beta_only}, q={args.q}, weight={args.dgp_weight}"
    )

    summary = (
        f"{'Method':<20} {'TPR':>8} {'FDR':>8} {'n':>8}\n"
        f"{'-' * 50}\n"
        f"{'Stage 1 (vec)':<20} {m('s1_tpr'):>8.3f} {m('s1_fdr'):>8.3f} {m('s1_n'):>8.1f}\n"
        f"{'Our S2 (w_hat)':<20} {m('s2_tpr'):>8.3f} {m('s2_fdr'):>8.3f} {m('s2_n'):>8.1f}\n"
        f"{'Our S2 (mean)':<20} {m('mean_s2_tpr'):>8.3f} {m('mean_s2_fdr'):>8.3f} {m('mean_s2_n'):>8.1f}\n"
        f"{'Our IE pmax (w_hat)':<20} {m('ie_tpr'):>8.3f} {m('ie_fdr'):>8.3f} {m('ie_n'):>8.1f}\n"
        f"{'Our IE vec (mean)':<20} {m('mean_ie_tpr_v'):>8.3f} {m('mean_ie_fdr_v'):>8.3f} {m('mean_ie_n_v'):>8.1f}\n"
        f"{'IE sca diagnostic':<20} {m('ie_sca_tpr'):>8.3f} {m('ie_sca_fdr'):>8.3f} {m('ie_sca_n'):>8.1f}\n"
        f"\nAdaptive minus mean:\n"
        f"  Stage 2  : TPR {m('d_s2_tpr'):+.3f}   FDR {m('d_s2_fdr'):+.3f}\n"
        f"  IE vector: TPR {m('d_ie_tpr_v'):+.3f}   FDR {m('d_ie_fdr_v'):+.3f}\n"
    )


    summary += (
        f"\nWeight recovery:\n"
        f"  projection: negative-to-eps then sum-rescale (eps={m('w_eps'):.3f})\n"
        f"  mean sim(w_hat, w_true): {m('w_corr'):.3f}\n"
        f"  mean L1(w_hat - w_true): {m('w_l1'):.3f}\n"
        f"  mean MSE(w_hat, w_true): {m('w_mse'):.4f}\n"
        f"  mean sum(w_hat):          {m('w_sum'):.3f}\n"
        f"  mean min(w_hat):          {m('w_min'):.3f}\n"
        f"  mean w_err_init:         {m('w_err_init'):.3f}\n"
        f"  mean w_err_final:        {m('w_err_final'):.3f}\n"
        f"  loop improved w (%):     {m('w_improved') * 100:.1f}%\n"
        f"  mean BCD iterations:     {m('n_bcd'):.2f}\n"
        f"\nTheta recovery:\n"
        f"  sa2: {m('theta_sa2'):.3f} (true={args.sigma_a ** 2:.3f})\n"
        f"  sb2: {m('theta_sb2'):.3f} (true={args.sigma_b ** 2:.3f})\n"
        f"  su2: {m('theta_su2'):.3f} (true={args.sigma_u ** 2:.3f})\n"
        f"  rho: {m('theta_rho'):.3f} (true={args.rho:.3f})\n"
    )

    print(summary)
    return row
