"""C1 -- Lookup table (one-hot) for the two-sample (pooled, Student) t test.

Three tables (TABLE_METHOD), one row (lambda, mu, sigma) of |t(df)| per df = 1..N_LOOKUP:
  lab (default): the original circuit_c1.py make_lookup_table, unchanged (table_row_lab):
           quantile grid |t.ppf(p)| (500,000 points for df <= 30, else 100,000),
           boxcox_normmax MLE start, Nelder-Mead on the log-MSE of
           p_hat = 1 - |erf(z / sqrt 2)| (the original C2 formula) vs the two-sided p at 80
           points (p 0.998 .. 0.0002). Use with P_FORMULA=lab (C2 as originally).
  tailopt: the same fit with p_hat = 1 - Phi(z) and a |T| quantile grid
           (table_row_tailopt); use with P_FORMULA=upper. More accurate at small df.
  mc:      the older Monte Carlo MLE table (table_row), kept for comparison only.
Rows are independent, so they are computed on all cores (table_rows) and are the same
numbers as the original single-core loop. Files in TABLE_DIR: tabslab_n<N>.csv,
tabsopt_n<N>.csv, tabs_n<N>_mc<N_MC>_seed<SEED>.csv (tailopt and mc shared with the
one-sample and Welch packages).

Circuit (LambdaLookupMask):
  inputs  (hashed): k_in [1,4] = (df, nonce[3])   == C0's k_ref (same field elements)
                    mask [1,N_LOOKUP]              one-hot chosen by the prover
  outputs (hashed): a_ref [1,6] = (lambda, mu, sigma, nonce[3])  -> C2's lms_claim
                    viol  [1,1] = sum_i |o_i (1 - o_i)| + |sum_i o_i - 1| + |o . K - df|
  The table (keys K and values V) is a fixed parameter, part of the verifying key.
  viol == 0 forces o to be exactly one-hot and to select the row whose key is C0's df,
  so a_ref = that table row: the prover cannot choose lambda, mu, sigma. sign checks
  hash(viol) == hash(0) and C0.k_ref == C1.k_in from the verified proofs.

CHANGES FROM THE ORIGINAL FILE: inputs hashed (k_in links to C0 through its hash, which
carries the nonce); the lms_claim input and diff_lms output are gone (the output is
the table row itself); sum_mask and diff_k are combined into viol with absolute values
(a square of a small fixed-point error rounds to 0, an absolute value does not); keys
and values are no longer outputs (they are fixed parameters in the vk); the nonce comes
in with k_in; param_visibility "fixed" (set by the runner); lookup.json is replaced by
the table file (made by the runner, not when the circuit is built).
"""
import os

import numpy as np
import torch
from torch import nn

C1_INPUT_NAMES = ["k_in", "mask"]
C1_OUTPUT_NAMES = ["a_ref", "viol"]


# --------------------------------------------------------------------------- #
# The tables, one df at a time
# --------------------------------------------------------------------------- #
N_MC = 100_000          # Monte Carlo draws of t(df) per row (start values of every method)


def row_seeds(n_max, seed=0):
    """The random_state of each df = 1..n_max, drawn in df order from one stream, as
    the original loop does (rng.integers(0, 2**31 - 1) once per df)."""
    rng = np.random.default_rng(seed)
    return [int(rng.integers(0, 2 ** 31 - 1)) for _ in range(n_max)]


def table_row(df, random_state, n_samples=N_MC):
    """(lambda, mu, sigma) of |t(df)|: the original make_lookup_table step."""
    from scipy.stats import boxcox_normmax
    from scipy.stats import t as tdist
    t_raw = tdist.rvs(df=df, size=n_samples, random_state=random_state)
    sim = np.abs(t_raw) + 1e-12
    lam = float(boxcox_normmax(sim, method="mle"))
    if abs(lam) < 1e-12:
        Y = np.log(sim)
    else:
        Y = (np.power(sim, lam) - 1.0) / lam
    return lam, float(Y.mean()), float(Y.std(ddof=1))


EVAL_PROBS = np.unique(np.concatenate([
    np.linspace(0.501, 0.80, 20),     # bulk          (two-sided p: 0.998 -> 0.40)
    np.linspace(0.80, 0.95, 20),      # moderate tail (two-sided p: 0.40  -> 0.10)
    np.linspace(0.95, 0.999, 30),     # tail          (two-sided p: 0.10  -> 0.002)
    np.linspace(0.999, 0.9999, 10),   # extreme tail  (two-sided p: 0.002 -> 0.0002)
]))


# Exact quantiles are used ONLY at these tail points (never for the whole distribution):
# the tail refit of the tailopt and lab tables matches C2's p to the exact p there.
TAIL_SETS = {"all": EVAL_PROBS,                              # 80 points, two-sided p 0.998 .. 0.0002
             "extreme": np.linspace(0.999, 0.9999, 10)}      # 10 points, two-sided p 0.002 .. 0.0002


def _mc_abs_t(df, random_state, n_samples):
    """|T| + 1e-12 for n_samples Monte Carlo draws of t(df). random_state None = the
    df-th integer of the TABLE_SEED 0 stream (as table_rows uses)."""
    from scipy.stats import t as tdist
    if random_state is None:
        random_state = row_seeds(df, 0)[df - 1]
    return np.abs(tdist.rvs(df=df, size=int(n_samples), random_state=random_state)) + 1e-12


def table_row_tailopt(df, random_state=None, n_samples=N_MC, tail_points="all"):
    """(lambda*, mu*, sigma*) of |t(df)| fitted to the p-values C2 produces: the method
    of the chi-square and F tables (make_unique_tuple_keys_values / make_f_lookup),
    applied to |T|:
      1. Monte Carlo: n_samples draws of |T| (no quantile grid of the whole distribution):
         boxcox_normmax MLE -> lambda0; mu0, sigma0 of the transformed draws
         (if |lambda0| < 1e-3, start at lambda 0.1: Nelder-Mead's first simplex steps by
         5 % of each value and would not move a start of ~0, as seen in the F table's
         diagonal)
      2. Nelder-Mead on (lambda, mu, sigma) minimising the mean squared error of
         log p_hat - log p at the tail points TAIL_SETS[tail_points] (all: 80 points,
         p = P(|T| > x) from 0.998 down to 0.0002; extreme: 0.002 .. 0.0002), exact
         quantiles there only, with
         p_hat = 1 - Phi(z) (C2's P_FORMULA=upper)."""
    from scipy.optimize import minimize
    from scipy.special import erf
    from scipy.stats import boxcox_normmax
    from scipy.stats import t as tdist
    up = 1.0 - TAIL_SETS[tail_points]            # one-sided upper tail of T
    true_p = 2.0 * up                            # two-sided p = P(|T| > x)
    quants = _mc_abs_t(df, random_state, n_samples)        # Monte Carlo draws of |T|
    lam0 = float(boxcox_normmax(quants, method="mle"))
    if abs(lam0) < 1e-3:
        lam0 = 0.1
    Y0 = (np.power(quants, lam0) - 1.0) / lam0
    mu0, sig0 = float(Y0.mean()), float(Y0.std(ddof=1))
    x_eval = tdist.isf(up, df)

    def loss(params):
        lam_s, mu_s, sig_s = params
        if sig_s <= 0:
            return 1e9
        y = (np.power(x_eval, lam_s) - 1.0) / lam_s
        z = (y - mu_s) / sig_s
        p_hat = np.clip((1.0 - erf(z / np.sqrt(2))) / 2.0, 1e-12, 1.0)
        return np.mean((np.log(p_hat) - np.log(true_p)) ** 2)

    res = minimize(loss, x0=[lam0, mu0, sig0], method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 100_000})
    lam, mu, sigma = (float(v) for v in res.x)
    return lam, mu, sigma


LAB_EVAL_PROBS = np.unique(np.concatenate([
    np.linspace(0.501, 0.80, 20),     # bulk
    np.linspace(0.80, 0.95, 20),      # moderate tail
    np.linspace(0.95, 0.999, 30),     # tail
    np.linspace(0.999, 0.9999, 10),   # extreme tail
]))


def table_row_lab(df, random_state=None, n_samples=N_MC, tail_points="all"):
    """(lambda*, mu*, sigma*) for |t(df)|, fitted to C2's original formula
    p = 1 - |erf(z / sqrt 2)|: Monte Carlo start (n_samples draws of |T|, boxcox_normmax
    MLE, mean and sd of the transformed draws), then Nelder-Mead on the log-MSE vs the
    two-sided p at the exact tail quantiles TAIL_SETS[tail_points] only."""
    from scipy.optimize import minimize
    from scipy.special import erf
    from scipy.stats import boxcox_normmax
    from scipy.stats import t as tdist
    probs_eval = TAIL_SETS[tail_points]
    true_ps = 2.0 * (1.0 - probs_eval)                # two-sided p-values at eval points
    quants = _mc_abs_t(df, random_state, n_samples)    # Monte Carlo draws of |T|
    lam0 = float(boxcox_normmax(quants, method="mle"))
    Y0 = (np.power(quants, lam0) - 1.0) / lam0
    mu0 = float(Y0.mean())
    sig0 = float(Y0.std(ddof=1))
    t_eval = np.abs(tdist.ppf(probs_eval, df=df))

    def loss(params):
        lam_s, mu_s, sig_s = params
        if sig_s <= 0:
            return 1e9
        x = np.maximum(t_eval, 1e-12)
        y = (np.power(x, lam_s) - 1.0) / lam_s
        z = (y - mu_s) / sig_s
        p_hat = np.clip(1.0 - np.abs(erf(z / np.sqrt(2))), 1e-12, 1.0)
        return np.mean((np.log(p_hat) - np.log(true_ps)) ** 2)

    res = minimize(loss, x0=[lam0, mu0, sig0], method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 100_000})
    lam, mu, sigma = (float(v) for v in res.x)
    return lam, mu, sigma


def _row_job(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    df, rs, n, method, tail_points = args
    if method == "tailopt":
        return (df,) + table_row_tailopt(df, rs, n, tail_points)
    if method == "lab":
        return (df,) + table_row_lab(df, rs, n, tail_points)
    return (df,) + table_row(df, rs, n)


def table_rows(n_max, start=1, workers=None, log=print, n_samples=N_MC, seed=0,
               method="mc", tail_points="all"):
    """Rows (df, lambda, mu, sigma) for df = start..n_max, on `workers` processes.
    method: lab (the original make_lookup_table) | tailopt (1 - Phi formula) | mc."""
    seeds = row_seeds(n_max, seed)
    if tail_points not in TAIL_SETS:
        raise ValueError(f"tail_points={tail_points!r}: use one of {sorted(TAIL_SETS)}")
    jobs = [(d, seeds[d - 1], n_samples, method, tail_points) for d in range(start, n_max + 1)]
    if not jobs:
        return []
    workers = workers or os.cpu_count() or 1
    if workers <= 1 or len(jobs) < 8:
        return [_row_job(j) for j in jobs]
    import multiprocessing as mp
    ctx = mp.get_context("spawn")             # fresh workers: no copy of the runner's memory
    out, step = [], max(1, len(jobs) // 20)
    with ctx.Pool(workers) as pool:
        for i, row in enumerate(pool.imap(_row_job, jobs,
                                          chunksize=max(1, len(jobs) // (workers * 8)))):
            out.append(row)
            if (i + 1) % step == 0 or i + 1 == len(jobs):
                log(f"    table rows: {i + 1:,} / {len(jobs):,}")
    return out


def p_model(x, lam, mu, sigma, formula="upper"):
    """C2's model in float, for |t| = x.
    upper: p = 1 - Phi(z) = P(|T| > x), the two-sided p of the t test (default).
    lab:   p = 1 - |erf(z / sqrt 2)|, the original C2 (twice the tail for large |t|)."""
    from scipy.special import erf
    y = (np.power(x, lam) - 1.0) / lam
    z = (y - mu) / sigma
    e = erf(z / np.sqrt(2.0))
    return (1.0 - e) / 2.0 if formula == "upper" else 1.0 - np.abs(e)


def accuracy(table, df_list=None, formula="upper"):
    """p of the table (C2's formula) vs scipy's two-sided t p, at |t| = t.isf(p/2, df)
    for two-sided p = 0.5, 0.2, 0.1, 0.05, 0.01, 0.001."""
    from scipy.stats import t as tdist
    rows = []
    t = {int(r[0]): r for r in table}
    for df in (df_list or sorted(t)):
        _, lam, mu, sig = t[df]
        r = {"df": df, "lam": lam, "mu": mu, "sigma": sig}
        for p in (0.5, 0.2, 0.1, 0.05, 0.01, 0.001):
            x = tdist.isf(p / 2, df)
            p_tab = float(p_model(x, lam, mu, sig, formula))
            r[f"p_{p:g}_table"] = p_tab
            r[f"rel_err_{p:g}"] = abs(p_tab - p) / p
        rows.append(r)
    return rows


# --------------------------------------------------------------------------- #
# The circuit
# --------------------------------------------------------------------------- #
class LambdaLookupMask(nn.Module):
    def __init__(self, table, scale=None, scale_in=None):
        """table: rows (df, lambda, mu, sigma) for df = 1..N_LOOKUP.
        scale / scale_in: C1's scale and C0's (k_in arrives as C0's field elements and
        is rescaled by 2^(scale - scale_in) after hashing)."""
        super().__init__()
        tab = np.asarray(table, dtype=np.float64)
        self.register_buffer("keys", torch.tensor(tab[:, 0:1], dtype=torch.float32))     # [N,1]
        self.register_buffer("values", torch.tensor(tab[:, 1:4], dtype=torch.float32))   # [N,3]
        self.shift = 0 if scale is None or scale_in is None else int(scale) - int(scale_in)
        self.register_buffer("K_RESCALE", torch.tensor(2.0 ** self.shift, dtype=torch.float32))

    def forward(self, k_in, mask):
        if self.shift:
            k_in = k_in * self.K_RESCALE             # C0's scale -> true values
        df = k_in[:, 0:1]
        nonce = k_in[:, 1:4]
        o = mask
        sum_mask = o.sum(dim=1, keepdim=True)
        k_rec = o @ self.keys                        # key of the selected row
        v_out = o @ self.values                      # (lambda, mu, sigma) of that row
        b = o * (1.0 - o)                            # 0 only for o in {0, 1}
        d1 = sum_mask - 1.0
        d2 = k_rec - df
        viol = ((torch.relu(b) + torch.relu(-b)).sum(dim=1, keepdim=True)
                + torch.relu(d1) + torch.relu(-d1) + torch.relu(d2) + torch.relu(-d2))
        return torch.cat([v_out, nonce], dim=1), viol


def one_hot(df, n_max):
    m = [0.0] * n_max
    m[int(df) - 1] = 1.0
    return m
