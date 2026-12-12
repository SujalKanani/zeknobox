"""C1 -- Lookup table (one-hot) for the chi-square variance test.

Table: for every df = 1..N_MAX the Box-Cox parameters (lambda*, mu*, sigma*):
  1. Monte Carlo: N_MC (default 100,000) draws of chi2(df), one random stream per df
     (np.random.default_rng([TABLE_SEED, df]));
     boxcox_normmax(..., method="mle") -> lambda0; mu0, sigma0 of the transformed draws
  2. tail refit: Nelder-Mead on (lambda, mu, sigma) from that start, minimising the mean
     squared error of log p_hat - log p at the tail points only (TAIL_POINTS=all: 80
     upper-tail points, p 0.499 .. 0.0001; extreme: 10 points, p 0.001 .. 0.0001), where
     the exact chi2 quantile is used at those points and nowhere else, and
     p_hat = (1 - erf(z / sqrt 2)) / 2, z = ((x^lambda - 1)/lambda - mu) / sigma
No quantile grid of the whole distribution is used. The rows are independent, so they
are computed on all cores (table_rows); each row has its own stream, so the numbers do
not depend on the number of cores. The table is a file in TABLE_DIR
(chi2mc_n<N_MAX>_mc<N_MC>_seed<TABLE_SEED>_<TAIL_POINTS>.csv); a table made with the
same settings for a larger N_MAX is reused (its first rows are the same numbers).

Circuit (LambdaLookupMask):
  inputs  (hashed): k_in [1,4] = (df, nonce[3])   == C0's k_ref (same field elements)
                    mask [1,N_MAX]                 one-hot chosen by the prover
  outputs (hashed): a_ref [1,6] = (lambda, mu, sigma, nonce[3])  -> C2's lms_claim
                    viol  [1,1] = sum_i |o_i (1 - o_i)| + |sum_i o_i - 1| + |o . K - df|
  The table (keys K and values V) is a fixed parameter, part of the verifying key.
  viol == 0 forces o to be exactly one-hot (in fixed point o_i (1 - o_i) rounds to 0
  only for o_i = 0 or 1) and to select the row whose key is C0's df, so a_ref = that
  table row: the prover cannot choose lambda, mu, sigma. sign checks
  hash(viol) == hash(0) and C0.k_ref == C1.k_in from the verified proofs.

CHANGES FROM THE ORIGINAL FILE: inputs hashed instead of public (k_in links to C0 through
its hash, which carries the nonce); the lms_claim input and diff_lms output are gone
(the output is the table row itself); sum_mask and diff_k are combined into viol with
absolute values (a square of a small fixed-point error rounds to 0, an absolute value
does not); the nonce comes in with k_in; param_visibility "fixed" (set by the runner).
"""
import os

import numpy as np
import torch
from torch import nn

C1_INPUT_NAMES = ["k_in", "mask"]
C1_OUTPUT_NAMES = ["a_ref", "viol"]


# --------------------------------------------------------------------------- #
# The table: Monte Carlo start + exact tail fit, one df at a time
# --------------------------------------------------------------------------- #
N_MC = 100_000              # Monte Carlo draws of chi2(df) per row
TABLE_SEED = 0              # row df uses np.random.default_rng([TABLE_SEED, df])

# Exact quantiles are used ONLY at these upper-tail points (never for the whole
# distribution): the refit matches C2's p to the exact tail p there.
TAIL_SETS = {
    "all": np.unique(np.concatenate([
        np.linspace(0.501, 0.80, 20),     # bulk          (p: 0.499 -> 0.20)
        np.linspace(0.80, 0.95, 20),      # moderate tail (p: 0.20  -> 0.05)
        np.linspace(0.95, 0.999, 30),     # tail          (p: 0.05  -> 0.001)
        np.linspace(0.999, 0.9999, 10),   # extreme tail  (p: 0.001 -> 0.0001)
    ])),
    "extreme": np.linspace(0.999, 0.9999, 10),
}
EVAL_PROBS = TAIL_SETS["all"]


def table_row(df, n_mc=N_MC, seed=TABLE_SEED, tail_points="all"):
    """(lambda*, mu*, sigma*) for chi2(df):
      1. n_mc Monte Carlo draws x ~ chi2(df) (stream default_rng([seed, df]));
         boxcox_normmax MLE -> lambda0; mu0, sigma0 = mean, sd of the transformed draws
      2. Nelder-Mead from (lambda0, mu0, sigma0) minimising the mean squared error of
         log p_hat - log p at the tail points TAIL_SETS[tail_points], where
         x_k = chi2.ppf(q_k, df) (exact), p = 1 - q_k and
         p_hat = (1 - erf(z / sqrt 2)) / 2, z = ((x^lambda - 1)/lambda - mu) / sigma."""
    from scipy.optimize import minimize
    from scipy.special import erf
    from scipy.stats import boxcox_normmax, chi2
    probs_eval = TAIL_SETS[tail_points]
    true_ps = 1.0 - probs_eval
    rng = np.random.default_rng([int(seed), int(df)])
    draws = chi2.rvs(df=df, size=int(n_mc), random_state=rng) + 1e-12
    lam0 = float(boxcox_normmax(draws, method="mle"))
    Y0 = (np.power(draws, lam0) - 1.0) / lam0
    mu0, sig0 = float(Y0.mean()), float(Y0.std(ddof=1))
    x_eval = chi2.ppf(probs_eval, df=df)

    def loss(params):
        lam_s, mu_s, sig_s = params
        if sig_s <= 0:
            return 1e9
        x = np.maximum(x_eval, 1e-12)
        y = (np.power(x, lam_s) - 1.0) / lam_s
        z = (y - mu_s) / sig_s
        p_hat = np.clip((1.0 - erf(z / np.sqrt(2))) / 2.0, 1e-12, 1.0)
        return np.mean((np.log(p_hat) - np.log(true_ps)) ** 2)

    res = minimize(loss, x0=[lam0, mu0, sig0], method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 100_000})
    lam, mu, sigma = (float(v) for v in res.x)
    return lam, mu, sigma


def _row_job(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    df, n_mc, seed, tail_points = args
    return (df,) + table_row(df, n_mc, seed, tail_points)


def table_rows(n_max, start=1, workers=None, log=print, n_mc=N_MC, seed=TABLE_SEED,
               tail_points="all"):
    """Rows (df, lambda, mu, sigma) for df = start..n_max, on `workers` processes. Each
    row has its own random stream, so the rows do not depend on the worker count."""
    if tail_points not in TAIL_SETS:
        raise ValueError(f"tail_points={tail_points!r}: use one of {sorted(TAIL_SETS)}")
    dfs = [(d, int(n_mc), int(seed), tail_points) for d in range(start, n_max + 1)]
    if not dfs:
        return []
    workers = workers or os.cpu_count() or 1
    if workers <= 1 or len(dfs) < 8:
        return [_row_job(d) for d in dfs]
    import multiprocessing as mp
    ctx = mp.get_context("spawn")             # fresh workers: no copy of the runner's memory
    out, step = [], max(1, len(dfs) // 20)
    with ctx.Pool(workers) as pool:
        for i, row in enumerate(pool.imap(_row_job, dfs, chunksize=max(1, len(dfs) // (workers * 8)))):
            out.append(row)
            if (i + 1) % step == 0 or i + 1 == len(dfs):
                log(f"    table rows: {i + 1:,} / {len(dfs):,}")
    return out


def p_two_sided(x, lam, mu, sigma):
    """C2's model in float: two-sided p = 1 - |erf(z / sqrt 2)|."""
    from scipy.special import erf
    y = (np.power(x, lam) - 1.0) / lam
    z = (y - mu) / sigma
    return 1.0 - np.abs(erf(z / np.sqrt(2.0)))


def accuracy(table, df_list=None):
    """Two-sided p of the table vs scipy at the chi2 quantiles of upper-tail
    p = 0.25, 0.1, 0.05, 0.01, 0.001 (where the table was fitted)."""
    from scipy.stats import chi2
    rows = []
    t = {int(r[0]): r for r in table}
    for df in (df_list or sorted(t)):
        _, lam, mu, sig = t[df]
        r = {"df": df, "lam": lam, "mu": mu, "sigma": sig}
        for pu in (0.25, 0.1, 0.05, 0.01, 0.001):
            x = chi2.isf(pu, df)
            p_ref = 2 * pu                         # two-sided, upper tail
            p_tab = float(p_two_sided(x, lam, mu, sig))
            r[f"p_{pu:g}_table"] = p_tab
            r[f"rel_err_{pu:g}"] = abs(p_tab - p_ref) / p_ref
        rows.append(r)
    return rows


# --------------------------------------------------------------------------- #
# The circuit
# --------------------------------------------------------------------------- #
class LambdaLookupMask(nn.Module):
    def __init__(self, table, scale=None, scale_in=None):
        """table: rows (df, lambda, mu, sigma) for df = 1..N_MAX.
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
