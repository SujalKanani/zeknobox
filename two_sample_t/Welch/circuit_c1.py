"""C1 -- Lookup table (one-hot) for the two-sample (Welch) t test.

Table: for every df = 1..N_LOOKUP the Box-Cox parameters (lambda, mu, sigma) of |t(df)|,
made by the original implementation's method (circuit_c1.py, make_lookup_table), unchanged:
  1. 50,000 Monte Carlo draws of t(df) (scipy t.rvs), random_state from one
     np.random.default_rng(SEED) stream (seed 0), one integer per df in df order
  2. |t| + 1e-12, boxcox_normmax(..., method="mle") -> lambda
  3. Y = (|t|^lambda - 1)/lambda; mu = mean(Y), sigma = sd(Y, ddof=1)
The per-df random_state values are drawn first, in df order, exactly as the original loop
draws them; then the rows are computed on all cores (table_rows) and are the same
numbers as the original single-core loop. The table is a file in TABLE_DIR
(tabs_n<N_LOOKUP>_mc<N_MC>_seed<SEED>.csv; the same file as the one-sample package).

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
the table file.
"""
import os

import numpy as np
import torch
from torch import nn

C1_INPUT_NAMES = ["k_in", "mask"]
C1_OUTPUT_NAMES = ["a_ref", "viol"]


# --------------------------------------------------------------------------- #
# The table (the original method, one df at a time)
# --------------------------------------------------------------------------- #
def row_seeds(n_max, seed=0):
    """The random_state of each df = 1..n_max, drawn in df order from one stream, as
    the original loop does (rng.integers(0, 2**31 - 1) once per df)."""
    rng = np.random.default_rng(seed)
    return [int(rng.integers(0, 2 ** 31 - 1)) for _ in range(n_max)]


def table_row(df, random_state, n_samples=50_000):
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


def _row_job(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    df, rs, n = args
    return (df,) + table_row(df, rs, n)


def table_rows(n_max, start=1, workers=None, log=print, n_samples=50_000, seed=0):
    """Rows (df, lambda, mu, sigma) for df = start..n_max, on `workers` processes."""
    seeds = row_seeds(n_max, seed)
    jobs = [(d, seeds[d - 1], n_samples) for d in range(start, n_max + 1)]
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
