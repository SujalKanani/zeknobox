"""C1 -- Lookup table (one-hot over df1 and df2) for the two-sample F test.

Table: for every cell (df1, df2), df1 = 1..N1_MAX, df2 = 1..N2_MAX, the Box-Cox
parameters (lambda*, mu*, sigma*):
  1. Monte Carlo: N_MC (default 100,000) draws of F(df1, df2), one random stream per
     cell (np.random.default_rng([TABLE_SEED, df1, df2]));
     boxcox_normmax(..., method="mle") -> lambda0; mu0, sigma0 of the transformed draws
  2. tail refit: Nelder-Mead on (lambda, mu, sigma) from that start, minimising the mean
     squared error of log p_hat - log p at the tail points only (TAIL_POINTS=all: 80
     upper-tail points, p 0.499 .. 0.0001; extreme: 10 points, p 0.001 .. 0.0001), where
     the exact F quantile is used at those points and nowhere else, and
     p_hat = (1 - erf(z / sqrt 2)) / 2, z = ((x^lambda - 1)/lambda - mu) / sigma
No quantile grid of the whole distribution is used. Rows are ordered df1 outer, df2
inner (row = (df1 - 1) * N2 + df2 - 1), as the original values_flat. The cells are
independent, so they are computed on all cores (table_cells); each cell has its own
stream, so the numbers do not depend on the number of cores. The table is a file in
TABLE_DIR (fmc_n<N>x<N>_mc<N_MC>_seed<TABLE_SEED>_<TAIL_POINTS>.csv); cells already in a
saved table made with the same settings are reused.

Circuit (FLambdaLookupMask, the original circuit):
  inputs  (hashed): k_in   [1,5]  = (df1, df2, nonce[3])  == C0's k_ref (same field elements)
                    mask_1 [1,N1] one-hot over df1, mask_2 [1,N2] one-hot over df2
  outputs (hashed): a_ref  [1,9]  = (lambda, mu, sigma of (df1, df2), the same of the
                                    swapped cell (df2, df1), nonce[3]) -> C2's lms_claim
                    viol   [1,1]  = sum |o1 (1 - o1)| + sum |o2 (1 - o2)| + |sum o1 - 1|
                                    + |sum o2 - 1| + |o1 . K1 - df1| + |o2 . K2 - df2|
  The table (keys K1, K2 and values V) is a fixed parameter, part of the verifying key.
  viol == 0 forces both masks to be exactly one-hot (in fixed point o (1 - o) rounds to
  0 only for o = 0 or 1) and to select the keys equal to C0's df1 and df2; the pair mask
  o1 o2^T then selects exactly that table row: the prover cannot choose lambda, mu,
  sigma. sign checks hash(viol) == hash(0) and C0.k_ref == C1.k_in from the verified
  proofs.

CHANGES FROM THE ORIGINAL IMPLEMENTATION: inputs hashed instead of plain (k_in_1, k_in_2 and the nonce
come together as C0's k_ref, through its hash); the lms_claim input and diff_lms output
are gone (the output is the table row itself); sum_mask_1/2 and diff_k1/2 are combined
into viol with absolute values (a square of a small fixed-point error rounds to 0, an
absolute value does not); keys and values are no longer outputs (they are fixed
parameters in the vk); param_visibility "fixed" (set by the runner); f_lookup.json is
replaced by the table file; onnxsim is not needed.
"""
import os

import numpy as np
import torch
from torch import nn

C1_INPUT_NAMES = ["k_in", "mask_1", "mask_2"]
C1_OUTPUT_NAMES = ["a_ref", "viol"]


# --------------------------------------------------------------------------- #
# The table: Monte Carlo start + exact tail fit, one cell at a time
# --------------------------------------------------------------------------- #
N_MC = 100_000              # Monte Carlo draws of F(df1, df2) per cell
TABLE_SEED = 0              # cell (df1, df2) uses np.random.default_rng([TABLE_SEED, df1, df2])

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


STUCK_LAM = 1e-3      # |lambda| below this after the first fit: fit again (table_cell)


def table_cell(df1, df2, refit=True, n_mc=N_MC, seed=TABLE_SEED, tail_points="all"):
    """(lambda*, mu*, sigma*) for F(df1, df2): Monte Carlo start (n_mc draws), then
    Nelder-Mead at the exact tail quantiles TAIL_SETS[tail_points] (see the top)."""
    from scipy.optimize import minimize
    from scipy.special import erf
    from scipy.stats import boxcox_normmax
    from scipy.stats import f as f_dist
    probs_eval = TAIL_SETS[tail_points]
    true_ps = 1.0 - probs_eval
    rng = np.random.default_rng([int(seed), int(df1), int(df2)])
    draws = f_dist.rvs(df1, df2, size=int(n_mc), random_state=rng) + 1e-12
    lam0 = float(boxcox_normmax(draws, method="mle"))
    Y0 = (np.power(draws, lam0) - 1.0) / lam0
    mu0, sig0 = float(Y0.mean()), float(Y0.std(ddof=1))
    x_eval = f_dist.ppf(probs_eval, df1, df2)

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
    if refit and abs(lam) < STUCK_LAM:
        # lam0 ~ 0 (df1 ~ df2, log F symmetric): Nelder-Mead's default first simplex
        # moves lambda and mu by 5 % of ~0, so only sigma is fitted. Fit again from a
        # simplex with real steps and keep the fit with the lower loss.
        x0 = np.array([lam0, mu0, sig0])
        simplex = np.array([x0, x0 + [0.05, 0.0, 0.0], x0 + [0.0, 0.05, 0.0],
                            x0 + [0.0, 0.0, 0.05 * sig0]])
        res2 = minimize(loss, x0=x0, method="Nelder-Mead",
                        options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 100_000,
                                 "initial_simplex": simplex})
        if res2.fun < res.fun:
            lam, mu, sigma = (float(v) for v in res2.x)
    return lam, mu, sigma


def _cell_job(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    d1, d2, n_mc, seed, tail_points = job
    return (d1, d2) + table_cell(d1, d2, True, n_mc, seed, tail_points)


def table_cells(cells, workers=None, log=print, n_mc=N_MC, seed=TABLE_SEED,
                tail_points="all"):
    """Rows (df1, df2, lambda, mu, sigma) for the given (df1, df2) cells, on `workers`
    processes (results in the order of `cells`)."""
    if tail_points not in TAIL_SETS:
        raise ValueError(f"tail_points={tail_points!r}: use one of {sorted(TAIL_SETS)}")
    cells = [(int(c[0]), int(c[1]), int(n_mc), int(seed), tail_points) for c in cells]
    if not cells:
        return []
    workers = workers or os.cpu_count() or 1
    if workers <= 1 or len(cells) < 8:
        return [_cell_job(c) for c in cells]
    import multiprocessing as mp
    ctx = mp.get_context("spawn")             # fresh workers: no copy of the runner's memory
    out, step = [], max(1, len(cells) // 20)
    with ctx.Pool(workers) as pool:
        for i, row in enumerate(pool.imap(_cell_job, cells,
                                          chunksize=max(1, len(cells) // (workers * 8)))):
            out.append(row)
            if (i + 1) % step == 0 or i + 1 == len(cells):
                log(f"    table cells: {i + 1:,} / {len(cells):,}")
    return out


def all_cells(n1, n2):
    """(df1, df2) in the original row order: df1 outer, df2 inner."""
    return [(a, b) for a in range(1, n1 + 1) for b in range(1, n2 + 1)]


def swap_rows(table, n1, n2):
    """[n1 * n2, 6]: for each cell (df1, df2) in row order, its own (lambda, mu, sigma)
    and those of the swapped cell (df2, df1). The table must hold both cells."""
    t = {(int(r[0]), int(r[1])): [float(v) for v in r[2:5]] for r in np.asarray(table)}
    out = []
    for a, b in all_cells(n1, n2):
        if (a, b) not in t or (b, a) not in t:
            raise ValueError(f"table has no row for cell ({a}, {b}) or its swap ({b}, {a})")
        out.append(t[(a, b)] + t[(b, a)])
    return np.asarray(out, dtype=np.float64)


def p_upper(x, lam, mu, sigma):
    """Upper-tail p of the table model: 1 - Phi(z)."""
    from scipy.special import erf
    lx = np.log(x)
    y = lx if abs(lam) < 1e-12 else np.expm1(lam * lx) / lam
    return 0.5 - 0.5 * erf((y - mu) / sigma / np.sqrt(2.0))


def p_swap(x, row, row_swapped, tail="two"):
    """C2's model in float. P(F(d1,d2) <= x) = P(F(d2,d1) >= 1/x), so the lower tail is the
    swapped cell's upper tail at 1/x; two-sided = min(1, 2 min(upper, lower))."""
    up = p_upper(x, *row)
    lo = p_upper(1.0 / x, *row_swapped)
    return {"upper": up, "lower": lo, "two": min(1.0, 2.0 * min(up, lo))}[tail]


def p_two_sided(x, lam, mu, sigma):
    """C2's model in float: two-sided p = 1 - |erf(z / sqrt 2)|."""
    from scipy.special import erf
    y = (np.power(x, lam) - 1.0) / lam
    z = (y - mu) / sigma
    return 1.0 - np.abs(erf(z / np.sqrt(2.0)))


def accuracy(table, cells=None):
    """Two-sided p of the table vs scipy, per cell: at the F quantiles of upper-tail
    p = 0.25, 0.1, 0.05, 0.01, 0.001 (where the table was fitted) and of LOWER-tail
    p = 0.05, 0.01 (F below 1; the table was not fitted there)."""
    from scipy.stats import f as f_dist
    t = {(int(r[0]), int(r[1])): r for r in table}
    rows = []
    for key in (cells or sorted(t)):
        _, _, lam, mu, sig = t[tuple(key)]
        d1, d2 = key
        sw = t[(d2, d1)][2:5] if (d2, d1) in t else table_cell(d2, d1)
        r = {"df1": d1, "df2": d2, "lam": lam, "mu": mu, "sigma": sig}
        for pu in (0.25, 0.1, 0.05, 0.01, 0.001):
            x = f_dist.isf(pu, d1, d2)
            p_tab = float(p_swap(x, (lam, mu, sig), sw))
            r[f"p_{pu:g}_table"] = p_tab
            r[f"rel_err_{pu:g}"] = abs(p_tab - 2 * pu) / (2 * pu)
        for pl in (0.05, 0.01):
            x = f_dist.ppf(pl, d1, d2)
            p_tab = float(p_swap(x, (lam, mu, sig), sw))
            r[f"p_lower_{pl:g}_table"] = p_tab
            r[f"rel_err_lower_{pl:g}"] = abs(p_tab - 2 * pl) / (2 * pl)
        rows.append(r)
    return rows


# --------------------------------------------------------------------------- #
# The circuit
# --------------------------------------------------------------------------- #
class FLambdaLookupMask(nn.Module):
    def __init__(self, table, n1, n2, scale=None, scale_in=None):
        """table: rows (df1, df2, lambda, mu, sigma) in the original order (df1 outer).
        scale / scale_in: C1's scale and C0's (k_in arrives as C0's field elements and
        is rescaled by 2^(scale - scale_in) after hashing)."""
        super().__init__()
        vals = swap_rows(table, n1, n2)          # own row + swapped row per cell
        self.n1, self.n2 = n1, n2
        self.register_buffer("keys_1", torch.arange(1, n1 + 1, dtype=torch.float32).reshape(-1, 1))
        self.register_buffer("keys_2", torch.arange(1, n2 + 1, dtype=torch.float32).reshape(-1, 1))
        self.register_buffer("values_flat", torch.tensor(vals, dtype=torch.float32))
        self.shift = 0 if scale is None or scale_in is None else int(scale) - int(scale_in)
        self.register_buffer("K_RESCALE", torch.tensor(2.0 ** self.shift, dtype=torch.float32))

    def forward(self, k_in, mask_1, mask_2):
        if self.shift:
            k_in = k_in * self.K_RESCALE             # C0's scale -> true values
        df1, df2 = k_in[:, 0:1], k_in[:, 1:2]
        nonce = k_in[:, 2:5]
        a = lambda v: torch.relu(v) + torch.relu(-v)                 # |v|
        sum_mask_1 = mask_1.sum(dim=1, keepdim=True)
        sum_mask_2 = mask_2.sum(dim=1, keepdim=True)
        diff_k1 = mask_1 @ self.keys_1 - df1
        diff_k2 = mask_2 @ self.keys_2 - df2
        # outer product of the masks -> pair mask -> the table row (original lookup)
        pair_mask = mask_1.unsqueeze(2) * mask_2.unsqueeze(1)          # [1, N1, N2]
        v_out = pair_mask.reshape(1, self.n1 * self.n2) @ self.values_flat
        viol = (a(mask_1 * (1.0 - mask_1)).sum(dim=1, keepdim=True)
                + a(mask_2 * (1.0 - mask_2)).sum(dim=1, keepdim=True)
                + a(sum_mask_1 - 1.0) + a(sum_mask_2 - 1.0) + a(diff_k1) + a(diff_k2))
        return torch.cat([v_out, nonce], dim=1), viol


def one_hot(df, n_max):
    m = [0.0] * n_max
    m[int(df) - 1] = 1.0
    return m
