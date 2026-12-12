"""C0 -- two-sample t test ASSUMING EQUAL variances (pooled, Student)
(the original circuit_c0_pooled.py, math unchanged).

H0: mu1 = mu2

    sp² = ((n1-1) s1² + (n2-1) s2²) / (n1+n2-2)
    t   = (x̄1 - x̄2) / (sp sqrt(1/n1 + 1/n2))
    df  = n1 + n2 - 2         lookup key k_in = df, one-hot at index df - 1

Inputs : data_points_1 [1, N1_MAX], data_len_1 [1, 1], data_points_2 [1, N2_MAX],
         data_len_2 [1, 1] (zero-padded samples and their sizes).
Outputs: t_stat (|t|), k_in (df), mask [1, N_LOOKUP], diff1, diff2.

The runner wraps this circuit (C0Link in run_setup_pro.py), which adds the nonce, the
hashed links to C1 and C2 and one gate; this file only computes the statistic.

CHANGES FROM THE ORIGINAL FILE: N1_MAX, N2_MAX and N_LOOKUP from the environment (set by
the runner before import; original: 100, 100, 200); INPUT_SCALE / LOGROWS_MAP and the
__main__ build block removed (the runner builds every circuit with the settings in
t_test_pooled.sh); MODEL_CLASS and OUTPUT_NAMES added.
"""
import os

import torch
from torch import nn

# ── circuit dimensions ────────────────────────────────────────────────────────
N1_MAX   = int(os.environ.get("N1_MAX", "100"))     # max sample size for group 1
N2_MAX   = int(os.environ.get("N2_MAX", "100"))     # max sample size for group 2
N_LOOKUP = int(os.environ.get("N_LOOKUP", "200"))   # df can reach n1+n2-2
T, D, nonce_len = 1, 3, 3


class TwoSampleTPooledCircuit(nn.Module):
    """
    Inputs:
        data_points_1  [1, N1_MAX] – padded group-1 data
        data_len_1     [1, 1]      – true length of group 1
        data_points_2  [1, N2_MAX] – padded group-2 data
        data_len_2     [1, 1]      – true length of group 2

    Outputs:
        t_stat   [1, 1]        – |t| statistic
        k_in     [1, 1]        – df = n1+n2-2  (float, for C1 key check)
        mask     [1, N_LOOKUP] – one-hot at position df-1
        diff1    [1, N1_MAX]   – consistency vector for group 1
        diff2    [1, N2_MAX]   – consistency vector for group 2
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("eps", torch.tensor(1e-6, dtype=torch.float32))

    def forward(self, data_points_1, data_len_1, data_points_2, data_len_2):
        eps = self.eps

        # ── Group 1 ──────────────────────────────────────────────────────────
        dp1   = data_points_1.to(torch.float32)
        dl1_f = data_len_1.to(torch.float32)
        N1    = dp1.shape[1]

        idx1   = torch.arange(N1, dtype=torch.float32, device=dp1.device).reshape(1, N1)
        vm1    = (idx1 < dl1_f).to(torch.float32)          # valid mask [1, N1]
        data1  = dp1 * vm1
        diff1  = torch.sub(data1, dp1)                      # consistency check

        n1     = vm1.sum(dim=1, keepdim=True)               # [1,1]
        mu1    = data1.sum(dim=1, keepdim=True) / (n1 + eps)
        xc1    = (data1 - mu1) * vm1
        ss1    = (xc1 * xc1).sum(dim=1, keepdim=True)       # Σ(x-x̄)² group 1

        # ── Group 2 ──────────────────────────────────────────────────────────
        dp2   = data_points_2.to(torch.float32)
        dl2_f = data_len_2.to(torch.float32)
        N2    = dp2.shape[1]

        idx2   = torch.arange(N2, dtype=torch.float32, device=dp2.device).reshape(1, N2)
        vm2    = (idx2 < dl2_f).to(torch.float32)
        data2  = dp2 * vm2
        diff2  = torch.sub(data2, dp2)

        n2     = vm2.sum(dim=1, keepdim=True)
        mu2    = data2.sum(dim=1, keepdim=True) / (n2 + eps)
        xc2    = (data2 - mu2) * vm2
        ss2    = (xc2 * xc2).sum(dim=1, keepdim=True)

        # ── Pooled t-statistic ────────────────────────────────────────────────
        # df = n1 + n2 - 2
        df_f = torch.clamp(n1 + n2 - 2.0, min=1.0)         # [1,1] float
        sp2  = (ss1 + ss2) / (df_f + eps)                   # pooled variance
        inv_n = 1.0 / (n1 + eps) + 1.0 / (n2 + eps)
        se   = torch.sqrt(sp2 * inv_n + eps)
        t_signed = (mu1 - mu2) / (se + eps)
        t_stat   = torch.abs(t_signed)                       # [1,1]

        # ── Lookup key and one-hot mask ───────────────────────────────────────
        # k_in = df,  mask at 0-based position df-1
        df_i64   = df_f.to(torch.int64)
        zero_i64 = torch.zeros_like(df_i64)
        N_i64    = torch.as_tensor(N_LOOKUP, dtype=torch.int64,
                                   device=dp1.device).expand_as(df_i64)
        Nm1_i64  = N_i64 - 1

        k_in_i = torch.minimum(torch.maximum(df_i64,       zero_i64), Nm1_i64)
        m_in_i = torch.minimum(torch.maximum(df_i64 - 1,  zero_i64), Nm1_i64)
        k_in   = k_in_i.to(torch.float32)                   # [1,1]

        idx_i64   = torch.arange(N_LOOKUP, dtype=torch.int64,
                                 device=dp1.device).view(1, N_LOOKUP)
        mask_bool = (idx_i64 == m_in_i)
        mask = torch.where(mask_bool,
                           torch.ones_like(mask_bool,  dtype=torch.float32),
                           torch.zeros_like(mask_bool, dtype=torch.float32))

        return t_stat, k_in, mask, diff1, diff2


OUTPUT_NAMES = ["t_stat", "k_in", "mask", "diff1", "diff2"]
MODEL_CLASS = TwoSampleTPooledCircuit
