"""C0 -- one-sample t test (the original circuit_c0.py, math unchanged).

    xbar = sum_{i < n} x_i / n     s^2 = sum (x_i - xbar)^2 / (n - 1)
    |t| = |xbar - mu0| / (s / sqrt(n))         df = n - 1

Inputs : data_points [1, N] (zero-padded), mu_in [1, 1] = mu0, data_len [1, 1] = n.
Outputs: t_stat (|t|), df, mask, diff_data.

The runner wraps this circuit (C0Link in run_setup_pro.py), which adds the nonce, the
hashed links to C1 and C2 and one gate; this file only computes the statistic.

CHANGES FROM THE ORIGINAL FILE: capacity N from the environment (N_MAX, set by the runner
before import; original: 100); the __main__ build block and unused imports (ezkl, json,
Path, F) removed (the runner builds every circuit with the settings in
t_test_one_sample.sh); MODEL_CLASS and OUTPUT_NAMES added.
"""
import os

import torch
from torch import nn

N = int(os.environ.get("N_MAX", "100"))
T, D, nonce_len = 1, 3, 3


class tTestCircuit(nn.Module):
    
    def __init__(self, max_len: int = N):
        super().__init__()
        self.register_buffer("eps", torch.tensor(1e-12, dtype=torch.float32))
        self.register_buffer("idx_f", torch.arange(max_len, dtype=torch.float32).view(1, max_len))
        self.max_len = max_len

    def forward(self, data_points, mu_in, data_len):
        eps = self.eps
        data_points = data_points.to(torch.float32)
        mu0 = mu_in.to(torch.float32)

        # actual N in the tensor
        N = data_points.shape[1]
        idx_f = self.idx_f[:, :N]

        # 1) mask
        data_len_f = data_len.to(torch.float32)              # [1,1]
        valid_mask = (idx_f < data_len_f).to(torch.float32)  # [1, N]
        derived_data = data_points * valid_mask              # [1, N]

        diff_data = torch.sub(derived_data,data_points)
        # 2) n, mean
        n_valid = valid_mask.sum(dim=1, keepdim=True)        # [1,1]
        sum_x   = derived_data.sum(dim=1, keepdim=True)      # [1,1]
        mu_hat  = sum_x / (n_valid + eps)                    # [1,1]

        # df = n - 1  (for Student's t)
        df = torch.clamp(n_valid - 1.0, min=1.0)             # [1,1]

        # 3) unbiased variance: s^2 = sum( (x - x̄)^2 ) / (n-1)
        xc = (derived_data - mu_hat) * valid_mask            # [1, N]
        sq_sum = (xc * xc).sum(dim=1, keepdim=True)          # [1,1]
        sample_variance = sq_sum / (df + eps)                # [1,1]  --> s^2

        # standard error: s / sqrt(n)
        s = torch.sqrt(sample_variance + eps)                # [1,1]
        se = s / torch.sqrt(n_valid + eps)                   # [1,1]

        # 4) t-statistic
        t_signed = (mu_hat - mu0) / (se + eps)               # [1,1]
        t_stat   = torch.abs(t_signed)                       # [1,1]

        # 5) original k/m index logic (unchanged)
        data_len_i64 = data_len.to(torch.int64)              # [1,1]
        zero_i64 = torch.zeros_like(data_len_i64)
        max_i64  = torch.tensor(N - 1, dtype=torch.int64).view(1, 1)

        k_idx_raw = data_len_i64 - 1
        k_idx0    = torch.maximum(k_idx_raw, zero_i64)
        k_idx     = torch.minimum(k_idx0, max_i64)

        m_idx_raw = data_len_i64 - 2
        m_idx0    = torch.maximum(m_idx_raw, zero_i64)
        m_idx     = torch.minimum(m_idx0, max_i64)

        k_in = k_idx.to(torch.float32)

        idx_i64 = torch.arange(N, dtype=torch.int64).view(1, N)
        mask_bool = (idx_i64 == m_idx)
        mask = torch.where(
            mask_bool,
            torch.ones_like(mask_bool, dtype=torch.float32),
            torch.zeros_like(mask_bool, dtype=torch.float32),
        )

        return t_stat, df, mask, diff_data


OUTPUT_NAMES = ["t_stat", "df", "mask", "diff_data"]
MODEL_CLASS = tTestCircuit
