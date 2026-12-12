"""C0 -- one-sample chi-square variance test (the original circuit_c0.py, math unchanged).

    chi2 = sum_{i < n} (x_i - xbar)^2 / sigma0^2        df = n - 1

Inputs : data_points [1, N_MAX] (zero-padded), variance_in [1, 1] = sigma0^2,
         data_len [1, 1] = n
Outputs: chi2_stat, k_in = n - 1 (= df), mask (one-hot at n - 2), diff_data

PACKAGE NOTE: the math below is the original file's. Changes: N_MAX comes from
chi2_variance.sh (the runner sets the env var before import); the build block
(__main__, INPUT_SCALE, LOGROWS_MAP, ezkl calls) moved to the runner, which wraps this
module in C0Link: it adds a nonce input and publishes (hashed) f_ref = (chi2, nonce),
k_ref = (df, nonce) and gate = sum |diff_data| + |n - round(n)| + relu(2 - n) +
relu(n - N_MAX) (must hash to hash(0)). The mask output is computed but not published:
C1 checks its own one-hot against df. MODEL_CLASS added.
"""
import os
import torch
from torch import nn
N_MAX = int(os.environ.get("N_MAX", "512"))
N, T, D, nonce_len = N_MAX, 1, 3, 3

class ChiSquareCircuit(nn.Module):

    def __init__(self):
        super().__init__()
        # Epsilon to avoid division by zero
        self.register_buffer("eps", torch.tensor(1e-12, dtype=torch.float32))

    def forward(self, data_points, variance_in, data_len):
        """
        mask: 1 at index = data_len - 2  (0-based, clamped to [0, N-1] via Min/Max)
        k_in: data_len - 1                (0-based, clamped the same way), returned as float32 [1,1]
        """
        # ----- dtypes -----
        data_points = data_points.to(torch.float32)
        Variance    = variance_in.to(torch.float32)

        # ----- shapes -----
        N = data_points.shape[1]

        # -------------------------------
        # valid region (for statistics)
        # -------------------------------
        idx_f = torch.arange(N, device=data_points.device, dtype=torch.float32).reshape(1, N)

        data_len_f = data_len.to(torch.float32)

        valid_mask   = (idx_f < data_len_f).to(torch.float32)      # [1, N]
        derived_data = data_points * valid_mask                    # [1, N]
        diff_data = torch.sub(derived_data, data_points)

        n_valid = valid_mask.sum(dim=1, keepdim=True)              # [1,1]
        sum_x   = derived_data.sum(dim=1, keepdim=True)            # [1,1]
        mu_hat  = sum_x / (n_valid + self.eps)                     # [1,1]

        xc_valid = (derived_data - mu_hat) * valid_mask            # [1, N]
        sq_sum   = (xc_valid * xc_valid).sum(dim=1, keepdim=True)  # [1,1]
        chi2_stat = (sq_sum) / (Variance + self.eps)  # [1,1]

        # here do the following task
        # Make sure everything is int64 on the right device, and avoid torch.tensor(N) copy warnings
        data_len_i64 = data_len.to(torch.int64)                               # shape e.g. [1,1]
        zero_i64 = torch.zeros_like(data_len_i64, dtype=torch.int64)          # [1,1]
        N_i64 = torch.as_tensor(N, device=data_points.device, dtype=torch.int64)
        N_i64 = N_i64.expand_as(data_len_i64)                                 # broadcast to [1,1]

        # First clamp data_len to [0, N] using Min/Max
        dl0 = torch.maximum(data_len_i64, zero_i64)                           # max(data_len, 0)
        dlN = torch.minimum(dl0, N_i64)                                       # min(..., N)

        # Indices in [0, N-1] using Min/Max again (no Clip)
        Nminus1 = torch.maximum(N_i64 - 1, zero_i64)                          # guard N=0 (degenerate)
        k_in_idx = torch.minimum(torch.maximum(dlN - 1, zero_i64), Nminus1)   # [1,1] int64
        mask_idx = torch.minimum(torch.maximum(dlN - 2, zero_i64), Nminus1)   # [1,1] int64

        # k_in as float32 [1,1]
        k_in = k_in_idx.to(torch.float32)

        # One-hot mask: [1, N], 1.0 at mask_idx
        idx_i64 = torch.arange(N, device=data_points.device, dtype=torch.int64).view(1, N)
        mask_bool = (idx_i64 == mask_idx)              # [1, N] bool, exactly one True
        mask = torch.where(mask_bool > self.eps, torch.ones_like(mask_bool), torch.zeros_like(mask_bool))

        return chi2_stat, k_in, mask, diff_data


OUTPUT_NAMES = ["chi2_stat", "k_in", "mask", "diff_data"]
MODEL_CLASS = ChiSquareCircuit
