"""C0 -- two-sample F test for the ratio of variances (the original circuit_c0.py, math
unchanged).

    s_j^2 = sum_{i < n_j} (x_ji - xbar_j)^2 / (n_j - 1)       chi_j = s_j^2 / sigma_j^2
    F = chi_1 / chi_2,        df1 = n1 - 1,   df2 = n2 - 1

Inputs : data_points_1 [1, N1] and data_points_2 [1, N2] (zero-padded), variance_in_j
         [1, 1] = sigma_j^2, data_len_j [1, 1] = n_j.
Outputs: f_stat, k_in_1 (df1), mask_1, k_in_2 (df2), mask_2, diff_data.

The runner wraps this circuit (C0Link in run_setup_pro.py), which adds the nonce, the
hashed links to C1 and C2 and one gate; this file only computes the statistic.

CHANGES FROM THE ORIGINAL FILE: capacity N1, N2 from the environment (N1_MAX, N2_MAX, set by
the runner before import; original: 51, 51); INPUT_SCALE / LOGROWS_MAP and the __main__
build block removed (the runner builds every circuit with the settings in f_test.sh);
MODEL_CLASS and OUTPUT_NAMES added.
"""
import os

import torch
from torch import nn

# fixed max lengths for the two samples (original: 51, 51)
N1 = int(os.environ.get("N1_MAX", "51"))
N2 = int(os.environ.get("N2_MAX", "51"))
T, D, nonce_len = 2, 3, 3


class FTestCircuit(nn.Module):
    
    def __init__(self):
        super().__init__()
        # keep eps as buffer (not a separate function)
        self.register_buffer("eps", torch.tensor(1e-12, dtype=torch.float32))

    def forward(self,
                data_points_1, variance_in_1, data_len_1,
                data_points_2, variance_in_2, data_len_2):

        eps = self.eps

        # =============== SAMPLE 1 ===============

        data_points_1 = data_points_1.to(torch.float32)   # [1, N1]
        variance_in_1 = variance_in_1.to(torch.float32)   # [1, 1]
        data_len_1_f  = data_len_1.to(torch.float32)      # [1, 1]
        
        idx1_f = torch.arange(N1, device=data_points_1.device,
                              dtype=torch.float32).reshape(1, N1)

        valid_mask_1   = (idx1_f < data_len_1_f).to(torch.float32)       # [1, N1]
        derived_data_1 = data_points_1 * valid_mask_1                    # [1, N1]

        n_valid_1 = valid_mask_1.sum(dim=1, keepdim=True)                # [1,1]
        df_1 = torch.clamp(n_valid_1 - 1.0, min=1.0) 
        sum_x_1   = derived_data_1.sum(dim=1, keepdim=True)              # [1,1]
        mu_hat_1  = sum_x_1 / (n_valid_1 + eps)                           # [1,1]

        xc_valid_1 = (derived_data_1 - mu_hat_1) * valid_mask_1          # [1, N1]
        sq_sum_1   = (xc_valid_1 * xc_valid_1).sum(dim=1, keepdim=True) / (df_1 + eps) # [1,1]
        
        chi2_1 = sq_sum_1 / (variance_in_1 + eps)                         # [1,1]

        # ----- int-safe clamping for sample 1 -----
        dl1_i64 = data_len_1.to(torch.int64)                              # [1,1]
        zero_i64_1 = torch.zeros_like(dl1_i64, dtype=torch.int64)
        N1_i64 = torch.as_tensor(N1, device=data_points_1.device,
                                 dtype=torch.int64).expand_as(dl1_i64)

        # clamp to [0, N1]
        dl1_0 = torch.maximum(dl1_i64, zero_i64_1)
        dl1_N = torch.minimum(dl1_0, N1_i64)

        # clamp to [0, N1-1]
        N1_minus_1 = torch.maximum(N1_i64 - 1, zero_i64_1)
        k_in_1_i   = torch.minimum(torch.maximum(dl1_N - 1, zero_i64_1), N1_minus_1)
        mask_idx_1 = torch.minimum(torch.maximum(dl1_N - 2, zero_i64_1), N1_minus_1)

        k_in_1 = k_in_1_i.to(torch.float32)                                # [1,1]

        idx1_i64 = torch.arange(N1, device=data_points_1.device,
                                dtype=torch.int64).view(1, N1)
        mask_bool_1 = (idx1_i64 == mask_idx_1)
        mask_1 = torch.where(
            mask_bool_1 > eps,
            torch.ones_like(mask_bool_1, dtype=torch.float32),
            torch.zeros_like(mask_bool_1, dtype=torch.float32)
        )

        # =============== SAMPLE 2 ===============
        data_points_2 = data_points_2.to(torch.float32)   # [1, N2]
        variance_in_2 = variance_in_2.to(torch.float32)   # [1,1]
        data_len_2_f  = data_len_2.to(torch.float32)      # [1,1]

        idx2_f = torch.arange(N2, device=data_points_2.device,
                              dtype=torch.float32).reshape(1, N2)

        valid_mask_2   = (idx2_f < data_len_2_f).to(torch.float32)       # [1, N2]
        
        derived_data_2 = data_points_2 * valid_mask_2                    # [1, N2]

        n_valid_2 = valid_mask_2.sum(dim=1, keepdim=True)                # [1,1]
        df_2 = torch.clamp(n_valid_2 - 1.0, min=1.0) 
        sum_x_2   = derived_data_2.sum(dim=1, keepdim=True)              # [1,1]
        mu_hat_2  = sum_x_2 / (n_valid_2 + eps)                           # [1,1]

        xc_valid_2 = (derived_data_2 - mu_hat_2) * valid_mask_2          # [1, N2]
        sq_sum_2   = (xc_valid_2 * xc_valid_2).sum(dim=1, keepdim=True)  # [1,1]
        sq_sum_2   = (xc_valid_2 * xc_valid_2).sum(dim=1, keepdim=True) / (df_2 + eps) # [1,1]
        
        chi2_2 = sq_sum_2 / (variance_in_2 + eps)                         # [1,1]

        # ----- int-safe clamping for sample 2 -----
        dl2_i64 = data_len_2.to(torch.int64)                              # [1,1]
        zero_i64_2 = torch.zeros_like(dl2_i64, dtype=torch.int64)
        N2_i64 = torch.as_tensor(N2, device=data_points_2.device,
                                 dtype=torch.int64).expand_as(dl2_i64)

        dl2_0 = torch.maximum(dl2_i64, zero_i64_2)
        dl2_N = torch.minimum(dl2_0, N2_i64)

        N2_minus_1 = torch.maximum(N2_i64 - 1, zero_i64_2)
        k_in_2_i   = torch.minimum(torch.maximum(dl2_N - 1, zero_i64_2), N2_minus_1)
        mask_idx_2 = torch.minimum(torch.maximum(dl2_N - 2, zero_i64_2), N2_minus_1)

        k_in_2 = k_in_2_i.to(torch.float32)

        idx2_i64 = torch.arange(N2, device=data_points_2.device,
                                dtype=torch.int64).view(1, N2)
        mask_bool_2 = (idx2_i64 == mask_idx_2)
        mask_2 = torch.where(
            mask_bool_2 > eps,
            torch.ones_like(mask_bool_2, dtype=torch.float32),
            torch.zeros_like(mask_bool_2, dtype=torch.float32)
        )
        
        diff_1 = torch.sub(derived_data_1, data_points_1)
        diff_2 = torch.sub(derived_data_2, data_points_2)
        diff_data = torch.sub(diff_1,diff_2)
        
        # =============== F STAT ===============
        # F = (S1^2 / sigma1^2) / (S2^2 / sigma2^2)
        f_stat = chi2_1 / (chi2_2 + eps)
    
        
        return (
            f_stat,                 # [1,1]
            k_in_1, mask_1,
            k_in_2, mask_2,
            diff_data
        )


OUTPUT_NAMES = ["f_stat", "k_in_1", "mask_1", "k_in_2", "mask_2", "diff_data"]
MODEL_CLASS = FTestCircuit
