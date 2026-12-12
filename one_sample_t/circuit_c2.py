"""C2 -- p-value of the one-sample t test from |t| and Box-Cox (lambda, mu, sigma).

Inputs (hashed):  lms_claim [1,6] = (lambda, mu, sigma, nonce[3])  == C1 a_ref
                  x_in      [1,4] = (|t|, nonce[3])                 == C0 f_ref
Output (public):  p_val     [1,1]

Pipeline (same model as the original C2):
  1. x = clip(|t|, X_MIN, X_MAX)             lookups only cover [X_MIN, X_MAX]
  2. Box-Cox  y = (x^lam - 1) / lam = log(x) * g(lam log x),
              g(s) = (e^s - 1)/s = 1 + s/2 (1 + s/3 (1 + s/4 (1 + ...)))
  3. z = (y - mu) / sigma
  4. p (P_FORMULA):
       upper (default): p = (1 - erf(z / sqrt 2)) / 2 = 1 - Phi(z)
       lab:             p = 1 - |erf(z / sqrt 2)|     (the original C2)

Why "upper": the table describes |T|, so P(|T| > |t|), the two-sided p of the t test,
is the UPPER tail of |T|: 1 - Phi(z). The original formula 1 - |erf(z/sqrt 2)| =
2 min(Phi(z), 1 - Phi(z)) is the two-sided tail of z, which doubles it (|t| at p = 0.05
gives 0.11) and, for small |t|, gives 2 Phi(z) instead of 1 - Phi(z).

CHANGES FROM THE ORIGINAL FILE: the p formula above (lab formula kept as P_FORMULA=lab);
(exp(lam log x) - 1) / lam and torch.where(|lam| < eps) are replaced by the series form
(the same function without a division by lambda; the order K is chosen at build so the
truncation error is below 1e-7); the clamp to 1e-12 is replaced by clipping to
[X_MIN, X_MAX]: |t| > X_MAX gives p(X_MAX), flagged by the run. x_in carries C0's
nonce (hashed together with |t|). Each input may be at another circuit's scale (the
original C0 is at 16, C1 and C2 at 10): the runner passes the sender's field elements unchanged
and the circuit rescales them after hashing.
"""
import math

import torch
from torch import nn

C2_INPUT_NAMES = ["lms_claim", "x_in"]
C2_OUTPUT_NAMES = ["p_val"]


def taylor_order(t_max, tol=1e-7):
    """Smallest K with sum_{n>K} t^n/(n+1)! <= tol for |t| <= t_max."""
    for K in range(2, 80):
        rem = sum(t_max ** n / math.factorial(n + 1) for n in range(K + 1, K + 60))
        if rem <= tol:
            return K
    return 80


class C2PValue(nn.Module):
    def __init__(self, f_min, f_max, taylor_order, scale=None, scale_lms=None, scale_x=None,
                 formula="upper"):
        """scale: C2's own scale; scale_lms: scale of C1 (made lms_claim); scale_x: scale
        of C0 (made x_in). Cross-scale links: the runner passes the sender's field
        elements UNCHANGED, so the input hashes equal the senders' output hashes; the
        first operations multiply by 2^(scale - sender scale) to get the true values."""
        super().__init__()
        if formula not in ("upper", "lab"):
            raise ValueError(f"formula {formula!r}: use 'upper' or 'lab'")
        self.formula = formula
        sh = lambda other: 0 if scale is None or other is None else int(scale) - int(other)
        self.shift_lms, self.shift_x = sh(scale_lms), sh(scale_x)
        self.register_buffer("LMS_RESCALE", torch.tensor(2.0 ** self.shift_lms, dtype=torch.float32))
        self.register_buffer("X_RESCALE", torch.tensor(2.0 ** self.shift_x, dtype=torch.float32))
        self.K = int(taylor_order)
        self.register_buffer("FMIN", torch.tensor(float(f_min), dtype=torch.float32))
        self.register_buffer("FMAX", torch.tensor(float(f_max), dtype=torch.float32))
        self.register_buffer("SQRT2", torch.tensor(1.4142135, dtype=torch.float32))
        self.register_buffer("RECIP", torch.tensor([1.0 / (n + 1) for n in range(self.K + 1)],
                                                   dtype=torch.float32))

    def forward(self, lms_claim, x_in):
        """lms_claim = C1's a_ref (lambda, mu, sigma, nonce); x_in = C0's f_ref
        (|t|, nonce): |t| travels with the private nonce so its hash cannot be found
        by trying candidate values."""
        if self.shift_lms:
            lms_claim = lms_claim * self.LMS_RESCALE   # C1's scale -> true values
        if self.shift_x:
            x_in = x_in * self.X_RESCALE               # C0's scale -> true values
        x_in = x_in[:, 0:1]                            # |t| (the nonce is only hashed)
        lam = lms_claim[:, 0:1]
        mu = lms_claim[:, 1:2]
        sigma = lms_claim[:, 2:3]

        # (1) clip |t| to the calibrated lookup range
        x = torch.relu(x_in - self.FMIN) + self.FMIN
        x = self.FMAX - torch.relu(self.FMAX - x)

        # (2) Box-Cox without dividing by lambda
        logx = torch.log(x)
        t = lam * logx
        h = torch.ones_like(t)
        for n in range(self.K, 0, -1):
            h = 1.0 + t * h * self.RECIP[n]
        y = logx * h

        # (3) standardise, (4) p
        z = (y - mu) / sigma
        erf = torch.special.erf(z / self.SQRT2)
        if self.formula == "upper":
            return (1.0 - erf) * 0.5                   # 1 - Phi(z) = P(|T| > |t|)
        return 1.0 - torch.abs(erf)                    # the original formula
