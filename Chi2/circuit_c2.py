"""C2 -- p-value (upper, lower or two-sided) from the chi-square statistic and
Box-Cox (lambda, mu, sigma). One compiled circuit per tail (TAILS in the bash file).

Inputs (hashed):  lms_claim [1,6] = (lambda, mu, sigma, nonce[3])  == C1 a_ref
                  x_in      [1,4] = (chi2, nonce[3])                == C0 f_ref
Output (public):  p_val     [1,1]

Pipeline (same model as the original C2):
  1. x = clip(chi2, X_MIN, X_MAX)            lookups only cover [X_MIN, X_MAX]
  2. Box-Cox  y = (x^lam - 1) / lam = log(x) * g(lam log x),
              g(t) = (e^t - 1)/t = 1 + t/2 (1 + t/3 (1 + t/4 (1 + ...)))
  3. z = (y - mu) / sigma
  4. p of the tail, with e = erf(z / sqrt 2) and Phi(z) = (1 + e) / 2:
       upper  P(X >= x) = 1 - Phi(z) = (1 - e) / 2
       lower  P(X <= x) =     Phi(z) = (1 + e) / 2
       two    2 min(Phi(z), 1 - Phi(z)) = 1 - |e|          (the original C2)
     Box-Cox is increasing in x, so the upper tail of x is the upper tail of z. The
     table was fitted to the UPPER tail (p 0.499 .. 0.0001); the lower tail (chi2 below
     its median) was not fitted: see table_accuracy.csv, columns rel_err_lower_*.

CHANGES FROM THE ORIGINAL FILE: the tail argument (upper / lower added; two = the original formula);
(exp(lam log x) - 1) / lam and torch.where(|lam| < eps) are
replaced by the series form above: the same function without a division by lambda
(0/0 in fixed point if lambda is near 0); the order K is chosen at build so the
truncation error is below 1e-7 over the calibrated range of lam log x. The clamp to
1e-12 is replaced by clipping to [X_MIN, X_MAX]: chi2 > X_MAX gives p(X_MAX), flagged
by the run. x_in carries C0's nonce (hashed together with chi2). Each input may be at
another circuit's scale: the runner passes the sender's field elements unchanged and
the circuit rescales them after hashing.
"""
import math

import torch
from torch import nn

C2_INPUT_NAMES = ["lms_claim", "x_in"]
C2_OUTPUT_NAMES = ["p_val"]
TAILS = ("upper", "lower", "two")
TAIL_MEANING = {"upper": "P(X >= x) = 1 - Phi(z)", "lower": "P(X <= x) = Phi(z)",
                "two": "2 min(P(X <= x), P(X >= x)) = 1 - |erf(z / sqrt 2)|"}


def taylor_order(t_max, tol=1e-7):
    """Smallest K with sum_{n>K} t^n/(n+1)! <= tol for |t| <= t_max."""
    for K in range(2, 80):
        rem = sum(t_max ** n / math.factorial(n + 1) for n in range(K + 1, K + 60))
        if rem <= tol:
            return K
    return 80


class C2PValue(nn.Module):
    def __init__(self, f_min, f_max, taylor_order, scale=None, scale_lms=None, scale_x=None,
                 tail="two"):
        """tail: upper | lower | two (one compiled circuit each).
        scale: C2's own scale; scale_lms: scale of C1 (made lms_claim); scale_x: scale
        of C0 (made x_in). Cross-scale links: the runner passes the sender's field
        elements UNCHANGED, so the input hashes equal the senders' output hashes; the
        first operations multiply by 2^(scale - sender scale) to get the true values."""
        super().__init__()
        if tail not in TAILS:
            raise ValueError(f"tail must be one of {TAILS}, not {tail!r}")
        self.tail = tail
        sh = lambda other: 0 if scale is None or other is None else int(scale) - int(other)
        self.shift_lms, self.shift_x = sh(scale_lms), sh(scale_x)
        self.register_buffer("LMS_RESCALE", torch.tensor(2.0 ** self.shift_lms, dtype=torch.float32))
        self.register_buffer("X_RESCALE", torch.tensor(2.0 ** self.shift_x, dtype=torch.float32))
        self.K = int(taylor_order)
        self.register_buffer("FMIN", torch.tensor(float(f_min), dtype=torch.float32))
        self.register_buffer("FMAX", torch.tensor(float(f_max), dtype=torch.float32))
        self.register_buffer("SQRT2", torch.tensor(1.4142135, dtype=torch.float32))
        self.register_buffer("HALF", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("RECIP", torch.tensor([1.0 / (n + 1) for n in range(self.K + 1)],
                                                   dtype=torch.float32))

    def forward(self, lms_claim, x_in):
        """lms_claim = C1's a_ref (lambda, mu, sigma, nonce); x_in = C0's f_ref
        (chi2, nonce): chi2 travels with the private nonce so its hash cannot be found
        by trying candidate values."""
        if self.shift_lms:
            lms_claim = lms_claim * self.LMS_RESCALE   # C1's scale -> true values
        if self.shift_x:
            x_in = x_in * self.X_RESCALE               # C0's scale -> true values
        x_in = x_in[:, 0:1]                            # chi2 (the nonce is only hashed)
        lam = lms_claim[:, 0:1]
        mu = lms_claim[:, 1:2]
        sigma = lms_claim[:, 2:3]

        # (1) clip chi2 to the calibrated lookup range
        x = torch.relu(x_in - self.FMIN) + self.FMIN
        x = self.FMAX - torch.relu(self.FMAX - x)

        # (2) Box-Cox without dividing by lambda
        logx = torch.log(x)
        t = lam * logx
        h = torch.ones_like(t)
        for n in range(self.K, 0, -1):
            h = 1.0 + t * h * self.RECIP[n]
        y = logx * h

        # (3) standardise, (4) p of the tail
        z = (y - mu) / sigma
        erf = torch.special.erf(z / self.SQRT2)
        if self.tail == "upper":
            return self.HALF - self.HALF * erf         # 1 - Phi(z)
        if self.tail == "lower":
            return self.HALF + self.HALF * erf         # Phi(z)
        return 1.0 - torch.abs(erf)                    # two-sided (the original formula)


def p_float(x, lam, mu, sigma, tail, x_min=None, x_max=None):
    """The circuit's formula in float64 (no fixed point): the table's own p for one tail,
    x clipped to [x_min, x_max] as in the circuit. results.csv compares the proven p with
    it (the circuit's own error) and with scipy (table + circuit error)."""
    from scipy.special import erf
    x = float(x)
    if x_min is not None:
        x = max(x, float(x_min))
    if x_max is not None:
        x = min(x, float(x_max))
    lx = math.log(x)
    y = lx if abs(lam) < 1e-12 else math.expm1(lam * lx) / lam
    e = float(erf((y - mu) / sigma / math.sqrt(2.0)))
    return {"upper": (1.0 - e) / 2.0, "lower": (1.0 + e) / 2.0, "two": 1.0 - abs(e)}[tail]
