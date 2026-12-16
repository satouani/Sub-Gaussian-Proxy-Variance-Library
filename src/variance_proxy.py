from scipy.optimize import root_scalar, minimize_scalar, brentq
from scipy.special import hyp1f1, betaln
from scipy.integrate import quad
from typing import Tuple, List, Dict, Any
from dataclasses import dataclass
import matplotlib.pyplot as plt
from scipy.stats import norm
from fractions import Fraction
from numbers import Integral
from mpmath import mp
import numpy as np
import warnings
import math


DEFAULT_N_POINTS = 500

def subgaussian_proxy_variance_bernoulli(p: float) -> float:
    """
    Compute the optimal sub-Gaussian  variance proxy for a Bernoulli(p) distribution.
    
    Parameters:
    ----------
    - p: float, probability of success (0 <= p <= 1)

    Returns:
    - float: The optimal variance proxy sigma_opt_squared
    """
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1].")

    # Degenerate (constant) law: the optimal proxy is zero.
    if p == 0 or p == 1:
        return 0.0

    if p == 0.5:
        sigma_opt_squared = 1/4
    else:
        # (1/2 - p) / ln((1-p)/p), written as d / (4 atanh(d)) with d = 1 - 2p
        # near p = 1/2 to avoid the cancellation between numerator and denominator.
        d = 1 - 2 * p
        if abs(d) < 0.5:
            sigma_opt_squared = d / (4 * math.atanh(d))
        else:
            sigma_opt_squared = (0.5 - p) / (math.log1p(-p) - math.log(p))

    return sigma_opt_squared



def subgaussian_proxy_variance_binomial(n: int, p: float) -> float:
    """
    Compute the optimal sub-Gaussian variance proxy  for a Binomial(n,p) distribution.
    For S = sum_{i=1}^n X_i with X_i i.i.d. Bernoulli(p),
    the optimal variance proxies add: sigma_opt^2(S) = n * sigma_opt^2(Bernoulli(p)).
    
    Parameters:
    ----------
    - p: float, probability of success (0 <= p <= 1)

    Returns:
    - float: optimal variance proxy sigma_opt_squared
    """

    if not isinstance(n, Integral) or n < 0:
        raise ValueError("n must be a non-negative integer.")

    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1].")
    
    if n==0:
        return 0
    
    return n * subgaussian_proxy_variance_bernoulli(p)


def subgaussian_proxy_variance_uniform(a: float, b: float) -> float:
    
    """
    Compute the optimal sub-Gaussian variance proxy  for Uniform(a, b).

    X ~ Uniform(a, b) has optimal proxy:
        sigma_opt² = Var(X) = (b - a)² / 12.

    Parameters:
    ----------
        a: Lower bound of the interval.
        b: Upper bound of the interval (must satisfy b > a).

    Returns:
        float: The optimal sub-Gaussian variance proxy  (equals the variance).
    """

    if a >= b:
        raise ValueError("b must be greater than a")

    width = b - a
    return (width / 12) * width

def subgaussian_proxy_variance_sum_independent_uniform(segments: tuple) -> float:
    
    """
    Parameters:
    ----------
    segments: list of tuples [(a1, b1), (a2, b2), ...] representing independent Uniform(a, b) 
              but not necessarily identically distributed
              
    Returns: 
    sub-Gaussian variance proxy of the sum
    """
    if not segments or not all(isinstance(seg, tuple) and len(seg) == 2 for seg in segments):
        raise ValueError("segments must be a non-empty list of tuples (a, b).")
    
    total_sigma2_opt = 0

    for i, (a, b) in enumerate(segments):
        if a >= b :
            raise ValueError(f"Invalid interval at position {i}: a={a}, b={b}") 
    
        sigma_opt_squared_i = subgaussian_proxy_variance_uniform(a, b)
        total_sigma2_opt += sigma_opt_squared_i
    
    return total_sigma2_opt

def subgaussian_discrete_uniform_variance_proxy(a: float, n: int) -> float:
    """
    Variance proxy  for a discrete uniform with equally spaced support:

        X ∈ {h + a*k : k = 0, 1, ..., n-1}

    The variance is independent of the offset h and equals:

        Var[X] = a^2 * (n^2 - 1) / 12

    Parameters
    ----------
    a : float
        Spacing between support points.
    n : int
        Number of support points (must be >= 2).
    
    Returns:
        - float: optimal sub-Gaussian variance proxy

    """
    if not isinstance(n, Integral) or n < 2:
        raise ValueError("n must be an integer at least 2.")
    
    # Form the product before rounding: squaring a fixed-width NumPy
    # integer can wrap even when the final variance fits in a float.
    return float(Fraction(float(a))**2 * (int(n)**2 - 1) / 12)
    

def subgaussian_proxy_variance_truncated_normal(a: float, b: float, mu: float, sigma_opt_squared: float) -> float:
    """
    Compute the optimal sub-Gaussian variance proxy for a truncated normal variable.

    Parameters:
    - a, b: float, bounds of truncation interval (a < b)
    - mu: float, mean of the original normal variable
    - sigma2: float, variance of the original normal variable (σ² > 0)

    Returns:
    - float: optimal sub-Gaussian variance proxy
    """
    if math.isnan(a) or math.isnan(b) or a >= b:
        raise ValueError("Invalid interval: require a < b")
    if not math.isfinite(mu) or not 0 < sigma_opt_squared < math.inf:
        raise ValueError("Require a finite mean and a positive finite variance.")
    if not (math.isfinite(a) and math.isfinite(b)):
        # In the unrestricted direction the centered log-MGF keeps its Gaussian quadratic tail.
        return sigma_opt_squared

    # Far in the tails, Φ(β) - Φ(α) is a difference of two numbers close to 1 and
    # loses every significant digit in floating point: work in increased precision
    # and with erfc, which is accurate in the upper tail.
    ctx = mp.clone()
    ctx.dps = 65
    sigma = ctx.sqrt(sigma_opt_squared)
    width = (ctx.mpf(b) - a) / sigma
    extent = max(1, abs((ctx.mpf(a) - mu)/sigma), abs((ctx.mpf(b) - mu)/sigma))
    # The final subtraction loses two powers of the width for a narrow interval.
    # Computing its Gaussian probability can cost one further power.
    ctx.dps += math.ceil(3 * max(0, -ctx.log10(width)) + 2 * ctx.log10(extent))
    sigma = ctx.sqrt(sigma_opt_squared)
    alpha = (ctx.mpf(a) - mu) / sigma
    beta = (ctx.mpf(b) - mu) / sigma
    if alpha + beta < 0:
        # Reflection: the proxy is unchanged under X -> -X
        alpha, beta = -beta, -alpha

    def pdf(z):
        return ctx.exp(-z * z / 2) / ctx.sqrt(2 * ctx.pi)

    denominator = (ctx.erfc(alpha / ctx.sqrt(2)) - ctx.erfc(beta / ctx.sqrt(2))) / 2   # Φ(β) - Φ(α)

    if alpha == -beta:
        z = beta
        numerator = pdf(z)
        proxy_variance = sigma_opt_squared * (1 - 2 * z * numerator / denominator)
    else:
        # In standardized units: factor = 2 / (α + β) = 2σ / (a + b - 2μ)
        factor = 2 / (alpha + beta)
        numerator = -pdf(alpha) * ctx.expm1(-(beta - alpha) * (beta + alpha) / 2)
        proxy_variance = sigma_opt_squared * (1 - factor * numerator / denominator)
    return float(proxy_variance)

def subgaussian_proxy_variance_truncated_exponential(a: float, b: float, lam: float) -> float:
    """
    Compute the optimal sub-Gaussian variance proxy for a truncated exponential variable.
    
    Parameters:
    - a: float, lower bound of truncation interval (a ≥ 0)
    - b: float, upper bound of truncation interval (b > a)  
    - lam: float, rate parameter of exponential distribution (λ > 0)
    
    Returns:
    - float: optimal sub-Gaussian variance proxy
    
    ----------
    """

    if lam <= 0:
        raise ValueError("Rate parameter λ must be positive")
    if a < 0:
        raise ValueError("Lower bound a must be non-negative")
    if a >= b:
        raise ValueError("Invalid interval: require 0 ≤ a < b")
    if b == np.inf:
        raise ValueError("Upper bound b must be finite for truncated exponential")
    
    # The proxy only depends on b - a. With x = λ(b-a)/2, the formula
    #   (b-a)(e^{λb}+e^{λa}) / (2λ(e^{λb}-e^{λa})) - 1/λ²
    # simplifies to (x/tanh(x) - 1)/λ², which avoids overflow of e^{λb}
    # and the cancellation between the two terms when λ(b-a) is small.
    ctx = mp.clone()
    ctx.dps = 40
    width = ctx.mpf(b) - a
    rate = ctx.mpf(lam)
    x = rate * width / 2

    if x < 0.002:
        # Taylor expansion of (x/tanh(x) - 1)/λ² around x = 0
        proxy_variance = width**2 * (ctx.mpf(1)/12 - x**2/180 + x**4/1890)
    else:
        proxy_variance = (x / ctx.tanh(x) - 1) / rate**2

    return float(proxy_variance)


def _bounded_quotient_max(h, variance: float, radius: float, points: int = 100,
                          xtol: float = 1e-10, maxiter: int = 200) -> Tuple[float, float]:
    """
    Compute max_λ h(λ) for h(λ) = 2 log E[exp(λ(X-μ))] / λ² (used for the
    triangular, Beta and Kumaraswamy distributions).

    Since |X - μ| <= radius, we have h(λ) <= 2 radius / |λ|, so no value of
    h outside [-2 radius / Var, 2 radius / Var] can exceed h(0) = Var[X].
    h is sampled on a geometric grid on both half-lines and every sampled
    peak is refined with a bounded scalar minimization.

    Parameters:
    ----------
    - h: callable, the function λ -> h(λ)
    - variance: float, Var[X] = h(0) (> 0)
    - radius: float, bound on |X - μ|
    - points: int, number of grid points on each half-line
    - xtol, maxiter: tolerance and iteration cap of the refinement

    Returns:
    -------
    - (sigma_opt_squared, lambda_star): the maximum of h and a maximizer.
      This is a numerical estimate: the grid does not certify that every
      interior peak has been found.
    """
    if variance <= 0 or not math.isfinite(variance):
        raise ArithmeticError("Positive variance is unresolved at working precision")
    # Improve the tail cutoff with feasible values before evaluating very large tilts.
    lower = variance
    end = 1.0 / radius
    while end < 2 * radius / lower:
        lower = max(lower, h(end), h(-end))
        end = min(2 * end, 2 * radius / lower)
    magnitudes = np.geomspace(1e-5 / radius, end, points)
    grid = np.r_[-magnitudes[::-1], 0., magnitudes]
    values = np.asarray([h(float(z)) for z in grid])
    if not np.all(np.isfinite(values)):
        raise ArithmeticError("CGF evaluation failed in the bounded search")

    i = int(values.argmax())
    best = (float(values[i]), float(grid[i]))
    # Refine every sampled local maximum of h
    for j in range(1, len(grid) - 1):
        left, center, right = values[j-1:j+2]
        if center >= max(left, right) and center > min(left, right):
            res = minimize_scalar(lambda z: -h(z), bounds=(grid[j-1], grid[j+1]), method="bounded",
                                  options={"xatol": xtol, "maxiter": maxiter})
            if res.success and -res.fun > best[0]:
                best = (-float(res.fun), float(res.x))
    return best


@dataclass
class SubGaussianTriangularProxy:
    """
    Class to compute the optimal sub-Gaussian variance proxy
    for a triangular distribution on (-a, b).
    The optimal proxy is the maximum of h(λ) = 2 log M(λ) / λ², where M is the
    centered MGF. h is sampled on both half-lines and each sampled peak is refined
    (see _bounded_quotient_max). At the optimum, Δ(σ², λ) = Δ′(σ², λ) = 0.

    Attributes:
    ----------
    - a, b: bounds of the triangular distribution (a > 0, b > 0)
    
    - interval_search_bound: absolute bound for λ and σ² search
    - n_lambda_grid: number of points to discretize λ
    - enforce_nonneg_delta: enforce Δ ≥ 0 over the entire λ interval
    - n_sigma_refine : Grid points for σ² refinement in each iteration.
    - lambda_max : Maximum |λ| value to consider (reduced from 100 for efficiency).
    - max_iter : Maximum iterations for root finding (reduced from 200).
    - lambda_threshold_taylor : Threshold for Taylor series vs. closed form MGF calculation.
    - precision : numerical tolerance for root tests and underflow protection
    
    Returns:
    -------
    candidate : Dict[str, Any]
        Information about the optimal variance proxy search:
        - sigma_opt_squared : float
            The computed optimal variance proxy (initialized after computation).
        - lambda_star : float
            The critical point λ* where the optimal proxy is achieved

    """
 
    a: float
    b: float
    n_sigma_refine: int = 40
    lambda_max: float = 100.0
    max_iter: int = 200
    interval_search_bound: float = 200.0
    n_lambda_grid: int = 4001
    lambda_threshold_taylor: float = 1e-3
    lambda_search_bound: float = 1e-3
    precision: float = 1e-10
    max_passes: int = 4
    enforce_nonneg_delta: bool = True

    def __post_init__(self) -> None:
        if self.a <= 0 or self.b <= 0:
            raise ValueError("Parameters a and b must be positive.")
        self._ctx = mp.clone()
        self._ctx.dps = 50
        self.variance = (self.a**2 + self.a*self.b + self.b**2) / 18.0
        self.upper = ((self.a + self.b) ** 2) / 4.0
        # cap for exponent to avoid overflow
        self.lambda_exponent_cap = float(np.log(np.finfo(float).max))
        c1 = (self.a + 2 * self.b) / 3.0
        c2 = (self.b + 2 * self.a) / 3.0
        c3 = abs(self.a - self.b) / 3.0
        max_c = max(abs(c1), abs(c2), abs(c3))
        # Safe λ bound: ensure |λ|max * max_c <= log(max_float)
        if max_c > 0:
            lam_safe = self.lambda_exponent_cap / max_c
        else:
            lam_safe = self.lambda_exponent_cap
            
        self.interval_search_bound = min(self.interval_search_bound, lam_safe)
        self.lambda_max = min(self.lambda_max, lam_safe)

    # Internal helper functions
    def _exponential_term(self, sigma2: float, lam: float) -> float:
        x = 0.5 * lam * lam * sigma2
        if x > self.lambda_exponent_cap:
            return float('inf')
        if x < -self.lambda_exponent_cap:
            return 0.0
        return math.exp(x)

    def _central_moments(self) -> Tuple[float, float, float]:
        a, b = self.a, self.b
        mu2 = self.variance
        mu3 = (b - a) * (2 * a + b) * (2 * b + a) / 270.0
        mu4 = (a * a + a * b + b * b) ** 2 / 135.0
        return mu2, mu3, mu4

    def _mgf_centered_series(self, lam: float) -> Tuple[float, float]:
        mu2, mu3, mu4 = self._central_moments()
        l2 = lam * lam
        M = 1.0 + 0.5 * mu2 * l2 + (mu3 * lam * l2) / 6.0 + (mu4 * l2 * l2) / 24.0
        M1 = mu2 * lam + 0.5 * mu3 * l2 + (mu4 / 6.0) * lam * l2
        return M, M1

    def _mgf_centred_closed(self, lam: float) -> Tuple[float, float]:
        # coefficients c1, c2, c3 following the closed form derivation
        c1 = (self.a + 2 * self.b) / 3.0
        c2 = -(self.b + 2 * self.a) / 3.0
        c3 = (self.a - self.b) / 3.0
        e1 = lam * c1
        e2 = lam * c2
        e3 = lam * c3
        m = max(e1, e2, e3)
        # compute exponentials of shifted exponents; safe values in [0,1]
        E1 = math.exp(e1 - m)
        E2 = math.exp(e2 - m)
        E3 = math.exp(e3 - m)
        # base combination B and B1 multiplied by exp(m)
        denom = self.a * self.b * (self.a + self.b)
        lam2 = lam * lam
        if m > self.lambda_exponent_cap:
            return float('inf'), float('inf')
        B = (self.a * E1 + self.b * E2 - (self.a + self.b) * E3) * math.exp(m)
        B1 = (self.a * c1 * E1 + self.b * c2 * E2 - (self.a + self.b) * c3 * E3) * math.exp(m)
        M = (2.0 / denom) * (B / lam2)
        dM = (2.0 / denom) * (B1 / lam2 - 2.0 * B / (lam2 * lam))
        return M, dM

    def _tilted_moments(self, lam):
        # Conditional on the side of its mode, the distance from zero
        # is the corresponding side length times a Beta(1,2) variable.
        ctx = self._ctx
        a, b, z = ctx.mpf(self.a), ctx.mpf(self.b), ctx.mpf(lam)
        mu = (b - a) / 3
        left = a * ctx.hyp1f1(1, 3, -a*z)
        right = b * ctx.hyp1f1(1, 3, b*z)
        scale = ctx.exp(-z*mu) / (a + b)
        mgf = scale * (left + right)
        raw_derivative = (b*b*ctx.hyp1f1(2, 4, b*z) - a*a*ctx.hyp1f1(2, 4, -a*z)) / 3
        return mgf, scale*raw_derivative - mu*mgf

    def _mgf_and_derivative(self, lam: float) -> Tuple[float, float]:
        mgf, derivative = self._tilted_moments(lam)
        return float(mgf), float(derivative)

    def _delta(self, sigma2: float, lam: float) -> float:
        mgf, _ = self._mgf_and_derivative(lam)
        exp_term = self._exponential_term(sigma2, lam)
        return exp_term - mgf

    def _delta_prime(self, sigma2: float, lam: float) -> float:
        _, dM = self._mgf_and_derivative(lam)
        dE = lam * sigma2 * self._exponential_term(sigma2, lam)
        return dE - dM

    def _h(self, lam: float) -> float:
        """h(λ) = 2 log M(λ) / λ², extended by continuity with h(0) = Var[X]."""
        if lam == 0:
            return self.variance
        # Series in the dimensionless tilt preserves accuracy at zero.
        magnitude = abs(lam) * max(self.a, self.b)
        if magnitude < 1e-4:
            variance, k3, m4 = self._central_moments()
            return variance + lam * (k3/3 + lam*(m4 - 3*variance**2)/12)
        mgf, _ = self._tilted_moments(lam)
        return float(2 * self._ctx.log(mgf) / self._ctx.mpf(lam)**2)

    def subgaussian_optimal_variance_proxy(self) -> Dict[str, Any]:
        if self.a == self.b:
            return {
                "sigma_opt_squared": self.variance,
                "lambda_opt": 0.0,
                "ok": True,
                "checks": {"delta": 0.0, "delta_prime": 0.0},
                "note": "symmetric distribution → σ²=V[X], λ=0",
            }
        # σ²_opt = max_λ h(λ). The search radius is the largest deviation |X - μ|.
        radius = max(2 * self.a + self.b, self.a + 2 * self.b) / 3.0
        sigma_opt_squared, lam = _bounded_quotient_max(
            self._h, self.variance, radius,
            points=max(8, self.n_lambda_grid // 2), xtol=self.precision, maxiter=self.max_iter)
        return {
            "sigma_opt_squared": sigma_opt_squared,
            "lambda_opt": lam,
            "ok": True,
            "checks": {
                "delta": abs(self._delta(sigma_opt_squared, lam)),
                "delta_prime": abs(self._delta_prime(sigma_opt_squared, lam)),
            },
        }

    def plot_objective_function(self, sigma2=None, lam=None, window=2.0, n_points=500) -> None:
        if sigma2 is None or lam is None:
            result = self.subgaussian_optimal_variance_proxy()
            sigma2 = result.get("sigma_opt_squared")
            lam = result.get("lambda_opt")
            if sigma2 is None or lam is None:
                raise ValueError("Could not determine optimal sigma2 and lambda for plotting.")
        lam_range = np.linspace(lam - window, lam + window, n_points)
        delta_vals = np.array([self._delta(sigma2, l) for l in lam_range])
        delta_prime_vals = np.array([self._delta_prime(sigma2, l) for l in lam_range])
        plt.figure(figsize=(10, 6))
        plt.plot(lam_range, delta_vals, label=r"$\Delta(\sigma^2, \lambda)$", color="blue")
        plt.plot(lam_range, delta_prime_vals, label=r"$d\Delta/d\lambda$", color="orange")
        plt.axvline(lam, color="red", linestyle="--", label=rf"$\lambda^* = {lam:.4f}$")
        plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        plt.title(rf"Delta and its derivative at $\sigma^2={sigma2:.6f}$")
        plt.xlabel(r"$\lambda$")
        plt.ylabel(r"Value")
        plt.legend()
        plt.grid(True)
        plt.show()


def _probability(value) -> Fraction:
    """
    Read a probability as an exact fraction. Floats are read through their printed
    decimal value (0.1 -> 1/10), so that regime boundaries are decided exactly.
    """
    return Fraction(str(value))


def _three_mass_solution(p1: Fraction, p2: Fraction, scale: float, tol: float) -> Tuple[float, float]:
    """
    Optimal variance proxy of the 3-mass law on {-scale, 0, scale} with masses
    (p1, 1-p1-p2, p2), following Theorems 3.1, 3.2 and 3.3 of the paper.

    Notation (with p1 <= p2 after reflection, Y = X / scale):
        t = ln(p2/p1)/2,   c = p3 / (2 sqrt(p1 p2)),   b = arcosh(c - 2/c),
        L = 2(p2 - p1)/ln(p2/p1)   (closed form, attained at λ = -2t),
        d = positive zero of D(x) = x f'(x) - 2(f(x) - f(0)),  f(x) = ln(c + cosh x).

    Cases:
    - p3 <= 4 sqrt(p1 p2)  (Theorem 3.2): sigma_opt^2 = L.
    - p3 >  4 sqrt(p1 p2)  (Theorem 3.3):
        * t < b      : unique root of F in (b - t, ∞), positive tilt;
        * t = b      : sigma_opt^2 = Var[Y], tilt 0;
        * b < t < d  : unique root of F in (-t, b - t), negative tilt;
        * t >= d     : sigma_opt^2 = L.
    The root is found by bisection in increased precision (mpmath).

    Returns:
    -------
    - (sigma_opt_squared, lambda_star) for X: the proxy and one maximizing tilt.
    """
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")
    ctx = mp.clone()
    left, right = sorted((p1, p2))
    middle = 1 - left - right
    orientation = 1 if p2 >= p1 else -1   # reflection when p1 > p2

    # Decimal guard digits also cover cancellation when a root approaches zero.
    bits = max(v.denominator.bit_length() for v in (left, right, middle))
    ctx.dps = 60 + math.ceil(6 * bits * math.log10(2))

    # Near the strict curve, the nonzero root approaches zero and its
    # stationarity residual is fourth order in the distance from that curve.
    skew_factor = 1 - 3*(left+right) + 2*(right-left)**2
    if skew_factor:
        lost_bits = skew_factor.denominator.bit_length() - abs(skew_factor.numerator).bit_length()
        ctx.dps = max(ctx.dps, 65 + math.ceil(4 * max(0, lost_bits) * math.log10(2)))

    def number(q):
        return ctx.mpf(q.numerator) / q.denominator

    def scaled(v, tilt):
        # Back to X: proxy multiplied by scale², tilt divided by scale (and reflected)
        a = ctx.mpf(scale)
        value, location = float(a*a*v), float(orientation*tilt/a)
        if not math.isfinite(value) or not math.isfinite(location) or (v and not value) or (tilt and not location):
            raise OverflowError("Result is outside the nonzero finite float range.")
        return value, location

    l, r, m = map(number, (left, right, middle))
    mu = r - l
    variance = number(middle*(left+right) + 4*left*right)

    # Vanishing outer mass: Bernoulli law on two adjacent points (Kearns-Saul)
    if left == 0:
        if right in (0, 1):
            return scaled(0, 0)
        if 2*right == 1:
            return scaled(variance, 0)
        z = 2*ctx.log(m/r)
        return scaled((1-2*r)/z, z)

    # Regime p3 <= 4 sqrt(p1 p2) (Theorem 3.2)
    t = ctx.log(r/l)/2
    if middle**2 <= 16*left*right:
        return scaled(mu/t, -2*t) if t else scaled(variance, 0)

    # Regime p3 > 4 sqrt(p1 p2) (Theorem 3.3)
    c = m/(2*ctx.sqrt(l*r))
    b = ctx.acosh(c-2/c)
    if t:
        # The third central moment vanishes exactly at t = b
        if skew_factor == 0:
            return scaled(variance, 0)
        if skew_factor < 0:
            # t > b: the closed form L is optimal iff t >= d, i.e. D(t) <= 0
            boundary_test = t*mu + 2*ctx.log(m+2*ctx.sqrt(l*r))
            if boundary_test <= 0:
                return scaled(mu/t, -2*t)

    direction = 1 if t < b else -1   # positive root if t < b, negative root if b < t < d

    def objective(distance):
        z = direction*distance
        x = t+z
        fprime = ctx.sinh(x)/(c+ctx.cosh(x))
        log_ratio = ctx.log((c+ctx.cosh(x))/(c+ctx.cosh(t)))
        return z*(fprime+mu)-2*log_ratio

    # H is positive up to the curvature peak and crosses once thereafter
    # on this interval. Geometric growth avoids a fixed tilt cutoff.
    lo = abs(b-t)
    hi = 2*lo
    if direction < 0:
        hi = min(hi, t)
    while objective(hi) > 0:
        lo = hi
        hi = 2*hi if direction > 0 else min(2*hi, t)
        if hi == lo:
            raise ArithmeticError("Unresolved endpoint sign in the negative-root bracket.")

    # Bisection
    rtol = max(4*ctx.eps, min(tol, 2e-15))
    while hi-lo > rtol*hi:
        mid = (lo+hi)/2
        if objective(mid) > 0:
            lo = mid
        else:
            hi = mid
    z = direction*(lo+hi)/2
    ratio = (c+ctx.cosh(t+z))/(c+ctx.cosh(t))
    return scaled(2*(ctx.log(ratio)-z*mu)/z**2, z)


class SubGaussian3MassSymmetricProxy:

    """
    Class for computing the optimal sub-Gaussian variance proxy for 
    symmetric 3-mass discrete distributions on {-a, 0, +a}
    with probabilities: p at -a, 1-2p at 0, p at +a.

    Attributes:
    ----------
    p : float
        The probability parameter (must satisfy 0 <= p <= 1/2).
        p = 0 is the constant law and p = 1/2 the Rademacher law.
    a : float
        The scaling parameter for the support points.

    Returns:
    -------
    sigma_opt_squared : float
        The computed optimal variance proxy (initialized after computation).
    lambda_star : float
        The critical point λ* where the optimal proxy is achieved,
        as a tilt for X (i.e. divided by a). It is 0 when X is strictly sub-Gaussian.

    """

    def __init__(self, p: float, a: float = 1):
        self._p = _probability(p)
        if not 0 <= self._p <= Fraction(1, 2):
            raise ValueError("p must be in [0, 0.5]")
        self.a = float(a)
        if not (math.isfinite(self.a) and self.a > 0):
            raise ValueError("a must be positive and finite.")
        self.p = float(self._p)
        self.sigma_opt_squared = None
        self.lambda_star = None
        self.lower_bound = float(2*self._p)
        self.variance = float(2*self._p * Fraction.from_float(self.a)**2)
        if 0 < self._p < Fraction(1, 6):
            pp = self._p
            arg = (1-4*pp-4*pp**2) / (2*pp*(1-2*pp))
            ctx = mp.clone()
            ctx.dps = 20 + math.ceil(pp.denominator.bit_length()*math.log10(2))
            self.lambda_0 = float(ctx.acosh(ctx.mpf(arg.numerator)/arg.denominator))
            self.upper_bound = float((1-2*pp)**2/(4*(1-4*pp)))
        else:
            self.lambda_0 = 0.0
            self.upper_bound = self.lower_bound

    def _equation(self, lambda_c):
        term = 2 * self.p * np.cosh(lambda_c) + 1 - 2 * self.p
        equation = self.p * lambda_c * np.sinh(lambda_c) - term * np.log(term)
        return equation

    def _log_terms(self, lambda_c):
        """
        Return (p sinh λ / T, log T) with T = 1 - 2p + 2p cosh λ, computed in log space
        so that nothing overflows when λ is large (λ* ≈ 2 log(1/p) as p → 0).
        """
        log_cosh = lambda_c + math.log1p(math.exp(-2 * lambda_c)) - math.log(2)
        log_sinh = lambda_c + math.log(-math.expm1(-2 * lambda_c)) - math.log(2)
        log_T = np.logaddexp(math.log1p(-2 * self.p), math.log(2 * self.p) + log_cosh)
        return math.exp(math.log(self.p) + log_sinh - log_T), log_T

    def _scaled_equation(self, lambda_c):
        """_equation divided by T > 0: same roots and signs, but no overflow."""
        ratio, log_T = self._log_terms(lambda_c)
        return lambda_c * ratio - log_T

    def subgaussian_optimal_variance_proxy(self, tol=1e-12):
        self.sigma_opt_squared, self.lambda_star = _three_mass_solution(
            self._p, self._p, self.a, tol)
        return self.sigma_opt_squared, self.lambda_star

    def plot_objective_function(self):
        if self._p == 0 or self._p >= Fraction(1,6):
            print("There is a closed form solution for p >= 1/6, no need to plot.")
            return
        
        if self.lambda_star is None or not np.isfinite(self.lambda_star):
            print("Cannot plot: lambda_star is not computed or invalid.")
            return
            
        lam_y = self.lambda_star * self.a
        lambdas = np.linspace(lam_y - 1, lam_y + 1, DEFAULT_N_POINTS)
        equations = [self._equation(lam) for lam in lambdas]

        plt.figure(figsize=(8, 5))
        plt.plot(lambdas, equations, label=f"p = ({self.p}), a = 1")
        plt.axhline(0, color='gray', lw=0.5, ls='--')

        if np.isfinite(self.lambda_star):
            plt.axvline(lam_y, color="red", ls="--", lw=0.8)
        plt.plot(lam_y, 0, 'ro', label=fr"$\lambda_c^* = {lam_y:.4f}$")

        plt.title(
            r"$p \, \lambda_c \sinh(\lambda_c) - (1 - 2p + 2p \cosh(\lambda_c))$" + "\n" +
            r"$\times \ln(1 - 2p + 2p \cosh(\lambda_c)) = 0$"
        )
        plt.xlabel(r"$\lambda_c$")
        plt.ylabel(r"$F(\lambda_c)$")
        plt.legend(loc="lower left")
        plt.grid()
        plt.show()

class SubGaussian3MassAsymmetricProxy:
    """
    Class for computing the optimal sub-Gaussian variance proxy for asymmetric 3-mass distribution on {-a, 0, +a}
    with probabilities: p1 at -a, p3=1-p1-p2 at 0, p2 at +a.
    
    Attributes:
    ----------
    p1 : float
        The probability parameter corresponding to -a (0 <= p1 <= 1).
    p2 : float
        The probability parameter corresponding to +a (0 <= p2 <= 1, p1 + p2 <= 1).
        Both orderings p1 <= p2 and p1 > p2 are accepted (the latter by reflection).
        Exact fractions (e.g. Fraction(1, 6)) are accepted; floats are read
        through their printed decimal value.

    a : float
        The scaling parameter for the support points.

    Returns:
    -------
    sigma_opt_squared : float
        The computed optimal variance proxy of X (initialized after computation).
    lambda_star : float
        The critical point λ* where the optimal proxy is achieved, as a tilt
        for X (i.e. divided by a). It may be negative.
   
    """


    def __init__(self, p1: float, p2: float, a: float):
        # Exact rational masses: regime boundaries (e.g. p3 = 4 sqrt(p1 p2)) are decided exactly
        self._p1, self._p2 = _probability(p1), _probability(p2)
        p3 = 1 - self._p1 - self._p2
        if min(self._p1, self._p2, p3) < 0:
            raise ValueError("p1, p2 must be nonnegative with p1 + p2 <= 1.")
        self.p1 = float(self._p1)
        self.p2 = float(self._p2)
        self.p3 = float(p3)
        self.a = float(a)
        if not (math.isfinite(self.a) and self.a > 0):
            raise ValueError("a must be positive and finite.")

        self.variance = float(Fraction.from_float(self.a)**2 * (p3*(self._p1+self._p2) + 4*self._p1*self._p2))
        self.sigma_opt_squared = None
        self.lambda_star = None


    def _logu0_and_r(self, lam: float):
        """
        Return numerically stable (log_u0, r=u1/u0) for λ != 0.
        Where:
            u0(λ) = p1 exp(-λ) + p2 exp(λ) + p3
            u1(λ) = -p1 exp(-λ) + p2 exp(λ)
            r     = u1/u0 = -w1 + w2 where w_i are stable weights in [0,1].
        """
        
        if lam == 0.0:
            return np.nan, np.nan

        t1 = np.log(self.p1) - lam
        t2 = np.log(self.p2) + lam
        t3 = np.log(self.p3)
        m = max(t1, t2, t3)
        s = np.exp(t1 - m) + np.exp(t2 - m) + np.exp(t3 - m) 
        log_u0 = m + np.log(s)
        w1 = np.exp(t1 - log_u0)  # p1 e^{-λ} / u0
        w2 = np.exp(t2 - log_u0)  # p2 e^{λ} / u0
        r = -w1 + w2
        return log_u0, r


    def _equation(self, lam: float) -> float:
        """
        G(λ) = λ * (u1/u0) - 2 * log(u0) + λ * (p2 - p1).
        Note: F(λ) = u0 * G(λ) and u0>0,  solving G(λ)=0 is equivalent and stable.
        """
        log_u0, r = self._logu0_and_r(lam)
        if not np.isfinite(log_u0) or not np.isfinite(r):
            return np.nan
        return lam * r - 2.0 * log_u0 + lam * (self.p2 - self.p1)


    def subgaussian_optimal_variance_proxy(self, tol: float = 1e-12) -> Tuple[float, float]:
        """
        Return (sigma_opt_squared, lambda_star) for X, following Section 3:
        - Regime p3 <= 4*sqrt(p1*p2) (Theorem 3.2): closed form
              sigma_opt^2 = 2(p2 - p1) / ln(p2 / p1),  attained at λ = ln(p1 / p2).
        - Regime p3 > 4*sqrt(p1*p2) (Theorem 3.3): unique root of F, positive if t < b,
          negative if b < t < d; when t >= d the closed form above is optimal.
        See _three_mass_solution for the details.
        """
        self.sigma_opt_squared, self.lambda_star = _three_mass_solution(
            self._p1, self._p2, self.a, tol)
        return self.sigma_opt_squared, self.lambda_star


    def plot_objective_function(self, n_points: int = 50000):
        if self.p3 <= 4.0 * np.sqrt(self.p1 * self.p2):
            print(f"There is a closed form for (p1, p2) = ({self.p1}, {self.p2}), no plot to display.")
            return  
        
        if self.lambda_star is None or not np.isfinite(self.lambda_star):
            print("Cannot plot: lambda_star is not computed or invalid.")
            return
            
        lam_y = self.lambda_star * self.a  # tilt of Y = X / a
        lambdas = np.linspace(lam_y - 1, lam_y + 1 , n_points)
        equations = [self._equation(lam) for lam in lambdas]

        plt.figure(figsize=(8, 5))
        plt.plot(lambdas, equations, label=f"(p1, p2) = ({self.p1}, {self.p2}), a = 1")
        plt.axhline(0, color='gray', lw=0.5, ls='--')

        if np.isfinite(lam_y):
            plt.axvline(lam_y, color="red", ls="--", lw=0.8)
        plt.plot(lam_y, 0, 'ro', label=fr"$\lambda^* = {lam_y:.4f}$")

        title = r"$F(\lambda) := \lambda u_1(\lambda) - 2u_0(\lambda) \ln u_0(\lambda) + \lambda u_0(\lambda)(p_2 - p_1) = 0$"
        plt.title(title)
        plt.xlabel(r"$\lambda$")
        plt.ylabel(r"$F(\lambda)$")
        plt.legend(loc="lower left")
        plt.grid()
        plt.show()

class SubGaussianBetaProxy:

    """
    Class for computing the optimal sub-Gaussian variance proxy for 
    Beta distributions 

    Attributes:
    ----------
    alpha : float
        The first shape parameter (must satisfy  alpha > 0).
    beta : float
        The second shape parameter (must satisfy beta > 0).

    Returns:
    -------
    sigma_opt_squared : float
        The computed optimal variance proxy (initialized after computation).
    lambda_star : float
        The optimal λ maximizing h(λ).
        
    """
    
    def __init__(self, alpha: float, beta: float):
        if alpha <= 0 or beta <= 0:
            raise ValueError("Parameters must be positive")
        self.alpha = alpha
        self.beta = beta 
        self.variance = (self.alpha * self.beta) / ((self.alpha + self.beta) ** 2 * (self.alpha + self.beta + 1))
        self._ctx = mp.clone()
        self._ctx.dps = 55
        self.mu = self.alpha / (self.alpha + self.beta)
        self.sigma_opt_squared = None
        self.lambda_star = None

    def h_beta(self, lam: float) -> float:
        """Compute h(λ) with safe fallback."""
        if abs(lam) < 1e-14:
            return self.variance

        # Kummer's transformation reflects negative tilts to a positive argument.
        a, b = (self.alpha, self.beta) if lam > 0 else (self.beta, self.alpha)
        z = abs(lam)
        if z > 1:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                value = hyp1f1(a, a+b, z)
            if value > 0 and math.isfinite(value):
                log_mgf = math.log(value) - z*a/(a+b)
                if log_mgf > 1e-7 * max(1.0, z):
                    return 2 * log_mgf / z**2
        ctx = self._ctx
        a, b, z = ctx.mpf(a), ctx.mpf(b), ctx.mpf(z)
        return float(2 * (ctx.log(ctx.hyp1f1(a, a+b, z)) - z*a/(a+b)) / z**2)


    def plot_objective_function(self, n_points: int = 50000):
        """
        Plot h(λ) = 2/λ² * log E[exp(λ(X-μ))] and its maximum.
        """
        # Ensure we have computed the optimal values
        opt_val, lam_star = self.subgaussian_optimal_variance_proxy()
        
        if not np.isfinite(lam_star):
            print("Cannot plot: lambda_star is not finite.")
            return

        lam_vals = np.linspace(lam_star - 1, lam_star + 1, n_points)
        h_vals = [self.h_beta(l) for l in lam_vals]

        plt.figure(figsize=(8, 5))
        plt.plot(lam_vals, h_vals, label="h(λ)")
        plt.axvline(lam_star, color="gray", ls="--", label=f"λ*={lam_star:.2f}")
        if np.isfinite(lam_star):
            label_template = r"$\max_{{\lambda}} h={:.4f} \ at \ \lambda^*={:.2f}$"
            plt.scatter([lam_star], [opt_val], color="red", zorder=5,
            label=label_template.format(opt_val, lam_star))
        plt.xlabel("λ")
        plt.ylabel("h(λ)")
        plt.title(f"h(λ) for Beta(α={self.alpha}, β={self.beta})")
        plt.legend(loc="lower left")
        plt.grid(True)
        plt.show()    
            
    def subgaussian_optimal_variance_proxy(self):
        """
        Adaptive bound search for σ²_opt = max_λ h(λ) where
        h(λ) = 2/λ² * log( E[exp(λ(X-μ))] ) with X ~ Beta(alpha, beta).

        Returns
        -------
        sigma_opt_squared : float
            Optimale value of  h(λ) (variance proxy).
        lambda_star : float
            λ maximising h(λ).
        """
        # Symmetric case  : optimum at λ = 0
        if self.alpha == self.beta:
            self.sigma_opt_squared = self.variance
            self.lambda_star = 0.0
            return self.sigma_opt_squared, self.lambda_star

        # The maximizer can lie far beyond |λ| = 100 when the law is concentrated
        # (large α + β). _bounded_quotient_max adapts its search interval to
        # 2·radius/Var, outside of which h cannot exceed h(0) = Var[X].
        radius = max(self.mu, 1 - self.mu)   # bound on |X - μ| for X in [0, 1]
        self.sigma_opt_squared, self.lambda_star = _bounded_quotient_max(
            self.h_beta, self.variance, radius)

        return self.sigma_opt_squared, self.lambda_star


class SubGaussianKumaraswamyProxy:

    """
    Class for computing the optimal sub-Gaussian variance proxy for 
    Kumaraswamy distributions 

    Attributes:
    ----------
    alpha : float
        The first shape parameter (must satisfy  alpha > 0).
    beta : float
        The second shape parameter (must satisfy beta > 0).

    Returns:
    -------
    sigma_opt_squared : float
        The computed optimal variance proxy (initialized after computation).
        
    lambda_star : float
        The optimal λ maximizing h(λ).
    
    """

    def __init__(self, alpha: float, beta: float):
        if alpha <= 0 or beta <= 0:
            raise ValueError("Parameters must be positive")
        self.alpha = float(alpha)
        self.beta = float(beta)

        if self.alpha == 1 or self.beta == 1:
            self._beta_law = SubGaussianBetaProxy(self.alpha, self.beta)
        # E[X^r] = beta * B(1 + r/alpha, beta)
        self.mu = self._EX_pow_r(1.0)
        ex2 = self._EX_pow_r(2.0)
        self.var = ex2 - self.mu**2

        self.sigma_opt_squared = None
        self.lambda_star = None

        # Third and fourth cumulants, for the expansion of h(λ) near λ = 0
        self._k3 = self._EX_pow_r(3.0) - 3 * self.mu * ex2 + 2 * self.mu**3
        self._k4 = (self._EX_pow_r(4.0) - 4 * self.mu * self._EX_pow_r(3.0) + 6 * self.mu**2 * ex2
                    - 3 * self.mu**4 - 3 * self.var**2)

    def _EX_pow_r(self, r: float) -> float:
        # E[X^r] = beta * B(1 + r/alpha, beta)  (stable via logs)
        return np.exp(np.log(self.beta) + betaln(1.0 + r / self.alpha, self.beta))

    
    
    def _quantile(self, u: float) -> float:
        """Quantile function of Kumaraswamy(α, β): F^{-1}(u) = (1 - (1-u)^{1/β})^{1/α}."""
        # quad may place nodes that round to the endpoints when it subdivides near u = 1
        if u >= 1:
            return 1.0
        if u <= 0:
            return 0.0
        return (-math.expm1(math.log1p(-u) / self.beta)) ** (1 / self.alpha)

    def h_kumar(self, lam: float) -> float:
        """
        Compute h(λ) = 2/λ² * log E[exp(λ(X-μ))] through the quantile integral
        E[g(X)] = ∫_0^1 g(F^{-1}(u)) du.
        (The power series of E[exp(λX)] alternates for λ < 0 and loses all
        precision beyond |λ| ≈ 30 in floating point.)
        """
        # The two one-parameter subfamilies have an exact Beta representation.
        if self.alpha == 1 or self.beta == 1:
            return self._beta_law.h_beta(lam)
        # Near 0: h(λ) = Var + κ3 λ/3 + κ4 λ²/12 + O(λ³)
        if abs(lam) < 1e-4:
            return self.var + self._k3 * lam / 3 + self._k4 * lam**2 / 12

        if abs(lam) <= 1:
            # E exp(w) = 1 + E[exp(w) - 1 - w] for the centered variable w = λ(X-μ),
            # which avoids the cancellation in log E exp(w) for small λ.
            def remainder(u):
                w = lam * (self._quantile(u) - self.mu)
                return (math.expm1(w) - w) / lam**2
            val = quad(remainder, 0, 1, epsabs=1e-13, limit=200)[0]
            return 2 * math.log1p(val * lam**2) / lam**2

        # Large |λ|: the tilted law concentrates near an endpoint, where the quantile
        # parametrisation loses all resolution (1 - u ≈ (1 - x)^β), so we integrate
        # the density in log-scale variables instead.
        return 2 * self._log_centered_mgf(lam) / lam**2

    def _log_centered_mgf(self, lam: float) -> float:
        """
        log E[exp(λ(X-μ))] computed in log space, with no overflow or underflow.
        The integral is split at x = 1/2 and written with s = -log x on the left half
        and t = -log(1-x) on the right half: in these variables the tilted density
        keeps a peak of width O(1/√α) or O(1/√β), and its maximum is factored out.
        """
        a, b, mu = self.alpha, self.beta, self.mu
        log_ab = math.log(a) + math.log(b)

        def g_left(s):   # x = e^{-s}, f(x) dx = αβ x^α (1-x^α)^{β-1} ds
            return log_ab - a * s + (b - 1) * math.log(-math.expm1(-a * s)) + lam * (math.exp(-s) - mu)

        def g_right(t):  # x = 1 - e^{-t}, f(x) dx = αβ x^{α-1} (1-x^α)^{β-1} e^{-t} dt
            log_x = math.log1p(-math.exp(-t))
            # log(1 - x^α) = log α - t + O(e^{-t}) once t is large
            one_minus = -math.expm1(a * log_x)
            log_1mxa = math.log(one_minus) if one_minus > 0 else math.log(a) - t
            return log_ab + (a - 1) * log_x + (b - 1) * log_1mxa - t + lam * (-math.expm1(-t) - mu)

        logs = []
        for g, rate in ((g_left, a), (g_right, b)):
            # the peak lies before `hi` (tilt pull ~ log|λ|, shape terms ~ |log α|+|log β|)
            hi = math.log(2) + math.log1p(abs(lam) / rate) + (abs(math.log(a)) + abs(math.log(b)) + 10) / rate
            grid = np.linspace(math.log(2), hi, 400)
            values = [g(z) for z in grid]
            k = int(np.argmax(values))
            g_max = values[k]
            peak = [grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]]
            body = quad(lambda z: math.exp(g(z) - g_max), grid[0], hi, points=peak,
                        epsabs=0, epsrel=1e-13, limit=500)[0]
            tail = quad(lambda z: math.exp(g(z) - g_max), hi, np.inf, epsabs=0, epsrel=1e-13, limit=200)[0]
            if body + tail > 0:
                logs.append(g_max + math.log(body + tail))
        if not logs:
            raise ArithmeticError("Tilted density integral was unresolved.")

        top = max(logs)
        return top + math.log(sum(math.exp(v - top) for v in logs))

    def subgaussian_optimal_variance_proxy(self):
        """
        Adaptive search for σ²_opt = max_λ h(λ) with X ~ Kumaraswamy(α, β).
        Returns (sigma_opt_squared, lambda_star).
        """

        if self.alpha == 1 and self.beta == 1:
            self.sigma_opt_squared = self.var
            self.lambda_star = 0.0
            return self.sigma_opt_squared, self.lambda_star


        # Same adaptive search as for the Beta distribution
        radius = max(self.mu, 1 - self.mu)   # bound on |X - μ| for X in [0, 1]
        self.sigma_opt_squared, self.lambda_star = _bounded_quotient_max(
            self.h_kumar, self.var, radius)
        return self.sigma_opt_squared, self.lambda_star


    def plot_objective_function(self, n_points: int = 500):
        """
        Plot h(λ) and indicate the maximizer.
        """
        sigma_opt_squared, lam_star = self.subgaussian_optimal_variance_proxy()
        width = 1.0 if lam_star == 0 else max(1.0, 0.5 * (1.0 + abs(lam_star)))
        lam_vals = np.linspace(lam_star - width, lam_star + width, n_points)
        h_vals = [self.h_kumar(l) for l in lam_vals]

        plt.figure(figsize=(8, 5))
        plt.plot(lam_vals, h_vals, label="h(λ)")
        plt.axvline(lam_star, color="red", ls="--", lw=1.2, label=f"λ*={lam_star:.3g}")
        if np.isfinite(lam_star) and np.isfinite(sigma_opt_squared):
            plt.scatter([lam_star], [sigma_opt_squared], zorder=5, 
                        label=fr"$\max_\lambda h = {sigma_opt_squared:.4g}$ at $\lambda^*={lam_star:.3g}$")
            
        plt.xlabel("λ")
        plt.ylabel("h(λ)")
        plt.title(f"h(λ) for Kumaraswamy(α={self.alpha}, β={self.beta})")
        plt.legend(loc="best")
        plt.grid(True)
        plt.show()
