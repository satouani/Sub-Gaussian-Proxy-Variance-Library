"""
How to run these tests:
-----------------------
>> python -m pytest -v
or 
VS code debugger (launch json config)

Requires: pytest (pip install pytest)
"""

import pytest
import numpy as np
from src.variance_proxy import (
    subgaussian_proxy_variance_bernoulli,
    subgaussian_proxy_variance_binomial,
    subgaussian_proxy_variance_uniform,
    SubGaussianTriangularProxy,
    SubGaussian3MassSymmetricProxy,
    SubGaussian3MassAsymmetricProxy,
    SubGaussianBetaProxy,
)


def test_bernoulli_valid():
    assert np.isclose(subgaussian_proxy_variance_bernoulli(0.5), 0.25)
    assert np.isclose(subgaussian_proxy_variance_bernoulli(0.1), (0.5-0.1)/np.log(1/0.1-1))

def test_bernoulli_invalid():
    with pytest.raises(ValueError):
        subgaussian_proxy_variance_bernoulli(-0.1)
    with pytest.raises(ValueError):
        subgaussian_proxy_variance_bernoulli(1.1)

def test_binomial_proxy():
    assert np.isclose(subgaussian_proxy_variance_binomial(10, 0.5), 2.5)
    assert np.isclose(subgaussian_proxy_variance_binomial(0, 0.5), 0.0)

def test_uniform_proxy():
    assert np.isclose(subgaussian_proxy_variance_uniform(0, 1), 1/12)
    with pytest.raises(ValueError):
        subgaussian_proxy_variance_uniform(2, 1)

def test_triangular_variance_bounds():
    tri = SubGaussianTriangularProxy(1, 2)
    result = tri.subgaussian_optimal_variance_proxy()
    assert tri.variance <= result["sigma_opt_squared"] <= tri.upper

def test_triangular_symmetry():
    tri = SubGaussianTriangularProxy(2, 2)
    result = tri.subgaussian_optimal_variance_proxy()
    assert np.isclose(result["sigma_opt_squared"], tri.variance)
    assert np.isclose(result["lambda_opt"], 0.0)

def test_3mass_symmetric_proxy():
    obj = SubGaussian3MassSymmetricProxy(0.1)
    sigma2, lam = obj.subgaussian_optimal_variance_proxy()
    assert sigma2 > 0

def test_3mass_asymmetric_proxy():
    obj = SubGaussian3MassAsymmetricProxy(0.1, 0.2, 1)
    sigma2, lam = obj.subgaussian_optimal_variance_proxy()
    assert sigma2 > 0

def test_beta_proxy():
    obj = SubGaussianBetaProxy(2, 3)
    sigma2, lam = obj.subgaussian_optimal_variance_proxy()
    assert sigma2 > 0

def test_companion_families():
    from src.variance_proxy import (
        SubGaussianKumaraswamyProxy,
        subgaussian_proxy_variance_truncated_normal as normal,
        subgaussian_proxy_variance_truncated_exponential as exponential,
    )
    from scipy.integrate import quad
    from scipy.stats import triang
    # The standardized truncated normal formula must scale quadratically.
    assert normal(-2, 4, 0, 4) == pytest.approx(4 * normal(-1, 2, 0, 1), abs=5e-14)
    assert exponential(1000, 1001, 2) == pytest.approx(exponential(0, 1, 2), abs=5e-15)
    assert exponential(0, 1, 1e-10) == pytest.approx(1/12, abs=5e-15)
    # Kumaraswamy(1,b) coincides with Beta(1,b); test a second shape by integration.
    ku = SubGaussianKumaraswamyProxy(1, 3)
    be = SubGaussianBetaProxy(1, 3)
    assert ku.subgaussian_optimal_variance_proxy()[0] == pytest.approx(
        be.subgaussian_optimal_variance_proxy()[0], abs=5e-12)
    ku = SubGaussianKumaraswamyProxy(2, 3)
    for z in (-3, 2):
        mgf = quad(lambda x: np.exp(z*(x-ku.mu))*6*x*(1-x*x)**2, 0, 1)[0]
        assert ku.h_kumar(z) == pytest.approx(2*np.log(mgf)/z**2, abs=5e-13)
    tri = SubGaussianTriangularProxy(1, 2)
    out = tri.subgaussian_optimal_variance_proxy()
    z, v = out["lambda_opt"], out["sigma_opt_squared"]
    assert v > tri.variance
    law = triang(c=1/3, loc=-1, scale=3)
    value = quad(lambda x: np.exp(z*(x-1/3))*law.pdf(x), -1, 2, points=[0])[0]
    assert v == pytest.approx(2*np.log(value)/z**2, abs=5e-13)


def _independent_max(h, lams):
    """Grid maximum of h refined with a bounded scalar search (independent check)."""
    from scipy.optimize import minimize_scalar
    values = [h(l) for l in lams]
    i = int(np.argmax(values))
    lo, hi = lams[max(i - 1, 0)], lams[min(i + 1, len(lams) - 1)]
    res = minimize_scalar(lambda l: -h(l), bounds=(min(lo, hi), max(lo, hi)), method="bounded", options={"xatol": 1e-10})
    return max(values[i], -res.fun), (res.x if -res.fun >= values[i] else lams[i])


def test_extreme_regressions():
    from mpmath import mp, mpf, quad as mpquad, exp, log, npdf, ncdf, hyp1f1
    from src.variance_proxy import (
        SubGaussianKumaraswamyProxy,
        subgaussian_proxy_variance_truncated_normal as normal,
    )
    from scipy.integrate import quad

    with mp.workdps(50):
        # Truncated normal far in the upper tail: Φ(β) - Φ(α) cancels in floating point.
        a, b = mpf(8), mpf(10)
        Z = ncdf(b) - ncdf(a)
        m = mpquad(lambda x: x * npdf(x), [a, b]) / Z
        def h_normal(l):
            l = mpf(l)
            return float(2 * log(mpquad(lambda x: exp(l * (x - m)) * npdf(x), [a, b]) / Z) / l**2)
        ref, _ = _independent_max(h_normal, list(np.linspace(5, 40, 71)))
        assert normal(8, 10, 0, 1) == pytest.approx(ref, rel=1e-8)
        assert 0 < normal(12, 14, 0, 1) < 1

        # Concentrated Beta laws: the maximizer lies far beyond |λ| = 100.
        for al, be, lam_ref in [(50, 1, -170.2), (200, 3, -666.1)]:
            mu = mpf(al) / (al + be)
            def h_beta(l):
                l = mpf(l)
                return float(2 * (log(hyp1f1(al, al + be, l)) - l * mu) / l**2)
            ref, _ = _independent_max(h_beta, list(-np.geomspace(1, 3000, 400)))
            v, lam = SubGaussianBetaProxy(al, be).subgaussian_optimal_variance_proxy()
            assert v == pytest.approx(ref, rel=1e-8)
            assert lam == pytest.approx(lam_ref, rel=1e-2)

        # Kumaraswamy(2,3) for large negative λ: the power series loses all precision there.
        ku = SubGaussianKumaraswamyProxy(2, 3)
        for z in (-60, -200):
            mgf = quad(lambda x: np.exp(z * (x - ku.mu)) * 6 * x * (1 - x * x)**2, 0, 1,
                       epsabs=0, epsrel=1e-13, limit=300)[0]
            assert ku.h_kumar(z) == pytest.approx(2 * np.log(mgf) / z**2, rel=1e-9)

        # Kumaraswamy(1, β) is Beta(1, β): under a large tilt the mass sits where
        # 1 - u ≈ (1 - x)^β underflows, which defeats a quantile-based integral.
        ku = SubGaussianKumaraswamyProxy(1, 40)
        for z in (60, 200, 3000):
            exact = float(2 * (log(hyp1f1(1, 41, z)) - z * mpf(1) / 41) / z**2)
            assert ku.h_kumar(z) == pytest.approx(exact, rel=1e-10)
        assert ku.subgaussian_optimal_variance_proxy()[0] == pytest.approx(
            SubGaussianBetaProxy(1, 40).subgaussian_optimal_variance_proxy()[0], rel=1e-8)

def test_scale_and_shape_regressions():
    from mpmath import mp
    from src.variance_proxy import (
        SubGaussianKumaraswamyProxy, subgaussian_proxy_variance_truncated_normal as normal,
        subgaussian_discrete_uniform_variance_proxy as discrete_uniform,
        subgaussian_proxy_variance_truncated_exponential as exponential,
    )
    ref = SubGaussianTriangularProxy(1,2).subgaussian_optimal_variance_proxy()
    result = SubGaussianTriangularProxy(.01,.02).subgaussian_optimal_variance_proxy()
    assert result['sigma_opt_squared'] == pytest.approx(ref['sigma_opt_squared'] * 1e-4, rel=1e-10, abs=0)
    assert result['lambda_opt'] == pytest.approx(ref['lambda_opt'] * 100, rel=1e-6)
    assert normal(0,1e-20,0,1) == pytest.approx(1e-40 / 12, rel=5e-14, abs=0)
    assert exponential(0.,1.,1e200) == pytest.approx(5e-201, rel=1e-15, abs=0)
    assert discrete_uniform(1.,np.int64(10**10)) == float((10**20-1)/12)
    assert subgaussian_proxy_variance_uniform(0.,4e154) == pytest.approx(16e307/1.2)
    beta = SubGaussianBetaProxy(1e-9,2e-9)
    with mp.workdps(55):
        z = 2*mp.log(2)
        a,b = mp.mpf('1e-9'),mp.mpf('2e-9')
        lower = float(2*(mp.log(mp.hyp1f1(a,a+b,z)) - z/3)/z**2)
    v, tilt = beta.subgaussian_optimal_variance_proxy()
    assert v >= lower-2e-15 and tilt > 1
    # In this narrow, asymmetric regime the two laws coincide exactly.
    ku = SubGaussianKumaraswamyProxy(1e-6,1)
    be = SubGaussianBetaProxy(1e-6,1)
    assert ku.subgaussian_optimal_variance_proxy()[0] == pytest.approx(
        be.subgaussian_optimal_variance_proxy()[0], rel=1e-11)
