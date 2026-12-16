"""Global MGF cross-check and regressions for the article's discrete laws.

How to run these tests:
-----------------------
>> python -m pytest -v
"""
import math
import pytest
from fractions import Fraction
import numpy as np
from scipy.optimize import minimize_scalar, brentq
from scipy.special import logsumexp
from mpmath import mp
from src.variance_proxy import (SubGaussian3MassAsymmetricProxy, SubGaussian3MassSymmetricProxy,
                                subgaussian_discrete_uniform_variance_proxy)


def solve(left, right, a=1):
    return SubGaussian3MassAsymmetricProxy(left, right, a).subgaussian_optimal_variance_proxy()


def direct_h(z, l, r):
    # Independently sum the three exponential weights in the original coordinates.
    if z == 0:
        return l+r-(r-l)**2
    if abs(z) < .05:
        with mp.workdps(55):
            ml, mr, mz = map(lambda u: mp.mpf(str(u)), (l,r,z))
            return float(2*(mp.log1p(ml*mp.expm1(-mz)+mr*mp.expm1(mz))-(mr-ml)*mz)/mz**2)
    return 2*(logsumexp([-z, 0, z], b=[l,1-l-r,r])-(r-l)*z)/z**2


def independent_max(l,r):
    # h(z) <= 2(1+|mu|)/|z|, so no value outside [-end,end] can beat h(0).
    variance = direct_h(0,l,r)
    end = 2*(1+abs(r-l))/variance
    zs = np.unique(np.r_[0., np.geomspace(.0001,end,180), -np.geomspace(.0001,end,180)])
    nonzero = zs != 0
    q = np.array([l,1-l-r,r])
    logs = logsumexp(zs[:,None]*np.array([-1,0,1]),b=q,axis=1)
    values = np.full(zs.shape,variance)
    values[nonzero] = 2*(logs[nonzero]-(r-l)*zs[nonzero])/zs[nonzero]**2
    near = abs(zs)<.05
    # Cumulant expansion for finding brackets; refine peaks using the original MGF.
    mu = r-l
    k3 = mu*(1-3*(l+r)+2*mu**2)
    k4 = np.dot(q,(np.array([-1.,0.,1.])-mu)**4)-3*variance**2
    values[near] = variance + k3*zs[near]/3 + k4*zs[near]**2/12
    best = variance
    for i in np.flatnonzero((values[1:-1]>=values[:-2]) & (values[1:-1]>=values[2:]))+1:
        res=minimize_scalar(lambda z:-direct_h(z,l,r),bounds=(zs[i-1],zs[i+1]),
                            method="bounded",options={"xatol":1e-12})
        best=max(best,-res.fun,direct_h(zs[i],l,r))
    return best


def test_referee_examples():
    assert SubGaussian3MassSymmetricProxy(.25).subgaussian_optimal_variance_proxy() == (.5, 0)
    v, z = solve(.01, .5)
    assert v == pytest.approx(.2717922535609384, abs=5e-15, rel=0)
    assert z == pytest.approx(-.4750114150952623, abs=5e-13)
    assert v > direct_h(-.5, .01, .5)
    v, z = solve(1e-12, 1e-12)
    assert z > 50
    assert v == pytest.approx(.01809560341263615, abs=5e-15)
    assert v == pytest.approx(direct_h(z, 1e-12, 1e-12), abs=5e-15)
    # The symmetric routine must cover the same range: its former endpoint 50 gave nan
    # for small p, and rounding gave nan or a wrong root just below p = 1/6.
    for p in (1e-12, 1e-100, 1e-300, 1/6 - 1e-7, 1/6 - 1e-12):
        vs, zs = SubGaussian3MassSymmetricProxy(p).subgaussian_optimal_variance_proxy()
        va, za = solve(p, p)
        assert vs == pytest.approx(va, rel=1e-10)
        assert abs(zs) == pytest.approx(abs(za), rel=1e-8)


def test_negative_contact_enclosure():
    from mpmath.ctx_iv import MPIntervalContext
    iv = MPIntervalContext()
    iv.dps = 60
    l, r = iv.mpf("0.01"), iv.mpf("0.5")
    def direct(z):
        left, right = l*iv.exp(-z), r*iv.exp(z)
        u = left + (1-l-r) + right
        m = iv.log(u) - (r-l)*z
        return z*((right-left)/u-(r-l))-2*m, 2*m/z**2
    ends = ["-0.475011415095262518239", "-0.475011415095262518238"]
    assert direct(iv.mpf(ends[0]))[0] < 0
    assert direct(iv.mpf(ends[1]))[0] > 0
    h = direct(iv.mpf(ends))[1]
    assert h > iv.mpf("0.27179225356093841452")
    assert h < iv.mpf("0.27179225356093841454")


def test_regime_boundaries():
    assert solve(Fraction(1, 6), Fraction(1, 6)) == (1/3, 0)
    threshold = Fraction(1, 6)
    offset = Fraction(1, 10**12)
    assert solve(threshold-offset, threshold-offset)[1] > 0
    assert solve(threshold+offset, threshold+offset)[1] == 0
    for delta in (-offset, 0, offset):
        left, right = Fraction(1, 13), Fraction(4, 13)+delta
        proxy, tilt = solve(left, right)
        assert proxy == pytest.approx(direct_h(tilt, float(left), float(right)), abs=5e-14)
    assert solve(Fraction(1, 16), Fraction(5, 16)) == (5/16, 0)
    assert solve(1/16, 5/16-1e-7)[1] > 0
    assert solve(1/16, 5/16+1e-7)[1] < 0
    assert solve(.5, .5) == (1, 0)
    assert solve(0, 0) == (0, 0)
    assert solve(1, 0) == (0, 0)
    assert solve(.5, 0) == (.25, 0)
    for l, r in [(Fraction(1, 13), Fraction(4, 13)), (.3, .7), (0, .2)]:
        v, z = solve(l, r)
        assert v == pytest.approx(direct_h(z, float(l), float(r)), abs=5e-15)
    # At c=3 find d independently and check both distinct contacts.
    c = 3.
    def D(x):
        return x*math.sinh(x)/(c+math.cosh(x))-2*math.log((c+math.cosh(x))/(c+1))
    d = brentq(D, 1., 6.)
    for t in (d-1e-6, d, d+1e-6):
        den = 2*(c+math.cosh(t))
        l, r = math.exp(-t)/den, math.exp(t)/den
        v, z = solve(l, r)
        if t == d:
            assert v == pytest.approx(direct_h(-t, l, r), abs=5e-14)
            assert v == pytest.approx(direct_h(-2*t, l, r), abs=5e-14)
        elif t < d:
            assert -t < z < 0
        else:
            assert z == pytest.approx(-2*t, abs=5e-14)


def test_reflection_and_scaling():
    for l, r in [(.01, .05), (.01, .5), (.001, .8), (.13, .25), (1/16, 5/16), (0, .2)]:
        v, z = solve(l, r)
        for a in (.125, 3.):
            w, y = solve(r, l, a)
            assert w == pytest.approx(a*a*v, abs=5e-14)
            assert y == pytest.approx(-z/a, abs=5e-13)
    assert subgaussian_discrete_uniform_variance_proxy(-3, 4) == 11.25


def test_independent_comparison():
    pairs = [(i/20, j/20) for i in range(1, 19) for j in range(1, 20-i)]
    rng = np.random.default_rng(20261207)
    pairs.extend((l, r) for l, m, r in rng.dirichlet([.8, .8, .8], size=60))
    pairs.extend([(.01, .5), (.001, .8), (.05, .01), (1e-12, 1e-12), (1/16, 5/16)])
    errors = []
    for l, r in pairs:
        v, z = solve(l, r)
        error = abs(v-independent_max(l, r))
        errors.append(error)
        assert error < 3e-10, (l, r)
        assert v == pytest.approx(direct_h(z, l, r), abs=5e-12)
        for tilt in (-40, -10, -3, -1, -.01, 0, .01, 1, 3, 10, 40):
            assert direct_h(tilt, l, r) <= v+3e-12, (l, r, tilt)
    print(f"Independent two-sided comparison: {len(errors)} laws; max |difference|={max(errors):.3g}")

def test_public_three_point_edge_cases():
    # A convergent to the strict-curve root at p1 = 1/20. The reference
    # tilt was computed from the original centered MGF at 700 digits.
    l = Fraction(1,20)
    r = Fraction(446686503422642511272974529772421744299,
                 1317570775618718629458325645077317709673)
    v, tilt = solve(l,r)
    assert tilt == pytest.approx(-6.850374243000592e-79, rel=2e-13, abs=0)
    sym = SubGaussian3MassSymmetricProxy(Fraction(1,10),3)
    assert sym.subgaussian_optimal_variance_proxy() == solve(Fraction(1,10),Fraction(1,10),3)
    assert (sym.sigma_opt_squared, sym.lambda_star) == sym.subgaussian_optimal_variance_proxy()
    assert solve(0,0,1e155) == (0,0)
    with pytest.raises(ValueError):
        SubGaussian3MassSymmetricProxy(.1,0)
