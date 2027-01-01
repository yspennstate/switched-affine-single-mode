"""Deterministic checks on the geometric and integral formulas in the paper."""

from math import exp, log, pi, sqrt

import numpy as np
from numpy.linalg import det, matrix_rank, norm, solve
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.linalg import block_diag, expm, solve_continuous_lyapunov
from scipy.optimize import brentq
from scipy.special import beta, gamma


def close(left, right, *, atol=2e-9, rtol=2e-8):
    np.testing.assert_allclose(left, right, atol=atol, rtol=rtol)


def rotation(rate, order):
    a = np.array([[-rate, -1.], [1., -rate]])
    return np.kron(np.eye(order), a) + np.kron(
        np.diag(np.ones(order-1), 1), np.eye(2))


def models():
    yield "diagonal", np.diag([-2., -1.]), np.ones(2), 2, 0
    yield "Jordan", np.array([[-1., 1.], [0., -1.]]), np.array([0., 1.]), 1, 1
    for m in (1, 2, 3):
        c = np.zeros(2*m)
        c[-2] = 1.
        yield f"nonreal-{m}", rotation(1., m), c, 1, m-1
    for r in (1., 2.):
        a = block_diag([[-2.]], rotation(r, 1))
        yield f"mixed-{int(r)}", a, np.array([1., 1., 0.]), 2, 0


def flow(a, c, t, x):
    return c + expm(t*a) @ (x-c)


def derivative(fun, v):
    # Each flow is entire in the time variable.
    step = 1.e-17
    return np.column_stack([fun(v+1j*step*d).imag/step for d in np.eye(len(v))])


def switches(a, c):
    d = len(a)
    assert matrix_rank(np.column_stack(
        [np.linalg.matrix_power(a, k) @ c for k in range(d)])) == d
    count = d+2+(d % 2)
    times = np.cumsum(np.linspace(.17, .39, count))
    t, end = times[:-1], times[-1]
    x = np.linspace(-.2, .4, d)
    undo = expm(-end*a)

    def direct(s):
        out = x
        lengths = np.diff(np.r_[0., s, end])
        for k in reversed(range(count)):
            out = flow(a, (k % 2)*c, lengths[k], out)
        return undo @ out

    def separated(s):
        out = x - c
        for k, time in enumerate(s):
            out = out + (-1)**k * (expm((time-end)*a) @ c)
        return out

    def column(k, time):
        return (-1)**k * (expm((time-end)*a) @ (a @ c))

    close(direct(t), separated(t))
    cols = np.column_stack([column(k, time) for k, time in enumerate(t)])
    close(derivative(direct, t), cols)

    # Check the product-of-intervals argument for the secant matrix.
    y, weights = leggauss(10)
    advance = np.linspace(-.065, .074, len(t))
    secants = []
    for k, s in enumerate(t):
        secants.append(sum(w*column(k, s+(u+1.)*.5*advance[k])
                           for u, w in zip(y, weights))*.5)
    close(np.column_stack(secants) @ advance, direct(t+advance)-direct(t))

    # Replace a derivative column as in the pointwise estimate.
    block, first = cols[:, 1:d+1], cols[:, 0]
    ratios = []
    for k in range(d):
        b = block.copy()
        b[:, k] = first
        ratios.append(det(b)/det(block))
    close(ratios, solve(block, first), rtol=1e-6)
    assert max(map(abs, ratios))*sum(norm(v) for v in block.T) >= norm(first)


def flux(a):
    # Compute the section flux by a linear parametrization of the sphere.
    d = len(a)
    p = solve_continuous_lyapunov(a.T, -np.eye(d))
    close(a.T @ p + p @ a, -np.eye(d))
    transform = np.linalg.inv(np.linalg.cholesky(p).T)
    close(transform.T @ p @ transform, np.eye(d))
    total = -np.trace(a)
    volume = pi**(d/2)/gamma(1+d/2)/sqrt(det(p))
    # The integrand on the sphere is quadratic, so axial cubature is exact.
    values = []
    for q in np.eye(d):
        normal = solve(transform.T, q)
        point = transform @ q
        values.append(abs(normal @ (a @ point))*abs(det(transform)))
    close(np.mean(values)*2*pi**(d/2)/gamma(d/2), total*volume)


def triangular():
    trials = 0
    for alpha, b in ((1., 1.), (1.02, 1.), (2., 1.), (3., .7)):
        a = np.array([[-alpha, 1.], [0., -b]])
        c = np.array([0., 1.])
        for w, z in ((0., 0.), (.04, .82), (-.1, .4), (.03, .03)):
            x = np.array([w, z])

            def output(t):
                return expm(t[0]*a) @ flow(a, c, t[1], x)

            for u in (.03, .4, 1.1):
                for v in (.01, .7, 2., 7.):
                    y = flow(a, c, v, x)
                    psi = quad(lambda s: exp((alpha-b)*s), 0, v)[0]
                    close(y[0], exp(-alpha*v)*(w-psi*(1-z)))
                    close(y[1], 1-exp(-b*v)*(1-z))
                    jac = abs(det(derivative(output, np.array([u, v]))))
                    close(jac, alpha*b*exp(-(alpha+b)*u)*abs(y[0]), atol=2e-13)
                    trials += 1
    return trials


def boundary():
    # Direct integration of the two projections for an indicator input.
    rate, frequency = 2., 1.
    ratios = []
    for length in (.5, .25, .1, .05, .02, .01):
        z = 1-exp(-rate*length)
        def integral(fun):
            return quad(lambda s: rate*exp(-rate*s)*fun(frequency*s),
                        0, length)[0]
        double = complex(integral(np.cos), integral(np.sin))
        ratios.append((z-abs(double))/z**3)
    close(ratios[-1], frequency**2/(24*rate**2), rtol=.025)
    return ratios[-1]


def beta_profile():
    d, a, b = 1.4, .4, 1.7
    y = sqrt(2*d)
    q, constant = 1/(1-a), 1/beta(a, b)
    def other(x):
        return constant*x**a*(1-x)**(b-1) if 0 < x < 1 else 0.
    def along(t):
        return d*b*exp(-d*(1-a)*t)*other(y*exp(-d*t))
    profile = quad(along, log(y)/d, 60., epsabs=1e-11)[0]
    close(profile, constant*y**(a-1))
    predicted = profile**q*y
    close(predicted, constant**q)
    results = []
    for level in (10., 100., 1000., 10000.):
        root = brentq(lambda u: log(constant)+(a-1)*u+(b-1)*log(1-exp(u))
                     - log(level), -120., -.00001)
        results.append(level**q*exp(root))
    close(predicted, results[-1], rtol=3.e-6)
    return predicted, results


def main():
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    for name, a, c, chi, h in models():
        switches(a, c)
        flux(a)
        t = 24.
        ratio = norm(expm(-t*a) @ (a @ c))*exp(-chi*t)/(1+t)**h
        assert .3 < ratio < 5.
        print(f"{name:11}  d={len(c)}  h={h}  normalized length={ratio:.6f}")
    print("Two-time Jacobians", triangular())
    print(f"Cubic boundary ratio {boundary():.7f}")
    predicted, values = beta_profile()
    print("Beta superlevel volumes after scaling", " ".join(f"{v:.8f}" for v in values))
    print(f"Section prediction {predicted:.8f}")


if __name__ == "__main__":
    main()
