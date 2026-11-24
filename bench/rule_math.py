"""Algebra of the searched update rule, in closed form.

The rule is `u = (m + c g) / sqrt(v + (g/b)^2)` with c = 0.1119, b = 4.2017. Write x = g/sqrt(v)
and a = m/sqrt(v), both dimensionless, and u = sqrt(v) * (a + c x) / sqrt(1 + x^2/b^2). Relative
to Adam (`a`), the rule multiplies the step by

    r(x) = (a + c x) / (a * sqrt(1 + x^2/b^2))

which for a = 1 has three exact properties, checked numerically below instead of trusted:

    r(0) = 1                 it is Adam when the gradient is small
    r(x) -> c*b = 0.4703     outlier coordinates get at most 47% of Adam's step
    r(x*) = 1 at x* = 2 a c b^2 / (a^2 - c^2 b^2) = 5.07

so the whole rule is one soft trust region: coordinates whose instantaneous gradient exceeds
~5x its own RMS are damped, the rest are untouched, and the damping saturates at 0.47. Nothing in
the form refers to N, d or T, which is why a scale-transfer law has no parameters to fit here -
only the measured gain can move with scale.
"""

import numpy as np

C = 0.1119
B = 4.2017


def ratio(x, c=C, b=B, a=1.0):
    """Step multiplier against Adam, as a function of x = g/sqrt(v)."""
    return (a + c * np.asarray(x, dtype=float)) / (a * np.sqrt(1.0 + (np.asarray(x, dtype=float) / b) ** 2))


def cap(c=C, b=B):
    """The large-gradient limit: the largest relative step the rule can take on an outlier."""
    return c * b


def crossover(c=C, b=B, a=1.0):
    """x above which the rule takes a SMALLER step than Adam: (a + cx)^2 = a^2 (1 + x^2/b^2)."""
    cb = c * b
    if cb >= a:
        return None
    return 2.0 * a * c * b * b / (a * a - cb * cb)


def peak(c=C, b=B, a=1.0):
    """(x, r) at the maximum of r: where d/dx (a + cx)/sqrt(1 + x^2/b^2) vanishes."""
    xs = np.linspace(0.0, 20.0, 400001)
    rs = ratio(xs, c, b, a)
    i = int(np.argmax(rs))
    return float(xs[i]), float(rs[i])


def main():
    print("c = %.4f, b = %.4f, a = 1" % (C, B))
    print("  cap c*b                       %.4f" % cap())
    print("  r(0)                          %.6f" % float(ratio(0.0)))
    print("  r(x -> large)                 %.6f" % float(ratio(1e9)))
    print("  crossover x* (closed form)    %.4f" % crossover())
    xs = np.linspace(0.0, 100.0, 200001)
    rs = ratio(xs)
    below = xs[rs < 1.0]
    print("  crossover x* (numeric)        %.4f" % (below[0] if below.size else float("nan")))
    px, pr = peak()
    print("  peak r at x = %.3f            %.4f" % (px, pr))
    for x in (0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0):
        print("    x = %6.1f  r = %.4f" % (x, float(ratio(x))))


if __name__ == "__main__":
    main()
