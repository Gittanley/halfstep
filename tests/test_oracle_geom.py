"""Differential oracle for arena/geom.py: brute-force reference for the vectorised ray cast and the
penetration resolver, plus the post-conditions a resolver must satisfy.

The ray oracle is the per-box slab test written out with scalar python, so a vectorisation bug (a
transposed broadcast, a sign flip in the parallel case, a wrong tie) fails an equality instead of
agreeing with itself.

`test_push_out_leaves_no_penetration` states the contract a resolver owes its caller -- after the call
no body overlaps cover -- and is expected to FAIL: fixing it is production work, so the failure is
reported before any arena code is touched.
"""

import math
import os

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from arena import geom

F32 = np.float32

MAX = int(os.environ.get("HYP_MAX", "0")) or 600

# Integer box and origin coordinates on purpose: a face lying within 1e-9 of a parallel ray is the one
# case the branchless slab test and a scalar test legitimately disagree on (its eps-clamped inverse
# turns a hair-thin miss into a hit). That is a documented limit, not a divergence worth fuzzing.
BOX = st.lists(
    st.tuples(st.integers(0, 900), st.integers(0, 900)).flatmap(
        lambda xy: st.tuples(
            st.just(float(xy[0])), st.just(float(xy[1])), st.floats(xy[0] + 10, 1000), st.floats(xy[1] + 10, 1000)
        )
    ),
    max_size=6,
)


def ref_ray_boxes(ox, oy, ang, boxes, max_dist, cos=None, sin=None):
    """Scalar reference: distance to the nearest box face along one ray, `max_dist` when nothing is hit."""
    dx = math.cos(ang) if cos is None else cos
    dy = math.sin(ang) if sin is None else sin
    best = float(max_dist)
    for x0, y0, x1, y1 in boxes:
        tmin, tmax = -math.inf, math.inf
        for origin, delta, lo, hi in ((ox, dx, x0, x1), (oy, dy, y0, y1)):
            if abs(delta) < 1e-9:
                if not (lo <= origin <= hi):
                    tmin = math.inf
                continue
            t0, t1 = (lo - origin) / delta, (hi - origin) / delta
            tmin = max(tmin, min(t0, t1))
            tmax = min(tmax, max(t0, t1))
        if tmax >= max(tmin, 0.0) and tmin > 0.0:
            best = min(best, tmin)
    return min(best, float(max_dist))


def ref_penetration(px, py, radius, boxes):
    """Largest depth any body has inside any box, 0 when every body is clear."""
    depth = 0.0
    for x, y in zip(px, py, strict=True):
        for x0, y0, x1, y1 in boxes:
            nx, ny = min(max(x, x0), x1), min(max(y, y0), y1)
            d = math.hypot(x - nx, y - ny)
            if x0 < x < x1 and y0 < y < y1:  # centre inside the box
                depth = max(depth, radius + min(x - x0, x1 - x, y - y0, y1 - y))
            elif d < radius:
                depth = max(depth, radius - d)
    return depth


def grazing(ox, oy, ang, boxes):
    """True when the ray runs exactly along a box face or through a corner.

    A branchless slab test and a strict scalar test legitimately disagree there -- the ray is tangent, so
    "hit" and "miss" are both defensible -- and the arena never produces it (spawns are rounded to 0.1 and
    box faces come from continuous draws). Excluded so a real divergence cannot hide behind a tie.
    """
    dx, dy = math.cos(ang), math.sin(ang)
    for x0, y0, x1, y1 in boxes:
        # an origin ON the boundary (corner or face) starts the ray at distance ~0: hit-vs-miss there is
        # decided by the 1e-9 epsilon, not by geometry. The arena keeps bodies `RADIUS` clear of cover.
        within = x0 - 1e-2 <= ox <= x1 + 1e-2 and y0 - 1e-2 <= oy <= y1 + 1e-2
        on_edge = min(abs(ox - x0), abs(ox - x1), abs(oy - y0), abs(oy - y1)) < 1e-2
        if within and on_edge:
            return True
        for origin, delta, lo, hi in ((ox, dx, x0, x1), (oy, dy, y0, y1)):
            # 1e-2, not 1e-3: the code under test sees float32, and a cast can move an origin that sat
            # exactly on a face by ~1e-6 of the box's own magnitude. Exact tangency is a tie; a real
            # divergence still has to be far larger than a cast to hide here.
            if abs(delta) < 1e-6 and (abs(origin - lo) < 1e-2 or abs(origin - hi) < 1e-2):
                return True
    return False


def squeezed(boxes, radius):
    """True when two boxes leave a gap narrower than the body (or overlap): no position clears both, so the
    resolver can only return its best effort. `arena/geom.py:216` keeps lanes of 40 for a 12-radius body."""
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            gx = max(a[0], b[0]) - min(a[2], b[2])
            gy = max(a[1], b[1]) - min(a[3], b[3])
            overlap_y = a[1] < b[3] and b[1] < a[3]
            overlap_x = a[0] < b[2] and b[0] < a[2]
            if (overlap_y and gx < 2.0 * radius) or (overlap_x and gy < 2.0 * radius):
                return True
    return False


def on_a_face(x, y, boxes):
    """True when a body centre sits within 1e-3 of any box face: the push normal is undefined there."""
    for x0, y0, x1, y1 in boxes:
        near_box = x0 - 1e-3 <= x <= x1 + 1e-3 and y0 - 1e-3 <= y <= y1 + 1e-3
        if near_box and min(abs(x - x0), abs(x - x1), abs(y - y0), abs(y - y1)) < 1e-3:
            return True
    return False


@settings(max_examples=MAX, deadline=None)
@given(
    boxes=BOX,
    ox=st.floats(0, 1000),
    oy=st.floats(0, 1000),
    ang=st.floats(-math.pi, math.pi),
    max_dist=st.floats(50, 2000),
)
def test_ray_boxes_matches_the_scalar_slab_test(boxes, ox, oy, ang, max_dist):
    assume(not grazing(ox, oy, ang, boxes))
    arr = np.asarray(boxes, np.float32).reshape(-1, 4)
    ox32, oy32, ang32, md32 = F32(ox), F32(oy), F32(ang), F32(max_dist)
    cos, sin = float(np.cos(ang32)), float(np.sin(ang32))  # float32 results, same as the array path
    got = float(geom.ray_boxes(ox32, oy32, ang32, arr, md32))
    # the oracle must see the same float32 boxes the kernel got: a box edge rounded by one ulp moves a
    # near-tangent hit by 1/|cos| times that, which is 0.008 at dx 0.007, not a kernel bug
    rounded = [tuple(float(v) for v in row) for row in arr]
    want = ref_ray_boxes(float(ox32), float(oy32), float(ang32), rounded, float(md32), cos, sin)
    assert got == pytest.approx(want, rel=2e-6, abs=1e-3), (boxes, ox, oy, ang, got, want)


@settings(max_examples=MAX // 2, deadline=None)
@given(boxes=BOX, ox=st.floats(0, 1000), oy=st.floats(0, 1000), max_dist=st.floats(50, 2000))
def test_an_axis_aligned_ray_hits_the_same_face(boxes, ox, oy, max_dist):
    """The parallel-axis case is the one a branchless slab test gets wrong; compare both on it."""
    if not boxes:
        return
    arr = np.asarray(boxes, np.float32).reshape(-1, 4)
    for a in (0.0, math.pi / 2, math.pi, -math.pi / 2):
        assume(not grazing(ox, oy, a, boxes))
        got = float(geom.ray_boxes(F32(ox), F32(oy), F32(a), arr, F32(max_dist)))
        want = ref_ray_boxes(float(F32(ox)), float(F32(oy)), float(F32(a)), boxes, float(F32(max_dist)))
        assert got == pytest.approx(want, rel=2e-6, abs=1e-3), (boxes, ox, oy, a, got, want)


@settings(max_examples=MAX // 2, deadline=None)
@given(boxes=BOX, ax=st.floats(0, 1000), ay=st.floats(0, 1000), bx=st.floats(0, 1000), by=st.floats(0, 1000))
def test_blocked_agrees_with_the_oracle(boxes, ax, ay, bx, by):
    assume(not grazing(ax, ay, math.atan2(by - ay, bx - ax), boxes))
    assume(not on_a_face(ax, ay, boxes) and not on_a_face(bx, by, boxes))  # blocked() has 1e-3 slack
    arr = np.asarray(boxes, np.float32).reshape(-1, 4)
    a = (float(F32(ax)), float(F32(ay)), float(F32(bx)), float(F32(by)))
    seg = math.hypot(a[2] - a[0], a[3] - a[1])
    ang = math.atan2(a[3] - a[1], a[2] - a[0])
    want = False
    if seg >= 1e-6:
        want = ref_ray_boxes(a[0], a[1], ang, boxes, seg) < seg - 1e-3
    got = geom.blocked(F32(ax), F32(ay), F32(bx), F32(by), arr)
    assert got == want, (boxes, a, got, want)


@settings(max_examples=MAX, deadline=None)
@given(boxes=BOX, data=st.data())
def test_push_out_leaves_no_penetration(boxes, data):
    """CONTRACT: after push_out no body overlaps cover. One pass cannot promise this when moving out of
    one box pushes the body into its neighbour, and `arena/env.py:186` calls it exactly once."""
    if not boxes:
        return
    arr = np.asarray(boxes, np.float32).reshape(-1, 4)
    n = 4
    px = np.array([data.draw(st.floats(0, 1000)) for _ in range(n)], np.float32)
    py = np.array([data.draw(st.floats(0, 1000)) for _ in range(n)], np.float32)
    assume(not any(on_a_face(x, y, boxes) for x, y in zip(px.tolist(), py.tolist(), strict=True)))
    assume(not squeezed(boxes, 12.0))
    radius = F32(12.0)
    qx, qy = geom.push_out(px.copy(), py.copy(), radius, arr)
    depth = ref_penetration(qx.tolist(), qy.tolist(), float(radius), [tuple(b) for b in boxes])
    assert depth <= 1e-3, (boxes, (px.tolist(), py.tolist()), (qx.tolist(), qy.tolist()), depth)


def test_push_out_is_idempotent_on_a_clear_body():
    boxes = np.array([[100.0, 100.0, 200.0, 200.0]], np.float32)
    px, py = geom.push_out(np.array([50.0], np.float32), np.array([50.0], np.float32), F32(12.0), boxes)
    assert (float(px[0]), float(py[0])) == (50.0, 50.0)


@pytest.mark.xfail(reason="centre exactly on a face gives a zero normal; known limit, not reachable in play")
def test_centre_exactly_on_a_face_is_not_resolved():
    boxes = np.array([[100.0, 100.0, 200.0, 200.0]], np.float32)
    px, py = geom.push_out(np.array([100.0], np.float32), np.array([150.0], np.float32), F32(12.0), boxes)
    depth = ref_penetration(px.tolist(), py.tolist(), 12.0, [tuple(b) for b in boxes.tolist()])
    assert depth <= 1e-3, (float(px[0]), float(py[0]), depth)


def test_ray_tie_behaviour_is_pinned():
    """The two ties the slab test resolves by rule, not by geometry. Pinning them keeps the epsilon rule
    from drifting silently: a ray parallel to a face within 1e-9 of it counts as a hit, and a ray whose
    origin sits exactly on a face does not (tmin > 0). Game bodies keep 12 units of clearance, so play
    never asks either question."""
    box = np.array([[100.0, 100.0, 200.0, 200.0]], np.float32)
    far = F32(400.0)
    assert float(geom.ray_boxes(0.0, 150.0, 0.0, box, far)) == pytest.approx(100.0)
    grazing_miss = F32(float(geom.ray_boxes(0.0, 100.0 - 5e-10, 0.0, box, far)))
    assert grazing_miss == pytest.approx(100.0), "parallel ray within eps of the face reads as a hit"
    on_face = F32(float(geom.ray_boxes(100.0, 150.0, 0.0, box, far)))
    assert on_face == far, "an origin exactly on the face is not a hit"
    inside = F32(float(geom.ray_boxes(150.0, 150.0, 0.0, box, far)))
    assert inside == far, "a ray starting inside cover sees nothing (the slab test keeps tmin > 0)"


def ref_ray_circles(ox, oy, ang, circles, max_dist):
    """Per-circle spec: entry distance, 0 for a point-blank hit (inside and facing), inf for a miss.

    Returns (distances, ties): `ties[i]` marks a circle whose answer is a decision boundary (tangent, or the
    shooter exactly on its surface), where "grazes" and "misses" are both defensible. Ties are per circle:
    one tangency used to skip the assertions on every other circle in the same batch.

    The tangency band is the float32 cancellation error of `perp2 = d2 - proj*proj`, not a hand-picked
    1e-6: the kernel rounds `proj` at 2^-24 relative, so the sign of `perp2 - r*r` carries no information
    within about 4 * 2^-24 * d2 of zero. The old 1e-6 band called a true tangency a miss at d2 = 82 where
    the gap is 1.07e-6 (found by hypothesis 2026-12-04: origin (-9, 0), circle (0, 1, 1), ang -6e-8).
    """
    dx, dy = math.cos(ang), math.sin(ang)
    out, ties = [], []
    for cx, cy, r in circles:
        fx, fy = cx - ox, cy - oy
        d2 = fx * fx + fy * fy
        proj = fx * dx + fy * dy
        perp2 = d2 - proj * proj
        band = 4.0 * 2.0**-24 * max(d2, r * r, 1.0)
        if (
            abs(perp2 - r * r) < band
            or abs(proj) < 1e-6
            or abs(math.sqrt(d2) - r) < 1e-6
            or math.sqrt(d2) < 1e-4  # body centred on the shooter: the ray direction is undefined in float32
        ):
            ties.append(True)
            out.append(math.inf)
            continue
        ties.append(False)
        if d2 < r * r:  # point blank: inside the body and facing it
            out.append(0.0 if proj >= 0.0 else math.inf)
        elif perp2 <= r * r and proj > 0.0:
            out.append(min(proj - math.sqrt(max(r * r - perp2, 0.0)), max_dist))
        else:
            out.append(math.inf)
    return out, ties


@settings(max_examples=MAX, deadline=None)
@given(
    ox=st.floats(-500, 500),
    oy=st.floats(-500, 500),
    ang=st.floats(-math.pi, math.pi),
    circles=st.lists(
        st.tuples(st.floats(-500, 500), st.floats(-500, 500), st.floats(1.0, 120.0)), min_size=1, max_size=4
    ),
)
def test_ray_circles_matches_the_scalar_oracle(ox, oy, ang, circles):
    """`ray_circles` decides whether a shot hits a body, and nothing pinned it before: a `cx - ox` ->
    `cx + ox` mutant survived the whole suite. Answers are compared per circle because the caller takes
    the min; float32 trig at 500 units moves a distance by ~1e-4 relative, so the tolerance is 1e-3."""
    arr = np.asarray([[c[0], c[1], c[2], 0.0] for c in circles], np.float32)
    # the oracle must see the same float32 inputs, otherwise a 1e-6 rounding difference flips `proj`'s sign
    fx, fy = float(F32(ox)), float(F32(oy))
    circles = [(float(c[0]), float(c[1]), float(c[2])) for c in arr]
    dist = np.asarray(geom.ray_circles(F32(fx), F32(fy), F32(ang), arr[:, 0], arr[:, 1], arr[:, 2], F32(1e4)))
    assert dist.shape == (len(circles),), "one distance per circle; the caller takes the min"
    want, ties = ref_ray_circles(fx, fy, float(F32(ang)), circles, 1e4)
    assert len(ties) == len(circles)
    for got, exp, tie in zip(dist.tolist(), want, ties, strict=True):
        if tie:
            continue  # decision boundary: grazes or misses, both defensible
        if exp == math.inf:
            assert not math.isfinite(got), (fx, fy, ang, circles, got)
        elif exp == 0.0:
            assert got <= 1e-2, (fx, fy, ang, circles, got)  # point blank; the code returns a negative t
        else:
            assert got == pytest.approx(exp, abs=1e-2, rel=1e-3), (fx, fy, ang, circles, got, exp)


def test_ray_boxes_broadcasts_over_many_rays():
    """A lead of (1,) must broadcast per ray: `lead = (2,)` survived because every test cast one ray."""
    box = np.array([[100.0, 100.0, 300.0, 300.0]], np.float32)
    n = 7
    ox = np.linspace(-200.0, 0.0, n, dtype=np.float32)
    oy = np.full(n, 200.0, np.float32)
    ang = np.zeros(n, np.float32)
    got = np.asarray(geom.ray_boxes(ox, oy, ang, box, F32(1000.0))).reshape(-1)
    assert got.shape == (n,)
    for i in range(n):
        assert got[i] == pytest.approx(float(geom.ray_boxes(ox[i], oy[i], ang[i], box, F32(1000.0))), abs=1e-3)
