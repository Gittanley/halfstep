"""2D geometry for the arena: axis-aligned cover boxes, ray casts, and a habitat generator.

Everything is a numpy float32 array so one call handles every agent's rays at once. Units are arena
units (about 1 unit = 1 cm at the default 1000-unit arena); angles are radians, +x to the right, +y down,
so a positive angle turns clockwise on screen.
"""

from __future__ import annotations

import math

import numpy as np

Box = tuple[float, float, float, float]  # x0, y0, x1, y1
FLOOR_LOOK = np.array([0.55, 0.35], np.float32)  # brightness, contrast of open ground
# Terrain zones a camouflage gene can be matched to: dark foliage, brick, dry grass. A map uses two or three
# of them, one per mirrored pair of cover, so paint that matches one zone is wrong in the next.
PALETTES = np.array([[0.22, 0.72], [0.72, 0.30], [0.86, 0.55]], np.float32)


def ray_boxes(ox, oy, ang, boxes: np.ndarray, max_dist) -> np.ndarray:
    """Distance along each ray to the first box face, `max_dist` where nothing is hit.

    `ox`, `oy`, `ang` and `max_dist` broadcast together to any shape; `boxes` is (n, 4) and is broadcast
    over every leading axis. The slab test is the standard branchless one: clip the parametric interval of
    the ray against each pair of planes.
    """
    shape = np.broadcast(np.asarray(ox), np.asarray(oy), np.asarray(ang), np.asarray(max_dist)).shape
    if len(boxes) == 0:
        return np.full(shape, max_dist, dtype=np.float32)
    lead = (1,) * len(shape)
    comps = np.broadcast_arrays(ox, oy, np.cos(ang), np.sin(ang))
    ox, oy, dx, dy = (np.asarray(c, np.float64).reshape((*lead, -1)) for c in comps)
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    x0, y0, x1, y1 = (b[:, k].reshape((-1, *lead)) for k in range(4))  # each (boxes, 1, ...)
    inv_x = 1.0 / np.where(np.abs(dx) < 1e-9, 1e-9, dx)
    inv_y = 1.0 / np.where(np.abs(dy) < 1e-9, 1e-9, dy)
    tx0, tx1 = (x0 - ox) * inv_x, (x1 - ox) * inv_x
    ty0, ty1 = (y0 - oy) * inv_y, (y1 - oy) * inv_y
    tmin = np.maximum(np.minimum(tx0, tx1), np.minimum(ty0, ty1))
    tmax = np.minimum(np.maximum(tx0, tx1), np.maximum(ty0, ty1))
    hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 0.0)
    t = np.where(hit, tmin, np.inf).min(axis=0)
    return np.minimum(t, np.asarray(max_dist)).reshape(shape)


def ray_circles(ox, oy, ang, cx, cy, radius, max_dist):
    """Distance along each ray to the first circle (agents are circles). Shapes broadcast pairwise."""
    dx, dy = np.cos(ang), np.sin(ang)
    fx, fy = cx - ox, cy - oy
    proj = fx * dx + fy * dy
    perp2 = (fx * fx + fy * fy) - proj * proj
    r2 = radius * radius
    miss = (perp2 > r2) | (proj < 0.0)
    t = proj - np.sqrt(np.maximum(r2 - perp2, 0.0))
    return np.where(miss, np.inf, np.minimum(t, max_dist))


def blocked(ax, ay, bx, by, boxes: np.ndarray) -> bool:
    """Is the segment a->b cut by any box? Used for line of sight and for the map validity gate."""
    seg = math.hypot(bx - ax, by - ay)
    if seg < 1e-6:
        return False
    t = ray_boxes(np.float32(ax), np.float32(ay), np.float32(math.atan2(by - ay, bx - ax)), boxes, seg)
    return bool(float(np.min(t)) < seg - 1e-3)


def outside_circle(x, y, cx, cy, r) -> np.ndarray:
    return (x - cx) ** 2 + (y - cy) ** 2 > r * r


def _resolve_once(px, py, radius, b):
    """One vectorised pass: every body keeps clear of the box it is deepest into.

    Returns (px, py, still): `still` is True when some body is left penetrating, i.e. pushing it out of
    one box put it inside another.
    """
    x0, y0, x1, y1 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    nx, ny = np.clip(px[:, None], x0, x1), np.clip(py[:, None], y0, y1)
    dx, dy = px[:, None] - nx, py[:, None] - ny
    d2 = dx * dx + dy * dy
    inside = (px[:, None] > x0) & (px[:, None] < x1) & (py[:, None] > y0) & (py[:, None] < y1)
    pen = radius * radius - d2
    touch = (pen > 0.0) & ~inside
    rows = np.arange(px.size)[:, None]
    if touch.any():
        k = np.argmax(np.where(touch, pen, -1.0), axis=1)
        d = np.sqrt(np.maximum(d2[rows, k[:, None]], 1e-9))[:, 0]
        shall = touch[np.arange(px.size), k]
        px = np.where(shall, nx[np.arange(px.size), k] + dx[np.arange(px.size), k] / d * radius, px)
        py = np.where(shall, ny[np.arange(px.size), k] + dy[np.arange(px.size), k] / d * radius, py)
    deep = inside.any(axis=1)
    if deep.any():
        dl, dr = px[:, None] - x0, x1 - px[:, None]
        du, dd = py[:, None] - y0, y1 - py[:, None]
        m = np.minimum(np.minimum(dl, dr), np.minimum(du, dd))
        k = np.argmin(np.where(inside, m, np.inf), axis=1)
        i = np.arange(px.size)
        dl_k, dr_k, du_k, dd_k = dl[i, k], dr[i, k], du[i, k], dd[i, k]
        mn = np.minimum(np.minimum(dl_k, dr_k), np.minimum(du_k, dd_k))
        px = np.where(deep & (mn == dl_k), x0[k] - radius, px)
        px = np.where(deep & (mn == dr_k), x1[k] + radius, px)
        py = np.where(deep & (mn == du_k), y0[k] - radius, py)
        py = np.where(deep & (mn == dd_k), y1[k] + radius, py)
    # A body resting exactly at the radius reads as a tiny positive penetration in float32 (144 - 143.9999),
    # so the loop must not re-enter on noise: 1e-3 of depth is the threshold, not "any overlap at all".
    return px, py, bool((pen > 2.0 * radius * 1e-3).any() or deep.any())


def push_out(px, py, radius, boxes: np.ndarray):
    """Resolve circle-against-box penetration, all boxes at once.

    One vectorised pass, because the per-box python loop was the largest single cost of a tick (0.3 of
    1.3 ms) and a bot's fitness is measured in rounds, not ticks. A pass resolves the DEEPEST box per
    body, so a body pushed out of one box straight into another needs another pass: the loop repeats
    only while something is still penetrating, which in play is almost never (habitat lanes are 40 for a
    24-wide body).
    """
    if len(boxes) == 0:
        return px, py
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    px = np.asarray(px, np.float32)
    py = np.asarray(py, np.float32)
    for _pass in range(4):
        px, py, still = _resolve_once(px, py, radius, b)
        if not still:
            break
    return px.astype(np.float32), py.astype(np.float32)


class Habitat:
    """Cover geometry plus the properties that make it playable as a habitat.

    `gen` draws candidate boxes from noise and rejects them against a clearance and a connectivity gate.
    The gate is not cosmetic: the first design for this rewarded the map-maker for a balanced score, and
    the maximum of that reward was a solid wall (0-0 draw). A habitat is only admitted if both spawns are
    reachable from each other and neither spawn is enclosed.
    """

    def __init__(
        self,
        boxes: np.ndarray,
        width: float,
        height: float,
        spawns: np.ndarray,
        look: np.ndarray | None = None,
    ):
        self.boxes, self.width, self.height, self.spawns = boxes, width, height, spawns
        # surface appearance per box: (brightness, contrast) in [0,1]. The floor is its own palette, so a
        # body whose camouflage matches the plate it stands behind is harder to resolve than one on open ground.
        self.look = np.tile(FLOOR_LOOK, (len(boxes), 1)) if look is None else np.asarray(look, np.float32)
        self._grid: np.ndarray | None = None

    def look_at(self, px, py) -> np.ndarray:
        """(n,) points -> (n, 2) brightness, contrast of the surface under each point."""
        px = np.atleast_1d(np.asarray(px, np.float32)).ravel()
        py = np.atleast_1d(np.asarray(py, np.float32)).ravel()
        out = np.tile(FLOOR_LOOK, (len(px), 1))
        if not len(self.boxes):
            return out
        b = self.boxes
        inside = (
            (px[:, None] >= b[None, :, 0])
            & (px[:, None] <= b[None, :, 2])
            & (py[:, None] >= b[None, :, 1])
            & (py[:, None] <= b[None, :, 3])
        )
        hit = inside.any(axis=1)
        out[hit] = self.look[np.argmax(inside[hit], axis=1)]
        return out

    @staticmethod
    def sample(rng: np.random.Generator, width=1000.0, height=1000.0, cover=6, tries=64) -> Habitat:
        """Cover spread around the centre, mirrored through it, painted in terrain zones.

        Three rules, each one a measured defect of the older "central spine plus uniform clutter":

        - **Mirrored.** Every box brings its point reflection through the arena centre. Spawns are already
          point-symmetric and the shrinking zone is centred, so mirroring is what makes two spawns play the
          same map: the old one-sided clutter let the zone clip one side's cover first and favour a spawn by
          geometry alone, which reads in the data as a gene being better than it is.
        - **No central blob.** No box may cover the centre disc and neighbouring boxes keep a lane between
          them, so cover is several pieces to play around instead of one boxy lump the bodies walk around.
        - **Zones with their own palette.** Each mirrored pair is painted from `PALETTES` round-robin, so a map
          carries two or three terrain colours. With one floor colour the camouflage gene was a constant; with
          zones it is a tactic that is right in one patch of the map and wrong in the next.
        """
        margin, radius = 90.0, 26.0
        for _ in range(tries):
            # Spawns sit 340-560 apart, NOT at the arena's opposite corners: at 820 apart with a spine
            # between them and SIGHT 700, no policy ever saw its enemy (measured 0 visible agent-ticks in
            # 6 rounds), so the round was a random walk and fitness could not depend on the genome.
            theta = rng.uniform(0.0, 2.0 * np.pi)
            sep = rng.uniform(340.0, 560.0)
            cx, cy = width / 2, height / 2
            off = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32) * (sep / 2.0)
            spawns = np.round(
                np.clip(
                    np.stack([np.array([cx, cy]) + off, np.array([cx, cy]) - off]),
                    [margin, margin],
                    [width - margin, height - margin],
                ),
                1,
            ).astype(np.float32)
            # One thin slab across the spawn axis, centred on the arena centre so its mirror is itself. It
            # breaks the spawn-to-spawn sight line (uniform boxes almost never do: 0 of 64 draws measured) and
            # is small enough to be walked around, which is the difference between cover and a wall.
            axis = np.abs(np.cos(theta))
            bw, bh = (70.0, 280.0) if axis > 0.5 else (280.0, 70.0)
            boxes: list[Box] = [(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)]
            looks: list[np.ndarray] = [PALETTES[0]]
            for _ in range(cover * 24):
                if len(boxes) >= cover:
                    break
                w, h = rng.uniform(70, 200), rng.uniform(70, 200)
                x = rng.uniform(margin, width - margin - w)
                y = rng.uniform(margin, height - margin - h)
                box = (x, y, x + w, y + h)
                if any(_covers_circle(box, sx0, sy0, radius * 2.5) for sx0, sy0 in spawns):
                    continue  # a spawn buried in cover is not a habitat
                if abs((box[0] + box[2]) / 2 - cx) < 120 and abs((box[1] + box[3]) / 2 - cy) < 120:
                    continue  # the middle keeps only the one slab, so the map is not a boxy blob
                twin = (2 * cx - box[2], 2 * cy - box[3], 2 * cx - box[0], 2 * cy - box[1])
                if min(twin[0], twin[1]) < margin or max(twin[2], twin[3]) > max(width, height) - margin:
                    continue
                if any(_covers_circle(twin, sx0, sy0, radius * 2.5) for sx0, sy0 in spawns):
                    continue
                if any(_overlap(box, b, 40.0) or _overlap(twin, b, 40.0) for b in boxes):
                    continue  # distinct pieces of cover with a lane between them
                zone = PALETTES[len(boxes) % len(PALETTES)]
                boxes.extend([box, twin])
                looks.extend([zone, zone])
            if not boxes:
                continue
            arr = np.asarray(boxes, dtype=np.float32)
            if not _playable(arr, spawns, width, height, radius):
                continue
            area = float(((arr[:, 2] - arr[:, 0]) * (arr[:, 3] - arr[:, 1])).sum())
            if 0.15 <= area / (width * height) <= 0.45:
                return Habitat(arr, width, height, spawns, np.asarray(looks, np.float32))
        return Habitat(np.zeros((0, 4), dtype=np.float32), width, height, spawns)

    @staticmethod
    def open_arena(rng: np.random.Generator, width=1000.0, height=1000.0, cover=2, tries=64) -> Habitat:
        """The first rung of the curriculum: spawns 300-450 apart with a CLEAR sight line.

        On a hidden-spawn map a random genome never met its enemy at all (measured 0 visible agent-ticks in
        6 rounds, 0 hits), so nothing could learn to shoot. Clear sight at 300-450 units makes turn-and-shoot
        solvable in one generation; hidden maps then only have to add the search phase.
        """
        margin = 90.0
        for _ in range(tries):
            theta = rng.uniform(0.0, 2.0 * np.pi)
            sep = rng.uniform(300.0, 450.0)
            off = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32) * (sep / 2.0)
            c = np.array([width / 2, height / 2], dtype=np.float32)
            spawns = np.stack([c + off, c - off])
            spawns = np.round(np.clip(spawns, [margin, margin], [width - margin, height - margin]), 1)
            boxes = []
            for _ in range(cover):
                w, h = rng.uniform(70, 200), rng.uniform(70, 200)
                x, y = rng.uniform(margin, width - margin - w), rng.uniform(margin, height - margin - h)
                boxes.append((x, y, x + w, y + h))
            arr = np.asarray(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
            if blocked(*spawns[0], *spawns[1], arr):
                continue  # cover happened to sit on the sight line; draw again
            px, py = push_out(spawns[:, 0].copy(), spawns[:, 1].copy(), 14.0, arr)
            if not (np.allclose(px, spawns[:, 0]) and np.allclose(py, spawns[:, 1])):
                continue
            return Habitat(arr, width, height, spawns)
        return Habitat(
            np.zeros((0, 4), dtype=np.float32),
            width,
            height,
            np.array([[margin, height / 2], [width - margin, height / 2]], dtype=np.float32),
        )

    def grid(self, n: int = 8) -> np.ndarray:
        """Coarse occupancy the agents see: n*n cells, 1 where the cell centre is inside cover.

        Cached: it is the same grid every tick for every agent, and recomputing it per observation was the
        single largest cost in a round.
        """
        if self._grid is not None and n == 8:
            return self._grid
        xs = (np.arange(n) + 0.5) * self.width / n
        ys = (np.arange(n) + 0.5) * self.height / n
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        gx, gy = gx.reshape(-1), gy.reshape(-1)
        occ = np.zeros(gx.shape, dtype=np.float32)
        for x0, y0, x1, y1 in self.boxes:
            occ += ((gx > x0) & (gx < x1) & (gy > y0) & (gy < y1)).astype(np.float32)
        occ = np.clip(occ, 0.0, 1.0)
        if n == 8:
            self._grid = occ
        return occ


def _overlap(a: Box, b: Box, gap: float = 0.0) -> bool:
    """True when two boxes touch after each has grown by half `gap`, i.e. they leave no lane between them."""
    pad = gap / 2.0
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _covers_circle(box, cx: float, cy: float, r: float) -> bool:
    x0, y0, x1, y1 = box
    return (x0 - r) < cx < (x1 + r) and (y0 - r) < cy < (y1 + r)


def _playable(boxes: np.ndarray, spawns: np.ndarray, width: float, height: float, radius: float) -> bool:
    """A habitat needs hidden spawns and reachable ground.

    Hidden: no spawn-to-spawn sight line, so the round opens with a search phase. Reachable: a flood fill
    on a 32x32 occupancy grid from each spawn must reach the arena centre. The flood fill replaced a
    "sees 3 of 5 probe points" test that rejected 167 of 200 candidates -- a sight-line test is the wrong
    instrument for "is this spawn sealed", and a sealed spawn is the only thing worth rejecting here.
    """
    n = len(spawns)
    for i in range(n):
        for j in range(i + 1, n):
            if not blocked(*spawns[i], *spawns[j], boxes):
                return False
    grid = _occupancy(boxes, width, height, 32)
    for sx, sy in spawns:
        if not _reaches(grid, sx / width, sy / height):
            return False
    px, py = push_out(spawns[:, 0].copy(), spawns[:, 1].copy(), radius + 2.0, boxes)
    return bool(np.allclose(px, spawns[:, 0]) and np.allclose(py, spawns[:, 1]))


def _occupancy(boxes: np.ndarray, width: float, height: float, n: int) -> np.ndarray:
    gx = (np.arange(n) + 0.5) * width / n
    gy = (np.arange(n) + 0.5) * height / n
    gxx, gyy = np.meshgrid(gx, gy, indexing="xy")
    occ = np.zeros((n, n), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        occ |= (gxx > x0) & (gxx < x1) & (gyy > y0) & (gyy < y1)
    return occ


def _reaches(occ: np.ndarray, fx: float, fy: float, min_share: float = 0.6) -> bool:
    """Flood fill from the cell holding (fx, fy); true when it reaches most of the arena's free cells.

    The share, not "does it reach the centre", is the test: the centre cell is usually inside the spine,
    and a sealed spawn shows up as a small pocket far below `min_share`.
    """
    n = occ.shape[0]
    start = (min(int(fy * n), n - 1), min(int(fx * n), n - 1))
    if occ[start]:
        return False
    seen = np.zeros_like(occ)
    stack = [start]
    seen[start] = True
    while stack:
        y, x = stack.pop()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < n and 0 <= nx < n and not occ[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                stack.append((ny, nx))
    free = int((~occ).sum())
    return bool(free > 0 and seen.sum() / free >= min_share)
