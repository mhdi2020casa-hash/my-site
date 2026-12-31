"""Piquage Pro: underlay + tatami maial + bordure satin. 1 pixel = 0.1 mm."""
import math
import cv2
import numpy as np
import pyembroidery as emb


def scan(mask, angle, spacing, step, pull=0):
    """Stouraa dyal l-ghorzat f zawiya 'angle' dakhel l-mask."""
    h, w = mask.shape
    size = int(math.hypot(h, w)) + 4
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    m[:, 2] += (size / 2 - w / 2, size / 2 - h / 2)
    rot = cv2.warpAffine(mask, m, (size, size), flags=cv2.INTER_NEAREST)
    inv = cv2.invertAffineTransform(m)
    paths = []
    for n, y in enumerate(range(0, size, spacing)):
        edges = np.flatnonzero(np.diff(np.r_[0, (rot[y] > 0).astype(np.int8), 0]))
        runs = list(zip(edges[::2] - pull, edges[1::2] + pull))
        back = n % 2 == 1
        for a, b in (runs[::-1] if back else runs):
            xs = [a, *range(int(a) + step // 3 * (n % 3 + 1), int(b) - 5, step), b]
            pts = np.array([[x, y, 1] for x in (xs[::-1] if back else xs)], float)
            paths.append(pts @ inv.T)
    return paths


def border(contour, width=16, spacing=4):
    """Bordure satin 3la l-7achiya (l-3ard 1.6 mm)."""
    c = cv2.approxPolyDP(contour, 2, True)[:, 0].astype(float)
    pts, side = [], 1
    for a, b in zip(c, np.roll(c, -1, axis=0)):
        d = b - a
        length = np.linalg.norm(d)
        if length == 0:
            continue
        normal = np.array([-d[1], d[0]]) / length
        for t in np.arange(0, 1, spacing / 2 / length):
            pts.append(a + d * t + normal * side * width / 2)
            side = -side
    return pts


def pro_dst_pattern(grid, palette, underlay=False, gap=4):
    """grid b pixels dyal 0.2 mm."""
    pat = emb.EmbPattern()
    g = np.array([[-1 if v is None else v for v in row] for row in grid])
    used = []

    def run(pts):
        if len(pts) < 2:
            return
        if pat.stitches and math.dist(pat.stitches[-1][:2], pts[0]) > 25:
            pat.add_command(emb.TRIM)
        pat.add_stitch_absolute(emb.JUMP, *map(float, pts[0]))
        pat.add_stitch_absolute(emb.STITCH, *map(float, pts[0]))
        for p, q in zip(pts, pts[1:]):
            n = max(1, math.ceil(np.linalg.norm(np.subtract(q, p)) / 70))
            for i in range(1, n + 1):
                pat.add_stitch_absolute(emb.STITCH, *map(float, np.add(p, np.subtract(q, p) * i / n)))

    order = sorted(enumerate(palette), key=lambda kc: -sum(bytes.fromhex(kc[1][1:])))
    for k, color in order:
        m = (g == k).astype(np.uint8) * 255
        m = cv2.resize(m, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        m = (cv2.GaussianBlur(m, (7, 7), 0) > 110).astype(np.uint8) * 255
        m = np.pad(m, 20)
        contours, _ = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(m)
        regions = [i for i in range(1, count) if stats[i, 4] >= 200]  # >= 2 mm²
        if not regions:
            continue
        if used:
            pat.add_command(emb.COLOR_CHANGE)
        used.append(color)
        pat.add_thread({"color": int(color[1:], 16)})
        for i in sorted(regions, key=lambda i: stats[i, 0]):
            region = (labels == i).astype(np.uint8) * 255
            ys, xs = np.nonzero(region)
            vals, vecs = np.linalg.eigh(np.cov(np.stack([xs, ys])))
            axis = math.degrees(math.atan2(vecs[1, 1], vecs[0, 1]))
            thick = cv2.distanceTransform(region, cv2.DIST_L2, 3).max() * 2
            if thick <= 60:  # rqi9 (<= 6 mm): satin 3la l-3ard
                for p in scan(region, axis + 90, gap, 70, pull=2):
                    run(p)
                continue
            inner = cv2.erode(region, np.ones((7, 7), np.uint8))
            for p in (scan(inner, axis + 90, 25, 35) if underlay else []):
                run(p)
            for p in scan(region, axis - 30, gap, 35, pull=2):  # tatami
                run(p)
            found, _ = cv2.findContours(region, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            for c in found:
                run(border(c, spacing=gap))
            pat.add_command(emb.TRIM)
    pat.add_command(emb.END)
    return pat, used
