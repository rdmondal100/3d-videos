"""The Man Who Buried His Tomatoes. Test shot: the steel box explodes."""

from math import cos, exp, pi, sin
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from engine.animation import walk
from engine.camera import Shot
from engine.characters import CharacterSpec, pose
from engine.core import V, ease, eye3, lathe, lerp, normals, roll, rot, sat, tilt, unit, up
from engine.scene import Scene

START, END = 43.9, 54.3  # narration seconds
BLAST, HAT, SIGN, CHEESE = 47.2, 50.72, 51.42, 53.42
SOUP, STEEL, BRASS, INK = 80, 81, 82, 3


def rgb(value):
    # Surface colour packed into the material number, decoded in desert.glsl.
    r, g, b = (round(int(value[i : i + 2], 16) / 255 * 49) for i in (1, 3, 5))
    return 100000 + r * 2500 + g * 50 + b


CLAY = [rgb(c) for c in ("#e8b27c", "#dd9a68", "#f0c892", "#d98a5f", "#eec7a0")]
WOOD, DARK, TEAL, CREAM = rgb("#8a5433"), rgb("#4a2a2e"), rgb("#2b9c9a"), rgb("#fbeccb")
RED, LEAF, MELON, TERRA = rgb("#e2331f"), rgb("#3f8f3c"), rgb("#4aa055"), rgb("#c4643a")
CHEESE_Y, CACTUS, STRAW = rgb("#ffc935"), rgb("#4f9a5b"), rgb("#e9c46a")

ren = CharacterSpec("Ren", "swept", "#ffd1a4", "#f3ead6", "#c22f4b", hair="#301b2a", ratio=1.06, band=(1.02, 1.10))
wet = CharacterSpec("Wet Ren", "swept", "#f59b6c", "#c9341b", "#a32313", hair="#b52a14", ratio=1.06, band=(1.02, 1.10))
pip = CharacterSpec("Pip", "knit", "#ffdbad", "#2f8f86", "#fff2cf", hat="#f2b035", ratio=1.07, band=(1.03, 1.11))
granny = CharacterSpec("Granny", "swept", "#f3c39b", "#8757a3", "#ffd76a", hair="#e9e4ec", ratio=1.07, band=(1.03, 1.11))
baker = CharacterSpec("Villager", "plain", "#b9774a", "#d9572f", "#ffe3a1", ratio=1.05)


# ---------- building blocks ----------


def outlined(m, p, k, w=0.03, closed=True):
    n = normals(p, closed)
    m.add(p, k, n=n, closed=closed)
    m.add(p + w * n, INK, n=n, closed=closed)


def turned(m, o, r, h, k, n=33, R=eye3, w=0.03):
    outlined(m, lathe(r, h, n) @ R.T + o, k, w)


def blob(m, o, size, k, R=eye3, w=0.025, n=14):
    m.ball(o, size, k, R=R, n=n, m=9)
    m.ball(o, np.asarray(size) + w, INK, R=R, n=n, m=9)


def inked_box(m, o, size, k, R=eye3, w=0.035):
    m.box(o, size, k, 0, R)
    m.box(o, np.asarray(size) + 2 * w, INK, 0, R)


def tube(m, path, r, k, n=11, ink=0.0):
    path = np.asarray(path, float)
    d = unit(np.gradient(path, axis=0))
    x = unit(np.cross(d, [0.0, 0.03, 1.0]))
    z = np.cross(x, d)
    a = np.linspace(0, 2 * pi, n)[None, :, None]
    ring = x[:, None] * np.sin(a) + z[:, None] * np.cos(a)
    r = np.broadcast_to(r, len(path))[:, None, None]
    m.add(path[:, None] + r * ring, k, n=ring)
    if ink:
        m.add(path[:, None] + (r + ink) * ring, INK, n=ring)


def loop(w, d, r, n=6):
    # Rounded rectangle, same winding as lathe().
    pts = []
    for i, (sx, sz) in enumerate([(1, 1), (1, -1), (-1, -1), (-1, 1)]):
        a = i * pi / 2 + np.linspace(0, pi / 2, n)
        pts.append(np.stack((sx * (w / 2 - r) + r * np.sin(a), sz * (d / 2 - r) + r * np.cos(a)), 1))
    pts = np.concatenate(pts)
    return np.vstack((pts, pts[:1]))


def adobe(m, x, z, w, h, d, tone, yaw=0.0, awning=None, dome=False):
    o, R = V(x, 0, z), rot(yaw)
    at = lambda a, b, c: o + R @ V(a, b, c)
    k = CLAY[tone % len(CLAY)]
    rows = [(-0.4, 0), (h * 0.5, 0.05), (h - 0.2, 0.11), (h - 0.05, 0.17), (h, 0.28), (h - 0.05, 0.42), (h - 0.45, 0.46), (h - 0.45, 0.9)]
    q = np.stack([np.insert(loop(w - 2 * s, d - 2 * s, 0.42), 1, y, axis=1) for y, s in rows])
    m.add(q @ R.T + o, k)
    if dome:
        a = np.linspace(0, pi / 2, 9)
        m.shape(at(0, h - 0.5, 0), 0.40 * w * np.cos(a), 0.40 * w * np.sin(a), CREAM)
        m.ball(at(0, h - 0.4 + 0.4 * w, 0), 0.13, BRASS)
    f = d / 2
    arch = ([0.62, 0.62, 0.58, 0.45, 0.25, 0.01], [0, 1.75, 2.05, 2.3, 2.45, 2.5])
    side = -0.22 * w
    m.shape(at(side, 0, f - 0.04), np.add(arch[0], 0.13), np.add(arch[1], [0, 0, 0.05, 0.1, 0.13, 0.14]), CREAM, R=R, n=25, depth=0.16)
    m.shape(at(side, 0, f + 0.01), *arch, DARK, R=R, n=25, depth=0.16)
    for yy, xx in [(h * 0.42, 0.24 * w), (h * 0.76, 0.24 * w), (h * 0.76, -0.24 * w)]:
        if yy < 1.4 or (xx < 0 and yy < 3.2):
            continue
        m.box(at(xx, yy, f - 0.03), (0.98, 1.12, 0.2), CREAM, 0, R)
        m.box(at(xx, yy, f + 0.02), (0.74, 0.88, 0.2), DARK, 0, R)
        for s in (-1, 1):
            m.box(at(xx + s * 0.66, yy, f + 0.03), (0.36, 1.0, 0.12), TEAL, 0, R)
    for i in range(5):
        c = lerp(-0.4, 0.4, i / 4) * w
        m.rod(at(c, h - 0.72, f - 0.3), at(c, h - 0.72, f + 0.34), 0.09, WOOD, 0, 8)
    if awning is not None:
        for i in range(7):
            m.box(at(side + (i - 3) * 0.33, 2.86, f + 0.55), (0.33, 0.07, 1.35), awning if i % 2 else CREAM, 0, R @ tilt(0.36))


def pot(m, o, s=1.0, k=TERRA, w=0.03):
    turned(m, o, np.array([0.01, 0.34, 0.56, 0.66, 0.62, 0.46, 0.38, 0.47, 0.49, 0.40, 0.01]) * s,
           np.array([0, 0, 0.18, 0.48, 0.82, 1.08, 1.17, 1.24, 1.30, 1.30, 1.12]) * s, k, w=w)


def tomato(m, o, r=0.17, R=eye3, w=0.018):
    blob(m, o, (r, r * 0.86, r), RED, R, w, 12)
    m.ball(o + R @ V(0, r * 0.80, 0), (r * 0.5, r * 0.13, r * 0.5), LEAF, R=R, n=8, m=5)


def cactus(m, o, h=3.4, s=1.0):
    a = np.linspace(0, 2 * pi, 41)
    y = np.linspace(0, 1, 13)
    rad = 0.42 * s * np.sqrt(np.clip(1 - np.maximum(0, (y - 0.86) / 0.14) ** 2, 0, 1))
    r = rad[:, None] * (1 + 0.09 * np.cos(10 * a))
    outlined(m, np.stack((r * np.sin(a), np.broadcast_to(h * y[:, None], r.shape), r * np.cos(a)), 2) + o, CACTUS)
    for d, b, l in [(-1, 0.42, 0.34), (1, 0.55, 0.27)]:
        t = np.linspace(0, 1, 14)
        path = np.stack((d * s * (0.25 + 0.8 * np.minimum(1, t * 2.2) ** 0.8), h * (b + l * np.maximum(0, t - 0.3) / 0.7), 0 * t), 1)
        tube(m, path + o, 0.24 * s * np.sqrt(np.clip(1.02 - np.maximum(0, (t - 0.8) / 0.2) ** 2, 0, 1)), CACTUS, 15, 0.03)


def palm(m, o, h=7.5, phase=0.0):
    t = np.linspace(0, 1, 16)
    path = np.stack((1.1 * t**2 * cos(phase), h * t, 1.1 * t**2 * sin(phase)), 1) + o
    tube(m, path, 0.27 - 0.1 * t + 0.03 * (np.arange(16) % 2), WOOD, 11)
    for i in range(11):
        a = i * 2 * pi / 11 + phase
        s = np.linspace(0, 1, 11)
        mid = path[-1] + np.stack((2.9 * s * cos(a), 1.0 * np.sin(s * 2.2) - 1.7 * s**2, 2.9 * s * sin(a)), 1)
        width = (0.44 * np.sin(pi * np.minimum(1, s + 0.06)) ** 0.7)[:, None] * V(-sin(a), 0, cos(a))
        q = np.stack((mid - width - 0.16 * up, mid + 0.05 * up, mid + width - 0.16 * up), 1)
        m.add(q, LEAF if i % 2 else MELON, closed=False)


def stall(m, x, z, yaw, stripe, goods):
    o, R = V(x, 0, z), rot(yaw)
    at = lambda a, b, c: o + R @ V(a, b, c)
    inked_box(m, at(0, 0.62, 0), (2.9, 1.05, 1.1), WOOD, R)
    m.box(at(0, 1.19, 0.03), (3.1, 0.1, 1.3), CREAM, 0, R)
    for a in (-1.4, 1.4):
        for c, h in ((-0.6, 3.7), (0.7, 3.15)):
            m.rod(at(a, 0, c), at(a, h, c), 0.07, WOOD, 0, 8)
    for i in range(9):
        k = stripe if i % 2 else CREAM
        m.box(at((i - 4) * 0.37, 3.42, 0.15), (0.37, 0.08, 2.0), k, 0, R @ tilt(0.36))
        m.ball(at((i - 4) * 0.37, 3.05, 1.09), (0.185, 0.2, 0.045), k, R=R, n=12, m=8)
    rng = np.random.default_rng(int(abs(x * 7 + z * 13)))
    for i in range(3):
        c = (i - 1) * 0.95
        if goods == "pots":
            pot(m, at(c, 1.24, 0), 0.52 + 0.1 * (i % 2), CLAY[i] if i % 2 else TERRA)
            continue
        inked_box(m, at(c, 1.36, 0.05), (0.84, 0.24, 0.92), rgb("#b97a45"), R, 0.02)
        for j in range(9 if goods == "tomatoes" else 4):
            if goods == "tomatoes":
                tomato(m, at(c + (j % 3 - 1) * 0.25, 1.53 + 0.05 * rng.random(), 0.05 + (j // 3 - 1) * 0.27), 0.145, w=0.012)
            else:
                blob(m, at(c + (j % 2 - 0.5) * 0.4, 1.60, 0.05 + (j // 2 - 0.5) * 0.44), (0.22, 0.21, 0.24), MELON, w=0.015)


def bunting(m, z, y=5.6, half=6.4):
    colours = [RED, STRAW, TEAL, CREAM]
    u = np.linspace(-1, 1, 31)
    path = np.stack((half * u, y - 1.0 * (1 - u**2), 0 * u + z), 1)
    tube(m, path, 0.022, DARK, 6)
    for i in range(1, 30):
        tri = np.array([[path[i] - V(0.17, 0, 0), path[i] + V(0.17, 0, 0)], [path[i] - V(0.0, 0.46, 0), path[i] - V(0.0, 0.46, 0)]])
        m.add(tri, colours[i % 4], n=np.broadcast_to(V(0, 0.3, 0.95), (2, 2, 3)), closed=False)


# ---------- the town ----------


def dunes(x, z):
    out = np.maximum(np.maximum(abs(x) - 13, -z - 15), 0)
    grow = 1 - np.exp(-out / 22)
    return grow * (4.2 + 3.4 * np.sin(x * 0.071 + z * 0.043) + 2.1 * np.sin(z * 0.11 - x * 0.034 + 1)) - 0.02


def world(m):
    x = np.concatenate((np.linspace(-190, -24, 45), np.linspace(-20, 20, 27), np.linspace(24, 190, 45)))
    z = np.concatenate((np.linspace(-230, -24, 55), np.linspace(-20, 60, 41)))
    gx, gz = np.meshgrid(x, z)
    q = np.stack((gx, dunes(gx, gz), gz), 2)
    n = normals(q, False)
    m.add(q, 20, n=n * np.sign(n[:, :, 1:2]))
    for x, z, r, h, c in [(-62, -150, 24, 34, "#d98b62"), (-22, -190, 17, 26, "#cf8a6c"), (46, -165, 30, 39, "#d6825a"), (92, -120, 20, 27, "#dd9468"), (-105, -100, 22, 30, "#d6865e")]:
        turned(m, V(x, -2, z), np.array([1.5, 1.32, 1.05, 1.0, 1.04, 0.97, 0.93, 0.5, 0.01]) * r, np.array([0, 0.2, 0.42, 0.62, 0.66, 0.9, 1, 1.02, 1.02]) * h, rgb(c), 23, w=0.0)
    adobe(m, -5.6, -8.5, 5.4, 5.4, 5, 0, 0.12, TEAL)
    adobe(m, 0.9, -11.5, 6.2, 6.8, 5, 2, 0, RED, dome=True)
    adobe(m, 7.2, -8.6, 5.2, 4.9, 5, 1, -0.14, STRAW)
    palm(m, V(-2.5, 0, -6.6), 7.4, 2.6)
    palm(m, V(4.4, 0, -7.2), 8.4, 0.4)
    for i, zz in enumerate((-1.0, 6.2, 13.4, 20.6, 27.8, 35)):
        for s in (-1, 1):
            j = 2 * i + (s > 0)
            adobe(m, s * 10.2, zz, 5.9, 4.7 + 1.25 * ((j * 7) % 3), 5.4, j, -s * pi / 2, [RED, TEAL, STRAW][j % 3], dome=j % 5 == 2)
    kinds = ["tomatoes", "pots", "melons"]
    for i, zz in enumerate((5.0, 11.6, 18.2, 24.8, 31.4)):
        for s in (-1, 1):
            j = 2 * i + (s > 0)
            stall(m, s * 5.75, zz, -s * pi / 2, [RED, TEAL, STRAW, rgb("#d9672b")][j % 4], kinds[j % 3])
    for x, z, h in [(-4.2, -4.6, 3.3), (5.2, -3.9, 2.6), (6.3, 8.4, 3.1), (-6.4, 15, 3.6), (6.5, 21.5, 2.8)]:
        cactus(m, V(x, 0, z), h, 0.9)
    for x, z, s in [(-3.2, -3.6, 1.0), (-2.35, -3.1, 0.65), (4.0, -3.0, 0.9), (-6.3, 8.4, 1), (6.4, 14.8, 1.1), (5.7, 15.4, 0.7)]:
        pot(m, V(x, 0, z), s)
    for z in (13.5, 23.0, 32):
        bunting(m, z)


# ---------- Ren's machine ----------

BOX = V(2.9, 3.5, 2.3)


def machine(m, T):
    heat = ease(44.2, 47.1, T)
    after = max(0.0, T - BLAST)
    shake = 0.055 * heat**2 * (T < BLAST) + 0.07 * exp(-2.2 * after) * (T >= BLAST) + 0.012 * (T >= BLAST)
    o = V(shake * sin(T * 71), 0.18 + 0.4 * shake * abs(sin(T * 53)), 0.6 * shake * sin(T * 64))
    R = roll(0.35 * shake * sin(T * 58))
    puff = 1 + 0.045 * heat * (0.6 + 0.4 * sin(T * 22)) * (T < BLAST)
    w, h, d = BOX * puff
    t = 0.12
    at = lambda *p: o + R @ V(*p)
    for p, s in [((0, h / 2, -d / 2), (w, h, t)), ((-w / 2, h / 2, 0), (t, h, d)), ((w / 2, h / 2, 0), (t, h, d)), ((0, 0.05, 0), (w, t, d)), ((0, h, 0), (w + 0.12, 0.16, d + 0.12))]:
        inked_box(m, at(*p), s, STEEL, R)
    m.box(at(0, h / 2, -d / 2 + 0.09), (w - 0.2, h - 0.2, 0.03), DARK, 0, R)
    for x in (-w / 2, w / 2):
        for z in (-d / 2, d / 2):
            m.rod(at(x, 0, z), at(x, h, z), 0.09, BRASS, 0, 10)
            m.ball(at(x, h + 0.1, z), 0.14, BRASS, n=12, m=8)
            m.box(at(x, -0.08, z), (0.25, 0.2, 0.25), DARK, 0, R)
    # The door is hinged on the left. Ren cracks it, then the soup does the rest.
    bounce = 0.13 * exp(-3 * after) * sin(after * 17)
    a = 0.30 * ease(46.3, 46.75, T) + (2.35 * ease(0, 0.17, after) + bounce if after else 0)
    D = R @ rot(-a)
    hinge = at(-w / 2, 0, d / 2 + 0.09)
    on = lambda x, y, z=0.0: hinge + D @ V(x, y, z)
    inked_box(m, on(w / 2, h / 2), (w - 0.04, h - 0.1, 0.13), STEEL, D)
    for y in (0.42, h - 0.42):
        m.box(on(w / 2, y, 0.08), (w - 0.35, 0.09, 0.05), BRASS, 0, D)
    for y in (0.85, 1.75, 2.65):
        c = on(w - 0.33, y, 0.10)
        pop = min(1.0, after * 6) if after else 0
        if pop < 1:
            inked_box(m, c, (0.32, 0.30, 0.13), BRASS, D, 0.018)
            tube(m, [c + D @ V(0.1 * cos(u), 0.14 + 0.13 * sin(u), 0.02) for u in np.linspace(0, pi, 9)], 0.028, DARK, 7)
    grip = on(w - 0.72, 1.75, 0.27)
    m.rod(on(w - 0.72, 1.37, 0.27), on(w - 0.72, 2.13, 0.27), 0.06, BRASS)
    for y in (1.37, 2.13):
        m.rod(on(w - 0.72, y, 0.04), on(w - 0.72, y, 0.27), 0.05, BRASS)
        m.ball(on(w - 0.72, y, 0.27), 0.08, BRASS, n=10, m=7)
    # The sign rides on two posts until the soup takes it.
    off = max(0.0, T - SIGN)
    c = at(0, h + 0.92, 0.35)
    S = R @ roll(0.05 * sin(T * 31) * heat)
    if off:
        c = c + V(-0.6 * off, 5.6 * off - 4.2 * off**2, 6.4 * off)
        S = rot(0.9 * off) @ tilt(-5.2 * off) @ roll(1.6 * off)
    m.box(c, (3.9, 0.83, 0.1), 50, 0, S)
    m.box(c, (4.06, 0.99, 0.08), CREAM, 0, S)
    m.box(c, (4.14, 1.07, 0.09), INK, 0, S)
    for x in (-1.1, 1.1):
        m.rod(at(x, h, 0.3), at(x, h + 0.62, 0.3), 0.06, BRASS)
    if T < BLAST:
        # Hot leaks at the seams, more of them as the pressure builds.
        for i, (x, y) in enumerate([(w / 2, 0.7), (w / 2, 2.9), (-w / 2, 2.2), (0.4, h)]):
            u = (np.arange(12) / 12 + T * 1.5 + i * 0.3) % 1
            side = np.sign(x) if y < h else 0.2
            p = at(x, y, d / 2 + 0.12) + np.stack((side * (0.1 + 1.0 * u), 0.8 * u + 0.12 * np.sin(9 * u), 0.55 * u), 1)
            m.air.emit(p, 0.06 + 0.26 * u, 0.75 * heat * (1 - u), 2, u)
    return grip


# ---------- soup ----------

CURL = np.array([(-0.75, -0.15), (-0.62, 0.22), (-0.60, 0.55), (-0.32, 0.86), (0.18, 1.02), (0.52, 0.98), (0.50, 1.14), (0.02, 1.33), (-0.75, 1.36), (-1.7, 1.12), (-3.0, 0.78), (-4.6, 0.52)])
_s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(CURL, axis=0), axis=1))]
CURL = PchipInterpolator(_s, CURL)(np.linspace(0, _s[-1], 34))


def front(T):
    u = max(0.0, T - BLAST)
    return 1.25 + 7.3 * u + 1.9 * (1 - exp(-7 * u))


def half_width(z):
    return 1.35 + 3.15 * (1 - np.exp(-np.maximum(0, z - 1.2) / 3.4))


def soup(m, T):
    u = T - BLAST - 0.05  # let the door start moving first
    if u <= 0:
        return
    F, s = front(T), np.linspace(-1, 1, 53)
    amp = 2.55 * min(1, 0.45 + u * 1.6) * (1 + 0.07 * sin(T * 6))
    tail = np.linspace(1, 0, 26)[1:, None]
    d = np.vstack((CURL[:, :1], tail * 0 - 4.6))
    h = np.vstack((CURL[:, 1:], 0.52 + tail * 0))
    z = F + d * amp * 0.72 - 1.5 * s**2 + 0.34 * np.sin(6 * s + 5 * T) + 0.22 * np.sin(15 * s - 7 * T)
    end = z[len(CURL) - 1]
    z[len(CURL) :] = 0.9 + (end - 0.9) * tail
    z = np.maximum(z, 0.9 + 0.001 * np.arange(len(z))[::-1, None])
    y = h * amp * (1 - 0.24 * s**2)
    gush = 1.25 * np.exp(-((z - 0.9) / 1.9) ** 2) * exp(-0.13 * u)
    y = y + gush * (1 - s**2) + 0.10 * np.sin(1.9 * z - 11 * T + 3 * s) + 0.06 * np.sin(7 * s + 3.1 * z + 6 * T)
    y = y * (1 - s**10) - 0.12 * s**10
    x = s * half_width(z) + 0.10 * np.sin(2.3 * z - 5 * T) * s
    q = np.stack((x, y, z), 2)
    n = normals(q, False)
    if n[len(CURL) + 4, 26, 1] < 0:
        q = q[:, ::-1]
        n = normals(q, False)
    m.add(q, SOUP, n=n, closed=False)
    m.add(q + 0.055 * n, INK, n=n, closed=False)
    # Drops thrown off the lip and out of the door.
    rng = np.random.default_rng(11)
    for i in range(110):
        r = rng.random(9)
        born = r[0] * 3.2 if i > 45 else r[0] * 0.22
        life = 0.55 + 0.6 * r[1]
        age = u - born
        if i > 45:
            age = age % 1.15
            born = u - age
        if not 0 < age < life or born < 0:
            continue
        a = (r[2] - 0.5) * 2
        if i <= 45:
            p, v = V(a * 1.1, 0.6 + 2.6 * r[3], 1.3), V(a * 6.5, 3 + 7.5 * r[4], 4 + 11 * r[5])
        else:
            z0 = front(BLAST + born)
            p, v = V(a * half_width(z0) * 0.95, 3.0, z0 - 1.3 * a * a), V(a * 2.2, 1.6 + 4.6 * r[4], 7.6 + 3.8 * r[5])
        q = p + v * age - V(0, 5.4 * age**2, 0)
        if q[1] < 0:
            continue
        w = v - V(0, 10.8 * age, 0)
        size = (0.05 + 0.20 * r[6] ** 2) * (1 - 0.45 * age / life)
        y = unit(w)
        x = unit(np.cross(y, V(0.1, 0, 1)))
        blob(m, q, (size, size * 1.7, size), SOUP, np.column_stack((x, y, np.cross(x, y))), 0.02, 10)
    # Whole tomatoes, melons and Ren's customers' shopping surf on the crest.
    for i in range(17):
        a = ((i * 0.618) % 1 - 0.5) * 1.65
        lag = 0.9 + 2.9 * ((i * 0.37) % 1)
        z0 = F - 1.5 * a * a - lag
        if z0 < 1.6:
            continue
        y0 = amp * (1 - 0.24 * a * a) * float(np.interp(-lag / (amp * 0.72), CURL[::-1][:18, 0], CURL[::-1][:18, 1]))
        o = V(a * half_width(z0), y0 + 0.13 + 0.09 * sin(9 * T + i), z0)
        R = tilt(4 * T + i) @ roll(2.4 * T + i)
        if i % 6 == 4:
            blob(m, o, (0.34, 0.32, 0.38), MELON, R)
        else:
            tomato(m, o, 0.22 + 0.05 * (i % 3), R)
    a = np.arange(46) / 46
    p = np.stack((np.sin(a * 91) * half_width(F) * 0.9, 1.9 + 1.7 * ((a * 7 + T) % 1), F - 5.5 * ((a * 13) % 1)), 1)
    p[:, 2] = np.maximum(p[:, 2], 1.4)
    m.air.emit(p, 0.35 + 0.55 * ((a * 7 + T) % 1), 0.26 * (1 - (a * 7 + T) % 1), 2, a)
    m.uniforms.update(flash=0.5 * exp(-u * 5.5), burst=(0, 1.9, 1.6))


# ---------- people ----------

STAND, FACING = V(2.42, 0, 2.05), -0.12


def fancy_hat(m, o, R, wet_hat=False):
    k = SOUP if wet_hat else rgb("#5b2a86")
    turned(m, o, [0.01, 0.66, 0.70, 0.66, 0.40, 0.39, 0.43, 0.40, 0.01], [0, 0, 0.035, 0.07, 0.09, 0.50, 0.78, 0.83, 0.83], k, 33, R)
    m.shape(o, [0.405, 0.415, 0.415, 0.405], [0.10, 0.11, 0.24, 0.25], BRASS, R=R)


def cheese(m, o, R, s=1.0):
    turned(m, o, np.array([0.01, 0.50, 0.55, 0.55, 0.50, 0.01]) * s, np.array([0, 0, 0.05, 0.31, 0.36, 0.36]) * s, CHEESE_Y, 41, R)
    for i in range(9):
        a = i * 2.4
        m.ball(o + R @ (V(0.55 * sin(a), 0.10 + 0.05 * (i % 4), 0.55 * cos(a)) * s), V(0.075, 0.07, 0.03) * s * (0.7 + 0.2 * (i % 3)), rgb("#d98c12"), R=R @ rot(a), n=10, m=7)
        b = 0.36 * ((i * 0.618) % 1) ** 0.5
        m.ball(o + R @ (V(b * sin(a), 0.36, b * cos(a)) * s), V(0.075, 0.02, 0.075) * s * (0.7 + 0.25 * (i % 3)), rgb("#d98c12"), R=R, n=10, m=5)


def ren_acts(m, T, grip):
    soaked = T > 48.3
    if T < BLAST:
        reach = ease(45.05, 45.5, T)
        look = -0.55 * ease(44.95, 45.3, T)
        rest = STAND + V(-0.46, 1.42, 0.22)
        hand = lerp(rest, grip, reach)
        hip = STAND + V(0.50, 1.62, 0.16)
        head, H = pose(m, T, ren, STAND, yaw=FACING, turn=look + 0.12, nod=-0.05 + 0.05 * sin(T * 3), lean=-0.05 * ease(46.3, 46.7, T),
                       bank=-0.09 * ease(46.3, 46.7, T), hands=[hand, hip],
                       expression="surprised" if T > 46.95 else "blink" if 44.42 < T < 44.52 else "smile", id="ren")
        fancy_hat(m, head + H @ V(-0.03, 0.40, -0.03), H @ roll(0.10) @ tilt(-0.06))
        return
    u = T - BLAST
    wave = 0.12 * sin(13 * T)
    if m.shot == "cheese":
        hit = T - CHEESE
        squash = 0.17 * exp(-7 * hit) * cos(15 * hit) if hit > 0 else 0
        droop = ease(51.9, 52.6, T)
        mood = "blink" if 0 <= hit < 0.24 or 0.52 < hit < 0.62 else "neutral" if hit > 0 else "sad"
        head, H = pose(m, T, wet, STAND, yaw=FACING, turn=0.16 + 0.05 * sin(T * 1.7), nod=0.10 * droop + 0.9 * squash, bob=-0.55 * max(0, squash), expression=mood,
                       hands=[STAND + V(-0.56, 1.35, 0.15), STAND + V(0.56, 1.35, 0.15)], id="ren")
        drench(m, T, head, H)
        fall = min(0.0, hit)
        o = head + H @ V(0, 0.49, 0) + V(0.25 * fall, 9 * fall**2 - 3.2 * fall, 0)
        cheese(m, o, (H @ roll(0.13 + 0.16 * squash)) if hit > 0 else roll(5 * fall + 0.13) @ tilt(3.4 * fall), 1.12)
        if 0 < hit < 0.5:
            for i in range(12):
                a = i * pi / 6
                q = head + V(0, 0.5, 0) + V(cos(a) * 2.6, 1.7 + 0.8 * sin(5 * i), sin(a) * 2.2) * hit - V(0, 7 * hit**2, 0)
                blob(m, q, 0.07 - 0.08 * hit, SOUP, n=9, w=0.015)
        return
    hands = [STAND + V(-0.78, 2.95 + wave, 0.35), STAND + V(0.82, 3.0 - wave, 0.3)]
    push = 0.20 * ease(0, 0.2, u)
    head, H = pose(m, T, wet if soaked else ren, STAND, yaw=FACING, turn=0.07, nod=-0.10, bank=-push, hands=hands, expression="surprised", id="ren")
    if soaked:
        drench(m, T, head, H)
    off = max(0.0, T - HAT)
    o, R = head + H @ V(-0.03, 0.40, -0.03), H @ roll(0.10 - 0.05 * sin(19 * T))
    if off:
        o = o + V(-0.5 * off + 0.35 * sin(6 * off), 5.0 * off - 2.4 * off**2, 2.0 * off)
        R = rot(5 * off) @ roll(0.1 - 3.1 * off) @ tilt(1.7 * off)
        # A geyser under the hat, falling back in a crown of drops.
        rise = 2.1 * ease(0, 0.22, off) * (1 - ease(0.45, 0.95, off))
        if rise > 0.05:
            v = np.linspace(0, 1, 14)
            path = head + V(0, 0.42, 0) + np.stack((0.07 * np.sin(9 * v - 14 * T), rise * v, 0.05 * np.cos(8 * v - 11 * T)), 1)
            width = (0.17 + 0.05 * np.sin(11 * v - 19 * T) + 0.20 * v**4) * np.sqrt(np.clip(1.01 - v**12, 0, 1))
            tube(m, path, width, SOUP, 15, 0.03)
        for i in range(14):
            a, g = i * 2.4, off - 0.12 - 0.02 * (i % 5)
            if 0 < g < 0.75:
                q = head + V(cos(a) * 1.7 * g, 2.0 + (1.6 + 0.5 * (i % 3)) * g - 5.5 * g * g, sin(a) * 1.7 * g)
                blob(m, q, (0.10, 0.15, 0.10), SOUP, n=9, w=0.018)
    fancy_hat(m, o, R)


def drench(m, T, head, H):
    # A lid of soup with drips running down past the ears.
    a = np.linspace(0, 2 * pi, 49)
    face = np.maximum(0, np.cos(a)) ** 2
    low = 0.17 + 0.13 * face - 0.09 * np.sin(7 * a + 1) - 0.05 * np.sin(11 * a)
    v = np.linspace(0, 1, 9)[:, None]
    ang = np.arccos(np.clip(low, -0.4, 0.5) / 0.58) * (1 - v)
    q = np.stack((0.640 * np.sin(ang) * np.sin(a), 0.615 * np.cos(ang), 0.640 * np.sin(ang) * np.cos(a)), 2)
    outlined(m, q @ H.T + head, SOUP, 0.022)
    for i, (x, z) in enumerate([(-0.54, 0.16), (0.55, 0.10), (0.50, 0.26), (-0.50, 0.28)]):
        u = (0.62 * T + 0.29 * i) % 1
        o = head + H @ V(x, 0.05, z) - V(0, 1.9 * u**2, 0)
        blob(m, o, (0.045, 0.045 + 0.05 * u, 0.045), SOUP, n=9, w=0.014)


_plain = CharacterSpec("Neighbour", "swept", "#d79a69", "#3a7fb5", "#ffcf5c", hair="#4a2a1f", ratio=1.05)
CROWD = [(baker, -2.75, 6.0, 0.05), (granny, 1.95, 7.6, 0.00), (pip, 3.0, 6.2, 0.10), (_plain, -1.95, 7.9, 0.03)]


def crowd(m, T):
    for i, (who, x, z, late) in enumerate(CROWD):
        go = BLAST + 0.10 + late
        name = f"crowd{i}"
        if T < go:
            pose(m, T, who, V(x, 0, z), yaw=pi - 0.12 * x, nod=-0.08, id=name)
        elif T < go + 0.30:
            u = (T - go) / 0.30
            o = V(x, 0.75 * sin(pi * u), z)
            A = rot(pi * (1 - ease(0, 1, u)))
            feet = [(o + A @ V(0.2 * d, 0, 0.1 * d), None, A) for d in (-1, 1)]
            pose(m, T, who, o, yaw=pi * (1 - ease(0, 1, u)), feet=feet, hands=[o + A @ V(0.8 * d, 3.1, 0.2) for d in (-1, 1)], expression="surprised", id=name)
        else:
            w = -0.022 * x
            walk(m, T - go - 0.30, who, V(x, 0, z), yaw=w, stride=1.36, cadence=5.35, running=True, turn=0.35 * sin(2.2 * T + 2 * i), expression="surprised", id=name + "-run")


def animate(m, t):
    T = t + START
    grip = machine(m, T)
    soup(m, T)
    ren_acts(m, T, grip)
    if m.shot == "whoosh":
        crowd(m, T)


# ---------- camera ----------


def cam(name, start, keys, **args):
    return Shot(name, start - START, [(k[0] - START, *k[1:]) for k in keys], **args)


def chase():
    keys = [(46.1, (-0.1, 4.3, 14.2), (0.35, 2.1, 0.8), 42), (47.0, (0.0, 4.0, 12.9), (0.35, 2.15, 0.8), 42), (47.35, (0.1, 3.7, 13.4), (0.3, 2.3, 1.6), 48)]
    for T in (47.8, 48.3, 48.8, 49.3, 49.8, 50.4):
        F = front(T)
        keys.append((T, (0.7 * sin(1.5 * (T - 47.8)) + 0.1, 2.5 + 0.12 * (T - 47.8), F + 9.0), (0.05, 2.15, F + 1.0), 54))
    return keys


shots = [
    cam("handle", START, [(43.8, (4.3, 2.35, 11.2), (1.25, 2.75, 1.4), 43), (45.0, (3.7, 2.3, 9.6), (1.5, 2.5, 1.6), 42), (46.3, (2.9, 2.2, 7.6), (1.62, 2.3, 1.8), 41)], sd=0.36),
    cam("whoosh", 46.2, chase(), sd=0.17, fast=((BLAST - START, 48.2 - START),)),
    cam("sign", 50.3, [(50.2, (3.9, 2.3, 11.2), (1.75, 3.5, 1.7), 47), (51.25, (3.2, 2.3, 11.8), (1.35, 3.9, 1.5), 48), (52.0, (2.8, 2.3, 12.4), (0.95, 4.3, 1.5), 50)], sd=0.3),
    cam("cheese", 51.9, [(51.8, (2.75, 2.9, 8.6), (2.40, 2.72, 2.05), 40), (53.4, (2.65, 2.85, 7.9), (2.42, 2.68, 2.05), 40), (54.4, (2.55, 2.85, 7.2), (2.42, 2.64, 2.05), 40)], sd=0.25),
]

cues = [(44.0, "rumble"), (45.45, "click"), (46.35, "click"), (47.2, "thump"), (47.22, "crack"), (47.3, "rumble"), (47.9, "pass"), (48.7, "pass"), (49.5, "pass"), (50.72, "pass"), (51.42, "thump"), (51.5, "pass"), (53.42, "thump"), (53.9, "chime")]

scene = Scene(
    length=END - START,
    shots=shots,
    world=world,
    animate=animate,
    cast=(ren, wet, granny, _plain),  # Pip and the baker stay too far back here to measure
    cues=[(T - START, c) for T, c in cues],
    audio_start=START,
    signs=("", "THE FUTURE OF COLD", "THE FUTURE OF SOUP"),
    shader=Path(__file__).with_name("desert.glsl").read_text(encoding="utf-8"),
)
