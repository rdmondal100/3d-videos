"""The Man Who Buried His Tomatoes. Scene time is narration time."""

from math import cos, exp, pi, sin
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from engine.animation import walk
from engine.camera import Shot
from engine.characters import CharacterSpec, _material, _skull, pose
from engine.characters.presets import dew
from engine.core import V, ease, eye3, lathe, lerp, normals, roll, rot, sat, tilt, unit, up
from engine.scene import Scene

LENGTH = 89.6
CRUNCH = 57.68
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
    for i in range(3 if goods else 0):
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
            if j == 0:
                continue  # keeps the sun on Dew
            adobe(m, s * 10.2, zz, 5.9, 4.7 + 1.25 * ((j * 7) % 3), 5.4, j, -s * pi / 2, [RED, TEAL, STRAW][j % 3], dome=j % 5 == 2)
    kinds = ["tomatoes", "pots", "melons"]
    for i, zz in enumerate((5.0, 11.6, 18.2, 24.8, 31.4)):
        for s in (-1, 1):
            j = 2 * i + (s > 0)
            if j == 0:
                continue  # leaves room for Dew's corner
            stall(m, s * 5.75, zz, -s * pi / 2, [RED, TEAL, STRAW, rgb("#d9672b")][j % 4], kinds[j % 3])
    for x, z, h in [(-8.6, -3.6, 3.3), (5.2, -3.9, 2.6), (6.3, 8.4, 3.1), (-6.4, 15, 3.6), (6.5, 21.5, 2.8)]:
        cactus(m, V(x, 0, z), h, 0.9)
    for x, z, s in [(-7.4, -2.6, 1.0), (4.0, -3.0, 0.9), (-6.3, 8.4, 1), (6.4, 14.8, 1.1), (5.7, 15.4, 0.7)]:
        pot(m, V(x, 0, z), s)
    for z in (13.5, 23.0, 32):
        bunting(m, z)


# ---------- Ren's machine ----------

BOX = V(2.9, 3.5, 2.3)


def machine(m, T, door=None, heat=None, sign=0.0, label=50, locks=(1, 1, 1), oven=0.0):
    calm = heat is not None
    heat = heat if calm else ease(44.2, 47.1, T)
    blast = 1e9 if calm else BLAST
    after = max(0.0, T - blast)
    shake = 0.055 * heat**2 * (T < blast) + 0.07 * exp(-2.2 * after) * (T >= blast) + 0.012 * (T >= blast)
    o = V(shake * sin(T * 71), 0.18 + 0.4 * shake * abs(sin(T * 53)), 0.6 * shake * sin(T * 64))
    R = roll(0.35 * shake * sin(T * 58))
    puff = 1 + 0.045 * heat * (0.6 + 0.4 * sin(T * 22)) * (T < blast)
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
    a = a if door is None else door
    D = R @ rot(-a)
    hinge = at(-w / 2, 0, d / 2 + 0.09)
    on = lambda x, y, z=0.0: hinge + D @ V(x, y, z)
    inked_box(m, on(w / 2, h / 2), (w - 0.04, h - 0.1, 0.13), STEEL, D)
    for y in (0.42, h - 0.42):
        m.box(on(w / 2, y, 0.08), (w - 0.35, 0.09, 0.05), BRASS, 0, D)
    for y, on_ in zip((2.65, 1.75, 0.85), locks):
        if on_ <= 0:
            continue
        c = on(w - 0.33, y, 0.10)
        pop = min(1.0, after * 6) if after else 0
        if pop < 1:
            inked_box(m, c, np.array((0.32, 0.30, 0.13)) * on_, BRASS, D, 0.018)
            tube(m, [c + D @ V(0.1 * cos(u), 0.14 + 0.13 * sin(u), 0.02) for u in np.linspace(0, pi, 9)], 0.028, DARK, 7)
    grip = on(w - 0.72, 1.75, 0.27)
    if oven > 0:
        inked_box(m, on(1.05, 1.85, 0.08), np.array((1.35, 1.35, 0.06)) * V(oven, oven, 1), BRASS, D, 0.03)
        m.box(on(1.05, 1.85, 0.12), np.array((1.1, 1.1, 0.03)) * V(oven, oven, 1), 46, 0, D)
        for i in range(3):
            m.ball(on(0.62 + 0.43 * i, 0.85, 0.12), 0.13 * oven, RED if i == 1 else DARK, R=D, n=14, m=9)
    m.rod(on(w - 0.72, 1.37, 0.27), on(w - 0.72, 2.13, 0.27), 0.06, BRASS)
    for y in (1.37, 2.13):
        m.rod(on(w - 0.72, y, 0.04), on(w - 0.72, y, 0.27), 0.05, BRASS)
        m.ball(on(w - 0.72, y, 0.27), 0.08, BRASS, n=10, m=7)
    # The sign rides on two posts until the soup takes it.
    off = 0.0 if calm else max(0.0, T - SIGN)
    c = at(0, h + 0.92, 0.35)
    if sign is None:
        return grip
    c = c + sign * up
    S = R @ roll(0.05 * sin(T * 31) * heat)
    if off:
        c = c + V(-0.6 * off, 5.6 * off - 4.2 * off**2, 6.4 * off)
        S = rot(0.9 * off) @ tilt(-5.2 * off) @ roll(1.6 * off)
    m.box(c, (3.9, 0.83, 0.1), label, 0, S)
    m.box(c, (4.06, 0.99, 0.08), CREAM, 0, S)
    m.box(c, (4.14, 1.07, 0.09), INK, 0, S)
    for x in (-1.1, 1.1):
        m.rod(at(x, h, 0.3), at(x, h + 0.62, 0.3), 0.06, BRASS)
    if T < blast:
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


# ---------- props for the rest of the story ----------

CORNER = V(-4.7, 0, 0.6)  # Dew's pot
SPOT = V(0, 0, 47)  # open sand outside town for the inserts
WETSAND, ICY, EGG, ORANGE = rgb("#96623a"), rgb("#a9dbe8"), rgb("#fff3df"), rgb("#ff8a1e")
WATER, WHITE, BLACK, GREEN = rgb("#46b4f2"), rgb("#ffffff"), rgb("#1c1220"), rgb("#6cc04a")
OUTER = (np.array([0.01, 0.70, 0.98, 1.14, 1.12, 1.02, 1.07, 1.07, 0.96, 0.94, 1.02, 0.98, 0.62, 0.01]), np.array([0, 0, 0.30, 0.75, 1.15, 1.38, 1.42, 1.53, 1.53, 1.36, 1.05, 0.50, 0.16, 0.14]))

cook = CharacterSpec("Sun", "plain", "#ffc62e", "#ffc62e", "#ffc62e", cheek="#ff7a2a", ratio=1.05)
flat_hat = CharacterSpec("Farmer", "plain", "#c98f5e", "#7a9a3a", "#f6e2a8", ratio=1.05)
aunt = CharacterSpec("Aunt", "swept", "#a8683f", "#e0a52a", "#d13b52", hair="#1f1720", ratio=1.05)
VILLAGE = [pip, granny, baker, _plain, flat_hat, aunt]


def pop(T, at, d=0.16):
    # 0 -> 1 with one small overshoot.
    u = (T - at) / d
    return 0.0 if u <= 0 else 1 + 0.22 * exp(-2.6 * u) * cos(4.2 * u) - 1.22 * exp(-4.5 * u) * max(0, 1 - u) if u < 4 else 1.0


def eyes(m, o, R, gap=0.12, r=0.09, look=(0, 0), shut=False):
    for d in (-1, 1):
        c = o + R @ V(gap * d, 0, 0)
        if shut:
            m.box(c + R @ V(0, 0, r * 0.4), (r * 1.7, r * 0.3, r * 0.3), BLACK, 0, R)
            continue
        m.ball(c, (r * 1.14, r * 1.24, r * 0.55), BLACK, R=R, n=13, m=9)
        m.ball(c + R @ V(0, 0, r * 0.16), (r, r * 1.1, r * 0.52), WHITE, R=R, n=13, m=9)
        m.ball(c + R @ V(look[0] * r, look[1] * r, r * 0.55), (r * 0.48, r * 0.55, r * 0.2), BLACK, R=R, n=10, m=7)


def sparkle(m, o, s, k=WHITE, a=0.0):
    if s <= 0.01:
        return
    for j in range(2):
        m.ball(o, (s * 0.19, s, s * 0.05), k, R=roll(a + j * pi / 2), n=8, m=7)


def flame(m, o, s, T):
    y = np.linspace(0, 1, 9)
    r = 0.42 * np.sin(pi * np.minimum(1, y * 0.9 + 0.12)) ** 0.8 * (1 - y**3)
    lean = 0.12 * sin(T * 17 + o[0] * 9)
    for q, k in ((1.0, ORANGE), (0.6, rgb("#ffe45c"))):
        p = lathe(r * q, y * q, 14)
        p[:, :, 0] += lean * p[:, :, 1] ** 2
        p[:, :, 2] *= 0.7
        p = p * s + o + (V(0, 0, 0.12 * s) if q < 1 else 0)
        m.add(p, k) if q < 1 else outlined(m, p, k, 0.05 * s)


def thief(m, o, s, T, loot=True, walkf=9.0, face=0.0):
    # A water drop with legs, sneaking off with a piece of heat.
    R = rot(face)
    y = np.array([0, 0.03, 0.18, 0.42, 0.66, 0.86, 1.0, 1.12])
    r = np.array([0.01, 0.20, 0.38, 0.44, 0.34, 0.18, 0.07, 0.005])
    y, r = np.linspace(0, 1.12, 19), PchipInterpolator(y, r)(np.linspace(0, 1.12, 19))
    hop = 0.07 * abs(sin(walkf * T))
    base = o + s * V(0, 0.20 + hop, 0)
    outlined(m, lathe(r, y, 22) * s @ R.T + base, WATER, 0.03 * s)
    m.ball(base + R @ V(-0.17, 0.62, 0.23) * s, V(0.06, 0.10, 0.04) * s, WHITE, R=R @ roll(-0.4), n=9, m=7)
    eyes(m, base + R @ V(0, 0.45, 0.40) * s, R, 0.13 * s, 0.095 * s, (0.3 * sin(T * 5), 0.1))
    for d in (-1, 1):
        foot = o + R @ V(0.16 * d, 0.05 * max(0, d * sin(walkf * T)), 0.10 * d * cos(walkf * T)) * s
        m.rod(foot, base + R @ V(0.13 * d, 0.08, 0) * s, 0.035 * s, BLACK, 0, 7)
        m.ball(foot + R @ V(0, 0.03, 0.05) * s, V(0.075, 0.045, 0.11) * s, BLACK, R=R, n=9, m=6)
        if loot:
            m.rod(base + R @ V(0.36 * d, 0.55, 0.1) * s, base + R @ V(0.16 * d, 1.28, 0.12) * s, 0.032 * s, BLACK, 0, 7)
    if loot:
        flame(m, base + R @ V(0, 1.18, 0.1) * s, 0.75 * s, T)


def sunface(m, o, T, mood="determined", s=1.0):
    who, slot = _material(m, cook, mood)
    H = rot(0.10 * sin(T * 1.7)) @ roll(0.06 * sin(T * 2.3))
    _skull(m, o, H, who, cook, slot)
    for i in range(14):
        a = i * 2 * pi / 14 + 0.35 * T
        d = V(cos(a), sin(a), 0)
        x = V(-sin(a), cos(a), 0)
        long = (0.92 + 0.07 * sin(T * 9 + i * 2)) * s
        tri = np.array([[o + 0.60 * d - 0.11 * x, o + 0.60 * d + 0.11 * x], [o + long * d, o + long * d]]) - V(0, 0, 0.05)
        m.add(tri, ORANGE if i % 2 else 46, n=np.broadcast_to(V(0, 0, 1.0), (2, 2, 3)), closed=False)
    return H


def zeer(m, o, small=0.0, sand=1.0, cloth=None, tomatoes=7, big=0.0, spin=0.0):
    """Pot in pot. small/big lift the pots, sand is its level, cloth lifts the cover."""
    base = o + big * up
    turned(m, base, *OUTER, TERRA, 45, rot(spin))
    for i in range(18):
        a = i * 2 * pi / 18 + spin
        m.ball(base + V(1.145 * sin(a), 0.78 + 0.07 * (i % 2), 1.145 * cos(a)), (0.07, 0.07, 0.03), CREAM, R=rot(a), n=8, m=6)
    if sand > 0:
        y = 0.35 + 1.05 * sand
        rim = 0.94 if sand > 0.85 else 1.0
        m.shape(base, [rim, 0.9, 0.80, 0.70, 0.60], [y, y + 0.05, y + 0.06, y + 0.04, y - 0.05], WETSAND)
        if small is None:
            m.shape(base, [0.62, 0.40, 0.2, 0.01], [y + 0.02, y + 0.20, y + 0.28, y + 0.30], WETSAND)
    if small is not None:
        c = base + V(0, 0.34 + small, 0)
        turned(m, c, OUTER[0] * V(*[0.66] * 14), OUTER[1] * 0.86, CLAY[1], 37)
        for i in range(tomatoes):
            a = i * 2.4
            tomato(m, c + V(0.36 * sin(a) * (i > 0), 1.13 + 0.12 * (i == 0), 0.36 * cos(a) * (i > 0)), 0.2)
    if cloth is not None:
        drape(m, base + V(0, 1.72 + cloth, 0), 0.0)


def drape(m, o, sway, s=1.0, R=eye3):
    a = np.linspace(0, 2 * pi, 57)
    r = np.array([1.24, 1.22, 1.17, 1.06, 0.80, 0.45, 0.01])[:, None]
    y = np.array([-0.62, -0.42, -0.18, -0.04, 0.03, 0.07, 0.08])[:, None]
    f = np.linspace(1, 0, 7)[:, None] ** 2
    rr = r * (1 + 0.06 * f * np.sin(9 * a))
    q = np.stack((rr * np.sin(a) + sway * f, y - 0.10 * f * np.cos(5 * a), rr * np.cos(a)), 2) * s
    outlined(m, q @ R.T + o, ICY)
    m.shape(o, np.array([1.245, 1.235]) * s, np.array([-0.52, -0.42]) * s, WHITE, R=R)


def section(m, o, ys, ro, ri, k, R, s, gap=pi / 2):
    # A thick shell with a slice removed, so the layers show.
    ys, ro, ri = (np.asarray(v, float) for v in (ys, ro, ri))
    fine = np.linspace(ys[0], ys[-1], 27)
    ro, ri, ys = PchipInterpolator(ys, ro)(fine), PchipInterpolator(ys, ri)(fine), fine
    for r, flip in ((ro, 1), (ri, -1)):
        p = lathe(r, ys, 41, 2 * pi - gap)
        n = normals(p, False) * flip
        m.add(p * s @ R.T + o, k, n=n @ R.T, closed=False)
    a = np.linspace(0, 2 * pi - gap, 41)
    top = np.stack([np.stack((r * np.sin(a), 0 * a + ys[-1], r * np.cos(a)), 1) for r in (ro[-1], ri[-1])])
    m.add(top * s @ R.T + o, k, n=np.broadcast_to(up, top.shape), closed=False)
    for ang, sg in ((0, -1), (2 * pi - gap, 1)):
        d = V(sin(ang), 0, cos(ang))
        q = np.stack((ri[:, None] * d + ys[:, None] * up, ro[:, None] * d + ys[:, None] * up), 1)
        m.add(q * s @ R.T + o, k, n=np.broadcast_to(R @ V(cos(ang) * sg, 0, -sin(ang) * sg), q.shape), closed=False)


def zed(m, o, s, R=eye3):
    for p, size, a in [((0, 0.3, 0), (0.5, 0.12, 0.08), 0), ((0, -0.3, 0), (0.5, 0.12, 0.08), 0), ((0, 0, 0), (0.12, 0.72, 0.08), -0.62)]:
        inked_box(m, o + R @ V(*p) * s, np.array(size) * s, WHITE, R @ roll(a), 0.035 * s)


def recline(m, T, o, wake=0.0, yaw=0.0, id="dew", hands=None, mood=None, nod=0.0, turn=0.0):
    # Lying back on the sand against the pot, sitting up as wake goes to 1.
    A = rot(yaw)
    breathe = 0.03 * sin(T * 2.6) * (1 - wake)
    feet = [(o + A @ V(0.24 * d, 0, 1.25), 0) for d in (-1, 1)]
    hip = o + V(0, 0.30, 0)
    if hands is None:
        hands = [hip + A @ V(0.30 * d, 0.62 + breathe, 0.02) for d in (-1, 1)]
    return pose(m, T, dew, o, yaw=yaw, feet=feet, bob=-1.06, lean=lerp(-0.72, -0.10, wake) + breathe, nod=lerp(-0.30, 0.02, wake) + nod, turn=turn,
                hands=hands, expression=mood or ("smile" if wake > 0.3 else "blink"), id=id)


def at_pot(m, T, hands, mood="smile", turn=0.0, nod=0.0, bob=0.0, lean=0.10):
    o = CORNER + V(0, 0, -1.55)
    return pose(m, T, dew, o, hands=[CORNER + V(*h) for h in hands], expression=mood, turn=turn, nod=nod, bob=bob, lean=lean, id="dew-pot")


def toss(T, start, land, a, b, height):
    u = (T - start) / (land - start)
    return None if not 0 <= u <= 1 else lerp(a, b, u) + up * (4 * height * u * (1 - u))


def straw(m, head, H, k=STRAW):
    turned(m, head + H @ V(0, 0.36, -0.02), [0.01, 0.86, 0.90, 0.84, 0.46, 0.42, 0.36, 0.20, 0.01], [0, -0.02, 0.02, 0.06, 0.09, 0.28, 0.40, 0.45, 0.46], k, 37, H, 0.025)


def chef(m, head, H):
    turned(m, head + H @ V(0, 0.30, -0.02), [0.40, 0.43, 0.43, 0.40, 0.60, 0.66, 0.60, 0.36, 0.01], [0, 0.02, 0.34, 0.38, 0.52, 0.72, 0.92, 1.04, 1.06], WHITE, 41, H)


def villager(m, T, i, o, **kw):
    who = VILLAGE[i % 6]
    head, H = pose(m, T, who, o, id=kw.pop("id", f"v{i}"), **kw)
    if who is flat_hat:
        straw(m, head, H)
    return head, H


# ---------- the shots ----------


def act_bury(m, T):
    # Two hard shoves, one tomato each.
    dig = [(1.05, 1.42), (1.72, 2.02)]
    hands = []
    for (a, b), d in zip(dig, (-1, 1)):
        high, low = V(0.75 * d, 2.95 + 0.06 * sin(9 * T + d), 0.05), V(0.36 * d, 1.62, 0.12)
        u = ease(a, b, T)
        hand = lerp(high, low, u) + V(0, 0.14 * sin(16 * T) * ease(2.05, 2.2, T), 0)
        hands.append(hand)
        if T < b + 0.03:
            tomato(m, CORNER + hand + V(0, 0.16, 0.05), 0.23)
        else:
            tomato(m, CORNER + V(0.36 * d, 1.57, 0.34), 0.21)
            for i in range(9):
                g = T - b
                q = CORNER + V(0.36 * d, 1.6, 0.2) + V(1.5 * cos(i * 2.4), 2.3 + 0.8 * (i % 3), 1.5 * sin(i * 2.4)) * g - V(0, 7 * g * g, 0)
                if g < 0.62 and q[1] > 0:
                    m.ball(q, 0.055 + 0.02 * (i % 3), WETSAND, n=8, m=6)
    thud = sum(exp(-9 * (T - b)) * (T > b) for _, b in dig)
    zeer(m, CORNER, small=None)
    at_pot(m, T, hands, "smile", nod=0.14 + 0.18 * thud, bob=-0.10 * thud)


def act_brain(m, T):
    zeer(m, CORNER, small=None)
    for d in (-1, 1):
        tomato(m, CORNER + V(0.36 * d, 1.57, 0.34), 0.21)
    pat = [(-0.42, 1.78 + 0.16 * abs(sin(7 * T)), 0.2), (0.42, 1.78 + 0.16 * abs(cos(7 * T)), 0.2)]
    head, H = at_pot(m, T, pat, "smile", turn=0.25 * sin(2.4 * T), nod=0.05)
    hot = ease(3.9, 4.25, T)
    if hot > 0:
        for d in (-1, 1):
            u = (np.arange(16) / 16 + T * 1.9) % 1
            p = head + (H @ np.stack((d * (0.50 + 1.1 * u), 0.10 + 0.55 * u + 0.05 * np.sin(12 * u), 0 * u))).T
            m.air.emit(p, 0.07 + 0.22 * u, 0.85 * hot * (1 - u), 2, u)
        flame(m, head + H @ V(0, 0.46, 0.05), 0.62 * pop(T, 4.18), T)
    for i, (x, z, k) in enumerate([(-1.75, -3.3, 1), (1.65, -3.5, 0), (0.95, -5.0, 3)]):
        lookat = -0.25 * np.sign(x)
        villager(m, T, k, CORNER + V(x, 0, z), yaw=lookat, turn=0.5 * np.sign(x) * ease(3.2, 3.5, T) * (i < 2), expression="surprised" if i < 2 else "squint",
                 hands=[None, CORNER + V(x + 0.05, 2.62, z + 0.62)] if i == 0 else None)


def act_town(m, T):
    # A lonely plug looking for a socket.
    o = V(0.0, 0, 33.5)
    u = np.linspace(0, 1, 40)
    crawl = 0.5 * (T - 5)
    path = np.stack((-3.4 + 3.4 * u + crawl, 0.12 + 0.55 * np.maximum(0, np.sin((u * 3.2 - T * 1.4) * pi)) * (u > 0.12) * (1 - u) + 1.05 * u**7, 0.30 * np.sin(9 * u - 3 * T)), 1) + o
    tube(m, path, 0.075, BLACK, 9)
    R = rot(0.55 * sin(T * 2.4))
    c = path[-1] + V(0, 0.32, 0)
    inked_box(m, c, (0.80, 0.62, 0.42), WHITE, R)
    for d in (-1, 1):
        m.box(c + R @ V(0.18 * d, 0.48, 0), (0.09, 0.36, 0.14), BRASS, 0, R)
    eyes(m, c + R @ V(0, 0.05, 0.22), R, 0.16, 0.12, (0.4 * sin(T * 2.4), 0.1))
    m.box(c + R @ V(0, -0.20, 0.215), (0.16, 0.035, 0.03), BLACK, 0, R)


def act_melt(m, T):
    stall(m, SPOT[0], SPOT[2], 0, RED, None)
    o = SPOT + V(0, 1.24, 0.1)
    warm, melt = ease(8.7, 9.1, T), ease(9.92, 10.16, T)
    inked_box(m, o + V(0, 0.10, 0), (2.5, 0.2, 1.05), rgb("#b97a45"), w=0.02)
    for i in range(10):
        x, z = (i % 5 - 2) * 0.47, 0.22 - 0.45 * (i // 5)
        r = 0.23
        flat = 1 - 0.86 * melt
        c = o + V(x + 0.012 * warm * (1 - melt) * sin(T * 40 + i), 0.20 + r * 0.86 * flat, z)
        size = (r * (1 + 0.45 * melt), r * 0.86 * flat, r * (1 + 0.45 * melt))
        blob(m, c, size, SOUP if melt > 0.4 else RED, w=0.018)
        m.ball(c + V(0, size[1], 0), (0.11, 0.03, 0.11), LEAF, n=8, m=5)
        if i < 5:
            eyes(m, c + V(0, 0.03, size[2] * 0.93), eye3, 0.075, 0.062 + 0.018 * warm, (0, 0.2 - 0.5 * melt), shut=T < 8.15 or melt > 0.85)
            if melt < 0.5:
                m.ball(c + V(0, -0.10, size[2] * 0.93), (0.028, 0.012 + 0.022 * warm, 0.02), BLACK, n=8, m=5)
        if warm and melt < 0.5 and i < 5:
            s = (T * 1.6 + i * 0.37) % 1
            m.ball(c + V(0.19, 0.16 - 0.26 * s, 0.13), (0.03, 0.045, 0.03), WATER, n=8, m=6)
    if melt > 0:
        g = max(0.0, T - 9.98)
        a = np.linspace(0, 2 * pi, 60)
        rx, rz = 1.32 * melt, 0.60 * melt
        rim = 1 + 0.05 * np.sin(7 * a + 2)
        q = np.stack([np.stack((rx * f * rim * np.sin(a), 0 * a + y, 0.06 + rz * f * rim * np.cos(a)), 1) for f, y in ((1.0, 0.16), (1.03, 0.24), (0.9, 0.29), (0.01, 0.29))])
        outlined(m, q + o, SOUP)
        for i in range(7):
            x = -1.05 + 0.35 * i
            L = min(1.05, (0.5 + 0.45 * ((i * 0.618) % 1)) * 3.0 * g)
            tube(m, [o + V(x, 0.24, 0.56), o + V(x, 0.20, 0.66), o + V(x, 0.05, 0.68), o + V(x, 0.05 - L, 0.70)], [0.10, 0.11, 0.09, 0.075], SOUP, 11, 0.02)
            m.ball(o + V(x, 0.05 - L, 0.70), 0.08, SOUP, n=11, m=8)
        for i in range(16):
            v = V(cos(i * 2.4) * 1.9, 2.2 + 0.9 * (i % 3), 0.7 + sin(i * 2.4))
            q = o + V((i % 5 - 2) * 0.4, 0.3, 0.2) + v * g - V(0, 6 * g * g, 0)
            if g < 0.7 and q[1] > 0:
                blob(m, q, 0.07, SOUP, n=8, w=0.015)
    p = o + np.stack((np.sin(np.arange(24) * 7.1) * 1.1, 0.4 + 1.1 * ((np.arange(24) / 24 + T) % 1), 0 * np.arange(24)), 1)
    m.air.emit(p, 0.12 + 0.2 * ((np.arange(24) / 24 + T) % 1), 0.5 * max(warm * 0.6, melt) * (1 - (np.arange(24) / 24 + T) % 1), 2, np.arange(24) / 24)


def closed_sign(m, c, R, s=1.0):
    q = np.array([[(-0.5, -0.5), (0.5, -0.5)], [(-0.5, 0.5), (0.5, 0.5)]])
    p = np.stack((q[:, :, 0] * 2.5, q[:, :, 1] * 0.72, 0 * q[:, :, 0]), 2) * s
    uv = np.stack((0 * q[:, :, 0], q[:, :, 1], q[:, :, 0] * 0.34), 2)
    m.add((p + V(0, 0, 0.07)) @ R.T + c, 37, n=np.broadcast_to(R[:, 2], p.shape), uv=uv, closed=False)
    inked_box(m, c, np.array((2.66, 0.88, 0.1)) * s, CREAM, R)


def act_closed(m, T):
    stall(m, SPOT[0], SPOT[2], 0, TEAL, None)
    inked_box(m, SPOT + V(0, 1.36, 0.05), (2.2, 0.24, 0.92), rgb("#b97a45"), w=0.02)
    head, H = pose(m, T, aunt, SPOT + V(0, 0, -1.25), expression="sad", nod=0.05 + 0.22 * ease(12.2, 12.8, T), turn=0.5 * sin(1.6 * (T - 10.4)) * (1 - ease(12, 12.4, T)),
                   hands=[SPOT + V(-0.55, 1.62, -0.1), SPOT + V(0.55, 1.62, -0.1)], id="aunt")
    for i, (x, d, start) in enumerate([(-1.7, -1, 11.35), (1.6, 1, 11.65)]):
        o = SPOT + V(x, 0, 2.2 + 0.3 * i)
        who = [granny, _plain][i]
        if T < start:
            pose(m, T, who, o, yaw=pi - 0.5 * d, nod=0.1, id=f"buyer{i}")
        else:
            walk(m, T - start, who, o, yaw=d * 1.75, stride=0.95, cadence=3.1, id=f"buyer{i}-go", expression="neutral")
    if T > 13.1:
        fall = T - 13.36
        drop = 5.5 * max(0.0, -fall) ** 1.3
        swing = 0.24 * exp(-3.5 * fall) * cos(13 * fall) if fall > 0 else 0.1
        c = SPOT + V(0, 2.42 + drop, 1.35)
        for d in (-1, 1):
            m.rod(c + V(d, 0.40, 0), c + V(d, 3.6, -0.1), 0.02, DARK, 0, 6)
        closed_sign(m, c, roll(swing), 0.98)
    # Tumbleweed
    u = T - 12.3
    if u > 0:
        c = SPOT + V(-4.2 + 3.6 * u, 0.55 + 0.45 * abs(sin(4.6 * u)), 3.1)
        for i in range(9):
            R = roll(-5 * u) @ rot(i * 0.7) @ tilt(i * 0.9)
            a = np.linspace(0, 2 * pi, 19)
            tube(m, (np.stack((0.5 * np.cos(a), 0.5 * np.sin(a), 0.09 * np.sin(3 * a)), 1) @ R.T) + c, 0.03, WOOD, 6)


def act_build(m, T):
    big = 2.6 * (1 - ease(14.45, 15.05, T)) ** 2
    small = 2.7 * (1 - ease(15.75, 16.42, T))
    sand = ease(17.0, 18.0, T)
    drops = [18.72 + 0.09 * i for i in range(7)]
    landed = sum(T > d + 0.22 for d in drops)
    lid = None if T < 19.45 else 2.0 * (1 - ease(19.5, 20.15, T))
    zeer(m, CORNER, small=small if T > 15.55 else 9.0, sand=sand, cloth=lid, tomatoes=landed, big=big)
    hands = [V(-0.95, 1.35, 0.35), V(0.95, 1.35, 0.35)]
    if T < 15.25:
        hands = [V(1.12 * d, 1.25 + big, 0.0) for d in (-1, 1)]
    elif T < 16.75:
        g = ease(15.3, 15.6, T) * (1 - ease(16.42, 16.7, T))
        hands = [lerp(V(1.0 * d, 1.5, 0), V(0.70 * d, 1.55 + min(small, 1.9), 0), g) for d in (-1, 1)]
    elif T < 18.25:
        g = ease(16.8, 17.05, T) * (1 - ease(18.0, 18.2, T))
        hands = [V(0.80 * d + 0.12 * sin(7 * T), 1.55 + 0.95 * g + 0.05 * sin(22 * T), 0.1) for d in (-1, 1)]
        for i in range(44):
            u = (T * 2.6 + i * 0.618) % 1
            d = -1 if i % 2 else 1
            if 17.05 < T - 0.3 * u and T < 18.1:
                m.ball(CORNER + V(0.80 * d + 0.12 * sin(7 * T) + 0.09 * sin(i * 5), 2.45 - 1.15 * u * u, 0.1 + 0.09 * cos(i * 7)), 0.05 + 0.02 * (i % 3), WETSAND, n=7, m=5)
    elif T < 19.45:
        hands = [V(0.55 * d, 2.35 + 0.14 * sin(20 * T + d), 0.05) for d in (-1, 1)]
        for i, d in enumerate(drops):
            q = toss(T, d - 0.12, d + 0.22, CORNER + V(0.5 * (-1) ** i, 2.4, 0.05), CORNER + V(0.3 * sin(i * 2.4), 1.45, 0.3 * cos(i * 2.4)), 0.25)
            if q is not None:
                tomato(m, q, 0.2)
    else:
        hands = [V(1.10 * d, 1.62 + lid * 0.95 + 0.1 * abs(sin(9 * T)) * (T > 20.2), 0.15) for d in (-1, 1)]
    down = 0.20 + 0.06 * sin(3 * T)
    at_pot(m, T, hands, "determined" if 15.6 < T < 18.2 else "smile", nod=down, lean=0.14)


def nap(m, T, dream=True):
    zeer(m, CORNER, cloth=0.0)
    o = CORNER + V(1.95, 0, 0.55)
    head, H = recline(m, T, o, yaw=0.30)
    straw(m, head + H @ V(0, -0.02, 0.16), H @ tilt(0.62))
    if dream:
        for i in range(3):
            u = ((T - 20.9) * 0.55 + i / 3) % 1
            if T - 20.9 > i * 0.35:
                zed(m, head + V(0.10 - 0.5 * u + 0.12 * sin(6 * u), 0.75 + 1.7 * u, 0.2), 0.28 + 0.5 * u * (1 - u) * 2, roll(0.25 * sin(5 * u)))


def act_nap(m, T):
    nap(m, T)


def act_lid(m, T):
    nap(m, T)
    clap = 0.10 * abs(sin(9 * T)) * (1 - ease(22.9, 23.1, T))
    show = ease(23.0, 23.25, T)
    o = CORNER + V(-0.30, 0, -1.6)
    c = o + V(0.10, 2.10, 0.70)
    hands = [lerp(c + V(-0.07 - clap, 0, 0), o + V(-0.45, 1.6, 0.25), show), lerp(c + V(0.07 + clap, 0, 0), o + V(0.62, 1.98 + 0.05 * sin(8 * T), 1.0), show)]
    pose(m, T, pip, o, yaw=0.12, turn=0.45 * show - 0.15 * ease(24.2, 24.35, T) * 3, nod=0.10 * sin(11 * T) * (T < 24.36) + 0.12 * show, hands=hands,
         expression="smile" if T < 23.2 or T > 24.3 else "squint", id="pip")


def act_reveal(m, T):
    pull = max(0.0, T - 26.30)
    if T < 26.0:
        nap(m, T, False)
    if pull:
        machine(m, T, door=0.0, heat=0.0, sign=None)
    rise = V(3.2 * pull, 7.0 * pull - 2.0 * pull**2, 3.5 * pull)
    if pull < 0.75:
        a = loop(3.5, 2.9, 0.4, 14)
        n = len(a)
        ripple = 1 + 0.035 * np.sin(np.linspace(0, 2 * pi * 11, n))[:, None]
        rows = [(-0.0, 1.10, 1), (0.9, 1.04, 0.7), (2.2, 1.0, 0.3), (3.75, 0.97, 0.05), (3.95, 0.80, 0), (4.0, 0.01, 0)]
        q = np.stack([np.insert(a * f * (1 + (ripple - 1) * w * 3), 1, y, axis=1) for y, f, w in rows])
        squeeze = 1 - 0.75 * ease(0, 0.6, pull)
        q = q * V(squeeze, 1 - 0.5 * ease(0, 0.6, pull), squeeze) @ roll(-1.2 * pull).T + rise
        outlined(m, q, rgb("#b3203c"))
        m.ball(rise + V(0, 4.0 * (1 - 0.5 * ease(0, 0.6, pull)), 0), 0.2, BRASS)
    tug = lerp(STAND + V(-0.75, 1.9, 0.1), STAND + V(0.3, 3.3, 0.4), ease(26.2, 26.55, T))
    head, H = pose(m, T, ren, STAND, yaw=FACING, turn=0.10, nod=-0.06, hands=[tug, STAND + V(0.50, 1.62, 0.16)], expression="smile", id="ren")
    fancy_hat(m, head + H @ V(-0.03, 0.40, -0.03), H @ roll(0.10))


def act_features(m, T):
    locks = [pop(T, t) for t in (28.22, 28.38, 28.54)]
    drop = 6.0 * max(0.0, 30.18 - T) ** 1.4 if T > 29.3 else None
    grip = machine(m, T, door=0.0, heat=0.0, sign=drop, locks=locks)
    for i in range(3):
        s = T - 26.95 - 0.28 * i
        sparkle(m, V(-0.9 + 0.8 * i, 2.9 - 0.7 * i, 1.55), 0.42 * sin(pi * sat(s / 0.5)), a=s)
    sparkle(m, grip + V(0, 0.25, 0.2), 0.62 * sin(pi * sat((T - 28.98) / 0.55)), a=2 * (T - 29))
    head, H = pose(m, T, ren, STAND, yaw=FACING, turn=-0.5 * ease(27, 27.4, T) + 0.45 * ease(29.8, 30.1, T), nod=-0.28 * ease(29.9, 30.15, T),
                   hands=[STAND + V(-0.62, 2.2 + 0.10 * sin(5 * T), 0.45), STAND + V(0.50, 1.62, 0.16)], expression="smile", id="ren")
    fancy_hat(m, head + H @ V(-0.03, 0.40, -0.03), H @ roll(0.10))


def act_hero(m, T):
    machine(m, T, door=0.0, heat=0.0)
    lift = ease(30.9, 31.15, T)
    head, H = pose(m, T, ren, STAND, yaw=FACING, turn=0.1, nod=-0.10, bob=0.10 * abs(sin(7 * T)) * lift,
                   hands=[STAND + V(-0.72, 1.7 + 1.35 * lift + 0.1 * sin(12 * T), 0.35), STAND + V(0.78, 1.7 + 1.35 * lift - 0.1 * sin(12 * T), 0.3)], expression="smile", id="ren",
                   feet=[(STAND + V(0.2 * d, 0, 0.05 * d), 0) for d in (-1, 1)])
    fancy_hat(m, head + H @ V(-0.03, 0.40, -0.03), H @ roll(0.10))
    rng = np.random.default_rng(5)
    colours = [RED, STRAW, TEAL, WHITE, MELON, rgb("#8757a3")]
    for i in range(90):
        a = rng.random(6)
        g = T - 30.95 - 0.15 * a[5]
        if g > 0:
            side = -1 if i % 2 else 1
            q = V(side * 2.9, 0.6, 2.4) + V(-side * (0.3 + 3.4 * a[0]), 7.5 + 3.2 * a[1], 3.0 * (a[2] - 0.35)) * (1 - exp(-1.6 * g)) / 1.6 * 1.15 - V(0, 1.5 * g * g, 0)
            m.box(q, (0.15, 0.09, 0.015), colours[i % 6], 0, rot(a[3] * 6 + 9 * g) @ tilt(a[4] * 6 + 11 * g))


def act_queue(m, T):
    machine(m, T, door=0.0, heat=0.0)
    for i in range(9):
        o = V(1.35 + 0.18 * sin(i * 2.1), 0, 4.0 + 1.55 * i)
        hop = 0.10 * max(0, sin(6 * T + 1.3 * i))
        head, H = villager(m, T, i + 1, o, yaw=pi + 0.35, turn=0.28 * sin(1.5 * T + i), bob=hop * 0.5, expression="smile",
                           hands=[o + V(0.22, 1.72 + hop, -0.52), o + V(-0.42, 1.72 + hop, -0.36)])
        c = o + V(-0.10, 1.66 + hop, -0.50)
        turned(m, c, [0.01, 0.26, 0.36, 0.38, 0.33, 0.01], [0, 0, 0.26, 0.30, 0.28, 0.2], rgb("#b97a45"), 21, w=0.02)
        for j in range(4):
            tomato(m, c + V(0.15 * cos(j * 1.6), 0.34, 0.15 * sin(j * 1.6)), 0.13, w=0.012) if i % 2 else blob(m, c + V(0.14 * cos(j * 1.6), 0.36, 0.14 * sin(j * 1.6)), 0.15, MELON, w=0.012, n=10)


def act_give(m, T):
    machine(m, T, door=1.95, heat=0.0)
    head, H = pose(m, T, ren, STAND + V(0.5, 0, 0.3), yaw=FACING - 0.2, turn=-0.2, bob=0.06 * abs(sin(8 * T)), expression="smile", id="ren",
                   hands=[STAND + V(-0.15, 2.45 + 0.22 * sin(12 * T), 0.75), STAND + V(1.02, 1.62, 0.46)])
    fancy_hat(m, head + H @ V(-0.03, 0.40, -0.03), H @ roll(0.10))
    rng = np.random.default_rng(3)
    for i in range(46):
        a = rng.random(4)
        melon = i >= 32
        t0 = (34.62 + 0.30 * a[0]) if melon else (33.62 + 0.85 * a[0])
        start = V((3.6 if i % 2 else -3.6) + a[1], 1.4, 4.5)
        end = V(-1.05 + 2.1 * a[2], 0.38 + (0.10 + 0.9 * a[3]) * (i / 46) * 1.6, 0.55 - 1.0 * a[3])
        q = toss(T, t0 - 0.45, t0 + 0.12, start, end, 1.9)
        if q is None and T > t0:
            q = end
        if q is not None:
            R = tilt(5 * min(T, t0 + 0.12) + i)
            blob(m, q, (0.31, 0.29, 0.34), MELON, R, 0.02) if melon else tomato(m, q, 0.21, R)


def act_secret(m, T):
    machine(m, T, door=1.95, heat=0.0)
    g = V(-0.15, 0, 4.4)
    lean = ease(35.72, 36.0, T)
    pullc = ease(36.05, 36.4, T)
    c = lerp(g + V(0.05, 1.85, 0.62), g + V(0.75, 2.05, 0.7), pullc) + V(0.05 * sin(38 * T) * lean * (1 - pullc), 0, 0)
    pose(m, T, granny, g, yaw=0.10, turn=0.35 * lean, nod=0.18 * (1 - lean), expression="sad" if T > 35.6 else "squint", bob=0.02 * sin(8 * T),
         hands=[c + V(-0.55, 0.12, 0), c + V(0.45, 0.12, 0.05) if pullc < 0.5 else g + V(0.6, 1.75, 0.6)], id="granny")
    cheese(m, c, tilt(1.15) @ rot(0.4), 0.98)
    r = g + V(2.35, 0, -0.25)
    head, H = pose(m, T, ren, r, yaw=-0.55, turn=-0.35, expression="smile", bank=0.10 * lean, hands=[lerp(r + V(-0.5, 1.7, 0.3), c + V(0.55, 0.05, 0), lean), None], id="ren")
    fancy_hat(m, head + H @ V(-0.03, 0.40, -0.03), H @ roll(0.10))


def act_sun(m, T):
    grow = ease(36.6, 37.3, T)
    o = SPOT + V(0.10, 3.15 - 0.9 * (1 - grow), 0)
    H = sunface(m, o, T, "smile" if T < 37.36 else "determined")
    drop = 1.6 * max(0.0, 37.62 - T)
    for d in (-1, 1):
        m.ball(o + H @ V(0.15 * d, 0.0 + drop, 0.50), (0.145, 0.105, 0.045), BLACK, R=H, n=17, m=11)
        m.ball(o + H @ V(0.15 * d - 0.05, 0.04 + drop, 0.545), (0.035, 0.02, 0.01), WHITE, R=H @ roll(0.5), n=9, m=6)
    m.box(o + H @ V(0, 0.03 + drop, 0.52), (0.14, 0.03, 0.03), BLACK, 0, H)


def lizard(m, o, T, i, s=1.0):
    f = 2.7
    ph = f * T + 0.33 * i
    hop, foot = abs(sin(pi * ph)), int(np.floor(ph)) % 2 * 2 - 1
    c = o + V(0, 0.55 + 0.42 * hop, 0) * s
    R = roll(0.14 * foot * hop) @ rot(0.15 * sin(3 * T + i))
    g = [GREEN, TEAL, rgb("#d9b93a")][i % 3]
    at = lambda x, y, z: c + R @ (V(x, y, z) * s)
    t = np.linspace(0, 1, 13)
    tube(m, [at(0.95 * u * sin(1.6 * u + 0.6 * sin(5 * T + i)), 0.10 - 0.30 * u, -0.25 - 0.75 * u) for u in t], (0.17 * (1 - t) + 0.015) * s, g, 11, 0.02)
    blob(m, at(0, 0.45, 0), V(0.30, 0.52, 0.27) * s, g, R)
    m.ball(at(0, 0.42, 0.10), V(0.21, 0.42, 0.20) * s, CREAM, R=R)
    blob(m, at(0, 1.12, 0.14), V(0.36, 0.25, 0.42) * s, g, R)
    eyes(m, at(0, 1.33, 0.32), R, 0.20 * s, 0.135 * s, (0, -0.3 if hop < 0.3 else 0.1))
    m.ball(at(0, 1.03, 0.52), V(0.15, 0.045 + 0.05 * hop, 0.05) * s, BLACK, R=R, n=12, m=7)
    for d in (-1, 1):
        down = d == foot
        hip = at(0.18 * d, 0.05, 0)
        toe = at(0.20 * d, -0.45, 0.05) if down else at(0.34 * d, -0.08, 0.42)
        m.leg(toe, (hip + toe) / 2 + V(0.12 * d, 0, 0.12) * s, hip, d, 0.05 * s)
        blob(m, toe + V(0, 0, 0.08) * s, V(0.13, 0.05, 0.19) * s, rgb("#e4572e") if not down else g, w=0.015, n=11)
        hand = at(0.62 * d, 0.95 + 0.25 * hop, 0.12)
        m.leg(hand, at(0.45 * d, 0.55, 0.0), at(0.24 * d, 0.68, 0), d, 0.045 * s)
        m.ball(hand, 0.075 * s, g, n=9, m=7)
        u = (2.2 * T + 0.3 * i + 0.5 * (d > 0)) % 1
        m.ball(at(0.42 * d + 0.4 * u * d, 1.45 + 0.4 * u - 0.7 * u * u, 0.1), V(0.035, 0.055, 0.035) * s, WATER, n=8, m=6)


def act_lizards(m, T):
    for i, (x, z, s) in enumerate([(-0.95, 0.0, 1.05), (0.15, 0.75, 1.15), (1.15, -0.2, 1.0)]):
        lizard(m, SPOT + V(x, 0, z), T, i, s)
    n = np.arange(30)
    u = (n / 30 + 0.8 * T) % 1
    m.air.emit(SPOT + np.stack((np.sin(n * 5.3) * 2.2, 0.1 + 1.0 * u, np.cos(n * 3.1)), 1), 0.10 + 0.2 * u, 0.28 * (1 - u), 2, n / 30)


def act_chicken(m, T):
    o = SPOT + V(0.45, 0, 0)
    inked_box(m, SPOT + V(0, 0.38, 0), (3.3, 0.76, 1.6), rgb("#b97a45"))
    for i in range(3):
        m.box(SPOT + V(0, 0.18 + 0.2 * i, 0.81), (3.2, 0.03, 0.03), DARK)
    push = ease(40.95, 41.25, T) * (1 - ease(41.45, 41.55, T))
    jump = 0.42 * sin(pi * sat((T - 41.48) / 0.34))
    c = o + V(0.02 * push * sin(60 * T), 1.45 - 0.16 * push + jump, 0)
    R = rot(-0.62) @ tilt(0.05 * sin(5 * T))
    q = lambda x, y, z: c + R @ V(x, y, z)
    blob(m, c, (0.55, 0.50 + 0.05 * push, 0.68), WHITE, R)
    for d in (-1, 1):
        blob(m, q(0.50 * d, 0.05 + 0.25 * jump, -0.05), (0.14, 0.30, 0.42), EGG, R @ roll(0.9 * d * (jump + 0.3 * push)))
        m.rod(q(0.18 * d, -0.42, 0.05), V(o[0], 0.78 + jump, 0) + R @ V(0.20 * d, 0, 0.1) + V(0, 0, SPOT[2]), 0.04, ORANGE, 0, 7)
        for a in (-0.5, 0, 0.5):
            f = V(o[0], 0.80 + jump, SPOT[2]) + R @ V(0.20 * d, 0, 0.1)
            m.rod(f, f + R @ V(0.18 * sin(a), 0, 0.18 * cos(a)), 0.03, ORANGE, 0, 6)
    for i in range(4):
        blob(m, q(0.10 * (i - 1.5), 0.42 + 0.05 * i, -0.72), (0.08, 0.34, 0.13), WHITE if i % 2 else EGG, R @ tilt(-0.65) @ roll(0.2 * (1.5 - i)), 0.02, 10)
    h = q(0, 0.72 - 0.10 * push, 0.46)
    blob(m, h, (0.31, 0.36, 0.31), WHITE, R)
    big = 1 + 0.5 * (push + ease(41.45, 41.6, T))
    eyes(m, h + R @ V(0, 0.08, 0.26), R, 0.13, 0.085 * min(big, 1.45), (0, 0), shut=40.3 < T < 40.38)
    m.ball(h + R @ V(0, -0.06, 0.34), (0.10, 0.07 + 0.03 * push, 0.17), ORANGE, R=R, n=12, m=8)
    m.ball(h + R @ V(0, -0.21, 0.28), (0.06, 0.12, 0.05), RED, R=R, n=10, m=7)
    for i in range(3):
        m.ball(h + R @ V(0, 0.38 + 0.05 * (i == 1), 0.12 - 0.12 * i), (0.055, 0.12, 0.09), RED, R=R, n=10, m=7)
    # The egg lands in an egg cup with a spoon ready.
    cup = SPOT + V(-1.05, 0.76, 0.32)
    turned(m, cup, [0.01, 0.24, 0.22, 0.07, 0.07, 0.22, 0.27, 0.24, 0.01], [0, 0, 0.05, 0.10, 0.20, 0.32, 0.48, 0.46, 0.34], TEAL, 27, w=0.02)
    m.rod(cup + V(-0.36, 0.03, 0.2), cup + V(-0.30, 0.62, 0.05), 0.025, BRASS)
    m.ball(cup + V(-0.30, 0.68, 0.05), (0.08, 0.11, 0.03), BRASS)
    e = toss(T, 41.42, 41.66, q(0, -0.1, -0.7), cup + V(0, 0.62, 0), 0.55)
    if T > 41.66:
        e = cup + V(0, 0.62, 0)
    if e is not None:
        blob(m, e, (0.21, 0.28, 0.21), EGG, w=0.02)
        n = np.arange(14)
        u = (n / 14 + 1.2 * T) % 1
        m.air.emit(e + np.stack((0.10 * np.sin(8 * u + n), 0.25 + 0.95 * u, 0 * u), 1), 0.07 + 0.17 * u, 0.85 * (1 - u), 2, n / 14)


def act_cactus(m, T):
    o = SPOT + V(0, 0, 0)
    droop = 0.10 * sin(2.4 * T)
    cactus(m, o, 3.3, 1.35)
    f = o + V(0, 2.42, 0.56)
    eyes(m, f, eye3, 0.20, 0.15, (0.5 * sin(1.7 * T), 0.35))
    for d in (-1, 1):
        inked_box(m, f + V(0.21 * d, 0.27, 0.06), (0.24, 0.045, 0.04), BLACK, roll(-0.38 * d), 0.004)
    m.ball(f + V(0, -0.36, 0.03), (0.11, 0.05 + 0.055 * abs(sin(9 * T)), 0.05), BLACK, n=12, m=8)
    for i in range(6):
        u = (1.1 * T + i * 0.381) % 1
        a = -1.0 + 0.4 * i
        m.ball(o + V(0.60 * sin(a), 2.9 - 1.5 * u, 0.62 * cos(a)), (0.05, 0.075, 0.05), WATER, n=8, m=6)
    s = pop(T, 43.10, 0.2)
    c = o + V(1.42 + droop, 3.35, 0.25)
    m.rod(o + V(1.42, 2.4, 0.15), c + V(0, 0.95 * max(s, 0.15), 0), 0.045, WOOD)
    if s > 0.03:
        a = np.linspace(0, 2 * pi, 49)
        rr = np.array([1.75, 1.70, 1.2, 0.6, 0.01])[:, None] * s
        yy = np.array([-0.62, -0.52, -0.18, 0.02, 0.08])[:, None] + 0.98
        scallop = 1 - 0.05 * np.abs(np.sin(4 * a)) * np.linspace(1, 0, 5)[:, None]
        q = np.stack((rr * scallop * np.sin(a), np.broadcast_to(yy, (5, 49)), rr * scallop * np.cos(a)), 2)
        R = roll(0.32)
        top = c - V(0.55 * s, 0.35, 0)
        for j in range(8):
            m.add(q[:, j * 6 : j * 6 + 7] @ R.T + top, RED if j % 2 else CREAM, closed=False)
        n = normals(q)
        m.add((q + 0.035 * n) @ R.T + top, INK, n=n @ R.T)


# The explosion keeps its own staging.


def act_handle(m, T):
    ren_acts(m, T, machine(m, T))


def act_whoosh(m, T):
    ren_acts(m, T, machine(m, T))
    soup(m, T)
    crowd(m, T)


def act_sign(m, T):
    ren_acts(m, T, machine(m, T))
    soup(m, T)


act_cheese = act_sign


def soaked_ren(m, T, o, yaw=FACING, id="ren", **kw):
    head, H = pose(m, T, wet, o, yaw=yaw, id=id, **kw)
    drench(m, T, head, H)
    cheese(m, head + H @ V(0, 0.49, 0), H @ roll(0.13), 1.12)
    return head, H


def act_silence(m, T):
    machine(m, T)
    a = np.linspace(0, 2 * pi, 90)
    rows = []
    for f, y in ((1.0, 0.0), (1.015, 0.10), (0.96, 0.19), (0.90, 0.20)):
        w = 1 + 0.05 * np.sin(9 * a) + 0.035 * np.sin(17 * a + 1)
        rows.append(np.stack((4.7 * f * w * np.sin(a), 0 * a + y + 0.02 * np.sin(5 * a + 3 * T) * (f < 1), 6.4 + 5.6 * f * w * np.cos(a)), 1))
    outlined(m, np.stack(rows), SOUP, 0.04)
    x, z = np.meshgrid(np.linspace(-1, 1, 41), np.linspace(1, -1, 41))
    keep = np.maximum(1, np.hypot(x, z) / 0.93)
    top = np.stack((4.7 * x / keep, 0.205 + 0.012 * np.sin(9 * x + 2 * T) * np.cos(7 * z), 6.4 + 5.6 * z / keep), 2)
    m.add(top, SOUP, n=np.broadcast_to(up, top.shape), closed=False)
    soaked_ren(m, T, STAND, expression="neutral", turn=0.05)
    rng = np.random.default_rng(9)
    for i in range(16):
        x, z = rng.uniform(-3.4, 3.4), rng.uniform(3, 10.5)
        blob(m, V(x, 0.28, z), (0.34, 0.3, 0.36), MELON, w=0.02) if i % 4 == 0 else tomato(m, V(x, 0.28 + 0.02 * sin(3 * T + i), z), 0.24)
    u = T - 54.1
    tomato(m, V(-2.4 + 2.6 * u, 0.42, 6.5), 0.26, roll(-9 * u))


def act_wake(m, T):
    zeer(m, CORNER, cloth=None if T > 56.02 else 0.0)
    lift = ease(56.0, 56.45, T)
    o = CORNER + V(1.95, 0, 0.55)
    wake = ease(55.4, 55.85, T)
    if T < 55.95:
        head, H = recline(m, T, o, wake=wake, yaw=0.30, turn=-0.3 * wake, nod=-0.05 * wake)
        straw(m, head + H @ V(0, -0.02 + 0.10 * wake, 0.16 * (1 - wake)), H @ tilt(0.62 * (1 - wake)))
        return
    hand = CORNER + V(-0.1 + 1.0 * lift, 1.85 + 1.35 * lift, 0.2)
    if lift > 0:
        drape(m, CORNER + V(1.15 * lift, 1.72 + 1.30 * lift, 0.1), 0.3 * sin(9 * T) * lift, 1 - 0.18 * lift, roll(-0.75 * lift))
    grab = ease(56.55, 56.85, T)
    other = lerp(CORNER + V(-0.95, 1.7, 0.3), CORNER + V(-0.45, 2.15, 0.35), grab)
    if grab > 0.3:
        tomato(m, other + V(0, 0.18, 0.06), 0.25)
    head, H = at_pot(m, T, [other - CORNER, hand - CORNER + V(0.2, 0.05, 0)], "smile", turn=-0.12, nod=0.14)
    straw(m, head, H)


def act_crunch(m, T):
    zeer(m, CORNER)
    up_ = ease(57.0, 57.5, T)
    bite = max(0.0, T - CRUNCH)
    chew = sin(24 * T) * (0.15 < bite < 0.75)
    o = CORNER + V(0, 0, -1.55)
    hold = lerp(V(-0.45, 2.15, 0.35), V(-0.20, 2.40, -0.62), up_ * (1 - 0.55 * ease(0.1, 0.35, bite)))
    mood = "surprised" if up_ > 0.5 and bite < 0.05 and T > 57.35 else "blink" if bite < 0.75 and bite > 0.03 else "smile"
    head, H = at_pot(m, T, [hold, V(0.62, 1.70 + 0.9 * ease(58.9, 59.1, T), 0.1 + 0.2 * ease(58.9, 59.1, T))], mood, nod=0.05 + 0.05 * chew - 0.12 * ease(58.2, 58.5, T), bob=0.02 * chew)
    straw(m, head, H)
    c = CORNER + hold + V(0, 0.18, 0.05)
    tomato(m, c, 0.26)
    if bite > 0:
        for i in range(4):
            m.ball(c + V(-0.10 + 0.07 * i, 0.12 + 0.05 * sin(i * 2), 0.17), (0.075, 0.09, 0.07), rgb("#ffb08a"), n=10, m=7)
        for i in range(14):
            q = c + V(1.6 * cos(i * 2.4), 1.4 + 0.7 * (i % 3), 0.9 + 0.8 * sin(i * 2.4)) * bite - V(0, 5 * bite**2, 0)
            if bite < 0.6:
                blob(m, q, 0.045, RED if i % 3 else WHITE, n=8, w=0.01)
    for i, t0 in enumerate([58.33, 58.45, 58.78, 58.9, 59.18, 59.3]):
        s = T - t0
        p = head + V((-1.0, 1.0, -0.85, 0.95, -0.55, 0.62)[i], (0.5, 0.75, -0.1, 0.1, 0.95, 1.05)[i], 0.2)
        sparkle(m, p, 0.38 * sin(pi * sat(s / 0.6)), ICY if i % 2 else WHITE, 1.5 * s)


def act_what(m, T):
    zeer(m, CORNER)
    lean = ease(59.8, 60.1, T)
    head, H = at_pot(m, T, [(-0.62, 1.7, 0.1), (0.1, 2.35 + 0.08 * sin(9 * T), -0.35)], "smile", turn=0.35, nod=0.04)
    straw(m, head, H)
    tomato(m, CORNER + V(0.1, 2.53 + 0.08 * sin(9 * T), -0.32), 0.24)
    o = CORNER + V(1.85, 0, -0.35)
    look = -0.75 * ease(61.0, 61.2, T)
    soaked_ren(m, T, o, yaw=-0.28, lean=0.10 * lean, turn=0.25 + look, nod=0.10 * lean + 0.10 * ease(61.0, 61.3, T), expression="surprised" if T < 61.4 else "squint",
               hands=[o + V(-0.65, 2.2 + 0.35 * lean, 0.55), o + V(0.72, 2.2 + 0.35 * lean, 0.4)])


def act_shower(m, T):
    c = SPOT + V(-0.95, 0, -0.9)
    for i in range(7):
        for j in range(8):
            m.box(c + V((i - 3) * 0.62, 0.32 + j * 0.62, -0.75), (0.58, 0.58, 0.12), TEAL if (i + j) % 2 else CREAM)
    m.box(c + V(0, 2.5, -0.84), (4.5, 5.1, 0.1), WHITE)
    tube(m, [c + V(-1.2, y, -0.6 + z) for y, z in ((0.9, 0), (2.5, 0), (4.2, 0), (4.55, 0.15), (4.65, 0.6), (4.55, 0.85))], 0.07, BRASS, 10, 0.02)
    tube(m, [c + V(-1.2, 4.62, 0.0), c + V(-0.7, 4.68, 0.25), c + V(0.0, 4.55, 0.4), c + V(0, 4.35, 0.4)], 0.07, BRASS, 10, 0.02)
    turned(m, c + V(0, 4.12, 0.4), [0.01, 0.46, 0.44, 0.12, 0.09, 0.01], [0, 0, 0.07, 0.2, 0.3, 0.3], BRASS, 27)
    m.shape(c + V(0, -0.02, 0.4), [1.25, 1.27, 1.1, 0.01], [0, 0.08, 0.10, 0.10], ICY)
    step = ease(62.55, 63.15, T)
    o = lerp(c + V(0, 0, 0.4), SPOT + V(0.75, 0, 0.75), step)
    n = 74
    for i in range(n):
        u = (2.3 * T + i * 0.618) % 1
        a, r = i * 2.4, 0.42 * ((i * 0.37) % 1) ** 0.5
        q = c + V(r * cos(a) * (1 + 0.6 * u), 4.05 - 3.95 * u, 0.4 + r * sin(a) * (1 + 0.6 * u))
        if step < 0.45 and q[1] < 3.6 and r < 0.36:
            q = q + V(0.65 * cos(a), 0, 0.65 * sin(a)) * sat((3.6 - q[1]) * 1.6)
        m.ball(q, (0.022, 0.10, 0.022), WATER, n=6, m=5)
    cold = ease(64.15, 64.4, T)
    jit = 0.035 * cold * sin(75 * T)
    who = CharacterSpec("Cold Pip", "knit", "#b9d3e6", "#2f8f86", "#fff2cf", hat="#f2b035", cheek="#7fb0dd", ratio=1.07, band=(1.03, 1.11)) if cold > 0.5 else pip
    ph = 3 * step
    feet = None
    if step < 1:
        feet = [(o + V(0.19 * d, 0.22 * max(0, d * sin(pi * ph)), 0.05 * d), None) for d in (-1, 1)]
    hug = cold
    hands = [lerp(o + V(0.55 * d, 1.55, 0.15), o + V(-0.22 * d, 2.05, 0.40), hug) + V(jit, 0, 0) for d in (-1, 1)]
    head, H = pose(m, T, who, o + V(0, 0, 0), feet=feet, hands=hands, turn=0.05 + jit * 3, bank=jit, nod=0.02, bob=-0.08 * cold,
                   expression="smile" if T < 64.2 else "surprised", id="pip")
    hip = o + V(0, 1.36, 0)
    m.shape(hip, [0.36, 0.44, 0.455, 0.42, 0.40], [-0.22, -0.18, 0.2, 0.62, 0.60], WHITE, n=41, depth=0.88)
    for y in (0.0, 0.12):
        m.shape(hip, [0.462, 0.464], [y, y + 0.05], RED, n=41, depth=0.88)
    for i in range(12):
        u = (1.3 * T + i * 0.618) % 1
        a = i * 0.9
        q = head + V(0.55 * sin(a), 0.05 - 2.6 * u * u, 0.50 * cos(a))
        m.ball(q, (0.035, 0.055, 0.035), WATER, n=8, m=6)
    if cold:
        for d in (-1, 1):
            for j in range(3):
                x = head + V(d * (0.75 + 0.14 * j), 0.05 + 0.03 * sin(60 * T), 0.1)
                tube(m, [x + V(0.05 * d * sin(5 * v), 0.42 * v - 0.2, 0) for v in np.linspace(0, 1, 9)], 0.022, WHITE, 6)


def act_steal(m, T):
    # Skin seen from a drop's point of view.
    o = SPOT
    skin = rgb("#ff9f86")
    m.ball(o + V(0, -2.35, 0), (6.5, 2.9, 4.2), skin, n=61, m=31)
    top = lambda x, z: 2.9 * np.sqrt(max(0.0, 1 - (x / 6.5) ** 2 - (z / 4.2) ** 2)) - 2.35
    for i, (x, z) in enumerate([(-1.55, 0.9), (0.0, 1.45), (1.5, 0.8), (-0.75, -0.3), (0.85, -0.4)]):
        grab = 65.95 + 0.07 * i
        go = 66.42 + 0.10 * i
        y = top(x, z)
        base = o + V(x, y, z)
        lift = max(0.0, T - go)
        if T < grab:
            flame(m, base + V(0.42, 0, 0), 0.55, T)
        s = 0.95 * (1 - 0.35 * sat(lift / 1.2))
        thief(m, base + V(0.18 * sin(4 * lift), 2.6 * lift**1.3, 0), s, T + i, loot=T > grab, walkf=9 if lift == 0 else 14, face=0.2 * sin(T * 2 + i))
        if lift:
            n = np.arange(12)
            u = (n / 12 + 1.7 * T) % 1
            m.air.emit(base + np.stack((0.2 * np.sin(n * 3), 2.6 * lift**1.3 - 0.7 * u, 0.2 * np.cos(n * 3)), 1), 0.08 + 0.13 * u, 0.6 * (1 - u), 2, n / 12)


def act_cutaway(m, T):
    s = 1.42
    o = SPOT + V(0, 0.12, 0)
    R = rot(pi / 2)
    half = dict(gap=pi)
    y = np.array([0.0, 0.12, 0.34, 0.75, 1.15, 1.42, 1.58])
    section(m, o, y, [0.72, 0.86, 1.04, 1.20, 1.18, 1.10, 1.14], [0.01, 0.74, 0.93, 1.09, 1.07, 0.99, 1.02], TERRA, R, s, **half)
    section(m, o, [0.12, 0.34, 0.75, 1.15, 1.42], [0.74, 0.93, 1.09, 1.07, 0.98], [0.01, 0.40, 0.74, 0.73, 0.68], WETSAND, R, s, **half)
    section(m, o + V(0, 0, 0.02), [0.34, 0.46, 0.75, 1.15, 1.42, 1.70], [0.50, 0.66, 0.74, 0.73, 0.67, 0.72], [0.01, 0.54, 0.64, 0.63, 0.58, 0.62], CLAY[2], R, s, **half)
    # Water creeping outwards through the sand and the clay.
    for i in range(30):
        u = (0.42 * T + i * 0.618) % 1
        d = -1 if i % 2 else 1
        yy = 0.42 + 0.92 * ((i * 0.37) % 1)
        m.ball(o + V(d * (0.74 + 0.46 * u), yy + 0.03 * sin(6 * u + i), 0.03) * s, V(0.042, 0.055, 0.03) * sin(pi * u) ** 0.5, WATER, n=9, m=7)
    for i, (x, yy, z) in enumerate([(0.0, 0.66, 0.12), (-0.36, 0.72, -0.12), (0.36, 0.72, -0.12), (0.0, 1.05, 0.02), (-0.32, 1.10, -0.20), (0.32, 1.10, -0.20), (0, 1.38, -0.22)]):
        c = o + V(x, yy + 0.008 * sin(3 * T + i), z) * s
        tomato(m, c, 0.27)
        if i in (0, 3):
            eyes(m, c + V(0, 0.04, 0.245), eye3, 0.08, 0.065, (0, 0.1), shut=(T * 0.7 + i) % 1 < 0.06)
            tube(m, [c + V(0.075 * v, -0.07 - 0.03 * (1 - v * v), 0.255) for v in np.linspace(-1, 1, 7)], 0.013, BLACK, 6)
    drape(m, o + V(0, 1.80, -0.42) * s + V(0, 0.9 * (1 - ease(67.2, 67.45, T)), 0), 0, 0.88)
    # Water seeping out through the clay as beads, then marching off with the heat.
    for i in range(26):
        a = 1.0 + 4.3 * ((i * 0.618) % 1)
        u = (0.55 * T + i * 0.381) % 1
        yy = 0.35 + 0.85 * ((i * 0.37) % 1)
        r = 1.17 * s
        m.ball(o + V(r * sin(a), (yy - 0.10 * u) * s, r * cos(a)), V(0.05, 0.075, 0.05) * sin(pi * u) ** 0.5, WATER, n=8, m=6)
    for i in range(10):
        t0 = 68.95 + 0.21 * i
        g = T - t0
        if g <= 0:
            continue
        d = -1 if i % 2 else 1
        p = o + V(d * (1.62 - 0.35 * min(g, 1.0) + 0.12 * sin(3 * g + i)), 0.55 + 0.8 * ((i * 0.37) % 1) + 1.75 * g, 0.95 + 0.25 * sin(i * 2))
        thief(m, p, 0.62 * min(1, g / 0.15) * max(0.25, 1 - 0.28 * g), T + i, walkf=13, face=-0.3 * d)
    n = np.arange(40)
    u = (n / 40 + 0.55 * T) % 1
    d = np.where(n % 2, 1, -1)
    m.air.emit(o + np.stack((d * (1.65 + 0.35 * u), 0.6 + 3.6 * u, 0.4 * np.sin(n * 5.0)), 1), 0.12 + 0.24 * u, 0.42 * (1 - u) * ease(67.8, 68.6, T), 2, n / 40)


def act_cooked(m, T):
    machine(m, T, door=2.2, heat=0.35 + 0.35 * ease(72.8, 74, T), locks=(0, 0, 0))
    hot = ease(72.9, 74.0, T)
    for i in range(24):
        x, y, z = -1.05 + 0.42 * (i % 6), 0.36 + 0.40 * (i // 6), 0.50 - 0.16 * (i // 6)
        c = V(x + 0.03 * hot * sin(33 * T + i), y + 0.07 * hot * abs(sin(15 * T + 1.7 * i)), z)
        tomato(m, c, 0.215)
        if i in (1, 4, 8, 13, 16):
            eyes(m, c + V(0, 0.03, 0.2), eye3, 0.07, 0.06, (0, 0.5), shut=False)
    flood = ease(73.0, 74.0, T)
    if flood > 0:
        gx, gz = np.meshgrid(np.linspace(-1.34, 1.34, 25), np.linspace(0.95, -0.95, 13))
        gy = 0.2 + 1.35 * flood + 0.05 * np.sin(5 * gx + 9 * T) + 0.04 * np.sin(8 * gz - 7 * T)
        q = np.stack((gx, gy, gz), 2)
        m.add(q, SOUP, n=normals(q, False), closed=False)
        wall = np.stack((np.stack((gx[0], 0 * gx[0] + 0.14, gz[0]), 1), q[0]))
        m.add(wall, SOUP, n=np.broadcast_to(V(0, 0, 1.0), wall.shape), closed=False)
        for i in range(9):
            u = (1.6 * T + i * 0.37) % 1
            m.ball(V(-1.1 + 0.28 * i, 0.2 + 1.35 * flood + 0.03, 0.5 * sin(i * 2.0)), 0.13 * u, SOUP, n=11, m=8)
    s = V(-1.0, 6.05, 1.9)
    sunface(m, s, T, "determined", 1.0)
    for i in range(12):
        u = (1.15 * T + i / 12) % 1
        a = (i % 4 - 1.5) * 0.34
        p = lerp(s + V(0.6, -0.55, 0), V(0.25 + a * 1.6, 1.9 - 0.2 * (i % 3), 1.0), u)
        flame(m, p, 0.34 * sin(pi * u) ** 0.6, T + i)
    n = np.arange(30)
    u = (n / 30 + 0.9 * T) % 1
    m.air.emit(np.stack((np.sin(n * 4.0) * 1.2, 1.6 + 2.2 * u, 0.9 + 0.8 * u), 1), 0.15 + 0.32 * u, 0.5 * hot * (1 - u), 2, n / 30)


def act_oven(m, T):
    glow = pop(T, 75.94, 0.2)
    machine(m, T, door=0.0, heat=0.15 + 0.5 * (T > 75.9), oven=glow, locks=[1 + 0.45 * sin(pi * sat((T - t) / 0.18)) for t in (76.46, 76.62, 76.78)])
    if glow > 0:
        for i in range(3):
            u = np.linspace(0, 1, 12)
            tube(m, np.stack((-0.75 + 0.42 * i + 0.07 * np.sin(8 * u - 9 * T + i), 1.42 + 0.85 * u, 0 * u + 1.40), 1), 0.035 * (1 - u) + 0.012, ORANGE, 7)
    shock = T > 76.05
    look = -0.55 * ease(75.6, 75.85, T)
    head, H = pose(m, T, ren, STAND, yaw=FACING, turn=0.1 + look, bank=-0.12 * ease(75.95, 76.1, T), nod=-0.04, expression="surprised" if shock else "smile" if T < 75.5 else "squint", id="ren",
                   hands=[STAND + V(-0.52, 1.6 + 1.0 * ease(75.95, 76.1, T), 0.45), STAND + V(0.50, 1.62 + 1.1 * ease(75.95, 76.1, T), 0.3)])
    fancy_hat(m, head + H @ V(-0.03, 0.40 + 0.35 * sin(pi * sat((T - 75.97) / 0.3)), -0.03), H @ roll(0.10))


def act_real(m, T):
    zeer(m, CORNER, cloth=0.0)
    lean = ease(77.4, 77.8, T)
    tap = 0.12 * abs(sin(10 * T)) * (T > 78.35)
    head, H = at_pot(m, T, [(-0.55, 1.95 + 0.62 * lean, 0.25 * lean), (0.55, 1.86 + tap, 0.1)], "smile" if T > 78.6 else "determined", turn=0.12 * sin(2 * T), nod=0.10 + 0.05 * lean, lean=0.12 + 0.12 * lean, bob=0)
    straw(m, head, H)
    if T > 78.6:
        for i in range(5):
            s = T - 78.66 - 0.05 * i
            sparkle(m, CORNER + V(-1.2 + 0.6 * i, 2.0 + 0.5 * (i % 2), 0.9), 0.34 * sin(pi * sat(s / 0.5)), a=s)


def act_zeer(m, T):
    a = 0.55 * (T - 78.9)
    off = ease(80.1, 80.6, T)
    zeer(m, SPOT, spin=a, cloth=None)
    if off < 1:
        drape(m, SPOT + V(2.6 * off, 1.72 + 1.8 * sin(pi * off * 0.6), 0.6 * off), 0, 1, roll(-1.3 * off))
    turned(m, SPOT - V(0, 0.02, 0), [1.7, 1.72, 1.6, 0.01], [0, 0.06, 0.09, 0.09], CREAM, 49)
    fresh = pop(T, 80.62, 0.22)
    for i in range(6 if off > 0.35 else 0):
        b = i * pi / 3 + a
        d = V(sin(b), 0, cos(b))
        p = SPOT + 0.36 * d + V(0, 1.45 + 0.22 * fresh, 0)
        if i % 2:
            tip = p + 0.28 * d + V(0, 0.52 * fresh, 0)
            tube(m, [lerp(p, tip, v) for v in np.linspace(0, 1, 6)], np.array([0.04, 0.07, 0.10, 0.12, 0.13, 0.09]), ORANGE, 13, 0.02)
            for j in range(5):
                m.rod(tip, tip + 0.30 * fresh * V(0.5 * cos(j * 1.26) + 0.5 * d[0], 0.95, 0.5 * sin(j * 1.26) + 0.5 * d[2]), 0.035, GREEN if j % 2 else LEAF, 0, 7)
        else:
            for j in range(5):
                blob(m, p + V(0.16 * cos(j * 1.3), 0.12 * fresh + 0.08 * (j % 2), 0.16 * sin(j * 1.3)), (0.17, 0.13, 0.17), GREEN if j % 2 else LEAF, w=0.015, n=10)
    # No electricity: the plug comes back and gets turned away.
    u = ease(81.55, 81.85, T)
    if u > 0:
        v = np.linspace(0, 1, 26)
        end = SPOT + V(1.02, 1.50 + 0.05 * sin(9 * T), 1.45)
        path = np.stack((np.interp(v, [0, 1], [4.5, end[0] - 0.0]), 0.10 + (end[1] - 0.42) * v**4 + 0.10 * np.abs(np.sin(9 * v)), 0 * v + end[2]), 1) + V(3 * (1 - u), 0, 0)
        path[:, 2] = end[2]
        tube(m, path, 0.07, BLACK, 9)
        R = rot(-0.25) @ roll(0.12 * sin(8 * T))
        c = end + V(3 * (1 - u), 0, 0)
        inked_box(m, c, (0.68, 0.54, 0.36), WHITE, R)
        for d in (-1, 1):
            m.box(c + R @ V(0.15 * d, 0.40, 0), (0.08, 0.3, 0.12), BRASS, 0, R)
        eyes(m, c + R @ V(0, 0.03, 0.2), R, 0.14, 0.10, (-0.4, 0.4))
        tube(m, [c + R @ V(0.09 * x, -0.17 - 0.05 * x * x, 0.2) for x in np.linspace(-1, 1, 7)], 0.016, BLACK, 6)


def act_village(m, T):
    for i in range(12):
        side = -1 if i % 2 else 1
        o = V(side * 1.75, 0, 3.0 + 3.3 * (i // 2) + 1.2 * (side > 0))
        zeer(m, o, small=None)
        face = -side * 0.55
        back = o + rot(face) @ V(0, 0, -1.55)
        u = (1.25 * T + i * 0.31) % 1
        d = -1 if int(np.floor(1.25 * T + i * 0.31)) % 2 else 1
        hs = []
        for e in (-1, 1):
            h = 1.62 + (0.95 * sin(pi * u) if e == d else 0.05)
            p = o + rot(face) @ V(0.36 * e, h, 0.0)
            hs.append(p)
            if e == d and u < 0.8:
                tomato(m, p + V(0, 0.18, 0), 0.21)
        for j in range(3):
            tomato(m, o + V(0.42 * cos(j * 2.1), 1.60, 0.42 * sin(j * 2.1)), 0.19)
        villager(m, T, i, back, yaw=face, hands=hs, lean=0.10, nod=0.18, expression="smile")


def act_kept(m, T):
    # He kept the box, and the hat Grandma gave him.
    fall = T - 88.36
    sign = None
    if T > 87.8:
        sign = 7.0 * max(0.0, -fall) ** 1.3 + (0.12 * exp(-5 * fall) * abs(cos(15 * fall)) if fall > 0 else 0)
    machine(m, T, door=2.3, heat=0.10, sign=sign, label=51, locks=(0, 0, 0))
    gx, gz = np.meshgrid(np.linspace(-1.34, 1.34, 25), np.linspace(1.0, -0.95, 13))
    q = np.stack((gx, 1.15 + 0.05 * np.sin(5 * gx + 6 * T) + 0.04 * np.sin(8 * gz - 5 * T), gz), 2)
    m.add(q, SOUP, n=normals(q, False), closed=False)
    inked_box(m, V(0, 0.62, 1.12), (2.75, 1.2, 0.12), STEEL)
    ph = 3.2 * T
    top = V(0.35 + 0.35 * cos(ph), 2.25, 1.0 + 0.2 * sin(ph))
    m.rod(top, V(0.15 + 0.65 * cos(ph), 1.0, 0.45 + 0.3 * sin(ph)), 0.05, WOOD)
    for i, x in enumerate((-0.9, -0.2)):
        turned(m, V(x, 1.24, 1.12), [0.01, 0.16, 0.26, 0.31, 0.26, 0.01], [0, 0, 0.12, 0.24, 0.23, 0.18], CREAM, 23, w=0.02)
        m.shape(V(x, 1.24, 1.12), [0.26, 0.01], [0.215, 0.22], SOUP, n=21)
    o = STAND + V(-0.35, 0, 0.0)
    head, H = pose(m, T, ren, o, yaw=FACING, turn=0.10 - 0.30 * ease(86.5, 86.8, T) + 0.30 * ease(87.4, 87.7, T), nod=0.03, expression="smile" if T < 87.3 else "neutral",
                   hands=[top, o + V(0.50, 1.62, 0.16)], id="ren")
    cheese(m, head + H @ V(0, 0.46, 0), H @ roll(0.13), 1.05)
    n = np.arange(36)
    u = (n / 36 + 0.6 * T) % 1
    m.air.emit(np.stack((np.sin(n * 4.0) * 1.1, 1.3 + 2.0 * u, 0.3 + 0.5 * u), 1), 0.13 + 0.30 * u, 0.42 * (1 - u), 2, n / 36)


def animate(m, T):
    ball = m.ball
    m.ball = lambda pos, size, *a, **kw: ball(pos, np.maximum(size, 1e-4), *a, **kw)  # props may shrink to nothing
    globals()["act_" + m.shot](m, T)


# ---------- camera ----------


def cam(name, start, keys, **args):
    return Shot(name, start, keys, **args)


def near(p, o):
    return tuple(np.asarray(p, float) + o)


def on(o, name, start, keys, sd=0.42, half=16, **args):
    # Keys relative to a set, with a shadow map centred on it.
    return Shot(name, start, [(t, near(e, o), near(a, o), *rest) for t, e, a, *rest in keys], sd=sd, shadow=(tuple(o), half), **args)


def chase():
    keys = [(46.1, (-0.1, 4.3, 14.2), (0.35, 2.1, 0.8), 42), (47.0, (0.0, 4.0, 12.9), (0.35, 2.15, 0.8), 42), (47.35, (0.1, 3.7, 13.4), (0.3, 2.3, 1.6), 48)]
    for T in (47.8, 48.3, 48.8, 49.3, 49.8, 50.4):
        F = front(T)
        keys.append((T, (0.7 * sin(1.5 * (T - 47.8)) + 0.1, 2.5 + 0.12 * (T - 47.8), F + 9.0), (0.05, 2.15, F + 1.0), 54))
    return keys


O = V(0, 0, 0)
shots = [
    on(CORNER, "bury", 0, [(0, (1.9, 4.6, 11.5), (0.2, 2.2, 0), 44), (1.1, (0.5, 3.1, 7.4), (0, 1.95, -0.3), 43), (2.9, (0.15, 2.9, 6.5), (0, 1.9, -0.4), 43)]),
    on(CORNER, "brain", 3.0, [(2.9, (-0.5, 2.9, 6.8), (0, 2.25, -1.4), 42), (5.1, (0.2, 2.9, 5.5), (0, 2.45, -1.4), 42)]),
    on(V(0, 0, 24), "town", 5.0, [(4.9, (-2.6, 8.6, 24), (0, 1.6, 2), 48), (6.2, (-0.3, 3.4, 17.6), (0.2, 1.3, 8.5), 44), (7.9, (0.7, 2.1, 15.6), (0.75, 0.75, 9.5), 42)], half=34, sd=0.35),
    on(SPOT, "melt", 7.86, [(7.7, (0.9, 2.85, 6.4), (0.05, 1.30, 0.1), 40), (10.6, (0.15, 2.55, 5.3), (0, 1.32, 0.1), 40)]),
    on(SPOT, "closed", 10.52, [(10.4, (0.9, 2.5, 10.2), (0, 1.95, 0), 40), (13.0, (0.1, 2.4, 9.2), (0, 1.95, 0), 40), (14.6, (0, 2.4, 8.4), (0, 1.95, 0), 40)]),
    on(CORNER, "build", 14.4, [(14.3, (1.5, 3.9, 7.4), (0, 2.05, -0.4), 43), (15.6, (0.9, 4.3, 6.3), (0, 1.8, -0.3), 43), (17.5, (0.1, 4.6, 5.6), (0, 1.62, -0.3), 43), (19.3, (-0.4, 4.3, 5.7), (0, 1.7, -0.3), 43), (20.9, (-0.6, 3.6, 6.6), (0, 1.75, -0.3), 43)], sd=0.45),
    on(CORNER, "nap", 20.62, [(20.5, (2.2, 2.4, 8.8), (1.35, 1.75, 0.4), 40), (22.1, (2.0, 2.3, 8.2), (1.35, 1.75, 0.4), 40)]),
    on(CORNER, "lid", 21.86, [(21.7, (1.0, 2.7, 10.2), (0.75, 1.95, 0), 41), (23.0, (0.8, 2.7, 9.4), (0.70, 1.95, 0), 41), (24.9, (0.5, 2.65, 8.6), (0.55, 2.05, 0), 41)]),
    on(O, "reveal", 24.8, [(24.7, (-2.6, 2.9, 11.6), (-4.3, 1.7, 0.6), 42), (25.05, (-2.3, 2.9, 11.6), (-3.8, 1.8, 0.7), 42), (25.75, (0.6, 2.7, 12.2), (0.95, 2.4, 0.9), 45), (27.2, (0.7, 2.7, 11.6), (0.9, 2.4, 0.9), 45)], sd=0.2),
    on(O, "features", 26.95, [(26.8, (-1.6, 2.5, 8.6), (-0.1, 1.9, 0.8), 42), (27.9, (0.4, 2.1, 6.0), (0.7, 1.85, 1.3), 40), (28.7, (0.7, 2.0, 5.3), (0.75, 1.75, 1.4), 40), (29.35, (0.6, 2.1, 5.9), (0.5, 1.9, 1.3), 40), (30.15, (0.3, 2.7, 10.8), (0.65, 3.0, 0.7), 49), (31.0, (0.3, 2.7, 11.2), (0.65, 3.0, 0.7), 49)], sd=0.22),
    on(O, "hero", 30.88, [(30.7, (1.6, 1.5, 11.2), (0.75, 3.1, 0.8), 46), (32.4, (1.1, 1.4, 12.2), (0.7, 3.2, 0.8), 46)]),
    on(V(0, 0, 9), "queue", 32.38, [(32.2, (-2.7, 2.7, 18.5), (1.1, 1.9, 11.0), 42), (33.7, (-2.5, 2.6, 14.0), (1.0, 1.95, 5.5), 42)], half=20),
    on(O, "give", 33.5, [(33.3, (0.4, 3.0, 11.6), (0.45, 2.1, 0.6), 43), (35.1, (0.3, 2.9, 10.2), (0.45, 1.95, 0.6), 43)]),
    on(O, "secret", 34.98, [(34.8, (0.3, 2.75, 12.0), (0.45, 2.1, 4.4), 40), (36.7, (0.5, 2.75, 11.4), (0.75, 2.1, 4.4), 40)]),
    on(SPOT, "sun", 36.7, [(36.5, (0.2, 1.3, 4.6), (0.1, 2.75, 0), 40), (38.4, (0.1, 1.6, 3.4), (0.1, 2.95, 0), 40)]),
    on(SPOT, "lizards", 38.2, [(38.1, (0.8, 1.8, 9.2), (0.1, 1.0, 0.2), 39), (40.4, (0.0, 1.6, 8.2), (0.1, 1.0, 0.2), 39)]),
    on(SPOT, "chicken", 40.22, [(40.1, (-0.7, 2.3, 7.4), (0, 1.35, 0), 38), (41.3, (-0.5, 2.1, 6.4), (-0.05, 1.35, 0), 38), (42.4, (-0.8, 2.0, 5.4), (-0.35, 1.35, 0.1), 38)]),
    on(SPOT, "cactus", 42.12, [(42.0, (-0.4, 2.0, 9.4), (0.15, 2.35, 0), 40), (44.3, (0.2, 2.1, 8.4), (0.3, 2.4, 0), 42)]),
    cam("handle", 44.2, [(44.1, (4.3, 2.35, 11.2), (1.25, 2.75, 1.4), 43), (45.1, (3.7, 2.3, 9.6), (1.5, 2.5, 1.6), 42), (46.3, (2.9, 2.2, 7.6), (1.62, 2.3, 1.8), 41)], sd=0.36),
    cam("whoosh", 46.2, chase(), sd=0.17, fast=((BLAST, 48.2),)),
    cam("sign", 50.3, [(50.2, (3.9, 2.3, 11.2), (1.75, 3.5, 1.7), 47), (51.25, (3.2, 2.3, 11.8), (1.35, 3.9, 1.5), 48), (52.0, (2.8, 2.3, 12.4), (0.95, 4.3, 1.5), 50)], sd=0.36),
    cam("cheese", 51.9, [(51.8, (2.75, 2.9, 8.6), (2.40, 2.72, 2.05), 40), (53.4, (2.65, 2.85, 7.9), (2.42, 2.68, 2.05), 40), (54.4, (2.55, 2.85, 7.2), (2.42, 2.64, 2.05), 40)], sd=0.25),
    on(V(0, 0, 8), "silence", 54.14, [(54.0, (0.7, 5.2, 4.9), (0.75, 1.1, -5), 54), (55.2, (0.7, 4.9, 4.3), (0.75, 1.2, -5), 54)], half=20),
    on(CORNER, "wake", 55.0, [(54.9, (1.7, 2.6, 8.2), (1.0, 1.65, 0.3), 42), (55.7, (1.4, 2.8, 8.0), (0.8, 1.8, 0), 42), (56.3, (0.6, 3.1, 7.8), (0.25, 2.1, -0.4), 43), (57.2, (0.2, 3.1, 7.0), (0, 2.1, -0.5), 43)]),
    on(CORNER, "crunch", 57.0, [(56.9, (0.1, 3.0, 5.2), (-0.05, 2.45, -1.2), 42), (57.7, (0, 2.95, 4.4), (-0.05, 2.5, -1.2), 42), (59.9, (0.15, 2.95, 5.0), (0, 2.45, -1.2), 42)]),
    on(CORNER, "what", 59.86, [(59.7, (1.3, 2.9, 7.6), (0.95, 2.25, -0.5), 42), (62.4, (1.0, 2.85, 6.9), (0.9, 2.25, -0.5), 42)]),
    on(SPOT, "shower", 62.25, [(62.1, (-0.6, 2.8, 9.6), (-0.45, 2.3, 0), 42), (63.5, (0.2, 2.7, 8.4), (0.3, 2.2, 0.3), 42), (65.3, (0.6, 2.6, 6.6), (0.7, 2.15, 0.6), 42)]),
    on(SPOT, "steal", 65.2, [(65.1, (0.7, 2.5, 7.6), (0, 1.1, 0.4), 38), (66.4, (0.2, 2.2, 6.9), (0, 1.15, 0.4), 38), (67.4, (0, 2.3, 7.4), (0, 2.0, 0.4), 40)]),
    on(SPOT, "cutaway", 67.24, [(67.1, (1.0, 2.9, 10.2), (0, 0.95, 0), 41), (69.0, (0.2, 2.6, 9.4), (0, 1.0, 0), 41), (71.5, (-0.4, 2.4, 10.4), (0, 1.35, 0), 42)], sd=0.5),
    on(O, "cooked", 71.2, [(71.1, (0.9, 2.7, 12.0), (-0.05, 3.1, 0.8), 46), (74.5, (0.4, 2.6, 11.0), (-0.1, 3.0, 0.8), 46)]),
    on(O, "oven", 74.4, [(74.3, (0.9, 2.6, 11.4), (0.95, 2.3, 1.0), 44), (76.0, (0.8, 2.5, 10.8), (1.0, 2.15, 1.1), 44), (77.6, (0.7, 2.4, 10.2), (1.0, 2.1, 1.1), 44)]),
    on(CORNER, "real", 77.4, [(77.2, (0.4, 3.0, 5.9), (0, 2.35, -1.0), 42), (79.2, (0.1, 2.95, 4.9), (0, 2.4, -1.0), 42)]),
    on(SPOT, "zeer", 78.98, [(78.8, (0.6, 2.5, 7.0), (0, 1.15, 0), 40), (80.6, (0.2, 2.9, 6.4), (0, 1.2, 0), 40), (81.4, (0.3, 2.8, 6.9), (0.15, 1.2, 0), 40), (83.0, (0.5, 2.7, 8.2), (0.30, 1.25, 0), 40)]),
    on(V(0, 0, 12), "village", 82.95, [(82.8, (-0.3, 2.9, 15.6), (0, 1.75, 5), 46), (84.4, (0.1, 3.6, 14.6), (0, 1.4, 1), 47), (86.2, (0, 5.4, 14.4), (0, 0.9, -1), 48)], half=24, sd=0.35),
    on(O, "kept", 85.84, [(85.7, (2.2, 2.7, 9.4), (1.25, 2.35, 1.4), 41), (87.4, (1.7, 2.6, 9.0), (1.1, 2.4, 1.3), 42), (88.4, (0.9, 2.4, 11.6), (0.75, 3.1, 0.9), 45), (89.7, (0.75, 2.4, 12.0), (0.60, 3.15, 0.9), 47)], sd=0.28),
]

cues = [
    (1.40, "thump"), (2.02, "thump"), (4.2, "chime"), (5.0, "wind"), (7.0, "wind"), (8.9, "click"), (10.02, "thump"), (11.4, "step"), (11.7, "step"), (12.3, "wind"), (13.36, "crack"),
    (15.02, "thump"), (16.4, "click"), (17.05, "ski"), *[(18.95 + 0.09 * i, "click") for i in range(6)], (20.0, "pass"), (22.0, "click"), (22.18, "click"), (22.36, "click"),
    (25.35, "pass"), (26.45, "pass"), (26.98, "chime"), (28.24, "click"), (28.4, "click"), (28.56, "click"), (29.0, "chime"), (30.18, "thump"), (30.95, "crack"), (31.05, "chime"),
    (33.65, "pass"), (34.0, "click"), (34.2, "click"), (34.5, "thump"), (34.75, "thump"), (36.2, "click"), (36.75, "rumble"), (37.62, "click"),
    *[(38.3 + 0.37 * i, "step") for i in range(5)], (41.45, "pass"), (41.68, "chime"), (43.12, "pass"),
    (44.0, "rumble"), (45.45, "click"), (46.35, "click"), (47.2, "thump"), (47.22, "crack"), (47.3, "rumble"), (47.9, "pass"), (48.7, "pass"), (49.5, "pass"), (50.72, "pass"), (51.42, "thump"), (51.5, "pass"), (53.42, "thump"), (53.9, "chime"),
    (54.3, "wind"), (56.2, "pass"), (CRUNCH, "crack"), (58.35, "chime"), (58.8, "chime"), (59.2, "chime"), (60.0, "click"), (62.3, "ski"), (64.3, "click"), (64.45, "click"), (64.6, "click"),
    (66.0, "pass"), (66.5, "pass"), (67.3, "pass"), *[(68.95 + 0.42 * i, "step") for i in range(5)], (72.6, "rumble"), (75.96, "chime"), (76.05, "thump"), (76.46, "click"), (76.62, "click"), (76.78, "click"),
    (78.66, "chime"), (80.3, "pass"), (80.65, "chime"), (81.7, "click"), *[(83.2 + 0.4 * i, "step") for i in range(6)], (88.36, "thump"), (88.75, "chime"),
]

scene = Scene(
    length=LENGTH,
    shots=shots,
    world=world,
    animate=animate,
    cast=(dew, ren, wet, pip, granny, _plain, aunt),
    cues=cues,
    signs=("CLOSED", "THE FUTURE OF COLD", "THE FUTURE OF SOUP"),
    shader=Path(__file__).with_name("desert.glsl").read_text(encoding="utf-8"),
)
