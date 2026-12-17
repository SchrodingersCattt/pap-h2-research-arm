"""Table-of-contents graphic (TOC v7), 3.25 in x 1.75 in (JPCL TOC size).

Run from anywhere: python scripts/products/make_toc.py
Outputs: figures/toc/toc.png, toc.tiff (600 dpi), toc.pdf, toc_actualsize_96dpi.png.

* Perovskite framework drawn as K-centred K(ClO4)6 octahedra (B-X6), corner-sharing through ClO4- X sites,
  A-site diazepanium rings in the cavities. Polyhedron style follows the paper's figure code
  (r7/scripts/_lib/heating_colors.py POLYHEDRON_COLORS / POLYHEDRON_EDGE_COLORS;
   fig2/scripts/products/render_polyhedra_reaction_snapshots.py):
     B-X6 face #7896A8 (fill alpha 72/255), edge #456579 (alpha 158/255);
     lost / broken shells: #7B838C, fill alpha 30/255, dashed edges (alpha 205/255).
  Polyhedron vertices = Cl of the bridging ClO4- (the repo builds K-Cl6 shells).
* Atoms: MatterVis (mat_viewer/config/elements.py) colours + radius ratios, flat discs, atom_scale 1.5;
  bonds two-colour split at the midpoint (bond_radius 0.15 A). K-O contacts are represented by the
  polyhedra (not drawn as sticks); Cl-O and ring bonds are two-colour sticks.
* Collapse: same 3x2 octahedral framework, seeded. The two central octahedra burst (shards, dashed 'lost'
  edges, ClO4- flung outward with short dark streaks); outer octahedra tilted / displaced / distorted with one
  corner link broken, framework still recognisable, no intact outer frame.
"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                       # repository root (scripts/products/ -> repo)
OUT_DIR = ROOT / "figures" / "toc"
sys.path.insert(0, str(HERE))
import toc2_common as T
from toc2_common import new_fig, glow, snap, arrow, heat_bar, save_all, COL, H_IN
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon


EL = dict(T.MATTERVIS_ELEMENT_COLORS)  # C #5E5E5E, H #DDDDDD, N #2C61AF, O #B85060, Cl #218E6A, K #8F40D4
RAD = dict(C=0.18, N=0.18, O=0.17, Cl=0.24, H=0.16, K=0.28)
BOND_R = 0.15
ATOM_SCALE = 1.5   # MatterVis style['atom_scale'] knob (default 1.0); raised so flat 2D balls read beside 0.15 A bonds
PLUM, SMOKE, OLIVE = "#8E3B5A", "#5F7A8A", "#7A7F45"
COL.update(snap=PLUM)
HEAT = ("#F2EEF0", "#CDA9B6", PLUM)
STREAK = "#BDBFC7"
LENS_EDGE = "#B8C0C8"
PT = 72.0                                     # points per inch (data units are inches)

def atom(ax, p, el, f, z=10):
    ax.add_patch(Circle(p, RAD[el] * ATOM_SCALE * f, fc=EL[el], ec="none", lw=0, zorder=z))

def bond(ax, p, q, e1, e2, f, z=8):
    """MatterVis bond: two halves split at the midpoint, coloured by the end atoms."""
    p, q = np.asarray(p, float), np.asarray(q, float); m = (p + q) / 2
    w = 2 * BOND_R * f * PT
    ax.plot(*zip(p, m), color=EL[e1], lw=w, solid_capstyle="butt", zorder=z)
    ax.plot(*zip(m, q), color=EL[e2], lw=w, solid_capstyle="butt", zorder=z)

def rot2(t): return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

fig, ax = new_fig()

# ---------- schematic curves (unchanged from v5) ----------
xa0, xa1, ybase = 0.18, 3.17, 0.20
x = np.linspace(0.25, 3.02, 400)
chem = 0.27 + 0.47 / (1 + np.exp(-(x - 0.95) / 0.11))
order = 0.88 - 0.58 / (1 + np.exp(-(x - 2.42) / 0.09))
T_CHEM, T_COL = 0.95, 2.42
for xm, col in [(T_CHEM, SMOKE), (T_COL, PLUM)]:
    ax.axvspan(xm - 0.10, xm + 0.10, ymin=(ybase + 0.03) / H_IN, ymax=0.98 / H_IN, color=col, alpha=0.12, lw=0, zorder=1)
ax.plot(x, order, color="#45464F", lw=2.2, zorder=6, solid_capstyle="round")
ax.plot(x, chem, color=SMOKE, lw=2.2, zorder=7, solid_capstyle="round")
heat_bar(ax, xa0, xa1, ybase, 0.04, cols=HEAT)
ax.text(xa1, ybase - 0.045, "heating", color="black", fontsize=7.5, ha="right", va="top")
ax.text(1.70, 0.90, "lattice order", color="#45464F", fontsize=8, fontweight="bold", ha="center", va="bottom", zorder=8)
ax.text(T_CHEM + 0.13, 0.42, "Chemistry", color="#4E6676", fontsize=8.5, fontweight="bold", ha="left", va="center", zorder=8)
ax.text(T_COL + 0.13, 0.52, "Collapse", color="#7E3350", fontsize=8.5, fontweight="bold", ha="left", va="center", zorder=8)

# ---------- octahedral framework model ----------
NX, NY, CELL = 3, 2, 0.25          # 3x2 K-centred octahedra, K-K = CELL (block = 3*CELL x 2*CELL, as before)
HALF = CELL / 2
FL = 0.050                         # lattice drawing scale [in/A]
D_CLO, D_PERP = 0.044, 0.037
RING_R = 0.046
POLY_FACE, POLY_EDGE = "#7896A8", "#456579"
LOST = "#7B838C"
FA, EA = 1 - (1 - 72 / 255) ** 2, 158 / 255   # front+back face of a projected octahedron overlap -> 2 layers of 72/255
DIRS = [np.array(d, float) for d in ((1, 0), (0, 1), (-1, 0), (0, -1))]
FACE_SHADE = (1.00, 1.18, 0.90, 0.72)   # per triangular face (E-N, N-W, W-S, S-E): light from upper-left

def framework(ctr):
    """K sites, X sites (dedup, with link direction), octahedra (K -> 4 X ids), A sites (cavities + notches)."""
    K = {(i, j): ctr + CELL * np.array([i - (NX - 1) / 2, j - (NY - 1) / 2]) for i in range(NX) for j in range(NY)}
    X, poly = {}, {}
    for k, p in K.items():
        ids = []
        for d in DIRS:
            q = p + HALF * d; key = tuple(np.round(q, 5))
            X.setdefault(key, dict(p=q, u=d if d[0] + d[1] > 0 else -d, K=[]))["K"].append(k)
            ids.append(key)
        poly[k] = ids
    A = []
    for i in range(NX - 1):                       # interior cavities
        for j in range(NY - 1):
            A.append(("cav", (K[(i, j)] + K[(i + 1, j + 1)]) / 2))
    for i in range(NX - 1):                       # top / bottom notches
        for j, s in ((0, -1), (NY - 1, 1)):
            A.append(("notch", (K[(i, j)] + K[(i + 1, j)]) / 2 + np.array([0, s * HALF])))
    for j in range(NY - 1):                       # left / right notches
        for i, s in ((0, -1), (NX - 1, 1)):
            A.append(("notch", (K[(i, j)] + K[(i, j + 1)]) / 2 + np.array([s * HALF, 0])))
    return K, X, poly, A

def clo4_atoms(cl, u, rot=0.0):
    R = rot2(rot); u = R @ u; n = np.array([-u[1], u[0]])
    return [("Cl", cl), ("O", cl - u * D_CLO), ("O", cl + u * D_CLO),
            ("O", cl + n * D_PERP + u * 0.006), ("O", cl - n * D_PERP - u * 0.006)]

def draw_clo4(cl, u, rot=0.0, z=8):
    ats = clo4_atoms(cl, u, rot)
    for el, p in ats[1:]: bond(ax, ats[0][1], p, "Cl", "O", FL, z=z)
    for el, p in ats: atom(ax, p, el, FL, z=z + 1)

def draw_ring(c, rot=0.0, opened=None, z=8):
    th = rot + np.pi / 2 + np.arange(7) * 2 * np.pi / 7
    P = c + RING_R * np.c_[np.cos(th), np.sin(th)]
    els = ["N", "C", "C", "N", "C", "C", "C"]
    if opened is not None:                        # pull the ends of the broken bond apart
        a, b = opened, (opened + 1) % 7
        P[a] = c + rot2(-0.22) @ (P[a] - c) * 1.12; P[b] = c + rot2(0.22) @ (P[b] - c) * 1.12
    for k in range(7):
        if k == opened: continue
        bond(ax, P[k], P[(k + 1) % 7], els[k], els[(k + 1) % 7], FL, z=z)
    for k in range(7): atom(ax, P[k], els[k], FL, z=z + 1)
    return P

def draw_octa(kp, verts, z=3, lost=False, edges_only=None):
    """2D octahedron viewed down a 4-fold axis: 4 triangular faces K-v_i-v_i+1, outer + inner edges."""
    col = LOST if lost else POLY_FACE; ecol = LOST if lost else POLY_EDGE
    fa = 1 - (1 - 30 / 255) ** 2 if lost else FA; ea = 205 / 255 if lost else EA
    ls = (0, (2.2, 1.6)) if lost else "-"
    for k in range(4):
        a, b = verts[k], verts[(k + 1) % 4]
        ax.add_patch(Polygon([kp, a, b], closed=True, fc=col, ec="none", alpha=min(fa * FACE_SHADE[k], 1), zorder=z))
        ax.plot(*zip(a, b), color=ecol, alpha=ea, lw=0.7, ls=ls, zorder=z + 0.2, solid_capstyle="round")
        ax.plot(*zip(kp, a), color=ecol, alpha=ea * 0.45, lw=0.35, ls=ls, zorder=z + 0.1)

def streak(p, u, n=2, L=0.032, gap=0.032, sep=0.010):
    u = u / np.linalg.norm(u); w = np.array([-u[1], u[0]])
    for o in np.linspace(-sep, sep, n) if n > 1 else [0.0]:
        a = p - u * gap + w * o; b = a - u * L
        ax.plot(*zip(a, b), color="#45464F", lw=0.5, zorder=7, solid_capstyle="round")

# ---------- early: intact octahedral framework with reaction sites ----------
LCTR = np.array([0.575, 1.33])                  # block 0.20..0.95 x 1.08..1.58 (as v6)
KL, XL, PL, AL = framework(LCTR)
SRC_I, OPEN_I = 1, 0                            # A-site indices: right / left interior cavity
GLOW_A = {SRC_I: SMOKE, OPEN_I: OLIVE, 2: SMOKE, 5: SMOKE}
for k, p in KL.items(): draw_octa(p, [XL[x]["p"] for x in PL[k]])
for idx, colr in GLOW_A.items(): glow(ax, *AL[idx][1], 0.085, colr, z=4, strength=0.30)
for x in XL.values(): draw_clo4(x["p"], x["u"])
for idx, (kind, c) in enumerate(AL):
    P = draw_ring(c, opened=2 if idx == OPEN_I else None)
    if idx == OPEN_I:
        m = (P[2] + P[3]) / 2
        snap(ax, *(m + (m - c) * 0.75), s=0.026, ang=np.arctan2(*(P[3] - P[2])[::-1]) + np.pi / 2, lw=1.1, z=30)
for p in KL.values(): atom(ax, p, "K", FL, z=11)
src = AL[SRC_I][1]
CELL_SRC = 0.15                                 # zoom-square size around the source A site

# ---------- callout: N-H...O-ClO3(-)  ->  N + H-O-ClO3 ----------
FC = 0.095                      # callout drawing scale [in/A]
D_NH, D_HB, D_CO = 0.085, 0.100, 0.088
def perchlorate(cl, o_link, f):
    base = np.arctan2(*(cl - o_link)[::-1])
    for a in base + np.deg2rad([0, 115, -115]):
        p = cl + D_CO * np.array([np.cos(a), np.sin(a)])
        bond(ax, cl, p, "Cl", "O", f, z=24); atom(ax, p, "O", f, z=26)
    bond(ax, o_link, cl, "O", "Cl", f, z=24)
    atom(ax, cl, "Cl", f, z=26.5)

bx, by, bw, bh = 1.10, 1.06, 1.06, 0.65
for d, a in [(0.022, 0.05), (0.014, 0.06), (0.007, 0.07)]:
    ax.add_patch(FancyBboxPatch((bx + d * 0.6, by - d), bw, bh, boxstyle="round,pad=0,rounding_size=0.06",
                                fc="#000000", ec="none", alpha=a, zorder=19))
ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.06",
                            fc="white", ec=LENS_EDGE, lw=0.6, zorder=20))
h = CELL_SRC / 2
ax.add_patch(Rectangle((src[0] - h, src[1] - h), 2 * h, 2 * h, fc="none", ec=LENS_EDGE, lw=0.7, zorder=19))
for (sx, sy), (tx, ty) in [((src[0] + h, src[1] + h), (bx + 0.03, by + bh - 0.012)),
                           ((src[0] + h, src[1] - h), (bx + 0.03, by + 0.012))]:
    ax.plot([sx, tx], [sy, ty], color=LENS_EDGE, lw=0.6, zorder=18)
cy = by + bh / 2; x0 = 1.28
# before
yA = cy + 0.155
N = np.array([x0, yA]); Hh = N + [D_NH, 0]; O = Hh + [D_HB, 0]; Cl = O + [D_CO, 0]
glow(ax, *((Hh + O) / 2), 0.07, SMOKE, z=21, strength=0.35)
bond(ax, N, Hh, "N", "H", FC, z=24)
T.dashed(ax, Hh + [RAD["H"] * ATOM_SCALE * FC, 0], O - [RAD["O"] * ATOM_SCALE * FC, 0], SMOKE, lw=1.6, z=23)
perchlorate(Cl, O, FC)
atom(ax, N, "N", FC, 26); atom(ax, Hh, "H", FC, 26); atom(ax, O, "O", FC, 26)
# arrow
arrow(ax, (x0 + 0.14, cy + 0.065), (x0 + 0.14, cy - 0.055), c="#4a4a4a", lw=1.5, ms=6)
# after
yB = cy - 0.155
N2 = np.array([x0, yB]); H2 = N2 + [0.135, 0]; O2 = H2 + [D_NH, 0]; Cl2 = O2 + [D_CO, 0]
bond(ax, H2, O2, "H", "O", FC, z=24)
perchlorate(Cl2, O2, FC)
atom(ax, N2, "N", FC, 26); atom(ax, H2, "H", FC, 26); atom(ax, O2, "O", FC, 26)
snap(ax, *(N2 + [0.068, 0]), s=0.034 * 1.25, lw=1.3 * 1.25, z=30)
lx = bx + 0.86
ax.text(lx, cy + 0.15, r"ClO$_4^{-}$", fontsize=7.5, ha="center", va="center", zorder=60, color="black")
ax.text(lx, cy - 0.15, r"HClO$_4$", fontsize=7.5, ha="center", va="center", zorder=60, color="black")


# ---------- late: same framework collapsing from the inside out (seeded) ----------
CTR = np.array([2.715, 1.355])
XLIM, YLIM = (2.20, 3.235), (0.985, 1.738)
KR, XR, PR, AR = framework(CTR)
CENTRAL = [(1, 0), (1, 1)]
OUTER = [k for k in KR if k not in CENTRAL]

def ring_atoms(c, rot=0.0):
    th = rot + np.pi / 2 + np.arange(7) * 2 * np.pi / 7
    return c + RING_R * np.c_[np.cos(th), np.sin(th)]

def collapse(seed):
    """geometry only; returns a dict of everything to draw."""
    rng = np.random.default_rng(seed)
    def outward(p):
        v = p - CTR; n = np.linalg.norm(v)
        return v / n if n > 1e-9 else np.array([0.0, 1.0])
    MOVE = {}
    for k in OUTER:                                   # rigid tilt + outward drift for each outer octahedron
        MOVE[k] = (np.deg2rad(rng.uniform(10, 20)) * rng.choice([-1, 1]), outward(KR[k]) * rng.uniform(0.040, 0.060))
    def tf(k, p):
        th, t = MOVE[k]; return rot2(th) @ (p - KR[k]) + KR[k] + t
    keys = list(XR)
    outer_links = [q for q in keys if len(XR[q]["K"]) == 2 and all(k in OUTER for k in XR[q]["K"])]
    broken_link = outer_links[int(rng.integers(len(outer_links)))]
    shared_c = [q for q in keys if len(XR[q]["K"]) == 2 and any(k in CENTRAL for k in XR[q]["K"]) and any(k in OUTER for k in XR[q]["K"])]
    fling_shared = {shared_c[i] for i in rng.choice(len(shared_c), 2, replace=False)}
    X, vert, flung = {}, {k: {} for k in KR}, []
    for q in keys:
        x = XR[q]; outs = [k for k in x["K"] if k in OUTER]
        if not outs or q in fling_shared:            # ClO4- flung out of the burst
            p = x["p"]; d = outward(p if np.linalg.norm(p - CTR) > 1e-6 else p + np.array([0.03, 0.04]))
            d = rot2(rng.uniform(-0.35, 0.35)) @ d
            X[q] = (p + d * rng.uniform(0.06, 0.085), rng.uniform(-1.2, 1.2)); flung.append(q)
            for k in outs: vert[k][q] = tf(k, p) + rng.normal(0, 0.006, 2)   # emptied corner
        elif len(outs) == 2 and q != broken_link:    # kept corner link: shared, distorted
            p = np.mean([tf(k, x["p"]) for k in outs], axis=0)
            X[q] = (p, rng.normal(0, 0.3))
            for k in outs: vert[k][q] = p
        else:                                        # carried by one octahedron (broken link: other side empty)
            own = outs[0]; X[q] = (tf(own, x["p"]), MOVE[own][0] + rng.normal(0, 0.2))
            for k in outs: vert[k][q] = tf(k, x["p"]) + (0 if k == own else rng.normal(0, 0.006, 2))
    octa = [(tf(k, KR[k]), [vert[k][q] + rng.normal(0, 0.005, 2) for q in PR[k]]) for k in OUTER]
    shards, Kc = [], []
    for k in CENTRAL:                                # central octahedra burst into face shards
        kp0 = KR[k]; Kc.append(kp0 + outward(kp0) * 0.035)
        vs = [XR[q]["p"] for q in PR[k]]; drop = int(rng.integers(4))
        for f in range(4):
            if f == drop: continue
            tri = np.array([kp0, vs[f], vs[(f + 1) % 4]]); cen = tri.mean(0)
            th = np.deg2rad(rng.uniform(15, 35)) * rng.choice([-1, 1])
            shards.append((rot2(th) @ (tri - cen).T).T * 0.82 + cen + outward(cen) * rng.uniform(0.03, 0.05))
    rings = []
    for idx, (kind, c) in enumerate(AR):
        mag = 0.055 if kind == "cav" else 0.045
        rings.append((c + rot2(rng.uniform(-0.3, 0.3)) @ outward(c) * mag, rng.uniform(-0.8, 0.8),
                      int(rng.integers(7)) if kind == "cav" else None))
    return dict(X=X, flung=[(q, X[q][0] - XR[q]["p"]) for q in flung], octa=octa, shards=shards, Kc=Kc, rings=rings)

def score(G):
    units = [[(el, p) for el, p in clo4_atoms(p, XR[q]["u"], r)] for q, (p, r) in G["X"].items()]
    units += [[("C", p) for p in ring_atoms(c, r)] for c, r, _ in G["rings"]]
    units += [[("K", kp)] for kp, _ in G["octa"]] + [[("K", kp)] for kp in G["Kc"]]
    pts = np.array([p for u in units for _, p in u]); rr = np.array([RAD[e] * ATOM_SCALE * FL for u in units for e, _ in u])
    lab = np.concatenate([[i] * len(u) for i, u in enumerate(units)])
    if (pts[:, 0] - rr).min() < XLIM[0] or (pts[:, 0] + rr).max() > XLIM[1] or \
       (pts[:, 1] - rr).min() < YLIM[0] or (pts[:, 1] + rr).max() > YLIM[1]:
        return -1
    D = np.linalg.norm(pts[:, None] - pts[None], axis=-1) - rr[:, None] - rr[None]
    D[lab[:, None] == lab[None]] = 9
    return D.min()

import os
if os.environ.get("TOC_SEARCH"):                     # TOC_SEARCH=1 python make_toc.py -> re-run the seed search
    SEED = max(range(3000), key=lambda s: score(collapse(s)))
else:
    SEED = 1475                                  # result of that search (max min-clearance, inside panel)
G = collapse(SEED)
print("seed", SEED, "min clearance %.3f in" % score(G))

glow(ax, *CTR, 0.12, PLUM, z=2, strength=0.22)                # subtle burst
for kp, vs in G["octa"]:                                       # outer octahedra: tilted, displaced, distorted
    draw_octa(kp, vs); atom(ax, kp, "K", FL, z=11)
for tri in G["shards"]:                                        # central octahedra: broken faces, 'lost' style
    ax.add_patch(Polygon(tri, closed=True, fc=LOST, ec="none", alpha=1 - (1 - 30 / 255) ** 2, zorder=3))
    for a_, b_ in ((0, 1), (1, 2), (2, 0)):
        ax.plot(*zip(tri[a_], tri[b_]), color=LOST, alpha=205 / 255, lw=0.5, ls=(0, (2.2, 1.6)), zorder=3.2)
for kp in G["Kc"]: atom(ax, kp, "K", FL, z=11)
for q, (p, r) in G["X"].items(): draw_clo4(p, XR[q]["u"], rot=r)
for q, d in G["flung"]: streak(G["X"][q][0], d)
for c, r, op in G["rings"]: draw_ring(c, rot=r, opened=op)

OUT_DIR.mkdir(parents=True, exist_ok=True)
save_all(fig, str(OUT_DIR / "toc"))
