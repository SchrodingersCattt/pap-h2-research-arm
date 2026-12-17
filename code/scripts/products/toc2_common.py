"""Shared vector primitives for the TOC graphic (scripts/products/make_toc.py). No simulation data."""
import numpy as np, matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager as fm, pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyArrowPatch, FancyBboxPatch, Ellipse
from PIL import Image

import os
from pathlib import Path

# Arial is registered from the first directory that has it: $TOC_FONTS_DIR,
# the Windows font folder, or common Linux locations. Otherwise matplotlib's
# own font lookup is used.
_FONT_DIRS = [os.environ.get("TOC_FONTS_DIR", ""), "C:/Windows/Fonts", "/usr/share/fonts/truetype/msttcorefonts",
              "/usr/share/fonts/truetype/arial"]
for _d in _FONT_DIRS:
    if _d and (Path(_d) / "arial.ttf").is_file():
        for f in ["arial.ttf", "ariali.ttf", "arialbd.ttf", "arialbi.ttf"]:
            if (Path(_d) / f).is_file():
                fm.fontManager.addfont(str(Path(_d) / f))
        break
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "text.color": "#1a1a1a",
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "pdf.fonttype": 42,
})
# MatterVis element colours (mat_viewer/config/elements.py), shared with make_toc.py.
MATTERVIS_ELEMENT_COLORS = dict(C="#5E5E5E", H="#DDDDDD", N="#2C61AF", O="#B85060", Cl="#218E6A", K="#8F40D4")
COL = dict(**MATTERVIS_ELEMENT_COLORS,
           NH="#4DA2D2", NHtext="#2272a8", CN="#CF8F00", hot="#c0392b", grid="#6f7186",
           bubble="#eef6fb", bubble_cn="#fdf4e3", snap="#e0362c")
W_IN, H_IN = 3.25, 1.75

def new_fig():
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=600)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W_IN); ax.set_ylim(0, H_IN)
    ax.set_aspect("equal"); ax.axis("off")
    return fig, ax

def _rgb(c): return np.array(matplotlib.colors.to_rgb(c))
def shade(c, f): return tuple(_rgb(c) * f)
def tint(c, f): c = _rgb(c); return tuple(c + (1 - c) * f)

def ball(ax, x, y, r, c, z=10, alpha=1.0, lw=0.5):
    ec = "#7a7a7a" if c == COL["H"] else shade(c, 0.6)
    ax.add_patch(Circle((x, y), r, fc=c, ec=ec, lw=lw, zorder=z, alpha=alpha))
    ax.add_patch(Circle((x - 0.33 * r, y + 0.33 * r), 0.32 * r, fc=tint(c, 0.6), ec="none",
                        zorder=z + 0.01, alpha=0.85 * alpha))

def stick(ax, p, q, c1, c2=None, lw=2.4, z=9, alpha=1.0):
    p, q = np.asarray(p, float), np.asarray(q, float); m = (p + q) / 2
    ax.plot(*zip(p, m), color=c1, lw=lw, solid_capstyle="butt", zorder=z, alpha=alpha)
    ax.plot(*zip(m, q), color=c2 or c1, lw=lw, solid_capstyle="butt", zorder=z, alpha=alpha)

def dashed(ax, p, q, c, lw=2.0, z=9):
    ax.plot(*zip(p, q), color=c, lw=lw, ls=(0, (1.5, 1.2)), dash_capstyle="round", zorder=z)

def glow(ax, x, y, r, c, z=3, strength=0.6, n=16):
    """soft radial glow; strength = opacity at the centre."""
    a = 1 - (1 - strength) ** (1.0 / n)
    for k in range(n, 0, -1):
        ax.add_patch(Circle((x, y), r * (k / n) ** 0.8, fc=c, ec="none", alpha=a, zorder=z))

def snap(ax, x, y, s=0.05, ang=0.0, c=None, z=40, lw=1.3):
    """lightning-style broken-bond mark centred at (x,y), oriented across a bond at angle ang."""
    c = c or COL["snap"]
    pts = np.array([[-0.5, 0.0], [-0.12, 0.22], [0.0, -0.18], [0.12, 0.22], [0.5, 0.0]]) * s
    pts = np.array([[0.0, -1.0], [0.35, -0.3], [-0.35, 0.05], [0.35, 0.4], [0.0, 1.0]]) * s
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    pp = pts @ R.T + [x, y]
    ax.plot(pp[:, 0], pp[:, 1], color="white", lw=lw + 1.2, zorder=z - 0.1, solid_joinstyle="miter")
    ax.plot(pp[:, 0], pp[:, 1], color=c, lw=lw, zorder=z, solid_joinstyle="miter")

def arrow(ax, p, q, c="#333333", lw=1.4, ms=7, z=30, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=f"{style},head_length=0.55,head_width=0.38",
                                 mutation_scale=ms, color=c, lw=lw, zorder=z, shrinkA=0, shrinkB=0,
                                 joinstyle="miter", capstyle="butt"))

def bubble(ax, x0, y0, w, h, fc, tip=None, z=20, r=0.07):
    """borderless rounded callout with optional pointer wedge to tip=(x,y)."""
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec="none", zorder=z))
    if tip is not None:
        cx = np.clip(tip[0], x0 + 0.12, x0 + w - 0.12)
        base_y = y0 if tip[1] < y0 else y0 + h
        ax.add_patch(Polygon([(cx - 0.06, base_y), (cx + 0.06, base_y), tip], closed=True,
                             fc=fc, ec="none", zorder=z))

def clo4_icon(ax, x, y, s=0.05, rot=0.0, z=10, alpha=1.0, n_o=4, o_drop=None):
    """2D ClO4 icon: green Cl, 4 red O in a slightly skewed cross (reads as a tetrahedron)."""
    angs = rot + np.deg2rad([90, 210, 330, 270])
    rad = [1.0, 1.0, 1.0, 0.45]
    pts = []
    for i, (a, rr) in enumerate(zip(angs, rad)):
        if i == o_drop or i >= n_o:
            continue
        p = (x + s * rr * np.cos(a), y + s * rr * np.sin(a)); pts.append(p)
        stick(ax, (x, y), p, COL["Cl"], COL["O"], lw=1.6 * s / 0.05, z=z, alpha=alpha)
    ball(ax, x, y, 0.45 * s, COL["Cl"], z + 0.2, alpha)
    for p in pts:
        ball(ax, *p, 0.30 * s, COL["O"], z + 0.3, alpha)
    return pts

def ring_icon(ax, x, y, r=0.085, rot=0.0, z=15, open_edge=None, alpha=1.0, lw=2.2, nr=0.024, spread=0.30):
    """7-membered ring (diazepanium) icon: dark grey ring, N at vertex 0 and 3."""
    th = rot + np.pi / 2 + np.arange(7) * 2 * np.pi / 7
    P = np.c_[x + r * np.cos(th), y + r * np.sin(th)]
    if open_edge is not None and spread:
        a_, b_ = open_edge, (open_edge + 1) % 7
        d_ = P[b_] - P[a_]; d_ /= np.linalg.norm(d_)
        out_ = (P[a_] + P[b_]) / 2 - [x, y]; out_ /= np.linalg.norm(out_)
        P[a_] = P[a_] - spread * r * d_ + 0.25 * spread * r * out_
        P[b_] = P[b_] + spread * r * d_ + 0.25 * spread * r * out_
    for i in range(7):
        if i == open_edge:
            continue
        j = (i + 1) % 7
        ax.plot(*zip(P[i], P[j]), color=COL["C"], lw=lw, zorder=z, alpha=alpha, solid_capstyle="round")
    for i in (0, 3):
        ball(ax, *P[i], nr, COL["N"], z + 0.5, alpha)
    return P

def heat_bar(ax, x0, x1, y, h, cols=("#fde6cf", "#f4a261", "#c0392b"), z=1, head=0.08):
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("heat", cols)
    ax.imshow(np.linspace(0, 1, 512)[None, :], extent=(x0, x1 - head, y - h / 2, y + h / 2), cmap=cmap,
              aspect="auto", zorder=z, interpolation="bicubic")
    ax.add_patch(Polygon([(x1 - head, y - h * 1.2), (x1, y), (x1 - head, y + h * 1.2)], closed=True,
                         fc=cols[-1], ec="none", zorder=z))

def save_all(fig, out):
    fig.savefig(out + ".png", dpi=600, facecolor="white")
    fig.savefig(out + ".pdf", facecolor="white")
    fig.savefig(out + ".tiff", dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out + "_actualsize_96dpi.png", dpi=96, facecolor="white")
    print("saved", out)

# ---------- lattice ----------
def lattice(ax, x0, y0, nx, ny, c, deform=None, rng=None, cation=True, glows=(), z=5,
            break_fn=None, ring_open_fn=None):
    """2D perovskite-like grid: K at nodes, ClO4 at edge midpoints, ring in each cell.
    deform(x, y) -> (x', y'); break_fn(edge_mid_xy) -> prob of broken edge."""
    rng = rng or np.random.default_rng(0)
    D = deform or (lambda x, y: (x, y))
    node = {(i, j): np.array(D(x0 + i * c, y0 + j * c)) for i in range(nx + 1) for j in range(ny + 1)}
    edges = [((i, j), (i + 1, j)) for i in range(nx) for j in range(ny + 1)] + \
            [((i, j), (i, j + 1)) for i in range(nx + 1) for j in range(ny)]
    for a, b in edges:
        pa, pb = node[a], node[b]
        mid0 = (np.array([x0 + a[0] * c, y0 + a[1] * c]) + np.array([x0 + b[0] * c, y0 + b[1] * c])) / 2
        pbreak = break_fn(*mid0) if break_fn else 0.0
        pm = np.array(D(*mid0))
        if rng.random() < pbreak:
            # broken: two stubs with a gap, ClO4 falls
            g1 = pa + 0.30 * (pm - pa) * 2 * 0.5; g2 = pb + 0.30 * (pm - pb) * 2 * 0.5
            ax.plot(*zip(pa, pa + 0.55 * (pm - pa)), color=COL["grid"], lw=1.5, zorder=z, solid_capstyle="round")
            ax.plot(*zip(pb, pb + 0.55 * (pm - pb)), color=COL["grid"], lw=1.5, zorder=z, solid_capstyle="round")
            fall = 0.10 + 0.12 * rng.random()
            fx, fy = pm[0] + rng.normal(0, 0.03), pm[1] - fall
            for k in range(3):
                ax.plot([fx - 0.03 + 0.03 * k] * 2, [fy + 0.06, fy + 0.11 + 0.02 * (k % 2)], color="#a9a9b5",
                        lw=0.7, zorder=z)
            clo4_icon(ax, fx, fy, s=0.045, rot=rng.uniform(0, 6.3), z=z + 6)
        else:
            # draw via midpoint (polyline) so deformation bends the bond
            ax.plot([pa[0], pm[0], pb[0]], [pa[1], pm[1], pb[1]], color=COL["grid"], lw=1.5, zorder=z,
                    solid_capstyle="round", solid_joinstyle="round")
            ang = np.arctan2(pb[1] - pa[1], pb[0] - pa[0])
            clo4_icon(ax, *pm, s=0.045, rot=ang + (0.4 if deform else 0.0) * rng.normal(), z=z + 6)
    cells = {}
    for i in range(nx):
        for j in range(ny):
            cc = np.mean([node[(i, j)], node[(i + 1, j)], node[(i, j + 1)], node[(i + 1, j + 1)]], axis=0)
            cells[(i, j)] = cc
            if (i, j) in dict(glows):
                glow(ax, *cc, 0.20, dict(glows)[(i, j)], z=z - 1)
            if cation:
                oe = ring_open_fn(i, j) if ring_open_fn else None
                ring_icon(ax, *cc, r=0.075, rot=rng.uniform(-0.3, 0.3) if deform else 0.0, z=z + 8, open_edge=oe)
    for p in node.values():
        ball(ax, *p, 0.032, COL["K"], z + 10)
    return node, cells

# ---------- reaction close-ups ----------
def perchlorate(ax, cl, o_link, s=0.06, z=25, skip_link=False, extra_rot=0.0, k=1.0):
    """Cl at cl with one O at o_link (drawn by caller unless skip_link) and three other O fanned away."""
    cl = np.asarray(cl, float); o_link = np.asarray(o_link, float)
    base = np.arctan2(*(cl - o_link)[::-1])
    others = [base + extra_rot + d for d in np.deg2rad([0, 115, -115])]
    for a in others:
        p = cl + s * np.array([np.cos(a), np.sin(a)])
        stick(ax, cl, p, COL["Cl"], COL["O"], lw=2.4 * k, z=z)
        ball(ax, *p, 0.024 * k, COL["O"], z + 0.3)
    ball(ax, *cl, 0.034 * k, COL["Cl"], z + 0.4)

def nh_transfer(ax, x, y, z=25, k=1.0):
    sp = 0.068 * k
    N = np.array([x, y]); H = N + [sp, 0]; O = H + [sp * 1.15, 0]; Cl = O + [sp, 0]
    glow(ax, *((H + O) / 2), 0.075 * k, COL["NH"], z=z - 1, strength=0.9)
    stick(ax, N, H, COL["N"], "#cfcfcf", 2.6 * k, z)
    dashed(ax, H, O, COL["NH"], 2.0 * k, z)
    stick(ax, O, Cl, COL["O"], COL["Cl"], 2.4 * k, z)
    perchlorate(ax, Cl, O, s=0.058 * k, z=z, k=k)
    ball(ax, *N, 0.036 * k, COL["N"], z + 0.5); ball(ax, *H, 0.022 * k, COL["H"], z + 0.5)
    ball(ax, *O, 0.024 * k, COL["O"], z + 0.5)
    return N, H, O, Cl

def nh_after(ax, x, y, z=25, k=1.0):
    sp = 0.068 * k
    N = np.array([x, y]); H = N + [sp * 1.6, 0]; O = H + [sp * 0.85, 0]; Cl = O + [sp, 0]
    stick(ax, H, O, "#cfcfcf", COL["O"], 2.6 * k, z)
    stick(ax, O, Cl, COL["O"], COL["Cl"], 2.4 * k, z)
    perchlorate(ax, Cl, O, s=0.058 * k, z=z, k=k)
    ball(ax, *N, 0.036 * k, COL["N"], z + 0.5); ball(ax, *H, 0.022 * k, COL["H"], z + 0.5)
    ball(ax, *O, 0.024 * k, COL["O"], z + 0.5)
    snap(ax, *(N + [sp * 0.78, 0]), s=0.034 * k, lw=1.3 * k)
    return N, H, O, Cl

def hclo4_split(ax, x, y, z=25, gap=0.0, k=1.0):
    sp = 0.068 * k
    Cl = np.array([x, y]); O = Cl + [sp + gap, 0]; H = O + [sp * 0.8, 0]
    perchlorate(ax, Cl, Cl + [sp, 0], s=0.058 * k, z=z, k=k)
    if gap == 0:
        stick(ax, Cl, O, COL["Cl"], COL["O"], 2.4 * k, z)
    stick(ax, O, H, COL["O"], "#cfcfcf", 2.6 * k, z)
    ball(ax, *O, 0.024 * k, COL["O"], z + 0.5); ball(ax, *H, 0.022 * k, COL["H"], z + 0.5)
    if gap > 0:
        snap(ax, *(Cl + [(sp + gap) * 0.5, 0]), s=0.034 * k, lw=1.3 * k)
    return Cl, O, H

def ring_open_pair(ax, x, y, k=1.0, z=25):
    """C-N ring opening: intact 7-ring -> opened ring with snap on the broken C-N bond."""
    r = 0.075 * k
    ring_icon(ax, x, y, r=r, z=z, lw=2.4 * k, nr=0.026 * k)
    return r

def lattice2(ax, x0, y0, nx, ny, c, disp=None, broken=None, cell=None, z=5, lw=1.8, ks=0.032, xs=0.040,
             clo4_rot_noise=None, bulge=None, rr=0.072, glw=0.17):
    """Explicitly controlled 2D framework.
    disp(i,j)->(dx,dy) node displacement; broken(a,b)->None|'gap'|'drop'; cell(i,j)->dict(glow, open, dx, dy, rot, hide)."""
    disp = disp or (lambda i, j: (0, 0)); broken = broken or (lambda a, b: None); cell = cell or (lambda i, j: {})
    node = {(i, j): np.array([x0 + i * c, y0 + j * c]) + np.array(disp(i, j)) for i in range(nx + 1) for j in range(ny + 1)}
    edges = [((i, j), (i + 1, j)) for i in range(nx) for j in range(ny + 1)] + \
            [((i, j), (i, j + 1)) for i in range(nx + 1) for j in range(ny)]
    dropped = []
    for a, b in edges:
        pa, pb = node[a], node[b]; pm = (pa + pb) / 2
        st = broken(a, b)
        ang = np.arctan2(pb[1] - pa[1], pb[0] - pa[0])
        rn = clo4_rot_noise(a, b) if clo4_rot_noise else 0.0
        bg = bulge(a, b) if bulge else 0.0
        nrm = np.array([-(pb - pa)[1], (pb - pa)[0]])
        pm = pm + bg * nrm
        if st is None:
            t = np.linspace(0, 1, 30)[:, None]
            curve = (1 - t) ** 2 * pa + 2 * t * (1 - t) * (2 * pm - (pa + pb) / 2) + t ** 2 * pb
            ax.plot(curve[:, 0], curve[:, 1], color=COL["grid"], lw=lw, zorder=z, solid_capstyle="round")
            clo4_icon(ax, *pm, s=xs, rot=ang + rn, z=z + 6)
        else:
            for p in (pa, pb):
                q = p + 0.36 * (pm - p)
                ax.plot(*zip(p, q), color=COL["grid"], lw=lw, zorder=z, solid_capstyle="round")
            if st == "gap":
                clo4_icon(ax, *pm, s=xs, rot=ang + rn + 0.8, z=z + 6)
            else:
                dropped.append(pm)
    cells = {}
    for i in range(nx):
        for j in range(ny):
            cc = np.mean([node[(i, j)], node[(i + 1, j)], node[(i, j + 1)], node[(i + 1, j + 1)]], axis=0)
            d = cell(i, j); cc = cc + np.array([d.get("dx", 0), d.get("dy", 0)]); cells[(i, j)] = cc
            if d.get("glow"):
                glow(ax, *cc, d.get("glow_r", glw), d["glow"], z=z - 1, strength=d.get("gs", 0.9))
            if not d.get("hide"):
                ring_icon(ax, *cc, r=rr, rot=d.get("rot", 0.0), z=z + 8, open_edge=d.get("open"), lw=2.2 * rr / 0.072, nr=0.024 * rr / 0.072)
            if d.get("snap") is not None:
                snap(ax, *(cc + np.array(d["snap"])), s=0.035 * rr / 0.072, ang=d.get("snap_ang", 0.0), z=z + 20)
    for p in node.values():
        ball(ax, *p, ks, COL["K"], z + 10)
    return node, cells, dropped

def falling(ax, x, y, what="clo4", rot=0.0, z=12, streak=0.07):
    for k in (-1, 0, 1):
        ax.plot([x + 0.022 * k] * 2, [y + 0.055, y + 0.055 + streak * (0.8 + 0.2 * (k == 0))],
                color="#b3b3bf", lw=0.8, zorder=z - 1, solid_capstyle="round")
    if what == "clo4":
        clo4_icon(ax, x, y, s=0.040, rot=rot, z=z)
    elif what == "K":
        ball(ax, x, y, 0.032, COL["K"], z)
    else:
        ring_icon(ax, x, y, r=0.06, rot=rot, z=z, open_edge=2, lw=2.0, nr=0.021)
