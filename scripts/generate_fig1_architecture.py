"""
Vector generator for Fig. 1: (a) telemetry path and attacker, (b) the EdgePhyGraph pipeline.
All icons are drawn here from lines and curves. Exports PDF (for Overleaf/IEEEtran) and SVG into paper/figures/.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon
from matplotlib.path import Path

INK, MUTED, LINE = "#191919", "#555555", "#9a9a9a"
BLUE, BLUE_DARK, BLUE_LIGHT = "#257de0", "#1757ac", "#e9f2fc"
RED, RED_LIGHT, GREEN, PANEL = "#c8322b", "#fbe9e8", "#008a17", "#f6f7f9"
WIDTH, HEIGHT = 7.16, 2.75


class Icon:
    """Draws in local coordinates [-1, 1] around (x, y); s is half the icon size in figure units."""

    def __init__(self, ax, x, y, s, color=INK, lw=1.0, z=5):
        self.ax, self.x, self.y, self.s, self.c, self.lw, self.z = ax, x, y, s, color, lw, z

    def at(self, p):
        return np.asarray(p, float) * self.s + (self.x, self.y)

    def _style(self, kw):
        return {"edgecolor": kw.get("ec", self.c), "facecolor": kw.get("fc", "none"), "linewidth": kw.get("lw", self.lw),
                "zorder": kw.get("z", self.z)}

    def line(self, *pts, **kw):
        q = self.at(pts)
        self.ax.plot(q[:, 0], q[:, 1], color=kw.get("ec", self.c), lw=kw.get("lw", self.lw), ls=kw.get("ls", "-"), zorder=kw.get("z", self.z),
                     solid_capstyle="round", solid_joinstyle="round")

    def dot(self, x, y, r, **kw):
        self.ax.add_patch(Circle(self.at((x, y)), r * self.s, **self._style(kw)))

    def oval(self, x, y, w, h, **kw):
        self.ax.add_patch(Ellipse(self.at((x, y)), w * self.s, h * self.s, **self._style(kw)))

    def rect(self, x, y, w, h, r=0.1, **kw):
        self.ax.add_patch(FancyBboxPatch(self.at((x, y)), w * self.s, h * self.s, boxstyle=f"round,pad=0,rounding_size={r * self.s}", **self._style(kw)))

    def poly(self, *pts, **kw):
        self.ax.add_patch(Polygon(self.at(pts), closed=True, joinstyle="round", **self._style(kw)))

    def arc(self, x, y, r, a, b, **kw):
        self.ax.add_patch(Arc(self.at((x, y)), 2 * r * self.s, 2 * r * self.s, theta1=a, theta2=b, color=kw.get("ec", self.c),
                              linewidth=kw.get("lw", self.lw), zorder=self.z))

    def curve(self, start, *segments, close=False, **kw):
        """Cubic Bezier segments, each (control 1, control 2, end)."""
        pts, codes = [start], [Path.MOVETO]
        for seg in segments:
            pts += list(seg)
            codes += [Path.CURVE4] * 3 if len(seg) == 3 else [Path.LINETO] * len(seg)
        q = self.at(pts)
        if close:
            q, codes = np.vstack([q, q[:1]]), codes + [Path.CLOSEPOLY]
        self.ax.add_patch(PathPatch(Path(q, codes), capstyle="round", joinstyle="round", **self._style(kw)))

    # ---- the icons ----
    def pylon(self):
        side = lambda y: 0.62 - 0.26 * (y + 1)                                    # half width of the tower at height y
        for k in (-1, 1):
            self.line((k * side(-1), -1), (k * side(0.95), 0.95))
        self.line((-side(0.95), 0.95), (side(0.95), 0.95))
        for y, w in ((0.6, 0.8), (0.2, 0.95)):
            self.line((-w, y), (w, y))
            for k in (-1, 1):
                self.line((k * w, y), (k * w, y - 0.16))
        y = (-1, -0.5, -0.1, 0.2)
        for a, b in zip(y[:-1], y[1:]):
            self.line((-side(a), a), (side(b), b), lw=0.7), self.line((side(a), a), (-side(b), b), lw=0.7)

    def pmu(self):
        self.rect(-0.95, -0.7, 1.9, 1.4, 0.18, fc="white")
        t = np.linspace(-0.7, 0.7, 40)
        self.line(*zip(t, 0.38 * np.sin(t / 0.7 * 2 * np.pi)), ec=BLUE)

    def gateway(self):
        self.rect(-0.95, -0.75, 1.9, 0.7, 0.12, fc="white")
        for x, c in ((-0.6, GREEN), (-0.3, GREEN), (0.0, BLUE)):
            self.dot(x, -0.4, 0.085, fc=c, ec=c)
        self.line((0.35, -0.4), (0.7, -0.4))
        for x in (-0.65, 0.65):
            self.line((x, -0.05), (x, 0.55)), self.dot(x, 0.6, 0.06, fc=self.c)
        for r in (0.2, 0.42, 0.64):
            self.arc(0, 0.12, r, 50, 130, ec=BLUE)

    def attacker(self):
        self.curve((-1.0, -1.0), ((-1.0, -0.35), (-0.62, -0.32), (-0.5, -0.2)), ((-0.85, 0.45), (-0.45, 1.0), (0, 1.0)),
                   ((0.45, 1.0), (0.85, 0.45), (0.5, -0.2)), ((0.62, -0.32), (1.0, -0.35), (1.0, -1.0)), close=True, fc=RED, ec=RED)
        self.oval(0, 0.22, 0.82, 0.92, fc=INK, ec=INK)
        for k in (-1, 1):
            self.line((k * 0.09, 0.2), (k * 0.27, 0.29), ec="white", lw=1.2)
        self.rect(-0.58, -1.0, 1.16, 0.62, 0.08, fc="white", ec=INK)
        self.dot(0, -0.69, 0.1, fc=RED, ec=RED)

    def server(self):
        for y in (-0.95, -0.3, 0.35):
            self.rect(-0.8, y, 1.6, 0.55, 0.1, fc="white")
            self.dot(-0.5, y + 0.275, 0.085, fc=GREEN, ec=GREEN), self.line((-0.1, y + 0.275), (0.5, y + 0.275))

    def monitor(self):
        self.rect(-1.15, -0.45, 2.3, 1.45, 0.12, fc="white")
        self.line((-0.9, 0.0), (-0.55, 0.0), (-0.35, 0.45), (-0.1, -0.2), (0.12, 0.62), (0.32, 0.1), (0.9, 0.1), ec=BLUE)
        self.line((0, -0.45), (0, -0.85)), self.line((-0.5, -0.9), (0.5, -0.9))

    def window(self):
        self.rect(-1, -0.8, 2, 1.6, 0.14, fc="white")
        t = np.linspace(-0.78, 0.78, 60)
        self.line(*zip(t, 0.3 + 0.24 * np.sin(5.5 * t)), ec=BLUE), self.line(*zip(t, -0.36 + 0.18 * np.sin(8 * t + 1)), ec=MUTED)

    def clock(self):
        self.dot(0, 0, 0.9, fc="white")
        for a in range(0, 360, 90):
            c, s = np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))
            self.line((0.7 * c, 0.7 * s), (0.82 * c, 0.82 * s), lw=0.8)
        self.line((0, 0.5), (0, 0), (0.38, -0.2), ec=BLUE, lw=1.2)

    def breaker(self):
        self.line((-1, -0.2), (-0.52, -0.2)), self.line((0.52, -0.2), (1, -0.2))
        self.line((-0.45, -0.14), (0.4, 0.55), ec=BLUE, lw=1.5)
        for x in (-0.45, 0.45):
            self.dot(x, -0.2, 0.12, fc="white")

    def graph(self):
        n = np.array([(-0.85, 0.35), (-0.25, 0.85), (0.6, 0.7), (0.0, 0.05), (0.9, -0.1), (-0.7, -0.6), (0.3, -0.85)])
        for a, b in ((0, 1), (1, 2), (0, 3), (1, 3), (2, 3), (2, 4), (3, 4), (3, 5), (3, 6), (4, 6), (5, 6), (0, 5)):
            self.line(n[a], n[b], ec=LINE, lw=0.9)
        for i, p in enumerate(n):
            self.dot(*p, 0.17, fc=BLUE if i == 3 else "white", ec=BLUE if i == 3 else INK)

    def forecast(self):
        self.line((-0.95, 0.85), (-0.95, -0.8), (0.98, -0.8), lw=0.8)
        self.poly((0.05, 0.02), (0.92, 0.78), (0.92, -0.12), fc="#cce3fd", ec="none")
        self.line((-0.8, -0.35), (-0.55, -0.1), (-0.3, -0.3), (0.05, 0.02))
        self.line((0.05, 0.02), (0.92, 0.33), ec=BLUE, ls=(0, (2, 1.2)), lw=1.2)

    def bars(self):
        self.line((-0.95, -0.8), (0.98, -0.8), lw=0.8)
        for i, h in enumerate((0.16, 0.1, 1.45, 0.2, 0.12, 1.1, 0.14)):
            c = BLUE if h > 1 else LINE
            self.rect(-0.88 + 0.26 * i, -0.8, 0.17, h, 0.03, fc=c, ec=c, lw=0.3)

    def bell(self):
        self.curve((-0.72, -0.45), ((-0.42, -0.15), (-0.62, 0.72), (0, 0.72)), ((0.62, 0.72), (0.42, -0.15), (0.72, -0.45)), close=True, fc="white")
        self.dot(0, 0.82, 0.1, fc=self.c), self.arc(0, -0.5, 0.2, 180, 360)
        for r in (0.95, ):
            self.arc(0, 0.1, r, 150, 195, ec=RED), self.arc(0, 0.1, r, -15, 30, ec=RED)

    def pin(self):
        self.curve((0, -0.95), ((-0.12, -0.55), (-0.62, -0.15), (-0.62, 0.32)), ((-0.62, 1.12), (0.62, 1.12), (0.62, 0.32)),
                   ((0.62, -0.15), (0.12, -0.55), (0, -0.95)), close=True, fc=RED, ec=RED)
        self.dot(0, 0.33, 0.22, fc="white", ec="white")

    def corrected(self):
        self.rect(-0.8, -0.9, 1.3, 1.75, 0.1, fc="white")
        for y in (0.5, 0.18, -0.14):
            self.line((-0.55, y), (0.25, y), ec=LINE)
        self.dot(0.4, -0.48, 0.46, fc=GREEN, ec="white", lw=0.8)
        self.line((0.2, -0.5), (0.35, -0.66), (0.62, -0.32), ec="white", lw=1.3)


def generate_fig1(out_dir: str = "paper/figures", exts=("pdf", "svg")):
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.family": "Liberation Sans", "mathtext.fontset": "stix", "pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "fig1"})
    fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT))
    fig.subplots_adjust(0, 0, 1, 1)
    top = 100 * HEIGHT / WIDTH
    ax.set_xlim(0, 100), ax.set_ylim(0, top), ax.axis("off")

    def text(x, y, s, size=6.7, color=INK, bold=False, ha="center", va="center", **kw):
        ax.text(x, y, s, fontsize=size, color=color, fontweight="bold" if bold else "normal", ha=ha, va=va, zorder=8, **kw)

    def panel(x, y, w, h, fc="white", ec=LINE, lw=0.8, z=1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z))

    def arrow(p, q, color=MUTED, lw=1.0, ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=3.2,head_width=1.7", color=color, linewidth=lw, linestyle=ls,
                                     shrinkA=0, shrinkB=0, zorder=4))

    # ---- (a) telemetry path and attacker ----
    y0, base = 27.0, 32.3
    panel(0.3, y0 - 1.4, 99.4, top - y0 + 1.1, PANEL, "none")
    text(1.2, top - 1.5, "(a) Telemetry path in the smart-grid IIoT", 7.4, bold=True, ha="left")
    Icon(ax, 7.4, base + 0.1, 3.1).pylon(), Icon(ax, 11.9, base - 1.6, 1.6).pmu()
    Icon(ax, 28.6, base, 2.9).gateway(), Icon(ax, 45.4, base + 0.7, 2.9).attacker()
    Icon(ax, 64.0, base, 2.7).server(), Icon(ax, 88.5, base, 2.8).monitor()
    for x, name in ((9.0, "Substations with PMUs"), (28.6, "Gateway"), (64.0, "PDC and router"), (88.5, "Control center")):
        text(x, y0 + 0.5, name, 7.0, bold=True)
    text(45.4, y0 + 0.5, "Attacker", 7.0, RED, True)
    arrow((15.0, base), (24.8, base)), arrow((32.4, base), (41.4, base))
    arrow((49.4, base), (60.8, base), RED, 1.3), arrow((67.2, base), (84.2, base), RED, 1.3)
    text(19.7, base + 1.6, r"$V,\theta,P,Q$"), text(19.7, base - 1.6, "30 frames/s")
    text(55.0, base + 1.7, r"$\mathbf{x}+\mathbf{c},\ \mathbf{s}+\mathbf{a}$", color=RED), text(55.0, base - 1.6, "forged", color=RED)
    text(75.7, base + 1.7, "still fits the AC equations", color=RED), text(75.7, base - 1.6, "residual test passes", color=RED)

    # ---- (b) pipeline ----
    text(1.2, 24.6, "(b) EdgePhyGraph in the control center", 7.4, bold=True, ha="left")
    lo, hi = 0.6, 23.3
    # inputs
    for y, icon, head, sub in ((19.6, "window", "Telemetry window", r"$V,\theta,P,Q$, 15 frames"), (12.0, "clock", "Frame timing", "delay, loss, ..."),
                               (4.4, "breaker", "Breaker status", "and line data")):
        panel(0.3, y - 3.55, 19.4, 7.1)
        getattr(Icon(ax, 3.7, y, 2.25), icon)()
        text(7.0, y + 1.3, head, 6.9, bold=True, ha="left"), text(7.0, y - 1.4, sub, ha="left")
    # encoder
    panel(23.7, 8.45, 13.6, hi - 8.45 - 0.15)
    text(30.5, 21.4, "Graph encoder", 6.9, bold=True)
    Icon(ax, 30.5, 16.3, 3.1).graph()
    text(30.5, 11.0, "temporal convolution\nand attention", linespacing=1.15)
    # learned quantities
    for y, icon, head, sub in ((19.6, "forecast", "Expected injections", r"$\hat{\mathbf{s}}$ with uncertainty $\mathbf{\Sigma}$"),
                               (12.0, "bars", "Suspected buses", r"sparse prior $\mathbf{g}$")):
        panel(41.3, y - 3.55, 20.6, 7.1)
        getattr(Icon(ax, 44.8, y, 2.3), icon)()
        text(48.2, y + 1.3, head, 6.9, bold=True, ha="left"), text(48.2, y - 1.4, sub, ha="left")
    # inversion layer
    panel(65.9, lo + 0.25, 16.9, hi - lo - 0.4, BLUE_LIGHT, BLUE, 1.3)
    text(74.35, 21.4, "Inversion layer", 6.9, BLUE_DARK, True)
    t = np.linspace(67.4, 81.4, 50)
    f = lambda x: 13.2 + 5.2 * np.sin((x - 66.4) / 15.6 * np.pi) - 0.13 * (x - 74)
    ax.plot(t, f(t), color=BLUE_DARK, lw=1.3, zorder=5, solid_capstyle="round")
    p, q = (70.6, f(70.6)), (79.0, f(79.0))
    ax.add_patch(FancyArrowPatch(q, p, connectionstyle="arc3,rad=-0.42", arrowstyle="-|>,head_length=3.4,head_width=1.8", color=BLUE, lw=1.3,
                                 shrinkA=3.2, shrinkB=3.4, zorder=6))
    ax.add_patch(Circle(q, 0.62, fc=RED, ec="white", lw=0.6, zorder=7)), ax.add_patch(Circle(p, 0.62, fc=GREEN, ec="white", lw=0.6, zorder=7))
    text(68.9, 17.9, "true", 6.5, GREEN), text(79.9, 18.0, "received", 6.5, RED)
    text(75.0, 12.3, r"$-\hat{\mathbf{c}}$", 7.4, BLUE_DARK)
    text(74.35, 8.6, "solve for the state bias", ), text(74.35, 6.2, r"$\hat{\mathbf{c}}=\mathrm{E}[\mathbf{c}\,|\,\mathbf{s}_{rx}-\hat{\mathbf{s}},\mathbf{\Sigma},\mathbf{g}]$", 7.0)
    text(74.35, 3.4, "on the current grid model")
    # outputs
    for y, icon, head, sub in ((19.6, "bell", "Alarm", "attack or not"), (12.0, "pin", "Location", "forged buses"), (4.4, "corrected", "Correction", r"$\mathbf{x}_{rx}-\hat{\mathbf{c}},\ \mathbf{s}_{rx}-\hat{\mathbf{a}}$")):
        panel(86.6, y - 3.55, 13.1, 7.1)
        getattr(Icon(ax, 89.2, y, 1.95), icon)()
        text(91.7, y + 1.3, head, 6.9, bold=True, ha="left"), text(91.7, y - 1.4, sub, 6.2, ha="left")
        arrow((82.8, y), (86.6, y), BLUE)
    arrow((19.7, 19.6), (23.7, 19.6)), arrow((19.7, 12.0), (23.7, 12.0))
    arrow((37.3, 19.6), (41.3, 19.6)), arrow((37.3, 12.0), (41.3, 12.0))
    arrow((61.9, 19.6), (65.9, 19.6), BLUE), arrow((61.9, 12.0), (65.9, 12.0), BLUE)
    arrow((19.7, 4.4), (65.9, 4.4), BLUE), arrow((30.5, 4.4), (30.5, 8.45))
    text(48.6, 5.7, "admittances and Jacobian of the current topology", color=BLUE_DARK)
    text(42.8, 24.6, "learned from data", 6.7, MUTED, style="italic"), text(74.35, 24.6, "computed from physics", 6.7, BLUE_DARK, style="italic")
    for ext in exts:
        meta = {"CreationDate": None} if ext == "pdf" else {"Date": None}
        fig.savefig(os.path.join(out_dir, f"fig1_architecture.{ext}"), metadata=meta)
    plt.close(fig)


if __name__ == "__main__":
    generate_fig1()
    print("Generated paper/figures/fig1_architecture.pdf and .svg")
