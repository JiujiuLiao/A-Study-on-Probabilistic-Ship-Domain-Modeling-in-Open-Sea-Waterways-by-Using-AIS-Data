"""Render desired boundary derivation as a readable image."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "dejavuserif"

fig, ax = plt.subplots(figsize=(10, 9))
ax.axis("off")

lines = [
    (r"$\bf{Desired\ boundary\ derivation}$", 14, "black"),
    ("", 10, "black"),
    (r"$\bf{Setup:}$  One sector, angular width $\Delta\theta = 2\pi / m$.  "
     r"Shifted variable $\delta = r - r_{\min}$,  KDE: $f_\delta(\delta)$.", 12, "black"),
    ("", 8, "black"),
    (r"$\bf{Step\ 1:}$  Number of CSSD records in thin ring $[r,\ r\!+\!dr]$", 12, "#1565C0"),
    ("", 4, "black"),
    (r"      $dN = n \cdot f_\delta(r - r_{\min}) \cdot dr$", 13, "black"),
    ("", 4, "black"),
    (r"      $n$ = total filtered records.  $f_\delta(r\!-\!r_{\min})\!\cdot\! dr$ = "
     r"probability a record falls in $[r,\ r\!+\!dr]$.", 11, "#555"),
    ("", 8, "black"),
    (r"$\bf{Step\ 2:}$  Arc length of the sector at distance $r$", 12, "#1565C0"),
    ("", 4, "black"),
    (r"      $L(r) = r \cdot \Delta\theta$", 13, "black"),
    ("", 4, "black"),
    (r"      At $r\!=\!1$ NM: arc $= 1\!\cdot\!\Delta\theta$.  "
     r"At $r\!=\!2$ NM: arc $= 2\!\cdot\!\Delta\theta$ (doubled).", 11, "#555"),
    ("", 8, "black"),
    (r"$\bf{Step\ 3:}$  Ship density per unit arc length", 12, "#1565C0"),
    ("", 4, "black"),
    (r"      $\rho(r) = \dfrac{dN}{L(r) \cdot dr}"
     r" = \dfrac{n \cdot f_\delta(r - r_{\min}) \cdot dr}"
     r"{r \cdot \Delta\theta \cdot dr}"
     r" = \dfrac{n}{\Delta\theta} \cdot \dfrac{f_\delta(r - r_{\min})}{r}$", 13, "black"),
    ("", 4, "black"),
    (r"      Same $f_\delta$ spread over longer arc (larger $r$)"
     r" $\Rightarrow$ lower density.  Dividing by $r$ corrects for geometry.", 11, "#555"),
    ("", 8, "black"),
    (r"$\bf{Step\ 4:}$  Desired boundary", 12, "#1565C0"),
    ("", 4, "black"),
    (r"      Since $n/\Delta\theta$ is constant:", 11, "#555"),
    ("", 4, "black"),
    (r"      $r^*(\theta) = \arg\max_{r}\ \dfrac{f_\delta(r - r_{\min}(\theta))}{r}$", 14, "#D32F2F"),
    ("", 4, "black"),
    (r"      = distance where ships are most concentrated per unit arc length", 11, "#555"),
    (r"      = the passing distance navigators most commonly maintain", 11, "#555"),
]

y = 0.96
for text, size, color in lines:
    if text == "":
        y -= size * 0.003
    else:
        ax.text(0.03, y, text, transform=ax.transAxes,
                fontsize=size, va="top", ha="left", color=color)
        y -= size * 0.0045

fig.savefig(Path("output/figures/desired_boundary_derivation.png"),
            dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved: output/figures/desired_boundary_derivation.png")
