"""Shared styles and crystal-axis labels for manuscript snapshots."""
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
import numpy as np

TARGET_DPI = 600

def configure_style() -> str:
    font_path = findfont("Arial", fallback_to_default=False)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial"],
            "font.size": 10,
            "axes.titlesize": 10,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.cal": "Arial:italic",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": TARGET_DPI,
            "savefig.dpi": TARGET_DPI,
            "savefig.bbox": None,
            "savefig.pad_inches": 0,
        }
    )
    return font_path

def draw_projected_compass(
    axis: plt.Axes,
    projected_axes,
    *,
    origin: tuple[float, float] = (0.105, 0.105),
    arrow_length: float = 0.095,
    fontsize: float = 8,
) -> None:
    """Draw a thin projected coordinate compass without obscuring panel data."""
    import matplotlib.patheffects as path_effects

    labels = [label for label, _ in projected_axes]
    projected = np.asarray([vector for _, vector in projected_axes], dtype=float)
    lengths = np.linalg.norm(projected, axis=1)
    longest = max(float(lengths.max()), 1.0e-12)
    origin = np.asarray(origin, dtype=float)
    color = "#000000"
    for label, vector, length in zip(labels, projected, lengths):
        if length <= 0.06 * longest:
            axis.scatter(
                [origin[0]], [origin[1]], transform=axis.transAxes,
                s=2.5, color="white", zorder=30,
            )
            axis.scatter(
                [origin[0]], [origin[1]], transform=axis.transAxes,
                s=0.7, color=color, zorder=31,
            )
            dot_offset = {
                "x": np.asarray([-0.024, -0.030]),
                "y": np.asarray([-0.036, -0.042]),
                "z": np.asarray([-0.036, -0.042]),
                "a": np.asarray([-0.024, -0.030]),
                "b": np.asarray([-0.036, -0.042]),
                "c": np.asarray([-0.036, -0.042]),
            }
            label_at = origin + dot_offset[label]
        else:
            direction = vector / length
            end = origin + direction * arrow_length * length / longest
            arrow = axis.annotate(
                "",
                xy=end,
                xytext=origin,
                xycoords=axis.transAxes,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": color,
                    "linewidth": 0.45,
                    "mutation_scale": 4.5,
                    "shrinkA": 0.0,
                    "shrinkB": 0.0,
                },
                zorder=30,
            )
            arrow.arrow_patch.set_path_effects(
                [
                    path_effects.Stroke(linewidth=1.5, foreground="white"),
                    path_effects.Normal(),
                ]
            )
            label_offset = 0.020 if label in {"x", "a"} else 0.027
            label_at = end + direction * label_offset
            if label in {"y", "c"}:
                label_at[1] += 0.018
        label_artist = axis.text(
            label_at[0], label_at[1], label,
            transform=axis.transAxes,
            color=color,
            fontsize=fontsize,
            style="italic",
            weight="normal",
            ha="center",
            va="center",
            zorder=32,
        )
        label_artist.set_path_effects(
            [
                path_effects.Stroke(linewidth=2.0, foreground="white"),
                path_effects.Normal(),
            ]
        )

