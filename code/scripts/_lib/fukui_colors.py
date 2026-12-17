"""Canonical semantic colors for signed Fukui density-difference fields.

Each descriptor uses its own hue family.  Positive and negative values are
separated primarily by HSL lightness so the sign remains distinguishable when
hue perception is reduced.  Rendering scripts should import these mappings
instead of defining local Fukui palettes.
"""

FUKUI_COLORS = {
    "f_plus": {
        "positive": "#B78FD6",  # HSL(274, 46%, 70%): light purple
        "negative": "#485C70",  # HSL(210, 22%, 36%): gray blue
    },
    "f_minus": {
        "positive": "#8FD45E",  # HSL(95, 58%, 60%): apple green
        "negative": "#576827",  # HSL(75, 45%, 28%): olive green
    },
}

FUKUI_HSL = {
    "f_plus": {
        "positive": (274, 46, 70),
        "negative": (210, 22, 36),
    },
    "f_minus": {
        "positive": (95, 58, 60),
        "negative": (75, 45, 28),
    },
}


def signed_fukui_colors(descriptor: str) -> tuple[str, str]:
    """Return positive and negative colors for ``f_plus`` or ``f_minus``."""
    try:
        colors = FUKUI_COLORS[descriptor]
    except KeyError as exc:
        raise ValueError(f"unknown Fukui descriptor: {descriptor!r}") from exc
    return colors["positive"], colors["negative"]
