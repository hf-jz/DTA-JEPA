#!/usr/bin/env python3
"""Write the flat SVG shields under assets/badges/ (no network, no dependencies)."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets", "badges")

BADGES = [
    ("paper", "Paper", "PDF", "#b91c1c"),
    ("page", "Project Page", "GitHub Pages", "#0284c7"),
    ("benchmarks", "Benchmarks", "leaderboard JSON", "#15803d"),
    ("report_en", "Technical Report", "English", "#0369a1"),
    ("faq_cn", "中文解读", "FAQ", "#0369a1"),
    ("license", "License", "MIT", "#15803d"),
    ("negative", "Result", "negative, reported as such", "#b45309"),
]

TEMPLATE = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="20" role="img" aria-label="{aria}">'
    '<title>{aria}</title><linearGradient id="s" x2="0" y2="100%">'
    '<stop offset="0" stop-color="#bbb" stop-opacity=".1"/><stop offset="1" stop-opacity=".1"/>'
    '</linearGradient><clipPath id="r"><rect width="{w}" height="20" rx="3"/></clipPath>'
    '<g clip-path="url(#r)"><rect width="{lw}" height="20" fill="#555"/>'
    '<rect x="{lw}" width="{rw}" height="20" fill="{color}"/>'
    '<rect width="{w}" height="20" fill="url(#s)"/></g>'
    '<g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" '
    'text-rendering="geometricPrecision" font-size="110">'
    '<g transform="scale(.1)"><text x="{lx}" y="140" textLength="{lt}">{label}</text></g>'
    '<g transform="scale(.1)"><text x="{rx}" y="140" textLength="{rt}">{value}</text></g>'
    '</g></svg>\n'
)


def badge(label, value, color):
    lw = max(40, int(len(label) * 7.2) + 14)
    rw = max(40, int(len(value) * 7.2) + 14)
    w = lw + rw
    return TEMPLATE.format(
        w=w, aria=f"{label}: {value}", lw=lw, rw=rw, color=color,
        lx=lw * 5, rx=(lw + rw / 2) * 10, lt=(lw - 12) * 10, rt=(rw - 12) * 10,
        label=label.replace("&", "&amp;"), value=value.replace("&", "&amp;"),
    )


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, label, value, color in BADGES:
        with open(os.path.join(OUT, name + ".svg"), "w") as f:
            f.write(badge(label, value, color))
    print("wrote %d badges to assets/badges/" % len(BADGES))


if __name__ == "__main__":
    main()
