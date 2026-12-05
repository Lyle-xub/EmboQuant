#!/usr/bin/env python3
"""Render the published Jetson AGX Thor latency comparison as a PNG."""

import argparse
from io import BytesIO
from pathlib import Path

from matplotlib import font_manager, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


RELEASE_FIGURE = Path(__file__).resolve().parents[1] / "figures" / "thor_latency.png"

MODELS = (
    ("pi05", "π0.5", "#6b9bc8", ""),
    ("groot", "GR00T N1.7", "#f4a65c", ""),
    ("cogact", "CogACT-LIBERO", "#79c0b6", "/"),
    ("smolvla", "SmolVLA", "#ec7f7c", "\\"),
)
GROUPS = (
    ("A", "原生 Eager"),
    ("B", "原生 CUDA Graph"),
    ("D2", "关复用 D2"),
    ("D1", "开复用 D1"),
    ("E-D1", "深度复用 E+D1"),
)

# Paired LIBERO wall-clock P50 and P90 in milliseconds.
LATENCY_MS = {
    ("A", "pi05"): (286.191028, 290.057772),
    ("A", "groot"): (139.737955, 146.881468),
    ("A", "cogact"): (329.016302, 331.345878),
    ("A", "smolvla"): (302.829747, 308.108853),
    ("B", "pi05"): (208.048022, 211.063228),
    ("B", "groot"): (112.649726, 114.069625),
    ("B", "cogact"): (242.369271, 244.970996),
    ("B", "smolvla"): (187.509700, 188.726942),
    ("D2", "pi05"): (45.442216, 45.972506),
    ("D2", "groot"): (41.826425, 42.380907),
    ("D2", "cogact"): (64.425829, 64.950117),
    ("D2", "smolvla"): (26.868963, 26.914881),
    ("D1", "pi05"): (35.186002, 35.567101),
    ("D1", "groot"): (37.285410, 39.207627),
    ("D1", "cogact"): (58.067748, 58.614712),
    ("D1", "smolvla"): (19.259536, 19.446240),
    ("E-D1", "pi05"): (33.028340, 33.211379),
    ("E-D1", "groot"): (37.174421, 37.587301),
    ("E-D1", "cogact"): (55.418272, 55.637265),
    ("E-D1", "smolvla"): (18.614117, 18.766594),
}
INK = "#1a1a1a"


def find_cjk_font(font_file: Path | None) -> str:
    if font_file is not None:
        font_manager.fontManager.addfont(font_file)
        return font_manager.FontProperties(fname=font_file).get_name()

    # macOS places Songti in its supplemental system font directory.
    songti = Path("/System/Library/Fonts/Supplemental/Songti.ttc")
    if songti.is_file():
        font_manager.fontManager.addfont(songti)
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Songti SC", "Noto Serif CJK SC", "Noto Serif SC", "SimSun"):
        if name in available:
            return name
    raise ValueError("Install a Simplified Chinese serif font or pass --font-file.")


def render(cjk_font: str) -> bytes:
    # IEEE paper style used in the published raster.
    style = {
        "font.family": ["STIXGeneral", cjk_font],
        "font.size": 7.5,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#3a3a3a",
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#3a3a3a",
        "ytick.color": "#3a3a3a",
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "hatch.linewidth": 0.6,
        "savefig.facecolor": "white",
    }
    with rc_context(style):
        figure = Figure(figsize=(19.2, 4.9))
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        draw_latency(figure, axis)
        output = BytesIO()
        figure.savefig(output, format="png", dpi=300, bbox_inches="tight", pad_inches=0.02)
        return output.getvalue()


def draw_latency(figure, axis) -> None:
    positions = [index * 1.50 for index in range(len(GROUPS))]
    center = (len(MODELS) - 1) / 2
    for index, (model, label, color, hatch) in enumerate(MODELS):
        offsets = [position + (index - center) * 0.32 for position in positions]
        medians = [LATENCY_MS[group, model][0] for group, _ in GROUPS]
        axis.bar(
            offsets, medians, 0.25, label=label, color=color, hatch=hatch,
            edgecolor="#2b2b2b", linewidth=0.9, zorder=2,
        )
        eager_p50 = LATENCY_MS["A", model][0]
        graph_p50 = LATENCY_MS["B", model][0]
        label_background = (
            {"boxstyle": "square,pad=0.08", "facecolor": color, "edgecolor": "none"}
            if hatch else None
        )
        for offset, (group, _) in zip(offsets, GROUPS, strict=True):
            p50, p90 = LATENCY_MS[group, model]
            y_offset = -4.0 if p50 >= 45 else (-3.2 if p50 >= 30 else -1.6)
            font_size = 12.2 if p50 >= 45 else (11.2 if p50 >= 30 else 9.8)
            axis.annotate(
                f"{p50:.2f}", (offset, p50),
                xytext=(0, y_offset), textcoords="offset points",
                ha="center", va="top", fontsize=font_size,
                color=INK, bbox=label_background,
            )
            axis.plot([offset, offset], [p50, p90], linewidth=0.8, color=INK, zorder=3)
            axis.plot(offset, p90, marker="_", markersize=5, linewidth=0, color=INK, zorder=3)
            if group in ("D2", "D1", "E-D1"):
                axis.annotate(
                    f"Eager {eager_p50 / p50:.2f}×\n参考 {graph_p50 / p50:.2f}×",
                    (offset, p90), xytext=(0, 4.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.8, linespacing=1.14, color=INK,
                )

    axis.axvline((positions[1] + positions[2]) / 2, color="#bdbdbd", linewidth=0.5,
                 linestyle=(0, (2, 2)), zorder=1)
    axis.set_ylim(0, max(p90 for _, p90 in LATENCY_MS.values()) * 1.16)
    axis.set_xlim(positions[0] - 0.68, positions[-1] + 0.68)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    axis.set_ylabel("CPU 到 CPU 延迟（ms）", fontsize=14, labelpad=11)
    axis.set_xticks(positions, [label for _, label in GROUPS], fontsize=13)
    axis.tick_params(axis="y", labelsize=12, width=0.7, length=4)
    axis.tick_params(axis="x", length=0, pad=10)
    axis.grid(axis="y", color="#e3e3e3", linewidth=0.5)
    axis.set_axisbelow(True)
    figure.subplots_adjust(left=0.056, right=0.990, bottom=0.115, top=0.905)
    axis.legend(
        loc="lower right", bbox_to_anchor=(1, 1.015), ncol=len(MODELS), frameon=False,
        fontsize=12, handlelength=1.4, columnspacing=1.15, borderaxespad=0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RELEASE_FIGURE, help="output PNG path")
    parser.add_argument("--font-file", type=Path, help="optional Simplified Chinese serif font file")
    args = parser.parse_args()
    try:
        png = render(find_cjk_font(args.font_file))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    output = args.output.resolve()
    if output == RELEASE_FIGURE and output.exists():
        if output.read_bytes() != png:
            parser.exit(1, "The render differs from the release figure. Use --output to save a preview.\n")
        print(f"Byte-identical to {args.output}")
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(png)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
