"""Join the README panels into one file per figure.

    python scripts/make_readme_figures.py --lang en   # after make_compare_gif.py and make_two_axis_sized.py (same --lang)
        -> docs/figures/fig1_run_in_behind_en.gif   (a) compare_fw_en.gif over (b) compare_cb_en.gif
        -> docs/figures/fig2_two_axis_en.png        (a) fw_view_two_axis_en.png over (b) cb_two_axis_sized_en.png
    python scripts/make_readme_figures.py             # Japanese panels -> the same names without _en

The two GIFs have different lengths: the shorter one holds its last frame until the longer one ends.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont, ImageSequence

FIG = Path(__file__).resolve().parents[1] / "docs" / "figures"
WHITE, INK = (255, 255, 255), (26, 26, 26)
GAP = 0.03  # white space between the panels, as a share of the width
LABEL = 0.022  # height of the "(a)" / "(b)" labels, as a share of the width


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold")), size)


def stack(top: Image.Image, bottom: Image.Image) -> Image.Image:
    """The two panels one above the other on white, each with its label in a strip above it."""
    w = max(top.width, bottom.width)
    f = font(round(w * LABEL))
    strip, gap = round(w * LABEL * 1.9), round(w * GAP)
    out = Image.new("RGB", (w, strip + top.height + gap + strip + bottom.height), WHITE)
    draw, y = ImageDraw.Draw(out), 0
    for label, im in (("(a)", top), ("(b)", bottom)):
        draw.text((round(w * 0.008), y + strip // 2), label, font=f, fill=INK, anchor="lm")
        out.paste(im.convert("RGB"), ((w - im.width) // 2, y + strip))
        y += strip + im.height + gap
    return out


def frames(path: Path) -> tuple[list[Image.Image], list[int]]:
    im = Image.open(path)
    fs = [f.convert("RGB") for f in ImageSequence.Iterator(im)]
    return fs, [f.info.get("duration", 200) for f in ImageSequence.Iterator(im)]


def figure1(sfx: str) -> None:
    (a, da), (b, db) = frames(FIG / f"compare_fw{sfx}.gif"), frames(FIG / f"compare_cb{sfx}.gif")
    n = max(len(a), len(b))
    longer = da if len(a) >= len(b) else db
    out = [stack(a[min(i, len(a) - 1)], b[min(i, len(b) - 1)]) for i in range(n)]
    out = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in out]
    path = FIG / f"fig1_run_in_behind{sfx}.gif"
    out[0].save(path, save_all=True, append_images=out[1:], duration=longer, loop=0, optimize=True)
    print(f"wrote {path} ({n} frames, {path.stat().st_size / 1e6:.1f} MB)")


def figure2(sfx: str) -> None:
    path = FIG / f"fig2_two_axis{sfx}.png"
    stack(Image.open(FIG / f"fw_view_two_axis{sfx}.png"), Image.open(FIG / f"cb_two_axis_sized{sfx}.png")).save(path, optimize=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=["ja", "en"], default="ja", help="which panels to join (en -> *_en)")
    sfx = "_en" if ap.parse_args().lang == "en" else ""
    figure1(sfx)
    figure2(sfx)
