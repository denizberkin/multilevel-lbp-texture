from pathlib import Path

import manimpango
import numpy as np
from manim import (BOLD, DL, NORMAL, RIGHT, UL, UR, WHITE, Arrow, Group, ImageMobject,
                   Rectangle, RoundedRectangle, SVGMobject, Text, ValueTracker, VGroup,
                   VMobject, always_redraw, config)
from manim_slides import Slide

HERE = Path(__file__).parent
THUMBS = HERE.parent / "figures" / "thumbs"
NAVY = "#0B2D5B"
ACCENT = "#257DE0"
ORANGE = "#F47230"
INK = "#191919"
MUTED = "#666666"
FAINT = "#E6E9EF"
OURS = "#1757ac"
PAPER = "#f4a06a"
SECTIONS = (("Problem", 3, 4), ("Method", 5, 9), ("Results", 10, 12),
            ("Takeaways", 13, 15))  # name, first page, last page
LAST_PAGE = 16
FOOTER = "D"
FONT = "Latin Modern Sans"
CM = config.frame_width / 16  # the beamer 16:9 page is 16 cm wide
PT = CM / 28.45  # svg units are TeX points
FONT_SIZE = 2.235  # manim font_size per TeX point for Latin Modern Sans
DESCENDERS = "gjpqy,;()"
BAR_W = 2.92

config.background_color = WHITE
for otf in (HERE / "fonts").glob("*.otf"):
    manimpango.register_font(str(otf))


def page(x_cm: float, y_cm: float) -> np.ndarray:
    """Point in cm from the top-left corner, like tikz's current page.north west."""
    x = -config.frame_width / 2 + x_cm * CM
    y = config.frame_height / 2 - y_cm * CM
    return np.array([x, y, 0])


def text(s: str, size: float = 11, color: str = INK, bold: bool = False) -> Text:
    weight = BOLD if bold else NORMAL
    return Text(s, font=FONT, font_size=size * FONT_SIZE, color=color, weight=weight)


def on_baseline(mob: Text, s: str, point: np.ndarray) -> Text:
    """Moves mob so its text starts at point and sits on point's baseline."""
    glyphs = zip(mob, s.replace(" ", ""))
    glyph = next(g for g, char in glyphs if char not in DESCENDERS)
    mob.shift(point - np.array([mob.get_left()[0], glyph.get_bottom()[1], 0]))
    return mob


def formula(name: str, color: str = NAVY) -> SVGMobject:
    """formulas/<name>.svg, made by formulas/build.sh, at its size on the slides."""
    svg = SVGMobject(HERE / "formulas" / f"{name}.svg", height=None)
    svg.remove(svg[0])  # white page background drawn by pdftocairo
    return svg.scale(PT).set_color(color)


def picture(image: str | np.ndarray, width_cm: float) -> ImageMobject:
    """A thumbnail by name, or a gray image array, smoothed like in the PDF viewer."""
    if isinstance(image, str):
        image = str(THUMBS / f"{image}.png")
    mob = ImageMobject(image)
    mob.width = width_cm * CM
    return mob


def card(width_cm: float, height_cm: float, color: str = FAINT,
         radius_pt: float = 6) -> RoundedRectangle:
    box = RoundedRectangle(corner_radius=radius_pt * PT, width=width_cm * CM,
                           height=height_cm * CM, stroke_width=0)
    return box.set_fill(color, 1)


def counter(value: float, size: float, color: str, point: np.ndarray,
            digits: int = 2) -> tuple:
    """A number at point that counts up: play tracker.animate.set_value(value)."""
    tracker = ValueTracker(0)
    final = text(f"{value:.{digits}f}", size, color, bold=True).move_to(point)

    def draw() -> Text:
        shown = text(f"{tracker.get_value():.{digits}f}", size, color, bold=True)
        return shown.move_to(final, aligned_edge=UR)

    return tracker, always_redraw(draw)


def flow(start: np.ndarray, end: np.ndarray) -> Arrow:
    """The navy arrow of the slides' pipelines."""
    length = np.linalg.norm(end - start)
    return Arrow(start, end, buff=0, color=NAVY, stroke_width=3,
                 max_tip_length_to_length_ratio=0.2 / length)


def histogram_bars(p: np.ndarray, bottom_left: np.ndarray, width_cm: float,
                   height_cm: float, color: str = OURS) -> VGroup:
    """One bar per code, side by side; the tallest bar is height_cm."""
    unit = width_cm * CM / len(p)
    bars = VGroup()
    for i, share in enumerate(p / p.max()):
        rect = Rectangle(width=unit, height=max(share, 1e-3) * height_cm * CM,
                         stroke_width=0).set_fill(color, 1)
        bars.add(rect.move_to(bottom_left + RIGHT * i * unit, aligned_edge=DL))
    return bars


def bar(x_cm: float, width_cm: float, color: str) -> Rectangle:
    rect = Rectangle(width=width_cm * CM, height=0.13 * CM, stroke_width=0)
    rect.set_fill(color, 1)
    return rect.move_to(page(x_cm, 0.42), aligned_edge=UL)


def progress(number: int) -> VGroup:
    parts = VGroup()
    for i, (name, first, last) in enumerate(SECTIONS):
        x = 0.45 + 3 * i
        parts.add(bar(x, BAR_W, FAINT))
        color = MUTED
        if number > last:
            color = NAVY
            parts.add(bar(x, BAR_W, NAVY))
        elif number >= first:
            color = ACCENT
            frac = (number - first + 1) / (last - first + 1)
            parts.add(bar(x, BAR_W * frac, ACCENT))
        label = text(name, 8, color, bold=True)
        parts.add(on_baseline(label, name, page(x + 0.06, 0.365)))
    return parts


def logo() -> ImageMobject:
    image = ImageMobject(HERE.parent / "assets" / "itu_logo_siyah.png")
    image.height = 0.95 * CM
    return image.move_to(page(16 - 0.35, 0.25), aligned_edge=UR)


def footer(number: int) -> VGroup:
    parts = VGroup(on_baseline(text(str(number), 10, MUTED, bold=True), str(number),
                               page(0.395, 9 - 0.285)))
    if number < LAST_PAGE:
        right = text(FOOTER, 10, MUTED, bold=True)
        on_baseline(right, FOOTER, page(16 - 0.42, 9 - 0.3))
        parts.add(right.shift(np.array([-right.width, 0, 0])))
    return parts


def heading(title: str | VMobject) -> VMobject:
    """A str in the title font, or an svg title placed by its first glyph."""
    point = page(1.04, 1.755)
    if isinstance(title, str):
        return on_baseline(text(title, 14.4, NAVY, bold=True), title, point)
    corner = np.array([title.get_left()[0], title[0].get_bottom()[1], 0])
    return title.shift(point - corner)


def frame(number: int, title: str | VMobject = "", subtitle: str = "") -> Group:
    """Everything the beamer theme draws around a slide's content."""
    parts = Group(logo(), footer(number))
    if 1 < number < LAST_PAGE:
        parts.add(progress(number))
    if title:
        parts.add(heading(title))
    if subtitle:
        parts.add(on_baseline(text(subtitle, 11, MUTED), subtitle, page(1.025, 2.22)))
    return parts


class DeckSlide(Slide):
    """A slide with the theme's frame; step(notes) starts the next click."""
    number = 0
    title = ""
    subtitle = ""

    def setup(self):
        super().setup()
        self.add(*frame(self.number, self.title, self.subtitle))

    def step(self, notes: str) -> None:
        self.next_slide(notes=notes)
