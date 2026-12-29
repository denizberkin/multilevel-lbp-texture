import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, Create, FadeIn, FadeOut, GrowFromEdge,
                   LaggedStart, Line, Rectangle, Transform, VGroup, VMobject)

from data import example_maps, histogram, histogram_stats, results
from deck import (ACCENT, CM, INK, MUTED, NAVY, ORANGE, OURS, PT, DeckSlide, card,
                  formula, histogram_bars, on_baseline, page, text)

QUESTIONS = (("Which", "classes?"), ("Contrast", "formula?"), ("First", "neighbour?"),
             ("Image", "borders?"), ("Train/test", "split?"))
ANSWERS = (("random,", "seed 42"), None, ("top-left",), ("zero padding",),
           ("leave-one-out",))  # None: the contrast formula, drawn from its svg


def lines(rows: tuple, size: float, color: str, bold: bool = False) -> VGroup:
    group = VGroup(*[text(row, size, color, bold) for row in rows])
    return group.arrange(DOWN, buff=0.06 * CM)


def stacked(rows: tuple, x: float, y: float, size: float, color: str,
            bold: bool = False) -> VGroup:
    """Lines centred on x, the first baseline at y, so descenders do not shift them."""
    group = VGroup()
    for k, row in enumerate(rows):
        line = text(row, size, color, bold)
        start = page(x, y + k * 1.15 * size * PT / CM) + LEFT * line.width / 2
        group.add(on_baseline(line, row, start))
    return group


def check_mark() -> VMobject:
    mark = VMobject(stroke_color=ACCENT, stroke_width=8)
    mark.set_points_as_corners([np.array([-0.22, 0.0, 0]), np.array([-0.06, -0.17, 0]),
                                np.array([0.24, 0.2, 0])])
    return mark.scale(CM)


def ror(code: int) -> int:
    """Code of the same pixel at the next start bit: rotated right by one bit."""
    return (code >> 1) | ((code & 1) << 7)


class Challenges(DeckSlide):
    number = 13
    title = "Challenges"
    subtitle = "missing pieces in the paper"

    def construct(self):
        cards, marks, checks, answers = [], [], [], []
        for i, (question, answer) in enumerate(zip(QUESTIONS, ANSWERS)):
            x = 2.325 + 2.85 * i
            box = card(2.6, 3.19).move_to(page(x, 5.54))
            marks.append(text("?", 36, ORANGE, bold=True).move_to(page(x, 4.55)))
            checks.append(check_mark().move_to(page(x, 4.55)))
            cards.append(VGroup(box, stacked(question, x, 5.3, 13, NAVY, bold=True)))
            answers.append(self.answer(answer, x))

        self.step("Our main challenge: the paper leaves several details open. Which "
                  "classes, the contrast formula, the first neighbour, the image borders "
                  "and the test split.")
        self.play(LaggedStart(*[FadeIn(VGroup(c, m), shift=UP * 0.15)
                                for c, m in zip(cards, marks)], lag_ratio=0.25))

        self.step("The cards show our choices.")
        self.play(LaggedStart(*[FadeOut(m, scale=0.5) for m in marks], lag_ratio=0.1),
                  LaggedStart(*[Create(c) for c in checks], lag_ratio=0.1),
                  LaggedStart(*[FadeIn(a, shift=UP * 0.1) for a in answers],
                              lag_ratio=0.1), run_time=1.5)

        self.step("Our level-0 result matches the paper to the second decimal, which "
                  "confirms the contrast formula.")
        self.confirm(cards[1][0])

    def answer(self, rows: tuple | None, x: float) -> VGroup:
        if rows is None:
            return VGroup(formula("contrast_short", ACCENT).scale(12 / 9)
                          .move_to(page(x, 6.5)))
        return stacked(rows, x, 6.62 - 0.26 * (len(rows) - 1), 12, ACCENT)

    def confirm(self, box):
        level0 = next(row for row in results("usptex") if row["levels"] == "L0")
        match = VGroup(text("USPTex, level 0:", 12, MUTED),
                       text(f"ours {level0['ours_pct']} = paper {level0['paper_pct']}",
                            12, NAVY, bold=True))
        match.arrange(RIGHT, buff=0.2).move_to(page(8, 7.75))
        self.play(FadeIn(match, shift=UP * 0.1))
        self.play(box.animate.set_stroke(ACCENT, 4))


class Rotation(DeckSlide):
    number = 14
    title = "Why energy & entropy fail"
    left, width, base, tall = 1.3, 6.4, 5.0, 2.2  # histogram box in cm

    def construct(self):
        maps = example_maps()[1:9]
        maths = VGroup(formula("energy", INK), formula("entropy", INK)).scale(1.25)
        maths.arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to(page(9.3, 3.35),
                                                                aligned_edge=LEFT)

        self.step("Why not the usual energy or entropy?")
        self.play(FadeIn(maths, shift=UP * 0.1))

        self.step("A new start bit only renames the codes, so the 8 histograms have the "
                  "same bars in a different order.")
        self.rename(histogram(maps[0]))

        self.step("Energy and entropy ignore the order, so they are equal for all 8 "
                  "maps.")
        header, rows = self.table(maps)
        self.play(FadeIn(header))
        self.play(LaggedStart(*[FadeIn(row, shift=UP * 0.1) for row in rows[:2]],
                              lag_ratio=0.3))

        self.step("Mean and variance depend on where the bars are, so they differ.")
        self.play(LaggedStart(*[FadeIn(row, shift=UP * 0.1) for row in rows[2:]],
                              lag_ratio=0.3))

    def rename(self, p: np.ndarray):
        unit = self.width * CM / 256
        top = np.sort(p)[-3] * 1.2  # two spikes at codes 0 and 255 run off the top
        bars = histogram_bars(np.minimum(p, top), page(self.left, self.base), self.width,
                              self.tall)
        axis = Line(page(self.left - 0.1, self.base), page(self.left + self.width + 0.1,
                                                           self.base),
                    color=MUTED, stroke_width=1.5)
        ticks = VGroup(*[text(str(c), 9, MUTED).move_to(page(self.left + (c + 0.5)
                                                             * self.width / 256, 5.3))
                         for c in (0, 128, 255)])
        label = self.start_label(0, OURS)
        idea = text("new start = same bars, new order", 12, NAVY, bold=True)
        idea.move_to(page(9.3, 4.75), aligned_edge=LEFT)
        self.play(Create(axis), FadeIn(ticks, label))
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.004),
                  run_time=1.2)
        moves = [b.animate.shift(RIGHT * (ror(c) - c) * unit).set_fill(ORANGE)
                 for c, b in enumerate(bars)]
        self.play(*moves, Transform(label, self.start_label(1, ORANGE)), run_time=2.5)
        self.play(FadeIn(idea, shift=UP * 0.1))

    def start_label(self, start: int, color: str):
        label = text(f"histogram of start {start}", 11, color, bold=True)
        return label.move_to(page(self.left, 2.6), aligned_edge=LEFT)

    def table(self, maps: np.ndarray) -> tuple:
        header = VGroup(text("start", 10, MUTED).move_to(page(3.3, 5.95),
                                                         aligned_edge=RIGHT))
        for s in range(8):
            header.add(text(str(s), 10, MUTED).move_to(page(4.1 + 1.4 * s, 5.95)))
        stats = np.array([self.stats(m) for m in maps])
        rows = []
        for i, (name, digits) in enumerate((("energy", 4), ("entropy", 3), ("mean", 1),
                                            ("variance", 0))):
            y = 6.4 + 0.45 * i
            color = ACCENT if i < 2 else ORANGE
            row = VGroup(text(name, 10, INK).move_to(page(3.3, y), aligned_edge=RIGHT))
            for s in range(8):
                value = text(f"{stats[s, i]:.{digits}f}", 10, color, bold=True)
                row.add(value.move_to(page(4.1 + 1.4 * s, y)))
            rows.append(row)
        return header, rows

    def stats(self, lbp_map: np.ndarray) -> list[float]:
        p = histogram(lbp_map)
        used = p[p > 0]
        mean, var, _ = histogram_stats(lbp_map)
        return [p @ p, -used @ np.log2(used), mean, var]


class FeatureCount(DeckSlide):
    number = 15

    def setup(self):
        self.title = formula("title_neq")
        super().setup()

    def construct(self):
        rows = results("usptex")
        chart, bars = self.chart(rows)
        by_levels = {row["levels"]: (i, row) for i, row in enumerate(rows)}
        worse = self.compare(by_levels["L1+L2"], 5.1, ORANGE)
        better = self.compare(by_levels["L0+L2"], 4.0, ACCENT)

        self.step("And more features do not always help: level 1 plus 2 has 216 "
                  "features, but it is less accurate than level 0 plus 2 with 195.")
        self.play(FadeIn(chart))
        self.play(LaggedStart(*[GrowFromEdge(b, LEFT) for b in bars], lag_ratio=0.15))
        self.play(bars[worse[0]][0].animate.set_fill(ORANGE), FadeIn(worse[1]))
        self.play(bars[better[0]][0].animate.set_fill(ACCENT), FadeIn(better[1]))

        self.step("Most of the information is in level 2.")
        note = lines(("level 2 carries most", "of the information"), 12, MUTED)
        note.move_to(page(9.22, 6.45), aligned_edge=LEFT)
        for line in note:
            line.align_to(note, LEFT)
        weak = VGroup(*[VGroup(bars[i], chart[2][i]) for i, row in enumerate(rows)
                        if "L2" not in row["levels"]])
        self.play(weak.animate.set_opacity(0.25), FadeIn(note, shift=UP * 0.1))

    def y(self, i: int) -> float:
        return 3.32 + 0.5 * i

    def x(self, pct: float) -> float:
        return 3.025 + 5.0 * pct / 100

    def chart(self, rows: list[dict]) -> tuple:
        axes = VGroup(Line(page(3.025, 3.0), page(3.025, 6.63)),
                      Line(page(3.025, 6.63), page(8.4, 6.63)))
        axes.set_color(MUTED).set_stroke(width=2)
        ticks = VGroup(*[text(str(v), 10, MUTED).move_to(page(self.x(v), 6.93))
                         for v in range(0, 101, 20)])
        ticks.add(text("accuracy (%), USPTex", 10, INK).move_to(page(5.7, 7.35)))
        names, bars = VGroup(), VGroup()
        for i, row in enumerate(rows):
            name = text(f"{row['levels']}  ({row['n_features']})", 10, MUTED)
            names.add(name.move_to(page(2.85, self.y(i)), aligned_edge=RIGHT))
            pct = float(row["ours_pct"])
            rect = Rectangle(width=5.0 * pct / 100 * CM, height=0.3 * CM, stroke_width=0)
            rect.set_fill(OURS, 1).move_to(page(3.025, self.y(i)), aligned_edge=LEFT)
            value = text(f"{pct:.1f}", 9, INK).next_to(rect, RIGHT, buff=0.06)
            bars.add(VGroup(rect, value))
        return VGroup(axes, ticks, names), bars

    def compare(self, entry: tuple, y: float, color: str) -> tuple:
        i, row = entry
        words = VGroup(text(row["levels"], 13, NAVY, bold=True),
                       text(f"{row['n_features']} features", 11, INK),
                       text(f"{float(row['ours_pct']):.1f}%", 13, color, bold=True))
        words.arrange(RIGHT, buff=0.4 * CM).move_to(page(11.9, y))
        box = card(6.0, 0.8).move_to(words)
        return i, VGroup(box, words)


class Thanks(DeckSlide):
    number = 16

    def construct(self):
        label = stacked(("Thank you",), 8, 4.875, 44, NAVY, bold=True)
        self.step("That was our project. Thank you for watching.")
        self.play(FadeIn(label, shift=UP * 0.2))
