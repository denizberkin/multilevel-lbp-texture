import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, Create, Dot, FadeIn, FadeOut, GrowFromEdge,
                   LaggedStart, Line, Rectangle, Square, VGroup)

from data import TARGETS, results, subset_accuracies
from deck import (ACCENT, CM, FAINT, INK, MUTED, NAVY, ORANGE, OURS, PAPER, DeckSlide,
                  card, counter, page, text)

COMBOS = ("L0", "L1", "L0+L1", "L2", "L0+L2", "L1+L2", "all")
STRONG = (0, 3, 6)  # L0, L2 and all levels, the trend the script names


def all_levels(target: str) -> dict:
    return next(row for row in results(target) if row["levels"] == "L0+L1+L2")


class TopResults(DeckSlide):
    number = 10
    title = "Top Results"
    subtitle = "all levels, mean + variance + contrast"

    def construct(self):
        cards = [self.card(name, target, 3.6 + 4.4 * i) for i, (name, target) in
                 enumerate((("USPTex", "usptex"), ("Brodatz", "brodatz_subset40"),
                            ("Vistex", "vistex_subset54")))]
        unit = text("accuracy (%)", 12, MUTED).move_to(page(8, 7.56))

        self.step("With all levels and all three statistics, we get 93.6 percent on "
                  "USPTex and 99.5 on Brodatz, both slightly above the paper.")
        self.reveal(cards[:2], unit)

        self.step("On Vistex we get 95.6 against 99.5. We will come back to that.")
        self.reveal(cards[2:])
        self.play(cards[2]["paper"].animate.set_color(ORANGE))

    def card(self, name: str, target: str, x: float) -> dict:
        row = all_levels(target)
        tracker, number = counter(float(row["ours_pct"]), 30, ACCENT, page(x, 5.25))
        parts = VGroup(card(3.9, 2.88).move_to(page(x, 5.25)),
                       text(name, 14.4, NAVY, bold=True).move_to(page(x, 4.26)))
        paper = text(f"paper {row['paper_pct']}", 12, MUTED).move_to(page(x, 6.23))
        return {"box": parts, "tracker": tracker, "number": number, "paper": paper,
                "value": float(row["ours_pct"])}

    def reveal(self, cards: list[dict], *extra):
        self.play(*[FadeIn(c["box"], c["number"]) for c in cards],
                  *[FadeIn(m) for m in extra])
        self.play(*[c["tracker"].animate.set_value(c["value"]) for c in cards],
                  run_time=1.5)
        self.play(*[FadeIn(c["paper"], shift=UP * 0.1) for c in cards])


class Combinations(DeckSlide):
    number = 11
    title = "All level combinations"
    bottom = 6.925  # cm from the top, where accuracy is 0
    height = 3.7  # cm for 100 %

    def construct(self):
        panels = [self.panel(target, name, 2.375 + 4.25 * i)
                  for i, (target, name) in enumerate(TARGETS.items())]
        legend = self.legend()
        combos = self.combo_legend()

        self.step("Here are all seven level combinations: orange is the paper, blue is "
                  "ours.")
        self.play(*[FadeIn(p["frame"]) for p in panels], FadeIn(legend, combos),
                  FadeIn(self.y_axis()))
        for kind in ("paper", "ours"):
            self.play(*[LaggedStart(*[GrowFromEdge(b, DOWN) for b in p[kind]],
                                    lag_ratio=0.1) for p in panels], run_time=1.2)

        self.step("On USPTex every value is within 1.6 points.")
        others = VGroup(*[p["all"] for p in panels[1:]])
        words = text("USPTex: all 7 within 1.6 points", 12, NAVY, bold=True)
        note = VGroup(card(words.width / CM + 0.8, 0.9).move_to(words), words)
        note.move_to(page(10.6, 5.0))
        self.play(others.animate.set_opacity(0.2), FadeIn(note, shift=DOWN * 0.1))

        self.step("The trends hold everywhere: level 0 alone is weak, level 2 is strong, "
                  "and all three levels together are best or close to it.")
        weak = VGroup(*[p["groups"][i] for p in panels for i in range(7)
                        if i not in STRONG])
        self.play(others.animate.set_opacity(1), FadeOut(note))
        self.play(weak.animate.set_opacity(0.2),
                  *[combos[i].animate.set_opacity(0.3) for i in range(7)
                    if i not in STRONG])

    def y(self, pct: float) -> float:
        return self.bottom - self.height * pct / 100

    def panel(self, target: str, name: str, left: float) -> dict:
        right = left + 3.93
        grid = VGroup(*[Line(page(left, self.y(v)), page(right, self.y(v)), color=FAINT,
                             stroke_width=1.5) for v in range(20, 101, 20)])
        axes = VGroup(Line(page(left, self.bottom), page(right, self.bottom)),
                      Line(page(left, self.bottom), page(left, self.y(100))))
        axes.set_color(MUTED).set_stroke(width=2)
        ticks = VGroup(*[text(str(i + 1), 10, MUTED).move_to(page(self.x(left, i), 7.27))
                         for i in range(7)])
        title = text(name, 11, INK).move_to(page(left + 1.965, 2.93))
        label = text("combination id", 10, INK).move_to(page(left + 1.965, 7.67))
        paper, ours, groups = VGroup(), VGroup(), VGroup()
        for i, row in enumerate(results(target)):
            x = self.x(left, i)
            pair = VGroup(self.bar(x - 0.1, float(row["paper_pct"]), PAPER),
                          self.bar(x + 0.1, float(row["ours_pct"]), OURS))
            paper.add(pair[0])
            ours.add(pair[1])
            groups.add(pair)
        chart = VGroup(grid, axes, ticks, title, label)
        return {"frame": chart, "paper": paper, "ours": ours, "groups": groups,
                "all": VGroup(chart, groups)}

    def x(self, left: float, i: int) -> float:
        return left + 0.355 + 0.5325 * i

    def bar(self, x: float, pct: float, color: str) -> Rectangle:
        rect = Rectangle(width=0.19 * CM, height=self.height * pct / 100 * CM,
                         stroke_width=0).set_fill(color, 1)
        return rect.move_to(page(x, self.bottom), aligned_edge=DOWN)

    def y_axis(self) -> VGroup:
        labels = VGroup(*[text(str(v), 10, MUTED).move_to(page(2.25, self.y(v)),
                                                          aligned_edge=RIGHT)
                          for v in range(0, 101, 20)])
        name = text("accuracy (%)", 10, INK).rotate(np.pi / 2).move_to(page(1.31, 5.07))
        return VGroup(labels, name)

    def legend(self) -> VGroup:
        items = VGroup()
        for name, color in (("Paper", PAPER), ("Ours", OURS)):
            swatch = Rectangle(width=0.52 * CM, height=0.17 * CM, stroke_width=0)
            swatch.set_fill(color, 1)
            items.add(VGroup(swatch, text(name, 11, INK)).arrange(RIGHT, buff=0.2 * CM))
        return items.arrange(RIGHT, buff=0.55 * CM).move_to(page(8.4, 2.5))

    def combo_legend(self) -> VGroup:
        items = VGroup()
        for i, name in enumerate(COMBOS):
            item = VGroup(text(str(i + 1), 11, MUTED), text(name, 11, INK))
            items.add(item.arrange(RIGHT, buff=0.12 * CM))
        return items.arrange(RIGHT, buff=0.45 * CM).move_to(page(8.0, 8.5))


class Subsets(DeckSlide):
    number = 12
    title = "Vistex subset missing"
    subtitle = "54/167 classes undecided"
    classes = 167
    picked = 54
    low, high = 84.0, 100.5  # accuracy range of the strip plot

    def construct(self):
        cells = self.class_grid()
        caption = text("Vistex: 167 classes, we pick 54 at random", 10, MUTED)
        caption.next_to(cells, DOWN, buff=0.15).align_to(cells, LEFT)
        question = VGroup(text("paper does not state", 12, NAVY, bold=True),
                          text("which subset it used", 12, NAVY, bold=True))
        question.arrange(DOWN, buff=0.12).move_to(page(12.3, 3.35))

        self.step("Why is Vistex lower? The paper uses 54 of the 167 Vistex classes but "
                  "does not say which, so we picked them at random.")
        self.play(FadeIn(cells, lag_ratio=0.005), run_time=1.2)
        self.play(*self.pick(cells, 42), FadeIn(caption))
        self.play(FadeIn(question, shift=UP * 0.1))

        self.step("On 20 other random subsets the accuracy goes from 85 to 96 percent, "
                  "never 99.5.")
        self.play(FadeIn(self.axis()))
        accuracies = subset_accuracies("vistex")
        rng = np.random.default_rng(0)
        for seed, acc in enumerate(accuracies):
            dot = Dot(self.point(acc, rng.uniform(-0.12, 0.12)), radius=0.07 * CM,
                      color=OURS)
            self.play(*self.pick(cells, seed), FadeIn(dot, scale=0.5), run_time=0.3)
        paper = Square(0.17 * CM, stroke_width=0).set_fill(PAPER, 1).rotate(np.pi / 4)
        paper.move_to(self.point(99.54))
        self.play(FadeIn(paper, scale=0.5), FadeIn(self.strip_legend()))
        self.play(FadeIn(self.spread(accuracies), shift=UP * 0.1))

        self.step("So the gap can come from the class choice alone.")
        self.gap(max(accuracies))

    def class_grid(self) -> VGroup:
        cells = VGroup(*[Square(0.26 * CM, stroke_width=0).set_fill(FAINT, 1)
                         for _ in range(self.classes)])
        cells.arrange_in_grid(7, 24, buff=0.04 * CM)
        return cells.move_to(page(1.2, 3.8), aligned_edge=LEFT)

    def pick(self, cells: VGroup, seed: int) -> list:
        chosen = set(np.random.default_rng(seed).choice(self.classes, self.picked,
                                                        replace=False))
        return [cell.animate.set_fill(ACCENT if i in chosen else FAINT, 1)
                for i, cell in enumerate(cells)]

    def x(self, acc: float) -> float:
        return 1.6 + 6.8 * (acc - self.low) / (self.high - self.low)

    def point(self, acc: float, jitter: float = 0.0) -> np.ndarray:
        return page(self.x(acc), 6.9 + jitter)

    def axis(self) -> VGroup:
        line = Line(page(self.x(self.low), 7.3), page(self.x(self.high), 7.3),
                    color=MUTED, stroke_width=1.5)
        ticks = VGroup(*[text(str(v), 9, MUTED).move_to(page(self.x(v), 7.57))
                         for v in range(85, 101, 5)])
        name = text("Vistex accuracy (%), all levels", 9, INK)
        name.move_to(page(self.x((self.low + self.high) / 2), 7.95))
        return VGroup(line, ticks, name)

    def strip_legend(self) -> VGroup:
        dot = Dot(radius=0.07 * CM, color=OURS)
        diamond = Square(0.17 * CM, stroke_width=0).set_fill(PAPER, 1).rotate(np.pi / 4)
        items = VGroup(VGroup(dot, text("ours, 20 random subsets", 9, INK)),
                       VGroup(diamond, text("paper", 9, INK)))
        for item in items:
            item.arrange(RIGHT, buff=0.15)
        items.arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        return items.move_to(page(1.6, 6.15), aligned_edge=LEFT)

    def spread(self, accuracies: list[float]) -> VGroup:
        lines = VGroup(text("results vary between:", 11, MUTED),
                       text(f"{min(accuracies):.0f}–{max(accuracies):.0f}%", 30, INK,
                            bold=True),
                       text("for different random subsets", 10, MUTED))
        return lines.arrange(DOWN, buff=0.15).move_to(page(12.3, 5.6))

    def gap(self, best: float):
        left, right = self.point(best), self.point(99.54)
        y = page(0, 6.5)[1]
        bracket = VGroup(Line([left[0], y, 0], [right[0], y, 0]),
                         Line([left[0], y - 0.08, 0], [left[0], y + 0.08, 0]),
                         Line([right[0], y - 0.08, 0], [right[0], y + 0.08, 0]))
        bracket.set_color(ORANGE).set_stroke(width=3)
        label = text("class choice alone", 11, ORANGE, bold=True)
        label.next_to(bracket, UP, buff=0.08)
        self.play(Create(bracket), FadeIn(label, shift=LEFT * 0.1))
