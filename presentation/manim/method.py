import numpy as np
from manim import (DOWN, LEFT, ORIGIN, RIGHT, TAU, UP, WHITE, Circumscribe, Create,
                   CurvedArrow, DashedLine, Dot, Ellipse, FadeIn, FadeOut, GrowArrow,
                   GrowFromEdge, Group, LaggedStart, Line, Rectangle, Square, Transform,
                   TransformFromCopy, VGroup, interpolate_color, linear)
from manim.utils.color import ManimColor

from data import example_maps, histogram
from deck import (ACCENT, CM, FAINT, INK, MUTED, NAVY, ORANGE, DeckSlide, card, flow,
                  formula, histogram_bars, page, picture, text)

VALUES = ((90, 120, 60), (70, 100, 140), (100, 40, 110))
CENTRE = VALUES[1][1]
NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
RING = [3 * (1 + dr) + 1 + dc for dr, dc in NEIGHBOURS]  # grid cell of neighbour k
BITS = [int(VALUES[1 + dr][1 + dc] >= CENTRE) for dr, dc in NEIGHBOURS]
CELL = 0.75
BIT = 0.48
LIGHT = interpolate_color(ManimColor(WHITE), ManimColor(ACCENT), 0.25)
H_TERM = slice(14, 22)  # glyphs of H(g_p - g_c) in formulas/lbp.svg
WEIGHT_TERM = slice(22, 24)  # glyphs of 2^p


def code(start: int) -> int:
    return sum(BITS[(start + p) % 8] << p for p in range(8))


def squares(n: int, size: float, rows: int = 1) -> VGroup:
    cells = VGroup(*[Square(size, stroke_color=MUTED, stroke_width=2) for _ in range(n)])
    return cells.arrange_in_grid(rows, n // rows, buff=0)


def bit_label(bit: int, size: float):
    if bit:
        return text("1", size, WHITE, bold=True)
    return text("0", size - 1, INK)


def bit_grid() -> VGroup:
    """The 3x3 neighbourhood as bits: navy cells are 1."""
    grid = squares(9, CELL, rows=3)
    for k, bit in zip(RING, BITS):
        grid[k].set_fill(NAVY if bit else WHITE, 1)
        grid[k].add(bit_label(bit, 12).move_to(grid[k]))
    return grid


def bit_cell(bit: int) -> VGroup:
    square = Square(BIT, stroke_color=MUTED, stroke_width=2)
    square.set_fill(NAVY if bit else WHITE, 1)
    return VGroup(square, bit_label(bit, 11).move_to(square))


class LBP(DeckSlide):
    number = 5
    title = "Local binary pattern"
    subtitle = "pixel → binary code"

    def construct(self):
        self.layout()
        self.step("A local binary pattern describes a pixel by its neighbours.")
        self.play(FadeIn(self.image, self.labels))

        self.step("A neighbour gets a 1 if it is at least as bright as the centre, "
                  "otherwise a 0.")
        self.play(GrowArrow(self.to_bits), FadeIn(self.question, self.out))
        self.compare_neighbours()

        self.step("Reading the bits clockwise from the top-left gives an 8-bit code, "
                  "here 90.")
        self.sum_weights()

        self.step("The formula says the same, with H a step function.")
        self.show_formula()

        self.step("Doing this for every pixel gives a new image, the LBP map.")
        self.show_map()

    def layout(self):
        self.image = squares(9, CELL, rows=3)
        self.image[4].set_fill(LIGHT, 1)
        labels = [text(str(v)) for row in VALUES for v in row]
        labels[4] = text(str(CENTRE), 12, bold=True)
        self.labels = VGroup(*labels)
        self.to_bits = flow(ORIGIN, RIGHT * 1.6)
        self.out = squares(9, CELL, rows=3)
        self.to_code = flow(ORIGIN, RIGHT * 0.9)
        self.bits = squares(8, BIT).arrange(LEFT, buff=0)  # bits[p] is bit p
        row = VGroup(self.image, self.to_bits, self.out, self.to_code, self.bits)
        row.arrange(RIGHT, buff=0.3).move_to(UP * 0.3)
        for label, cell in zip(self.labels, self.image):
            label.move_to(cell)
        self.question = formula("geq_centre", INK).next_to(self.to_bits, UP, buff=0.12)
        self.marks = VGroup()  # bit digits written during the comparison
        self.weights = VGroup(*[
            text(str(2 ** p), 9, MUTED).next_to(cell, DOWN, buff=0.12)
            for p, cell in enumerate(self.bits)
        ])

    def compare_neighbours(self):
        cursor = Square(CELL, stroke_color=ORANGE, stroke_width=6).move_to(self.image[0])
        start = self.out[0].get_top() + DOWN * 0.12
        end = self.out[2].get_top() + DOWN * 0.12
        self.clockwise = CurvedArrow(start, end, angle=-TAU / 7, color=ORANGE,
                                     stroke_width=4, tip_length=0.16)
        self.note = text("clockwise", 10, ORANGE).next_to(self.clockwise, UP, buff=0.05)
        self.play(Create(cursor), FadeIn(self.clockwise, self.note, self.to_code,
                                         self.bits, self.weights))
        check = None
        for p, k in enumerate(RING):
            check = self.compare(p, k, cursor, check)
        self.play(FadeOut(cursor, check))

    def compare(self, p, k, cursor, previous):
        value = VALUES[k // 3][k % 3]
        bit = int(value >= CENTRE)
        check = text(f"H({value} − {CENTRE}) = {bit}", 10, MUTED)
        check.next_to(self.out, DOWN, buff=0.35).match_x(self.to_bits)
        swap = [FadeIn(check)] if previous is None else [FadeOut(previous), FadeIn(check)]
        self.play(cursor.animate.move_to(self.image[k]), *swap, run_time=0.35)
        in_grid = bit_label(bit, 12).move_to(self.out[k])
        in_code = bit_label(bit, 11).move_to(self.bits[p])
        fill = NAVY if bit else WHITE
        self.play(self.out[k].animate.set_fill(fill, 1), FadeIn(in_grid),
                  self.bits[p].animate.set_fill(fill, 1),
                  TransformFromCopy(in_grid, in_code), run_time=0.5)
        self.marks.add(in_grid, in_code)
        return check

    def sum_weights(self):
        ones = [p for p in reversed(range(8)) if BITS[p]]
        zeros = [self.weights[p] for p in range(8) if not BITS[p]]
        parts = []
        for p in ones:
            parts += [text(str(2 ** p), 11, NAVY), text("+", 11, INK)]
        parts[-1] = text("=", 11, INK)
        parts.append(text(str(code(0)), 14.4, NAVY, bold=True))
        self.total = VGroup(*parts).arrange(RIGHT, buff=0.15)
        self.total.next_to(self.weights, DOWN, buff=0.4).match_x(self.bits)
        self.play(*[self.weights[p].animate.set_color(NAVY) for p in ones],
                  *[w.animate.set_opacity(0.3) for w in zeros])
        copies = [TransformFromCopy(self.weights[p], parts[2 * i])
                  for i, p in enumerate(ones)]
        signs = [FadeIn(part) for part in parts[1::2]] + [FadeIn(parts[-1])]
        self.play(LaggedStart(*copies, lag_ratio=0.15), *signs, run_time=1.2)

    def show_formula(self):
        lbp = formula("lbp")
        heaviside = formula("heaviside")
        self.maths = VGroup(lbp, heaviside).arrange(RIGHT, buff=1.0).move_to(DOWN * 2.15)
        self.legend = formula("legend", MUTED).next_to(self.maths, DOWN, buff=0.2)
        self.play(FadeIn(self.maths, self.legend))
        self.play(Circumscribe(lbp[H_TERM], color=ACCENT),
                  Circumscribe(self.bits, color=ACCENT))
        self.play(Circumscribe(lbp[WEIGHT_TERM], color=ORANGE),
                  Circumscribe(self.weights, color=ORANGE))

    def show_map(self):
        steps = VGroup(self.image, self.labels, self.to_bits, self.question, self.out,
                       self.to_code, self.bits, self.weights, self.total, self.maths,
                       self.legend, self.clockwise, self.note, self.marks)
        maps = example_maps()
        image = picture(maps[0], 3.2).move_to(page(5.0, 5.1))
        lbp_map = picture(maps[1], 3.2).move_to(page(11.0, 5.1))
        arrow = flow(image.get_right() + RIGHT * 0.4, lbp_map.get_left() + LEFT * 0.4)
        label = text("LBP", 11, NAVY, bold=True).next_to(arrow, UP, buff=0.1)
        captions = VGroup(text("image", 10, MUTED).next_to(image, DOWN, buff=0.15),
                          text("LBP map", 10, MUTED).next_to(lbp_map, DOWN, buff=0.15))
        cover = Rectangle(width=lbp_map.width + 0.02, height=lbp_map.height + 0.02,
                          stroke_width=0).set_fill(WHITE, 1).move_to(lbp_map)
        scan = VGroup(*[Line(m.get_corner(UP + LEFT), m.get_corner(UP + RIGHT),
                             color=ORANGE, stroke_width=4) for m in (image, lbp_map)])
        self.play(FadeOut(steps))
        self.play(FadeIn(image, lbp_map, cover, captions[0]), GrowArrow(arrow),
                  FadeIn(label))
        self.add(scan)
        self.play(cover.animate.stretch_to_fit_height(0.001, about_edge=DOWN),
                  scan.animate.shift(DOWN * image.height), run_time=2.5, rate_func=linear)
        self.play(FadeOut(scan), FadeIn(captions[1]))


class Encoding(DeckSlide):
    number = 6
    title = "Pattern Encoding"
    subtitle = "change encoding start bit → 8 maps"

    def construct(self):
        self.start = 0
        self.layout()
        self.step("The first trick: the code can start at any neighbour.")
        self.play(FadeIn(self.grid, self.ring, self.cells, self.slot_labels, self.code))
        self.play(Create(self.marker))
        for k in (*range(1, 8), 0):
            self.play(self.marker.animate.move_to(self.grid[RING[k]]), run_time=0.25)

        self.step("Each new start rotates the bits, so the same pixel gets a different "
                  "number.")
        self.rotate(run_time=1.5)

        self.step("8 starts give 8 different maps.")
        self.focus.move_to(self.maps[1][1])
        self.play(LaggedStart(*[FadeIn(m) for m in self.maps], lag_ratio=0.1))
        self.play(Create(self.focus))
        for _ in range(7):
            self.rotate(run_time=0.6)

    def layout(self):
        self.grid = bit_grid().move_to(page(4.1, 4.65))
        self.ring = VGroup(*[text(str(v), 9, ORANGE if v == 0 else MUTED, bold=v == 0)
                             .move_to(self.ring_point(v)) for v in range(8)])
        self.marker = Square(CELL, stroke_color=ORANGE, stroke_width=6)
        self.marker.move_to(self.grid[RING[0]])
        row = squares(8, BIT).arrange(LEFT, buff=0).move_to(page(3.3, 7.25))
        self.slots = [cell.get_center() for cell in row]  # slot p holds bit p
        self.slot_labels = VGroup(*[text(str(p), 8, MUTED).next_to(row[p], DOWN, buff=0.1)
                                    for p in range(8)])
        self.cells = VGroup(*[bit_cell(bit) for bit in BITS])  # cells[k]: neighbour k
        for k, cell in enumerate(self.cells):
            cell.move_to(self.slots[k])
        self.code = self.code_text(0)
        self.maps = Group(*[self.start_map(s) for s in range(8)])
        self.maps.arrange_in_grid(2, 4, buff=(0.25 * CM, 0.2 * CM))
        self.maps.move_to(page(11.6, 5.3))
        self.focus = Rectangle(width=self.maps[0][1].width + 0.08,
                               height=self.maps[0][1].height + 0.08,
                               color=ORANGE, stroke_width=5)

    def ring_point(self, k: int) -> np.ndarray:
        dr, dc = NEIGHBOURS[k % 8]
        return self.grid.get_center() + np.array([dc, -dr, 0]) * (1.5 * CELL + 0.25)

    def code_text(self, start: int):
        label = text(f"= {code(start)}", 14.4, NAVY, bold=True)
        return label.next_to(self.slots[0], RIGHT, buff=BIT / 2 + 0.3)

    def start_map(self, start: int) -> Group:
        thumb = picture(example_maps()[1 + start], 1.7)
        caption = text(f"start {start}", 8, MUTED).next_to(thumb, UP, buff=0.08)
        return Group(caption, thumb)

    def rotate(self, run_time: float):
        self.start += 1
        s = self.start % 8
        moves = []
        for k, cell in enumerate(self.cells):
            p = (k - s) % 8
            arc = TAU / 6 if p == 7 else 0  # the bit that falls off wraps around
            moves.append(cell.animate(path_arc=arc).move_to(self.slots[p]))
        for v, label in enumerate(self.ring):
            moves.append(label.animate.move_to(self.ring_point(s + v)))
        moves.append(self.marker.animate.move_to(self.grid[RING[s]]))
        moves.append(Transform(self.code, self.code_text(s)))
        if self.focus in self.mobjects:
            moves.append(self.focus.animate.move_to(self.maps[s][1]))
        self.play(*moves, run_time=run_time)


class Repeat(DeckSlide):
    number = 7
    title = "Repeat"
    subtitle = "LBP of each map, applied at each level"
    origin = (6.98, 3.72)  # where the beamer tikz picture has (0, 0)
    column = 6.97  # right edge of the counts, from the origin

    def construct(self):
        maps = example_maps()
        root = picture(maps[0], 1.3).move_to(self.at(0, 0))
        level1 = Group(*[picture(maps[1 + k], 1.2).move_to(self.at(-5.25 + 1.5 * k, -1.7))
                         for k in range(8)])
        level2 = Group(*[picture(maps[9 + k], 1.2).move_to(self.at(-5.25 + 1.5 * k, -3.4))
                         for k in range(8)])
        edges1 = self.edges(root, level1, interpolate_color(ManimColor(WHITE),
                                                            ManimColor(NAVY), 0.6))
        edges2 = self.edges(level1[0], level2, interpolate_color(ManimColor(WHITE),
                                                                 ManimColor(ACCENT), 0.7))
        parent = Rectangle(width=level1[0].width + 0.08, height=level1[0].height + 0.08,
                           color=ORANGE, stroke_width=5).move_to(level1[0])

        counts = [self.count_label(str(count), f"level {level}", y)
                  for count, level, y in ((1, 0, 0), (8, 1, -1.7), (64, 2, -3.4))]

        self.step("The second trick: an LBP map is also an image, so we apply LBP "
                  "again. The image is level 0,")
        self.play(FadeIn(root), FadeIn(counts[0], shift=LEFT * 0.2))

        self.step("its 8 maps are level 1,")
        self.play(LaggedStart(*[Create(e) for e in edges1], lag_ratio=0.05),
                  LaggedStart(*[FadeIn(m) for m in level1], lag_ratio=0.08),
                  FadeIn(counts[1], shift=LEFT * 0.2))

        self.step("and their maps give 64 at level 2.")
        self.play(Create(parent))
        self.play(LaggedStart(*[Create(e) for e in edges2], lag_ratio=0.05),
                  LaggedStart(*[FadeIn(m) for m in level2], lag_ratio=0.08),
                  FadeIn(counts[2], shift=LEFT * 0.2))

        self.step("73 maps in total.")
        total = self.count_label("73", "maps", -4.15, ACCENT)
        rule = Line(self.at(self.column - 0.9, -3.78), self.at(self.column + 1.6, -3.78),
                    color=MUTED, stroke_width=1.5)
        numbers = VGroup(*[count[0] for count in counts])
        self.play(FadeOut(parent), Create(rule))
        self.play(TransformFromCopy(numbers, total[0]), FadeIn(total[1]))

    def at(self, x_cm: float, y_cm: float) -> np.ndarray:
        return page(self.origin[0] + x_cm, self.origin[1] - y_cm)

    def edges(self, parent, children, color) -> VGroup:
        return VGroup(*[Line(parent.get_bottom(), child.get_top(), color=color,
                             stroke_width=1.5) for child in children])

    def count_label(self, count: str, name: str, y: float, color: str = NAVY) -> VGroup:
        number = text(count, 14.4, color, bold=True)
        number.move_to(self.at(self.column, y), aligned_edge=RIGHT)
        label = text(name, 11, MUTED)
        label.move_to(self.at(self.column + 0.19, y), aligned_edge=LEFT)
        return VGroup(number, label.align_to(number, DOWN))


class Features(DeckSlide):
    number = 8
    title = "Feature Extraction"
    columns = ((0, "Level 0 (original)"), (1, "Level 1 map"), (9, "Level 2 map"))

    def construct(self):
        maps = example_maps()
        pictures, charts = Group(), VGroup()
        for i, (k, name) in enumerate(self.columns):
            x = 2.35 + 2.72 * i
            pictures.add(self.thumb(maps[k], name, x))
            charts.add(self.chart(maps[k], x))
        rows = self.stat_rows()

        self.step("For each map we take the histogram of its 256 codes and three "
                  "numbers from it: mean, variance and contrast.")
        self.play(LaggedStart(*[FadeIn(p) for p in pictures], lag_ratio=0.2))
        self.play(*[Create(chart[0]) for chart in charts],
                  *[FadeIn(chart[1]) for chart in charts])
        self.play(*[LaggedStart(*[GrowFromEdge(b, DOWN) for b in chart[2]],
                                lag_ratio=0.005) for chart in charts], run_time=1.5)
        for row in rows:
            self.play(FadeIn(row, shift=LEFT * 0.2), run_time=0.6)

        self.step("Mean and variance give 146 features, as in the paper's Table I; "
                  "adding contrast gives 219, as in Table II.")
        self.totals(rows)

    def thumb(self, image: np.ndarray, name: str, x: float) -> Group:
        thumb = picture(image, 2.43).move_to(page(x, 4.05))
        return Group(text(name, 10, INK).move_to(page(x, 2.6)), thumb)

    def chart(self, image: np.ndarray, x: float) -> VGroup:
        left, width = x - 1.11, 2.22
        axis = Line(page(left - 0.1, 7.63), page(left + width + 0.1, 7.63), color=MUTED,
                    stroke_width=1.5)
        ticks = VGroup(text("0", 8, MUTED).move_to(page(left, 7.92)),
                       text("255", 8, MUTED).move_to(page(left + width, 7.92)))
        bars = histogram_bars(histogram(image), page(left, 7.63), width, 1.6)
        return VGroup(axis, ticks, bars)

    def stat_rows(self) -> list[VGroup]:
        rows = []
        for i, name in enumerate(("mean", "variance", "contrast")):
            y = 3.89 + 0.77 * i
            label = text(name, 12, INK).move_to(page(11.29, y), aligned_edge=RIGHT)
            maths = formula(name, INK).scale(12 / 11)
            maths.move_to(page(11.73, y), aligned_edge=LEFT)
            rows.append(VGroup(label, maths))
        return rows

    def totals(self, rows):
        lines = []
        for i, (n, size, table) in enumerate(((2, 146, "Table I"), (3, 219, "Table II"))):
            color = ACCENT if n == 3 else NAVY
            main = text(f"73 maps × {n} = {size} features", 11, color, bold=True)
            line = VGroup(main, text(f"paper's {table}", 9, MUTED))
            line.arrange(DOWN, buff=0.08, aligned_edge=LEFT)
            lines.append(line.move_to(page(9.92, 6.55 + 0.95 * i), aligned_edge=LEFT))
        two = self.backing(VGroup(*rows[:2]))
        three = self.backing(VGroup(*rows))
        self.play(FadeIn(two.set_z_index(-1)), FadeIn(lines[0], shift=UP * 0.2))
        self.play(Transform(two, three), lines[0].animate.set_opacity(0.5),
                  FadeIn(lines[1], shift=UP * 0.2))

    def backing(self, rows: VGroup):
        box = card((rows.width + 0.5) / CM, (rows.height + 0.3) / CM, radius_pt=4)
        return box.move_to(rows)


class LDAClassifier(DeckSlide):
    number = 9
    title = "LDA Classifier"
    subtitle = "leave-one-out tested"
    means = np.array([[0.0, 0.0], [1.6, 1.3], [3.2, 0.0]])  # cm, as on the beamer slide
    cov = np.array([[0.09, 0.045], [0.045, 0.07]])
    colors = (ACCENT, ORANGE, NAVY)
    box = ((-0.9, 4.1), (-0.9, 2.2))

    def construct(self):
        rng = np.random.default_rng(3)
        clusters = []
        for mean, color in zip(self.means, self.colors):
            points = rng.multivariate_normal(mean, self.cov, 14)
            clusters.append(VGroup(*[self.dot(x, color) for x in points]))
        shapes = [self.ellipse(m, color) for m, color in zip(self.means, self.colors)]
        borders = VGroup(*[DashedLine(self.at(*a), self.at(*b), color=MUTED,
                                      stroke_width=2) for a, b in self.boundaries()])
        shared = text("one shared covariance", 10, MUTED).move_to(self.at(1.6, -1.25))
        g = formula("lda", INK).move_to(page(4.4, 7.58))

        self.step("The classifier is linear discriminant analysis, which we wrote in "
                  "NumPy.")
        self.play(LaggedStart(*[FadeIn(c, lag_ratio=0.1) for c in clusters],
                              lag_ratio=0.3))

        self.step("Each class is a Gaussian, and all classes share one covariance.")
        self.play(Create(shapes[0]))
        self.play(TransformFromCopy(shapes[0], shapes[1]),
                  TransformFromCopy(shapes[0], shapes[2]), FadeIn(shared))
        self.play(Create(borders), FadeIn(g))

        self.step("Level-2 features are linearly dependent, so we use the pseudo-inverse "
                  "of that matrix.")
        self.pseudo_inverse()

        self.step("We test with leave-one-out: train on all images but one, test on it, "
                  "and repeat for every image.")
        self.leave_one_out()

    def at(self, x: float, y: float) -> np.ndarray:
        return page(4.4 + x - 1.6, 4.75 - (y - 0.65))

    def dot(self, x: np.ndarray, color: str) -> Dot:
        return Dot(self.at(*x), radius=0.078 * CM, color=color)

    def ellipse(self, mean: np.ndarray, color: str) -> Ellipse:
        values, vectors = np.linalg.eigh(self.cov)
        width, height = 4 * np.sqrt(values[::-1]) * CM  # 2 standard deviations
        shape = Ellipse(width, height, color=color, stroke_width=3)
        shape.set_fill(color, 0.08)
        shape.rotate(np.arctan2(vectors[1, 1], vectors[0, 1]))
        return shape.move_to(self.at(*mean))

    def boundaries(self) -> list[tuple]:
        """Rays where two classes tie and beat the third, from the triple point."""
        w = np.linalg.inv(self.cov)
        bias = np.array([-0.5 * m @ w @ m for m in self.means])
        slopes = self.means @ w
        a = np.array([slopes[0] - slopes[1], slopes[0] - slopes[2]])
        b = np.array([bias[1] - bias[0], bias[2] - bias[0]])
        meet = np.linalg.solve(a, b)
        rays = []
        for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            normal = slopes[i] - slopes[j]
            direction = np.array([-normal[1], normal[0]]) / np.linalg.norm(normal)
            probe = meet + direction
            if probe @ slopes[k] + bias[k] > probe @ slopes[i] + bias[i]:
                direction = -direction
            rays.append((meet, meet + direction * self.reach(meet, direction)))
        return rays

    def reach(self, point: np.ndarray, direction: np.ndarray) -> float:
        steps = []
        for axis, (low, high) in enumerate(self.box):
            if direction[axis] > 1e-9:
                steps.append((high - point[axis]) / direction[axis])
            elif direction[axis] < -1e-9:
                steps.append((low - point[axis]) / direction[axis])
        return min(steps)

    def pseudo_inverse(self):
        sigma = formula("pinv", NAVY)
        name = text("pseudo-inverse", 11, NAVY, bold=True)
        line = VGroup(name, sigma).arrange(RIGHT, buff=0.15)
        sigma.align_to(name, DOWN)
        note = text("level-2 features are linearly dependent", 10, MUTED)
        block = VGroup(line, note).arrange(DOWN, buff=0.15).move_to(page(11.8, 7.75))
        self.play(FadeIn(block, shift=UP * 0.2))

    def leave_one_out(self):
        rows = VGroup()
        for r in range(5):
            row = VGroup(*[Square(0.32 * CM, stroke_width=0).set_fill(
                ORANGE if i == r else FAINT, 1) for i in range(12)])
            rows.add(row.arrange(RIGHT, buff=0.1 * CM))
        rows.arrange(DOWN, buff=0.23 * CM).move_to(page(11.8, 4.77))
        legend = VGroup()
        for color, name in ((ORANGE, "test"), (FAINT, "train")):
            swatch = Square(0.25 * CM, stroke_width=0).set_fill(color, 1)
            legend.add(VGroup(swatch, text(name, 10)).arrange(RIGHT, buff=0.1))
        legend.arrange(RIGHT, buff=0.5).next_to(rows, UP, buff=0.25).align_to(rows, LEFT)
        more = text("… once per image", 10, MUTED).next_to(rows, DOWN, buff=0.25)
        self.play(FadeIn(legend))
        self.play(LaggedStart(*[FadeIn(row, shift=DOWN * 0.1) for row in rows],
                              lag_ratio=0.4), run_time=2)
        self.play(FadeIn(more))
