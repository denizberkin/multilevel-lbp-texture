from manim import (DOWN, LEFT, RIGHT, UP, WHITE, FadeIn, FadeOut, GrowArrow, Group,
                   LaggedStart, Rectangle, VGroup)

from data import example_maps
from deck import (ACCENT, CM, INK, MUTED, NAVY, DeckSlide, card, flow, on_baseline,
                  page, picture, text)

TITLE = ("Implementation of", "Texture Classification with",
         "Multi-level Local Binary Patterns")
SUBTITLE = "A from-scratch re-implementation of Backes, EUSIPCO 2024"
AUTHORS = (("Berkin Deniz Kahya", "504251553"), ("Ahmet Baran Ünal", "514261002"),
           ("Anıl Can Eren", "STUDENT_ID"))
INFO = "BLG527E Machine Learning • Istanbul Technical University • January 2027"
TOPICS = (("Problem", ("texture data",)), ("Method", ("LBP → stats", "→ LDA")),
          ("Results", ("ours vs paper",)), ("Takeaways", ("challenges", "& lessons")))
DATASETS = (("Vistex", 54, 864), ("USPTex", 191, 2292), ("Brodatz", 40, 400))


def line_at(s: str, x_cm: float, y_cm: float, size: float = 11, color: str = MUTED,
            bold: bool = False):
    return on_baseline(text(s, size, color, bold), s, page(x_cm, y_cm))


def bordered(image) -> Group:
    border = Rectangle(width=image.width, height=image.height, color=WHITE,
                       stroke_width=3)
    return Group(image, border.move_to(image))


class Title(DeckSlide):
    number = 1

    def construct(self):
        self.step("Hi, we are Berkin Deniz Kahya, Ahmet Baran Ünal and Anıl Can Eren. "
                  "We implemented from scratch the EUSIPCO 2024 paper by Backes on "
                  "texture classification with multi-level local binary patterns.")
        lines = VGroup(*[line_at(line, 1.195, 1.767 + 0.88 * i, 20, NAVY, bold=True)
                         for i, line in enumerate(TITLE)])
        sub = line_at(SUBTITLE, 1.137, 4.367, color=ACCENT)
        authors = VGroup()
        for i, (name, student_id) in enumerate(AUTHORS):
            y = 5.41 + 0.55 * i
            authors.add(line_at(name, 1.17, y, color=INK))
            authors.add(line_at(student_id, 4.817, y))
        info = text(INFO, 10, MUTED).move_to(page(0.6, 9 - 1.45), aligned_edge=LEFT)
        thumbs = [self.thumb(k, m) for k, m in ((2, 9), (1, 1), (0, 0))]
        self.play(LaggedStart(*[FadeIn(line, shift=UP * 0.2) for line in lines],
                              FadeIn(sub), lag_ratio=0.15))
        self.play(FadeIn(authors, info),
                  LaggedStart(*[FadeIn(t, shift=LEFT * 0.3) for t in thumbs],
                              lag_ratio=0.3))

    def thumb(self, k: int, map_index: int) -> Group:
        image = picture(example_maps()[map_index], 2.1)
        return bordered(image.move_to(page(16 - 1.55 - 0.5 * k, 5.35 - 0.5 * k)))


class Contents(DeckSlide):
    number = 2
    title = "Contents"

    def construct(self):
        self.step("We cover the problem, the method, our results next to the paper's, "
                  "and what we learned.")
        cards = [self.topic(i, *topic) for i, topic in enumerate(TOPICS)]
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.3) for c in cards], lag_ratio=0.2))

    def topic(self, i: int, name: str, about: tuple[str, ...]) -> VGroup:
        box = card(3.2, 3.4).move_to(page(8 + (i - 1.5) * 3.55, 5.42))
        number = text(str(i + 1), 30, ACCENT, bold=True)
        number.move_to(box.get_top() + DOWN * 0.8 * CM)
        label = text(name, 12, NAVY, bold=True)
        label.move_to(box.get_center() + DOWN * 0.1 * CM)
        note = VGroup(*[text(line, 10, MUTED) for line in about]).arrange(DOWN, buff=0.1)
        note.move_to(box.get_bottom() + UP * 0.65 * CM)
        return VGroup(box, number, label, note)


class Data(DeckSlide):
    number = 3
    title = "Data"

    def construct(self):
        self.step("The task: given a small image, say which texture it shows.")
        image = picture("vistex_0", 3.0).move_to(page(5.2, 5.3))
        to_label = flow(image.get_right() + RIGHT * 0.4, image.get_right() + RIGHT * 2.2)
        guess = text("?", 30, ACCENT, bold=True).next_to(to_label, RIGHT, buff=0.4)
        label = text("bark", 20, ACCENT, bold=True).next_to(to_label, RIGHT, buff=0.4)
        self.play(FadeIn(image))
        self.play(GrowArrow(to_label), FadeIn(guess))
        self.play(FadeOut(guess, shift=UP * 0.2), FadeIn(label, shift=UP * 0.2))

        self.step("The paper uses three datasets: 54 classes from Vistex, 191 from "
                  "USPTex and 40 from Brodatz.")
        rows = [self.dataset_row(i, *dataset) for i, dataset in enumerate(DATASETS)]
        first = rows[0][0][0]
        rows[0][0].remove(first)  # the image above moves into its place
        self.play(FadeOut(to_label, label), image.animate.replace(first), run_time=0.8)
        self.play(LaggedStart(*[FadeIn(row, shift=RIGHT * 0.2) for row in rows],
                              lag_ratio=0.35))

    def dataset_row(self, i: int, name: str, classes: int, images: int) -> Group:
        y = 3.75 + 1.65 * i
        samples = Group(*[picture(f"{name.lower()}_{k}", 1.45) for k in range(4)])
        samples.arrange(RIGHT, buff=0.12 * CM).move_to(page(4.75, y))
        box = card(5.6, 1.3, radius_pt=4).move_to(page(11.45, y))
        title = text(name, 12, NAVY, bold=True)
        title.move_to(box.get_left() + RIGHT * 0.25 * CM, aligned_edge=LEFT)
        count = VGroup(text(str(classes), 12, ACCENT, bold=True),
                       text("classes", 10, MUTED))
        count.arrange(RIGHT, buff=0.08, aligned_edge=DOWN)
        size = text(f"{images} images", 10, MUTED)
        info = VGroup(count, size).arrange(DOWN, buff=0.08, aligned_edge=RIGHT)
        info.move_to(box.get_right() + LEFT * 0.25 * CM, aligned_edge=RIGHT)
        return Group(samples, VGroup(box, title, info))


class Idea(DeckSlide):
    number = 4
    title = "General idea"

    def construct(self):
        maps = example_maps()
        image = picture(maps[0], 2.1)
        stack = Group(*[picture(maps[1 + k], 1.8).shift((RIGHT + UP) * k * 0.12 * CM)
                        for k in reversed(range(8))])  # map 0 in front
        numbers = VGroup(text("219", 12, NAVY, bold=True), text("numbers", 10, NAVY))
        stats = VGroup(card(2.0, 2.0, radius_pt=4), numbers.arrange(DOWN, buff=0.08))
        lda = VGroup(card(1.8, 2.0, NAVY, radius_pt=4), text("LDA", 12, WHITE, bold=True))
        prediction = text("prediction", 12, ACCENT, bold=True)
        row = Group(image, stack, stats, lda, prediction)
        row.arrange(RIGHT, buff=0.9 * CM).move_to(page(8, 5.0))
        numbers.move_to(stats[0])
        lda[1].move_to(lda[0])
        arrows = [flow(a.get_right() + RIGHT * 0.05, b.get_left() + LEFT * 0.05)
                  for a, b in zip(row, row[1:])]
        captions = [text(s, 10, MUTED).next_to(mob, DOWN, buff=0.1) for s, mob in
                    zip(("image", "73 LBP maps", "histogram stats", "classifier"), row)]

        self.step("From one image we compute 73 local binary pattern maps.")
        self.play(FadeIn(image, captions[0]))
        self.play(GrowArrow(arrows[0]), FadeIn(captions[1]),
                  LaggedStart(*[FadeIn(m) for m in stack], lag_ratio=0.1))

        self.step("From each map we take a few histogram statistics, 219 numbers in "
                  "total.")
        self.play(GrowArrow(arrows[1]), FadeIn(stats, captions[2]))

        self.step("A linear discriminant analysis classifier then predicts the class.")
        self.play(GrowArrow(arrows[2]), FadeIn(lda, captions[3]))
        self.play(GrowArrow(arrows[3]), FadeIn(prediction))
