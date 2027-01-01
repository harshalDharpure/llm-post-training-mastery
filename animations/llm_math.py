"""Manim Community scenes for three worked LLM engineering examples."""

import numpy as np
from manim import (
    BOLD,
    DOWN,
    UP,
    AnimationGroup,
    Axes,
    Dot,
    FadeIn,
    FadeOut,
    Line,
    Mobject,
    Rectangle,
    ReplacementTransform,
    RoundedRectangle,
    Scene,
    Text,
    VGroup,
    Write,
)

BACKGROUND = "#0D1424"
PANEL = "#151F33"
BORDER = "#25354F"
INK = "#F1F5FF"
MUTED = "#A9BCD6"
MINT = "#59E6B1"
BLUE = "#74A9FF"
AMBER = "#FFC979"


def label(value: str, size: int = 25, color: str = INK, bold: bool = False) -> Text:
    options = {"font_size": size, "color": color}
    if bold:
        options["weight"] = BOLD
    return Text(value, **options)


def left_at(item: Mobject, x: float, y: float) -> Mobject:
    return item.move_to([x + item.width / 2, y, 0])


def panel(width: float, height: float, x: float, y: float) -> RoundedRectangle:
    card = RoundedRectangle(width=width, height=height, corner_radius=0.20)
    card.set_stroke(BORDER, width=1.6).set_fill(PANEL, opacity=1)
    return card.move_to([x, y, 0])


def stable_softmax(logits: list[float], temperature: float) -> np.ndarray:
    scaled = np.asarray(logits, dtype=float) / temperature
    exponentials = np.exp(scaled - scaled.max())
    return exponentials / exponentials.sum()


class LLMScene(Scene):
    def hold(self, seconds: float) -> None:
        self.wait(seconds, frozen_frame=False)

    def frame(self, index: str, title: str, description: str) -> None:
        self.camera.background_color = BACKGROUND
        self.add(
            left_at(label("LLM POST-TRAINING   /   MATH LAB", 19, MINT, True), -6.35, 3.55),
            label(index, 20, MUTED, True).move_to([6.0, 3.55, 0]),
            left_at(label(title, 48, INK, True), -6.35, 2.90),
            left_at(label(description, 23, MUTED), -6.35, 2.25),
            Line([-6.35, -3.24, 0], [6.35, -3.24, 0], color=BORDER, stroke_width=1.6),
            left_at(label("LLM POST-TRAINING MASTERY", 16, MUTED, True), -6.35, -3.59),
        )

    def takeaway(self, text: str) -> Text:
        return left_at(label(text, 23, INK, True), -6.35, -2.85)


class SoftmaxTemperature(LLMScene):
    """Keep the logits fixed and change their sampling distribution."""

    LOGITS = [3, 2, 0.5]
    COLORS = [BLUE, MINT, AMBER]

    def bars(self, temperature: float) -> VGroup:
        probabilities = stable_softmax(self.LOGITS, temperature)
        rows = VGroup()
        for token, probability, color, y in zip(
            ("A", "B", "C"), probabilities, self.COLORS, (0.83, -0.16, -1.15)
        ):
            width = 5.0 * probability
            fill = Rectangle(width=width, height=0.34, stroke_width=0)
            fill.set_fill(color, opacity=1)
            fill.move_to([-4.65 + width / 2, y, 0])
            rows.add(
                VGroup(
                    left_at(label(token, 25, color, True), -5.82, y),
                    fill,
                    label(f"{probability:.1%}", 25, INK, True).move_to([1.02, y, 0]),
                )
            )
        return rows

    def temperature_card(self, temperature: float, message: str) -> VGroup:
        return VGroup(
            left_at(label(f"T = {temperature:g}", 42, MINT, True), 2.53, 0.45),
            left_at(label("Logits stay fixed", 22, MUTED), 2.53, -0.32),
            left_at(label(message, 24, INK, True), 2.53, -1.02),
        )

    def construct(self) -> None:
        self.frame("01  /  03", "Softmax and temperature", "Turn scores into probabilities for the next token.")
        self.add(
            panel(8.0, 4.02, -2.32, -0.27), panel(4.46, 4.02, 4.14, -0.27),
            left_at(label("NEXT TOKEN PROBABILITIES", 17, MUTED, True), -5.82, 1.44),
            left_at(label("TEMPERATURE", 17, MUTED, True), 2.53, 1.44),
        )
        for y in (0.83, -0.16, -1.15):
            track = Rectangle(width=5.0, height=0.34, stroke_width=0).set_fill(BORDER, 1)
            self.add(track.move_to([-2.15, y, 0]))
        bars = self.bars(1)
        card = self.temperature_card(1, "Original distribution")
        tip = self.takeaway("Divide each score by T, exponentiate, then normalize to a total of 1.")
        self.add(bars, card, tip)
        self.hold(1.4)
        for temperature, message, caption in (
            (0.5, "Sharper distribution", "Lower T gives the highest-scoring token more probability."),
            (2, "Flatter distribution", "Higher T spreads probability across the alternatives."),
            (1, "Original distribution", "Temperature changes the sampling distribution. The logits stay fixed."),
        ):
            next_bars = self.bars(temperature)
            next_card = self.temperature_card(temperature, message)
            next_tip = self.takeaway(caption)
            self.play(
                ReplacementTransform(bars, next_bars), ReplacementTransform(card, next_card),
                FadeOut(tip), FadeIn(next_tip), run_time=0.8,
            )
            bars, card, tip = next_bars, next_card, next_tip
            self.hold(1.35)


class TokenWeightedLoss(LLMScene):
    """Show how two microbatches contribute to a token-average objective."""

    def token_grid(self, count: int, x: float, y: float, color: str) -> VGroup:
        cells = VGroup()
        for index in range(count):
            cell = RoundedRectangle(width=0.29, height=0.12, corner_radius=0.035, stroke_width=0)
            cell.set_fill(color, opacity=0.86)
            cell.move_to([x + 0.39 * (index % 10), y - 0.148 * (index // 10), 0])
            cells.add(cell)
        return cells

    def construct(self) -> None:
        self.frame("02  /  03", "Which loss should you average?", "Two microbatches can contain very different numbers of supervised tokens.")
        self.add(
            panel(6.05, 4.02, -3.3, -0.27), panel(6.05, 4.02, 3.3, -0.27),
            left_at(label("MICROBATCH A", 19, BLUE, True), -5.87, 1.39),
            left_at(label("MICROBATCH B", 19, MINT, True), 0.72, 1.39),
            left_at(label("10 supervised tokens", 30, INK, True), -5.87, 0.83),
            left_at(label("90 supervised tokens", 30, INK, True), 0.72, 0.83),
            left_at(label("Mean loss per token: 2.0", 22, MUTED), -5.87, 0.33),
            left_at(label("Mean loss per token: 1.0", 22, MUTED), 0.72, 0.33),
        )
        a_grid = self.token_grid(10, -5.7, -0.18, BLUE)
        b_grid = self.token_grid(90, 0.90, -0.18, MINT)
        self.add(a_grid, b_grid)
        caption = self.takeaway("Each square represents one supervised token.")
        self.add(caption)
        self.hold(1.8)
        totals = VGroup(
            left_at(label("10 × 2.0 = 20", 26, BLUE, True), -5.87, -1.83),
            left_at(label("90 × 1.0 = 90", 26, MINT, True), 0.72, -1.83),
        )
        self.play(AnimationGroup(*(FadeIn(total, shift=UP * 0.13) for total in totals), lag_ratio=0.25))
        self.hold(1.1)
        result = self.takeaway("(20 + 90) ÷ (10 + 90) = 1.10 mean loss per token")
        self.play(FadeOut(caption), Write(result), run_time=1.0)
        self.hold(2.5)
        contrast = self.takeaway("A mean of the two microbatch means gives 1.50 and weights batches equally.")
        self.play(FadeOut(result), FadeIn(contrast), run_time=0.6)
        self.hold(1.8)


class PPOClipping(LLMScene):
    """Plot the unclipped and clipped PPO objective for both advantage signs."""

    def objective(self, axes: Axes, advantage: int) -> VGroup:
        original = axes.plot(lambda r: r * advantage, x_range=[0.5, 1.5], color=MUTED, stroke_width=3)
        clipped = axes.plot(
            lambda r: min(r * advantage, np.clip(r, 0.8, 1.2) * advantage),
            x_range=[0.5, 1.5, 0.01], color=MINT, stroke_width=5,
        )
        edge = 1.2 if advantage > 0 else 0.8
        dot = Dot(axes.c2p(edge, edge * advantage), radius=0.07, color=AMBER)
        return VGroup(original, clipped, dot)

    def annotation(self, advantage: int) -> VGroup:
        if advantage > 0:
            lines = ("Positive advantage", "The sample scored above", "its expected return.", "The gain flattens at 1.2.")
        else:
            lines = ("Negative advantage", "The sample scored below", "its expected return.", "The gain flattens at 0.8.")
        return VGroup(
            left_at(label(lines[0], 25, INK, True), 2.73, 0.80),
            left_at(label(lines[1], 19, MUTED), 2.73, 0.31),
            left_at(label(lines[2], 19, MUTED), 2.73, -0.05),
            left_at(label(lines[3], 22, AMBER, True), 2.73, -0.73),
        )

    def construct(self) -> None:
        self.frame("03  /  03", "What PPO clipping changes", "The update uses the probability ratio and how well the sampled action scored.")
        self.add(
            panel(8.1, 4.15, -2.32, -0.30), panel(4.36, 4.15, 4.13, -0.30),
            left_at(label("OBJECTIVE PER SAMPLED ACTION", 17, MUTED, True), -5.85, 1.45),
            left_at(label("CLIP RANGE: 0.8 TO 1.2", 17, MUTED, True), 2.73, 1.45),
        )
        axes = Axes(
            x_range=[0.45, 1.55, 0.1], y_range=[-1.62, 1.62, 0.4],
            x_length=6.45, y_length=2.70,
            axis_config={"include_numbers": False, "include_ticks": False, "include_tip": False, "stroke_color": BORDER},
        ).move_to([-2.32, -0.21, 0])
        for ratio in (0.5, 0.8, 1.0, 1.2, 1.5):
            color = AMBER if ratio in (0.8, 1.2) else MUTED
            guide = Line(axes.c2p(ratio, -1.55), axes.c2p(ratio, 1.55), color=BORDER, stroke_width=1.4)
            tick = label(f"{ratio:.1f}", 17, color).next_to(axes.c2p(ratio, -1.58), DOWN, buff=0.1)
            self.add(guide, tick)
        self.add(
            axes,
            label("new probability ÷ old probability", 18, MUTED).move_to([-2.32, -2.05, 0]),
            left_at(label("clipped", 19, MINT, True), 2.73, -1.65),
            left_at(label("unclipped", 19, MUTED, True), 4.18, -1.65),
        )
        curves = self.objective(axes, 1)
        note = self.annotation(1)
        tip = self.takeaway("PPO uses the smaller of the unclipped and clipped contributions.")
        self.add(curves, note, tip)
        self.hold(2.4)
        next_curves = self.objective(axes, -1)
        next_note = self.annotation(-1)
        self.play(ReplacementTransform(curves, next_curves), FadeOut(note), FadeIn(next_note), run_time=1)
        self.hold(2.4)
        takeaway = self.takeaway("Clipping limits the incentive to move farther in the favorable direction.")
        self.play(FadeOut(tip), FadeIn(takeaway), run_time=0.6)
        self.hold(2.0)
