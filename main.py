import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

# ruff: noqa: F403, F405
from manim import *


def build_signal(N, freqs):
    return np.sum(
        [[np.cos(x / fs * freq * np.pi * 2) for x in range(N)] for freq in freqs],
        axis=0,
    ) / (len(freqs) - 1)


N = 64
freq = 30_000
fs = 128_000
signal = build_signal(N, [14_000, 30_000, 2_000, 49_000])
k = int(freq * N / fs)

freqs = np.fft.fftfreq(N, 1 / fs)[: N // 2] / 1000
magnitudes = np.abs(np.fft.fft(signal))[: N // 2]


class SignalFFT(Scene):
    def construct(self):
        """
        Imagine that you're listening to a phone line and buried in the signal
        there's a 30 kilohertz tone. How do you know if it's there or not?
        """

        font_size = 38
        axes = Axes(
            x_range=[0, N - 1, 1],
            y_range=[-1.5, 1.5, 0.5],
            x_length=7,
            y_length=3,
            axis_config={"include_tip": False},
        )
        dots = VGroup(
            *[Dot(axes.c2p(i, signal[i]), radius=0.05, color=BLUE) for i in range(N)]
        )
        lines = VGroup(
            *[
                Line(axes.c2p(i, 0), axes.c2p(i, signal[i]), color=BLUE, stroke_width=2)
                for i in range(N)
            ]
        )
        sig_group = VGroup(axes, dots, lines)

        ft = (
            MathTex(
                r"X(e^{j\omega}) = ???",
                font_size=font_size,
                substrings_to_isolate=["\omega", "???"],
            )
            .to_edge(UP, buff=0.6)
            .set_color_by_tex("\omega", GREEN)
            .set_color_by_tex("???", BLUE)
        )

        self.play(Create(axes), run_time=0.5)
        self.play(Create(lines), Create(dots), run_time=0.8)
        self.play(Write(ft))
        self.wait(2)
        self.play(FadeOut(ft))

        """
        To make this concrete, Let's say you have 64 samples, N, sampled at 128khz, 
        fs, and your objective is to detect a 30khz frequency, f.
        """

        params = (
            VGroup(
                MathTex(f"N = {N}", font_size=font_size),
                MathTex(f"f_s = {int(fs / 1000)}kHz", font_size=font_size),
                MathTex(f"f = {int(freq / 1000)}kHz", font_size=font_size),
            )
            .arrange(RIGHT, buff=0.6)
            .to_edge(UP)
        )
        b1 = SurroundingRectangle(params[0])
        b2 = SurroundingRectangle(params[1])
        b3 = SurroundingRectangle(params[2])
        self.play(Write(params))
        self.play(Write(b1))
        self.play(FadeOut(b1))
        self.play(Write(b2))
        self.play(FadeOut(b2))
        self.play(Write(b3))
        self.play(FadeOut(b3))
        self.wait(2.5)

        fft_max = magnitudes.max()
        fft_axes = Axes(
            x_range=[0, freqs[-1], 10],
            y_range=[0, fft_max * 1.2, fft_max / 4],
            x_length=6,
            y_length=3.5,
            axis_config={"include_tip": False},
            x_axis_config={"numbers_to_include": [0, 16, 32, 48, 64]},
        ).to_edge(RIGHT, buff=0.4)

        fft_label = Text("FFT Spectrum", font_size=30, color=GREEN).next_to(
            fft_axes, UP
        )
        x_label = Text("kHz", font_size=18).next_to(fft_axes, DOWN, buff=0.25)
        y_label = (
            Text("Magnitude", font_size=18)
            .next_to(fft_axes, LEFT, buff=0)
            .rotate(90 * DEGREES)
        )

        stems = VGroup()
        for f, m in zip(freqs, magnitudes):
            top = fft_axes.c2p(f, m)
            bot = fft_axes.c2p(f, 0)
            stems.add(Line(bot, top, color=GREEN, stroke_width=2))
            stems.add(Dot(top, radius=0.06, color=GREEN))

        self.play(FadeOut(sig_group))
        self.play(Create(fft_axes), Write(fft_label))

        """
        Naively, you might compute the fft of this buffer and measure the magnitude of 
        the 30khz frequency component. In a 64-point fft, the index of our frequency will
        be that frequency, 30khz, multiplied by the number of samples, 64,
        and divided by the sample rate, 128khz. I'll call this index `k`. In
        this case, the frequency magnitude of `k` is 11 (plot fft mag). You could
        then make a decision, given the magnitude, about whether or not `k` is
        a well represented frequency. In this case, you could say that if the
        magnitude of a frequency is above 5 then we have _detected_ it. Of course, 
        this value depends on both the frequencies and the number of samples, so 
        you'd want to massage it first.

        X_k = fft(x_N) \qquad k=0, \ldots, N-1
        |X[15]| = 11
        """

        fft_eqs = (
            VGroup(
                MathTex(r"X_k = ", r"\text{fft}", r"(x_n)", font_size=font_size),
                MathTex(r"k = \frac{f \cdot N}{f_s} = ", "15", font_size=font_size),
                MathTex(r"|X[", "15", r"]| = 11", font_size=font_size),
            )
            .arrange(DOWN, buff=0.6)
            .to_edge(LEFT, buff=0.8)
        )
        fft_eqs[0][1].set_color(GREEN)
        fft_eqs[1][1].set_color(BLUE)
        fft_eqs[1][1].set_color(BLUE)
        fft_eqs[2][1].set_color(BLUE)

        self.play(Write(fft_eqs[0]), Write(y_label), Write(x_label), Create(stems))
        self.wait(2)
        self.play(Write(fft_eqs[1]))
        self.wait(4)
        self.play(Write(fft_eqs[2]))
        self.wait(2)


class SignalDFT(Scene):
    def construct(self):
        """
        In any case, the fft is not ideal, in this example we're computing 192 
        complex multiplications and throwing away 98% of the results. A better 
        solution would be a single point dft, but it still requires 64 complex 
        multiplications (show single point dft).

        X_k = \sum_{n=0}^{N-1} x_n e^{-j 2\pi kn / N} \qquad k=0, \ldots, N-1 \\
        X[15] = \sum_{n=0}^{63} x_n e^{-j 2\pi 15n / 64} \\
        |X[15]| = 11
        """

        font_size = 52
        dft_eqs = MathTex(
            r"X[15] &= \sum_{n=0}^{63} x_n e^{-j \frac{2\pi 15n}{64}}",
            font_size=font_size,
            substrings_to_isolate=["n=0", "63", "64", "15"],
        )
        dft_eqs.set_color_by_tex_to_color_map(
            {
                "15": BLUE,
                "n=0": RED,
                "63": RED,
                "64": RED,
            }
        )

        self.play(Write(dft_eqs))
        self.wait(1)

        b1 = SurroundingRectangle(dft_eqs.get_part_by_tex("n=0"), color=YELLOW)
        b2 = SurroundingRectangle(dft_eqs.get_part_by_tex("63"), color=YELLOW)
        self.play(Write(b1), Write(b2))
        self.wait(0.5)
        self.play(FadeOut(b1), FadeOut(b2))
        self.wait(2)


class TitleCard(Scene):
    def construct(self):
        """
        There's a smarter solution to this problem, called the Goertzel algorithm
        and I'll show you how it builds on simple concepts in the frequency domain
        to reduce run time computation.
        """

        font_size = 48
        title = Text("The Goertzel Algorithm", font_size=font_size, color=YELLOW)
        subtitle = Text(
            "Single Tone Detection  ·  13.17",
            font_size=24,
            color=GRAY_B,
        )
        group = VGroup(title, subtitle).arrange(DOWN, buff=0.4)

        self.play(Write(title), run_time=0.8)
        self.play(FadeIn(subtitle, shift=UP * 0.2))
        self.wait(2)

        self.play(FadeOut(group))


class ComplexResonatorZPlane(Scene):
    def construct(self):
        """
        Let's switch over to the z-domain and introduce the complex resonator,
        the filter that the Goertzel algorithm is based on.
        You can see in the transfer function there is a pole on the unit circle
        when z is equal to e^jomega. A pole on the unit circle means infinite
        gain at that frequency, so the filter resonates strongly with the frequency
        bin k.
        """

        font_size = 42

        k = 15
        N = 64
        angle = 2 * PI * k / N

        title = Text("Complex Resonator", font_size=font_size, color=YELLOW)
        title = VGroup(title, Underline(title)).to_edge(UP)

        tf = MathTex(
            r"H(z) &= \frac{1}{1 - e^{j \omega} z^{-1}} \\ \omega &= \frac{2\pi k}{N}",
            font_size=font_size,
            substrings_to_isolate=["k", "N", "\omega"],
        )
        tf.set_color_by_tex("\omega", GREEN)
        tf.set_color_by_tex("k", BLUE)
        tf.set_color_by_tex("N", RED)

        resonator = VGroup(title, tf).arrange(DOWN, buff=1.2).to_edge(LEFT)

        omega_box = SurroundingRectangle(
            resonator[1].get_part_by_tex("\omega"), color=YELLOW
        )
        k_box = SurroundingRectangle(resonator[1].get_part_by_tex("k"), color=YELLOW)

        self.play(Write(resonator))
        self.wait()

        axes = Axes(
            x_range=[-1.5, 1.5, 0.5],
            y_range=[-1.5, 1.5, 0.5],
            x_length=6,
            y_length=6,
            axis_config={"include_tip": False},
        ).to_edge(RIGHT, buff=1.2)

        x_label = axes.get_x_axis_label(r"\text{Re}")
        y_label = axes.get_y_axis_label(r"\text{Im}")

        unit_circle = Circle(
            radius=axes.get_x_axis().get_unit_size(),
            color=WHITE,
            stroke_width=1.5,
        )
        unit_circle.move_to(axes.get_origin())

        pole_x = np.cos(angle)
        pole_y = np.sin(angle)
        pole_point = axes.c2p(pole_x, pole_y)
        origin_point = axes.get_origin()

        dotted_line = DashedLine(
            origin_point,
            pole_point,
            dash_length=0.1,
            color=BLUE,
        )

        pole_marker = Cross(
            scale_factor=0.12,
            stroke_color=YELLOW,
            stroke_width=3,
        ).move_to(pole_point)

        pole_label = MathTex(
            r"e^{j\omega}",
            font_size=38,
            substrings_to_isolate=["\omega"],
        )
        pole_label.set_color_by_tex("\omega", GREEN)
        pole_label.next_to(pole_point, UR, buff=0.15)

        self.play(Create(axes), Write(x_label), Write(y_label))
        self.play(Create(unit_circle))
        self.play(Create(dotted_line))
        self.play(Create(pole_marker), Write(pole_label), Write(omega_box))
        self.wait(0.5)
        self.play(Write(k_box), FadeOut(omega_box))
        self.wait(0.5)
        self.play(FadeOut(k_box))
        self.wait(2)

        freq_axes = Axes(
            x_range=[0, fs / 1000, fs / 4000],
            y_range=[-10, 40, 10],
            x_length=6,
            y_length=6,
            axis_config={"include_tip": False},
            x_axis_config={
                "numbers_to_include": np.arange(0, fs / 1000 + 1, fs / 4000)
            },
            y_axis_config={"numbers_to_include": np.arange(-40, 41, 20)},
        ).to_edge(RIGHT, buff=1.2)

        freq_x_label = freq_axes.get_x_axis_label(r"\text{kHz}")
        freq_y_label = freq_axes.get_y_axis_label(r"\text{dB}")

        w = np.linspace(0, 2 * np.pi, 1024)
        freqs = w * fs / (2 * np.pi)
        z = np.exp(1j * w)
        H = 1 / (1 - np.exp(1j * 2 * np.pi * k / N) * z**-1)
        H = np.clip(20 * np.log10(np.abs(H)), -40, 40)

        freq_plot = freq_axes.plot_line_graph(
            x_values=freqs / 1000,
            y_values=H,
            add_vertex_dots=False,
            line_color=BLUE,
            stroke_width=2,
        )

        target_freq = k * fs / N
        vert_line = freq_axes.get_vertical_line(
            freq_axes.c2p(target_freq / 1000, 40),
            color=RED,
            line_func=DashedLine,
        )

        self.play(
            ReplacementTransform(axes, freq_axes),
            ReplacementTransform(x_label, freq_x_label),
            ReplacementTransform(y_label, freq_y_label),
            FadeOut(unit_circle),
            FadeOut(dotted_line),
            FadeOut(pole_marker),
            FadeOut(pole_label),
        )
        self.play(Create(freq_plot))
        self.play(Create(vert_line))
        self.wait(2)

        """
        Looking closer at the transfer function, we can solve for the z-transform 
        of Y, and derive the time domain function.

        H(z) = \frac{Y(z)}{X(z)} = \frac{1}{1 - e^{j\omega} z^{-1}}
        Y(z) \left( 1 - e^{j\omega} z^{-1} \right) = X(z) \\
        Y(z) - e^{j\omega} z^{-1} Y(z) = X(z)
        Y(z) = X(z) + e^{j\omega} z^{-1} Y(z) \\
        y[n] = x[n] + e^{j\omega} y[n-1] \\
        """

        font_size = 54

        new_tf = MathTex(
            r"H(z) = \frac{1}{1 - e^{j \omega} z^{-1}}",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        )
        new_tf.set_color_by_tex("\omega", GREEN)
        new_tf.move_to(ORIGIN)

        self.play(
            FadeOut(title),
            FadeOut(freq_axes),
            FadeOut(freq_x_label),
            FadeOut(freq_y_label),
            FadeOut(freq_plot),
            FadeOut(vert_line),
            ReplacementTransform(tf, new_tf),
        )
        self.wait(1)

        equations = [
            r"H(z) = \frac{1}{1 - e^{j \omega} z^{-1}}",
            r"H(z) = \frac{Y(z)}{X(z)} = \frac{1}{1 - e^{j\omega} z^{-1}}",
            r"Y(z) \left( 1 - e^{j\omega} z^{-1} \right) = X(z)",
            r"Y(z) - e^{j\omega} z^{-1} Y(z) = X(z)",
            r"Y(z) = X(z) + e^{j\omega} z^{-1} Y(z)",
            r"y[n] = x[n] + e^{j\omega} y[n-1]",
        ]

        tf = new_tf
        for eq in equations[1:]:
            new_tf = (
                MathTex(
                    eq,
                    font_size=font_size,
                    substrings_to_isolate=["\omega"],
                )
                .set_color_by_tex(r"\omega", GREEN)
                .move_to(ORIGIN)
            )
            self.play(ReplacementTransform(tf, new_tf), run_time=0.5)
            self.wait(1)
            tf = new_tf

        """
        And we arrive to something that looks a lot like the original single
        point dft. In fact, the magnitude of the value in y of N - 1 is equal to
        the magnitude of the fourier transform at e^jomega. The phases are
        different for reasons that are outside the scope of this video but just
        know that you can find the equivalent phase by rotating y of N - 1 by
        e^-jomega(N - 1).
        """

        self.play(tf.animate.shift(UP * 1.5))
        dft_eq = MathTex(
            r"\left| X(e^{j\omega}) \right| = \left| y[N-1] \right|",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        ).set_color_by_tex(r"\omega", GREEN)
        self.play(Write(dft_eq))
        self.wait(2)

        phase_eq = (
            MathTex(
                r"\angle X(e^{j\omega}) = \angle e^{-j\omega (N - 1)} y[N-1]",
                font_size=font_size,
                substrings_to_isolate=["\omega"],
            )
            .set_color_by_tex(r"\omega", GREEN)
            .move_to(DOWN * 1.5)
        )
        self.play(Write(phase_eq))
        self.wait(2)


class GoertzelFilter(Scene):
    def construct(self):
        """
        That being said, this filter is no more efficient that the dft we
        started with, so lets return to the complex resonator's transfer
        function. We can remove the complex coefficient
        in the denominator by multiplying the numerator and denominator by the complex
        conjugate of the denominator.
        """

        font_size = 54

        resonator_eq = MathTex(
            r"y[n] = x[n] + e^{j\omega} y[n-1]",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        ).set_color_by_tex(r"\omega", GREEN)
        self.play(Write(resonator_eq), run_time=0.75)
        self.wait(1)

        tf = MathTex(
            r"H(z) = \frac{1}{1 - e^{j\omega} z^{-1}}",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        ).set_color_by_tex(r"\omega", GREEN)

        self.play(ReplacementTransform(resonator_eq, tf))
        self.wait(3)

        tf2 = MathTex(
            r"H(z) = \frac{1}{1 - e^{j\omega} z^{-1}} \cdot \frac{1 - e^{-j\omega} z^{-1}}{1 - e^{-j\omega} z^{-1}}",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        ).set_color_by_tex(r"\omega", GREEN)

        self.play(ReplacementTransform(tf, tf2))
        tf = tf2
        self.wait(1)

        """
        In the z-plane, this looks like adding an aliased
        pole where z is equal to e^-jw and then zeroing that pole. 
        """

        k = 10
        N = 64
        angle = 2 * PI * k / N

        axes = Axes(
            x_range=[-1.5, 1.5, 0.5],
            y_range=[-1.5, 1.5, 0.5],
            x_length=7,
            y_length=7,
            axis_config={"include_tip": False},
        )

        x_label = axes.get_x_axis_label(r"\text{Re}")
        y_label = axes.get_y_axis_label(r"\text{Im}")

        unit_circle = Circle(
            radius=axes.get_x_axis().get_unit_size(),
            color=WHITE,
            stroke_width=1.5,
        )
        unit_circle.move_to(axes.get_origin())

        def pole(angle, label):
            pole_x = np.cos(angle)
            pole_y = np.sin(angle)
            pole_point = axes.c2p(pole_x, pole_y)
            origin_point = axes.get_origin()

            dotted_line = DashedLine(
                origin_point,
                pole_point,
                dash_length=0.1,
                color=BLUE,
            )

            pole_marker = Cross(
                scale_factor=0.12,
                stroke_color=YELLOW,
                stroke_width=3,
            ).move_to(pole_point)

            pole_label = MathTex(
                label,
                font_size=45,
                substrings_to_isolate=["\omega"],
            )
            pole_label.set_color_by_tex("\omega", GREEN)
            pole_label.next_to(pole_point, RIGHT, buff=0.3)

            return VGroup(dotted_line, pole_marker, pole_label)

        hole_x = np.cos(-angle)
        hole_y = np.sin(-angle)
        hole_point = axes.c2p(hole_x, hole_y)
        hole_marker = Circle(radius=0.2, stroke_color=RED, stroke_width=5).move_to(
            hole_point
        )

        positive_pole = pole(angle, r"e^{j\omega}")
        negative_pole = pole(-angle, r"e^{-j\omega}")

        self.play(tf.animate.set_opacity(0.1), run_time=0.5)
        self.play(
            Create(axes),
            Write(x_label),
            Write(y_label),
            Write(unit_circle),
            Write(positive_pole),
            run_time=1,
        )
        self.play(Write(negative_pole))
        self.wait(0.5)
        self.play(Write(hole_marker))
        self.wait(1)

        tangent = VGroup(
            axes,
            x_label,
            y_label,
            unit_circle,
            positive_pole,
            negative_pole,
            hole_marker,
        )

        self.play(FadeOut(tangent))
        self.play(tf.animate.set_opacity(1), run_time=0.5)
        self.wait(1)

        """
        After simplifying, 
        the coefficient in the denominator has become real but notice how a complex 
        coefficient has snuck into the numerator. Well, this actually turns out to be ok 
        and I'll show you why in a minute. This is the Goertzel filter, of which we
        will derive the Goertzel algorithm, and there is an important distinction here between
        filter and algorithm, relating to how you handle the complex coefficient
        in the numerator.
        """

        tf2 = MathTex(
            r"H(z) = \frac{1 - e^{-j\omega} z^{-1}}{1 - (e^{j\omega} + e^{-j\omega}) z^{-1} + z^{-2}}",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        ).set_color_by_tex(r"\omega", GREEN)
        self.play(ReplacementTransform(tf, tf2), run_time=0.5)
        self.wait(1)
        tf = tf2

        tf2 = MathTex(
            r"H(z) = \frac{1 - ",
            r"e^{-j\omega}",
            r" z^{-1}}{1 - ",
            r"2\cos(\omega)",
            r"z^{-1} + z^{-2}}",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        ).set_color_by_tex(r"\omega", GREEN)
        self.play(ReplacementTransform(tf, tf2), run_time=0.5)
        self.wait(1)
        tf = tf2

        num_coeff = SurroundingRectangle(tf[1])
        den_coeff = SurroundingRectangle(tf[3])

        self.play(Write(den_coeff), run_time=0.5)
        self.play(FadeOut(den_coeff), run_time=0.5)

        self.wait(2)
        self.play(Write(num_coeff), run_time=0.5)
        self.play(FadeOut(num_coeff), run_time=0.5)

        title = Text("Goertzel Filter", font_size=font_size, color=YELLOW)
        title = VGroup(title, Underline(title)).to_edge(UP)
        self.wait(4)
        self.play(Write(title))

        self.wait(6)
        self.play(Write(num_coeff), run_time=0.5)
        self.play(FadeOut(num_coeff), run_time=0.5)
        self.wait(2)


class GoertzelAlgorithm(Scene):
    def construct(self):
        """
        Just like before, we can solve for the z-transform and derive the time
        domain function, however, this time there are two, one in the numerator
        and one in the denominator.
        """

        font_size = 54

        tf = MathTex(
            r"H(z) = \frac{",
            r"1 - e^{-j\omega} z^{-1}",
            r"}{",
            r"1 - 2\cos(\omega) z^{-1} + z^{-2}",
            r"}",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        ).set_color_by_tex(r"\omega", GREEN)
        self.play(Write(tf))

        b1 = SurroundingRectangle(tf[1])
        b2 = SurroundingRectangle(tf[3])

        self.wait(3)
        self.play(Write(b1), run_time=0.5)
        self.play(FadeOut(b1), run_time=0.5)
        self.play(Write(b2), run_time=0.5)
        self.play(FadeOut(b2), run_time=0.5)
        self.wait(2)

        """
        I'll start with the feedback path in the denominator and define an
        intermediate sequence, W, for the output of X.
        """

        tf2 = MathTex(
            r"\frac{W(z)}{X(z)} = \frac{1}{1 - 2\cos(\omega) z^{-1} + z^{-2}}",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        ).set_color_by_tex(r"\omega", GREEN)
        self.play(ReplacementTransform(tf, tf2), run_time=0.5)
        tf = tf2

        self.wait(3)
        tf2 = MathTex(
            r"X(z) = W(z) \cdot (1 - 2\cos(\omega) z^{-1} + z^{-2})",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        ).set_color_by_tex(r"\omega", GREEN)
        self.play(ReplacementTransform(tf, tf2), run_time=0.5)
        tf = tf2

        self.wait(1)
        tf2 = MathTex(
            r"X(z) = W(z) - 2\cos(\omega) z^{-1} W(z) + z^{-2} W(z)",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        ).set_color_by_tex(r"\omega", GREEN)
        self.play(ReplacementTransform(tf, tf2), run_time=0.5)
        tf = tf2

        """
        W, in this case, refers to the intermediate output sequence.
        """

        self.wait(1)
        tf2 = MathTex(
            r"W(z)",
            r"=",
            r"X(z)",
            r"+",
            r"2\cos(\omega)",
            r"z^{-1}",
            r"W(z)",
            r"-",
            r"z^{-2}",
            r"W(z)",
            font_size=font_size,
        ).set_color_by_tex(r"\omega", GREEN)
        self.play(ReplacementTransform(tf, tf2), run_time=0.5)
        tf = tf2

        w1 = SurroundingRectangle(tf2[0], color=YELLOW)
        w2 = SurroundingRectangle(tf2[6], color=YELLOW)
        w3 = SurroundingRectangle(tf2[9], color=YELLOW)
        ws = VGroup(w1, w2, w3)

        self.wait(1)
        self.play(Write(ws), run_time=0.5)
        self.play(FadeOut(ws), run_time=0.5)

        self.wait(1)
        tf2 = MathTex(
            r"w[n] = x[n] + 2cos(\omega) w[n - 1] - w[n - 2]",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        ).set_color_by_tex(r"\omega", GREEN)
        self.play(ReplacementTransform(tf, tf2), run_time=0.5)
        self.wait(1)
        w = tf2

        """
        I'll leave this up here and return back to the feedforward path in the
        numerator of the transfer function, this time solving for the output
        z-transform Y, given the intermediate sequence W.
        """

        tf = MathTex(
            r"H(z) = \frac{",
            r"1 - e^{-j\omega} z^{-1}",
            r"}{",
            r"1 - 2\cos(\omega) z^{-1} + z^{-2}",
            r"}",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        ).set_color_by_tex(r"\omega", GREEN)
        self.play(w.animate.to_edge(UP), Write(tf), run_time=0.5)
        self.wait(2)

        tf2 = MathTex(
            r"\frac{Y(z)}{W(z)} = \frac{1 - e^{-j\omega} z^{-1}}{1}",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        ).set_color_by_tex(r"\omega", GREEN)
        self.play(ReplacementTransform(tf, tf2), run_time=0.5)
        tf = tf2

        self.wait(1)
        tf2 = MathTex(
            r"Y(z) = W(z) \cdot (1 - e^{-j\omega} z^{-1})",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        ).set_color_by_tex(r"\omega", GREEN)
        self.play(ReplacementTransform(tf, tf2), run_time=0.5)
        tf = tf2

        self.wait(1)
        tf2 = MathTex(
            r"Y(z) = W(z) - e^{-j\omega} z^{-1} W(z)",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        ).set_color_by_tex(r"\omega", GREEN)
        self.play(ReplacementTransform(tf, tf2), run_time=0.5)
        tf = tf2

        self.wait(1)
        tf2 = MathTex(
            r"y[n] = ",
            r"w[n]",
            r" - e^{-j\omega} ",
            r"w[n - 1]",
            font_size=font_size,
            substrings_to_isolate=["\omega"],
        ).set_color_by_tex(r"\omega", GREEN)
        self.play(ReplacementTransform(tf, tf2), run_time=0.5)
        y = tf2

        """
        Now I'll bring down the function for w and you can see there are two
        filter stages. If you were to pass each sample through these two
        stages in series, as the derivation has shown, then you would
        _still_ be multiplying every sample with a complex coefficient. 
        """

        self.wait(1)
        self.play(y.animate.move_to(DOWN), w.animate.move_to(UP))
        self.wait(4)

        """
        But notice how y only depends on the values of w, in other words,
        this filter has no state. Furthermore, recall how the valuable 
        frequency information is found at the end of the complex resonator's
        sequence. Here's where that distinction comes in, the Goertzel algorithm 
        only computes the value of y once every N samples. And to be clear, y_g 
        is mathmatically equivalent to the comlpex resonator I showed before, we 
        can still equate the magnitude and phase of y_g to the fourier transform 
        of e^jw.
        """

        title = Text("Goertzel Algorithm", font_size=font_size, color=YELLOW)
        title = VGroup(title, Underline(title)).to_edge(UP)

        yn1 = (
            MathTex(
                r"y_{G} = w[N-1] e^{-j\omega} w[N - 2]",
                font_size=font_size,
                substrings_to_isolate=["\omega"],
            )
            .set_color_by_tex(r"\omega", GREEN)
            .move_to(DOWN)
        )

        w1 = SurroundingRectangle(y[1])
        w2 = SurroundingRectangle(y[3])
        self.play(Write(w1), Write(w2), run_time=0.5)
        self.wait(0.5)
        self.play(FadeOut(w1), FadeOut(w2), run_time=0.5)

        self.wait(4)
        self.play(Write(title), ReplacementTransform(y, yn1))

        mag_eq = (
            MathTex(
                r"\left| X(e^{j\omega}) \right| = \left| y_G \right|",
                font_size=font_size,
                substrings_to_isolate=["\omega"],
            )
            .set_color_by_tex(r"\omega", GREEN)
            .move_to(DOWN)
        )

        phase_eq = (
            MathTex(
                r"\angle X(e^{j\omega}) = \angle e^{-j\omega (N - 1)} y_G",
                font_size=font_size,
                substrings_to_isolate=["\omega"],
            )
            .set_color_by_tex(r"\omega", GREEN)
            .move_to(DOWN * 2)
        )

        self.wait(4)
        self.play(
            w.animate.move_to(UP * 2),
            yn1.animate.move_to(UP),
            Write(mag_eq),
            Write(phase_eq),
        )
        self.wait(2)


class ComplexityTable(Scene):
    def construct(self):
        """
        We can easily compare the cost of the single bin dft with respect to
        the Goertzel algorithm for any N number of samples. Because the Goertzel
        algorithm assumes real valued input, we should look to the equivalent
        single bin dft. In this case, the number of multiplications is cut in half.
        """

        font_size = 54

        title = Text("Complexity", font_size=font_size, color=YELLOW)
        title = VGroup(title, Underline(title)).to_edge(UP)

        t = Table(
            [
                ["4N", "2N"],
                ["2N", "2N"],
                ["N + 2", "2N + 1"],
            ],
            row_labels=[
                Text("Complex Single-bin DFT", font_size=24),
                Text("Real Single-bin DFT", font_size=24),
                Text("Goertzel", font_size=24),
            ],
            col_labels=[
                Text("Real multiplies", font_size=24),
                Text("Real additions", font_size=24),
            ],
            top_left_entry=Text("Method", font_size=24),
            include_outer_lines=True,
            element_to_mobject=MathTex,
            line_config={"stroke_width": 1, "color": YELLOW},
        )
        t.remove(*t.get_vertical_lines())
        t.remove(*t.get_horizontal_lines()[3:5])
        t.scale(0.7).move_to(ORIGIN)
        self.play(Write(title), Write(t), run_time=1.5)
        self.wait(2)

        ent = t.get_entries_without_labels()
        b1 = SurroundingRectangle(ent[2])
        b2 = SurroundingRectangle(ent[4])

        self.play(Write(b1), Write(b2), run_time=0.5)
        self.wait(2)
        self.play(FadeOut(title), FadeOut(t), FadeOut(b1), FadeOut(b2))


class GoertzelAdvantages(Scene):
    def construct(self):
        """
        So, up till now, I've described the functionality of the Goertzel algorithm
        in terms of the fft because that should be familiar to you but there are
        several advantages that the complex resonator gives us. First, we do not
        need to collect a sample buffer before processing, the filter can operate on
        samples as they are recorded. Second, N does not need to be an integer power of
        2. Third, the resonant frequency can be any value between zero and the sample
        rate, it is not restricted to integer values of k. Fourth, if you have m
        different frequencies to measure, an m number of Goertzel algorithms is more
        efficient if m is less than log_2(N). For example, when N is equal to 64, you
        can measure up to 5 frequencies before loosing efficiency.

        1. Real time
        2. N != 2^k
        3. 0 \lt \omega \lt f_s
        4. Faster when M \lt log_2{N}
        """

        font_size = 54

        title = Text("Advantages Over FFT", font_size=font_size, color=YELLOW)
        title = VGroup(title, Underline(title)).to_edge(UP)
        self.play(Write(title))
        self.wait(1)

        points = [
            r"1. Real time",
            r"2. $N \neq 2^k$",
            r"3. $0 < \omega < f_s$",
            r"4. Faster when $M < \log_2{N}$",
        ]

        adv = [Tex(p, font_size=42) for p in points]
        VGroup(*adv).arrange(DOWN, aligned_edge=LEFT, buff=0.5).move_to(ORIGIN)

        for m in adv:
            self.play(Write(m))
            self.wait(2)


"""
With that in mind, here is an implementation of the Goertzel algorithm in
python. This function accepts a sample buffer, target frequency, and a sample
rate. For the sake of simplicity I am using a sample buffer. If you wanted
to make this real time you could store w1, w2, and coeff, process
N number of samples, then reset w1 and w2.
"""


def goertzel(samples, freq, fs):
    N = len(samples)
    k = freq * N / fs

    omega = 2 * np.pi * k / N
    coeff = 2 * np.cos(omega)

    # Denominator:
    # w[n] = x[n] + 2cos(\omega) w[n - 1] - w[n - 2]

    w1, w2 = 0.0, 0.0
    for sample in samples:
        w = sample + coeff * w1 - w2
        w1, w2 = w, w1

    # Numerator:
    # y[n] = w[n] - e^(-j\omega) w[n - 1]

    y = w1 - np.exp(-1j * omega) * w2
    return np.abs(y)


mag = goertzel(signal, freq, fs)
print(mag)


def plot_fft(ax, signal, fs):
    N = len(signal)
    spectrum = np.abs(np.fft.rfft(signal))
    freqs = np.fft.rfftfreq(N, 1 / fs) / 1000
    ax.stem(freqs, spectrum)
    ax.set_title("FFT Frequency Spectrum")
    ax.set_ylabel("Magnitude")
    ax.set_xlabel("kHz")
    ax.set_xlim([0, freqs[-1]])
    ax.grid(True)


def plot_goertzel(ax, signal, fs):
    N = len(signal)
    step = fs / N
    freqs = np.arange(0, fs / 2, step) / 1000
    ax.stem(freqs, [goertzel(signal, freq * 1000, fs) for freq in freqs])
    ax.set_title("Goertzel Frequency Spectrum")
    ax.set_ylabel("Magnitude")
    ax.set_xlabel("kHz")
    ax.set_xlim([0, freqs[-1]])
    ax.grid(True)


"""
Either way, I'll go ahead and measure the same number of frequencies
as an fft and if I plot it against the fft frequency spectrum, you can
see that they behave identically.
"""

fig, axs = plt.subplots(1, 2, figsize=(12, 6))
plot_fft(axs[0], signal, fs)
plot_goertzel(axs[1], signal, fs)

# plt.tight_layout()
# plt.show()


class GoertzelDot(Scene):
    def construct(self):
        """
        I'll leave you with one more demonstration. I'll play an audio sample at
        44khz that climbs frequencies between 200 and 1000 hz and there will be four
        goertzel algorithms processing the magnitude of different frequencies every
        512 samples. Pay attention to how the dots wobble around their resonant frequency.
        """

        FREQS = [300, 500, 700, 900]
        COLORS = [BLUE, GREEN, ORANGE, RED]
        XS = [-4.5, -1.5, 1.5, 4.5]
        DURATION, FS, WIN, STEP = 20, 44100, 512, 10
        FILE = "/tmp/sweep.wav"

        t = np.linspace(0, DURATION, DURATION * FS, endpoint=False)
        signal = (
            np.sin(2 * np.pi * np.cumsum(np.linspace(200, 1000, len(t))) / FS) * 32767
        ).astype(np.int16)
        wavfile.write(FILE, FS, signal)

        _, data = wavfile.read(FILE)
        frames = [
            goertzel(data[i : i + WIN], f, FS)
            for f in FREQS
            for i in range(0, len(data) - WIN, WIN)
        ]
        mags = np.array(frames).reshape(len(FREQS), -1)
        mags /= mags.max(axis=1, keepdims=True)

        title = Text("Goertzel", color=YELLOW)
        title = VGroup(title, Underline(title)).to_edge(UP)
        self.play(Write(title))
        freq_num = DecimalNumber(200, num_decimal_places=0, font_size=38)
        f_label = VGroup(MathTex("f = "), freq_num, MathTex(r"\text{Hz}")).arrange(
            RIGHT, buff=0.1
        )
        f_label.next_to(title, DOWN, buff=0.3)
        self.play(Write(f_label))
        dots = [Dot(color=c).move_to([x, -2, 0]) for c, x in zip(COLORS, XS)]
        [
            self.play(
                Create(TracedPath(d.get_center, stroke_color=c, dissipating_time=0.25)),
                Create(d),
                Write(Text(f"{f}Hz", font_size=24, color=c).move_to([x, -2.6, 0])),
            )
            for d, c, f, x in zip(dots, COLORS, FREQS, XS)
        ]
        self.wait(4)
        self.add_sound(FILE)
        for i in range(0, mags.shape[1], STEP):
            current_freq = 200 + 800 * (i / mags.shape[1])
            self.play(
                *[
                    d.animate.move_to([x, -2 + float(mags[j, i]) * 4, 0])
                    for j, (d, x) in enumerate(zip(dots, XS))
                ],
                ChangeDecimalToValue(freq_num, current_freq),
                run_time=STEP * WIN / FS,
                rate_func=linear,
            )


class FullScene(Scene):
    def construct(self):
        scenes = [
            SignalFFT,
            SignalDFT,
            TitleCard,
            ComplexResonatorZPlane,
            GoertzelFilter,
            GoertzelAlgorithm,
            ComplexityTable,
            GoertzelAdvantages,
            GoertzelDot,
        ]

        for scene_class in scenes:
            scene_class.construct(self)
            if len(self.mobjects) > 0:
                self.play(FadeOut(*self.mobjects))
            self.clear()
