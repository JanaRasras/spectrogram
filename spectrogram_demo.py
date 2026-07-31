"""Companion code for "Spectrograms in Python: Tuning the Time-Frequency Trade-Off".

Run this file to regenerate every figure in the tutorial:

    python spectrogram_demo.py

Requires numpy, scipy (>= 1.12 for ShortTimeFFT), and matplotlib.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import ShortTimeFFT
from scipy.signal.windows import boxcar, hann

FIGURES = Path(__file__).parent / "figures"

SAMPLE_RATE = 8_000
DURATION = 1.0
TONE_LOW, TONE_HIGH = 1_000.0, 1_040.0
CLICK_TIMES = (0.500, 0.508)


def make_test_signal(sample_rate=SAMPLE_RATE, duration=DURATION):
    """Build a signal with a known right answer.

    It contains two features that pull the window length in opposite
    directions: a pair of tones 40 Hz apart, and a pair of clicks 8 ms apart.
    """
    time = np.arange(int(sample_rate * duration)) / sample_rate
    signal = 0.4 * np.sin(2 * np.pi * TONE_LOW * time)
    signal += 0.4 * np.sin(2 * np.pi * TONE_HIGH * time)
    for onset in CLICK_TIMES:
        signal[int(onset * sample_rate)] += 3.0
    return time, signal


def build_stft(segment_length, hop, sample_rate=SAMPLE_RATE, window="hann"):
    """Create a ShortTimeFFT with an explicit window length and hop."""
    make_window = hann if window == "hann" else boxcar
    return ShortTimeFFT(
        make_window(segment_length, sym=False),
        hop=hop,
        fs=sample_rate,
        scale_to="magnitude",
    )


def to_decibels(magnitude, floor_db=-60.0):
    """Convert a magnitude spectrogram to dB, relative to its own peak."""
    peak = magnitude.max()
    with np.errstate(divide="ignore"):
        decibels = 20 * np.log10(magnitude / peak)
    return np.clip(decibels, floor_db, 0.0)


def resolutions(segment_length, sample_rate=SAMPLE_RATE):
    """Return (frequency resolution in Hz, time resolution in seconds)."""
    return sample_rate / segment_length, segment_length / sample_rate


def top_two_peaks(sft, signal, low=950, high=1_100):
    """Frequencies of the two strongest bins in a band, averaged over time.

    With a long enough window this recovers both tones. With a short one,
    the two strongest bins are just neighbours on a single smeared hump.
    """
    spectrum = np.abs(sft.stft(signal)).mean(axis=1)
    band = (sft.f > low) & (sft.f < high)
    strongest = np.argsort(spectrum[band])[-2:]
    return sorted(np.round(sft.f[band][strongest], 1).tolist())


# --------------------------------------------------------------------------
# Figure 1 - the waveform, and what it cannot tell you
# --------------------------------------------------------------------------
def figure_waveform(time, signal):
    fig, (full, zoom) = plt.subplots(2, 1, figsize=(10, 5))

    full.plot(time, signal, linewidth=0.6, color="#1f77b4")
    full.set_title("Waveform - the whole clip")
    full.set_xlabel("Time (s)")
    full.set_ylabel("Amplitude")

    window = (time > 0.49) & (time < 0.52)
    zoom.plot(time[window], signal[window], linewidth=0.9, color="#1f77b4")
    zoom.set_title("Zoomed to the two clicks (8 ms apart)")
    zoom.set_xlabel("Time (s)")
    zoom.set_ylabel("Amplitude")

    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_waveform.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 2 - the same signal under two window lengths
# --------------------------------------------------------------------------
def _draw_patch(axis, sft, signal, time_range, freq_range):
    """Draw a spectrogram zoomed to one region, scaled to that region's peak.

    The full array is drawn and the axis limits do the zooming, so a coarse
    grid still fills the panel instead of leaving gaps.
    """
    magnitude = np.abs(sft.stft(signal))
    times, freqs = sft.t(len(signal)), sft.f

    keep_t = (times >= time_range[0]) & (times <= time_range[1])
    keep_f = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
    visible_peak = magnitude[np.ix_(keep_f, keep_t)].max()

    with np.errstate(divide="ignore"):
        decibels = np.clip(20 * np.log10(magnitude / visible_peak), -60.0, 0.0)

    axis.imshow(
        decibels,
        origin="lower",
        aspect="auto",
        extent=sft.extent(len(signal)),
        cmap="magma",
        vmin=-60,
        vmax=0,
    )
    # Pin both rows to the same window so the comparison is like-for-like.
    axis.set_xlim(*time_range)
    axis.set_ylim(*freq_range)


def figure_two_windows(signal):
    """The 2x2 that makes the trade-off unavoidable.

    Each row wins one column and loses the other. No row wins both.
    """
    tone_view = ((0.20, 0.45), (860, 1_180))     # avoids the clicks entirely
    click_view = ((0.485, 0.525), (2_500, 4_000))  # above the tones

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))

    for row, (segment_length, hop, label) in enumerate(
        [(64, 8, "Short window"), (1_024, 128, "Long window")]
    ):
        sft = build_stft(segment_length, hop)
        freq_res, time_res = resolutions(segment_length)

        _draw_patch(axes[row, 0], sft, signal, *tone_view)
        _draw_patch(axes[row, 1], sft, signal, *click_view)

        axes[row, 0].set_ylabel(
            f"{label}\nnperseg={segment_length}\n"
            f"df={freq_res:.1f} Hz, dt={time_res * 1000:.0f} ms\n\n"
            "Frequency (Hz)"
        )
        for tone in (TONE_LOW, TONE_HIGH):
            axes[row, 0].axhline(tone, color="#4dd0e1", linestyle=":",
                                 linewidth=0.8, alpha=0.7)
        for onset in CLICK_TIMES:
            axes[row, 1].axvline(onset, color="#4dd0e1", linestyle=":",
                                 linewidth=0.8, alpha=0.7)

    axes[0, 0].set_title("Two tones, 40 Hz apart\n(needs fine frequency detail)")
    axes[0, 1].set_title("Two clicks, 8 ms apart\n(needs fine time detail)")
    for axis in axes[1]:
        axis.set_xlabel("Time (s)")

    fig.suptitle("Dotted lines mark the ground truth. "
                 "Each row resolves one panel and blurs the other.",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_two_windows.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 3 - averaged spectra, showing the tones merge or separate
# --------------------------------------------------------------------------
def figure_tone_separation(signal):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)

    for axis, (segment_length, hop) in zip(axes, [(64, 8), (1024, 128)]):
        sft = build_stft(segment_length, hop)
        spectrum = np.abs(sft.stft(signal)).mean(axis=1)
        band = (sft.f >= 800) & (sft.f <= 1_250)

        axis.plot(sft.f[band], spectrum[band], marker="o", markersize=3.5,
                  color="#1f77b4")
        for tone in (TONE_LOW, TONE_HIGH):
            axis.axvline(tone, color="#d62728", linestyle="--", linewidth=1)
        axis.set_title(f"nperseg={segment_length}   "
                       f"df={resolutions(segment_length)[0]:.1f} Hz")
        axis.set_xlabel("Frequency (Hz)")

    axes[0].set_ylabel("Average magnitude")
    fig.suptitle("Dashed red lines mark the true tone frequencies "
                 "(1000 and 1040 Hz)")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_tone_separation.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 4 - why the window shape matters, not just its length
# --------------------------------------------------------------------------
def figure_leakage():
    segment_length = 1_024
    freq_res, _ = resolutions(segment_length)
    off_bin = freq_res * 128.5          # deliberately between two bins
    time = np.arange(segment_length) / SAMPLE_RATE
    tone = np.sin(2 * np.pi * off_bin * time)

    freqs = np.fft.rfftfreq(segment_length, 1 / SAMPLE_RATE)

    fig, axis = plt.subplots(figsize=(10, 4))
    for window, label, color in [
        (boxcar(segment_length), "Rectangular (no window)", "#d62728"),
        (hann(segment_length, sym=False), "Hann window", "#1f77b4"),
    ]:
        spectrum = np.abs(np.fft.rfft(tone * window))
        axis.plot(freqs, to_decibels(spectrum, floor_db=-140),
                  label=label, linewidth=1.2, color=color)

    axis.set_xlim(700, 1_300)
    axis.set_ylim(-120, 5)
    axis.set_xlabel("Frequency (Hz)")
    axis.set_ylabel("Magnitude (dB)")
    axis.set_title(f"Spectral leakage: one tone at {off_bin:.1f} Hz, "
                   "sitting between bins")
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_leakage.png", dpi=150)
    plt.close(fig)


def report(signal):
    """Print the numbers quoted in the tutorial text."""
    print(f"Sample rate      : {SAMPLE_RATE} Hz")
    print(f"Tones            : {TONE_LOW} and {TONE_HIGH} Hz "
          f"({TONE_HIGH - TONE_LOW:.0f} Hz apart)")
    print(f"Clicks           : {CLICK_TIMES[0]} and {CLICK_TIMES[1]} s "
          f"({(CLICK_TIMES[1] - CLICK_TIMES[0]) * 1000:.0f} ms apart)\n")

    for segment_length in (64, 256, 1_024, 4_096):
        freq_res, time_res = resolutions(segment_length)
        print(f"nperseg={segment_length:5d}   df={freq_res:8.2f} Hz   "
              f"dt={time_res * 1000:7.1f} ms   df*dt={freq_res * time_res:.3f}")

    print("\nHop changes the column count, not the frequency resolution:")
    for hop in (256, 128, 64):
        sft = build_stft(1_024, hop)
        columns = sft.stft(signal).shape[1]
        print(f"  nperseg=1024  hop={hop:4d}  ->  {columns:4d} columns   "
              f"df={sft.delta_f:.2f} Hz")


def main():
    FIGURES.mkdir(exist_ok=True)
    time, signal = make_test_signal()

    figure_waveform(time, signal)
    figure_two_windows(signal)
    figure_tone_separation(signal)
    figure_leakage()
    report(signal)

    print(f"\nFigures written to {FIGURES}")


if __name__ == "__main__":
    main()
