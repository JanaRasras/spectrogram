# Spectrograms in Python: Tuning the Time-Frequency Trade-Off

You've computed an FFT, plotted a spectrogram, and something looks off. The
frequencies are smeared into fat bands. Or the timing is crisp but every tone
has collapsed into one blurry ridge. You change `nperseg` from 256 to 1024, the
picture changes completely, and you have no principled reason to prefer either
one.

That confusion isn't a bug in your code, and it isn't a gap in your Python. It's
a hard limit built into what a spectrogram *is* — and once you can name it, the
parameter stops being a knob you twiddle and becomes a decision you make.

**In this tutorial, you'll learn how to:**

- Build a **test signal with a known right answer** so you can check your work
- Compute a spectrogram with SciPy's **`ShortTimeFFT`** class
- Predict a spectrogram's **time and frequency resolution** with two divisions
- Recognize why **no single window length** can resolve every feature
- Tell what **overlap** actually buys you — and what it doesn't
- Choose a **window function** and understand spectral leakage

You'll need `numpy`, `scipy`, and `matplotlib`. The complete code is in
`spectrogram_demo.py` alongside this file.

> **Note:** SciPy's older `scipy.signal.spectrogram()` and `scipy.signal.stft()`
> functions still work but are now considered legacy. This tutorial uses the
> newer `ShortTimeFFT` class, which makes the parameters you're about to learn
> about explicit rather than hiding them behind defaults.

## Build a Signal That Grades Your Work

Most audio tutorials hand you a WAV file of a bird or a piano. That's pleasant,
but it has a problem: when your spectrogram comes out looking strange, you can't
tell whether the analysis is wrong or the bird is just complicated.

So you'll synthesize a signal instead, and deliberately hide two things in it:

```python
import numpy as np

SAMPLE_RATE = 8_000
TONE_LOW, TONE_HIGH = 1_000.0, 1_040.0
CLICK_TIMES = (0.500, 0.508)

def make_test_signal(sample_rate=SAMPLE_RATE, duration=1.0):
    time = np.arange(int(sample_rate * duration)) / sample_rate
    signal = 0.4 * np.sin(2 * np.pi * TONE_LOW * time)
    signal += 0.4 * np.sin(2 * np.pi * TONE_HIGH * time)
    for onset in CLICK_TIMES:
        signal[int(onset * sample_rate)] += 3.0
    return time, signal
```

Two tones **40 Hz apart**, running the whole clip. Two clicks **8 ms apart**,
in the middle. Remember those two numbers — the entire tutorial turns on them.

## Why the Waveform Isn't Enough

Start where everyone starts, by plotting amplitude against time.

![Waveform](figures/fig1_waveform.png)

The clicks are obvious. Zoom in and you can measure their spacing with a ruler.

But look at that regular pulsing in the top panel — the envelope swelling and
collapsing about forty times a second. That's the two tones drifting in and out
of phase with each other, and it's the only evidence the waveform gives you that
there's more than one tone present. You cannot read *1000 Hz and 1040 Hz* off
this plot. The information is in there; the time-domain view just can't show it
to you.

That's what a spectrogram is for.

## Your First Spectrogram

`ShortTimeFFT` needs three things: a window array, a hop size, and the sample
rate.

```python
from scipy.signal import ShortTimeFFT
from scipy.signal.windows import hann

def build_stft(segment_length, hop, sample_rate=SAMPLE_RATE):
    return ShortTimeFFT(
        hann(segment_length, sym=False),
        hop=hop,
        fs=sample_rate,
        scale_to="magnitude",
    )
```

The idea underneath is simple. Chop the signal into short overlapping segments,
FFT each one, and stack the results side by side. Each column is one segment's
frequency content; time runs left to right.

```pycon
>>> time, signal = make_test_signal()
>>> sft = build_stft(1024, 128)
>>> spectrogram = sft.stft(signal)
>>> spectrogram.shape
(513, 70)
```

513 frequency bins tall, 70 time columns wide. Those two numbers came from your
parameters, and you can predict both.

## The Two Numbers That Control Everything

Every question about spectrogram settings reduces to a pair of divisions.

**Frequency resolution** — how far apart two tones must be before they land in
separate bins:

```
Δf = sample_rate / segment_length
```

**Time resolution** — how far apart two events must be before they land in
separate columns:

```
Δt = segment_length / sample_rate
```

Look at those two expressions. They're reciprocals. Multiply them:

```
Δf × Δt = 1
```

The product is **always one**, no matter what you choose. Here it is across four
segment lengths:

```pycon
>>> for n in (64, 256, 1024, 4096):
...     print(n, resolutions(n))
...
64 (125.0, 0.008)
256 (31.25, 0.032)
1024 (7.8125, 0.128)
4096 (1.953125, 0.512)
```

| `nperseg` | Δf | Δt | Δf × Δt |
|---|---|---|---|
| 64 | 125.00 Hz | 8 ms | 1.000 |
| 256 | 31.25 Hz | 32 ms | 1.000 |
| 1024 | 7.81 Hz | 128 ms | 1.000 |
| 4096 | 1.95 Hz | 512 ms | 1.000 |

You are not choosing *how much* resolution to have. You're choosing how to
**spend a fixed budget** between time and frequency. Buying sharpness in one
costs you exactly that much in the other.

This is the **time-frequency uncertainty principle**, and it isn't a limitation
of SciPy or of the FFT algorithm. It's a property of what "frequency" means. To
measure a frequency precisely you must watch for a long time — and anything you
watch for a long time, you've smeared across that whole duration.

## The Trade-Off, Demonstrated

Now the two numbers from your test signal pay off. Work out what each feature
demands:

- The tones are **40 Hz apart**. To separate them you need Δf well under 40 Hz,
  so `nperseg` must be **large**.
- The clicks are **8 ms apart**. To separate them you need Δt under 8 ms, so
  `nperseg` must be **small**.

Those requirements point in opposite directions. Let's watch it happen:

![Two window lengths](figures/fig2_two_windows.png)

Read that figure along the diagonal.

The **short window** (top row, `nperseg=64`, Δf = 125 Hz) nails the clicks —
two clean vertical strikes with darkness between them. And it completely fails
the tones: 125 Hz bins can't separate frequencies 40 Hz apart, so both tones
land in the same bin and you get one broad smear.

The **long window** (bottom row, `nperseg=1024`, Δf = 7.8 Hz) does the reverse.
Two sharp horizontal lines exactly where the tones are — and the clicks
dissolve into a 128 ms wash with no timing information left at all.

Neither row wins both panels. Neither row *can*.

You can confirm it numerically. Average each spectrogram over time and look at
the band around the tones:

![Tone separation](figures/fig3_tone_separation.png)

```pycon
>>> top_two_peaks(build_stft(1024, 128), signal)   # long window
[1000.0, 1039.1]
>>> top_two_peaks(build_stft(64, 8), signal)       # short window
[1000.0]
```

The long window recovers 1000.0 and 1039.1 Hz against a ground truth of 1000 and
1040 — accurate to about one part in a thousand.

The short window returns a *single* frequency, and the reason is worth sitting
with. Asked for the two strongest bins between 950 and 1100 Hz, it can only
return one, because at Δf = 125 Hz there is only one bin in that whole range.
The answer isn't wrong; the question is unanswerable at this resolution. You
haven't measured the two tones badly — you've built a measurement that has no
way to express that there were ever two of them.

> **Note:** The horizontal ripple in the bottom-right panel is real, not a
> rendering artifact. Two impulses 8 ms apart interfere to produce a comb in the
> frequency domain with teeth every 1/0.008 = 125 Hz. The information about the
> click spacing *is* still there — it just moved into the frequency axis, where
> you weren't looking for it.

## What Overlap Actually Buys You

The `hop` parameter controls how far the window slides between segments. Smaller
hop means more overlap and more columns. It's tempting to assume more columns
means better time resolution.

It doesn't:

```pycon
>>> for hop in (256, 128, 64):
...     sft = build_stft(1024, hop)
...     print(hop, sft.stft(signal).shape[1], sft.delta_f)
...
256  35   7.8125
128  70   7.8125
64   140  7.8125
```

Four times the columns, identical resolution. Every one of those columns is
still an average over a **128 ms** window; you're just sampling that same
smeared view more often. Overlap buys you a smoother-looking picture and a
better shot at catching an event near a segment boundary. It does not buy
resolution. Only `nperseg` does that.

There's an API detail here that trips people up:

```pycon
>>> sft = build_stft(1024, 128)
>>> sft.delta_t
0.016
```

`delta_t` is 16 ms — the spacing *between columns*, which is `hop / fs`. It is
**not** your time resolution, which is still `1024 / 8000` = 128 ms. Reading
`delta_t` as resolution will make you believe your spectrogram is eight times
sharper in time than it is.

## The Window's Shape, Not Just Its Length

One parameter left. Why `hann()` instead of just cutting the signal into blocks?

When you chop out a segment, you're multiplying by a rectangle. Unless the tone
completes a whole number of cycles inside that segment — it won't — the ends
don't line up, and the FFT sees that discontinuity as broadband energy. Your
single clean tone bleeds across the whole spectrum. That's **spectral leakage**.

A window function tapers the segment smoothly to zero at both ends, removing the
discontinuity. Here's the same tone, placed deliberately between two bins, seen
both ways:

![Spectral leakage](figures/fig4_leakage.png)

At 300 Hz away from the true tone, the rectangular window is still leaking at
about **−37 dB**. The Hann window is down at **−104 dB** — roughly 67 dB
quieter, a factor of over two thousand in amplitude.

That matters whenever you're looking for a quiet thing near a loud thing. A weak
harmonic sitting 60 dB below a strong fundamental is simply invisible under
rectangular leakage. Hann isn't the only choice — Hamming, Blackman, and
Kaiser trade main-lobe width against sidelobe height differently — but Hann is
a sound default, which is why nearly every audio tool reaches for it.

## Choosing, in Practice

Work backwards from the smallest detail you need to resolve.

| You need to... | Pick | Because |
|---|---|---|
| Separate tones Δ Hz apart | `nperseg > 2 × fs / Δ` | Δf must be comfortably under Δ |
| Locate events Δt apart | `nperseg < Δt × fs` | the window must fit between them |
| See rhythm, drums, transients | 128–512 | timing matters, pitch doesn't |
| See pitch, harmonics, chords | 2048–8192 | frequency matters, timing doesn't |
| Analyze speech | 256–512 (20–30 ms) | phonemes are stable for about that long |

That last row is worth dwelling on. The 20–30 ms convention in speech processing
isn't arbitrary — it's the longest window over which a speech sound stays
roughly stationary. Every field that uses spectrograms has converged on a window
length that matches how fast its signals actually change.

And when a signal genuinely contains both fast transients and fine frequency
detail, as yours does? **Compute two spectrograms.** There's no setting that
serves both, so stop looking for one. That isn't a workaround — it's the correct
response to a real constraint.

## Conclusion

The window length isn't a parameter you tune until the plot looks nice. It's a
statement about what you're trying to see.

**In this tutorial, you learned how to:**

- Build a **synthetic test signal** whose correct answer you already know
- Compute spectrograms with SciPy's **`ShortTimeFFT`** class
- Predict resolution from **Δf = fs/nperseg** and **Δt = nperseg/fs**
- Apply the constraint **Δf × Δt = 1** to any spectrogram you'll ever compute
- Distinguish what **overlap** does from what **window length** does
- Use a window function to suppress **spectral leakage** by ~67 dB

Run `spectrogram_demo.py` and change `TONE_HIGH` from 1040 to 1200. Before you
run it, work out which window lengths should now resolve the tones — the tones
are 200 Hz apart, so you need Δf under 200, so `nperseg` above 40. Predict
first, then check. When your prediction and the picture agree, you understand
spectrograms.

### Further Reading

- [Fourier Transforms With scipy.fft: Python Signal Processing](https://realpython.com/python-scipy-fft/)
- [Reading and Writing WAV Files in Python](https://realpython.com/python-wav-files/)
- [Playing and Recording Sound in Python](https://realpython.com/playing-and-recording-sound-python/)
