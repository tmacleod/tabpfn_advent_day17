"""Make a voice robotic: every word on one note, mixed with a vocoder (a synthesiser that speaks the words).
python video/robotize.py IN.wav OUT.wav [note in Hz] [share of vocoder, 0-1] [speed]          needs: pip install pyworld soundfile"""
import sys
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, stft, istft
def robot(x, r, f0=98., mix=.75):
    n = 1024; h = n // 4; t = np.arange(len(x)) / r; x = x / (np.abs(x).max() + 1e-9)
    saw = sum((1 / k) * np.sin(2 * np.pi * k * f0 * t + .3 * k * k) for k in range(1, int(r / 2 / f0))); saw += .5 * sum((1 / k) * np.sin(2 * np.pi * k * 2.01 * f0 * t) for k in range(1, int(r / 4.1 / f0)))
    f, _, X = stft(x, r, nperseg=n, noverlap=n - h); _, _, S = stft(saw, r, nperseg=n, noverlap=n - h); _, _, N = stft(np.random.default_rng(0).normal(0, 1, len(x)), r, nperseg=n, noverlap=n - h)
    edges = np.geomspace(90, min(9500, r / 2), 33); W = np.maximum(0, np.minimum((np.log(f + 1)[:, None] - np.log(edges[:-2])) / np.log(edges[1:-1] / edges[:-2]), (np.log(edges[2:]) - np.log(f + 1)[:, None]) / np.log(edges[2:] / edges[1:-1])))   # 31 bands
    band = lambda A: np.sqrt((W.T @ np.abs(A) ** 2) / (W.sum(0)[:, None] + 1e-9)); E = band(X); E = E / 1.; hi = E[edges[1:-1] > 3000].sum(0); lo = E[edges[1:-1] < 1200].sum(0); un = np.clip((hi / (hi + lo + 1e-6) - .25) * 4, 0, 1)
    full = lambda A: W @ (E / (band(A) + 1e-6)) * A; Y = full(S) * (1 - .8 * un) + full(N) * (.12 + .88 * un); _, y = istft(Y, r, nperseg=n, noverlap=n - h); y = y[:len(x)]; y = np.pad(y, (0, len(x) - len(y)))
    rms = lambda a: np.sqrt((a ** 2).mean()) + 1e-9; dry = x * (.6 + .4 * np.sign(np.sin(2 * np.pi * f0 / 2 * t))); d = int(.011 * r); z = mix * y / rms(y) + (1 - mix) * dry / rms(dry); z[d:] += .35 * z[:-d].copy()
    z = sosfilt(butter(2, [110, min(9000, r * .45)], "band", fs=r, output="sos"), z); return (.89 * np.tanh(1.1 * z / np.percentile(np.abs(z), 99.7)) / np.tanh(1.1)).astype(np.float32)
def one_note(x, r, note, speed=1.):
    """The same words on a single note, a little faster or slower."""
    import types; sys.modules.setdefault("pkg_resources", types.SimpleNamespace(get_distribution=lambda n: types.SimpleNamespace(version="")))      # pyworld asks for a helper that new Pythons lack
    import pyworld as w
    x = x.astype(np.float64); f0, t = w.harvest(x, r, f0_floor=60, f0_ceil=400); y = w.synthesize(np.where(f0 > 0, float(note), 0.), w.cheaptrick(x, f0, t, r), w.d4c(x, f0, t, r) * .5, r, frame_period=5 / speed); return (y / np.abs(y).max()).astype(np.float32)
def both(x, r, note=110., mix=.5, speed=1.):
    """Half one-note speech, which keeps it clear, and half vocoder."""
    y = one_note(x, r, note, speed); v = robot(y, r, note, .9); rms = lambda a: np.sqrt((a ** 2).mean()); z = (1 - mix) * y / rms(y) + mix * v / rms(v); d = int(.007 * r); z[d:] += .3 * z[:-d].copy(); z = np.tanh(z / np.percentile(np.abs(z), 99.8)); return (.89 * z / np.abs(z).max()).astype(np.float32)
if __name__ == "__main__":
    x, r = sf.read(sys.argv[1], dtype="float32"); sf.write(sys.argv[2], both(x, r, *map(float, sys.argv[3:])), r)
