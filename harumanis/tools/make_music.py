"""Generate an original, royalty-free 30 s music bed (112 BPM, A major, playful lo-fi pop).

Everything is synthesised from scratch here, so there are no third-party rights.
Arrangement follows the edit's beat grid (beat = 60/112 s, 56 beats = 30.0 s):
  bar 0      intro (filtered keys + shaker)          0.00 - 2.14 s
  bars 1-6   full groove                              2.14 - 15.00 s
  bars 7-10  light groove (room for speech)           15.00 - 23.57 s
  bars 11-13 full groove + final chord, ring out      23.57 - 30.00 s

Usage: python3 make_music.py <out.wav>
"""
import sys
import numpy as np
from scipy.signal import butter, sosfilt

SR = 44100
BPM = 112.0
BEAT = 60.0 / BPM
BAR = 4 * BEAT
TOTAL = 30.0
N = int(TOTAL * SR) + SR  # one spare second, trimmed at the end
rng = np.random.default_rng(7)

def midi(n):
    return 440.0 * 2 ** ((n - 69) / 12)

def add(buf, sig, t):
    i = int(round(t * SR))
    if i >= len(buf):
        return
    j = min(len(buf), i + len(sig))
    buf[i:j] += sig[: j - i]

def env_ad(n, a, d):
    t = np.arange(n) / SR
    e = np.exp(-t / d)
    na = max(1, int(a * SR))
    e[:na] *= np.linspace(0, 1, na)
    return e

# ---------- instruments ----------
def ep_note(f, dur=1.4, vel=1.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t / 0.25)
    s += 0.08 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-t / 0.12)
    s *= env_ad(n, 0.004, 0.9) * (1 + 0.12 * np.sin(2 * np.pi * 5.2 * t))
    return vel * s

def pluck(f, dur=0.6, vel=1.0):
    # Karplus-Strong
    n = int(dur * SR)
    p = max(2, int(SR / f))
    buf = rng.uniform(-1, 1, p)
    out = np.zeros(n)
    for i in range(n):
        out[i] = buf[i % p]
        buf[i % p] = 0.5 * (buf[i % p] + buf[(i + 1) % p]) * 0.996
    return vel * out * env_ad(n, 0.002, 0.35)

def bass_note(f, dur, vel=1.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * 2 * f * t)
    s = np.tanh(1.6 * s)
    e = np.minimum(1, t / 0.008) * np.exp(-t / 0.6)
    rel = int(0.03 * SR)
    e[-rel:] *= np.linspace(1, 0, rel)
    return vel * s * e

def kick(vel=1.0):
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    f = 45 + 85 * np.exp(-t / 0.035)
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.sin(ph) * np.exp(-t / 0.16)
    s += 0.3 * rng.uniform(-1, 1, n) * np.exp(-t / 0.004)
    return vel * np.tanh(1.5 * s)

def clap(vel=1.0):
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    noise = rng.uniform(-1, 1, n)
    sos = butter(2, [900, 4000], btype="band", fs=SR, output="sos")
    noise = sosfilt(sos, noise)
    e = np.zeros(n)
    for off in (0.0, 0.011, 0.022):
        e += np.where(t >= off, np.exp(-(t - off) / 0.012), 0)
    e += np.exp(-t / 0.09) * 0.6
    return vel * noise * e

def hat(vel=1.0, open_=False):
    n = int((0.18 if open_ else 0.06) * SR)
    t = np.arange(n) / SR
    noise = rng.uniform(-1, 1, n)
    sos = butter(2, 7000, btype="high", fs=SR, output="sos")
    return vel * sosfilt(sos, noise) * np.exp(-t / (0.06 if open_ else 0.018))

def shaker(vel=1.0):
    n = int(0.09 * SR)
    t = np.arange(n) / SR
    noise = rng.uniform(-1, 1, n)
    sos = butter(2, [5000, 11000], btype="band", fs=SR, output="sos")
    e = np.minimum(1, t / 0.02) * np.exp(-t / 0.03)
    return vel * sosfilt(sos, noise) * e

# ---------- harmony: A major, IV - iii - ii - V ----------
CHORDS = [
    [62, 66, 69, 73],  # Dmaj7
    [61, 64, 68, 71],  # C#m7
    [59, 62, 66, 69],  # Bm7
    [64, 68, 71, 74],  # E7 (with 9 on top below)
]
ROOTS = [38, 37, 35, 40]  # D2 C#2 B1 E2
MELODY = [  # (beat offset in bar, midi) - A major pentatonic motif
    (0.0, 81), (0.5, 78), (1.0, 76), (1.5, 78), (2.5, 81), (3.0, 83),
]

keys = np.zeros(N); bass = np.zeros(N); drums = np.zeros(N); lead = np.zeros(N); perc = np.zeros(N)
SWING = 0.06 * BEAT

for bar in range(14):
    t0 = bar * BAR
    ch = CHORDS[bar % 4]
    root = ROOTS[bar % 4]
    full = bar in (1, 2, 3, 4, 5, 6, 11, 12)
    light = bar in (7, 8, 9, 10)
    last = bar == 13

    # keys: syncopated stabs (1, &2, &3); final bar = one held chord
    stabs = [(0.0, 1.0), (1.5, 0.7), (2.5, 0.8)] if not last else [(0.0, 1.0)]
    for b, v in stabs:
        for k, nn in enumerate(ch):
            add(keys, ep_note(midi(nn), 2.6 if last else 1.3, v * (0.9 if k else 1.0)), t0 + b * BEAT + k * 0.004)

    # bass
    if bar >= 1:
        pat = [(0.0, 1.0, 1.4), (1.5, 0.45, 0.8), (2.0, 0.9, 0.9), (3.5, 0.45, 0.7)] if not last else [(0.0, 2.0, 1.0)]
        for b, d, v in pat:
            note = root + (12 if b == 3.5 else 0)
            add(bass, bass_note(midi(note), d * BEAT, v * (0.8 if light else 1.0)), t0 + b * BEAT)

    # drums
    if full or light:
        kpat = [0.0, 2.0, 2.75] if full else [0.0, 2.5]
        for b in kpat:
            add(drums, kick(1.0 if b in (0.0, 2.0) else 0.7), t0 + b * BEAT)
        if full:
            for b in (1.0, 3.0):
                add(drums, clap(0.55), t0 + b * BEAT)
        for i in range(8):
            b = i * 0.5
            sw = SWING if i % 2 else 0.0
            add(drums, hat(0.22 if i % 2 else 0.32, open_=(full and i == 7)), t0 + b * BEAT + sw)
    if bar == 0:
        for i in range(8):
            add(perc, shaker(0.35 if i % 2 else 0.2), t0 + i * 0.5 * BEAT + (SWING if i % 2 else 0))
    if last:
        add(drums, kick(1.0), t0)
        add(drums, clap(0.4), t0)

    # pluck lead: motif on bars 2,4,6,12 (and a softer answer in light bars)
    if bar in (2, 4, 6, 12) or (light and bar % 2 == 0):
        for b, nn in MELODY:
            add(lead, pluck(midi(nn), 0.5, 0.55 if light else 0.75), t0 + b * BEAT)

# intro low-pass on keys for bar 0, opening up at bar 1
sos_lp = butter(2, 900, btype="low", fs=SR, output="sos")
cut = int(BAR * SR)
keys_lp = sosfilt(sos_lp, keys)
fade = int(0.25 * SR)
mix_keys = keys.copy()
mix_keys[:cut] = keys_lp[:cut]
mix_keys[cut:cut + fade] = keys_lp[cut:cut + fade] * np.linspace(1, 0, fade) + keys[cut:cut + fade] * np.linspace(0, 1, fade)

# simple stereo: keys slightly wide via short delay, lead to the right, hats left
def delay(x, ms):
    d = int(ms / 1000 * SR)
    return np.concatenate([np.zeros(d), x[:-d]])

vinyl = np.zeros(N)
idx = rng.integers(0, N, 900)
vinyl[idx] = rng.uniform(-1, 1, 900) * 0.15
vinyl = sosfilt(butter(1, 2500, btype="high", fs=SR, output="sos"), vinyl)

L = 0.32 * mix_keys + 0.30 * delay(mix_keys, 11) * 0.0 + 0.55 * bass + 0.62 * drums + 0.18 * lead + 0.5 * perc + vinyl
R = 0.32 * delay(mix_keys, 11) + 0.55 * bass + 0.62 * drums + 0.26 * lead + 0.4 * perc + vinyl
stereo = np.stack([L, R], axis=1)[: int(TOTAL * SR)]

# glue: gentle soft clip, end fade (last 1.2 s), short start fade
stereo = np.tanh(1.2 * stereo) / np.tanh(1.2)
n = len(stereo)
f_out = int(1.2 * SR)
stereo[-f_out:] *= np.linspace(1, 0, f_out)[:, None] ** 1.5
stereo[: int(0.01 * SR)] *= np.linspace(0, 1, int(0.01 * SR))[:, None]

# level: peak -1.5 dBFS
stereo *= 10 ** (-1.5 / 20) / np.abs(stereo).max()

import soundfile as sf
sf.write(sys.argv[1], stereo.astype(np.float32), SR)
print("wrote", sys.argv[1], f"{n / SR:.2f}s")
