"""여름밤 수면 소리를 코드로 직접 만든다 (녹음·남의 소리 없음 → 저작권 걱정 없음).
층: 바람 + 귀뚜라미 3마리(작게). 새소리·매미·천둥·물소리 없음.
사용: python make_summer_night.py <초> <출력.wav>
"""
import sys, wave
import numpy as np

SR = 44100
SEC = float(sys.argv[1]) if len(sys.argv) > 1 else 60
OUT = sys.argv[2] if len(sys.argv) > 2 else "summer_night_raw.wav"
N = int(SR * SEC)
rng = np.random.default_rng(7)
t = np.arange(N) / SR


def shaped_noise(gain_fn):
    """흰 잡음을 주파수 영역에서 깎아 원하는 색의 잡음을 만든다."""
    X = np.fft.rfft(rng.standard_normal(N))
    f = np.fft.rfftfreq(N, 1 / SR)
    X *= gain_fn(np.maximum(f, 1.0))
    y = np.fft.irfft(X, N)
    return y / (np.abs(y).max() + 1e-9)


def slow_curve(lo, hi, rates):
    """천천히 오르내리는 곡선 (바람 세기 같은 자연스러운 변화)."""
    c = sum(np.sin(2 * np.pi * r * t + rng.uniform(0, 6.28)) for r in rates)
    c = (c - c.min()) / (c.max() - c.min() + 1e-9)
    return lo + (hi - lo) * c


def band(f, lo, hi):
    return 1 / np.sqrt(1 + (lo / f) ** 4) / np.sqrt(1 + (f / hi) ** 4)


def wind():
    # 낮고 부드러운 바람: 갈색 잡음, 40~600Hz
    g = lambda f: band(f, 40, 600) / f
    gust = slow_curve(0.55, 1.0, [0.03, 0.07, 0.11])
    return np.stack([shaped_noise(g) * gust, shaped_noise(g) * gust])


def crickets():
    # 귀뚜라미 3마리 (가까이 1, 멀리 2). 펄스마다 음·세기를 조금씩 흔들고,
    # 빠르게 올라와 천천히 사라지는 모양 + 짧은 울림으로 밤 공기 느낌을 낸다.
    out = np.zeros((2, N))
    for vol, pan in [(1.0, 0.35), (0.45, 0.75), (0.3, 0.15)]:
        carrier = rng.uniform(4200, 4700)
        period = rng.uniform(0.9, 1.3)
        pos = rng.uniform(0, period)
        while pos < SEC - 0.4:
            if rng.random() > 0.15:  # 가끔 쉬기
                n_pulse = rng.integers(3, 5)
                for k in range(n_pulse):
                    L = int(SR * rng.uniform(0.012, 0.018))
                    tp = np.arange(L) / SR
                    f = carrier * rng.uniform(0.99, 1.01) * (1 - 0.03 * tp / tp[-1])
                    ph = 2 * np.pi * np.cumsum(f) / SR
                    env = (1 - np.exp(-tp / 0.0015)) * np.exp(-tp / 0.007)
                    burst = (np.sin(ph) + 0.08 * np.sin(2 * ph)) * env * vol * rng.uniform(0.8, 1.0)
                    s0 = int((pos + k * rng.uniform(0.030, 0.038)) * SR)
                    out[0, s0:s0 + L] += burst * (1 - pan)
                    out[1, s0:s0 + L] += burst * pan
            pos += period * rng.uniform(0.85, 1.15)
    # 짧은 울림 (밤 공기에 퍼지는 느낌)
    echo = np.zeros_like(out)
    for d, g in [(0.045, 0.3), (0.11, 0.15)]:
        k = int(d * SR)
        echo[:, k:] += out[:, :-k] * g
    return out + echo


def norm(x):
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-9)


mix = 0.75 * norm(wind()) + 0.07 * norm(crickets())
mix = mix / np.abs(mix).max() * 0.8

assert mix.shape == (2, N) and np.isfinite(mix).all()

pcm = (mix.T * 32767).astype("<i2")
with wave.open(OUT, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print("wrote", OUT, f"{SEC:.0f}s")
