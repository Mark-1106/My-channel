"""여름밤 수면 소리를 코드로 직접 만든다 (녹음·남의 소리 없음 → 저작권 걱정 없음).
층: 바람 + 시냇물 + 귀뚜라미(작게) + 멀리 개구리(아주 작게). 새소리·매미·천둥 없음.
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


def stream():
    # 졸졸 흐르는 물: 300~2500Hz 잡음 + 빠르게 출렁이는 세기 + 작은 물방울
    g = lambda f: band(f, 300, 2500) / np.sqrt(f)
    out = []
    for _ in range(2):
        base = shaped_noise(g)
        ripple = shaped_noise(lambda f: band(f, 2, 12))
        base *= 0.75 + 0.25 * ripple
        bub = np.zeros(N)
        n_bub = int(SEC * 12)
        for s in rng.integers(0, N - SR // 10, n_bub):
            L = int(SR * rng.uniform(0.02, 0.05))
            tt = np.arange(L) / SR
            f0 = rng.uniform(450, 1100)
            freq = f0 * (1 + 8 * tt)  # 물방울은 음이 살짝 올라간다
            env = np.exp(-tt / rng.uniform(0.006, 0.012))
            bub[s:s + L] += np.sin(2 * np.pi * np.cumsum(freq) / SR) * env * rng.uniform(0.1, 0.35)
        out.append(base + bub)
    return np.stack(out)


def crickets():
    # 귀뚜라미 4마리: 짧은 펄스 3개 = 한 번 울음, 거리별로 크기·좌우 다르게
    out = np.zeros((2, N))
    for i in range(4):
        carrier = rng.uniform(3800, 4400)
        period = rng.uniform(0.7, 1.1)
        vol = [1.0, 0.7, 0.5, 0.35][i]
        pan = rng.uniform(0.2, 0.8)
        pulse_len = int(SR * 0.016)
        env = np.hanning(pulse_len)
        tp = np.arange(pulse_len) / SR
        pos = rng.uniform(0, period)
        while pos < SEC - 0.3:
            if rng.random() > 0.08:  # 가끔 쉬기
                for k in range(3):
                    s = int((pos + k * 0.034) * SR)
                    burst = np.sin(2 * np.pi * carrier * tp) * env * vol
                    out[0, s:s + pulse_len] += burst * (1 - pan)
                    out[1, s:s + pulse_len] += burst * pan
            pos += period * rng.uniform(0.92, 1.08)
    return out


def frogs():
    # 멀리서 가끔 우는 개구리: 낮은 소리(250Hz 근처), 몇 초에 한 번
    out = np.zeros((2, N))
    pos = rng.uniform(2, 5)
    while pos < SEC - 1:
        L = int(SR * 0.35)
        tt = np.arange(L) / SR
        f0 = rng.uniform(220, 300)
        tone = np.sin(2 * np.pi * f0 * tt) + 0.4 * np.sin(2 * np.pi * 2 * f0 * tt)
        am = 0.5 + 0.5 * np.sin(2 * np.pi * 28 * tt)  # "구구구" 떨림
        env = np.sin(np.pi * tt / tt[-1])
        c = tone * am * env
        pan = rng.uniform(0.3, 0.7)
        s = int(pos * SR)
        out[0, s:s + L] += c * (1 - pan)
        out[1, s:s + L] += c * pan
        pos += rng.uniform(4, 9)
    return out


def norm(x):
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-9)


mix = (0.40 * norm(wind()) + 0.30 * norm(stream())
       + 0.10 * norm(crickets()) + 0.05 * norm(frogs()))
mix = mix / np.abs(mix).max() * 0.8

assert mix.shape == (2, N) and np.isfinite(mix).all()

pcm = (mix.T * 32767).astype("<i2")
with wave.open(OUT, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print("wrote", OUT, f"{SEC:.0f}s")
