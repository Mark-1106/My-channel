"""잔잔한 빗소리를 코드로 만든다 (녹음 없음, 반복 구간 없음).
층: 고르게 쏴아 하는 빗줄기 + 아주 많은 작은 빗방울 톡톡 (작게, 촘촘하게 → 튀는 소리 없음).
사용: python make_rain.py <초> <출력.wav> [시드]
"""
import sys, wave
import numpy as np

SR = 44100
SEC = float(sys.argv[1]) if len(sys.argv) > 1 else 30
OUT = sys.argv[2] if len(sys.argv) > 2 else "rain_raw.wav"
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 7)
CHUNK, XF = 60 * SR, SR // 2


def band(f, lo, hi):
    return 1 / np.sqrt(1 + (lo / f) ** 4) / np.sqrt(1 + (f / hi) ** 4)


def noise(n, g):
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 1.0)
    y = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * g(f), n)
    return y / (np.sqrt(np.mean(y ** 2)) + 1e-9)


def drops(n):
    # 초당 약 300개의 작은 빗방울: 크기는 고르게, 큰 것은 상한
    out = np.zeros((2, n))
    k = int(n / SR * 300)
    starts = rng.integers(0, n - 400, k)
    for s in starts:
        L = int(rng.uniform(60, 300))
        d = rng.standard_normal(L) * np.exp(-np.arange(L) / (L / 5))
        a = min(rng.lognormal(-2.5, 0.4), 0.25)
        p = rng.uniform(0.15, 0.85)
        out[0, s:s + L] += d * a * (1 - p)
        out[1, s:s + L] += d * a * p
    return out


def make_chunk(n):
    wash = np.stack([noise(n, lambda f: band(f, 200, 3500) / np.sqrt(f)) for _ in range(2)])
    return 0.5 * wash + 1.2 * drops(n)


total = int(SR * SEC)
fade = np.sqrt(np.linspace(0, 1, XF))
with wave.open(OUT, "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    done, tail = 0, None
    while done < total:
        n = min(CHUNK, total - done)
        c = make_chunk(n + XF)
        if tail is not None:
            c[:, :XF] = c[:, :XF] * fade + tail * fade[::-1]
        tail = c[:, n:].copy()
        body = c[:, :n]
        assert np.isfinite(body).all()
        w.writeframes((np.clip(body * 0.1, -1, 1).T * 32767).astype("<i2").tobytes())
        done += n
print("wrote", OUT)
