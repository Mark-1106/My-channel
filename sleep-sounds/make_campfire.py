"""모닥불 소리를 코드로 직접 만든다 (녹음 없음 → 저작권 걱정 없음, 반복 구간 없음).
층: 낮게 타는 소리(후오오) + 아주 작은 불꽃 쉬익 + 랜덤 타닥 + 가끔 장작 내려앉는 작은 소리.
강아지용: 큰 "탁!"은 눌러서 작게. 1분씩 만들어 이어 쓰므로 5시간도 메모리 걱정 없음.
사용: python make_campfire.py <초> <출력.wav> [시드]
"""
import sys, wave
import numpy as np

SR = 44100
SEC = float(sys.argv[1]) if len(sys.argv) > 1 else 30
OUT = sys.argv[2] if len(sys.argv) > 2 else "campfire_raw.wav"
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 11)
CHUNK = 60 * SR      # 1분씩
XF = SR // 2         # 조각 사이 0.5초 겹치기

# 천천히 일렁이는 불꽃 세기 (전체 시간에 이어지는 곡선)
FLICK = [(rng.uniform(0.05, 0.9), rng.uniform(0, 6.28), rng.uniform(0.3, 1)) for _ in range(6)]


def flicker(t):
    c = sum(a * np.sin(2 * np.pi * f * t + p) for f, p, a in FLICK)
    return 0.8 + 0.2 * c / sum(a for _, _, a in FLICK)


def band(f, lo, hi):
    return 1 / np.sqrt(1 + (lo / f) ** 4) / np.sqrt(1 + (f / hi) ** 4)


def noise(n, gain_fn):
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 1.0)
    y = np.fft.irfft(X * gain_fn(f), n)
    return y / (np.sqrt(np.mean(y ** 2)) + 1e-9)


def crackles(n):
    out = np.zeros((2, n))
    t = 0.0
    dur = n / SR
    while True:
        t += rng.exponential(1 / rng.uniform(4, 12))   # 초당 4~12번, 불규칙
        if t >= dur - 0.05:
            break
        k = 1 if rng.random() < 0.8 else rng.integers(2, 4)  # 가끔 타다닥
        amp = min(rng.lognormal(-1.6, 0.6), 0.6)       # 대부분 작게, 큰 것도 상한
        pan = rng.uniform(0.25, 0.75)
        for j in range(k):
            L = int(SR * rng.uniform(0.002, 0.008))
            env = np.exp(-np.arange(L) / (L / 4))
            click = rng.standard_normal(L) * env
            click = np.diff(click, prepend=0) * 0.6 + click * 0.4  # 살짝 밝게
            s = int((t + j * rng.uniform(0.01, 0.04)) * SR)
            if s + L < n:
                a = amp * rng.uniform(0.6, 1.0)
                out[0, s:s + L] += click * a * (1 - pan)
                out[1, s:s + L] += click * a * pan
    return out


def settle(n):
    # 장작이 내려앉는 작은 소리: 낮은 "툭" + 짧은 사그락, 몇십 초에 한 번, 작게
    out = np.zeros((2, n))
    t = rng.uniform(5, 40)
    while t < n / SR - 1:
        L = int(SR * 0.4)
        tt = np.arange(L) / SR
        thud = np.sin(2 * np.pi * rng.uniform(70, 120) * tt) * np.exp(-tt / 0.06)
        rustle = noise(L, lambda f: band(f, 800, 4000)) * np.exp(-tt / 0.12) * 0.15
        c = (thud * 0.5 + rustle) * 0.6
        s = int(t * SR)
        out[:, s:s + L] += c
        t += rng.uniform(30, 90)
    return out


def make_chunk(n, t0):
    t = t0 + np.arange(n) / SR
    fl = flicker(t)
    roar = np.stack([noise(n, lambda f: band(f, 30, 300) / f) for _ in range(2)]) * fl
    hiss = np.stack([noise(n, lambda f: band(f, 1500, 6000)) for _ in range(2)]) * (fl - 0.55)
    return 0.55 * roar + 0.05 * hiss + 0.5 * crackles(n) + settle(n)


total = int(SR * SEC)
fade = np.sqrt(np.linspace(0, 1, XF))  # 같은 세기로 겹치기
with wave.open(OUT, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    done, tail = 0, None
    while done < total:
        n = min(CHUNK, total - done)
        c = make_chunk(n + XF, done / SR)
        if tail is not None:
            c[:, :XF] = c[:, :XF] * fade + tail * fade[::-1]
        tail = c[:, n:].copy()
        body = c[:, :n]
        assert np.isfinite(body).all()
        pcm = np.clip(body * 0.12, -1, 1)  # 여유 있게 작게, 최종 볼륨은 ffmpeg에서
        w.writeframes((pcm.T * 32767).astype("<i2").tobytes())
        done += n
print("wrote", OUT, f"{SEC:.0f}s")
