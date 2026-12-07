# -*- coding: utf-8 -*-
# Forecasting models used at contract and aggregate level: SES, damped Holt, Theta, decomposition, three-month mean, naive, drift, seasonal naive, Croston, Syntetos-Boylan, TSB, ADIDA.
"""Базовые модели прогноза и схема скользящего начала.

Модели на уровне договора: SES, затухающий Хольт, Theta, аддитивная декомпозиция
с последующим SES, среднее за три месяца, наивный, Кростон, Syntetos-Boylan,
TSB, ADIDA. На уровне агрегата те же, кроме прерывистых, плюс дрейф и сезонно-наивный.

Параметры сглаживания подбираются решёткой по одношаговой ошибке внутри обучающей
части; постоянная прерывистых оценок закреплена на 0.1, как в статье.

Все модели видят только историю до начальной точки.
"""
import os as _os, sys as _sys
ROOT = _os.environ.get('CLM_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RESULTS = _os.path.join(ROOT, 'results')
DATA = _os.path.join(ROOT, 'data')
FIGURES = _os.path.join(ROOT, 'figures')
_os.makedirs(RESULTS, exist_ok=True); _os.makedirs(FIGURES, exist_ok=True)
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import numpy as np

GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def _ses_path(y, a):
    l = y[0]
    for v in y[1:]:
        l = a * v + (1 - a) * l
    return l


def _fit_alpha(y, f):
    best, ba = np.inf, GRID[0]
    for a in GRID:
        e = 0.0
        l = y[0]
        for v in y[1:]:
            e += (v - l) ** 2
            l = a * v + (1 - a) * l
        if e < best:
            best, ba = e, a
    return ba


def ses(y, h):
    if len(y) < 2:
        return np.full(h, y[-1] if len(y) else 0.0)
    a = _fit_alpha(y, None)
    return np.full(h, _ses_path(y, a))


def holt_damped(y, h, phi=0.9):
    if len(y) < 3:
        return ses(y, h)
    a, b = 0.3, 0.1
    l, t = y[0], y[1] - y[0]
    for v in y[1:]:
        lp = l + phi * t
        l = a * v + (1 - a) * lp
        t = b * (l - lp) + (1 - b) * phi * t
    return np.array([l + sum(phi ** k for k in range(1, i + 1)) * t for i in range(1, h + 1)])


def theta(y, h):
    """Theta(0,2): среднее линейного тренда и SES, как у Assimakopoulos-Nikolopoulos."""
    n = len(y)
    if n < 3:
        return ses(y, h)
    x = np.arange(n)
    b, a0 = np.polyfit(x, y, 1)
    lin = a0 + b * (n - 1 + np.arange(1, h + 1))
    return 0.5 * (lin + ses(y, h))


def mean3(y, h):
    return np.full(h, float(np.mean(y[-3:])) if len(y) else 0.0)


def naive(y, h):
    return np.full(h, float(y[-1]) if len(y) else 0.0)


def drift(y, h):
    if len(y) < 2:
        return naive(y, h)
    d = (y[-1] - y[0]) / (len(y) - 1)
    return y[-1] + d * np.arange(1, h + 1)


def snaive(y, h):
    if len(y) < 12:
        return naive(y, h)
    return np.array([y[-12 + ((i - 1) % 12)] for i in range(1, h + 1)])


def stl_ses(y, h, m=12):
    """Аддитивная декомпозиция скользящим средним, SES на сезонно очищенном ряде."""
    n = len(y)
    if n < 2 * m:
        return ses(y, h)
    tr = np.convolve(y, np.ones(m) / m, mode='same')
    det = y - tr
    seas = np.array([np.nanmean(det[i::m]) for i in range(m)])
    seas = seas - seas.mean()
    idx = np.arange(n) % m
    base = ses(y - seas[idx], h)
    return base + seas[(n + np.arange(h)) % m]


def _croston_core(y, a=0.1, bias=1.0, tsb=False):
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return 0.0
    z = y[nz[0]]
    if tsb:
        p = 1.0 / max(1, nz[0] + 1)
        for t in range(nz[0] + 1, len(y)):
            if y[t] > 0:
                z = a * y[t] + (1 - a) * z
                p = a + (1 - a) * p
            else:
                p = (1 - a) * p
        return z * p
    q = nz[0] + 1
    last = nz[0]
    for t in nz[1:]:
        z = a * y[t] + (1 - a) * z
        q = a * (t - last) + (1 - a) * q
        last = t
    return bias * z / max(q, 1e-9)


def croston(y, h):
    return np.full(h, _croston_core(y, 0.1, 1.0))


def sba(y, h):
    return np.full(h, _croston_core(y, 0.1, 1 - 0.1 / 2))


def tsb(y, h):
    return np.full(h, _croston_core(y, 0.1, tsb=True))


def adida(y, h, k=3):
    """Агрегирование по k месяцев, SES на агрегате, равномерное разложение обратно."""
    n = len(y)
    if n < 2 * k:
        return mean3(y, h)
    m = n // k
    agg = y[n - m * k:].reshape(m, k).sum(axis=1)
    f = ses(agg, 1)[0] / k
    return np.full(h, f)


NODE_POOL = dict(ses=ses, holt_damped=holt_damped, theta=theta, stl_ses=stl_ses,
                 mean3=mean3, naive=naive, croston=croston, sba=sba, tsb=tsb, adida=adida)
AGG_POOL = dict(ses=ses, holt_damped=holt_damped, theta=theta, stl_ses=stl_ses,
                mean3=mean3, naive=naive, drift=drift, snaive=snaive)

if __name__ == '__main__':
    rng = np.random.default_rng(0)
    y = np.maximum(0, rng.normal(100, 20, 36))
    y[rng.random(36) < 0.4] = 0.0
    print('самопроверка на искусственном ряде длиной 36, h = 12')
    for nm, f in NODE_POOL.items():
        v = f(y, 12)
        assert len(v) == 12 and np.all(np.isfinite(v)), nm
        print('  %-12s первые три: %s' % (nm, np.round(v[:3], 2)))
