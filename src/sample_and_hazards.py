# -*- coding: utf-8 -*-
# Sample description and the two hazard models with cluster-robust standard errors, AUC and Brier scores (Tables 1 and 2).
"""Статистика для переписанной статьи на данных 2022–2026.

Без деления на внутренние ТОО: оператор считается одним целым.

Выдаёт:
  * описание выборки (договоры, наблюдения, нули трёх видов, уровень ряда);
  * обе модели риска на полной истории с кластеризованными ошибками,
    площадью под кривой и оценкой Брайера;
  * калибровку трёх кандидатов на роль веса по горизонтам (из run_evaluation.py);
  * смещение прогноза на горизонте 12 месяцев.

Запуск: python3 -I src/sample_and_hazards.py <город,город,...> [первый месяц ГГГГ-ММ]
"""
import os as _os, sys as _sys
ROOT = _os.environ.get('CLM_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RESULTS = _os.path.join(ROOT, 'results')
DATA = _os.path.join(ROOT, 'data')
FIGURES = _os.path.join(ROOT, 'figures')
_os.makedirs(RESULTS, exist_ok=True); _os.makedirs(FIGURES, exist_ok=True)


def _panel_path():
    """Панель берётся из data/panel.csv; если её нет — из results/panel2.csv."""
    pub = _os.path.join(DATA, 'panel.csv')
    return pub if _os.path.exists(pub) else _os.path.join(RESULTS, 'panel2.csv')
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import sys
pass
import numpy as np, pandas as pd

CITIES = sys.argv[1].split(',')
YM_FROM = None
if len(sys.argv) > 2:
    y, m = sys.argv[2].split('-')
    YM_FROM = int(y) * 12 + int(m)

P = pd.read_csv(_panel_path())
_raw_path = _os.path.join(RESULTS, 'raw_long2.csv')
# при работе на синтетической панели исходной выгрузки нет — часть о видах нуля пропускается
RAW = (pd.read_csv(_raw_path, dtype={'book': str, 'bin': str})
       if _os.path.exists(_raw_path) else None)
P = P[P.city.isin(CITIES)].copy()
if YM_FROM:
    P = P[P.ym >= YM_FROM]
ym0, ym1 = int(P.ym.min()), int(P.ym.max())
P['t'] = P.ym - ym0 + 1
T = int(P.t.max())
keys = sorted(set(zip(P.key, P.city)))
kidx = {k: i for i, k in enumerate(keys)}
N = len(keys)
Y = np.zeros((N, T)); OBS = np.zeros((N, T), bool)
for k, c, t, kg in zip(P.key, P.city, P.t, P.kg):
    Y[kidx[(k, c)], int(t) - 1] += kg
    OBS[kidx[(k, c)], int(t) - 1] = True

print('ВЫБОРКА: города %s' % ', '.join(CITIES))
print('  период %d-%02d … %d-%02d (%d месяцев)'
      % ((ym0 - 1) // 12, (ym0 - 1) % 12 + 1, (ym1 - 1) // 12, (ym1 - 1) % 12 + 1, T))
print('  договоров %d' % N)

# наблюдения внутри окна наблюдения каждого договора
inside = np.zeros((N, T), bool)
for i in range(N):
    pr = np.flatnonzero(OBS[i])
    if len(pr):
        inside[i, pr[0]:pr[-1] + 1] = True
n_in = int(inside.sum())
zero = inside & (Y == 0)
if RAW is None:
    # исходной выгрузки нет (публичная панель): пропускается только разбор видов
    # нуля, всё остальное — выборка, агрегат и обе модели риска — считается
    print('  raw_long2.csv отсутствует: разбор видов нуля пропущен')
    blank_rows = None
else:
    blank_rows = RAW[(RAW.year * 12 + RAW.month >= ym0)
                     & (RAW.year * 12 + RAW.month <= ym1)]
print('  наблюдений договор-месяц внутри окон: %d' % n_in)
print('  из них без вывоза: %d (%.1f%%)' % (zero.sum(), 100 * zero.sum() / n_in))
print('     строки нет вовсе: %d' % int((inside & ~OBS).sum()))
v = np.where(OBS, Y, 0.0).sum(axis=0)
o = OBS.any(axis=0)
print('  агрегат: среднее %.0f кг/мес, диапазон %.0f–%.0f'
      % (v[o].mean(), v[o].min(), v[o].max()))
print()


# срок окончания договора, как он записан в книге соответствующего месяца:
# у 506 из 1 611 договоров сроков несколько, поэтому берётся последний
# известный на этот месяц, а не какой-нибудь один на всю историю
TERMT = np.full((N, T), np.nan)
for k, c, t, s in zip(P.key, P.city, P.t, P.term_end):
    if isinstance(s, str) and len(s) >= 7:
        try:
            # индекс месяца с нуля — так же, как нумеруются столбцы Y и OBS
            TERMT[kidx[(k, c)], int(t) - 1] = int(s[:4]) * 12 + int(s[5:7]) - ym0
        except ValueError:
            pass
for i in range(N):
    last = np.nan
    for t in range(T):
        if not np.isnan(TERMT[i, t]):
            last = TERMT[i, t]
        else:
            TERMT[i, t] = last


def term_at(i, t):
    """Срок, известный на месяц t (индекс с нуля)."""
    return TERMT[i, min(max(t, 0), T - 1)]


def expired(i, t, t_known=None):
    """Истёк ли срок в месяце t по данным, известным на месяц t_known."""
    v = term_at(i, t if t_known is None else t_known)
    return 0.0 if np.isnan(v) else (1.0 if t >= v else 0.0)


# ------------------------------------------------------------------ хазарды
def gap_level(i, t):
    vv, oo = Y[i, :t], OBS[i, :t]
    nz = np.flatnonzero((vv > 0) & oo)
    g = 12 if len(nz) == 0 else min(12, t - 1 - nz[-1])
    w = oo[max(0, t - 3):t]
    return g, (float(np.mean(vv[max(0, t - 3):t][w])) if w.any() else 0.0)


def design(t_end, kind, t_from=6):
    X, y, grp = [], [], []
    for i in range(N):
        pres = np.flatnonzero(OBS[i, :t_end])
        if len(pres) == 0:
            continue
        first, last = pres[0], pres[-1]
        if kind == 'ret':
            for t in range(max(first + 1, t_from), t_end):
                if t <= last:
                    lab = 1
                elif t == last + 1:
                    lab = 0
                else:
                    break
                g, lvl = gap_level(i, t)
                X.append([1.0, g, np.log1p(lvl), np.log1p(t - first), (t - 1) / 12.0])
                y.append(lab); grp.append(i)
        else:
            for t in range(max(first + 1, t_from), min(last + 1, t_end)):
                if not OBS[i, t]:
                    continue
                g, lvl = gap_level(i, t)
                X.append([1.0, g, np.log1p(lvl), expired(i, t)])
                y.append(1.0 if Y[i, t] > 0 else 0.0); grp.append(i)
    return np.array(X), np.array(y, float), np.array(grp)


def fit(X, y, ridge=1e-4, iters=60):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = np.clip(p * (1 - p), 1e-6, None)
        z = X @ b + (y - p) / W
        A = X.T @ (X * W[:, None]) + ridge * np.eye(X.shape[1])
        nb = np.linalg.solve(A, X.T @ (W * z))
        if np.max(np.abs(nb - b)) < 1e-10:
            return nb
        b = nb
    return b


def cluster_se(X, y, b, grp, ridge=1e-4):
    p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    W = np.clip(p * (1 - p), 1e-6, None)
    A = X.T @ (X * W[:, None]) + ridge * np.eye(X.shape[1])
    Ai = np.linalg.inv(A)
    u = X * (y - p)[:, None]
    B = np.zeros_like(A)
    for g in np.unique(grp):
        s = u[grp == g].sum(0)
        B += np.outer(s, s)
    return np.sqrt(np.diag(Ai @ B @ Ai))


def auc(p, y):
    """Площадь под ROC через ранги Манна—Уитни."""
    from scipy.stats import rankdata
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


for kind, nm, names in (('ret', 'УДЕРЖАНИЕ ДОГОВОРА',
                         ['константа', 'разрыв', 'ln(1+объём)', 'ln(1+возраст)', 'календ. время']),
                        ('col', 'ВЫВОЗ ПРИ УСЛОВИИ УДЕРЖАНИЯ',
                         ['константа', 'разрыв', 'ln(1+объём)', 'срок истёк'])):
    X, y, grp = design(T, kind)
    b = fit(X, y)
    se = cluster_se(X, y, b, grp)
    p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    print('%s: n = %d, событий %d (%.1f%%), AUC %.3f, Брайер %.3f против %.3f'
          % (nm, len(y), int((y == 0).sum() if kind == 'ret' else y.sum()),
             100 * ((y == 0).mean() if kind == 'ret' else y.mean()),
             auc(p, y), np.mean((p - y) ** 2), np.mean((y.mean() - y) ** 2)))
    for j, n_ in enumerate(names):
        print('    %-16s %8.3f  (%.3f)  z = %6.1f' % (n_, b[j], se[j], b[j] / se[j]))
    print()
