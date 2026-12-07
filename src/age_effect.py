# -*- coding: utf-8 -*-
# Why retention falls with contract age: departure rates by age, timing of departures, and the age coefficient under four specifications (Table S11).
"""Отрицательный эффект возраста договора: что он такое.

Проверяются четыре объяснения, каждое своим расчётом:
  1. частота ухода по возрастным группам — эффект вообще есть или это артефакт
     логарифмической формы;
  2. когда уходят — по календарному месяцу и по возрасту по модулю 12:
     если уходы стоят на годовых границах, возраст меряет срок договора;
  3. что станет с коэффициентом, если в модель сохранения добавить признак
     истёкшего срока;
  4. что станет, если убрать договоры, присутствующие в первом месяце панели:
     их истинный возраст неизвестен (левое усечение).

Панель: Алматы и Тараз, январь 2023 — октябрь 2026, группа как один оператор.
Выход: results/age.txt. Запуск: python3 -I src/age_effect.py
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
import numpy as np, pandas as pd

W = RESULTS + _os.sep
def _ym_from(s):
    y, m = s.split('-')
    return int(y) * 12 + int(m)
CITIES = (_os.environ.get('CLM_CITIES') or 'Алматы,Тараз').split(',')
YM_FROM = _ym_from(_os.environ.get('CLM_FROM') or '2023-01')


P = pd.read_csv(_panel_path())
P = P[P.city.isin(CITIES) & (P.ym >= YM_FROM)].copy()
ym0 = int(P.ym.min())
P['t'] = P.ym - ym0 + 1
T = int(P.t.max())
keys = sorted(set(zip(P.key, P.city)))
ki = {k: i for i, k in enumerate(keys)}
N = len(keys)
Y = np.zeros((N, T)); O = np.zeros((N, T), bool)
TERMT = np.full((N, T), np.nan)
for k, c, t, kg, s in zip(P.key, P.city, P.t, P.kg, P.term_end):
    i = ki[(k, c)]
    Y[i, int(t) - 1] += kg
    O[i, int(t) - 1] = True
    if isinstance(s, str) and len(s) >= 7:
        try:
            TERMT[i, int(t) - 1] = int(s[:4]) * 12 + int(s[5:7]) - ym0
        except ValueError:
            pass
for i in range(N):
    last = np.nan
    for t in range(T):
        if not np.isnan(TERMT[i, t]):
            last = TERMT[i, t]
        else:
            TERMT[i, t] = last


def expired(i, t, t_known=None):
    v = TERMT[i, min(max(t if t_known is None else t_known, 0), T - 1)]
    return 0.0 if np.isnan(v) else (1.0 if t >= v else 0.0)


def gap_level(i, t):
    v, o = Y[i, :t], O[i, :t]
    nz = np.flatnonzero((v > 0) & o)
    g = 12 if len(nz) == 0 else min(12, t - 1 - nz[-1])
    w = o[max(0, t - 3):t]
    return g, (float(np.mean(v[max(0, t - 3):t][w])) if w.any() else 0.0)


def fit(X, y, ridge=1e-4, iters=60):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        Wd = np.clip(p * (1 - p), 1e-6, None)
        z = X @ b + (y - p) / Wd
        A_ = X.T @ (X * Wd[:, None]) + ridge * np.eye(X.shape[1])
        nb = np.linalg.solve(A_, X.T @ (Wd * z))
        if np.max(np.abs(nb - b)) < 1e-10:
            return nb
        b = nb
    return b


def se_cluster(X, y, b, cl):
    """Кластеризованные по договору стандартные ошибки."""
    p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    Wd = np.clip(p * (1 - p), 1e-6, None)
    A_ = X.T @ (X * Wd[:, None]) + 1e-4 * np.eye(X.shape[1])
    Ai = np.linalg.inv(A_)
    u = X * (y - p)[:, None]
    M = np.zeros((X.shape[1], X.shape[1]))
    df = pd.DataFrame(u)
    df['cl'] = cl
    for _, g in df.groupby('cl'):
        s = g.drop(columns='cl').values.sum(axis=0)
        M += np.outer(s, s)
    V = Ai @ M @ Ai
    return np.sqrt(np.diag(V))


def build(kind, drop_left=False, with_exp=False, age_dummies=False):
    X, y, cl = [], [], []
    for i in range(N):
        pres = np.flatnonzero(O[i])
        if len(pres) == 0:
            continue
        first, last = pres[0], pres[-1]
        if drop_left and first == 0:
            continue
        for t in range(max(first + 1, 6), T):
            if t <= last:
                lab = 1
            elif t == last + 1:
                lab = 0
            else:
                break
            g, lvl = gap_level(i, t)
            age = t - first
            row = [1.0, g, np.log1p(lvl)]
            if age_dummies:
                row += [1.0 * (7 <= age <= 12), 1.0 * (13 <= age <= 24), 1.0 * (age > 24)]
            else:
                row += [np.log1p(age)]
            row += [(t - 1) / 12.0]
            if with_exp:
                row += [expired(i, t)]
            X.append(row); y.append(lab); cl.append(i)
    return np.array(X), np.array(y, float), np.array(cl)


out = []
A = out.append

# ---------------------------------------------- 1. частота ухода по возрасту
A('1. ЧАСТОТА УХОДА ПО ВОЗРАСТУ ДОГОВОРА В УЧЁТЕ')
A('   «уход» — первый месяц после последнего появления договора в книгах.')
A('   %-14s %10s %10s %10s' % ('возраст, мес', 'месяцев', 'уходов', 'частота'))
buckets = [(1, 6), (7, 12), (13, 24), (25, 60)]
for lo, hi in buckets:
    n = ev = 0
    for i in range(N):
        pres = np.flatnonzero(O[i])
        if not len(pres):
            continue
        first, last = pres[0], pres[-1]
        for t in range(max(first + 1, 6), T):
            age = t - first
            if not (lo <= age <= hi):
                continue
            if t <= last:
                n += 1
            elif t == last + 1:
                n += 1; ev += 1
            else:
                break
    A('   %-14s %10d %10d %9.2f%%' % ('%d–%d' % (lo, hi), n, ev, 100 * ev / max(n, 1)))

# ---------------------------------------------- 2. когда уходят
A('')
A('2. КОГДА ПРОИСХОДЯТ УХОДЫ')
cal = np.zeros(12); mod = np.zeros(12); tot = 0
for i in range(N):
    pres = np.flatnonzero(O[i])
    if not len(pres):
        continue
    first, last = pres[0], pres[-1]
    if last + 1 >= T:
        continue
    t = last + 1
    m = (ym0 + t - 1) % 12
    cal[m] += 1
    mod[(t - first) % 12] += 1
    tot += 1
MN = ['янв', 'фев', 'мар', 'апр', 'май', 'июн', 'июл', 'авг', 'сен', 'окт', 'ноя', 'дек']
A('   по календарному месяцу (всего уходов %d):' % tot)
A('      ' + '  '.join('%s %4.1f%%' % (MN[m], 100 * cal[m] / tot) for m in range(12)))
A('   по возрасту по модулю 12 месяцев:')
A('      ' + '  '.join('%2d %4.1f%%' % (m, 100 * mod[m] / tot) for m in range(12)))

# ---------------------------------------------- 3–4. модели
A('')
A('3. КОЭФФИЦИЕНТ ПРИ ВОЗРАСТЕ В РАЗНЫХ СПЕЦИФИКАЦИЯХ МОДЕЛИ СОХРАНЕНИЯ')
specs = [('как в статье', dict()),
         ('+ признак истёкшего срока', dict(with_exp=True)),
         ('без левоусечённых договоров', dict(drop_left=True)),
         ('без левоусечённых + срок', dict(drop_left=True, with_exp=True))]
for nm, kw in specs:
    X, y, cl = build('ret', **kw)
    b = fit(X, y)
    s = se_cluster(X, y, b, cl)
    A('   %-30s n=%6d, уходов %4d: возраст %7.3f (ст. ош. %.3f), '
      'календарь %6.3f%s'
      % (nm, len(y), int((y == 0).sum()), b[3], s[3], b[4],
         (', срок %6.3f (%.3f)' % (b[5], s[5])) if kw.get('with_exp') else ''))

A('')
A('4. ВОЗРАСТ ГРУППАМИ ВМЕСТО ЛОГАРИФМА (база — возраст 1–6 месяцев)')
X, y, cl = build('ret', age_dummies=True)
b = fit(X, y)
s = se_cluster(X, y, b, cl)
for j, nm in enumerate(['7–12 месяцев', '13–24 месяца', 'старше 24 месяцев']):
    A('   %-20s %7.3f (ст. ош. %.3f)' % (nm, b[3 + j], s[3 + j]))
A('   календарное время %6.3f (ст. ош. %.3f)' % (b[6], s[6]))

# ---------------------------------------------- 5. доля договоров со сроком
A('')
A('5. СРОК ОКОНЧАНИЯ В КНИГАХ')
has = sum(1 for i in range(N) if not np.isnan(TERMT[i, -1]))
A('   договоров, у которых срок записан хотя бы раз: %d из %d (%.0f %%)'
  % (has, N, 100 * has / N))
lens = []
for i in range(N):
    pres = np.flatnonzero(O[i])
    if not len(pres):
        continue
    v = TERMT[i, pres[0]]
    if not np.isnan(v):
        lens.append(v - pres[0])
lens = np.array([x for x in lens if 0 < x < 60])
if len(lens):
    A('   срок от первого появления до записанного окончания: медиана %.0f мес, '
      'доля ровно 12 мес %.0f %%' % (np.median(lens), 100 * np.mean(lens == 12)))

# машиночитаемые результаты для дополнительных материалов
rowsb = []
for lo, hi in buckets:
    n = ev = 0
    for i in range(N):
        pres = np.flatnonzero(O[i])
        if not len(pres):
            continue
        first, last = pres[0], pres[-1]
        for t in range(max(first + 1, 6), T):
            age = t - first
            if not (lo <= age <= hi):
                continue
            if t <= last:
                n += 1
            elif t == last + 1:
                n += 1; ev += 1
            else:
                break
    rowsb.append(dict(lo=lo, hi=hi, months=n, exits=ev, rate=100 * ev / max(n, 1)))
pd.DataFrame(rowsb).to_csv(W + 'res_age_buckets.csv', index=False)
rowss = []
for nm, kw in specs:
    X, y, cl = build('ret', **kw)
    b_ = fit(X, y)
    s_ = se_cluster(X, y, b_, cl)
    rowss.append(dict(spec=nm, n=len(y), exits=int((y == 0).sum()),
                      age=b_[3], age_se=s_[3], cal=b_[4],
                      exp=b_[5] if kw.get('with_exp') else np.nan,
                      exp_se=s_[5] if kw.get('with_exp') else np.nan))
pd.DataFrame(rowss).to_csv(W + 'res_age_specs.csv', index=False)
pd.DataFrame(dict(month=list(range(1, 13)), exits=cal)).to_csv(
    W + 'res_age_calendar.csv', index=False)

txt = '\n'.join(out)
open(W + 'age.txt', 'w').write(txt + '\n')
print(txt)
