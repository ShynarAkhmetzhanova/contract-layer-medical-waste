# -*- coding: utf-8 -*-
# The arrivals term: how many contracts enter, how large they are, and what six estimation policies do to accuracy and bias (Table S10).
"""Слагаемое входящих договоров: сколько их, какого они размера и что
даёт его оценивание вместо нуля.

Панель та же: Алматы и Тараз, январь 2023 — октябрь 2026, группа как один
оператор. Каждая политика оценивается только по данным, доступным до начала
отсчёта, и прибавляется к невзвешенной сборке снизу вверх.

Выход: out/arrivals.txt, res_arrivals.csv.
Запуск: python3 -I src/arrivals.py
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

HS = [1, 3, 6, 12]
H = 12
L_AGG = 15

P = pd.read_csv(_panel_path())
P = P[P.city.isin(CITIES) & (P.ym >= YM_FROM)].copy()
ym0 = int(P.ym.min())
P['t'] = P.ym - ym0 + 1
T = int(P.t.max())
keys = sorted(set(zip(P.key, P.city)))
ki = {k: i for i, k in enumerate(keys)}
N = len(keys)
Y = np.zeros((N, T)); O = np.zeros((N, T), bool)
for k, c, t, kg in zip(P.key, P.city, P.t, P.kg):
    Y[ki[(k, c)], int(t) - 1] += kg
    O[ki[(k, c)], int(t) - 1] = True
AGG = np.where(O, Y, 0.0).sum(axis=0)
AGG_O = O.any(axis=0)
SC = max(float(np.mean(np.abs(np.diff(AGG[AGG_O])))), 1e-6)
R5 = pd.read_csv(W + 'res_%s.csv' % (_os.environ.get('CLM_TAG') or 'grp2'))          # прогнозы основного прогона
out = []
A = out.append


def ym(t):
    v = ym0 + t
    return '%d-%02d' % ((v - 1) // 12, (v - 1) % 12 + 1)


# ------------------------------------------------- 1. сколько входящих и какие
A('ВХОДЯЩИЕ ДОГОВОРЫ НА ОСНОВНОЙ ПАНЕЛИ (Алматы и Тараз, %d договоров)' % N)
A('   «новый в месяце t» — договор, которого в учёте в месяце t−1 не было,')
A('   а в месяце t он есть. Первый месяц панели исключён.')
A('   %7s %8s %12s %12s %10s' % ('месяц', 'новых', 'их объём', 'весь объём', 'доля'))
newcnt, newvol = [], []
for t in range(1, T):
    nw = (~O[:, t - 1]) & O[:, t]
    v = float(Y[nw, t].sum())
    newcnt.append(int(nw.sum())); newvol.append(v)
    if t % 6 == 0 or t == T - 1:
        A('   %7s %8d %12.0f %12.0f %9.1f%%'
          % (ym(t), nw.sum(), v, AGG[t], 100 * v / max(AGG[t], 1)))
A('   в среднем за месяц: %.1f новых договоров, %.0f кг, %.1f %% объёма'
  % (np.mean(newcnt), np.mean(newvol), 100 * np.sum(newvol) / AGG[1:].sum()))
first_vol = []
for i in range(N):
    pr = np.flatnonzero(O[i])
    if len(pr) and pr[0] > 0:
        first_vol.append(Y[i, pr[0]])
first_vol = np.array(first_vol)
A('   первый месяц нового договора: медиана %.0f кг, среднее %.0f кг, '
  'нулевых %.0f %%' % (np.median(first_vol), first_vol.mean(),
                       100 * np.mean(first_vol == 0)))
# сколько живут новые договоры
life = []
for i in range(N):
    pr = np.flatnonzero(O[i])
    if len(pr) and pr[0] > 0:
        life.append(pr[-1] - pr[0] + 1)
A('   длительность нового договора в учёте: медиана %.0f мес, доля доживших до '
  '12 мес %.0f %%' % (np.median(life), 100 * np.mean(np.array(life) >= 12)))

# ---------------------------------------- 2. политики оценивания слагаемого
# «новый объём» в целевом месяце: вклад договоров, отсутствовавших на начало
def new_volume(T0, h):
    t = T0 + h - 1
    if t >= T:
        return np.nan
    nw = (~O[:, T0 - 1]) & O[:, t]
    return float(Y[nw, t].sum())


POL = ['nu0', 'nu_mean', 'nu_med', 'nu_lin', 'nu_cnt', 'nu_rec']
PNAME = {'nu0': 'ноль (как в статье)',
         'nu_mean': 'среднее прошлых новых объёмов на этом горизонте',
         'nu_med': 'медиана прошлых новых объёмов на этом горизонте',
         'nu_lin': 'линейная по горизонту: наклон по прошлым оценкам',
         'nu_cnt': 'число новых в месяц × средний первый объём × h',
         'nu_rec': 'новый объём последних трёх месяцев, продлённый на h'}
rows = []
for T0 in range(L_AGG, T):
    hist = {h: [] for h in range(1, H + 1)}
    for tp in range(L_AGG, T0):
        for h in range(1, H + 1):
            if tp + h - 1 < T0:
                v = new_volume(tp, h)
                if np.isfinite(v):
                    hist[h].append(v)
    # оценка наклона по горизонтам (линейная политика)
    xs = [h for h in range(1, H + 1) if hist[h]]
    slope = 0.0
    if len(xs) >= 3:
        ymean = np.array([np.mean(hist[h]) for h in xs], float)
        slope = float(np.polyfit(xs, ymean, 1)[0]) if len(xs) > 1 else 0.0
    # счётная политика
    cnt = [int(((~O[:, t - 1]) & O[:, t]).sum()) for t in range(max(1, T0 - 12), T0)]
    fv = []
    for i in range(N):
        pr = np.flatnonzero(O[i, :T0])
        if len(pr) and 0 < pr[0] < T0:
            fv.append(Y[i, pr[0]])
    rate, size = (np.mean(cnt) if cnt else 0.0), (np.mean(fv) if fv else 0.0)
    # недавняя политика
    rec = np.mean([new_volume(t, 1) for t in range(max(L_AGG, T0 - 3), T0)
                   if np.isfinite(new_volume(t, 1))]) if T0 > L_AGG else 0.0
    g0 = R5[(R5.t == T0)]
    for h in HS:
        t = T0 + h - 1
        if t >= T or not AGG_O[t]:
            continue
        gg = g0[g0.h == h]
        if not len(gg):
            continue
        bu = float(gg.bu.iloc[0]); act = float(gg.act.iloc[0])
        nu = dict(nu0=0.0,
                  nu_mean=float(np.mean(hist[h])) if hist[h] else 0.0,
                  nu_med=float(np.median(hist[h])) if hist[h] else 0.0,
                  nu_lin=max(slope, 0.0) * h,
                  nu_cnt=rate * size * h,
                  nu_rec=rec * h)
        rows.append(dict(t=T0, h=h, act=act, bu=bu, sc=SC, real_new=new_volume(T0, h),
                         **{p: bu + nu[p] for p in POL}))
D = pd.DataFrame(rows)
D.to_csv(W + 'res_arrivals.csv', index=False)

A('')
A('ЧТО ДАЁТ СЛАГАЕМОЕ ВХОДЯЩИХ ДОГОВОРОВ (невзвешенная сборка + ν̂)')
A('   %-54s %7s %7s %7s %7s' % ('политика', 'h=1', 'h=3', 'h=6', 'h=12'))
for p in POL:
    v = [np.mean(np.abs(D[D.h == h][p] - D[D.h == h].act) / SC) for h in HS]
    A('   %-54s %7.3f %7.3f %7.3f %7.3f' % (PNAME[p], *v))
A('')
A('   смещение, кг/мес (среднее со знаком)')
A('   %-54s %9s %9s %9s %9s' % ('политика', 'h=1', 'h=3', 'h=6', 'h=12'))
for p in POL:
    v = [np.mean(D[D.h == h][p] - D[D.h == h].act) for h in HS]
    A('   %-54s %9.0f %9.0f %9.0f %9.0f' % (PNAME[p], *v))
A('')
A('   фактический новый объём в целевом месяце, кг/мес, и его доля в факте')
for h in HS:
    g = D[D.h == h]
    A('      h=%2d: %8.0f кг (%.1f %% факта), оценка «среднее» даёт %8.0f кг'
      % (h, g.real_new.mean(), 100 * g.real_new.mean() / g.act.mean(),
         (g.nu_mean - g.bu).mean()))

A('')
A('   парная разность с ν̂ = 0 по началам отсчёта (± стандартная ошибка)')
for p in POL[1:]:
    s = []
    for h in HS:
        g = D[D.h == h]
        d = np.abs(g[p] - g.act) / SC - np.abs(g.nu0 - g.act) / SC
        s.append('%+.3f±%.3f' % (d.mean(), d.std(ddof=1) / np.sqrt(len(d))))
    A('      %-52s %s' % (PNAME[p], '  '.join(s)))

txt = '\n'.join(out)
open(W + 'arrivals.txt', 'w').write(txt + '\n')
print(txt)
