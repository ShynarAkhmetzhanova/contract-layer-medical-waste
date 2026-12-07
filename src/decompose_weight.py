# -*- coding: utf-8 -*-
# Split the understatement of the weight into its retention part and its collection part, and measure the volume that arrives after the origin (Table 6).
"""Два разбора веса на горизонте двенадцати месяцев.

A. Из чего складывается занижение веса на горизонте 12 месяцев: отдельно
   вклад S(i,12) и q(i,12), каждый против своей наблюдаемой частоты.
B. Сколько даёт приток новых договоров, который слагаемое ν̂ = 0 не учитывает.

Запуск: python3 -I src/decompose_weight.py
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

MAIN = (_os.environ.get('CLM_CITIES') or 'Алматы,Тараз').split(',')
P = pd.read_csv(_panel_path())
_y, _m = (_os.environ.get('CLM_FROM') or '2023-01').split('-')
P = P[(P.city.isin(MAIN)) & (P.ym >= int(_y) * 12 + int(_m))]
ym0 = int(P.ym.min())
P = P.assign(t=P.ym - ym0 + 1)
T = int(P.t.max())
keys = sorted(set(zip(P.key, P.city)))
ui = {k: i for i, k in enumerate(keys)}
N = len(keys)
Y = np.zeros((N, T)); O = np.zeros((N, T), bool)
for k, c, t, kg in zip(P.key, P.city, P.t, P.kg):
    Y[ui[(k, c)], int(t) - 1] += kg
    O[ui[(k, c)], int(t) - 1] = True
inside = np.zeros_like(O)
for i in range(N):
    pr = np.flatnonzero(O[i])
    inside[i, pr[0]:pr[-1] + 1] = True

PI = pd.read_csv(_os.path.join(RESULTS, 'res_pi_%s.csv' % (_os.environ.get('CLM_TAG') or 'grp2')))
L_AGG = 15

print('A. РАЗБОР ЗАНИЖЕНИЯ ВЕСА ПО ГОРИЗОНТАМ')
print('   «сохранение» — договор присутствует в учёте в целевом месяце;')
print('   «вывоз при сохранении» — ненулевая масса среди присутствующих.')
print('   %3s %10s %10s | %10s %10s | %10s %10s'
      % ('h', 'S предск.', 'S набл.', 'q предск.', 'q набл.', 'pi предск.', 'pi набл.'))
for h in (1, 3, 6, 12):
    g = PI[PI.h == h]
    s_pred = g.S.mean()
    q_pred = (g.pi / g.S.clip(lower=1e-9)).clip(0, 1).mean()
    # наблюдаемые величины считаются заново по панели
    ret, col, n = 0, 0, 0
    for T0 in range(L_AGG, T):
        tt = T0 + h - 1
        if tt >= T:
            continue
        for i in range(N):
            if not O[i, T0 - 1]:
                continue
            n += 1
            if inside[i, tt]:
                ret += 1
                if Y[i, tt] > 0:
                    col += 1
    print('   %3d %10.3f %10.3f | %10.3f %10.3f | %10.3f %10.3f'
          % (h, s_pred, ret / n, q_pred, col / max(ret, 1), g.pi.mean(), col / n))

print()
print('B. ПРИТОК НОВЫХ ДОГОВОРОВ, КОТОРЫЙ НЕ УЧТЁН ПРИ ν = 0')
print('   %3s %14s %16s %10s' % ('h', 'факт, кг/мес', 'из них новые', 'доля'))
for h in (1, 3, 6, 12):
    tot, new, cnt = 0.0, 0.0, 0
    for T0 in range(L_AGG, T):
        tt = T0 + h - 1
        if tt >= T:
            continue
        a = float(np.where(O[:, tt], Y[:, tt], 0.0).sum())
        nw = float(sum(Y[i, tt] for i in range(N) if O[i, tt] and not O[i, T0 - 1]))
        tot += a; new += nw; cnt += 1
    print('   %3d %14.0f %16.0f %9.1f%%' % (h, tot / cnt, new / cnt, 100 * new / tot))
