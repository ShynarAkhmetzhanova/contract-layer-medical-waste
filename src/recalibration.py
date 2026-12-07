# -*- coding: utf-8 -*-
# Post-hoc recalibration of the aggregate forecast, out of sample, by horizon (Table S8).
"""Пост-калибровка агрегата: спасает ли она взвешенный прогноз.

Для каждого горизонта h множитель оценивается только по тем оценкам, которые
к моменту начала отсчёта уже завершились: оценка с началом t' и горизонтом h
попадает в целевой месяц t'+h-1, и она известна в начале отсчёта t только при
t'+h-1 < t. Поэтому множитель всегда отстаёт ровно на h месяцев.

Два оценщика множителя (отношение сумм и медиана отношений) и два порога на
число калибровочных точек нужны для того, чтобы вывод не зависел от этого
выбора. Последний блок считает множитель при полном знании тестового периода —
верхняя граница того, что вообще может дать мультипликативная поправка.

Запуск: python3 -I src/recalibration.py
"""
import os as _os, sys as _sys
ROOT = _os.environ.get('CLM_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RESULTS = _os.path.join(ROOT, 'results')
DATA = _os.path.join(ROOT, 'data')
FIGURES = _os.path.join(ROOT, 'figures')
_os.makedirs(RESULTS, exist_ok=True); _os.makedirs(FIGURES, exist_ok=True)
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import numpy as np
import pandas as pd

R = pd.read_csv(_os.path.join(RESULTS, 'res_%s.csv' % (_os.environ.get('CLM_TAG') or 'grp2')))
S = float(R.sc.mean())          # масштаб MASE: среднее |первой разности|
COLS = ('bu', 'bu_w2', 'bu_sz_w2', 'bu_w2r')
HS = (1, 3, 6, 12)


def run(col, h, kind='ratio_of_sums', minpts=3):
    d = R[R.h == h].sort_values('t')
    ts, a, f = d.t.to_numpy(), d.act.to_numpy(), d[col].to_numpy()
    out = np.empty(len(ts))
    for j in range(len(ts)):
        m = (ts + h - 1) < ts[j]          # завершено до начала отсчёта
        if m.sum() >= minpts and f[m].sum() > 0:
            k = (a[m].sum() / f[m].sum()) if kind == 'ratio_of_sums' \
                else float(np.median(a[m] / f[m]))
        else:
            k = 1.0
        out[j] = f[j] * k
    return (np.abs(f - a).mean() / S, np.abs(out - a).mean() / S,
            (f - a).mean(), (out - a).mean())


print('ПОСТ-КАЛИБРОВКА АГРЕГАТА, ОСНОВНАЯ ПАНЕЛЬ (Алматы и Тараз, 46 месяцев)')
print('%-10s %3s %8s %8s %11s %11s' % ('столбец', 'h', 'MASE', 'MASE*', 'смещение', 'смещение*'))
for c in COLS:
    for h in HS:
        print('%-10s %3d %8.3f %8.3f %11.0f %11.0f' % ((c, h) + run(c, h)))

print()
print('УСТОЙЧИВОСТЬ ВЫВОДА К ВЫБОРУ ОЦЕНЩИКА (двухчастный вес)')
for kind in ('ratio_of_sums', 'median_of_ratios'):
    for minpts in (3, 5):
        r1, r12 = run('bu_w2', 1, kind, minpts), run('bu_w2', 12, kind, minpts)
        print('   %-17s минимум точек %d: MASE* при h=1 %.3f, при h=12 %.3f'
              % (kind, minpts, r1[1], r12[1]))

print()
print('ТРЕБУЕМЫЙ МНОЖИТЕЛЬ ПО НАЧАЛАМ ОТСЧЁТА (двухчастный вес)')
for h in HS:
    d = R[R.h == h]
    r = (d.act / d.bu_w2).to_numpy()
    print('   h=%2d n=%2d медиана %.2f размах %.2f–%.2f межквартильный %.2f'
          % (h, len(r), np.median(r), r.min(), r.max(),
             np.percentile(r, 75) - np.percentile(r, 25)))

print()
print('ВЕРХНЯЯ ГРАНИЦА: ПОСТОЯННЫЙ МНОЖИТЕЛЬ ПРИ ПОЛНОМ ЗНАНИИ ТЕСТА')
for h in HS:
    d = R[R.h == h]
    k = d.act.sum() / d.bu_w2.sum()
    e = (d.bu_w2 * k - d.act).abs().mean()
    print('   h=%2d множитель %.3f  средняя |ошибка| %.0f кг/мес  MASE %.3f  '
          '(без веса %.3f)' % (h, k, e, e / S, (d.bu - d.act).abs().mean() / S))
