# -*- coding: utf-8 -*-
# Ablation of the hazard covariates: discrimination of each reduced model and the effect
# on the weighted forecast (Table S15).
"""Вклад отдельных признаков двух моделей риска.

Каждый признак по очереди обнуляется, после чего модель заново оценивается на
всей истории основной панели (AUC и оценка Брайера) и заново прогоняется весь
конвейер с этим ограничением (средняя абсолютная масштабированная ошибка
взвешенного прогноза и средний вес на горизонте двенадцати месяцев).

Выход: results/hazard_ablation.txt, res_hazard_ablation.csv.
Запуск: python3 -I src/hazard_ablation.py
"""
import os as _os, sys as _sys, subprocess
ROOT = _os.environ.get('CLM_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RESULTS = _os.path.join(ROOT, 'results')
DATA = _os.path.join(ROOT, 'data')
SRC = _os.path.dirname(_os.path.abspath(__file__))


def _panel_path():
    pub = _os.path.join(DATA, 'panel.csv')
    return pub if _os.path.exists(pub) else _os.path.join(RESULTS, 'panel2.csv')


import numpy as np, pandas as pd

MAIN = ['Алматы', 'Тараз']
YM_FROM = 2023 * 12 + 1
HS = [1, 3, 6, 12]

P = pd.read_csv(_panel_path())
P = P[P.city.isin(MAIN) & (P.ym >= YM_FROM)].copy()
ym0 = int(P.ym.min())
P['t'] = P.ym - ym0 + 1
T = int(P.t.max())
keys = sorted(set(zip(P.key, P.city)))
ki = {k: i for i, k in enumerate(keys)}
N = len(keys)
Y = np.zeros((N, T)); O = np.zeros((N, T), bool)
TERM = np.full((N, T), np.nan)
for k, c, t, kg, s in zip(P.key, P.city, P.t, P.kg, P.term_end):
    i = ki[(k, c)]
    Y[i, int(t) - 1] += kg
    O[i, int(t) - 1] = True
    if isinstance(s, str) and len(s) >= 7:
        try:
            TERM[i, int(t) - 1] = int(s[:4]) * 12 + int(s[5:7]) - ym0
        except ValueError:
            pass
for i in range(N):
    last = np.nan
    for t in range(T):
        if not np.isnan(TERM[i, t]):
            last = TERM[i, t]
        else:
            TERM[i, t] = last


def expired(i, t):
    v = TERM[i, min(max(t, 0), T - 1)]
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
        W = np.clip(p * (1 - p), 1e-6, None)
        z = X @ b + (y - p) / W
        A_ = X.T @ (X * W[:, None]) + ridge * np.eye(X.shape[1])
        nb = np.linalg.solve(A_, X.T @ (W * z))
        if np.max(np.abs(nb - b)) < 1e-10:
            return nb
        b = nb
    return b


def auc(p, y):
    o = np.argsort(p)
    r = np.empty(len(p), float)
    r[o] = np.arange(1, len(p) + 1)
    n1 = float(y.sum()); n0 = float(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return np.nan
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


COLS = {'ret': ['const', 'gap', 'lvl', 'age', 'cal'],
        'col': ['const', 'gap', 'lvl', 'exp']}


def design(kind, drop=()):
    X, y = [], []
    for i in range(N):
        pres = np.flatnonzero(O[i])
        if len(pres) == 0:
            continue
        first, last = pres[0], pres[-1]
        if kind == 'ret':
            for t in range(max(first + 1, 6), T):
                if t <= last:
                    lab = 1
                elif t == last + 1:
                    lab = 0
                else:
                    break
                g, lvl = gap_level(i, t)
                row = [1.0, g, np.log1p(lvl), np.log1p(t - first), (t - 1) / 12.0]
                X.append([0.0 if c in drop else v for v, c in zip(row, COLS['ret'])])
                y.append(lab)
        else:
            for t in range(max(first + 1, 6), min(last + 1, T)):
                if not O[i, t]:
                    continue
                g, lvl = gap_level(i, t)
                row = [1.0, g, np.log1p(lvl), expired(i, t)]
                X.append([0.0 if c in drop else v for v, c in zip(row, COLS['col'])])
                y.append(1.0 if Y[i, t] > 0 else 0.0)
    return np.array(X), np.array(y, float)


VARIANTS = [('—', (), 'full specification'),
            ('gap', ('gap',), 'without months since last collection'),
            ('lvl', ('lvl',), 'without recent mean volume'),
            ('age', ('age',), 'without contract age (retention only)'),
            ('cal', ('cal',), 'without calendar time (retention only)'),
            ('exp', ('exp',), 'without recorded expiry (collection only)'),
            ('gap,lvl,age,cal,exp', ('gap', 'lvl', 'age', 'cal', 'exp'),
             'intercepts only')]

out = []
A = out.append
A('ВКЛАД ПРИЗНАКОВ ДВУХ МОДЕЛЕЙ РИСКА (основная панель, вся история)')
A('   %-46s %7s %7s %7s %7s' % ('спецификация', 'AUC сох', 'Брайер', 'AUC выв', 'Брайер'))
rows = []
base = {}
for tag, drop, nm in VARIANTS:
    Xr, yr = design('ret', drop)
    Xc, yc = design('col', drop)
    br, bc = fit(Xr, yr), fit(Xc, yc)
    pr = 1 / (1 + np.exp(-np.clip(Xr @ br, -30, 30)))
    pc = 1 / (1 + np.exp(-np.clip(Xc @ bc, -30, 30)))
    a_r, a_c = auc(pr, yr), auc(pc, yc)
    b_r, b_c = float(np.mean((pr - yr) ** 2)), float(np.mean((pc - yc) ** 2))
    A('   %-46s %7.3f %7.4f %7.3f %7.4f' % (nm, a_r, b_r, a_c, b_c))
    rows.append(dict(variant=nm, drop=tag, auc_ret=a_r, brier_ret=b_r,
                     auc_col=a_c, brier_col=b_c))
    if not drop:
        base = dict(auc_ret=a_r, auc_col=a_c)

A('')
A('ТО ЖЕ В ПРОГНОЗЕ: ВЕСЬ КОНВЕЙЕР ЗАНОВО С ОБНУЛЁННЫМ ПРИЗНАКОМ')
A('   MASE прогноза «уровень договора × двухчастный вес» и средний вес при h = 12')
A('   %-46s %7s %7s %7s %7s %9s' % ('спецификация', 'h=1', 'h=3', 'h=6', 'h=12',
                                    'π при h=12'))
ase = {}
for i, (tag, drop, nm) in enumerate(VARIANTS):
    env = dict(_os.environ)
    env['CLM_DROP'] = '' if not drop else ','.join(drop)
    env['CLM_ROOT'] = ROOT
    t = 'abl%d' % i
    subprocess.run([_sys.executable, '-I', _os.path.join(SRC, 'run_evaluation.py'),
                    t, ','.join(MAIN), 'group', '2023-01'],
                   env=env, capture_output=True)
    R = pd.read_csv(_os.path.join(RESULTS, 'res_%s.csv' % t))
    PI = pd.read_csv(_os.path.join(RESULTS, 'res_pi_%s.csv' % t))
    R['ase'] = np.abs(R.bu_w2 - R.act) / R.sc
    ase[i] = R.set_index(['h', 't']).ase
    vals = [float(R[R.h == h].ase.mean()) for h in HS]
    pi12 = float(PI[PI.h == 12].pi.mean())
    A('   %-46s %7.3f %7.3f %7.3f %7.3f %9.3f' % (nm, *vals, pi12))
    rows[i].update(dict(mase_h1=vals[0], mase_h3=vals[1], mase_h6=vals[2],
                        mase_h12=vals[3], pi_h12=pi12))
    for f in ('res_%s.csv' % t, 'res_pi_%s.csv' % t, 'res_coef_%s.csv' % t):
        p = _os.path.join(RESULTS, f)
        if _os.path.exists(p):
            _os.remove(p)

A('')
A('ПАРНАЯ РАЗНОСТЬ С ПОЛНОЙ СПЕЦИФИКАЦИЕЙ ПО НАЧАЛАМ ОТСЧЁТА (± стандартная ошибка)')
A('   положительное значение — хуже полной спецификации')
A('   %-46s %14s %14s %14s %14s' % ('спецификация', 'h=1', 'h=3', 'h=6', 'h=12'))
for i, (tag, drop, nm) in enumerate(VARIANTS):
    if not drop:
        continue
    cells, rec = [], {}
    for h in HS:
        d = (ase[i].loc[h] - ase[0].loc[h]).dropna()
        m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        cells.append('%+.3f ± %.3f' % (m, se))
        rec['d_h%d' % h], rec['se_h%d' % h] = m, se
    A('   %-46s %14s %14s %14s %14s' % (nm, *cells))
    rows[i].update(rec)

A('')
A('   наблюдаемая частота вывоза при h = 12 на той же панели: 0,242')
pd.DataFrame(rows).to_csv(_os.path.join(RESULTS, 'res_hazard_ablation.csv'), index=False)
txt = '\n'.join(out)
open(_os.path.join(RESULTS, 'hazard_ablation.txt'), 'w').write(txt + '\n')
print(txt)
