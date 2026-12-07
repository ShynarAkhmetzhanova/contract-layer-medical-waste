# -*- coding: utf-8 -*-
# Stationarity (ADF, KPSS), residual autocorrelation (Ljung-Box), Friedman aligned ranks
# with post-hoc comparisons, and Dolan-More performance profiles.
"""Статистический аппарат сравнения методов и диагностика рядов.

Содержит четыре расчёта:
  1. стационарность: ADF и KPSS на агрегате основной панели, на его первых
     разностях и по договорным рядам;
  2. автокорреляция остатков: Льюнг—Бокс при L = 6, 10 и 12 для рекомендуемой
     конфигурации и для наивного прогноза;
  3. выровненный ранговый тест Фридмана по началам отсчёта с апостериорными
     поправками Холма и Финнера относительно рекомендуемой конфигурации;
  4. профили производительности Долана—Море по всем парам «начало × горизонт».

Выход: results/stat_tests.txt, res_friedman.csv, res_profiles.csv,
res_stationarity.csv и figures/Figure_S2.png.
Запуск: python3 -I src/stat_tests.py
"""
import os as _os, sys as _sys
ROOT = _os.environ.get('CLM_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RESULTS = _os.path.join(ROOT, 'results')
DATA = _os.path.join(ROOT, 'data')
FIGURES = _os.path.join(ROOT, 'figures')
_os.makedirs(RESULTS, exist_ok=True)
_os.makedirs(FIGURES, exist_ok=True)


def _panel_path():
    pub = _os.path.join(DATA, 'panel.csv')
    return pub if _os.path.exists(pub) else _os.path.join(RESULTS, 'panel2.csv')


import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox

warnings.filterwarnings('ignore')
HS = [1, 3, 6, 12]
MAIN = ['Алматы', 'Тараз']
YM_FROM = 2023 * 12 + 1
out = []
A = out.append

METHODS = [('bu', 'Contract level, no weighting (recommended)'),
           ('naive', 'Naive'),
           ('ses', 'Simple exponential smoothing'),
           ('holt_damped', 'Damped-trend Holt'),
           ('theta', 'Theta method'),
           ('stl_ses', 'Decomposition and SES'),
           ('mean3', 'Three-month mean'),
           ('bu_w2', 'Contract level × two-part weight'),
           ('bu_w2r', 'Contract level × rescaled two-part weight')]
CONTROL = 'bu'

R = pd.read_csv(_os.path.join(RESULTS, 'res_grp2.csv'))
P = pd.read_csv(_panel_path())
P = P[P.city.isin(MAIN) & (P.ym >= YM_FROM)]
AGG = P.groupby('ym', as_index=False).kg.sum().sort_values('ym')
agg = AGG.kg.to_numpy(float)

# ----------------------------------------------------------------- 1. ADF/KPSS
A('1. СТАЦИОНАРНОСТЬ')
A('   ADF: нулевая гипотеза — единичный корень; KPSS: нулевая — стационарность')
A('   %-42s %8s %8s %8s %8s' % ('ряд', 'ADF', 'p(ADF)', 'KPSS', 'p(KPSS)'))
rows = []


def pair(name, x):
    ad = adfuller(x, autolag='AIC')
    ks = kpss(x, regression='c', nlags='auto')
    A('   %-42s %8.3f %8.3f %8.3f %8s'
      % (name, ad[0], ad[1], ks[0], ('%.3f' % ks[1]) if 0.01 < ks[1] < 0.1 else
         ('<0.01' if ks[1] <= 0.01 else '>0.10')))
    rows.append(dict(series=name, adf=ad[0], adf_p=ad[1], kpss=ks[0], kpss_p=ks[1],
                     n=len(x)))


pair('operator aggregate, main panel (46 months)', agg)
pair('the same, first differences', np.diff(agg))
for c in MAIN:
    s = P[P.city == c].groupby('ym').kg.sum().sort_index().to_numpy(float)
    pair('%s, monthly volume' % c, s)

# по договорным рядам
cnt = {'adf_rej': 0, 'kpss_rej': 0, 'n': 0}
for (k, c), g in P.groupby(['key', 'city']):
    s = g.sort_values('ym').kg.to_numpy(float)
    if len(s) < 24 or np.std(s) < 1e-9:
        continue
    try:
        ad = adfuller(s, autolag='AIC')
        ks = kpss(s, regression='c', nlags='auto')
    except Exception:
        continue
    cnt['n'] += 1
    cnt['adf_rej'] += int(ad[1] < 0.05)
    cnt['kpss_rej'] += int(ks[1] < 0.05)
A('   договорных рядов с историей не менее 24 месяцев: %d' % cnt['n'])
A('   из них ADF отвергает единичный корень при 5 %%: %d (%.0f %%)'
  % (cnt['adf_rej'], 100 * cnt['adf_rej'] / max(cnt['n'], 1)))
A('   из них KPSS отвергает стационарность при 5 %%: %d (%.0f %%)'
  % (cnt['kpss_rej'], 100 * cnt['kpss_rej'] / max(cnt['n'], 1)))
rows.append(dict(series='contract series, share ADF rejects unit root', adf=np.nan,
                 adf_p=np.nan, kpss=np.nan, kpss_p=np.nan, n=cnt['n']))
pd.DataFrame(rows).to_csv(_os.path.join(RESULTS, 'res_stationarity.csv'), index=False)

# ------------------------------------------------- 2. автокорреляция остатков
A('')
A('2. АВТОКОРРЕЛЯЦИЯ ОСТАТКОВ (Льюнг—Бокс, горизонт один месяц)')
A('   %-42s %8s %8s %8s' % ('ряд остатков', 'L = 6', 'L = 10', 'L = 12'))
lb_rows = []
for col, nm in (('bu', 'recommended configuration'), ('naive', 'naive benchmark'),
                ('ses', 'simple exponential smoothing')):
    g = R[R.h == 1].sort_values('t')
    e = (g[col] - g.act).to_numpy(float)
    lb = acorr_ljungbox(e, lags=[6, 10, 12], return_df=True)
    A('   %-42s %8s %8s %8s'
      % (nm, *['%.2f (p=%.2f)' % (lb.lb_stat.iloc[i], lb.lb_pvalue.iloc[i])
               for i in range(3)]))
    lb_rows.append(dict(series=nm, n=len(e),
                        **{('Q%d' % L): float(lb.lb_stat.iloc[i])
                           for i, L in enumerate((6, 10, 12))},
                        **{('p%d' % L): float(lb.lb_pvalue.iloc[i])
                           for i, L in enumerate((6, 10, 12))}))
pd.DataFrame(lb_rows).to_csv(_os.path.join(RESULTS, 'res_ljungbox.csv'), index=False)

# --------------------------------------------- 3. выровненный тест Фридмана
def aligned_ranks(E):
    """E: матрица (блоки × методы) ошибок. Возвращает выровненные ранги."""
    n, k = E.shape
    aligned = E - E.mean(axis=1, keepdims=True)
    flat = aligned.ravel()
    r = stats.rankdata(flat).reshape(n, k)
    return r


def friedman_aligned(E):
    n, k = E.shape
    r = aligned_ranks(E)
    Rj = r.sum(axis=0)
    Ri = r.sum(axis=1)
    num = (k - 1) * (np.sum(Rj ** 2) - (k * n ** 2 / 4.0) * (k * n + 1) ** 2)
    den = (k * n * (k * n + 1) * (2 * k * n + 1)) / 6.0 - np.sum(Ri ** 2) / float(k)
    T = num / den
    p = stats.chi2.sf(T, k - 1)
    return T, p, r.mean(axis=0)


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * ps[j])
        adj[j] = min(run, 1.0)
    return adj


def finner(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, 1 - (1 - ps[j]) ** (m / float(i + 1)))
        adj[j] = min(run, 1.0)
    return adj


A('')
A('3. ВЫРОВНЕННЫЙ РАНГОВЫЙ ТЕСТ ФРИДМАНА ПО НАЧАЛАМ ОТСЧЁТА')
fr_rows = []
cols = [c for c, _ in METHODS]
for h in HS:
    g = R[R.h == h].sort_values('t')
    E = np.column_stack([np.abs(g[c] - g.act) / g.sc for c in cols])
    n, k = E.shape
    T, p, rbar = friedman_aligned(E)
    A('   h = %-3d блоков %d, методов %d: T = %.2f, p = %.4f' % (h, n, k, T, p))
    # стандартная ошибка разности средних выровненных рангов
    # (Гарсия и Эррера, 2010): sqrt(k (n + 1) / 6)
    se = np.sqrt(k * (n + 1) / 6.0)
    ic = cols.index(CONTROL)
    zs, ps = [], []
    for j in range(k):
        if j == ic:
            zs.append(np.nan); ps.append(np.nan); continue
        z = (rbar[j] - rbar[ic]) / se
        zs.append(z); ps.append(2 * stats.norm.sf(abs(z)))
    raw = np.array([x for x in ps if not np.isnan(x)])
    hm, fn = holm(raw), finner(raw)
    A('      %-44s %7s %7s %8s %8s' % ('метод', 'ранг', 'z', 'Холм', 'Финнер'))
    t = 0
    for j, (c, nm) in enumerate(METHODS):
        if j == ic:
            A('      %-44s %7.2f %7s %8s %8s' % (nm + ' [control]', rbar[j], '—', '—', '—'))
            continue
        A('      %-44s %7.2f %7.2f %8.3f %8.3f' % (nm, rbar[j], zs[j], hm[t], fn[t]))
        fr_rows.append(dict(h=h, method=nm, mean_rank=rbar[j], z=zs[j],
                            p_holm=hm[t], p_finner=fn[t]))
        t += 1
    fr_rows.append(dict(h=h, method=dict(METHODS)[CONTROL] + ' [control]',
                        mean_rank=rbar[ic], z=np.nan, p_holm=np.nan, p_finner=np.nan))
    fr_rows.append(dict(h=h, method='FRIEDMAN ALIGNED RANKS', mean_rank=np.nan, z=T,
                        p_holm=p, p_finner=p))
pd.DataFrame(fr_rows).to_csv(_os.path.join(RESULTS, 'res_friedman.csv'), index=False)

# ------------------------------------------------- 4. профили Долана—Море
A('')
A('4. ПРОФИЛИ ПРОИЗВОДИТЕЛЬНОСТИ ДОЛАНА—МОРЕ')
A('   задача — пара «начало отсчёта × горизонт», мера — абсолютная ошибка')
prob = []
for h in HS:
    g = R[R.h == h].sort_values('t')
    E = np.column_stack([np.abs(g[c] - g.act) for c in cols])
    prob.append(E)
E = np.vstack(prob)
best = E.min(axis=1, keepdims=True)
ratio = E / np.maximum(best, 1e-9)
taus = np.linspace(1, 6, 400)
prof = {c: np.array([(ratio[:, j] <= tau).mean() for tau in taus])
        for j, c in enumerate(cols)}
A('   %-44s %7s %7s %7s %7s %8s' % ('метод', 'τ=1', 'τ=1.25', 'τ=1.5', 'τ=2',
                                    'площадь'))
pr_rows = []
for j, (c, nm) in enumerate(METHODS):
    vals = [prof[c][np.argmin(np.abs(taus - t))] for t in (1, 1.25, 1.5, 2)]
    area = float(np.trapezoid(prof[c], taus) / (taus[-1] - taus[0]))
    A('   %-44s %7.3f %7.3f %7.3f %7.3f %8.3f' % (nm, *vals, area))
    pr_rows.append(dict(method=nm, rho_1=vals[0], rho_125=vals[1], rho_15=vals[2],
                        rho_2=vals[3], area=area))
pd.DataFrame(pr_rows).to_csv(_os.path.join(RESULTS, 'res_profiles.csv'), index=False)

SHOW = ['bu', 'naive', 'ses', 'theta', 'bu_w2', 'bu_w2r']
STY = {'bu': ('#1b4f72', '-'), 'naive': ('#7f8c8d', '--'), 'ses': ('#117864', '-.'),
       'theta': ('#b9770e', ':'), 'bu_w2': ('#922b21', '-'),
       'bu_w2r': ('#6c3483', '--')}
fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=200)
for c in SHOW:
    col, ls = STY[c]
    ax.step(taus, prof[c], where='post', color=col, ls=ls, lw=1.6,
            label=dict(METHODS)[c])
ax.set_xlabel('τ, ratio to the best method on the same problem')
ax.set_ylabel('ρ(τ), share of problems')
ax.set_xlim(1, 6); ax.set_ylim(0, 1.02)
ax.legend(frameon=False, fontsize=7.5, loc='lower right')
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(_os.path.join(FIGURES, 'Figure_S2.png'), metadata={'Software': None})
plt.close(fig)
A('   рисунок записан: figures/Figure_S2.png')

txt = '\n'.join(out)
open(_os.path.join(RESULTS, 'stat_tests.txt'), 'w').write(txt + '\n')
print(txt)
