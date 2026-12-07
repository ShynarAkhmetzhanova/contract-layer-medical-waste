# -*- coding: utf-8 -*-
# Main rolling-origin evaluation: contract-level pool, the two-part contract layer S*q, every weight variant, bottom-up aggregation and the aggregate benchmarks.
"""Пересчёт на обновлённых данных 2022–2026 в двух вариантах периметра.

Вариант «без деления»: все три ТОО считаются одним оператором, агрегат — сумма
по выбранным городам. Передача договора между ТОО внутри группы на агрегате
не видна вовсе.

Вариант «с делением»: каждое ТОО — отдельный оператор со своим агрегатом;
договоры, перешедшие из ЭКО в Аклер или AGhelp, выглядят как прекращение у
одного оператора и появление у другого.

Методы те же, что в статье: наивный прогноз и экспоненциальное сглаживание на
агрегате; сборка снизу вверх из равновзвешенного пула десяти моделей уровня
договора без веса, с двухчастным весом S·q, с составным весом и только с
удержанием. Ошибка — средняя абсолютная масштабированная.

Запуск: python3 -I src/run_evaluation.py <ярлык> <город,город,...> <group|firm> [первый месяц ГГГГ-ММ]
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
import sys, time
pass
import numpy as np, pandas as pd
import models as M

TAG = sys.argv[1]
CITIES = sys.argv[2].split(',')
MODE = sys.argv[3]
YM_FROM = YM_TO = None
if len(sys.argv) > 4 and sys.argv[4] != '-':
    y, m = sys.argv[4].split('-')
    YM_FROM = int(y) * 12 + int(m)
if len(sys.argv) > 5:
    y, m = sys.argv[5].split('-')
    YM_TO = int(y) * 12 + int(m)

HS = [1, 3, 6, 12]
H = 12
L_NODE, L_AGG = 12, 15

P = pd.read_csv(_panel_path())
P = P[P.city.isin(CITIES)].copy()
if YM_FROM:
    P = P[P.ym >= YM_FROM]
if YM_TO:
    P = P[P.ym <= YM_TO]
ym0, ym1 = int(P.ym.min()), int(P.ym.max())
P['t'] = P.ym - ym0 + 1
T = int(P.t.max())
# ключ договора различается по городу: одно учреждение может обслуживаться в двух
keys = sorted(set(zip(P.key, P.city)))
kidx = {k: i for i, k in enumerate(keys)}
N = len(keys)

Y = np.zeros((N, T))
OBS = np.zeros((N, T), bool)
FIRMT = np.empty((N, T), dtype=object)   # ТОО договора в каждом месяце
FIRMT[:] = ''
CITY = np.array([c for _, c in keys], dtype=object)
for k, c, t, kg, fm in zip(P.key, P.city, P.t, P.kg, P.firm):
    i = kidx[(k, c)]
    Y[i, int(t) - 1] += kg
    OBS[i, int(t) - 1] = True
    if isinstance(fm, str) and fm:
        FIRMT[i, int(t) - 1] = fm
# месяцы без отметки ТОО заполняются ближайшей предыдущей, затем ближайшей следующей
for i in range(N):
    last = ''
    for t in range(T):
        if FIRMT[i, t]:
            last = FIRMT[i, t]
        elif OBS[i, t]:
            FIRMT[i, t] = last
    nxt = ''
    for t in range(T - 1, -1, -1):
        if FIRMT[i, t]:
            nxt = FIRMT[i, t]
        elif OBS[i, t]:
            FIRMT[i, t] = nxt

print('%s: месяцев %d (%d-%02d … %d-%02d), договоров %d, городов %d'
      % (TAG, T, (ym0 - 1) // 12, (ym0 - 1) % 12 + 1, (ym1 - 1) // 12, (ym1 - 1) % 12 + 1,
         N, len(set(CITY))))


def scale(v, m):
    y = v[m]
    return max(float(np.mean(np.abs(np.diff(y)))), 1e-6) if len(y) > 1 else 1.0


node_scale = np.array([scale(Y[i], OBS[i]) for i in range(N)])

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


# ---------------------------------------------------------------- хазарды
def gap_level(i, t):
    v, o = Y[i, :t], OBS[i, :t]
    nz = np.flatnonzero((v > 0) & o)
    g = 12 if len(nz) == 0 else min(12, t - 1 - nz[-1])
    w = o[max(0, t - 3):t]
    return g, (float(np.mean(v[max(0, t - 3):t][w])) if w.any() else 0.0)


# Абляция признаков моделей риска: переменная окружения CLM_DROP перечисляет
# признаки, которые обнуляются в матрице плана (gap, lvl, age, cal, exp).
DROP = {s.strip() for s in _os.environ.get('CLM_DROP', '').split(',') if s.strip()}
COLS = {'ret': ['const', 'gap', 'lvl', 'age', 'cal'],
        'col': ['const', 'gap', 'lvl', 'exp']}


def _drop(row, kind):
    if not DROP:
        return row
    return [0.0 if (c in DROP) else v for v, c in zip(row, COLS[kind])]


def design(t_end, kind, t_from=6):
    X, y = [], []
    obs = OBS[:, :t_end]
    for i in range(N):
        pres = np.flatnonzero(obs[i])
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
                X.append(_drop([1.0, g, np.log1p(lvl), np.log1p(t - first),
                                (t - 1) / 12.0], 'ret'))
                y.append(lab)
        else:
            for t in range(max(first + 1, t_from), min(last + 1, t_end)):
                if not obs[i, t]:
                    continue
                g, lvl = gap_level(i, t)
                X.append(_drop([1.0, g, np.log1p(lvl), expired(i, t)], 'col'))
                y.append(1.0 if Y[i, t] > 0 else 0.0)
    return np.array(X), np.array(y, float)


def fit(X, y, ridge=1e-4, iters=50):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = np.clip(p * (1 - p), 1e-6, None)
        z = X @ b + (y - p) / W
        A = X.T @ (X * W[:, None]) + ridge * np.eye(X.shape[1])
        nb = np.linalg.solve(A, X.T @ (W * z))
        if np.max(np.abs(nb - b)) < 1e-9:
            return nb
        b = nb
    return b


def sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


# ---------------------------------------------------------------- агрегаты
if MODE == 'group':
    MEMB = {'ГРУППА': np.ones((N, T), bool)}
else:
    firms = sorted({f for f in FIRMT.ravel() if f})
    MEMB = {f: (FIRMT == f) for f in firms}
SER = {}
for u, mt in MEMB.items():
    v = np.where(OBS & mt, Y, 0.0).sum(axis=0)
    o = (OBS & mt).any(axis=0)
    SER[u] = (v, o)

t0 = time.time()
rows = []
pirows = []
coefs = []
CAL = {h: [0.0, 0.0] for h in HS}   # накопленные y и pi по ЗАВЕРШЁННЫМ оценкам
for T0 in range(L_AGG, T):
    Xr, yr = design(T0, 'ret')
    Xc, yc = design(T0, 'col')
    if len(yr) < 50 or len(yc) < 50:
        continue
    br, bc = fit(Xr, yr), fit(Xc, yc)
    coefs.append([T0] + list(br) + list(bc))

    # коэффициент перекалибровки веса: отношение наблюдённой частоты к средней
    # предсказанной, посчитанное ТОЛЬКО по оценкам, завершившимся до T0
    ratio = {}
    for h in HS:
        sy, sp = CAL[h]
        ratio[h] = (sy / sp) if sp > 50 else 1.0

    # прогнозы уровня договора и веса
    pool = np.full((N, H), np.nan)
    size = np.full(N, np.nan)        # средний размер ненулевого вывоза
    naive_f = np.full((N, H), np.nan)
    W2 = np.full((N, H), np.nan)     # двухчастный, разрыв продвигается детерминированно
    WC = np.full((N, H), np.nan)     # составной
    WS = np.full((N, H), np.nan)     # только удержание
    WM = np.full((N, H), np.nan)     # двухчастный, разрыв продвигается методом Монте-Карло
    WF = np.full((N, H), np.nan)     # двухчастный, разрыв заморожен на значении начала отсчёта
    ORA = np.zeros((N, H))           # оракул: фактический индикатор вывоза в целевом месяце
    for i in range(N):
        for h in range(1, H + 1):
            tt = T0 + h - 1
            if tt < T and OBS[i, tt] and Y[i, tt] > 0:
                ORA[i, h - 1] = 1.0
    rng = np.random.default_rng(20261120 + T0)
    for i in range(N):
        if not OBS[i, T0 - 1]:
            continue
        hm = OBS[i, :T0]
        yv = Y[i, :T0][hm]
        if len(yv) == 0:
            continue
        if hm.sum() >= L_NODE:
            f = np.mean([fn(yv, H) for fn in M.NODE_POOL.values()], axis=0)
        else:
            f = np.full(H, float(np.mean(yv[-3:])))
        pool[i] = f
        nzv = yv[yv > 0]
        size[i] = float(nzv[-12:].mean()) if len(nzv) else 0.0
        naive_f[i] = yv[-1]
        g, lvl = gap_level(i, T0)
        pres = np.flatnonzero(OBS[i, :T0])
        age = T0 - pres[0]
        Sc, gg, comp = 1.0, g, 1.0
        for h in range(1, H + 1):
            t = T0 + h - 1
            Sc *= sig(br @ np.array(_drop([1.0, gg, np.log1p(lvl), np.log1p(age + h),
                                           (t - 1) / 12.0], 'ret')))
            q = sig(bc @ np.array(_drop([1.0, gg, np.log1p(lvl),
                                         expired(i, t, T0 - 1)], 'col')))
            comp *= q
            W2[i, h - 1], WC[i, h - 1], WS[i, h - 1] = Sc * q, comp, Sc
            qf = sig(bc @ np.array(_drop([1.0, g, np.log1p(lvl),
                                          expired(i, t, T0 - 1)], 'col')))
            WF[i, h - 1] = Sc * qf
            gg = min(gg + (1 - q), 12)
        # то же, но разрыв с последнего вывоза моделируется как случайный процесс
        NP = 200
        gv = np.full(NP, float(g))
        Sm, lv = 1.0, np.log1p(lvl)
        for h in range(1, H + 1):
            tt = T0 + h - 1
            Sm *= sig(br @ np.array([1.0, g, lv, np.log1p(age + h), (tt - 1) / 12.0]))
            qv = sig(bc[0] + bc[1] * gv + bc[2] * lv + bc[3] * expired(i, tt, T0 - 1))
            WM[i, h - 1] = Sm * qv.mean()
            gv = np.minimum(gv + (rng.random(NP) > qv), 12)

    for i in range(N):
        if not OBS[i, T0 - 1] or not np.isfinite(W2[i, 0]):
            continue
        for h in HS:
            t = T0 + h - 1
            if t >= T:
                continue
            pirows.append((i, T0, h, 1.0 if (OBS[i, t] and Y[i, t] > 0) else 0.0,
                           WS[i, h - 1], W2[i, h - 1], WC[i, h - 1], WM[i, h - 1],
                           WF[i, h - 1]))

    for u, mt in MEMB.items():
        v, o = SER[u]
        m = mt[:, T0 - 1]          # состав оператора на момент начала отсчёта
        if o[:T0].sum() < L_AGG:
            continue
        sc = scale(v, o)
        hist = v[:T0][o[:T0]]
        agg_f = {nm: fn(hist, H) for nm, fn in M.AGG_POOL.items()}
        for h in HS:
            t = T0 + h - 1
            if t >= T or not o[t]:
                continue
            ok = m & np.isfinite(pool[:, h - 1]) & np.isfinite(W2[:, h - 1])
            rows.append(dict(
                unit=u, t=T0, h=h, act=v[t], sc=sc, n=int(ok.sum()),
                bu=float(np.nansum(pool[ok, h - 1])),
                bu_w2=float(np.nansum(pool[ok, h - 1] * W2[ok, h - 1])),
                bu_wc=float(np.nansum(pool[ok, h - 1] * WC[ok, h - 1])),
                bu_ws=float(np.nansum(pool[ok, h - 1] * WS[ok, h - 1])),
                bu_mc=float(np.nansum(pool[ok, h - 1] * WM[ok, h - 1])),
                bu_w2f=float(np.nansum(pool[ok, h - 1] * WF[ok, h - 1])),
                bu_sz_w2f=float(np.nansum(size[ok] * WF[ok, h - 1])),
                bu_sz_w2=float(np.nansum(size[ok] * W2[ok, h - 1])),
                bu_w2r=float(np.nansum(pool[ok, h - 1] * np.clip(W2[ok, h - 1] * ratio[h], 0, 1))),
                bu_sz_w2r=float(np.nansum(size[ok] * np.clip(W2[ok, h - 1] * ratio[h], 0, 1))),
                bu_or=float(np.nansum(pool[ok, h - 1] * ORA[ok, h - 1])),
                bu_sz_or=float(np.nansum(size[ok] * ORA[ok, h - 1])),
                bu_sz=float(np.nansum(size[ok])),
                **{nm: float(f[h - 1]) for nm, f in agg_f.items()}))
    for i in range(N):
        if not OBS[i, T0 - 1] or not np.isfinite(W2[i, 0]):
            continue
        for h in HS:
            tt = T0 + h - 1
            if tt < T:
                CAL[h][0] += 1.0 if (OBS[i, tt] and Y[i, tt] > 0) else 0.0
                CAL[h][1] += W2[i, h - 1]

    if (T0 - L_AGG) % 6 == 0:
        print('   начало %d/%d, %.0f с' % (T0, T - 1, time.time() - t0))

R = pd.DataFrame(rows)
R.to_csv(_os.path.join(RESULTS, 'res_%s.csv') % TAG, index=False)
CO = pd.DataFrame(coefs, columns=['t', 'r0', 'r_gap', 'r_lvl', 'r_age', 'r_cal',
                                  'c0', 'c_gap', 'c_lvl', 'c_exp'])
CO.to_csv(_os.path.join(RESULTS, 'res_coef_%s.csv') % TAG, index=False)
print()
print('УСТОЙЧИВОСТЬ КОЭФФИЦИЕНТОВ ПО %d НАЧАЛАМ ОТСЧЁТА' % len(CO))
for c in CO.columns[1:]:
    print('    %-8s медиана %8.3f, размах [%8.3f; %8.3f]'
          % (c, CO[c].median(), CO[c].min(), CO[c].max()))

PI = pd.DataFrame(pirows, columns=['i', 't', 'h', 'y', 'S', 'pi', 'pi_comp', 'pi_mc', 'pi_fg'])
PI.to_csv(_os.path.join(RESULTS, 'res_pi_%s.csv') % TAG, index=False)
print()
print('КАЛИБРОВКА ВЕСА, %d оценок договор-начало-горизонт' % len(PI))
print('    %3s %9s %9s %9s %9s %9s %9s' % ('h', 'оценок', 'наблюд.', 'составной',
                                           'двухчастн', 'удержание', 'Брайер 2ч'))
for h in HS:
    g = PI[PI.h == h]
    if not len(g):
        continue
    print('    %3d %8d %8.3f %9.3f %9.3f %9.3f %9.3f %9.3f'
          % (h, len(g), g.y.mean(), g.pi_comp.mean(), g.pi.mean(), g.pi_mc.mean(),
             g.pi_fg.mean(), g.S.mean()))

NAMES = [('naive', 'наивный'), ('ses', 'экспон. сглаживание'), ('theta', 'Theta'),
         ('bu', 'по договорам, без веса'), ('bu_ws', 'по договорам × удержание'),
         ('bu_wc', 'по договорам × составной вес'),
         ('bu_w2', 'по договорам × двухчастный вес'),
         ('bu_mc', 'по договорам × двухчастный, МК'),
         ('bu_sz', 'средний размер вывоза, без веса'),
         ('bu_sz_w2', 'средний размер × двухчастный вес'),
         ('bu_w2f', 'пул × вес с фикс. разрывом'),
         ('bu_sz_w2f', 'средний размер × вес с фикс. разрывом'),
         ('bu_w2r', 'пул × перекалиброванный вес'),
         ('bu_sz_w2r', 'средний размер × перекалиброванный вес'),
         ('bu_or', 'пул × фактический вывоз (оракул)'),
         ('bu_sz_or', 'средний размер × фактический вывоз (оракул)')]
print()
for u in R.unit.unique():
    g0 = R[R.unit == u]
    v, o = SER[u]
    print('--- %s --- (%d т за наблюдаемый период, %d начал отсчёта)'
          % (u, v[o].sum() / 1000, g0.t.nunique()))
    print('    %-32s %7s %7s %7s %7s' % ('метод', 'h=1', 'h=3', 'h=6', 'h=12'))
    for col, nm in NAMES:
        vals = []
        for h in HS:
            g = g0[g0.h == h]
            vals.append(np.mean(np.abs(g[col] - g.act) / g.sc) if len(g) else np.nan)
        print('    %-32s %7.3f %7.3f %7.3f %7.3f' % (nm, *vals))
    g12 = g0[g0.h == 12]
    if len(g12):
        lvl = v[o].mean()
        print('    смещение при h=12, кг/мес: ' + ', '.join(
            '%s %+.0f (%+.1f%%)' % (nm, (g12[col] - g12.act).mean(),
                                    100 * (g12[col] - g12.act).mean() / lvl)
            for col, nm in (('naive', 'наивный'), ('bu', 'без веса'),
                            ('bu_w2', 'двухчастный'))))
    print('    начал отсчёта по горизонтам: ' +
          ', '.join('h=%d: %d' % (h, (g0.h == h).sum()) for h in HS))
print('готово за %.0f с' % (time.time() - t0))
