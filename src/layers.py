# -*- coding: utf-8 -*-
# Layers L1-L5: ADI-CV2 segmentation, minimum-variance combination with shrinkage, MinT reconciliation, conformal intervals, ablation and hyperparameter sensitivity (Tables S2-S5).
"""Слои L1–L5 на обновлённых данных: покомпонентный разбор, веса
комбинирования, интенсивности сжатия, покрытие конформных интервалов и
чувствительность к гиперпараметрам.

Панель та же, что в статье: Алматы и Тараз, с января 2023 по октябрь 2026,
группа как один оператор. Все величины считаются только по данным, доступным
до начала отсчёта.

Выход: out/layers.txt (таблицы S2–S5) и adicv.csv (плоскость ADI—CV² для S1).
Запуск: python3 -I src/layers.py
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
import sys, time, itertools
pass
import numpy as np, pandas as pd
import models as M

def _ym_from(s):
    y, m = s.split('-')
    return int(y) * 12 + int(m)
CITIES = (_os.environ.get('CLM_CITIES') or 'Алматы,Тараз').split(',')
YM_FROM = _ym_from(_os.environ.get('CLM_FROM') or '2023-01')

HS = [1, 3, 6, 12]
H = 12
L_NODE, L_AGG = 12, 15
NOMINAL = 0.80
EWIN = 24                     # сколько последних ошибок берётся на вес
ADI_CUT, CV2_CUT = 1.32, 0.49

POOL_A = ['ses', 'holt_damped', 'theta', 'stl_ses', 'mean3']          # гладкие/неустойчивые
POOL_B = ['croston', 'sba', 'tsb', 'adida', 'mean3']                  # переменные/комковатые
MODELS = ['ses', 'holt_damped', 'theta', 'stl_ses', 'mean3',
          'croston', 'sba', 'tsb', 'adida']
ALL10 = list(M.NODE_POOL.keys())                                      # пул статьи целиком

# ----------------------------------------------------------------- панель
P = pd.read_csv(_panel_path())
P = P[P.city.isin(CITIES) & (P.ym >= YM_FROM)].copy()
ym0 = int(P.ym.min())
P['t'] = P.ym - ym0 + 1
T = int(P.t.max())
keys = sorted(set(zip(P.key, P.city)))
kidx = {k: i for i, k in enumerate(keys)}
N = len(keys)
Y = np.zeros((N, T))
OBS = np.zeros((N, T), bool)
CITY = np.array([c for _, c in keys], dtype=object)
for k, c, t, kg in zip(P.key, P.city, P.t, P.kg):
    Y[kidx[(k, c)], int(t) - 1] += kg
    OBS[kidx[(k, c)], int(t) - 1] = True
print('панель: %d договоров, %d месяцев, города %s' % (N, T, ', '.join(CITIES)))


def scale_of(v, m):
    y = v[m]
    return max(float(np.mean(np.abs(np.diff(y)))), 1e-6) if len(y) > 1 else 1.0


AGG = np.where(OBS, Y, 0.0).sum(axis=0)
AGG_O = OBS.any(axis=0)
AGG_SC = scale_of(AGG, AGG_O)
CITY_SER = {}
for c in CITIES:
    m = CITY == c
    CITY_SER[c] = (np.where(OBS[m], Y[m], 0.0).sum(axis=0), OBS[m].any(axis=0))

# ------------------------------------------- ошибки моделей уровня договора
# F[m, i, t, h-1] — прогноз модели m на h месяцев вперёд, сделанный на месяце t
# по истории строго до t. Пересчёта по началам отсчёта не требуется.
t0 = time.time()
F = np.full((len(MODELS), N, T, H), np.nan)
for i in range(N):
    for t in range(6, T):
        hm = OBS[i, :t]
        if hm.sum() < 6:
            continue
        yv = Y[i, :t][hm]
        for mi, nm in enumerate(MODELS):
            try:
                F[mi, i, t] = M.NODE_POOL[nm](yv, H)
            except Exception:
                F[mi, i, t] = np.mean(yv[-3:])
    if i % 200 == 0:
        print('   прогнозы договоров %d/%d, %.0f с' % (i, N, time.time() - t0))
F10 = np.full((len(ALL10), N, T, H), np.nan)
for mi, nm in enumerate(ALL10):
    if nm in MODELS:
        F10[mi] = F[MODELS.index(nm)]
    else:
        for i in range(N):
            for t in range(6, T):
                hm = OBS[i, :t]
                if hm.sum() < 6:
                    continue
                F10[mi, i, t] = M.NODE_POOL[nm](Y[i, :t][hm], H)
print('прогнозы готовы, %.0f с' % (time.time() - t0))

# ошибка e[m, i, t, h-1] = прогноз − факт, если целевой месяц наблюдается
E = np.full_like(F, np.nan)
for h in range(1, H + 1):
    tt = np.arange(T) + h - 1
    ok = tt < T
    idx = tt[ok]
    act = np.where(OBS[:, idx], Y[:, idx], np.nan)
    E[:, :, ok, h - 1] = F[:, :, ok, h - 1] - act[None, :, :]


def adi_cv2(yv):
    """ADI и CV² по наблюдённой истории договора."""
    nz = np.flatnonzero(yv > 0)
    if len(nz) < 2:
        return 12.0, 1.0
    adi = float(np.mean(np.diff(nz)))
    v = yv[nz]
    cv2 = float((v.std(ddof=0) / v.mean()) ** 2) if v.mean() > 0 else 1.0
    return adi, cv2


def klass(adi, cv2, a_cut=ADI_CUT, c_cut=CV2_CUT):
    if adi < a_cut:
        return 'smooth' if cv2 < c_cut else 'erratic'
    return 'intermittent' if cv2 < c_cut else 'lumpy'


def shrink_cov(Ex):
    """Ковариация ошибок со сжатием к диагонали по Шеферу—Штриммеру.
    Ex — матрица (наблюдения × модели). Возвращает (Σ, λ)."""
    n, p = Ex.shape
    Xc = Ex - Ex.mean(axis=0)
    S = Xc.T @ Xc / max(n - 1, 1)
    d = np.diag(np.diag(S))
    # λ по формуле для целевой матрицы «нулевые ковариации»
    W = np.einsum('ti,tj->tij', Xc, Xc)
    Wbar = W.mean(axis=0)
    varW = ((W - Wbar) ** 2).sum(axis=0) * n / max((n - 1) ** 3, 1)
    off = ~np.eye(p, dtype=bool)
    denom = (S[off] ** 2).sum()
    lam = float(np.clip(varW[off].sum() / denom, 0.0, 1.0)) if denom > 1e-12 else 1.0
    return (1 - lam) * S + lam * d, lam


def mv_weights(Ex, js=True):
    """Веса минимальной дисперсии при сумме, равной единице, затем сжатие
    к равным весам с интенсивностью Джеймса—Стейна. Возвращает (w, λ, δ)."""
    n, p = Ex.shape
    Sg, lam = shrink_cov(Ex)
    Sg = Sg + 1e-8 * np.eye(p) * max(np.trace(Sg) / p, 1.0)
    one = np.ones(p)
    try:
        inv1 = np.linalg.solve(Sg, one)
    except np.linalg.LinAlgError:
        return one / p, lam, 1.0
    w = inv1 / one.dot(inv1)
    weq = one / p
    if not js:
        return w, lam, 0.0
    d = w - weq
    quad = float(d @ Sg @ d)
    delta = 1.0 if quad <= 1e-12 else float(np.clip((p - 1) / (max(n, 1) * quad), 0.0, 1.0))
    return delta * weq + (1 - delta) * w, lam, delta


def mint_weights(Eagg):
    """MinT для трёхузловой иерархии (оператор = сумма двух городов).
    Eagg — ошибки базовых прогнозов (наблюдения × 3). Возвращает матрицу G."""
    Sg, _ = shrink_cov(Eagg)
    Sg = Sg + 1e-6 * np.eye(3) * max(np.trace(Sg) / 3, 1.0)
    S = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    Wi = np.linalg.inv(Sg)
    return np.linalg.inv(S.T @ Wi @ S) @ S.T @ Wi, S


# ----------------------------------------------------- прогон по началам отсчёта
def run(a_cut=ADI_CUT, c_cut=CV2_CUT, js=True, l_node=L_NODE, ewin=EWIN,
        collect=False):
    """Возвращает MASE по горизонтам для пяти конфигураций; при collect=True
    собирает веса, интенсивности и конформные интервалы."""
    acc = {k: {h: [] for h in HS} for k in ('A0', 'A1', 'A2', 'A3', 'A4')}
    wlog, dlog, conf = [], [], []
    nonconf = {h: [] for h in HS}
    for T0 in range(L_AGG, T):
        if AGG_O[:T0].sum() < L_AGG:
            continue
        # состав и запасной прогноз — в точности как в run_evaluation.py:
        # договор участвует, если присутствует в учёте в месяце начала отсчёта,
        # а при истории короче l_node месяцев берётся среднее трёх последних
        elig = [i for i in range(N) if OBS[i, T0 - 1] and OBS[i, :T0].any()]
        if not elig:
            continue
        f0 = np.zeros(H)      # равновзвешенный пул всех десяти моделей
        f1 = np.zeros(H)      # сегментация, равные веса внутри класса
        f2 = np.zeros(H)      # сегментация + минимальная дисперсия
        f3 = np.zeros(H)      # то же + сжатие Джеймса—Стейна
        fcity = {c: np.zeros(H) for c in CITIES}
        for i in elig:
            hm = OBS[i, :T0]
            yv = Y[i, :T0][hm]
            if hm.sum() < l_node or not np.isfinite(F10[0, i, T0, 0]):
                fb = np.full(H, float(np.mean(yv[-3:])))
                f0 += fb; f1 += fb; f2 += fb; f3 += fb
                fcity[CITY[i]] += fb
                continue
            adi, cv2 = adi_cv2(yv)
            kl = klass(adi, cv2, a_cut, c_cut)
            pool = POOL_A if kl in ('smooth', 'erratic') else POOL_B
            pidx = [MODELS.index(m) for m in pool]
            f0 += np.nanmean(F10[:, i, T0, :], axis=0)
            f1 += np.nanmean(F[pidx, i, T0, :], axis=0)
            for h in HS:
                pass
            # веса по ошибкам, завершившимся до начала отсчёта (на горизонте 1)
            ok = np.isfinite(E[pidx][:, i, :, 0])
            tt = np.arange(T)
            sel = np.flatnonzero(ok.all(axis=0) & (tt + 1 < T0))
            sel = sel[-ewin:]
            if len(sel) >= 6:
                Ex = E[pidx][:, i, :, 0][:, sel].T
                w2, lam, _ = mv_weights(Ex, js=False)
                w3, lam3, delta = mv_weights(Ex, js=True)
                if collect:
                    wlog.append(dict(origin=T0, contract=i, klass=kl, n=len(sel),
                                     **{m: float(w) for m, w in zip(pool, w3)}))
                    dlog.append((T0, i, kl, lam3, delta))
            else:
                w2 = w3 = np.ones(len(pool)) / len(pool)
            Fi = F[pidx, i, T0, :]
            f2 += np.nansum(w2[:, None] * Fi, axis=0)
            f3 += np.nansum(w3[:, None] * Fi, axis=0)
            fcity[CITY[i]] += np.nansum(w3[:, None] * Fi, axis=0)
        # прямые прогнозы города и оператора для согласования
        base = {}
        for nm, (v, o) in [('ГРУППА', (AGG, AGG_O))] + \
                          [(c, CITY_SER[c]) for c in CITIES]:
            hist = v[:T0][o[:T0]]
            base[nm] = np.mean([M.AGG_POOL[m](hist, H) for m in M.AGG_POOL], axis=0) \
                if len(hist) >= L_AGG else np.full(H, np.nan)
        for h in HS:
            t = T0 + h - 1
            if t >= T or not AGG_O[t]:
                continue
            act = AGG[t]
            acc['A0'][h].append(abs(f0[h - 1] - act) / AGG_SC)
            acc['A1'][h].append(abs(f1[h - 1] - act) / AGG_SC)
            acc['A2'][h].append(abs(f2[h - 1] - act) / AGG_SC)
            acc['A3'][h].append(abs(f3[h - 1] - act) / AGG_SC)
            # согласование: базовые прогнозы — прямые для трёх узлов,
            # ошибки для W берутся по завершившимся оценкам
            hist_e = []
            for tp in range(L_AGG, T0):
                tq = tp + h - 1
                if tq >= T0 or not AGG_O[tq]:
                    continue
                row = []
                for nm, (v, o) in [('ГРУППА', (AGG, AGG_O))] + \
                                  [(c, CITY_SER[c]) for c in CITIES]:
                    hh = v[:tp][o[:tp]]
                    if len(hh) < L_AGG:
                        row = []
                        break
                    fv = np.mean([M.AGG_POOL[m](hh, H) for m in M.AGG_POOL], axis=0)
                    row.append(fv[h - 1] - v[tq])
                if len(row) == 3:
                    hist_e.append(row)
            if len(hist_e) >= 6 and np.isfinite(base['ГРУППА'][h - 1]):
                G, S = mint_weights(np.array(hist_e))
                yb = np.array([base['ГРУППА'][h - 1]] +
                              [base[c][h - 1] for c in CITIES])
                rec = S @ (G @ yb)
                acc['A4'][h].append(abs(rec[0] - act) / AGG_SC)
            else:
                acc['A4'][h].append(abs(f3[h - 1] - act) / AGG_SC)
            if collect:
                # конформный интервал по невязкам завершившихся оценок
                s = np.array(nonconf[h])
                if len(s) >= 5:
                    qq = float(np.quantile(s, min(NOMINAL * (1 + 1 / len(s)), 1.0)))
                    lo, hi = f0[h - 1] - qq * AGG_SC, f0[h - 1] + qq * AGG_SC
                    conf.append((h, T0, len(s), int(lo <= act <= hi),
                                 (hi - lo) / AGG_SC))
                nonconf[h].append(abs(f0[h - 1] - act) / AGG_SC)
    out = {k: {h: (float(np.mean(v[h])) if v[h] else np.nan) for h in HS}
           for k, v in acc.items()}
    if collect:
        rr = [(k, h, j, x) for k, d in acc.items() for h in HS
              for j, x in enumerate(d[h])]
        pd.DataFrame(rr, columns=['cfg', 'h', 'j', 'ase']).to_csv(
            _os.path.join(RESULTS, 'res_layers.csv'), index=False)
    return (out, pd.DataFrame(wlog), dlog, conf) if collect else out


print()
res, Wl, Dl, Cf = run(collect=True)
lines = []
A = lines.append
A('ТАБЛИЦА S2. ПОКОМПОНЕНТНЫЙ РАЗБОР СЛОЁВ (MASE, агрегат Алматы и Тараза)')
NAMES = [('A0', 'равновзвешенный пул десяти моделей, сборка снизу вверх'),
         ('A1', '+ сегментация ADI—CV², равные веса внутри класса'),
         ('A2', '+ комбинирование минимальной дисперсии (сжатие Шефера—Штриммера)'),
         ('A3', '+ сжатие весов к равным (Джеймс—Стейн)'),
         ('A4', '+ согласование MinT (оператор и два города)')]
A('   %-62s %7s %7s %7s %7s' % ('конфигурация', 'h=1', 'h=3', 'h=6', 'h=12'))
for k, nm in NAMES:
    A('   %-62s %7.3f %7.3f %7.3f %7.3f' % (nm, *[res[k][h] for h in HS]))

A('')
A('ТАБЛИЦА S4. ВЕСА КОМБИНИРОВАНИЯ И ИНТЕНСИВНОСТИ СЖАТИЯ')
if len(Wl):
    A('   средний вес модели в пуле (по %d оценкам договор-начало):' % len(Wl))
    for m in MODELS:
        if m in Wl.columns:
            v = Wl[m].dropna()
            if len(v):
                A('      %-12s n=%6d  медиана %6.3f  размах [%6.3f; %6.3f]'
                  % (m, len(v), v.median(), v.min(), v.max()))
    lam = np.array([d[3] for d in Dl]); dl = np.array([d[4] for d in Dl])
    A('   интенсивность сжатия ковариации λ: медиана %.3f, размах [%.3f; %.3f]'
      % (np.median(lam), lam.min(), lam.max()))
    A('   интенсивность сжатия весов δ:      медиана %.3f, размах [%.3f; %.3f]'
      % (np.median(dl), dl.min(), dl.max()))
    A('   доля оценок, где δ = 1 (веса стянуты к равным полностью): %.1f %%'
      % (100 * np.mean(dl >= 0.999)))

A('')
A('ТАБЛИЦА S5. ПОКРЫТИЕ КОНФОРМНЫХ ИНТЕРВАЛОВ (номинальное %.2f)' % NOMINAL)
CF = pd.DataFrame(Cf, columns=['h', 'origin', 'n_cal', 'hit', 'width'])
CF.to_csv(_os.path.join(RESULTS, 'res_s5.csv'), index=False)
Wl.to_csv(_os.path.join(RESULTS, 'res_s4_weights.csv'), index=False)
pd.DataFrame(Dl, columns=['origin', 'contract', 'klass', 'lam', 'delta']).to_csv(
    _os.path.join(RESULTS, 'res_s4_shrink.csv'), index=False)
A('   %3s %10s %12s %12s %12s' % ('h', 'оценок', 'калибр. точек', 'покрытие', 'ширина/масштаб'))
for h in HS:
    g = CF[CF.h == h]
    if len(g):
        A('   %3d %10d %12s %12.3f %12.2f'
          % (h, len(g), '%d–%d' % (g.n_cal.min(), g.n_cal.max()),
             g.hit.mean(), g.width.mean()))

A('')
A('ТАБЛИЦА S3. ЧУВСТВИТЕЛЬНОСТЬ К ГИПЕРПАРАМЕТРАМ (MASE конфигурации A3)')
A('   %-46s %7s %7s %7s %7s' % ('вариант', 'h=1', 'h=3', 'h=6', 'h=12'))
variants = [('базовый: ADI 1,32 / CV² 0,49 / δ Джеймса—Стейна / 12 мес / 24 ошибки',
             dict())]
for a in (1.0, 1.6):
    variants.append(('порог ADI = %.2f' % a, dict(a_cut=a)))
for c in (0.30, 0.70):
    variants.append(('порог CV² = %.2f' % c, dict(c_cut=c)))
variants.append(('без сжатия весов к равным', dict(js=False)))
for ln in (9, 15):
    variants.append(('минимальное обучающее окно %d мес' % ln, dict(l_node=ln)))
for ew in (12, 36):
    variants.append(('окно ошибок для весов %d мес' % ew, dict(ewin=ew)))
s3 = []
for nm, kw in variants:
    r = res if not kw else run(**kw)
    A('   %-46s %7.3f %7.3f %7.3f %7.3f' % (nm, *[r['A3'][h] for h in HS]))
    s3.append([nm] + [r['A3'][h] for h in HS])
pd.DataFrame(s3, columns=['variant', 'h1', 'h3', 'h6', 'h12']).to_csv(
    _os.path.join(RESULTS, 'res_s3.csv'), index=False)
pd.DataFrame([[k] + [res[k][h] for h in HS] for k, _ in NAMES],
             columns=['cfg', 'h1', 'h3', 'h6', 'h12']).to_csv(
    _os.path.join(RESULTS, 'res_s2.csv'), index=False)

# ----------------------------------------------- плоскость ADI—CV² для рисунка S1
rows = []
for i in range(N):
    hm = OBS[i]
    yv = Y[i][hm]
    if hm.sum() < L_NODE:
        continue
    adi, cv2 = adi_cv2(yv)
    rows.append((i, CITY[i], hm.sum(), adi, cv2, klass(adi, cv2),
                 float(yv.mean()), float((yv > 0).mean())))
AD = pd.DataFrame(rows, columns=['i', 'city', 'months', 'adi', 'cv2', 'klass',
                                 'mean_kg', 'share_nonzero'])
AD.to_csv(_os.path.join(RESULTS, 'adicv.csv'), index=False)
A('')
A('РИСУНОК S1. ПЛОСКОСТЬ ADI—CV²: %d договоров с историей не менее %d месяцев'
  % (len(AD), L_NODE))
for k, g in AD.groupby('klass'):
    A('   %-13s %4d договоров (%4.1f %%), средний объём %8.0f кг/мес'
      % (k, len(g), 100 * len(g) / len(AD), g.mean_kg.mean()))

txt = '\n'.join(lines)
open(_os.path.join(RESULTS, 'layers.txt'), 'w').write(txt + '\n')
print(txt)
print('\nготово за %.0f с' % (time.time() - t0))
