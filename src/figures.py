# -*- coding: utf-8 -*-
# Figures 1 to 3 of the manuscript and Figure S1, in English or Russian.
"""Рисунки статьи и рисунок S1 (данные 2022–2026).

Язык подписей задаётся аргументом: en или ru.
Запуск: python3 -I src/figures.py en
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
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

LANG = sys.argv[1] if len(sys.argv) > 1 else 'en'
# английские рисунки кладутся в figures/, перевод подписей — в figures/<язык>/
OUT = (FIGURES if LANG == 'en' else _os.path.join(FIGURES, LANG)) + _os.sep
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
                     'font.size': 9, 'axes.linewidth': 0.7})

TXT = {
 'en': dict(
   panel='Contract-month panel',
   panel_b='1,998 service contracts  ·  twelve cities  ·  58 months\nmain evaluation panel: Almaty and Taraz, 695 contracts over 46 months',
   layer='Contract layer, two parts',
   layer_b='S(i,h): discrete-time retention,\ncontract present in the register,\nright-censored at the window edge\n\n'
           'q(i,h): probability of a collection\nin month T+h given retention\n'
           'weight  π(i,h) = S(i,h) · q(i,h)',
   fc='Contract-level forecasts',
   fc_b='equal-weighted pool of ten models:\nSES, damped Holt, Theta,\ndecomposition, three-month mean,\nnaive, Croston, SBA, TSB, ADIDA\n\n'
        'unconditional mean volume, and\nmean size of a non-zero collection',
   agg='Bottom-up aggregation to city and operator level',
   agg_b='ŷ(T+h) = Σ π(i,h) · ŷ(i,T+h)    ·    coherent by construction',
   per='Perimeter check',
   per_b='cities split by whether the recorded volume continues across the change of\n'
         'bookkeeping entity; the method is re-estimated where the record is unbroken',
   month='month', tonnes='tonnes per month',
   stable='Almaty and Taraz — record unbroken',
   other='the other ten cities — coverage changes',
   ann1='further cities\nenter the records', ann2='bookkeeping entity\nchanges',
   horizon='horizon, months', prob='probability',
   obs='observed frequency', comp='compounded activity probability',
   two='two-part weight S·q', mc='two-part, Monte Carlo gap', ret='retention alone',
   pa='(a) mean predicted against observed', pb='(b) calibration at twelve months',
   pred='predicted', obsx='observed', two_s='two-part', comp_s='compounded'),
 'ru': dict(
   panel='Панель «договор — месяц»',
   panel_b='1 998 договоров на обслуживание  ·  двенадцать городов  ·  58 месяцев\nосновная панель: Алматы и Тараз, 695 договоров за 46 месяцев',
   layer='Договорный слой из двух частей',
   layer_b='S(i,h): сохранение договора\nв дискретном времени, правое\nцензурирование на границе окна\n\n'
           'q(i,h): вероятность вывоза\nв месяце T+h при сохранении\nвес  π(i,h) = S(i,h) · q(i,h)',
   fc='Прогнозы на уровне договора',
   fc_b='пул из десяти моделей с равными\nвесами: SES, демпфированный Хольт,\nTheta, разложение, трёхмесячное\nсреднее, наивный, Кростон, SBA,\nTSB, ADIDA\n\n'
        'безусловный средний объём и\nсредний размер ненулевого вывоза',
   agg='Агрегирование снизу вверх до города и оператора',
   agg_b='ŷ(T+h) = ∑ π(i,h) · ŷ(i,T+h)    ·    когерентно по построению',
   per='Проверка периметра',
   per_b='города делятся по тому, продолжается ли учтённый объём через смену\n'
         'учётного лица; метод переоценивается там, где учёт непрерывен',
   month='месяц', tonnes='тонн в месяц',
   stable='Алматы и Тараз — учёт непрерывен',
   other='остальные десять городов — охват меняется',
   ann1='в учёт входят\nновые города', ann2='смена\nучётного лица',
   horizon='горизонт, месяцев', prob='вероятность',
   obs='наблюдаемая частота', comp='возведённая в степень\nвероятность активности',
   two='двухчастный вес S·q', mc='двухчастный, разрыв по Монте-Карло',
   ret='только сохранение договора',
   pa='(a) среднее предсказанное и наблюдаемое', pb='(b) калибровка на двенадцати месяцах',
   pred='предсказанное', obsx='наблюдаемое', two_s='двухчастный', comp_s='возведённый в степень')}[LANG]

# ------------------------------------------------------------------ рисунок 1
fig, ax = plt.subplots(figsize=(6.77, 4.8), dpi=300)
ax.set_xlim(0, 10); ax.set_ylim(0, 7.4); ax.axis('off')


def box(x, y, w, h, title, body, fill='white', dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06', linewidth=1.0,
                                edgecolor='black', facecolor=fill,
                                linestyle='--' if dashed else '-'))
    ax.text(x + w / 2, y + h - 0.24, title, ha='center', va='top', fontsize=9, weight='bold')
    ax.text(x + w / 2, y + h - 0.58, body, ha='center', va='top', fontsize=7.5, linespacing=1.35)


box(0.2, 6.35, 9.6, 1.0, TXT['panel'], TXT['panel_b'], fill='#f0f0f0')
box(0.2, 3.45, 4.6, 2.5, TXT['layer'], TXT['layer_b'])
box(5.2, 3.45, 4.6, 2.5, TXT['fc'], TXT['fc_b'])
box(0.2, 1.85, 9.6, 1.15, TXT['agg'], TXT['agg_b'], fill='#f0f0f0')
box(0.2, 0.25, 9.6, 1.15, TXT['per'], TXT['per_b'], dashed=True)
for x1, y1, x2, y2 in ((2.5, 6.30, 2.5, 6.00), (7.5, 6.30, 7.5, 6.00),
                       (2.5, 3.40, 2.5, 3.05), (7.5, 3.40, 7.5, 3.05),
                       (5.0, 1.80, 5.0, 1.45)):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=11,
                                 linewidth=0.9, color='black'))
fig.tight_layout(pad=0.2)
fig.savefig(OUT + 'Figure_1.png', metadata={'Software': None}); plt.close(fig)

# ------------------------------------------------------------------ рисунок 3
P = pd.read_csv(_panel_path())
S = ['Алматы', 'Тараз']
d = P[(P.ym >= 2022 * 12 + 1)]
g1 = d[d.city.isin(S)].groupby('ym').kg.sum()
g2 = d[~d.city.isin(S)].groupby('ym').kg.sum()
idx = sorted(set(g1.index) | set(g2.index))
x = np.arange(len(idx))
lab = ['%02d.%02d' % ((v - 1) % 12 + 1, (v - 1) // 12 % 100) for v in idx]
fig, ax = plt.subplots(figsize=(6.77, 3.35), dpi=300)
ax.plot(x, [g1.get(v, 0) / 1000 for v in idx], '-o', ms=2.6, lw=1.2, color='#1b5e8c',
        label=TXT['stable'])
ax.plot(x, [g2.get(v, 0) / 1000 for v in idx], '-s', ms=2.6, lw=1.2, color='#8c3b1b',
        label=TXT['other'])
j23, j25 = idx.index(2023 * 12 + 1), idx.index(2025 * 12 + 1)
for xv in (j23 - 0.5, j25 - 0.5):
    ax.axvline(xv, color='black', lw=0.8, ls='--')
ax.set_ylim(0, 125)
ax.annotate(TXT['ann1'], xy=(j23 - 0.5, 92), xytext=(j23 - 10.5, 112), fontsize=8,
            ha='left', va='center',
            arrowprops=dict(arrowstyle='->', lw=0.7, shrinkA=2, shrinkB=2))
ax.annotate(TXT['ann2'], xy=(j25 - 0.5, 92), xytext=(j25 - 13.0, 112), fontsize=8,
            ha='left', va='center',
            arrowprops=dict(arrowstyle='->', lw=0.7, shrinkA=2, shrinkB=2))
ax.set_xticks(x[::6]); ax.set_xticklabels(lab[::6], fontsize=8)
ax.set_xlabel(TXT['month'] + ', MM.YY', fontsize=9)
ax.set_ylabel(TXT['tonnes'], fontsize=9)
ax.tick_params(axis='y', labelsize=8)
ax.legend(frameon=False, fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.0),
          handlelength=2.4, borderaxespad=0.0, labelspacing=0.3)
ax.spines[['top', 'right']].set_visible(False)
ax.margins(x=0.01)
fig.tight_layout(pad=0.3)
fig.savefig(OUT + 'Figure_3.png', metadata={'Software': None}); plt.close(fig)

# ------------------------------------------------------------------ рисунок 2
PI = pd.read_csv(_os.path.join(RESULTS, 'res_pi_grp2.csv'))
hs = [1, 3, 6, 12]
fig, axes = plt.subplots(1, 2, figsize=(6.77, 3.0), dpi=300)
ax = axes[0]
ax.plot(hs, [PI[PI.h == h].y.mean() for h in hs], '-o', color='black', lw=1.4, ms=4,
        label=TXT['obs'])
ax.plot(hs, [PI[PI.h == h].pi_comp.mean() for h in hs], '--s', color='#8c3b1b', lw=1.2, ms=4,
        label=TXT['comp'])
ax.plot(hs, [PI[PI.h == h].pi.mean() for h in hs], '-^', color='#1b5e8c', lw=1.2, ms=4,
        label=TXT['two'])
ax.plot(hs, [PI[PI.h == h].S.mean() for h in hs], ':v', color='#888888', lw=1.2, ms=4,
        label=TXT['ret'])
ax.set_xticks(hs); ax.set_xlabel(TXT['horizon']); ax.set_ylabel(TXT['prob'])
ax.set_title(TXT['pa'], fontsize=9)
ax.legend(frameon=False, fontsize=6.6)
ax.spines[['top', 'right']].set_visible(False)

ax = axes[1]
g = PI[PI.h == 12]
t1 = pd.DataFrame({'q': pd.qcut(g.pi, 6, labels=False, duplicates='drop'),
                   'p': g.pi, 'y': g.y}).groupby('q').mean()
t2 = pd.DataFrame({'q': pd.qcut(g.pi_comp, 6, labels=False, duplicates='drop'),
                   'p': g.pi_comp, 'y': g.y}).groupby('q').mean()
hi = max(t1.p.max(), t1.y.max()) * 1.05
ax.plot([0, hi], [0, hi], color='black', lw=0.7, ls=':')
ax.plot(t2.p, t2.y, '--s', color='#8c3b1b', lw=1.2, ms=4, label=TXT['comp_s'])
ax.plot(t1.p, t1.y, '-^', color='#1b5e8c', lw=1.2, ms=4, label=TXT['two_s'])
ax.set_xlabel(TXT['pred']); ax.set_ylabel(TXT['obsx'])
ax.set_title(TXT['pb'], fontsize=9)
ax.legend(frameon=False, fontsize=7.4)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(pad=0.4)
fig.savefig(OUT + 'Figure_2.png', metadata={'Software': None}); plt.close(fig)
print('рисунки записаны в', OUT)


# ------------------------------------------- рисунок S1: плоскость ADI–CV²
# Классы рядов берутся из results/adicv.csv, который пишет layers.py.
if LANG == 'en':
  # рисунок собирается с настройками matplotlib по умолчанию, как он вставлен
  # в файл дополнительных материалов
  with plt.rc_context(matplotlib.rcParamsDefault):
      AD = pd.read_csv(_os.path.join(RESULTS, 'adicv.csv'))
      fig, ax = plt.subplots(figsize=(6.6, 4.6), dpi=200)
      STY = {'smooth': ('#1b4f72', 'o', 'smooth'), 'erratic': ('#117864', 's', 'erratic'),
             'intermittent': ('#b9770e', '^', 'intermittent'),
             'lumpy': ('#922b21', 'd', 'lumpy')}
      for k, (col, mk, lab) in STY.items():
          g = AD[AD.klass == k]
          ax.scatter(np.clip(g.adi, 0.8, 14), np.clip(g.cv2, 0.004, 40),
                     s=14, c=col, marker=mk, alpha=0.65, linewidths=0,
                     label='%s (%d)' % (lab, len(g)))
      ax.axvline(1.32, color='#555555', lw=1.0, ls='--')
      ax.axhline(0.49, color='#555555', lw=1.0, ls='--')
      ax.set_xscale('log'); ax.set_yscale('log')
      ax.set_xlabel('average demand interval, months (log scale)')
      ax.set_ylabel('squared coefficient of variation (log scale)')
      ax.text(1.35, 0.013, 'ADI = 1.32', fontsize=7, color='#555555')
      ax.text(5.0, 0.53, 'CV\u00b2 = 0.49', fontsize=7, color='#555555')
      ax.legend(frameon=False, fontsize=8, loc='lower right')
      for sp in ('top', 'right'):
          ax.spines[sp].set_visible(False)
      fig.tight_layout()
      fig.savefig(_os.path.join(FIGURES, 'figS1.png'), metadata={'Software': None})
      plt.close(fig)
      print('рисунок S1 записан')
