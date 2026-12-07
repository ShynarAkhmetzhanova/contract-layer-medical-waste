# -*- coding: utf-8 -*-
# Build the contract-month panel: contract key, city, company, observation window, recorded expiry (panel2.csv).
"""Панель «договор × месяц» с городом и ТОО, 2022–2026.

Выход: panel2.csv  (key, city, firm, ym, kg, blank, book)
Ключ договора — БИН, иначе нормализованное наименование; в пределах города.

Запуск: python3 -I src/build_panel.py
"""
import os as _os, sys as _sys
ROOT = _os.environ.get('CLM_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RESULTS = _os.path.join(ROOT, 'results')
DATA = _os.path.join(ROOT, 'data')
FIGURES = _os.path.join(ROOT, 'figures')
_os.makedirs(RESULTS, exist_ok=True); _os.makedirs(FIGURES, exist_ok=True)
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import re, unicodedata
import pandas as pd

SRC = _os.path.join(RESULTS, 'raw_long2.csv')
OUT = _os.path.join(RESULTS, 'panel2.csv')

CITY = [
    (r'аст', 'Астана'), (r'^аг гп|^аг част', 'Астана'),
    (r'акт', 'Актобе'),
    (r'шымкент', 'Шымкент'),
    (r'алмат', 'Алматы'),
    (r'кокшетау', 'Кокшетау'),
    (r'костанай', 'Костанай'),
    (r'кызылорда', 'Кызылорда'),
    (r'семей', 'Семей'),
    (r'усть|укг', 'Усть-Каменогорск'),
    (r'талдыкорган', 'Талдыкорган'),
    (r'атырау', 'Атырау'),
    (r'тараз|юг|рбк|аклер групп', 'Тараз'),
]


def city_of(sheet):
    s = re.sub(r'\s+', ' ', str(sheet)).strip().lower()
    for pat, name in CITY:
        if re.search(pat, s):
            return name
    return 'прочее'


def key_of(r):
    b = str(r['bin']) if pd.notna(r['bin']) else ''
    b = re.sub(r'\D', '', b)
    if len(b) == 12:
        return 'B' + b
    nm = unicodedata.normalize('NFKC', str(r['client'])).lower()
    nm = re.sub(r'[^\w ]', ' ', nm)
    return 'N' + re.sub(r'\s+', ' ', nm).strip()[:60]


D = pd.read_csv(SRC, dtype={'book': str, 'bin': str})
D['city'] = D.sheet.map(city_of)
D['key'] = D.apply(key_of, axis=1)
D['ym'] = D.year * 12 + D.month
D['kg'] = D.kg.fillna(0.0)
D['firm'] = D.firm.fillna('')

# последний месяц с данными: ноябрь 2026 даёт 1.1 т на четыре города — это
# неполный месяц, он отбрасывается так же, как декабрь 2025 в прежнем расчёте
mon = D.groupby('ym').kg.sum()
last = max(m for m in mon.index if mon[m] > 0.3 * mon[mon.index <= m].tail(6).mean())
D = D[D.ym <= last]

G = (D.groupby(['key', 'city', 'firm', 'ym'], as_index=False)
       .agg(kg=('kg', 'sum'), blank=('cell_blank', 'all'), book=('book', 'first'),
            term_end=('term_end', 'max')))
G.to_csv(OUT, index=False)

print('последний учитываемый месяц: %d-%02d' % ((last - 1) // 12, (last - 1) % 12 + 1))
print('записей договор-месяц: %d, договоров: %d, городов: %d'
      % (len(G), G.key.nunique(), G.city.nunique()))
print()
print('тонн по городу и году:')
G['year'] = (G.ym - 1) // 12
print((G.groupby(['city', 'year']).kg.sum() / 1000).round(1).unstack(fill_value=0).to_string())
print()
print('тонн по ТОО и году:')
print((G.groupby(['firm', 'year']).kg.sum() / 1000).round(1).unstack(fill_value=0).to_string())
print()
print('помесячно по ТОО, тонн:')
t = (G.groupby(['ym', 'firm']).kg.sum() / 1000).unstack(fill_value=0).round(1)
t.index = ['%d-%02d' % ((v - 1) // 12, (v - 1) % 12 + 1) for v in t.index]
print(t.to_string())
