# -*- coding: utf-8 -*-
# Turn the internal contract-month panel into the de-identified panel published in data/.
"""Обезличивание панели перед публикацией.

Внутренняя панель содержит бизнес-идентификационные номера клиентов и названия
компаний группы. В репозиторий выкладывается панель, из которой и то и другое
заменено на условные обозначения; все величины, на которых считается статья —
город, месяц, масса, признак пустой записи, книга и записанный срок окончания —
сохраняются без изменений, поэтому все числа воспроизводятся в точности.

Соответствие «номер клиента → условный ключ» хранится у оператора и в
репозиторий не попадает.

Вход:  внутренняя панель (по умолчанию results/panel2.csv)
Выход: data/panel.csv
Запуск: python3 -I src/make_public_panel.py [внутренняя панель]
"""
import os as _os, sys as _sys
ROOT = _os.environ.get('CLM_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RESULTS = _os.path.join(ROOT, 'results')
DATA = _os.path.join(ROOT, 'data')
_os.makedirs(DATA, exist_ok=True)

import numpy as np
import pandas as pd

SRC = _sys.argv[1] if len(_sys.argv) > 1 else _os.path.join(RESULTS, 'panel2.csv')
OUT = _os.path.join(DATA, 'panel.csv')

P = pd.read_csv(SRC)
need = ['key', 'city', 'firm', 'ym', 'kg', 'blank', 'book', 'term_end']
missing = [c for c in need if c not in P.columns]
assert not missing, 'во входной панели нет столбцов: %s' % missing

# ключи перемешиваются с фиксированным зерном, чтобы порядок нумерации не
# повторял ни алфавит, ни порядок появления в книгах
rng = np.random.default_rng(20261122)
keys = sorted(P.key.unique())
order = rng.permutation(len(keys))
kmap = {k: 'C%04d' % (i + 1) for k, i in zip(keys, order)}

firms = [f for f in sorted(P.firm.dropna().unique())]
fmap = {f: 'Company %s' % chr(ord('A') + i) for i, f in enumerate(firms)}

Q = P.copy()
Q['key'] = Q.key.map(kmap)
Q['firm'] = Q.firm.map(lambda f: fmap.get(f, f) if isinstance(f, str) else f)
Q = Q.sort_values(['key', 'city', 'ym']).reset_index(drop=True)
Q.to_csv(OUT, index=False)

print('записано: %s' % OUT)
print('договоров %d, строк %d, городов %d, месяцев %d'
      % (Q.key.nunique(), len(Q), Q.city.nunique(), Q.ym.nunique()))
print('компании группы обозначены как: %s' % ', '.join(sorted(set(fmap.values()))))
print('суммарная масса совпадает с внутренней панелью: %s'
      % (abs(float(P.kg.sum()) - float(Q.kg.sum())) < 1e-6))
