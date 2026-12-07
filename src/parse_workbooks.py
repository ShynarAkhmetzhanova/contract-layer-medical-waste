# -*- coding: utf-8 -*-
# Parse the operator’s annual workbooks into a long contract-month table (raw_long2.csv).
"""Разбор всех книг, включая новые за 2025 и 2026 годы, с определением ТОО.

Разбираются шесть книг: 2022, 2023 основная, 2023 юг, 2024, 2025 и 2026;
  * внутри листа отслеживается строка-разделитель с названием ТОО; все договоры
    до следующего разделителя относятся к этому ТОО;
  * если разделителей на листе нет, ТОО берётся из названия листа или из
    явной таблицы SHEET_FIRM, и такие случаи помечаются в поле firm_src.

Выход: raw_long2.csv

Запуск: python3 -I src/parse_workbooks.py
"""
import os as _os, sys as _sys
ROOT = _os.environ.get('CLM_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RESULTS = _os.path.join(ROOT, 'results')
DATA = _os.path.join(ROOT, 'data')
FIGURES = _os.path.join(ROOT, 'figures')
_os.makedirs(RESULTS, exist_ok=True); _os.makedirs(FIGURES, exist_ok=True)
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import openpyxl, os, re, unicodedata, datetime as dt
import pandas as pd

BOOKS = [('2022',    2022, _os.path.join(DATA, '2022.xlsx')),
         ('2023осн', 2023, _os.path.join(DATA, '2023_osn.xlsx')),
         ('2023юг',  2023, _os.path.join(DATA, '2023_yug.xlsx')),
         ('2024',    2024, _os.path.join(DATA, '2024.xlsx')),
         ('2025',    2025, _os.path.join(DATA, '2025_b.xlsx')),
         ('2026',    2026, _os.path.join(DATA, '2026.xlsx'))]
OUT = _os.path.join(RESULTS, 'raw_long2.csv')

MON = {'янв': 1, 'фев': 2, 'мар': 3, 'апр': 4, 'май': 5, 'мая': 5, 'июн': 6,
       'июл': 7, 'авг': 8, 'сен': 9, 'окт': 10, 'ноя': 11, 'дек': 12}
BAD_ROW = re.compile(r'^(итог|общее|всего|свод|задолженност|оплатил|долг|остаток|не оплат|'
                     r'дебитор|примечан|план\b|сумма)')
SKIP_SHEET = re.compile(r'свод|дебитор|оплата нал|кбу|экобокс|кофе')

# --- распознавание ТОО -------------------------------------------------------
# порядок важен: более длинные образцы раньше
FIRM_PAT = [(re.compile(r'костанай\s*экомед|экомедутил'), 'Костанай'),
            (re.compile(r'\bаклер|\bakler'), 'Аклер'),
            (re.compile(r'\bag\s*help|\baghelp|\bagh\b|\bагхелп'), 'AGhelp'),
            (re.compile(r'эко[\s\-]*рбк|\bэко\b|\beco\b'), 'ЭКО')]

# листы без разделителей: откуда брать ТОО
SHEET_FIRM = {
    ('2022', 'ЭКО част Аст'): 'ЭКО', ('2022', 'ЭКО Аст.'): 'ЭКО',
    ('2022', 'ЭКО Юг'): 'ЭКО', ('2022', 'ЭКО Юг част'): 'ЭКО',
    ('2022', 'ЭКО Акт.'): 'ЭКО', ('2022', 'Фл Акт ЭКО'): 'ЭКО',
    ('2022', 'АГ ЮГ Гос'): 'Аклер', ('2022', 'АГ Юг част'): 'Аклер',
    ('2022', 'АГ ГП'): 'Аклер', ('2022', 'АГ Част'): 'Аклер',
    ('2023юг', 'Аклер Групп'): 'Аклер', ('2023юг', 'ЭКО РБК'): 'ЭКО',
    ('2023юг', 'ЭКО РБК Шымкент'): 'ЭКО', ('2023юг', 'ЭКО РБК Филиал шымкент'): 'ЭКО',
    ('2023юг', 'ЭКО РБК част'): 'ЭКО',
    # 2026: на листах Алматы и Астана разделители по ТОО не проставлены.
    # В книге 2025 года вся клиентура этих городов принадлежит Аклер Групп.
    ('2026', 'Алматы'): 'Аклер', ('2026', 'Астана'): 'Аклер',
}


def norm(s):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(s))).strip().lower()


def month_of(h):
    if h is None:
        return None
    if isinstance(h, (dt.datetime, dt.date)):
        return h.month
    s = norm(h)
    for k, v in MON.items():
        if k in s:
            return v
    return None


def is_pay(h):
    return bool(re.search(r'оплат|сумма|тенге|тг', norm(h)))


def firm_marker(row):
    """Строка-разделитель с названием ТОО: мало заполненных ячеек, короткий текст."""
    cells = [c for c in row if c not in (None, '')]
    if not cells or len(cells) > 4:
        return None
    if any(isinstance(c, (int, float)) and abs(c) > 1000 for c in cells):
        return None
    for c in cells[:3]:
        s = norm(c)
        if len(s) > 42 or BAD_ROW.match(s):
            continue
        for pat, name in FIRM_PAT:
            if pat.search(s):
                return name
    return None


def parse_term(v, year):
    if v is None:
        return None
    if isinstance(v, (dt.datetime, dt.date)):
        return v.date() if isinstance(v, dt.datetime) else v
    s = str(v)
    m = re.search(r'(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{2,4})', s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        y = y + 2000 if y < 100 else y
        try:
            return dt.date(y, mo, d)
        except ValueError:
            return None
    m = re.search(r'(20\d{2})', s)
    return dt.date(int(m.group(1)), 12, 31) if m else None


def find_col(hdr, pat):
    for j, h in enumerate(hdr):
        if re.search(pat, norm(h)):
            return j
    return None


rows = []
stat = dict(sheets=0, skipped=0, parsed=0, no_header=0, rows_bad=0, rows_empty=0,
            no_firm=0, markers=0)
for tag, year, path in BOOKS:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    for ws in wb.worksheets:
        stat['sheets'] += 1
        if SKIP_SHEET.search(norm(ws.title)):
            stat['skipped'] += 1
            continue
        data = list(ws.iter_rows(min_row=1, max_row=min(ws.max_row or 4000, 4000),
                                 max_col=140, values_only=True))
        best, bi = 0, None
        for i in range(min(6, len(data))):
            c = sum(1 for h in data[i] if month_of(h))
            if c > best:
                best, bi = c, i
        if bi is None or best < 6:
            stat['no_header'] += 1
            continue
        stat['parsed'] += 1
        hdr = list(data[bi])
        mcols = {}
        for j, h in enumerate(hdr):
            m = month_of(h)
            if m and m not in mcols:
                mcols[m] = (j, j + 1 if j + 1 < len(hdr) and is_pay(hdr[j + 1]) else None)
        cname = find_col(hdr, r'наименован')
        if cname is None:
            cand, bn = None, 0
            for j in range(0, min(4, len(hdr))):
                n = sum(1 for r in data[bi + 1:]
                        if j < len(r) and isinstance(r[j], str) and len(r[j].strip()) > 3)
                if n > bn:
                    bn, cand = n, j
            cname = cand
        cbin = find_col(hdr, r'бин|бин/иин|iin')
        cprice = find_col(hdr, r'цена за кг|цена')
        cterm = find_col(hdr, r'срок действия|срок')
        cplan = find_col(hdr, r'^кг,? ?шт|^кг$|^кол-?во')
        cplan2 = find_col(hdr, r'^план')

        sheet_firm = SHEET_FIRM.get((tag, ws.title))
        cur_firm, cur_src = sheet_firm, ('лист' if sheet_firm else None)
        for r in data[bi + 1:]:
            fm = firm_marker(r)
            if fm:
                cur_firm, cur_src = fm, 'разделитель'
                stat['markers'] += 1
                continue
            nm = r[cname] if cname is not None and cname < len(r) else None
            nm = re.sub(r'\s+', ' ', str(nm)).strip() if nm is not None else ''
            if not nm:
                continue
            if BAD_ROW.match(norm(nm)):
                stat['rows_bad'] += 1
                continue
            vals = {}
            for m, (j, pj) in mcols.items():
                kg = r[j] if j < len(r) else None
                pay = r[pj] if pj is not None and pj < len(r) else None
                vals[m] = (kg, pay)
            if all(not isinstance(v[0], (int, float)) and not isinstance(v[1], (int, float))
                   for v in vals.values()):
                stat['rows_empty'] += 1
                continue
            if cur_firm is None:
                stat['no_firm'] += 1
            bn_ = r[cbin] if cbin is not None and cbin < len(r) else None
            bn_ = re.sub(r'\D', '', str(bn_)) if bn_ is not None else ''
            price = r[cprice] if cprice is not None and cprice < len(r) else None
            term = parse_term(r[cterm] if cterm is not None and cterm < len(r) else None, year)
            pk = r[cplan] if cplan is not None and cplan < len(r) else None
            ps = r[cplan2] if cplan2 is not None and cplan2 < len(r) else None
            for m, (kg, pay) in vals.items():
                rows.append(dict(
                    book=tag, year=year, month=m, sheet=ws.title, client=nm,
                    firm=cur_firm or '', firm_src=cur_src or '',
                    bin=bn_ if len(bn_) == 12 else '',
                    price=price if isinstance(price, (int, float)) else None,
                    term_end=term,
                    plan_kg=pk if isinstance(pk, (int, float)) else None,
                    plan_sum=ps if isinstance(ps, (int, float)) else None,
                    kg=kg if isinstance(kg, (int, float)) else None,
                    payment=pay if isinstance(pay, (int, float)) else None,
                    cell_blank=not isinstance(kg, (int, float)),
                    row_exists=True))
    wb.close()

D = pd.DataFrame(rows)
D.to_csv(OUT, index=False)
print('листов %(sheets)d, пропущено сводок %(skipped)d, без месячной шапки %(no_header)d, '
      'разобрано %(parsed)d' % stat)
print('строк-разделителей с ТОО: %(markers)d; строк без определённого ТОО: %(no_firm)d' % stat)
print('записей договор-месяц: %d' % len(D))
print()
print('масса по году и ТОО, тонн:')
t = (D.groupby(['year', 'firm']).kg.sum() / 1000).round(1).unstack(fill_value=0)
print(t.to_string())
print()
print('договоров (БИН) по году и ТОО:')
print(D[D.bin != ''].groupby(['year', 'firm']).bin.nunique().unstack(fill_value=0).to_string())
