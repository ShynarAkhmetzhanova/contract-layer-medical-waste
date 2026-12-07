# Data

The operator's annual workbooks are not distributed. They carry client identifiers —
business identification numbers and institution names — that are commercially sensitive,
and the Data Availability statement of the paper says so.

What is distributed is the panel the analysis actually runs on, after parsing and
de-identification: **`data/panel.csv`**, 34,962 contract-months, 1,832 contracts, twelve
cities, January 2022 to October 2026. Every number in the manuscript can be reproduced
from it.

## panel.csv

| column | content |
|---|---|
| `key` | contract, as a surrogate label `C0001`…`C1832` |
| `city` | city |
| `firm` | company of the group keeping the record that month, as `Company A`…`Company D` |
| `ym` | month index, `year * 12 + month` |
| `kg` | mass removed that month, zero if none |
| `blank` | `True` if the row exists in the books but records no mass |
| `book` | which annual workbook the row came from |
| `term_end` | contract expiry as recorded in that book |

A contract is identified by `key` **and** `city`: one institution can be served in two
cities under separate contracts.

## What de-identification changed, and what it did not

`src/make_public_panel.py` replaces the business identification number with a surrogate
label and the company names with letters. The order of the labels is a fixed permutation,
so it follows neither the alphabet nor the order of appearance in the books, and the
mapping back to clients stays with the operator.

Nothing else is touched. City, month, mass, the blank-row flag, the source workbook and
the recorded expiry are exactly as parsed, which is why the published panel reproduces
the manuscript: the pipeline uses `key` only to tell contracts apart.

## What cannot be rerun without the workbooks

Two steps read the raw books and are kept in `src/` for provenance rather than for
rerunning: `parse_workbooks.py` and `build_panel.py`. The checks they perform — the
parse against the operator's own 2024 and 2026 summary sheets, the 30 subtotal rows
removed, the 1,810 duplicate contract-months summed — are reported
in Section 3.1 of the manuscript and cannot be repeated from the panel alone.

## Expected shape of the workbooks

Kept here so that another operator's books can be put through the same parser. One
worksheet per city; each row is a service contract; twelve pairs of columns hold, for
each calendar month, the mass removed and the payment.

| column | content |
|---|---|
| client name | institution, free text |
| business identification number | twelve digits; the contract key |
| contract expiry | date as recorded in that year's book |
| contracted annual volume | kg |
| Jan kg, Jan payment, Feb kg, Feb payment, … | twelve month pairs |

Things the parser copes with, because the real books do them: the header row is the
first, second or third row and is found as the row maximising the count of month-name
matches; subtotal and service rows are dropped; several contracts with one institution
are summed; missing mass entries are read as zero; section headers naming the company of
the group are carried down to the rows beneath them; the city and the legal entity come
from the worksheet names.
