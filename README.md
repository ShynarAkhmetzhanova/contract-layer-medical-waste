# A two-part contract layer for forecasting a waste operator's volumes

Code and supplementary material for *Forecasting Medical Waste Volumes Under Contract
Portfolio Turnover: A Two-Part Contract Layer and a Reporting-Perimeter Check*


## What the method does

A commercial operator's monthly volume is the product of two things: what its clients
generate, and which clients it still has. The second is modelled here at the level of the
individual contract, as **two** probabilities rather than one:

* `S(i,h)` — the contract is still in force h months after the origin (a discrete-time
retention hazard with right censoring);
* `q(i,h)` — a contract that is in force yields a non-zero collection in the target month.

The weight that multiplies a contract-level volume forecast is their product,
`π(i,h) = S(i,h) · q(i,h)`. It is **not** a single activity hazard compounded over the
horizon: on the operator's records, compounding predicts a twelve-month collection
probability of 0.011 where 0.242 is observed, while the two-part form predicts 0.089.

Two results follow from the layer and both are checks anyone can run on their own data:

1. **What the weight multiplies.** The identity `E\\\[y] = π · E\\\[y | a = 1]` means the weight
belongs with the volume a contract yields *when it is served*. Paired with an
unconditional average — which already contains the quiet months — it removes the same
mass twice.
2. **What the books cover.** A city leaving the registry looks exactly like portfolio
attrition in the aggregate. Matching contracts across workbooks by business
identification number separates the two, and on these records the distinction decides
whether weighting appears to help or to hurt.

On the one panel whose records run unbroken, weighting does **not** improve accuracy:
2.835 in mean absolute scaled error at twelve months against 0.970 for the same forecasts
summed without any weight. The recommended configuration is the simplest one the data
support — an equal-weight pool of contract-level models, summed bottom-up.

## Repository layout

```
src/            the pipeline, one step per file (see below)
data/           panel.csv, the de-identified contract-month panel; see data/README.md
results/        every table and intermediate result produced by the pipeline
figures/        Figures 1-3 of the manuscript and Figures S1, S2
supplementary/  the supplementary document, Tables S1-S15 and Figures S1, S2
```

## Running it

```bash
pip install -r requirements.txt

MAIN="Алматы,Тараз"
SIX="Астана,Тараз,Алматы,Актобе,Шымкент,Кокшетау"
TWELVE="Актобе,Алматы,Астана,Атырау,Кокшетау,Костанай,Кызылорда,Семей,Талдыкорган,Тараз,Усть-Каменогорск,Шымкент"

python3 -I src/run_evaluation.py grp2      "$MAIN"   group 2023-01            # Tables 3, 4, 5
python3 -I src/run_evaluation.py grp6nov25 "$SIX"    group 2023-01 2025-11    # Table 6
python3 -I src/run_evaluation.py grp6      "$SIX"    group 2023-01            # Table 6
python3 -I src/run_evaluation.py grpall    "$TWELVE" group 2022-01            # Table 6
for c in Астана Тараз Актобе Алматы Шымкент Кокшетау Костанай Кызылорда; do
  python3 -I src/run_evaluation.py "city_$c" "$c" group -                     # Table S6
done
python3 -I src/sample_and_hazards.py "$MAIN" 2023-01 > results/stats_main.txt # Tables 1, 2
python3 -I src/decompose_weight.py > results/decomp.txt                       # Table 4
python3 -I src/recalibration.py    > results/recal.txt                        # Table S8
python3 -I src/layers.py           > results/layers.txt                       # Tables S2-S5
python3 -I src/arrivals.py         > results/arrivals.txt                     # Table S10
python3 -I src/age_effect.py       > results/age.txt                          # Table S11
python3 -I src/figures.py en                                                  # Figures 1-3, S1
python3 -I src/stat_tests.py       > results/stat_tests.txt                   # Table 7, Tables S12-S14, Figure S2
python3 -I src/hazard_ablation.py  > results/hazard_ablation.txt              # Table S15
```

Everything reads `data/panel.csv`, the de-identified contract-month panel described in
`data/README.md`. The two steps that parse the operator's workbooks are in `src/` for
provenance and cannot be rerun without the books, which are not distributed; 

`CLM_ROOT` overrides the repository root if the scripts are run from elsewhere.


## The pipeline

| step | script | what it produces |
|---|---|---|
| — | `parse_workbooks.py` | the raw books into a long contract-month table (needs the workbooks) |
| — | `build_panel.py` | the internal panel: contract key, city, company, observation window, expiry |
| — | `make_public_panel.py` | `data/panel.csv`: the same panel with clients and companies de-identified |
| 1 | `run_evaluation.py` | rolling-origin evaluation; `res_<tag>.csv`, `res_pi_<tag>.csv`, `res_coef_<tag>.csv` |
| 2 | `sample_and_hazards.py` | Tables 1 and 2: the sample and the two hazards with clustered errors |
| 3 | `decompose_weight.py` | Table 4: the understatement split into S and q, and the arrivals share |
| 4 | `recalibration.py` | Table S8: post-hoc recalibration by horizon |
| 5 | `layers.py` | Tables S2–S5: ablation, sensitivity, combination weights, interval coverage |
| 6 | `arrivals.py` | Table S10: six policies for the arrivals term |
| 7 | `age_effect.py` | Table S11: departure rates by age and the age coefficient |
| 8 | `stat_tests.py` | Table 7, Tables S12–S14 and Figure S2: Friedman aligned ranks with Holm and Finner corrections, Dolan–Moré profiles, ADF, KPSS and Ljung–Box |
| 9 | `hazard_ablation.py` | Table S15: the contribution of each hazard covariate |
| 10 | `figures.py` | Figures 1–3 of the manuscript and Figure S1 |

`models.py` holds the forecasting models used at both levels: simple exponential
smoothing, damped-trend Holt, Theta, decomposition with smoothing, a three-month mean, the
naive and seasonal-naive forecasts, random walk with drift, Croston, Syntetos–Boylan, TSB
and ADIDA.

## Data

The operator's workbooks are not distributed: they carry client identifiers that are
commercially sensitive. What is distributed is the panel the analysis runs on,
`data/panel.csv` — 34,962 contract-months, 1,832 contracts, twelve cities, January 2022
to October 2026 — with the business identification numbers replaced by surrogate labels
and the companies of the group by letters. Nothing else is altered, so every number in
the manuscript is reproducible from it. `data/README.md` describes the columns, what the
de-identification changed and what it did not.

 

