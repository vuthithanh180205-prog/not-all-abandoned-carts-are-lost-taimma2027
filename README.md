# Not All Abandoned Carts Are Lost

Code for the paper *Not All Abandoned Carts Are Lost: Separating Purchase Deferral
from True Abandonment in E-commerce Clickstream Data* (TAIMMA 2027).

The paper separates abandoned carts by **observed outcome** into late conversions,
purchase deferrals and observed non-return, and then asks how far deferral can be
predicted at the moment a reminder decision would be taken.

This repository holds the preprocessing, labelling, feature, evaluation and figure
scripts, together with the frozen model configuration. **It does not contain the
dataset**, which is public and must be downloaded from Kaggle.

---

## 1. Data

The study uses the *eCommerce Events History in Cosmetics Shop* dataset, collected by
the Open CDP project (REES46) and published on Kaggle:

<https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-cosmetics-shop>

Download the five monthly CSV files (October 2019 to February 2020) and put them in a
single directory, one file per month:

```
<your-csv-dir>/
    2019-Oct.csv
    2019-Nov.csv
    2019-Dec.csv
    2020-Jan.csv
    2020-Feb.csv
```

The raw files are about 2.5 GB in total. The scripts read them with DuckDB and convert
them to Parquet once; after that step the CSV files are no longer needed.

---

## 2. Environment

Tested on Python 3.10.12 with:

| Package | Version |
|---|---|
| numpy | 2.2.6 |
| pandas | 2.3.3 |
| duckdb | 1.5.6 |
| lightgbm | 4.7.0 |
| scikit-learn | 1.7.2 |
| matplotlib | 3.10.9 |
| scipy | 1.15.3 |

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Two environment variables control where the scripts read and write. Both have defaults,
so setting them is optional:

```bash
export KLTN_CSV=/path/to/the/five/csv/files     # default: ~/KLTN/03_DuLieu/cosmetics
export KLTN_WORK=/path/to/a/working/directory   # default: ~/kltn_work
export KLTN_RAM=2GB                             # DuckDB memory limit, default 2GB
```

The working directory needs roughly 8 GB of free space for the intermediate Parquet
files.

---

## 3. A note on naming

The code is written in Vietnamese and the names are kept as they are. The column names
are stored inside the feature Parquet file and recorded in `chot_mo_hinh.json` together
with that file's checksum, so renaming them would break the frozen configuration that
makes the single test-set evaluation reproducible. This section maps every name a reader
needs. Comments, printed progress messages and the free-text notes inside
`chot_mo_hinh.json` are also in Vietnamese; none of them affects how the scripts run.

### Feature groups

Each feature carries a two-letter prefix marking its group and its as-of rule.

| Prefix | Group | As-of rule | Count |
|---|---|---|---|
| `tp_` | within-session (*trong phiên*) | events at or before session end | 14 |
| `ls_` | customer history (*lịch sử*) | events strictly before session start | 7 |
| `gt_` | carry-over cart (*giỏ tồn*) | state at session start | 4 |

### Within-session features

| Column | Meaning |
|---|---|
| `tp_thoi_luong_giay` | session duration in seconds |
| `tp_so_su_kien` | number of events in the session |
| `tp_so_luot_xem` | number of view events |
| `tp_so_sp_xem` | number of distinct products viewed |
| `tp_so_sp_them_gio` | number of distinct products added to the cart |
| `tp_so_sp_bi_xoa` | number of distinct products removed |
| `tp_so_su_kien_xoa` | number of removal events |
| `tp_ty_le_bi_xoa` | share of added products that were removed |
| `tp_gia_tri_gio` | cart value |
| `tp_gia_tri_gio_rong` | cart value net of removals |
| `tp_gia_tb_moi_sp` | mean price per product |
| `tp_gio_utc` | hour of day, UTC |
| `tp_thu_trong_tuan` | day of week |
| `tp_cuoi_tuan` | weekend indicator |

### Customer history features

| Column | Meaning |
|---|---|
| `ls_so_phien_30n` | sessions in the previous 30 days |
| `ls_so_lan_mua_30n` | purchases in the previous 30 days |
| `ls_so_gio_bo_30n` | abandoned carts in the previous 30 days |
| `ls_so_luot_xem_30n` | view events in the previous 30 days |
| `ls_ngay_tu_mua_cuoi` | days since the last purchase |
| `ls_chua_tung_mua` | 1 if the user has never purchased before |
| `ls_co_mua_30n` | 1 if the user purchased in the previous 30 days |

### Carry-over cart features

| Column | Meaning |
|---|---|
| `gt_so_sp_ton` | products carried over in the cart at session start |
| `gt_co_gio_ton` | 1 if a carry-over cart exists |
| `gt_so_sp_them_lai` | products re-added in this session |
| `gt_co_them_lai_sp_cu` | 1 if a previously abandoned product was re-added |

### Identifier, time and label columns

| Column | Meaning |
|---|---|
| `user_session`, `user_id` | session and user identifiers, as supplied by the dataset |
| `t_start`, `t_end` | session start and session end |
| `tap` | the split this cart belongs to (see below) |
| `bo_han` | 1 for observed non-return, 0 for purchase deferral |

### Values of `tap`

Carts are assigned to splits by `t_end`. The boundaries are recorded in
`chot_mo_hinh.json`; the names mean:

| Value | Meaning | Carts |
|---|---|---|
| `khoi_dong` | warm-up month, used only to build history features | 192,352 |
| `huan_luyen` | training, 1 Nov – 31 Dec 2019 | 299,303 |
| `dem` | one-week buffer between splits | 71,194 |
| `kiem_dinh` | validation, 8 Jan – 31 Jan 2020 | 128,656 |
| `kiem_tra` | test, 8 Feb – 22 Feb 2020 | 77,985 |
| `ngoai_rq2` | outside the prediction frame; dropped by script 09 | 89,940 |

The three modelling splits together hold the 505,944 carts the paper reports.

### Script and file names

| Name | Meaning |
|---|---|
| `lam_sach` | cleaning |
| `gan_nhan` | labelling |
| `dac_trung` | features |
| `mo_hinh_moc` | baseline models |
| `mo_hinh_cay` | tree models |
| `kiem_ro_ri` | leakage check |
| `kiem_dac_trung` | feature checks |
| `chay_tap_kiem_tra` | run the test set |
| `sinh_so_bai_bao` | produce the numbers quoted in the paper |
| `brier_quy_tac` | Brier score of the rule baselines |
| `ve_hinh` | draw figures |
| `chot_mo_hinh` | frozen model configuration |
| `su_kien` | events |
| `phien` | sessions |
| `gio_san_pham` | cart products |
| `nhan_gio` | cart labels |

---

## 4. Order of execution

Run the scripts in this order from the repository root. Every script writes into
`$KLTN_WORK` and prints what it produced.

### Preprocessing and labelling

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/03_lam_sach.py tatca` | Applies the eight cleaning rules, converts the CSV files to Parquet, and builds the session and cart-product tables. No rule removes a purchase event except the one that collapses 905 fully duplicated purchase rows. Writes `parquet/su_kien/`, `parquet/phien.parquet`, `parquet/gio_san_pham.parquet` and the data-flow table of Table 1. |
| 2 | `scripts/04_gan_nhan.py` | Builds one row per abandoned cart with the two gap columns from which the three groups are derived. Labels are *not* stored, so changing `W` or `tau` does not require relabelling. Writes `parquet/nhan_gio.parquet`. |

### Features and leakage audit

| Step | Script | What it does |
|---|---|---|
| 3 | `scripts/09_dac_trung.py tatca` | Builds the 25 features in three groups: within-session (events at or before session end), customer history (events strictly before session start) and carry-over cart (state at session start). Writes `parquet/dac_trung.parquet`. |
| 4 | `scripts/13_kiem_ro_ri.py` | First leakage pass: asserts that every event used for a cart's history and carry-over features is timestamped strictly before that cart's `t_start`. |
| 5 | `scripts/15_kiem_dac_trung.py` | The five checks reported in the paper, run over all 505,944 modelling carts, including the future-invariance check: deleting every event from `t_start` onwards must leave all eleven history and carry-over features unchanged on a random sample of 5,000 carts. |

### Models

| Step | Script | What it does |
|---|---|---|
| 6 | `scripts/10_mo_hinh_moc.py` | The three rule baselines and the logistic regression, with the regularisation strength chosen on the validation set by a rule fixed in advance. |
| 7 | `scripts/12_mo_hinh_cay.py` | Random Forest and LightGBM on the training set, measured on the validation set. The test set is untouched here. |
| 8 | `scripts/20_chay_tap_kiem_tra.py` | **The single evaluation on the test set.** Chooses nothing: it reads `chot_mo_hinh.json`, retrains with exactly the recorded settings, and reports the metrics. Also writes the per-cart scores used by the figure and by step 11. |

### Analyses reported in the paper

| Step | Script | What it does |
|---|---|---|
| 9 | `scripts/20_camera_ready_rq1.py` | RQ1 and RQ2 additions: user-clustered bootstrap intervals for every row of Table 2, the alternative outcome definitions, the attribution of one purchase to several carts, and the session rebuild at five inactivity thresholds. Uses no model and no test data. |
| 10 | `scripts/21_camera_ready_rq3.py` | RQ3: validation scoring, Platt and isotonic recalibration fitted on validation only, and the threshold analysis. |
| 11 | `scripts/22_sinh_so_bai_bao.py` | Reads the saved test-set scores and produces the numbers quoted in the paper. Does not touch the test data again. |
| 12 | `scripts/23_brier_quy_tac.py` | Brier score of the rule baselines, computed as the caption of Table 3 describes: each rule predicts the deferral rate of its own branch as measured on the training set. |

### Figures

| Script | Figure |
|---|---|
| `scripts/05_ve_hinh.py` | Figure 1 (cumulative repurchase) and Figure 2 (return timing) |
| `scripts/ve_hinh_calibration.py` | Figure 3 (calibration on the test set) |

---

## 5. The frozen configuration

`chot_mo_hinh.json` records every modelling choice before the test set was evaluated:
the feature file and its SHA-256, the dropped column and why, the three time-based
splits, the LightGBM parameters and fixed number of rounds, the logistic regression
penalty and the grid it was chosen from, and the decision thresholds.

The scripts read this file rather than re-selecting anything, which is what makes the
single test-set evaluation reproducible.

Two conventions are worth stating here because they are easy to get wrong when reading
the code:

- The positive class is **purchase deferral**, that is `bo_han = 0`. The column
  `bo_han` is 1 for observed non-return.
- When a cart event and a removal event for the same product share a timestamp to the
  second, the removal is taken as the later one.

---

## 6. What is not here

- The dataset. It is public, licensed on its Kaggle page, and not redistributed.
- Any credential, key or token.
- The intermediate Parquet files and model outputs, which are rebuilt by the scripts.

---

## 7. Citation

```
Vu, T.-T., Nguyen, T., Nguyen, P.: Not All Abandoned Carts Are Lost: Separating
Purchase Deferral from True Abandonment in E-commerce Clickstream Data.
TAIMMA 2027.
```
