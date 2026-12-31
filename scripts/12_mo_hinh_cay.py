#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
12_mo_hinh_cay.py - Random Forest va LightGBM tren tap huan luyen, do tren tap kiem dinh.

Dung dung quy uoc cua 10_mo_hinh_moc.py: lop duong = HOAN MUA (bo_han = 0),
bo cot trung tp_so_sp_con_gio, con 25 dac trung, thuoc do chinh la PR-AUC.

KHONG dung tap kiem_tra o day. Tap kiem tra chi duoc danh gia MOT LAN duy nhat
sau khi da chot mo hinh (G-30.10.26 muc 5.2, K1-11.12.26 muc 4: tuan 8).

Chay:  python3 12_mo_hinh_cay.py
Ra:    mo_hinh_cay_kiem_dinh.csv, mo_hinh_cay_nguong.csv, mo_hinh_cay_tam_quan_trong.csv
"""

import os
import sys
import time

try:
    import duckdb
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (average_precision_score, roc_auc_score,
                                 brier_score_loss, precision_recall_curve)
except ImportError as e:
    sys.exit(f"Thieu thu vien: {e.name}. Chay: pip install duckdb numpy pandas scikit-learn lightgbm")

WORK = os.environ.get("KLTN_WORK", os.path.expanduser("~/kltn_work"))
DT = os.environ.get("KLTN_DAC_TRUNG",
                    os.path.join(WORK, "parquet", "dac_trung.parquet"))
HAU_TO = os.environ.get("KLTN_HAU_TO", "")
KHOA = ["user_session", "user_id", "t_start", "t_end", "tap", "bo_han"]
BO = ["tp_so_sp_con_gio"]          # trung khit tung dong voi tp_so_sp_them_gio
HAT = 2026


def noi(*a):
    print(*a, flush=True)


def vn(n):
    return f"{n:,}".replace(",", ".")


def do_het(y, p):
    return (average_precision_score(y, p), roc_auc_score(y, p),
            brier_score_loss(y, p))


def main():
    if not os.path.exists(DT):
        sys.exit(f"Khong thay {DT}. Chay 09_dac_trung.py truoc.")
    t0 = time.time()
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")

    cols = [r[0] for r in con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{DT}')").fetchall()]
    dt = [c for c in cols if c not in KHOA and c not in BO]

    def lay(ten):
        d = con.execute(f"""SELECT {', '.join(dt)}, bo_han
            FROM read_parquet('{DT}') WHERE tap = '{ten}'""").df()
        return (d[dt].fillna(-1).to_numpy(dtype=np.float32),
                (d["bo_han"] == 0).astype(int).to_numpy())

    X_hl, y_hl = lay("huan_luyen")
    X_kd, y_kd = lay("kiem_dinh")
    nen_kd = float(y_kd.mean())

    noi("Mo hinh cay - lop duong la HOAN MUA")
    noi(f"  Huan luyen: {vn(len(y_hl))} gio, ty le nen {100*y_hl.mean():.2f}%")
    noi(f"  Kiem dinh : {vn(len(y_kd))} gio, ty le nen {100*nen_kd:.2f}%")
    noi(f"  {len(dt)} dac trung")
    noi("  Tap kiem tra KHONG duoc dung trong script nay.")
    noi("")

    bang = []
    du_doan = {}
    ra1 = os.path.join(WORK, f"mo_hinh_cay_kiem_dinh{HAU_TO}.csv")

    def ghi(ten, tham_so, p):
        pr, roc, br = do_het(y_kd, p)
        bang.append([ten, tham_so, pr, roc, br, pr / nen_kd])
        du_doan[f"{ten} | {tham_so}"] = p
        noi(f"  {ten:<18} {tham_so:<34} PR-AUC {pr:.4f}  ROC {roc:.4f}  "
            f"Brier {br:.4f}  gap {pr/nen_kd:.2f} lan nen")
        # ghi ngay, phong truong hop bi cat giua chung
        pd.DataFrame(bang, columns=["Mo hinh", "Tham so", "PR-AUC", "ROC-AUC",
                                    "Brier", "Lan so voi ty le nen"]).to_csv(
            ra1, index=False, encoding="utf-8-sig", float_format="%.4f")

    # ---------------------------------------------------------------- Random Forest
    noi("=" * 78)
    noi("RANDOM FOREST")
    t = time.time()
    rf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=50, max_features="sqrt",
        class_weight=None, n_jobs=3, random_state=HAT)
    rf.fit(X_hl, y_hl)
    ghi("Random Forest", "300 cay, la >= 50, khong trong lop",
        rf.predict_proba(X_kd)[:, 1])
    noi(f"      ({time.time()-t:.0f} giay)")
    tqt_rf = pd.DataFrame({"dac_trung": dt, "rung_ngau_nhien": rf.feature_importances_})
    del rf

    # ---------------------------------------------------------------- LightGBM
    noi("")
    noi("=" * 78)
    noi("LIGHTGBM")
    ty_le_am_duong = float((y_hl == 0).sum() / max((y_hl == 1).sum(), 1))
    tap_kd = lgb.Dataset(X_kd, label=y_kd, feature_name=dt, free_raw_data=False)

    cau_hinh = []
    for la in (31, 63):
        for tv in (0.05,):
            cau_hinh.append({"num_leaves": la, "learning_rate": tv, "scale_pos_weight": 1.0})
    cau_hinh.append({"num_leaves": 63, "learning_rate": 0.05, "scale_pos_weight": ty_le_am_duong})
    cau_hinh.append({"num_leaves": 127, "learning_rate": 0.03, "scale_pos_weight": 1.0})

    tot = None
    for ch in cau_hinh:
        t = time.time()
        tham = dict(objective="binary", metric="average_precision",
                    num_leaves=ch["num_leaves"], learning_rate=ch["learning_rate"],
                    scale_pos_weight=ch["scale_pos_weight"],
                    min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
                    bagging_freq=1, num_threads=3, seed=HAT, verbosity=-1)
        tap_hl = lgb.Dataset(X_hl, label=y_hl, feature_name=dt, free_raw_data=False)
        mo = lgb.train(tham, tap_hl, num_boost_round=1200, valid_sets=[tap_kd],
                       callbacks=[lgb.early_stopping(60, verbose=False)])
        p = mo.predict(X_kd, num_iteration=mo.best_iteration)
        nhan = (f"la {ch['num_leaves']}, lr {ch['learning_rate']}, "
                f"trong lop {'co' if ch['scale_pos_weight'] > 1 else 'khong'}, "
                f"{mo.best_iteration} vong")
        ghi("LightGBM", nhan, p)
        noi(f"      ({time.time()-t:.0f} giay)")
        pr = average_precision_score(y_kd, p)
        if tot is None or pr > tot[0]:
            tot = (pr, f"LightGBM | {nhan}", mo)

    # ---------------------------------------------------------------- so sanh voi moc
    moc = os.path.join(WORK, "mo_hinh_moc_kiem_dinh.csv")
    if os.path.exists(moc):
        dm = pd.read_csv(moc)
        cot_pr = [c for c in dm.columns if "PR" in c.upper()]
        if cot_pr:
            tot_moc = dm[cot_pr[0]].max()
            bang.append(["Mo hinh moc", "tot nhat o 10_mo_hinh_moc.py",
                         float(tot_moc), float("nan"), float("nan"), float(tot_moc) / nen_kd])
            noi("")
            noi(f"  Moc tot nhat tren kiem dinh: PR-AUC {tot_moc:.4f}")

    # ---------------------------------------------------------------- ghi ket qua
    bang.sort(key=lambda r: -r[2])
    df = pd.DataFrame(bang, columns=["Mo hinh", "Tham so", "PR-AUC", "ROC-AUC",
                                     "Brier", "Lan so voi ty le nen"])
    df.to_csv(ra1, index=False, encoding="utf-8-sig", float_format="%.4f")
    noi("")
    noi("=" * 78)
    noi("BANG SO SANH TREN TAP KIEM DINH")
    noi(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    noi(f"  Da ghi: {ra1}")

    # ---------------------------------------------------------------- nguong
    p_tot = du_doan[tot[1]]
    pre, rec, nguong = precision_recall_curve(y_kd, p_tot)
    f1 = 2 * pre * rec / np.clip(pre + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    noi("")
    noi(f"Mo hinh tot nhat: {tot[1]}")
    noi(f"  Nguong F1 cao nhat tren kiem dinh: {nguong[i]:.3f}  "
        f"precision {pre[i]:.3f}  recall {rec[i]:.3f}  F1 {f1[i]:.3f}")
    pd.DataFrame([{"mo_hinh": tot[1], "nguong": nguong[i], "precision": pre[i],
                   "recall": rec[i], "f1": f1[i], "ty_le_nen_kiem_dinh": nen_kd}]).to_csv(
        os.path.join(WORK, f"mo_hinh_cay_nguong{HAU_TO}.csv"), index=False,
        encoding="utf-8-sig", float_format="%.4f")

    # ---------------------------------------------------------------- tam quan trong
    tqt = pd.DataFrame({"dac_trung": dt,
                        "lightgbm_gain": tot[2].feature_importance(importance_type="gain")})
    tqt = tqt.merge(tqt_rf, on="dac_trung", how="left")
    tqt["lightgbm_gain"] = tqt["lightgbm_gain"] / tqt["lightgbm_gain"].sum()
    tqt = tqt.sort_values("lightgbm_gain", ascending=False)
    tqt.to_csv(os.path.join(WORK, f"mo_hinh_cay_tam_quan_trong{HAU_TO}.csv"),
               index=False, encoding="utf-8-sig", float_format="%.5f")
    noi("")
    noi("Muoi dac trung manh nhat theo LightGBM gain:")
    for _, r in tqt.head(10).iterrows():
        noi(f"  {r['dac_trung']:<26} {100*r['lightgbm_gain']:5.1f}%")

    noi("")
    noi(f"Xong sau {time.time()-t0:.0f} giay.")


if __name__ == "__main__":
    main()
