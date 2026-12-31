#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Danh gia MOT LAN DUY NHAT tren tap kiem tra, theo phieu chot ban 3.1.

Moi lua chon da chot tren tap kiem dinh. Script nay khong chon gi ca: no doc
chot_mo_hinh.json, huan luyen lai bang dung tham so da ghi, roi bao cac chi so
trong danh sach chi_so_tap_kiem_tra.

Khac 16_chot_rq2.py o hai cho quan trong:
  - So vong LightGBM lay tu phieu (num_boost_round) va KHONG dung dung som,
    vi dung som can mot tap de theo doi, ma tap kiem tra thi khong duoc dung
    vao viec do.
  - Ghi them diem tung gio ra tep, theo K6-24.12.26 muc 2.1 bo sung 3.

Chay:  KLTN_WORK=... python3 20_chay_tap_kiem_tra.py
Ket qua vao thu muc kiem_tra_<ngay-gio> trong KLTN_WORK.
"""
import hashlib, json, os, sys, time
from datetime import datetime

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WORK = os.environ.get("KLTN_WORK", ".")
GOC = os.path.dirname(os.path.abspath(__file__))
CAU_HINH = os.environ.get("KLTN_CAU_HINH", os.path.join(GOC, "chot_mo_hinh.json"))
with open(CAU_HINH, encoding="utf-8") as f:
    PHIEU = json.load(f)

DT = os.path.join(WORK, PHIEU["du_lieu"]["tep_dac_trung"])
KHOA = ["user_session", "user_id", "t_start", "t_end", "tap", "bo_han"]
BO = list(PHIEU["du_lieu"]["bo_cot"])
HAT = int(PHIEU["chi_so_tap_kiem_tra"]["bootstrap"]["hat_giong"])
SO_LAN = int(PHIEU["chi_so_tap_kiem_tra"]["bootstrap"]["so_lan"])
SO_VONG = int(PHIEU["lightgbm"]["num_boost_round"])
C_LR = float(PHIEU["mo_hinh_moc"]["C"])
NGUONG = PHIEU["nguong"]

LGB_THAM = {k: v for k, v in PHIEU["lightgbm"].items()
            if not k.startswith("_") and k != "num_boost_round"}
LGB_THAM["verbosity"] = -1

# KLTN_TAP_THU=1 chay y het nhung tren tap kiem dinh, de kiem script truoc.
# Khong cham tap kiem tra, nen khong tinh la lan chay duy nhat.
THU = os.environ.get("KLTN_TAP_THU") == "1"
TAP_DANH_GIA = "kiem_dinh" if THU else "kiem_tra"

RA = os.path.join(WORK, ("thu_kiem_dinh_" if THU else "kiem_tra_")
                  + datetime.now().strftime("%Y%m%d-%H%M%S"))
os.makedirs(RA, exist_ok=True)
NHAT_KY = open(os.path.join(RA, "nhat_ky.txt"), "w", encoding="utf-8")


def noi(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    NHAT_KY.write(s + "\n")
    NHAT_KY.flush()


def vn(n):
    return f"{n:,}".replace(",", ".")


def kiem_bam():
    h = hashlib.sha256()
    with open(DT, "rb") as f:
        for kh in iter(lambda: f.read(1 << 20), b""):
            h.update(kh)
    that, cho = h.hexdigest(), PHIEU["du_lieu"]["sha256"]
    if that != cho:
        sys.exit("[DUNG] Tep dac trung khong khop phieu chot.\n"
                 f"  phieu ghi : {cho}\n  tep that  : {that}")
    noi(f"SHA-256 tep dac trung khop phieu: {that[:16]}...")


def tai():
    con = duckdb.connect()
    con.execute("PRAGMA threads=3")
    cols = [r[0] for r in con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{DT}')").fetchall()]
    dt = [c for c in cols if c not in KHOA and c not in BO]

    def lay(ten, kem_khoa=False):
        cot_them = "user_session, user_id, " if kem_khoa else "user_id, "
        d = con.execute(f"""SELECT {cot_them}{', '.join(dt)}, bo_han
            FROM read_parquet('{DT}') WHERE tap = '{ten}'""").df()
        X = d[dt].fillna(-1).to_numpy(dtype=np.float32)
        y = (d["bo_han"] == 0).astype(int).to_numpy()
        return X, y, d

    X_hl, y_hl, _ = lay("huan_luyen")
    X_kt, y_kt, d_kt = lay(TAP_DANH_GIA, kem_khoa=True)
    con.close()
    return dt, X_hl, y_hl, X_kt, y_kt, d_kt


def boot_pr(y, p, u, so_lan, hat):
    """Bootstrap PR-AUC theo nguoi dung: rut co hoan lai dung so nguoi dung."""
    rng = np.random.default_rng(hat)
    thu_tu = np.argsort(u, kind="stable")
    nguoi, dau, dem = np.unique(u[thu_tu], return_index=True, return_counts=True)
    n_ng, ra = len(nguoi), []
    for _ in range(so_lan):
        chon = rng.integers(0, n_ng, n_ng)
        c = dem[chon]
        bu = np.repeat(dau[chon] - np.concatenate(([0], np.cumsum(c)[:-1])), c)
        idx = thu_tu[bu + np.arange(int(c.sum()))]
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        ra.append(average_precision_score(yy, p[idx]))
    return np.array(ra)


def boot_chenh(y, pa, pb, u, so_lan, hat):
    rng = np.random.default_rng(hat)
    thu_tu = np.argsort(u, kind="stable")
    nguoi, dau, dem = np.unique(u[thu_tu], return_index=True, return_counts=True)
    n_ng, ra = len(nguoi), []
    for _ in range(so_lan):
        chon = rng.integers(0, n_ng, n_ng)
        c = dem[chon]
        bu = np.repeat(dau[chon] - np.concatenate(([0], np.cumsum(c)[:-1])), c)
        idx = thu_tu[bu + np.arange(int(c.sum()))]
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        ra.append(average_precision_score(yy, pa[idx])
                  - average_precision_score(yy, pb[idx]))
    return np.array(ra)


def hieu_chinh(y, p, so_nhom=10):
    """Chan va do doc hieu chinh, uoc luong tren thang log-odds."""
    eps = 1e-6
    lo = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    mh = LogisticRegression(C=1e6, max_iter=2000)
    mh.fit(lo.reshape(-1, 1), y)
    doc = float(mh.coef_[0][0])
    chan = float(mh.intercept_[0])
    vien = np.quantile(p, np.linspace(0, 1, so_nhom + 1))
    vien[0], vien[-1] = -np.inf, np.inf
    nhom = pd.cut(p, vien, labels=False, duplicates="drop")
    bang = pd.DataFrame({"nhom": nhom, "y": y, "p": p}).groupby("nhom").agg(
        so_gio=("y", "size"), du_doan=("p", "mean"), thuc_te=("y", "mean"))
    bang["lech"] = bang["du_doan"] - bang["thuc_te"]
    return chan, doc, bang


def nhom_dau(y, p, ty_le):
    """Precision va recall khi lay dung ty_le so gio co diem cao nhat."""
    k = int(round(len(p) * ty_le))
    nguong = np.sort(p)[::-1][k - 1]
    chon = p >= nguong
    tp = int((y[chon] == 1).sum())
    return (tp / max(int(chon.sum()), 1), tp / max(int(y.sum()), 1),
            float(nguong), int(chon.sum()))


def tai_nguong(y, p, t):
    chon = p >= t
    tp = int((y[chon] == 1).sum())
    pre = tp / max(int(chon.sum()), 1)
    rec = tp / max(int(y.sum()), 1)
    f1 = 2 * pre * rec / (pre + rec) if (pre + rec) > 0 else 0.0
    return pre, rec, f1, float(chon.mean())


def main():
    t0 = time.time()
    if THU:
        noi("=== CHAY THU TREN TAP KIEM DINH (khong cham tap kiem tra) ===")
        noi("    Muc dich: kiem script. Ket qua phai khop phieu chot ban 3.1.")
    else:
        noi("=== DANH GIA MOT LAN TREN TAP KIEM TRA ===")
    noi(f"Phieu chot ban {PHIEU['_ban']}, ngay chot {PHIEU['_ngay_chot']}")
    noi(f"Tep cau hinh: {CAU_HINH}")
    noi(f"Thu muc ket qua: {RA}")
    noi("")
    kiem_bam()

    dt, X_hl, y_hl, X_kt, y_kt, d_kt = tai()
    u_kt = d_kt["user_id"].to_numpy()
    noi(f"Huan luyen {vn(len(y_hl))} gio | kiem tra {vn(len(y_kt))} gio "
        f"cua {vn(len(np.unique(u_kt)))} nguoi dung | {len(dt)} dac trung")
    noi(f"Ty le nen tap kiem tra: {y_kt.mean():.4f}")
    noi(f"LightGBM {SO_VONG} vong co dinh, khong dung som | hoi quy logistic C = {C_LR}")
    noi("")

    # ---- huan luyen
    tap_hl = lgb.Dataset(X_hl, label=y_hl, feature_name=dt, free_raw_data=False)
    mo = lgb.train(LGB_THAM, tap_hl, num_boost_round=SO_VONG)
    p_lgb = mo.predict(X_kt)
    mh = make_pipeline(StandardScaler(),
                       LogisticRegression(C=C_LR, max_iter=2000, n_jobs=-1))
    mh.fit(X_hl, y_hl)
    p_lr = mh.predict_proba(X_kt)[:, 1]

    # ---- bo sung 3: diem tung gio
    tep_diem = os.path.join(RA, "diem_tap_kiem_tra.csv")
    pd.DataFrame({"user_session": d_kt["user_session"], "user_id": d_kt["user_id"],
                  "bo_han": d_kt["bo_han"], "diem_lgb": p_lgb, "diem_lr": p_lr}
                 ).to_csv(tep_diem, index=False, encoding="utf-8-sig")
    noi(f"Da ghi diem tung gio: {os.path.basename(tep_diem)} ({vn(len(p_lgb))} dong)")
    noi("")

    # ---- chi so chinh
    hang = []
    for ten, p in [("LightGBM", p_lgb), ("Hoi quy logistic", p_lr)]:
        hang.append({"mo_hinh": ten,
                     "PR_AUC": round(average_precision_score(y_kt, p), 4),
                     "ROC_AUC": round(roc_auc_score(y_kt, p), 4),
                     "Brier": round(brier_score_loss(y_kt, p), 4)})
    hang.append({"mo_hinh": "Ty le nen", "PR_AUC": round(y_kt.mean(), 4),
                 "ROC_AUC": 0.5,
                 "Brier": round(brier_score_loss(y_kt, np.full_like(p_lgb, y_kt.mean())), 4)})
    b1 = pd.DataFrame(hang)
    noi("--- Chi so chinh ---")
    noi(b1.to_string(index=False))
    b1.to_csv(os.path.join(RA, "chi_so_chinh.csv"), index=False, encoding="utf-8-sig")
    noi("")

    # ---- nhom diem cao, cach xep hang (chinh)
    noi("--- Lay theo thu hang (cach chinh) ---")
    h2 = []
    for ten, p in [("LightGBM", p_lgb), ("Hoi quy logistic", p_lr)]:
        for ty in (0.10, 0.20):
            pre, rec, ng, n = nhom_dau(y_kt, p, ty)
            h2.append({"mo_hinh": ten, "nhom": f"top {int(ty*100)}%", "so_gio": n,
                       "nguong_tuong_ung": round(ng, 4),
                       "precision": round(pre, 4), "recall": round(rec, 4),
                       "lift": round(pre / y_kt.mean(), 3)})
            noi(f"  {ten:<18} top {int(ty*100):>2}%  {vn(n):>7} gio  "
                f"precision {pre:.4f}  recall {rec:.4f}  lift {pre/y_kt.mean():.3f}")
    pd.DataFrame(h2).to_csv(os.path.join(RA, "nhom_diem_cao.csv"),
                            index=False, encoding="utf-8-sig")
    noi("")

    # ---- nguong da chot (cach phu)
    noi("--- Dung nguong da chot tren tap kiem dinh (cach phu) ---")
    h3 = []
    for nhan, t in [("f1_cao_nhat", NGUONG["f1_cao_nhat"]),
                    ("cat_10_phan_tram", NGUONG["cat_10_phan_tram"]),
                    ("cat_20_phan_tram", NGUONG["cat_20_phan_tram"])]:
        for ten, p in [("LightGBM", p_lgb), ("Hoi quy logistic", p_lr)]:
            pre, rec, f1, ty = tai_nguong(y_kt, p, t)
            h3.append({"nguong": nhan, "gia_tri": t, "mo_hinh": ten,
                       "precision": round(pre, 4), "recall": round(rec, 4),
                       "F1": round(f1, 4), "ty_le_gio_vuot_nguong": round(ty, 4)})
            noi(f"  {nhan:<18} {t:.4f}  {ten:<18} precision {pre:.4f}  "
                f"recall {rec:.4f}  F1 {f1:.4f}  vuot nguong {ty:.4f}")
    pd.DataFrame(h3).to_csv(os.path.join(RA, "theo_nguong_da_chot.csv"),
                            index=False, encoding="utf-8-sig")
    noi("")

    # ---- hieu chinh
    noi("--- Hieu chinh xac suat ---")
    h4 = []
    for ten, p in [("LightGBM", p_lgb), ("Hoi quy logistic", p_lr)]:
        chan, doc, bang = hieu_chinh(y_kt, p)
        lech_max = float(bang["lech"].abs().max())
        h4.append({"mo_hinh": ten, "chan": round(chan, 4), "do_doc": round(doc, 4),
                   "lech_lon_nhat_10_nhom": round(lech_max, 4)})
        noi(f"  {ten:<18} chan {chan:+.4f}  do doc {doc:.4f}  "
            f"lech lon nhat {lech_max:.4f}")
        bang.round(4).to_csv(
            os.path.join(RA, f"hieu_chinh_{ten.split()[0].lower()}.csv"),
            encoding="utf-8-sig")
    pd.DataFrame(h4).to_csv(os.path.join(RA, "hieu_chinh_he_so.csv"),
                            index=False, encoding="utf-8-sig")
    noi("")

    # ---- bootstrap theo nguoi dung
    noi(f"--- Bootstrap theo nguoi dung, {vn(SO_LAN)} lan, hat giong {HAT} ---")
    h5 = []
    for ten, p in [("LightGBM", p_lgb), ("Hoi quy logistic", p_lr)]:
        t = time.time()
        d = boot_pr(y_kt, p, u_kt, SO_LAN, HAT)
        lo, hi = np.percentile(d, [2.5, 97.5])
        diem = average_precision_score(y_kt, p)
        h5.append({"dai_luong": f"PR-AUC {ten}", "uoc_luong_toan_mau": round(diem, 4),
                   "ktc_duoi": round(lo, 4), "ktc_tren": round(hi, 4), "so_lan": len(d)})
        noi(f"  PR-AUC {ten:<18} {diem:.4f}  KTC 95% [{lo:.4f}, {hi:.4f}]  "
            f"({time.time()-t:.0f}s)")
    t = time.time()
    d = boot_chenh(y_kt, p_lgb, p_lr, u_kt, SO_LAN, HAT)
    lo, hi = np.percentile(d, [2.5, 97.5])
    diem = average_precision_score(y_kt, p_lgb) - average_precision_score(y_kt, p_lr)
    h5.append({"dai_luong": "LightGBM tru hoi quy logistic",
               "uoc_luong_toan_mau": round(diem, 4),
               "ktc_duoi": round(lo, 4), "ktc_tren": round(hi, 4), "so_lan": len(d)})
    noi(f"  Chenh lech LGB tru LR     {diem:+.4f}  KTC 95% [{lo:+.4f}, {hi:+.4f}]  "
        f"({time.time()-t:.0f}s)")
    pd.DataFrame(h5).to_csv(os.path.join(RA, "bootstrap_ktc.csv"),
                            index=False, encoding="utf-8-sig")

    noi("")
    noi(f"Xong sau {time.time()-t0:.0f} giay. Moi tep nam trong {RA}")
    NHAT_KY.close()


if __name__ == "__main__":
    main()
