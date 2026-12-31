#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10_mo_hinh_moc.py - Mo hinh moc cho cong kiem tra 26/11, theo muc 5
cua G-22.11.26.

Yeu cau cua Thay, lam dung tung chu:
  - Mot QUY TAC DON GIAN lam moc (vi du: du doan hoan mua neu khach da
    tung mua truoc do, hoac neu co gio ton tu phien truoc).
  - LOGISTIC REGRESSION: chuan hoa dac trung; chon muc dieu chuan tren
    TAP KIEM DINH.
  - KHONG dung class_weight, de giu xac suat duoc hieu chinh. Mat can
    bang xu ly bang cach chon nguong SAU.
  - Thuoc do: PR-AUC voi lop duong la HOAN MUA, ghi kem ty le nen cua
    lop nay tren tap kiem tra; ROC-AUC; Brier; bieu do hieu chinh.
  - TAP KIEM TRA CHI DUNG MOT LAN, sau khi da chon xong moi thu tren
    tap kiem dinh.

Script tuan thu dieu cuoi bang cach tach hai giai doan ro rang: moi
lua chon xong o giai doan 1 moi duoc cham vao tap kiem tra o giai
doan 2.

Chay:  python3 10_mo_hinh_moc.py
Ra:    mo_hinh_moc_kiem_dinh.csv, mo_hinh_moc_kiem_tra.csv,
       Figs/fig_calibration.pdf (va .png)
"""

import os
import sys

try:
    import duckdb
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import (average_precision_score, roc_auc_score,
                                 brier_score_loss)
except ImportError as e:
    sys.exit(f"Thieu thu vien: {e.name}. "
             "Chay: pip install duckdb numpy pandas matplotlib scikit-learn")

WORK = os.environ.get("KLTN_WORK", os.path.expanduser("~/kltn_work"))
DT = os.environ.get("KLTN_DAC_TRUNG",
                    os.path.join(WORK, "parquet", "dac_trung.parquet"))
# Hau to gan vao ten tep ket qua, de chay tren hai bo dac trung ma
# khong de len nhau. Vi du HAU_TO="_cu".
HAU_TO = os.environ.get("KLTN_HAU_TO", "")
FIGS = os.path.join(WORK, "Figs")
KHOA = ["user_session", "user_id", "t_start", "t_end", "tap", "bo_han"]
# tp_so_sp_con_gio trung khit tung dong voi tp_so_sp_them_gio (cot nhan dem
# gop ca san pham da bi xoa), nen bo di: con 25 dac trung phan biet duoc.
BO = ["tp_so_sp_con_gio"]
LUOI_C = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]


def noi(*a):
    print(*a, flush=True)


def vn(n):
    return f"{n:,}".replace(",", ".")


def do_het(y, p):
    """PR-AUC (lop duong = hoan mua), ROC-AUC, Brier."""
    return (average_precision_score(y, p), roc_auc_score(y, p),
            brier_score_loss(y, p))


def main():
    if not os.path.exists(DT):
        sys.exit(f"Khong thay {DT}. Chay 09_dac_trung.py truoc.")
    os.makedirs(FIGS, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")

    cols = [r[0] for r in con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{DT}')").fetchall()]
    dt = [c for c in cols if c not in KHOA and c not in BO]

    def lay(ten):
        d = con.execute(f"""SELECT {', '.join(dt)}, bo_han
            FROM read_parquet('{DT}') WHERE tap = '{ten}'""").df()
        # Lop duong = HOAN MUA = bo_han 0 (diem 11, muc 4.2)
        return d[dt].fillna(-1).to_numpy(), (d["bo_han"] == 0).astype(int).to_numpy(), d

    X_hl, y_hl, d_hl = lay("huan_luyen")
    X_kd, y_kd, d_kd = lay("kiem_dinh")

    noi("Mo hinh moc - lop duong la HOAN MUA")
    noi(f"  Huan luyen: {vn(len(y_hl))} gio, ty le nen {100*y_hl.mean():.2f}%")
    noi(f"  Kiem dinh : {vn(len(y_kd))} gio, ty le nen {100*y_kd.mean():.2f}%")
    noi(f"  {len(dt)} dac trung")

    # ==================================================================
    # GIAI DOAN 1 - chi dung tap huan luyen va tap kiem dinh
    # ==================================================================
    noi("")
    noi("=" * 72)
    noi("GIAI DOAN 1. Chon mo hinh tren TAP KIEM DINH (chua cham kiem tra)")
    noi("=" * 72)
    bang = []

    # --- Quy tac don gian ---
    # Xac suat cua quy tac = ty le hoan mua cua tung nhanh, DO TREN TAP
    # HUAN LUYEN. Nho vay quy tac cung cho xac suat hieu chinh duoc,
    # so Brier moi co nghia.
    i_mua = dt.index("ls_chua_tung_mua")
    i_ton = dt.index("gt_co_gio_ton")
    quy_tac = {
        "QT1 da tung mua truoc do": (X_hl[:, i_mua] == 0, X_kd[:, i_mua] == 0),
        "QT2 co gio ton tu phien truoc": (X_hl[:, i_ton] == 1, X_kd[:, i_ton] == 1),
        "QT3 QT1 hoac QT2": ((X_hl[:, i_mua] == 0) | (X_hl[:, i_ton] == 1),
                             (X_kd[:, i_mua] == 0) | (X_kd[:, i_ton] == 1)),
    }
    for ten, (m_hl, m_kd) in quy_tac.items():
        p_dung = y_hl[m_hl].mean() if m_hl.any() else y_hl.mean()
        p_sai = y_hl[~m_hl].mean() if (~m_hl).any() else y_hl.mean()
        p_kd = np.where(m_kd, p_dung, p_sai)
        pr, roc, br = do_het(y_kd, p_kd)
        bang.append((ten, "", pr, roc, br, m_kd.mean()))
        noi(f"  {ten:<32} PR {pr:.4f}  ROC {roc:.4f}  Brier {br:.4f}"
            f"  (bat {100*m_kd.mean():.1f}% so gio)")

    # --- Logistic Regression, chon C tren tap kiem dinh ---
    noi("")
    noi("  Logistic Regression, khong class_weight, chon C tren kiem dinh:")
    # K4-19.12.26 muc 3 bo sung 5: khi cac gia tri C chenh PR-AUC duoi
    # NGUONG_HOA thi coi nhu bang nhau va chon C NHO NHAT trong nhom do.
    # Muc dich khong phai lay PR-AUC cao nhat ma la de C khong nhay giua
    # cac lan chay khi duong PR-AUC theo C gan nhu phang: lay max thi mot
    # thay doi o chu so thu sau cung du doi C.
    NGUONG_HOA = 0.001
    ket = []
    for C in LUOI_C:
        mh = make_pipeline(StandardScaler(),
                           LogisticRegression(C=C, max_iter=2000, n_jobs=-1))
        mh.fit(X_hl, y_hl)
        p = mh.predict_proba(X_kd)[:, 1]
        pr, roc, br = do_het(y_kd, p)
        bang.append((f"Logistic Regression", f"C={C}", pr, roc, br, np.nan))
        ket.append((C, pr, mh))
        noi(f"    C = {C:<6} PR {pr:.4f}  ROC {roc:.4f}  Brier {br:.4f}")

    pr_tot = max(k[1] for k in ket)
    gan_hoa = [k for k in ket if pr_tot - k[1] < NGUONG_HOA]
    C_chon, pr_kd, mh_chon = min(gan_hoa, key=lambda k: k[0])
    C_tot = max(ket, key=lambda k: k[1])[0]
    noi("")
    noi(f"    C co PR-AUC cao nhat    : {C_tot} (PR {pr_tot:.6f})")
    noi(f"    Nhom chenh duoi {NGUONG_HOA}  : {[k[0] for k in gan_hoa]}")
    noi(f"    Quy tac chon C nho nhat : C = {C_chon} (PR {pr_kd:.6f}, "
        f"kem C tot nhat {pr_tot - pr_kd:.6f})")
    noi("")
    noi(f"  CHON: Logistic Regression C = {C_chon}, PR-AUC kiem dinh {pr_kd:.4f}")
    noi(f"  Ty le nen kiem dinh = {y_kd.mean():.4f}, "
        f"gap {pr_kd / y_kd.mean():.2f} lan")

    # He so cua mo hinh da chon, tren dac trung DA CHUAN HOA. Co so sanh
    # duoc giua cac dac trung vi StandardScaler dua chung ve cung thang do.
    hs = mh_chon.named_steps["logisticregression"].coef_[0]
    ten_ra = os.path.join(WORK, f"mo_hinh_moc_he_so{HAU_TO}.csv")
    (pd.DataFrame({"dac_trung": dt, "he_so": hs})
       .assign(do_lon=lambda d: d.he_so.abs())
       .sort_values("do_lon", ascending=False)
       .drop(columns="do_lon")
       .to_csv(ten_ra, index=False, encoding="utf-8-sig"))
    noi(f"  Da ghi he so: {ten_ra}")
    noi("  Nam he so duong manh nhat:")
    for _, r in (pd.DataFrame({"d": dt, "h": hs})
                 .sort_values("h", ascending=False).head(5).iterrows()):
        noi(f"    {r.d:<28} {r.h:+.4f}")
    noi("  Ba he so am manh nhat:")
    for _, r in (pd.DataFrame({"d": dt, "h": hs})
                 .sort_values("h").head(3).iterrows()):
        noi(f"    {r.d:<28} {r.h:+.4f}")

    pd.DataFrame(bang, columns=["Mo hinh", "Tham so", "PR-AUC", "ROC-AUC",
                                "Brier", "Ty le gio duoc bat"]).to_csv(
        os.path.join(WORK, f"mo_hinh_moc_kiem_dinh{HAU_TO}.csv"),
        index=False, encoding="utf-8-sig")
    noi("  Da ghi: " + os.path.join(WORK, f"mo_hinh_moc_kiem_dinh{HAU_TO}.csv"))

    # --- Chon nguong tren tap kiem dinh (mat can bang xu ly o day) ---
    p_kd = mh_chon.predict_proba(X_kd)[:, 1]
    ng = np.linspace(0.05, 0.60, 56)
    f1 = []
    for t in ng:
        d = p_kd >= t
        tp = (d & (y_kd == 1)).sum()
        pre = tp / max(d.sum(), 1)
        rec = tp / max((y_kd == 1).sum(), 1)
        f1.append(0 if pre + rec == 0 else 2 * pre * rec / (pre + rec))
    t_chon = float(ng[int(np.argmax(f1))])
    noi(f"  Nguong chon tren kiem dinh (F1 lon nhat): {t_chon:.3f}, "
        f"F1 = {max(f1):.4f}")

    # ==================================================================
    # Chan tay: dat KLTN_BO_QUA_KIEM_TRA=1 de dung lai sau tap kiem dinh.
    # Dung khi chay lai de so sanh dinh nghia dac trung, vi tap kiem tra
    # chi duoc cham mot lan sau khi da chot moi lua chon (G-30.10.26 muc 5.2).
    if os.environ.get("KLTN_BO_QUA_KIEM_TRA") == "1":
        noi("")
        noi("DUNG LAI SAU TAP KIEM DINH: KLTN_BO_QUA_KIEM_TRA=1.")
        noi("Tap kiem tra khong bi cham trong lan chay nay.")
        return

    # GIAI DOAN 2 - cham vao tap kiem tra, DUNG MOT LAN
    # ==================================================================
    noi("")
    noi("=" * 72)
    noi("GIAI DOAN 2. Danh gia TAP KIEM TRA - mot lan duy nhat")
    noi("=" * 72)
    X_kt, y_kt, _ = lay("kiem_tra")
    nen_kt = y_kt.mean()
    p_kt = mh_chon.predict_proba(X_kt)[:, 1]
    pr, roc, br = do_het(y_kt, p_kt)

    d = p_kt >= t_chon
    tp = int((d & (y_kt == 1)).sum())
    pre = tp / max(d.sum(), 1)
    rec = tp / max((y_kt == 1).sum(), 1)
    f1_kt = 0 if pre + rec == 0 else 2 * pre * rec / (pre + rec)

    noi(f"  So gio          : {vn(len(y_kt))}")
    noi(f"  Ty le nen lop duong (hoan mua): {100*nen_kt:.2f}%")
    noi(f"  PR-AUC          : {pr:.4f}   (gap {pr/nen_kt:.2f} lan ty le nen)")
    noi(f"  ROC-AUC         : {roc:.4f}")
    noi(f"  Brier           : {br:.4f}")
    noi(f"  Tai nguong {t_chon:.3f}: precision {pre:.4f}, recall {rec:.4f}, "
        f"F1 {f1_kt:.4f}")

    with open(os.path.join(WORK, f"mo_hinh_moc_kiem_tra{HAU_TO}.csv"), "w",
              encoding="utf-8-sig") as f:
        f.write("Chi tieu,Gia tri\n")
        for k, v in [("So gio", len(y_kt)), ("Ty le nen lop duong", nen_kt),
                     ("PR-AUC", pr), ("Lan so voi ty le nen", pr / nen_kt),
                     ("ROC-AUC", roc), ("Brier", br), ("Nguong", t_chon),
                     ("Precision", pre), ("Recall", rec), ("F1", f1_kt),
                     ("C da chon", C_chon)]:
            f.write(f"{k},{v}\n")
    noi("  Da ghi: " + os.path.join(WORK, f"mo_hinh_moc_kiem_tra{HAU_TO}.csv"))

    # --- Bieu do hieu chinh ---
    ve_hieu_chinh(y_kt, p_kt, nen_kt, br)


def ve_hieu_chinh(y, p, nen, br):
    plt.rcParams.update({"font.size": 11, "figure.dpi": 150,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    # Chia theo phan vi de moi o co so luong gan bang nhau.
    k = 10
    canh = np.unique(np.quantile(p, np.linspace(0, 1, k + 1)))
    o = np.clip(np.digitize(p, canh[1:-1]), 0, len(canh) - 2)
    xs, ys, ns = [], [], []
    for i in range(len(canh) - 1):
        m = o == i
        if m.sum() >= 30:
            xs.append(p[m].mean()); ys.append(y[m].mean()); ns.append(int(m.sum()))

    fig, a1 = plt.subplots(figsize=(5.8, 3.0))
    lim = max(max(xs), max(ys)) * 1.1
    a1.plot([0, lim], [0, lim], ls="--", lw=1, color="#888",
            label="Perfect calibration")
    a1.plot(xs, ys, "o-", color="#3b6fa0", lw=1.6, ms=5,
            label="Logistic regression")
    a1.axhline(nen, color="#b4504f", lw=1, ls=":",
               label=f"Base rate ({nen:.3f})")
    a1.set_xlabel("Mean predicted probability")
    a1.set_ylabel("Observed fraction of deferrals")
    a1.set_xlim(0, lim); a1.set_ylim(0, lim)
    a1.legend(frameon=False, fontsize=10, loc="center left",
              bbox_to_anchor=(1.02, 0.5))
    a1.grid(axis="y", lw=0.4, color="#e4e4e4")

    fig.tight_layout()
    for duoi in ("pdf", "png"):
        ra = os.path.join(FIGS, f"fig_calibration.{duoi}")
        fig.savefig(ra, bbox_inches="tight")
        noi(f"  {ra}")
    plt.close(fig)
    noi("")
    noi("  So gio moi o cua bieu do: " + ", ".join(str(x) for x in ns))


if __name__ == "__main__":
    main()
