#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
22_sinh_so_bai_bao.py - Sinh test_numbers.tex cho ban camera-ready.

KHONG cham tap kiem tra: diem tren tap kiem tra doc tu diem_tap_kiem_tra.csv
da luu trong lan chay duy nhat ngay 27/12. Mo hinh chi duoc huan luyen lai de
cham TAP KIEM DINH, phuc vu khop Platt/isotonic va chon nguong.

Chay:  KLTN_WORK=~/mnt/kltn_work python3 22_sinh_so_bai_bao.py <thu_muc_kiem_tra>
"""
import json, os, sys, datetime
import numpy as np, pandas as pd, duckdb, lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

GOC = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("KLTN_WORK", os.path.expanduser("~/kltn_work"))
PH = json.load(open(os.path.join(GOC, "chot_mo_hinh.json"), encoding="utf-8"))
DT = os.path.join(WORK, PH["du_lieu"]["tep_dac_trung"])
BO = PH["du_lieu"]["bo_cot"]
KHOA = ["user_session", "user_id", "t_start", "t_end", "tap", "bo_han"]
SO_VONG = int(PH["lightgbm"]["num_boost_round"])
C_LR = float(PH["mo_hinh_moc"]["C"])
THAM = {k: v for k, v in PH["lightgbm"].items()
        if not k.startswith("_") and k != "num_boost_round"}
B, HAT = 1000, 2026
LOGIT = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
noi = lambda *a: print(*a, flush=True)


def lay(con, tap):
    df = con.execute(f"SELECT * FROM '{DT}' WHERE tap = '{tap}' ORDER BY user_session").df()
    cot = [c for c in df.columns if c not in KHOA and c not in BO]
    X = df[cot].astype(np.float32).fillna(-1).to_numpy()
    y = (1 - df["bo_han"]).to_numpy()          # lop duong = hoan mua
    return df, X, y, df["user_id"].to_numpy(), cot


def ktc(y, p, u, n=B):
    r = np.random.default_rng(HAT)
    ng = np.unique(u)
    idx = {g: np.where(u == g)[0] for g in ng}
    out = []
    for _ in range(n):
        lay_g = r.choice(ng, len(ng), replace=True)
        ii = np.concatenate([idx[g] for g in lay_g])
        if len(np.unique(y[ii])) > 1:
            out.append(average_precision_score(y[ii], p[ii]))
    return np.percentile(out, [2.5, 97.5])


def ktc_hieu(y, pa, pb, u, n=B):
    r = np.random.default_rng(HAT)
    ng = np.unique(u)
    idx = {g: np.where(u == g)[0] for g in ng}
    out = []
    for _ in range(n):
        lay_g = r.choice(ng, len(ng), replace=True)
        ii = np.concatenate([idx[g] for g in lay_g])
        if len(np.unique(y[ii])) > 1:
            out.append(average_precision_score(y[ii], pa[ii]) -
                       average_precision_score(y[ii], pb[ii]))
    return np.percentile(out, [2.5, 97.5])


def main(thu_muc_kt):
    con = duckdb.connect()
    noi("Doc tap huan luyen va tap kiem dinh (KHONG cham tap kiem tra)...")
    dh, Xh, yh, uh, cot = lay(con, "huan_luyen")
    dk, Xk, yk, uk, _ = lay(con, "kiem_dinh")
    noi(f"  huan luyen {len(yh):,} | kiem dinh {len(yk):,} | {len(cot)} dac trung")

    # --- huan luyen de cham TAP KIEM DINH ---
    mo = lgb.train(THAM, lgb.Dataset(Xh, yh), num_boost_round=SO_VONG)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=C_LR, max_iter=5000)).fit(Xh, yh)
    pk = {"lgb": mo.predict(Xk), "lr": lr.predict_proba(Xk)[:, 1]}

    # --- diem tap kiem tra: DOC tu tep da luu ---
    tep = os.path.join(thu_muc_kt, "diem_tap_kiem_tra.csv")
    dd = pd.read_csv(tep, encoding="utf-8-sig")
    noi(f"Doc diem tap kiem tra: {tep} ({len(dd):,} dong)")
    y = (1 - dd["bo_han"]).to_numpy()
    u = dd["user_id"].to_numpy()
    d = {"lgb": dd["diem_lgb"].to_numpy(), "lr": dd["diem_lr"].to_numpy()}
    nen = y.mean()
    noi(f"  ty le nen (hoan mua) = {nen:.4f}")

    # --- ba duong co so dang luat: tinh tu dac trung tap kiem tra ---
    dt_kt = con.execute(
        f"SELECT user_session, ls_chua_tung_mua, gt_co_gio_ton FROM '{DT}' "
        f"WHERE tap = 'kiem_tra' ORDER BY user_session").df()
    dd2 = dd.merge(dt_kt, on="user_session", how="left")
    assert len(dd2) == len(dd), "merge dac trung khong khop"
    da_mua = (dd2["ls_chua_tung_mua"].fillna(1) == 0).to_numpy().astype(float)
    co_gio = (dd2["gt_co_gio_ton"].fillna(0) > 0).to_numpy().astype(float)
    luat = {"mua_truoc": da_mua, "gio_ton": co_gio,
            "hoac": np.maximum(da_mua, co_gio)}

    # --- hieu chinh khop tren TAP KIEM DINH ---
    pl = {k: LogisticRegression(C=1e6).fit(LOGIT(pk[k])[:, None], yk) for k in pk}
    iso = {k: IsotonicRegression(out_of_bounds="clip").fit(pk[k], yk) for k in pk}
    for k in list(d):
        d[k + "_platt"] = pl[k].predict_proba(LOGIT(d[k])[:, None])[:, 1]
        d[k + "_iso"] = iso[k].predict(d[k])

    # --- nguong F1 chon tren tap kiem dinh (cho hoi quy logistic) ---
    def nguong_f1(y_, p_):
        qs = np.quantile(p_, np.linspace(0.5, 0.999, 300))
        f1 = [(2 * ((y_[p_ >= t]).sum()) / max(( (p_ >= t).sum() + y_.sum() ), 1), t) for t in qs]
        return max(f1)[1]
    t_lr = nguong_f1(yk, pk["lr"])

    S = {}
    tr_hl = yh.mean()
    S["ConstBrier"] = f"{brier_score_loss(y, np.full(len(y), tr_hl)):.3f}"

    for ten, k in [("Lr", "lr"), ("Gb", "lgb")]:
        p = d[k]
        ap = average_precision_score(y, p)
        lo, hi = ktc(y, p, u)
        S[ten + "Ap"] = f"{ap:.3f}"
        S[ten + "ApCi"] = f"[{lo:.3f}, {hi:.3f}]"
        S[ten + "Roc"] = f"{roc_auc_score(y, p):.3f}"
        S[ten + "Brier"] = f"{brier_score_loss(y, p):.3f}"
        S[ten + "Ratio"] = f"{ap / nen:.2f}"
        n10 = int(round(0.10 * len(p)))
        top = np.argsort(-p)[:n10]
        S[ten + "PrecTen"] = f"{100 * y[top].mean():.1f}"
        S[ten + "LiftTen"] = f"{y[top].mean() / nen:.2f}"
        q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
        m = q == 9
        S[ten + "TopPred"] = f"{p[m].mean():.3f}"
        S[ten + "TopObs"] = f"{y[m].mean():.3f}"
        pp = d[k + "_platt"]
        S[ten + "PlTopPred"] = f"{pp[m].mean():.3f}"
        S[ten + "PlBrier"] = f"{brier_score_loss(y, pp):.3f}"
        S[ten + "IsoBrier"] = f"{brier_score_loss(y, d[k + '_iso']):.3f}"
        # nguoi dung moi va cu
        cu = np.isin(u, uh)
        for nhan, m2 in [("Ret", cu), ("New", ~cu)]:
            if m2.sum() > 0 and len(np.unique(y[m2])) > 1:
                S[ten + nhan + "Ratio"] = f"{average_precision_score(y[m2], p[m2]) / y[m2].mean():.2f}"

    ap_l, ap_g = average_precision_score(y, d["lr"]), average_precision_score(y, d["lgb"])
    lo, hi = ktc_hieu(y, d["lgb"], d["lr"], u)
    S["DiffAp"] = f"{ap_g - ap_l:+.3f}"
    S["DiffApCi"] = f"[{lo:+.3f}, {hi:+.3f}]"

    # duong co so tot nhat trong ba luat
    tot = max(luat, key=lambda k2: average_precision_score(y, luat[k2]))
    pr = luat[tot]
    lo, hi = ktc(y, pr, u)
    S["RuAp"] = f"{average_precision_score(y, pr):.3f}"
    S["RuApCi"] = f"[{lo:.3f}, {hi:.3f}]"
    S["RuRoc"] = f"{roc_auc_score(y, pr):.3f}"
    S["RuBrier"] = f"{brier_score_loss(y, pr):.3f}"
    noi(f"  duong co so manh nhat: {tot}")

    sel = d["lr"] >= t_lr
    S["LrThrРrec"] = None
    S["LrThrPrec"] = f"{100 * y[sel].mean():.1f}" if sel.sum() else "0.0"
    S["LrThrRec"] = f"{100 * y[sel].sum() / y.sum():.1f}"
    S.pop("LrThrРrec", None)

    ra = os.path.join(WORK, "camera_ready")
    os.makedirs(ra, exist_ok=True)
    f = os.path.join(ra, "test_numbers.tex")
    with open(f, "w", encoding="utf-8") as o:
        o.write(f"% Sinh tu 22_sinh_so_bai_bao.py, {datetime.datetime.now():%Y-%m-%d %H:%M}\n")
        o.write("% Diem tap kiem tra doc tu diem_tap_kiem_tra.csv (lan chay 27/12), KHONG chay lai\n")
        for k in sorted(S):
            o.write(f"\\settestnum{{{k}}}{{{S[k]}}}\n")
    noi(f"\nDa ghi {len(S)} macro vao {f}")
    for k in sorted(S):
        noi(f"  {k:<16} {S[k]}")


if __name__ == "__main__":
    main(sys.argv[1])
