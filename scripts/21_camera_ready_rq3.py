#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
21_camera_ready_rq3.py - Danh gia mo hinh cho ban camera-ready (Paper 339).

  kiemdinh   chi dung tap huan luyen va tap kiem dinh. Khong cham tap kiem tra.
  thu        chay thu ma cua buoc kiemtra tren tap kiem dinh
  kiemtra    CHAY MOT LAN DUY NHAT, sau khi phieu chot 3.1 da gui Thay
             (K6-24.12.26 muc 2.3). Can bien KLTN_XAC_NHAN_PHIEU_31=1.
             Xuat diem_tap_kiem_tra.csv va test_numbers.tex cho ban thao.

Mo hinh, C, so vong, nguong: doc tu chot_mo_hinh.json, khong chon lai o day.
Bo sung so voi phieu: hieu chinh Platt va isotonic (khop tren tap kiem dinh),
precision/recall/lift theo ngan sach, tach nguoi dung moi va cu.
"""
import json, os, sys, datetime, hashlib
import numpy as np, pandas as pd, duckdb, lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

GOC = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("KLTN_WORK", os.path.expanduser("~/kltn_work"))
PH = json.load(open(os.path.join(GOC, "chot_mo_hinh.json"), encoding="utf-8"))
DT = os.path.join(WORK, PH["du_lieu"]["tep_dac_trung"])
RA = os.path.join(WORK, "camera_ready"); os.makedirs(RA, exist_ok=True)
KHOA = ["user_session", "user_id", "t_start", "t_end", "tap", "bo_han"]
BO = PH["du_lieu"]["bo_cot"]
B, HAT = PH["chi_so_tap_kiem_tra"]["bootstrap"]["so_lan"], PH["chi_so_tap_kiem_tra"]["bootstrap"]["hat_giong"]
NGAN_SACH = [0.05, 0.10, 0.20, 0.30]
LOGIT = lambda p: np.log(np.clip(p, 1e-6, 1-1e-6) / (1 - np.clip(p, 1e-6, 1-1e-6)))


def noi(*a): print(*a, flush=True)


def kiem_bam():
    h = hashlib.sha256(open(DT, "rb").read()).hexdigest()
    if h != PH["du_lieu"]["sha256"]:
        sys.exit("[DUNG] Tep dac trung khong khop phieu chot: " + h)


def lay(con, ten):
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM '{DT}'").fetchall()]
    dt = [c for c in cols if c not in KHOA and c not in BO]
    d = con.execute(f"SELECT user_session, user_id, {', '.join(dt)}, bo_han FROM '{DT}' WHERE tap='{ten}'").df()
    return dt, d[dt].fillna(-1).to_numpy(np.float32), (d.bo_han == 0).astype(int).to_numpy(), \
        d.user_id.to_numpy(), d.user_session.to_numpy()


def khop(dt, X, y):
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=float(PH["mo_hinh_moc"]["C"]), max_iter=2000))
    lr.fit(X, y)
    th = {k: v for k, v in PH["lightgbm"].items() if not k.startswith("_") and k != "num_boost_round"}
    th["verbosity"] = -1
    gb = lgb.train(th, lgb.Dataset(X, label=y, feature_name=dt), num_boost_round=PH["lightgbm"]["num_boost_round"])
    return lr, gb


def chi_so(y, p):
    r = dict(ap=average_precision_score(y, p), roc=roc_auc_score(y, p), brier=brier_score_loss(y, p))
    o = np.argsort(-p, kind="stable")
    for b in NGAN_SACH:
        k = int(round(b * len(y))); tp = y[o[:k]].sum()
        r[f"prec{int(b*100)}"] = tp / k; r[f"rec{int(b*100)}"] = tp / y.sum(); r[f"lift{int(b*100)}"] = tp / k / y.mean()
    return r


class Boot:
    """Bootstrap theo nguoi dung bang trong so: moi nguoi mot so lan duoc rut."""
    def __init__(s, u):
        s.nguoi, s.ma = np.unique(u, return_inverse=True); s.m = len(s.nguoi)
    def lan(s):
        rng = np.random.default_rng(HAT)
        for _ in range(B):
            yield np.bincount(rng.integers(0, s.m, s.m), minlength=s.m)[s.ma]


def nhanh(y, p):
    """Chuan bi san thu tu de tinh AP, ROC, Brier co trong so that nhanh."""
    o = np.argsort(-p, kind="stable"); ps = p[o]
    cuoi = np.r_[np.flatnonzero(np.diff(ps)), len(ps) - 1]
    yo = y[o].astype(float); se = (p - y) ** 2
    def f(w):
        wo = w[o].astype(float); tp = np.cumsum(wo * yo); al = np.cumsum(wo)
        T, A = tp[cuoi], al[cuoi]
        ap = np.sum(np.diff(np.r_[0, T]) * T / np.maximum(A, 1e-12)) / T[-1]
        F = A - T; roc = np.trapezoid(np.r_[0, T], np.r_[0, F]) / T[-1] / F[-1]
        ra = [ap, roc, np.dot(w, se) / w.sum()]
        N = al[-1]; nen = tp[-1] / N
        for b in NGAN_SACH:
            i = min(np.searchsorted(al, b * N), len(al) - 1)
            ra += [tp[i] / al[i], tp[i] / tp[-1], tp[i] / al[i] / nen]
        return ra
    return f
TEN = ["ap", "roc", "brier"] + [f"{a}{int(b*100)}" for b in NGAN_SACH for a in ("prec", "rec", "lift")]


def danh_gia(y, u, diem, so_sanh, nen_hl):
    bo = Boot(u); fs = {k: nhanh(y, p) for k, p in diem.items()}
    S = {k: [] for k in diem}; nen_br = []
    for w in bo.lan():
        for k in diem: S[k].append(fs[k](w))
        nen_br.append(np.dot(w, (nen_hl - y) ** 2) / w.sum())
    S = {k: np.array(v) for k, v in S.items()}; nen_br = np.array(nen_br)
    q = lambda a: np.percentile(a, [2.5, 97.5]).round(5).tolist()
    r = {"n": len(y), "so_nguoi": bo.m, "nen": y.mean(), "brier_nen_huan_luyen": np.mean((nen_hl - y) ** 2)}
    for k, p in diem.items():
        c = chi_so(y, p)
        r[k] = {t: dict(diem=c[t], ktc=q(S[k][:, j])) for j, t in enumerate(TEN)}
        r[k]["brier_giam_so_nen_hl"] = dict(diem=r["brier_nen_huan_luyen"] - c["brier"], ktc=q(nen_br - S[k][:, 2]))
        hc = LogisticRegression(C=1e6, max_iter=2000).fit(LOGIT(p)[:, None], y)
        r[k]["hieu_chinh"] = dict(chan=float(hc.intercept_[0]), doc=float(hc.coef_[0, 0]))
        g = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False).to_numpy()
        nh = []
        for i in range(10):
            m = g == i; idx = bo.ma[m]
            # KTC ty le that trong nhom, cum theo nguoi dung (tuyen tinh hoa)
            pb = y[m].mean(); e = np.bincount(idx, weights=y[m] - pb)
            se = np.sqrt((e ** 2).sum()) / m.sum()
            nh.append([i + 1, int(m.sum()), p[m].mean(), pb, pb - 1.96 * se, pb + 1.96 * se, pb / y.mean()])
        r[k]["nhom10"] = nh
    for a, b in so_sanh:
        ca, cb = chi_so(y, diem[a]), chi_so(y, diem[b])
        r[f"{a} - {b}"] = {t: dict(diem=ca[t] - cb[t], ktc=q(S[a][:, j] - S[b][:, j])) for j, t in enumerate(TEN)}
    return r


def tai_nguong(y, p, t):
    d = p >= t; tp = (d & (y == 1)).sum(); pr, rc = tp / d.sum(), tp / y.sum()
    return dict(nguong=t, prec=pr, rec=rc, f1=2*pr*rc/(pr+rc), pct_gio=d.mean())


def chon_f1(y, p):
    o = np.argsort(-p, kind="stable"); tp = np.cumsum(y[o]); k = np.arange(1, len(y)+1)
    f = 2 * tp / (k + y.sum()); ok = np.r_[np.diff(p[o]) != 0, True]; f = np.where(ok, f, 0)
    return float(p[o][np.argmax(f)])


def quy_tac(dt, Xh, yh, X):
    m, t = dt.index("ls_chua_tung_mua"), dt.index("gt_co_gio_ton"); ra = {}
    for k, f in {"rule_mua": lambda X: X[:, m] == 0, "rule_ton": lambda X: X[:, t] == 1,
                 "rule_mot_trong_hai": lambda X: (X[:, m] == 0) | (X[:, t] == 1)}.items():
        ra[k] = np.where(f(X), yh[f(Xh)].mean(), yh[~f(Xh)].mean())
    return ra


def moi_cu(con, tap, truoc):
    """Nguoi dung da co gio trong cac tap truoc hay chua."""
    ds = ",".join(f"'{t}'" for t in truoc)
    return set(con.execute(f"SELECT DISTINCT user_id FROM '{DT}' WHERE tap IN ({ds})").df().user_id)


def kiemdinh():
    con = duckdb.connect(); kiem_bam()
    dt, Xh, yh, uh, _ = lay(con, "huan_luyen"); _, X, y, u, s = lay(con, "kiem_dinh")
    lr, gb = khop(dt, Xh, yh)
    d = dict(lr=lr.predict_proba(X)[:, 1], lgb=gb.predict(X), **quy_tac(dt, Xh, yh, X))
    # hieu chinh khop cheo 5 phan theo nguoi dung, chi trong tap kiem dinh
    for k in ("lr", "lgb"):
        pl, iso = np.empty(len(y)), np.empty(len(y))
        for a, b in GroupKFold(5).split(X, y, u):
            pl[b] = LogisticRegression(C=1e6).fit(LOGIT(d[k][a])[:, None], y[a]).predict_proba(LOGIT(d[k][b])[:, None])[:, 1]
            iso[b] = IsotonicRegression(out_of_bounds="clip").fit(d[k][a], y[a]).predict(d[k][b])
        d[k + "_platt"], d[k + "_iso"] = pl, iso
    r = danh_gia(y, u, d, [("lgb", "lr"), ("lr", "rule_mot_trong_hai"), ("lr", "lr_platt"), ("lr", "lr_iso"),
                           ("lgb", "lgb_platt"), ("lgb", "lgb_iso")], yh.mean())
    r["nen_huan_luyen"] = yh.mean()
    r["nguong_lr"] = tai_nguong(y, d["lr"], chon_f1(y, d["lr"]))
    r["nguong_lgb"] = tai_nguong(y, d["lgb"], PH["nguong"]["f1_cao_nhat"])
    cu = np.isin(u, uh)
    r["nguoi_cu"] = dict(pct_gio=cu.mean(), pct_nguoi=np.isin(np.unique(u), uh).mean())
    for ten, m in (("cu", cu), ("moi", ~cu)):
        r["nhom_" + ten] = danh_gia(y[m], u[m], {k: d[k][m] for k in ("lr", "lgb")}, [("lgb", "lr")], yh.mean())
    r["he_so"] = dict(zip(dt, lr[-1].coef_[0].tolist()))
    # xao tron nhan 10 lan voi quy trinh da chot
    aps = []
    for i in range(10):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=float(PH["mo_hinh_moc"]["C"]), max_iter=2000))
        m.fit(Xh, np.random.default_rng(2026 + i).permutation(yh)); aps.append(average_precision_score(y, m.predict_proba(X)[:, 1]))
    r["xao_tron"] = dict(tb=np.mean(aps), min=min(aps), max=max(aps))
    # trung nguoi dung giua cac tap: chi dung user_id, khong dung nhan
    ut = con.execute(f"SELECT user_id FROM '{DT}' WHERE tap='kiem_tra'").df().user_id.to_numpy()
    truoc = np.concatenate([uh, u])
    r["trung_nguoi_kiem_tra"] = dict(pct_gio=np.isin(ut, truoc).mean(), pct_nguoi=np.isin(np.unique(ut), truoc).mean(), so_nguoi=len(np.unique(ut)))
    r["gia_tri_thieu"] = con.execute(f"""SELECT count(*), count(*) FILTER (WHERE ls_ngay_tu_mua_cuoi IS NULL),
        count(*) FILTER (WHERE tp_gia_tb_moi_sp IS NULL), count(*) FILTER (WHERE tp_gia_tri_gio IS NULL),
        count(*) FILTER (WHERE tp_gia_tri_gio_rong IS NULL) FROM '{DT}' WHERE tap IN ('huan_luyen','kiem_dinh')""").fetchone()
    json.dump(r, open(os.path.join(RA, "rq3_kiemdinh.json"), "w"), indent=1, default=float)
    noi(json.dumps(r, indent=None, default=float))


def ve_hieu_chinh(r, ra, ten_tap):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.75), sharey=True)
    lim = 1.08 * max(max(h[2], h[5]) for k in ("lr", "lgb", "lr_platt", "lgb_platt") for h in r[k]["nhom10"])
    for a, k, t in ((ax[0], "lr", "(a) Logistic regression"), (ax[1], "lgb", "(b) LightGBM")):
        a.plot([0, lim], [0, lim], "--", lw=1, color="#888", label="Perfect calibration")
        h = np.array(r[k]["nhom10"]); a.errorbar(h[:, 2], h[:, 3], yerr=[h[:, 3]-h[:, 4], h[:, 5]-h[:, 3]], fmt="o-",
            color="#3b6fa0", lw=1.4, ms=4, capsize=2, label="As fitted")
        h = np.array(r[k + "_platt"]["nhom10"]); a.plot(h[:, 2], h[:, 3], "s:", color="#c4702b", lw=1.2, ms=3.5, mfc="white",
            label="Platt, fitted on validation")
        a.set_title(t, fontsize=10); a.set_xlabel("Mean predicted probability"); a.set_xlim(0, lim); a.set_ylim(0, lim)
        a.grid(axis="y", lw=.4, color="#e4e4e4")
    ax[0].set_ylabel("Observed deferral rate"); ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    for d in ("pdf", "png"): fig.savefig(os.path.join(ra, "fig_calibration_test." + d), bbox_inches="tight", dpi=170)


def danh_gia_cuoi(tap, ra):
    """Mot lan chay: khop tren huan luyen, hieu chinh tren kiem dinh, danh gia tren `tap`."""
    con = duckdb.connect(); kiem_bam()
    dt, Xh, yh, uh, _ = lay(con, "huan_luyen"); _, Xk, yk, uk, _ = lay(con, "kiem_dinh")
    lr, gb = khop(dt, Xh, yh); pk = dict(lr=lr.predict_proba(Xk)[:, 1], lgb=gb.predict(Xk))
    ng_lr, ng_gb = chon_f1(yk, pk["lr"]), PH["nguong"]["f1_cao_nhat"]
    pl = {k: LogisticRegression(C=1e6).fit(LOGIT(pk[k])[:, None], yk) for k in pk}
    iso = {k: IsotonicRegression(out_of_bounds="clip").fit(pk[k], yk) for k in pk}
    _, X, y, u, s = lay(con, tap)
    d = dict(lr=lr.predict_proba(X)[:, 1], lgb=gb.predict(X), rule=quy_tac(dt, Xh, yh, X)["rule_mot_trong_hai"])
    pd.DataFrame(dict(user_session=s, user_id=u, bo_han=1 - y, diem_lgb=d["lgb"], diem_lr=d["lr"])).to_csv(
        os.path.join(ra, "diem_tap_kiem_tra.csv"), index=False)
    for k in ("lr", "lgb"):
        d[k + "_platt"] = pl[k].predict_proba(LOGIT(d[k])[:, None])[:, 1]; d[k + "_iso"] = iso[k].predict(d[k])
    r = danh_gia(y, u, d, [("lgb", "lr"), ("lr", "rule")], yh.mean())
    r["nguong_lr"], r["nguong_lgb"] = tai_nguong(y, d["lr"], ng_lr), tai_nguong(y, d["lgb"], ng_gb)
    r["vuot_nguong_lgb"] = {str(t): float((d["lgb"] >= t).mean()) for t in (PH["nguong"]["cat_10_phan_tram"], PH["nguong"]["cat_20_phan_tram"])}
    cu = np.isin(u, np.concatenate([uh, uk]))
    if tap == "kiem_dinh": cu = np.isin(u, uh)   # chay thu: uk chinh la tap nay
    for ten, m in (("Ret", cu), ("New", ~cu)):
        r[ten] = danh_gia(y[m], u[m], {k: d[k][m] for k in ("lr", "lgb")}, [("lgb", "lr")], yh.mean())
    json.dump(r, open(os.path.join(ra, "ket_qua.json"), "w"), indent=1, default=float)
    # --- so lieu cho ban thao LaTeX
    T = {}; f3 = lambda v: f"{v:.3f}"; pc = lambda v: f"{100*v:.1f}"; ci = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"
    T["ConstBrier"] = f3(r["brier_nen_huan_luyen"])
    chu = {5: "Five", 10: "Ten", 20: "Twenty", 30: "Thirty"}
    for k, n in (("lr", "Lr"), ("lgb", "Gb"), ("rule", "Ru")):
        T[n+"Ap"], T[n+"ApCi"] = f3(r[k]["ap"]["diem"]), ci(r[k]["ap"]["ktc"])
        T[n+"Roc"], T[n+"RocCi"] = f3(r[k]["roc"]["diem"]), ci(r[k]["roc"]["ktc"])
        T[n+"Brier"], T[n+"BrierCi"] = f3(r[k]["brier"]["diem"]), ci(r[k]["brier"]["ktc"])
        T[n+"Ratio"] = f"{r[k]['ap']['diem']/r['nen']:.2f}"
        if k == "rule": continue
        for b, c in chu.items():
            T[n+"Prec"+c], T[n+"Rec"+c] = pc(r[k][f"prec{b}"]["diem"]), pc(r[k][f"rec{b}"]["diem"])
            T[n+"Lift"+c] = f"{r[k][f'lift{b}']['diem']:.2f}"
            T[n+"Lift"+c+"Ci"] = "[%.2f, %.2f]" % tuple(r[k][f"lift{b}"]["ktc"])
        T[n+"Slope"] = f"{r[k]['hieu_chinh']['doc']:.2f}"
        for v, h in ((n, k), (n+"Pl", k+"_platt"), (n+"Iso", k+"_iso")):
            g = r[h]["nhom10"][9]; T[v+"TopPred"], T[v+"TopObs"] = f3(g[2]), f3(g[3]); T[v+"TopObsCi"] = ci(g[4:6]); T[v+"Brier"] = f3(r[h]["brier"]["diem"])
        for t in ("Ret", "New"):
            T[n+t+"Ap"], T[n+t+"ApCi"] = f3(r[t][k]["ap"]["diem"]), ci(r[t][k]["ap"]["ktc"])
            T[n+t+"Ratio"] = f"{r[t][k]['ap']['diem']/r[t]['nen']:.2f}"; T[n+t+"LiftTen"] = f"{r[t][k]['lift10']['diem']:.2f}"
    for t in ("Ret", "New"): T[t+"Base"] = f3(r[t]["nen"]); T[t+"N"] = f"{r[t]['n']:,}"
    T["LrThrPrec"], T["LrThrRec"] = pc(r["nguong_lr"]["prec"]), pc(r["nguong_lr"]["rec"])
    T["GbThrPrec"], T["GbThrRec"] = pc(r["nguong_lgb"]["prec"]), pc(r["nguong_lgb"]["rec"])
    T["DiffAp"], T["DiffApCi"] = f3(r["lgb - lr"]["ap"]["diem"]), ci(r["lgb - lr"]["ap"]["ktc"])
    T["DiffRuleAp"], T["DiffRuleApCi"] = f3(r["lr - rule"]["ap"]["diem"]), ci(r["lr - rule"]["ap"]["ktc"])
    with open(os.path.join(ra, "test_numbers.tex"), "w") as f:
        f.write(f"% Sinh tu 21_camera_ready_rq3.py, {datetime.datetime.now():%Y-%m-%d %H:%M}, tap = {tap}\n")
        for k, v in T.items(): f.write(f"\\settestnum{{{k}}}{{{v}}}\n")
    ve_hieu_chinh(r, ra, tap)
    noi(json.dumps({k: T[k] for k in T}, indent=0)); noi("Da ghi", ra)


def thu():
    """Chay thu ma cua buoc kiemtra, nhung tren TAP KIEM DINH. So nay KHONG dua vao bai."""
    ra = os.path.join(RA, "chay_thu_tren_kiem_dinh"); os.makedirs(ra, exist_ok=True)
    danh_gia_cuoi("kiem_dinh", ra)


def kiemtra():
    if os.environ.get("KLTN_XAC_NHAN_PHIEU_31") != "1":
        sys.exit("[DUNG] Tap kiem tra chi chay mot lan, sau khi phieu chot 3.1 da gui Thay.\n"
                 "Khi da gui: KLTN_XAC_NHAN_PHIEU_31=1 python3 21_camera_ready_rq3.py kiemtra")
    cu = [x for x in os.listdir(WORK) if x.startswith("kiem_tra_")]
    if cu: sys.exit(f"[DUNG] Da co lan chay: {cu}. Khong chay lai neu khong co ly do ghi trong nhat ky.")
    ra = os.path.join(WORK, f"kiem_tra_{datetime.datetime.now():%Y-%m-%d_%H%M}"); os.makedirs(ra)
    danh_gia_cuoi("kiem_tra", ra)


if __name__ == "__main__":
    {"kiemdinh": kiemdinh, "thu": thu, "kiemtra": kiemtra}[sys.argv[1]]()
