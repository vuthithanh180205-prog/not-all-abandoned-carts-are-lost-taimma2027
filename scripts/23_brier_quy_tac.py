#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
23_brier_quy_tac.py - Tinh lai dong "rule" cua Bang 3 cho dung chu thich.

Chu thich Bang 3 noi: moi quy tac du doan bang TY LE HOAN MUA CUA NHANH MINH,
do tren tap huan luyen. Script 22 lai dung nhan 0/1 lam du doan, nen Brier tren
tap kiem tra ra 0,328 (gan Brier cua du doan 0/1) thay vi gan 0,126.

KHONG cham mo hinh, KHONG chay lai tap kiem tra: chi doc dac trung va nhan.

Chay:  KLTN_WORK=~/mnt/kltn_work python3 23_brier_quy_tac.py <thu_muc_kiem_tra>
"""
import json, os, sys
import numpy as np, pandas as pd, duckdb
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

GOC = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("KLTN_WORK", os.path.expanduser("~/kltn_work"))
PH = json.load(open(os.path.join(GOC, "chot_mo_hinh.json"), encoding="utf-8"))
DT = os.path.join(WORK, PH["du_lieu"]["tep_dac_trung"])
B, HAT = 1000, 2026
noi = lambda *a: print(*a, flush=True)

TEN = {"mua_truoc": "has purchased before",
       "gio_ton":   "carry-over cart exists",
       "hoac":      "either of the two"}


def nhanh(con, tap):
    d = con.execute(
        f"SELECT user_session, user_id, bo_han, ls_chua_tung_mua, gt_co_gio_ton "
        f"FROM '{DT}' WHERE tap = '{tap}' ORDER BY user_session").df()
    y = (1 - d["bo_han"]).to_numpy()
    m = {"mua_truoc": (d["ls_chua_tung_mua"].fillna(1) == 0).to_numpy(),
         "gio_ton":   (d["gt_co_gio_ton"].fillna(0) > 0).to_numpy()}
    m["hoac"] = m["mua_truoc"] | m["gio_ton"]
    return d, y, d["user_id"].to_numpy(), m


def ktc(y, p, u, n=B):
    r = np.random.default_rng(HAT)
    ng = np.unique(u); idx = {g: np.where(u == g)[0] for g in ng}
    out = []
    for _ in range(n):
        ii = np.concatenate([idx[g] for g in r.choice(ng, len(ng), replace=True)])
        if len(np.unique(y[ii])) > 1:
            out.append(average_precision_score(y[ii], p[ii]))
    return np.percentile(out, [2.5, 97.5])


def chiso(y, p, u, ci=False):
    r = dict(ap=average_precision_score(y, p), roc=roc_auc_score(y, p),
             brier=brier_score_loss(y, p))
    if ci:
        lo, hi = ktc(y, p, u); r["lo"], r["hi"] = lo, hi
    return r


def main(thu_muc_kt):
    con = duckdb.connect()
    _, yh, _, mh = nhanh(con, "huan_luyen")
    _, yk, uk, mk = nhanh(con, "kiem_dinh")
    dkt, _, _, mkt = nhanh(con, "kiem_tra")
    noi(f"huan luyen {len(yh):,} | kiem dinh {len(yk):,} | kiem tra {len(dkt):,}")
    noi(f"ty le nen: huan luyen {yh.mean():.4f} | kiem dinh {yk.mean():.4f}")

    # nhan va user_id cua tap kiem tra lay tu TEP DIEM DA LUU, de khop thu tu
    dd = pd.read_csv(os.path.join(thu_muc_kt, "diem_tap_kiem_tra.csv"), encoding="utf-8-sig")
    dd = dd.merge(dkt[["user_session", "ls_chua_tung_mua", "gt_co_gio_ton"]],
                  on="user_session", how="left")
    assert dd["ls_chua_tung_mua"].notna().all(), "thieu dac trung cho mot so gio"
    ykt = (1 - dd["bo_han"]).to_numpy(); ukt = dd["user_id"].to_numpy()
    mkt = {"mua_truoc": (dd["ls_chua_tung_mua"] == 0).to_numpy(),
           "gio_ton":   (dd["gt_co_gio_ton"] > 0).to_numpy()}
    mkt["hoac"] = mkt["mua_truoc"] | mkt["gio_ton"]
    noi(f"ty le nen kiem tra: {ykt.mean():.4f}\n")

    ra = {}
    for k in ("mua_truoc", "gio_ton", "hoac"):
        # du doan = ty le hoan mua cua nhanh, DO TREN TAP HUAN LUYEN
        trong, ngoai = yh[mh[k]].mean(), yh[~mh[k]].mean()
        p_kd = np.where(mk[k], trong, ngoai)
        p_kt = np.where(mkt[k], trong, ngoai)
        ra[k] = dict(trong=trong, ngoai=ngoai,
                     kd=chiso(yk, p_kd, uk), kt=chiso(ykt, p_kt, ukt, ci=True),
                     pct_kd=mk[k].mean(), pct_kt=mkt[k].mean())
        noi(f"{TEN[k]:28s} nhanh dung {trong:.4f} / nhanh sai {ngoai:.4f}"
            f"  ({100*mk[k].mean():.1f}% gio kiem dinh roi vao nhanh dung)")

    noi("\n" + "=" * 78)
    noi(f"{'Quy tac':28s} | {'tap':10s} | {'PR-AUC':>7s} {'ROC-AUC':>8s} {'Brier':>7s}")
    noi("-" * 78)
    for k in ("mua_truoc", "gio_ton", "hoac"):
        for tap, r in (("kiem dinh", ra[k]["kd"]), ("kiem tra", ra[k]["kt"])):
            ci = f"  [{r['lo']:.3f}, {r['hi']:.3f}]" if "lo" in r else ""
            noi(f"{TEN[k]:28s} | {tap:10s} | {r['ap']:7.4f} {r['roc']:8.4f} {r['brier']:7.4f}{ci}")
    noi("=" * 78)

    tot_kd = max(ra, key=lambda k: ra[k]["kd"]["ap"])
    noi(f"\nQuy tac co PR-AUC cao nhat TREN TAP KIEM DINH: {TEN[tot_kd]} "
        f"({ra[tot_kd]['kd']['ap']:.4f})")
    noi("Ba PR-AUC tren kiem dinh: " + ", ".join(
        f"{TEN[k]} {ra[k]['kd']['ap']:.4f}" for k in ra))

    r = ra[tot_kd]
    noi(f"\n--- So dien vao Bang 3, dong 'Best rule' ---")
    noi(f"Validation: PR-AUC {r['kd']['ap']:.3f}  ROC-AUC {r['kd']['roc']:.3f}  "
        f"Brier {r['kd']['brier']:.3f}")
    noi(f"Test:       PR-AUC {r['kt']['ap']:.3f}  [{r['kt']['lo']:.3f}, {r['kt']['hi']:.3f}]  "
        f"ROC-AUC {r['kt']['roc']:.3f}  Brier {r['kt']['brier']:.3f}")
    noi(f"\nBrier cua du doan hang so tai ty le huan luyen tren tap kiem tra: "
        f"{brier_score_loss(ykt, np.full_like(ykt, yh.mean(), dtype=float)):.4f}")

    ra_tep = os.path.join(WORK, "camera_ready", "brier_quy_tac.json")
    os.makedirs(os.path.dirname(ra_tep), exist_ok=True)
    json.dump({k: {kk: (vv if not isinstance(vv, dict) else
                        {k3: float(v3) for k3, v3 in vv.items()})
                   for kk, vv in v.items() if kk != "pct_kd" or True}
               for k, v in ra.items()},
              open(ra_tep, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    noi(f"\nDa ghi: {ra_tep}")


if __name__ == "__main__":
    main(sys.argv[1])
