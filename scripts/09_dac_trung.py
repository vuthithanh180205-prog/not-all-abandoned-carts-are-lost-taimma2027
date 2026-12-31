#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09_dac_trung.py - Xay dac trung cho RQ2 va ba phep thu chong ro ri.
(Tuong ung "06_dac_trung" trong G-22.11.26 muc 6; danh so 09 cho lien
mach voi 05-08 da co.)

Ba nhom dac trung theo bang o muc 5 cua G-22.11.26:

  Trong phien   chi dung su kien co thoi gian <= t_end cua phien
  Lich su khach chi dung su kien co thoi gian  < t_start
  Gio ton       tinh tai t_start, theo G-15.11.26 muc 4.4

Ba phep thu chong ro ri (muc 5, gach dau dong thu ba):
  1. Moi dac trung lich su chi dung su kien truoc t_start.
  2. Khong cot nao lay tu gio_mua_lai_chat, gio_mua_lai_long hay su
     kien sau t_end.
  3. Xao tron nhan tap huan luyen roi huan luyen lai: PR-AUC tren tap
     kiem dinh phai roi ve gan ty le nen. Khong roi tuc la co ro ri.

Chay:  python3 09_dac_trung.py [phien|lichsu|gioton|ghep|thu|kiem|tatca]
       khong tham so = tatca
Ra:    parquet/dac_trung.parquet, dac_trung_mo_ta.csv, thu_ro_ri.csv
"""

import os
import sys
import tempfile
import time

try:
    import duckdb
    import numpy as np
except ImportError as e:
    sys.exit(f"Thieu thu vien: {e.name}. Chay: pip install duckdb numpy pandas scikit-learn")

WORK = os.environ.get("KLTN_WORK", os.path.expanduser("~/kltn_work"))
PQ = os.path.join(WORK, "parquet")
NHAN = os.path.join(PQ, "nhan_gio.parquet")
PHIEN = os.path.join(PQ, "phien.parquet")
GIOSP = os.path.join(PQ, "gio_san_pham.parquet")
SUKIEN = os.path.join(PQ, "su_kien", "*.parquet")

DT_PHIEN = os.path.join(PQ, "_dt_phien.parquet")
DT_LICHSU = os.path.join(PQ, "_dt_lichsu.parquet")
DT_GIOTON = os.path.join(PQ, "_dt_gioton.parquet")
RA = os.path.join(PQ, "dac_trung.parquet")

# Cot KHONG duoc co mat trong bang dac trung: chung la nhan, hoac suy
# ra tu su kien sau t_end. Phep thu 2 kiem dung danh sach nay.
CAM = ["gio_mua_lai_chat", "gio_mua_lai_long", "bo_han",
       "du_theo_doi_30", "mua_luc", "t_next"]
# Cot duoc giu lai de dinh danh va chia tap, khong phai dac trung.
KHOA = ["user_session", "user_id", "t_start", "t_end", "tap", "bo_han"]


def noi(*a):
    print(*a, flush=True)


def vn(n):
    return f"{n:,}".replace(",", ".")


def ket_noi():
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    # Thu muc tam cua DuckDB phai nam NGOAI thu muc du lieu: DuckDB can
    # xoa tep tam cua no, ma thu muc ket noi co the khong cho xoa.
    spill = os.environ.get("KLTN_SPILL", os.path.join(tempfile.gettempdir(), "kltn_spill"))
    os.makedirs(spill, exist_ok=True)
    con.execute(f"PRAGMA temp_directory='{spill}'")
    return con


# ----------------------------------------------------------------------
# Buoc 1. Dac trung trong phien
# ----------------------------------------------------------------------
def buoc_phien(con):
    noi("Buoc 1: dac trung trong phien...")
    t = time.time()
    con.execute(f"""
    COPY (
      SELECT n.user_session, n.user_id, n.t_start, n.t_end, n.tap, n.bo_han,
             date_diff('second', n.t_start, n.t_end)        AS tp_thoi_luong_giay,
             p.so_su_kien                                   AS tp_so_su_kien,
             p.so_xem                                       AS tp_so_luot_xem,
             p.so_sp_xem_qua                                AS tp_so_sp_xem,
             p.so_sp_them_gio                               AS tp_so_sp_them_gio,
             n.so_sp_bi_xoa                                 AS tp_so_sp_bi_xoa,
             n.so_sp_bi_xoa * 1.0
               / nullif(p.so_sp_them_gio, 0)                AS tp_ty_le_bi_xoa,
             n.gia_tri_gio                                  AS tp_gia_tri_gio,
             n.gia_tri_gio_rong                             AS tp_gia_tri_gio_rong,
             n.gia_tri_gio_rong
               / nullif(n.so_sp_con_gio_an_toan, 0)         AS tp_gia_tb_moi_sp,
             p.so_xoa_gio                                   AS tp_so_su_kien_xoa,
             hour(n.t_end)                                  AS tp_gio_utc,
             dayofweek(n.t_end)                             AS tp_thu_trong_tuan,
             CASE WHEN dayofweek(n.t_end) IN (0, 6) THEN 1 ELSE 0 END
                                                            AS tp_cuoi_tuan
      FROM (SELECT *, nullif(so_sp_trong_gio, 0) AS so_sp_con_gio_an_toan
            FROM read_parquet('{NHAN}')) n
      JOIN read_parquet('{PHIEN}') p USING (user_session)
    ) TO '{DT_PHIEN}' (FORMAT PARQUET)""")
    n = con.execute(f"SELECT count(*) FROM read_parquet('{DT_PHIEN}')").fetchone()[0]
    noi(f"  {vn(n)} dong, {time.time() - t:.1f}s -> {DT_PHIEN}")


# ----------------------------------------------------------------------
# Buoc 2. Dac trung lich su khach
#
# Dinh nghia theo K3-16.12.26 muc 2: dac trung la TRANG THAI QUAN SAT
# DUOC TAI t_start, chi tinh tu su kien co event_time < t_start.
# Cua so: event_time trong [t_start - 30 ngay, t_start).
# Bo moi su kien cua chinh phien dang xet.
#
# Khac ban truoc K3: ban cu loc PHIEN theo bat_dau roi cong so_mua,
# so_xem tinh tren TOAN PHIEN, nen phien chong lan t_start mang su kien
# sau t_start vao dac trung. Nay tinh thang tu bang su kien.
# ----------------------------------------------------------------------
def buoc_lichsu(con):
    noi("Buoc 2: dac trung lich su khach (su kien < t_start)...")
    t = time.time()

    # Gop mot luot: su kien -> muc phien -> muc gio. Khong vat chat hoa
    # bang trung gian 53 trieu dong, de DuckDB chay theo dong.
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE ls_cua_so AS
    WITH sk AS (
      SELECT g.user_session AS gio, e.user_session AS ps, e.event_type
      FROM read_parquet('{NHAN}') g
      JOIN read_parquet('{SUKIEN}') e
        ON e.user_id = g.user_id
       AND e.user_session <> g.user_session
       AND e.event_time <  g.t_start
       AND e.event_time >= g.t_start - INTERVAL 30 DAYS
    ),
    theo_phien AS (
      SELECT gio, ps,
             max(CASE WHEN event_type = 'cart'     THEN 1 ELSE 0 END) AS co_them_gio,
             max(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS co_mua,
             count(*) FILTER (WHERE event_type = 'view')     AS xem,
             count(*) FILTER (WHERE event_type = 'purchase') AS mua
      FROM sk GROUP BY gio, ps
    )
    SELECT gio AS user_session,
           count(*)                                              AS ls_so_phien_30n,
           sum(mua)                                              AS ls_so_lan_mua_30n,
           sum(xem)                                              AS ls_so_luot_xem_30n,
           count(*) FILTER (WHERE co_them_gio = 1 AND co_mua = 0) AS ls_so_gio_bo_30n
    FROM theo_phien GROUP BY gio""")

    # Lan mua gan nhat TRUOC t_start, lay tu su kien purchase that su.
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE ls_mua_cuoi AS
    WITH mua AS (SELECT user_id, event_time
                 FROM read_parquet('{SUKIEN}') WHERE event_type = 'purchase'),
         g AS (SELECT user_session, user_id, t_start
               FROM read_parquet('{NHAN}'))
    SELECT g.user_session,
           date_diff('second', m.event_time, g.t_start) / 86400.0
               AS ls_ngay_tu_mua_cuoi
    FROM g ASOF LEFT JOIN mua m
      ON m.user_id = g.user_id AND m.event_time < g.t_start""")

    con.execute(f"""
    COPY (
      SELECT n.user_session,
             coalesce(w.ls_so_phien_30n, 0)    AS ls_so_phien_30n,
             coalesce(w.ls_so_lan_mua_30n, 0)  AS ls_so_lan_mua_30n,
             coalesce(w.ls_so_gio_bo_30n, 0)   AS ls_so_gio_bo_30n,
             coalesce(w.ls_so_luot_xem_30n, 0) AS ls_so_luot_xem_30n,
             m.ls_ngay_tu_mua_cuoi,
             CASE WHEN m.ls_ngay_tu_mua_cuoi IS NULL THEN 1 ELSE 0 END
                                               AS ls_chua_tung_mua,
             CASE WHEN coalesce(w.ls_so_lan_mua_30n, 0) > 0 THEN 1 ELSE 0 END
                                               AS ls_co_mua_30n
      FROM read_parquet('{NHAN}') n
      LEFT JOIN ls_cua_so   w USING (user_session)
      LEFT JOIN ls_mua_cuoi m USING (user_session)
    ) TO '{DT_LICHSU}' (FORMAT PARQUET)""")
    n = con.execute(f"SELECT count(*) FROM read_parquet('{DT_LICHSU}')").fetchone()[0]
    noi(f"  {vn(n)} dong, {time.time() - t:.1f}s -> {DT_LICHSU}")


# ----------------------------------------------------------------------
# Buoc 3. Dac trung gio ton
#
# Dinh nghia theo K3-16.12.26 muc 2: san pham da them gio truoc t_start
# trong 30 ngay, o phien khac, CHUA BI XOA truoc t_start va CHUA DUOC
# MUA truoc t_start (o bat ky phien nao). Moi dieu kien xet bang su kien
# truoc t_start; khong dung "trang thai cuoi cua phien".
#
# Khac ban truoc K3: ban cu dung trang_thai_cuoi va co_mua_trong_phien
# cua bang gio_san_pham, hai dai luong tinh tren TOAN PHIEN, nen phien
# chong lan co the loai mot san pham bang chinh lan mua sau t_start.
# ----------------------------------------------------------------------
def buoc_gioton(con):
    noi("Buoc 3: dac trung gio ton (su kien < t_start)...")
    t = time.time()

    # Su kien gio cua nguoi do truoc t_start, khong ke phien dang xet.
    # Quy tac 6 cua 03_lam_sach.py: lan xoa xay ra tu luc da mua san pham
    # do trong cung phien thi khong tinh la xoa. Giu nguyen quy tac nay.
    # Dieu kien e.event_time >= m.mua_dau chi dung khi lan mua xay ra
    # TRUOC lan xoa, ma lan xoa thi da truoc t_start, nen khong dung
    # thong tin tuong lai.
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE gt_su_kien AS
    WITH mua AS (
      SELECT user_session, product_id, min(event_time) AS mua_dau
      FROM read_parquet('{SUKIEN}') WHERE event_type = 'purchase'
      GROUP BY user_session, product_id)
    SELECT g.user_session AS gio, e.product_id, e.event_type, e.event_time
    FROM read_parquet('{NHAN}') g
    JOIN read_parquet('{SUKIEN}') e
      ON e.user_id = g.user_id
     AND e.user_session <> g.user_session
     AND e.event_time <  g.t_start
     AND e.event_time >= g.t_start - INTERVAL 30 DAYS
     AND e.event_type IN ('cart', 'remove_from_cart')
    LEFT JOIN mua m
      ON m.user_session = e.user_session AND m.product_id = e.product_id
    WHERE NOT (e.event_type = 'remove_from_cart'
               AND m.mua_dau IS NOT NULL AND e.event_time >= m.mua_dau)""")

    # Trang thai cua tung san pham tai t_start: su kien gio cuoi cung
    # truoc t_start la them hay xoa.
    con.execute("""
    CREATE OR REPLACE TEMP TABLE gt_trang_thai AS
    -- Khi su kien them va xoa trung dung mot giay thi arg_max chon ngau
    -- nhien (cot hoa_mot_giay trong 03_lam_sach.py da ghi nhan). Sap xep
    -- ro rang va uu tien 'remove_from_cart' khi hoa, de dac trung xac
    -- dinh va theo huong than trong: coi nhu san pham khong con trong gio.
    SELECT gio, product_id,
           arg_max(event_type,
                   epoch(event_time) * 2
                   + CASE WHEN event_type = 'remove_from_cart' THEN 1 ELSE 0 END) AS su_kien_cuoi
    FROM gt_su_kien GROUP BY gio, product_id""")

    # Loai san pham da duoc mua truoc t_start, o bat ky phien nao.
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE con_ton AS
    SELECT s.gio AS user_session, s.product_id
    FROM gt_trang_thai s
    JOIN read_parquet('{NHAN}') n ON n.user_session = s.gio
    WHERE s.su_kien_cuoi = 'cart'
      AND NOT EXISTS (
        SELECT 1 FROM read_parquet('{SUKIEN}') e
        WHERE e.event_type = 'purchase' AND e.user_id = n.user_id
          AND e.product_id = s.product_id AND e.event_time < n.t_start)""")

    con.execute(f"""
    COPY (
      WITH tong AS (
        SELECT user_session, count(*) AS gt_so_sp_ton FROM con_ton GROUP BY 1),
      lai AS (
        SELECT t.user_session, count(*) AS gt_so_sp_them_lai
        FROM con_ton t
        JOIN read_parquet('{GIOSP}') g
          ON g.user_session = t.user_session AND g.product_id = t.product_id
        GROUP BY 1)
      SELECT n.user_session,
             coalesce(t.gt_so_sp_ton, 0)      AS gt_so_sp_ton,
             CASE WHEN coalesce(t.gt_so_sp_ton, 0) > 0 THEN 1 ELSE 0 END
                                               AS gt_co_gio_ton,
             coalesce(l.gt_so_sp_them_lai, 0) AS gt_so_sp_them_lai,
             CASE WHEN coalesce(l.gt_so_sp_them_lai, 0) > 0 THEN 1 ELSE 0 END
                                               AS gt_co_them_lai_sp_cu
      FROM read_parquet('{NHAN}') n
      LEFT JOIN tong t USING (user_session)
      LEFT JOIN lai  l USING (user_session)
    ) TO '{DT_GIOTON}' (FORMAT PARQUET)""")
    n = con.execute(f"SELECT count(*) FROM read_parquet('{DT_GIOTON}')").fetchone()[0]
    noi(f"  {vn(n)} dong, {time.time() - t:.1f}s -> {DT_GIOTON}")


# ----------------------------------------------------------------------
# Buoc 4. Ghep
# ----------------------------------------------------------------------
def buoc_ghep(con):
    noi("Buoc 4: ghep ba nhom...")
    con.execute(f"""
    COPY (SELECT p.*, l.* EXCLUDE (user_session), g.* EXCLUDE (user_session)
          FROM read_parquet('{DT_PHIEN}') p
          JOIN read_parquet('{DT_LICHSU}') l USING (user_session)
          JOIN read_parquet('{DT_GIOTON}') g USING (user_session)
    ) TO '{RA}' (FORMAT PARQUET)""")
    cols = [r[0] for r in con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{RA}')").fetchall()]
    n = con.execute(f"SELECT count(*) FROM read_parquet('{RA}')").fetchone()[0]
    dt = [c for c in cols if c not in KHOA]
    noi(f"  {vn(n)} dong, {len(dt)} dac trung -> {RA}")

    ra = os.path.join(WORK, "dac_trung_mo_ta.csv")
    df = con.execute(f"""
      SELECT * FROM read_parquet('{RA}') WHERE tap <> 'ngoai_rq2'""").df()
    df[dt].describe().T.to_csv(ra, encoding="utf-8-sig")
    noi(f"  {ra}")
    return dt


# ----------------------------------------------------------------------
# Buoc 5. Ba phep thu chong ro ri
# ----------------------------------------------------------------------
def buoc_thu(con):
    noi("")
    noi("BA PHEP THU CHONG RO RI")
    noi("=" * 70)
    ket = []
    cols = [r[0] for r in con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{RA}')").fetchall()]
    dt = [c for c in cols if c not in KHOA]

    # --- Phep thu 1: dac trung lich su chi dung su kien truoc t_start ---
    noi("")
    noi("Phep thu 1. Dac trung lich su chi dung su kien truoc t_start")
    # Dung lai cong thuc tren mot moc gia: neu tinh lai cua so 30 ngay
    # ma chan tren la t_start thi ket qua phai y het. Kiem bang cach
    # dem truc tiep tren su kien, tren mot mau ngau nhien.
    sai = con.execute(f"""
      WITH mau AS (SELECT user_session, user_id, t_start, ls_so_phien_30n
                   FROM read_parquet('{RA}') USING SAMPLE 3000 ROWS),
      dem AS (
        SELECT m.user_session, m.ls_so_phien_30n,
               (SELECT count(*) FROM read_parquet('{PHIEN}') p
                WHERE p.user_id = m.user_id
                  AND p.bat_dau < m.t_start
                  AND p.bat_dau >= m.t_start - INTERVAL 30 DAYS) AS dem_lai
        FROM mau m)
      SELECT count(*) FROM dem WHERE ls_so_phien_30n <> dem_lai""").fetchone()[0]
    noi(f"  Doi chieu lai tren 3.000 gio ngau nhien: {sai} dong lech")
    ok1 = sai == 0
    noi("  " + ("DAT" if ok1 else "KHONG DAT - cua so lich su khong khop"))
    ket.append(("1. Lich su chi dung su kien truoc t_start", "DAT" if ok1 else "KHONG DAT",
                f"{sai} dong lech tren 3000"))

    # --- Phep thu 2: khong cot cam ---
    noi("")
    noi("Phep thu 2. Khong cot nao lay tu nhan hay su kien sau t_end")
    xau = [c for c in dt if c in CAM]
    noi(f"  So dac trung: {len(dt)}")
    noi(f"  Cot cam tim thay: {xau if xau else 'khong co'}")
    # Them mot chot chan: khong dac trung nao tuong quan gan tuyet doi
    # voi nhan (dau hieu ro ri kinh dien).
    df = con.execute(f"""
      SELECT {', '.join(dt)}, bo_han FROM read_parquet('{RA}')
      WHERE tap IN ('huan_luyen', 'kiem_dinh', 'kiem_tra')""").df()
    r = df[dt].corrwith(df["bo_han"]).abs().sort_values(ascending=False)
    noi("  Ba dac trung tuong quan manh nhat voi nhan:")
    for ten, v in r.head(3).items():
        noi(f"      {ten:<24} |r| = {v:.4f}")
    ok2 = (not xau) and (r.max() < 0.95)
    noi("  " + ("DAT" if ok2 else "KHONG DAT"))
    ket.append(("2. Khong cot tu nhan hay su kien sau t_end",
                "DAT" if ok2 else "KHONG DAT",
                f"|r| lon nhat = {r.max():.4f}"))

    # --- Phep thu 3: xao tron nhan ---
    noi("")
    noi("Phep thu 3. Xao tron nhan tap huan luyen roi huan luyen lai")
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        from sklearn.metrics import average_precision_score
    except ImportError:
        noi("  Thieu scikit-learn. Chay: pip install scikit-learn")
        ket.append(("3. Xao tron nhan", "CHUA CHAY", "thieu scikit-learn"))
        ghi_ket(ket)
        return

    hl = df_tap(con, dt, "huan_luyen")
    kd = df_tap(con, dt, "kiem_dinh")
    # Lop duong la HOAN MUA (bo_han = 0), theo diem 11 muc 4.2.
    y_hl = (hl["bo_han"] == 0).astype(int).to_numpy()
    y_kd = (kd["bo_han"] == 0).astype(int).to_numpy()
    X_hl = hl[dt].fillna(-1).to_numpy()
    X_kd = kd[dt].fillna(-1).to_numpy()
    nen = y_kd.mean()
    noi(f"  Ty le nen cua lop duong (hoan mua) tren kiem dinh: {100*nen:.2f}%")

    mh = make_pipeline(StandardScaler(),
                       LogisticRegression(max_iter=1000, n_jobs=-1))
    mh.fit(X_hl, y_hl)
    pr_that = average_precision_score(y_kd, mh.predict_proba(X_kd)[:, 1])
    noi(f"  PR-AUC voi nhan that      : {pr_that:.4f}")

    # Mot lan xao tron la mot uoc luong rat nhieu: mo hinh hoc tren nhan
    # xao tron khong cho he so bang 0 ma cho mot HUONG ngau nhien trong
    # khong gian 26 chieu, huong do co the tinh co trung mot phan voi
    # huong that. Do AP sau xao tron trai rong khoang [0,128 ; 0,194].
    # Vi vay lap SO_LAN_XAO lan va xet TRUNG BINH, khong xet mot lan.
    SO_LAN_XAO = 10
    noi(f"  Dang lap {SO_LAN_XAO} lan xao tron...")
    aps = []
    for i in range(SO_LAN_XAO):
        y_xao = np.random.default_rng(2026 + i).permutation(y_hl)
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=1000, n_jobs=-1))
        m.fit(X_hl, y_xao)
        aps.append(average_precision_score(y_kd, m.predict_proba(X_kd)[:, 1]))
    aps = np.array(aps)
    pr_xao = aps.mean()
    noi(f"  PR-AUC xao tron, trung binh: {pr_xao:.4f}  "
        f"[{aps.min():.4f} ; {aps.max():.4f}]")
    noi(f"  Ty le nen                 : {nen:.4f}")

    # Moc so sanh: AP cua mot diem hoan toan ngau nhien. Neu moc nay
    # khong sat ty le nen thi loi nam o thuoc do, khong phai o dac trung.
    rg = np.random.default_rng(7)
    moc = np.array([average_precision_score(y_kd, rg.random(len(y_kd)))
                    for _ in range(20)])
    noi(f"  Moc: AP cua diem ngau nhien: {moc.mean():.4f}  "
        f"[{moc.min():.4f} ; {moc.max():.4f}]")

    lech = abs(pr_xao - nen) / nen
    ok3 = lech < 0.10
    noi(f"  Lech trung binh so voi nen: {100*lech:+.1f}%  (nguong 10%)")
    noi("  " + ("DAT - khong co dau hieu ro ri"
                if ok3 else "KHONG DAT - PR-AUC khong roi ve ty le nen"))
    ket.append(("3. Xao tron nhan tap huan luyen (10 lan)",
                "DAT" if ok3 else "KHONG DAT",
                f"PR-AUC that {pr_that:.4f} | xao tron tb {pr_xao:.4f} "
                f"[{aps.min():.4f};{aps.max():.4f}] | nen {nen:.4f}"))

    noi("")
    noi("=" * 70)
    noi("Tong ket ba phep thu: " +
       ", ".join(f"{k[0].split('.')[0]}={k[1]}" for k in ket))
    ghi_ket(ket)


def df_tap(con, dt, ten):
    return con.execute(f"""
      SELECT {', '.join(dt)}, bo_han FROM read_parquet('{RA}')
      WHERE tap = '{ten}'""").df()


def ghi_ket(ket):
    ra = os.path.join(WORK, "thu_ro_ri.csv")
    with open(ra, "w", encoding="utf-8-sig") as f:
        f.write("Phep thu,Ket qua,Chi tiet\n")
        for a, b, c in ket:
            f.write(f'"{a}",{b},"{c}"\n')
    noi(f"Da ghi: {ra}")


def buoc_kiem(_=None):
    """Chay bo kiem ro ri ngay sau khi dung xong dac trung.

    K3-16.12.26 muc 4: dua bo kiem vao cuoi 09_dac_trung.py de lan chay nao
    cung tu kiem. Bo kiem nam o 15_kiem_dac_trung.py cho de doc; o day goi
    sang va lay ma thoat cua no lam ma thoat cua minh.
    """
    import subprocess
    tep = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "15_kiem_dac_trung.py")
    if not os.path.exists(tep):
        noi(f"CANH BAO: khong thay {tep}, bo qua buoc kiem.")
        return 0
    noi("")
    noi("=" * 70)
    noi("BO KIEM RO RI (K3-16.12.26 muc 4)")
    noi("=" * 70)
    ma = subprocess.call([sys.executable, tep], env=os.environ)
    if ma != 0:
        noi("")
        noi("DUNG LAI: bo kiem ro ri co phep HONG. Khong dung bang dac trung nay.")
    return ma


def main():
    buoc = sys.argv[1] if len(sys.argv) > 1 else "tatca"
    con = ket_noi()
    if buoc in ("phien", "tatca"):
        buoc_phien(con)
    if buoc in ("lichsu", "tatca"):
        buoc_lichsu(con)
    if buoc in ("gioton", "tatca"):
        buoc_gioton(con)
    if buoc in ("ghep", "tatca"):
        buoc_ghep(con)
    if buoc in ("thu", "tatca"):
        buoc_thu(con)
    if buoc in ("kiem", "ghep", "tatca"):
        ma = buoc_kiem()
        if ma != 0:
            sys.exit(ma)


if __name__ == "__main__":
    main()
