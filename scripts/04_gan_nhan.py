#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_gan_nhan.py -- Gan nhan ba nhom cho gio bi bo (KLTN Vu Thi Thanh)

Dung cau truc bang nhan_gio o muc 6.1 van ban G-15.11.26: moi dong la mot
gio bi bo, luu du thong tin de KHONG phai gan nhan lai khi doi W hay tau.
Nhan khong duoc luu san; nhan duoc tinh tu hai cot so gio.

Dau vao (do 03_lam_sach.py sinh ra):
    $KLTN_WORK/parquet/su_kien/*.parquet
    $KLTN_WORK/parquet/phien.parquet
    $KLTN_WORK/parquet/gio_san_pham.parquet

Cach chay (bang python cua venv):
    ~/KLTN/04_MaNguon/kltn-env/bin/python 04_gan_nhan.py nhan
    ~/KLTN/04_MaNguon/kltn-env/bin/python 04_gan_nhan.py bang
    ~/KLTN/04_MaNguon/kltn-env/bin/python 04_gan_nhan.py tatca

Dau ra:
    $KLTN_WORK/parquet/nhan_gio.parquet
    $KLTN_WORK/parquet/bang1_ba_nhom.csv
    $KLTN_WORK/parquet/bang2_do_nhay.csv
"""

import os
import sys
import glob
import time

try:
    import duckdb
except ImportError:
    sys.exit("Thieu duckdb. Chay bang python cua venv:\n"
             "  ~/KLTN/04_MaNguon/kltn-env/bin/python 04_gan_nhan.py nhan")

HOME = os.path.expanduser("~")
WORK = os.environ.get("KLTN_WORK", os.path.join(HOME, "kltn_work"))
PQ = os.path.join(WORK, "parquet")
SU_KIEN = os.path.join(PQ, "su_kien", "*.parquet")
PHIEN = os.path.join(PQ, "phien.parquet")
GIO = os.path.join(PQ, "gio_san_pham.parquet")
NHAN = os.path.join(PQ, "nhan_gio.parquet")

# Mau so chung sau khi ap quy tac 8 (da kiem bang 03b_kiem_lech.py)
MAU_SO_CHUNG = 686_404
GIO_BI_BO = 859_430

# Do phu da bao cao trong de cuong v2.1, tinh tren mau so chung cu 686.439.
# Con so moi se lech nhe; script in ca hai de so sanh.
DO_PHU_DE_CUONG = {1: 13.24, 3: 16.97, 7: 20.08, 14: 22.57, 30: 24.89}

W_LIST = [1, 3, 7, 14, 30]
TAU_LIST = [("30 phut", 0.5), ("1 gio", 1.0), ("2 gio", 2.0)]


def noi(*a):
    print(*a, flush=True)


def tieu_de(s):
    noi("\n" + "=" * 74)
    noi(s)
    noi("=" * 74)


def so(n):
    return f"{n:,}".replace(",", ".")


def pc(a, b):
    return f"{100.0 * a / b:.2f}%" if b else "-"


def mo_db():
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='2GB'")
    con.execute(f"PRAGMA temp_directory='{os.path.join(WORK, 'tmp')}'")
    con.execute("PRAGMA threads=4")
    return con


def kiem_dau_vao():
    thieu = [p for p in (PHIEN, GIO) if not os.path.exists(p)]
    if not glob.glob(SU_KIEN):
        thieu.append(SU_KIEN)
    if thieu:
        sys.exit("Thieu dau vao:\n  " + "\n  ".join(thieu)
                 + "\nChay 03_lam_sach.py truoc.")


# ----------------------------------------------------------------------
# BUOC 1: dung bang nhan_gio
# ----------------------------------------------------------------------
def buoc_nhan(con):
    tieu_de("BUOC 1: Dung bang nhan_gio (cau truc muc 6.1)")
    kiem_dau_vao()

    t0 = time.time()
    noi("Dang dung bang gio bi bo va nhom xoa...")

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE bo AS
        SELECT
            p.user_session,
            p.user_id,
            p.bat_dau                 AS t_start,
            p.ket_thuc                AS t_end,
            NOT p.trong_30_ngay_cuoi  AS du_theo_doi_30,
            date_trunc('month', p.ket_thuc) AS thang
        FROM read_parquet('{PHIEN}') p
        WHERE p.co_them_gio AND NOT p.co_mua_trong_phien
    """)
    n_bo = con.execute("SELECT count(*) FROM bo").fetchone()[0]
    noi(f"  Gio bi bo: {so(n_bo)}"
        + ("  [DUNG]" if n_bo == GIO_BI_BO else f"  [LECH] (mong doi {so(GIO_BI_BO)})"))

    # Nhom A/B/C theo trang thai cuoi (D11), va gia tri gio
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE gio_tt AS
        SELECT
            g.user_session,
            count(*)                                                      AS so_sp_trong_gio,
            count(*) FILTER (WHERE g.trang_thai_cuoi='remove_from_cart')  AS so_sp_bi_xoa,
            sum(g.gia)                                                    AS gia_tri_gio,
            sum(g.gia) FILTER (WHERE g.trang_thai_cuoi='cart')            AS gia_tri_gio_rong
        FROM read_parquet('{GIO}') g
        JOIN bo USING (user_session)
        GROUP BY g.user_session
    """)

    # gio_mua_lai_chat: lan dau nguoi dung mua DUNG mot san pham co trong gio
    noi("Dang tinh gio_mua_lai_chat (mua lai dung san pham trong gio)...")
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE chat AS
        WITH sp AS (
            SELECT g.user_session, g.product_id
            FROM read_parquet('{GIO}') g JOIN bo USING (user_session)
        ),
        mua AS (
            SELECT user_id, product_id, event_time
            FROM read_parquet('{SU_KIEN}')
            WHERE event_type='purchase' AND user_session IS NOT NULL
        )
        SELECT
            b.user_session,
            min(date_diff('second', b.t_end, m.event_time)) / 3600.0 AS gio_mua_lai_chat
        FROM bo b
        JOIN sp  ON sp.user_session = b.user_session
        JOIN mua m ON m.user_id = b.user_id
                  AND m.product_id = sp.product_id
                  AND m.event_time > b.t_end
        GROUP BY b.user_session
    """)
    n_chat = con.execute("SELECT count(*) FROM chat").fetchone()[0]
    noi(f"  Co mua lai (chat), khong gioi han thoi gian: {so(n_chat)}")

    # gio_mua_lai_long: lan dau nguoi dung mua BAT KY san pham nao
    noi("Dang tinh gio_mua_lai_long (mua bat ky san pham nao)...")
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE longg AS
        WITH mua AS (
            SELECT user_id, event_time
            FROM read_parquet('{SU_KIEN}')
            WHERE event_type='purchase' AND user_session IS NOT NULL
        )
        SELECT
            b.user_session,
            min(date_diff('second', b.t_end, m.event_time)) / 3600.0 AS gio_mua_lai_long
        FROM bo b
        JOIN mua m ON m.user_id = b.user_id AND m.event_time > b.t_end
        GROUP BY b.user_session
    """)
    n_long = con.execute("SELECT count(*) FROM longg").fetchone()[0]
    noi(f"  Co mua lai (long), khong gioi han thoi gian: {so(n_long)}")

    noi("Dang ghi nhan_gio.parquet...")
    con.execute(f"""
        COPY (
            SELECT
                b.user_session,
                b.user_id,
                b.t_start,
                b.t_end,
                CASE WHEN t.so_sp_bi_xoa = 0              THEN 'A'
                     WHEN t.so_sp_bi_xoa < t.so_sp_trong_gio THEN 'B'
                     ELSE 'C' END                 AS nhom_xoa,
                t.so_sp_trong_gio,
                t.so_sp_bi_xoa,
                t.gia_tri_gio,
                t.gia_tri_gio_rong,
                c.gio_mua_lai_chat,
                l.gio_mua_lai_long,
                b.du_theo_doi_30,
                b.thang
            FROM bo b
            JOIN gio_tt t USING (user_session)
            LEFT JOIN chat  c USING (user_session)
            LEFT JOIN longg l USING (user_session)
        ) TO '{NHAN}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    noi(f"Xong trong {time.time() - t0:.0f}s -> {NHAN}")

    r = con.execute(f"""
        SELECT count(*),
               count(*) FILTER (WHERE du_theo_doi_30),
               count(*) FILTER (WHERE nhom_xoa='A'),
               count(*) FILTER (WHERE nhom_xoa='B'),
               count(*) FILTER (WHERE nhom_xoa='C'),
               count(*) FILTER (WHERE gio_mua_lai_chat IS NOT NULL),
               count(*) FILTER (WHERE gio_mua_lai_long IS NOT NULL)
        FROM read_parquet('{NHAN}')
    """).fetchone()
    noi("")
    noi(f"  Tong dong                      : {so(r[0])}")
    noi(f"  Trong mau so chung             : {so(r[1])}"
        + ("  [DUNG]" if r[1] == MAU_SO_CHUNG else f"  [LECH] (mong doi {so(MAU_SO_CHUNG)})"))
    noi(f"  Nhom A / B / C                 : {so(r[2])} / {so(r[3])} / {so(r[4])}")
    noi(f"  Co gio_mua_lai_chat            : {so(r[5])}  ({pc(r[5], r[0])})")
    noi(f"  Co gio_mua_lai_long            : {so(r[6])}  ({pc(r[6], r[0])})")
    noi("")
    noi("Buoc tiep theo:  04_gan_nhan.py bang")


# ----------------------------------------------------------------------
# BUOC 2: Bang 1 va Bang 2
# ----------------------------------------------------------------------
def _ba_nhom(con, cot, W, tau):
    """Dem ba nhom cho mot (dinh nghia, W, tau) tren mau so chung."""
    return con.execute(f"""
        SELECT
            count(*) FILTER (WHERE {cot} IS NOT NULL AND {cot} <= {tau})        AS chuyen_doi_tre,
            count(*) FILTER (WHERE {cot} IS NOT NULL AND {cot} > {tau}
                             AND {cot} <= {W} * 24.0)                           AS hoan_mua,
            count(*) FILTER (WHERE {cot} IS NULL OR {cot} > {W} * 24.0)         AS bo_han,
            count(*)                                                            AS tong
        FROM read_parquet('{NHAN}')
        WHERE du_theo_doi_30
    """).fetchone()


def buoc_bang(con):
    tieu_de("BUOC 2: Bang 1 (ba nhom) va Bang 2 (do nhay theo W va tau)")
    if not os.path.exists(NHAN):
        sys.exit("Chua co nhan_gio.parquet. Chay:  04_gan_nhan.py nhan")

    # ---- Bang 1: W = 7, tau = 1 gio
    noi("")
    noi("BANG 1. Ba nhom voi W = 7 ngay va tau = 1 gio, tren mau so chung")
    noi("")
    noi(f"{'Nhom':<26}{'Chat':>12}{'':>10}{'Long':>12}{'':>10}")
    noi("-" * 74)
    ket = {}
    for ten_dn, cot in (("chat", "gio_mua_lai_chat"), ("long", "gio_mua_lai_long")):
        ket[ten_dn] = _ba_nhom(con, cot, 7, 1.0)
    tong = ket["chat"][3]
    hang_b1 = []
    for i, ten in enumerate(("Chuyen doi tre (<= tau)", "Hoan mua (tau den W)", "Bo han (sau W)")):
        c, l = ket["chat"][i], ket["long"][i]
        noi(f"{ten:<26}{so(c):>12}{pc(c, tong):>10}{so(l):>12}{pc(l, tong):>10}")
        hang_b1.append((ten, c, pc(c, tong), l, pc(l, tong)))
    noi("-" * 74)
    noi(f"{'TONG':<26}{so(tong):>12}{'100%':>10}{so(ket['long'][3]):>12}{'100%':>10}")
    noi("")
    if tong == MAU_SO_CHUNG:
        noi(f"  [DUNG] Mau so chung = {so(tong)}")
    else:
        noi(f"  [LECH] Mau so chung = {so(tong)}, mong doi {so(MAU_SO_CHUNG)}")

    ra1 = os.path.join(PQ, "bang1_ba_nhom.csv")
    with open(ra1, "w", encoding="utf-8") as f:
        f.write("Nhom,Chat (gio),Chat (%),Long (gio),Long (%)\n")
        for ten, c, cp, l, lp in hang_b1:
            f.write(f'"{ten}",{c},{cp},{l},{lp}\n')
        f.write(f'"TONG",{tong},100%,{ket["long"][3]},100%\n')
    noi(f"  Da ghi: {ra1}")

    # ---- Bang 2: do nhay theo W va tau
    noi("")
    noi("BANG 2. Do nhay theo W va tau (dinh nghia chat), tren mau so chung")
    noi("")
    noi(f"{'W':<10}{'tau':<12}{'Chuyen doi tre':>18}{'Hoan mua':>14}{'Bo han':>14}")
    noi("-" * 74)
    hang_b2 = []
    for W in W_LIST:
        for ten_tau, tau in TAU_LIST:
            ctre, hm, bh, tg = _ba_nhom(con, "gio_mua_lai_chat", W, tau)
            noi(f"{str(W) + ' ngay':<10}{ten_tau:<12}"
                f"{so(ctre) + ' ' + pc(ctre, tg):>18}"
                f"{so(hm) + ' ' + pc(hm, tg):>14}"
                f"{so(bh) + ' ' + pc(bh, tg):>14}")
            hang_b2.append((W, ten_tau, ctre, pc(ctre, tg), hm, pc(hm, tg), bh, pc(bh, tg)))
        noi("")

    ra2 = os.path.join(PQ, "bang2_do_nhay.csv")
    with open(ra2, "w", encoding="utf-8") as f:
        f.write("W (ngay),tau,Chuyen doi tre,%,Hoan mua,%,Bo han,%\n")
        for h in hang_b2:
            f.write(f"{h[0]},{h[1]},{h[2]},{h[3]},{h[4]},{h[5]},{h[6]},{h[7]}\n")
    noi(f"Da ghi: {ra2}")

    # ---- Do phu: so voi con so trong de cuong v2.1
    noi("")
    noi("DO PHU: ty le mua lai (chat) theo W, so voi de cuong v2.1")
    noi("")
    noi(f"{'W':<12}{'Ty le moi':>14}{'De cuong v2.1':>16}{'Lech (diem)':>14}{'Do phu':>12}")
    noi("-" * 74)

    dem = {}
    for W in W_LIST:
        dem[W] = con.execute(f"""
            SELECT count(*) FILTER (WHERE gio_mua_lai_chat IS NOT NULL
                                    AND gio_mua_lai_chat <= {W} * 24.0),
                   count(*)
            FROM read_parquet('{NHAN}') WHERE du_theo_doi_30
        """).fetchone()
    tong_30 = dem[30][0]

    for W in W_LIST:
        n_W, n_tong = dem[W]
        tl = 100.0 * n_W / n_tong
        dc = DO_PHU_DE_CUONG[W]
        phu = 100.0 * n_W / tong_30 if tong_30 else 0.0
        noi(f"{str(W) + ' ngay':<12}{tl:>13.2f}%{dc:>15.2f}%{tl - dc:>+14.2f}{phu:>11.1f}%")
    noi("-" * 74)
    noi("Cot 'Do phu' tinh so voi W = 30 ngay; lap luan chot W = 7 dua vao cot nay.")
    noi("De cuong v2.1 ghi do phu cua W = 7 la 80,7%.")

    # ---- Phan bo thoi gian quay lai trong 60 phut dau (K7 tren du lieu sach)
    noi("")
    noi("PHAN BO 60 PHUT DAU (chat), de doi chieu K7 va chot tau")
    noi("")
    noi(f"{'Trong vong':<16}{'So gio':>14}{'% mau so chung':>18}")
    noi("-" * 74)
    mau = dem[30][1]
    for phut in (5, 15, 30, 60, 120):
        n = con.execute(f"""
            SELECT count(*) FROM read_parquet('{NHAN}')
            WHERE du_theo_doi_30 AND gio_mua_lai_chat IS NOT NULL
              AND gio_mua_lai_chat <= {phut} / 60.0
        """).fetchone()[0]
        noi(f"{str(phut) + ' phut':<16}{so(n):>14}{pc(n, mau):>18}")
    noi("-" * 74)

    noi("")
    noi("Dau ra dung cho task 27 (bang va hinh RQ1) va cho RQ2, RQ3:")
    noi(f"  {NHAN}")
    noi(f"  {ra1}")
    noi(f"  {ra2}")


BUOC = {"nhan": buoc_nhan, "bang": buoc_bang}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in list(BUOC) + ["tatca"]:
        noi(__doc__)
        sys.exit(1)
    con = mo_db()
    try:
        if sys.argv[1] == "tatca":
            for ten in BUOC:
                BUOC[ten](con)
        else:
            BUOC[sys.argv[1]](con)
    finally:
        con.close()


if __name__ == "__main__":
    main()
