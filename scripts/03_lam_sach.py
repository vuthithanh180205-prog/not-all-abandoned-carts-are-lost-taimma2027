#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_lam_sach.py  --  Lam sach du lieu va chuyen sang Parquet (KLTN Vu Thi Thanh)

Ap dung 8 quy tac lam sach da chot trong de cuong v2.1 muc 6.
Nguyen tac: KHONG quy tac nao duoc lam mat mot su kien purchase, TRU
quy tac 3. Quy tac 3 gop 905 dong purchase trung hoan toan (0,07% trong
1.286.102 dong purchase con lai); K6 xac nhan day la loi ghi log lap.
Bay quy tac con lai khong lam mat dong mua nao - buoc tu kiem o cuoi
file kiem quy tac 1 va 2.
Cac quy tac loc theo pham vi (quy tac 4, 5) duoc ghi thanh CO (flag),
khong xoa dong, de buoc gan nhan van tra cuu duoc toan bo lich su mua.

Cach chay (chay lan luot, moi buoc ghi ket qua ra dia nen dung giua chung
roi chay tiep duoc):

    python3 03_lam_sach.py sukien     # buoc 1: doc CSV, bo dong trung, ghi Parquet
    python3 03_lam_sach.py phien      # buoc 2: bang phien
    python3 03_lam_sach.py gio        # buoc 3: bang gio theo (phien, san pham)
    python3 03_lam_sach.py luong      # buoc 4: bang luong du lieu + tu kiem tra

    python3 03_lam_sach.py tatca      # chay het 4 buoc

Bien moi truong (co the bo qua, da co mac dinh):
    KLTN_CSV      thu muc chua cac file CSV cosmetics  (mac dinh ~/KLTN/03_DuLieu/cosmetics)
    KLTN_WORK     thu muc lam viec                     (mac dinh ~/kltn_work)
    KLTN_RAM      gioi han bo nho cho DuckDB           (mac dinh 2GB)

Dau ra, tat ca nam trong $KLTN_WORK/parquet/ :
    su_kien/<ten_file>.parquet     bang su kien da bo dong trung (8 cot)
    phien.parquet                  mot dong moi phien
    gio_san_pham.parquet           mot dong moi cap (phien, san pham)
    bang_luong_du_lieu.csv         bang luong du lieu de dan vao bao cao
"""

import os
import sys
import glob
import time
import shutil

try:
    import duckdb
except ImportError:
    sys.exit("Thieu thu vien duckdb. Chay:  pip install duckdb")

HOME = os.path.expanduser("~")
CSV_DIR = os.environ.get("KLTN_CSV", os.path.join(HOME, "KLTN", "03_DuLieu", "cosmetics"))
WORK = os.environ.get("KLTN_WORK", os.path.join(HOME, "kltn_work"))
RAM = os.environ.get("KLTN_RAM", "2GB")

PQ = os.path.join(WORK, "parquet")
PQ_SU_KIEN = os.path.join(PQ, "su_kien")
GLOB_SU_KIEN = os.path.join(PQ_SU_KIEN, "*.parquet")
DB = os.path.join(WORK, "lamsach.duckdb")

# Cac con so da xac minh o tuan 1 va 2, dung de tu kiem tra
CHUAN = {
    "tong_dong_tho": 20_692_840,
    "dong_trung": 1_109_098,
    "dong_sau_khi_bo_trung": 19_583_742,
    "so_phien_nhieu_user": 272,
    "so_phien_gio": 985_780,
    "so_gio_bi_bo": 859_491,
    "mau_so_chung": 686_439,
    "remove_sau_mua": 5_168,
}

# 8 cot giu lai. Bo cot category_code vi dai va gan nhu luon trung voi category_id.
COT = """
    CAST(event_time AS TIMESTAMP)        AS event_time,
    event_type,
    CAST(product_id AS BIGINT)           AS product_id,
    CAST(category_id AS HUGEINT)         AS category_id,
    NULLIF(TRIM(brand), '')              AS brand,
    CAST(price AS DOUBLE)                AS price,
    CAST(user_id AS BIGINT)              AS user_id,
    NULLIF(TRIM(user_session), '')       AS user_session
"""


def noi(*a):
    print(*a, flush=True)


def tieu_de(s):
    noi("\n" + "=" * 70)
    noi(s)
    noi("=" * 70)


def mo_db():
    os.makedirs(WORK, exist_ok=True)
    # KLTN_DB_TAM=1: chay trong bo nho, dung khi chi can dung lai mot tep
    # parquet ma khong can bang luu trong lamsach.duckdb.
    con = duckdb.connect(":memory:" if os.environ.get("KLTN_DB_TAM") == "1" else DB)
    con.execute(f"PRAGMA memory_limit='{RAM}'")
    # Thu muc tam phai nam NGOAI thu muc ket noi: thu muc ket noi co the
    # khong cho xoa tep, ma DuckDB can xoa tep tam cua no.
    import tempfile
    spill = os.path.join(tempfile.gettempdir(), "kltn_spill")
    os.makedirs(spill, exist_ok=True)
    con.execute(f"PRAGMA temp_directory='{spill}'")
    con.execute("PRAGMA threads=4")
    return con


def kiem_tra_dia(can_gb=1.5):
    free = shutil.disk_usage(WORK if os.path.isdir(WORK) else HOME).free / 1e9
    noi(f"Dia con trong: {free:.1f} GB")
    if free < can_gb:
        noi(f"CANH BAO: can khoang {can_gb} GB. Xoa bot file tam hoac doi KLTN_WORK")
        noi("sang o ngoai roi chay lai, vi du:")
        noi("    export KLTN_WORK=/Volumes/OCNGOAI/kltn_work")


def so(n):
    return f"{n:,}".replace(",", ".")


def ty_le(a, b):
    return f"{100.0 * a / b:.2f}%" if b else "-"


def so_sanh(ten, thuc_te, chuan_key):
    mong = CHUAN[chuan_key]
    ok = thuc_te == mong
    noi(f"  [{'DUNG' if ok else 'LECH'}] {ten}: {so(thuc_te)}"
        + ("" if ok else f"  (tuan 1-2 ghi {so(mong)}, lech {so(thuc_te - mong)})"))
    return ok


# ----------------------------------------------------------------------
# BUOC 1: su kien
# ----------------------------------------------------------------------
def buoc_sukien(con):
    tieu_de("BUOC 1: Doc CSV, bo dong trung hoan toan (quy tac 3), ghi Parquet")
    kiem_tra_dia()

    files = sorted(glob.glob(os.path.join(CSV_DIR, "*.csv")))
    if not files:
        sys.exit(f"Khong thay file CSV nao trong {CSV_DIR}\n"
                 f"Dat lai bien KLTN_CSV cho dung thu muc.")
    noi(f"Thu muc CSV : {CSV_DIR}")
    noi(f"So file     : {len(files)}")

    os.makedirs(PQ_SU_KIEN, exist_ok=True)

    tong_tho = 0
    tong_sach = 0
    noi("")
    noi(f"{'File':<28}{'Dong tho':>14}{'Sau bo trung':>16}{'Trung':>12}")
    noi("-" * 70)

    for f in files:
        ten = os.path.splitext(os.path.basename(f))[0]
        ra = os.path.join(PQ_SU_KIEN, ten + ".parquet")

        if os.path.exists(ra):
            n_sach = con.execute(f"SELECT count(*) FROM read_parquet('{ra}')").fetchone()[0]
            n_tho = con.execute(
                f"SELECT count(*) FROM read_csv_auto('{f}', header=true)").fetchone()[0]
            noi(f"{ten:<28}{so(n_tho):>14}{so(n_sach):>16}{so(n_tho - n_sach):>12}  (da co, bo qua)")
            tong_tho += n_tho
            tong_sach += n_sach
            continue

        t0 = time.time()
        n_tho = con.execute(
            f"SELECT count(*) FROM read_csv_auto('{f}', header=true)").fetchone()[0]

        # DISTINCT trong tung file. Moi file la mot thang, mot dong trung
        # hoan toan khong the nam o hai thang khac nhau vi event_time co ca
        # ngay thang, nen bo trung theo file tuong duong bo trung toan bo.
        con.execute(f"""
            COPY (
                SELECT DISTINCT {COT}
                FROM read_csv_auto('{f}', header=true)
            ) TO '{ra}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        n_sach = con.execute(f"SELECT count(*) FROM read_parquet('{ra}')").fetchone()[0]
        tong_tho += n_tho
        tong_sach += n_sach
        noi(f"{ten:<28}{so(n_tho):>14}{so(n_sach):>16}{so(n_tho - n_sach):>12}"
            f"  ({time.time() - t0:.0f}s)")

    noi("-" * 70)
    noi(f"{'TONG':<28}{so(tong_tho):>14}{so(tong_sach):>16}{so(tong_tho - tong_sach):>12}")
    noi("")
    noi("Tu kiem tra quy tac 3:")
    so_sanh("Tong dong tho", tong_tho, "tong_dong_tho")
    so_sanh("Dong trung bi xoa", tong_tho - tong_sach, "dong_trung")
    so_sanh("Dong con lai", tong_sach, "dong_sau_khi_bo_trung")

    # Quy tac 1 va 2: dem, khong xoa
    noi("")
    noi("Quy tac 1 (thieu user_session) va quy tac 2 (gia <= 0): chi dem, khong xoa")
    r = con.execute(f"""
        SELECT
            count(*) FILTER (WHERE user_session IS NULL)                            AS thieu_phien,
            count(*) FILTER (WHERE user_session IS NULL AND event_type='purchase')  AS thieu_phien_mua,
            count(*) FILTER (WHERE price IS NULL OR price <= 0)                     AS gia_xau,
            count(*) FILTER (WHERE (price IS NULL OR price <= 0)
                             AND event_type='purchase')                             AS gia_xau_mua
        FROM read_parquet('{GLOB_SU_KIEN}')
    """).fetchone()
    noi(f"  Dong thieu user_session        : {so(r[0])} ({ty_le(r[0], tong_sach)})")
    noi(f"    trong do la purchase         : {so(r[1])}  <- quy tac 1 khong lam mat su kien mua"
        if r[1] == 0 else
        f"    trong do la purchase         : {so(r[1])}  <- CAN THAN: co purchase thieu phien")
    noi(f"  Dong gia <= 0 hoac thieu gia   : {so(r[2])}")
    noi(f"    trong do la purchase         : {so(r[3])}  <- neu xoa theo gia se mat tung nay su kien mua")

    noi("")
    noi(f"Da ghi: {PQ_SU_KIEN}")
    noi("Buoc tiep theo:  python3 03_lam_sach.py phien")


# ----------------------------------------------------------------------
# BUOC 2: phien
# ----------------------------------------------------------------------
def buoc_phien(con):
    tieu_de("BUOC 2: Bang phien (quy tac 1, 4, 5, 7, 8)")

    if not glob.glob(GLOB_SU_KIEN):
        sys.exit("Chua co bang su kien. Chay truoc:  python3 03_lam_sach.py sukien")

    # Moc thoi gian cua bo du lieu, de tinh quy tac 4 (30 ngay cuoi)
    tmin, tmax = con.execute(f"""
        SELECT min(event_time), max(event_time) FROM read_parquet('{GLOB_SU_KIEN}')
    """).fetchone()
    noi(f"Du lieu tu {tmin} den {tmax}  (gio UTC, quy tac 7)")
    noi(f"Moc 30 ngay cuoi: phien ket thuc sau {tmax} - 30 ngay se bi loai khoi mau so chung")

    # Quy tac 8: phien co nhieu hon mot user_id
    nhieu_user = con.execute(f"""
        SELECT count(*) FROM (
            SELECT user_session
            FROM read_parquet('{GLOB_SU_KIEN}')
            WHERE user_session IS NOT NULL
            GROUP BY user_session
            HAVING count(DISTINCT user_id) > 1
        )
    """).fetchone()[0]
    noi("")
    noi("Tu kiem tra quy tac 8:")
    so_sanh("Phien co nhieu user_id (bi loai)", nhieu_user, "so_phien_nhieu_user")

    ra = os.path.join(PQ, "phien.parquet")
    noi("")
    noi("Dang dung bang phien...")
    t0 = time.time()
    con.execute(f"""
        COPY (
            WITH ev AS (
                SELECT * FROM read_parquet('{GLOB_SU_KIEN}')
                WHERE user_session IS NOT NULL          -- quy tac 1
            ),
            loai AS (                                    -- quy tac 8
                SELECT user_session
                FROM ev GROUP BY user_session
                HAVING count(DISTINCT user_id) > 1
            )
            SELECT
                e.user_session,
                any_value(e.user_id)                                      AS user_id,
                min(e.event_time)                                         AS bat_dau,
                max(e.event_time)                                         AS ket_thuc,
                count(*)                                                  AS so_su_kien,
                count(*) FILTER (WHERE e.event_type='view')               AS so_xem,
                count(*) FILTER (WHERE e.event_type='cart')               AS so_them_gio,
                count(*) FILTER (WHERE e.event_type='remove_from_cart')   AS so_xoa_gio,
                count(*) FILTER (WHERE e.event_type='purchase')           AS so_mua,
                count(DISTINCT e.product_id)                              AS so_sp_xem_qua,
                count(DISTINCT e.product_id) FILTER (WHERE e.event_type='cart')
                                                                          AS so_sp_them_gio,
                (count(*) FILTER (WHERE e.event_type='cart')) > 0         AS co_them_gio,
                (count(*) FILTER (WHERE e.event_type='purchase')) > 0     AS co_mua_trong_phien,
                -- quy tac 4: phien ket thuc trong 30 ngay cuoi thi khong vao mau so chung
                max(e.event_time) > (TIMESTAMP '{tmax}' - INTERVAL 30 DAY)
                                                                          AS trong_30_ngay_cuoi,
                -- quy tac 5: thang 10/2019 chi dung tinh lich su, khong dua vao mo hinh RQ2
                max(e.event_time) < TIMESTAMP '2019-11-01'                AS giai_doan_khoi_dong
            FROM ev e
            WHERE e.user_session NOT IN (SELECT user_session FROM loai)
            GROUP BY e.user_session
        ) TO '{ra}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    noi(f"Xong trong {time.time() - t0:.0f}s -> {ra}")

    r = con.execute(f"""
        SELECT
            count(*)                                                        AS tong_phien,
            count(*) FILTER (WHERE co_them_gio)                             AS phien_gio,
            count(*) FILTER (WHERE co_them_gio AND NOT co_mua_trong_phien)  AS gio_bi_bo,
            count(*) FILTER (WHERE co_them_gio AND NOT co_mua_trong_phien
                             AND NOT trong_30_ngay_cuoi)                    AS mau_so_chung,
            count(*) FILTER (WHERE giai_doan_khoi_dong)                     AS phien_thang_10
        FROM read_parquet('{ra}')
    """).fetchone()

    noi("")
    noi("Tu kiem tra quy tac 4:")
    noi(f"  Tong so phien (sau quy tac 1 va 8): {so(r[0])}")
    so_sanh("Phien co them gio", r[1], "so_phien_gio")
    so_sanh("Gio bi bo (khong mua trong phien)", r[2], "so_gio_bi_bo")
    so_sanh("Mau so chung (bo 30 ngay cuoi)", r[3], "mau_so_chung")
    noi(f"  Phien thuoc giai doan khoi dong 10/2019: {so(r[4])}  (quy tac 5, khong dua vao RQ2)")
    noi("")
    noi("Buoc tiep theo:  python3 03_lam_sach.py gio")


# ----------------------------------------------------------------------
# BUOC 3: gio theo (phien, san pham)
# ----------------------------------------------------------------------
def buoc_gio(con):
    tieu_de("BUOC 3: Bang gio theo (phien, san pham) -- quy tac 2, 6 va nhom A/B/C")

    phien_pq = os.path.join(PQ, "phien.parquet")
    if not os.path.exists(phien_pq):
        sys.exit("Chua co bang phien. Chay truoc:  python3 03_lam_sach.py phien")

    # Quy tac 6: remove_from_cart xay ra SAU khi da mua chinh san pham do
    # trong cung phien thi khong phai khach doi y, bo qua khi tinh gio rong
    # va dac trung xoa.
    remove_sau_mua = con.execute(f"""
        WITH ev AS (
            SELECT * FROM read_parquet('{GLOB_SU_KIEN}') WHERE user_session IS NOT NULL
        ),
        mua AS (
            SELECT user_session, product_id, min(event_time) AS mua_dau
            FROM ev WHERE event_type='purchase'
            GROUP BY user_session, product_id
        )
        SELECT count(*)
        FROM ev e JOIN mua m
          ON e.user_session = m.user_session AND e.product_id = m.product_id
        WHERE e.event_type='remove_from_cart' AND e.event_time >= m.mua_dau
    """).fetchone()[0]

    tong_remove = con.execute(f"""
        SELECT count(*) FROM read_parquet('{GLOB_SU_KIEN}')
        WHERE event_type='remove_from_cart' AND user_session IS NOT NULL
    """).fetchone()[0]

    noi("Tu kiem tra quy tac 6:")
    so_sanh("remove_from_cart xay ra sau khi mua", remove_sau_mua, "remove_sau_mua")
    noi(f"  Tren tong {so(tong_remove)} su kien xoa = {ty_le(remove_sau_mua, tong_remove)}")
    noi("  -> quy tac 6 gan nhu khong co tac dung, van ap dung de giu dinh nghia sach")

    ra = os.path.join(PQ, "gio_san_pham.parquet")
    noi("")
    noi("Dang dung bang gio...")
    t0 = time.time()
    con.execute(f"""
        COPY (
            WITH ev AS (
                SELECT e.*
                FROM read_parquet('{GLOB_SU_KIEN}') e
                JOIN read_parquet('{phien_pq}') p USING (user_session)
            ),
            mua AS (
                SELECT user_session, product_id, min(event_time) AS mua_dau
                FROM ev WHERE event_type='purchase'
                GROUP BY user_session, product_id
            ),
            ev2 AS (
                SELECT
                    e.*,
                    -- quy tac 6
                    (e.event_type='remove_from_cart' AND m.mua_dau IS NOT NULL
                     AND e.event_time >= m.mua_dau)                       AS xoa_sau_mua
                FROM ev e
                LEFT JOIN mua m
                  ON e.user_session=m.user_session AND e.product_id=m.product_id
            )
            SELECT
                user_session,
                product_id,
                any_value(user_id)                                            AS user_id,
                any_value(category_id)                                        AS category_id,
                any_value(brand)                                              AS brand,
                -- quy tac 2: chi lay gia > 0, gia xau thanh NULL chu khong xoa dong
                max(price) FILTER (WHERE price > 0)                           AS gia,
                (count(*) FILTER (WHERE price IS NULL OR price <= 0)) > 0     AS co_gia_xau,

                count(*) FILTER (WHERE event_type='cart')                     AS so_lan_them,
                min(event_time) FILTER (WHERE event_type='cart')              AS them_lan_dau,
                max(event_time) FILTER (WHERE event_type='cart')              AS them_lan_cuoi,

                count(*) FILTER (WHERE event_type='remove_from_cart')         AS so_su_kien_xoa_tho,
                count(*) FILTER (WHERE event_type='remove_from_cart'
                                 AND NOT xoa_sau_mua)                         AS so_su_kien_xoa,
                (count(*) FILTER (WHERE event_type='remove_from_cart'
                                  AND NOT xoa_sau_mua)) > 0                   AS co_xoa,

                (count(*) FILTER (WHERE event_type='purchase')) > 0           AS co_mua_trong_phien,
                min(event_time) FILTER (WHERE event_type='purchase')          AS mua_luc,

                -- trang thai cuoi cua san pham trong phien (D6 / quy tac nhom A,B,C):
                -- su kien cuoi cung trong so cart va remove hop le
                -- K5-21.12.26 muc 2: arg_max chon ngau nhien khi su kien them va
                -- xoa trung dung mot giay, nen ba dac trung suy ra tu cot nay khong
                -- tai lap duoc. Sap xep ro rang bang khoa ghep, uu tien
                -- 'remove_from_cart' khi hoa, giong quy tac da dung o 09_dac_trung.py.
                arg_max(event_type,
                        epoch(event_time) * 2
                        + CASE WHEN event_type = 'remove_from_cart' THEN 1 ELSE 0 END
                ) FILTER (
                    WHERE event_type IN ('cart','remove_from_cart')
                      AND NOT xoa_sau_mua
                )                                                             AS trang_thai_cuoi,

                -- so cap co su kien them va xoa trung dung mot giay: luc do
                -- thu tu la ngau nhien, ghi lai de neu trong phan han che
                (max(event_time) FILTER (WHERE event_type='cart')
                 = max(event_time) FILTER (WHERE event_type='remove_from_cart'
                                           AND NOT xoa_sau_mua))              AS hoa_mot_giay
            FROM ev2
            GROUP BY user_session, product_id
            HAVING count(*) FILTER (WHERE event_type='cart') > 0
        ) TO '{ra}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    noi(f"Xong trong {time.time() - t0:.0f}s -> {ra}")

    r = con.execute(f"""
        SELECT count(*), count(DISTINCT user_session),
               count(*) FILTER (WHERE hoa_mot_giay)
        FROM read_parquet('{ra}')
    """).fetchone()
    noi("")
    noi(f"  So cap (phien, san pham) co them gio : {so(r[0])}")
    noi(f"  So phien co them gio                 : {so(r[1])}")
    noi(f"  Cap co them va xoa trung dung 1 giay : {so(r[2])}  (thu tu ngau nhien, neu o phan han che)")

    # Nhom A / B / C theo trang thai cuoi, tren mau so chung
    noi("")
    noi("Nhom A, B, C theo trang thai cuoi, tren mau so chung (gio bi bo, bo 30 ngay cuoi):")
    nhom = con.execute(f"""
        WITH g AS (
            SELECT g.*
            FROM read_parquet('{ra}') g
            JOIN read_parquet('{phien_pq}') p USING (user_session)
            WHERE p.co_them_gio AND NOT p.co_mua_trong_phien
              AND NOT p.trong_30_ngay_cuoi
        ),
        theo_phien AS (
            SELECT user_session,
                   count(*)                                                  AS sp,
                   count(*) FILTER (WHERE trang_thai_cuoi='remove_from_cart') AS sp_xoa
            FROM g GROUP BY user_session
        )
        SELECT
            CASE WHEN sp_xoa = 0   THEN 'A - khong xoa san pham nao'
                 WHEN sp_xoa < sp  THEN 'B - xoa mot phan'
                 ELSE                   'C - xoa het' END AS nhom,
            count(*) AS so_phien
        FROM theo_phien GROUP BY ALL ORDER BY nhom
    """).fetchall()
    tong_nhom = sum(x[1] for x in nhom)
    for ten, n in nhom:
        noi(f"  {ten:<32}{so(n):>12}{ty_le(n, tong_nhom):>10}")
    noi(f"  {'TONG':<32}{so(tong_nhom):>12}")
    so_sanh("Tong khop mau so chung", tong_nhom, "mau_so_chung")
    noi("")
    noi("Buoc tiep theo:  python3 03_lam_sach.py luong")


# ----------------------------------------------------------------------
# BUOC 4: bang luong du lieu
# ----------------------------------------------------------------------
def buoc_luong(con):
    tieu_de("BUOC 4: Bang luong du lieu")

    phien_pq = os.path.join(PQ, "phien.parquet")
    gio_pq = os.path.join(PQ, "gio_san_pham.parquet")
    for f in (phien_pq, gio_pq):
        if not os.path.exists(f):
            sys.exit(f"Thieu {f}. Chay lai cac buoc truoc.")

    files = sorted(glob.glob(os.path.join(CSV_DIR, "*.csv")))
    if not files:
        sys.exit(f"Khong thay file CSV nao trong {CSV_DIR}")
    noi("Dang dem lai so dong tho tu CSV...")
    tho = 0
    for f in files:
        tho += con.execute(
            f"SELECT count(*) FROM read_csv_auto('{f}', header=true)").fetchone()[0]

    tong_sach = con.execute(
        f"SELECT count(*) FROM read_parquet('{GLOB_SU_KIEN}')").fetchone()[0]
    thieu_phien = con.execute(
        f"SELECT count(*) FROM read_parquet('{GLOB_SU_KIEN}') WHERE user_session IS NULL"
    ).fetchone()[0]
    nhieu_user = con.execute(f"""
        SELECT count(*) FROM (
            SELECT user_session FROM read_parquet('{GLOB_SU_KIEN}')
            WHERE user_session IS NOT NULL
            GROUP BY user_session HAVING count(DISTINCT user_id) > 1
        )
    """).fetchone()[0]
    p = con.execute(f"""
        SELECT count(*),
               count(*) FILTER (WHERE co_them_gio),
               count(*) FILTER (WHERE co_them_gio AND NOT co_mua_trong_phien),
               count(*) FILTER (WHERE co_them_gio AND NOT co_mua_trong_phien
                                AND NOT trong_30_ngay_cuoi),
               count(*) FILTER (WHERE co_them_gio AND NOT co_mua_trong_phien
                                AND NOT trong_30_ngay_cuoi AND NOT giai_doan_khoi_dong)
        FROM read_parquet('{phien_pq}')
    """).fetchone()

    hang = [
        ("0", "Du lieu tho doc tu CSV", tho, "", ""),
        ("3", "Bo dong trung hoan toan", tong_sach, tho - tong_sach,
         "Quy tac 3. K6 xac nhan la loi ghi log lap"),
        ("1", "Dong con lai co user_session", tong_sach - thieu_phien, thieu_phien,
         "Quy tac 1. Khong co dong purchase nao bi loai"),
        ("8", "Phien hop le", p[0], nhieu_user,
         "Quy tac 8. Loai phien co nhieu user_id"),
        ("-", "Phien co them gio", p[1], p[0] - p[1], "Don vi phan tich"),
        ("-", "Gio bi bo (khong mua trong phien)", p[2], p[1] - p[2], ""),
        ("4", "Mau so chung (bo 30 ngay cuoi)", p[3], p[2] - p[3],
         "Quy tac 4. Dung chung cho moi W tu 1 den 30 ngay"),
        ("5", "Dua vao mo hinh RQ2 (bo 10/2019)", p[4], p[3] - p[4],
         "Quy tac 5. Thang 10/2019 chi dung tinh lich su khach"),
    ]

    noi("")
    noi(f"{'QT':<4}{'Buoc':<40}{'Con lai':>14}{'Mat di':>12}")
    noi("-" * 70)
    for qt, ten, con_lai, mat, _ in hang:
        noi(f"{qt:<4}{ten:<40}{so(con_lai):>14}{(so(mat) if mat != '' else ''):>12}")
    noi("-" * 70)

    ra = os.path.join(PQ, "bang_luong_du_lieu.csv")
    with open(ra, "w", encoding="utf-8") as f:
        f.write("Quy tac,Buoc,So dong hoac phien con lai,Mat di,Ghi chu\n")
        for qt, ten, con_lai, mat, ghi in hang:
            f.write(f'"{qt}","{ten}",{con_lai},{mat if mat != "" else ""},"{ghi}"\n')
    noi(f"Da ghi bang luong du lieu: {ra}")

    noi("")
    noi("Quy tac 2 (gia <= 0) va quy tac 6 (remove sau mua) khong lam mat dong nao,")
    noi("chung chi doi cach tinh: gia xau thanh NULL, remove sau mua bi bo qua.")
    noi("Quy tac 7: event_time la gio UTC, khong ro mui gio cua hang. Ghi ro o phan han che.")

    noi("")
    tieu_de("TOM TAT TU KIEM TRA")
    kq = []
    kq.append(so_sanh("Dong sau khi bo trung", tong_sach, "dong_sau_khi_bo_trung"))
    kq.append(so_sanh("Phien co them gio", p[1], "so_phien_gio"))
    kq.append(so_sanh("Gio bi bo", p[2], "so_gio_bi_bo"))
    kq.append(so_sanh("Mau so chung", p[3], "mau_so_chung"))
    noi("")
    if all(kq):
        noi("TAT CA KHOP voi so da bao cao o tuan 1 va 2.")
    else:
        noi("CO SO LECH. Dung lai, doc ky dong [LECH] o tren truoc khi gan nhan.")
    noi("")
    noi("Dau ra dung cho buoc gan nhan (task 26):")
    noi(f"  {GLOB_SU_KIEN}")
    noi(f"  {os.path.join(PQ, 'phien.parquet')}")
    noi(f"  {os.path.join(PQ, 'gio_san_pham.parquet')}")


BUOC = {
    "sukien": buoc_sukien,
    "phien": buoc_phien,
    "gio": buoc_gio,
    "luong": buoc_luong,
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in list(BUOC) + ["tatca"]:
        noi(__doc__)
        sys.exit(1)
    os.makedirs(PQ, exist_ok=True)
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
