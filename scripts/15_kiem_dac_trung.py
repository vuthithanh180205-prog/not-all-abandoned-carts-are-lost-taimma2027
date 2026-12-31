# -*- coding: utf-8 -*-
"""
15_kiem_dac_trung.py

Bo kiem ro ri theo K3-16.12.26 muc 4, chay tren dinh nghia MOI.

  1    Khong su kien nao tu t_start tro di duoc dem vao dac trung lich su
  2    ls_so_gio_bo_30n khong dung nhan bo_han 7 ngay
  3a   ls_so_luot_xem_30n khong gom luot xem tu t_start tro di
  3b   ls_so_gio_bo_30n khong dung lan mua sau t_start
  3c   ls_so_lan_mua_30n khong gom lan mua tu t_start tro di
  4    BAT BIEN VOI TUONG LAI: xoa moi su kien tu t_start tro di cua
       nguoi do roi tinh lai 11 dac trung, gia tri phai khong doi
  5    Tinh lai 11 dac trung bang truy van doc lap, khop hoan toan

Dan so: 505.944 gio thuoc ba tap huan_luyen, kiem_dinh, kiem_tra.
Phep kiem 4 chay tren mau 5.000 gio.

Ma thoat 0 khi tat ca dat, 1 khi co phep hong.
"""
import os, sys, tempfile, time
import duckdb

WORK = os.environ.get("KLTN_WORK", os.path.expanduser("~/kltn_work"))
PQ = os.path.join(WORK, "parquet")
NHAN = os.path.join(PQ, "nhan_gio.parquet")
SUKIEN = os.path.join(PQ, "su_kien", "*.parquet")
GIOSP = os.path.join(PQ, "gio_san_pham.parquet")
DT = os.path.join(PQ, "dac_trung.parquet")
RA = os.path.join(WORK, "kiem_dac_trung.txt")

TAP = "('huan_luyen','kiem_dinh','kiem_tra')"
CO_MAU = 5000
HAT = 42

LS = ["ls_so_phien_30n", "ls_so_lan_mua_30n", "ls_so_gio_bo_30n",
      "ls_so_luot_xem_30n", "ls_ngay_tu_mua_cuoi", "ls_chua_tung_mua",
      "ls_co_mua_30n"]
GT = ["gt_so_sp_ton", "gt_co_gio_ton", "gt_so_sp_them_lai", "gt_co_them_lai_sp_cu"]
MUOI_MOT = LS + GT

dong = []
def noi(s=""):
    print(s, flush=True); dong.append(s)

def vn(n):
    return f"{n:,}".replace(",", ".")

ket = []
def kiem(ten, vi_pham, vi_sao=""):
    dat = (vi_pham == 0)
    noi("  [%s] %-56s vi pham = %s" % ("DAT" if dat else "HONG", ten, vn(vi_pham)))
    if not dat and vi_sao:
        noi("        -> %s" % vi_sao)
    ket.append(dat)
    return dat

con = duckdb.connect()
con.execute("PRAGMA threads=3")
spill = os.environ.get("KLTN_SPILL", os.path.join(tempfile.gettempdir(), "kltn_spill"))
os.makedirs(spill, exist_ok=True)
con.execute(f"PRAGMA temp_directory='{spill}'")

t0 = time.time()
noi("=== BO KIEM DAC TRUNG (K3-16.12.26 muc 4) ===")
tong = con.execute(f"SELECT count(*) FROM read_parquet('{NHAN}') WHERE tap IN {TAP}").fetchone()[0]
noi(f"Dan so: {vn(tong)} gio trong ba tap mo hinh")

# ---- Cua so su kien dung chung cho phep kiem 1, 3a, 3b, 3c, 5 ----
con.execute(f"""
CREATE TEMP TABLE lai AS
WITH sk AS (
  SELECT g.user_session AS gio, e.user_session AS ps, e.event_type
  FROM read_parquet('{NHAN}') g
  JOIN read_parquet('{SUKIEN}') e
    ON e.user_id = g.user_id AND e.user_session <> g.user_session
   AND e.event_time <  g.t_start
   AND e.event_time >= g.t_start - INTERVAL 30 DAYS
  WHERE g.tap IN {TAP}
),
tp AS (
  SELECT gio, ps,
         max(CASE WHEN event_type = 'cart'     THEN 1 ELSE 0 END) AS co_them,
         max(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS co_mua,
         count(*) FILTER (WHERE event_type = 'view')     AS xem,
         count(*) FILTER (WHERE event_type = 'purchase') AS mua
  FROM sk GROUP BY gio, ps
)
SELECT gio AS user_session,
       count(*)                                           AS ls_so_phien_30n,
       sum(mua)                                           AS ls_so_lan_mua_30n,
       sum(xem)                                           AS ls_so_luot_xem_30n,
       count(*) FILTER (WHERE co_them = 1 AND co_mua = 0) AS ls_so_gio_bo_30n
FROM tp GROUP BY gio""")

noi()
noi("Phep kiem 1. Khong su kien nao tu t_start tro di bi dem vao")
n = con.execute(f"""
  SELECT count(*) FROM read_parquet('{NHAN}') g
  JOIN read_parquet('{SUKIEN}') e
    ON e.user_id = g.user_id AND e.user_session <> g.user_session
   AND e.event_time >= g.t_start
   AND e.event_time <  g.t_start + INTERVAL 30 DAYS
  JOIN read_parquet('{DT}') d ON d.user_session = g.user_session
  WHERE g.tap IN {TAP}
    AND d.ls_so_luot_xem_30n <> coalesce(
      (SELECT l.ls_so_luot_xem_30n FROM lai l WHERE l.user_session = g.user_session), 0)
""").fetchone()[0]
kiem("Dac trung khop voi ban tinh chi tu su kien truoc t_start", n,
     "Con duong nao do van dang doc su kien tu t_start tro di.")

noi()
noi("Phep kiem 2. ls_so_gio_bo_30n khong dung nhan bo_han 7 ngay")
n = con.execute(f"""
  SELECT count(*) FROM read_parquet('{DT}') d
  JOIN lai l USING (user_session)
  JOIN read_parquet('{NHAN}') g USING (user_session)
  WHERE g.tap IN {TAP} AND d.ls_so_gio_bo_30n <> coalesce(l.ls_so_gio_bo_30n, 0)""").fetchone()[0]
kiem("Dem lai tu su kien trong phien khop voi cot da luu", n,
     "Cot da luu khac so dem lai; co the dang dung nhan 7 ngay.")

noi()
noi("Phep kiem 3. Tung dac trung dem khong gom su kien sau t_start")
for ten, cot in (("3a. ls_so_luot_xem_30n", "ls_so_luot_xem_30n"),
                 ("3b. ls_so_gio_bo_30n", "ls_so_gio_bo_30n"),
                 ("3c. ls_so_lan_mua_30n", "ls_so_lan_mua_30n")):
    n = con.execute(f"""
      SELECT count(*) FROM read_parquet('{DT}') d
      JOIN read_parquet('{NHAN}') g USING (user_session)
      LEFT JOIN lai l USING (user_session)
      WHERE g.tap IN {TAP} AND d.{cot} <> coalesce(l.{cot}, 0)""").fetchone()[0]
    kiem(ten, n, "Gia tri da luu khac ban tinh chi tu su kien truoc t_start.")

noi()
noi(f"Phep kiem 4. Bat bien voi tuong lai, mau {vn(CO_MAU)} gio, ca 11 dac trung")
con.execute(f"""
CREATE TEMP TABLE mau AS
-- Mau xac dinh theo hash, de hai lan chay cho dung mot mau.
SELECT user_session, user_id, t_start FROM read_parquet('{NHAN}')
WHERE tap IN {TAP} AND hash(user_session) % 101 = {HAT} % 101""")

# Bang su kien DA XOA TUONG LAI: chi giu su kien truoc t_start cua chinh gio do.
con.execute(f"""
CREATE TEMP TABLE sk_cat AS
SELECT m.user_session AS gio, m.user_id, m.t_start,
       e.user_session AS ps, e.event_type, e.event_time, e.product_id
FROM mau m
JOIN read_parquet('{SUKIEN}') e
  ON e.user_id = m.user_id AND e.event_time < m.t_start""")
noi("  Da xoa moi su kien tu t_start tro di; bang con %s dong." %
    vn(con.execute("SELECT count(*) FROM sk_cat").fetchone()[0]))

con.execute("""
CREATE TEMP TABLE lai4_ls AS
WITH sk AS (
  SELECT gio, ps, event_type FROM sk_cat
  WHERE ps <> gio AND event_time >= t_start - INTERVAL 30 DAYS),
tp AS (
  SELECT gio, ps,
         max(CASE WHEN event_type = 'cart'     THEN 1 ELSE 0 END) AS co_them,
         max(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS co_mua,
         count(*) FILTER (WHERE event_type = 'view')     AS xem,
         count(*) FILTER (WHERE event_type = 'purchase') AS mua
  FROM sk GROUP BY gio, ps)
SELECT gio AS user_session,
       count(*) AS ls_so_phien_30n, sum(mua) AS ls_so_lan_mua_30n,
       sum(xem) AS ls_so_luot_xem_30n,
       count(*) FILTER (WHERE co_them = 1 AND co_mua = 0) AS ls_so_gio_bo_30n
FROM tp GROUP BY gio""")

con.execute("""
CREATE TEMP TABLE lai4_mua AS
SELECT gio AS user_session,
       date_diff('second', max(event_time), any_value(t_start)) / 86400.0
           AS ls_ngay_tu_mua_cuoi
FROM sk_cat WHERE event_type = 'purchase' GROUP BY gio""")

con.execute(f"""
CREATE TEMP TABLE lai4_gt AS
WITH ton AS (
  SELECT gio, product_id,
         arg_max(event_type, epoch(event_time) * 2
                 + CASE WHEN event_type = 'remove_from_cart' THEN 1 ELSE 0 END) AS cuoi
  FROM sk_cat
  WHERE ps <> gio AND event_type IN ('cart','remove_from_cart')
    AND event_time >= t_start - INTERVAL 30 DAYS
  GROUP BY gio, product_id),
sach AS (
  SELECT t.gio, t.product_id FROM ton t
  WHERE t.cuoi = 'cart' AND NOT EXISTS (
    SELECT 1 FROM sk_cat e WHERE e.gio = t.gio
      AND e.event_type = 'purchase' AND e.product_id = t.product_id))
SELECT s.gio AS user_session, count(*) AS gt_so_sp_ton,
       count(*) FILTER (WHERE g.product_id IS NOT NULL) AS gt_so_sp_them_lai
FROM sach s
LEFT JOIN read_parquet('{GIOSP}') g
  ON g.user_session = s.gio AND g.product_id = s.product_id
GROUP BY s.gio""")

bieu_thuc = []
for c in ["ls_so_phien_30n", "ls_so_lan_mua_30n", "ls_so_gio_bo_30n", "ls_so_luot_xem_30n"]:
    bieu_thuc.append(f"d.{c} <> coalesce(a.{c}, 0)")
bieu_thuc.append("coalesce(d.ls_ngay_tu_mua_cuoi, -1) <> coalesce(b.ls_ngay_tu_mua_cuoi, -1)")
bieu_thuc.append("d.ls_chua_tung_mua <> CASE WHEN b.ls_ngay_tu_mua_cuoi IS NULL THEN 1 ELSE 0 END")
bieu_thuc.append("d.ls_co_mua_30n <> CASE WHEN coalesce(a.ls_so_lan_mua_30n, 0) > 0 THEN 1 ELSE 0 END")
bieu_thuc.append("d.gt_so_sp_ton <> coalesce(c.gt_so_sp_ton, 0)")
bieu_thuc.append("d.gt_co_gio_ton <> CASE WHEN coalesce(c.gt_so_sp_ton, 0) > 0 THEN 1 ELSE 0 END")
bieu_thuc.append("d.gt_so_sp_them_lai <> coalesce(c.gt_so_sp_them_lai, 0)")
bieu_thuc.append("d.gt_co_them_lai_sp_cu <> CASE WHEN coalesce(c.gt_so_sp_them_lai, 0) > 0 THEN 1 ELSE 0 END")

n = con.execute(f"""
  SELECT count(*) FROM mau m
  JOIN read_parquet('{DT}') d USING (user_session)
  LEFT JOIN lai4_ls  a USING (user_session)
  LEFT JOIN lai4_mua b USING (user_session)
  LEFT JOIN lai4_gt  c USING (user_session)
  WHERE {' OR '.join(bieu_thuc)}""").fetchone()[0]
if n:
    noi("  Chi tiet so gio lech theo tung dac trung:")
    chi_tiet = con.execute(f"""
      SELECT
       sum(CASE WHEN {bieu_thuc[0]} THEN 1 ELSE 0 END) AS ls_so_phien_30n,
       sum(CASE WHEN {bieu_thuc[1]} THEN 1 ELSE 0 END) AS ls_so_lan_mua_30n,
       sum(CASE WHEN {bieu_thuc[2]} THEN 1 ELSE 0 END) AS ls_so_gio_bo_30n,
       sum(CASE WHEN {bieu_thuc[3]} THEN 1 ELSE 0 END) AS ls_so_luot_xem_30n,
       sum(CASE WHEN {bieu_thuc[4]} THEN 1 ELSE 0 END) AS ls_ngay_tu_mua_cuoi,
       sum(CASE WHEN {bieu_thuc[7]} THEN 1 ELSE 0 END) AS gt_so_sp_ton,
       sum(CASE WHEN {bieu_thuc[9]} THEN 1 ELSE 0 END) AS gt_so_sp_them_lai
      FROM mau m JOIN read_parquet('{DT}') d USING (user_session)
      LEFT JOIN lai4_ls  a USING (user_session)
      LEFT JOIN lai4_mua b USING (user_session)
      LEFT JOIN lai4_gt  c USING (user_session)""").df()
    for k, v in chi_tiet.iloc[0].items():
        if v: noi("    %-24s %s gio" % (k, vn(int(v))))
kiem("Gia tri khong doi khi xoa tuong lai, ca 11 dac trung", n,
     "Co dac trung doi gia tri khi bo su kien tuong lai, tuc dang dung tuong lai.")

noi()
noi("Phep kiem 5. Tinh lai bang truy van doc lap tren toan bo dan so")
n = con.execute(f"""
  SELECT count(*) FROM read_parquet('{DT}') d
  JOIN read_parquet('{NHAN}') g USING (user_session)
  LEFT JOIN lai l USING (user_session)
  WHERE g.tap IN {TAP}
    AND (d.ls_so_phien_30n    <> coalesce(l.ls_so_phien_30n, 0)
      OR d.ls_so_lan_mua_30n  <> coalesce(l.ls_so_lan_mua_30n, 0)
      OR d.ls_so_gio_bo_30n   <> coalesce(l.ls_so_gio_bo_30n, 0)
      OR d.ls_so_luot_xem_30n <> coalesce(l.ls_so_luot_xem_30n, 0))""").fetchone()[0]
kiem("Bon dac trung dem khop hoan toan tren 505.944 gio", n,
     "Truy van doc lap ra ket qua khac cot da luu.")

noi()
noi(f"Chay het {time.time() - t0:.1f} giay")
noi("KET LUAN: %s" % ("TAT CA DAT" if all(ket) else "CO PHEP HONG, xem o tren"))
with open(RA, "w", encoding="utf-8") as f:
    f.write("\n".join(dong) + "\n")
print("\nDa ghi: %s" % RA)
sys.exit(0 if all(ket) else 1)
