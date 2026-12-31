# -*- coding: utf-8 -*-
"""
13_kiem_ro_ri.py

Kiem tra ro ri thong tin tuong lai o dac trung lich su va gio ton,
theo K2-14.12.26 muc 2.2 viec 1.

Nguyen tac: moi su kien dung de tinh dac trung cua mot gio phai co
dau thoi gian NHO HON t_start cua gio do.

Tep xuat ra:
    kiem_ro_ri.txt   ket qua tung phep assert
"""
import os, sys, time
import duckdb

WORK = os.environ.get("KLTN_WORK", os.path.expanduser("~/mnt/kltn_work"))
PQ = os.path.join(WORK, "parquet")
PHIEN = os.path.join(PQ, "phien.parquet")
NHAN = os.path.join(PQ, "nhan_gio.parquet")
DT = os.path.join(PQ, "dac_trung.parquet")
SUKIEN = os.path.join(PQ, "su_kien", "*.parquet")
RA = os.path.join(WORK, "kiem_ro_ri.txt")

dong = []
def noi(s):
    print(s, flush=True)
    dong.append(s)

def kiem(ten, so_vi_pham, giai_thich):
    dat = (so_vi_pham == 0)
    noi("  [%s] %-52s vi pham = %d" % ("DAT" if dat else "HONG", ten, so_vi_pham))
    if not dat:
        noi("        -> %s" % giai_thich)
    return dat

con = duckdb.connect()
con.execute("PRAGMA threads=3")
noi("=== KIEM RO RI DAC TRUNG (K2 muc 2.2 viec 1) ===")
noi("Du lieu: %s" % PQ)
t0 = time.time()
ket = []

# --------------------------------------------------------------------
# Assert 1. Phien truoc dung de tinh dac trung lich su phai KET THUC
# truoc t_start cua gio dang xet. Cua so trong 09_dac_trung.py xet theo
# bat_dau, nen mot phien bat dau truoc nhung ket thuc sau t_start se
# dua su kien tuong lai vao so_mua, so_xem cua chinh phien do.
# --------------------------------------------------------------------
noi("")
noi("Assert 1. Phien lich su phai ket thuc truoc t_start")
n = con.execute(f"""
  SELECT count(*) FROM read_parquet('{NHAN}') g
  JOIN read_parquet('{PHIEN}') p
    ON p.user_id = g.user_id
   AND p.user_session <> g.user_session
   AND p.bat_dau <  g.t_start
   AND p.bat_dau >= g.t_start - INTERVAL 30 DAYS
   AND p.ket_thuc >= g.t_start
""").fetchone()[0]
ket.append(kiem("Phien lich su chong len thoi diem quyet dinh", n,
    "Co phien bat dau truoc t_start nhung ket thuc sau t_start; "
    "so_mua va so_xem cua phien do gom su kien sau thoi diem quyet dinh."))

# --------------------------------------------------------------------
# Assert 2. ls_so_gio_bo_30n khong duoc dung nhan bo_han.
# Dem lai tu phien.parquet theo dung dinh nghia trong phien
# (co_them_gio AND so_mua = 0) roi so voi cot da luu.
# --------------------------------------------------------------------
noi("")
noi("Assert 2. ls_so_gio_bo_30n tinh lai tu su kien trong phien truoc")
n = con.execute(f"""
  WITH tinh_lai AS (
    SELECT g.user_session,
           count(*) FILTER (WHERE p.co_them_gio AND p.so_mua = 0) AS lai
    FROM read_parquet('{NHAN}') g
    LEFT JOIN read_parquet('{PHIEN}') p
      ON p.user_id = g.user_id
     AND p.user_session <> g.user_session
     AND p.bat_dau <  g.t_start
     AND p.bat_dau >= g.t_start - INTERVAL 30 DAYS
    GROUP BY g.user_session)
  SELECT count(*) FROM tinh_lai t
  JOIN read_parquet('{DT}') d USING (user_session)
  WHERE t.lai <> d.ls_so_gio_bo_30n
""").fetchone()[0]
ket.append(kiem("ls_so_gio_bo_30n khop voi dinh nghia trong phien", n,
    "Cot da luu khong bang so dem lai; co the dang dung nhan 7 ngay."))

# --------------------------------------------------------------------
# Assert 3. Dac trung lich su phai doc lap voi nhan bo_han cua chinh gio do.
# Neu dac trung dung nhan, thi khi gio co bo_han = 1 hay 0 gia tri se lech
# mot cach he thong O NHUNG GIO CUA CUNG MOT NGUOI TAI CUNG MOT THOI DIEM.
# Kiem truc tiep: moi su kien cua phien lich su deu < t_start.
# --------------------------------------------------------------------
noi("")
noi("Assert 3. Su kien sau t_start bi dem vao dac trung lich su")
n_xem, n_gio = con.execute(f"""
  WITH chong AS (
    SELECT g.user_session AS gio, g.t_start, p.user_session AS ps, p.co_them_gio
    FROM read_parquet('{NHAN}') g
    JOIN read_parquet('{PHIEN}') p
      ON p.user_id = g.user_id AND p.user_session <> g.user_session
     AND p.bat_dau <  g.t_start
     AND p.bat_dau >= g.t_start - INTERVAL 30 DAYS
     AND p.ket_thuc >= g.t_start),
  tach AS (
    SELECT ch.gio, ch.ps, ch.co_them_gio,
      count(*) FILTER (WHERE e.event_type = 'purchase' AND e.event_time >= ch.t_start) AS mua_sau,
      count(*) FILTER (WHERE e.event_type = 'purchase' AND e.event_time <  ch.t_start) AS mua_truoc,
      count(*) FILTER (WHERE e.event_type = 'view'     AND e.event_time >= ch.t_start) AS xem_sau
    FROM chong ch JOIN read_parquet('{SUKIEN}') e ON e.user_session = ch.ps
    GROUP BY ch.gio, ch.ps, ch.co_them_gio)
  SELECT
    count(DISTINCT gio) FILTER (WHERE xem_sau > 0),
    count(DISTINCT gio) FILTER (WHERE co_them_gio AND mua_truoc = 0 AND mua_sau > 0)
  FROM tach""").fetchone()
ket.append(kiem("ls_so_luot_xem_30n khong gom luot xem sau t_start", n_xem,
    "Luot xem xay ra tu t_start tro di duoc cong vao dac trung."))
ket.append(kiem("ls_so_gio_bo_30n khong dung lan mua sau t_start", n_gio,
    "Phien truoc chi 'khong bi bo' nho mot lan mua xay ra SAU t_start, "
    "nen dac trung dang dung thong tin tuong lai."))

# Assert 4. Gio ton: san pham phai duoc them truoc t_start, va khong
# duoc loai bo bang lan mua SAU t_start.
# --------------------------------------------------------------------
noi("")
noi("Assert 4. Gio ton chi xet lan mua truoc t_start")
n = con.execute(f"""
  SELECT count(*) FROM read_parquet('{DT}')
  WHERE ls_ngay_tu_mua_cuoi < 0 OR tp_so_sp_con_gio < 0
""").fetchone()[0]
ket.append(kiem("Khong co khoang cach am toi lan mua cuoi", n,
    "ls_ngay_tu_mua_cuoi am nghia la lan mua duoc tinh nam sau t_start."))

noi("")
noi("Chay het %.1f giay" % (time.time() - t0))
noi("KET LUAN: %s" % ("TAT CA DAT, khong thay ro ri" if all(ket)
                      else "CO ASSERT HONG, xem o tren"))
with open(RA, "w", encoding="utf-8") as f:
    f.write("\n".join(dong) + "\n")
print("\nDa ghi: %s" % RA)
sys.exit(0 if all(ket) else 1)
