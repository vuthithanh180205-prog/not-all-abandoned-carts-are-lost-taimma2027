#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
20_camera_ready_rq1.py - Phan tich bo sung cho RQ1 va RQ2 cua bai bao
TAIMMA (Paper 339), theo gop y phan bien. Khong dung den mo hinh va
khong dung den tap kiem tra cua phan du doan.

  ktc       KTC 95% bootstrap theo nguoi dung cho moi dong cua Bang 2,
            va uoc luong muc nguoi dung                    (R1.2, R3.6)
  dinhnghia san pham con trong gio luc het phien, cung danh muc,
            lech giua chat va long, gio mua mot phan       (R1.1, R2.3)
  quyket    mot don mua giai quyet nhieu gio; quy tac gio gan nhat
                                                           (R1.2, R3.4)
  kiemduyet Kaplan-Meier va mau so 7 ngay                  (R1.2)
  phien     dung lai phien voi nguong 15, 30, 60, 120 phut (R1.3, R3.7)
  bosung    KTC cho cac dong kiem tra do vung cua Bang 2
  lientuc   phien chong lan va tinh lien tuc san pham      (R1.3)

Chay: KLTN_WORK=... python3 20_camera_ready_rq1.py <buoc>
Ra:   $KLTN_WORK/camera_ready/rq1_<buoc>.json
"""
import json, os, sys, tempfile, time
import duckdb
import numpy as np

WORK = os.environ.get("KLTN_WORK", os.path.expanduser("~/kltn_work"))
PQ = os.path.join(WORK, "parquet")
SK = os.path.join(PQ, "su_kien", "*.parquet")
PHIEN, NHAN, GIO = (os.path.join(PQ, f) for f in
                    ("phien.parquet", "nhan_gio.parquet", "gio_san_pham.parquet"))
RA = os.path.join(WORK, "camera_ready")
os.makedirs(RA, exist_ok=True)
SO_LAN, HAT = 2000, 2026
KET_THUC = "TIMESTAMP '2020-02-29 23:59:59'"


def noi(*a):
    print(*a, flush=True)


def ket_noi():
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    con.execute("PRAGMA memory_limit='2200MB'")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"PRAGMA temp_directory='{tempfile.gettempdir()}/kltn_spill'")
    return con


def ghi(ten, d):
    p = os.path.join(RA, f"rq1_{ten}.json")
    json.dump(d, open(p, "w"), indent=1, default=float)
    noi(json.dumps(d, indent=1, default=float))
    noi("Da ghi", p)


def boot_ty_le(ma, cot, n, so_lan=SO_LAN, hat=HAT):
    """Bootstrap theo nguoi dung cho nhieu ty le cung luc.
    ma: ma nguoi dung 0..m-1; cot: dict ten -> mang 0/1 theo gio."""
    m = ma.max() + 1
    dem = np.bincount(ma, minlength=m).astype(float)
    ten = list(cot)
    S = np.column_stack([np.bincount(ma, weights=cot[k], minlength=m) for k in ten])
    # gom nguoi dung giong het nhau de nhan nhanh: khong can, nhan ma tran la du
    rng = np.random.default_rng(hat)
    ra = np.empty((so_lan, len(ten)))
    p_user = S / dem[:, None]
    ra_u = np.empty_like(ra)
    for b in range(so_lan):
        w = np.bincount(rng.integers(0, m, m), minlength=m).astype(float)
        ra[b] = (w @ S) / (w @ dem)
        ra_u[b] = (w @ p_user) / m
    out = {}
    for j, k in enumerate(ten):
        out[k] = dict(diem=100 * S[:, j].sum() / dem.sum(),
                      ktc=(100 * np.percentile(ra[:, j], [2.5, 97.5])).round(3).tolist(),
                      nguoi_dung=100 * p_user[:, j].mean(),
                      nguoi_dung_ktc=(100 * np.percentile(ra_u[:, j], [2.5, 97.5])).round(3).tolist())
    return out


def buoc_ktc(con):
    d = con.execute(f"""SELECT dense_rank() OVER (ORDER BY user_id) - 1 AS u,
        gio_mua_lai_chat AS c, gio_mua_lai_long AS l,
        row_number() OVER (PARTITION BY user_id ORDER BY t_end, user_session) AS stt
        FROM '{NHAN}' WHERE du_theo_doi_30""").df()
    u = d.u.to_numpy(); c = d.c.fillna(1e9).to_numpy(); l = d.l.fillna(1e9).to_numpy()
    cot = {}
    def them(ten, x, W, tau):
        cot[ten + "|tre"] = (x <= tau).astype(float)
        cot[ten + "|hoan"] = ((x > tau) & (x <= 24 * W)).astype(float)
        cot[ten + "|bo"] = (x > 24 * W).astype(float)
    them("chinh", c, 7, 1); them("long", l, 7, 1)
    them("tau30", c, 7, .5); them("tau2h", c, 7, 2)
    for W in (1, 3, 14, 30):
        them(f"W{W}", c, W, 1)
    cot["chat_trong_7ngay"] = (c <= 168).astype(float)
    cot["long_trong_7ngay"] = (l <= 168).astype(float)
    cot["phu_7_tren_30"] = (c <= 168).astype(float)
    r = boot_ty_le(u, cot, len(d))
    r["n"] = len(d); r["so_nguoi"] = int(u.max() + 1)
    n_u = np.bincount(u)
    r["gio_moi_nguoi"] = dict(tb=n_u.mean(), trung_vi=np.median(n_u), max=int(n_u.max()),
                              pct_mot_gio=100 * (n_u == 1).mean())
    dau = d.stt.to_numpy() == 1
    r["gio_dau_moi_nguoi"] = dict(tre=100 * (c[dau] <= 1).mean(),
        hoan=100 * ((c[dau] > 1) & (c[dau] <= 168)).mean(), bo=100 * (c[dau] > 168).mean())
    r["nguoi_co_it_nhat_mot_hoan"] = 100 * (np.bincount(u, weights=cot["chinh|hoan"]) > 0).mean()
    r["phu_7_tren_30"] = 100 * (c <= 168).sum() / (c <= 720).sum()
    ghi("ktc", r)


def buoc_dinhnghia(con):
    r = {}
    con.execute(f"""CREATE TEMP TABLE bo AS SELECT user_session, user_id, t_end, du_theo_doi_30 d30,
        gio_mua_lai_chat c, gio_mua_lai_long l, nhom_xoa FROM '{NHAN}'""")
    con.execute(f"""CREATE TEMP TABLE mua AS SELECT user_id, product_id, category_id, event_time, user_session
        FROM '{SK}' WHERE event_type='purchase'""")
    # chi san pham con trong gio luc het phien
    q = con.execute(f"""WITH x AS (
        SELECT b.user_session, min(date_diff('second', b.t_end, m.event_time))/3600.0 h
        FROM bo b JOIN '{GIO}' g USING (user_session)
        JOIN mua m ON m.user_id=b.user_id AND m.product_id=g.product_id AND m.event_time>b.t_end
        WHERE b.d30 AND g.trang_thai_cuoi='cart' GROUP BY 1)
      SELECT count(*), count(*) FILTER (WHERE h<=1), count(*) FILTER (WHERE h>1 AND h<=168),
             count(*) FILTER (WHERE nhom_xoa<>'C'),
             count(*) FILTER (WHERE nhom_xoa<>'C' AND h<=1),
             count(*) FILTER (WHERE nhom_xoa<>'C' AND h>1 AND h<=168)
      FROM bo LEFT JOIN x USING (user_session) WHERE d30""").fetchone()
    n = q[0]
    r["con_trong_gio"] = dict(tre=100*q[1]/n, hoan=100*q[2]/n, bo=100*(1-(q[1]+q[2])/n),
        n_khong_rong=q[3], tre_khong_rong=100*q[4]/q[3], hoan_khong_rong=100*q[5]/q[3])
    # cung danh muc
    q = con.execute(f"""WITH dm AS (SELECT DISTINCT user_session, category_id FROM '{GIO}'),
        x AS (SELECT b.user_session, min(date_diff('second', b.t_end, m.event_time))/3600.0 h
        FROM bo b JOIN dm USING (user_session)
        JOIN mua m ON m.user_id=b.user_id AND m.category_id=dm.category_id AND m.event_time>b.t_end
        WHERE b.d30 GROUP BY 1)
      SELECT count(*), count(*) FILTER (WHERE h<=1), count(*) FILTER (WHERE h>1 AND h<=168)
      FROM bo LEFT JOIN x USING (user_session) WHERE d30""").fetchone()
    r["cung_danh_muc"] = dict(tre=100*q[1]/n, hoan=100*q[2]/n, bo=100*(1-(q[1]+q[2])/n))
    r["so_danh_muc"] = con.execute(f"SELECT count(DISTINCT category_id) FROM '{GIO}'").fetchone()[0]
    # bang cheo chat x long
    nh = lambda x: f"CASE WHEN {x}<=1 THEN 'tre' WHEN {x}<=168 THEN 'hoan' ELSE 'bo' END"
    r["cheo_chat_long"] = [list(t) for t in con.execute(
        f"SELECT {nh('c')} chat, {nh('l')} long, count(*) FROM bo WHERE d30 GROUP BY 1,2 ORDER BY 1,2").fetchall()]
    # phien co mua: mua mot phan
    q = con.execute(f"""WITH g AS (SELECT user_session, count(*) FILTER (WHERE NOT co_mua_trong_phien) chua,
            count(*) FILTER (WHERE co_mua_trong_phien) da FROM '{GIO}' GROUP BY 1)
        SELECT count(*), count(*) FILTER (WHERE chua>0), count(*) FILTER (WHERE da=0)
        FROM g JOIN '{PHIEN}' p USING (user_session)
        WHERE p.co_them_gio AND p.co_mua_trong_phien""").fetchone()
    r["phien_gio_co_mua"] = dict(tong=q[0], con_sp_chua_mua=q[1], khong_mua_sp_nao_trong_gio=q[2])
    # mua trung giay voi t_end, o phien khac
    r["mua_trung_giay_t_end"] = con.execute(f"""SELECT count(DISTINCT b.user_session) FROM bo b
        JOIN '{GIO}' g USING (user_session) JOIN mua m ON m.user_id=b.user_id
        AND m.product_id=g.product_id AND m.event_time=b.t_end WHERE b.d30""").fetchone()[0]
    ghi("dinhnghia", r)


def buoc_quyket(con):
    r = {}
    # cap (gio, lan mua) khop chat; don = (nguoi dung, phien mua)
    con.execute(f"""CREATE TEMP TABLE cap AS
      SELECT b.user_session gio, b.user_id, b.t_end, b.du_theo_doi_30 d30, m.user_session don,
             min(m.event_time) luc
      FROM '{NHAN}' b JOIN '{GIO}' g USING (user_session)
      JOIN (SELECT user_id, product_id, event_time, user_session FROM '{SK}' WHERE event_type='purchase') m
        ON m.user_id=b.user_id AND m.product_id=g.product_id AND m.event_time>b.t_end
      GROUP BY ALL""")
    # A. don dau tien cua tung gio, trong 7 ngay
    con.execute("""CREATE TEMP TABLE dau AS SELECT gio, user_id, d30, arg_min(don, luc) don,
        min(date_diff('second', t_end, luc))/3600.0 h FROM cap GROUP BY 1,2,3""")
    q = con.execute("""WITH x AS (SELECT user_id, don, count(*) k FROM dau WHERE d30 AND h<=168 GROUP BY 1,2)
      SELECT sum(k), count(*), avg(k), count(*) FILTER (WHERE k=1), count(*) FILTER (WHERE k=2),
        count(*) FILTER (WHERE k=3), count(*) FILTER (WHERE k>=4), max(k),
        sum(k) FILTER (WHERE k>1) FROM x""").fetchone()
    r["don_giai_quyet"] = dict(so_gio=q[0], so_don=q[1], gio_moi_don=q[2],
        pct_don=[100*q[i]/q[1] for i in (3,4,5,6)], max=q[7], pct_gio_chung_don=100*q[8]/q[0])
    q = con.execute("""WITH x AS (SELECT user_id, don, count(*) k FROM dau WHERE d30 AND h>1 AND h<=168 GROUP BY 1,2)
      SELECT sum(k), count(*), avg(k), 100.0*count(*) FILTER (WHERE k=1)/count(*) FROM x""").fetchone()
    r["don_hoan_mua"] = dict(so_gio=q[0], so_don=q[1], gio_moi_don=q[2], pct_mot_gio=q[3])
    # B. moi don chi tinh cho gio bo gan nhat truoc no co chua san pham do
    con.execute("""CREATE TEMP TABLE gan AS SELECT arg_max(gio, (t_end, gio)) gio, user_id, don
        FROM cap GROUP BY user_id, don""")
    d = con.execute(f"""WITH x AS (SELECT c.gio, min(date_diff('second', c.t_end, c.luc))/3600.0 h
          FROM cap c JOIN gan USING (gio, user_id, don) GROUP BY 1)
      SELECT dense_rank() OVER (ORDER BY n.user_id)-1 u, h FROM '{NHAN}' n
      LEFT JOIN x ON x.gio=n.user_session WHERE du_theo_doi_30""").df()
    u = d.u.to_numpy(); h = d.h.fillna(1e9).to_numpy()
    r["gan_nhat"] = boot_ty_le(u, {"tre": (h<=1)*1., "hoan": ((h>1)&(h<=168))*1., "bo": (h>168)*1.}, len(d))
    ghi("quyket", r)


def buoc_kiemduyet(con):
    r = {}
    d = con.execute(f"""SELECT dense_rank() OVER (ORDER BY user_id)-1 u, gio_mua_lai_chat h,
        date_diff('second', t_end, {KET_THUC})/3600.0 cens FROM '{NHAN}'""").df()
    u = d.u.to_numpy(); h = d.h.fillna(np.inf).to_numpy(); ce = d.cens.to_numpy()
    t = np.minimum(h, ce); e = h <= ce
    # KM tren luoi gio nguyen + 1 gio dau; gom theo muc thoi gian that
    def km(w, moc):
        ts = np.sort(np.unique(t[e]))
        vt = np.searchsorted(ts, t, side="right")          # so moc <= t
        n_risk_end = np.bincount(vt, weights=w, minlength=len(ts) + 1)
        risk = w.sum() - np.concatenate(([0], np.cumsum(n_risk_end)[:-1]))[:len(ts)] \
            - n_risk_end[0] * 0
        # nguoi con nguy co tai ts[j]: t >= ts[j]  <=> vt >= j+1
        risk = np.cumsum(n_risk_end[::-1])[::-1][1:]
        ev = np.bincount(np.searchsorted(ts, t[e]), weights=w[e], minlength=len(ts))
        with np.errstate(divide="ignore", invalid="ignore"):
            S = np.cumprod(np.where(risk > 0, 1 - ev / risk, 1))
        return [100 * (1 - S[np.searchsorted(ts, m, side="right") - 1]) for m in moc]
    moc = [1, 24, 72, 168, 336, 720]
    w1 = np.ones(len(t)); r["km_moc_gio"] = moc; r["km"] = km(w1, moc)
    rng = np.random.default_rng(HAT); m = u.max() + 1; B = 200; bs = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, m, m), minlength=m).astype(float)[u]
        bs.append(km(w, moc))
    r["km_ktc"] = np.percentile(np.array(bs), [2.5, 97.5], axis=0).T.tolist(); r["km_B"] = B
    for ten, ngay in (("du_7_ngay", 7), ("du_14_ngay", 14), ("du_30_ngay", 30)):
        k = ce >= ngay * 24
        r[ten] = dict(n=int(k.sum()), tre=100*(h[k]<=1).mean(), hoan=100*((h[k]>1)&(h[k]<=168)).mean(),
                      bo=100*(h[k]>168).mean())
    # theo thang ket thuc phien, mau so 7 ngay
    r["theo_thang"] = [list(map(str, x)) for x in con.execute(f"""SELECT strftime(t_end,'%Y-%m') m, count(*),
        round(100.0*count(*) FILTER (WHERE gio_mua_lai_chat>1 AND gio_mua_lai_chat<=168)/count(*),2)
        FROM '{NHAN}' WHERE t_end <= {KET_THUC} - INTERVAL 7 DAY GROUP BY 1 ORDER BY 1""").fetchall()]
    ghi("kiemduyet", r)


def buoc_phien(con):
    """Dung lai phien chi theo khoang nghi cua tung nguoi dung, bo qua user_session."""
    r = {}
    chon = [int(x) for x in sys.argv[2:]] or [15, 30, 60, 120]
    for g in chon:
        t0 = time.time()
        con.execute(f"""CREATE OR REPLACE TEMP TABLE ev AS
          WITH a AS (SELECT user_id, product_id, event_type, event_time,
              CASE WHEN event_time - lag(event_time) OVER w <= INTERVAL {g} MINUTE THEN 0 ELSE 1 END moi
            FROM '{SK}' WHERE user_id IN (SELECT user_id FROM '{PHIEN}' WHERE co_them_gio)
            WINDOW w AS (PARTITION BY user_id ORDER BY event_time))
          SELECT user_id, product_id, event_type, event_time,
             sum(moi) OVER (PARTITION BY user_id ORDER BY event_time
                            RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) s
          FROM a""")
        con.execute("""CREATE OR REPLACE TEMP TABLE ph AS SELECT user_id, s, max(event_time) t_end,
             bool_or(event_type='cart') co_gio, bool_or(event_type='purchase') co_mua
          FROM ev GROUP BY 1,2""")
        con.execute("""CREATE OR REPLACE TEMP TABLE kq AS
          WITH sp AS (SELECT DISTINCT e.user_id, e.s, e.product_id, p.t_end FROM ev e JOIN ph p USING (user_id,s)
                      WHERE p.co_gio AND NOT p.co_mua AND e.event_type='cart'),
               m AS (SELECT user_id, product_id, event_time FROM ev WHERE event_type='purchase'),
               x AS (SELECT sp.user_id, sp.s, min(date_diff('second', sp.t_end, m.event_time)) giay
                     FROM sp JOIN m ON m.user_id=sp.user_id AND m.product_id=sp.product_id
                          AND m.event_time>sp.t_end GROUP BY 1,2)
          SELECT p.user_id, p.s, p.t_end, giay FROM ph p LEFT JOIN x USING (user_id,s)
          WHERE p.co_gio AND NOT p.co_mua""")
        tong = con.execute("SELECT count(*) FILTER (WHERE co_gio), count(*) FILTER (WHERE co_gio AND NOT co_mua) FROM ph").fetchone()
        d = con.execute("""SELECT dense_rank() OVER (ORDER BY user_id)-1 u, giay/3600.0 h FROM kq
             WHERE t_end < TIMESTAMP '2020-01-31 00:00:00'""").df()
        h = d.h.fillna(1e9).to_numpy(); u = d.u.to_numpy()
        kq = boot_ty_le(u, {"tre": (h<=1)*1., "hoan": ((h>1)&(h<=168))*1., "bo": (h>168)*1.}, len(d), so_lan=500)
        bins = np.histogram(h[h <= 1] * 60, bins=np.arange(0, 65, 5))[0].tolist()
        gio = np.histogram(h[(h > 1) & (h <= 72)], bins=np.arange(1, 73))[0].tolist()
        r[str(g)] = dict(phien_gio=tong[0], bo=tong[1], ty_le_bo=100*tong[1]/tong[0], n=len(d), nhom=kq,
                         bin5phut=bins, bin_gio_1_72=gio, giay=time.time()-t0)
        p = os.path.join(RA, f"rq1_phien_{g}.json"); json.dump(r[str(g)], open(p, "w"), indent=1, default=float)
        noi(g, json.dumps({k: v for k, v in r[str(g)].items()}, default=float))


def buoc_lientuc(con):
    r = {}
    con.execute(f"""CREATE TEMP TABLE ab AS SELECT user_session, user_id, t_start, t_end, gio_mua_lai_chat h
        FROM '{NHAN}' WHERE du_theo_doi_30""")
    con.execute(f"""CREATE TEMP TABLE nx AS SELECT ab.user_session, arg_min(p.user_session, p.bat_dau) ps, min(p.bat_dau) bd
        FROM ab JOIN '{PHIEN}' p ON p.user_id=ab.user_id AND p.bat_dau>ab.t_start AND p.user_session<>ab.user_session
        GROUP BY 1""")
    con.execute(f"""CREATE TEMP TABLE lt AS SELECT nx.user_session, count(*) k
        FROM nx JOIN '{SK}' e ON e.user_session=nx.ps
        JOIN '{GIO}' g ON g.user_session=nx.user_session AND g.product_id=e.product_id
        GROUP BY 1""")
    r["theo_khoang"] = [list(x) for x in con.execute("""
        SELECT CASE WHEN bd IS NULL THEN 'z_khong' WHEN bd<=t_end THEN 'a_chong_lan'
            WHEN bd<=t_end+INTERVAL 30 MINUTE THEN 'b_0_30p' WHEN bd<=t_end+INTERVAL 60 MINUTE THEN 'c_30_60p'
            WHEN bd<=t_end+INTERVAL 24 HOUR THEN 'd_1_24h' ELSE 'e_tren_24h' END k, count(*),
          100.0*count(lt.k)/count(*) pct_phien_sau_cham_sp_trong_gio,
          100.0*count(*) FILTER (WHERE h<=1)/count(*) pct_tre,
          100.0*count(*) FILTER (WHERE h>1 AND h<=168)/count(*) pct_hoan
        FROM ab LEFT JOIN nx USING (user_session) LEFT JOIN lt USING (user_session) GROUP BY 1 ORDER BY 1""").fetchall()]
    r["chong_lan_toan_bo"] = con.execute(f"""WITH a AS (SELECT user_id, bat_dau, ket_thuc,
          max(ket_thuc) OVER (PARTITION BY user_id ORDER BY bat_dau, user_session ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) kt
          FROM '{PHIEN}') SELECT count(*), count(*) FILTER (WHERE kt>=bat_dau) FROM a""").fetchone()
    ghi("lientuc", r)


def buoc_bosung(con):
    """KTC theo nguoi dung cho cac dong kiem tra do vung cua Bang 2."""
    r = {}
    con.execute(f"""CREATE TEMP TABLE bo AS SELECT user_session, user_id, t_end FROM '{NHAN}' WHERE du_theo_doi_30""")
    con.execute(f"""CREATE TEMP TABLE mua AS SELECT user_id, product_id, category_id, event_time
        FROM '{SK}' WHERE event_type='purchase'""")
    for ten, nguon, khoa in (("con_trong_gio", f"(SELECT user_session, product_id FROM '{GIO}' WHERE trang_thai_cuoi='cart')", "product_id"),
                             ("cung_danh_muc", f"(SELECT DISTINCT user_session, category_id FROM '{GIO}')", "category_id")):
        d = con.execute(f"""WITH x AS (SELECT b.user_session, min(date_diff('second', b.t_end, m.event_time))/3600.0 h
            FROM bo b JOIN {nguon} g USING (user_session) JOIN mua m ON m.user_id=b.user_id
            AND m.{khoa}=g.{khoa} AND m.event_time>b.t_end GROUP BY 1)
          SELECT dense_rank() OVER (ORDER BY user_id)-1 u, h FROM bo LEFT JOIN x USING (user_session)""").df()
        h = d.h.fillna(1e9).to_numpy()
        r[ten] = boot_ty_le(d.u.to_numpy(), {"tre": (h<=1)*1., "hoan": ((h>1)&(h<=168))*1., "bo": (h>168)*1.}, len(d))
    d = con.execute(f"""SELECT dense_rank() OVER (ORDER BY user_id)-1 u, gio_mua_lai_chat h FROM '{NHAN}'
        WHERE t_end <= {KET_THUC} - INTERVAL 7 DAY""").df()
    h = d.h.fillna(1e9).to_numpy()
    r["du_7_ngay"] = boot_ty_le(d.u.to_numpy(), {"tre": (h<=1)*1., "hoan": ((h>1)&(h<=168))*1., "bo": (h>168)*1.}, len(d))
    r["du_7_ngay"]["n"] = len(d)
    ghi("bosung", r)


if __name__ == "__main__":
    con = ket_noi()
    {"ktc": buoc_ktc, "dinhnghia": buoc_dinhnghia, "quyket": buoc_quyket, "kiemduyet": buoc_kiemduyet,
     "phien": buoc_phien, "bosung": buoc_bosung, "lientuc": buoc_lientuc}[sys.argv[1]](con)
