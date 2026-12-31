#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_ve_hinh.py -- Ve Hinh 2 va Hinh 3 cho RQ1 (KLTN Vu Thi Thanh)

Theo muc 5 van ban G-15.11.26:
    Hinh 2  duong cong mua lai tich luy (chat va long)
    Hinh 3  phan bo thoi gian mua lai theo gio

Moi hinh xuat ra 4 tep: tieng Viet va tieng Anh, moi thu tieng co PDF (dung cho
bai bao LaTeX) va PNG 300 dpi (dung cho Word). Kem CSV so lieu de kiem tra lai.

Dau vao:  $KLTN_WORK/parquet/nhan_gio.parquet  (do 04_gan_nhan.py sinh ra)
Dau ra:   $KLTN_WORK/hinh/

Cach chay:
    ~/KLTN/04_MaNguon/kltn-env/bin/pip install matplotlib
    ~/KLTN/04_MaNguon/kltn-env/bin/python 05_ve_hinh.py
"""

import os
import sys

try:
    import duckdb
except ImportError:
    sys.exit("Thieu duckdb. Chay bang python cua venv:\n"
             "  ~/KLTN/04_MaNguon/kltn-env/bin/python 05_ve_hinh.py")

try:
    import numpy as np
except ImportError:
    sys.exit("Thieu numpy. Cai:  ~/KLTN/04_MaNguon/kltn-env/bin/pip install numpy")

try:
    import matplotlib
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, MaxNLocator
except ImportError:
    sys.exit(
        "Thieu matplotlib. Cai bang python cua venv roi chay lai:\n"
        "  ~/KLTN/04_MaNguon/kltn-env/bin/pip install matplotlib\n"
    )

HOME = os.path.expanduser("~")
WORK = os.environ.get("KLTN_WORK", os.path.join(HOME, "kltn_work"))
NHAN = os.path.join(WORK, "parquet", "nhan_gio.parquet")
HINH = os.path.join(WORK, "Figs")

W_CHOT = 7          # ngay
TAU_CHOT = 1.0      # gio

# Chu cho tung thu tieng
VN = {
    "f2_x": "Số ngày kể từ khi phiên kết thúc",
    "f2_y": "Tỷ lệ giỏ được mua lại",
    "f2_chat": "Chặt (đúng sản phẩm)",
    "f2_long": "Lỏng (bất kỳ sản phẩm)",
    "f2_w": "W = {} ngày",
    "f3a_x": "Số phút kể từ khi phiên kết thúc",
    "f3b_x": "Số giờ kể từ khi phiên kết thúc",
    "f3_y": "Số giỏ được mua lại",
    "f3a_t": "(a) Giờ đầu tiên",
    "f3b_t": "(b) Giờ 1 đến giờ 72",
    "f3_24h": "Đỉnh cục bộ tại 24 h và 48 h",
    "f3_tau": "τ = 1 giờ",
}
EN = {
    "f2_x": "Days since session end",
    "f2_y": "Share of carts repurchased",
    "f2_chat": "Strict (same product)",
    "f2_long": "Loose (any product)",
    "f2_w": "W = {} days",
    "f3a_x": "Minutes since session end",
    "f3b_x": "Hours since session end",
    "f3_y": "Number of carts repurchased",
    "f3a_t": "(a) First hour",
    "f3b_t": "(b) Hours 1 to 72",
    "f3_24h": "Local peaks at 24 h and 48 h",
    "f3_tau": "τ = 1 hour",
}

MAU_CHAT = "#1f4e79"   # xanh dam
MAU_LONG = "#c0504d"   # do gach
MAU_COT = "#8aa6c1"


def noi(*a):
    print(*a, flush=True)


def so(n):
    return f"{n:,}".replace(",", ".")


def nap_du_lieu():
    if not os.path.exists(NHAN):
        sys.exit(f"Chua co {NHAN}\nChay truoc:  04_gan_nhan.py nhan")
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='2GB'")
    noi("Dang doc nhan_gio.parquet (chi mau so chung)...")

    # Mau so chung: TAT CA gio bi bo du theo doi 30 ngay, ke ca gio khong mua lai.
    # Day la mau so cua moi ty le.
    tong = con.execute(f"""
        SELECT count(*) FROM read_parquet('{NHAN}') WHERE du_theo_doi_30
    """).fetchone()[0]

    # Chi lay cac gio CO mua lai. Loc NULL ngay trong SQL: neu de DuckDB tra ve
    # cot con NULL thi fetchnumpy cho masked array, ep sang mang thuong se lam
    # mat mat na va bien NULL thanh so that.
    def lay(cot):
        r = con.execute(f"""
            SELECT {cot} AS v FROM read_parquet('{NHAN}')
            WHERE du_theo_doi_30 AND {cot} IS NOT NULL
        """).fetchnumpy()["v"]
        return np.ascontiguousarray(np.asarray(r, dtype="float64"))

    chat = lay("gio_mua_lai_chat")
    longg = lay("gio_mua_lai_long")
    con.close()

    noi(f"  Mau so chung: {so(tong)} gio bi bo")
    noi(f"  Co mua lai (chat): {so(len(chat))}  ({100.0 * len(chat) / tong:.2f}%)")
    noi(f"  Co mua lai (long): {so(len(longg))}  ({100.0 * len(longg) / tong:.2f}%)")

    if len(chat) == tong or len(longg) == tong:
        sys.exit("\nLOI: moi gio deu co gia tri mua lai, khong the dung.\n"
                 "Kiem lai nhan_gio.parquet: cot gio_mua_lai_* phai rong khi khong mua lai.")
    return chat, longg, tong


def duong_tich_luy(gio, tong, moc_ngay):
    """Ty le tich luy tai tung moc thoi gian, tinh tren mau so chung."""
    co = np.sort(gio)
    moc_gio = moc_ngay * 24.0
    dem = np.searchsorted(co, moc_gio, side="right")
    return dem / tong


def ve_hinh2(chat, longg, tong, chu, ten):
    moc = np.arange(0.0, 30.0 + 0.25, 0.25)
    y_chat = duong_tich_luy(chat, tong, moc)
    y_long = duong_tich_luy(longg, tong, moc)

    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.plot(moc, y_long, color=MAU_LONG, lw=1.8, ls="--", label=chu["f2_long"])
    ax.plot(moc, y_chat, color=MAU_CHAT, lw=2.2, ls="-", label=chu["f2_chat"])

    i7 = int(np.argmin(np.abs(moc - W_CHOT)))
    ax.axvline(W_CHOT, color="#666666", lw=1.0, ls=":")
    ax.plot([W_CHOT], [y_chat[i7]], "o", color=MAU_CHAT, ms=5, zorder=5)
    ax.annotate(f"{y_chat[i7] * 100:.2f}%",
                xy=(W_CHOT, y_chat[i7]), xytext=(W_CHOT + 1.2, y_chat[i7] - 0.035),
                fontsize=10, color=MAU_CHAT,
                arrowprops=dict(arrowstyle="-", color=MAU_CHAT, lw=0.8))
    ax.text(W_CHOT - 0.4, ax.get_ylim()[1] * 0.02, chu["f2_w"].format(W_CHOT),
            fontsize=9, color="#444444", rotation=90, va="bottom", ha="right")
    ax.tick_params(labelsize=10)

    ax.set_xlabel(chu["f2_x"], fontsize=10)
    ax.set_ylabel(chu["f2_y"], fontsize=10)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, max(y_long[-1], y_chat[-1]) * 1.12)
    ax.set_xticks([0, 3, 7, 14, 21, 30])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.grid(True, lw=0.4, color="#dddddd")
    ax.set_axisbelow(True)
    for canh in ("top", "right"):
        ax.spines[canh].set_visible(False)
    ax.legend(fontsize=10, loc="lower right", frameon=False)
    fig.tight_layout()

    for duoi, dpi in (("pdf", None), ("png", 300)):
        ra = os.path.join(HINH, f"fig_cumulative_repurchase{ten}.{duoi}")
        fig.savefig(ra, dpi=dpi, bbox_inches="tight")
        noi(f"  {ra}")
    plt.close(fig)
    return moc, y_chat, y_long


def ve_hinh3(chat, chu, ten):
    co = chat
    phut = co * 60.0

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.9))

    # (a) 60 phut dau, khoang 5 phut
    bins_a = np.arange(0, 65, 5)
    a1.hist(phut[phut <= 60], bins=bins_a, color=MAU_COT, edgecolor="white", lw=0.8)
    a1.set_xlabel(chu["f3a_x"], fontsize=11)
    a1.set_ylabel(chu["f3_y"], fontsize=11)
    a1.set_title(chu["f3a_t"], fontsize=11)
    a1.set_xticks(np.arange(0, 70, 15))

    # (b) tu gio thu 1 (sau tau) den gio 48, khoang 1 gio.
    # Bat dau tu 1 chu khong tu 0: phan trong tau da duoc bang (a) trinh bay chi
    # tiet roi, va cot 0-1 gio lon gap nhieu lan cac cot con lai nen de o day se
    # ep bep toan bo phan sau, che mat buou chu ky ngay quanh gio 24.
    bins_b = np.arange(1, 73, 1)
    sau_tau = co[(co > TAU_CHOT) & (co <= 72)]
    a2.hist(sau_tau, bins=bins_b, color=MAU_COT, edgecolor="white", lw=0.4)
    a2.axvline(24, color=MAU_LONG, lw=1.2, ls="--")
    a2.axvline(48, color=MAU_LONG, lw=1.2, ls="--", alpha=0.85)
    _hi = a2.get_ylim()[1]
    a2.set_ylim(0, _hi * 1.12)
    for _x in (24, 48):
        a2.text(_x + 1.5, _hi * 1.03, f"{_x} h", fontsize=11, color=MAU_LONG,
                ha="left", va="center")
    a2.set_xlabel(chu["f3b_x"], fontsize=11)
    a2.set_title(chu["f3b_t"], fontsize=11)
    a2.set_xlim(1, 72)
    a2.set_xticks([1, 12, 24, 36, 48, 60, 72])

    for ax in (a1, a2):
        ax.tick_params(labelsize=10)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(True, axis="y", lw=0.4, color="#dddddd")
        ax.set_axisbelow(True)
        for canh in ("top", "right"):
            ax.spines[canh].set_visible(False)
    fig.tight_layout()

    for duoi, dpi in (("pdf", None), ("png", 300)):
        ra = os.path.join(HINH, f"fig_return_timing{ten}.{duoi}")
        fig.savefig(ra, dpi=dpi, bbox_inches="tight")
        noi(f"  {ra}")
    plt.close(fig)


def ghi_so_lieu(moc, y_chat, y_long, chat, tong):
    ra = os.path.join(HINH, "so_lieu_fig_cumulative_repurchase.csv")
    with open(ra, "w", encoding="utf-8") as f:
        f.write("So ngay,Ty le chat,Ty le long\n")
        for t, a, b in zip(moc, y_chat, y_long):
            f.write(f"{t:.2f},{a:.6f},{b:.6f}\n")
    noi(f"  {ra}")

    co = chat
    ra = os.path.join(HINH, "so_lieu_fig_return_timing.csv")
    with open(ra, "w", encoding="utf-8") as f:
        f.write("Khoang,So gio,Ty le tren mau so chung\n")
        for lo, hi in [(0, 5), (5, 10), (10, 15), (15, 30), (30, 60)]:
            n = int(np.sum((co * 60 > lo) & (co * 60 <= hi)))
            f.write(f"{lo}-{hi} phut,{n},{n / tong:.6f}\n")
        for lo, hi in [(1, 2), (2, 6), (6, 12), (12, 24), (24, 48), (48, 72)]:
            n = int(np.sum((co > lo) & (co <= hi)))
            f.write(f"{lo}-{hi} gio,{n},{n / tong:.6f}\n")
    noi(f"  {ra}")


def kiem_tra(moc, y_chat, tong):
    """Doi chieu voi bang do nhay da co, de chac hinh va bang khop nhau."""
    noi("")
    noi("Tu kiem tra: ty le tich luy (chat) tai cac moc W")
    noi("")
    noi(f"{'W':<12}{'Tu hinh':>12}{'De cuong v2.1':>16}{'Lech':>10}")
    noi("-" * 52)
    de_cuong = {1: 13.24, 3: 16.97, 7: 20.08, 14: 22.57, 30: 24.89}
    ok = True
    for W, dc in de_cuong.items():
        i = int(np.argmin(np.abs(moc - W)))
        tl = y_chat[i] * 100
        lech = tl - dc
        if abs(lech) > 0.02:
            ok = False
        noi(f"{str(W) + ' ngay':<12}{tl:>11.2f}%{dc:>15.2f}%{lech:>+10.2f}")
    noi("-" * 52)
    if ok:
        noi("KHOP. Hinh va bang dung cung mot nguon so lieu.")
    else:
        noi("CO LECH. Kiem lai truoc khi dua vao bai bao.")

    i7 = int(np.argmin(np.abs(moc - 7)))
    i30 = int(np.argmin(np.abs(moc - 30)))
    phu = y_chat[i7] / y_chat[i30] * 100
    noi(f"\nDo phu cua W = 7 so voi W = 30: {phu:.1f}%  (de cuong ghi 80,7%)")


def main():
    os.makedirs(HINH, exist_ok=True)
    chat, longg, tong = nap_du_lieu()

    noi("")
    noi("Dang ve Hinh 2...")
    moc, y_chat, y_long = ve_hinh2(chat, longg, tong, VN, "_vi")
    ve_hinh2(chat, longg, tong, EN, "")

    noi("")
    noi("Dang ve Hinh 3...")
    ve_hinh3(chat, VN, "_vi")
    ve_hinh3(chat, EN, "")

    noi("")
    noi("Dang ghi so lieu goc cua hai hinh...")
    ghi_so_lieu(moc, y_chat, y_long, chat, tong)

    kiem_tra(moc, y_chat, tong)

    noi("")
    noi(f"Tat ca nam trong: {HINH}")
    noi("Ten tep theo quy uoc cua Thay: fig_<ten_tieng_anh>.pdf, khong so thu tu.")
    noi("Ban khong hau to la tieng Anh, dung cho bai bao; ban _vi de doi chieu.")
    noi("PDF dung cho LaTeX, PNG 300 dpi dung cho Word.")


if __name__ == "__main__":
    main()
