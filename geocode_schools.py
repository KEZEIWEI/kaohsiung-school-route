"""用事故資料的「發生地點＋座標」當離線地址庫，替學校地址找座標。
用法: python geocode_schools.py <kh_*.csv 資料夾> <schools_raw.txt> <輸出 csv>
"""
import sys, glob, os, re
import pandas as pd, numpy as np

src, sch_path, out = sys.argv[1:4]

CN = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def norm(s):
    s = str(s).replace("臺", "台").replace(" ", "").replace("　", "")
    s = re.sub(r"([一二三四五六七八九十])段", lambda m: f"{CN[m.group(1)]}段", s)
    s = s.replace("-", "之")
    s = re.sub(r"(\d)之\d+號", r"\1號", s)
    s = re.sub(r"^([^區]{1,4}區)村", r"\1", s)
    return s


ADDR = re.compile(r"^(?P<dist>[^區]{1,4}區)(?:[^路街道巷區]{1,4}里(?=[^里]))?(?P<road>[^\d號]*?(?:路|街|大道)(?:\d段)?)?"
                  r"(?P<lane>\d+巷)?(?:\d+弄)?(?P<num>\d+)號")


def parse(addr):
    a = norm(re.sub(r"^高雄市", "", addr))
    m = ADDR.match(a)
    if not m or not m.group("road"):
        return None
    return m.group("dist"), m.group("road"), m.group("lane") or "", int(m.group("num"))


# ---- 地址庫 ----
cols = ["發生地點", "經度", "緯度"]
acc = pd.concat([pd.read_csv(f, encoding="utf-8-sig", dtype=str, usecols=cols)
                 for f in sorted(glob.glob(os.path.join(src, "kh_*.csv")))]).drop_duplicates()
acc["lon"] = pd.to_numeric(acc["經度"], errors="coerce")
acc["lat"] = pd.to_numeric(acc["緯度"], errors="coerce")
acc = acc[acc["lat"].between(22.4, 23.5) & acc["lon"].between(120.1, 121.1)]
# 排除預設座標：同一點出現太多次
cnt = acc.groupby(["lon", "lat"]).size()
acc = acc[~acc.set_index(["lon", "lat"]).index.isin(cnt[cnt >= 30].index)]
first = acc["發生地點"].str.split(" / ").str[0].str.replace(r"前|後|旁|對面|附近|[\d.]+公尺", "", regex=True)
p = first.map(parse)
acc = acc[p.notna()].copy()
acc[["dist", "road", "lane", "num"]] = pd.DataFrame(p.dropna().tolist(), index=acc.index)
print(f"地址庫：{len(acc):,} 筆有門牌號的事故點")
grp = {k: g[["num", "lon", "lat"]].to_numpy() for k, g in acc.groupby(["dist", "road", "lane"])}


def locate(pts, n):
    """同側（單雙號）優先；夾在兩個門牌之間就內插，否則取最近的。回傳 lon, lat, 門牌差"""
    same = pts[pts[:, 0] % 2 == n % 2]
    pts = same if len(same) >= 2 else pts
    # 同門牌多筆時取中位數
    df = pd.DataFrame(pts, columns=["num", "lon", "lat"]).groupby("num").median().reset_index().to_numpy()
    lo, hi = df[df[:, 0] <= n], df[df[:, 0] >= n]
    if len(lo) and len(hi):
        a, b = lo[-1], hi[0]
        if a[0] == b[0]:
            return a[1], a[2], 0
        t = (n - a[0]) / (b[0] - a[0])
        return a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]), int(max(n - a[0], b[0] - n))
    near = df[np.argmin(np.abs(df[:, 0] - n))]
    return near[1], near[2], int(abs(near[0] - n))


rows = []
for line in open(sch_path, encoding="utf-8").read().strip().split("\n"):
    code, lvl, name, pub, addr = line.split("|")
    r = dict(代碼=code, 類別=lvl, 學校=name, 公私=pub, 地址=addr, lon=np.nan, lat=np.nan, 門牌差=np.nan, 方法="")
    pa = parse(re.sub(r"\(.*?\)", "", addr))
    if pa:
        d, road, lane, n = pa
        # 先找同一條巷；巷內沒有門牌資料就退回主路（之後會把信心調降為「中」）
        tries = ([((d, road, lane), "同路同巷")] if lane else []) + [((d, road, ""), "同路")]
        for key, how in tries:
            if key in grp:
                lon, lat, diff = locate(grp[key], n)
                r.update(lon=lon, lat=lat, 門牌差=diff, 方法=how)
                break
    rows.append(r)

s = pd.DataFrame(rows)
s["區"] = s["地址"].str.extract(r"^([^區]{1,4}區)")
# 信心：門牌差越小越準；巷內學校只對到主路的，誤差較大
s["信心"] = np.select([s["門牌差"] <= 20, s["門牌差"] <= 80, s["門牌差"].notna()], ["高", "中", "低"], "無")
s.loc[(s["方法"] == "同路") & s["地址"].str.contains("巷") & (s["信心"] == "高"), "信心"] = "中"
s.to_csv(out, index=False, encoding="utf-8-sig")
print(s["信心"].value_counts().to_string())
print(s.groupby("類別")["信心"].value_counts().unstack(fill_value=0).to_string())
