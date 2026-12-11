"""高雄通學時段事故篩選（110–114 年 A1+A2）
用法: python commute.py <放 kh_110.csv … kh_114.csv 的資料夾> <輸出資料夾>
"""
import sys, os, glob, re
import pandas as pd, numpy as np

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

dfs = []
for f in sorted(glob.glob(os.path.join(src, "kh_*.csv"))):
    d = pd.read_csv(f, encoding="utf-8-sig", dtype=str, low_memory=False)
    d.columns = [c.strip() for c in d.columns]
    dfs.append(d)
df = pd.concat(dfs, ignore_index=True)
df = df[df["處理單位名稱警局層"].fillna("").str.contains("高雄市")]

d = df["發生日期"].str.replace(r"\D", "", regex=True).str.zfill(8)
t = df["發生時間"].str.replace(r"\D", "", regex=True).str.zfill(6)
df["dt"] = pd.to_datetime(d + t, format="%Y%m%d%H%M%S", errors="coerce")
df["age"] = pd.to_numeric(df["當事者事故發生時年齡"], errors="coerce")
df["lon"] = pd.to_numeric(df["經度"], errors="coerce")
df["lat"] = pd.to_numeric(df["緯度"], errors="coerce")

# ---- 去重：一個當事者一列 → 一件事故一列 ----
key = ["發生日期", "發生時間", "發生地點", "經度", "緯度", "事故類別名稱"]
df["事故ID"] = df.groupby(key, dropna=False).ngroup()

# 每件事故有沒有學齡（6–15 歲）當事者，及其身分
kid = df[df["age"].between(6, 15)].copy()
kid["身分"] = kid["當事者區分-類別-大類別名稱-車種"].fillna("其他")
kid_flag = kid.groupby("事故ID")["身分"].agg(lambda s: "、".join(sorted(set(s))))

acc = df.sort_values("當事者順位").drop_duplicates("事故ID").set_index("事故ID")
acc["學齡當事者"] = kid_flag.reindex(acc.index)
dt_ = acc["死亡受傷人數"].fillna("")
acc["死亡"] = pd.to_numeric(dt_.str.extract(r"死亡\s*(\d+)")[0], errors="coerce").fillna(0).astype(int)
acc["受傷"] = pd.to_numeric(dt_.str.extract(r"受傷\s*(\d+)")[0], errors="coerce").fillna(0).astype(int)

# ---- 上學日：排除週末、國定假日、寒暑假（日期為近似值，見 README）----
D = lambda a, b: pd.date_range(a, b)
off = pd.DatetimeIndex([])
for a, b in [
    ("2021-01-21", "2021-02-14"), ("2021-05-19", "2021-08-29"),  # 110：寒假、三級警戒停課＋暑假
    ("2022-01-21", "2022-02-15"), ("2022-07-01", "2022-08-29"),
    ("2023-01-20", "2023-02-12"), ("2023-07-01", "2023-08-29"),
    ("2024-01-22", "2024-02-15"), ("2024-07-01", "2024-08-29"),
    ("2025-01-21", "2025-02-10"), ("2025-07-01", "2025-08-29"),
]:
    off = off.union(D(a, b))
hol = pd.to_datetime([
    "2021-01-01", "2021-03-01", "2021-04-02", "2021-04-05", "2021-06-14", "2021-09-20", "2021-09-21", "2021-10-11", "2021-12-31",
    "2022-02-28", "2022-04-04", "2022-04-05", "2022-06-03", "2022-09-09", "2022-10-10",
    "2023-01-02", "2023-02-27", "2023-02-28", "2023-04-03", "2023-04-04", "2023-04-05", "2023-06-22", "2023-06-23",
    "2023-09-29", "2023-10-09", "2023-10-10",
    "2024-01-01", "2024-02-28", "2024-04-04", "2024-04-05", "2024-06-10", "2024-09-17", "2024-10-10",
    "2025-01-01", "2025-02-28", "2025-04-03", "2025-04-04", "2025-05-30", "2025-09-29", "2025-10-06", "2025-10-10",
    "2025-10-24", "2025-12-25",
])
off = off.union(hol)
day = acc["dt"].dt.normalize()
acc["上學日"] = (acc["dt"].dt.dayofweek < 5) & ~day.isin(off)

hm = acc["dt"].dt.hour * 100 + acc["dt"].dt.minute
wed = acc["dt"].dt.dayofweek == 2
acc["時段"] = np.select(
    [hm.between(630, 759), hm.between(1530, 1729), wed & hm.between(1130, 1259)],
    ["上學", "放學", "週三中午放學(國小)"], default="")
acc.loc[~acc["上學日"], "時段"] = ""

# ---- 預設座標（定位失敗時系統填的點）----
# 真實熱門路口：同一點的事故，地點文字多半提到同一條路。
# 預設點（分局所在地、全市預設值）：同一點的事故散在各條路、甚至各區。
# 規則：同一點 ≥15 件，且最常出現的路名只出現在 <30% 的事故裡 → 視為預設座標。
RD = re.compile(r"區村?([^/區\d]+?(?:路|街|大道|大橋|橋|快速公路|縣道|市道|地下道))")
acc["_roads"] = acc["發生地點"].fillna("").map(lambda s: set(RD.findall(s)))


def road_share(rs):
    c = pd.Series([r for s in rs for r in s]).value_counts()
    return c.iat[0] / len(rs) if len(c) else 0.0


n_at = acc.groupby(["lon", "lat"])["_roads"].transform("size")
cc = acc[n_at >= 15].groupby(["lon", "lat"])["_roads"].agg(road_share)
bad = cc[cc < 0.3].index
acc = acc.drop(columns="_roads")
acc["座標可用"] = acc["lat"].between(22.4, 23.5) & acc["lon"].between(120.1, 121.1) & \
    ~acc.set_index(["lon", "lat"]).index.isin(bad)

com = acc[acc["時段"] != ""]
kidc = com[com["學齡當事者"].notna()]

lines = []
P = lambda *a: lines.append(" ".join(str(x) for x in a))
P(f"當事者列數 {len(df):,} → 事故 {len(acc):,} 件（去重後）")
P(f"上學日事故 {int(acc['上學日'].sum()):,} 件")
P(f"通學時段事故 {len(com):,} 件：", com["時段"].value_counts().to_dict())
P(f"其中有 6–15 歲當事者 {len(kidc):,} 件（{len(kidc)/len(com)*100:.1f}%）")
P("  學齡當事者身分：", kidc["學齡當事者"].str.split("、").explode().value_counts().to_dict())
P(f"  死亡 {kidc['死亡'].sum()} 人、受傷 {kidc['受傷'].sum()} 人（整起事故合計）")
P(f"通學時段事故座標可用比例 {com['座標可用'].mean()*100:.1f}%（排除 {len(bad)} 個預設座標點）")
P("各年通學時段事故 / 有學齡當事者：")
for y, g in com.groupby(com["dt"].dt.year):
    P(f"  {y-1911} 年  {len(g):,} / {g['學齡當事者'].notna().sum():,}")

# 學齡事故最多的地點（以發生地點文字粗算，下一步會改成以學校為中心）
place = kidc["發生地點"].str.replace(r"^高雄市", "", regex=True).str.replace(r"\d+(\.\d+)?公尺", "", regex=True)
P("學齡當事者事故最多的地點（前 10，文字粗算）：")
for p, n in place.value_counts().head(10).items():
    P(f"  {n:3d}  {p}")
print("\n".join(lines))
open(os.path.join(out, "summary.txt"), "w", encoding="utf-8").write("\n".join(lines))

cols = ["dt", "時段", "事故類別名稱", "發生地點", "lon", "lat", "座標可用", "死亡", "受傷", "學齡當事者",
        "事故類型及型態子類別名稱", "肇因研判子類別名稱-主要"]
com.reset_index()[["事故ID"] + cols].to_csv(os.path.join(out, "高雄通學時段事故_110-114.csv"),
                                            index=False, encoding="utf-8-sig")
