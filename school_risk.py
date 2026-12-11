"""每間學校 500 公尺內的通學時段事故 → 排名、前 3 危險路口、網頁用 GeoJSON
用法: python school_risk.py <schools_final.csv> <高雄通學時段事故_110-114.csv> <輸出資料夾>
"""
import sys, os, re, json
import pandas as pd, numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

sch_path, acc_path, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
R = 500  # 公尺

sch = pd.read_csv(sch_path, dtype={"代碼": str})
sch = sch[sch["lat"].notna()].reset_index(drop=True)
acc = pd.read_csv(acc_path)
acc = acc[acc["座標可用"]].reset_index(drop=True)

# 平面近似（高雄範圍內誤差可忽略）
LAT0 = 22.7
kx, ky = 111320 * np.cos(np.radians(LAT0)), 110540
xy = lambda lon, lat: np.c_[lon * kx, lat * ky]
A, S = xy(acc["lon"], acc["lat"]), xy(sch["lon"], sch["lat"])
tree = cKDTree(A)

acc["A1"] = acc["事故類別名稱"].eq("A1")
acc["學齡"] = acc["學齡當事者"].notna()
acc["學齡行人或單車"] = acc["學齡當事者"].fillna("").str.contains("人|慢車")
place = acc["發生地點"].fillna("").str.replace("高雄市", "").str.replace(r"(前|後|旁|對面|附近)?[\d.]+公尺", "", regex=True).str.replace(r"(附近)", "", regex=True)
acc["地點"] = place.map(lambda s: "／".join(sorted(set(p.strip() for p in s.split("/")))))

# ---- 熱點命名：從地點文字抽出（區, 路名），優先用路口「A路／B路」，其次用最常見的路名 ----
ROAD = re.compile(r"([^\s/市]{1,3}區)村?(\d+(?:市道|縣道)|台\d+(?:線|快速公路)|[^/區\d號]+?(?:路|街|大道|大橋|橋|快速公路|地下道)(?:\d段)?)")


def roads_of(text):
    out = []
    for d, r in ROAD.findall(str(text).replace("高雄市", "")):
        if r not in [x[1] for x in out]:
            out.append((d, r))
    return out


acc["路名"] = acc["發生地點"].map(roads_of)


def hot_name(gg):
    n = len(gg)
    road_cnt, pair_cnt, dist_of = {}, {}, {}
    for rs in gg["路名"]:
        for d, r in rs:
            road_cnt[r] = road_cnt.get(r, 0) + 1
            dist_of.setdefault(r, {}).setdefault(d, 0)
            dist_of[r][d] += 1
        names = sorted(r for _, r in rs)
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                pair_cnt[(names[a], names[b])] = pair_cnt.get((names[a], names[b]), 0) + 1
    if not road_cnt:  # 抽不到路名（例如只有地標、燈桿號），退回原始文字
        return gg["地點"].mode().iat[0]
    D = lambda r: max(dist_of[r], key=dist_of[r].get)
    if pair_cnt:
        (r1, r2), c = max(pair_cnt.items(), key=lambda kv: (kv[1], road_cnt[kv[0][0]] + road_cnt[kv[0][1]]))
        if c >= max(2, 0.25 * n):
            r1, r2 = sorted((r1, r2), key=lambda r: -road_cnt[r])
            return f"{D(r1)}{r1}／{r2}" if D(r1) == D(r2) else f"{D(r1)}{r1}／{D(r2)}{r2}"
    # 熱點沿著同一條路串了好幾個路口：以主要道路命名，括號註明事故最多的路口
    r = max(road_cnt, key=road_cnt.get)
    cross = [(c, p) for p, c in pair_cnt.items() if r in p and c >= 2]
    if cross:
        c, p = max(cross)
        other = p[0] if p[1] == r else p[1]
        return f"{D(r)}{r}（{other}口最多）"
    return f"{D(r)}{r}"

rows, feats_hot = [], []
for i, s in sch.iterrows():
    idx = np.array(tree.query_ball_point(S[i], R), dtype=int)
    if s["類別"] != "國小":  # 週三中午放學只適用國小
        idx = idx[~acc["時段"].iloc[idx].str.startswith("週三").to_numpy()]
    g = acc.iloc[idx]
    n, a1, kid, kidped = len(g), int(g["A1"].sum()), int(g["學齡"].sum()), int(g["學齡行人或單車"].sum())
    score = 3 * a1 + (n - a1) + 2 * kid + 2 * kidped
    hot = []
    if n >= 3:
        lab = DBSCAN(eps=35, min_samples=3).fit_predict(A[idx])
        g = g.assign(c=lab)
        for c, gg in g[g["c"] >= 0].groupby("c"):
            hot.append(dict(地點=hot_name(gg), 件數=len(gg), 學齡=int(gg["學齡"].sum()),
                            lat=float(gg["lat"].median()), lon=float(gg["lon"].median())))
        hot.sort(key=lambda h: (-h["件數"], -h["學齡"]))
    hot = hot[:3]
    for k, h in enumerate(hot, 1):
        feats_hot.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[round(h["lon"], 6), round(h["lat"], 6)]),
                              properties=dict(學校=s["學校"], 代碼=s["代碼"], 名次=k, 地點=h["地點"], 件數=h["件數"], 學齡=h["學齡"])))
    rows.append(dict(代碼=s["代碼"], 類別=s["類別"], 學校=s["學校"], 區=s["區"], lat=s["lat"], lon=s["lon"], 座標來源=s["座標來源"],
                     事故=n, A1=a1, 上學=int((g["時段"] == "上學").sum()), 放學=int(g["時段"].str.contains("放學").sum()),
                     學齡當事者=kid, 學齡行人或單車=kidped, 風險分數=score,
                     **{f"熱點{k}": f'{h["地點"]}（{h["件數"]}件）' for k, h in enumerate(hot, 1)}))

r = pd.DataFrame(rows).sort_values("風險分數", ascending=False)
r.insert(0, "排名", range(1, len(r) + 1))
r.to_csv(os.path.join(out, "學校排名.csv"), index=False, encoding="utf-8-sig")

feats_s = [dict(type="Feature", geometry=dict(type="Point", coordinates=[round(x.lon, 6), round(x.lat, 6)]),
                properties={k: (None if pd.isna(v) else v) for k, v in x._asdict().items() if k not in ("lat", "lon")})
           for x in r.drop(columns=[]).itertuples(index=False)]
json.dump(dict(type="FeatureCollection", features=feats_s), open(os.path.join(out, "schools.geojson"), "w", encoding="utf-8"), ensure_ascii=False)
json.dump(dict(type="FeatureCollection", features=feats_hot), open(os.path.join(out, "hotspots.geojson"), "w", encoding="utf-8"), ensure_ascii=False)

# 只輸出至少落在一間學校 500m 內的事故，給網頁畫點
near = sorted(set(j for i in range(len(S)) for j in tree.query_ball_point(S[i], R)))
a = acc.iloc[near]
feats_a = [dict(type="Feature", geometry=dict(type="Point", coordinates=[round(x.lon, 6), round(x.lat, 6)]),
                properties=dict(t=str(x.dt)[:16], 時段=x.時段, 類別=x.事故類別名稱, 學齡=(x.學齡當事者 if isinstance(x.學齡當事者, str) else ""),
                                型態=x.事故類型及型態子類別名稱, 死=int(x.死亡), 傷=int(x.受傷)))
           for x in a.itertuples(index=False)]
json.dump(dict(type="FeatureCollection", features=feats_a), open(os.path.join(out, "accidents.geojson"), "w", encoding="utf-8"), ensure_ascii=False)

print(f"學校 {len(r)} 間；學校 500m 內通學時段事故 {len(a):,} 件（全部 {len(acc):,}）")
print(r.head(15)[["排名", "學校", "區", "事故", "A1", "學齡當事者", "學齡行人或單車", "風險分數", "熱點1"]].to_string(index=False))
