# -*- coding: utf-8 -*-
"""
绘制 1982-2020 年亚太 37 国小麦倒伏风险质心迁移轨迹图
（连续平滑曲线 · 分段着色 · 方向箭头节点 · 起终点不重叠）
坐标：TIF(EPSG:3395) / APAC shp(EPSG:4326)
"""
import os
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.mask import mask as rio_mask
from pyproj import Transformer
import matplotlib.pyplot as plt
import pandas as pd
from scipy.interpolate import CubicSpline

# ==============================
# 1. 配置参数（★ 按实际情况修改）
# ==============================
tif_dir = r"H:\lodging forecast\centroid\output Winter"
shapefile_path = r"H:\lodging forecast\centroid\APAC\APAC.shp"  # ★ 改成你的实际文件名
output_dir = tif_dir
os.makedirs(output_dir, exist_ok=True)

start_year = 1982
end_year = 2020
years = list(range(start_year, end_year + 1))

TARGET_COUNTRIES = [
    "Afghanistan", "Australia", "Bangladesh", "Bhutan", "Brunei",
    "Cambodia", "China", "Fiji", "India", "Indonesia", "Japan",
    "Kiribati", "Korea,DPR", "Korea Rep", "Laos", "Malaysia",
    "Maldives", "Marshall Islands", "Mongolia", "Myanmar (Burma)",
    "Nauru", "Nepal", "New Zealand", "Pakistan", "Palau",
    "Papua New Guinea", "Philippines", "Samoa", "Singapore",
    "Solomon Islands", "Sri Lanka", "Thailand", "Timor Leste",
    "Tonga", "Tuvalu", "Vanuatu", "Vietnam",
]

transformer = Transformer.from_crs("EPSG:3395", "EPSG:4326", always_xy=True)

# ==============================
# 2. 读取 APAC，按目标国名精确匹配
# ==============================
apac = gpd.read_file(shapefile_path)
if apac.crs is None:
    apac = apac.set_crs("EPSG:4326")
elif apac.crs.to_epsg() != 4326:
    apac = apac.to_crs("EPSG:4326")

apac['name_clean'] = apac['CY_ENName'].astype(str).str.strip()
sel = apac[apac['name_clean'].isin(TARGET_COUNTRIES)].copy()
print(f"总面片: {len(apac)}，精确匹配后用于质心计算的国家面片数: {len(sel)}")

unmatched = set(TARGET_COUNTRIES) - set(sel['name_clean'])
if unmatched:
    print("⚠️ 以下目标国在 shp 中未匹配到:", unmatched)

if len(sel) == 0:
    raise SystemExit("按国名筛选得到 0 个面片")

sel_3395 = sel.to_crs("EPSG:3395")
union_geom = sel_3395.geometry.union_all()

# ==============================
# 3. 逐年计算加权风险质心
# ==============================
centroids = []
centroid_years = []
centroid_x_m = []
centroid_y_m = []

for year in years:
    tif_path = os.path.join(tif_dir, f"wheat_composite_risk_{year}.tif")
    if not os.path.exists(tif_path):
        print(f"⚠️ 缺少 {year} 数据，跳过")
        continue

    with rasterio.open(tif_path) as src:
        out_image, out_transform = rio_mask(
            src, [union_geom], crop=False, filled=True, nodata=np.float32(np.nan)
        )
        data = out_image[0].astype(np.float32)
        transform = src.transform
        nodata = src.nodata

    if nodata is not None and np.isfinite(nodata):
        data[data == nodata] = np.nan
    data = np.where(np.isfinite(data) & (data > 0), data, np.nan)

    rows, cols = np.arange(data.shape[0]), np.arange(data.shape[1])
    yy, xx = np.meshgrid(rows, cols, indexing='ij')
    xs_merc = transform.c + (xx + 0.5) * transform.a
    ys_merc = transform.f + (yy + 0.5) * transform.e

    valid = np.isfinite(data) & (data > 0)
    if np.sum(valid) == 0:
        continue

    w = data[valid]; xv = xs_merc[valid]; yv = ys_merc[valid]
    cx_m = np.sum(xv * w) / np.sum(w)
    cy_m = np.sum(yv * w) / np.sum(w)

    lon, lat = transformer.transform(cx_m, cy_m)
    centroids.append((lon, lat))
    centroid_years.append(year)
    centroid_x_m.append(cx_m)
    centroid_y_m.append(cy_m)

if len(centroids) < 2:
    raise SystemExit("有效质心太少")

lons = np.array([c[0] for c in centroids])
lats = np.array([c[1] for c in centroids])
year_arr = np.array(centroid_years)

# ==============================
# 4. 质心迁移统计
# ==============================
record = []
for i in range(len(centroid_years)):
    dx = centroid_x_m[i] - centroid_x_m[0]
    dy = centroid_y_m[i] - centroid_y_m[0]
    net_dis = np.hypot(dx, dy) / 1000.0
    if i == 0:
        step_dis, direction = 0.0, ''
    else:
        step_dis = np.hypot(centroid_x_m[i] - centroid_x_m[i-1],
                            centroid_y_m[i] - centroid_y_m[i-1]) / 1000.0
        dlon = lons[i] - lons[i-1]
        dlat = lats[i] - lats[i-1]
        if abs(dlat) < 1e-6 and abs(dlon) < 1e-6:
            direction = '不变'
        elif abs(dlon) > abs(dlat):
            direction = '东移' if dlon > 0 else '西移'
        else:
            direction = '北移' if dlat > 0 else '南移'
    record.append({
        'year': centroid_years[i], 'lon': round(lons[i], 5),
        'lat': round(lats[i], 5), 'step_dis_km': round(step_dis, 2),
        'net_dis_from_start_km': round(net_dis, 2), 'direction': direction,
    })

df = pd.DataFrame(record)
print(f"总累积路径长度: {df['step_dis_km'].sum():.2f} km")
print(f"起点到终点直线净位移: {df['net_dis_from_start_km'].iloc[-1]:.2f} km")
csv_stat = os.path.join(output_dir, "centroid_migration_stats.csv")
df.to_csv(csv_stat, index=False, encoding='utf-8-sig')
print(f"✅ 迁移统计表已保存 → {csv_stat}")

# ---- 逐年位移图 ----
fig2, ax2 = plt.subplots(figsize=(12, 5), dpi=200)
ax2.plot(df['year'], df['step_dis_km'], marker='o', linewidth=1.2, color='steelblue')
ax2.set_xlabel('Year'); ax2.set_ylabel('Yearly displacement (km)')
ax2.set_title('Yearly Centroid Displacement of Wheat Lodging Risk in APAC-37')
ax2.grid(True, linestyle='--', alpha=0.4)
out_dis = os.path.join(output_dir, "centroid_yearly_displacement.png")
plt.tight_layout(); plt.savefig(out_dis); plt.close()
print(f"✅ 逐年位移图已保存 → {out_dis}")

# ==============================
# 5. 平滑分段着色轨迹图（连续无断点 · 方向箭头节点 · 起终点不重叠）
# ==============================
colors = plt.get_cmap('tab20').colors

def period_label(y):
    start = (y // 5) * 5
    return f"{start}-{start+5}"

def period_color(y):
    start = (y // 5) * 5
    idx = (start - 1980) // 5
    idx = max(0, min(7, idx))
    return colors[idx]

# 5 年段节点（每个年代段内第一个年份的下标）
node_idx = []
seen_start = set()
for i, y in enumerate(year_arr):
    start = (y // 5) * 5
    if start not in seen_start:
        seen_start.add(start)
        node_idx.append(i)

# —— 全程平滑曲线 ——
t = np.arange(len(lons))
n_smooth = 1000
cs_lon = CubicSpline(t, lons, bc_type='natural')
cs_lat = CubicSpline(t, lats, bc_type='natural')
t_fine = np.linspace(t[0], t[-1], n_smooth)
lon_s = cs_lon(t_fine)
lat_s = cs_lat(t_fine)

fig, ax = plt.subplots(figsize=(10, 9), dpi=300)
sel.boundary.plot(ax=ax, color='#d9d9d9', linewidth=0.4, zorder=1)

# 1) 底部灰色细线：确保整条曲线视觉连续，无空白断点
ax.plot(lon_s, lat_s, color='#999999', linewidth=1.5, solid_joinstyle='round',
        solid_capstyle='round', zorder=2)

# 2) 分段加粗着色（在灰线之上，非起点的段起点附近放方向箭头）
for i in range(len(year_arr) - 1):
    mask = (t_fine >= i) & (t_fine <= i + 1)
    c = period_color(year_arr[i])
    ax.plot(lon_s[mask], lat_s[mask], color=c, linewidth=2.6,
            solid_capstyle='round', solid_joinstyle='round', zorder=3)

# 3) 方向箭头节点：在每个非起点的 5 年段起点画同色方向箭头（指向该段首段方向）
for idx in node_idx:
    if idx == 0:      # 跳过起点（用白圈表示）
        continue
    # 以该节点为箭尾，指向其下一段方向（取该段前几个平滑点的趋势）
    # 找到该节点对应的平滑位置
    seg = np.argmin(np.abs(t_fine - idx))
    # 用该点局部方向作箭头
    if seg + 3 < len(t_fine):
        end_x, end_y = lon_s[seg + 3], lat_s[seg + 3]
    else:
        end_x, end_y = lon_s[seg], lat_s[seg]
    st_x, st_y = lon_s[seg], lat_s[seg]
    c = period_color(year_arr[idx])
    # 画一个较大的箭头，以示分段起始 + 方向
    ax.annotate('', xy=(end_x, end_y), xytext=(st_x, st_y),
                arrowprops=dict(arrowstyle='-|>', color=c, lw=2.2,
                               mutation_scale=20), zorder=4)

# 4) 起点（白圈）只画一次，不跟任何节点箭头重叠
ax.scatter([lons[0]], [lats[0]], s=85, marker='o', color='white',
          edgecolors='black', linewidths=1.3, zorder=6, label=f'Start {start_year}')

# 5) 终点（红星）只画一次；若终点也是某段起点则不再重复节点
ax.scatter([lons[-1]], [lats[-1]], s=100, marker='*', color='red',
          edgecolors='black', linewidths=0.8, zorder=6, label=f'End {end_year}')

# —— 图例：年代分段 ——
handles = []
seen = set()
for i, yr in enumerate(year_arr):
    p = period_label(yr)
    if p not in seen:
        seen.add(p)
        handles.append(plt.Line2D([0], [0], color=period_color(yr), lw=3, label=p))
handles.append(plt.Line2D([0], [0], marker='o', color='none',
                          markerfacecolor='white', markeredgecolor='black',
                          markersize=8, label=f'Start {start_year}'))
handles.append(plt.Line2D([0], [0], marker='*', color='none',
                          markerfacecolor='red', markeredgecolor='black',
                          markersize=11, label=f'End {end_year}'))
ax.legend(handles=handles, loc='lower left', frameon=False, fontsize=9,
          title='Time periods', title_fontsize=10)

# —— 聚焦到质心所在区域 ——
pad = 3.0
ax.set_xlim(lons.min() - pad, lons.max() + pad)
ax.set_ylim(lats.min() - pad, lats.max() + pad)

ax.set_xlabel('Longitude', fontsize=12)
ax.set_ylabel('Latitude', fontsize=12)
ax.set_title(f'Migration trajectory of wheat lodging risk centroid in APAC ({start_year}-{end_year})',
             fontsize=13)
for spine in ax.spines.values():
    spine.set_linewidth(0.8)

plt.tight_layout()
out_png = os.path.join(output_dir, "risk_centroid_trajectory_periods_smooth.png")
plt.savefig(out_png, dpi=300)
print(f"✅ 论文版轨迹图已保存 → {out_png}")
plt.show()

print("🎉 全部完成!")