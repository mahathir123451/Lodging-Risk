# 导入模块
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
from eofs.standard import Eof
import xarray as xr
from cartopy.mpl import ticker

# ✅ 设置数据路径
path = r"H:\lodging forecast\Data\HadISST_sst.nc"

# 🔍 第一步：读取并检查nc文件信息
print("========== NC文件信息检查 ==========")
try:
    ds = xr.open_dataset(path)
    print("\n📁 数据集基本信息：")
    print(ds)

    print("\n📋 变量列表：")
    for var in ds.variables:
        print(f"  {var}: {ds[var].dims} | {ds[var].shape}")

    print("\n🌍 纬度范围：", ds.latitude.min().values, "至", ds.latitude.max().values)
    print("🌐 经度范围：", ds.longitude.min().values, "至", ds.longitude.max().values)
    print("📅 时间范围：", ds.time.min().values, "至", ds.time.max().values)

    # 检查是否有 'sst' 变量
    if 'sst' not in ds:
        raise ValueError("⚠️ 数据集中未找到 'sst' 变量！请检查变量名。")

    # 检查时间范围是否包含1979-2024
    time_min = ds.time.min().dt.year.item()
    time_max = ds.time.max().dt.year.item()
    if time_min > 1979 or time_max < 2024:
        print(f"⚠️ 数据时间范围 {time_min}–{time_max} 未完全覆盖 1979–2024，分析可能不完整。")

    print("\n✅ 数据检查通过，开始进行EOF分析...")

except Exception as e:
    print(f"❌ 数据读取或检查失败：{e}")
    raise

# ✅ 第二步：正式读取并裁剪数据（1979–2024，30°N–30°S）
SST = ds.sel(
    latitude=slice(30, -30),
    longitude=slice(-180, 180),
    time=slice("1979", "2024")
)

sst1 = SST.sst[:]
sst2 = np.array(sst1)
lat = SST.latitude[:]
lon = SST.longitude[:]
sst = np.array(sst1)

# 去除季节循环（月距平）
ano = sst1.groupby('time.month') - sst1.groupby('time.month').mean('time', skipna=True)
ano1 = np.array(ano)

# 计算纬度权重
lat = np.array(lat)
coslat = np.cos(np.deg2rad(lat))
wgts = np.sqrt(coslat)[..., np.newaxis]

# 创建EOF分解器
solver = Eof(ano1, weights=wgts)
eof = solver.eofsAsCorrelation(neofs=4)
pc = solver.pcs(npcs=4, pcscaling=1)
var = solver.varianceFraction(neigs=4)

# 绘图
fig = plt.figure(figsize=(15, 15))  # 创建画布
proj = ccrs.PlateCarree(central_longitude=180)
leftlon, rightlon, lowerlat, upperlat = (-180, 180, -30, 30)  # 绘制区域
lon_formatter = ticker.LongitudeFormatter()
lat_formatter = ticker.LatitudeFormatter()

# 绘制第一模态
fig_ax1 = fig.add_axes([0.05, 0.75, 0.4, 0.3], projection=proj)
fig_ax1.set_extent([leftlon, rightlon, lowerlat, upperlat], crs=ccrs.PlateCarree())
fig_ax1.add_feature(cfeature.OCEAN, edgecolor='black')
fig_ax1.add_feature(cfeature.LAKES, alpha=0.5)
fig_ax1.add_feature(cfeature.COASTLINE, lw=1)
fig_ax1.set_xticks(np.arange(leftlon, rightlon, 40), crs=ccrs.PlateCarree())
fig_ax1.set_yticks(np.arange(lowerlat, upperlat + 5, 10), crs=ccrs.PlateCarree())
fig_ax1.xaxis.set_major_formatter(lon_formatter)
fig_ax1.yaxis.set_major_formatter(lat_formatter)
fig_ax1.set_title('(a) EOF1(HadISSTA from 1979-2024)', loc='left', fontsize=10)
fig_ax1.set_title('%.2f%%' % (var[0] * 100), loc='right', fontsize=10)
c1 = fig_ax1.contourf(lon, lat, eof[0, :, :], levels=np.arange(-0.9, 1.0, 0.1), zorder=0, extend='both', transform=ccrs.PlateCarree(), cmap=plt.cm.RdBu_r)

# 绘制第二模态
fig_ax2 = fig.add_axes([0.05, 0.55, 0.4, 0.3], projection=proj)
fig_ax2.set_extent([leftlon, rightlon, lowerlat, upperlat], crs=ccrs.PlateCarree())
fig_ax2.add_feature(cfeature.OCEAN, edgecolor='black')
fig_ax2.add_feature(cfeature.LAKES, alpha=0.5)
fig_ax2.add_feature(cfeature.COASTLINE, lw=1)
fig_ax2.set_xticks(np.arange(leftlon, rightlon, 40), crs=ccrs.PlateCarree())
fig_ax2.set_yticks(np.arange(lowerlat, upperlat + 5, 10), crs=ccrs.PlateCarree())
fig_ax2.xaxis.set_major_formatter(lon_formatter)
fig_ax2.yaxis.set_major_formatter(lat_formatter)
fig_ax2.set_title('(c) EOF2(HadISSTA from 1979-2024)', loc='left', fontsize=10)
fig_ax2.set_title('%.2f%%' % (var[1] * 100), loc='right', fontsize=10)
c2 = fig_ax2.contourf(lon, lat, eof[1, :, :], levels=np.arange(-0.9, 1.0, 0.1), zorder=0, extend='both', transform=ccrs.PlateCarree(), cmap=plt.cm.RdBu_r)

# 绘制第三模态
fig_ax3 = fig.add_axes([0.05, 0.35, 0.4, 0.3], projection=proj)
fig_ax3.set_extent([leftlon, rightlon, lowerlat, upperlat], crs=ccrs.PlateCarree())
fig_ax3.add_feature(cfeature.OCEAN, edgecolor='black')
fig_ax3.add_feature(cfeature.LAKES, alpha=0.5)
fig_ax3.add_feature(cfeature.COASTLINE, lw=1)
fig_ax3.set_xticks(np.arange(leftlon, rightlon, 40), crs=ccrs.PlateCarree())
fig_ax3.set_yticks(np.arange(lowerlat, upperlat + 5, 10), crs=ccrs.PlateCarree())
fig_ax3.xaxis.set_major_formatter(lon_formatter)
fig_ax3.yaxis.set_major_formatter(lat_formatter)
fig_ax3.set_title('(e) EOF3(HadISSTA from 1979-2024)', loc='left', fontsize=10)
fig_ax3.set_title('%.2f%%' % (var[2] * 100), loc='right', fontsize=10)
c3 = fig_ax3.contourf(lon, lat, eof[2, :, :], levels=np.arange(-0.9, 1.0, 0.1), zorder=0, extend='both', transform=ccrs.PlateCarree(), cmap=plt.cm.RdBu_r)

# 绘制第四模态
fig_ax4 = fig.add_axes([0.05, 0.15, 0.4, 0.3], projection=proj)
fig_ax4.set_extent([leftlon, rightlon, lowerlat, upperlat], crs=ccrs.PlateCarree())
fig_ax4.add_feature(cfeature.OCEAN, edgecolor='black')
fig_ax4.add_feature(cfeature.LAKES, alpha=0.5)
fig_ax4.add_feature(cfeature.COASTLINE, lw=1)
fig_ax4.set_xticks(np.arange(leftlon, rightlon, 40), crs=ccrs.PlateCarree())
fig_ax4.set_yticks(np.arange(lowerlat, upperlat + 5, 10), crs=ccrs.PlateCarree())
fig_ax4.xaxis.set_major_formatter(lon_formatter)
fig_ax4.yaxis.set_major_formatter(lat_formatter)
fig_ax4.set_title('(g) EOF4(HadISSTA from 1979-2024)', loc='left', fontsize=10)
fig_ax4.set_title('%.2f%%' % (var[3] * 100), loc='right', fontsize=10)
c4 = fig_ax4.contourf(lon, lat, eof[3, :, :], levels=np.arange(-0.9, 1.0, 0.1), zorder=0, transform=ccrs.PlateCarree(), cmap=plt.cm.RdBu_r)

# 绘制colorbar（英文标签）
cbposition = fig.add_axes([0.25, 0.13, 0.5, 0.015])  # 位置
cbar = fig.colorbar(c1, cax=cbposition, orientation='horizontal', format='%.1f')
cbar.set_label(label='Spatial correlation between EOF mode and SST anomalies', size=10)

# 绘制第一模态时间序列
ax = fig.add_axes([0.5, 0.82, 0.35, 0.15])
time_axis = np.arange(1979, 2025, 1/12)  # 1979–2024（含）
bar = ax.bar(time_axis, height=pc[:, 0], color='blue', align="center", width=0.1, linewidth=0.1, bottom=None, edgecolor='black')
for bar_i, height in zip(bar, pc[:, 0]):
    if height > 0:
        bar_i.set(color='red')
ax.set_title('(b) PC1', loc='left', fontsize=10)

# 绘制第二模态时间序列
ax = fig.add_axes([0.5, 0.61, 0.35, 0.15])
bar = ax.bar(time_axis, height=pc[:, 1], color='blue', align="center", width=0.1, linewidth=0.1, bottom=None, edgecolor='black')
for bar_i, height in zip(bar, pc[:, 1]):
    if height > 0:
        bar_i.set(color='red')
ax.set_title('(d) PC2', loc='left', fontsize=10)

# 绘制第三模态时间序列
ax = fig.add_axes([0.5, 0.40, 0.35, 0.15])
bar = ax.bar(time_axis, height=pc[:, 2], color='blue', align="center", width=0.1, linewidth=0.1, bottom=None, edgecolor='black')
for bar_i, height in zip(bar, pc[:, 2]):
    if height > 0:
        bar_i.set(color='red')
ax.set_title('(f) PC3', loc='left', fontsize=10)

# 绘制第四模态时间序列
ax = fig.add_axes([0.5, 0.19, 0.35, 0.15])
bar = ax.bar(time_axis, height=pc[:, 3], color='blue', align="center", width=0.1, linewidth=0.1, bottom=None, edgecolor='black')
for bar_i, height in zip(bar, pc[:, 3]):
    if height > 0:
        bar_i.set(color='red')
ax.set_title('(h) PC4', loc='left', fontsize=10)

plt.show()

# 附加图：PC1/PC2/PC3叠加图
fig2 = plt.figure(figsize=(10, 6))
ax = fig2.add_axes([0.2, 0.2, 0.5, 0.5])
ax.plot(time_axis, pc[:, 0], linewidth=1, linestyle='-', color='r', label='PC1')
bar = ax.bar(time_axis, pc[:, 1], color='blue', align="center", width=0.1, linewidth=0.1, bottom=None, edgecolor='black', label='PC2')
ax.plot(time_axis, pc[:, 2], linestyle='--', linewidth=1, color='black', label='PC3')
ax.set_ylim(-4, 4)
ax.set_title("PC1, PC2, PC3 (1979-2024)")
ax.set_xlabel("Time (Year)")
ax.set_ylabel("Standardized PC")

# ✅ 将图例放在主图右侧外部
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0., fontsize=10)

plt.grid()
plt.tight_layout()  # 自动调整布局，确保图例不被裁剪
plt.show()