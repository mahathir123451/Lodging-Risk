import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.mpl.ticker as cticker
from scipy.stats.mstats import ttest_ind
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

# ========================
# 1. 数据加载 & 预处理
# ========================
nino_year = np.array(
    [1951, 1957, 1963, 1965, 1968, 1972, 1976, 1977, 1979, 1982, 1986, 1991, 1994, 1997, 2002, 2004, 2006, 2009, 2014])
nina_year = np.array([1950, 1954, 1964, 1970, 1973, 1975, 1984, 1988, 1995, 1998, 2000, 2007, 2010, 2011])
f = xr.open_dataset(r'E:\lodging forecast\Data\precip.mon.mean.nc')

# ✅ 转换经度为 0–360°（适配亚太区域）
lon = f.lon.values
lon = np.where(lon < 0, lon + 360, lon)
f = f.assign_coords(lon=lon)

# ✅ 定义亚太区域范围
box = [60, 210, -60, 60]  # 东经60–210，南纬60–北纬60
xstep = 30
ystep = 20

# 裁剪数据到亚太区域
lon_mask = (f.lon >= box[0]) & (f.lon <= box[1])
lat_mask = (f.lat >= box[2]) & (f.lat <= box[3])
f = f.where(lon_mask & lat_mask, drop=True)
lon, lat = f.lon, f.lat

# 定义季节（月份对）
seasons = [(3, 4), (5, 6), (10, 11)]
season_names = ['Mar-Apr', 'May-Jun', 'Oct-Nov']

# ========================
# 2. 绘图函数（封装核心逻辑，适配亚太范围）
# ========================
def plot_anomaly_panel(ax, data, pval, title, levels):
    ax.set_extent(box, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.8, zorder=3)
    ax.add_feature(cfeature.BORDERS.with_scale('50m'), linewidth=0.5, zorder=3)
    ax.add_feature(cfeature.LAND.with_scale('50m'), facecolor='lightgray', edgecolor='black', alpha=0.2, zorder=0)  # 半透明陆地
    ax.add_feature(cfeature.LAKES.with_scale('50m'), alpha=0.5, zorder=1)

    ax.set_xticks(np.arange(box[0], box[1] + xstep, xstep), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(box[2], box[3] + ystep, ystep), crs=ccrs.PlateCarree())
    lon_formatter = cticker.LongitudeFormatter(zero_direction_label=False)
    lat_formatter = cticker.LatitudeFormatter()
    ax.xaxis.set_major_formatter(lon_formatter)
    ax.yaxis.set_major_formatter(lat_formatter)
    ax.set_title(title, loc='left', fontsize=12, fontweight='bold', pad=15)

    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.xaxis.set_minor_locator(AutoMinorLocator(10))
    ax.tick_params(which='minor', direction='out', length=4, width=0.59, right=True, top=True)
    ax.tick_params(which='major', direction='out', length=8, width=0.99, pad=3,
                   labelsize=10, bottom=True, left=True, right=True, top=True)

    # 绘制异常场（关键：确保它在陆地之上）
    c = ax.contourf(lon, lat, data, levels=levels, extend='both', transform=ccrs.PlateCarree(), cmap=plt.cm.BrBG, zorder=2)

    # 绘制显著性区域（p<0.05）
    ax.contourf(lon, lat, pval, levels=[0, 0.05, 1], hatches=['...', None], zorder=3, colors="none",
                transform=ccrs.PlateCarree())

    return c

# ========================
# 3. 循环处理每个季节 + 两种相位（固定 levels，不计算 vmax）
# ========================
fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(2, 3, hspace=0.25, wspace=0.15)

# ✅ 固定 levels，所有子图一致
levels = np.arange(-80, 90, 10)  # 你原来设定的，直接沿用

all_cbars = []  # 用于 colorbar（其实只需要第一个）

for i, (months, season_name) in enumerate(zip(seasons, season_names)):
    # 筛选该季节的气候态
    pre_clim = f.precip.where(f.time.dt.month.isin(months), drop=True)
    # 筛选该季节的Nino/Nina年
    pre_nino = f.precip.where((f.time.dt.month.isin(months)) & (f.time.dt.year.isin(nino_year)), drop=True)
    pre_nina = f.precip.where((f.time.dt.month.isin(months)) & (f.time.dt.year.isin(nina_year)), drop=True)

    # Nino 年异常
    if len(pre_nino.time) == 0:
        print(f"⚠️ {season_name} Nino: 无数据")
        pre_nino_ano = xr.full_like(pre_clim.mean('time'), np.nan)
        p_nino = xr.full_like(pre_clim.mean('time'), 1.0)
    else:
        days = 61
        pre_nino_ano = pre_nino.mean('time') * days - pre_clim.mean('time') * days
        _, p_nino = ttest_ind(pre_nino, pre_clim, equal_var=False)

    # Nina 年异常
    if len(pre_nina.time) == 0:
        print(f"⚠️ {season_name} Nina: 无数据")
        pre_nina_ano = xr.full_like(pre_clim.mean('time'), np.nan)
        p_nina = xr.full_like(pre_clim.mean('time'), 1.0)
    else:
        days = 61
        pre_nina_ano = pre_nina.mean('time') * days - pre_clim.mean('time') * days
        _, p_nina = ttest_ind(pre_nina, pre_clim, equal_var=False)

    # 绘制 Nino 年（第 i 列，第 0 行）
    ax_nino = fig.add_subplot(gs[0, i], projection=ccrs.PlateCarree(central_longitude=135))
    c_nino = plot_anomaly_panel(ax_nino, pre_nino_ano, p_nino, f'(a{i + 1}) {season_name} Nino', levels)
    all_cbars.append(c_nino)

    # 绘制 Nina 年（第 i 列，第 1 行）
    ax_nina = fig.add_subplot(gs[1, i], projection=ccrs.PlateCarree(central_longitude=135))
    c_nina = plot_anomaly_panel(ax_nina, pre_nina_ano, p_nina, f'(b{i + 1}) {season_name} Nina', levels)
    all_cbars.append(c_nina)

# ========================
# 4. 统一 colorbar（直接用第一个子图的 contourf 对象）
# ========================
# ✅ 直接用第一个子图的 contourf 对象（c_nino）生成 colorbar，因为所有子图 levels 一致
cbar_ax = fig.add_axes([0.25, 0.02, 0.5, 0.04])  # 底部居中
cbar = fig.colorbar(all_cbars[0], cax=cbar_ax, orientation='horizontal',
                    ticks=levels, shrink=0.9, pad=0.04)
cbar.ax.tick_params(labelsize=10)
cbar.set_label('Precipitation Anomaly (mm)', fontsize=12, fontweight='bold')

# ========================
# 5. 优化布局
# ========================
plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.1)

# ========================
# 6. 保存高分辨率图
# ========================
plt.savefig('precip_anomaly_6panels_AsiaPacific.png', dpi=600, bbox_inches='tight', facecolor='white')
plt.show()