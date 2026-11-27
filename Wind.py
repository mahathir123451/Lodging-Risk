import numpy as np
import netCDF4 as nc
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
from scipy.stats import linregress  # 用于线性回归

# ==================== 定义绘图函数 ====================
def plot_w(ax, title, box, scale, xstep, ystep):
    ax.set_extent(box, crs=ccrs.PlateCarree())
    # ✅ 修改：使用 cfeature.LAND，半透明浅灰，zorder=0（底层）
    ax.add_feature(cfeature.LAND.with_scale(scale),
                   facecolor='lightgray', edgecolor='black', alpha=0.3, zorder=0)
    ax.coastlines(scale, linewidth=0.8, zorder=3)  # 海岸线在上层，清晰可见
    ax.set_xticks(np.arange(box[0], box[1] + xstep, xstep), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(box[2], box[3] + ystep, ystep), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=False))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.set_title(title, fontsize=12, loc='left', pad=15)
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.xaxis.set_minor_locator(AutoMinorLocator(10))
    ax.tick_params(which='minor', direction='out', length=4, width=0.59, right=True, top=True)
    ax.tick_params(which='major', direction='out', length=8, width=0.99, pad=3,
                   labelsize=10, bottom=True, left=True, right=True, top=True)
    return ax

# ==================== 设置参数 ====================
box = [60, 210, -60, 60]  # 亚太区域
scale = '50m'
xstep = 30
ystep = 20
path1 = r'H:\lodging forecast\Data\uwnd.mon.mean.nc'
path2 = r'H:\lodging forecast\Data\vwnd.mon.mean.nc'

# ==================== 读取数据 ====================
da = nc.Dataset(path1)
da2 = nc.Dataset(path2)
lon = da.variables['lon'][:]
lat = da.variables['lat'][:]
time_var = da.variables['time']
time_units = time_var.units
calendar = time_var.calendar if hasattr(time_var, 'calendar') else 'standard'
times = nc.num2date(time_var[:], units=time_units, calendar=calendar)
years = np.array([t.year for t in times])

# ✅ 转经度为 0~360
lon = np.where(lon < 0, lon + 360, lon)

# 读取风场数据
u = da.variables['uwnd'][:, 0, :, :]  # (time, lat, lon)
v = da2.variables['vwnd'][:, 0, :, :]

# ✅ 筛选 1979–2024 年
start_year = 1979
end_year = 2024
year_mask = (years >= start_year) & (years <= end_year)
u_filtered = u[year_mask, :, :]
v_filtered = v[year_mask, :, :]
times_filtered = np.array(times)[year_mask]
years_filtered = years[year_mask]
print(f"✅ 筛选后数据年份范围: {start_year}–{end_year}")
print(f"✅ 筛选后月份数: {len(times_filtered)}")

# ✅ 裁剪区域
lon_mask = (lon >= box[0]) & (lon <= box[1])
lat_mask = (lat >= box[2]) & (lat <= box[3])
lon_cropped = lon[lon_mask]
lat_cropped = lat[lat_mask]
u_cropped = u_filtered[:, lat_mask, :][:, :, lon_mask]
v_cropped = v_filtered[:, lat_mask, :][:, :, lon_mask]
x, y = np.meshgrid(lon_cropped, lat_cropped)

# ✅ 定义月份
months_to_plot = [3, 4, 5, 6, 10, 11]
month_names = ['March', 'April', 'May', 'June', 'October', 'November']

# ✅ 存储趋势结果
u_trend_maps = []
v_trend_maps = []

# ✅ 对每个月份计算趋势（不做过滤，全图填充）
for month in months_to_plot:
    # 找出该月份的所有年份索引
    month_indices = np.where(np.array([t.month for t in times_filtered]) == month)[0]
    if len(month_indices) == 0:
        raise ValueError(f"没有找到 {month} 月的数据！")
    # 提取该月的 u, v 时间序列（每个格点）
    u_month = u_cropped[month_indices, :, :]  # (n_years, lat, lon)
    v_month = v_cropped[month_indices, :, :]
    # 创建年份数组（作为x轴）
    years_for_trend = years_filtered[month_indices]  # 例如 [1979, 1980, ..., 2024]
    # 初始化趋势数组
    u_trend = np.zeros_like(u_month[0, :, :])  # (lat, lon)
    v_trend = np.zeros_like(v_month[0, :, :])
    # 对每个格点计算线性趋势（斜率）
    for i in range(u_trend.shape[0]):
        for j in range(u_trend.shape[1]):
            slope_u, _, _, _, _ = linregress(years_for_trend, u_month[:, i, j])
            slope_v, _, _, _, _ = linregress(years_for_trend, v_month[:, i, j])
            u_trend[i, j] = slope_u
            v_trend[i, j] = slope_v
    u_trend_maps.append(u_trend)
    v_trend_maps.append(v_trend)

# ✅ 统一设置 colorbar 范围
all_trends = np.concatenate([np.abs(u_trend_maps), np.abs(v_trend_maps)], axis=0)
max_trend = np.nanmax(all_trends)
if np.isnan(max_trend) or max_trend == 0:
    max_trend = 0.01
vmax_trend = np.ceil(max_trend / 0.01) * 0.01
levels = np.arange(-vmax_trend, vmax_trend + 0.001, 0.01)

# ==================== 绘图：3×4 布局，12个子图 ====================
fig = plt.figure(figsize=(18, 14))  # 增大画布
plt.subplots_adjust(hspace=0.4, wspace=0.2)  # 增大间距，避免重叠

for i in range(6):
    u_trend = u_trend_maps[i]
    v_trend = v_trend_maps[i]
    # ✅ 第 i 个月的 u_trend → 位置 (i//2, 2*(i%2))
    ax_u = fig.add_subplot(3, 4, 2*i + 1, projection=ccrs.PlateCarree(central_longitude=135))
    title_u = f'{month_names[i]} U-Wind Trend\n(1979–2024)'
    plot_w(ax_u, title_u, box, scale, xstep, ystep)
    # ✅ 第 i 个月的 v_trend → 位置 (i//2, 2*(i%2)+1)
    ax_v = fig.add_subplot(3, 4, 2*i + 2, projection=ccrs.PlateCarree(central_longitude=135))
    title_v = f'{month_names[i]} V-Wind Trend\n(1979–2024)'
    plot_w(ax_v, title_v, box, scale, xstep, ystep)

    # ✅ 箭头：放大100倍，纯黑、短小、清晰、可见（zorder=2 在最上层）
    step = 8
    u_trend_plot = u_trend * 100  # 放大100倍（只用于画箭头）
    v_trend_plot = v_trend * 100
    ax_u.quiver(x[::step, ::step], y[::step, ::step],
                u_trend_plot[::step, ::step], v_trend_plot[::step, ::step],
                pivot='mid', width=0.005, scale=20, headlength=5, headwidth=5,
                transform=ccrs.PlateCarree(), color='black', angles='xy', zorder=2)
    ax_v.quiver(x[::step, ::step], y[::step, ::step],
                u_trend_plot[::step, ::step], v_trend_plot[::step, ::step],
                pivot='mid', width=0.005, scale=20, headlength=5, headwidth=5,
                transform=ccrs.PlateCarree(), color='black', angles='xy', zorder=2)

    # ✅ 画 u_trend 和 v_trend，全图填充（用原始值，zorder=1 在陆地之上、箭头之下）
    plot_u = ax_u.contourf(x, y, u_trend, transform=ccrs.PlateCarree(), extend='both',
                           levels=levels, zorder=1, cmap='RdBu_r', vmin=-vmax_trend, vmax=vmax_trend)
    plot_v = ax_v.contourf(x, y, v_trend, transform=ccrs.PlateCarree(), extend='both',
                           levels=levels, zorder=1, cmap='RdBu_r', vmin=-vmax_trend, vmax=vmax_trend)

# ✅ colorbar（放在底部中央，增大高度，9 个 ticks）
cax = fig.add_axes([0.25, 0.02, 0.5, 0.04])  # 增大高度到 0.04
cb = fig.colorbar(plot_u, cax=cax, shrink=0.9, pad=0.04,
                  ticks=np.linspace(-vmax_trend, vmax_trend, 9),  # 9 个刻度
                  aspect=15, orientation='horizontal')
cb.ax.tick_params(labelsize=7)  # 减小字体到 7
cb.ax.set_title('Wind Trend (m/s/yr)', fontsize=15)

plt.show()
fig.savefig("Wind_10m_AsiaPacific_Mar_Nov_UV_Trend_1979_2024_3x4_ArrowVisible_100x.png", dpi=600, bbox_inches='tight', pad_inches=0.1)
print("\n✅ 高清 PNG 已保存：Wind_10m_AsiaPacific_Mar_Nov_UV_Trend_1979_2024_3x4_ArrowVisible_100x.png")