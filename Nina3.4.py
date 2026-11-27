# 导入库
import numpy as np
import matplotlib.pyplot as plt
import netCDF4 as nc
from matplotlib.patches import Rectangle

# 设置中英文字体
from matplotlib import rcParams
config = {
    "font.family": 'serif',
    "font.size": 14,
    "mathtext.fontset": 'stix',
    "font.serif": ['Times New Roman']
}
rcParams.update(config)

# 读取新nc文件
f = nc.Dataset("H:\\lodging forecast\\Data\\HadISST_sst.nc")

# 获取经纬度和时间
lat = f.variables['latitude'][:]  # 180个点，89.5 -> -89.5
lon = f.variables['longitude'][:]  # 360个点，-179.5 -> 179.5
time = f.variables['time'][:]  # 1868个时间点

# 时间范围：1979-01 至 2024-12
start_year, end_year = 1979, 2024
start_idx = (start_year - 1870) * 12  # 1979-01 → 1308
end_idx = (end_year - 1870 + 1) * 12 - 1  # 2024-12 → 1859

# 纬度范围：5°S–5°N → 5.5°N 到 -5.5°S → 索引 84 到 96
lat_min, lat_max = -5.5, 5.5
lat_idx = np.where((lat >= lat_min) & (lat <= lat_max))[0]  # 84 到 96

# Nino3 区域：150°W–90°W → 经度：-150.5 到 -90.5
lon_min_nino3, lon_max_nino3 = -150.5, -90.5
lon_idx_nino3 = np.where((lon >= lon_min_nino3) & (lon <= lon_max_nino3))[0]  # 29 到 89

# Nino4 区域：160°E–150°W → 经度：159.5 到 -150.5（跨越180°）
# 东段：159.5 → 179.5 → 索引 239 到 359
lon_min_east, lon_max_east = 159.5, 179.5
lon_idx_east = np.where((lon >= lon_min_east) & (lon <= lon_max_east))[0]  # 239 到 359
# 西段：-180.5 → -150.5 → 索引 0 到 29
lon_min_west, lon_max_west = -180.5, -150.5
lon_idx_west = np.where((lon >= lon_min_west) & (lon <= lon_max_west))[0]  # 0 到 29
# 合并东西段
lon_idx_nino4 = np.concatenate([lon_idx_east, lon_idx_west])

# 提取数据：时间范围 + 区域
sst_full = f.variables['sst'][:]  # (time, lat, lon)
nsst_nino3 = sst_full[start_idx:end_idx+1, :, :]  # (552, 180, 360)
nsst_nino4 = sst_full[start_idx:end_idx+1, :, :]  # (552, 180, 360)

# 裁剪区域
nsst_nino3_region = nsst_nino3[:, lat_idx, :][:, :, lon_idx_nino3]  # (552, 13, 61)
nsst_nino4_region = nsst_nino4[:, lat_idx, :][:, :, lon_idx_nino4]  # (552, 13, 91)

# 计算气候态（1980–2010）
clim_start_idx = (1980 - 1870) * 12  # 1320
clim_end_idx = (2010 - 1870 + 1) * 12 - 1  # 1716
clim_sst = sst_full[clim_start_idx:clim_end_idx+1, :, :]  # (372, 180, 360)

# Nino3 气候态
clim_nino3 = clim_sst[:, lat_idx, :][:, :, lon_idx_nino3]  # (372, 13, 61)
monthly_clim_nino3 = []
for i in range(12):
    month_data = clim_nino3[i::12, :, :]  # 每12个月取一次
    monthly_mean = np.mean(month_data, axis=0)  # (13,61)
    monthly_clim_nino3.append(monthly_mean)

# Nino4 气候态
clim_nino4 = clim_sst[:, lat_idx, :][:, :, lon_idx_nino4]  # (372, 13, 91)
monthly_clim_nino4 = []
for i in range(12):
    month_data = clim_nino4[i::12, :, :]  # 每12个月取一次
    monthly_mean = np.mean(month_data, axis=0)  # (13,91)
    monthly_clim_nino4.append(monthly_mean)

# 计算异常
anomalies_nino3 = nsst_nino3_region.copy()
for i in range(12):
    anomalies_nino3[i::12, :, :] -= monthly_clim_nino3[i]

anomalies_nino4 = nsst_nino4_region.copy()
for i in range(12):
    anomalies_nino4[i::12, :, :] -= monthly_clim_nino4[i]

# 计算区域平均指数
a1 = np.mean(anomalies_nino3, axis=(1, 2))  # Nino3
a2 = np.mean(anomalies_nino4, axis=(1, 2))  # Nino4

# 根据条件计算 IEP 和 ICP
condition = a1 * a2 > 0.4
a_3 = np.where(condition, a1, a1 - a2 * 0.4)  # IEP
a_4 = np.where(condition, a2, a2 - a1 * 0.4)  # ICP

# 生成时间轴
time_axis = np.arange(start_year, end_year + 1, 1/12)[:len(a1)]

# 绘图
fig, (ax, bx) = plt.subplots(2, 1, figsize=(20, 15))

# IEP 图
ax.plot(time_axis, a_3, 'black', alpha=1, linewidth=2)
ax.fill_between(time_axis, 0, a_3, where=a_3 > 0, color='red', alpha=0.75)
ax.fill_between(time_axis, 0, a_3, where=a_3 < 0, color='blue', alpha=0.75)
ax.set_ylabel('IEP [$^oC$]')
ax.set_title('Historical IEP and ICP (1979–2024)', fontsize=17)
ax.set_ylim(-2.5, 3)
ax.set_yticks(np.arange(-2.5, 3.5, 0.5))
ax.axhline(y=0.5, c='k', lw=0.8, ls='--')
ax.axhline(y=-0.5, c='k', lw=0.8, ls='--')
ax.grid(True, alpha=0.3)

# ICP 图
bx.plot(time_axis, a_4, 'k', alpha=1, linewidth=2)
bx.fill_between(time_axis, 0, a_4, where=a_4 > 0, color='red', alpha=0.75)
bx.fill_between(time_axis, 0, a_4, where=a_4 < 0, color='blue', alpha=0.75)
bx.set_xlabel('Years')
bx.set_ylabel('ICP [$^oC$]')
bx.set_ylim(-2.5, 3)
bx.set_yticks(np.arange(-2.5, 3.5, 0.5))
bx.axhline(y=0.5, c='k', lw=0.8, ls='--')
bx.axhline(y=-0.5, c='k', lw=0.8, ls='--')
bx.grid(True, alpha=0.3)

# ✅ 创建图例（仅在第一个子图添加，解释红蓝区域）
red_patch = Rectangle((0, 0), 1, 1, facecolor='red', alpha=0.75, label='El Niño (Positive)')
blue_patch = Rectangle((0, 0), 1, 1, facecolor='blue', alpha=0.75, label='La Niña (Negative)')
fig.legend(handles=[red_patch, blue_patch],
           loc='upper left',
           bbox_to_anchor=(1.05, 1),
           borderaxespad=0.,
           fontsize=12,
           title='Anomaly Sign')

# ✅ 自动调整布局，避免图例被裁剪
plt.tight_layout(rect=[0, 0, 0.95, 1])

# ✅ 保存高清图像（600 dpi）
plt.savefig('IEP_ICP_1979-2024_ExternalLegend.png', dpi=600, bbox_inches='tight')

plt.show()