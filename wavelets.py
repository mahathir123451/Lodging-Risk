#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WAVETEST - Enhanced Python script for WAVELET analysis using NINO3.4 SST from NetCDF
Based on Torrence & Compo (1998), converted to Python by Evgeniya Predybaylo (2014)
Modified for NetCDF input and enhanced for academic publication by AI Assistant (2025)
Author: Evgeniya Predybaylo
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.ticker as ticker
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.special._ufuncs import gammainc, gamma
from scipy.optimize import fminbound
import xarray as xr
from scipy.interpolate import interp1d
# -----------------------------
# 小波变换核心函数 - 先定义 wavebases，再定义 wavelet
# -----------------------------
def wave_bases(mother, k, scale, param):
    n = len(k)
    kplus = np.array(k > 0., dtype=float)
    if mother == 'MORLET':  # ----------------------------------- Morlet
        if param == -1:
            param = 6.
        k0 = np.copy(param)
        expnt = -(scale * k - k0) ** 2 / 2. * kplus
        norm = np.sqrt(scale * k[1]) * (np.pi ** (-0.25)) * np.sqrt(n)  # 总能量=N [Eqn(7)]
        daughter = norm * np.exp(expnt)
        daughter = daughter * kplus  # Heaviside step function
        fourier_factor = (4 * np.pi) / (k0 + np.sqrt(2 + k0 ** 2))  # Scale-->Fourier [Sec.3h]
        coi = fourier_factor / np.sqrt(2)  # Cone-of-influence [Sec.3g]
        dofmin = 2  # Degrees of freedom
    elif mother == 'PAUL':  # --------------------------------  Paul
        if param == -1:
            param = 4.
        m = param
        expnt = -scale * k * kplus
        norm = np.sqrt(scale * k[1]) * (2 ** m / np.sqrt(m * np.prod(np.arange(1, (2 * m))))) * np.sqrt(n)
        daughter = norm * ((scale * k) ** m) * np.exp(expnt) * kplus
        fourier_factor = 4 * np.pi / (2 * m + 1)
        coi = fourier_factor * np.sqrt(2)
        dofmin = 2
    elif mother == 'DOG':  # --------------------------------  DOG
        if param == -1:
            param = 2.
        m = param
        expnt = -(scale * k) ** 2 / 2.0
        norm = np.sqrt(scale * k[1] / gamma(m + 0.5)) * np.sqrt(n)
        daughter = -norm * (1j ** m) * ((scale * k) ** m) * np.exp(expnt)
        fourier_factor = 2 * np.pi * np.sqrt(2. / (2 * m + 1))
        coi = fourier_factor / np.sqrt(2)
        dofmin = 1
    else:
        print('Mother must be one of MORLET, PAUL, DOG')
        return None, None, None, None
    return daughter, fourier_factor, coi, dofmin
def wavelet(Y, dt, pad=0, dj=-1, s0=-1, J1=-1, mother=-1, param=-1, freq=None):
    n1 = len(Y)
    if s0 == -1:
        s0 = 2 * dt
    if dj == -1:
        dj = 1. / 4.
    if J1 == -1:
        J1 = np.fix((np.log(n1 * dt / s0) / np.log(2)) / dj)
    if mother == -1:
        mother = 'MORLET'
    # 构造待分析的时间序列，必要时补零
    x = Y - np.mean(Y)
    if pad == 1:
        base2 = np.fix(np.log(n1) / np.log(2) + 0.4999)  # 最近的2的幂
        x = np.concatenate((x, np.zeros((2 ** (base2 + 1) - n1).astype(np.int64))))
    n = len(x)
    # 构造用于变换的波数数组 [Eqn(5)]
    kplus = np.arange(1, int(n / 2) + 1)
    kplus = (kplus * 2 * np.pi / (n * dt))
    kminus = np.arange(1, int((n - 1) / 2) + 1)
    kminus = np.sort((-kminus * 2 * np.pi / (n * dt)))
    k = np.concatenate(([0.], kplus, kminus))
    # 计算FFT [Eqn(3)]
    f = np.fft.fft(x)
    # 构造尺度数组 & 空的周期 & 小波数组
    if mother.upper() == 'MORLET':
        if param == -1:
            param = 6.
        fourier_factor = 4 * np.pi / (param + np.sqrt(2 + param ** 2))
    elif mother.upper() == 'PAUL':
        if param == -1:
            param = 4.
        fourier_factor = 4 * np.pi / (2 * param + 1)
    elif mother.upper() == 'DOG':
        if param == -1:
            param = 2.
        fourier_factor = 2 * np.pi * np.sqrt(2. / (2 * param + 1))
    else:
        fourier_factor = np.nan
    if freq is None:
        j = np.arange(0, J1 + 1)
        scale = s0 * 2. ** (j * dj)
        freq = 1. / (fourier_factor * scale)
        period = 1. / freq
    else:
        scale = 1. / (fourier_factor * freq)
        period = 1. / freq
    wave = np.zeros(shape=(len(scale), n), dtype=complex)  # 定义小波数组
    # 循环所有尺度并计算变换
    for a1 in range(0, len(scale)):
        daughter, fourier_factor, coi, _ = wave_bases(mother, k, scale[a1], param)
        wave[a1, :] = np.fft.ifft(f * daughter)  # 小波变换 [Eqn(4)]
    # COI [Sec.3g]
    coi = coi * dt * np.concatenate((
        np.insert(np.arange((n1 + 1) / 2 - 1), [0], [1E-5]),
        np.insert(np.flipud(np.arange(0, n1 / 2 - 1)), [-1], [1E-5])))
    wave = wave[:, :n1]  # 去掉填充部分后返回
    return wave, period, scale, coi
def wave_signif(Y, dt, scale, sigtest=0, lag1=0.0, siglvl=0.95, dof=None, mother='MORLET', param=None, gws=None):
    n1 = len(np.atleast_1d(Y))
    J1 = len(scale) - 1
    dj = np.log2(scale[1] / scale[0])
    if n1 == 1:
        variance = Y
    else:
        variance = np.std(Y) ** 2
    # 获取适当参数 [见表(2)]
    if mother == 'MORLET':  # ---------------------------------- Morlet
        empir = ([2., -1, -1, -1])
        if param is None:
            param = 6.
            empir[1:] = ([0.776, 2.32, 0.60])
        k0 = param
        fourier_factor = (4 * np.pi) / (k0 + np.sqrt(2 + k0 ** 2))  # Scale-->Fourier [Sec.3h]
    elif mother == 'PAUL':
        empir = ([2, -1, -1, -1])
        if param is None:
            param = 4
            empir[1:] = ([1.132, 1.17, 1.5])
        m = param
        fourier_factor = (4 * np.pi) / (2 * m + 1)
    elif mother == 'DOG':  # -------------------------------------DOG
        empir = ([1., -1, -1, -1])
        if param is None:
            param = 2.
            empir[1:] = ([3.541, 1.43, 1.4])
        elif param == 6:  # --------------------------------------DOG
            empir[1:] = ([1.966, 1.37, 0.97])
        m = param
        fourier_factor = 2 * np.pi * np.sqrt(2. / (2 * m + 1))
    else:
        print('Mother must be one of MORLET, PAUL, DOG')
        return None
    period = scale * fourier_factor
    dofmin = empir[0]  # 无平滑时的自由度
    Cdelta = empir[1]  # 重构因子
    gamma_fac = empir[2]  # 时间去相关因子
    dj0 = empir[3]  # 尺度去相关因子
    freq = dt / period  # 归一化频率
    if gws is not None:  # 使用全局小波谱作为背景谱
        fft_theor = gws
    else:
        fft_theor = (1 - lag1 ** 2) / (1 - 2 * lag1 * np.cos(freq * 2 * np.pi) + lag1 ** 2)  # [Eqn(16)]
        fft_theor = variance * fft_theor  # 包含时间序列方差
    signif = fft_theor
    if dof is None:
        dof = dofmin
    if sigtest == 0:  # 无平滑，DOF=dofmin [Sec.4]
        dof = dofmin
        chisquare = chisquare_inv(siglvl, dof) / dof
        signif = fft_theor * chisquare  # [Eqn(18)]
    elif sigtest == 1:  # 时间平均显著性
        if len(np.atleast_1d(dof)) > 1:
            dof = dof[:J1]  # 只取前 J1 个值
        if len(np.atleast_1d(dof)) == 1:
            dof = np.full(J1, dof[0])  # 如果是标量，扩展为 J1 长度
        dof[dof < 1] = 1
        # [Eqn(23)]: dof = dofmin * sqrt(1 + (dof * dt / gamma_fac / scale[:J1]) ** 2)
        dof = dofmin * np.sqrt(1 + (dof * dt / gamma_fac / scale[:J1]) ** 2)
        dof[dof < dofmin] = dofmin  # 最小自由度为 dofmin
        for a1 in range(0, J1 + 1):
            if a1 < J1:  # 避免越界
                chisquare = chisquare_inv(siglvl, dof[a1]) / dof[a1]
                signif[a1] = fft_theor[a1] * chisquare
            else:
                signif[a1] = fft_theor[a1]  # 最后一个尺度不计算显著性（或设为背景）
    elif sigtest == 2:  # 尺度平均显著性
        if len(dof) != 2:
            print('ERROR: DOF must be set to [S1,S2], the range of scale-averages')
            return None
        if Cdelta == -1:
            print('ERROR: Cdelta & dj0 not defined for ' + mother + ' with param = ' + str(param))
            return None
        s1 = dof[0]
        s2 = dof[1]
        avg = np.logical_and(scale >= s1, scale < s2)  # S1 与 S2 之间的尺度
        navg = np.sum(np.array(avg, dtype=int))
        if navg == 0:
            print('ERROR: No valid scales between ' + str(s1) + ' and ' + str(s2))
            return None
        Savg = 1. / np.sum(1. / scale[avg])  # [Eqn(25)]
        Smid = np.exp((np.log(s1) + np.log(s2)) / 2.)  # 幂中点
        dof = (dofmin * navg * Savg / Smid) * np.sqrt(1 + (navg * dj / dj0) ** 2)  # [Eqn(28)]
        fft_theor = Savg * np.sum(fft_theor[avg] / scale[avg])  # [Eqn(27)]
        chisquare = chisquare_inv(siglvl, dof) / dof
        signif = (dj * dt / Cdelta / Savg) * fft_theor * chisquare  # [Eqn(26)]
    else:
        print('ERROR: sigtest must be either 0, 1, or 2')
        return None
    return signif
def chisquare_inv(P, V):
    if (1 - P) < 1E-4:
        print('P must be < 0.9999')
    if P > 0.95 and V > 2:  # 这是显而易见的
        X = 5.9915
        return X
    MINN = 0.01  # 希望这足够小
    MAXX = 1  # 实际上从10开始（见下面的while循环）
    X = 1
    TOLERANCE = 1E-4  # 这应该足够精确
    while (X + TOLERANCE) >= MAXX:  # 应该只需要循环一次
        MAXX = MAXX * 10.
    # 计算 X 值，归一化为 V
    X = fminbound(chisquare_solve, MINN, MAXX, args=(P, V), xtol=TOLERANCE)
    MINN = MAXX
    X = X * V  # 重新乘回 V 因子
    return X
def chisquare_solve(XGUESS, P, V):
    PGUESS = gammainc(V / 2, V * XGUESS / 2)  # 不完全伽马函数
    PDIFF = np.abs(PGUESS - P)  # 计算 P 的误差
    TOL = 1E-4
    if PGUESS >= 1 - TOL:  # 如果 P 非常接近 1（即猜测太差）
        PDIFF = XGUESS  # 则直接分配一个大数，如 XGUESS
    return PDIFF
# -----------------------------
# 主程序开始 - 从 NetCDF 读取数据
# -----------------------------
if __name__ == "__main__":
    # --- 设置路径 ---
    path = r"E:\lodging forecast\Data\HadISST_sst.nc"
    # --- 读取 NetCDF 数据 ---
    try:
        ds = xr.open_dataset(path)
        print("✅ 数据已加载：", path)
        print("📊 数据集信息：")
        print(ds)
    except FileNotFoundError:
        print(f"❌ 未找到文件：{path}")
        exit(1)
    # --- 提取 NINO3.4 区域：5°S–5°N, 170°W–120°W ---
    print("✅ 纬度坐标：", ds.latitude.values[:10], "...", ds.latitude.values[-10:])
    print("✅ 经度坐标：", ds.longitude.values[:10], "...", ds.longitude.values[-10:])
    # 方法 2：用 .where() + drop=True 提取区域
    mask_lat = (ds.latitude >= -5) & (ds.latitude <= 5)
    mask_lon = (ds.longitude >= -170) & (ds.longitude <= -120)  # ✅ NINO3.4 区域
    nino34_sst = ds['sst'].where(mask_lat & mask_lon, drop=True)
    # --- 计算空间平均（NINO3.4 指数）---
    nino34_index = nino34_sst.mean(dim=['latitude', 'longitude'])
    # --- 检查是否仍有 NaN ---
    print("✅ NINO3.4 区域平均后数据统计：")  # ✅ 更新打印信息
    print("   均值：", nino34_index.mean().values)
    print("   标准差：", nino34_index.std().values)
    print("   NaN 数量：", np.sum(np.isnan(nino34_index.values)))
    # --- 处理 NaN：用 scipy 插值 ---
    # 将时间轴转换为浮点数（年份）
    time_float = nino34_index.time.values.astype('datetime64[M]').astype(int) / 12 + 1970 + 0.5
    sst_vals = nino34_index.values
    mask = ~np.isnan(sst_vals)
    if np.sum(mask) < 2:
        print("❌ 数据全为 NaN，无法插值")
        exit(1)
    # 使用数值型时间轴进行插值
    f = interp1d(time_float[mask], sst_vals[mask], kind='linear', fill_value="extrapolate")
    sst_interp = f(time_float)  # 插值回原始时间点
    # 重新赋值给 nino34_index
    nino34_index = nino34_index.copy()
    nino34_index.values = sst_interp
    # --- 转换为 numpy 数组 ---
    sst = nino34_index.values  # (1868,)
    time_coord = nino34_index.time.values  # datetime64[ns]
    # --- 将 time_coord 转换为浮点年份（用于筛选）---
    time = time_coord.astype('datetime64[M]').astype(int) / 12 + 1970 + 0.5
    # --- 筛选 1979–2024 年数据 ---
    start_year = 1979
    end_year = 2024
    mask = (time >= start_year) & (time <= end_year)
    sst = sst[mask]
    time = time[mask]
    n = len(sst)
    print(f"✅ 筛选后数据长度：{n}（原长度：1868）")
    # --- 数据预处理 ---
    sst = sst - np.mean(sst)
    variance = np.std(sst, ddof=1) ** 2
    print("✅ variance = ", variance)
    # --- 参数设置 ---
    dt = 1.0 / 12.0  # 月数据 → dt = 1/12 年
    xlim = [1979, 2024]  # 绘图范围
    pad = 1      # 补零
    dj = 0.25    # 尺度分辨率
    s0 = 2 * dt  # 最小尺度 = 2个月
    j1 = 7 / dj  # 最大尺度指数 → 最大尺度 = 2 * 2^7 * dt = 256 * dt = ~21.3年
    lag1 = 0.72  # 红噪声自相关
    mother = 'MORLET'
    print("✅ lag1 = ", lag1)
    # --- 小波变换 ---
    wave, period, scale, coi = wavelet(sst, dt, pad, dj, s0, j1, mother)
    power = np.abs(wave) ** 2  # 功率谱
    # --- 全局小波谱 ---
    global_ws = np.sum(power, axis=1) / n
    # --- 显著性检验 ---
    signif = wave_signif(variance, dt=dt, sigtest=0, scale=scale, lag1=lag1, mother=mother)
    sig95 = signif[:, np.newaxis] * np.ones(n)[np.newaxis, :]  # 扩展为 (J+1)×N
    sig95 = power / sig95  # 功率 / 显著性阈值，>1 为显著
    # --- 全局谱显著性 ---
    dof_global = np.full(len(scale), 2)  # 使用 Morlet 的 dofmin=2
    global_signif = wave_signif(variance, dt=dt, scale=scale, sigtest=1, lag1=lag1, dof=dof_global, mother=mother)
    # --- 2-8年尺度平均 ---
    avg = np.logical_and(scale >= 2, scale < 8)
    Cdelta = 0.776  # Morlet 小波重构因子
    scale_avg = power / scale[:, np.newaxis]  # Eqn(24)
    scale_avg = np.sum(scale_avg[avg, :], axis=0) * dj * dt / Cdelta  # Eqn(24)
    # 尺度平均显著性
    scaleavg_signif = wave_signif(variance, dt=dt, scale=scale, sigtest=2, lag1=lag1, dof=[2, 7.9], mother=mother)
    # --- 绘图 ---
    fig = plt.figure(figsize=(14, 18))  # 调整总尺寸，使子图比例匹配原版
    gs = GridSpec(5, 3, hspace=0.4, wspace=0.3,
                  width_ratios=[2.57, 0.5, 0.86],  # 主图列:colorbar列:图例列
                  height_ratios=[1, 1, 1, 1, 1])  # 所有行等高
    plt.subplots_adjust(left=0.08, bottom=0.06, right=0.92, top=0.94, wspace=0.3, hspace=0.4)

    # 图 a) 原始时间序列 + ENSO 相位标注
    ax1 = plt.subplot(gs[0, 0])
    ax1.plot(time, sst, 'k', linewidth=1, label='NINO3.4 SST')
    threshold = 0.5
    el_nino = sst > threshold
    la_nina = sst < -threshold
    ax1.fill_between(time, sst, where=el_nino, color='red', alpha=0.2, label='El Niño')
    ax1.fill_between(time, sst, where=la_nina, color='blue', alpha=0.2, label='La Niña')
    ax1.set_xlim([1979, 2024])
    ax1.set_xlabel('Time (year)', fontsize=12)
    ax1.set_ylabel('NINO3.4 SST (°C)', fontsize=12)
    ax1.set_title('a) NINO3.4 Sea Surface Temperature (monthly)', fontsize=14, fontweight='bold')

    # 图 a) 图例外置到右侧图例列
    leg_ax1 = fig.add_axes([0.75, 0.82, 0.15, 0.08])
    leg_ax1.axis('off')
    handles1, labels1 = ax1.get_legend_handles_labels()
    leg1 = leg_ax1.legend(handles1, labels1, loc='center', fontsize=10, framealpha=0.8, ncol=1)

    # 图 b) 小波功率谱 + ENSO 事件标注 + 显著性 + COI
    ax2 = plt.subplot(gs[1, 0])
    from matplotlib.colors import LogNorm

    vmin = 0.1
    vmax = 5.0
    CS = ax2.contourf(time, period, power, levels=np.logspace(np.log10(vmin), np.log10(vmax), 13),
                      cmap='Spectral', norm=LogNorm(vmin=vmin, vmax=vmax), extend='both')
    ax2.contour(time, period, sig95, [-99, 1], colors='k', linewidths=1, linestyles='solid')
    ax2.plot(time, coi[:-1], 'k', linewidth=1, label='Cone of Influence')

    enso_events = {'1982-83': 1982.5, '1997-98': 1997.5, '2015-16': 2015.5}
    for event, year in enso_events.items():
        ax2.axvline(x=year, color='red', linestyle='--', linewidth=1.5, label=event if event == '1982-83' else "")

    ax2.set_xlabel('Time (year)', fontsize=12)
    ax2.set_ylabel('Period (years)', fontsize=12)
    ax2.set_title('b) Wavelet Power Spectrum (log-scaled)', fontsize=14, fontweight='bold')
    ax2.set_xlim([1979, 2024])
    ax2.set_yscale('log', base=2)
    ax2.set_ylim([np.min(period), np.max(period)])
    ax2.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax2.tick_params(axis='y', which='major', labelsize=10)
    ax2.invert_yaxis()

    # 为图 b) colorbar 分配右侧空间（第1列右侧）
    divider = make_axes_locatable(ax2)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    cbar = plt.colorbar(CS, cax=cax, orientation='vertical', label='Power (°C²)')
    cbar.set_ticks(np.logspace(np.log10(vmin), np.log10(vmax), 7))
    cbar.set_ticklabels([f'{x:.2f}' for x in np.logspace(np.log10(vmin), np.log10(vmax), 7)])

    # 图 b) 图例放在右侧图例列
    leg_ax2 = fig.add_axes([0.75, 0.65, 0.15, 0.08])
    leg_ax2.axis('off')
    handles2, labels2 = ax2.get_legend_handles_labels()
    leg2 = leg_ax2.legend(handles2, labels2, loc='center', fontsize=9, framealpha=0.8, ncol=1)

    # 图 c) 全局小波谱 + 红噪声谱 + 显著性
    ax3 = plt.subplot(gs[2, 0])
    ax3.plot(global_ws, period, 'k', linewidth=2, label='Global Wavelet Spectrum')
    ax3.plot(global_signif, period, 'k--', linewidth=1.5, label='95% Significance')
    freq = dt / period
    fft_theor = (1 - lag1 ** 2) / (1 - 2 * lag1 * np.cos(freq * 2 * np.pi) + lag1 ** 2)
    fft_theor = variance * fft_theor
    ax3.plot(fft_theor, period, 'gray', linestyle='--', linewidth=1.5, label='Red Noise')
    ax3.set_xlabel('Power (°C²)', fontsize=12)
    ax3.set_title('c) Global Wavelet Spectrum', fontsize=14, fontweight='bold')
    ax3.set_xlim([0, 1.25 * np.max(global_ws)])
    ax3.set_yscale('log', base=2)
    ax3.set_ylim([np.min(period), np.max(period)])
    ax3.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax3.invert_yaxis()

    # 图 c) 图例放在右侧图例列
    leg_ax3 = fig.add_axes([0.75, 0.50, 0.15, 0.08])
    leg_ax3.axis('off')
    handles3, labels3 = ax3.get_legend_handles_labels()
    leg3 = leg_ax3.legend(handles3, labels3, loc='center', fontsize=9, framealpha=0.8, ncol=1)

    # 图 d) 2-8年尺度平均 + 平滑曲线 + 显著性
    ax4 = plt.subplot(gs[3, 0])
    window = 36
    scale_avg_smooth = np.convolve(scale_avg, np.ones(window) / window, mode='valid')
    time_smooth = time[window // 2:-window // 2 + 1] if window % 2 == 0 else time[window // 2:-window // 2]
    ax4.plot(time_smooth, scale_avg_smooth, 'r-', linewidth=2, label='3-yr Smoothed')
    ax4.plot(time, scale_avg, 'k', linewidth=1, alpha=0.5, label='Raw')
    ax4.axhline(y=scaleavg_signif, color='k', linestyle='--', linewidth=1, label='95% Signif')
    ax4.set_xlim([1979, 2024])
    ax4.set_xlabel('Time (year)', fontsize=12)
    ax4.set_ylabel('Avg variance (°C²)', fontsize=12)
    ax4.set_title('d) 2-8 yr Scale-average Time Series', fontsize=14, fontweight='bold')

    # 图 d) 图例放在右侧图例列
    leg_ax4 = fig.add_axes([0.75, 0.35, 0.15, 0.08])
    leg_ax4.axis('off')
    handles4, labels4 = ax4.get_legend_handles_labels()
    leg4 = leg_ax4.legend(handles4, labels4, loc='center', fontsize=9, framealpha=0.8, ncol=1)

    # 图 e) 小波相位图（可选）
    ax5 = plt.subplot(gs[4, 0])
    phase = np.angle(wave)
    CS_phase = ax5.contourf(time, period, phase, levels=np.linspace(-np.pi, np.pi, 13),
                            cmap='twilight', extend='both')
    ax5.contour(time, period, sig95, [-99, 1], colors='k', linewidths=1)
    ax5.plot(time, coi[:-1], 'k', linewidth=1)
    ax5.set_xlabel('Time (year)', fontsize=12)
    ax5.set_ylabel('Period (years)', fontsize=12)
    ax5.set_title('e) Wavelet Phase (radians)', fontsize=14, fontweight='bold')
    ax5.set_xlim([1979, 2024])
    ax5.set_yscale('log', base=2)
    ax5.set_ylim([np.min(period), np.max(period)])
    ax5.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax5.invert_yaxis()

    # 为图 e) colorbar 分配右侧空间
    divider_phase = make_axes_locatable(ax5)
    cax_phase = divider_phase.append_axes("right", size="5%", pad=0.1)
    cbar_phase = plt.colorbar(CS_phase, cax=cax_phase, orientation='vertical', label='Phase (rad)')
    cbar_phase.set_ticks(np.linspace(-np.pi, np.pi, 5))
    cbar_phase.set_ticklabels(['-π', '-π/2', '0', 'π/2', 'π'])

    # 图 e) 图例放在右侧图例列
    leg_ax5 = fig.add_axes([0.75, 0.20, 0.15, 0.08])
    leg_ax5.axis('off')
    handles5, labels5 = ax5.get_legend_handles_labels()
    leg5 = leg_ax5.legend(handles5, labels5, loc='center', fontsize=9, framealpha=0.8, ncol=1)

    # --- 设置全局字体和标题 ---
    plt.suptitle('Wavelet Analysis of NINO3.4 SST (1979–2024)', fontsize=16, fontweight='bold', y=0.97)
    plt.figtext(0.5, 0.01, 'Data Source: HadISST | Wavelet: Morlet (k₀=6) | Lag1=0.72',
                ha='center', fontsize=10, style='italic')

    # --- 保存图像 ---
    plt.savefig('nino34_wavelet_analysis_1979_2024_enhanced_clean.png',
                dpi=600,
                bbox_inches='tight',
                facecolor='white',
                edgecolor='none')
    plt.show()