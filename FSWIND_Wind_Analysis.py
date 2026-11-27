import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import welch
import warnings
from statsmodels.tsa.stattools import acf
warnings.filterwarnings("ignore")
# ======================== # 1. 配置参数（中文注释，便于你阅读） # ========================
DATA_DIR = "E:/lodging forecast/Data/WindData"  # 你的CSV文件夹路径
OUTPUT_DIR = "E:/lodging forecast/FSwind/Figures_Paper"  # 输出图片文件夹
os.makedirs(OUTPUT_DIR, exist_ok=True)
# 风谱类型（英文，用于绘图）
SPECTRA = ["Davenport", "Harris", "Simiu", "Panofsky", "Lumley-Panofsky"]
GROUPS = list(range(1, 7))  # 6个穗重组
WIND_LEVELS = [str(i) for i in range(1, 13)]  # 1~12级风
POINTS = list(range(1, 6))  # 5个点位（节位1~5）
# 🌾 每组独立高度（单位：米）—— 你提供的真实数据！
GROUP_HEIGHTS = {
    1: [0.028, 0.089775, 0.18055, 0.33623, 0.604685],
    2: [0.0381, 0.1173, 0.2089, 0.3392, 0.547],
    3: [0.0179, 0.07125, 0.15055, 0.26545, 0.44995],
    4: [0.02619, 0.08488, 0.15363, 0.25882, 0.449575],
    5: [0.016, 0.063665, 0.140745, 0.26991, 0.501245],
    6: [0.028295, 0.10171, 0.2053, 0.342035, 0.564655]
}
# 时间间隔（用于PSD计算）
DT = 0.05  # 你设置的0.05s
FS = 1 / DT  # 采样频率 = 20 Hz
# ======================== # 2. 自动扫描文件，构建嵌套数据字典 # ========================
data_dict = {}
def safe_load_csv(filepath):
    """安全加载 CSV 文件，自动尝试多种编码"""
    encodings = ['utf-8-sig', 'gbk', 'gb2312', 'utf-8', 'latin1']
    for enc in encodings:
        try:
            df = pd.read_csv(filepath, encoding=enc)
            if len(df.columns) >= 4:
                print(f"✅ 使用编码 {enc} 成功加载: {filepath}")
                return df
        except Exception:
            continue
    print(f"❌ 所有编码尝试失败: {filepath}")
    return None
for g in GROUPS:
    data_dict[g] = {}
    for wl in WIND_LEVELS:
        data_dict[g][wl] = {}
        for spec in SPECTRA:
            data_dict[g][wl][spec] = {}
            for p in POINTS:
                filename = f"Group_{g}_{wl}_{spec}_Point_{p}.csv"
                filepath = os.path.join(DATA_DIR, filename)
                if os.path.exists(filepath):
                    try:
                        df = safe_load_csv(filepath)
                        if df is None:
                            print(f"❌ 无法加载: {filename}")
                            continue
                        df.columns = ['Time', 'FluctuatingWind', 'TotalWind', 'WindForce']
                        df['WindForce'] = pd.to_numeric(df['WindForce'], errors='coerce')
                        df['FluctuatingWind'] = pd.to_numeric(df['FluctuatingWind'], errors='coerce')
                        df['TotalWind'] = pd.to_numeric(df['TotalWind'], errors='coerce')
                        df['Time'] = pd.to_numeric(df['Time'], errors='coerce')
                        data_dict[g][wl][spec][p] = df
                        print(f"✅ 加载: {filename}")
                    except Exception as e:
                        print(f"❌ 读取失败: {filename} — {e}")
                else:
                    print(f"⚠️ 未找到: {filename} — 跳过")
# ======================== # 3. 全局统计：构建所有点位的统计矩阵 # ========================
stats_list = []
for g in GROUPS:
    for wl in WIND_LEVELS:
        for spec in SPECTRA:
            for p in POINTS:
                if spec in data_dict[g][wl] and p in data_dict[g][wl][spec]:
                    df = data_dict[g][wl][spec][p]
                    if df['WindForce'].isnull().all():
                        print(f"⚠️ 所有风力值为 NaN: Group_{g}_{wl}_{spec}_Point_{p}")
                        continue
                    mean_f = np.mean(df['WindForce'])
                    std_f = np.std(df['WindForce'])
                    max_f = np.max(df['WindForce'])
                    cv = std_f / mean_f if mean_f != 0 else 0
                    height = GROUP_HEIGHTS[g][p - 1]
                    stats_list.append({
                        'Group': g,
                        'WindLevel': wl,
                        'Spectrum': spec,
                        'Point': p,
                        'Height': height,
                        'MeanForce_N': mean_f,
                        'StdForce_N': std_f,
                        'MaxForce_N': max_f,
                        'CV': cv
                    })
df_stats = pd.DataFrame(stats_list)
print(f"✅ 全局统计矩阵构建完成，共 {len(df_stats)} 个点位（总可能1800，实际存在{len(df_stats)}）")
def plot_final_composite_figure(group=6, wind_level="12", spectrum="Simiu", point=3, output_path=None):
    """绘制最终1张9子图大图（Figure 1）"""
    if spectrum not in data_dict[group][wind_level] or point not in data_dict[group][wind_level][spectrum]:
        print(f"❌ 数据不存在: Group{group}_{wind_level}_{spectrum}_Point{point}")
        return
    df = data_dict[group][wind_level][spectrum][point]
    wind_force = df['WindForce'].dropna().values
    # 设置全局样式
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 12,
        'axes.linewidth': 1.2,
        'axes.edgecolor': 'black',
        'axes.facecolor': 'white',
        'grid.alpha': 0.2,
        'legend.frameon': False,
        'legend.fontsize': 10,
        'figure.figsize': (18, 15)
    })
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    plt.subplots_adjust(wspace=0.35, hspace=0.35)
    # ——————————————————————————————————————————————————————————————————————————
    # (a) 风速与风力时程（双Y轴）
    # ——————————————————————————————————————————————————————————————————————————
    ax1 = axes[0, 0]
    ax1.plot(df['Time'], df['TotalWind'], color='#1f77b4', label=r'$V_{total}$ (m/s)', linewidth=1.5)
    ax2 = ax1.twinx()
    ax2.plot(df['Time'], df['WindForce'], color='#2ca02c', label=r'$F_{wind}$ (N)', linewidth=1.5)
    ax1.set_xlabel(r'Time (s)', fontsize=14, color='black')
    ax1.set_ylabel(r'$V_{total}$ (m/s)', color='black', fontsize=14)
    ax2.set_ylabel(r'$F_{wind}$ (N)', color='black', fontsize=14)
    ax1.tick_params(axis='y', colors='black')
    ax2.tick_params(axis='y', colors='black')
    ax1.set_title(r'(a) Time Series', fontsize=16, fontweight='bold')
    # ax1.legend(loc='upper left', fontsize=12)  # ❌ 注释掉：图例统一放右下角
    # ax2.legend(loc='upper right', fontsize=12) # ❌ 注释掉
    ax1.grid(True, alpha=0.2)
    # ——————————————————————————————————————————————————————————————————————————
    # (b) 风力PDF + CDF（双Y轴）
    # ——————————————————————————————————————————————————————————————————————————
    ax3 = axes[0, 1]
    ax3_left = ax3
    sns.kdeplot(wind_force, ax=ax3_left, color='#2ca02c', label=r'PDF', fill=True, alpha=0.4, linewidth=2)
    ax3_left.hist(wind_force, bins=50, density=True, alpha=0.3, color='gray', edgecolor='black', linewidth=1)
    ax3_left.set_xlabel(r'$F_{wind}$ (N)', fontsize=14, color='black')
    ax3_left.set_ylabel(r'PDF (Density)', color='black', fontsize=14)
    ax3_left.tick_params(axis='y', colors='black')
    ax3_left.set_title(r'(b) PDF & CDF (Dual Y-Axis)', fontsize=16, fontweight='bold')
    ax3_left.grid(True, alpha=0.2, axis='y')
    ax3_right = ax3.twinx()
    sorted_data = np.sort(wind_force)
    cdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
    ax3_right.plot(sorted_data, cdf, color='#d62728', label=r'CDF', linewidth=1.5)
    ax3_right.set_ylabel(r'CDF (Probability)', color='black', fontsize=14)
    ax3_right.tick_params(axis='y', colors='black')
    ax3_right.set_ylim(0, 1.05)
    ax3_right.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax3_right.grid(False)
    # lines1, labels1 = ax3_left.get_legend_handles_labels()
    # lines2, labels2 = ax3_right.get_legend_handles_labels()
    # ax3.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=12)  # ❌ 注释掉
    # ——————————————————————————————————————————————————————————————————————————
    # (c) 自相关函数（ACF）
    # ——————————————————————————————————————————————————————————————————————————
    ax4 = axes[0, 2]
    acf_vals = acf(wind_force, nlags=100, fft=True)
    lags = np.arange(len(acf_vals))
    ax4.stem(lags, acf_vals, basefmt=" ", linefmt='#1f77b4', markerfmt='bo')
    ax4.axhline(y=0, color='k', linestyle='--', alpha=0.5, linewidth=1)
    ax4.axhline(y=1.96/np.sqrt(len(wind_force)), color='#d62728', linestyle='--', label=r'95\% CI', linewidth=1)
    ax4.axhline(y=-1.96/np.sqrt(len(wind_force)), color='#d62728', linestyle='--', linewidth=1)
    ax4.set_xlabel(r'Lag (samples)', fontsize=14)
    ax4.set_ylabel(r'Autocorrelation', fontsize=14)
    ax4.set_title(r'(c) Autocorrelation', fontsize=16, fontweight='bold')
    # ax4.legend(loc='upper right', fontsize=12)  # ❌ 注释掉
    ax4.grid(True, alpha=0.2)
    # ——————————————————————————————————————————————————————————————————————————
    # (d) 5种风谱平均PSD对比
    # ——————————————————————————————————————————————————————————————————————————
    ax5 = axes[1, 0]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    for i, spec in enumerate(SPECTRA):
        psd_list = []
        for g in GROUPS:
            for p in POINTS:
                if spec in data_dict[g]["12"] and p in data_dict[g]["12"][spec]:
                    df_p = data_dict[g]["12"][spec][p]
                    f, psd = welch(df_p['WindForce'], fs=FS, nperseg=1024, scaling='density')
                    mask = (f >= 0) & (f <= 5)
                    psd_list.append(psd[mask])
        if psd_list:
            avg_psd = np.mean(psd_list, axis=0)
            ax5.loglog(f[mask], avg_psd, label=spec, linewidth=2, color=colors[i])
    ax5.set_xlabel(r'Frequency (Hz)', fontsize=14)
    ax5.set_ylabel(r'PSD (N²/Hz)', fontsize=14)
    ax5.set_title(r'(d) Averaged PSD Comparison', fontsize=16, fontweight='bold')
    # ax5.legend(loc='upper right', fontsize=12)  # ❌ 注释掉
    ax5.grid(True, which="both", ls="--", alpha=0.2)
    # ——————————————————————————————————————————————————————————————————————————
    # (e) 5个高度点位的风力时程（叠加）
    # ——————————————————————————————————————————————————————————————————————————
    ax6 = axes[1, 1]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    for i, p in enumerate(POINTS):
        if spectrum in data_dict[group][wind_level] and p in data_dict[group][wind_level][spectrum]:
            df_p = data_dict[group][wind_level][spectrum][p]
            height = GROUP_HEIGHTS[group][p-1]
            ax6.plot(df_p['Time'], df_p['WindForce'], label=f'Height={height:.3f}m (Node{p})', linewidth=1.5, color=colors[i])
    ax6.set_xlabel(r'Time (s)', fontsize=14)
    ax6.set_ylabel(r'$F_{wind}$ (N)', fontsize=14)
    ax6.set_title(r'(e) Wind Force Across Heights', fontsize=16, fontweight='bold')
    # ax6.legend(loc='upper right', fontsize=12)  # ❌ 注释掉
    ax6.grid(True, alpha=0.2)
    # ——————————————————————————————————————————————————————————————————————————
    # (f) 5个高度点位的风力统计量 → 单Y轴柱线图
    # ——————————————————————————————————————————————————————————————————————————
    ax7 = axes[1, 2]
    stats = []
    for p in POINTS:
        if spectrum in data_dict[group][wind_level] and p in data_dict[group][wind_level][spectrum]:
            df_p = data_dict[group][wind_level][spectrum][p]
            height = GROUP_HEIGHTS[group][p - 1]
            mean_f = np.mean(df_p['WindForce'])
            std_f = np.std(df_p['WindForce'])
            max_f = np.max(df_p['WindForce'])
            stats.append({
                'Height': height,
                'Point': p,
                'Mean': mean_f,
                'Std': std_f,
                'Max': max_f
            })
    df_stats_local = pd.DataFrame(stats)
    bar_width = 0.25
    positions = np.arange(len(df_stats_local))
    ax7.bar(positions - bar_width, df_stats_local['Mean'], width=bar_width, color='#1f77b4', edgecolor='black',
            label=r'Mean (Bar)', alpha=0.8)
    ax7.bar(positions, df_stats_local['Std'], width=bar_width, color='#ff7f0e', edgecolor='black', label=r'Std (Bar)',
            alpha=0.8)
    ax7.bar(positions + bar_width, df_stats_local['Max'], width=bar_width, color='#d62728', edgecolor='black',
            label=r'Max (Bar)', alpha=0.8)
    ax7.plot(positions, df_stats_local['Mean'], color='#1f77b4', marker='o', linewidth=2, label=r'Mean (Line)',
             markersize=6, linestyle='-')
    ax7.plot(positions, df_stats_local['Std'], color='#ff7f0e', marker='s', linewidth=2, label=r'Std (Line)',
             markersize=6, linestyle='--')
    ax7.plot(positions, df_stats_local['Max'], color='#d62728', marker='^', linewidth=2, label=r'Max (Line)',
             markersize=6, linestyle='-.')
    ax7.set_xlabel(r'Node Position', fontsize=14)
    ax7.set_ylabel(r'$F_{wind}$ (N)', fontsize=14)
    ax7.set_title(r'(f) Wind Force Stats', fontsize=16, fontweight='bold')
    ax7.set_xticks(positions)
    ax7.set_xticklabels(df_stats_local['Point'])
    ax7.grid(True, alpha=0.2, axis='y')
    # ax7.legend(loc='upper right', fontsize=10)  # ❌ 注释掉
    # ——————————————————————————————————————————————————————————————————————————
    # (g) 6个穗重组的平均风力箱线图 + 空心圆圈抖动点 → 原 (h) 移到 [2,0]
    # ——————————————————————————————————————————————————————————————————————————
    ax8 = axes[2, 0]  # 原 ax9，现在是 [2,0]
    df_filtered = df_stats[df_stats['Spectrum'] == spectrum]
    sns.boxplot(data=df_filtered, x='Group', y='MeanForce_N', palette='Set1', ax=ax8, linewidth=1.5)
    sns.stripplot(data=df_filtered, x='Group', y='MeanForce_N',
                  marker='o', facecolor='none', edgecolor='black',
                  alpha=0.7, jitter=True, size=6, linewidth=1.5, ax=ax8)
    ax8.set_xlabel(r'Group (Spike Weight)', fontsize=14)
    ax8.set_ylabel(r'Mean $F_{wind}$ (N)', fontsize=14)
    ax8.set_title(r'(h) Group Comparison', fontsize=16, fontweight='bold')
    ax8.grid(True, alpha=0.2)
    # ——————————————————————————————————————————————————————————————————————————
    # (h) 组×节位风险热力图（最大风力）→ 原 (i) 移到 [2,1]
    # ——————————————————————————————————————————————————————————————————————————
    ax9 = axes[2, 1]  # 原 ax10，现在是 [2,1]
    df_max = df_stats.groupby(['Group', 'Point'])['MaxForce_N'].max().reset_index()
    pivot = df_max.pivot(index='Group', columns='Point', values='MaxForce_N')
    sns.heatmap(pivot,
                annot=True,
                fmt=".2f",
                cmap="Reds",
                cbar_kws={'label': r'Max $F_{wind}$ (N)'},
                ax=ax9,
                linewidths=0.5,
                linecolor='white')
    ax9.set_xlabel(r'Node Position (1~5)', fontsize=14)
    ax9.set_ylabel(r'Group', fontsize=14)
    ax9.set_title(r'(i) Risk Map: Max Wind Force', fontsize=16, fontweight='bold')
    ax9.add_patch(plt.Rectangle((2, 5), 1, 1, fill=False, edgecolor='yellow', lw=3, linestyle='--'))
    ax9.text(2.5, 5.5, 'High Risk', color='yellow', fontsize=12, fontweight='bold', ha='center', va='center')
    # ——————————————————————————————————————————————————————————————————————————
    # 🆕 新增：全局图例区 → 按子图分组展示图例
    # ——————————————————————————————————————————————————————————————————————————
    ax10 = axes[2, 2]  # 原 (g) 位置，现在放图例
    ax10.axis('off')  # 隐藏坐标轴
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    # 所有图例项 + 分组标题
    legend_items = []
    # (a) Time Series
    legend_items.append((None, '(a) Time Series'))
    legend_items.append((Line2D([0], [0], color='#1f77b4', lw=2), r'$V_{total}$ (m/s)'))
    legend_items.append((Line2D([0], [0], color='#2ca02c', lw=2), r'$F_{wind}$ (N)'))
    # (b) PDF & CDF
    legend_items.append((None, '(b) PDF & CDF'))
    legend_items.append((Patch(facecolor='#2ca02c', edgecolor='black'), r'PDF'))
    legend_items.append((Line2D([0], [0], color='#d62728', lw=2), r'CDF'))
    # (c) ACF
    legend_items.append((None, '(c) Autocorrelation'))
    legend_items.append((Line2D([0], [0], color='#1f77b4', lw=2, marker='o'), 'ACF'))
    legend_items.append((Line2D([0], [0], color='#d62728', lw=2, linestyle='--'), '95% CI'))
    # (d) PSD Comparison
    legend_items.append((None, '(d) PSD Comparison'))
    for i, spec in enumerate(SPECTRA):
        legend_items.append((Line2D([0], [0], color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'][i], lw=2), spec))
    # (e) Heights
    legend_items.append((None, '(e) Heights (Node 1~5)'))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    for i, p in enumerate(POINTS):
        legend_items.append((Line2D([0], [0], color=colors[i], lw=2), f'Node {p}'))
    # (f) Stats
    legend_items.append((None, '(f) Stats (Mean/Std/Max)'))
    legend_items.append((Patch(facecolor='#1f77b4', edgecolor='black'), r'Mean (Bar)'))
    legend_items.append((Patch(facecolor='#ff7f0e', edgecolor='black'), r'Std (Bar)'))
    legend_items.append((Patch(facecolor='#d62728', edgecolor='black'), r'Max (Bar)'))
    legend_items.append((Line2D([0], [0], color='#1f77b4', marker='o', lw=2), 'Mean (Line)'))
    legend_items.append((Line2D([0], [0], color='#ff7f0e', marker='s', lw=2), 'Std (Line)'))
    legend_items.append((Line2D([0], [0], color='#d62728', marker='^', lw=2), 'Max (Line)'))
    # (g) Group Comparison
    legend_items.append((None, '(g) Group Comparison'))
    legend_items.append((Patch(facecolor='none', edgecolor='black'), 'Jitter Points'))
    legend_items.append((Patch(facecolor='lightblue', edgecolor='black'), 'Boxplot'))
    # (h) Risk Map
    legend_items.append((None, '(h) Risk Map'))
    legend_items.append((Patch(facecolor='red', edgecolor='black'), 'High Risk'))
    legend_items.append((Patch(facecolor='white', edgecolor='yellow', linewidth=3), 'Highlight Box'))
    # 绘制图例
    handles = []
    labels = []
    for handle, label in legend_items:
        if handle is not None:
            handles.append(handle)
            labels.append(label)
    ax10.legend(handles, labels, loc='center', fontsize=10, ncol=2, frameon=False)
    ax10.set_title(r'(Legend) All Subplots', fontsize=16, fontweight='bold')
    # 设置全局标题
    plt.suptitle(r'Figure 1: Comprehensive Wind Response at Group{}, Node{}, {} Spectrum'.format(group, point, spectrum), fontsize=20, fontweight='bold', y=0.98)
    # 保存图片
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
# ——————————————————————————————————————————————————————————————————————————
# 5. 执行最终图
# ——————————————————————————————————————————————————————————————————————————
print("🚀 正在生成最终1张9子图大图...")
plot_final_composite_figure(group=6, wind_level="12", spectrum="Simiu", point=3,
                            output_path=os.path.join(OUTPUT_DIR, "Final_Figure_Optimized.png"))
print("✅ 最终图已生成，保存在 ./Figures_Paper 文件夹中！")