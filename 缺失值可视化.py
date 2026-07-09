import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap

# 1. 读取数据并统计缺失值
file_path = "结构化建模（滚动20日）.xlsx"
df = pd.read_excel(file_path)

total_rows = len(df)
missing_counts = df.isnull().sum()
missing_pct = (missing_counts / total_rows) * 100

# 建立缺失值统计 DataFrame
missing_df = pd.DataFrame({
    'column': missing_counts.index,
    'count': missing_counts.values,
    'percentage': missing_pct.values
})

# 按照缺失百分比由小到大排序（barh 绘图时，从下往上画，大值会在顶部，符合图一范式）
missing_df = missing_df.sort_values(by='percentage', ascending=True)

# 2. 精确提取图二的 10 种配色 (RGB 值归一化到 0-1)
rgb_colors = [
    (8/255,  29/255,  89/255),   # 深蓝 (对应近 0% 缺失)
    (33/255,  49/255,  140/255),
    (34/255,  84/255,  163/255),
    (30/255,  128/255, 184/255),
    (48/255,  165/255, 194/255),
    (91/255,  191/255, 192/255),
    (149/255, 213/255, 184/255),
    (205/255, 235/255, 179/255),
    (238/255, 248/255, 180/255),
    (254/255, 254/255, 215/255)   # 浅黄 (对应近 100% 缺失)
]

# 创建自定义渐变色板
custom_cmap = LinearSegmentedColormap.from_list('image2_gradient', rgb_colors, N=256)

# 3. 设置中文字体（避免中文乱码）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 4. 绘制画布
fig, ax = plt.subplots(figsize=(12, 10))

# 颜色映射归一化：严格参照图一，从 0% 到 100%
# 【提示】如果想让当前缺失率较低的数据也展现明显颜色渐变，可将 vmax 设置为 missing_df['percentage'].max()
norm = mcolors.Normalize(vmin=0, vmax=100)
bar_colors = [custom_cmap(norm(p)) for p in missing_df['percentage']]

# 绘制水平条形图
bars = ax.barh(missing_df['column'], missing_df['count'], color=bar_colors, edgecolor='gray', height=0.6)

# 5. 在条形图右侧添加百分比标签
max_count = missing_df['count'].max() if missing_df['count'].max() > 0 else 100
for bar, pct in zip(bars, missing_df['percentage']):
    width = bar.get_width()
    # 动态留出标签空隙
    ax.text(width + max_count * 0.01, bar.get_y() + bar.get_height()/2,
            f'{pct:.1f}%',
            va='center', ha='left', fontsize=9, color='black')

# 6. 设置标题与轴标签（严格遵循图一文案）
ax.set_title('数据缺失情况综合分析\n颜色深度表示缺失百分比', fontsize=14, pad=15)
ax.set_xlabel('缺失数量（条形长度）/ 缺失百分比（颜色深度）', fontsize=12, labelpad=10)

# 调整 X 轴边距，防止右侧百分比文字被遮挡
ax.set_xlim(0, max_count * 1.08)

# 7. 在底部添加独立的缺失百分比颜色条
sm = plt.cm.ScalarMappable(cmap=custom_cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, orientation='horizontal', pad=0.12, aspect=40, shrink=0.8)
cbar.set_label('缺失百分比梯度', fontsize=11)
cbar.set_ticks([0, 25, 50, 75, 100])
cbar.set_ticklabels(['0%', '25%', '50%', '75%', '100%'])

# 8. 紧凑布局并输出/展示
plt.tight_layout()
plt.show()