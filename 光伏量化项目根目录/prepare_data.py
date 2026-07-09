import pandas as pd
import numpy as np
import json

# 1. 读取原始面板数据
df = pd.read_csv("factor_final_panel.csv")

# 2. 精简字段
keep_cols = [
    'date', 'stock_name', 'close', 'pct_chg', 'turnover', 'alpha_return',
    '上游_多晶硅料价格(元/吨)', '中游_单晶硅片价格(元/片)', '下游终端_光伏组件价格(元/瓦)',
    '核心利润指标_中游加工20日毛利率变动额(百分点)',
    'z_factor_cost', 'z_factor_lag', 'z_leader_dependency', 'z_centrality_score'
]
df_mini = df[keep_cols].copy()

# 3. 规范日期格式并做安全性填充（防止 NaN 导致前端 fetch 报错）
df_mini['date'] = pd.to_datetime(df_mini['date']).dt.strftime('%Y-%m-%d')
df_mini = df_mini.fillna(0)  # 彻底清除所有会导致解析崩溃的空值

# 4. 转换成最稳健的 JSON records 格式
data_dict = df_mini.to_dict(orient='records')

# 5. 输出为纯文本的 json 文件（替代原先的 dashboard_data.csv）
with open("dashboard_data.json", "w", encoding="utf-8") as f:
    json.dump(data_dict, f, ensure_ascii=False)

print("✅ 全兼容的 dashboard_data.json 数据底表已成功生成！")