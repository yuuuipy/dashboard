import pandas as pd
import json

# 1. 读取原始面板数据
df = pd.read_csv("光伏量化项目根目录/factor_final_panel.csv")

# 2. 仅保留看板交互所需的关键字段，剔除训练中间变量，压缩文件体积
keep_cols = [
    'date', 'stock_name', 'close', 'pct_chg', 'turnover', 'alpha_return',
    '上游_多晶硅料价格(元/吨)', '中游_单晶硅片价格(元/片)', '下游终端_光伏组件价格(元/瓦)',
    '核心利润指标_中游加工20日毛利率变动额(百分点)', '下游终端需求_海关组件月度出口总额(亿元)',
    'z_factor_cost', 'z_factor_lag', 'z_leader_dependency', 'z_centrality_score'
]
df_mini = df[keep_cols].copy()

# 3. 统一日期格式并排序
df_mini['date'] = pd.to_datetime(df_mini['date']).dt.strftime('%Y-%m-%d')
df_mini = df_mini.sort_values(['date', 'stock_name'])

# 4. 导出为轻量化的 CSV，供前端看版读取（体积通常会缩小到 2MB 以内）
df_mini.to_csv("dashboard_data.csv", index=False)
print("数据预处理完成，生成 dashboard_data.csv")
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(layout="wide", page_title="光伏产业链量化投研白盒看板")

# 1. 加载预处理好的静态数据
@st.cache_data
def load_data():
    # 在 stlite 环境下，数据文件将放置在同级目录下
    df = pd.read_csv("dashboard_data.csv")
    return df

df = load_data()
all_dates = sorted(df['date'].unique())

# Title
st.title("☀️ 光伏产业链传导量化分析与白盒投资决策决策交互面板")
st.markdown("---")

# ================= 侧边栏交互：时间轴控制器 =================
st.sidebar.header("🗓️ 核心控制台")
# 日期选择滑块
selected_date = st.sidebar.select_slider(
    "请选择交易日期进行产业链切片分析：",
    options=all_dates,
    value=all_dates[0]
)

# 过滤出当前日期切片的数据
df_date = df[df['date'] == selected_date].copy()

# 计算当前日期的白盒综合得分（参照论文等权公式，这里做标准化处理模拟白盒概率）
# 为了直观呈现，我们将得分通过 Sigmoid 或 MinMax 映射为 0-100% 的盈亏置信概率
df_date['score_raw'] = (df_date['z_factor_cost'] + df_date['z_factor_lag'] +
                        df_date['z_leader_dependency'] + df_date['z_centrality_score']) / 4
df_date['p_gain'] = 1 / (1 + np.exp(-df_date['score_raw'])) # 映射为白盒盈亏概率

# ================= 视窗一：宏观与产业链价格监控 =================
st.header("📌 第一视窗：宏观状态与供应链价格传导监控")
col1, col2, col3 = st.columns(3)

# 提取当前日期的产业链基准价格
silicon_price = df_date['上游_多晶硅料价格(元/吨)'].iloc[0]
wafer_price = df_date['中游_单晶硅片价格(元/片)'].iloc[0]
module_price = df_date['下游终端_光伏组件价格(元/瓦)'].iloc[0]

with col1:
    st.metric(label="⛓️ 上游多晶硅料现货价", value=f"￥{silicon_price:,.2f} 元/吨")
with col2:
    st.metric(label="⚙️ 中游单晶硅片价格", value=f"￥{wafer_price:.2f} 元/片")
with col3:
    st.metric(label="📊 下游终端光伏组件价", value=f"￥{module_price:.2f} 元/瓦")

# 产业链价格利润传导柱状图
fig_prices = go.Figure()
fig_prices.add_trace(go.Bar(name='硅料利润压迫度均值', x=df_date['stock_name'], y=df_date['z_factor_cost'], marker_color='#FFA07A'))
fig_prices.add_trace(go.Bar(name='中游加工毛利变动', x=df_date['stock_name'], y=df_date['核心利润指标_中游加工20日毛利率变动额(百分点)'], marker_color='#4682B4'))
fig_prices.update_layout(title_text=f"{selected_date} 横截面个股产业压力与利润变动变动对比图", barmode='group', height=350)
st.plotly_chart(fig_prices, use_container_width=True)

# ================= 视窗二：个股盈亏概率网络排序 =================
st.header("📈 第二视窗：光伏个股白盒盈亏概率动态排序")

# 对当前截面按盈亏概率降序排列
df_sort = df_date.sort_values(by='p_gain', ascending=False)
df_display = df_sort[['stock_name', 'close', 'pct_chg', 'turnover', 'alpha_return', 'p_gain']].copy()
df_display.columns = ['股票名称', '当日收盘价', '日涨跌幅(%)', '日换手率(%)', '超额收益Alpha', '白盒预测盈亏概率']

col_list, col_chart = st.columns([1, 1])

with col_list:
    st.subheader("📊 截面策略股票池一览")
    st.dataframe(
        df_display.style.format({'当日收盘价': '{:.2f}', '日涨跌幅(%)': '{:+.2f}%', '日换手率(%)': '{:.2f}%', '超额收益Alpha': '{:+.3f}', '白盒预测盈亏概率': '{:.2%}'}),
        height=400,
        use_container_width=True
    )

with col_chart:
    st.subheader("🎯 盈亏概率多空分层梯队")
    fig_prob = px.bar(
        df_sort, x='p_gain', y='stock_name', orientation='h',
        labels={'p_gain': '预测正收益概率', 'stock_name': '股票'},
        color='p_gain', color_continuous_scale='RdYlGn', height=400
    )
    fig_prob.update_layout(showlegend=False)
    st.plotly_chart(fig_prob, use_container_width=True)

# ================= 视窗三：白盒归因穿透视窗 =================
st.header("🔍 第三视窗：个股白盒预测驱动来源穿透归因")

# 让用户选择要穿透研究的具体个股
target_stock = st.selectbox("请选择要进行产业链白盒逻辑归因的个股标的：", options=df_date['stock_name'].unique())
stock_data = df_date[df_date['stock_name'] == target_stock].iloc[0]

# 计算四大因子的绝对贡献份额 (根据公式 8.2)
f_cost = abs(stock_data['z_factor_cost'])
f_lag = abs(stock_data['z_factor_lag'])
f_lead = abs(stock_data['z_leader_dependency'])
f_cent = abs(stock_data['z_centrality_score'])
total_f = f_cost + f_lag + f_lead + f_cent + 1e-8

contrib_cost = (f_cost / total_f) * 100
contrib_lag = (f_lag / total_f) * 100
contrib_lead = (f_lead / total_f) * 100
contrib_cent = (f_cent / total_f) * 100

col_radar, col_verdict = st.columns([1, 1])

with col_radar:
    # 绘制归因雷达图
    categories = ['上游成本冲击敏感度', '定向时滞暴露', '龙头企业依赖度', '产业链中心性']
    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
          r=[contrib_cost, contrib_lag, contrib_lead, contrib_cent],
          theta=categories,
          fill='toself',
          name=target_stock,
          marker_color='#32CD32'
    ))
    fig_radar.update_layout(
      polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
      showlegend=False, title=f"{target_stock} 预测信号的因子贡献占比 (%)", height=350
    )
    st.plotly_chart(fig_radar, use_container_width=True)

with col_verdict:
    st.subheader("📝 基金经理白盒审计报告")
    st.markdown(f"**分析对象：** `{target_stock}` ｜ **数据切片日期：** `{selected_date}`")
    st.markdown(f"**模型综合盈亏预测置信度：** `{stock_data['p_gain']:.2%}`")
    st.markdown("---")
    st.markdown(f"根据彻底白盒定价拆解，该股票今日的量化信号驱动来源如下：")
    st.write(f"1. **上游成本冲击贡献：** `{contrib_cost:.2f}%`（由多晶硅料日收益变动率与异质暴露度驱动）")
    st.write(f"2. **定向时滞分摊占比：** `{contrib_lag:.2f}%`（反映历史冲击沿着两周轮廓的动态响应释放）")
    st.write(f"3. **核心龙头跟随依赖：** `{contrib_lead:.2f}%`（体现该个股与前四名大市值中枢的共振强度）")
    st.write(f"4. **网络金融传导中心性：** `{contrib_cent:.2f}%`（代表该节点在金融联动拓扑图谱中的枢纽位置）")
