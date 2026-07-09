import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(layout="wide", page_title="光伏产业链量化白盒看板")

# 加载轻量化数据
@st.cache_data
def load_data():
    # 完美读取无损无报错的 json 数据流
    return pd.read_json("dashboard_data.json", orient='records')

df = load_data()
all_dates = sorted(df['date'].unique())

# 头部标题
st.title("☀️ 光伏产业链传导量化分析与白盒投资决策交互面板")
st.markdown("---")

# ================= 侧边栏：核心控制台 =================
st.sidebar.header("🗓️ 核心控制台")
selected_date = st.sidebar.select_slider("请选择交易日期进行产业链切片分析：", options=all_dates, value=all_dates[0])

# 过滤当前日期数据
df_date = df[df['date'] == selected_date].copy()

# 计算白盒得分与盈亏置信概率 P(Gain)
df_date['score_raw'] = (df_date['z_factor_cost'] + df_date['z_factor_lag'] +
                        df_date['z_leader_dependency'] + df_date['z_centrality_score']) / 4
df_date['p_gain'] = 1 / (1 + np.exp(-df_date['score_raw'])) # Sigmoid映射为概率

# ================= 第一视窗：宏观价格与供应链压力 =================
st.header("📌 第一视窗：宏观状态与供应链价格传导监控")
col1, col2, col3 = st.columns(3)

silicon_price = df_date['上游_多晶硅料价格(元/吨)'].iloc[0]
wafer_price = df_date['中游_单晶硅片价格(元/片)'].iloc[0]
module_price = df_date['下游终端_光伏组件价格(元/瓦)'].iloc[0]

with col1:
    st.metric(label="⛓️ 上游多晶硅料现货价", value=f"￥{silicon_price:,.2f} 元/吨")
with col2:
    st.metric(label="⚙️ 中游单晶硅片价格", value=f"￥{wafer_price:.2f} 元/片")
with col3:
    st.metric(label="📊 下游终端光伏组件价", value=f"￥{module_price:.2f} 元/瓦")

fig_prices = go.Figure()
fig_prices.add_trace(go.Bar(name='硅料成本压力', x=df_date['stock_name'], y=df_date['z_factor_cost'], marker_color='#FFA07A'))
fig_prices.add_trace(go.Bar(name='中游毛利变动', x=df_date['stock_name'], y=df_date['核心利润指标_中游加工20日毛利率变动额(百分点)'], marker_color='#4682B4'))
fig_prices.update_layout(title_text=f"{selected_date} 横截面个股产业压力与毛利变动对比", barmode='group', height=350)
st.plotly_chart(fig_prices, use_container_width=True)

# ================= 第二视窗：盈亏概率排序 =================
st.header("📈 第二视窗：光伏个股白盒盈亏概率动态排序")
df_sort = df_date.sort_values(by='p_gain', ascending=False)
df_display = df_sort[['stock_name', 'close', 'pct_chg', 'turnover', 'alpha_return', 'p_gain']].copy()
df_display.columns = ['股票名称', '当日收盘价', '日涨跌幅(%)', '日换手率(%)', '超额收益Alpha', '预测盈亏概率']

col_list, col_chart = st.columns([1, 1])
with col_list:
    st.subheader("📊 截面策略股票池一览")
    st.dataframe(df_display.style.format({'当日收盘价': '{:.2f}', '日涨跌幅(%)': '{:+.2f}%', '日换手率(%)': '{:.2f}%', '超额收益Alpha': '{:+.3f}', '预测盈亏概率': '{:.2%}'}), height=380, use_container_width=True)

with col_chart:
    st.subheader("🎯 盈亏概率多空分层梯队")
    fig_prob = px.bar(df_sort, x='p_gain', y='stock_name', orientation='h', color='p_gain', color_continuous_scale='RdYlGn', height=380)
    st.plotly_chart(fig_prob, use_container_width=True)

# ================= 第三视窗：彻底白盒穿透归因 =================
st.header("🔍 第三视窗：个股白盒预测驱动来源穿透归因")
target_stock = st.selectbox("请选择要进行产业链白盒逻辑归因的个股标的：", options=df_date['stock_name'].unique())
stock_data = df_date[df_date['stock_name'] == target_stock].iloc[0]

f_cost = abs(stock_data['z_factor_cost'])
f_lag = abs(stock_data['z_factor_lag'])
f_lead = abs(stock_data['z_leader_dependency'])
f_cent = abs(stock_data['z_centrality_score'])
total_f = f_cost + f_lag + f_lead + f_cent + 1e-8

col_radar, col_verdict = st.columns([1, 1])
with col_radar:
    categories = ['上游成本冲击敏感度', '定向时滞暴露', '龙头企业依赖度', '产业链中心性']
    fig_radar = go.Figure(go.Scatterpolar(r=[(f_cost/total_f)*100, (f_lag/total_f)*100, (f_lead/total_f)*100, (f_cent/total_f)*100], theta=categories, fill='toself', marker_color='#32CD32'))
    fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), showlegend=False, title=f"{target_stock} 因子贡献占比 (%)", height=320)
    st.plotly_chart(fig_radar, use_container_width=True)

with col_verdict:
    st.subheader("📝 基金经理白盒审计报告")
    st.markdown(f"**分析对象：** `{target_stock}` ｜ **切片日期：** `{selected_date}` ｜ **模型盈亏置信度：** `{stock_data['p_gain']:.2%}`")
    st.write(f"1. **上游成本冲击贡献：** `{(f_cost/total_f)*100:.2f}%`（由多晶硅料日收益变动率与异质暴露度驱动）")
    st.write(f"2. **定向时滞分摊占比：** `{(f_lag/total_f)*100:.2f}%`（反映历史冲击沿着两周轮廓的动态响应释放）")
    st.write(f"3. **核心龙头跟随依赖：** `{(f_lead/total_f)*100:.2f}%`（体现该个股与前四名大市值中枢的共振强度）")
    st.write(f"4. **网络金融传导中心性：** `{(f_cent/total_f)*100:.2f}%`（代表该节点在金融联动拓扑图谱中的枢纽位置）")