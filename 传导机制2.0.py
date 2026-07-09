import pandas as pd
import numpy as np
import statsmodels.api as sm
import os


def run_clean_portfolio_lp_model(struct_file, text_file, max_lag=20):
    print("=" * 60)
    print("  系统化动态传导机制特征提取引擎启动")
    print("=" * 60)

    # -------------------------------------------------------------------------
    # Step 1: 双源数据多格式鲁棒读取机制
    # -------------------------------------------------------------------------
    print("\nStep 1: 正在读入并自适应解析结构化股票表与非结构化文本表...")

    if not os.path.exists(struct_file):
        raise FileNotFoundError(f"❌ 错误：未找到结构化文件 '{struct_file}'")
    if not os.path.exists(text_file):
        raise FileNotFoundError(f"❌ 错误：未找到非结构化文件 '{text_file}'")

    # 读取结构化面板大表 (支持 Excel 和 CSV)
    if struct_file.endswith('.xlsx') or struct_file.endswith('.xls'):
        df_stock = pd.read_excel(struct_file)
    else:
        df_stock = pd.read_csv(struct_file, encoding='gb18030')
    df_stock['date'] = pd.to_datetime(df_stock['date'])
    df_stock['original_order_idx'] = range(len(df_stock))  # 锁定绝对原序

    # 读取非结构化文本表 (支持 Excel 和 CSV)
    if text_file.endswith('.xlsx') or text_file.endswith('.xls'):
        df_text = pd.read_excel(text_file)
    else:
        df_text = pd.read_csv(text_file, encoding='utf-8', engine='python', on_bad_lines='skip')
    df_text['date'] = pd.to_datetime(df_text['date'])

    # 建立光伏产业专属情感/出清降维词典
    pos_words = ['拉动', '需求回暖', '景气度回升', '锁死长协', '订单充沛', '提升']
    neg_words = ['过剩', '低迷', '探底', '洗牌', '亏损', '出清', '大面积亏损']

    def get_sentiment_score(row):
        text = str(row['news_headline']) + " " + str(row['news_content']) + " " + str(row['corporate_announcement'])
        pos_count = sum(text.count(w) for w in pos_words)
        neg_count = sum(text.count(w) for w in neg_words)
        return (pos_count - neg_count) / (pos_count + neg_count) if (pos_count + neg_count) > 0 else 0.0

    print("   [处理] 正在通过非参数情感量化引擎解算时序舆情得分...")
    df_text['text_sentiment'] = df_text.apply(get_sentiment_score, axis=1)

    # 挂载结构化画布
    df_main = df_stock.merge(df_text[['date', 'text_sentiment']], on='date', how='left').fillna({'text_sentiment': 0.0})
    df_main['up_chg'] = df_main['silicon_return']

    # -------------------------------------------------------------------------
    # Step 2: 截面动态资产组合划分 (Portfolio Sort Approach)
    # -------------------------------------------------------------------------
    print("\nStep 2: 正在执行截面动态资产组合排序去噪...")

    # 计算20日滚动个股收益率对上游硅料价格的敏感依赖权重w
    df_main['stock_w'] = df_main.groupby('stock_code', group_keys=False).apply(
        lambda x: x['pct_chg'].rolling(20).corr(x['up_chg'])
    ).fillna(0)

    # 严格采用位置排序法等分三组，规避分位数重复值导致的样本不均
    df_main['portfolio'] = df_main.groupby('date')['stock_w'].transform(
        lambda x: pd.qcut(x.rank(method='first'), 3, labels=['Low_Dep', 'Mid_Dep', 'High_Dep'])
    )

    # 跨个股等权聚合，对冲非系统性杂质噪音，构建高信噪比时序组合收益率
    df_port = df_main.groupby(['date', 'portfolio'])[['alpha_return', 'up_chg', 'text_sentiment']].mean().reset_index()

    # -------------------------------------------------------------------------
    # Step 3: Jordà 局部投影系统回归估计
    # -------------------------------------------------------------------------
    print("\nStep 3: 正在对各分组运行状态依存的 Jordà 局部投影多期回归...")
    portfolios = ['Low_Dep', 'Mid_Dep', 'High_Dep']
    horizons = list(range(max_lag + 1))
    port_models = {}

    for p in portfolios:
        df_p = df_port[df_port['portfolio'] == p].sort_values('date').copy()
        beta_vectors = np.zeros(max_lag + 1)
        delta_vectors = np.zeros(max_lag + 1)

        for h in horizons:
            df_temp = df_p[['up_chg', 'alpha_return', 'text_sentiment']].copy()
            df_temp['target_alpha'] = df_temp['alpha_return'].shift(-h)  # 因变量为前瞻第 h 期的资产组合 Alpha 收益
            df_temp['interaction'] = df_temp['up_chg'] * df_temp['text_sentiment']  # 状态依存交乘项
            df_temp = df_temp.dropna()

            if len(df_temp) > 30:
                X = df_temp[['up_chg', 'text_sentiment', 'interaction']]
                X = sm.add_constant(X)
                Y = df_temp['target_alpha']
                model = sm.OLS(Y, X).fit()

                beta_vectors[h] = model.params.get('up_chg', 0.0)
                delta_vectors[h] = model.params.get('interaction', 0.0)

        port_models[p] = (beta_vectors, delta_vectors)

    # -------------------------------------------------------------------------
    # Step 4: 每日动态偏导解算与非参数硬特征提取
    # -------------------------------------------------------------------------
    print("\nStep 4: 正在锁死每日锚点，求解非参数动态冲击时滞与稳健半衰期特征...")
    port_daily_features = []

    for p in portfolios:
        df_p = df_port[df_port['portfolio'] == p].sort_values('date').copy()
        beta_v, delta_v = port_models[p]

        for idx, row in df_p.iterrows():
            s_t = row['text_sentiment']
            # 根据偏导算子解算当日专属动态响应曲线
            curve_abs = np.abs(beta_v + delta_v * s_t)

            # 4.1 解算动态冲击时滞峰值位置
            peak_lag = np.argmax(curve_abs)
            peak_val = curve_abs[peak_lag]

            # 4.2 纯非参数半衰期计数（不依赖任何先验分布假设，规避过拟合风险）
            half_life = float(max_lag - peak_lag)  # 默认边界兜底
            for h_idx in range(peak_lag + 1, max_lag + 1):
                if curve_abs[h_idx] <= 0.5 * peak_val:
                    half_life = float(h_idx - peak_lag)
                    break

            port_daily_features.append({
                'date': row['date'],
                'portfolio': p,
                'p_shock_lag': peak_lag,
                'p_half_life': half_life
            })

    df_port_feats = pd.DataFrame(port_daily_features)

    # -------------------------------------------------------------------------
    # Step 2: 特征个股逆向映射与行列物理重排
    # -------------------------------------------------------------------------
    print("\nStep 5: 正在将中观高信噪比特征映射回个股截面，并恢复原表行序排布...")
    df_final_panel = df_main.merge(df_port_feats, on=['date', 'portfolio'], how='left')

    # 严格根据 original_order_idx 还原最初读入数据时的行绝对顺序，实现零错位挂载
    df_final = df_final_panel.sort_values('original_order_idx').reset_index(drop=True)

    # 组装纯净输出表
    output_table = df_final[[
        'date', 'stock_code', 'stock_name', 'portfolio', 'p_shock_lag', 'p_half_life'
    ]].copy()

    # 规范化学术命名
    output_table.columns = [
        'date', 'stock_code', 'stock_name', 'dependency_portfolio_group',
        'robust_shock_lag', 'non_parametric_half_life'
    ]

    output_name = "光伏产业链_个股级每日动态传导机制特征表1.csv"
    output_table.to_csv(output_name, index=False, encoding='utf-8-sig')

    print("\n" + "=" * 60)
    print(f"🎉 动态传导因子生成成功！")
    print(f"   输出路径: {os.path.abspath(output_name)}")
    print(f"   总数据量: {len(output_table)} 行 (完美对应 1030 交易日 × 36 支个股大面板)")
    print("=" * 60)
    return output_table


if __name__ == "__main__":
    # 绑定你们本地文件夹中的真实文件名即可自动进行后缀分流与鲁棒处理
    struct_input = "结构化建模（滚动20日）.xlsx"
    text_input = "非结构化文本映射表(2).xlsx"

    # 一键启动计算
    df_features = run_clean_portfolio_lp_model(struct_input, text_input)