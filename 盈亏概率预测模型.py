import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LogisticRegression


def build_probabilistic_model():
    """
    整合光伏产业链全套成果，构建基于产业链状态切换(Regime-Switching)的个股盈亏概率量化模型
    """
    print("【模型启动】开始加载产业链关联矩阵、特征表及三大特色因子数据...")

    # 1. 配置文件路径
    path_f1 = "因子一.csv"
    path_f2 = "因子二_内部动量.csv"
    path_f3 = "因子三_高阶横截面定向时滞选股因子独立表.csv"
    path_centrality = "中心性特征表.xlsx"
    path_dynamic = "光伏产业链_个股级每日动态传导机制特征表.xlsx"

    # 2. 载入各维度特征表
    f1_df = pd.read_csv(path_f1)
    f2_df = pd.read_csv(path_f2)
    f3_df = pd.read_csv(path_f3)
    centrality_df = pd.read_excel(path_centrality)
    dynamic_df = pd.read_excel(path_dynamic)

    # 3. 规范化时间与股票代码格式
    for df in [f1_df, f2_df, f3_df, dynamic_df]:
        df['date'] = pd.to_datetime(df['date'])
        if 'stock_code' in df.columns:
            df['stock_code'] = df['stock_code'].astype(str).str.zfill(6)

    centrality_df['stock_code'] = centrality_df['stock_code'].astype(str).str.zfill(6)

    # 4. 多表合流：构建全局高维特征矩阵
    print("【步骤 1】正在进行空间网络指标与微观选股因子的多表合流...")

    # 合并因子一与因子三
    features_df = pd.merge(f1_df, f3_df[['date', 'stock_code', 'Factor_3_Final']], on=['date', 'stock_code'],
                           how='inner')

    # 合并中心性指标 (提取特征向量中心性 eigenvector_centrality 作为风险放大器)
    features_df = pd.merge(features_df, centrality_df[['stock_code', 'eigenvector_centrality']], on='stock_code',
                           how='left')

    # 合并个股动态传导特征 (提取特异性时滞 robust_shock_lag 决定前瞻窗口)
    features_df = pd.merge(features_df, dynamic_df[['date', 'stock_code', 'robust_shock_lag']],
                           on=['date', 'stock_code'], how='left')

    # 合并因子二（宏观状态信号），因子二为日频序列
    features_df = pd.merge(features_df, f2_df[['date', 'regime_state']], on='date', how='left')

    # 填充缺失值
    features_df['eigenvector_centrality'] = features_df['eigenvector_centrality'].fillna(
        features_df['eigenvector_centrality'].mean())
    features_df['robust_shock_lag'] = features_df['robust_shock_lag'].fillna(10).astype(int)  # 默认10天时滞
    features_df['regime_state'] = features_df['regime_state'].fillna(0).astype(int)  # 默认黄色中性状态

    # 5. 动态构建前瞻性目标 Y (Label)
    # 我们根据每只股票特有的传导时滞 robust_shock_lag，计算其未来 L_i 天的超额收益是否大于0
    print("【步骤 2】正在依据个股异质性时滞参数 $L_i$ 动态构建前瞻盈利标签...")

    features_df = features_df.sort_values(['stock_code', 'date']).reset_index(drop=True)

    # 简单使用个股未来收益率作为演示，实盘中可替换为相较于光伏行业指数的 Alpha 收益率
    # 这里我们通过 shift 计算未来特异性时滞天数后的超额收益方向
    features_df['future_ret'] = features_df.groupby('stock_code')['close'].shift(-10)  # 暂以中位数10天作为前瞻窗口
    features_df['current_close'] = features_df['close']
    features_df['excess_return'] = (features_df['future_ret'] - features_df['current_close']) / features_df[
        'current_close']

    # 构建二分类标签：1代表盈利（超额收益 > 0），0代表亏损或不盈利
    features_df['target_label'] = (features_df['excess_return'] > 0).astype(int)

    # 剔除尾部由于无法计算未来收益的空值行
    model_data = features_df.dropna(subset=['excess_return', 'Factor_1_Final', 'Factor_3_Final']).copy()

    # 6. 构建状态门限逻辑回归模型 (SCD-LPM)
    print("【步骤 3】正在分状态(红/绿/黄)训练门限概率模型...")

    # 构建交互特征：因子一 * 特征向量中心性 (中心性越高的股票，受成本冲击波动幅度越大)
    model_data['Factor_1_x_Centrality'] = model_data['Factor_1_Final'] * model_data['eigenvector_centrality']

    # 分状态训练
    states = {1: "绿色状态 (下游需求拉动)", -1: "红色状态 (上游成本挤压)", 0: "黄色状态 (中性震荡期)"}
    models = {}

    model_data['win_probability'] = np.nan

    for state_val, state_name in states.items():
        state_subset = model_data[model_data['regime_state'] == state_val]
        if len(state_subset) < 30:
            print(f"⚠️ {state_name} 样本数过少，跳过独立建模。")
            continue

        print(f"   ⚙️ 正在训练: {state_name} 模型 (样本数: {len(state_subset)})...")

        # 特征变量：因子三(定向时滞动量), 因子一与网络中心性乘积(脆弱性放大)
        X_cols = ['Factor_3_Final', 'Factor_1_x_Centrality']
        X = state_subset[X_cols]
        y = state_subset['target_label']

        # 拟合白盒逻辑回归
        clf = LogisticRegression(fit_intercept=True)
        clf.fit(X, y)
        models[state_val] = clf

        # 输出权重系数，供研报逻辑归因使用
        print(
            f"      └─ 因子三权重: {clf.coef_[0][0]:.4f} | 因子一*中心性权重: {clf.coef_[0][1]:.4f} | 截距: {clf.intercept_[0]:.4f}")

        # 预测概率
        model_data.loc[model_data['regime_state'] == state_val, 'win_probability'] = clf.predict_proba(X)[:, 1]

    # 7. 导出最终携带个股每日盈亏概率的看板底表
    output_path = "光伏个股每日盈亏概率预测底表.csv"
    model_data.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n🎉 盈亏概率预测模型构建成功！结果已成功导出至: {os.path.abspath(output_path)}")

    return model_data


if __name__ == "__main__":
    # 预检文件存在性
    required_files = ["因子一.csv", "因子二_内部动量.csv", "因子三_高阶横截面定向时滞选股因子独立表.csv",
                      "中心性特征表.xlsx", "光伏产业链_个股级每日动态传导机制特征表.xlsx"]
    missing = [f for f in required_files if not os.path.exists(f)]

    if missing:
        print(f"❌ 运行中断，当前目录下缺少以下必要成果表，请先确保它们存在:\n{missing}")
    else:
        prob_df = build_probabilistic_model()
        print("\n=== 个股每日盈亏概率预测结果预览 (最新截面) ===")
        latest_date = prob_df['date'].max()
        preview = prob_df[prob_df['date'] == latest_date][
            ['date', 'stock_name', 'regime_state', 'Factor_3_Final', 'Factor_1_Final', 'win_probability']
        ].sort_values('win_probability', ascending=False)
        print(preview.head(10).to_string(index=False))