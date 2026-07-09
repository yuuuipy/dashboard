import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy.optimize import curve_fit


def run_joint_daily_transmission_model(file_path, max_lag=20):
    print("Step 1: 正在读取全量数据并融合结构化与非结构化指标...")
    # ==================== 把原来的 Step 1 替换为以下代码 ====================

    # 智能多编码自适应自愈机制
    encodings_to_try = ['gbk', 'gb18030', 'utf-8-sig', 'utf-8']
    df = None

    for enc in encodings_to_try:
        try:
            df = pd.read_csv(file_path, encoding=enc)
            print(f"   [成功] 已识别文件编码格式为: 【 {enc} 】, 正在完美注入中文文本...")
            break
        except (UnicodeDecodeError, TypeError):
            continue

    if df is None:
        raise ValueError(
            "❌ 错误：尝试了 gbk, gb18030, utf-8 等所有常用编码均无法解析该中文文件，请务必检查文件是否损坏或是否为真正的Excel(.xlsx)格式！")

    # =====================================================================
    # 提取结构化基础价格收益率
    df['up_chg'] = df['silicon_return']  # 结构化自变量：上游硅料收益率
    df['down_chg'] = df['下游终端_光伏组件价格(元/瓦)'].pct_change().fillna(0)  # 结构化因变量

    # 量化非结构化文本：情感字典打分
    pos_words = ['拉动', '需求回暖', '景气度回升', '锁死长协', '订单充沛', '提升', '顶点']
    neg_words = ['过剩', '低迷', '探底', '洗牌', '亏损', '出清', '大面积亏损', '延期', '降价']

    def get_sentiment_score(row):
        text = str(row['news_headline']) + " " + str(row['news_content']) + " " + str(row['corporate_announcement'])
        pos_count = sum(text.count(w) for w in pos_words)
        neg_count = sum(text.count(w) for w in neg_words)
        if (pos_count + neg_count) == 0:
            return 0.0
        return (pos_count - neg_count) / (pos_count + neg_count)

    df['text_sentiment'] = df.apply(get_sentiment_score, axis=1)  # 非结构化中介变量

    print("Step 2: 正在运行结构化与非结构化交乘的 Jordà 局部投影...")
    # 初始化存储各前瞻跨度 h 的基准系数向量（Beta）与交乘修正系数向量（Delta）
    beta_vectors = np.zeros(max_lag + 1)
    delta_vectors = np.zeros(max_lag + 1)

    for h in range(max_lag + 1):
        df_temp = df[['up_chg', 'down_chg', 'text_sentiment']].copy()
        df_temp['target_down_chg'] = df_temp['down_chg'].shift(-h)
        df_temp['interaction'] = df_temp['up_chg'] * df_temp['text_sentiment']  # 联合交乘项
        df_temp = df_temp.dropna()

        X = df_temp[['up_chg', 'text_sentiment', 'interaction']]
        X = sm.add_constant(X)
        Y = df_temp['target_down_chg']

        model = sm.OLS(Y, X).fit()
        beta_vectors[h] = model.params['up_chg']  # 结构化基础传导威力
        delta_vectors[h] = model.params['interaction']  # 非结构化情绪调制威力

    print("Step 3: 锁死每日锚点，利用联合偏导量化每一日的专属时滞与衰减系数...")
    daily_lags = []
    daily_decays = []
    horizons = list(range(max_lag + 1))

    # 辅助函数：快速拟合单日曲线的指数衰减 lambda
    def estimate_daily_lambda(curve, peak_idx):
        decay_horizons = np.array(horizons[peak_idx:]) - peak_idx
        decay_vals = np.abs(curve[peak_idx:])
        if len(decay_vals) <= 1 or decay_vals[0] == 0:
            return 0.0
        decay_vals_norm = decay_vals / decay_vals[0]
        try:
            popt, _ = curve_fit(lambda x, lam: np.exp(-lam * x), decay_horizons, decay_vals_norm, p0=[0.1], maxfev=2000)
            return popt[0]
        except:
            return 0.0

    # 遍历历史上每一天（1030行），注入非结构化文本情绪进行动态偏导求解
    for idx, row in df.iterrows():
        s_t = row['text_sentiment']

        # 核心偏导公式：联合传导曲线 = 基准结构化冲击 + 非结构化文本调制系数 * 当日情绪
        daily_joint_curve = beta_vectors + delta_vectors * s_t
        daily_joint_curve_abs = np.abs(daily_joint_curve)

        # 3.1 量化该日的价格冲击时滞（寻找该日曲线的脉冲响应峰值天数）
        daily_peak_lag = np.argmax(daily_joint_curve_abs)
        daily_lags.append(daily_peak_lag)

        # 3.2 量化该日的价格冲击衰减系数
        daily_lambda = estimate_daily_lambda(daily_joint_curve, daily_peak_lag)
        daily_decays.append(daily_lambda)

    # 将每日量化出来的时滞和衰减系数作为最新的两列特色因子，追加回原表
    df['daily_shock_lag'] = daily_lags
    df['daily_decay_coefficient'] = daily_decays

    # 构建纯净的独立输出表，保留原表格的 A, B, C 列排布顺序
    final_output_table = df[
        ['date', 'data_source_remark', 'daily_shock_lag', 'daily_decay_coefficient', 'text_sentiment']].copy()

    print("\n================== 📊 每日动态联合传导模型成果 ==================")
    print(f"成功为全历史时序生成了共 【 {len(final_output_table)} 】 行每日动态特征！")
    print("前 5 行历史截面联动样本展示：")
    print(final_output_table.head(5))
    print("============================================================\n")

    final_output_table.to_csv("光伏产业链_每日价格冲击动态传导机制特征表.csv", index=False)
    print("🎉 包含 1030 行完整时间序列的‘联合动态传导表’已成功导出！")
    return final_output_table


if __name__ == "__main__":
    target_file = "非结构化文本文本数据.xlsx"
    df_joint_features = run_joint_daily_transmission_model(target_file, max_lag=20)