
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.2)
plt.rcParams['figure.dpi'] = 120


def plot_metric_curves(data, param_col, metric_cols, figsize=(10, 6),
                       title=None, xlabel=None, ylabel='Metric Value',
                       markers=None, linewidth=2, alpha_fill=0.2,
                       errorbar=True, sort_by_param=True):
    """
    绘制多个指标随单个超参数变化的曲线（带均值±标准差阴影）。

    参数:
        data : pandas.DataFrame
            包含超参数列和多个指标列的数据框。
        param_col : str
            超参数列名（横轴）。
        metric_cols : list of str
            指标列名列表（通常为四个），每个指标绘制一条曲线。
        figsize : tuple
            图像大小。
        title : str, optional
            图像标题。默认自动生成。
        xlabel : str, optional
            横轴标签。默认使用 param_col。
        ylabel : str
            纵轴标签。
        markers : list of str, optional
            每条曲线的标记样式，长度需与 metric_cols 一致。默认自动选择。
        linewidth : float
            曲线线宽。
        alpha_fill : float
            标准差填充区域的透明度。
        errorbar : bool
            是否显示标准差阴影区域（若数据有重复实验）。
        sort_by_param : bool
            是否按超参数值排序后绘图（推荐）。
    """
    # 检查列是否存在
    missing = [c for c in [param_col] + metric_cols if c not in data.columns]
    if missing:
        raise ValueError(f"以下列不存在于数据中: {missing}")

    # 复制数据，避免修改原始数据
    df = data[[param_col] + metric_cols].copy()

    # 按超参数分组，计算均值和标准差
    grouped = df.groupby(param_col).agg(['mean', 'std']).reset_index()

    # 如果 sort_by_param 为 True，按超参数值排序
    if sort_by_param:
        grouped = grouped.sort_values(param_col)

    # 准备绘图
    plt.figure(figsize=figsize)

    # 定义默认标记和颜色（如果用户未提供 markers）
    if markers is None:
        markers = ['o', 's', '^', 'D', 'v', 'P', '*', 'X']  # 常见标记
    # 颜色自动从 seaborn palette 获取
    palette = sns.color_palette("muted", n_colors=len(metric_cols))

    # 遍历每个指标，绘制曲线
    for i, metric in enumerate(metric_cols):
        mean_col = (metric, 'mean')
        std_col = (metric, 'std')
        x = grouped[param_col].values
        y = grouped[mean_col].values
        std = grouped[std_col].values

        # 如果标准差全为 NaN 或 0，则 errorbar 自动关闭（或仍绘制但不显示）
        if errorbar and not np.all(np.isnan(std)):
            # 用标准差填充区域
            plt.fill_between(x, y - std, y + std, alpha=alpha_fill,
                             color=palette[i], label='_nolegend_')

        # 绘制主曲线
        plt.plot(x, y, marker=markers[i % len(markers)], linewidth=linewidth,
                 color=palette[i], label=metric, markersize=6)

    # 设置标签和标题
    plt.xlabel(xlabel if xlabel else param_col)
    plt.ylabel(ylabel)
    if title is None:
        title = f'Metric Sensitivity to {param_col}'
    plt.title(title)
    plt.legend(loc='best', frameon=True, fancybox=True, shadow=True)
    plt.tight_layout()
    plt.show()


def plot_all_params(data, param_cols, metric_cols, **kwargs):
    """
    对每个超参数分别调用 plot_metric_curves，生成多张曲线图。

    参数:
        data : pandas.DataFrame
            包含所有列的数据框。
        param_cols : list of str
            所有超参数列名。
        metric_cols : list of str
            指标列名列表。
        **kwargs : 传递给 plot_metric_curves 的其他参数。
    """
    for param in param_cols:
        print(f"绘制超参数: {param}")
        plot_metric_curves(data, param, metric_cols, **kwargs)


#
if __name__ == "__main__":

    data = pd.DataFrame({
        'Number of Hyperedges': [1, 5, 16, 32, 48, 64, 80],  # 超参数值
        'ACC': [52.72, 52.69, 54.32, 55.63, 53.47, 51.78,50.80],
        'PRE': [52.37, 53.41, 54.02, 54.58, 53.87, 52.35, 51.04],
        'F1': [60.61, 62.54, 62.76, 63.01, 61.75, 61.24, 60.33],
        'AUC': [50.46, 51.07, 53.65, 56.32, 55.18, 52.72, 50.96]
    })

    # 定义超参数列和指标列
    param_cols = ['Number of Hyperedges']
    metric_cols = ['ACC', 'PRE', 'F1', 'AUC']

    # 调用函数绘制曲线（针对 learning_rate）
    plot_metric_curves(data, param_col='Number of Hyperedges', metric_cols=metric_cols,
                       title='Sensitivity of Four Metrics to DJIA',
                       xlabel='Number of Hyperedges', ylabel='DJIA Score',
                       errorbar=True)

    # 如果有多个超参数，可以使用 plot_all_params 批量绘制
    # plot_all_params(data, param_cols, metric_cols)
if __name__ == "__main__":

    data = pd.DataFrame({
        'Number of Hyperedges': [1, 16, 32, 48, 64, 80, 96],  # 超参数值
        'ACC': [53.32, 52.14, 53.76, 51.47, 54.58, 51.83,50.03],
        'PRE': [52.60, 53.94, 54.05, 51.53, 54.13, 52.02, 50.45],
        'F1': [38.36, 45.19, 48.52, 40.25, 49.73, 40.03, 38.20],
        'AUC': [50.32, 51.59, 53.12, 54.11, 55.08, 50.95, 50.47]
    })

    # 定义超参数列和指标列
    param_cols = ['Number of Hyperedges']
    metric_cols = ['ACC', 'PRE', 'F1', 'AUC']

    # 调用函数绘制曲线
    plot_metric_curves(data, param_col='Number of Hyperedges', metric_cols=metric_cols,
                       title='Sensitivity of Four Metrics to HSI',
                       xlabel='Number of Hyperedges', ylabel='HSI Score',
                       errorbar=True)

if __name__ == "__main__":

    data = pd.DataFrame({
        'Number of Hyperedges': [1, 16, 32, 48, 64, 80, 96],
        'ACC': [49.23, 50.07, 53.48, 54.64, 55.13, 52.51,51.93],
        'PRE': [51.01, 51.69, 53.42, 53.20, 54.38, 52.66, 51.29],
        'F1': [63.25, 62.75, 63.94, 64.43, 65.88, 62.57, 60.61],
        'AUC': [50.27, 50.89, 52.94, 53.75, 55.03, 52.43, 52.67]
    })

    # 定义超参数列和指标列
    param_cols = ['Number of Hyperedges']
    metric_cols = ['ACC', 'PRE', 'F1', 'AUC']

    # 调用函数绘制曲线（针对 learning_rate）
    plot_metric_curves(data, param_col='Number of Hyperedges', metric_cols=metric_cols,
                       title='Sensitivity of Four Metrics to NASDAQ',
                       xlabel='Number of Hyperedges', ylabel='NASDAQ Score',
                       errorbar=True)
if __name__ == "__main__":

    data = pd.DataFrame({
        'Number of Hyperedges': [1, 16, 32, 48, 64, 80, 96],  # 超参数值
        'ACC': [53.41, 53.75, 54.62, 53.29, 55.07, 51.94,50.77],
        'PRE': [51.62, 51.47, 53.54, 53.27, 54.68, 52.39, 51.72],
        'F1': [30.27, 32.62, 39.90, 38.54, 44.83, 34.61, 33.08],
        'AUC': [52.81, 52.57, 53.49, 54.37, 55.23, 52.28, 50.79]
    })

    # 定义超参数列和指标列
    param_cols = ['Number of Hyperedges']
    metric_cols = ['ACC', 'PRE', 'F1', 'AUC']

    # 调用函数绘制曲线（针对 learning_rate）
    plot_metric_curves(data, param_col='Number of Hyperedges', metric_cols=metric_cols,
                       title='Sensitivity of Four Metrics to CSI300',
                       xlabel='Number of Hyperedges', ylabel='CSI300 Score',
                       errorbar=True)
