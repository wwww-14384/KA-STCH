# #
# # import torch
# # obj = torch.load("/home/user/dwy/KA-STCH-main/KA-STCH-main/djia_weight.pt", map_location="cpu")
# # print(type(obj))
# # if isinstance(obj, torch.Tensor):
# #     print("tensor shape", obj.shape)
# # elif isinstance(obj, dict):
# #     print("dict keys:", list(obj.keys()))
# # import torch
# # import pandas as pd
# #
# # ckpt = torch.load("/home/user/dwy/KA-STCH-main/KA-STCH-main/djia_weight.pt",
# #                   map_location="cpu", weights_only=True)
# #
# # rows = []
# # for name, weight in ckpt.items():
# #     if isinstance(weight, torch.Tensor):
# #         w = weight.detach().cpu().numpy().flatten()
# #         for i, v in enumerate(w):
# #             rows.append({"layer": name, "index": i, "value": float(v)})
# #
# # pd.DataFrame(rows).to_csv("/home/user/dwy/KA-STCH-main/KA-STCH-main/djia_all_weights.csv", index=False)
# # print(f"完成，共 {len(rows)} 个参数值")
#
#
# import torch
# import pandas as pd
# import os
#
# pt_path = "/home/user/dwy/KA-STCH-main/KA-STCH-main/djia_alpha158_alpha360.pt"
# out_dir = "/home/user/dwy/KA-STCH-main/KA-STCH-main/djia_alpha_csv"
# os.makedirs(out_dir, exist_ok=True)
#
# # weights_only=True 消警告，纯张量安全
# tensor = torch.load(pt_path, map_location="cpu", weights_only=True)
# print("原始 shape:", tensor.shape)  # [30, 1257, 462]
#
# arr = tensor.numpy()
# n_stock, n_day, n_feat = arr.shape
#
# # ========== 方式1：每只股票一个 csv（推荐，1257行×462列）==========
# for i in range(n_stock):
#     df = pd.DataFrame(arr[i])  # [1257, 462]
#     df.columns = [f"feat_{j}" for j in range(n_feat)]
#     df.index.name = "day"
#     df.to_csv(os.path.join(out_dir, f"stock_{i:02d}.csv"))
#
# print(f"方式1完成：{n_stock} 个股票csv，每个 {n_day}行×{n_feat}列")
#
# # ========== 方式2：合并成一个长表（30*1257=37710行，带stock和day索引）==========
# rows = []
# for i in range(n_stock):
#     df = pd.DataFrame(arr[i])
#     df.insert(0, "day", range(n_day))
#     df.insert(0, "stock", i)
#     rows.append(df)
# merged = pd.concat(rows, ignore_index=True)
# merged.columns = ["stock", "day"] + [f"feat_{j}" for j in range(n_feat)]
# merged.to_csv(os.path.join(out_dir, "all_stocks_merged.csv"), index=False)
#
# print(f"方式2完成：合并表 {merged.shape}，保存在 all_stocks_merged.csv")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 假设你已经有了 H_local (600, 32) 和股票代码列表 stock_codes (长度600)
# 这里只取10只股票对应的行
# selected = ['AAPL', 'MSFT', 'INTC', 'JPM', 'GS', 'AXP', 'XOM', 'CVX', 'MCD', 'KO']
# # 注意：你需要根据你的 stock_codes 顺序找到这些股票的索引
# # 示例：假设 stock_codes 是一个 numpy 数组
# stock_codes = np.array([...])  # 你的实际股票代码数组
# idx = [np.where(stock_codes == s)[0][0] for s in selected]
#
# H_sub = H_local[idx, :]   # shape (10, 32)
#
# # 转换为 DataFrame 便于聚类
# H_df = pd.DataFrame(H_sub, index=selected, columns=[f'HE{j}' for j in range(H_sub.shape[1])])
#
# # 1) 聚类热图：行=股票，列=超边
# plt.figure(figsize=(10, 5))
# sns.clustermap(H_df, cmap='viridis', col_cluster=True, row_cluster=True,
#                cbar_kws={'label': 'Association Strength'})
# plt.suptitle('Causal Hyperedge Association (DJIA Subset)', y=1.02)
# plt.savefig('djia_subset_clustermap.png', dpi=300, bbox_inches='tight')
# plt.close()
#
# # 2) 股票-股票关联矩阵（基于超边共现）
# cooc = H_df @ H_df.T   # 10x10 共现矩阵
# cooc_norm = cooc / cooc.max().max()  # 归一化
#
# plt.figure(figsize=(8, 6))
# sns.heatmap(cooc_norm, annot=True, fmt='.2f', cmap='Blues',
#             xticklabels=selected, yticklabels=selected,
#             cbar_kws={'label': 'Normalized Co-occurrence'})
# plt.title('Stock Co-occurrence within Causal Hyperedges')
# plt.xticks(rotation=45)
# plt.yticks(rotation=0)
# plt.tight_layout()
# plt.savefig('djia_subset_cooccurrence.png', dpi=300)
# plt.show()

# import yfinance as yf
#
# # 道指 ETF 或指数代码：^DJI 或 DIA（道指 ETF）
# dow_ticker = yf.Ticker("^DJI")
# # 通过 ETF DIA 的持仓获取成分股（更可靠）
# dia = yf.Ticker("DIA")
# # 获取持仓数据
# holdings = dia.info.get('holdings', None)
# if holdings is None:
#     # 若无法获取持仓，退而求其次使用硬编码列表
#     pass
# else:
#     # holdings 可能返回字典，包含股票代码列表
#     pass


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置美观的绘图风格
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


# ==============================
# 请在此处填写您的数据
# ==============================
if __name__ == "__main__":
    # 示例：假设超参数为 learning_rate，指标为 accuracy, precision, recall, f1
    # 请将下面的列表替换为您的真实数据。
    # 注意：每个超参数值可以有多行（重复实验），函数会自动计算均值和标准差。
    data = pd.DataFrame({
        'Number of Hyperedges': [1, 5, 16, 32, 48, 64, 80],  # 超参数值
        'ACC': [52.72, 52.69, 54.32, 55.63, 53.47, 51.78,50.80],
        'PRE': [52.37, 53.41, 54.02, 54.58, 53.87, 52.35, 51.04],
        'F1': [60.61, 62.54, 62.76, 63.01, 61.75, 61.24, 60.33],
        'AUC': [50.46, 51.07, 53.65, 56.32, 55.18, 52.72, 50.96]
    })

    # 定义超参数列和指标列
    param_cols = ['Number of Hyperedges']  # 如果有多个超参数，可以添加
    metric_cols = ['ACC', 'PRE', 'F1', 'AUC']  # 四个指标

    # 调用函数绘制曲线（针对 learning_rate）
    plot_metric_curves(data, param_col='Number of Hyperedges', metric_cols=metric_cols,
                       title='Sensitivity of Four Metrics to DJIA',
                       xlabel='Number of Hyperedges', ylabel='DJIA Score',
                       errorbar=True)

    # 如果有多个超参数，可以使用 plot_all_params 批量绘制
    # plot_all_params(data, param_cols, metric_cols)
if __name__ == "__main__":
    # 示例：假设超参数为 learning_rate，指标为 accuracy, precision, recall, f1
    # 请将下面的列表替换为您的真实数据。
    # 注意：每个超参数值可以有多行（重复实验），函数会自动计算均值和标准差。
    data = pd.DataFrame({
        'Number of Hyperedges': [1, 5, 16, 32, 48, 64, 80],  # 超参数值
        'ACC': [53.32, 52.14, 53.76, 54.58, 51.47, 51.83,50.03],
        'PRE': [52.60, 53.94, 54.05, 54.13, 51.53, 52.02, 50.45],
        'F1': [38.36, 45.19, 48.52, 49.73, 40.25, 40.03, 38.20],
        'AUC': [50.32, 51.59, 53.12, 55.08, 54.11, 50.95, 50.47]
    })

    # 定义超参数列和指标列
    param_cols = ['Number of Hyperedges']  # 如果有多个超参数，可以添加
    metric_cols = ['ACC', 'PRE', 'F1', 'AUC']  # 四个指标

    # 调用函数绘制曲线（针对 learning_rate）
    plot_metric_curves(data, param_col='Number of Hyperedges', metric_cols=metric_cols,
                       title='Sensitivity of Four Metrics to HSI',
                       xlabel='Number of Hyperedges', ylabel='HSI Score',
                       errorbar=True)

if __name__ == "__main__":
    # 示例：假设超参数为 learning_rate，指标为 accuracy, precision, recall, f1
    # 请将下面的列表替换为您的真实数据。
    # 注意：每个超参数值可以有多行（重复实验），函数会自动计算均值和标准差。
    data = pd.DataFrame({
        'Number of Hyperedges': [1, 5, 16, 32, 48, 64, 80],  # 超参数值
        'ACC': [49.23, 50.07, 53.48, 55.13, 54.64, 52.51,51.93],
        'PRE': [51.01, 51.69, 53.42, 54.38, 53.20, 52.66, 51.29],
        'F1': [63.25, 62.75, 63.94, 65.88, 64.43, 62.57, 60.61],
        'AUC': [50.27, 50.89, 52.94, 55.03, 53.75, 52.43, 52.67]
    })

    # 定义超参数列和指标列
    param_cols = ['Number of Hyperedges']  # 如果有多个超参数，可以添加
    metric_cols = ['ACC', 'PRE', 'F1', 'AUC']  # 四个指标

    # 调用函数绘制曲线（针对 learning_rate）
    plot_metric_curves(data, param_col='Number of Hyperedges', metric_cols=metric_cols,
                       title='Sensitivity of Four Metrics to NASDAQ',
                       xlabel='Number of Hyperedges', ylabel='NASDAQ Score',
                       errorbar=True)
if __name__ == "__main__":
    # 示例：假设超参数为 learning_rate，指标为 accuracy, precision, recall, f1
    # 请将下面的列表替换为您的真实数据。
    # 注意：每个超参数值可以有多行（重复实验），函数会自动计算均值和标准差。
    data = pd.DataFrame({
        'Number of Hyperedges': [1, 5, 16, 32, 48, 64, 80],  # 超参数值
        'ACC': [53.41, 53.75, 54.62, 55.07, 53.29, 51.94,50.77],
        'PRE': [51.62, 51.47, 53.54, 54.68, 53.27, 52.39, 51.72],
        'F1': [30.27, 32.62, 39.90, 44.83, 38.54, 34.61, 33.08],
        'AUC': [52.81, 52.57, 53.49, 55.23, 54.37, 52.28, 50.79]
    })

    # 定义超参数列和指标列
    param_cols = ['Number of Hyperedges']  # 如果有多个超参数，可以添加
    metric_cols = ['ACC', 'PRE', 'F1', 'AUC']  # 四个指标

    # 调用函数绘制曲线（针对 learning_rate）
    plot_metric_curves(data, param_col='Number of Hyperedges', metric_cols=metric_cols,
                       title='Sensitivity of Four Metrics to CSI300',
                       xlabel='Number of Hyperedges', ylabel='CSI300 Score',
                       errorbar=True)


# -*- coding: utf-8 -*-
"""
超参数敏感性分析可视化脚本（多指标版本）
========================================
每个超参数子图上绘制 4 条曲线，分别对应 4 种评估指标。

使用方法：
  1. 在下方 "===== 数据填写区 =====" 中填入你的实验结果
  2. 运行脚本，图片自动保存到当前目录

依赖：pip install matplotlib seaborn numpy pandas
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from matplotlib.ticker import MaxNLocator

# ============================================================
# 全局样式配置
# ============================================================
mpl.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 12,
    'axes.titlesize': 15,
    'axes.titleweight': 'bold',
    'axes.labelsize': 13,
    'axes.linewidth': 1.2,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 10.5,
    'legend.framealpha': 0.92,
    'legend.edgecolor': '#cccccc',
    'figure.dpi': 150,
    'savefig.dpi': 200,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
})

# 四条曲线的配色 + 标记（学术风格，色盲友好，区分度高）
CURVE_STYLES = [
    {'color': '#2E86AB', 'marker': 'o', 'label': 'Accuracy'},
    {'color': '#E63946', 'marker': 's', 'label': 'AUC'},
    {'color': '#06A77D', 'marker': '^', 'label': 'F1-Score'},
    {'color': '#F4A261', 'marker': 'D', 'label': 'Precision'},
]
# 如果你的指标名称不同，直接修改上面的 label 即可

CMAP_HEATMAP = 'RdYlGn_r'


# ============================================================
# ===== 数据填写区（修改这里即可）=====
# ============================================================

# ——————————————————————————————————————————————
# 单参数敏感性：每个参数对应 4 个指标的取值列表
#   metrics 中的 key 顺序与 CURVE_STYLES 一一对应
# ——————————————————————————————————————————————
SINGLE_PARAM_DATA = {
    "learning_rate": {
        "values": [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2],
        "metrics": {
            "Accuracy":  [0.782, 0.835, 0.867, 0.871, 0.849, 0.791],
            "AUC":       [0.812, 0.858, 0.889, 0.893, 0.872, 0.815],
            "F1-Score":  [0.761, 0.818, 0.852, 0.857, 0.833, 0.772],
            "Precision": [0.773, 0.826, 0.859, 0.864, 0.841, 0.780],
        },
        "xlabel": "Learning Rate",
        "log_x": True,
    },
    "hidden_dim": {
        "values": [32, 64, 128, 256, 512],
        "metrics": {
            "Accuracy":  [0.821, 0.853, 0.871, 0.875, 0.869],
            "AUC":       [0.845, 0.872, 0.890, 0.895, 0.888],
            "F1-Score":  [0.803, 0.838, 0.858, 0.862, 0.855],
            "Precision": [0.815, 0.847, 0.865, 0.870, 0.863],
        },
        "xlabel": "Hidden Dimension",
        "log_x": False,
    },
    "dropout": {
        "values": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        "metrics": {
            "Accuracy":  [0.842, 0.861, 0.871, 0.868, 0.855, 0.837],
            "AUC":       [0.863, 0.880, 0.891, 0.887, 0.874, 0.856],
            "F1-Score":  [0.825, 0.847, 0.858, 0.854, 0.840, 0.821],
            "Precision": [0.836, 0.855, 0.865, 0.861, 0.848, 0.830],
        },
        "xlabel": "Dropout Rate",
        "log_x": False,
    },
    "num_layers": {
        "values": [1, 2, 3, 4, 5],
        "metrics": {
            "Accuracy":  [0.838, 0.871, 0.865, 0.852, 0.831],
            "AUC":       [0.860, 0.891, 0.884, 0.871, 0.850],
            "F1-Score":  [0.820, 0.858, 0.851, 0.837, 0.815],
            "Precision": [0.831, 0.865, 0.859, 0.845, 0.824],
        },
        "xlabel": "Number of Layers",
        "log_x": False,
    },
    # 继续添加更多参数...
}

# ——————————————————————————————————————————————
# 双参数交互热力图（以主指标为例，可自行修改 matrix）
# ——————————————————————————————————————————————
DUAL_PARAM_DATA = {
    "lr_vs_dropout": {
        "param_x": "Learning Rate",
        "param_y": "Dropout",
        "x_values": [1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
        "y_values": [0.0, 0.1, 0.2, 0.3, 0.4],
        "matrix": [
            [0.782, 0.815, 0.835, 0.828, 0.801],
            [0.795, 0.842, 0.861, 0.853, 0.822],
            [0.801, 0.853, 0.871, 0.865, 0.835],
            [0.790, 0.841, 0.868, 0.859, 0.828],
            [0.772, 0.820, 0.855, 0.844, 0.810],
        ],
        "metric_name": "Accuracy",
    },
    "hidden_dim_vs_layers": {
        "param_x": "Hidden Dimension",
        "param_y": "Num Layers",
        "x_values": [64, 128, 256, 512],
        "y_values": [1, 2, 3, 4],
        "matrix": [
            [0.821, 0.835, 0.842, 0.838],
            [0.853, 0.871, 0.875, 0.869],
            [0.841, 0.865, 0.868, 0.860],
            [0.825, 0.852, 0.855, 0.847],
        ],
        "metric_name": "Accuracy",
    },
}

# ============================================================
# ===== 绘图函数（无需修改）=====
# ============================================================

def plot_single_param_sensitivity(data_dict, curve_styles,
                                  save_path="single_param_sensitivity.png"):
    """每个超参数子图上绘制多条曲线（多指标），共享横纵轴"""
    n_params = len(data_dict)
    n_cols = 2
    n_rows = int(np.ceil(n_params / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5.5 * n_rows))
    axes = np.atleast_2d(axes).flatten()

    # 全局 y 范围统一，便于跨子图比较
    all_vals = []
    for info in data_dict.values():
        for vals in info["metrics"].values():
            all_vals.extend(vals)
    global_min, global_max = min(all_vals), max(all_vals)
    y_margin = (global_max - global_min) * 0.12

    for idx, (param_name, info) in enumerate(data_dict.items()):
        ax = axes[idx]
        x = np.array(info["values"])
        metric_names = list(info["metrics"].keys())

        for ci, mname in enumerate(metric_names):
            y = np.array(info["metrics"][mname])
            style = curve_styles[ci % len(curve_styles)]
            ax.plot(x, y, color=style['color'],
                    linewidth=2.2, marker=style['marker'],
                    markersize=7, markerfacecolor='white',
                    markeredgewidth=2, markeredgecolor=style['color'],
                    label=style.get('label', mname), zorder=3)
            # 空心圆标注每条曲线的最优点
            best_i = np.argmax(y)
            ax.scatter(x[best_i], y[best_i], s=130,
                       facecolor='none', edgecolor=style['color'],
                       linewidth=2, zorder=4)

        ax.set_xlabel(info["xlabel"])
        ax.set_ylabel("Metric Value")
        ax.set_title(f'Sensitivity: {info["xlabel"]}')
        if info.get("log_x", False):
            ax.set_xscale('log')
        ax.set_ylim(global_min - y_margin, global_max + y_margin)
        ax.legend(loc='best', ncol=2 if len(metric_names) > 2 else 1)

    for idx in range(n_params, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[OK] 单参数多指标敏感性图已保存: {save_path}")


def plot_dual_param_heatmap(data_dict, save_path="dual_param_heatmap.png"):
    """双参数交互热力图"""
    n_plots = len(data_dict)
    n_cols = min(2, n_plots)
    n_rows = int(np.ceil(n_plots / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7.5 * n_cols, 5.8 * n_rows))
    axes = np.atleast_2d(axes).flatten()

    for idx, (plot_name, info) in enumerate(data_dict.items()):
        ax = axes[idx]
        matrix = np.array(info["matrix"])
        x_labels = [str(v) for v in info["x_values"]]
        y_labels = [str(v) for v in info["y_values"]]

        sns.heatmap(matrix, annot=True, fmt='.4f', cmap=CMAP_HEATMAP,
                    xticklabels=x_labels, yticklabels=y_labels,
                    linewidths=0.8, linecolor='white',
                    cbar_kws={'label': info["metric_name"], 'shrink': 0.85},
                    ax=ax, annot_kws={'size': 10, 'weight': 'bold'})

        ax.set_xlabel(info["param_x"])
        ax.set_ylabel(info["param_y"])
        ax.set_title(f'Interaction: {info["param_x"]} vs {info["param_y"]}')
        ax.tick_params(axis='x', rotation=0)
        ax.tick_params(axis='y', rotation=0)

        best_pos = np.unravel_index(np.argmax(matrix), matrix.shape)
        rect = plt.Rectangle((best_pos[1], best_pos[0]), 1, 1,
                             fill=False, edgecolor='#1D3557',
                             linewidth=3, linestyle='-')
        ax.add_patch(rect)

    for idx in range(n_plots, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[OK] 双参数热力图已保存: {save_path}")


def plot_sensitivity_ranking(data_dict, curve_styles,
                             save_path="sensitivity_ranking.png"):
    """多指标敏感性排序分组条形图"""
    param_labels = []
    metric_sens = {cs['label']: [] for cs in curve_styles}

    for param_name, info in data_dict.items():
        param_labels.append(info["xlabel"])
        for ci, (mname, vals) in enumerate(info["metrics"].items()):
            y = np.array(vals)
            sens = (y.max() - y.min()) / y.mean() if y.mean() != 0 else 0
            label = curve_styles[ci % len(curve_styles)]['label']
            metric_sens[label].append(sens)

    n_params = len(param_labels)
    n_metrics = len(curve_styles)
    x = np.arange(n_params)
    bar_width = 0.8 / n_metrics

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for mi, cs in enumerate(curve_styles):
        label = cs['label']
        offsets = x + (mi - n_metrics / 2 + 0.5) * bar_width
        bars = ax.bar(offsets, metric_sens[label], bar_width,
                      color=cs['color'], edgecolor='white', linewidth=1.2,
                      label=label)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.001,
                    f'{h:.3f}', ha='center', va='bottom', fontsize=8.5,
                    color='#333333')

    ax.set_xlabel('Hyperparameter')
    ax.set_ylabel('Sensitivity  (range / mean)')
    ax.set_title('Hyperparameter Sensitivity Ranking by Metric')
    ax.set_xticks(x)
    ax.set_xticklabels(param_labels, rotation=15, ha='right')
    ax.legend(title='Metric', loc='upper left')
    ax.set_ylim(0, max(max(v) for v in metric_sens.values()) * 1.2)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[OK] 多指标敏感性排序图已保存: {save_path}")


def generate_summary_table(single_data, dual_data, curve_styles,
                           save_path="sensitivity_summary.csv"):
    """生成汇总表格CSV"""
    rows = []
    for param_name, info in single_data.items():
        for ci, (mname, vals) in enumerate(info["metrics"].items()):
            y = np.array(vals)
            best_idx = np.argmax(y)
            label = curve_styles[ci % len(curve_styles)]['label']
            rows.append({
                "param_type": "single",
                "param_name": info["xlabel"],
                "metric": label,
                "best_value": info["values"][best_idx],
                "best_metric": round(y[best_idx], 6),
                "metric_range": round(y.max() - y.min(), 6),
                "sensitivity": round((y.max() - y.min()) / y.mean(), 6) if y.mean() else 0,
            })

    for plot_name, info in dual_data.items():
        matrix = np.array(info["matrix"])
        best_pos = np.unravel_index(np.argmax(matrix), matrix.shape)
        rows.append({
            "param_type": "dual",
            "param_name": f'{info["param_x"]} x {info["param_y"]}',
            "metric": info["metric_name"],
            "best_value": f'x={info["x_values"][best_pos[1]]}, y={info["y_values"][best_pos[0]]}',
            "best_metric": round(matrix.max(), 6),
            "metric_range": round(matrix.max() - matrix.min(), 6),
            "sensitivity": round((matrix.max() - matrix.min()) / matrix.mean(), 6) if matrix.mean() else 0,
        })

    df = pd.DataFrame(rows)
    df.to_csv(save_path, index=False)
    print(f"[OK] 汇总表已保存: {save_path}")
    print("\n" + df.to_string(index=False))
    return df


# ============================================================
# ===== 主程序 =====
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  超参数敏感性分析（多指标版本）")
    print("=" * 60)

    plot_single_param_sensitivity(SINGLE_PARAM_DATA, CURVE_STYLES,
                                  "single_param_sensitivity.png")
    plot_dual_param_heatmap(DUAL_PARAM_DATA, "dual_param_heatmap.png")
    plot_sensitivity_ranking(SINGLE_PARAM_DATA, CURVE_STYLES,
                             "sensitivity_ranking.png")
    generate_summary_table(SINGLE_PARAM_DATA, DUAL_PARAM_DATA, CURVE_STYLES,
                           "sensitivity_summary.csv")

    print("\n" + "=" * 60)
    print("  全部分析完成！生成文件：")
    print("    - single_param_sensitivity.png  (每子图4条曲线)")
    print("    - dual_param_heatmap.png")
    print("    - sensitivity_ranking.png       (分组条形图)")
    print("    - sensitivity_summary.csv")
    print("=" * 60)

