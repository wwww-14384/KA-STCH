from torch import nn
from F2DAttn import SelfAttention2D_F
from S2DAttn import SelfAttention2D_N
from Hypergraph import GenerateLocalHypergraph, GenerateGlobalHypergraph
from MAGE import MambaMoEGRUAttentionBlock
import torch
from torch.nn.modules.linear import Linear
from torch.nn.modules.dropout import Dropout
from torch.nn.modules.normalization import LayerNorm
import math

class SAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super().__init__()

        self.d_model = d_model
        self.nhead = nhead
        self.temperature = math.sqrt(self.d_model / nhead)

        self.qtrans = nn.Linear(d_model, d_model, bias=False)
        self.ktrans = nn.Linear(d_model, d_model, bias=False)
        self.vtrans = nn.Linear(d_model, d_model, bias=False)

        attn_dropout_layer = []
        for i in range(nhead):
            attn_dropout_layer.append(Dropout(p=dropout))
        self.attn_dropout = nn.ModuleList(attn_dropout_layer)

        # input LayerNorm
        self.norm1 = LayerNorm(d_model, eps=1e-5)

        # FFN layerNorm
        self.norm2 = LayerNorm(d_model, eps=1e-5)
        self.ffn = nn.Sequential(
            Linear(d_model, d_model),
            nn.ReLU(),
            Dropout(p=dropout),
            Linear(d_model, d_model),
            Dropout(p=dropout)
        )

    def forward(self, x):
        if isinstance(x, tuple):
            x = x[0]
        x = self.norm1(x)
        q = self.qtrans(x).transpose(0, 1)
        k = self.ktrans(x).transpose(0, 1)
        v = self.vtrans(x).transpose(0, 1)

        dim = int(self.d_model / self.nhead)
        att_output = []
        attn_matrix = torch.softmax(torch.matmul(q, k.transpose(1, 2)) / self.temperature, dim=-1)
        for i in range(self.nhead):
            if i == self.nhead - 1:
                qh = q[:, :, i * dim:]
                kh = k[:, :, i * dim:]
                vh = v[:, :, i * dim:]
            else:
                qh = q[:, :, i * dim:(i + 1) * dim]
                kh = k[:, :, i * dim:(i + 1) * dim]
                vh = v[:, :, i * dim:(i + 1) * dim]

            atten_ave_matrixh = torch.softmax(torch.matmul(qh, kh.transpose(1, 2)) / self.temperature, dim=-1)

            if self.attn_dropout:
                atten_ave_matrixh = self.attn_dropout[i](atten_ave_matrixh)
            att_output.append(torch.matmul(atten_ave_matrixh, vh).transpose(0, 1))
        att_output = torch.concat(att_output, dim=-1)

        # FFN
        xt = x + att_output
        xt = self.norm2(xt)
        att_output = xt + self.ffn(xt)

        return att_output, attn_matrix


class TAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.qtrans = nn.Linear(d_model, d_model, bias=False)
        self.ktrans = nn.Linear(d_model, d_model, bias=False)
        self.vtrans = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = []
        if dropout > 0:
            for i in range(nhead):
                self.attn_dropout.append(Dropout(p=dropout))
            self.attn_dropout = nn.ModuleList(self.attn_dropout)

        # input LayerNorm
        self.norm1 = LayerNorm(d_model, eps=1e-5)
        # FFN layerNorm
        self.norm2 = LayerNorm(d_model, eps=1e-5)
        # FFN
        self.ffn = nn.Sequential(
            Linear(d_model, d_model),
            nn.ReLU(),
            Dropout(p=dropout),
            Linear(d_model, d_model),
            Dropout(p=dropout)
        )

    def forward(self, x):
        x = self.norm1(x)
        q = self.qtrans(x)
        k = self.ktrans(x)
        v = self.vtrans(x)

        dim = int(self.d_model / self.nhead)
        att_output = []
        t_matrix = torch.softmax(torch.matmul(q, k.transpose(1, 2)), dim=-1)
        for i in range(self.nhead):
            if i == self.nhead - 1:
                qh = q[:, :, i * dim:]
                kh = k[:, :, i * dim:]
                vh = v[:, :, i * dim:]
            else:
                qh = q[:, :, i * dim:(i + 1) * dim]
                kh = k[:, :, i * dim:(i + 1) * dim]
                vh = v[:, :, i * dim:(i + 1) * dim]
            atten_ave_matrixh = torch.softmax(torch.matmul(qh, kh.transpose(1, 2)), dim=-1)

            if self.attn_dropout:
                atten_ave_matrixh = self.attn_dropout[i](atten_ave_matrixh)
            att_output.append(torch.matmul(atten_ave_matrixh, vh))
        att_output = torch.concat(att_output, dim=-1)

        # FFN
        xt = x + att_output
        xt = self.norm2(xt)
        att_output = xt + self.ffn(xt)

        return att_output, t_matrix


class Gate(nn.Module):
    def __init__(self, d_input, d_output, beta=1.0):
        super().__init__()
        self.trans = nn.Linear(d_input, d_output)
        self.d_output = d_output
        self.t = beta

    def forward(self, gate_input):
        output = self.trans(gate_input)
        output = torch.softmax(output / self.t, dim=-1)
        return self.d_output * output


class TemporalAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.trans = nn.Linear(d_model, d_model, bias=False)

    def forward(self, z):
        h = self.trans(z)  # [N, T, D]
        query = h[:, -1, :].unsqueeze(-1)
        lam = torch.matmul(h, query).squeeze(-1)  # [N, T, D] --> [N, T]
        lam = torch.softmax(lam, dim=1).unsqueeze(1)

        output = torch.matmul(lam, z).squeeze(1)  # [N, 1, T], [N, T, D] --> [N, 1, D]
        return output

class KASTCH(nn.Module):
    def __init__(self, N, T, F, dim, num_MAGE, num_experts,
                 num_heads_mha, num_F2DAttn, num_channels,
                 num_heads_CausalMHA, num_TCH, TopK, M1,
                 num_S2DAttn, num_GPH, M2, device, dropout=0.1):
        super().__init__()

        self.embedding = nn.Sequential(
            nn.Linear(F, F),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(F, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            )

        self.mambamoegrumha = MambaMoEGRUAttentionBlock(
            T=T,
            dim=dim,
            depth=num_MAGE,
            d_state=16,
            dropout = dropout,
            m_expand = 4,
            num_experts = num_experts,
            gru_layer = 1,
            gru_bidirectional = False,
            num_heads_mha = num_heads_mha)

        self.SelfAttention2D_F = SelfAttention2D_F(N=N, T=T, F=dim, N_dim=num_channels, D=T,
                                                   num_SelfAttention2D_Block_F=num_F2DAttn,
                                                   dropout=dropout)

        self.SelfAttention2D_N = SelfAttention2D_N(N=N, T=T, F=dim, T_dim=num_channels, D=dim,
                                                   num_SelfAttention2D_Block_N=num_S2DAttn, dropout=dropout)

        self.LocalHypergraph = GenerateLocalHypergraph(N=N, T=T, F=dim, num_heads_CausalMHA=num_heads_CausalMHA,
                                                       Kn=TopK, num_Local_HGConv=num_TCH,
                                                       num_local_hyperedge=M1, dropout=dropout,device = device)

        self.GlobalHypergraph = GenerateGlobalHypergraph(T=T, F=dim, num_global_hyperedge=M2,
                                                         num_Global_HGConv=num_GPH, dropout=dropout)
        # FFN output
        self.output = nn.Sequential(
            nn.LayerNorm(T*dim),
            nn.Linear(T*dim, T*dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(T*dim, 2),
        )
        self.tattn = TAttention(d_model=32, nhead=2, dropout=0.1)

        self.sattn = SAttention(d_model=32, nhead=2, dropout=0.1)
        self.tempattn = TemporalAttention(d_model=32)


    def forward(self, x):
        if isinstance(x, tuple):
            x = x[0]
        x = self.embedding(x)

        if isinstance(x, tuple):
            x = torch.stack(x)
        x = self.tattn(x)
        if isinstance(x, tuple):
            x = x[0]


        x = self.sattn(x)
        # 4. 恢复形状

        # x = self.mambamoegrumha(x)
        if isinstance(x, tuple):
            x = x[0]



        x, att_scores_F = self.SelfAttention2D_F(x)

        x, attn_weights_TN_topK, H_local = self.LocalHypergraph(x)

        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import seaborn as sns
        from itertools import combinations
        from collections import Counter
        import os

        # 全局设置
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        def binarize_hypergraph(H, threshold=None, topk=None):
            """将连续关联矩阵 H 二值化"""
            if topk is not None:
                H_bin = np.zeros_like(H, dtype=bool)
                for j in range(H.shape[1]):
                    idx = np.argsort(H[:, j])[::-1][:topk]
                    H_bin[idx, j] = True
                return H_bin
            if threshold is not None:
                return H > threshold
            return H != 0

        def save_fig(fig, filename, dpi=300):
            fig.savefig(filename, dpi=dpi, bbox_inches='tight')
            plt.close(fig)

        def analyze_and_export(H_local, attn_weights_TN_topK, industry_labels=None,
                               save_dir='./hypergraph_analysis', save_prefix='causal_hyper',
                               H_threshold=None, H_topk=None):
            """
            H_local: (N, M) 关联矩阵
            attn_weights_TN_topK: (N, N) 普通注意力矩阵
            industry_labels: 可选，长度 N
            """
            os.makedirs(save_dir, exist_ok=True)
            prefix = save_prefix + '_' if save_prefix else ''

            # ---------- 数据准备 ----------
            H = H_local.detach().cpu().numpy() if hasattr(H_local, 'detach') else np.asarray(H_local)
            A = attn_weights_TN_topK.detach().cpu().numpy() if hasattr(attn_weights_TN_topK, 'detach') else np.asarray(
                attn_weights_TN_topK)
            N, M = H.shape

            # 二值化矩阵（用于计数）
            H_bin = binarize_hypergraph(H, threshold=H_threshold, topk=H_topk)

            # ---------- 1. 超边指标计算 ----------
            edge_ids = np.arange(M)
            orders = H_bin.sum(axis=0).astype(int)  # 每条超边的节点数
            total_strength = H.sum(axis=0)  # 权重总和
            mean_strength = total_strength / np.maximum(orders, 1)  # 平均权重（按非零节点数）
            max_strength = H.max(axis=0)  # 最大权重
            # 排序：按 total_strength 降序
            rank = np.argsort(np.argsort(-total_strength)) + 1  # 1为最高

            edge_df = pd.DataFrame({
                'edge_id': edge_ids,
                'order': orders,
                'total_strength': total_strength,
                'mean_strength': mean_strength,
                'max_strength': max_strength,
                'rank': rank
            })
            edge_df.to_csv(os.path.join(save_dir, f'{prefix}hyperedge_metrics.csv'), index=False)
            print("已保存超边指标 CSV 文件：", os.path.join(save_dir, f'{prefix}hyperedge_metrics.csv'))

            # ---------- 2. 节点指标计算 ----------
            node_ids = np.arange(N)
            hyperedge_degree = H_bin.sum(axis=1).astype(int)  # 节点所属超边数
            weighted_degree = H.sum(axis=1)  # 节点加权度（所有超边权重之和）
            # 平均关联强度：按非零超边计算平均值，避免零值影响
            nonzero_counts = H_bin.sum(axis=1).astype(float)
            mean_association = np.divide(weighted_degree, nonzero_counts,
                                         out=np.zeros_like(weighted_degree, dtype=float),
                                         where=nonzero_counts != 0)
            # 排序：按 weighted_degree 降序
            rank = np.argsort(np.argsort(-weighted_degree)) + 1

            node_df = pd.DataFrame({
                'node_id': node_ids,
                'hyperedge_degree': hyperedge_degree,
                'weighted_degree': weighted_degree,
                'mean_association': mean_association,
                'rank': rank
            })
            node_df.to_csv(os.path.join(save_dir, f'{prefix}node_metrics.csv'), index=False)
            print("已保存节点指标 CSV 文件：", os.path.join(save_dir, f'{prefix}node_metrics.csv'))

            # ---------- 3. 可视化：超边阶数分布 ----------
            valid_edges = orders > 0
            order_vals = orders[valid_edges]
            plt.figure(figsize=(8, 5))
            order_counts = pd.Series(order_vals).value_counts().sort_index()
            order_counts.plot(kind='bar', color='steelblue', width=0.8)
            plt.xlabel('Hyperedge Order (Number of Nodes)')
            plt.ylabel('Number of Hyperedges')
            plt.title('Hyperedge Order Distribution')
            plt.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            save_fig(plt.gcf(), os.path.join(save_dir, f'{prefix}hyperedge_order_distribution.png'))

            # ---------- 4. 可视化：节点度分布 ----------
            plt.figure(figsize=(8, 5))
            plt.hist(hyperedge_degree, bins=30, color='darkorange', edgecolor='black', alpha=0.7)
            plt.xlabel('Node Hyperdegree')
            plt.ylabel('Number of Nodes')
            plt.title('Node Hyperdegree Distribution')
            plt.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            save_fig(plt.gcf(), os.path.join(save_dir, f'{prefix}node_degree_distribution.png'))

            # ---------- 5. 与普通图对比 ----------
            # 普通图（对称化）
            A_bin = A != 0
            A_sym = ((A_bin + A_bin.T) > 0).astype(int)
            np.fill_diagonal(A_sym, 0)
            ordinary_edges = int(A_sym.sum() // 2)
            ordinary_density = ordinary_edges / (N * (N - 1) / 2)
            ordinary_avg_degree = 2 * ordinary_edges / N

            # 超图团展开
            member_lists = [np.where(H_bin[:, j])[0].tolist() for j in range(M) if valid_edges[j]]
            pair_set = set()
            for members in member_lists:
                for u, v in combinations(members, 2):
                    pair_set.add((min(u, v), max(u, v)))
            E_clique = len(pair_set)
            clique_density = E_clique / (N * (N - 1) / 2)

            # 高阶超边统计
            high_order_edges = int((orders >= 3).sum())
            high_order_ratio = high_order_edges / max(valid_edges.sum(), 1)

            # 打印对比信息
            print("\n=== 普通图 vs 因果超图 ===")
            print(f"普通图边数: {ordinary_edges}")
            print(f"普通图密度: {ordinary_density:.4f}")
            print(f"普通图平均度: {ordinary_avg_degree:.2f}")
            print(f"超图团展开边数: {E_clique}")
            print(f"超图团展开密度: {clique_density:.4f}")
            print(f"超图团展开边数 / 普通图边数: {E_clique / max(ordinary_edges, 1):.2f}")
            print(f"高阶超边(阶数>=3)数量: {high_order_edges}")
            print(f"高阶超边占比: {high_order_ratio:.2%}")

            # 对比图
            fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
            axes[0].bar(['Ordinary Graph', 'Clique Expansion'], [ordinary_edges, E_clique],
                        color=['gray', 'steelblue'])
            axes[0].set_ylabel('Number of Edges / Node Pairs')
            axes[0].set_title('Edge Count Comparison')
            axes[1].bar(['Ordinary Graph', 'Clique Expansion'], [ordinary_density, clique_density],
                        color=['gray', 'steelblue'])
            axes[1].set_ylabel('Density')
            axes[1].set_title('Density Comparison')
            axes[2].bar(['High-order Hyperedges', 'All Hyperedges'], [high_order_edges, valid_edges.sum()],
                        color=['crimson', 'steelblue'])
            axes[2].set_ylabel('Number of Hyperedges')
            axes[2].set_title('High-order Hyperedge Count')
            plt.tight_layout()
            save_fig(fig, os.path.join(save_dir, f'{prefix}ordinary_vs_hypergraph.png'))

            # ---------- 6. 行业对比（如果提供标签） ----------
            if industry_labels is not None:
                industry_labels = np.asarray(industry_labels)
                unique_ind = np.unique(industry_labels)
                ind2idx = {ind: i for i, ind in enumerate(unique_ind)}

                # 6.1 行业组成堆叠图
                comp = np.zeros((len(member_lists), len(unique_ind)))
                for j, members in enumerate(member_lists):
                    for u in members:
                        comp[j, ind2idx[industry_labels[u]]] += 1
                comp_df = pd.DataFrame(comp, columns=unique_ind)
                comp_df = comp_df.loc[comp_df.sum(axis=1) > 0]

                fig, ax = plt.subplots(figsize=(12, 5))
                comp_df.plot(kind='bar', stacked=True, colormap='tab20', width=0.8, ax=ax)
                ax.set_xlabel('Hyperedge')
                ax.set_ylabel('Number of Nodes')
                ax.set_title('Industry Composition of Causal Hyperedges')
                ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                save_fig(fig, os.path.join(save_dir, f'{prefix}hyperedge_industry_composition.png'))

                # 6.2 行业同配性分析
                # 基线：所有节点对中同行业比例
                all_same = 0
                all_pairs = N * (N - 1) // 2
                for i, j in combinations(range(N), 2):
                    if industry_labels[i] == industry_labels[j]:
                        all_same += 1
                baseline_same_ratio = all_same / all_pairs

                # 观察值：超边内部同行业配对比例
                hyper_same = 0
                hyper_pairs = 0
                for members in member_lists:
                    for u, v in combinations(members, 2):
                        hyper_pairs += 1
                        if industry_labels[u] == industry_labels[v]:
                            hyper_same += 1
                obs_same_ratio = hyper_same / max(hyper_pairs, 1)

                # 置换检验
                rng = np.random.default_rng(42)
                n_perm = 200
                perm_scores = []
                for _ in range(n_perm):
                    shuffled = rng.permutation(industry_labels)
                    s, t = 0, 0
                    for members in member_lists:
                        for u, v in combinations(members, 2):
                            t += 1
                            if shuffled[u] == shuffled[v]:
                                s += 1
                    perm_scores.append(s / max(t, 1))
                perm_scores = np.array(perm_scores)
                p_value = (perm_scores >= obs_same_ratio).mean()

                print("\n=== 行业同配性分析 ===")
                print(f"基线同行业股票对比例: {baseline_same_ratio:.3f}")
                print(f"超边内同行业股票对比例: {obs_same_ratio:.3f}")
                print(f"行业同配性 enrichment = 观察值 / 基线 = {obs_same_ratio / max(baseline_same_ratio, 1e-9):.2f}")
                print(f"置换检验 p-value: {p_value:.4f}")

                # 可视化同行业 vs 跨行业配对比例
                fig, ax = plt.subplots(figsize=(6, 4.5))
                ax.bar(['Same Industry', 'Different Industry'],
                       [obs_same_ratio, 1 - obs_same_ratio],
                       color=['steelblue', 'gray'])
                ax.axhline(y=baseline_same_ratio, color='red', linestyle='--',
                           label=f'Baseline Same-Industry Ratio = {baseline_same_ratio:.3f}')
                ax.set_ylabel('Proportion')
                ax.set_title('Industry Pairing Pattern within Hyperedges')
                ax.legend()
                save_fig(fig, os.path.join(save_dir, f'{prefix}industry_pairing_pattern.png'))

                # 6.3 行业共现热力图
                cooc = np.zeros((len(unique_ind), len(unique_ind)), dtype=int)
                for members in member_lists:
                    for u, v in combinations(members, 2):
                        i = ind2idx[industry_labels[u]]
                        j = ind2idx[industry_labels[v]]
                        cooc[i, j] += 1
                        cooc[j, i] += 1
                cooc_df = pd.DataFrame(cooc, index=unique_ind, columns=unique_ind)

                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(cooc_df, cmap='Blues', annot=True, fmt='d',
                            linewidths=0.5, square=True, ax=ax)
                ax.set_title('Industry Co-occurrence within Causal Hyperedges')
                ax.set_xlabel('Industry')
                ax.set_ylabel('Industry')
                save_fig(fig, os.path.join(save_dir, f'{prefix}industry_cooccurrence_heatmap.png'))

            else:
                print("\n未提供 industry_labels，跳过行业分析。")

            print("\n所有分析结果已保存至：", save_dir)

        # ============================================================
        # 示例调用
        # ============================================================
        # 生成模拟行业标签（4个行业）
        industry_labels = np.array(['Tech', 'Finance', 'Energy', 'Consumer'] * 150)[:600]

        analyze_and_export(
                H_local=H_local,
                attn_weights_TN_topK=attn_weights_TN_topK,
                industry_labels=industry_labels,
                save_dir='./hypergraph_results',
                save_prefix='demo',
                H_topk=10  # 每条超边取权重最大的10个节点
            )


        # import numpy as np
        # import pandas as pd
        # import matplotlib.pyplot as plt
        # import seaborn as sns
        # from itertools import combinations
        # from collections import Counter
        # import os
        #
        # # 设置全局字体（用于显示中文，但图片内文字将使用英文，因此可不需要）
        # plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        # plt.rcParams['axes.unicode_minus'] = False
        #
        # # ============================================================
        # # 工具函数
        # # ============================================================
        # def binarize_hypergraph(H, threshold=None, topk=None):
        #     """
        #     将连续关联矩阵 H 二值化。
        #     - threshold: H > threshold
        #     - topk: 每条超边保留权重最大的 topk 个节点
        #     - 若两者均为 None，则直接取非零元素（适用于已稀疏的矩阵）
        #     """
        #     if topk is not None:
        #         H_bin = np.zeros_like(H, dtype=bool)
        #         for j in range(H.shape[1]):
        #             idx = np.argsort(H[:, j])[::-1][:topk]
        #             H_bin[idx, j] = True
        #         return H_bin
        #     if threshold is not None:
        #         return H > threshold
        #     return H != 0
        #
        # def save_fig(fig, filename, dpi=300):
        #     """保存图片并关闭"""
        #     fig.savefig(filename, dpi=dpi, bbox_inches='tight')
        #     plt.close(fig)
        #
        # # ============================================================
        # # 主分析函数
        # # ============================================================
        # def analyze_causal_hypergraph(H_local, attn_weights_TN_topK, industry_labels=None,
        #                               save_dir='./hypergraph_analysis', save_prefix='',
        #                               H_threshold=None, H_topk=None):
        #     """
        #     H_local: np.ndarray, shape (N, M), 因果超图关联矩阵
        #     attn_weights_TN_topK: np.ndarray, shape (N, N), 普通两两注意力矩阵
        #     industry_labels: np.ndarray or list, shape (N,), 行业/板块标签（可选）
        #     save_dir: 图片保存路径
        #     save_prefix: 图片文件名前缀
        #     H_threshold, H_topk: 如果 H_local 是连续值，可通过这两个参数二值化
        #     """
        #     os.makedirs(save_dir, exist_ok=True)
        #     prefix = save_prefix + '_' if save_prefix else ''
        #
        #     # ---------- 0. 数据准备 ----------
        #     H = H_local.detach().cpu().numpy() if hasattr(H_local, 'detach') else np.asarray(H_local)
        #     A = attn_weights_TN_topK.detach().cpu().numpy() if hasattr(attn_weights_TN_topK, 'detach') else np.asarray(
        #         attn_weights_TN_topK)
        #     N, M = H.shape
        #
        #     # 二值化 H
        #     H_bin = binarize_hypergraph(H, threshold=H_threshold, topk=H_topk)
        #
        #     # 普通图对称化
        #     A_bin = A != 0
        #     A_sym = ((A_bin + A_bin.T) > 0).astype(int)
        #     np.fill_diagonal(A_sym, 0)
        #
        #     # ---------- 1. 超边数量与阶数分布 ----------
        #     hyperedge_orders = H_bin.sum(axis=0).astype(int)
        #     valid_hyperedges = hyperedge_orders > 0
        #     member_lists = [np.where(H_bin[:, j])[0].tolist() for j in range(M) if valid_hyperedges[j]]
        #
        #     print("=" * 60)
        #     print("1. 超边数量与阶数分布")
        #     print("=" * 60)
        #     print(f"节点数 N = {N}, 超边数 M = {M}")
        #     print(f"非空超边数: {len(member_lists)} / {M}")
        #     print(f"超边阶数: min={hyperedge_orders[valid_hyperedges].min()}, "
        #           f"max={hyperedge_orders[valid_hyperedges].max()}, "
        #           f"mean={hyperedge_orders[valid_hyperedges].mean():.2f}")
        #
        #     # 可视化超边阶数分布
        #     order_dist = pd.Series(hyperedge_orders[valid_hyperedges]).value_counts().sort_index()
        #     fig, ax = plt.subplots(figsize=(8, 5))
        #     order_dist.plot(kind='bar', color='steelblue', width=0.8, ax=ax)
        #     ax.set_xlabel('Hyperedge Order (Number of Nodes)', fontsize=12)
        #     ax.set_ylabel('Number of Hyperedges', fontsize=12)
        #     ax.set_title('Causal Hyperedge Order Distribution', fontsize=14)
        #     ax.grid(axis='y', alpha=0.3)
        #     save_fig(fig, os.path.join(save_dir, f'{prefix}hyperedge_order_distribution.png'))
        #
        #     # ---------- 2. 节点度分布 ----------
        #     node_degree = H_bin.sum(axis=1).astype(int)
        #
        #     print("\n" + "=" * 60)
        #     print("2. 节点度分布")
        #     print("=" * 60)
        #     print(f"节点平均超图度: {node_degree.mean():.2f}")
        #     print(f"节点度最大: {node_degree.max()}, 最小: {node_degree.min()}")
        #
        #     top_k = 20
        #     top_idx = np.argsort(node_degree)[::-1][:top_k]
        #     top_df = pd.DataFrame({
        #         '节点索引': top_idx,
        #         '超图度': node_degree[top_idx]
        #     })
        #     print(f"Top-{top_k} 核心节点（超图度最高）:")
        #     print(top_df.to_string(index=False))
        #
        #     # 节点度分布直方图
        #     fig, ax = plt.subplots(figsize=(8, 5))
        #     ax.hist(node_degree, bins=30, color='darkorange', edgecolor='black', alpha=0.7)
        #     ax.set_xlabel('Node Hyperdegree', fontsize=12)
        #     ax.set_ylabel('Number of Nodes', fontsize=12)
        #     ax.set_title('Node Hyperdegree Distribution', fontsize=14)
        #     ax.grid(axis='y', alpha=0.3)
        #     save_fig(fig, os.path.join(save_dir, f'{prefix}node_degree_distribution.png'))
        #
        #     # 如果提供了行业标签，分析核心节点行业分布
        #     if industry_labels is not None:
        #         industry_labels = np.asarray(industry_labels)
        #         top_industry = pd.Series(industry_labels[top_idx]).value_counts()
        #         print("\nTop-20 核心节点的行业分布:")
        #         print(top_industry)
        #
        #         fig, ax = plt.subplots(figsize=(8, 5))
        #         top_industry.plot(kind='bar', color='tomato', ax=ax)
        #         ax.set_xlabel('Industry', fontsize=12)
        #         ax.set_ylabel('Number of Core Nodes', fontsize=12)
        #         ax.set_title('Industry Distribution of Top-20 Core Nodes', fontsize=14)
        #         ax.tick_params(axis='x', rotation=45)
        #         save_fig(fig, os.path.join(save_dir, f'{prefix}core_nodes_industry.png'))
        #
        #     # ---------- 3. 与普通两两图的对比 ----------
        #     ordinary_edges = int(A_sym.sum() // 2)
        #     ordinary_density = ordinary_edges / (N * (N - 1) / 2)
        #     ordinary_avg_degree = 2 * ordinary_edges / N
        #
        #     # 超图团展开
        #     pair_set = set()
        #     for members in member_lists:
        #         for u, v in combinations(members, 2):
        #             pair_set.add((min(u, v), max(u, v)))
        #     E_clique = len(pair_set)
        #     clique_density = E_clique / (N * (N - 1) / 2)
        #
        #     ordinary_pair_set = set(map(tuple, np.argwhere(np.triu(A_sym, 1))))
        #     overlap_edges = len(pair_set & ordinary_pair_set)
        #     union_edges = len(pair_set | ordinary_pair_set)
        #     jaccard = overlap_edges / max(union_edges, 1)
        #
        #     high_order_edges = int((hyperedge_orders >= 3).sum())
        #     high_order_ratio = high_order_edges / max(valid_hyperedges.sum(), 1)
        #
        #     hyperedge_pair_counts = np.array([k * (k - 1) // 2 for k in hyperedge_orders[valid_hyperedges]])
        #     high_order_pair_counts = int(hyperedge_pair_counts[hyperedge_orders[valid_hyperedges] >= 3].sum())
        #     total_hyperedge_pair_counts = int(hyperedge_pair_counts.sum())
        #
        #     incidence_density = H_bin.sum() / (N * M)
        #
        #     print("\n" + "=" * 60)
        #     print("3. 普通图 vs 因果超图")
        #     print("=" * 60)
        #     print(f"普通图边数: {ordinary_edges}")
        #     print(f"普通图密度: {ordinary_density:.4f}")
        #     print(f"普通图平均度: {ordinary_avg_degree:.2f}")
        #     print(f"超图关联密度: {incidence_density:.4f}")
        #     print(f"超图团展开边数: {E_clique}")
        #     print(f"超图团展开密度: {clique_density:.4f}")
        #     print(f"超图团展开边数 / 普通图边数: {E_clique / max(ordinary_edges, 1):.2f}")
        #     print(f"重叠边数: {overlap_edges}")
        #     print(f"Jaccard 相似度: {jaccard:.4f}")
        #     print(f"高阶超边(阶数>=3)数量: {high_order_edges}")
        #     print(f"高阶超边占比: {high_order_ratio:.2%}")
        #     print(f"高阶超边蕴含的 pairwise 关系数占比: "
        #           f"{high_order_pair_counts / max(total_hyperedge_pair_counts, 1):.2%}")
        #
        #     # 对比柱状图
        #     fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        #
        #     axes[0].bar(['Ordinary Graph', 'Clique Expansion'], [ordinary_edges, E_clique],
        #                 color=['gray', 'steelblue'])
        #     axes[0].set_ylabel('Number of Edges / Node Pairs', fontsize=12)
        #     axes[0].set_title('Edge Count Comparison', fontsize=14)
        #
        #     axes[1].bar(['Ordinary Graph', 'Clique Expansion'], [ordinary_density, clique_density],
        #                 color=['gray', 'steelblue'])
        #     axes[1].set_ylabel('Density', fontsize=12)
        #     axes[1].set_title('Density Comparison', fontsize=14)
        #
        #     axes[2].bar(['High-order Hyperedges', 'All Hyperedges'], [high_order_edges, len(member_lists)],
        #                 color=['crimson', 'steelblue'])
        #     axes[2].set_ylabel('Number of Hyperedges', fontsize=12)
        #     axes[2].set_title('High-order Hyperedge Count', fontsize=14)
        #
        #     plt.tight_layout()
        #     save_fig(fig, os.path.join(save_dir, f'{prefix}ordinary_vs_hypergraph.png'))
        #
        #     # ---------- 4. 与行业/板块分类对比（如果提供标签） ----------
        #     if industry_labels is not None:
        #         unique_ind = np.unique(industry_labels)
        #         ind2idx = {ind: i for i, ind in enumerate(unique_ind)}
        #
        #         print("\n" + "=" * 60)
        #         print("4. 因果超边 vs 行业/板块")
        #         print("=" * 60)
        #
        #         # 4.1 每条超边的行业组成
        #         he_rows = []
        #         for j, members in enumerate(member_lists):
        #             labs = industry_labels[members]
        #             cnt = Counter(labs)
        #             top_lab, top_cnt = cnt.most_common(1)[0]
        #             share = top_cnt / len(members)
        #             he_rows.append({
        #                 'hyperedge': j,
        #                 'order': len(members),
        #                 'top_industry': top_lab,
        #                 'top_share': share,
        #                 'n_industries': len(cnt),
        #                 'intra_industry': len(cnt) == 1,
        #                 'majority_intra': share > 0.5
        #             })
        #         he_df = pd.DataFrame(he_rows)
        #         print(he_df.head(10).to_string(index=False))
        #         print(f"纯行业内超边: {he_df['intra_industry'].sum()}/{len(he_df)}")
        #         print(f"主行业占比>50% 的超边: {he_df['majority_intra'].sum()}/{len(he_df)}")
        #         print(f"平均行业集中度(top share): {he_df['top_share'].mean():.2f}")
        #
        #         # 4.2 超边行业组成 stacked bar
        #         comp = np.zeros((len(member_lists), len(unique_ind)))
        #         for j, members in enumerate(member_lists):
        #             for u in members:
        #                 comp[j, ind2idx[industry_labels[u]]] += 1
        #         comp_df = pd.DataFrame(comp, columns=unique_ind)
        #         comp_df = comp_df.loc[comp_df.sum(axis=1) > 0]
        #
        #         fig, ax = plt.subplots(figsize=(12, 5))
        #         comp_df.plot(kind='bar', stacked=True, colormap='tab20', width=0.8, ax=ax)
        #         ax.set_xlabel('Hyperedge', fontsize=12)
        #         ax.set_ylabel('Number of Nodes', fontsize=12)
        #         ax.set_title('Industry Composition of Causal Hyperedges', fontsize=14)
        #         ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        #         save_fig(fig, os.path.join(save_dir, f'{prefix}hyperedge_industry_composition.png'))
        #
        #         # 4.3 同行业 vs 跨行业配对占比
        #         all_same = 0
        #         all_pairs = N * (N - 1) // 2
        #         for i, j in combinations(range(N), 2):
        #             if industry_labels[i] == industry_labels[j]:
        #                 all_same += 1
        #         baseline_same_pair_ratio = all_same / all_pairs
        #
        #         hyper_same = 0
        #         hyper_pairs = 0
        #         for members in member_lists:
        #             for u, v in combinations(members, 2):
        #                 hyper_pairs += 1
        #                 if industry_labels[u] == industry_labels[v]:
        #                     hyper_same += 1
        #         obs_same_pair_ratio = hyper_same / max(hyper_pairs, 1)
        #
        #         print(f"基线同行业股票对比例: {baseline_same_pair_ratio:.3f}")
        #         print(f"超边内同行业股票对比例: {obs_same_pair_ratio:.3f}")
        #         print(f"行业同配性 enrichment = 观察值 / 基线 = "
        #               f"{obs_same_pair_ratio / max(baseline_same_pair_ratio, 1e-9):.2f}")
        #
        #         # 4.4 置换检验
        #         rng = np.random.default_rng(42)
        #         n_perm = 200
        #         perm_scores = []
        #         for _ in range(n_perm):
        #             shuffled = rng.permutation(industry_labels)
        #             s, t = 0, 0
        #             for members in member_lists:
        #                 for u, v in combinations(members, 2):
        #                     t += 1
        #                     if shuffled[u] == shuffled[v]:
        #                         s += 1
        #             perm_scores.append(s / max(t, 1))
        #         perm_scores = np.array(perm_scores)
        #         p_value = (perm_scores >= obs_same_pair_ratio).mean()
        #         print(f"置换检验 p-value（观察值 >= 随机同行业配对比例）: {p_value:.4f}")
        #
        #         # 可视化：超边内同行业 vs 跨行业配对比例
        #         fig, ax = plt.subplots(figsize=(6, 4.5))
        #         ax.bar(['Same Industry', 'Different Industry'],
        #                [obs_same_pair_ratio, 1 - obs_same_pair_ratio],
        #                color=['steelblue', 'gray'])
        #         ax.axhline(y=baseline_same_pair_ratio, color='red', linestyle='--',
        #                    label=f'Baseline Same-Industry Ratio = {baseline_same_pair_ratio:.3f}')
        #         ax.set_ylabel('Proportion', fontsize=12)
        #         ax.set_title('Industry Pairing Pattern within Hyperedges', fontsize=14)
        #         ax.legend()
        #         save_fig(fig, os.path.join(save_dir, f'{prefix}industry_pairing_pattern.png'))
        #
        #         # 4.5 行业共现热力图
        #         cooc = np.zeros((len(unique_ind), len(unique_ind)), dtype=int)
        #         for members in member_lists:
        #             for u, v in combinations(members, 2):
        #                 i = ind2idx[industry_labels[u]]
        #                 j = ind2idx[industry_labels[v]]
        #                 cooc[i, j] += 1
        #                 cooc[j, i] += 1
        #         cooc_df = pd.DataFrame(cooc, index=unique_ind, columns=unique_ind)
        #
        #         fig, ax = plt.subplots(figsize=(10, 8))
        #         sns.heatmap(cooc_df, cmap='Blues', annot=True, fmt='d',
        #                     linewidths=0.5, square=True, ax=ax)
        #         ax.set_title('Industry Co-occurrence within Causal Hyperedges', fontsize=14)
        #         ax.set_xlabel('Industry', fontsize=12)
        #         ax.set_ylabel('Industry', fontsize=12)
        #         save_fig(fig, os.path.join(save_dir, f'{prefix}industry_cooccurrence_heatmap.png'))
        #     else:
        #         print("\n未提供 industry_labels，跳过行业/板块对比分析。")
        #
        #     print("\n分析完成！所有图片已保存至:", save_dir)
        #
        # # ============================================================
        # # 示例调用
        # # ============================================================
        #
        #
        # analyze_causal_hypergraph(
        #         H_local,
        #         attn_weights_TN_topK,
        #         industry_labels=None,        # 如果有行业标签，替换为实际标签
        #         save_dir='./results',
        #         save_prefix='causal_hyper',
        #         H_topk=10                    # 假设每条超边保留10个节点
        # )




        # import matplotlib
        # matplotlib.use('Agg')
        # import torch
        # import numpy as np
        # import pandas as pd
        # import matplotlib.pyplot as plt
        # import matplotlib.gridspec as gridspec
        # import networkx as nx
        # from collections import Counter
        # import warnings
        # warnings.filterwarnings("ignore")
        #
        # def log(msg):
        #     print(msg, flush=True)
        #
        # # ============================================================
        # # 0. 加载模型输出（替换为你的实际调用）
        # # ============================================================
        # # model.eval()
        # # with torch.no_grad():
        # #     x, attn_weights_TN_topK, H_local = model.LocalHypergraph(x)
        #
        # N_STOCKS = 29  # 明确指定节点数
        #
        # H = H_local.detach().cpu().numpy().astype(float)
        # attn = attn_weights_TN_topK.detach().cpu().numpy().astype(float)
        # log(f"原始 H shape: {H.shape}, attn shape: {attn.shape}")
        #
        # # 自动修正方向：确保 H 为 [N_edges, N_nodes=29]
        # if H.shape[1] == N_STOCKS:
        #     pass  # 已经是 [超边, 节点]
        # elif H.shape[0] == N_STOCKS:
        #     H = H.T  # 转置
        #     log("H 已转置为 [超边, 节点]")
        # else:
        #     log(f"警告：H 的两个维度都不等于 {N_STOCKS}，请检查！当前 shape={H.shape}")
        #
        # N_edges, N_nodes = H.shape
        # log(f"修正后：超边数 N_edges={N_edges}, 节点数 N_nodes={N_nodes}")
        #
        # # ============================================================
        # # 1. 超边统计表（每条超边的阶数、总强度、平均强度）
        # # ============================================================
        # edge_order = np.count_nonzero(H, axis=1)  # 每条超边连接几个节点
        # edge_strength = H.sum(axis=1)  # 每条超边的总关联强度
        # edge_mean_strength = H.mean(axis=1)  # 平均强度
        # edge_max_strength = H.max(axis=1)  # 最大强度
        #
        # edge_df = pd.DataFrame({
        #     'edge_id': range(N_edges),
        #     'order(连接节点数)': edge_order,
        #     'total_strength': edge_strength.round(4),
        #     'mean_strength': edge_mean_strength.round(6),
        #     'max_strength': edge_max_strength.round(4),
        # })
        # edge_df = edge_df.sort_values('total_strength', ascending=False).reset_index(drop=True)
        # edge_df['rank'] = range(1, N_edges + 1)
        #
        # log("\n" + "=" * 70)
        # log("【表1：超边统计明细（按总强度排序）】")
        # log(edge_df[
        #         ['rank', 'edge_id', 'order(连接节点数)', 'total_strength', 'mean_strength', 'max_strength']].to_string(
        #     index=False))
        #
        # # 阶数分布汇总
        # order_dist = Counter(edge_order.tolist())
        # log(f"\n超边阶数分布: {dict(sorted(order_dist.items()))}")
        # log(f"超边总数={N_edges}, 平均阶数={edge_order.mean():.2f}, "
        #     f"最小阶数={edge_order.min()}, 最大阶数={edge_order.max()}")
        #
        # # ============================================================
        # # 2. 节点度分布表
        # # ============================================================
        # node_degree = np.count_nonzero(H, axis=0)  # 每个节点属于多少条超边
        # node_weighted_degree = H.sum(axis=0)  # 加权度
        # node_mean_strength = H.mean(axis=0)  # 平均关联强度
        #
        # node_df = pd.DataFrame({
        #     'node_id': range(N_nodes),
        #     'hyperedge_degree(超边度)': node_degree,
        #     'weighted_degree(加权度)': node_weighted_degree.round(4),
        #     'mean_association': node_mean_strength.round(6),
        # })
        # node_df = node_df.sort_values('weighted_degree(加权度)', ascending=False).reset_index(drop=True)
        # node_df['rank'] = range(1, N_nodes + 1)
        #
        # log("\n" + "=" * 70)
        # log("【表2：节点度分布（按加权度排序，全部29个节点）】")
        # log(node_df[['rank', 'node_id', 'hyperedge_degree(超边度)', 'weighted_degree(加权度)',
        #              'mean_association']].to_string(index=False))
        #
        # # ============================================================
        # # 3. 超图 vs 普通图 对比表
        # # ============================================================
        # # 超图投影为普通图（团扩展）
        # A_hyper = np.zeros((N_nodes, N_nodes))
        # for e in range(N_edges):
        #     nodes_e = np.where(H[e] > 0)[0]
        #     for i in range(len(nodes_e)):
        #         for j in range(i + 1, len(nodes_e)):
        #             A_hyper[nodes_e[i], nodes_e[j]] += 1
        #             A_hyper[nodes_e[j], nodes_e[i]] += 1
        # A_hyper_bin = (A_hyper > 0).astype(float)
        # np.fill_diagonal(A_hyper_bin, 0)
        #
        # # 普通图基线：用attn构建（如果attn是29x29方阵）
        # if attn.ndim == 2 and attn.shape == (N_nodes, N_nodes):
        #     A_normal = np.abs(attn).copy()
        #     np.fill_diagonal(A_normal, 0)
        #     # 二值化：取非零元素
        #     A_normal_bin = (A_normal > 0).astype(float)
        #     log("使用 attn 29x29 方阵作为普通因果图基线")
        # elif attn.ndim == 3:
        #     # attn可能是 [N_edges, topK, ...] 或 [N_layers, N_nodes, N_nodes]
        #     # 尝试取最后一个29x29
        #     if attn.shape[-1] == N_nodes and attn.shape[-2] == N_nodes:
        #         A_normal = np.abs(attn).mean(axis=tuple(range(attn.ndim - 2)))
        #         np.fill_diagonal(A_normal, 0)
        #         A_normal_bin = (A_normal > 0).astype(float)
        #         log(f"attn为{attn.ndim}维，取平均得到29x29普通图")
        #     else:
        #         A_normal_bin = A_hyper_bin.copy() * 0.5  # fallback
        #         log("attn形状不匹配，使用稀疏随机图作为基线")
        # else:
        #     A_normal_bin = A_hyper_bin.copy() * 0.5
        #     log("attn形状不匹配，使用稀疏随机图作为基线")
        #
        # G_hyper = nx.from_numpy_array(A_hyper_bin)
        # G_normal = nx.from_numpy_array(A_normal_bin)
        #
        # def graph_metrics(G, name):
        #     n_edges = G.number_of_edges()
        #     density = nx.density(G)
        #     clust = nx.average_clustering(G)
        #     trans = nx.transitivity(G)
        #     if nx.is_connected(G):
        #         spl = nx.average_shortest_path_length(G)
        #         diameter = nx.diameter(G)
        #     else:
        #         largest = max(nx.connected_components(G), key=len)
        #         sub = G.subgraph(largest)
        #         spl = nx.average_shortest_path_length(sub)
        #         diameter = nx.diameter(sub)
        #     # 度中心性
        #     deg_cent = np.mean(list(nx.degree_centrality(G).values()))
        #     return {
        #         'Graph Type': name,
        #         'Nodes': N_nodes,
        #         'Edges(两两连接)': n_edges,
        #         'Density(密度)': round(density, 4),
        #         'Avg Clustering(聚类系数)': round(clust, 4),
        #         'Transitivity(传递性)': round(trans, 4),
        #         'Avg Shortest Path(平均最短路径)': round(spl, 4),
        #         'Diameter(直径)': diameter,
        #         'Avg Degree Centrality': round(deg_cent, 4),
        #     }
        #
        # metrics_hyper = graph_metrics(G_hyper, 'Causal Hypergraph (投影)')
        # metrics_normal = graph_metrics(G_normal, 'Normal Causal Graph')
        #
        # compare_df = pd.DataFrame([metrics_hyper, metrics_normal])
        #
        # # 高阶关系统计
        # n_triples = sum(d * (d - 1) * (d - 2) // 6 for d in edge_order if d >= 3)
        # n_high_order_edges = sum(1 for d in edge_order if d >= 3)
        #
        # log("\n" + "=" * 70)
        # log("【表3：因果超图 vs 普通图 量化对比】")
        # log(compare_df.to_string(index=False))
        # log(f"\n高阶关系统计：")
        # log(f"  阶数≥3的超边数: {n_high_order_edges} / {N_edges} ({n_high_order_edges / N_edges * 100:.1f}%)")
        # log(f"  被超边同时捕获的三元组数量: {n_triples}")
        # log(f"  普通图无法直接表达的高阶团结构: {n_high_order_edges} 条")
        #
        # # ============================================================
        # # 4. 挑选代表性超边（差异大的几组）
        # # ============================================================
        # # 策略：按阶数分层挑选
        # # - 高阶超边（连接节点最多）top 2
        # # - 中阶超边（中位数附近）top 2
        # # - 低阶超边（连接节点最少）top 2
        # # - 强度最高的超边 top 2
        # unique_orders = sorted(set(edge_order.tolist()))
        # log(f"\n所有出现的阶数: {unique_orders}")
        #
        # selected_edge_ids = []
        # # 高阶
        # high_order_edges = edge_df[edge_df['order(连接节点数)'] == edge_order.max()].head(2)['edge_id'].tolist()
        # selected_edge_ids.extend(high_order_edges)
        # # 低阶
        # low_order_edges = edge_df[edge_df['order(连接节点数)'] == edge_order.min()].head(2)['edge_id'].tolist()
        # selected_edge_ids.extend(low_order_edges)
        # # 中阶（取中位数阶数）
        # median_order = int(np.median(edge_order))
        # mid_order_edges = edge_df[edge_df['order(连接节点数)'] == median_order].head(2)['edge_id'].tolist()
        # selected_edge_ids.extend(mid_order_edges)
        # # 强度最高
        # top_strength_edges = edge_df.head(2)['edge_id'].tolist()
        # selected_edge_ids.extend(top_strength_edges)
        #
        # # 去重
        # selected_edge_ids = list(dict.fromkeys(selected_edge_ids))[:6]  # 最多选6条
        # log(f"\n挑选的代表性超边: {selected_edge_ids}")
        # for eid in selected_edge_ids:
        #     nodes_e = np.where(H[eid] > 0)[0]
        #     log(f"  超边#{eid}: 阶数={len(nodes_e)}, 节点={nodes_e.tolist()}, "
        #         f"总强度={H[eid].sum():.4f}")
        #
        # # ============================================================
        # # 5. 可视化（29节点，清晰版）
        # # ============================================================
        # log("\n开始绘图...")
        # n_sel = len(selected_edge_ids)
        # fig = plt.figure(figsize=(22, 16))
        # gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.38, wspace=0.3)
        #
        # # --- (a) 完整超图关联矩阵热力图（29节点）---
        # ax1 = fig.add_subplot(gs[0, 0])
        # im1 = ax1.imshow(H, aspect='auto', cmap='YlOrRd', interpolation='nearest')
        # ax1.set_xlabel('Node (Stock, 0-28)', fontsize=10)
        # ax1.set_ylabel('Hyperedge', fontsize=10)
        # ax1.set_title(f'(a) Full Incidence Matrix H\n[{N_edges} edges × {N_nodes} stocks]', fontsize=11)
        # ax1.set_xticks(range(0, N_nodes, 2))
        # plt.colorbar(im1, ax=ax1, fraction=0.046)
        #
        # # --- (b) 超边阶数分布 ---
        # ax2 = fig.add_subplot(gs[0, 1])
        # order_counts = [order_dist.get(o, 0) for o in unique_orders]
        # bars = ax2.bar(unique_orders, order_counts, color='#4C72B0', edgecolor='black', alpha=0.85)
        # ax2.set_xlabel('Hyperedge Order (Number of Connected Stocks)', fontsize=10)
        # ax2.set_ylabel('Count', fontsize=10)
        # ax2.set_title(f'(b) Hyperedge Order Distribution\nMean={edge_order.mean():.1f}, Max={edge_order.max()}',
        #               fontsize=11)
        # for bar, cnt in zip(bars, order_counts):
        #     ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1, str(cnt),
        #              ha='center', fontsize=9)
        # ax2.grid(axis='y', alpha=0.3)
        #
        # # --- (c) 节点度分布（29节点）---
        # ax3 = fig.add_subplot(gs[0, 2])
        # node_order = np.argsort(node_degree)[::-1]
        # colors3 = ['#C44E52' if node_degree[i] >= np.percentile(node_degree, 75) else '#55A868' for i in range(N_nodes)]
        # ax3.bar(range(N_nodes), node_degree[node_order], color=colors3, edgecolor='black', alpha=0.85)
        # ax3.set_xticks(range(N_nodes))
        # ax3.set_xticklabels([str(i) for i in node_order], fontsize=8, rotation=45)
        # ax3.set_xlabel('Node (sorted by degree)', fontsize=10)
        # ax3.set_ylabel('Hyperedge Degree', fontsize=10)
        # ax3.set_title('(c) Node Degree Distribution (29 stocks)\nRed=Top25% central nodes', fontsize=11)
        # ax3.grid(axis='y', alpha=0.3)
        #
        # # --- (d) 因果超图网络可视化（29节点，清晰）---
        # ax4 = fig.add_subplot(gs[1, 0:2])
        # pos = nx.spring_layout(G_hyper, seed=42, k=2.5 / np.sqrt(N_nodes))
        # node_sizes = [node_degree[i] * 120 + 300 for i in range(N_nodes)]
        # node_colors = node_degree
        # nx.draw_networkx_nodes(G_hyper, pos, node_size=node_sizes, node_color=node_colors,
        #                        cmap='viridis', alpha=0.9, ax=ax4, edgecolors='black', linewidths=1)
        # # 边的粗细按共现次数
        # edge_widths = [A_hyper[u, v] * 0.8 for u, v in G_hyper.edges()]
        # nx.draw_networkx_edges(G_hyper, pos, alpha=0.3, width=edge_widths, ax=ax4)
        # nx.draw_networkx_labels(G_hyper, pos, {i: str(i) for i in range(N_nodes)},
        #                         font_size=9, font_weight='bold', ax=ax4)
        # ax4.set_title('(d) Causal Hypergraph Network (29 stocks)\nNode size=hyperedge degree, Edge width=co-occurrence',
        #               fontsize=11)
        # ax4.axis('off')
        #
        # # --- (e) 超图 vs 普通图 对比柱状图 ---
        # ax5 = fig.add_subplot(gs[1, 2])
        # metric_names = ['Density', 'Clustering', 'Transitivity', 'Shortest Path']
        # hvals = [metrics_hyper['Density(密度)'], metrics_hyper['Avg Clustering(聚类系数)'],
        #          metrics_hyper['Transitivity(传递性)'], metrics_hyper['Avg Shortest Path(平均最短路径)']]
        # nvals = [metrics_normal['Density(密度)'], metrics_normal['Avg Clustering(聚类系数)'],
        #          metrics_normal['Transitivity(传递性)'], metrics_normal['Avg Shortest Path(平均最短路径)']]
        # x = np.arange(len(metric_names))
        # w = 0.35
        # ax5.bar(x - w / 2, hvals, w, label='Hypergraph', color='#4C72B0', edgecolor='black')
        # ax5.bar(x + w / 2, nvals, w, label='Normal Graph', color='#C44E52', edgecolor='black')
        # ax5.set_xticks(x)
        # ax5.set_xticklabels(metric_names, fontsize=9)
        # ax5.set_title('(e) Hypergraph vs Normal Graph', fontsize=11)
        # ax5.legend(fontsize=9)
        # ax5.grid(axis='y', alpha=0.3)
        #
        # # --- (f) 精选超边子图（每条超边一个子网络）---
        # ax6 = fig.add_subplot(gs[2, :])
        # n_col = min(n_sel, 3)
        # n_row = (n_sel + n_col - 1) // n_col
        # for idx, eid in enumerate(selected_edge_ids):
        #     sub_ax = fig.add_subplot(gs[2, idx % n_col] if n_row == 1 else
        #                              (gs[2, 0:1] if idx < n_col else gs[2, 1:2]))
        # # 上面的subplot方式复杂，改用手动位置
        # fig.delaxes(ax6)
        #
        # for idx, eid in enumerate(selected_edge_ids):
        #     col_pos = idx % 3
        #     row_pos = idx // 3
        #     left = 0.05 + col_pos * 0.31
        #     bottom = 0.02 + (1 - row_pos) * 0.13
        #     width = 0.28
        #     height = 0.11
        #     sub_ax = fig.add_axes([left, bottom, width, height])
        #
        #     nodes_e = np.where(H[eid] > 0)[0]
        #     G_sub = nx.complete_graph(len(nodes_e))
        #     mapping = {i: nodes_e[i] for i in range(len(nodes_e))}
        #     G_sub = nx.relabel_nodes(G_sub, mapping)
        #
        #     pos_sub = nx.circular_layout(G_sub)
        #     node_sizes_sub = [H[eid, n] * 3000 + 200 for n in G_sub.nodes()]
        #     node_colors_sub = [H[eid, n] for n in G_sub.nodes()]
        #
        #     nx.draw_networkx_nodes(G_sub, pos_sub, node_size=node_sizes_sub,
        #                            node_color=node_colors_sub, cmap='Reds',
        #                            alpha=0.9, ax=sub_ax, edgecolors='black', linewidths=0.5)
        #     nx.draw_networkx_edges(G_sub, pos_sub, alpha=0.4, width=1, ax=sub_ax)
        #     nx.draw_networkx_labels(G_sub, pos_sub, font_size=7, ax=sub_ax)
        #
        #     sub_ax.set_title(f'Edge #{eid} | order={len(nodes_e)} | strength={H[eid].sum():.3f}',
        #                      fontsize=9)
        #     sub_ax.axis('off')
        #
        # fig.text(0.5, 0.155, '(f) Representative Hyperedges (clique expansion view)',
        #          ha='center', fontsize=11, fontweight='bold')
        #
        # plt.suptitle(f'Structural Analysis of Causal Hypergraph ({N_nodes} stocks, {N_edges} hyperedges)',
        #              fontsize=15, fontweight='bold', y=0.98)
        #
        # out_path = '/home/user/dwy/KA-STCH-main/KA-STCH-main/hypergraph_analysis_v2.png'
        # plt.savefig(out_path, dpi=200, bbox_inches='tight')
        # plt.close()
        # log(f"\n图片已保存: {out_path}")
        #
        # # ============================================================
        # # 6. 保存统计表格为CSV
        # # ============================================================
        # edge_df.to_csv('/home/user/dwy/KA-STCH-main/KA-STCH-main/hyperedge_stats.csv', index=False)
        # node_df.to_csv('/home/user/dwy/KA-STCH-main/KA-STCH-main/node_degree_stats.csv', index=False)
        # compare_df.to_csv('/home/user/dwy/KA-STCH-main/KA-STCH-main/hypergraph_vs_normal.csv', index=False)
        # log("统计表格已保存: hyperedge_stats.csv, node_degree_stats.csv, hypergraph_vs_normal.csv")
        # log("全部完成!")



        src_stream = x[:, -1, :].squeeze()
        src = self.tempattn(x)

        g, att_scores_N = self.SelfAttention2D_N(x)

        x, H_gocal, W = self.GlobalHypergraph(x, g)

        x= self.output(x)

        return x, att_scores_F, attn_weights_TN_topK, H_local, H_gocal, W
    ####### x.shape: torch.Size([30, 20, 462])
    ####### x.shape: torch.Size([30, 20, 32])
    ####### x.shape: torch.Size([30, 20, 32])
    ####### x.shape: torch.Size([30, 20, 32])
    ####### x.shape: torch.Size([30, 20, 32])
    ####### x.shape: torch.Size([30, 20, 32])
    ####### x.shape: torch.Size([30, 640])
    ####### x.shape: torch.Size([30, 2])