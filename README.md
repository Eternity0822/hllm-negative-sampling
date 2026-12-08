# HLLM 负采样优化（torch-rechub）

基于 [Datawhale 的 torch-rechub](https://github.com/datawhalechina/torch-rechub) 开源项目中 HLLM 生成式推荐的训练侧改动：将均匀随机负例替换为 **in-batch + 流行度对齐**的双源难负例采样，并内置**双侧 logQ 采样偏置修正**与两阶段课程训练。不改模型结构、不新增参数，全部改动集中在训练侧。

## 项目介绍

HLLM（Hierarchical Large Language Model for Recommendation，[ByteDance 原始工作](https://github.com/bytedance/HLLM)）是生成式推荐框架：物品侧使用离线冻结的 LLM（TinyLlama-1.1B）文本 embedding，用户侧训练 2 层 causal Transformer，打分 = L2 归一化 cosine 相似度 × 温度缩放（1/0.07）。

**基线的问题**：采样版训练（`sampled_softmax`）对全目录**均匀随机**采负例。在温度 0.07 下，随机物品的 logit 远低于正例，CE 梯度对它们几乎为零，负例预算被"过易"的样本浪费；而评估时的全目录 top-k 榜单里真正挤掉正例的主要是**流行物品**，均匀采样让这一区间严重欠训练。

**本仓库的改动**（四个组件）：

1. **in-batch 负例**：取本 batch 其他位置的 positive 作为负例，提供上下文相关的难负例——其他用户真实交互过的物品，最接近当前用户真实候选的分布；
2. **流行度对齐采样**：按 q_i ∝ (freq_i+1)^0.5 的概率从目录采样负例（freq 仅统计自训练集，无泄漏），使负例分布直接对齐全目录 top-k 评估的候选分布；
3. **双侧 logQ 修正**（内置，无需开关）：in-batch 候选与 q 采样负例都是按概率 ∝ q 抽出的，因此对两者的 logit 统一减去 log q_j——word2vec sampled softmax 的标准形式 `logits − log q`——消除流行物品因被重复采样而遭过度惩罚的偏差；
4. **负例课程**：前 `--curriculum_epoch` 个 epoch 用全词表 CE 保证覆盖，之后切难负例目标，把后期梯度集中在 top-k 决策边界。

实验构成：M1 = ①③④，M2 = ②③④，M3 = ①②③④（最终方法）。

## 实验结果

数据集：MovieLens-1M（leave-last-out 切分）；`--num_negatives 128`、seed=2022。算力：Kaggle 免费加速器 **Tesla T4**（共 14.56GB 可用显存）。B2~M3 均使用 `--curriculum_epoch 3`，在相同课程下隔离负例来源策略的影响；B1 为全词表上限参照。

| 实验 | 负例策略 | Hit@10 | Hit@50 | Hit@200 | NDCG@10 | NDCG@50 | NDCG@200 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 全词表 NCE | 0.0305 | 0.1228 | 0.3291 | 0.0136 | 0.0333 | 0.0641 |
| B2 | 课程 + 均匀随机 | 0.0232 | 0.1015 | 0.2939 | 0.0114 | 0.0281 | 0.0565 |
| M1 | 课程 + in-batch + logq 修正 | 0.0283 | 0.1187 | 0.3053 | 0.0137 | 0.0329 | 0.0607 |
| M2 | 课程 + 流行度采样 + logq 修正 | 0.0278 | 0.1212 | 0.3329 | 0.0127 | 0.0323 | 0.0636 |
| M3 | 课程 + in-batch + 流行度采样 + logq 修正 | 0.0293 | 0.1214 | 0.3248 | 0.0133 | 0.0330 | 0.0632 |

注：B2~M3 均使用 `--curriculum_epoch 3` 课程训练，因此 B2 与 M1/M2/M3 的对比隔离了「负例来源 + logQ 修正」这一变量的净收益；B2 为均匀随机负例、无 in-batch、无 logQ 修正。

- **M3（组合，最终方法）总体最均衡**：在同课程对照基线 B2 上，Hit@10 +26.3%、NDCG@10 +16.7%、Hit@50 +19.6%、Hit@200 +10.5%，HR/NDCG 六项指标全部提升；每步打分成本约为全词表 B1 的 1/29，六项指标均达到 B1 的 96%~99%。
- **M1（in-batch）**：对比 B2，Hit@10 +22.0%、NDCG@10 +20.2%、Hit@200 +3.9%；in-batch 难负例上下文相关，头部收益最大，NDCG@10（0.0137）略超全词表 B1。
- **M2（流行度采样）**：对比 B2，Hit@10 +19.8%、Hit@200 +13.3%、NDCG@200 +12.6%；流行度对齐对深位收益最大，Hit@200（0.3329）略超 B1。
- **两种来源互补**：in-batch 提供上下文相关难负例，作用于头部精度；流行度采样提供全局流行结构覆盖，作用于深位召回；M3 组合后总体最优。

## 复现教程

### 0. 环境

Python ≥ 3.9，PyTorch（CUDA 版）。

```bash
git clone https://github.com/Eternity0822/hllm-negative-sampling.git
cd hllm-negative-sampling
pip install -r requirements.txt
```

> **Kaggle 用户注意**：Kaggle 镜像预装的旧版 torchao（0.10.x）会让新版 peft 在注入 LoRA 时直接
> `ImportError: Found an incompatible version of torchao`。代码已自动屏蔽旧 torchao 兜底；若想彻底
> 干净，可在安装依赖前执行 `pip uninstall -y torchao`。同时请确保 `transformers`/`peft` 为较新版本
> （`pip install -U transformers peft`）。

### 1. 序列数据预处理（自动下载 MovieLens-1M）

```bash
python examples/generative/data/ml-1m/preprocess_ml_hstu.py
```

输出 `examples/generative/data/ml-1m/processed/` 下的 `vocab.pkl`、`train/val/test_data.pkl`。

### 2. 生成 item embeddings（自动下载 TinyLlama-1.1B，约 2.4GB）

```bash
python examples/generative/data/ml-1m/preprocess_hllm_data.py --model_type tinyllama --device cuda
```

输出 `item_embeddings_tinyllama.pt`。

### 3. 训练与评估（五个实验）

以下公共配置均为脚本默认值，显式列出以便核对：`--model_type tinyllama --epoch 10 --batch_size 64 --learning_rate 1e-3 --max_seq_len 200 --device cuda --seed 2022 --num_negatives 128`。`--curriculum_epoch 3` 为 B2~M3 公共设置；B1 全程全词表，无需课程。

注意每个实验使用不同的 `--save_dir`，避免覆盖同一个 `model.pth`。

```bash
# B1：全词表 NCE（默认 loss）
python examples/generative/run_hllm_movielens.py \
    --loss_type nce --save_dir outputs/B1

# B2：均匀随机负例 + 课程（对照基线）
python examples/generative/run_hllm_movielens.py \
    --loss_type sampled_softmax --num_negatives 128 \
    --curriculum_epoch 3 --save_dir outputs/B2

# M1：in-batch 负例 + logQ + 课程
python examples/generative/run_hllm_movielens.py \
    --loss_type sampled_softmax --num_negatives 128 \
    --in_batch_neg --curriculum_epoch 3 --save_dir outputs/M1

# M2：流行度 q 采样 + logQ + 课程
python examples/generative/run_hllm_movielens.py \
    --loss_type sampled_softmax --num_negatives 128 \
    --q_sample --curriculum_epoch 3 --save_dir outputs/M2

# M3：双源组合
python examples/generative/run_hllm_movielens.py \
    --loss_type sampled_softmax --num_negatives 128 \
    --in_batch_neg --q_sample --curriculum_epoch 3 --save_dir outputs/M3
```

每次运行结束会自动打印 test 集的 HR/NDCG@10/50/200（全目录精确 top-k 检索，排除 PAD）。上表数字即 seed=2022 单次运行的结果；如需更稳的数字，请用多个 seed 取均值。

## 改动说明

相对 torch-rechub 原仓库，本仓库只保留 HLLM 相关的最小文件集，并修改了两个文件：

- `torch_rechub/trainers/seq_trainer.py`
  - `SeqTrainer.__init__` 新增 `q_table / in_batch_neg / q_sample / curriculum_epoch` 参数，校验 q 分布并缓存其 CDF；开启 in-batch 或 q 采样时 q_table 为必需；
  - `train_one_epoch` 新增课程开关：前 `curriculum_epoch` 个 epoch 走全词表 CE，之后切难负例目标；
  - `_sampled_loss` 新增双源负例采样：两源同开时预算五五开，in-batch 取 batch 正例池的随机排列，q 采样走 CDF 逆变换，**两侧统一按 `logits − log q` 施加 logQ 修正**；两源均关闭时回退均匀随机（即 B2 基线）；保留原有的自冲突 mask 与 cosine 0.99 假负例过滤。
- `examples/generative/run_hllm_movielens.py`
  - 无条件用训练集构造流行度分布 q（freq 仅来自 train，防止泄漏）；
  - 新增 CLI 参数 `--curriculum_epoch / --in_batch_neg / --q_sample / --neg_alpha`。

## 致谢

- Datawhale [torch-rechub](https://github.com/datawhalechina/torch-rechub)：HLLM 基线、SeqTrainer 与数据预处理管线（本仓库在其上修改）
- ByteDance [HLLM](https://github.com/bytedance/HLLM)：生成式推荐原始方法
- [MovieLens-1M](https://grouplens.org/datasets/movielens/)：实验数据集

## 附录

实验中做过的所有实验组的指标：

- 最初版（B2 无课程，in-batch 无 logq）：

| 实验 | 负例策略 | Hit@10 | Hit@50 | Hit@200 | NDCG@10 | NDCG@50 | NDCG@200 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 全词表 NCE | 0.0305 | 0.1228 | 0.3291 | 0.0136 | 0.0333 | 0.0641 |
| B2 | 均匀随机 | 0.0209 | 0.0921 | 0.2773 | 0.0102 | 0.0252 | 0.0526 |
| M1 | 课程 + in-batch | 0.0257 | 0.0871 | 0.2482 | 0.0136 | 0.0268 | 0.0505 |
| M2 | 课程 + 流行度采样 + logq 修正 | 0.0255 | 0.1073 | 0.2861 | 0.012 | 0.0293 | 0.0558 |
| M3 | 课程 + in-batch + 流行度采样 + logq 修正（单侧） | 0.0147 | 0.053 | 0.1632 | 0.0067 | 0.0148 | 0.031 |

- in-batch 补 logq，修正符号修改（B2 无课程）：

| 实验 | 负例策略 | Hit@10 | Hit@50 | Hit@200 | NDCG@10 | NDCG@50 | NDCG@200 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 全词表 NCE | 0.0305 | 0.1228 | 0.3291 | 0.0136 | 0.0333 | 0.0641 |
| B2 | 均匀随机 | 0.0209 | 0.0921 | 0.2773 | 0.0102 | 0.0252 | 0.0526 |
| M1 | 课程 + in-batch + logq 修正 | 0.0283 | 0.1187 | 0.3053 | 0.0137 | 0.0329 | 0.0607 |
| M2 | 课程 + 流行度采样 + logq 修正 | 0.0278 | 0.1212 | 0.3329 | 0.0127 | 0.0323 | 0.0636 |
| M3 | 课程 + in-batch + 流行度采样 + logq 修正 | 0.0293 | 0.1214 | 0.3248 | 0.0133 | 0.0330 | 0.0632 |

- 最终版（补 B2 课程）：

| 实验 | 负例策略 | Hit@10 | Hit@50 | Hit@200 | NDCG@10 | NDCG@50 | NDCG@200 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 全词表 NCE | 0.0305 | 0.1228 | 0.3291 | 0.0136 | 0.0333 | 0.0641 |
| B2 | 课程 + 均匀随机 | 0.0232 | 0.1015 | 0.2939 | 0.0114 | 0.0281 | 0.0565 |
| M1 | 课程 + in-batch + logq 修正 | 0.0283 | 0.1187 | 0.3053 | 0.0137 | 0.0329 | 0.0607 |
| M2 | 课程 + 流行度采样 + logq 修正 | 0.0278 | 0.1212 | 0.3329 | 0.0127 | 0.0323 | 0.0636 |
| M3 | 课程 + in-batch + 流行度采样 + logq 修正 | 0.0293 | 0.1214 | 0.3248 | 0.0133 | 0.0330 | 0.0632 |