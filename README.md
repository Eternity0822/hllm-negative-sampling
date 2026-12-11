# HLLM 生成式推荐：预训练 – SFT – RL 后训练三阶段管线（torch-rechub）

基于 [Datawhale 的 torch-rechub](https://github.com/datawhalechina/torch-rechub) 中 HLLM 的完整训练管线改造：User 塔由 2 层小编码器升级为 **TinyLlama-1.1B + LoRA**（可训练参数 0.5%），构建 **下一物品预训练 → 难负例 SFT → GRPO 后训练** 三阶段管线，并在单卡 T4 上完成全部实验。主方法 L-S1 相对同协议全词表基线 **Hit@10 +245.8%、NDCG@10 +254.0%**，全部六项指标大幅提升。

## 项目介绍

HLLM（[ByteDance 原始工作](https://github.com/bytedance/HLLM)）：物品侧使用离线冻结的 LLM（TinyLlama-1.1B）文本 embedding，用户侧训练序列编码器，打分 = L2 归一化 cosine 相似度 × 温度缩放（1/0.07），评估为全目录精确 top-k 检索。

**基线 B 的问题**：原版用户侧仅 2 层小 Transformer、全词表交叉熵从随机初始化训练，缺乏语言语义先验，头部判别力弱。

**本仓库的三阶段管线**：

1. **L-P（预训练）**：User 塔换 TinyLlama-1.1B，冻结基座 + LoRA（r=16/α=32，注入 q/k/v/o，约 5.8M 可训练参数），全词表 next-item 交叉熵，3 个 epoch；
2. **L-S0 / L-S1（SFT）**：在预训练 checkpoint 上继续采样 softmax 训练。L-S1 使用**双源难负例**——一半取自本 batch 其他位置的真实交互物品（in-batch），一半按流行度 q ∝ (freq+1)^0.5 从目录采样——并对两侧统一施加 `logits − log q` 的 **logQ 采样偏置修正**，同时保留自冲突 mask 与 cosine 0.99 假负例过滤。L-S0 为均匀随机负例对照；
3. **GRPO 后训练（全目录策略）**：策略 π_θ(item|user) 定义在全目录 softmax 上（与评估同刻度），组 = 从 π_θ 自身采样 G 个动作（真实探索），reward 因采样结果而异（命中=1，未命中按语义相似度给部分奖励），组内标准化优势（免 critic）、PPO-clip 信任域、k3 无偏低 KL 锚定冻结 SFT 参考模型；

## 实验结果

数据集：MovieLens-1M（leave-last-out 切分），seed=2022 单次运行，全目录 test 集 HR/NDCG@10/50/200。算力：Kaggle **Tesla T4**（14.56GB）。所有实验 `--max_seq_len 50`；B 为小编码器全词表 CE（batch_size 64 / lr 1e-3 / 10 epoch），LLM 阶段为 LoRA（batch_size 16 / lr 1e-4 / AMP，GRPO 阶段 lr 2e-5）。

### 主表

| 实验 | 阶段 / 目标 | Hit@10 | Hit@50 | Hit@200 | NDCG@10 | NDCG@50 | NDCG@200 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 小编码器，全词表 CE（基线） | 0.0306 | 0.1248 | 0.3356 | 0.0139 | 0.0339 | 0.0650 |
| L-P | TinyLlama+LoRA，全词表 CE 预训练 | 0.0666 | 0.2303 | 0.4861 | 0.0303 | 0.0654 | 0.1037 |
| L-S0 | SFT：均匀随机负例 | 0.0944 | 0.3008 | 0.5727 | 0.0431 | 0.0878 | 0.1288 |
| **L-S1** | **SFT：双源难负例 + logQ（主方法）** | **0.1058** | **0.3083** | 0.5674 | **0.0492** | **0.0929** | **0.1321** |
| L-S0+GRPO | L-S0 上 GRPO（负结果） | 0.0828 | 0.2647 | 0.5162 | 0.0384 | 0.0774 | 0.1151 |
| L-S1+GRPO | L-S1 上 GRPO（负结果） | 0.0813 | 0.2563 | 0.5073 | 0.0389 | 0.0766 | 0.1145 |

### 相对基线 B 的涨幅

| 实验 | Hit@10 | Hit@50 | Hit@200 | NDCG@10 | NDCG@50 | NDCG@200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L-P | +117.6% | +84.5% | +44.8% | +118.0% | +92.9% | +59.5% |
| L-S0 | +208.5% | +141.0% | +70.6% | +210.1% | +159.0% | +98.2% |
| **L-S1** | **+245.8%** | **+147.0%** | **+69.1%** | **+254.0%** | **+174.0%** | **+103.2%** |
| L-S0+GRPO | +170.6% | +112.1% | +53.8% | +176.3% | +128.3% | +77.1% |
| L-S1+GRPO | +165.7% | +105.4% | +51.2% | +179.9% | +126.0% | +76.2% |

### 管线性对比

| 对比 | Hit@10 | Hit@50 | Hit@200 | NDCG@10 | NDCG@50 | NDCG@200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L-S1 vs L-S0（难负例净贡献） | **+12.1%** | +2.5% | −0.9% | **+14.2%** | +5.8% | +2.6% |
| L-S0+GRPO vs L-S0（GRPO 影响） | −12.3% | −12.0% | −9.9% | −10.9% | −11.8% | −10.6% |
| L-S1+GRPO vs L-S1（GRPO 影响） | −23.2% | −16.9% | −10.6% | −20.9% | −17.5% | −13.3% |

### 解读

- **L-P vs B**：同为全目录 CE 目标、同序列长度，仅用户编码器不同（小编码器 vs TinyLlama+LoRA，且两侧共用同一份冻结文本物品表征），预训练仅 3 个 epoch（基线 10）即 Hit@10 +117.6%——增益来自预训练语言语义先验，而非训练量或表征差异。注：3 轮指训练轮数，LoRA 每轮算力高于小编码器。
- **L-S1 vs L-S0**：难负例 SFT 的净贡献集中在头部（Hit@10 +12.1%、NDCG@10 +14.2%），深位持平（Hit@200 −0.9%，在单 seed 噪声内），与"in-batch 难负例作用于 top-k 决策边界"的机制一致。注意 SFT 两行相对 L-P 的提升混有额外 7 个 epoch 的训练量，S0/S1 同预算，二者之差才是要隔离的量。
- **GRPO 为负结果，如实保留**：两个独立 SFT 起点上退化方向与幅度一致（六个指标全降 10%~23%），远超单 seed 噪声，且 RL 后 L-S1 对 L-S0 的优势被完全抹平，说明存在共同的更差吸引子。归因：① 策略梯度作用在 16 槽组内 softmax 上，与全目录 3953 物品的绝对排序存在校准错配；② 真实目标恒在组内、reward 恒为 1，组内标准化后优势对所有用户退化为常数，RL 变成无差别的"推正压负"，连本已低分的负例也一并下压，破坏全局分数几何；③ β=0.05 的 KL 锚相对优势尺度（±4）过弱。修复方向：策略分布直接定义在全目录上，使训练、参考与评估同一刻度。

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

输出 `item_embeddings_tinyllama.pt`。B / L-* 全部实验共用该文件。

### 3. 训练

公共参数：`--model_type tinyllama --max_seq_len 50 --seed 2022 --device cuda`（LLM 阶段另加 `--backbone llm --use_lora --batch_size 16 --amp`）。

```bash
# B：基线对照（原生小 transformer）：
python examples/generative/run_hllm_movielens.py \
    --backbone transformer \
    --loss_type cross_entropy \
    --max_seq_len 50 --epoch 10 \
    --batch_size 64 --learning_rate 1e-3 \
    --seed 2022 --device cuda --save_dir outputs/B

# L-P 预训练：User LLM 换为 TinyLlama-1.1B 在全词表上预训练
python examples/generative/run_hllm_movielens.py \
    --backbone llm --use_lora \
    --loss_type cross_entropy \
    --max_seq_len 50 --batch_size 8 --accumulation_steps 16 --amp \
    --learning_rate 1e-4 --weight_decay 1e-5 \
    --epoch 3 --seed 2022 --device cuda --save_dir outputs/P

# L-S0（对照组：P → 均匀负例 SFT）
python examples/generative/run_hllm_movielens.py \
    --backbone llm --use_lora \
    --loss_type sampled_softmax \
    --num_negatives 128 \
    --load_trainable outputs/P/model_trainable.pt \
    --max_seq_len 50 --batch_size 8 --accumulation_steps 16 --amp \
    --learning_rate 1e-4 --weight_decay 1e-5 \
    --epoch 7 --seed 2022 --device cuda --save_dir outputs/S0

# L-S1（主方法：P → M3 难负例 SFT）：
python examples/generative/run_hllm_movielens.py \
    --backbone llm --use_lora \
    --loss_type sampled_softmax \
    --in_batch_neg --q_sample --num_negatives 128 --neg_alpha 0.5 \
    --load_trainable outputs/P/model_trainable.pt \
    --max_seq_len 50 --batch_size 8 --accumulation_steps 16 --amp \
    --learning_rate 1e-4 --weight_decay 1e-5 \
    --epoch 7 --seed 2022 --device cuda --save_dir outputs/S1

# L-S0+GRPO：S0 的 SFT 基础上 GRPO 后训练（全目录策略）
python examples/generative/run_hllm_movielens.py \
    --backbone llm --use_lora --stage grpo \
    --load_trainable outputs/S0/model_trainable.pt \
    --grpo_group 64 --grpo_beta 0.5 --grpo_clip_eps 0.2 \
    --grpo_reward shaped --grpo_lambda 0.5 --grpo_epochs 4 \
    --max_seq_len 50 --batch_size 16 --amp \
    --learning_rate 2e-5 --weight_decay 1e-5 \
    --epoch 3 --seed 2022 --device cuda --save_dir outputs/G_S0

# L-S1+GRPO：S1 的 SFT 基础上 GRPO 后训练（全目录策略）
python examples/generative/run_hllm_movielens.py \
    --backbone llm --use_lora --stage grpo \
    --load_trainable outputs/S1/model_trainable.pt \
    --grpo_group 64 --grpo_beta 0.5 --grpo_clip_eps 0.2 \
    --grpo_reward shaped --grpo_lambda 0.5 --grpo_epochs 4 \
    --max_seq_len 50 --batch_size 16 --amp \
    --learning_rate 2e-5 --weight_decay 1e-5 \
    --epoch 3 --seed 2022 --device cuda --save_dir outputs/G_S1
```

每次运行结束自动打印 test 集全目录 HR/NDCG@10/50/200。LLM 阶段 checkpoint 仅存可训练部分（`model_trainable.pt`，约 40MB）。

## 改动说明

相对 torch-rechub 原仓库的关键改动：

- `torch_rechub/models/generative/user_llm.py`（新增）：加载预训练 LLM 并注入 LoRA（冻结基座）
- `torch_rechub/models/generative/hllm.py`：支持 user_model 前向（inputs_embeds + 梯度检查点配套）、`score_items(paired=True)` 一维配对与二维组内打分、`load_trainable_state_dict` 可训练权重加载（含缺失校验）；
- `torch_rechub/trainers/seq_trainer.py`：`q_table / in_batch_neg / q_sample / curriculum_epoch` 参数与负例课程；负例采样抽为 `_sample_negatives`（SFT 与 GRPO 共用）；`save_mode='trainable'` 落盘与早停联动；
- `torch_rechub/basic/rl_loss.py`、`torch_rechub/trainers/grpo_trainer.py`（新增）：GRPO 损失（PPO-clip + k3 KL）与 `GRPOSeqTrainer`（全目录策略 rollout：从 π_θ 采样 G 个动作 / π_old 快照 / reward / 组内标准化优势；内更新在全目录 softmax 上复现 π_θ 的采样动作概率）；
- `examples/generative/run_hllm_movielens.py`：`--backbone llm --use_lora --load_trainable --stage {sft,grpo} --grpo_*` 等 CLI；三阶段工件（`model_trainable.pt`）串联。

## 致谢

- Datawhale [torch-rechub](https://github.com/datawhalechina/torch-rechub)：HLLM 基线、SeqTrainer 与数据预处理管线
- ByteDance [HLLM](https://github.com/bytedance/HLLM)：生成式推荐原始方法
- [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)：User 塔与物品文本嵌入的基座
- [MovieLens-1M](https://grouplens.org/datasets/movielens/)：实验数据集

## 附录：早期负采样矩阵实验（小编码器，seq 200）

在升级 LLM 骨干之前，先在原版 2 层小编码器上做过完整的负采样策略矩阵：以 B1（全词表 NCE）为上限参照、B2（课程 + 均匀随机）为对照，验证 in-batch（M1）、流行度 q 采样（M2）及双源组合（M3）在双侧 logQ 修正下的净收益。期间定位并修复过一版 logQ 符号错误（组合版深位指标骤降），修正后 M3 在同课程对照上全面领先。协议与主表不同（seq 200、全词表 NCE、10 epoch、小编码器），仅作历史参照；结论（难负例增益集中于头部、流行度采样利于深位、logQ 必须双侧统一）在 L-S1 与 GRPO 阶段被复用。

| 实验 | 负例策略 | Hit@10 | Hit@50 | Hit@200 | NDCG@10 | NDCG@50 | NDCG@200 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 全词表 NCE | 0.0305 | 0.1228 | 0.3291 | 0.0136 | 0.0333 | 0.0641 |
| B2 | 课程 + 均匀随机 | 0.0232 | 0.1015 | 0.2939 | 0.0114 | 0.0281 | 0.0565 |
| M1 | 课程 + in-batch + logq 修正 | 0.0283 | 0.1187 | 0.3053 | 0.0137 | 0.0329 | 0.0607 |
| M2 | 课程 + 流行度采样 + logq 修正 | 0.0278 | 0.1212 | 0.3329 | 0.0127 | 0.0323 | 0.0636 |
| M3 | 课程 + in-batch + 流行度采样 + logq 修正 | 0.0293 | 0.1214 | 0.3248 | 0.0133 | 0.0330 | 0.0632 |
