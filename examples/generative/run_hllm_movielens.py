"""HLLM Model Example on MovieLens Dataset.

Architecture Overview:
- Item Embeddings: Pre-computed using LLM (offline)
- User encoder: small, randomly initialized Transformer blocks (trainable)
- Loss: NCE Loss on model-scaled cos-sim logits

This is a lightweight implementation that uses pre-computed item embeddings
instead of the full end-to-end training with Item LLM.
"""

import os
import pickle
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

from torch_rechub.basic.metric import topk_metrics
from torch_rechub.models.generative.hllm import HLLMModel
from torch_rechub.trainers.seq_trainer import SeqTrainer
from torch_rechub.utils.data import SequenceDataGenerator

# Get the directory where this script is located
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_DATA_DIR = os.path.join(_SCRIPT_DIR, "data", "ml-1m", "processed")

# Official ByteDance HLLM default configurations
DEFAULT_CONFIG = {
    'MAX_ITEM_LIST_LENGTH': 50,
    'MAX_TEXT_LENGTH': 256,
    'item_emb_token_n': 1,
    'loss': 'nce',
    'num_negatives': 512,
    'learning_rate': 1e-4,
    'weight_decay': 0.01,
    'epochs': 5,
}


def check_training_environment(device, model_type, dataset_path):
    """Check GPU, CUDA, VRAM, and required files for training.

    Args:
        device (str): Device to use ('cuda' or 'cpu').
        model_type (str): Type of LLM ('tinyllama' or 'baichuan2').
        dataset_path (str): Path to dataset directory.

    Returns:
        bool: True if environment is suitable, False otherwise.
    """
    print("\n" + "=" * 80)
    print("训练环境检查")
    print("=" * 80)

    # Check CUDA availability
    if device == 'cuda':
        if not torch.cuda.is_available():
            print("❌ 错误：指定了 --device cuda，但系统中没有可用的 GPU")
            print("   请检查 GPU 驱动程序或使用 --device cpu")
            return False

        print("✅ GPU 可用")
        print(f"   GPU 名称: {torch.cuda.get_device_name(0)}")

        # Check VRAM
        total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"   总显存: {total_memory:.2f} GB")

        print("   显存取决于物品目录、编码器宽度和序列长度，不能只按卡容量保证。")
        print("   小显存可尝试 --d_model 256 --batch_size 8 --max_seq_len 50 --loss_type sampled_softmax --amp")
    else:
        print("✅ 使用 CPU 进行训练（速度会很慢）")

    # Check item embeddings file
    emb_file = os.path.join(dataset_path, f'item_embeddings_{model_type}.pt')
    if not os.path.exists(emb_file):
        print(f"\n❌ 错误：Item embeddings 文件不存在: {emb_file}")
        print("   请先运行以下命令生成 embeddings：")
        print("   cd examples/generative/data/ml-1m")
        print(f"   python preprocess_hllm_data.py --model_type {model_type} --device {device}")
        return False

    print("✅ Item embeddings 文件存在")

    # Check data files
    required_files = ['vocab.pkl', 'train_data.pkl', 'val_data.pkl', 'test_data.pkl']
    for fname in required_files:
        fpath = os.path.join(dataset_path, fname)
        if not os.path.exists(fpath):
            print(f"\n❌ 错误：数据文件不存在: {fpath}")
            print("   请先运行以下命令预处理数据：")
            print("   cd examples/generative/data/ml-1m")
            print("   python preprocess_ml_hstu.py")
            return False

    print("✅ 所有数据文件存在")
    print("✅ 环境检查通过\n")
    return True


def get_movielens_data(data_dir=None):
    """Load preprocessed MovieLens-1M data from disk.

    Args:
        data_dir (str): Directory containing preprocessed files.
                       If None, uses default path relative to script location.

    Returns:
        tuple: ``(train_data, val_data, test_data, vocab_size)``.
    """
    print("加载真实数据...")

    # Use default path if not provided
    if data_dir is None:
        data_dir = _DEFAULT_DATA_DIR

    # Convert to absolute path
    data_dir = os.path.abspath(data_dir)

    if not os.path.exists(data_dir):
        print(f"数据目录不存在: {data_dir}")
        print("请先运行: python examples/generative/data/ml-1m/preprocess_ml_hstu.py")
        return None

    # 加载词表
    vocab_file = os.path.join(data_dir, 'vocab.pkl')
    with open(vocab_file, 'rb') as f:
        vocab = pickle.load(f)
    item_to_idx = vocab['item_to_idx'] if 'item_to_idx' in vocab else vocab
    vocab_size = max(item_to_idx.values()) + 1

    # 加载数据
    train_file = os.path.join(data_dir, 'train_data.pkl')
    val_file = os.path.join(data_dir, 'val_data.pkl')
    test_file = os.path.join(data_dir, 'test_data.pkl')

    with open(train_file, 'rb') as f:
        train_data = pickle.load(f)
    with open(val_file, 'rb') as f:
        val_data = pickle.load(f)
    with open(test_file, 'rb') as f:
        test_data = pickle.load(f)

    print(f"数据加载完成: vocab_size={vocab_size}")
    return train_data, val_data, test_data, vocab_size


def load_item_embeddings(data_dir, model_type='tinyllama'):
    """Load pre-computed item embeddings.
    
    Args:
        data_dir (str): Directory containing item_embeddings.pt.
        model_type (str): Type of LLM used ('tinyllama' or 'baichuan2').
        
    Returns:
        Tensor: Item embeddings of shape (vocab_size, d_model).
    """
    emb_file = os.path.join(data_dir, f'item_embeddings_{model_type}.pt')

    if not os.path.exists(emb_file):
        print(f"❌ Item embeddings文件不存在: {emb_file}")
        print(f"请先运行: python examples/generative/data/ml-1m/preprocess_hllm_data.py --model_type {model_type}")
        return None

    embeddings = torch.load(emb_file, map_location='cpu')
    print(f"✅ 加载item embeddings: {embeddings.shape}")
    return embeddings


def main(dataset_path, model_type, epoch, learning_rate, batch_size, weight_decay, device, save_dir, seed, max_seq_len, loss_type='nce', d_model=None, num_negatives=128, accumulation_steps=1, amp=False, learn_temperature=False,
         curriculum_epoch=None, in_batch_neg=False, q_sample=False, neg_alpha=0.5, backbone='transformer', load_trainable=None, use_lora=False, lora_r=16, lora_alpha=32, llm_name=None,
         stage='sft', grpo_group=16, grpo_beta=0.05, grpo_clip_eps=0.2, grpo_reward='shaped', grpo_lambda=0.5, grpo_epochs=2, ref_trainable=None):
    """Main training and evaluation entry point."""
    torch.manual_seed(seed)
    if stage == 'grpo' and (backbone != 'llm' or not load_trainable):
        raise ValueError("--stage grpo 需要 --backbone llm 和 --load_trainable outputs/S1/model_trainable.pt")

    print("=" * 80)
    print(f"HLLM Model Example on MovieLens ({model_type})")
    print("=" * 80)

    # Convert to absolute path and display
    dataset_path = os.path.abspath(dataset_path)
    print(f"\n📂 数据目录: {dataset_path}\n")

    # Check training environment
    if not check_training_environment(device, model_type, dataset_path):
        sys.exit(1)

    # Load data
    print("\nLoading data...")
    result = get_movielens_data(dataset_path)
    if result is None:
        return

    train_data, val_data, test_data, vocab_size = result

    # MovieLens preprocessing left-pads histories; retain the most recent events.
    for data in [train_data, val_data, test_data]:
        for key in ['seq_tokens', 'seq_positions', 'seq_time_diffs']:
            data[key] = np.asarray(data[key])[:, -max_seq_len:] # 按 max_seq_len 截取最近事件

    # Load item embeddings
    print("\nLoading item embeddings...")
    item_embeddings = load_item_embeddings(dataset_path, model_type)
    if item_embeddings is None:
        return

    # Auto-detect d_model from item embeddings dimension
    d_model = item_embeddings.shape[1] if d_model is None else d_model
    print(f"✅ 缓存 embedding 维度: {item_embeddings.shape[1]}，User 编码器维度: {d_model}")

    # Model hyper-parameters
    # Adjust n_heads based on d_model to ensure d_model % n_heads == 0
    if d_model >= 2048:
        n_heads = 16  # For TinyLlama (2048) or Baichuan2 (4096)
    elif d_model >= 512:
        n_heads = 8
    else:
        n_heads = 4

    n_layers = 2

    print(f"Device: {device}")
    print(f"Hidden dim: {d_model}")
    print(f"Num heads: {n_heads}")
    print(f"Num layers: {n_layers}")
    print(f"Max sequence length: {max_seq_len}")

    # Build data loaders
    print("\nBuilding data loaders...")
    train_gen = SequenceDataGenerator(train_data['seq_tokens'], train_data['seq_positions'], train_data['targets'], train_data['seq_time_diffs'])
    val_gen = SequenceDataGenerator(val_data['seq_tokens'], val_data['seq_positions'], val_data['targets'], val_data['seq_time_diffs'])
    test_gen = SequenceDataGenerator(test_data['seq_tokens'], test_data['seq_positions'], test_data['targets'], test_data['seq_time_diffs'])

    train_dataloader = train_gen.generate_dataloader(batch_size=batch_size, num_workers=0)[0]
    val_dataloader = val_gen.generate_dataloader(batch_size=batch_size, num_workers=0, shuffle=False)[0]
    test_dataloader = test_gen.generate_dataloader(batch_size=batch_size, num_workers=0, shuffle=False)[0]

    print(f"Train size: {len(train_dataloader.dataset)}")
    print(f"Val size: {len(val_dataloader.dataset)}")
    print(f"Test size: {len(test_dataloader.dataset)}")

    # 流行度分布：q_i ∝ (freq_i + 1)^alpha，只用 train 集，防止泄漏
    # 无条件构造，仅在 --in_batch_neg / --q_sample 开启时使用（in-batch / q 采样负例的 logQ 修正）
    freq = np.zeros(vocab_size, dtype=np.float64)
    for arr in (train_data['seq_tokens'], train_data['targets']): # 遍历每个用户的交互序列
        # freq[i] 表示 item i 在训练集中被交互的次数，为 train 集上的全局统计量
        freq += np.bincount(np.asarray(arr).ravel(), minlength=vocab_size)
    # 排除 PAD
    freq[0] = 0.0
    q = np.power(freq + 1.0, neg_alpha) # 加一平滑，如果某个物品频次为 0，直接 0 ** 0.5 = 0 会让它的采样概率为 0，永远抽不到
    q[0] = 0.0
    q = q / q.sum() # 归一化为概率分布
    q_table = torch.tensor(q, dtype=torch.float32)

    # Create model
    print("\nCreating model...")
    user_model = None
    force_projection = False
    if backbone == 'llm':
        from torch_rechub.models.generative.user_llm import build_user_llm
        if llm_name is None and model_type != 'tinyllama':
            raise ValueError("User LLM 必须与生成 item embedding 的模型一致：非 tinyllama 请用 --llm_name 显式指定")
        llm_name = llm_name or 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'  # 必须与 preprocess_hllm_data.py 一致
        if not use_lora:
            print("⚠️ 警告: --backbone llm 且未加 --use_lora = 全参微调 1.1B，Adam 状态约需 20GB+ 显存，T4 必 OOM")
        user_model = build_user_llm(llm_name, use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha,
                                    lora_dropout=0.0 if stage == 'grpo' else 0.05)  # RL 阶段关 dropout：保证 ρ 与 KL 度量的是策略变化而非 dropout 噪声
        d_model = user_model.config.hidden_size  # 2048，与缓存 embedding 维度一致
        force_projection = True

    model = HLLMModel(
        item_embeddings=item_embeddings,
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        max_seq_len=max_seq_len,
        dropout=0.1,
        project_items=True,
        learn_temperature=learn_temperature,
        user_model=user_model,
        force_projection=force_projection,
    )

    if load_trainable:
        print(f"加载可训练权重: {load_trainable}")
        model.load_trainable_state_dict(load_trainable)    
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")

    ref_model = None
    if stage == 'grpo':
        # （入口已校验 backbone==llm 且 load_trainable 非空）
        # KL 参考 = 冻结的 SFT 模型：必须另建一份 user_model，绝不能与 policy 共享模块（否则 KL 恒为 0）
        ref_user_model = build_user_llm(llm_name, use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha)  # ref 走 eval，dropout 无影响
        ref_model = HLLMModel(
            item_embeddings=item_embeddings,
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            max_seq_len=max_seq_len,
            dropout=0.1,
            project_items=True,
            learn_temperature=learn_temperature,
            user_model=ref_user_model,
            force_projection=force_projection,
        )
        ref_model.load_trainable_state_dict(ref_trainable or load_trainable)
        ref_model.eval()
        print("✅ GRPO 参考模型就绪（SFT 权重，冻结）")

    # Create trainer
    print("\nCreating trainer...")
    # Configure loss function parameters
    if stage == 'grpo':
        loss_type = 'sampled_softmax'  # 借用父类构造验证（需要 encode/score_items/vocab_size）
        loss_params = {'num_negatives': grpo_group}  # GRPO 中复用为采样动作数 G
    elif loss_type == 'sampled_softmax':
        loss_params = {'num_negatives': num_negatives, 'negative_similarity_threshold': 0.99}
    elif loss_type == 'nce':
        loss_params = {"temperature": 1.0, "ignore_index": 0}
    else:
        loss_params = {"ignore_index": 0}

    trainer_common = dict(
        optimizer_fn=torch.optim.Adam,
        optimizer_params={
            "lr": learning_rate,
            "weight_decay": weight_decay
        },
        n_epoch=epoch,
        earlystop_patience=10,
        device=device,
        model_path=save_dir,
        loss_type=loss_type,
        loss_params=loss_params,
        accumulation_steps=accumulation_steps,
        amp=amp,
        curriculum_epoch=curriculum_epoch,
        save_mode='trainable' if backbone == 'llm' else 'full',
    )
    if stage == 'grpo':
        from torch_rechub.trainers.grpo_trainer import GRPOSeqTrainer
        trainer_common.pop('curriculum_epoch')  # GRPO 无课程概念
        # 全目录 GRPO 不再依赖 in_batch_neg / q_sample / q_table
        trainer = GRPOSeqTrainer(
            model,
            ref_model=ref_model,
            grpo_epochs=grpo_epochs,
            beta=grpo_beta,
            clip_eps=grpo_clip_eps,
            reward=grpo_reward,
            lambda_sim=grpo_lambda,
            **trainer_common,
        )
        print(f"✅ GRPO 后训练（全目录策略）：reward={grpo_reward}, group={grpo_group}, beta={grpo_beta}, inner_epochs={grpo_epochs}")
    else:
        trainer_common['q_table'] = q_table
        trainer_common['in_batch_neg'] = in_batch_neg
        trainer_common['q_sample'] = q_sample
        trainer = SeqTrainer(model, **trainer_common)
        print(f"✅ 使用 {loss_type.upper()} Loss 函数")

    # Train model
    print("\nStart training...")
    # 在训练集上训练，在验证集上计算指标
    trainer.fit(train_dataloader, val_dataloader)

    # Evaluate model
    print("\nEvaluating model...")
    test_loss, test_accuracy = trainer.evaluate(test_dataloader) # 在测试集上评估
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    # Evaluate ranking metrics
    print("\nComputing ranking metrics...")
    topKs = sorted({min(k, vocab_size - 1) for k in [10, 50, 200]})
    predictions = trainer.predict(test_dataloader, top_k=max(topKs)) # [test 样本数, topk(id)]
    # y_true = {
    #     "0":     第 0 个样本的目标物品 id,
    #     "1":     第 1 个样本的目标物品 id,
    #     ...
    #     "N-1":   第 N - 1 个样本的目标物品 id,
    # }
    y_true = {str(i): [int(target)] for i, target in enumerate(test_data['targets'])}
    # y_pred = {
    #     "0":     第 0 个样本的预测 topk 物品 id,
    #     "1":     第 1 个样本的预测 topk 物品 id,
    #     ...
    #     "N-1":   第 N - 1 个样本的预测 topk 物品 id,
    # }
    y_pred = {str(i): items.tolist() for i, items in enumerate(predictions)} # 按分数降序
    ranking_results = topk_metrics(y_true, y_pred, topKs=topKs)

    print("\nRanking metrics on the test set:")
    print("=" * 50)
    for metric_name in ["Hit", "NDCG"]:
        for result_str in ranking_results[metric_name]:
            print(result_str)
    print("=" * 50)

    print("\n" + "=" * 80)
    print("Training finished!")
    print("=" * 80)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='HLLM Model Example on MovieLens Dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Small encoder with frozen Item LLM embeddings (not a pretrained User LLM)
  python examples/generative/run_hllm_movielens.py --d_model 256 --batch_size 8 --max_seq_len 50 --loss_type sampled_softmax --amp

  # From project root directory
  python examples/generative/run_hllm_movielens.py --model_type tinyllama --device cuda

  # With custom dataset path
  python examples/generative/run_hllm_movielens.py --dataset_path ./examples/generative/data/ml-1m/processed/ --model_type tinyllama --device cuda
        """
    )
    parser.add_argument('--dataset_path', default=None, help='Path to dataset directory (default: auto-detect from script location)')
    parser.add_argument('--model_type', default='tinyllama', choices=['tinyllama', 'baichuan2'], help='Type of LLM to use')
    parser.add_argument('--epoch', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'], help='Device to use')
    parser.add_argument('--save_dir', default='./', help='Directory to save model')
    parser.add_argument('--seed', type=int, default=2022, help='Random seed')
    parser.add_argument('--max_seq_len', type=int, default=200, help='Maximum sequence length')
    parser.add_argument('--loss_type', default='nce', choices=['cross_entropy', 'nce', 'sampled_softmax'], help='Legacy nce uses full vocabulary; sampled_softmax uses sampled negatives')
    parser.add_argument('--d_model', type=int, default=None, help='Optional small encoder width, e.g. 256; default matches item embeddings')
    parser.add_argument('--num_negatives', type=int, default=128)
    parser.add_argument('--accumulation_steps', type=int, default=1)
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--learn_temperature', action='store_true')
    parser.add_argument('--curriculum_epoch', type=int, default=None, help='前 N 个 epoch 全词表 CE，之后切采样负例（负例课程）')
    parser.add_argument('--in_batch_neg', action='store_true', help='负例全部来自 in-batch 采样 + logQ 修正（M1/M3）')
    parser.add_argument('--q_sample', action='store_true', help='负例全部来自流行度 q 采样 + logQ 修正（M2/M3）')
    parser.add_argument('--neg_alpha', type=float, default=0.5, help='q_i ∝ (freq+1)^alpha 的指数')
    
    parser.add_argument('--backbone', default='transformer', choices=['transformer', 'llm'],
                    help='llm=冻结 TinyLlama 作 User LLM（三阶段管线）；transformer=原随机初始化小编码器')
    parser.add_argument('--llm_name', default=None,
                        help='User LLM HF id，默认与 item embedding 生成模型一致 (TinyLlama/TinyLlama-1.1B-Chat-v1.0)')
    parser.add_argument('--use_lora', action='store_true', help='--backbone llm 时冻结主干只训 LoRA')
    parser.add_argument('--lora_r', type=int, default=16)
    parser.add_argument('--lora_alpha', type=int, default=32)
    parser.add_argument('--load_trainable', default=None, help='加载 model_trainable.pt（预训练→SFT、SFT→GRPO 的续训入口）')

    parser.add_argument('--stage', default='sft', choices=['sft', 'grpo'], help='sft=阶段2监督微调；grpo=阶段3组相对策略优化')
    parser.add_argument('--grpo_group', type=int, default=64, help='GRPO 组大小 = 从 π_θ 采样的动作数（建议 32~128，需足够使目标被采到）')
    parser.add_argument('--grpo_beta', type=float, default=0.5, help='KL(πθ‖πref) 系数，建议 0.3~1.0')
    parser.add_argument('--grpo_clip_eps', type=float, default=0.2, help='PPO 裁剪半径')
    parser.add_argument('--grpo_reward', default='shaped', choices=['shaped', 'hit'], help='reward 形状：hit=二值命中，shaped=命中+语义相似度稠密')
    parser.add_argument('--grpo_lambda', type=float, default=0.5, help='shaped reward 中非命中动作的语义相似度系数')
    parser.add_argument('--grpo_epochs', type=int, default=4, help='每次 rollout 的内更新次数（>=2 时 PPO-clip 生效）')
    parser.add_argument('--ref_trainable', default=None, help='GRPO 参考模型 checkpoint，默认同 --load_trainable（SFT 权重）')
    
    args = parser.parse_args()

    # Use default path if not provided
    dataset_path = args.dataset_path if args.dataset_path else _DEFAULT_DATA_DIR

    main(
        dataset_path,
        args.model_type,
        args.epoch,
        args.learning_rate,
        args.batch_size,
        args.weight_decay,
        args.device,
        args.save_dir,
        args.seed,
        args.max_seq_len,
        args.loss_type,
        args.d_model,
        args.num_negatives,
        args.accumulation_steps,
        args.amp,
        args.learn_temperature,
        args.curriculum_epoch,
        args.in_batch_neg,
        args.q_sample,
        args.neg_alpha,
        args.backbone, 
        args.load_trainable,
        args.use_lora,
        args.lora_r,
        args.lora_alpha,
        args.llm_name,
        args.stage,
        args.grpo_group,
        args.grpo_beta,
        args.grpo_clip_eps,
        args.grpo_reward,
        args.grpo_lambda,
        args.grpo_epochs,
        args.ref_trainable
    )
