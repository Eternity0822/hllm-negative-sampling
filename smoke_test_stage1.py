"""Stage1 改造冒烟测试（CPU、小维度、mock User LLM，模拟 peft 冻结基座 + 可训 LoRA）。"""
import os
import shutil
import tempfile

import numpy as np
import torch
import torch.nn as nn

from torch_rechub.models.generative.hllm import HLLMModel
from torch_rechub.trainers.seq_trainer import SeqTrainer
from torch_rechub.utils.data import SequenceDataGenerator

VOCAB, D_IN, D_MODEL, N, L = 12, 8, 16, 24, 5


class MockOutputs:
    def __init__(self, h):
        self.last_hidden_state = h


class MockUserLLM(nn.Module):
    """模拟 get_peft_model 的产物：config/get_input_embeddings 转发、基座冻结、LoRA 可训。"""

    def __init__(self, hidden):
        super().__init__()

        class _Cfg:
            hidden_size = hidden

        self.config = _Cfg()
        self.embed = nn.Embedding(10, hidden)  # 仅用于 dtype 探测，模拟冻结基座
        for p in self.embed.parameters():
            p.requires_grad_(False)
        self.lora = nn.Parameter(torch.full((hidden, hidden), 0.01))  # 特征值，检测是否被 _init_weights 覆盖
        self.is_gradient_checkpointing = False

    def get_input_embeddings(self):
        return self.embed

    def forward(self, inputs_embeds=None, attention_mask=None, use_cache=False, return_dict=True):
        return MockOutputs(inputs_embeds + inputs_embeds @ self.lora)


def make_loader(batch_size):
    rng = np.random.default_rng(0)
    seq = rng.integers(0, VOCAB, size=(N, L))
    seq[:, -1] = np.where(seq[:, -1] == 0, 1, seq[:, -1])  # 每行至少一个非 PAD
    seq = seq.astype(np.int64)
    pos = np.tile(np.arange(L), (N, 1))
    tgt = rng.integers(1, VOCAB, size=N).astype(np.int64)
    times = np.zeros((N, L), dtype=np.float32)
    gen = SequenceDataGenerator(seq, pos, tgt, times)
    return gen.generate_dataloader(batch_size=batch_size, num_workers=0, shuffle=False)[0]


def build_model():
    emb = torch.randn(VOCAB, D_IN)
    emb[0] = 0
    return HLLMModel(item_embeddings=emb, vocab_size=VOCAB, d_model=D_MODEL,
                     n_layers=2, max_seq_len=L, dropout=0.0,
                     project_items=True, user_model=MockUserLLM(D_MODEL), force_projection=True)


# 1. force_projection：等维/不等维都应产出可训练 Linear
m = build_model()
assert isinstance(m.item_projection, nn.Linear), "force_projection 未生效"

# 2. _init_weights 不覆盖 user_model.*：LoRA 特征值必须保持 0.01
assert torch.all(m.user_model.lora == 0.01), "user_model.* 被 _init_weights 覆盖！"

# 3. 前向形状与梯度流向
seq = torch.randint(1, VOCAB, (3, L))
times = torch.zeros(3, L)
logits = m(seq, times)
assert logits.shape == (3, L, VOCAB), logits.shape
logits.sum().backward()
assert m.item_projection.weight.grad is not None and m.user_model.lora.grad is not None, "可训练参数无梯度"
assert m.user_model.embed.weight.grad is None, "冻结基座不应有梯度"
print("PASS 1-3: 建模/初始化保护/梯度流向")

# 4. trainable 模式训练 + 小 checkpoint 落盘 + 续训加载
tmp = tempfile.mkdtemp()
m2 = build_model()
train_dl = make_loader(8)
trainer = SeqTrainer(m2, n_epoch=2, device='cpu', model_path=tmp,
                     loss_type='cross_entropy', save_mode='trainable')
trainer.fit(train_dl, make_loader(8))
ckpt = os.path.join(tmp, 'model_trainable.pt')
assert os.path.exists(ckpt), "未产出 model_trainable.pt"
state = torch.load(ckpt, map_location='cpu', weights_only=True)
trainable = {n for n, p in m2.named_parameters() if p.requires_grad}
assert set(state) == trainable, f"checkpoint 键不匹配: {set(state) ^ trainable}"
assert 'item_embeddings' not in state, "冻结 buffer 不应入 checkpoint"
lora_before = m2.user_model.lora.detach().clone()

m3 = build_model()
m3.load_trainable_state_dict(ckpt)
assert torch.allclose(m3.user_model.lora, lora_before), "续训加载后 LoRA 不一致"
assert torch.allclose(m3.item_projection.weight, m2.item_projection.weight), "续训加载后投影不一致"
preds = trainer.predict(make_loader(8), top_k=5)
assert preds.shape == (N, 5) and int(preds.max()) < VOCAB
print("PASS 4: trainable 保存/加载/predict，checkpoint 大小 %.1f KB" % (os.path.getsize(ckpt) / 1024))

# 5. full 模式回归：旧实验路径不变（model.pth、完整 state_dict）
m4 = HLLMModel(item_embeddings=torch.randn(VOCAB, D_MODEL), vocab_size=VOCAB,
               d_model=D_MODEL, n_layers=2, max_seq_len=L, dropout=0.0)  # 原小编码器路径
tmp_full = tempfile.mkdtemp()
tr_full = SeqTrainer(m4, n_epoch=1, device='cpu', model_path=tmp_full, loss_type='cross_entropy')
tr_full.fit(make_loader(8), make_loader(8))
assert os.path.exists(os.path.join(tmp_full, 'model.pth')), "full 模式 model.pth 丢失"
full_state = torch.load(os.path.join(tmp_full, 'model.pth'), map_location='cpu', weights_only=False)
assert 'item_embeddings' in full_state and 'position_embedding.weight' in full_state
print("PASS 5: full 模式回归正常")

shutil.rmtree(tmp)
shutil.rmtree(tmp_full)
print("ALL SMOKE TESTS PASSED")
