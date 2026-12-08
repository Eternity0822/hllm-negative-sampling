
"""Pretrained causal LLM backbone (User LLM) for HLLM, with optional LoRA."""

def build_user_llm(model_name_or_path, use_lora=True, lora_r=16, lora_alpha=32,
                   lora_dropout=0.05, gradient_checkpointing=True, target_modules=None):
    """加载预训练因果 LLM 作为 HLLM 的 User LLM，默认冻结主干 + LoRA。

    Args:
        model_name_or_path: HF repo id 或本地目录（必须与生成 item embedding
            的模型一致，TinyLlama 场景为 TinyLlama/TinyLlama-1.1B-Chat-v1.0）。
        use_lora: True 冻结基座只训 LoRA；False 全参微调（T4 上不要开）。
        lora_r / lora_alpha: LoRA 秩与缩放系数（惯例 alpha = 2r）。
        gradient_checkpointing: 激活重计算，用 ~30% 速度换大幅显存。
        target_modules: 挂 LoRA 的线性层名，TinyLlama 即注意力 Q/K/V/O。
    Returns:
        nn.Module: config.hidden_size == 2048，接受 inputs_embeds。
    """
    from transformers import AutoModel

    base_model = AutoModel.from_pretrained(model_name_or_path, trust_remote_code=False)
    base_model.config.use_cache = False  # 训练不用 KV cache，且与 checkpointing 冲突
    if gradient_checkpointing:
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})

    if not use_lora:
        return base_model

    from peft import LoraConfig, get_peft_model
    lora_config = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        target_modules=list(target_modules or ("q_proj", "k_proj", "v_proj", "o_proj")), # 挂注意力性价比最高
        bias="none",
    )
    model = get_peft_model(base_model, lora_config) # 注入 A/B 小矩阵 + 自动把基座所有参数冻结（requires_grad=False）
    model.print_trainable_parameters()  # 预期：~5.8M 可训练 / 1.1B 总量
    return model