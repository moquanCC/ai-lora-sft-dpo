# 基于开源小模型的 LoRA SFT 与 DPO 后训练流程实践

本项目演示一个完整的小模型后训练流程：中文 instruction 数据清洗、chat template 标准化、LoRA SFT 微调、DPO 偏好优化，以及上线前的简单质量验证。

## 技术栈

- Python
- PyTorch
- Hugging Face Transformers
- Datasets
- PEFT
- TRL
- LoRA
- DPO
- Evaluate

## 项目结构

```text
.
├── configs/
│   ├── dpo.yaml
│   └── sft.yaml
├── data/raw/
│   ├── instructions.jsonl
│   └── preferences.jsonl
├── src/
│   ├── data_utils.py
│   ├── evaluate_model.py
│   ├── prepare_data.py
│   ├── train_dpo.py
│   └── train_sft.py
├── tests/
│   └── test_data_utils.py
├── requirements.txt
└── README.md
```

## 快速开始

1. 安装依赖：

```bash
pip install -r requirements.txt
```

2. 准备 SFT 与 DPO 数据：

```bash
python src/prepare_data.py --instruction-data data/raw/instructions.jsonl --preference-data data/raw/preferences.jsonl --output-dir data/processed
```

3. 执行 LoRA SFT：

```bash
python src/train_sft.py --config configs/sft.yaml
```

4. 执行 DPO 偏好优化：

```bash
python src/train_dpo.py --config configs/dpo.yaml
```

5. 质量验证：

```bash
python src/evaluate_model.py --model-path outputs/dpo-final --prompts data/processed/eval_prompts.jsonl
```

## 数据格式

SFT 输入采用 `messages` 格式：

```json
{"messages":[{"role":"system","content":"你是一个严谨的中文助手。"},{"role":"user","content":"解释 LoRA 的作用。"},{"role":"assistant","content":"LoRA 通过训练低秩适配矩阵来减少微调参数量。"}]}
```

DPO 输入采用 chosen/rejected 偏好样本：

```json
{"prompt":"解释 DPO 的核心思想。","chosen":"DPO 直接利用偏好对优化模型策略。","rejected":"DPO 只是普通分类器。"}
```

## 实验记录建议

建议至少记录以下信息：

- 基座模型名称、参数规模、数据量
- LoRA 参数：`r`、`alpha`、`dropout`、`target_modules`
- SFT 与 DPO 的训练步数、学习率、batch size
- 评估样例、输出完整性、事实性、格式规范性

## 注意事项

默认配置使用 `Qwen/Qwen2.5-0.5B-Instruct`，适合教学演示。若显存不足，可换成更小模型或开启 4-bit 量化。
