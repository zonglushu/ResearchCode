# my_project

A minimal scaffolding for fine-tuning a Hugging Face causal language model and running inference, with both Python scripts and Colab-friendly notebooks.

## Structure

```
my_project/
├── notebooks/
│   ├── train.ipynb          # Colab 训练入口
│   └── inference.ipynb      # Colab 推理入口
├── configs/
│   ├── train.yaml
│   └── inference.yaml
├── model/
│   ├── loader.py
│   ├── my_model.py
│   └── tokenizer.py
├── trainer/
│   ├── dataset.py
│   ├── trainer.py
│   └── collate.py
├── inference/
│   └── infer.py
├── utils/
│   ├── logger.py
│   ├── saver.py
│   └── common.py
├── checkpoints/
├── requirements.txt
└── README.md
```

## Quickstart

### Install

In Colab or local environment:

```bash
pip install -r requirements.txt
```

### Train

```bash
python trainer/trainer.py --config configs/train.yaml
```

Adjust `configs/train.yaml` to change model, dataset, and training parameters.

### Inference

```bash
python inference/infer.py --config configs/inference.yaml --prompt "Hello, how are you?"
```

This loads the latest checkpoint from `checkpoints/` if present.

## Notes

- Default model: `meta-llama/Llama-3.2-1B-Instruct`. You can swap to any HF causal LM.
- Datasets: uses Hugging Face `datasets`. Ensure the `text_field` exists or customize the mapping.
- Accelerate handles device placement and mixed precision. Configure in `train.yaml`.
- Checkpoints are lightweight PyTorch `.pt` files storing `model_state_dict` only.
