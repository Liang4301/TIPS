# TIPS

[![arXiv](https://img.shields.io/badge/arXiv-2603.16985-red)](https://arxiv.org/abs/2603.16985)

**Author:**
[Yu-Chen Den*](https://abnerteng.github.io/),
Kuan-Yu Chen*,
Kendro Vincent,
Tien-Hao Chang
(*Equal Contribution)

***Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2 (KDD)***

Official code implementation of KDD 2026 paper: **Integrating Inductive Biases in Transformers via Distillation for Financial Time Series Forecasting**  

## Setup

Install `uv` for package management

```bash
pip install uv && uv sync
```

[!NOTE] `mamba-ssm` need to be downloaded through their [official github](https://github.com/state-spaces/mamba)

Then create directories to store model checkpoints and predictions

```bash
mkdir output model data
```

## Preparing dataset

```bash
bash scripts/prepare_data.sh
```

## Train Transformer teachers with different attention masks/biases

```bash
python -m src.teacher_main --config_path configs/teacher.yaml
```

## Distill teachers into a single student

```bash
script here
```

## Citation

If you use this code, please cite the following:
```bibtex
@article{den2026integrating,
  title={Integrating Inductive Biases in Transformers via Distillation for Financial Time Series Forecasting},
  author={Den, Yu-Chen and Chen, Kuan-Yu and Vincent, Kendro and Chang, Darby Tien-Hao},
  journal={Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2},
  year={2026}
}
```
```
