import os

import hydra
import torch
import wandb
import numpy as np
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from .dataset import TSDataset
from .trainer import Trainer
from .utils import (
    dataloader_kwargs,
    prepare_market_data,
    seed_all,
    teacher_pred_path,
)
from .mapper import model_mapper
from .model.loss import SpearmanCorr


TEACHERS = [
    ("none", "new_transformer"),
    ("causal_past", "new_transformer"),
    ("causal_future", "new_transformer"),
    ("alibi", "new_transformer"),
    ("penguin", "new_transformer"),
    ("rpb", "new_transformer"),
    ("patch", "patch_transformer"),
]


def build_model_config(cfg: DictConfig, model_name: str, mask_type: str) -> dict:
    """Resolve the model's hyper-parameters and stamp the attention bias on it."""
    mconf = OmegaConf.to_container(cfg.model_conf[model_name], resolve=True)
    assert isinstance(mconf, dict), f"Unknown model config: {model_name}"

    if mask_type.endswith("_det"):
        mask_type = mask_type[:-4]

    if model_name == "new_transformer":
        mconf["mask_type"] = mask_type
    elif model_name in (
        "scale_transformer",
        "bias_transformer",
        "resmlp_transformer",
    ):
        mconf["mask_type"] = "none"
    elif model_name == "cs_gate_transformer":
        mconf["mask_type"] = "none"
        if mask_type.endswith("_noise"):
            mconf["state_mode"] = "same_noise"
        elif mask_type.endswith("_rand"):
            mconf["state_mode"] = "rand"
        elif mask_type.endswith("_const"):
            mconf["state_mode"] = "const"
        elif mask_type.endswith("_placebo"):
            mconf["state_mode"] = "roll"
        else:
            mconf["state_mode"] = "same"
    elif model_name == "patch_transformer":
        mconf["seq_len"] = cfg.seq_len

    return mconf


def run_config(cfg: DictConfig) -> dict:
    """Config for wandb, minus the bulky per-model hyper-parameter table."""
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)

    return {k: v for k, v in resolved.items() if k != "model_conf"}


@hydra.main(version_base=None, config_path="../configs", config_name="teacher")
def main(cfg: DictConfig) -> None:
    target = f"cumret_{cfg.target_range}"

    for bias_type, model_name in TEACHERS:
        for seed in cfg.seeds:
            for market in cfg.markets:
                data_path = f"data/{market}_stock.pkl"
                date_column = "datetime" if "csi" in market else "date"

                model_path = f"last_s{seed}.pt"
                expr_name = f"tips_teacher-{bias_type}_{market}"
                pred_paths = {
                    split: teacher_pred_path("output", expr_name, split, seed)
                    for split in ("train", "valid", "test")
                }

                if os.path.exists(f"model/{expr_name}/{model_path}") and all(
                    os.path.exists(path) for path in pred_paths.values()
                ):
                    print(f"Skipping {expr_name} seed {seed} — already exists.")
                    continue

                splits, test_dates = prepare_market_data(
                    cfg, target, data_path, date_column
                )
                roll_train_feat, roll_train_label, _ = splits["train"]
                roll_valid_feat, roll_valid_label, roll_valid_next_ret = splits["valid"]
                roll_test_feat, roll_test_label, roll_test_next_ret = splits["test"]

                mconf = build_model_config(cfg, model_name, bias_type)

                if cfg.wandb:
                    wandb.init(
                        project=cfg.wandb_project_name,
                        group=f"{market}_spearman",
                        job_type="teacher_training",
                        name=f"{expr_name}_seed{seed}",
                        config=run_config(cfg)
                        | {
                            "bias_type": bias_type,
                            "model_name": model_name,
                            "market": market,
                            "seed": seed,
                            "model_conf": mconf,
                        },
                    )

                seed_all(seed)
                dl_kwargs = dataloader_kwargs(cfg.batch_size)
                train_dataset = TSDataset(roll_train_feat, roll_train_label, None)
                train_loader_kwargs = dict(dl_kwargs)
                if os.environ.get("TIPS_DET_SHUFFLE"):
                    gen = torch.Generator()
                    gen.manual_seed(seed)
                    train_loader_kwargs["generator"] = gen
                train_loader = DataLoader(
                    train_dataset,
                    shuffle=True,
                    **train_loader_kwargs,
                )
                # Ordered copy of the train split: stage 2 consumes these
                # predictions as pseudo-labels, so row order must be preserved.
                train_pred_loader = DataLoader(
                    train_dataset,
                    shuffle=False,
                    **dl_kwargs,
                )
                valid_loader = DataLoader(
                    TSDataset(roll_valid_feat, roll_valid_label, roll_valid_next_ret),
                    shuffle=False,
                    **dl_kwargs,
                )
                test_loader = DataLoader(
                    TSDataset(roll_test_feat, roll_test_label, roll_test_next_ret),
                    shuffle=False,
                    **dl_kwargs,
                )

                print(f"Training teacher '{bias_type}' on {market}, seed {seed}")
                model = model_mapper[model_name](**mconf).to(cfg.device)
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=cfg.lr, weight_decay=0.0
                )
                trainer = Trainer(
                    model=model,
                    optimizer=optimizer,
                    loss_fn=SpearmanCorr(),
                    expr_name=expr_name,
                    device=cfg.device,
                    wandb_project=None if not cfg.wandb else wandb,
                )

                if not cfg.inference_only:
                    trainer.train(
                        train_loader=train_loader,
                        valid_loader=valid_loader,
                        n_epochs=cfg.n_epochs,
                        model_path=model_path,
                        patience=cfg.patience,
                        k=cfg.k,
                        target=cfg.target_range,
                    )

                # `test` reloads the checkpoint under inference_only, so it has
                # to run before the other splits are predicted.
                test_preds = trainer.test(
                    test_loader=test_loader,
                    k=cfg.k,
                    target=cfg.target_range,
                    inference_only=cfg.inference_only,
                    test_dates=test_dates,
                    model_path=model_path,
                )
                train_preds = trainer.predict(train_pred_loader)
                valid_preds = trainer.predict(valid_loader)
                os.makedirs(f"output/{expr_name}", exist_ok=True)
                np.save(pred_paths["test"], test_preds)
                np.save(pred_paths["train"], train_preds)
                np.save(pred_paths["valid"], valid_preds)

                if cfg.wandb:
                    wandb.finish()


if __name__ == "__main__":
    main()
