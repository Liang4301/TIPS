import os

import hydra
import torch
import wandb
import numpy as np
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from .dataset import TSDataset
from .distill_utils import load_teacher_predictions
from .mapper import model_mapper
from .model.loss import ListNet
from .teacher_main import TEACHERS, build_model_config, run_config
from .trainer import DistillTrainer
from .utils import dataloader_kwargs, prepare_market_data, seed_all


@hydra.main(version_base=None, config_path="../configs", config_name="student")
def main(cfg: DictConfig) -> None:
    target = f"cumret_{cfg.target_range}"
    teacher_biases = [bias_type for bias_type, _ in TEACHERS]

    for seed in cfg.seeds:
        for market in cfg.markets:
            data_path = f"data/{market}_stock.pkl"
            date_column = "datetime" if "csi" in market else "date"

            model_path = f"last_s{seed}.pt"
            eval_model_path = (
                model_path if cfg.swa_start is None else f"swa_{model_path}"
            )
            expr_name = f"tips_student_{market}"
            pred_path = f"output/{expr_name}/pred_s{seed}.npy"

            if os.path.exists(
                f"model/{expr_name}/{eval_model_path}"
            ) and os.path.exists(pred_path):
                print(f"Skipping {expr_name} seed {seed} — already exists.")
                continue

            splits, test_dates = prepare_market_data(
                cfg, target, data_path, date_column
            )
            roll_train_feat, _, _ = splits["train"]
            roll_valid_feat, roll_valid_label, roll_valid_next_ret = splits["valid"]
            roll_test_feat, roll_test_label, roll_test_next_ret = splits["test"]

            # The teacher ensemble replaces the ground-truth label entirely:
            # stage 2 only ever sees what stage 1 predicted on the train split.
            pseudo_label = load_teacher_predictions(
                teachers=teacher_biases,
                market=market,
                split="train",
                seeds=cfg.teacher_seeds,
                output_dir=cfg.teacher_output_dir,
                expr_template=cfg.teacher_expr_template,
                softmax=cfg.pseudo_softmax,
                temperature=cfg.pseudo_temperature,
            )
            n_dates, _, n_stocks, _ = roll_train_feat.shape
            assert pseudo_label.shape == (n_dates, n_stocks), (
                f"Pseudo-label shape {pseudo_label.shape} does not match the train "
                f"features ({n_dates}, {n_stocks}). Stage 1 and stage 2 must share "
                "the same seq_len and data split."
            )

            mconf = build_model_config(cfg, cfg.student_model, cfg.student_mask_type)

            if cfg.wandb:
                wandb.init(
                    project=cfg.wandb_project_name,
                    group=f"{market}_distill",
                    job_type="student_training",
                    name=f"{expr_name}_seed{seed}",
                    config=run_config(cfg)
                    | {
                        "teachers": teacher_biases,
                        "market": market,
                        "seed": seed,
                        "model_conf": mconf,
                    },
                )

            seed_all(seed)
            dl_kwargs = dataloader_kwargs(cfg.batch_size)
            train_loader = DataLoader(
                TSDataset(roll_train_feat, pseudo_label, None),
                shuffle=True,
                drop_last=True,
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

            print(f"Distilling {len(teacher_biases)} teachers on {market}, seed {seed}")
            model = model_mapper[cfg.student_model](**mconf).to(cfg.device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=cfg.lr, weight_decay=0.0
            )
            trainer = DistillTrainer(
                model=model,
                optimizer=optimizer,
                loss_fn=ListNet(cfg.listnet_temperature, cfg.label_smoothing),
                expr_name=expr_name,
                device=cfg.device,
                wandb_project=None if not cfg.wandb else wandb,
                swa_start=cfg.swa_start,
                swa_lr=cfg.swa_lr,
            )

            if not cfg.inference_only:
                trainer.distill(
                    train_loader=train_loader,
                    n_epochs=cfg.n_epochs,
                    model_path=model_path,
                    k=cfg.k,
                    target=cfg.target_range,
                    valid_loader=valid_loader if cfg.monitor_valid else None,
                    full_batch_size=cfg.full_batch_size,
                )

            test_preds = trainer.test(
                test_loader=test_loader,
                k=cfg.k,
                target=cfg.target_range,
                inference_only=cfg.inference_only,
                test_dates=test_dates,
                model_path=eval_model_path,
            )
            os.makedirs(f"output/{expr_name}", exist_ok=True)
            np.save(pred_path, test_preds)

            if cfg.wandb:
                wandb.finish()


if __name__ == "__main__":
    main()
