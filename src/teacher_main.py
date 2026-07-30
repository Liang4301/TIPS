import os
from argparse import ArgumentParser, Namespace

import torch
import wandb
import numpy as np
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from .constants import FEATURES, TARGET
from .dataset import TSDataset
from .trainer import Trainer
from .utils import load_data, seed_all, preprocess, get_array, rolling_norm_sequence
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


def get_args() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument("--config_path", type=str)
    parser.add_argument("--debug_mode", type=str)
    return parser.parse_args()


if __name__ == "__main__":
    config_args = get_args()
    model_conf = OmegaConf.load("configs/model_config.yaml")
    seeds = [0, 1, 2, 3, 4] if config_args.debug_mode != "debug" else [0]

    for bias_type, model_name in TEACHERS:
        for seed in seeds:
            train_conf = OmegaConf.load(config_args.config_path)
            args = Namespace(**train_conf)
            TARGET = f"cumret_{args.target_range}"

            for market in ["csi300", "csi500", "ni225", "sp500"]:
                args.data_path = f"data/{market}_stock.pkl"
                args.market = market
                args.date_column = "datetime" if "csi" in market else "date"

                model_path = f"last_s{seed}.pt"
                pred_path = f"pred_s{seed}.npy"
                expr_name = f"tips_teacher-{bias_type}_{market}"

                if os.path.exists(f"model/{expr_name}/{model_path}") and os.path.exists(
                    f"output/{expr_name}/{pred_path}"
                ):
                    print(f"Skipping {expr_name} seed {seed} — already exists.")
                    if args.wandb:
                        wandb.finish()
                    continue

                data = load_data(args.data_path)
                train, valid, test = preprocess(
                    data,
                    args.ma_windows,
                    args.target_range,
                    args.date_column,
                    args.train_start,
                    args.val_start,
                    args.test_start,
                    args.test_end,
                    args.add_daily_norm,
                    norm_target=False,
                )
                assert len(train) > 0, "Train set is empty."
                assert len(train) == len(valid) == len(test), (
                    "Train, valid, and test sets must have the same number of stocks."
                )
                test_dates = test[list(test.keys())[0]][
                    args.date_column
                ].values.tolist()

                train_feat, train_label = get_array(train, FEATURES, TARGET, False)
                valid_feat, valid_label, valid_next_ret = get_array(
                    valid, FEATURES, TARGET, True
                )
                test_feat, test_label, test_next_ret = get_array(
                    test, FEATURES, TARGET, True
                )

                roll_train_feat, roll_train_label, _ = rolling_norm_sequence(
                    train_feat,
                    train_label,
                    None,
                    seq_len=args.seq_len,
                    norm_axis=0,
                    norm_index=args.norm_index,
                    norm_type=args.norm_type,
                )
                (
                    roll_valid_feat,
                    roll_valid_label,
                    roll_valid_next_ret,
                ) = rolling_norm_sequence(
                    valid_feat,
                    valid_label,
                    valid_next_ret,
                    seq_len=args.seq_len,
                    norm_axis=0,
                    norm_index=args.norm_index,
                    norm_type=args.norm_type,
                )
                roll_test_feat, roll_test_label, roll_test_next_ret = (
                    rolling_norm_sequence(
                        test_feat,
                        test_label,
                        test_next_ret,
                        seq_len=args.seq_len,
                        norm_axis=0,
                        norm_index=args.norm_index,
                        norm_type=args.norm_type,
                    )
                )

                if args.wandb:
                    wandb.init(
                        project=args.wandb_project_name,
                        group=f"{market}_spearman",
                        job_type="teacher_training",
                        name=f"{expr_name}_seed{seed}",
                        config=vars(args)
                        | {"bias_type": bias_type, "model_name": model_name},
                    )

                seed_all(seed)
                num_workers = min(2, os.cpu_count() or 1)
                dl_kwargs = dict(
                    batch_size=args.batch_size,
                    num_workers=num_workers,
                    pin_memory=True,
                    persistent_workers=num_workers > 0,
                    prefetch_factor=2 if num_workers > 0 else None,
                )
                train_loader = DataLoader(
                    TSDataset(roll_train_feat, roll_train_label, None),
                    shuffle=True,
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

                mconf = dict(model_conf[model_name])
                if model_name == "new_transformer":
                    mconf["mask_type"] = bias_type
                elif model_name == "patch_transformer":
                    mconf["seq_len"] = args.seq_len

                print(f"Training teacher '{bias_type}' on {market}, seed {seed}")
                model = model_mapper[model_name](**mconf).to(args.device)
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=args.lr, weight_decay=0.0
                )
                trainer = Trainer(
                    model=model,
                    optimizer=optimizer,
                    loss_fn=SpearmanCorr(),
                    expr_name=expr_name,
                    device=args.device,
                    wandb_project=None if not args.wandb else wandb,
                )

                if not args.inference_only:
                    trainer.train(
                        train_loader=train_loader,
                        valid_loader=valid_loader,
                        n_epochs=args.n_epochs,
                        model_path=model_path,
                        patience=args.patience,
                        k=args.k,
                        target=args.target_range,
                    )

                test_preds = trainer.test(
                    test_loader=test_loader,
                    k=args.k,
                    target=args.target_range,
                    inference_only=args.inference_only,
                    test_dates=test_dates,
                    model_path=model_path,
                )
                os.makedirs(f"output/{expr_name}", exist_ok=True)
                np.save(f"output/{expr_name}/{pred_path}", test_preds)

                if args.wandb:
                    wandb.finish()
