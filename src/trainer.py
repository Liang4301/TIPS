import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import numpy as np
import pandas as pd
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .eval_utils import calculate_portfolio_returns_sliding, get_metrics
from .utils import EarlyStopping, wandb_recorder


class Trainer:
    def __init__(
        self,
        model: Any,
        optimizer: Any,
        loss_fn: Any,
        expr_name: str = "default",
        device: str = "cpu",
        wandb_project: Any = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.expr_name = expr_name
        self.wandb = wandb_project

    @property
    def eval_model(self) -> Any:
        """The module used for inference. Subclasses may average/swap weights."""
        return self.model

    def _load_model(self, model_path: str) -> None:
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)

    def _collect_predictions(
        self, loader: DataLoader, progress: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Run inference over a loader.

        preds.shape [b, s, t, a], next_rets.shape [b, s, 1] (None when the
        loader carries no next-return, e.g. the train split).
        """
        self.eval_model.eval()
        full_pred, full_next_ret = [], []

        with torch.no_grad():
            for feat, _, next_ret in tqdm(loader) if progress else loader:
                model_output = self.eval_model(feat.to(self.device))

                if isinstance(model_output, tuple):
                    pred = model_output[0]
                else:
                    pred = model_output

                if len(pred.shape) == 2:
                    pred = pred.unsqueeze(-1).unsqueeze(-1)

                full_pred.append(pred.cpu().numpy())
                full_next_ret.append(
                    next_ret.cpu().numpy() if next_ret.numel() > 0 else None
                )

        preds = np.concatenate(full_pred, axis=0)
        next_rets = (
            np.concatenate(full_next_ret, axis=0)
            if full_next_ret[0] is not None
            else None
        )

        return preds, next_rets

    def _evaluate(
        self, loader: DataLoader, k: int, target: int, progress: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """Predict on a loader and score the resulting top-k portfolio."""
        preds, next_rets = self._collect_predictions(loader, progress=progress)
        sliding_rets = calculate_portfolio_returns_sliding(
            preds, next_rets, k=k, prediction_windows=target
        )
        metrics = pd.DataFrame([get_metrics(rets) for rets in sliding_rets])
        average_metrics = {col: float(metrics[col].mean()) for col in metrics.columns}

        return preds, sliding_rets, average_metrics

    def predict(self, loader: DataLoader) -> np.ndarray:
        """Raw predictions for a split, in loader order. Requires shuffle=False."""
        preds, _ = self._collect_predictions(loader)

        return preds

    def _compute_loss(self, pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        _, _, n_targets, n_alphas = pred.shape
        batch_loss = torch.tensor(0.0, device=self.device)

        for t in range(n_targets):
            for a in range(n_alphas):
                loss = self.loss_fn(pred[:, :, t, a], label[:, :, t]).mean()
                assert not torch.isnan(loss).any(), "Loss is NaN"
                batch_loss += loss

        batch_loss /= int(n_targets * n_alphas)

        return batch_loss

    def train(
        self,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        n_epochs: int,
        model_path: str,
        patience: int,
        k: int,
        target: int,
        full_batch_size: int = 256,
    ) -> None:
        early_stopping = EarlyStopping(
            model_path=model_path, patience=patience, verbose=False, metric="cumret"
        )
        if train_loader.batch_size:
            accumulate_steps = int(full_batch_size / train_loader.batch_size)
        else:
            raise ValueError("train_loader must have a defined batch_size")

        with tqdm(total=n_epochs, desc="Training Progress", unit="epoch") as pbar:
            for epoch in range(n_epochs):
                self.model.train(True)
                epoch_loss: float = 0.0

                for i, (tr_feat, tr_label, _) in enumerate(train_loader):
                    tr_feat, tr_label = (
                        tr_feat.to(self.device),
                        tr_label.to(self.device),
                    )
                    model_output = self.model(tr_feat)

                    if isinstance(model_output, tuple):
                        tr_pred = model_output[0]
                    else:
                        tr_pred = model_output

                    if len(tr_pred.shape) == 2:
                        tr_pred = tr_pred.unsqueeze(-1).unsqueeze(-1)  # [b, s, 1, 1]

                    batch_loss = self._compute_loss(tr_pred, tr_label)
                    batch_loss *= -1

                    batch_loss = batch_loss / accumulate_steps
                    batch_loss.backward()

                    if (i + 1) % accumulate_steps == 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), max_norm=1.0, norm_type=2
                        )
                        self.optimizer.step()
                        self.optimizer.zero_grad()

                    epoch_loss += batch_loss.item() * accumulate_steps

                if len(train_loader) % accumulate_steps != 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=1.0, norm_type=2
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad()

                epoch_loss /= len(train_loader)

                self.model.eval()

                epoch_val_loss: float = 0.0

                with torch.no_grad():
                    full_val_pred, full_val_next_ret = [], []

                    for val_feat, val_label, val_next_ret in valid_loader:
                        val_feat, val_label = (
                            val_feat.to(self.device),
                            val_label.to(self.device),
                        )
                        model_output = self.model(val_feat)

                        if isinstance(model_output, tuple):
                            val_pred = model_output[0]
                        else:
                            val_pred = model_output

                        if len(val_pred.shape) == 2:
                            val_pred = val_pred.unsqueeze(-1).unsqueeze(-1)

                        val_loss = self._compute_loss(val_pred, val_label)
                        val_loss *= -1

                        epoch_val_loss += val_loss.item()
                        full_val_pred.append(val_pred.cpu().numpy())
                        full_val_next_ret.append(
                            val_next_ret.cpu().numpy()
                            if val_next_ret is not None
                            else None
                        )

                    epoch_val_loss /= len(valid_loader)
                    full_val_pred = np.concatenate(full_val_pred, axis=0)
                    full_val_next_ret = (
                        np.concatenate(full_val_next_ret, axis=0)
                        if full_val_next_ret[0] is not None
                        else None
                    )
                    sliding_rets = calculate_portfolio_returns_sliding(
                        full_val_pred,
                        full_val_next_ret,
                        k=k,
                        prediction_windows=target,
                    )
                    average_metrics = pd.DataFrame(
                        [get_metrics(sliding_rets[i]) for i in range(len(sliding_rets))]
                    ).mean(axis=0)

                    if isinstance(average_metrics, pd.Series) or isinstance(
                        average_metrics, pd.DataFrame
                    ):
                        average_metrics = average_metrics.to_dict()

                if self.wandb is not None:
                    wandb_recorder(
                        wandb=self.wandb,
                        epoch=epoch,
                        train_loss=epoch_loss,
                        valid_loss=epoch_val_loss,
                        valid_metrics=average_metrics,
                    )

                early_stopping(average_metrics["AR"], self.expr_name, self.model)
                pbar.set_postfix(
                    {
                        "Epoch": f"{epoch + 1}/{n_epochs}",
                        "Train Loss": f"{epoch_loss:.4f}",
                        "Val Loss": f"{epoch_val_loss:.4f}",
                        "Val AR": f"{average_metrics['AR']:.4f}",
                        "Early Stopping Patience": f"{early_stopping.counter}/{patience}",
                    }
                )
                pbar.update(1)

        torch.save(self.model.state_dict(), f"model/{self.expr_name}/{model_path}")

        print("Training complete.")

    def test(
        self,
        test_loader: DataLoader,
        k: int,
        target: int,
        inference_only: bool,
        test_dates: List[str],
        model_path: str,
    ) -> np.ndarray:
        if inference_only:
            self._load_model(f"model/{self.expr_name}/{model_path}")

        full_test_pred, sliding_rets, average_metrics = self._evaluate(
            test_loader, k=k, target=target, progress=True
        )

        print(f"Test Metrics:\n {average_metrics}")

        if self.wandb is not None:
            data = [
                [x, y] for (x, y) in zip(test_dates, sliding_rets.mean(axis=0).cumsum())
            ]
            cumrets = self.wandb.Table(
                data=data, columns=["Date", "Cumulative Returns"]
            )
            wandb_log = {
                "test/loss": None,  # No test loss in this context
                "test/cumrets": self.wandb.plot.line(
                    cumrets,
                    "Date",
                    "Cumulative Returns",
                    title="Testing Cumulative Returns",
                ),
            }
            for metric_name, v in average_metrics.items():
                wandb_log[f"test/{metric_name}"] = v

            self.wandb.log(wandb_log)

        print("Testing complete.")

        return full_test_pred


class DistillTrainer(Trainer):
    """
    Stage-2 trainer: fit a single student on the teacher ensemble's predictions.

    Differences from `Trainer`: the label is a pseudo-label (no ground truth
    involved), the objective is a listwise ranking loss that is *minimized*
    rather than a correlation that is maximized, there is no early stopping,
    and the reported model is a stochastic weight average of the tail epochs.
    """

    def __init__(
        self,
        model: Any,
        optimizer: Any,
        loss_fn: Any,
        expr_name: str = "default",
        device: str = "cpu",
        wandb_project: Any = None,
        swa_start: Optional[int] = None,
        swa_lr: float = 1e-3,
    ) -> None:
        super().__init__(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            expr_name=expr_name,
            device=device,
            wandb_project=wandb_project,
        )
        self.swa_start = swa_start
        self.swa_model = AveragedModel(model) if swa_start is not None else None
        self.swa_scheduler = (
            SWALR(optimizer, swa_lr=swa_lr) if swa_start is not None else None
        )

    @property
    def eval_model(self) -> Any:
        return self.model if self.swa_model is None else self.swa_model

    def _load_model(self, model_path: str) -> None:
        if self.swa_model is None:
            super()._load_model(model_path)
        else:
            self.swa_model.load_state_dict(
                torch.load(model_path, map_location=self.device)
            )
            self.swa_model.to(self.device)

    def distill(
        self,
        train_loader: DataLoader,
        n_epochs: int,
        model_path: str,
        k: int,
        target: int,
        valid_loader: Optional[DataLoader] = None,
        full_batch_size: int = 256,
    ) -> None:
        """
        `train_loader` must yield (feat, pseudo_label, _); `valid_loader` is
        only used for monitoring and never influences the saved weights.
        """
        if train_loader.batch_size:
            accumulate_steps = max(1, int(full_batch_size / train_loader.batch_size))
        else:
            raise ValueError("train_loader must have a defined batch_size")

        if self.swa_start is not None and self.swa_start >= n_epochs:
            raise ValueError(
                f"swa_start ({self.swa_start}) must be smaller than n_epochs "
                f"({n_epochs}); otherwise no weights are ever averaged."
            )

        with tqdm(total=n_epochs, desc="Distillation Progress", unit="epoch") as pbar:
            for epoch in range(n_epochs):
                self.model.train(True)
                epoch_loss = 0.0

                for i, (tr_feat, tr_pseudo, _) in enumerate(train_loader):
                    tr_feat, tr_pseudo = (
                        tr_feat.to(self.device),
                        tr_pseudo.to(self.device),
                    )
                    model_output = self.model(tr_feat)

                    if isinstance(model_output, tuple):
                        tr_pred = model_output[0]
                    else:
                        tr_pred = model_output

                    batch_loss = self.loss_fn(tr_pred, tr_pseudo, softmax=True)
                    assert not torch.isnan(batch_loss).any(), "Loss is NaN"
                    epoch_loss += batch_loss.item()

                    (batch_loss / accumulate_steps).backward()

                    if (i + 1) % accumulate_steps == 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), max_norm=1.0, norm_type=2
                        )
                        self.optimizer.step()
                        self.optimizer.zero_grad()

                if len(train_loader) % accumulate_steps != 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=1.0, norm_type=2
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad()

                epoch_loss /= len(train_loader)

                if (
                    self.swa_model is not None
                    and self.swa_scheduler is not None
                    and self.swa_start is not None
                    and epoch >= self.swa_start
                ):
                    self.swa_model.update_parameters(self.model)
                    self.swa_scheduler.step()

                postfix = {
                    "Epoch": f"{epoch + 1}/{n_epochs}",
                    "Train Loss": f"{epoch_loss:.4f}",
                }
                valid_metrics = {}

                if valid_loader is not None:
                    _, _, valid_metrics = self._evaluate(
                        valid_loader, k=k, target=target
                    )
                    postfix["Val AR"] = f"{valid_metrics['AR']:.4f}"

                if self.wandb is not None:
                    wandb_recorder(
                        wandb=self.wandb,
                        epoch=epoch,
                        train_loss=epoch_loss,
                        valid_loss=0.0,  # the student has no ground-truth loss
                        valid_metrics=valid_metrics,
                    )

                pbar.set_postfix(postfix)
                pbar.update(1)

        os.makedirs(f"model/{self.expr_name}", exist_ok=True)
        torch.save(self.model.state_dict(), f"model/{self.expr_name}/{model_path}")

        if self.swa_model is not None:
            torch.save(
                self.swa_model.state_dict(),
                f"model/{self.expr_name}/swa_{model_path}",
            )

        print("Distillation complete.")
