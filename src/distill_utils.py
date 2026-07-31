import os
from typing import List, Sequence

import numpy as np
import torch

from .utils import teacher_pred_path


def load_teacher_predictions(
    teachers: List[str],
    market: str,
    split: str = "train",
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    output_dir: str = "output",
    expr_template: str = "tips_teacher-{bias}_{market}",
    softmax: bool = False,
    temperature: float = 1.0,
) -> np.ndarray:
    """
    Build stage-2 pseudo-labels by averaging the stage-1 teachers.

    Predictions are averaged over teachers first and over seeds second, which
    keeps every seed's ensemble weighted equally. With `softmax=True` each
    teacher is turned into a distribution over stocks before averaging, so
    teachers with different output scales contribute comparably.

    Returns an array of shape [b, n_stocks].
    """
    seed_means = []

    for seed in seeds:
        teacher_preds = []

        for bias_type in teachers:
            expr_name = expr_template.format(bias=bias_type, market=market)
            pred_path = teacher_pred_path(output_dir, expr_name, split, seed)

            if not os.path.exists(pred_path):
                raise FileNotFoundError(
                    f"Missing teacher prediction '{pred_path}'. Run stage 1 "
                    f"(`python -m src.teacher_main`) for the '{split}' split first."
                )

            pred = np.load(pred_path).squeeze()  # [b, s]

            if softmax:
                pred = torch.softmax(torch.tensor(pred) / temperature, dim=-1).numpy()

            teacher_preds.append(pred)

        seed_means.append(np.mean(teacher_preds, axis=0))

    return np.mean(seed_means, axis=0).astype(np.float32)
