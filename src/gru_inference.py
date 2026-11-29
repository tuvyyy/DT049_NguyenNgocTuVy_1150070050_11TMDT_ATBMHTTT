"""GRU inference and residual scoring for the 30-sample evaluation window."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from gru_dataset import SessionWindowDataset


def prediction_rmse(targets: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """Return an RMSE per timestamp, using float64 for the residual calculation."""
    residuals = targets.astype(np.float64, copy=False) - predictions.astype(np.float64, copy=False)
    return np.sqrt(np.mean(residuals ** 2, axis=1)).astype(np.float32)


@torch.no_grad()
def score_gru(
    feats: np.ndarray, model: torch.nn.Module, device: torch.device, batch_size: int = 512,
) -> np.ndarray:
    """Predict each row from the preceding 30 rows and score its prediction."""
    windows = SessionWindowDataset([feats], window_size=30)
    batches = DataLoader(windows, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    scores = []
    for inputs, targets in batches:
        predictions = model(inputs.to(device)).cpu().numpy()
        scores.append(prediction_rmse(targets.numpy(), predictions))
    return np.concatenate(scores)
