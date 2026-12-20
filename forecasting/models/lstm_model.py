import numpy as np
import pandas as pd
import torch
from torch import nn

from models.base_model import BaseForecaster


class _LSTMNet(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, horizon: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class LSTMModel(BaseForecaster):
    name: str = "lstm"

    def __init__(
        self,
        window: int = 180,
        horizon: int = 15,
        hidden_size: int = 64,
        num_layers: int = 1,
        stride: int = 5,
        val_size: int = 1440,
        epochs: int = 40,
        batch_size: int = 128,
        lr: float = 1e-3,
        patience: int = 8,
        seed: int = 42,
    ) -> None:
        self.window = window
        self.horizon = horizon
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.stride = stride
        self.val_size = val_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.seed = seed
        self._model: _LSTMNet | None = None
        self._mean: float = 0.0
        self._std: float = 1.0
        self._device = torch.device("cpu")

    def _make_windows(
        self,
        values: np.ndarray,
        origins: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = np.stack([values[t - self.window:t] for t in origins])
        y = np.stack([values[t:t + self.horizon] for t in origins])
        return torch.from_numpy(x).float().unsqueeze(-1), torch.from_numpy(y).float()

    def fit(self, train: pd.Series) -> "LSTMModel":
        if self._model is not None:
            return self
        n = len(train)
        val_size = min(self.val_size, n - self.window - self.horizon - 1)
        if val_size <= 0:
            raise ValueError("lstm: недостаточно данных для обучения и валидации")
        fit_end = n - val_size

        # Масштаб считается только по обучающей части train (без внутренней валидации)
        mean = float(train.iloc[:fit_end].mean())
        std = float(train.iloc[:fit_end].std())
        if not np.isfinite(std) or std == 0:
            std = 1.0
        self._mean, self._std = mean, std

        values = ((train.to_numpy(dtype=np.float32) - mean) / std).astype(np.float32)
        train_origins = np.arange(self.window, fit_end - self.horizon + 1, self.stride)
        val_origins = np.arange(max(fit_end, self.window), n - self.horizon + 1, self.stride)
        if len(train_origins) == 0 or len(val_origins) == 0:
            raise ValueError("lstm: недостаточно данных для обучения и валидации")
        x_train, y_train = self._make_windows(values, train_origins)
        x_val, y_val = self._make_windows(values, val_origins)

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = _LSTMNet(1, self.hidden_size, self.num_layers, self.horizon).to(device)
        criterion = nn.L1Loss()
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        x_train, y_train = x_train.to(device), y_train.to(device)
        x_val, y_val = x_val.to(device), y_val.to(device)

        best_loss = float("inf")
        best_state = None
        bad_epochs = 0
        epoch = 0
        for epoch in range(1, self.epochs + 1):
            self._model.train()
            perm = torch.randperm(len(x_train)).to(device)
            for start in range(0, len(x_train), self.batch_size):
                idx = perm[start:start + self.batch_size]
                xb, yb = x_train[idx], y_train[idx]
                optimizer.zero_grad()
                loss = criterion(self._model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()

            self._model.eval()
            with torch.no_grad():
                val_loss = float(criterion(self._model(x_val), y_val).item())
            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self._model.state_dict().items()
                }
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        if best_state is not None:
            self._model.load_state_dict(best_state)
        # Инференс на CPU: модель переносима между машинами через pickle
        self._model.to("cpu")
        self._model.eval()
        self._device = torch.device("cpu")
        print(f"[lstm] epochs: {epoch}, val MAE: {best_loss * std:.1f}")
        return self

    def predict(self, history: pd.Series, horizon: int) -> np.ndarray:
        self._check_inputs(history, horizon, min_length=self.window)
        if self._model is None:
            raise RuntimeError("lstm: модель не обучена (нужен fit)")
        if horizon > self.horizon:
            raise ValueError(f"lstm: модель обучена на horizon <= {self.horizon}")

        values = history.iloc[-self.window:].to_numpy(dtype=np.float32)
        if np.isnan(values).any():
            raise ValueError(f"{self.name}: в последних {self.window} значениях есть NaN")
        x = (values - self._mean) / self._std
        xb = torch.from_numpy(x.astype(np.float32)).view(1, self.window, 1).to(self._device)
        self._model.eval()
        with torch.no_grad():
            pred = self._model(xb).cpu().numpy()[0]
        pred = pred * self._std + self._mean
        return pred[:horizon].astype(float)
