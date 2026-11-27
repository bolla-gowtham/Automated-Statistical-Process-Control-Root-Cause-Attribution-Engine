import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import HistGradientBoostingRegressor


class LSTMAutoencoder(nn.Module):
    """
    Sequence-to-Sequence LSTM Autoencoder trained on healthy operating cycles
    to detect multivariate operational drift via reconstruction error.
    """

    def __init__(self, n_features: int, hidden_dim: int = 32, latent_dim: int = 12):
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=n_features, hidden_size=hidden_dim, batch_first=True
        )
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(
            input_size=hidden_dim, hidden_size=n_features, batch_first=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        enc_out, _ = self.encoder(x)
        latent = torch.relu(self.to_latent(enc_out[:, -1, :]))
        dec_input = torch.relu(self.from_latent(latent)).unsqueeze(1).repeat(1, seq_len, 1)
        reconstructed, _ = self.decoder(dec_input)
        return reconstructed


def create_sequences(
    df, feature_cols: list[str], seq_len: int = 15
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds sliding window tensors per equipment unit."""
    X_seq, y_deg, y_rul, meta_idx = [], [], [], []

    for _, group in df.groupby("unit_id"):
        vals = group[feature_cols].values
        deg = group["is_degrading"].values
        rul = group["rul"].values
        indices = group.index.values

        if len(group) < seq_len:
            continue

        for i in range(seq_len - 1, len(group)):
            X_seq.append(vals[i - seq_len + 1 : i + 1])
            y_deg.append(deg[i])
            y_rul.append(rul[i])
            meta_idx.append(indices[i])

    return (
        np.array(X_seq, dtype=np.float32),
        np.array(y_deg, dtype=np.int64),
        np.array(y_rul, dtype=np.float32),
        np.array(meta_idx, dtype=np.int64),
    )


def train_lstm_autoencoder(
    X_healthy: np.ndarray,
    n_features: int,
    epochs: int = 18,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "cpu",
) -> LSTMAutoencoder:
    model = LSTMAutoencoder(n_features=n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    dataset = TensorDataset(torch.tensor(X_healthy, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()

    return model


def compute_reconstruction_scores(
    model: LSTMAutoencoder, X: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        tensor_x = torch.tensor(X, dtype=torch.float32, device=device)
        recon = model(tensor_x)
        mse = torch.mean((tensor_x[:, -1, :] - recon[:, -1, :]) ** 2, dim=1)
    return mse.cpu().numpy()


def train_rul_regressor(X_train: np.ndarray, y_train: np.ndarray) -> HistGradientBoostingRegressor:
    """Trains a gradient-boosted RUL estimator compatible with fast TreeSHAP attribution."""
    reg = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_depth=6,
        l2_regularization=1.0,
        random_state=42,
    )
    reg.fit(X_train, y_train)
    return reg
