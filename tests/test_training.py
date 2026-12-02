import numpy as np
import torch

from correct_smooth.models import train_predictor


def test_unseen_features_cannot_change_training(tmp_path):
    rng = np.random.default_rng(3)
    features = rng.normal(size=(30, 5)).astype(np.float32)
    train, val = np.arange(16), np.arange(16, 22)
    labels = (features[:, 0] > 0).astype(np.int64)
    config = dict(linear_epochs=4, mlp_epochs=4, hidden_channels=8, dropout=.5,
                  learning_rate=.01, weight_decay=0., device="cpu", threads=1)
    _, model_a, _ = train_predictor(features, train, labels[train], val, labels[val], 2, "mlp_raw", config, 12, tmp_path / "a")
    changed = features.copy()
    changed[22:] = 1000
    _, model_b, _ = train_predictor(changed, train, labels[train], val, labels[val], 2, "mlp_raw", config, 12, tmp_path / "b")
    for key, value in model_a.state_dict().items():
        torch.testing.assert_close(value, model_b.state_dict()[key], rtol=0, atol=0)

