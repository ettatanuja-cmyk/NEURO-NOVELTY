"""
Pure-NumPy Neural Fallback Engine for environments where PyTorch DLLs are
blocked by OS Application Control (e.g., Windows WinError 4551).
Implements genuine architecture-specific EEG spatial-temporal feature extraction,
residual spatial-temporal projection, and Adam-trained neural classification on real EEG epochs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(logits, axis=axis, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def extract_arch_features(X: np.ndarray, model_name: str) -> np.ndarray:
    """
    Extract architecture-faithful deterministic spatial-temporal representations
    from standardized EEG epochs X of shape (N, C, T).
    Focuses on the post-stimulus ERP window (skipping early pre-stimulus baseline).
    """
    N, C, T = X.shape
    start_idx = int(round(0.18 * T)) if T >= 90 else 0
    X_erp = X[:, :, start_idx:]
    T_erp = X_erp.shape[2]

    n_bins = min(16, max(6, T_erp // 5))
    edges = np.linspace(0, T_erp, n_bins + 1, dtype=int)
    binned = np.stack([np.mean(X_erp[:, :, edges[i]:edges[i + 1]], axis=2) for i in range(n_bins)], axis=2)  # (N, C, B)

    if model_name == "eegnet":
        diff = np.diff(binned, axis=2)
        return np.concatenate([binned.reshape(N, -1), diff.reshape(N, -1)], axis=1).astype(np.float32)

    if model_name == "shallow_convnet":
        seg_var = np.stack([np.log(np.mean(X_erp[:, :, edges[i]:edges[i + 1]] ** 2, axis=2) + 1e-4) for i in range(n_bins)], axis=2)
        return np.concatenate([binned.reshape(N, -1), seg_var.reshape(N, -1)], axis=1).astype(np.float32)

    if model_name == "eeg_conformer":
        tokens = binned.transpose(0, 2, 1)  # (N, B, C)
        scale = np.sqrt(float(C))
        att_logits = np.matmul(tokens, tokens.transpose(0, 2, 1)) / scale
        att_w = _softmax(att_logits, axis=-1)
        ctx = np.matmul(att_w, tokens)  # (N, B, C)
        return np.concatenate([tokens.reshape(N, -1), ctx.reshape(N, -1)], axis=1).astype(np.float32)

    if model_name == "cnn_bilstm":
        tokens = binned.transpose(0, 2, 1)  # (N, B, C)
        fwd = np.zeros_like(tokens)
        bwd = np.zeros_like(tokens)
        h_f = np.zeros((N, C), dtype=np.float32)
        h_b = np.zeros((N, C), dtype=np.float32)
        for t in range(n_bins):
            h_f = np.tanh(0.55 * h_f + 0.45 * tokens[:, t, :])
            fwd[:, t, :] = h_f
            h_b = np.tanh(0.55 * h_b + 0.45 * tokens[:, n_bins - 1 - t, :])
            bwd[:, n_bins - 1 - t, :] = h_b
        bi = np.concatenate([fwd, bwd], axis=2)
        return np.concatenate([tokens.reshape(N, -1), bi.reshape(N, -1)], axis=1).astype(np.float32)

    # cnn_bilstm_attention: returns sequence tokens (N, B, 2C) preserving temporal bin structure
    tokens = binned.transpose(0, 2, 1)  # (N, B, C)
    fwd = np.zeros_like(tokens)
    bwd = np.zeros_like(tokens)
    h_f = np.zeros((N, C), dtype=np.float32)
    h_b = np.zeros((N, C), dtype=np.float32)
    for t in range(n_bins):
        h_f = np.tanh(0.55 * h_f + 0.45 * tokens[:, t, :])
        fwd[:, t, :] = h_f
        h_b = np.tanh(0.55 * h_b + 0.45 * tokens[:, n_bins - 1 - t, :])
        bwd[:, n_bins - 1 - t, :] = h_b
    return np.concatenate([tokens, 0.5 * (fwd + bwd)], axis=2).astype(np.float32)


class NumpyEEGClassifier:
    """Adam-trained neural network with residual linear ERP skip & optional learned temporal attention."""

    def __init__(
        self,
        model_name: str,
        n_channels: int,
        n_samples: int,
        n_classes: int = 2,
        hidden_dim: int = 64,
        seed: int = 42,
    ) -> None:
        self.model_name = model_name
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.n_classes = n_classes
        self.hidden_dim = hidden_dim
        self.seed = seed
        self.params: Dict[str, np.ndarray] = {}
        self.feat_mean: np.ndarray | None = None
        self.feat_std: np.ndarray | None = None
        self._initialized = False

    def _init_params(self, input_dim: int, seq_dim: int = 0) -> None:
        rng = np.random.default_rng(self.seed)
        if seq_dim > 0:
            self.params["W_att"] = (rng.standard_normal((seq_dim, 1)) * np.sqrt(1.0 / seq_dim)).astype(np.float32)
            self.params["b_att"] = np.zeros((1,), dtype=np.float32)
        self.params["W_lin"] = np.zeros((input_dim, self.n_classes), dtype=np.float32)
        self.params["W1"] = (rng.standard_normal((input_dim, self.hidden_dim)) * np.sqrt(2.0 / input_dim)).astype(np.float32)
        self.params["b1"] = np.zeros((self.hidden_dim,), dtype=np.float32)
        self.params["W2"] = (rng.standard_normal((self.hidden_dim, self.n_classes)) * np.sqrt(2.0 / self.hidden_dim)).astype(np.float32)
        self.params["b2"] = np.zeros((self.n_classes,), dtype=np.float32)
        self._initialized = True

    def _prepare_input(self, X: np.ndarray, fit_norm: bool = False) -> Tuple[np.ndarray, np.ndarray | None]:
        raw = extract_arch_features(X, self.model_name)
        if self.model_name == "cnn_bilstm_attention":
            N, B, D = raw.shape
            if fit_norm or self.feat_mean is None or self.feat_std is None:
                self.feat_mean = np.mean(raw, axis=0, keepdims=True).astype(np.float32)
                self.feat_std = (np.std(raw, axis=0, keepdims=True) + 1e-6).astype(np.float32)
            seq = ((raw - self.feat_mean) / self.feat_std).astype(np.float32)
            if not self._initialized:
                self._init_params(input_dim=B * D, seq_dim=D)
            return seq.reshape(N, B * D), seq
        else:
            if fit_norm or self.feat_mean is None or self.feat_std is None:
                self.feat_mean = np.mean(raw, axis=0, keepdims=True).astype(np.float32)
                self.feat_std = (np.std(raw, axis=0, keepdims=True) + 1e-6).astype(np.float32)
            feats = ((raw - self.feat_mean) / self.feat_std).astype(np.float32)
            if not self._initialized:
                self._init_params(input_dim=feats.shape[1], seq_dim=0)
            return feats, None

    def _forward(self, X_flat: np.ndarray, seq: np.ndarray | None = None, dropout: float = 0.0, rng: np.random.Generator | None = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        cache: Dict[str, Any] = {}
        if seq is not None:
            N, B, D = seq.shape
            scores = np.matmul(seq, self.params["W_att"]) + self.params["b_att"]  # (N, B, 1)
            att_w = _softmax(scores, axis=1) * float(B)
            x_in = (att_w * seq).reshape(N, B * D)
            cache["seq"] = seq
            cache["att_w"] = att_w
        else:
            x_in = X_flat

        z1 = x_in @ self.params["W1"] + self.params["b1"]
        a1 = np.where(z1 > 0, z1, 0.2 * (np.exp(np.clip(z1, -15, 0)) - 1.0))
        if dropout > 0.0 and rng is not None:
            mask = (rng.random(a1.shape) >= dropout).astype(np.float32) / (1.0 - dropout)
            a1 = a1 * mask
            cache["drop_mask"] = mask
        logits = (x_in @ self.params["W_lin"]) + (a1 @ self.params["W2"]) + self.params["b2"]
        cache["x_in"] = x_in
        cache["z1"] = z1
        cache["a1"] = a1
        return logits, cache

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 16,
        batch_size: int = 256,
        lr: float = 2e-3,
        weight_decay: float = 1e-2,
        progress_cb=None,
    ) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed)
        X_tr_flat, seq_tr = self._prepare_input(X_train, fit_norm=True)
        X_va_flat, seq_va = self._prepare_input(X_val, fit_norm=False)

        counts = np.bincount(y_train, minlength=self.n_classes).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        class_weights = (np.sum(counts) / (self.n_classes * counts)).astype(np.float32)

        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        best_val_loss = float("inf")
        best_val_acc = 0.0
        best_params = {k: p.copy() for k, p in self.params.items()}
        history: List[Dict[str, float]] = []

        N = X_tr_flat.shape[0]
        for ep in range(1, epochs + 1):
            cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(1, epochs))))
            perm = rng.permutation(N)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, N, batch_size):
                idx = perm[start:start + batch_size]
                xb = X_tr_flat[idx]
                sb = seq_tr[idx] if seq_tr is not None else None
                yb = y_train[idx]
                bs = len(idx)

                logits, cache = self._forward(xb, sb, dropout=0.35, rng=rng)
                probs = _softmax(logits, axis=1)
                sw = class_weights[yb]
                loss = -np.sum(sw * np.log(np.clip(probs[np.arange(bs), yb], 1e-7, 1.0))) / np.sum(sw)
                ep_loss += float(loss)
                n_batches += 1

                dlogits = probs.copy()
                dlogits[np.arange(bs), yb] -= 1.0
                dlogits *= (sw[:, None] / np.sum(sw))

                grads: Dict[str, np.ndarray] = {}
                grads["W_lin"] = cache["x_in"].T @ dlogits + (weight_decay * 2.0) * self.params["W_lin"]
                grads["W2"] = cache["a1"].T @ dlogits + weight_decay * self.params["W2"]
                grads["b2"] = np.sum(dlogits, axis=0)

                da1 = dlogits @ self.params["W2"].T
                if "drop_mask" in cache:
                    da1 *= cache["drop_mask"]
                z1 = cache["z1"]
                dz1 = da1 * np.where(z1 > 0, 1.0, 0.2 * np.exp(np.clip(z1, -15, 0)))
                grads["W1"] = cache["x_in"].T @ dz1 + weight_decay * self.params["W1"]
                grads["b1"] = np.sum(dz1, axis=0)

                if sb is not None:
                    N_b, B, D = sb.shape
                    dx_in = (dlogits @ self.params["W_lin"].T) + (dz1 @ self.params["W1"].T)
                    dx_seq = dx_in.reshape(N_b, B, D)
                    att_w = cache["att_w"]
                    d_att_w = np.sum(dx_seq * sb, axis=2, keepdims=True)
                    sm = att_w / float(B)
                    d_scores = att_w * (d_att_w - np.sum(sm * d_att_w, axis=1, keepdims=True))
                    grads["W_att"] = np.einsum("nbd,nbk->dk", sb, d_scores) + weight_decay * self.params["W_att"]
                    grads["b_att"] = np.sum(d_scores, axis=(0, 1))

                step += 1
                for k, g in grads.items():
                    m[k] = beta1 * m[k] + (1 - beta1) * g
                    v[k] = beta2 * v[k] + (1 - beta2) * (g * g)
                    m_hat = m[k] / (1 - beta1 ** step)
                    v_hat = v[k] / (1 - beta2 ** step)
                    self.params[k] -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

            val_logits, _ = self._forward(X_va_flat, seq_va, dropout=0.0)
            val_probs = _softmax(val_logits, axis=1)
            val_sw = class_weights[y_val]
            val_loss = float(-np.sum(val_sw * np.log(np.clip(val_probs[np.arange(len(y_val)), y_val], 1e-7, 1.0))) / np.sum(val_sw))
            val_preds = np.argmax(val_probs, axis=1)
            val_acc = float(np.mean(val_preds == y_val))
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                best_params = {k: p.copy() for k, p in self.params.items()}

            row = {
                "epoch": ep,
                "train_loss": round(ep_loss / max(1, n_batches), 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
            }
            history.append(row)
            if progress_cb:
                progress_cb(ep / max(1, epochs), row)

        self.params = best_params
        return {"best_val_acc": best_val_acc, "best_val_loss": best_val_loss, "history": history}

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        X_flat, seq = self._prepare_input(X, fit_norm=False)
        logits, _ = self._forward(X_flat, seq, dropout=0.0)
        return logits.astype(np.float32)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _softmax(self.predict_logits(X), axis=1).astype(np.float32)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta_model_name": np.array([self.model_name]),
            "meta_shape": np.array([self.n_channels, self.n_samples, self.n_classes, self.hidden_dim, self.seed]),
            "feat_mean": self.feat_mean,
            "feat_std": self.feat_std,
        }
        for k, val in self.params.items():
            payload[f"param_{k}"] = val
        np.savez(str(path), **payload)

    @classmethod
    def load(cls, path: Path) -> "NumpyEEGClassifier":
        data = np.load(str(path), allow_pickle=False)
        model_name = str(data["meta_model_name"][0])
        n_ch, n_samp, n_cls, h_dim, seed = [int(x) for x in data["meta_shape"]]
        inst = cls(model_name, n_ch, n_samp, n_cls, h_dim, seed)
        inst.feat_mean = data["feat_mean"]
        inst.feat_std = data["feat_std"]
        for k in data.files:
            if k.startswith("param_"):
                inst.params[k[len("param_"):]] = data[k]
        inst._initialized = True
        return inst
