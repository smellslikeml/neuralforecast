__all__ = ["Gateformer"]


import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from ..common._base_model import BaseModel
from ..losses.pytorch import MAE


class PositionalEmbedding(nn.Module):
    """Sinusoidal positional embedding for patch tokens.

    Adds fixed sine/cosine position information to the patch-token sequence
    produced by the patch embedding (TSLib-style `PositionalEmbedding`).

    Args:
        d_model (int): Dimension of the embedding vectors.
        max_len (int): Maximum supported sequence length.
    """

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        ).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)[:, : pe[:, 1::2].shape[1]]

        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return self.pe[:, : x.size(1)]


class DataEmbedding_inverted(nn.Module):
    """Inverted embedding that treats each variate as a token.

    Permutes [Batch, Time, Variate] to [Batch, Variate, Time] and projects the
    time dimension to `d_model`, following the reference `DataEmbedding_inverted`.

    Args:
        c_in (int): Number of input time steps (sequence length).
        d_model (int): Dimension of the embedding vectors.
        dropout (float): Dropout rate applied to the embeddings.
    """

    def __init__(self, c_in, d_model, dropout=0.1):
        super().__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark=None):
        x = x.permute(0, 2, 1)
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(torch.cat([x, x_mark.permute(0, 2, 1)], 1))
        return self.dropout(x)


class PatchEmbedding(nn.Module):
    """Patches each variate's lookback window and embeds the patches.

    Pads the end of the series with `padding` replicated steps, splits it into
    overlapping patches of `patch_len` with step `stride`, and projects each
    patch to `d_model` with a Conv1d embedding, followed by a sinusoidal
    positional embedding (PatchTST-style patching).

    Args:
        d_model (int): Dimension of the embedding vectors.
        patch_len (int): Length of each patch.
        stride (int): Step between consecutive patches.
        padding (int): Number of replicated steps padded at the end of the series.
        dropout (float): Dropout rate applied to the patch embeddings.
    """

    def __init__(self, d_model, patch_len, stride, padding, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride

        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.patch_embedding = nn.Conv1d(
            in_channels=patch_len,
            out_channels=d_model,
            kernel_size=1,
            bias=False,
        )
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x) -> Tuple[torch.Tensor, int]:
        # x: [Batch, Variate, Time]
        n_vars = x.shape[1]

        # Pad and split into patches: [Batch, Variate, patch_num, patch_len]
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)

        # Flatten variates into the batch: [Batch * Variate, patch_num, patch_len]
        x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])

        # Conv1d patching: [Batch * Variate, patch_len, patch_num] -> [Batch * Variate, d_model, patch_num]
        x = self.patch_embedding(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)  # [Batch * Variate, patch_num, d_model]

        x = self.dropout(x + self.position_embedding(x))
        return x, n_vars


class GateformerBackbone(nn.Module):
    """Gated dual-attention backbone of Gateformer.

    Implements the reference forward pass over a normalized lookback window
    `x_enc` of shape [Batch, Time, Variate]:

    1. Non-learned instance normalization (detached statistics).
    2. Global (inverted-variate) embedding: variate tokens of shape
       [Batch, Variate, d_model].
    3. Patching + cross-time attention: per-variate patch tokens are encoded
       with a pre-norm transformer encoder, then a flatten head produces the
       temporal dependency embedding [Batch, Variate, d_model].
    4. Temporal gate: g = sigmoid(gate_w1(global) + gate_w2(temporal));
       enc_out = g * global + (1 - g) * temporal.
    5. Cross-variate attention over the variate axis (separate encoder).
    6. Variate gate: g = sigmoid(gate_w3(enc_out) + gate_w4(enc_out_cross));
       enc_out = g * enc_out + (1 - g) * enc_out_cross.
    7. Linear projection to the forecast horizon, per variate.

    The de-normalization (multiplication by `stdev` and addition of `means`)
    is applied by `Gateformer.forward` so distribution losses can keep the
    window statistics.

    Args:
        n_vars (int): Number of variates (series).
        input_size (int): Length of the lookback window.
        pred_len (int): Width of the per-variate projection output
            (forecast horizon times the loss's `outputsize_multiplier`).
        d_model (int): Dimension of the embeddings and encoders.
        n_heads (int): Number of attention heads in both encoders.
        e_layers (int): Number of layers in each encoder.
        d_ff (int): Dimension of the feed-forward layer in each encoder.
        patch_len (int): Length of each patch.
        stride (int): Step between consecutive patches.
        dropout (float): Dropout rate for embeddings, encoders and gates' inputs.
    """

    def __init__(
        self,
        n_vars,
        input_size,
        pred_len,
        d_model,
        n_heads,
        e_layers,
        d_ff,
        patch_len,
        stride,
        dropout=0.1,
    ):
        super().__init__()
        assert d_model % n_heads == 0, (
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        )

        self.n_vars = n_vars
        self.pred_len = pred_len

        # Patching: pad the end of the series with `stride` replicated steps,
        # then split into patches of `patch_len` with step `stride`
        patch_num = int((input_size + stride - patch_len) / stride + 1)

        # Architecture
        self.data_embedding = DataEmbedding_inverted(input_size, d_model, dropout)
        self.patch_embedding = PatchEmbedding(
            d_model, patch_len, stride, padding=stride, dropout=dropout
        )

        # Cross-time attention over the patch axis (channel-independent)
        temporal_encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # pre-norm
        )
        self.temporal_encoder = nn.TransformerEncoder(
            temporal_encoder_layer, num_layers=e_layers
        )

        # Flatten head over the patch dimension: [B, D, patch_num, d_model] -> [B, D, d_model]
        self.head = nn.Sequential(
            nn.Flatten(start_dim=2), nn.Linear(patch_num * d_model, d_model)
        )
        self.patch_num = patch_num

        # Temporal and variate gates (the four-gate dual-fusion)
        self.gate_w1 = nn.Linear(d_model, d_model)
        self.gate_w2 = nn.Linear(d_model, d_model)
        self.gate_w3 = nn.Linear(d_model, d_model)
        self.gate_w4 = nn.Linear(d_model, d_model)

        # Cross-variate attention over the variate axis
        variate_encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # pre-norm
        )
        self.variate_encoder = nn.TransformerEncoder(
            variate_encoder_layer, num_layers=e_layers
        )

        # Per-variate projection to the forecast horizon
        self.projection = nn.Linear(d_model, pred_len)

    def forward(self, x_enc) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-variate forecasts from the (unnormalized) lookback window.

        Args:
            x_enc (torch.Tensor): Lookback window of shape [Batch, Time, Variate].

        Returns:
            tuple: `(dec_out, means, stdev)` where `dec_out` is the normalized
                forecast of shape [Batch, pred_len, Variate] and `means`/`stdev`
                are the detached instance-normalization statistics of shape
                [Batch, 1, Variate].
        """
        # Instance normalization (non-learned, detached statistics)
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev

        batch_size = x_enc.shape[0]

        # Global (inverted-variate) embedding: [Batch, Variate, d_model]
        global_embedding = self.data_embedding(x_enc, None)

        # Patching + cross-time attention: [Batch * Variate, patch_num, d_model]
        patches, n_vars = self.patch_embedding(x_enc.permute(0, 2, 1))
        enc_out = self.temporal_encoder(patches)
        enc_out = enc_out.reshape(
            batch_size, n_vars, enc_out.shape[1], enc_out.shape[2]
        )  # [Batch, Variate, patch_num, d_model]
        temporal_dependency_embedding = self.head(enc_out)  # [Batch, Variate, d_model]

        # Temporal gate: fuse the global and temporal embeddings
        gate_temporal = torch.sigmoid(
            self.gate_w1(global_embedding) + self.gate_w2(temporal_dependency_embedding)
        )
        enc_out = (
            gate_temporal * global_embedding
            + (1 - gate_temporal) * temporal_dependency_embedding
        )

        # Cross-variate attention over the variate axis
        enc_out_cross = self.variate_encoder(enc_out)

        # Variate gate: fuse the pre- and post-variate-attention representations
        gate_variate = torch.sigmoid(
            self.gate_w3(enc_out) + self.gate_w4(enc_out_cross)
        )
        enc_out = gate_variate * enc_out + (1 - gate_variate) * enc_out_cross

        # Per-variate projection to the forecast horizon
        dec_out = self.projection(enc_out)  # [Batch, Variate, pred_len]
        dec_out = dec_out.permute(0, 2, 1)[:, :, :n_vars]  # [Batch, pred_len, Variate]

        return dec_out, means, stdev


class Gateformer(BaseModel):
    """Gateformer

    The Gateformer model is a multivariate Transformer-based forecasting model that
    combines temporal (cross-time) and variate-wise (cross-variable) attention with
    gated representations.

    It is based on three key components:
    - a global (inverted-variate) embedding, where each variate's lookback window is
      embedded as a token (iTransformer-style),
    - a cross-time attention branch with PatchTST-style patching and channel independence,
    - four gated fusions that blend the global and temporal embeddings (gate 1) and the
      pre- and post-variate-attention representations (gate 2), with a cross-variate
      attention encoder in between.

    Args:
        h (int): forecast horizon.
        input_size (int): autorregresive inputs size, y=[1,2,3,4] input_size=2 -> y_[t-2:t]=[1,2].
        n_series (int): number of time-series.
        stat_exog_list (str list): static exogenous columns.
        hist_exog_list (str list): historic exogenous columns.
        futr_exog_list (str list): future exogenous columns.
        exclude_insample_y (bool): the model skips the autoregressive features y[t-input_size:t] if True.
        encoder_layers (int): number of layers for each encoder (cross-time and cross-variate).
        n_heads (int): number of multi-head's attention.
        hidden_size (int): units of embeddings and encoders.
        d_ff (int): units of the fully-connected layer in each encoder, default 4 * hidden_size.
        dropout (float): dropout rate for embeddings, encoders and gates' inputs.
        patch_len (int): length of patch. Note: patch_len = min(patch_len, input_size + stride).
        stride (int): stride of patch.
        loss (PyTorch module): instantiated train loss class from [losses collection](./losses.pytorch.html).
        valid_loss (PyTorch module): instantiated valid loss class from [losses collection](./losses.pytorch.html).
        max_steps (int): maximum number of training steps.
        learning_rate (float): learning rate between (0, 1).
        num_lr_decays (int): number of learning rate decays, evenly distributed across max_steps.
        early_stop_patience_steps (int): number of validation iterations before early stopping.
        val_monitor (str): metric to monitor for early stopping. Valid options: "ptl/val_loss", "valid_loss", "train_loss". Default: "ptl/val_loss".
        val_check_steps (int): number of training steps between every validation loss check.
        batch_size (int): number of different series in each batch.
        valid_batch_size (int): number of different series in each validation and test batch, if None uses batch_size.
        windows_batch_size (int): number of windows to sample in each training batch, default uses all.
        inference_windows_batch_size (int): number of windows to sample in each inference batch.
        start_padding_enabled (bool): if True, the model will pad the time series with zeros at the beginning, by input size.
        training_data_availability_threshold (Union[float, List[float]]): minimum fraction of valid data points required for training windows. Single float applies to both insample and outsample; list of two floats specifies [insample_fraction, outsample_fraction]. Default 0.0 allows windows with only 1 valid data point (current behavior).
        step_size (int): step size between each window of temporal data.
        scaler_type (str): type of scaler for temporal inputs normalization see [temporal scalers](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/common/_scalers.py).
        random_seed (int): random_seed for pytorch initializer and numpy generators.
        drop_last_loader (bool): if True `TimeSeriesDataLoader` drops last non-full training batch.
        alias (str): optional,  Custom name of the model.
        optimizer (Subclass of 'torch.optim.Optimizer'): optional, user specified optimizer instead of the default choice (Adam).
        optimizer_kwargs (dict): optional, list of parameters used by the user specified `optimizer`.
        lr_scheduler (Subclass of 'torch.optim.lr_scheduler.LRScheduler'): optional, user specified lr_scheduler instead of the default choice (StepLR).
        lr_scheduler_kwargs (dict): optional, list of parameters used by the user specified `lr_scheduler`.
        dataloader_kwargs (dict): optional, list of parameters passed into the PyTorch Lightning dataloader by the `TimeSeriesDataLoader`.
        **trainer_kwargs (int):  keyword trainer arguments inherited from [PyTorch Lightning's trainer](https://pytorch-lightning.readthedocs.io/en/stable/api/pytorch_lightning.trainer.trainer.Trainer.html?highlight=trainer).

    References:
        - ["Gateformer: Advancing Multivariate Time Series Forecasting through Temporal and Variate-Wise Attention with Gated Representations"](https://arxiv.org/abs/2505.00307)
        - [Reference implementation](https://github.com/nyuolab/Gateformer)
    """

    # Class attributes
    EXOGENOUS_FUTR = False
    EXOGENOUS_HIST = False
    EXOGENOUS_STAT = False
    MULTIVARIATE = True  # If the model produces multivariate forecasts (True) or univariate (False)
    RECURRENT = (
        False  # If the model produces forecasts recursively (True) or direct (False)
    )

    def __init__(
        self,
        h,
        input_size,
        n_series,
        stat_exog_list=None,
        hist_exog_list=None,
        futr_exog_list=None,
        exclude_insample_y=False,
        encoder_layers: int = 2,
        n_heads: int = 8,
        hidden_size: int = 128,
        d_ff: Optional[int] = None,
        dropout: float = 0.1,
        patch_len: int = 16,
        stride: int = 8,
        loss=MAE(),
        valid_loss=None,
        max_steps: int = 1000,
        learning_rate: float = 1e-3,
        num_lr_decays: int = -1,
        early_stop_patience_steps: int = -1,
        val_monitor: str = "ptl/val_loss",
        val_check_steps: int = 100,
        batch_size: int = 32,
        valid_batch_size: Optional[int] = None,
        windows_batch_size=32,
        inference_windows_batch_size=32,
        start_padding_enabled=False,
        training_data_availability_threshold=0.0,
        step_size: int = 1,
        scaler_type: str = "identity",
        random_seed: int = 1,
        drop_last_loader: bool = False,
        alias: Optional[str] = None,
        optimizer=None,
        optimizer_kwargs=None,
        lr_scheduler=None,
        lr_scheduler_kwargs=None,
        dataloader_kwargs=None,
        **trainer_kwargs,
    ):
        super(Gateformer, self).__init__(
            h=h,
            input_size=input_size,
            n_series=n_series,
            stat_exog_list=stat_exog_list,
            hist_exog_list=hist_exog_list,
            futr_exog_list=futr_exog_list,
            exclude_insample_y=exclude_insample_y,
            loss=loss,
            valid_loss=valid_loss,
            max_steps=max_steps,
            learning_rate=learning_rate,
            num_lr_decays=num_lr_decays,
            early_stop_patience_steps=early_stop_patience_steps,
            val_monitor=val_monitor,
            val_check_steps=val_check_steps,
            batch_size=batch_size,
            valid_batch_size=valid_batch_size,
            windows_batch_size=windows_batch_size,
            inference_windows_batch_size=inference_windows_batch_size,
            start_padding_enabled=start_padding_enabled,
            training_data_availability_threshold=training_data_availability_threshold,
            step_size=step_size,
            scaler_type=scaler_type,
            random_seed=random_seed,
            drop_last_loader=drop_last_loader,
            alias=alias,
            optimizer=optimizer,
            optimizer_kwargs=optimizer_kwargs,
            lr_scheduler=lr_scheduler,
            lr_scheduler_kwargs=lr_scheduler_kwargs,
            dataloader_kwargs=dataloader_kwargs,
            **trainer_kwargs,
        )

        # Enforce correct patch_len, regardless of user input
        patch_len = min(input_size + stride, patch_len)

        d_ff = d_ff if d_ff is not None else 4 * hidden_size

        self.model = GateformerBackbone(
            n_vars=n_series,
            input_size=input_size,
            pred_len=h * self.loss.outputsize_multiplier,
            d_model=hidden_size,
            n_heads=n_heads,
            e_layers=encoder_layers,
            d_ff=d_ff,
            patch_len=patch_len,
            stride=stride,
            dropout=dropout,
        )

    def forward(self, windows_batch):
        # Parse windows_batch
        insample_y = windows_batch["insample_y"]  # [Batch, input_size, n_series]

        dec_out, means, stdev = self.model(insample_y)  # [Batch, pred_len, n_series]

        # De-normalization: multiply by stdev and add means, broadcast along the
        # horizon axis. Distribution losses keep the window statistics instead
        # (see `_keep_window_stats`).
        if self._keep_window_stats(means, stdev):
            dec_out = dec_out * stdev + means

        y_pred = self._group_outputs_by_series(dec_out, insample_y.shape[0])

        return y_pred
