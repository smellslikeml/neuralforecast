__all__ = ["Fredformer"]


import math
from math import ceil
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common._base_model import BaseModel
from ..common._modules import RevIN
from ..losses.pytorch import MAE


def exists(val):
    return val is not None


def moore_penrose_iter_pinv(x, iters=6):
    """Iterative Moore-Penrose pseudo-inverse used by the Nystrom attention."""
    device = x.device

    abs_x = torch.abs(x)
    col = abs_x.sum(dim=-1)
    row = abs_x.sum(dim=-2)
    z = x.transpose(-1, -2) / (torch.max(col) * torch.max(row))

    I = torch.eye(x.shape[-1], device=device).unsqueeze(0)

    for _ in range(iters):
        xz = x @ z
        z = 0.25 * z @ (13 * I - (xz @ (15 * I - (xz @ (7 * I - xz)))))

    return z


class PreNorm(nn.Module):
    """PreNorm"""

    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    """FeedForward"""

    def __init__(self, dim, hidden_dim, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class c_Attention(nn.Module):
    """Cross-variable attention operating on frequency patches."""

    def __init__(self, dim, heads, dim_head, dropout=0.8):
        super().__init__()
        self.dim_head = dim_head
        self.heads = heads
        self.d_k = math.sqrt(self.dim_head)
        inner_dim = dim_head * heads
        self.attend = nn.Softmax(dim=-1)
        self.to_q = nn.Linear(dim, inner_dim)
        self.to_k = nn.Linear(dim, inner_dim)
        self.to_v = nn.Linear(dim, inner_dim)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.heads
        b, n, _ = x.shape

        q = self.to_q(x).reshape(b, n, h, -1).transpose(1, 2)
        k = self.to_k(x).reshape(b, n, h, -1).transpose(1, 2)
        v = self.to_v(x).reshape(b, n, h, -1).transpose(1, 2)

        dots = torch.einsum("b h i d, b h j d -> b h i j", q, k) / self.d_k

        attn = self.attend(dots)
        out = torch.einsum("b h i j, b h j d -> b h i d", attn, v)
        out = out.transpose(1, 2).reshape(b, n, -1)

        return self.to_out(out), attn


class c_Transformer(nn.Module):
    """Stack of cross-variable attention + feed-forward blocks."""

    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.8):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        PreNorm(
                            dim,
                            c_Attention(
                                dim, heads=heads, dim_head=dim_head, dropout=dropout
                            ),
                        ),
                        PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout)),
                    ]
                )
            )

    def forward(self, x):
        attn = None
        for attn_block, ff in self.layers:
            x_n, attn = attn_block(x)
            x = x_n + x
            x = ff(x) + x
        return x, attn


class Trans_C(nn.Module):
    """Frequency transformer: patch embedding -> cross-variable transformer -> projection."""

    def __init__(
        self,
        *,
        dim,
        depth,
        heads,
        mlp_dim,
        dim_head,
        dropout,
        patch_dim,
        horizon,
        d_model,
    ):
        super().__init__()

        self.dim = dim
        self.patch_dim = patch_dim
        self.to_patch_embedding = nn.Sequential(
            nn.Linear(patch_dim, dim), nn.Dropout(dropout)
        )
        self.dropout = nn.Dropout(dropout)
        self.transformer = c_Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.mlp_head = nn.Linear(dim, d_model)

    def forward(self, x):
        x = self.to_patch_embedding(x)
        x, attn = self.transformer(x)
        x = self.dropout(x)
        x = self.mlp_head(x).squeeze()
        return x


class Attention(nn.Module):
    """Nystrom-based cross-variable attention (linear-complexity variant)."""

    def __init__(
        self, dim, heads, dim_head, num_landmarks, pinv_iterations, eps, dropout=0.5
    ):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        # NystromParam
        self.eps = eps
        self.num_landmarks = num_landmarks
        self.pinv_iterations = pinv_iterations
        # NystromParam

        self.heads = heads
        self.scale = dim_head**-0.5

        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = (
            nn.Sequential(
                nn.Linear(inner_dim, dim),
                nn.Dropout(dropout),
            )
            if project_out
            else nn.Identity()
        )

    def forward(self, x, mask=None, return_attn=False):
        b, n = x.shape[0], x.shape[1]
        h, m = self.heads, self.num_landmarks
        iters, eps = self.pinv_iterations, self.eps

        remainder = n % m
        if remainder > 0:
            padding = m - (n % m)
            x = F.pad(x, (0, 0, padding, 0), value=0)

            if exists(mask):
                mask = F.pad(mask, (padding, 0), value=False)

        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = [t.reshape(b, t.shape[1], h, -1).transpose(1, 2) for t in qkv]

        q = q * self.scale

        # generate landmarks by sum reduction, and then calculate mean using the mask
        l = ceil(n / m)

        def _landmarks(t):
            # reduce(t, '... (n l) d -> ... n d', 'sum', l=l)
            shape = t.shape
            return t.reshape(*shape[:-2], shape[-2] // l, l, shape[-1]).sum(dim=-2)

        q_landmarks = _landmarks(q)
        k_landmarks = _landmarks(k)

        # calculate landmark mask, and also get sum of non-masked elements in preparation for masked mean
        divisor = l
        if exists(mask):
            mask_landmarks_sum = (
                mask.reshape(*mask.shape[:-1], mask.shape[-1] // l, l)
                .sum(dim=-1)
                .float()
            )
            divisor = mask_landmarks_sum[..., None] + eps
            mask_landmarks = mask_landmarks_sum > 0
            q_landmarks = q_landmarks * mask_landmarks[..., None]
            k_landmarks = k_landmarks * mask_landmarks[..., None]

        # masked mean (if mask exists)
        q_landmarks /= divisor
        k_landmarks /= divisor

        # similarities
        einops_eq = "... i d, ... j d -> ... i j"
        sim1 = torch.einsum(einops_eq, q, k_landmarks)
        sim2 = torch.einsum(einops_eq, q_landmarks, k_landmarks)
        sim3 = torch.einsum(einops_eq, q_landmarks, k)

        # eq (15) in the paper and aggregate values
        attn1, attn2, attn3 = map(lambda t: t.softmax(dim=-1), (sim1, sim2, sim3))
        attn2_inv = moore_penrose_iter_pinv(attn2, iters)

        out = (attn1 @ attn2_inv) @ (attn3 @ v)

        # merge and combine heads
        n_padded = out.shape[2]
        out = out.transpose(1, 2).reshape(b, n_padded, -1)
        out = self.to_out(out)
        out = out[:, -n:]

        if return_attn:
            attn = attn1 @ attn2_inv @ attn3
            return out, attn

        return out


class Nystromformer(nn.Module):
    """Stack of Nystrom attention + feed-forward blocks."""

    def __init__(
        self,
        dim,
        depth,
        heads,
        dim_head,
        mlp_dim,
        num_landmarks,
        pinv_iterations,
        eps,
        dropout=0.5,
    ):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        PreNorm(
                            dim,
                            Attention(
                                dim,
                                heads=heads,
                                dim_head=dim_head,
                                num_landmarks=num_landmarks,
                                pinv_iterations=pinv_iterations,
                                eps=eps,
                                dropout=dropout,
                            ),
                        ),
                        PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout)),
                    ]
                )
            )

    def forward(self, x, mask=None):
        for attn, ff in self.layers:
            x = attn(x, mask=mask) + x
            x = ff(x) + x
        return x


class Trans_C_nys(nn.Module):
    """Frequency transformer with the Nystrom attention variant."""

    def __init__(
        self,
        *,
        dim,
        depth,
        heads,
        mlp_dim,
        dim_head,
        dropout,
        patch_dim,
        horizon,
        d_model,
    ):
        super().__init__()

        self.dim = dim
        self.patch_dim = patch_dim
        self.to_patch_embedding = nn.Sequential(
            nn.Linear(patch_dim, dim), nn.Dropout(dropout)
        )
        self.transformer = Nystromformer(
            dim,
            depth,
            heads,
            dim_head,
            mlp_dim,
            num_landmarks=5,
            pinv_iterations=6,
            eps=1e-8,
            dropout=dropout,
        )

        self.mlp_head = nn.Linear(dim, d_model)

    def forward(self, x):
        x = self.to_patch_embedding(x)
        x = self.transformer(x)
        x = self.mlp_head(x).squeeze()
        return x


class Flatten_Head(nn.Module):
    """Flatten_Head"""

    def __init__(self, individual, n_vars, nf, target_window, head_dropout=0):
        super().__init__()

        self.individual = individual
        self.n_vars = n_vars

        if self.individual:
            self.linears1 = nn.ModuleList()
            self.dropouts = nn.ModuleList()
            self.flattens = nn.ModuleList()
            for i in range(self.n_vars):
                self.flattens.append(nn.Flatten(start_dim=-2))
                self.linears1.append(nn.Linear(nf, target_window))
                self.dropouts.append(nn.Dropout(head_dropout))
        else:
            self.flatten = nn.Flatten(start_dim=-2)
            self.linear1 = nn.Linear(nf, nf)
            self.linear2 = nn.Linear(nf, nf)
            self.linear3 = nn.Linear(nf, nf)
            self.linear4 = nn.Linear(nf, target_window)
            self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        if self.individual:
            x_out = []
            for i in range(self.n_vars):
                z = self.flattens[i](x[:, i, :, :])  # z: [bs x d_model * patch_num]
                z = self.linears1[i](z)  # z: [bs x target_window]
                z = self.dropouts[i](z)
                x_out.append(z)
            x = torch.stack(x_out, dim=1)  # x: [bs x nvars x target_window]
        else:
            x = self.flatten(x)
            x = F.relu(self.linear1(x)) + x
            x = F.relu(self.linear2(x)) + x
            x = F.relu(self.linear3(x)) + x
            x = self.linear4(x)
        return x


class Fredformer_backbone(nn.Module):
    """Fredformer_backbone

    Frequency-debiased transformer backbone. Patches the FFT spectrum
    (real and imaginary parts separately), runs a cross-variable
    transformer over frequency patches, splits the output back into
    real/imaginary streams with dual heads and reconstructs the forecast
    through an inverse FFT.

    Args:
        c_in (int): number of channels (variables).
        context_window (int): input length (input_size).
        target_window (int): forecast length per channel (h * loss.outputsize_multiplier).
        patch_len (int): length of each frequency patch.
        stride (int): stride between frequency patches.
        d_model (int): internal model dimension; the complex-concat pipeline
            uses `2 * d_model`.
    """

    def __init__(
        self,
        mlp_drop: float,
        use_nys: int,
        mlp_hidden: int,
        cf_dim: int,
        cf_depth: int,
        cf_heads: int,
        cf_mlp: int,
        cf_head_dim: int,
        cf_drop: float,
        c_in: int,
        context_window: int,
        target_window: int,
        patch_len: int,
        stride: int,
        d_model: int,
        head_dropout=0,
        individual=False,
        revin=True,
        affine=True,
        subtract_last=False,
        **kwargs,
    ):
        super().__init__()
        self.use_nys = use_nys
        # RevIn
        self.revin = revin
        if self.revin:
            self.revin_layer = RevIN(c_in, affine=affine, subtract_last=subtract_last)
        # Patching
        self.patch_len = patch_len
        self.stride = stride
        self.targetwindow = target_window
        self.horizon = self.targetwindow
        patch_num = int((context_window - patch_len) / stride + 1)
        self.norm = nn.LayerNorm(patch_len)
        # Backbone
        self.re_attn = True
        fre_transformer_cls = Trans_C if self.use_nys == 0 else Trans_C_nys
        self.fre_transformer = fre_transformer_cls(
            dim=cf_dim,
            depth=cf_depth,
            heads=cf_heads,
            mlp_dim=cf_mlp,
            dim_head=cf_head_dim,
            dropout=cf_drop,
            patch_dim=patch_len * 2,
            horizon=self.horizon * 2,
            d_model=d_model * 2,
        )

        # Head
        self.head_nf_f = d_model * 2 * patch_num
        self.n_vars = c_in
        self.individual = individual
        self.head_f1 = Flatten_Head(
            self.individual,
            self.n_vars,
            self.head_nf_f,
            target_window,
            head_dropout=head_dropout,
        )
        self.head_f2 = Flatten_Head(
            self.individual,
            self.n_vars,
            self.head_nf_f,
            target_window,
            head_dropout=head_dropout,
        )

        self.ircom = nn.Linear(self.targetwindow * 2, self.targetwindow)
        self.rfftlayer = nn.Linear(self.targetwindow * 2 - 2, self.targetwindow)
        self.final = nn.Linear(self.targetwindow * 2, self.targetwindow)

        # break up R&I:
        self.get_r = nn.Linear(d_model * 2, d_model * 2)
        self.get_i = nn.Linear(d_model * 2, d_model * 2)
        self.output1 = nn.Linear(target_window, target_window)

        # ablation (reference-parity modules, unused in the normative forward)
        self.input = nn.Linear(c_in, patch_len * 2)
        self.outpt = nn.Linear(d_model * 2, c_in)
        self.abfinal = nn.Linear(patch_len * patch_num, target_window)

    def forward(self, z):  # z: [bs x nvars x seq_len]
        if self.revin:
            z = z.permute(0, 2, 1)
            z = self.revin_layer(z, "norm")
            z = z.permute(0, 2, 1)

        z = torch.fft.fft(z)
        z1 = z.real
        z2 = z.imag

        # do patching
        z1 = z1.unfold(
            dimension=-1, size=self.patch_len, step=self.stride
        )  # z1: [bs x nvars x patch_num x patch_len]
        z2 = z2.unfold(
            dimension=-1, size=self.patch_len, step=self.stride
        )  # z2: [bs x nvars x patch_num x patch_len]

        # for channel-wise_1
        z1 = z1.permute(0, 2, 1, 3)
        z2 = z2.permute(0, 2, 1, 3)

        # model shape: [bs, patch_num, nvars, patch_len]
        batch_size = z1.shape[0]
        patch_num = z1.shape[1]
        c_in = z1.shape[2]

        # proposed
        z1 = torch.reshape(
            z1, (batch_size * patch_num, c_in, z1.shape[-1])
        )  # z1: [bs * patch_num, nvars, patch_len]
        z2 = torch.reshape(
            z2, (batch_size * patch_num, c_in, z2.shape[-1])
        )  # z2: [bs * patch_num, nvars, patch_len]

        z = self.fre_transformer(torch.cat((z1, z2), -1))
        z1 = self.get_r(z)
        z2 = self.get_i(z)

        z1 = torch.reshape(z1, (batch_size, patch_num, c_in, z1.shape[-1]))
        z2 = torch.reshape(z2, (batch_size, patch_num, c_in, z2.shape[-1]))

        z1 = z1.permute(0, 2, 1, 3)  # z1: [bs, nvars, patch_num, horizon]
        z2 = z2.permute(0, 2, 1, 3)

        z1 = self.head_f1(z1)  # z1: [bs x nvars x target_window]
        z2 = self.head_f2(z2)  # z2: [bs x nvars x target_window]

        z = torch.fft.ifft(torch.complex(z1, z2))
        zr = z.real
        zi = z.imag
        z = self.ircom(torch.cat((zr, zi), -1))

        # denorm
        if self.revin:
            z = z.permute(0, 2, 1)
            z = self.revin_layer(z, "denorm")
            z = z.permute(0, 2, 1)
        return z


class Fredformer(BaseModel):
    """Fredformer

    The Fredformer model is a frequency-debiased Transformer for multivariate
    time-series forecasting.

    Instead of patching the raw time series, Fredformer applies a FFT to the
    lookback window, patches the real and imaginary parts of the complex
    spectrum separately, and runs a cross-variable transformer over the
    frequency patches. The transformer output is split back into
    real/imaginary streams through dual projection heads, reconstructed in the
    time domain via an inverse FFT, and denormalized with RevIN. This
    frequency-domain patching mitigates the attention bias towards lower
    frequency bands of time-domain Transformers.

    Args:
        h (int): forecast horizon.
        input_size (int): autorregresive inputs size, y=[1,2,3,4] input_size=2 -> y_[t-2:t]=[1,2].
        n_series (int): number of time-series.
        stat_exog_list (str list): static exogenous columns.
        hist_exog_list (str list): historic exogenous columns.
        futr_exog_list (str list): future exogenous columns.
        exclude_insample_y (bool): the model skips the autoregressive features y[t-input_size:t] if True.
        e_layers (int): number of encoder layers (kept for API parity; the frequency transformer depth is `cf_depth`).
        n_heads (int): number of multi-head's attention (kept for API parity; the frequency transformer heads are `cf_heads`).
        hidden_size (int): units of the model dimension (reference `d_model`); the complex-concat pipeline uses `2 * hidden_size`.
        d_ff (int): dimension of fully-connected layer (kept for API parity).
        dropout (float): dropout rate for residual connection (kept for API parity).
        fc_dropout (float): dropout rate for linear layer (kept for API parity).
        head_dropout (float): dropout rate for Flatten head layer.
        individual (bool): whether to use separate head projections per series.
        patch_len (int): length of each frequency patch. Note: patch_len = min(patch_len, input_size).
        stride (int): stride of patch.
        revin (bool): bool to use RevIn.
        affine (bool): bool to use affine in RevIn.
        subtract_last (bool): bool to use subtract last in RevIn.
        use_nys (bool): if True, uses the Nystrom attention variant of the frequency transformer.
        cf_dim (int): dimension of the frequency transformer tokens.
        cf_depth (int): depth of the frequency transformer.
        cf_heads (int): number of heads of the frequency transformer.
        cf_mlp (int): hidden dimension of the frequency transformer's feed-forward.
        cf_head_dim (int): dimension of each head of the frequency transformer.
        cf_drop (float): dropout of the frequency transformer.
        mlp_hidden (int): hidden dimension for the ablation MLP (reference parity, unused).
        mlp_drop (float): dropout for the ablation MLP (reference parity, unused).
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
        - [Peng, Y., Li, J., Chen, Z., Wen, Q., Zhu, Y., Wang, L., & Zhu, Y. (2024). "Fredformer: Frequency Debiased Transformer for Time Series Forecasting"](https://arxiv.org/abs/2406.09009)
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
        e_layers: int = 2,
        n_heads: int = 8,
        hidden_size: int = 24,
        d_ff: int = 128,
        dropout: float = 0.3,
        fc_dropout: float = 0.3,
        head_dropout: float = 0.0,
        individual: bool = False,
        patch_len: int = 4,
        stride: int = 4,
        revin: bool = True,
        affine: bool = True,
        subtract_last: bool = False,
        use_nys: bool = False,
        cf_dim: int = 128,
        cf_depth: int = 2,
        cf_heads: int = 8,
        cf_mlp: int = 96,
        cf_head_dim: int = 32,
        cf_drop: float = 0.3,
        mlp_hidden: int = 128,
        mlp_drop: float = 0.3,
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
        inference_windows_batch_size: int = 32,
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
        super(Fredformer, self).__init__(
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
        patch_len = min(input_size, patch_len)

        c_out = self.loss.outputsize_multiplier
        target_window = h * c_out

        self.model = Fredformer_backbone(
            c_in=n_series,
            context_window=input_size,
            target_window=target_window,
            patch_len=patch_len,
            stride=stride,
            d_model=hidden_size,
            head_dropout=head_dropout,
            individual=individual,
            revin=revin,
            affine=affine,
            subtract_last=subtract_last,
            use_nys=int(use_nys),
            cf_dim=cf_dim,
            cf_depth=cf_depth,
            cf_heads=cf_heads,
            cf_mlp=cf_mlp,
            cf_head_dim=cf_head_dim,
            cf_drop=cf_drop,
            mlp_hidden=mlp_hidden,
            mlp_drop=mlp_drop,
        )

    def forecast(self, x_enc):
        """Generate forecasts from the lookback window.

        Args:
            x_enc (torch.Tensor): Lookback target sequences of shape [batch_size, input_size, n_series].

        Returns:
            y_pred (torch.Tensor): Forecast tensor of shape [batch_size, h * outputsize_multiplier, n_series].
        """
        # z: [batch, nvars, seq_len] (channels-first, normative Fredformer input)
        z = x_enc.permute(0, 2, 1)
        y_pred = self.model(z)  # [batch, nvars, target_window]
        y_pred = y_pred.permute(0, 2, 1)  # [batch, target_window, nvars]

        return y_pred

    def forward(self, windows_batch):
        # Extract lookback targets [B, L, N]
        insample_y = windows_batch["insample_y"]

        y_pred = self.forecast(insample_y)
        y_pred = self._group_outputs_by_series(y_pred, insample_y.shape[0])

        return y_pred
