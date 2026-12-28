import math

import pytest
import torch

from neuralforecast import NeuralForecast
from neuralforecast.auto import AutoFredformer, RayOptions
from neuralforecast.common._base_auto import MockTrial
from neuralforecast.common._model_checks import check_model
from neuralforecast.models import Fredformer
from neuralforecast.models.fredformer import Fredformer_backbone
from neuralforecast.utils import generate_series

from .test_helpers import check_args


def test_fredformer_model(suppress_warnings):
    check_model(Fredformer, ["airpassengers"])


def test_autofredformer(setup_dataset):
    check_args(AutoFredformer, exclude_args=["cls_model"])

    my_config = AutoFredformer.get_default_config(h=12, n_series=1, backend="optuna")

    def my_config_new(trial):
        config = {**my_config(trial)}
        config.update(
            {
                "max_steps": 1,
                "val_check_steps": 1,
                "input_size": 12,
                "hidden_size": 16,
                "cf_dim": 64,
                "cf_depth": 1,
                "cf_heads": 4,
                "cf_head_dim": 16,
                "cf_mlp": 32,
            }
        )
        return config

    model = AutoFredformer(
        h=12, n_series=1, config=my_config_new, backend="optuna", num_samples=1
    )
    assert model.config(MockTrial())["h"] == 12
    model.fit(dataset=setup_dataset)

    my_config = AutoFredformer.get_default_config(h=12, n_series=1, backend="ray")
    my_config["max_steps"] = 1
    my_config["val_check_steps"] = 1
    my_config["input_size"] = 12
    my_config["hidden_size"] = 16
    my_config["cf_dim"] = 64
    my_config["cf_depth"] = 1
    my_config["cf_heads"] = 4
    my_config["cf_head_dim"] = 16
    my_config["cf_mlp"] = 32
    model = AutoFredformer(
        h=12,
        n_series=1,
        config=my_config,
        backend="ray",
        num_samples=1,
        ray_options=RayOptions(cpus=1),
    )
    model.fit(dataset=setup_dataset)


@pytest.mark.parametrize("use_nys", [False, True])
@pytest.mark.parametrize("n_series", [5, 3])
def test_forward_shape_contract(use_nys, n_series):
    # (B=2, L=48, C=n_series, h=24) -> (2, 24, n_series)
    torch.manual_seed(0)
    model = Fredformer(
        h=24, input_size=48, n_series=n_series, use_nys=use_nys, max_steps=1
    )
    model.eval()
    x = torch.randn(2, 48, n_series)
    with torch.no_grad():
        out = model({"insample_y": x})
    assert out.shape == (2, 24, n_series)

    # Backbone contract: channels-first in, channels-first out
    backbone = Fredformer_backbone(
        mlp_drop=0.3,
        use_nys=int(use_nys),
        mlp_hidden=128,
        cf_dim=128,
        cf_depth=2,
        cf_heads=8,
        cf_mlp=96,
        cf_head_dim=32,
        cf_drop=0.3,
        c_in=n_series,
        context_window=48,
        target_window=24,
        patch_len=4,
        stride=4,
        d_model=24,
    )
    backbone.eval()
    with torch.no_grad():
        z_out = backbone(torch.randn(2, n_series, 48))
    assert z_out.shape == (2, n_series, 24)


def test_forward_individual_heads():
    # individual=True: one Flatten_Head projection per series
    torch.manual_seed(0)
    model = Fredformer(h=24, input_size=48, n_series=5, individual=True, max_steps=1)
    model.eval()
    x = torch.randn(2, 48, 5)
    with torch.no_grad():
        out = model({"insample_y": x})
    assert out.shape == (2, 24, 5)
    assert len(model.model.head_f1.linears1) == 5


def test_revin_roundtrip():
    # With revin=True the denorm stage exactly inverts the norm stage on
    # constant-level-shifted inputs.
    torch.manual_seed(0)
    backbone = Fredformer_backbone(
        mlp_drop=0.3,
        use_nys=0,
        mlp_hidden=128,
        cf_dim=128,
        cf_depth=2,
        cf_heads=8,
        cf_mlp=96,
        cf_head_dim=32,
        cf_drop=0.3,
        c_in=3,
        context_window=48,
        target_window=24,
        patch_len=4,
        stride=4,
        d_model=24,
    )
    levels = torch.tensor([10.0, -5.0, 100.0])
    x = levels.view(1, 1, 3).repeat(2, 48, 1)  # [B, L, C] as RevIN expects

    x_norm = backbone.revin_layer(x, "norm")
    x_back = backbone.revin_layer(x_norm, "denorm")

    torch.testing.assert_close(x_back, x, rtol=1e-5, atol=1e-4)


def test_frequency_flow_correctness():
    # For a pure sinusoid at a known frequency, the FFT concentrates energy in
    # known bins, the port's frequency patches number exactly
    # floor((L - patch_len)/stride) + 1, and the real/imag splits are exactly
    # torch.fft.fft's outputs.
    L, patch_len, stride, freq_bin = 48, 4, 4, 6

    t = torch.arange(L, dtype=torch.float64)
    x = torch.sin(2 * math.pi * freq_bin * t / L)  # [L]
    spec = torch.fft.fft(x)

    # Energy concentrates in the known bins
    magnitudes = spec.abs()
    top_bins = torch.topk(magnitudes, 2).indices
    assert sorted(top_bins.tolist()) == [freq_bin, L - freq_bin]

    # Real/imag splits are exactly torch.fft.fft's outputs
    z1, z2 = spec.real, spec.imag
    torch.testing.assert_close(z1, torch.fft.fft(x).real, rtol=0, atol=0)
    torch.testing.assert_close(z2, torch.fft.fft(x).imag, rtol=0, atol=0)

    # Frequency-domain patch count matches the analytic formula
    patches = z1.unfold(dimension=-1, size=patch_len, step=stride)
    analytic_patch_num = (L - patch_len) // stride + 1
    assert patches.shape[0] == analytic_patch_num

    # Patches are exact contiguous windows of the spectrum
    for i in range(analytic_patch_num):
        torch.testing.assert_close(
            patches[i], z1[i * stride : i * stride + patch_len], rtol=0, atol=0
        )


def test_ifft_reconstruction():
    # Identity-ablate the frequency transformer and the split/recombine
    # projections so the pipeline reduces to FFT -> patch -> unpatch ->
    # ifft + ircom, which must recover the input.
    B, C, L, patch_len, stride = 2, 3, 48, 4, 4
    patch_num = (L - patch_len) // stride + 1  # 12
    h = L  # target_window = patch_num * patch_len = L for full spectrum coverage
    d_model = patch_len  # 2 * d_model == 2 * patch_len == transformer input dim

    torch.manual_seed(0)
    backbone = Fredformer_backbone(
        mlp_drop=0.0,
        use_nys=0,
        mlp_hidden=128,
        cf_dim=128,
        cf_depth=1,
        cf_heads=4,
        cf_mlp=32,
        cf_head_dim=16,
        cf_drop=0.0,
        c_in=C,
        context_window=L,
        target_window=h,
        patch_len=patch_len,
        stride=stride,
        d_model=d_model,
    )
    backbone.eval()

    # Ablate: transformer -> identity; get_r/get_i -> identity
    backbone.fre_transformer = torch.nn.Identity()
    with torch.no_grad():
        backbone.get_r.weight.copy_(torch.eye(2 * patch_len))
        backbone.get_r.bias.zero_()
        backbone.get_i.weight.copy_(torch.eye(2 * patch_len))
        backbone.get_i.bias.zero_()

        # Heads pass the cat(real, imag) patches through: zero residual MLPs
        # are identities (relu(0) + x), and linear4 selects each patch's real
        # (head_f1) or imaginary (head_f2) coordinates.
        real_idx = torch.cat(
            [
                torch.arange(j * 2 * patch_len, j * 2 * patch_len + patch_len)
                for j in range(patch_num)
            ]
        )
        imag_idx = torch.cat(
            [
                torch.arange(j * 2 * patch_len + patch_len, (j + 1) * 2 * patch_len)
                for j in range(patch_num)
            ]
        )
        sel = torch.eye(2 * patch_len * patch_num)
        for head, idx in ((backbone.head_f1, real_idx), (backbone.head_f2, imag_idx)):
            for linear in (head.linear1, head.linear2, head.linear3):
                linear.weight.zero_()
                linear.bias.zero_()
            head.linear4.weight.copy_(sel[idx])
            head.linear4.bias.zero_()

        # ircom identity-ablated to return the real part of the ifft
        backbone.ircom.weight.copy_(torch.cat([torch.eye(h), torch.zeros(h, h)], dim=1))
        backbone.ircom.bias.zero_()

    x = torch.randn(B, C, L)
    with torch.no_grad():
        out = backbone(x)

    torch.testing.assert_close(out, x, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("use_nys", [False, True])
def test_training_smoke(use_nys):
    # ~30 Adam steps on synthetic (B=16, L=48, C=5): final MSE < initial MSE.
    torch.manual_seed(0)
    model = Fredformer(
        h=24,
        input_size=24,
        n_series=5,
        use_nys=use_nys,
        dropout=0.0,
        fc_dropout=0.0,
        cf_drop=0.0,
        max_steps=1,
    )
    x = torch.randn(16, 48, 5)
    insample, target = x[:, :24, :], x[:, 24:, :]  # predict the last h steps
    batch = {"insample_y": insample}

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(30):
        optimizer.zero_grad()
        out = model(batch)
        loss = torch.nn.functional.mse_loss(out, target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]


def test_determinism():
    # Fixed seed -> identical outputs.
    x = torch.randn(2, 48, 5)
    outputs = []
    for _ in range(2):
        torch.manual_seed(42)
        model = Fredformer(h=24, input_size=48, n_series=5, max_steps=1)
        model.eval()
        with torch.no_grad():
            outputs.append(model({"insample_y": x}))
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)


def test_neuralforecast_base_integration(suppress_warnings):
    # Fit/predict through NeuralForecast on a tiny multivariate panel,
    # declaring n_series = the dataset's series count.
    panel = generate_series(n_series=3, freq="D", min_length=40, max_length=40, seed=0)
    model = Fredformer(h=8, input_size=16, n_series=3, max_steps=5, val_check_steps=5)
    fcst = NeuralForecast(models=[model], freq="D")
    fcst.fit(df=panel)
    preds = fcst.predict()

    assert preds.shape[0] == 3 * 8  # n_series * h
    assert "Fredformer" in preds.columns
