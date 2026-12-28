import pandas as pd
import pytest
import torch

from neuralforecast import NeuralForecast
from neuralforecast.auto import AutoGateformer, RayOptions, Gateformer
from neuralforecast.common._base_auto import MockTrial
from neuralforecast.common._model_checks import check_model
from neuralforecast.models.gateformer import GateformerBackbone
from neuralforecast.utils import generate_series

from .test_helpers import check_args


B, L, D, H = 2, 48, 5, 24


def _denorm(backbone_output):
    dec_out, means, stdev = backbone_output
    return dec_out * stdev + means


def _make_backbone(seed=0):
    torch.manual_seed(seed)
    backbone = GateformerBackbone(
        n_vars=D,
        input_size=L,
        pred_len=H,
        d_model=64,
        n_heads=4,
        e_layers=1,
        d_ff=128,
        patch_len=16,
        stride=8,
        dropout=0.0,
    )
    backbone.eval()
    return backbone


def _gate_inputs(backbone, x):
    """Recompute the backbone's stages up to each gate to expose gate values."""
    means = x.mean(1, keepdim=True).detach()
    xn = x - means
    stdev = torch.sqrt(torch.var(xn, dim=1, keepdim=True, unbiased=False) + 1e-5)
    xn = xn / stdev

    global_embedding = backbone.data_embedding(xn, None)
    patches, n_vars = backbone.patch_embedding(xn.permute(0, 2, 1))
    enc_out = backbone.temporal_encoder(patches)
    enc_out = enc_out.reshape(B, n_vars, enc_out.shape[1], enc_out.shape[2])
    temporal = backbone.head(enc_out)

    gate_temporal = torch.sigmoid(
        backbone.gate_w1(global_embedding) + backbone.gate_w2(temporal)
    )

    return global_embedding, temporal, gate_temporal


def test_gateformer_model(suppress_warnings):
    check_model(Gateformer, ["airpassengers"])


def test_autogateformer(setup_dataset):
    check_args(AutoGateformer, exclude_args=["cls_model"])

    my_config = AutoGateformer.get_default_config(h=12, n_series=1, backend="optuna")

    def my_config_new(trial):
        config = {**my_config(trial)}
        config.update(
            {
                "max_steps": 1,
                "val_check_steps": 1,
                "input_size": 12,
                "hidden_size": 16,
                "d_ff": 16,
            }
        )
        return config

    model = AutoGateformer(
        h=12, n_series=1, config=my_config_new, backend="optuna", num_samples=1
    )
    assert model.config(MockTrial())["h"] == 12
    model.fit(dataset=setup_dataset)

    my_config = AutoGateformer.get_default_config(h=12, n_series=1, backend="ray")
    my_config["max_steps"] = 1
    my_config["val_check_steps"] = 1
    my_config["input_size"] = 12
    my_config["hidden_size"] = 16
    my_config["d_ff"] = 16
    model = AutoGateformer(
        h=12,
        n_series=1,
        config=my_config,
        backend="ray",
        num_samples=1,
        ray_options=RayOptions(cpus=1),
    )
    model.fit(dataset=setup_dataset)


def test_forward_shape_contract():
    backbone = _make_backbone(seed=0)
    x = torch.randn(B, L, D)
    with torch.no_grad():
        y = _denorm(backbone(x))
    assert y.shape == (B, H, D)

    # Both gates produce values in (0, 1)
    global_embedding, temporal, gate_temporal = _gate_inputs(backbone, x)
    assert (gate_temporal > 0).all() and (gate_temporal < 1).all()
    enc_out = gate_temporal * global_embedding + (1 - gate_temporal) * temporal
    gate_variate = torch.sigmoid(
        backbone.gate_w3(enc_out) + backbone.gate_w4(backbone.variate_encoder(enc_out))
    )
    assert (gate_variate > 0).all() and (gate_variate < 1).all()


def test_normalization_roundtrip():
    backbone = _make_backbone(seed=1)
    with torch.no_grad():
        # Zero the head's final projection and bias it to a constant so the
        # pre-de-normalization forecast is that constant; de-normalization
        # must exactly recover stage 1's scale and shift.
        backbone.projection.weight.zero_()
        backbone.projection.bias.fill_(2.5)

        x = torch.randn(B, L, D)
        y = _denorm(backbone(x))

    means_ref = x.mean(1, keepdim=True).detach()
    stdev_ref = torch.sqrt(
        torch.var(x - means_ref, dim=1, keepdim=True, unbiased=False) + 1e-5
    )
    expected = (2.5 * stdev_ref + means_ref).expand(-1, H, -1)
    torch.testing.assert_close(y, expected, rtol=1e-6, atol=1e-6)


def test_gate_semantics():
    backbone = _make_backbone(seed=2)
    gates = [
        backbone.gate_w1,
        backbone.gate_w2,
        backbone.gate_w3,
        backbone.gate_w4,
    ]

    # Zeroing the gate parameters before the sigmoid yields g == 0.5, so each
    # gated fusion must reduce to the plain average of its two inputs.
    with torch.no_grad():
        for gate in gates:
            gate.weight.zero_()
            gate.bias.zero_()

    x = torch.randn(B, L, D)
    global_embedding, temporal, gate_temporal = _gate_inputs(backbone, x)
    torch.testing.assert_close(gate_temporal, 0.5 * torch.ones_like(gate_temporal))
    enc_out = gate_temporal * global_embedding + (1 - gate_temporal) * temporal
    torch.testing.assert_close(
        enc_out, 0.5 * (global_embedding + temporal), rtol=1e-6, atol=1e-6
    )

    # gate_w1/w2/w3/w4 receive gradients in a backward pass
    y = _denorm(backbone(x)).sum()
    y.backward()
    for gate in gates:
        assert gate.weight.grad is not None
        assert gate.weight.grad.abs().sum() > 0


def test_permutation_equivariance():
    backbone = _make_backbone(seed=3)
    x = torch.randn(B, L, D)
    perm = torch.tensor([4, 2, 0, 1, 3])
    with torch.no_grad():
        y = _denorm(backbone(x))
        y_perm = _denorm(backbone(x[:, :, perm]))
    # The cross-time phase is channel-independent and the cross-variate phase
    # is permutation-equivariant attention, so permuting the input variates
    # permutes the corresponding output columns.
    torch.testing.assert_close(y_perm, y[:, :, perm], rtol=1e-4, atol=1e-5)


def test_training_smoke():
    torch.manual_seed(0)
    backbone = GateformerBackbone(
        n_vars=D,
        input_size=L,
        pred_len=H,
        d_model=32,
        n_heads=4,
        e_layers=1,
        d_ff=64,
        patch_len=16,
        stride=8,
        dropout=0.1,
    )
    backbone.train()
    x = torch.randn(16, L, D)
    target = torch.randn(16, H, D)
    optimizer = torch.optim.Adam(backbone.parameters(), lr=1e-3)

    initial_loss = None
    for _ in range(30):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(_denorm(backbone(x)), target)
        if initial_loss is None:
            initial_loss = loss.item()
        loss.backward()
        optimizer.step()

    assert loss.item() < initial_loss


def test_determinism():
    x = torch.randn(B, L, D)
    with torch.no_grad():
        y_first = _denorm(_make_backbone(seed=42)(x))
        y_second = _denorm(_make_backbone(seed=42)(x))
    torch.testing.assert_close(y_first, y_second)


@pytest.mark.parametrize("n_series", [1, 3])
def test_gateformer_fit_predict(suppress_warnings, n_series):
    h = 12
    input_size = 24

    df = generate_series(
        n_series=n_series,
        seed=42,
        freq="D",
        equal_ends=True,
        max_length=60,
    )
    max_ds = df.ds.max() - pd.Timedelta(h, "D")
    train_df = df[df.ds < max_ds]

    model = Gateformer(
        h=h,
        input_size=input_size,
        n_series=n_series,
        hidden_size=64,
        n_heads=4,
        encoder_layers=1,
        patch_len=16,
        stride=8,
        max_steps=2,
        val_check_steps=2,
        batch_size=8,
        windows_batch_size=8,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    nf = NeuralForecast(models=[model], freq="D")
    nf.fit(df=train_df)
    preds = nf.predict()

    assert len(preds) == n_series * h
    assert preds.filter(like="Gateformer").notnull().all().all()
