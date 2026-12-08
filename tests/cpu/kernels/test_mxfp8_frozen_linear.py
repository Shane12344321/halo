"""CPU unit tests for MXFP8 frozen-base linear quantization, lossless checkpoints/merge/eval, and LoRA integration."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

import halo.kernels.mxfp8_frozen_linear as mxfp8_mod
from halo.kernels.lora_linear import fused_lora_linear
from halo.kernels.mxfp8_frozen_linear import (
    E4M3_MAX,
    E8M0_BIAS,
    E8M0_NAN,
    Mxfp8FrozenLinear,
    SafetensorsWeightRef,
    apply_mxfp8_frozen_linear,
    build_safetensors_weight_map,
    dequantize_mxfp8_blocked,
    find_safetensors_weight_ref,
    from_blocked_scales,
    is_mxfp8_frozen_base_enabled,
    quantize_mxfp8_blocked,
    quantize_mxfp8_blocked_eager,
    restore_mxfp8_frozen_linears,
    supports_mxfp8_device,
    to_blocked_scales,
)


class _StubLoraLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 8, dropout_p: float = 0.05) -> None:
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)
        self.base_layer.weight.requires_grad_(False)
        self.active_adapters = ["default"]
        self.disable_adapters = False
        self.merged = False
        self.fan_in_fan_out = False
        self.lora_A = nn.ModuleDict({"default": nn.Linear(in_features, rank, bias=False, dtype=torch.bfloat16)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(rank, out_features, bias=False, dtype=torch.bfloat16)})
        nn.init.normal_(self.lora_B["default"].weight, std=0.02)
        self.lora_dropout = nn.ModuleDict({"default": nn.Dropout(p=dropout_p) if dropout_p > 0 else nn.Identity()})
        self.scaling = {"default": 2.0}

    def merge_adapter(self) -> None:
        delta = self.scaling["default"] * (self.lora_B["default"].weight @ self.lora_A["default"].weight)
        self.base_layer.weight.data += delta
        self.merged = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if not self.disable_adapters and not self.merged:
            out = out + self.scaling["default"] * self.lora_B["default"](
                self.lora_A["default"](self.lora_dropout["default"](x))
            )
        return out


def test_blocked_scales_roundtrip_all_shapes() -> None:
    for rows, cols in ((32, 4), (128, 4), (130, 6), (257, 13)):
        scales = torch.randint(1, 250, (rows, cols), dtype=torch.uint8)
        blocked = to_blocked_scales(scales)
        restored = from_blocked_scales(blocked, rows, cols)
        assert torch.equal(restored, scales)


def test_quantize_mxfp8_round_up_scales_strictly_bound_amax() -> None:
    torch.manual_seed(0)
    x = (torch.randn(130, 128, dtype=torch.bfloat16) * 5.0).contiguous()
    x[0, 0] = 450.0  # > 448.0: OCP floor would saturate; round-up must pick scale=2.0 (exp=1)
    q, scales = quantize_mxfp8_blocked(x)
    assert q.dtype == torch.float8_e4m3fn
    assert scales.dtype == torch.float8_e8m0fnu

    unblocked = from_blocked_scales(scales.view(torch.uint8), 130, 4)
    exp = unblocked.to(torch.float32) - float(E8M0_BIAS)
    block_scale = torch.exp2(exp)
    amax = x.float().reshape(130, 4, 32).abs().amax(dim=-1)
    # Non-tautological check: round-up scale satisfies scale*448 >= amax and (scale/2)*448 < amax.
    assert bool((block_scale * E4M3_MAX >= amax).all())
    nonzero = amax > 0
    assert bool(((block_scale[nonzero] * 0.5) * E4M3_MAX < amax[nonzero]).all())
    assert float(block_scale[0, 0]) == 2.0

    dq = dequantize_mxfp8_blocked(q, scales, out_dtype=torch.bfloat16)
    rel_err = float((dq.float() - x.float()).norm() / x.float().norm())
    assert 0.005 < rel_err < 0.05


def test_quantize_mxfp8_zero_and_nonfinite_blocks() -> None:
    x = torch.zeros((4, 64), dtype=torch.bfloat16)
    x[1, 0] = float("inf")
    x[2, 33] = float("nan")
    x[3, :32] = 1.0
    q, scales = quantize_mxfp8_blocked(x)
    unblocked = from_blocked_scales(scales.view(torch.uint8), 4, 2)
    # Zero blocks stay finite and dequantize to exact 0.0.
    assert int(unblocked[0, 0]) != E8M0_NAN
    assert int(unblocked[0, 1]) != E8M0_NAN
    dq = dequantize_mxfp8_blocked(q, scales, out_dtype=torch.float32)
    assert torch.equal(dq[0], torch.zeros(64))
    # Inf and NaN blocks emit the OCP MX 0xFF NaN sentinel instead of silently saturating to 448.
    assert int(unblocked[1, 0]) == E8M0_NAN
    assert int(unblocked[1, 1]) != E8M0_NAN
    assert int(unblocked[2, 1]) == E8M0_NAN
    assert torch.isnan(dq[1, :32]).all()
    assert torch.isnan(dq[2, 32:]).all()
    assert torch.isfinite(dq[3]).all()


def test_mxfp8_state_dict_is_bit_exact_and_load_refreshes_caches(tmp_path) -> None:
    torch.manual_seed(1)
    lin = nn.Linear(128, 96, bias=False, dtype=torch.bfloat16)
    lin.weight.requires_grad_(False)
    ref_w = lin.weight.detach().clone()

    shard = tmp_path / "model.safetensors"
    save_file({"proj.weight": ref_w}, str(shard))
    wmap = build_safetensors_weight_map(str(tmp_path))
    wref = find_safetensors_weight_ref(wmap, "base_model.model.proj.base_layer")
    assert wref == SafetensorsWeightRef(path=str(shard), key="proj.weight")

    for quantize_forward, ref_arg in ((True, wref), (True, None), (False, None)):
        m = Mxfp8FrozenLinear.from_linear(lin, quantize_forward=quantize_forward, weight_ref=ref_arg)
        # state_dict() is BIT-EXACT original BF16 (0.0 error, never quantized round-trip).
        sd = m.state_dict()
        assert list(sd.keys()) == ["weight"]
        assert torch.equal(sd["weight"], ref_w)

        # eval() runs exact BF16 numerics (0.0 diff vs F.linear).
        x = torch.randn(2, 16, 128, dtype=torch.bfloat16)
        m.eval()
        with torch.no_grad():
            assert torch.equal(m(x), F.linear(x, ref_w))
        m.train()

        # load_state_dict() updates both lossless weight AND MXFP8 forward/dgrad caches.
        new_w = (torch.randn_like(ref_w) * 0.5).contiguous()
        res = m.load_state_dict({"weight": new_w}, strict=True)
        assert not res.missing_keys and not res.unexpected_keys
        assert torch.equal(m.state_dict()["weight"], new_w)

        x_grad = torch.randn(2, 16, 128, dtype=torch.bfloat16, requires_grad=True)
        y = m(x_grad)
        g_out = torch.randn_like(y)
        y.backward(g_out)
        ref_y = F.linear(x_grad.detach(), new_w)
        ref_dx = g_out @ new_w
        assert float((y.detach().float() - ref_y.float()).norm() / ref_y.float().norm()) < 0.06
        assert float((x_grad.grad.float() - ref_dx.float()).norm() / ref_dx.float().norm()) < 0.06


def test_mxfp8_merge_adapter_and_restore_are_lossless() -> None:
    torch.manual_seed(2)
    parent = nn.Module()
    parent.proj = _StubLoraLinear(128, 96, rank=8, dropout_p=0.0)
    orig_w = parent.proj.base_layer.weight.detach().clone()
    delta = parent.proj.scaling["default"] * (
        parent.proj.lora_B["default"].weight.detach() @ parent.proj.lora_A["default"].weight.detach()
    )
    expected_merged = orig_w + delta

    assert apply_mxfp8_frozen_linear(parent, "proj", quantize_forward=True, min_dim=64) is True
    assert isinstance(parent.proj.base_layer, Mxfp8FrozenLinear)

    # PEFT merge_adapter writes in-place into base_layer.weight.data and must persist losslessly.
    parent.proj.merge_adapter()
    assert torch.equal(parent.proj.base_layer.state_dict()["weight"], expected_merged)
    x = torch.randn(2, 8, 128, dtype=torch.bfloat16)
    with torch.no_grad():
        assert torch.equal(fused_lora_linear(parent.proj, x), F.linear(x, expected_merged))

    # Restoring back to plain nn.Linear preserves exact merged weights.
    assert restore_mxfp8_frozen_linears(parent) == 1
    assert type(parent.proj.base_layer) is nn.Linear
    assert torch.equal(parent.proj.base_layer.weight, expected_merged)


def test_mxfp8_to_dtype_preserves_float8_buffers() -> None:
    lin = nn.Linear(128, 96, bias=False, dtype=torch.bfloat16)
    lin.weight.requires_grad_(False)
    m = Mxfp8FrozenLinear.from_linear(lin, quantize_forward=True)
    m.to(dtype=torch.float32)
    assert m.weight_q.dtype == torch.float8_e4m3fn
    assert m.weight_scale.dtype == torch.float8_e8m0fnu
    assert m.weight_t_q.dtype == torch.float8_e4m3fn
    assert m.weight_t_scale.dtype == torch.float8_e8m0fnu


def test_fused_lora_linear_over_mxfp8_training_eval_and_opt_out(monkeypatch) -> None:
    torch.manual_seed(3)
    for dropout_p in (0.0, 0.05):
        for quantize_forward in (True, False):
            parent = nn.Module()
            parent.proj = _StubLoraLinear(128, 96, rank=8, dropout_p=dropout_p)
            orig_w = parent.proj.base_layer.weight.detach().clone()
            assert apply_mxfp8_frozen_linear(parent, "proj", quantize_forward=quantize_forward, min_dim=64) is True
            assert apply_mxfp8_frozen_linear(parent, "proj", quantize_forward=quantize_forward, min_dim=64) is False

            x = torch.randn(2, 16, 128, dtype=torch.bfloat16, requires_grad=True)
            x_mxfp8 = quantize_mxfp8_blocked(x.reshape(-1, 128)) if quantize_forward else None
            y = fused_lora_linear(parent.proj, x, x_mxfp8=x_mxfp8)
            y.pow(2).mean().backward()

            assert x.grad is not None and torch.isfinite(x.grad).all()
            assert parent.proj.lora_A["default"].weight.grad is not None
            assert parent.proj.lora_B["default"].weight.grad is not None

            # eval() uses exact lossless BF16 base + BF16 LoRA.
            parent.proj.eval()
            with torch.no_grad():
                expected_eval = F.linear(x.detach(), orig_w) + parent.proj.scaling["default"] * (
                    parent.proj.lora_B["default"](parent.proj.lora_A["default"](x.detach()))
                )
                assert torch.equal(fused_lora_linear(parent.proj, x.detach()), expected_eval)

    monkeypatch.setenv("HALO_MXFP8_FROZEN_BASE", "0")
    assert is_mxfp8_frozen_base_enabled() is False
    monkeypatch.setenv("HALO_MXFP8_FROZEN_BASE", "1")
    assert is_mxfp8_frozen_base_enabled() is True


def test_apply_mxfp8_respects_min_dim_and_trainable_guard() -> None:
    parent = nn.Module()
    parent.small = _StubLoraLinear(128, 64, rank=8)
    assert apply_mxfp8_frozen_linear(parent, "small", quantize_forward=True, min_dim=128) is False
    assert isinstance(parent.small.base_layer, nn.Linear)

    parent.trainable = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
    parent.trainable.weight.requires_grad_(True)
    assert apply_mxfp8_frozen_linear(parent, "trainable", quantize_forward=True, min_dim=64) is False


def test_eval_caches_lossless_weight_and_releases_on_train(tmp_path, monkeypatch) -> None:
    torch.manual_seed(5)
    lin = nn.Linear(128, 96, bias=False, dtype=torch.bfloat16)
    lin.weight.requires_grad_(False)
    ref_w = lin.weight.detach().clone()
    shard = tmp_path / "model.safetensors"
    save_file({"proj.weight": ref_w}, str(shard))
    ref = SafetensorsWeightRef(path=str(shard), key="proj.weight")

    m = Mxfp8FrozenLinear.from_linear(lin, quantize_forward=True, weight_ref=ref)
    opens = 0
    real_safe_open = mxfp8_mod.safe_open

    def counting_safe_open(*args, **kwargs):
        nonlocal opens
        opens += 1
        return real_safe_open(*args, **kwargs)

    monkeypatch.setattr(mxfp8_mod, "safe_open", counting_safe_open)
    m.eval()
    x = torch.randn(2, 8, 128, dtype=torch.bfloat16)
    with torch.no_grad():
        for _ in range(5):
            assert torch.equal(m(x), F.linear(x, ref_w))
    assert opens == 1
    m.train()
    assert m._eval_weight is None


def test_mismatched_safetensors_ref_is_rejected(tmp_path) -> None:
    torch.manual_seed(6)
    lin = nn.Linear(128, 96, bias=False, dtype=torch.bfloat16)
    lin.weight.requires_grad_(False)
    bad_w = lin.weight.detach().clone()
    bad_w[0, 0] += 1.0
    shard = tmp_path / "bad.safetensors"
    save_file({"proj.weight": bad_w}, str(shard))
    bad_ref = SafetensorsWeightRef(path=str(shard), key="proj.weight")
    with pytest.raises(ValueError, match="does not match"):
        Mxfp8FrozenLinear.from_linear(lin, quantize_forward=True, weight_ref=bad_ref)


def test_quantize_mxfp8_triton_matches_eager_on_blackwell() -> None:
    if not torch.cuda.is_available() or not supports_mxfp8_device(torch.device("cuda")):
        pytest.skip("Triton MXFP8 parity requires Blackwell CUDA (SM >= 10.0)")
    torch.manual_seed(4)
    x = (torch.randn(130, 160, device="cuda", dtype=torch.bfloat16) * 10.0).contiguous()
    x[0, :32] = 0.0
    x[1, 0] = float("inf")
    x[2, 33] = float("nan")
    q_triton, s_triton = quantize_mxfp8_blocked(x)
    q_eager, s_eager = quantize_mxfp8_blocked_eager(x)
    assert torch.equal(s_triton.view(torch.uint8), s_eager.view(torch.uint8))
    finite_rows = torch.ones(130, dtype=torch.bool, device="cuda")
    finite_rows[1] = False
    finite_rows[2] = False
    assert torch.equal(q_triton[finite_rows].view(torch.uint8), q_eager[finite_rows].view(torch.uint8))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
