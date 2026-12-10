"""CPU unit tests for MXFP8 frozen-base linear quantization, zero-I/O eval & PEFT save, lossless restore/merge, and
RNG preservation."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from peft.utils import get_peft_model_state_dict
from safetensors.torch import save_file

import halo.kernels.mxfp8_frozen_linear as mxfp8_mod
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env
from halo.kernels.lora_linear import fused_lora_linear
from halo.kernels.mxfp8_frozen_linear import (
    E4M3_MAX,
    E8M0_BIAS,
    E8M0_NAN,
    MXFP8_ATTN_PROJECTIONS,
    MXFP8_MLP_PROJECTIONS,
    Mxfp8FrozenLinear,
    SafetensorsWeightRef,
    apply_mxfp8_frozen_linear,
    apply_mxfp8_projection_set,
    build_safetensors_weight_map,
    dequantize_mxfp8_blocked,
    find_safetensors_weight_ref,
    from_blocked_scales,
    has_active_peft_lora,
    is_mxfp8_frozen_base_enabled,
    quantize_mxfp8_blocked,
    quantize_mxfp8_blocked_eager,
    restore_mxfp8_frozen_linears,
    supports_mxfp8_device,
    to_blocked_scales,
)
from tests.common.repo import probe_findings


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
    assert int(unblocked[0, 0]) != E8M0_NAN
    assert int(unblocked[0, 1]) != E8M0_NAN
    dq = dequantize_mxfp8_blocked(q, scales, out_dtype=torch.float32)
    assert torch.equal(dq[0], torch.zeros(64))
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
        # Standalone state_dict() returns BIT-EXACT original BF16 (0.0 error).
        sd = m.state_dict()
        assert list(sd.keys()) == ["weight"]
        assert torch.equal(sd["weight"], ref_w)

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


def test_eval_and_peft_adapter_save_trigger_zero_disk_reads(tmp_path, monkeypatch) -> None:
    torch.manual_seed(5)
    parent = nn.Module()
    parent.proj = _StubLoraLinear(128, 96, rank=8, dropout_p=0.05)
    ref_w = parent.proj.base_layer.weight.detach().clone()
    shard = tmp_path / "model.safetensors"
    save_file({"proj.weight": ref_w}, str(shard))
    ref = SafetensorsWeightRef(path=str(shard), key="proj.weight")

    assert apply_mxfp8_frozen_linear(parent, "proj", quantize_forward=True, min_dim=64, weight_ref=ref) is True
    assert isinstance(parent.proj.base_layer, Mxfp8FrozenLinear)

    opens = 0
    real_safe_open = mxfp8_mod.safe_open

    def counting_safe_open(*args, **kwargs):
        nonlocal opens
        opens += 1
        return real_safe_open(*args, **kwargs)

    monkeypatch.setattr(mxfp8_mod, "safe_open", counting_safe_open)

    # 1. eval() runs in-HBM MXFP8 with ZERO disk reads across multiple forwards.
    parent.eval()
    x = torch.randn(2, 8, 128, dtype=torch.bfloat16)
    with torch.no_grad():
        for _ in range(5):
            y_eval = fused_lora_linear(parent.proj, x)
            assert y_eval.shape == (2, 8, 96) and torch.isfinite(y_eval).all()
    assert opens == 0

    # 2. PEFT save_pretrained() / get_peft_model_state_dict triggers ZERO safetensors reads, while a bare
    #    full state_dict() fails loudly until restore_mxfp8_frozen_linears() is called.
    def get_peft_model_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
        return {k: v for k, v in model.state_dict().items() if "lora_" in k}

    adapter_sd = get_peft_model_state_dict(parent)
    assert opens == 0
    assert "proj.lora_A.default.weight" in adapter_sd
    assert "proj.lora_B.default.weight" in adapter_sd

    with pytest.raises(RuntimeError, match="restore_mxfp8_frozen_linears"):
        parent.state_dict()
    assert opens == 0

    # 3. Explicit restore_mxfp8_frozen_linears() restores lossless BF16 for exact BF16 eval and full export.
    assert restore_mxfp8_frozen_linears(parent) == 1
    assert opens == 1
    assert torch.equal(parent.state_dict()["proj.base_layer.weight"], ref_w)
    with torch.no_grad():
        assert torch.equal(parent.proj.base_layer(x), F.linear(x, ref_w))
        expected = F.linear(x, ref_w) + parent.proj.scaling["default"] * (
            parent.proj.lora_B["default"](parent.proj.lora_A["default"](x))
        )
        torch.testing.assert_close(fused_lora_linear(parent.proj, x), expected, atol=2e-2, rtol=2e-2)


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


def test_mismatched_safetensors_ref_is_rejected(tmp_path) -> None:
    torch.manual_seed(6)
    lin = nn.Linear(128, 96, bias=False, dtype=torch.bfloat16)
    lin.weight.requires_grad_(False)
    # Wrong interior value (catches partial-row checks)
    bad_w = lin.weight.detach().clone()
    bad_w[17, 42] += 1.0
    shard = tmp_path / "bad_val.safetensors"
    save_file({"proj.weight": bad_w}, str(shard))
    with pytest.raises(ValueError, match="does not match"):
        Mxfp8FrozenLinear.from_linear(
            lin, quantize_forward=True, weight_ref=SafetensorsWeightRef(str(shard), "proj.weight")
        )
    # Wrong dtype
    shard_dt = tmp_path / "bad_dtype.safetensors"
    save_file({"proj.weight": lin.weight.detach().float()}, str(shard_dt))
    with pytest.raises(ValueError, match="does not match"):
        Mxfp8FrozenLinear.from_linear(
            lin, quantize_forward=True, weight_ref=SafetensorsWeightRef(str(shard_dt), "proj.weight")
        )
    # Wrong shape
    shard_sh = tmp_path / "bad_shape.safetensors"
    save_file({"proj.weight": torch.zeros((64, 128), dtype=torch.bfloat16)}, str(shard_sh))
    with pytest.raises(ValueError, match="does not match"):
        Mxfp8FrozenLinear.from_linear(
            lin, quantize_forward=True, weight_ref=SafetensorsWeightRef(str(shard_sh), "proj.weight")
        )


def test_conversion_preserves_rng_state_and_env_flags(monkeypatch) -> None:
    torch.manual_seed(42)
    lin = nn.Linear(128, 96, bias=False, dtype=torch.bfloat16)
    lin.weight.requires_grad_(False)
    rng_before = torch.random.get_rng_state()
    _ = Mxfp8FrozenLinear.from_linear(lin, quantize_forward=True)
    rng_after = torch.random.get_rng_state()
    assert torch.equal(rng_before, rng_after)

    monkeypatch.setenv("HALO_MXFP8_FROZEN_BASE", "0")
    assert is_mxfp8_frozen_base_enabled() is False
    monkeypatch.setenv("HALO_MXFP8_FROZEN_BASE", "1")
    assert is_mxfp8_frozen_base_enabled() is True

    monkeypatch.delenv("FA_CLC", raising=False)
    ensure_fa4_kernel_cache_env()
    assert os.environ.get("FA_CLC") == "1"
    monkeypatch.setenv("FA_CLC", "0")
    ensure_fa4_kernel_cache_env()
    assert os.environ.get("FA_CLC") == "0"


def test_apply_mxfp8_respects_min_dim_and_trainable_guard() -> None:
    parent = nn.Module()
    parent.small = _StubLoraLinear(128, 64, rank=8)
    assert apply_mxfp8_frozen_linear(parent, "small", quantize_forward=True, min_dim=128) is False
    assert isinstance(parent.small.base_layer, nn.Linear)

    parent.trainable = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
    parent.trainable.weight.requires_grad_(True)
    assert apply_mxfp8_frozen_linear(parent, "trainable", quantize_forward=True, min_dim=64) is False


def test_unwrapped_peft_base_linear_triggers_zero_disk_reads_on_save(tmp_path, monkeypatch) -> None:
    torch.manual_seed(7)
    peft_root = nn.Module()
    peft_root.base_model = nn.Module()
    peft_root.base_model.model = nn.Module()
    peft_root.base_model.model.gate_proj = nn.Linear(128, 96, bias=False, dtype=torch.bfloat16)
    peft_root.base_model.model.gate_proj.weight.requires_grad_(False)
    ref_w = peft_root.base_model.model.gate_proj.weight.detach().clone()

    shard = tmp_path / "model.safetensors"
    save_file({"gate_proj.weight": ref_w}, str(shard))
    ref = SafetensorsWeightRef(path=str(shard), key="gate_proj.weight")

    assert (
        apply_mxfp8_frozen_linear(
            peft_root.base_model.model, "gate_proj", quantize_forward=True, min_dim=64, weight_ref=ref
        )
        is True
    )
    assert isinstance(peft_root.base_model.model.gate_proj, Mxfp8FrozenLinear)

    opens = 0
    real_safe_open = mxfp8_mod.safe_open

    def counting_safe_open(*args, **kwargs):
        nonlocal opens
        opens += 1
        return real_safe_open(*args, **kwargs)

    monkeypatch.setattr(mxfp8_mod, "safe_open", counting_safe_open)

    def get_peft_model_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
        return {k: v for k, v in model.state_dict().items() if "lora_" in k}

    adapter_sd = get_peft_model_state_dict(peft_root)
    assert opens == 0
    assert "base_model.model.gate_proj.weight" not in adapter_sd

    with pytest.raises(RuntimeError, match="restore_mxfp8_frozen_linears"):
        peft_root.state_dict()
    assert opens == 0

    assert restore_mxfp8_frozen_linears(peft_root) == 1
    assert opens == 1
    assert torch.equal(peft_root.state_dict()["base_model.model.gate_proj.weight"], ref_w)


def test_fused_mxfp8_lora_backward_matches_bf16_reference() -> None:
    for dropout_p in (0.0, 0.05):
        for quantize_forward in (True, False):
            torch.manual_seed(11)
            ref_mod = _StubLoraLinear(128, 96, rank=8, dropout_p=dropout_p)
            mxfp8_parent = nn.Module()
            mxfp8_parent.proj = _StubLoraLinear(128, 96, rank=8, dropout_p=dropout_p)
            mxfp8_parent.proj.load_state_dict(ref_mod.state_dict())
            assert (
                apply_mxfp8_frozen_linear(mxfp8_parent, "proj", quantize_forward=quantize_forward, min_dim=64) is True
            )

            x_ref = torch.randn(2, 16, 128, dtype=torch.bfloat16, requires_grad=True)
            x_mx = x_ref.detach().clone().requires_grad_(True)
            g_out = torch.randn(2, 16, 96, dtype=torch.bfloat16)

            torch.manual_seed(99)
            y_ref = fused_lora_linear(ref_mod, x_ref)
            y_ref.backward(g_out)

            torch.manual_seed(99)
            y_mx = fused_lora_linear(mxfp8_parent.proj, x_mx)
            y_mx.backward(g_out)

            for name, got, want in (
                ("d_x", x_mx.grad, x_ref.grad),
                ("d_A", mxfp8_parent.proj.lora_A["default"].weight.grad, ref_mod.lora_A["default"].weight.grad),
                ("d_B", mxfp8_parent.proj.lora_B["default"].weight.grad, ref_mod.lora_B["default"].weight.grad),
            ):
                cos = float(F.cosine_similarity(got.flatten().float(), want.flatten().float(), dim=0))
                rel = float((got.float() - want.float()).norm() / want.float().norm().clamp_min(1e-12))
                assert cos > 0.99, f"{name} cosine too low: {cos}"
                assert rel < 0.08, f"{name} rel error too high: {rel}"


def test_tier_b_minus_kv_projection_selection() -> None:
    torch.manual_seed(13)
    mlp = nn.Module()
    for attr in ("gate_proj", "up_proj", "down_proj"):
        setattr(mlp, attr, _StubLoraLinear(128, 128, rank=8))
    attn = nn.Module()
    # Give every attention projection the same 128x128 shape so k_proj/v_proj stay BF16 purely via
    # MXFP8_ATTN_PROJECTIONS rather than min_dim filtering.
    for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
        setattr(attn, attr, _StubLoraLinear(128, 128, rank=8))
    attn.gate_proj = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
    attn.gate_proj.weight.requires_grad_(False)

    mlp_fwd, mlp_dgrad = apply_mxfp8_projection_set(mlp, MXFP8_MLP_PROJECTIONS, quantize_forward=True, min_dim=128)
    attn_fwd, attn_dgrad = apply_mxfp8_projection_set(attn, MXFP8_ATTN_PROJECTIONS, quantize_forward=True, min_dim=128)
    assert (mlp_fwd, mlp_dgrad) == (3, 0)
    assert (attn_fwd, attn_dgrad) == (3, 0)

    for attr in MXFP8_MLP_PROJECTIONS:
        base = getattr(mlp, attr).base_layer
        assert isinstance(base, Mxfp8FrozenLinear) and base.quantize_forward is True
    assert isinstance(attn.q_proj.base_layer, Mxfp8FrozenLinear) and attn.q_proj.base_layer.quantize_forward is True
    assert isinstance(attn.o_proj.base_layer, Mxfp8FrozenLinear) and attn.o_proj.base_layer.quantize_forward is True
    assert isinstance(attn.gate_proj, Mxfp8FrozenLinear) and attn.gate_proj.quantize_forward is True
    assert type(attn.k_proj.base_layer) is nn.Linear
    assert type(attn.v_proj.base_layer) is nn.Linear


def test_has_active_peft_lora_gates_frozen_non_lora_models() -> None:
    ref_model = nn.Sequential(nn.Linear(128, 128, bias=False, dtype=torch.bfloat16))
    for p in ref_model.parameters():
        p.requires_grad_(False)
    assert has_active_peft_lora(ref_model) is False

    lora_model = _StubLoraLinear(128, 128, rank=8)
    assert has_active_peft_lora(lora_model) is True

    lora_model.disable_adapters = True
    assert has_active_peft_lora(lora_model) is False
    lora_model.disable_adapters = False

    lora_model.merged = True
    assert has_active_peft_lora(lora_model) is False
    lora_model.merged = False

    for p in lora_model.parameters():
        p.requires_grad_(False)
    assert has_active_peft_lora(lora_model) is False


def test_real_peft_adapter_save_skips_disk_backed_base_at_any_nesting_depth(tmp_path, monkeypatch) -> None:
    torch.manual_seed(6)
    root = nn.Module()
    node = root
    for _ in range(24):  # deeper than any fixed frame budget the state_dict recursion could fit in
        node.inner = nn.Module()
        node = node.inner
    node.proj = nn.Linear(128, 96, bias=False, dtype=torch.bfloat16)
    ref_w = node.proj.weight.detach().clone()
    model = get_peft_model(root, LoraConfig(r=8, lora_alpha=16, target_modules=["proj"]))
    lora_layer = model.get_submodule("base_model.model" + ".inner" * 24 + ".proj")
    shard = tmp_path / "model.safetensors"
    save_file({"proj.weight": ref_w}, str(shard))
    ref = SafetensorsWeightRef(path=str(shard), key="proj.weight")
    parent = model.get_submodule("base_model.model" + ".inner" * 24)

    opens = 0
    real_safe_open = mxfp8_mod.safe_open

    def counting_safe_open(*args, **kwargs):
        nonlocal opens
        opens += 1
        return real_safe_open(*args, **kwargs)

    monkeypatch.setattr(mxfp8_mod, "safe_open", counting_safe_open)
    assert apply_mxfp8_frozen_linear(parent, "proj", quantize_forward=True, min_dim=64, weight_ref=ref) is True
    assert isinstance(lora_layer.base_layer, Mxfp8FrozenLinear) and lora_layer.base_layer.quantize_forward
    assert opens == 1  # the shard is verified once per conversion

    opens = 0
    adapter_sd = get_peft_model_state_dict(model)
    assert opens == 0
    assert sorted(k.rsplit(".", 2)[-2] for k in adapter_sd) == ["lora_A", "lora_B"]
    with pytest.raises(RuntimeError, match="restore_mxfp8_frozen_linears"):
        model.state_dict()


@pytest.mark.parametrize("rows,k", [(130, 160), (300, 6656), (129, 19968)])
def test_quantize_mxfp8_triton_matches_eager_on_blackwell(rows: int, k: int) -> None:
    """The compiled kernel at its launch configuration, on ragged row tiles, a partial last scale atom
    (``k_blocks % 4 != 0``) and the production widths, codes and scales bit for bit with the eager form."""
    if not torch.cuda.is_available() or not supports_mxfp8_device(torch.device("cuda")):
        pytest.skip("Triton MXFP8 parity requires Blackwell CUDA (SM >= 10.0)")
    torch.manual_seed(4)
    x = (torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) * 10.0).contiguous()
    x[0, :32] = 0.0
    x[1, 0] = float("inf")
    x[2, 33] = float("nan")
    x[3, 64:96] *= 1e-30
    x[4, -32:] *= 1e4
    q_triton, s_triton = quantize_mxfp8_blocked(x)
    q_eager, s_eager = quantize_mxfp8_blocked_eager(x)
    assert torch.equal(s_triton.view(torch.uint8), s_eager.view(torch.uint8))
    finite_rows = torch.ones(rows, dtype=torch.bool, device="cuda")
    finite_rows[1] = False
    finite_rows[2] = False
    assert torch.equal(q_triton[finite_rows].view(torch.uint8), q_eager[finite_rows].view(torch.uint8))


_INTERPRETED_MARKER = "MXFP8_QUANTIZE_MISMATCHES:"
_INTERPRETED_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.mxfp8_quantize_kernel_reference import interpreted_mxfp8_quantize_findings
print({_INTERPRETED_MARKER!r} + "|".join(interpreted_mxfp8_quantize_findings()))
"""


def test_the_quantize_kernel_matches_the_eager_form_under_the_interpreter() -> None:
    """In a fresh process: blocked scales bit for bit with the eager quantizer, padding of partial row tiles and scale
    atoms included; finite rows' codes bit for bit with the interpreter's own e4m3 conversion; one launch key for every
    shape."""
    assert probe_findings(_INTERPRETED_PROBE, _INTERPRETED_MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
