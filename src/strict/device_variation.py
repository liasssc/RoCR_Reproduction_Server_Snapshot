import torch


# ============================================================
# Device Variation Config
# ============================================================

DEVICE_CONFIGS = {
    # First strict reproduction setting.
    # The sigma here is interpreted as relative NVM-level variation,
    # not direct embedding-space Gaussian noise.
    "default_cim": {
        "precision": "int8",
        "sigma": 0.1
    }
}


# ============================================================
# Fake Quantization with STE
# ============================================================

def fake_quantize_int8_ste(x: torch.Tensor) -> torch.Tensor:
    """
    Fake int8 quantization with STE.

    Forward:
        float x -> int8-like rounded value -> float

    Backward:
        straight-through estimator
    """

    scale = x.detach().abs().amax(
        dim=1,
        keepdim=True
    ).clamp(min=1e-6)

    x_norm = x / scale

    x_norm = torch.clamp(
        x_norm,
        min=-1.0,
        max=1.0
    )

    q = torch.round(
        x_norm * 127.0
    )

    x_quant = q / 127.0 * scale

    return x + (x_quant - x).detach()


# ============================================================
# NVM-level Device Variation
# ============================================================

def inject_nvm_level_variation_int8(
    x: torch.Tensor,
    sigma: float
) -> torch.Tensor:
    """
    Simulate device variation on quantized NVM levels.

    Important:
    This does NOT add sigma directly to embedding values.

    Instead:
        1. Normalize each embedding vector to [-1, 1]
        2. Map to int8 levels [-127, 127]
        3. Add relative level variation
        4. Dequantize back to float

    sigma represents relative variation of stored conductance / level.
    """

    scale = x.detach().abs().amax(
        dim=1,
        keepdim=True
    ).clamp(min=1e-6)

    x_norm = x / scale

    x_norm = torch.clamp(
        x_norm,
        min=-1.0,
        max=1.0
    )

    q = torch.round(
        x_norm * 127.0
    )

    # Relative variation on the stored level.
    # Larger magnitude levels have larger absolute variation.
    level_noise = torch.randn_like(q) * sigma * q.abs()

    q_noisy = q + level_noise

    q_noisy = torch.clamp(
        q_noisy,
        min=-127.0,
        max=127.0
    )

    x_noisy = q_noisy / 127.0 * scale

    return x + (x_noisy - x).detach()


# ============================================================
# Unified CiM Constraint
# ============================================================

def apply_cim_constraint(
    x: torch.Tensor,
    precision: str,
    sigma: float,
    add_noise: bool = True
) -> torch.Tensor:
    """
    Apply CiM precision and device variation.

    Training:
        uses STE so gradients can pass.

    Evaluation:
        same function can be used under torch.no_grad().
    """

    if precision != "int8":
        raise ValueError(
            f"Unsupported precision: {precision}"
        )

    if add_noise:
        return inject_nvm_level_variation_int8(
            x,
            sigma=sigma
        )

    return fake_quantize_int8_ste(x)


# ============================================================
# Backward-compatible alias
# ============================================================

def inject_gaussian_noise(
    x: torch.Tensor,
    sigma: float
) -> torch.Tensor:
    """
    Deprecated compatibility wrapper.

    Kept only so old scripts do not crash.
    Now this calls NVM-level variation instead of direct embedding noise.
    """

    return inject_nvm_level_variation_int8(
        x,
        sigma=sigma
    )