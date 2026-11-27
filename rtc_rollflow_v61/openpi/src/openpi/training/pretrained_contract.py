"""Pretrained parameter coverage: reject silent missing/extra/reshaped weights."""
import math

LORA_LEAVES = frozenset(("lora_a", "lora_b", "gating_einsum_lora_a", "gating_einsum_lora_b", "linear_lora_a", "linear_lora_b"))


def audit_flat_parameters(expected, loaded, *, allow_lora=False):
    """Flat slash-separated keys; values may be arrays or abstract shapes."""
    missing = expected.keys() - loaded.keys()
    extra = loaded.keys() - expected.keys()
    # Match only the LoRA leaves introduced by OpenPI; no generic partial load.
    new_lora = {k for k in missing if allow_lora and k.split("/")[-1] in LORA_LEAVES}
    missing -= new_lora
    mismatched = {k: (tuple(expected[k].shape), tuple(loaded[k].shape))
                  for k in expected.keys() & loaded.keys() if expected[k].shape != loaded[k].shape}
    if missing or extra or mismatched:
        raise ValueError(f"Pretrained parameter mismatch: missing={sorted(missing)}, "
                         f"extra={sorted(extra)}, shapes={mismatched}")
    inherited = expected.keys() - new_lora
    total = sum(math.prod(expected[k].shape) for k in expected)
    loaded_count = sum(math.prod(expected[k].shape) for k in inherited)
    return {"inherited_leaves": len(inherited), "expected_leaves": len(expected),
            "inherited_elements": loaded_count, "expected_elements": total,
            "new_lora_leaves": sorted(new_lora),
            "missing_native_leaves": 0,
            "inherited_fraction": loaded_count / total if total else 1.0}
