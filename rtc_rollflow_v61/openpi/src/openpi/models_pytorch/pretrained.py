"""Audit JAX->Torch mapping before the converted file can hide missing weights."""
import torch

# HF allocates an extra action-expert vocabulary head; OpenPI uses .model only.
# JAX action expert has no corresponding output vocabulary projection.
UNUSED_EXPERT_HEAD = 'paligemma_with_expert.gemma_expert.lm_head.weight'


def load_converted(model, mapped):
    expected = model.state_dict()
    extra = set(mapped)-set(expected)
    if extra:
        raise ValueError(f'unmapped source keys: {sorted(extra)}')
    for key, value in mapped.items():
        if value.shape != expected[key].shape:
            raise ValueError(f'shape mismatch: {key}: {value.shape} != {expected[key].shape}')
    # Account for native tied parameters without inventing weights. Parameter
    # identity, not equal shapes, is the authority for tying.
    aliases = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(param), []).append(name)
    weights = dict(mapped)
    inherited_aliases = []
    for names in aliases.values():
        provided = [n for n in names if n in weights]
        if provided:
            src = weights[provided[0]]
            if any(not torch.equal(src,weights[n]) for n in provided[1:]):
                raise ValueError(f'conflicting tied weights {provided}')
            for n in names:
                if n in expected and n not in weights:
                    weights[n] = src
                    inherited_aliases.append(n)
    missing = set(expected)-set(weights)
    forbidden = missing-{UNUSED_EXPERT_HEAD}
    if forbidden:
        raise ValueError(f'missing converted weights: {sorted(forbidden)}')
    # This tensor has no source in JAX and is unused in action inference.
    # Deterministic zero instead of an unreported random initialization.
    if UNUSED_EXPERT_HEAD in missing:
        weights[UNUSED_EXPERT_HEAD] = torch.zeros_like(expected[UNUSED_EXPERT_HEAD])
    model.load_state_dict(weights, strict=True)
    return {'mapped_keys':len(mapped), 'tied_aliases':sorted(inherited_aliases),
            'host_only_unused_keys':sorted(missing), 'unmapped_active_keys':[],
            'active_key_coverage':1.0}


def checkpoint_metadata(config, assets, data_config):
    """Torch-specific contract; leave the V5 wire/JAX contract unchanged."""
    import hashlib
    from pathlib import Path
    stats = Path(assets)/data_config.asset_id/'norm_stats.json'
    return {'schema':'rolling_torch_v6', 'precision':config.pytorch_training_precision,
            'paligemma_variant':config.model.paligemma_variant,
            'action_expert_variant':config.model.action_expert_variant,
            'action_dim':config.model.action_dim,
            'norm_stats_sha256':hashlib.sha256(stats.read_bytes()).hexdigest()}


def validate_torch_checkpoint(config, assets, data_config):
    import json
    from pathlib import Path
    file = Path(assets)/'rolling_torch_contract.json'
    if not file.exists() or json.loads(file.read_text()) != checkpoint_metadata(config,assets,data_config):
        raise ValueError('Torch rolling checkpoint precision/model/normalization contract mismatch')
