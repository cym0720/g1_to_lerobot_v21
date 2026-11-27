#!/usr/bin/env python3
"""Offline PI05 transfer gate. No robot connection or training side effects.

Default: compare native and rolling abstract parameter trees (no weight download).
--load: download/read official params, verify every leaf via actual training loader.
--forward: load model and compare full and KV-cached velocity at identical input.
"""
import argparse
import dataclasses
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='pi05_teleavatar_v2_rolling_rtc')
    parser.add_argument('--params', help='Override official checkpoint params directory, not checkpoint root')
    parser.add_argument('--load', action='store_true')
    parser.add_argument('--forward', action='store_true')
    parser.add_argument('--atol', type=float, default=.03)
    parser.add_argument('--rtol', type=float, default=.03)
    args = parser.parse_args()
    if args.params and not (args.load or args.forward):
        parser.error('--params requires --load or --forward')

    from flax import nnx, traverse_util
    import jax
    import jax.numpy as jnp
    import numpy as np
    from openpi.models import model as model_lib
    from openpi.models import rolling_instant as rolling
    from openpi.training import config, weight_loaders
    from openpi.training.pretrained_contract import audit_flat_parameters

    cfg = config.get_config(args.config)
    if not isinstance(cfg.weight_loader, weight_loaders.StrictCheckpointWeightLoader):
        raise ValueError('Use a rolling RTC recipe with strict pretrained initialization')
    rng = jax.random.key(0)
    flat = lambda x: traverse_util.flatten_dict(x, sep='/')

    def abstract(model_cfg):
        return nnx.state(nnx.eval_shape(model_cfg.create, rng)).to_pure_dict()

    # Compare two native horizons against the same modified recipe. No changes to
    # widths, action dimensions or LoRA selection between these configurations.
    native50 = dataclasses.replace(cfg.model, rolling_prefix_steps=0, rtc_training_max_delay=0)
    native30 = dataclasses.replace(native50, action_horizon=30)
    native = abstract(native50)
    expected = abstract(cfg.model)
    audit_flat_parameters(flat(native), flat(abstract(native30)))
    native_flat, expected_flat = flat(native), flat(expected)
    layout = audit_flat_parameters(expected_flat, native_flat)
    assert all(x.dtype == native_flat[k].dtype for k, x in expected_flat.items())
    report = {'config': args.config, 'native_30_50_and_rolling_shapes': 'PASS',
              'same_architecture': layout, 'actual_checkpoint_load': 'NOT RUN'}
    if cfg.weight_loader.allow_lora:
        standard = dataclasses.replace(native50, paligemma_variant='gemma_2b', action_expert_variant='gemma_300m')
        report['lora_vs_native_base'] = audit_flat_parameters(expected_flat, flat(abstract(standard)), allow_lora=True)
    if args.load or args.forward:
        loader = dataclasses.replace(cfg.weight_loader, params_path=args.params or cfg.weight_loader.params_path)
        params = loader.load(expected)
        loaded = {k: v for k, v in flat(params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
        report['checkpoint_path'] = loader.params_path
        report['actual_checkpoint_load'] = audit_flat_parameters(flat(expected), loaded, allow_lora=loader.allow_lora)
        report['native_pretrained_leaves_missing'] = 0
        if args.forward:
            # Initialize only allowed LoRA leaves, following the normal training merge.
            if loader.allow_lora:
                model = cfg.model.create(rng)
                graph, state = nnx.split(model)
                state.replace_by_pure_dict(traverse_util.unflatten_dict(loaded, sep='/'))
                model = nnx.merge(graph, state)
            else:
                model = cfg.model.load(params, remove_extra_params=False)
            model.eval()
            cases = []
            for delay, n_history in ((0, 0), (4, 3), (10, 0)):
                valid = jnp.arange(50)[None, :] >= (10-delay-n_history)
                obs = cfg.model.fake_obs(1).replace(rolling_delay=jnp.array([delay], dtype=jnp.float32),
                                                    action_history_valid=valid)
                # Fake image masks/prompts are valid only for numerical path tests.
                obs = obs.replace(image_masks={k:jnp.ones((1,), bool) for k in obs.images},
                                  tokenized_prompt_mask=jnp.ones_like(obs.tokenized_prompt_mask, dtype=bool))
                obs = model_lib.preprocess_observation(None, obs, train=False)
                time = rolling.schedule()[0][None,:]
                z = jax.random.normal(jax.random.fold_in(rng, delay), (1,50,32))
                z = jnp.where(valid[...,None], z, 0.)
                full = np.asarray(model.rolling_velocity(obs, z, time, valid))[:,10:]
                cache = model.rolling_prefix_cache(obs)
                cached = np.asarray(model.rolling_velocity(obs,z,time,valid,prefix_cache=cache))[:,10:]
                if not np.isfinite(full).all() or not np.isfinite(cached).all():
                    raise FloatingPointError('nonfinite expert output')
                np.testing.assert_allclose(full, cached, atol=args.atol, rtol=args.rtol)
                cases.append({'delay':delay, 'history':n_history, 'max_abs_error':float(np.abs(full-cached).max())})
            report['native_joint_vs_cached_forward'] = cases
            # Native scalar vs equal per-token conditioning, all slots valid.
            # This is a numerical check of RTC conditioning, not equality of
            # the original FM objective and the conditional rolling objective.
            valid = jnp.ones((1,50),dtype=bool)
            obs = obs.replace(rolling_delay=jnp.zeros((1,),dtype=jnp.float32), action_history_valid=valid)
            time = jnp.array([.6],dtype=jnp.float32)
            scalar = np.asarray(model.rolling_velocity(obs,z,time,valid))
            token = np.asarray(model.rolling_velocity(obs,z,jnp.broadcast_to(time[:,None],(1,50)),valid))
            np.testing.assert_allclose(scalar,token,atol=args.atol,rtol=args.rtol)
            report['scalar_vs_token_time_max_abs_error'] = float(np.max(np.abs(scalar-token)))
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
