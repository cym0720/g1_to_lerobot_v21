import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models import rtc as _rtc
from openpi.models import rolling_instant as _rolling
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


def posemb_sincos_nd(pos: at.Real[at.Array, "*b"], embedding_dim: int, min_period: float, max_period: float):
    """`posemb_sincos` over an arbitrary leading shape, returning [*b, embedding_dim]."""
    flat = posemb_sincos(pos.reshape(-1), embedding_dim, min_period=min_period, max_period=max_period)
    return flat.reshape(*pos.shape, embedding_dim)


class Pi0(_model.BaseModel):
    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        self.rtc_training_max_delay = config.rtc_training_max_delay
        self.rolling_prefix_steps = config.rolling_prefix_steps
        self.rolling_staircase_probability = config.rolling_staircase_probability
        self.rolling_history_full_probability = config.rolling_history_full_probability
        self.rolling_history_empty_probability = config.rolling_history_empty_probability
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        # embed images
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            ar_mask += [False] * image_tokens.shape[1]

        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self,
        obs: _model.Observation,
        noisy_actions: _model.Actions,
        # [b] drives the whole chunk at one timestep; [b, ah] drives each token separately
        # (RTC trained mode pins the prefix at timestep 0).
        timestep: at.Float[at.Array, " b"] | at.Float[at.Array, "b ah"],
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | at.Float[at.Array, "b ah emb"] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            # add a single state token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # image/language inputs do not attend to state or actions
            ar_mask += [True]

        action_tokens = self.action_in_proj(noisy_actions)
        if self.rolling_prefix_steps:
            if obs.rolling_delay is None:
                raise ValueError("rolling RTC needs observation-to-boundary offset")
            # Separate physical offset from noise time; parameter-free, exactly zero at d=0.
            r = (jnp.arange(self.action_horizon)[None, :] - self.rolling_prefix_steps) / self.rolling_prefix_steps
            offset = obs.rolling_delay[:, None] / self.rolling_prefix_steps
            width = self.action_in_proj.out_features
            phase = posemb_sincos_nd(r + offset, width, min_period=0.5, max_period=8.0)
            baseline = posemb_sincos_nd(r, width, min_period=0.5, max_period=8.0)
            action_tokens = action_tokens + (0.1 * (phase - baseline)).astype(action_tokens.dtype)
        # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = posemb_sincos_nd(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        per_token_time = time_emb.ndim == 3
        if self.pi05:
            # time MLP (for adaRMS)
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb  # [b, emb] or [b, ah, emb]; RMSNorm handles both
        else:
            # mix timestep + action information using an MLP (no adaRMS)
            time_tokens = (
                time_emb if per_token_time else einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            )
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        if self.rolling_prefix_steps:
            return self._compute_loss_rolling_instant(rng, observation, actions, train=train)
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001

        rtc_prefix_mask = None
        if self.rtc_training_max_delay > 0:
            # RTC action conditioning: a clean prefix of random length, driven at timestep 0,
            # so the model learns to read a pinned prefix as ground truth. Folded in rather
            # than split off, so disabling this reproduces the original rng stream.
            delays = jax.random.randint(jax.random.fold_in(rng, 1), batch_shape, 0, self.rtc_training_max_delay + 1)
            rtc_prefix_mask = jnp.arange(self.action_horizon) < delays[..., None]  # [*b, ah]
            model_time = jnp.where(rtc_prefix_mask, 0.0, time[..., None])  # [*b, ah]
            time_expanded = model_time[..., None]
        else:
            model_time = time  # [*b]
            time_expanded = time[..., None, None]

        # where model_time is 0 this reduces to x_t = actions, i.e. a clean prefix
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # one big forward pass of prefix + suffix at once
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, model_time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        if rtc_prefix_mask is not None:
            # The prefix is ground truth, so it carries no signal. The trainer reduces with a
            # plain mean over [*b, ah]; rescaling makes that equal a per-sample mean over the
            # supervised steps only.
            valid = ~rtc_prefix_mask
            loss = loss * valid * (self.action_horizon / jnp.maximum(jnp.sum(valid, axis=-1, keepdims=True), 1))
        return loss

    def _compute_loss_rolling_instant(self, rng, observation, actions, *, train=False):
        """Boundary-aligned conditional FM: same H, times, masks as serving."""
        C, H = self.rolling_prefix_steps, self.action_horizon
        if not self.pi05 or H != 50 or C != 10:
            raise ValueError("unsupported rolling RTC geometry")
        if observation.action_history_valid is None or observation.rolling_delay is None:
            raise ValueError("missing rolling RTC training metadata")
        preprocess_rng, noise_rng, time_rng, history_rng = jax.random.split(rng, 4)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)
        B = actions.shape[0]
        valid = jnp.asarray(observation.action_history_valid, dtype=jnp.bool_)
        if valid.shape != (B, H):
            raise ValueError("action_history_valid must have shape [B,H]")
        lengths = _rolling.sample_history_lengths(
            history_rng, batch_size=B, chunk_size=C,
            full_probability=self.rolling_history_full_probability,
            empty_probability=self.rolling_history_empty_probability,
        )
        prefix_valid = _rolling.context_valid(valid[:, :C], observation.rolling_delay, lengths)
        attention_valid = jnp.concatenate([prefix_valid, valid[:, C:]], axis=1)
        time = _rolling.training_times(
            time_rng, batch_size=B, horizon=H, chunk_size=C,
            refinements=4, staircase_probability=self.rolling_staircase_probability,
        )
        noise = jax.random.normal(noise_rng, actions.shape)
        x_t = time[..., None] * noise + (1 - time[..., None]) * actions
        x_t = jnp.where(attention_valid[..., None], x_t, 0.0)
        target_velocity = noise - actions
        vel = self.rolling_velocity(observation, x_t, time, attention_valid)
        # Reuse RTC's fundamental rule: clean/known actions are context, not
        # FM targets. The loss sees valid FUTURE rows only; history contributes
        # through its attention K/V, even when its own loss is exactly zero.
        return _rolling.masked_velocity_mse(vel, target_velocity, valid, time)

    def rolling_velocity(self, obs, z, time, action_valid, *, prefix_cache=None):
        """One native expert evaluation; identical suffix layout in train/serve."""
        suffix, _, _, cond = self.embed_suffix(obs, z, time)
        if prefix_cache is None:
            prefix, prefix_mask, _ = self.embed_prefix(obs)
            pp, ap, pa, aa = _rolling.attention_layout(prefix_mask, action_valid)
            mask = jnp.concatenate([jnp.pad(pa, ((0, 0), (0, 0), (0, self.action_horizon))), aa], axis=1)
            (_, output), _ = self.PaliGemma.llm(
                [prefix, suffix], mask=mask, positions=jnp.concatenate([pp, ap], axis=1),
                adarms_cond=[None, cond],
            )
        else:
            prefix_mask, kv_cache = prefix_cache
            _, ap, _, aa = _rolling.attention_layout(prefix_mask, action_valid)
            (_, output), _ = self.PaliGemma.llm(
                [None, suffix], mask=aa, positions=ap, kv_cache=kv_cache,
                adarms_cond=[None, cond],
            )
        return self.action_out_proj(output[:, -self.action_horizon:])

    def rolling_prefix_cache(self, obs):
        prefix, mask, ar = self.embed_prefix(obs)
        _, cache = self.PaliGemma.llm(
            [prefix, None], mask=make_attn_mask(mask, ar), positions=jnp.cumsum(mask, axis=1) - 1,
        )
        return mask, cache

    def sample_actions_rolling(
        self,
        rng,
        observation,
        *,
        prev_latent=None,
        prefix_valid=None,
        chunk_size=10,
        refinement_steps=4,
    ):
        """Parameter-free Clean Prefix + 4-level Rolling Instant sampler.

        Returns (clean_output[B,10,32], model_latent[B,50,32]). Initial
        request uses 4 expert calls; each warm request uses one expert call.
        """
        H, D, C, K = self.action_horizon, self.action_dim, chunk_size, refinement_steps
        _rolling.RollingInstantConfig(C, K).validate(H)
        if not self.pi05 or self.rolling_prefix_steps != C:
            raise ValueError("rolling sampler requires the pi05 rolling training config")
        obs = _model.preprocess_observation(None, observation, train=False)
        B = obs.state.shape[0]
        if prefix_valid is None:
            prefix_valid = jnp.ones((B, C), dtype=jnp.bool_) if prev_latent is not None else jnp.zeros((B, C), dtype=jnp.bool_)
        if prefix_valid.shape != (B, C):
            raise ValueError("prefix_valid must be [B,C]")
        prefix_cache = self.rolling_prefix_cache(obs)
        action_valid = jnp.concatenate([prefix_valid, jnp.ones((B, H-C), dtype=bool)], axis=1)

        def predict(z, time):
            return self.rolling_velocity(obs, z, time, action_valid, prefix_cache=prefix_cache)

        noise_length = H if prev_latent is None else C
        noise = jax.random.normal(rng, (B, noise_length, D))
        return _rolling.update(
            predict, noise, horizon=H, chunk_size=C, refinements=K,
            prev_latent=prev_latent, prefix_valid=prefix_valid,
        )

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        prev_chunk: at.Float[at.Array, "b ah ad"] | None = None,
        inference_delay: at.Int[at.Array, ""] | int = 0,
        execution_horizon: at.Int[at.Array, ""] | int | None = None,
        rtc_config: _rtc.RTCConfig | None = None,
    ) -> _model.Actions:
        """Sample an action chunk, optionally constrained to agree with the chunk the robot
        is already executing (Real-Time Chunking).

        Args:
            prev_chunk: The chunk currently being executed, already left-aligned to the one
                being sampled (`prev_chunk[k]` and `actions[k]` command the same control
                step) and right-padded with zeros. None disables RTC.
            inference_delay: Leading steps that will already have been executed by the time
                this chunk is installed; they get weight 1, the robot cannot take them back.
            execution_horizon: End of the soft transition region. Defaults to the full horizon.
            rtc_config: Static RTC settings, see `openpi.models.rtc`.
        """
        observation = _model.preprocess_observation(None, observation, train=False)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        use_rtc = rtc_config is not None and prev_chunk is not None
        if use_rtc:
            delay = jnp.clip(jnp.asarray(inference_delay), 0, self.action_horizon)
            horizon = jnp.asarray(self.action_horizon if execution_horizon is None else execution_horizon)
            # [1, ah, 1], broadcasting against x_t
            prefix_weights = _rtc.get_prefix_weights(
                delay, horizon, self.action_horizon, rtc_config.prefix_attention_schedule
            )[None, :, None]
            hard_prefix = (jnp.arange(self.action_horizon) < delay)[None, :, None]

        # first fill KV cache with a forward pass of the prefix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def velocity(x_t, timestep):
            """Flow-matching velocity field at `x_t`. `timestep` is [b] or [b, ah]."""
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, timestep)
            # `suffix_attn_mask` is shape (b, suffix_len, suffix_len) indicating how the suffix tokens can attend to each
            # other
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # `prefix_attn_mask` is shape (b, suffix_len, prefix_len) indicating how the suffix tokens can attend to the
            # prefix tokens
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # `combined_mask` is shape (b, suffix_len, prefix_len + suffix_len) indicating how the suffix tokens (which
            # generate the queries) can attend to the full prefix + suffix sequence (which generates the keys and values)
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            # `positions` is shape (b, suffix_len) indicating the positions of the suffix tokens
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            return self.action_out_proj(suffix_out[:, -self.action_horizon :])

        def step(carry):
            x_t, time = carry
            timestep = jnp.broadcast_to(time, (batch_size,))

            if use_rtc and rtc_config.mode is _rtc.RTCMode.TRAINED:
                if rtc_config.trained_prefix_noise:
                    # Re-noise to the current timestep, putting each token back on the
                    # training marginal so an unretrained checkpoint stays in distribution.
                    pinned = time * noise + (1.0 - time) * prev_chunk
                else:
                    # Insert clean and say so, by driving those tokens at timestep 0.
                    pinned = prev_chunk
                    timestep = jnp.where(
                        hard_prefix[..., 0], 0.0, jnp.broadcast_to(time, (batch_size, self.action_horizon))
                    )
                x_t = jnp.where(hard_prefix, pinned, x_t)

            if use_rtc and rtc_config.mode is _rtc.RTCMode.GUIDED:

                def clean_pred(x):
                    # x - t * v is the one-step extrapolation to the clean sample: with
                    # x_t = t * noise + (1 - t) * a and v_t ~= noise - a it recovers a.
                    v_t = velocity(x, timestep)
                    return x - time * v_t, v_t

                x1_t, vjp_fn, v_t = jax.vjp(clean_pred, x_t, has_aux=True)
                (correction,) = vjp_fn((prev_chunk - x1_t) * prefix_weights)
                # dt is negative, so subtracting moves x_t *towards* the previous chunk.
                v_t = v_t - _rtc.guidance_weight(time, rtc_config.max_guidance_weight) * correction
            else:
                v_t = velocity(x_t, timestep)

            return x_t + dt * v_t, time + dt

        def cond(carry):
            x_t, time = carry
            # robust to floating-point error
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))

        if use_rtc and rtc_config.mode is _rtc.RTCMode.TRAINED:
            # `step` pins at the top of each iteration, covering all but the last one.
            x_0 = jnp.where(hard_prefix, prev_chunk, x_0)
        return x_0
