import dataclasses
from typing import TYPE_CHECKING

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0 import Pi0


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore
    # RTC action conditioning: train with a clean action prefix of random length in
    # [0, rtc_training_max_delay], driven at timestep 0 and excluded from the loss. Required
    # for `RTCMode.TRAINED` inference; `RTCMode.GUIDED` is training-free and needs nothing.
    rtc_training_max_delay: int = 0
    # Parameter-free boundary-aligned historical and RTC prefix.
    rolling_prefix_steps: int = 0
    rolling_staircase_probability: float = 0.25
    # Historical context: full available prefix most often, sometimes partial/empty.
    rolling_history_full_probability: float = 0.70
    rolling_history_empty_probability: float = 0.10

    def __post_init__(self):
        if self.rolling_prefix_steps:
            if not self.pi05 or self.action_horizon != 50 or self.rolling_prefix_steps != 10:
                raise ValueError("rolling RTC requires pi05, H=50, C=10")
            if self.rtc_training_max_delay != self.rolling_prefix_steps:
                raise ValueError("rolling RTC requires rtc_training_max_delay=C=10")
        if not (0 <= self.rolling_staircase_probability <= 1):
            raise ValueError("rolling_staircase_probability must lie in [0,1]")
        if not (0 <= self.rolling_history_full_probability <= 1):
            raise ValueError("rolling_history_full_probability must lie in [0,1]")
        if not (0 <= self.rolling_history_empty_probability <= 1):
            raise ValueError("rolling_history_empty_probability must lie in [0,1]")
        if self.rolling_history_full_probability + self.rolling_history_empty_probability > 1:
            raise ValueError("rolling history probabilities must sum to <= 1")
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)
        if not 0 <= self.rtc_training_max_delay < self.action_horizon:
            raise ValueError(
                f"rtc_training_max_delay must be in [0, action_horizon={self.action_horizon}) so that every "
                f"sample keeps a supervised step, got {self.rtc_training_max_delay}."
            )

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        from openpi.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
                action_history_valid=jax.ShapeDtypeStruct([batch_size, self.action_horizon], jnp.bool_) if self.rolling_prefix_steps else None,
                rolling_delay=jax.ShapeDtypeStruct([batch_size], jnp.float32) if self.rolling_prefix_steps else None,
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)
