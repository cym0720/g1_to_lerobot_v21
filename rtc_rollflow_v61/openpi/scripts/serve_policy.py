import dataclasses
import enum
import logging
import socket

import tyro

from openpi.models import rtc as _rtc
from openpi.models import rolling_instant as _rolling
from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"
    TELEAVATAR = "teleavatar"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class RTCArgs:
    """Real-Time Chunking: lets the robot keep executing while the policy is queried.

    Needs an RTC-aware client (`openpi_client.rtc.RTCActionBroker`); an ordinary client just
    gets unconstrained chunks. See docs/real_time_chunking.md.
    """

    enabled: bool = False
    # "guided": training-free, works with any checkpoint, ~1.5x inference cost.
    # "trained": hard prefix pinning, free, needs Pi0Config(rtc_training_max_delay > 0).
    mode: _rtc.RTCMode = _rtc.RTCMode.GUIDED
    # Shape of the weight decay between inference_delay and execution_horizon.
    prefix_attention_schedule: _rtc.PrefixAttentionSchedule = _rtc.PrefixAttentionSchedule.EXP
    # Upper clip on the guidance weight ("guided" only).
    max_guidance_weight: float = 10.0
    # "trained" only: re-noise the prefix so an unretrained checkpoint stays in distribution.
    trained_prefix_noise: bool = False

    def create(self) -> _rtc.RTCConfig | None:
        if not self.enabled:
            return None
        return _rtc.RTCConfig(
            mode=self.mode,
            prefix_attention_schedule=self.prefix_attention_schedule,
            max_guidance_weight=self.max_guidance_weight,
            trained_prefix_noise=self.trained_prefix_noise,
        )


@dataclasses.dataclass
class RollingArgs:
    enabled: bool = False
    chunk_size: int = 10
    refinements: int = 4

    def create(self):
        return _rolling.RollingInstantConfig(self.chunk_size, self.refinements) if self.enabled else None


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)

    # Real-Time Chunking settings.
    rtc: RTCArgs = dataclasses.field(default_factory=RTCArgs)
    rolling: RollingArgs = dataclasses.field(default_factory=RollingArgs)


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def create_default_policy(
    env: EnvMode, *, default_prompt: str | None = None, rtc_config: _rtc.RTCConfig | None = None
) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config),
            checkpoint.dir,
            default_prompt=default_prompt,
            rtc_config=rtc_config,
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    rtc_config = args.rtc.create()
    rolling_config = args.rolling.create()
    match args.policy:
        case Checkpoint():
            return _policy_config.create_trained_policy(
                _config.get_config(args.policy.config),
                args.policy.dir,
                default_prompt=args.default_prompt,
                rtc_config=rtc_config,
                rolling_config=rolling_config,
            )
        case Default():
            if rolling_config is not None:
                raise ValueError("Rolling requires policy:checkpoint with a rolling training config")
            return create_default_policy(args.env, default_prompt=args.default_prompt, rtc_config=rtc_config)


def main(args: Args) -> None:
    policy = create_policy(args)
    policy_metadata = policy.metadata
    if policy_metadata.get("rolling_rtc") is not None:
        logging.info("Rolling cold/warm prewarm ms: %s", policy.prewarm_rolling())

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
