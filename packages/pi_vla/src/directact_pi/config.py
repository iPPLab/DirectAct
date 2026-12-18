"""One configuration interface for all four action objectives."""

import dataclasses
from flax import nnx
import jax
import jax.numpy as jnp
from openpi.models import pi0_config
from openpi.shared import array_typing as at


@dataclasses.dataclass(frozen=True)
class Config(pi0_config.Pi0Config):
    pi05: bool = True
    action_dim: int = 7
    action_horizon: int = 10
    discrete_state_input: bool = False
    method: str = "flow_matching"
    loss_kind: str = "huber"
    meanflow_time_encoding_scale: float = 1e-3
    meanflow_interval_encoding_scale: float = 1e-3
    meanflow_loss_power: float = 1.0
    meanflow_off_diagonal_probability: float = 0.25

    def create(self, rng):
        from .methods.flow_matching import FlowMatching
        from .methods.directact import DirectAct
        from .methods.endpoint_fm import EndpointFM
        from .methods.meanflow import MeanFlow

        if not self.pi05 or self.action_dim != 7 or self.action_horizon <= 0 or self.discrete_state_input:
            raise ValueError("LIBERO uses native 7D actions and continuous 8D observations")
        if self.loss_kind not in ("huber", "mse"):
            raise ValueError("Regression loss must be huber or mse")
        methods = dict(
            flow_matching=FlowMatching, directact=DirectAct, endpoint_fm=EndpointFM, meanflow=MeanFlow
        )
        return methods[self.method](self, nnx.Rngs(rng))

    def inputs_spec(self, *, batch_size=1):
        obs, actions = super().inputs_spec(batch_size=batch_size)
        with at.disable_typechecking():
            return dataclasses.replace(obs, state=jax.ShapeDtypeStruct((batch_size, 8), jnp.float32)), actions
