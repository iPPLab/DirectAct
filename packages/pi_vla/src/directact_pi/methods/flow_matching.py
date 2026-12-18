"""Native flow matching with the effective action dimensions."""

from openpi.models import pi0


class FlowMatching(pi0.Pi0):
    def compute_loss(self, rng, observation, actions, *, train=False):
        assert (
            actions.shape[-2:] == (self.action_horizon, self.action_dim) and observation.state.shape[-1] == 8
        )
        return super().compute_loss(rng, observation, actions, train=train)

    def sample_actions(self, rng, observation, *, num_steps=10, noise=None):
        assert observation.state.shape[-1] == 8
        if noise is not None:
            assert noise.shape[-2:] == (self.action_horizon, self.action_dim)
        return super().sample_actions(rng, observation, num_steps=num_steps, noise=noise)
