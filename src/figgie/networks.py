"""Actor (MLP encoder, GRU, one logit per action) and privileged feed-forward critic."""
from __future__ import annotations

import flax.linen as nn
import jax.numpy as jnp
from flax.linen.initializers import constant, orthogonal

from .rules import HIDDEN_SIZE

ENCODER_SIZE = 256
SQRT2 = 2.0**0.5


class Actor(nn.Module):
    num_actions: int

    @nn.compact
    def __call__(self, hidden, obs):
        x = nn.relu(nn.Dense(ENCODER_SIZE, kernel_init=orthogonal(SQRT2), bias_init=constant(0.0))(obs))
        x = nn.relu(nn.Dense(ENCODER_SIZE, kernel_init=orthogonal(SQRT2), bias_init=constant(0.0))(x))
        hidden, x = nn.GRUCell(features=HIDDEN_SIZE)(hidden, x)
        logits = nn.Dense(self.num_actions, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(x)
        return hidden, logits


class Critic(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.relu(nn.Dense(ENCODER_SIZE, kernel_init=orthogonal(SQRT2), bias_init=constant(0.0))(x))
        x = nn.relu(nn.Dense(ENCODER_SIZE, kernel_init=orthogonal(SQRT2), bias_init=constant(0.0))(x))
        return nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(x)[..., 0]


def zero_hidden(*batch) -> jnp.ndarray:
    return jnp.zeros((*batch, HIDDEN_SIZE), jnp.float32)
