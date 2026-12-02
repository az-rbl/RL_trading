import numpy as np
import pytest
import torch

from lib.agent import DQNTradingAgent
from lib.environ import Actions


class FixedQValues(torch.nn.Module):
    def forward(self, observation):
        return torch.tensor([[0.1, 0.2, 0.9]], device=observation.device)


def test_agent_chooses_highest_value_action():
    agent = DQNTradingAgent(FixedQValues())

    assert agent.act(np.zeros(4, dtype=np.float32)) is Actions.Close


def test_agent_random_actions_are_seeded():
    observation = np.zeros(4, dtype=np.float32)
    first = DQNTradingAgent(FixedQValues(), epsilon=1.0, seed=17)
    second = DQNTradingAgent(FixedQValues(), epsilon=1.0, seed=17)

    assert [first.act(observation) for _ in range(10)] == [
        second.act(observation) for _ in range(10)
    ]


@pytest.mark.parametrize("epsilon", [-0.1, 1.1, float("nan")])
def test_agent_rejects_invalid_epsilon(epsilon):
    with pytest.raises(ValueError, match="epsilon"):
        DQNTradingAgent(FixedQValues(), epsilon=epsilon)


def test_agent_rejects_model_with_wrong_action_count():
    class WrongActionCount(torch.nn.Module):
        def forward(self, observation):
            return torch.zeros((1, 2), device=observation.device)

    agent = DQNTradingAgent(WrongActionCount())

    with pytest.raises(ValueError, match="Q-values"):
        agent.act(np.zeros(4, dtype=np.float32))
