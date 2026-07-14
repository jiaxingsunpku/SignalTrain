from collections import deque
import os

import gym
import numpy as np
import pfrl.initializers
import torch
import torch.nn as nn
from pfrl.agents import PPO
from pfrl.nn import Branched
from pfrl.policies import SoftmaxCategoricalHead

from . import RLAgent
from agent import utils
from common.registry import Registry
from generator.intersection_phase import IntersectionPhaseGenerator
from generator.lane_vehicle import LaneVehicleGenerator


def lecun_init(layer, gain=1.0):
    if isinstance(layer, (nn.Conv2d, nn.Linear)):
        pfrl.initializers.init_lecun_normal(layer.weight, gain)
        nn.init.zeros_(layer.bias)
    else:
        pfrl.initializers.init_lecun_normal(layer.weight_ih_l0, gain)
        pfrl.initializers.init_lecun_normal(layer.weight_hh_l0, gain)
        nn.init.zeros_(layer.bias_ih_l0)
        nn.init.zeros_(layer.bias_hh_l0)
    return layer


@Registry.register_model("ppo_pfrl")
class IPPO_pfrl(RLAgent):
    def __init__(self, world, rank):
        super().__init__(world, world.intersection_ids[rank])
        self.world = world
        self.sub_agents = 1
        self.rank = rank
        self.device = torch.device("cpu")
        self.buffer_size = Registry.mapping["trainer_mapping"]["setting"].param["buffer_size"]
        self.replay_buffer = deque(maxlen=self.buffer_size)

        self.phase = Registry.mapping["model_mapping"]["setting"].param["phase"]
        self.one_hot = Registry.mapping["model_mapping"]["setting"].param["one_hot"]
        self.model_dict = Registry.mapping["model_mapping"]["setting"].param

        inter_id = self.world.intersection_ids[self.rank]
        inter_obj = self.world.id2intersection[inter_id]
        self.inter = inter_obj
        self.ob_generator = LaneVehicleGenerator(self.world, self.inter, ["lane_count"], in_only=True, average=None)
        self.phase_generator = IntersectionPhaseGenerator(
            world, self.inter, ["phase"], targets=["cur_phase"], negative=False
        )
        self.reward_generator = LaneVehicleGenerator(
            self.world, self.inter, ["lane_waiting_count"], in_only=True, average="all", negative=True
        )
        self.action_space = gym.spaces.Discrete(len(self.world.id2intersection[inter_id].phases))

        self.learning_rate = Registry.mapping["model_mapping"]["setting"].param["learning_rate"]

        if self.phase:
            if self.one_hot:
                self.ob_length = self.ob_generator.ob_length + len(self.world.id2intersection[inter_id].phases)
            else:
                self.ob_length = self.ob_generator.ob_length + 1
        else:
            self.ob_length = self.ob_generator.ob_length

        self.agent = None
        self.optimizer = None
        self._build_model()

    def __repr__(self):
        return self.model.__repr__()

    def reset(self):
        inter_id = self.world.intersection_ids[self.rank]
        inter_obj = self.world.id2intersection[inter_id]
        self.inter = inter_obj
        self.ob_generator_lane = LaneVehicleGenerator(self.world, inter_obj, ["lane_count"], in_only=True, average=None)
        self.ob_generator_wait = LaneVehicleGenerator(
            self.world, inter_obj, ["lane_waiting_count"], in_only=True, average=None
        )
        self.ob_generator_wait_time = LaneVehicleGenerator(
            self.world, inter_obj, ["lane_waiting_time_count"], in_only=True, average=None
        )
        self.phase_generator = IntersectionPhaseGenerator(
            self.world, inter_obj, ["phase"], targets=["cur_phase"], negative=False
        )
        self.reward_generator = LaneVehicleGenerator(
            self.world, inter_obj, ["lane_waiting_time_count"], in_only=True, average="all", negative=True
        )

    def get_ob(self):
        obs = [self.ob_generator.generate()]
        return np.array(obs, dtype=np.float32)

    def get_reward(self):
        rewards = [self.reward_generator.generate()]
        norm_rewards = [np.clip(reward / 224, -4, 4) for reward in rewards]
        return np.squeeze(np.array(norm_rewards))

    def get_phase(self):
        return np.array([self.inter.virtual_phase], dtype=np.int8)

    def get_action(self, ob, phase, test=False):
        if self.phase:
            if self.one_hot:
                obs = np.concatenate([ob, utils.idx2onehot(phase, self.action_space.n)], axis=1)
            else:
                obs = np.concatenate([ob, phase], axis=1)
        else:
            obs = ob
        obs = torch.tensor(obs, dtype=torch.float32)
        return self.agent.act(obs)

    def get_action_prob(self, ob, phase):
        action_count = self.action_space.n
        return np.ones(action_count, dtype=np.float32) / action_count

    def do_observe(self, ob, phase, reward, done):
        if self.phase:
            if self.one_hot:
                obs = np.concatenate([ob, utils.idx2onehot(phase, self.action_space.n)], axis=1)
            else:
                obs = np.concatenate([ob, phase], axis=1)
        else:
            obs = ob
        obs = torch.tensor(obs, dtype=torch.float32)
        self.agent.observe(obs, reward, done, False)

    def train(self):
        try:
            stats = self.agent.get_statistics()
            for name, value in stats:
                if "loss" in name.lower():
                    return float(value)
            return float(stats[0][1]) if stats else 0.0
        except Exception:
            return 0.0

    def update_target_network(self):
        pass

    def sample(self):
        return np.random.randint(0, self.action_space.n, self.sub_agents)

    def remember(self, last_obs, last_phase, actions, actions_prob, rewards, obs, cur_phase, done, key):
        self.replay_buffer.append((key, (obs, cur_phase, rewards, done)))
        self.do_observe(obs, cur_phase, rewards, done)

    def _build_model(self):
        self.model = nn.Sequential(
            nn.Flatten(start_dim=1, end_dim=-1),
            lecun_init(nn.Linear(self.ob_length, 64)),
            nn.ReLU(),
            lecun_init(nn.Linear(64, 64)),
            nn.ReLU(),
            Branched(
                nn.Sequential(
                    lecun_init(nn.Linear(64, self.action_space.n)),
                    SoftmaxCategoricalHead(),
                ),
                lecun_init(nn.Linear(64, 1)),
            ),
        )
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=2.5e-4, eps=1e-5)
        self.agent = PPO(
            self.model,
            self.optimizer,
            phi=lambda x: np.asarray(x, dtype=np.float32),
            clip_eps=0.1,
            clip_eps_vf=0.2,
            update_interval=360,
            minibatch_size=360,
            epochs=4,
            standardize_advantages=True,
            entropy_coef=0.001,
            max_grad_norm=0.5,
        )

    def load_model(self, episode):
        model_name = os.path.join(
            Registry.mapping["logger_mapping"]["path"].path, "model", f"{episode}_{self.rank}.pt"
        )
        self._build_model()
        self.model.load_state_dict(torch.load(model_name))

    def save_model(self, episode):
        path = os.path.join(Registry.mapping["logger_mapping"]["path"].path, "model")
        if not os.path.exists(path):
            os.makedirs(path)
        model_name = os.path.join(path, f"{episode}_{self.rank}.pt")
        torch.save(self.model.state_dict(), model_name)
