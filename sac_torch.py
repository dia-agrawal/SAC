import torch as T
import torch.nn.functional as F
import numpy as np

from buffer import ReplayBuffer
from networks import ActorNetwork, CriticNetwork, ValueNetwork


class Agent:
    def __init__(self, input_dims, env, n_actions,
                 alpha=0.0003, beta=0.0003, gamma=0.99,
                 tau=0.005, max_size=int(1e6),
                 batch_size=256, reward_scale=2):

        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.n_actions = n_actions
        self.scale = reward_scale

        self.memory = ReplayBuffer(max_size, input_dims, n_actions)

        self.actor = ActorNetwork(
            alpha, input_dims,
            max_action=env.action_space.high[0],
            n_actions=n_actions,
            name='actor'
        )

        self.critic_1 = CriticNetwork(beta, input_dims, n_actions, name='critic_1')
        self.critic_2 = CriticNetwork(beta, input_dims, n_actions, name='critic_2')

        self.value = ValueNetwork(beta, input_dims, name='value')
        self.target_value = ValueNetwork(beta, input_dims, name='target_value')

        self.update_network_parameters(tau=1.0)

    def choose_action(self, observation, evaluate=False):
        state = T.tensor([observation], dtype=T.float32).to(self.actor.device)
        actions, _ = self.actor.sample_normal(state, reparameterize=not evaluate)
        return actions.cpu().detach().numpy()[0]

    def remember(self, state, action, reward, new_state, done):
        self.memory.store_transition(state, action, reward, new_state, done)

    def update_network_parameters(self, tau=None):
        if tau is None:
            tau = self.tau

        target_params = dict(self.target_value.named_parameters())
        value_params = dict(self.value.named_parameters())

        for name in value_params:
            value_params[name] = (
                tau * value_params[name].clone()
                + (1 - tau) * target_params[name].clone()
            )

        self.target_value.load_state_dict(value_params)

    def save_models(self):
        print('....saving models...')
        self.actor.save_checkpoint()
        self.value.save_checkpoint()
        self.target_value.save_checkpoint()
        self.critic_1.save_checkpoint()
        self.critic_2.save_checkpoint()

    def load_models(self):
        print('....loading models...')
        self.actor.load_checkpoint()
        self.value.load_checkpoint()
        self.target_value.load_checkpoint()
        self.critic_1.load_checkpoint()
        self.critic_2.load_checkpoint()

    def learn(self):
        if self.memory.mem_cntr < self.batch_size:
            return

        states, actions, rewards, states_, dones = \
            self.memory.sample_buffer(self.batch_size)

        reward = T.tensor(rewards, dtype=T.float32).to(self.actor.device)
        done = T.tensor(dones, dtype=T.bool).to(self.actor.device)
        state_ = T.tensor(states_, dtype=T.float32).to(self.actor.device)
        state = T.tensor(states, dtype=T.float32).to(self.actor.device)
        action = T.tensor(actions, dtype=T.float32).to(self.actor.device)

        # Value network update
        value = self.value(state).view(-1)
        value_ = self.target_value(state_).view(-1)
        value_[done] = 0.0

        new_actions, log_probs = self.actor.sample_normal(
            state, reparameterize=False
        )
        log_probs = log_probs.view(-1)
        q1_new = self.critic_1(state, new_actions)
        q2_new = self.critic_2(state, new_actions)
        critic_value = T.min(q1_new, q2_new).view(-1)

        self.value.optimizer.zero_grad()
        value_target = critic_value - log_probs
        value_loss = 0.5 * F.mse_loss(value, value_target)
        value_loss.backward()
        self.value.optimizer.step()

        # Actor update
        new_actions, log_probs = self.actor.sample_normal(
            state, reparameterize=True
        )
        log_probs = log_probs.view(-1)
        q1_new = self.critic_1(state, new_actions)
        q2_new = self.critic_2(state, new_actions)
        critic_value = T.min(q1_new, q2_new).view(-1)

        actor_loss = (log_probs - critic_value).mean()
        self.actor.optimizer.zero_grad()
        actor_loss.backward()
        self.actor.optimizer.step()

        # Critic update
        self.critic_1.optimizer.zero_grad()
        self.critic_2.optimizer.zero_grad()

        q_hat = self.scale * reward + self.gamma * value_
        q1_old = self.critic_1(state, action).view(-1)
        q2_old = self.critic_2(state, action).view(-1)

        critic_1_loss = 0.5 * F.mse_loss(q1_old, q_hat)
        critic_2_loss = 0.5 * F.mse_loss(q2_old, q_hat)
        critic_loss = critic_1_loss + critic_2_loss
        critic_loss.backward()
        self.critic_1.optimizer.step()
        self.critic_2.optimizer.step()

        self.update_network_parameters()
