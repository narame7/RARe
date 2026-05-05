"""
CVaR-DDQN baseline.

Compared to MAXMINQ which uses min_i Q_i(s, a) as the conservative
ensemble reduction, CVaR-DDQN uses the mean of the lower-alpha
quantile (Conditional Value-at-Risk) over the ensemble. This is a
standard distributional risk-sensitive baseline.

For ensemble of size N and confidence level alpha in (0, 1]:
    k = max(1, ceil(alpha * N))
    CVaR_alpha = mean of the k smallest Q values across the ensemble axis

Setting alpha=1.0 recovers ensemble mean (no risk sensitivity).
Setting alpha -> 1/N approaches min_i Q_i (matches MAXMINQ).
"""

import math

import torch
import torch.nn as nn
import torch.optim as optim

from copy import deepcopy

from algos.buffers.naive_buffer import ReplayBuffer
from algos.maxminq import QNet


class CVaRQNetEnsemble(nn.Module):
    """
    Q-network ensemble with CVaR-style reduction.

    Default reduction: 'cvar' returns the mean of the lowest k
    Q-values across the ensemble axis, where k = ceil(alpha * N).
    """

    def __init__(
        self,
        q_nets: nn.ModuleList,
        alpha: float = 0.25,
        default_reduction: str = "cvar",
    ):
        super().__init__()
        assert 0.0 < alpha <= 1.0, f"alpha must be in (0, 1], got {alpha}"
        self.q_nets = q_nets
        self.alpha = float(alpha)
        self.default_reduction = default_reduction

    def _cvar(self, q_stack: torch.Tensor) -> torch.Tensor:
        # q_stack: [N, ...]
        n_ensemble = q_stack.shape[0]
        k = max(1, math.ceil(self.alpha * n_ensemble))
        # Sort along ensemble axis ascending and take the lowest k
        sorted_q, _ = torch.sort(q_stack, dim=0)
        return sorted_q[:k].mean(dim=0)

    def forward(
        self,
        states: torch.Tensor,
        reduction: str | None = None,
    ) -> torch.Tensor:
        reduction = self.default_reduction if reduction is None else reduction

        q_stack = torch.stack(
            [q_net(states) for q_net in self.q_nets],
            dim=0,
        )

        if reduction == "none":
            return q_stack
        if reduction == "cvar":
            return self._cvar(q_stack)
        if reduction == "min":
            return q_stack.min(dim=0).values
        if reduction == "mean":
            return q_stack.mean(dim=0)
        if reduction == "max":
            return q_stack.max(dim=0).values
        if reduction == "first":
            return q_stack[0]

        raise ValueError(f"Unknown ensemble reduction: {reduction}")


class CVAR_DDQN:
    """
    Double-DQN backbone with a CVaR ensemble target.

    Target:
        a*  = argmax_a CVaR_alpha [Q_i(s', a)]
        y   = r + gamma * CVaR_alpha [Q_i^-(s', a*)]

    This is the natural drop-in replacement for the max-based
    skip target evaluated by RARe in the discussion of
    risk-sensitive baselines (Appendix CVaR comparison).
    """

    def __init__(
        self,
        state_dim,
        action_dim,
        n_actions,
        is_continuous,
        lr,
        gamma,
        buffer_size,
        batch_size,
        hidden_dim,
        e_greedy_type,
        e_decay,
        max_epsilon,
        min_epsilon,
        use_lr_decay,
        use_hard_update,
        update_interval,
        tau,
        n_target,
        device,
        cvar_alpha: float = 0.25,
    ):
        super().__init__()

        if is_continuous:
            raise ValueError("CVAR_DDQN only supports discrete action spaces.")

        self.state_dim: int = state_dim
        self.action_dim: int = action_dim
        self.n_actions: int = n_actions
        self.buffer_size: int = buffer_size
        self.batch_size: int = batch_size
        self.hidden_dim: int = hidden_dim
        self.update_interval: int = update_interval
        self.e_decay: int = e_decay

        # Number of Q networks in the CVaR ensemble. Must be > 1
        # for CVaR to differ from a single-network DDQN target.
        self.n_target: int = max(1, int(n_target))
        self.cvar_alpha: float = float(cvar_alpha)

        self.lr: float = lr
        self.initial_lr: float = lr
        self.final_lr: float = lr * 0.1

        self.tau: float = tau
        self.gamma: float = gamma
        self.epsilon: float = max_epsilon
        self.max_epsilon: float = max_epsilon
        self.min_epsilon: float = min_epsilon
        self.e_greedy_type: str = e_greedy_type
        self.device: str = device

        self.use_lr_decay: bool = use_lr_decay
        self.use_hard_update: bool = use_hard_update
        self.is_continuous: bool = is_continuous

        # Online ensemble
        self.actors = nn.ModuleList(
            [
                QNet(
                    state_dim=self.state_dim,
                    n_actions=self.n_actions,
                    hidden_dim=self.hidden_dim,
                )
                for _ in range(self.n_target)
            ]
        ).to(self.device)

        self.actor = CVaRQNetEnsemble(
            q_nets=self.actors,
            alpha=self.cvar_alpha,
            default_reduction="cvar",
        ).to(self.device)

        self.actor_optimizers = [
            optim.Adam(actor.parameters(), lr=self.lr)
            for actor in self.actors
        ]

        # Target ensemble
        self.target_actors = nn.ModuleList(
            [deepcopy(actor) for actor in self.actors]
        ).to(self.device)

        self.target_actor = CVaRQNetEnsemble(
            q_nets=self.target_actors,
            alpha=self.cvar_alpha,
            default_reduction="cvar",
        ).to(self.device)

        self.loss_func = nn.SmoothL1Loss()

        self.replay_buffer = ReplayBuffer(
            buffer_size=self.buffer_size,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            device=self.device,
        )

        self.num_parameters = sum(
            p.numel() for p in self.actors.parameters() if p.requires_grad
        )

        print(
            f"[{self.__class__.__name__}] Number of Q networks: {self.n_target} | "
            f"CVaR alpha: {self.cvar_alpha}"
        )
        print(
            f"[{self.__class__.__name__}] Number of parameters: {self.num_parameters}"
        )

    def select_action(self, state: torch.Tensor, deterministic: bool = False):
        if deterministic or torch.rand(1).item() > self.epsilon:
            with torch.no_grad():
                q_values = self.actor(state, reduction="cvar")
                action = q_values.argmax(dim=-1)
            if deterministic:
                return action.cpu().numpy(), q_values.cpu().numpy()
        else:
            action = torch.randint(0, self.n_actions, (1,))
        return action.cpu().numpy()

    def select_skip(self, state, action, deterministic=False):
        if deterministic:
            return 1, None
        return 1

    def add(self, state, action, reward, next_state, done):
        self.replay_buffer.add(state, action, reward, next_state, done)

    def lr_decay(self, training_rate):
        cosine = 0.5 * (1 + torch.cos(torch.pi * torch.tensor(training_rate)))
        self.lr = self.final_lr + (self.initial_lr - self.final_lr) * cosine.item()
        for optimizer in self.actor_optimizers:
            for param_group in optimizer.param_groups:
                param_group["lr"] = self.lr

    def epsilon_decay(self, train_steps):
        train_steps = torch.tensor(train_steps, dtype=torch.float32)
        if self.e_greedy_type == "linear":
            self.epsilon = self.max_epsilon - (
                self.max_epsilon - self.min_epsilon
            ) * torch.clamp(train_steps / self.e_decay, 0.0, 1.0).item()
        elif self.e_greedy_type == "exponential":
            self.epsilon = self.min_epsilon + (
                self.max_epsilon - self.min_epsilon
            ) * torch.exp(-1.0 * train_steps / self.e_decay).item()
        else:
            raise NotImplementedError(
                f"Epsilon greedy type {self.e_greedy_type} is not supported."
            )

    def _sync_target_networks(self):
        if self.use_hard_update:
            for target_actor, actor in zip(self.target_actors, self.actors):
                target_actor.load_state_dict(actor.state_dict())
        else:
            for target_actor, actor in zip(self.target_actors, self.actors):
                for target_param, param in zip(
                    target_actor.parameters(), actor.parameters()
                ):
                    target_param.data.copy_(
                        self.tau * param.data
                        + (1.0 - self.tau) * target_param.data
                    )

    @torch.no_grad()
    def compute_cvar_target_value(self, next_states: torch.Tensor):
        """
        Double-style CVaR target:
            a* = argmax_a CVaR_alpha [Q_i(s', a)]
            y  = r + gamma * CVaR_alpha [Q_i^-(s', a*)]
        """
        online_cvar_q_all = self.actor(next_states, reduction="cvar")
        next_actions = online_cvar_q_all.argmax(dim=-1, keepdim=True)

        target_cvar_q_all = self.target_actor(next_states, reduction="cvar")
        next_q_values = target_cvar_q_all.gather(dim=-1, index=next_actions)

        return next_q_values, next_actions, target_cvar_q_all

    def update(self, training_steps: int, training_rate: float) -> dict:
        (states, actions, rewards, next_states, not_dones) = (
            self.replay_buffer.sample(self.batch_size)
        )

        actions = actions.long()
        if actions.dim() == 1:
            actions = actions.unsqueeze(-1)

        with torch.no_grad():
            next_q_values, next_actions, target_cvar_q_all = (
                self.compute_cvar_target_value(next_states)
            )
            target_q_values = rewards + not_dones * self.gamma * next_q_values

        # Random single-network update to keep ensemble diverse
        update_idx = torch.randint(
            low=0, high=self.n_target, size=(1,), device=self.device,
        ).item()

        pred_q_values = self.actors[update_idx](states).gather(
            dim=-1, index=actions,
        )

        loss = self.loss_func(pred_q_values, target_q_values)

        optimizer = self.actor_optimizers[update_idx]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if self.use_hard_update:
            if training_steps % self.update_interval == 0:
                self._sync_target_networks()
        else:
            self._sync_target_networks()

        with torch.no_grad():
            td_error = target_q_values - pred_q_values

        return {
            "q_loss": loss.detach().cpu().item(),
            "td_error": td_error.detach().cpu().mean().item(),
            "predicted_q_values": pred_q_values.detach().cpu().mean().item(),
            "updated_q_index": update_idx,
            "cvar_target_q_values": next_q_values.detach().cpu().mean().item(),
            "target_cvar_q_all_actions": target_cvar_q_all.detach().cpu().mean().item(),
            "n_target": self.n_target,
            "cvar_alpha": self.cvar_alpha,
        }
