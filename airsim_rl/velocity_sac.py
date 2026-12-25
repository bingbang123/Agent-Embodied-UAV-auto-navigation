"""Continuous residual SAC. The replay action is the normalized policy correction."""
from copy import deepcopy
from itertools import chain
import os

import numpy as np
import torch
from torch.nn import functional as F

from SAC import ReplayBuffer, SACActorCritic
from velocity_nav import command


def atomic_save(path, payload):
    tmp = path.with_suffix(".pending")
    torch.save(payload, tmp)
    os.replace(tmp, path)


class VelocitySAC:
    def __init__(self, env, device, source=None, capacity=8192):
        self.device = device
        self.ac = SACActorCritic(env.observation_space, env.action_space, device)
        if source:
            from vla_nav.simulation import load_teacher
            legacy = load_teacher(source, "cpu")
            for name in ("pi", "q1", "q2"):
                getattr(self.ac, name).layer1.load_state_dict(getattr(legacy, name).layer1.state_dict())
            self.ac.pi.layer2.load_state_dict(legacy.pi.layer2.state_dict())
        # Initially follow the geometric controller with small stochastic corrections.
        with torch.no_grad():
            for head in (self.ac.pi.mu, self.ac.pi.log_std):
                head[-1].weight.zero_()
                head[-1].bias.zero_()
            self.ac.pi.log_std[-1].bias.fill_(-1.5)
        self.target = deepcopy(self.ac).requires_grad_(False)
        self.critics = list(chain(self.ac.q1.parameters(), self.ac.q2.parameters()))
        self.log_alpha = torch.tensor(-2.3, device=device, requires_grad=True)
        self.target_entropy = -float(env.action_space.shape[0])
        self.optimizers = {
            "critic": torch.optim.Adam(self.critics, lr=2e-4),
            "actor": torch.optim.Adam(self.ac.pi.parameters(), lr=1e-4),
            "temperature": torch.optim.Adam([self.log_alpha], lr=3e-4),
        }
        self.replay = ReplayBuffer(env.observation_space.shape, 3, capacity, image_dtype=np.uint8)
        self.updates = 0

    def act(self, obs, deterministic=False):
        tensors = [torch.as_tensor(x, dtype=torch.float32, device=self.device)[None] for x in obs]
        residual = self.ac.act(tensors, deterministic)[0]
        return residual, command(obs, residual)

    def update(self, batch_size=64):
        batch = self.replay.sample_batch(batch_size, self.device)
        obs, action, next_obs = batch["obs"], batch["act"], batch["obs2"]
        alpha = self.log_alpha.detach().exp()
        with torch.no_grad():
            a2, logp2 = self.ac.pi(next_obs)
            q2 = torch.minimum(self.target.q1(next_obs, a2), self.target.q2(next_obs, a2))
            backup = batch["rew"] + 0.995 * (1 - batch["done"]) * (q2 - alpha * logp2)
        q_loss = sum(F.smooth_l1_loss(q(obs, action), backup) for q in (self.ac.q1, self.ac.q2))
        self._step("critic", q_loss, self.critics)
        for p in self.critics:
            p.requires_grad_(False)
        sampled, logp = self.ac.pi(obs)
        value = torch.minimum(self.ac.q1(obs, sampled), self.ac.q2(obs, sampled))
        actor_loss = (alpha * logp - value).mean()
        self._step("actor", actor_loss, self.ac.pi.parameters())
        for p in self.critics:
            p.requires_grad_(True)
        temperature_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self._step("temperature", temperature_loss, [self.log_alpha])
        with torch.no_grad():
            self.log_alpha.clamp_(-9, 1)
            for net, target in ((self.ac.q1, self.target.q1), (self.ac.q2, self.target.q2)):
                for p, dest in zip(net.parameters(), target.parameters()):
                    dest.lerp_(p, 0.005)
        self.updates += 1
        return dict(q_loss=q_loss.item(), actor_loss=actor_loss.item(), alpha=alpha.item(),
                    entropy=-logp.mean().item(), updates=self.updates)

    def _step(self, name, loss, params):
        optimizer = self.optimizers[name]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5, error_if_nonfinite=True)
        optimizer.step()

    def export(self, path, scene, steps):
        atomic_save(path, dict(format="velocity_sac_v1", scene=scene, steps=steps,
                               actor=self.ac.pi.state_dict()))

    def save(self, path, progress):
        # Save only the populated prefix until the circular buffer fills.
        replay = {k: v[:self.replay.size].copy() if isinstance(v, np.ndarray) else v
                  for k, v in vars(self.replay).items()}
        atomic_save(path, dict(progress=progress, ac=self.ac.state_dict(), target=self.target.state_dict(),
                               log_alpha=self.log_alpha.detach(), updates=self.updates, replay=replay,
                               optimizers={k: opt.state_dict() for k, opt in self.optimizers.items()},
                               numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                               cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None))

    def restore(self, path):
        data = torch.load(path, map_location="cpu", weights_only=False)
        self.ac.load_state_dict(data["ac"])
        self.target.load_state_dict(data["target"])
        with torch.no_grad():
            self.log_alpha.copy_(data["log_alpha"])
        for k, opt in self.optimizers.items():
            opt.load_state_dict(data["optimizers"][k])
        self.updates = data["updates"]
        if self.replay.max_size != data["replay"]["max_size"]:
            raise ValueError("Replay capacity mismatch")
        for key, value in data["replay"].items():
            if isinstance(value, np.ndarray):
                getattr(self.replay, key)[:len(value)] = value
            else:
                setattr(self.replay, key, value)
        np.random.set_state(data["numpy_rng"])
        torch.set_rng_state(data["torch_rng"])
        if self.device.type == "cuda" and data["cuda_rng"] is not None:
            torch.cuda.set_rng_state(data["cuda_rng"], self.device)
        return data["progress"]
