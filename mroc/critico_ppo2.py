"""
PPO de Stable-Baselines3 con la perdida del critico de Stable Baselines PPO2,
para el perfil "paper" de `entrenar_ppo.py` (FORMULARIO.md, ec. 7.12 y D10).

El paper entreno con `stable_baselines.PPO2` ([C-train]; REFERENCIAS_PROTOCOLO.md
1). Su perdida del critico es

    vf_loss = 0.5 * mean(max((V - R)^2, (V_clip - R)^2)),
    V_clip  = V_old + clip(V - V_old, -clip_range_vf, clip_range_vf)

(fork de SB de Bøhn, `stable_baselines/ppo2/ppo2.py`, lineas 180-182, commit
ece376f, https://github.com/eivindeb/stable-baselines/blob/ece376f62b0eaa3b58e90593b7db5fb9de3d82c5/stable_baselines/ppo2/ppo2.py#L180-L182;
la misma en hill-a/stable-baselines, lineas 176-178 del commit 45beb24; esa
linea esta desde que PPO2 entro en el repositorio, heredada de OpenAI
Baselines, 2dd7d30, 16 nov 2017, y cliprange_vf desde fefff48, 5 jun 2019:
las dos, anteriores al paper).
SB3 2.9.0 (`ppo/ppo.py`, linea 244) usa `F.mse_loss(R, V_clip)`: solo el
termino recortado y sin el factor 1/2. Hasta el 24 sep 2026, con `clip_range_vf=0.2`,
el perfil paper recortaba el critico como PPO2 pero con otra perdida (D10).

`PPOCriticoPPO2.train` es una COPIA LITERAL de `PPO.train` de SB3 2.9.0
(`ppo/ppo.py`, lineas 184-300) en la que solo cambia la linea de la perdida
del critico. `tests/verificar.py` (bloque 5) compara las dos fuentes linea a
linea y falla si difieren en algo mas, por ejemplo al cambiar la version de
SB3, y comprueba el valor de la perdida en un lote con el recorte activo.

Sin recorte (`clip_range_vf=None`) los dos terminos coinciden y la perdida es
0.5 * MSE, como PPO2 con `cliprange_vf` negativo (ppo2.py, lineas 170-172 del
fork). `train/value_loss` registra la perdida nueva, con el factor 1/2, como
el `vf_loss` de PPO2. El resto (perdida de la politica, entropia, recorte del
gradiente, minilotes) no cambia; las demas diferencias con PPO2 estan en
FORMULARIO.md, seccion 11.
"""

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance


class PPOCriticoPPO2(PPO):
    """PPO de SB3 cuya perdida del critico es la de SB PPO2 (docstring del modulo)."""

    def train(self) -> None:
        """
        Update policy using the currently gathered rollout buffer.
        """
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizer learning rate
        self._update_learning_rate(self.policy.optimizer)
        # Compute current clip range
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        # Optional: clip range for the value function
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []

        continue_training = True
        # train for n_epochs epochs
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            # Do a complete pass on the rollout buffer
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    # Convert discrete action from float to long
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                # Normalize advantage
                advantages = rollout_data.advantages
                # Normalization does not make sense if mini batchsize == 1, see GH issue #325
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # ratio between old and new policy, should be one at the first iteration
                ratio = th.exp(log_prob - rollout_data.old_log_prob)

                # clipped surrogate loss
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                # Logging
                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    # No clipping
                    values_pred = values
                else:
                    # Clip the difference between old and new value
                    # NOTE: this depends on the reward scaling
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                # Value loss using the TD(gae_lambda) target
                # Perdida del critico de SB PPO2 (D10; docstring del modulo), en lugar de
                # F.mse_loss(rollout_data.returns, values_pred).
                value_losses_1 = th.square(values - rollout_data.returns)
                value_losses_2 = th.square(values_pred - rollout_data.returns)
                value_loss = 0.5 * th.mean(th.maximum(value_losses_1, value_losses_2))
                value_losses.append(value_loss.item())

                # Entropy loss favor exploration
                if entropy is None:
                    # Approximate entropy when no analytical form
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)

                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

                # Calculate approximate form of reverse KL Divergence for early stopping
                # see issue #417: https://github.com/DLR-RM/stable-baselines3/issues/417
                # and discussion in PR #419: https://github.com/DLR-RM/stable-baselines3/pull/419
                # and Schulman blog: http://joschu.net/blog/kl-approx.html
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                # Optimization step
                self.policy.optimizer.zero_grad()
                loss.backward()
                # Clip grad norm
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        # Logs
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)
