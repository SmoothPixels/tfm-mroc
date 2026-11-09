"""
VARIANTE EXPLORATORIA: politica actor-critico con las dos capas ocultas
COMPARTIDAS entre actor y critico.

NO es la topologia del paper. Bøhn et al. (2019) usaron la `MlpPolicy` de
Stable Baselines, cuyo default construye actor y critico SEPARADOS de
[64, 64]: `stable_baselines/common/policies.py`, `FeedForwardPolicy`, lineas
553-555 (`net_arch = [dict(vf=layers, pi=layers)]`). Esa topologia es la que
ya usa `entrenar_ppo.py`. Esta clase existe para la ablacion V9
(`VERIFICACION.md` §8): probar si compartir capas cambia el aprendizaje.

Implementacion segun la guia "Custom Policy Network" de SB3: "If shared
layers are needed, you need to implement a custom policy network",
subclasando ActorCriticPolicy y sobreescribiendo `_build_mlp_extractor` con
un modulo que exponga `latent_dim_pi`, `latent_dim_vf`, `forward`,
`forward_actor` y `forward_critic`. Activacion tanh como en [SB-pol]/[SB3-PPO].
"""

from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy


class ExtractorCompartido(nn.Module):
    """Dos capas ocultas compartidas; el actor y el critico leen la misma salida."""

    def __init__(self, feature_dim, capas=(64, 64), activacion=nn.Tanh):
        super().__init__()
        modulos, dim = [], feature_dim
        for n in capas:
            modulos += [nn.Linear(dim, n), activacion()]
            dim = n
        self.compartido = nn.Sequential(*modulos)
        self.latent_dim_pi = dim
        self.latent_dim_vf = dim

    def forward(self, features):
        """Salida latente del actor y del critico, que es la misma."""
        z = self.compartido(features)
        return z, z

    def forward_actor(self, features):
        """Salida latente del actor."""
        return self.compartido(features)

    def forward_critic(self, features):
        """Salida latente del critico, la misma que la del actor."""
        return self.compartido(features)


class PoliticaCompartida(ActorCriticPolicy):
    """ActorCriticPolicy de SB3 con el extractor compartido de arriba."""

    def _build_mlp_extractor(self):
        self.mlp_extractor = ExtractorCompartido(
            self.features_dim, capas=(64, 64), activacion=nn.Tanh)
