import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SIRENLayer(nn.Module):
    def __init__(self, in_features, out_features, is_first=False, w0=30.0):
        super().__init__()
        self.in_features = in_features
        self.w0 = w0
        self.linear = nn.Linear(in_features, out_features)
        self._init_weights(is_first)

    def _init_weights(self, is_first):
        with torch.no_grad():
            if is_first:
                bound = 1 / self.in_features
            else:
                bound = np.sqrt(6 / self.in_features) / self.w0
            self.linear.weight.uniform_(-bound, bound)

    def forward(self, x, shift):
        h = F.linear(x, self.linear.weight, self.linear.bias)
        if shift.dim() == 1:
            return torch.sin(self.w0 * (h + shift))
        return torch.sin(self.w0 * (h + shift.unsqueeze(-2)))


class LatentToModulation(nn.Module):
    def __init__(self, latent_dim, num_modulations, dim_hidden=None, num_layers=1):
        super().__init__()
        if dim_hidden is None:
            dim_hidden = latent_dim
        if num_layers == 1:
            self.net = nn.Linear(latent_dim, num_modulations)
            nn.init.zeros_(self.net.bias)
        else:
            layers = [nn.Linear(latent_dim, dim_hidden), nn.ReLU()]
            for _ in range(num_layers - 2):
                layers += [nn.Linear(dim_hidden, dim_hidden), nn.ReLU()]
            final = nn.Linear(dim_hidden, num_modulations)
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)
            layers.append(final)
            self.net = nn.Sequential(*layers)

    def forward(self, latent):
        return self.net(latent)


class INRSiren(nn.Module):
    def __init__(self, in_features=2, hidden_features=128, hidden_layers=5,
                 out_features=1, w0=30.0, latent_dim=256,
                 modulation_layers=1):
        super().__init__()
        self.n_sin_layers = hidden_layers + 1
        layers = [SIRENLayer(in_features, hidden_features, is_first=True, w0=w0)]
        for _ in range(hidden_layers):
            layers.append(SIRENLayer(hidden_features, hidden_features, w0=w0))
        self.layers = nn.ModuleList(layers)
        self.final = nn.Linear(hidden_features, out_features)
        with torch.no_grad():
            bound = np.sqrt(6 / hidden_features) / w0
            self.final.weight.uniform_(-bound, bound)

        num_modulations = self.n_sin_layers * hidden_features
        self.latent_to_shift = LatentToModulation(
            latent_dim, num_modulations,
            dim_hidden=latent_dim, num_layers=modulation_layers,
        )

    def forward(self, x, phi):
        shifts = self.latent_to_shift(phi).chunk(self.n_sin_layers, -1)
        for layer, shift in zip(self.layers, shifts):
            x = layer(x, shift)
        return self.final(x)
