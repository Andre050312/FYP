"""Linear time-frequency embedding and a fold-specific healthy reference for LEADv2."""

import torch
from torch import nn
from torch.nn import functional as F


class DeviationCNN(nn.Module):
    """Encode signed healthy-reference deviations, sharing filters across electrodes."""

    def __init__(self, frequency_bins):
        super().__init__()
        self.stem = nn.Conv2d(1, 8, 3, padding=1, bias=False)
        self.residual = nn.Sequential(
            nn.Conv2d(8, 8, 3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(8, 8, 3, padding=1, bias=False),
        )
        self.pool = nn.AvgPool2d((4, 1))
        self.project = nn.Linear(8 * (frequency_bins // 4), 128, bias=False)

    def forward(self, regions):
        # Input/output align with the existing [window, electrode, time region, feature] tokens.
        b, c, t, f = regions.shape
        image = regions.transpose(-2, -1).reshape(b * c, 1, f, t)
        hidden = F.gelu(self.stem(image))
        features = self.pool(F.gelu(hidden + self.residual(hidden)))
        features = features.permute(0, 3, 1, 2).reshape(b, c, t, -1)
        return self.project(features)


class TimeFrequencyLEAD(nn.Module):
    frequency_bins = 24
    time_regions = 8

    def __init__(self, lead, seconds, energy_map, deviation_threshold=None, reference_policy='global',
                 convolutional_reference=False):
        super().__init__()
        self.lead = lead
        self.energy_map = energy_map
        self.deviation_threshold = deviation_threshold
        self.reference_policy = reference_policy
        if reference_policy == 'loo_gated':
            self.reference_gate = nn.Parameter(torch.zeros(()))
        self.time_bins = int(seconds * 200) // 25
        if self.time_bins % self.time_regions:
            raise ValueError('Time-frequency bins must divide evenly into eight regions')
        self.channels = len(lead.embedding.coords)
        self.project = nn.Linear(self.frequency_bins * (self.time_bins // self.time_regions), 128)
        self.token_norm = nn.LayerNorm(128)
        if self.uses_reference:
            self.deviation_project = (DeviationCNN(self.frequency_bins) if convolutional_reference
                                      else nn.Linear(self.frequency_bins, 128, bias=False))
            shape = (self.channels, self.frequency_bins, self.time_regions)
            self.register_buffer('healthy_mean', torch.zeros(shape))
            self.register_buffer('healthy_std', torch.ones(shape))
        self.register_buffer('coords', torch.as_tensor(lead.embedding.coords, dtype=torch.float32),
                             persistent=False)
        self.lead.embedding.requires_grad_(False)

    @property
    def uses_reference(self):
        return self.deviation_threshold is not None

    def patches(self, log_energy):
        b, c, f, _ = log_energy.shape
        return log_energy.reshape(b, c, f, self.time_regions, -1)

    @torch.no_grad()
    def fit_healthy_reference(self, subjects, batch_size):
        """Estimate moments from training controls, weighting each subject equally."""
        means, second_moments = [], []
        for windows in subjects:
            count = len(windows)
            if count == 0:
                raise ValueError('A healthy reference subject has no EEG windows')
            total = torch.zeros_like(self.healthy_mean, dtype=torch.float64)
            squares = torch.zeros_like(total)
            for part in torch.from_numpy(windows).split(batch_size):
                image = self.energy_map(part.to(total.device), normalize=False)
                regions = self.patches(image).mean(dim=-1).double()
                total += regions.sum(dim=0)
                squares += regions.square().sum(dim=0)
            means.append(total / count)
            second_moments.append(squares / count)
        if len(means) < 2:
            raise ValueError('A healthy reference requires at least two training controls')
        mean = torch.stack(means).mean(dim=0)
        variance = (torch.stack(second_moments).mean(dim=0) - mean.square()).clamp_min(0)
        self.healthy_mean.copy_(mean)
        self.healthy_std.copy_(variance.sqrt().clamp_min(1e-4))
        if self.reference_policy != 'global':
            if len(means) < 3:
                raise ValueError('Need at least three controls for leave-one-subject-out references')
            first = torch.stack(means)
            second = torch.stack(second_moments)
            loo = (first.sum(0) - first) / (len(means) - 1)
            loo_second = (second.sum(0) - second) / (len(means) - 1)
            std = (loo_second - loo.square()).clamp_min(0).sqrt().clamp_min(1e-4)
            # Row zero is for patients. Rows 1..N exclude the corresponding training control.
            self.register_buffer('training_means', torch.cat([self.healthy_mean[None], loo.float()]), persistent=False)
            self.register_buffer('training_stds', torch.cat([self.healthy_std[None], std.float()]), persistent=False)

    def regional_deviation(self, image, reference_ids=None):
        mean, std = self.healthy_mean, self.healthy_std
        if reference_ids is not None:
            mean, std = self.training_means[reference_ids], self.training_stds[reference_ids]
        return (self.patches(image).mean(dim=-1) - mean) / std

    def forward_with_deviation(self, x, reference_ids=None):
        image = self.energy_map(x, normalize=False)
        normalized = (image - image.mean(dim=(2, 3), keepdim=True)) / image.std(
            dim=(2, 3), keepdim=True, unbiased=False).clamp_min(1e-6)
        tokens = self.project(self.patches(normalized).transpose(2, 3).flatten(3))
        deviation = None
        if self.uses_reference:
            deviation = self.regional_deviation(image, reference_ids)
            excess = deviation.sign() * (deviation.abs() - self.deviation_threshold).clamp(0, 10)
            signal = self.deviation_project(excess.transpose(2, 3))
            if self.reference_policy == 'loo_gated':
                signal = self.reference_gate * signal
            tokens = tokens + signal
        positions = self.lead.embedding.pos_embedding[:, :self.time_regions].unsqueeze(1)
        channels = self.lead.embedding.channel_embedding(self.coords)[None, :, None, :]
        b, c, t, d = tokens.shape
        tokens = self.token_norm(tokens + positions + channels).reshape(b, c * t, d)
        encoded, _, _ = self.lead.encoder(tokens, attn_mask=None)
        summary = encoded.reshape(b, c, t, d)[:, :, -1]
        logits = self.lead.disease_head(self.lead.dropout(F.gelu(summary)).flatten(1))
        return logits, deviation

    def forward(self, x):
        return self.forward_with_deviation(x)[0]
