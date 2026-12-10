"""CT model adaptations. Sources and protocol are listed in README.md."""

import torch
from torch import nn
from torch.nn import functional as F

def duration_grid(name, train_time):
    if name == 'Nnet-survival':
        # SUPPORT flexible example, from years to months.
        quantiles = torch.arange(20, device=train_time.device) * 0.05
        return -(12 * 1.4 / 0.6931471805599453) * torch.log1p(-quantiles)
    return torch.linspace(0, train_time.max().item(), 10, device=train_time.device)


def tabular_model(name):
    if name == 'Nnet-survival':
        model = nn.Sequential(nn.Linear(413, 7), nn.ReLU(), nn.Linear(7, 19))
        for layer in (model[0], model[2]):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        return model

    layers = []
    for width in (413, 32):
        linear = nn.Linear(width, 32)
        nn.init.kaiming_normal_(linear.weight, nonlinearity='relu')
        layers.extend((linear, nn.ReLU(), nn.BatchNorm1d(32), nn.Dropout(0.1)))
    return nn.Sequential(*layers, nn.Linear(32, 10))


def nnet_loss(logits, time, events, grid):
    lower, upper = grid[:-1], grid[1:]
    survived = time[:, None] >= torch.where(events[:, None], upper, (lower + upper) / 2)
    failed = events[:, None] & (time[:, None] >= lower) & (time[:, None] < upper)
    return (F.softplus(logits) * survived + F.softplus(-logits) * failed).sum(1).mean()


def deephit_loss(logits, time, events, grid, alpha=0.2, sigma=0.1):
    # pycox's PMF convention rounds events right and censoring left.
    event_bin = torch.searchsorted(grid, time.contiguous())
    censor_bin = torch.searchsorted(grid, time.contiguous(), right=True) - 1
    observed = events & (event_bin < len(grid))
    event_bin = event_bin.clamp_max(len(grid) - 1)
    log_pmf = F.log_softmax(F.pad(logits, (0, 1)), dim=1)
    columns = torch.arange(len(grid) + 1, device=time.device)
    censor_mask = columns[None, :] > censor_bin[:, None]
    log_tail = log_pmf.masked_fill(~censor_mask, -torch.inf).logsumexp(1)
    event_log_prob = log_pmf.gather(1, event_bin[:, None]).squeeze(1)
    likelihood = -torch.where(observed, event_log_prob, log_tail).mean()

    cdf = log_pmf.exp().cumsum(1)
    duration_bin = torch.where(observed, event_bin, censor_bin)
    comparable = observed[:, None] & (
        (event_bin[:, None] < duration_bin) |
        ((event_bin[:, None] == duration_bin) & ~observed)
    )
    at_event_times = cdf[:, event_bin].T
    margin = at_event_times.diag()[:, None] - at_event_times
    rank = (torch.exp(-margin / sigma) * comparable).mean()
    return alpha * likelihood + (1 - alpha) * rank


def risk_scores(name, logits, grid):
    """Use the 0–60 month mean CDF for global risk and horizon-specific CDF for AUC."""
    if name == 'Nnet-survival':
        cdf = F.pad(-torch.expm1(F.logsigmoid(-logits).cumsum(1)), (1, 0))
    else:
        cdf = F.pad(logits, (0, 1)).softmax(1)[:, :-1].cumsum(1)
    months = torch.arange(1, 61, device=logits.device, dtype=grid.dtype).clamp_max(grid[-1])
    right = torch.searchsorted(grid, months).clamp(1, len(grid) - 1)
    left = right - 1
    values = torch.lerp(cdf[:, left], cdf[:, right], (months - grid[left]) / (grid[right] - grid[left]))
    return torch.stack((values.mean(1), values[:, 35], values[:, 59]), 1)


def conv_bn(in_channels, out_channels, kernel, stride=1, groups=1, activation=True):
    layers = [
        nn.Conv3d(in_channels, out_channels, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm3d(out_channels),
    ]
    if activation:
        layers.append(nn.ReLU6(inplace=True))
    return nn.Sequential(*layers)


class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, expansion, stride):
        super().__init__()
        expanded = in_channels * expansion
        layers = []
        if expansion > 1:
            layers.append(conv_bn(in_channels, expanded, 1))
        layers.extend((
            conv_bn(expanded, expanded, 3, stride, groups=expanded),
            conv_bn(expanded, out_channels, 1, activation=False),
        ))
        self.layers = nn.Sequential(*layers)
        self.residual = stride == 1 and in_channels == out_channels

    def forward(self, inputs):
        output = self.layers(inputs)
        return inputs + output if self.residual else output


def mobilenet_v2():
    channels = 32
    layers = [conv_bn(1, channels, 3, (1, 2, 2))]
    for expansion, width, repeats, stride in (
        (1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2),
        (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1),
    ):
        for index in range(repeats):
            layers.append(InvertedResidual(channels, width, expansion, stride if index == 0 else 1))
            channels = width
    layers.extend((conv_bn(channels, 1280, 1), nn.AdaptiveAvgPool3d(1), nn.Flatten(),
                   nn.Dropout(0.2), nn.Linear(1280, 1)))
    model = nn.Sequential(*layers)
    for module in model.modules():
        if isinstance(module, nn.Conv3d):
            nn.init.normal_(module.weight, std=(2 / (module.out_channels * module.kernel_size[0] ** 3)) ** 0.5)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.01)
            nn.init.zeros_(module.bias)
    return model


def image_model(name):
    if name == '3D MobileNetV2 + Cox':
        return mobilenet_v2()
    from monai.networks.nets import DenseNet121

    return DenseNet121(spatial_dims=3, in_channels=1, out_channels=1, pretrained=False)
