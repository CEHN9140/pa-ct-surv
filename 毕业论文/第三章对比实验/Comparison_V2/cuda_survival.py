"""CUDA implementations of Cox, survival trees, Cox boosting and survival SVM."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Cox:
    x: torch.Tensor
    time: torch.Tensor
    event: torch.Tensor

    def __post_init__(self):
        order = self.time.argsort(descending=True, stable=True)
        self.time = self.time[order].contiguous()
        self.x = self.x[order]
        self.event = self.event[order].to(self.x.dtype)
        negative = (-self.time).contiguous()
        self.first = torch.searchsorted(negative, negative)
        self.last = torch.searchsorted(negative, negative, right=True) - 1

    def loss_gradient(self, risk):
        shift = risk.max()
        exp = (risk - shift).exp()
        denom = exp.cumsum(0)[self.last]
        suffix = (self.event / denom).flip(0).cumsum(0).flip(0)[self.first]
        return ((denom.log() + shift - risk) * self.event).sum(), exp * suffix - self.event


def ridge_candidates(x, time, event):
    cox = Cox(x, time, event)
    for alpha in (.01, .1, 1., 10., 100.):
        def objective(w):
            loss, _ = cox.loss_gradient(cox.x @ w)
            return (loss + .5 * alpha * w.square().sum()) / len(x)
        w = optimize(x, objective)
        yield dict(alpha=alpha), dict(kind='linear', weight=w)


def proximal_path(x, time, event, l1_ratios):
    cox = Cox(x, time, event)
    n = len(x)
    zero = x.new_zeros(x.shape[1])
    _, g0 = cox.loss_gradient(cox.x @ zero)
    alpha_max = (cox.x.T @ g0).abs().max().item() / n
    for ratio in l1_ratios:
        w = zero.clone()
        lipschitz = 1.
        for k in range(30):
            alpha = alpha_max / ratio * .02**(k/29)
            l1, l2 = alpha * ratio, alpha * (1 - ratio)
            z, momentum = w, 1.
            for iteration in range(1500):
                loss, grad = cox.loss_gradient(cox.x @ z)
                smooth = loss / n + .5 * l2 * z.square().sum()
                g = cox.x.T @ grad / n + l2 * z
                step = max(lipschitz * .95, 1e-6)
                while True:
                    u = z - g / step
                    u = u.sign() * (u.abs() - l1 / step).clamp_min(0)
                    change = u - z
                    candidate, _ = cox.loss_gradient(cox.x @ u)
                    candidate = candidate / n + .5 * l2 * u.square().sum()
                    if candidate <= smooth + g @ change + .5 * step * change.square().sum() + 1e-12:
                        break
                    step *= 2
                lipschitz = step
                if (step * change.abs().max()).item() < 2e-5:
                    w = u
                    break
                next_m = (1 + (1 + 4 * momentum**2)**.5) / 2
                z, w = u + (momentum - 1) / next_m * (u - w), u
                momentum = next_m
            yield dict(alpha=alpha, l1_ratio=ratio, iterations=iteration+1, converged=iteration < 1499), dict(kind='linear', weight=w)


def optimize(x, objective):
    w = x.new_zeros(x.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=400, history_size=20, tolerance_grad=1e-8,
                            tolerance_change=1e-11, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = objective(w)
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite CUDA objective')
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach()


def svm_candidates(x, time, event, seed):
    generator = torch.Generator(device=x.device).manual_seed(seed)
    perm = torch.randperm(len(x), generator=generator, device=x.device)
    order = perm[time[perm].argsort(stable=True)]
    earlier, later = torch.where(torch.triu(event[order, None].expand(len(x), len(x)), diagonal=1))
    i, j = order[earlier], order[later]
    log_time = time.log().to(x.dtype)
    for alpha in (.01, .1, 1., 10.):
        for ratio in (.5, 1.):
            def objective(w):
                score = x @ w
                hinge = (1 - score[i] + score[j]).clamp_min(0)
                error = log_time + score
                censored_error = torch.where(event, error, error.clamp_min(0))
                return .5 * (w.square().sum() + alpha * (ratio * hinge.square().sum() +
                            (1 - ratio) * censored_error.square().sum())) / len(x)
            yield dict(alpha=alpha, rank_ratio=ratio), dict(kind='linear', weight=optimize(x, objective))


def best_split(x, nodes, columns, leaf, time=None, event=None, residual=None):
    # All midpoint candidates for sampled features, evaluated on GPU.
    sort, permutations = x[nodes][:, columns].T.contiguous().sort(dim=1)
    n = len(nodes)
    k = torch.arange(1, n, device=x.device)
    valid = (sort[:, 1:] > sort[:, :-1]) & (k >= leaf) & (k <= n - leaf)
    if time is None:
        response = residual[nodes[permutations]]
        cs = response.cumsum(1)
        score = cs[:, :-1].square() / k + (cs[:, -1:] - cs[:, :-1]).square() / (n-k) - cs[:, -1:].square()/n
    else:
        order = time[nodes].argsort(descending=True, stable=True)
        tt, ee = time[nodes[order]].contiguous(), event[nodes[order]]
        negative = (-tt).contiguous()
        last = torch.searchsorted(negative, negative, right=True) - 1
        first = torch.searchsorted(negative, negative)
        evt = torch.where(ee)[0]
        if not evt.numel():
            return None
        risk_sizes = (last[evt]+1).to(x.dtype)
        event_count = ee.to(x.dtype).cumsum(0)
        pad = F.pad(event_count, (1, 0))
        tied_events = pad[last[evt]+1] - pad[first[evt]]
        factor = torch.where(risk_sizes > 1, (risk_sizes-tied_events)/(risk_sizes-1), 0.)
        score_parts = []
        for permutations_part in permutations.split(4):
            rank = torch.empty_like(permutations_part)
            rank.scatter_(1, permutations_part, torch.arange(n, device=x.device).expand_as(rank))
            left = rank[:, None, order] < k[None, :, None]
            n_left = left.cumsum(2, dtype=x.dtype)[:, :, last[evt]]
            fraction = n_left / risk_sizes
            numerator = (left[:, :, evt].to(x.dtype) - fraction).sum(2)
            variance = (fraction * (1-fraction) * factor).sum(2)
            score_parts.append(torch.where(variance > 0, numerator.square()/variance, -torch.inf))
        score = torch.cat(score_parts)
    score = score.masked_fill(~valid, -torch.inf)
    best, position = score.flatten().max(0)
    if not best.item() > 1e-12:
        return None
    feature, cut = divmod(position.item(), n-1)
    threshold = (sort[feature, cut] + sort[feature, cut+1]) * .5
    return columns[feature], threshold


def grow_tree(x, sample, leaf, depth, generator, *, time=None, event=None, residual=None, event_grid=None):
    nodes = []
    fitted = torch.empty_like(residual) if residual is not None else None

    def grow(indices, level):
        idx = len(nodes)
        nodes.append(None)
        n = len(indices)
        if residual is None:
            d, t = event[indices], time[indices]
            order = t.argsort(descending=True)
            t, d = t[order].contiguous(), d[order]
            at_risk = torch.searchsorted(-t, -t, right=True)
            ascending_grid_weight = len(event_grid) - torch.searchsorted(event_grid, t)
            value = ((d * ascending_grid_weight) / at_risk).sum().to(x.dtype)
        else:
            value = residual[indices].mean()
        split = None
        if n >= 2*leaf and level < depth:
            cols = (torch.randperm(x.shape[1], device=x.device, generator=generator)[:int(x.shape[1]**.5)]
                    if residual is None else torch.arange(x.shape[1], device=x.device))
            split = best_split(x, indices, cols, leaf, time=time, event=event, residual=residual)
        if split is None:
            nodes[idx] = (-1, value, idx, idx)
            if fitted is not None:
                fitted[indices] = value
            return idx, level
        feature, threshold = split
        left = x[indices, feature] <= threshold
        li, ld = grow(indices[left], level+1)
        ri, rd = grow(indices[~left], level+1)
        nodes[idx] = (feature.item(), threshold, li, ri)
        return idx, max(ld, rd)

    _, max_level = grow(sample, 0)
    features, values, left, right = zip(*nodes, strict=True)
    state = dict(feature=torch.tensor(features, device=x.device), value=torch.stack(values),
                 left=torch.tensor(left, device=x.device), right=torch.tensor(right, device=x.device), depth=max_level)
    return state, fitted


def pack(trees, multiplier):
    state = {}
    for key, padding in [('feature', -1), ('value', 0), ('left', 0), ('right', 0)]:
        state[key] = torch.nn.utils.rnn.pad_sequence([tree[key] for tree in trees], batch_first=True, padding_value=padding)
    return dict(kind='trees', multiplier=multiplier, depth=max(t['depth'] for t in trees), tree=state,
                tree_count=len(trees), node_count=sum(t['feature'].numel() for t in trees))


def forest_candidates(x, time, event, seed):
    event_grid = time[event].unique(sorted=True)
    for leaf in (3, 5, 10):
        generator = torch.Generator(device=x.device).manual_seed(seed)
        trees = []
        for n in range(1, 301):
            sample = torch.randint(len(x), (len(x),), device=x.device, generator=generator)
            model, _ = grow_tree(x, sample, leaf, len(x), generator, time=time, event=event, event_grid=event_grid)
            trees.append(model)
            if n in (100, 300):
                yield dict(trees=n, min_samples_leaf=leaf), pack(trees, 1. / n)


def boosting_candidates(x, time, event, seed):
    cox = Cox(x, time, event)
    sample = torch.arange(len(x), device=x.device)
    for lr in (.03, .1):
        for depth in (1, 2):
            generator = torch.Generator(device=x.device).manual_seed(seed)
            risk = x.new_zeros(len(x))
            trees = []
            for n in range(1, 201):
                _, gradient = cox.loss_gradient(risk)
                model, fitted = grow_tree(cox.x, sample, 1, depth, generator, residual=-gradient)
                risk += lr * fitted
                trees.append(model)
                if n in (50, 100, 200):
                    yield dict(trees=n, learning_rate=lr, depth=depth), pack(trees, lr)


def predict(state, x):
    if state['kind'] == 'linear':
        return x @ state['weight']
    tree = state['tree']
    ids = torch.arange(state['tree_count'], device=x.device)[None, :]
    node = torch.zeros((len(x), state['tree_count']), device=x.device, dtype=torch.long)
    for _ in range(state['depth']):
        col = tree['feature'][ids, node]
        value = tree['value'][ids, node]
        goes_left = x.gather(1, col.clamp_min(0)) <= value
        node = torch.where(col < 0, node, torch.where(goes_left, tree['left'][ids, node], tree['right'][ids, node]))
    return tree['value'][ids, node].sum(1) * state['multiplier']
