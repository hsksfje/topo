"""Dynamic EdgeConv density regression on C04 finite-element nodes."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

METHOD = 'DGNN'
DEFAULTS = dict(epochs=200, rate=.01, betas=[.9, .999], decay_every=20, gamma=.5,
                batch=1, seed=20261215, k=10, edge_width=128, global_width=1024, block=256)
SMOKE = dict(DEFAULTS, epochs=1, k=3, edge_width=8, global_width=16, block=256)
REQUIRES_FE = False


@torch.no_grad()
def nearest_nodes(features, start, stop, k):
    distances = torch.cdist(features[start:stop], features)
    row = torch.arange(stop - start, device=features.device)
    distances[row, row + start] = torch.inf
    return distances.topk(k, dim=1, largest=False, sorted=False).indices


class EdgeConv(nn.Module):
    def __init__(self, incoming, width, k, block):
        super().__init__()
        self.relative = nn.Linear(incoming, width, bias=False)
        self.central = nn.Linear(incoming, width)
        self.norm = nn.BatchNorm1d(width)
        self.k = k
        self.block = block

    def forward(self, features):
        relative = self.relative(features)
        central = self.central(features) - relative
        parts = []
        for start in range(0, len(features), self.block):
            stop = min(start + self.block, len(features))
            neighbors = nearest_nodes(features.detach(), start, stop, self.k)
            messages = relative[neighbors] + central[start:stop, None]
            parts.append(messages.amax(dim=1).relu())
        return self.norm(torch.cat(parts))


class Network(nn.Module):
    def __init__(self, config):
        super().__init__()
        w = config['edge_width']
        hidden = config['global_width']
        k, block = config['k'], config['block']
        self.first = EdgeConv(8, w, k, block)
        self.second = EdgeConv(w, w, k, block)
        self.global_branch = nn.Sequential(nn.Linear(2 * w, hidden), nn.ReLU(), nn.Linear(hidden, 2 * w))
        self.third = EdgeConv(2 * w, w, k, block)
        self.fourth = EdgeConv(w, w, k, block)
        self.head = nn.Linear(w, 1)

    def forward(self, nodes):
        first = self.first(nodes)
        second = self.second(first)
        local = torch.cat((first, second), dim=1)
        global_context = self.global_branch(local.amax(dim=0))
        return self.head(self.fourth(self.third(local + global_context))).flatten()


def feature_arrays(graph, physics, fields):
    del fields
    loads, supports, vf = physics
    values = np.zeros((len(graph.nodes), 8), dtype=np.float32)
    values[:, :2] = graph.nodes
    values[:, 2] = 2.5 / 64
    values[:, 3] = vf
    values[graph.node_ids(loads[:, :2]), 4:6] = loads[:, 2:]
    values[graph.node_ids(supports[:, :2]), 6:8] = supports[:, 2:]
    return values,


def training_stats(samples):
    squares = 0.
    count = 0
    for (x,) in samples:
        forces = x[:, 4:6].astype(np.float64)
        squares += float(np.square(forces).sum())
        count += int(np.any(forces != 0, axis=1).sum())
    if count == 0 or squares <= 0:
        raise ValueError('No nonzero forces in training data')
    return dict(force_scale=float(np.sqrt(squares / count)))


def node_tensor(arrays, stats, device):
    nodes = torch.tensor(arrays[0], device=device)
    nodes[:, 4:6] /= stats['force_scale']
    return nodes


def loss(model, graph, arrays, x, stats, device):
    target = torch.as_tensor(graph.to_nodes(x), dtype=torch.float32, device=device)
    return F.mse_loss(model(node_tensor(arrays, stats, device)).sigmoid(), target)


def predict(model, graph, arrays, stats, device):
    nodal = model(node_tensor(arrays, stats, device)).sigmoid().cpu().numpy()
    return nodal[graph.cells].mean(axis=1)
