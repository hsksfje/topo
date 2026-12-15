"""GCN/TopK graph encoder which generates a Fourier-coordinate density MLP."""
import math

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F

METHOD = 'GNN-INR'
DEFAULTS = dict(epochs=200, rate=5e-4, betas=[.5, .999], decay_every=20, gamma=.9,
                batch=1, seed=20261215, fourier=128, mlp_width=256, query_chunk=2048)
SMOKE = dict(DEFAULTS, epochs=1, fourier=16, mlp_width=32)
REQUIRES_FE = True


def with_loops(adjacency):
    loops = sparse.eye(adjacency.shape[0], format='csr', dtype=adjacency.dtype)
    return adjacency.maximum(loops)


def normalized_tensor(adjacency, features):
    adjacency = with_loops(adjacency).tocoo()
    inverse_degree = 1. / np.sqrt(np.bincount(adjacency.row, minlength=adjacency.shape[0]))
    weights = inverse_degree[adjacency.row] * inverse_degree[adjacency.col]
    indices = torch.as_tensor(np.stack((adjacency.row, adjacency.col)), dtype=torch.long, device=features.device)
    values = torch.as_tensor(weights, dtype=features.dtype, device=features.device)
    return torch.sparse_coo_tensor(indices, values, adjacency.shape).coalesce()


class GCN(nn.Module):
    def __init__(self, incoming, width):
        super().__init__()
        self.linear = nn.Linear(incoming, width)
        self.norm = nn.BatchNorm1d(width)
        self.activation = nn.PReLU(width)

    def forward(self, features, adjacency):
        neighbors = torch.sparse.mm(normalized_tensor(adjacency, features), features)
        return self.activation(self.norm(self.linear(neighbors)))


def pool_features(features, projection):
    scoring = features @ F.normalize(projection, dim=0)
    selected = scoring.topk((len(features) + 1) // 2).indices
    return features[selected] * scoring[selected, None].tanh(), selected.detach().cpu().numpy()



class Network(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.first = GCN(7, 14)
        self.second = GCN(14, 28)
        self.pool1 = nn.Parameter(torch.empty(14))
        self.pool2 = nn.Parameter(torch.empty(28))
        nn.init.normal_(self.pool1)
        nn.init.normal_(self.pool2)
        count, width = config['fourier'], config['mlp_width']
        self.register_buffer('frequencies', 20 * torch.randn(2, count))
        self.dims = (count * 2 + 5, width, width, width, 1)
        self.sizes = tuple(a * b for a, b in zip(self.dims, self.dims[1:]))
        self.weights = nn.Linear(43, sum(self.sizes))
        self.biases = nn.ParameterList(nn.Parameter(torch.zeros(w)) for w in self.dims[1:])
        self.norms = nn.ModuleList(nn.BatchNorm1d(width) for _ in range(3))
        self.activations = nn.ModuleList(nn.PReLU(width) for _ in range(3))
        self.query_chunk = config['query_chunk']

    def encode(self, nodes, graph, vf):
        first, selected = pool_features(self.first(nodes, graph.adjacency), self.pool1)
        adjacency = graph.two_hop[selected][:, selected]
        second, _ = pool_features(self.second(first, adjacency), self.pool2)
        summary = torch.cat((first.mean(0), second.mean(0), nodes.new_tensor([vf])))
        blocks = self.weights(summary).split(self.sizes)
        return tuple(block.reshape(incoming, outgoing) / math.sqrt(incoming)
                     for block, incoming, outgoing in zip(blocks, self.dims, self.dims[1:]))

    def query(self, points, weights, chunk):
        outputs = []
        for part in points.split(chunk):
            phase = 2 * math.pi * (part[:, :2] @ self.frequencies)
            features = torch.cat((phase.sin(), phase.cos(), part[:, 2:]), dim=1)
            for weight, bias, norm, activation in zip(weights, self.biases, self.norms, self.activations):
                features = activation(norm(features @ weight + bias))
            outputs.append((features @ weights[-1] + self.biases[-1]).flatten())
        return torch.cat(outputs)


def feature_arrays(graph, physics, fields):
    displacement, cell_stress = fields
    vf = physics[2]
    node_stress = graph.to_nodes(cell_stress)
    center_displacement = displacement[graph.cells].mean(axis=1)
    nodes = np.column_stack((graph.nodes * .5, displacement, node_stress))
    cells = np.column_stack((graph.centers * .5, center_displacement, cell_stress))
    return nodes.astype(np.float32), cells.astype(np.float32), float(vf)


def training_stats(samples):
    sums = np.zeros(5, dtype=np.float64)
    squares = np.zeros(5, dtype=np.float64)
    count = 0
    for nodes, _, _ in samples:
        physical = nodes[:, 2:].astype(np.float64)
        sums += physical.sum(axis=0)
        squares += np.square(physical).sum(axis=0)
        count += len(nodes)
    mean = sums / count
    scale = np.sqrt(np.maximum(squares / count - mean**2, 1e-24))
    return dict(mean=mean.tolist(), scale=scale.tolist())


def logits(model, graph, arrays, stats, device, *, batched_query):
    nodes, points, vf = arrays
    mean = torch.tensor(stats['mean'], dtype=torch.float32, device=device)
    scale = torch.tensor(stats['scale'], dtype=torch.float32, device=device)
    nodes = torch.tensor(nodes, device=device)
    points = torch.tensor(points, device=device)
    nodes[:, 2:] = (nodes[:, 2:] - mean) / scale
    points[:, 2:] = (points[:, 2:] - mean) / scale
    weights = model.encode(nodes, graph, vf)
    chunk = model.query_chunk if batched_query else len(points)
    return model.query(points, weights, chunk)


def loss(model, graph, arrays, x, stats, device):
    prediction = logits(model, graph, arrays, stats, device, batched_query=False)
    return F.binary_cross_entropy_with_logits(prediction, torch.as_tensor(x, device=device))


def predict(model, graph, arrays, stats, device):
    return logits(model, graph, arrays, stats, device, batched_query=True).sigmoid().cpu().numpy()
