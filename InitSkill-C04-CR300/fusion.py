"""Render a multi-reference, spatially varying initialization recipe."""
import numpy as np
from scipy.ndimage import gaussian_filter

from initskill.methods.report07_complete_v1.actions import project
from initskill.methods.report07_complete_v1.common import keys, number

GRID = 8
STRENGTHS = {'weak': .10, 'medium': .25, 'strong': .40}
C30 = 'COARSE30_MPC'
STRESS = 'STRESS_TRAJ_B025'
PROMPT = """你为同一工况设计 SIMP/OC 的密度初态。参考场均来自当前工况。
观察各方法对主干、载荷接入、支承连接与汇合区的不同处理，再决定保留或重组。
输出单个 JSON 对象 {"candidates":[方案,...]}，数量由 count 指定。每个方案是
{"base":"参考名","strength":"weak|medium|strong","regions":[{"source":"参考名","box":[x0,y0,x1,y1],"weight":1.0}],
"links":[{"a":[x,y],"b":[x,y],"width":0.08,"delta":0.2}],
"patches":[{"xy":[x,y],"radius":0.12,"delta":-0.15}],"reason":"简述各区域如何传力"}。
坐标归一化，原点左下。摘要行从下到上。box 表示该区域引入另一参考，weight 在[0.1,1]。
可同时替换多个区域、正向加连接、负向降低线段密度或移动材料。最多6区域、4连接、4圆形软补丁。
线宽[0.03,0.30]，补丁半径[0.04,0.35]，delta 在[-0.4,0.4]。不可修改真实载荷、支承和体积。
可用空列表保留原图。如生成两份方案，应是不同的传力重组。程序负责等体积校准，
强度决定相对所选 base 最多搬移的材料比例，分别为10%、25%、40%。"""


def xy(value):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError('Expected two normalized coordinates')
    return np.array([number(item, 0, 1) for item in value])


def bounded_list(value, limit):
    if not isinstance(value, list) or len(value) > limit:
        raise ValueError('Invalid recipe action count')
    return value


def validate(recipe, available):
    keys(recipe, ('base', 'strength', 'regions', 'links', 'patches', 'reason'))
    if recipe['base'] not in available or recipe['strength'] not in STRENGTHS:
        raise ValueError('Unknown source or transfer limit')
    if not isinstance(recipe['reason'], str) or len(recipe['reason']) > 600:
        raise ValueError('Invalid reason')
    for region in bounded_list(recipe['regions'], 6):
        keys(region, ('source', 'box', 'weight'))
        if region['source'] not in available or not isinstance(region['box'], list) or len(region['box']) != 4:
            raise ValueError('Invalid region')
        lower, upper = xy(region['box'][:2]), xy(region['box'][2:])
        if np.any(upper - lower < .049):
            raise ValueError('Region has zero or insufficient area')
        number(region['weight'], .1, 1)
    for link in bounded_list(recipe['links'], 4):
        keys(link, ('a', 'b', 'width', 'delta'))
        if np.linalg.norm(xy(link['b']) - xy(link['a'])) < .025:
            raise ValueError('Link has insufficient length')
        number(link['width'], .03, .30)
        number(link['delta'], -.4, .4)
    for patch in bounded_list(recipe['patches'], 4):
        keys(patch, ('xy', 'radius', 'delta'))
        xy(patch['xy'])
        number(patch['radius'], .04, .35)
        number(patch['delta'], -.4, .4)
    return recipe


def cell_centers(model):
    return model.centers / [model.nx, model.ny]


def summarize_fields(model, fields):
    indices = np.minimum((cell_centers(model) * GRID).astype(int), GRID - 1)
    counts = np.zeros((GRID, GRID), dtype=int)
    np.add.at(counts, (indices[:, 1], indices[:, 0]), 1)
    summaries = {}
    for name, x in fields.items():
        bins = np.zeros((GRID, GRID))
        np.add.at(bins, (indices[:, 1], indices[:, 0]), physical_density(model, x))
        summaries[name] = (bins / np.maximum(counts, 1)).round(3).tolist()
    return summaries


def physical_density(model, x):
    return np.asarray(model.H @ x).ravel() / model.Hs


def material_change(model, before, after):
    return float(np.mean(np.abs(physical_density(model, after - before))) / (2 * model.target))


def finish(model, field, base, strength):
    candidate = project(model, field)
    before = material_change(model, base, candidate)
    fraction = min(1., STRENGTHS[strength] / max(before, 1e-30))
    x = base + fraction * (candidate - base)
    if abs(float(np.mean(physical_density(model, x))) - model.target) > 1e-8:
        raise ValueError('Physical volume mismatch after fusion')
    return x, dict(material_moved=before * fraction, requested_material_moved=before,
                   effective_amplitude=fraction)


def render(model, fields, recipe):
    validate(recipe, fields)
    base = fields[recipe['base']]
    if not any(recipe[k] for k in ('regions', 'links', 'patches')):
        return base.copy(), dict(material_moved=0., requested_material_moved=0., effective_amplitude=1.)
    centers = cell_centers(model)
    # Smooth regional weights are accumulated before mixing, so region order is irrelevant.
    contributions = {name: np.zeros_like(base) for name in fields}
    total = np.zeros_like(base)
    for region in recipe['regions']:
        low, high = np.array(region['box'][:2]), np.array(region['box'][2:])
        distance = np.minimum(centers - low, high - centers).min(axis=1)
        weight = region['weight'] * np.clip(.5 + distance / .07, 0, 1)
        contributions[region['source']] += weight
        total += weight
    contributions[recipe['base']] += np.maximum(1 - total, 0)
    field = sum(contributions[name] * x for name, x in fields.items()) / np.maximum(1, total)
    for link in recipe['links']:
        start, end = xy(link['a']), xy(link['b'])
        delta = end - start
        rel = centers - start
        along = np.clip((rel @ delta) / (delta @ delta), 0, 1)
        dist = np.linalg.norm(rel - along[:, None] * delta, axis=1)
        field += link['delta'] * np.exp(-.5 * (dist / (link['width']/2))**2)
    for patch in recipe['patches']:
        dist = np.linalg.norm(centers - xy(patch['xy']), axis=1)
        field += patch['delta'] * np.exp(-.5 * (dist / patch['radius'])**2)
    return finish(model, field, base, recipe['strength'])


def deterministic(model, fields, base_name):
    """Cellwise source selection from coarse local evidence, with smooth transitions."""
    base = fields[base_name]
    names = list(fields)
    density = np.stack([physical_density(model, fields[name]) for name in names])
    shape = (model.ny, model.nx)
    scores = np.stack([gaussian_filter(a.reshape(shape, order='F'), model.nx * .055)
                       .ravel(order='F') for a in density])
    # Prefer the base where the smoothed support for competing paths is close.
    scores[names.index(base_name)] += .09
    winner = np.argmax(scores, axis=0)
    weights = np.stack([gaussian_filter((winner == i).reshape(shape, order='F').astype(float),
                                       model.nx * .025).ravel(order='F')
                        for i in range(len(names))])
    field = sum(weights[i] * fields[name] for i, name in enumerate(names))
    return finish(model, field, base, 'medium')
