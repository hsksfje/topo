"""Build the SPhyR prompt and map its full-density reply to a META64 design."""
import json
import re

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .numerics import project
from .template import DENSITY_FILL_INSTRUCTION, GRID_BLOCK_RE, PROMPT_TEMPLATE

GRID_SIZE = 10
PROMPT_MARKER = 'Below is the input grid'
NUMBERED_ROW = re.compile(r'^\s*R(\d{1,3}):[ \t]*(.*?)\s*$', re.MULTILINE)


def build_prompt(physical, grid_size=GRID_SIZE):
    """Apply the upstream full-hard template to a P0 META64 load case."""
    row = ' '.join(['V'] * grid_size)
    numbered = grid_size == 64
    grid = '\n'.join(f'R{index:02d}: {row}' if numbered else row
                     for index in range(1, grid_size + 1))
    prompt = PROMPT_TEMPLATE.format(FILL_INSTRUCTION=DENSITY_FILL_INSTRUCTION, GRID=grid)
    case = {
        'native_grid_xy': physical['elements_xy'],
        'target_volume_fraction': physical['volume_fraction'],
        'loads': [dict(xy=xy, force_xy=force) for xy, force in
                  zip(physical['load_xy'], physical['forces'])],
        'supports': [dict(xy=xy, fixed_xy=axes) for xy, axes in
                     zip(physical['support_xy'], physical['support_axes'])],
    }
    nx, ny = physical['elements_xy']
    if (grid_size, grid_size) == (nx, ny):
        mapping = (f'Each output cell corresponds to one element of the native {nx} x {ny} grid. '
                   'The result is projected to the given physical material fraction before linear elastic evaluation. ')
    else:
        mapping = (f'The grid will be mapped to {nx} x {ny} and projected to the given physical material '
                   'fraction before linear elastic evaluation. ')
    physical_note = (
        'This META64 task specifies exact boundary nodes separately from material cells. '
        'Normalized coordinates have origin at the bottom left, x right and y up. '
        'Forces act simultaneously with their original signed components. '
        'Each fixed_xy pair indicates which translation components are fixed. '
        f'All material cells are designable. Use the whole {grid_size} x {grid_size} grid below '
        'for relative material densities, first row at the top. '
        + mapping + 'Place material to achieve low compliance at that budget.\n'
        + json.dumps(case, separators=(',', ':'), allow_nan=False) + '\n\n'
    )
    prompt = prompt.replace(PROMPT_MARKER, physical_note + PROMPT_MARKER, 1)
    if numbered:
        prompt += ('\nFor this 64-row task, keep the input row labels R01: through R64:. '
                   'Return exactly one line per label in order, with 64 numeric entries after each label. '
                   'The labels are row indexes, not cells. Stop after R64.')
    return prompt


def decode_reply(text, grid_size=GRID_SIZE):
    """Use the last SPhyR grid block and check the META64 full-density contract."""
    numbered = NUMBERED_ROW.findall(text) if grid_size == 64 else []
    if numbered:
        if [int(index) for index, _ in numbered] != list(range(1, grid_size + 1)):
            raise ValueError('Expected consecutive row labels R01 through R64 exactly once')
        grid = [line.split() for _, line in numbered]
    else:
        matches = GRID_BLOCK_RE.findall(text)
        grid = [line.split() for line in matches[-1].strip().splitlines()] if matches else []
    if len(grid) != grid_size or any(len(row) != grid_size for row in grid):
        raise ValueError(f'Expected a {grid_size} × {grid_size} grid')
    values = np.asarray(grid, dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError('Density values must be finite and in [0, 1]')
    return values


def initialize(model, coarse_density):
    """Map cell-centered densities onto the fine grid and hit the physical VF."""
    values = np.asarray(coarse_density, dtype=float)
    native_shape = (model.ny, model.nx)
    if values.shape not in ((GRID_SIZE, GRID_SIZE), native_shape) or not np.isfinite(values).all():
        raise ValueError('Invalid coarse density grid')
    if np.any((values < 0) | (values > 1)):
        raise ValueError('Density values must be in [0, 1]')
    if values.shape == native_shape:
        return project(model, values.ravel(order='F'))
    axis = (np.arange(GRID_SIZE) + .5) / GRID_SIZE
    fine_centers = np.c_[1 - model.centers[:, 1] / model.ny, model.centers[:, 0] / model.nx]
    interpolate = RegularGridInterpolator((axis, axis), values)
    return project(model, interpolate(np.clip(fine_centers, axis[0], axis[-1])))
