"""Full-density template and grid extractor from SPhyR f8cc1a8."""

import re

PROMPT_TEMPLATE = """You are given a structural material distribution represented as a grid. Each cell can have one of the following states:
- 'L' indicates applied load.
- 'V' indicates void.
- 'S' indicates support.

The goal is to predict the correct material distribution by filling in all {FILL_INSTRUCTION}, based on the surrounding structure and implicit physical reasoning (such as load paths, supports, and forces).

Important: The completed structure should use as little material as possible while remaining stable and plausible for carrying the applied forces. Minimize material usage unless necessary for structural support.

Below is the input grid with masked regions:

{GRID}

Please output the completed grid by replacing all {FILL_INSTRUCTION}.
Maintain the same format as the input: one row per line, cells separated by spaces, and the total number of rows and columns unchanged.
Return only the completed grid without any additional explanation."""

DENSITY_FILL_INSTRUCTION = (
    "'V' cells with a floating point number between 0 and 1, with one decimal "
    "place (e.g., 0.0, 0.1, 0.2, ..., 1.0)"
)

GRID_BLOCK_RE = re.compile(
    r"(?:^|\n)(?:[0-9LVSlvs\.]+(?:\s+[0-9LVSlvs\.]+)+\s*\n?)+", re.MULTILINE
)
