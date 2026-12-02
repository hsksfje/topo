"""Density figures using the workspace report convention."""
import numpy as np
from .locking import atomic_replace


def draw(path, density, p, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.0, 3.0), layout='constrained')
    picture = ax.imshow(density, origin='upper', extent=(0, 1, 0, 1), vmin=0, vmax=1, cmap='Greys')
    for xy, force in zip(p['load_xy'], p['forces']):
        vx, vy = np.asarray(force) / np.linalg.norm(force) * 0.12
        ax.quiver(*xy, vx, vy, color='#be2b32', angles='xy', scale_units='xy',
                  scale=1, width=.012)
    for (x, y), (fix_x, fix_y) in zip(p['support_xy'], p['support_axes']):
        ax.scatter(x, y, color='#1868aa', marker='s' if fix_x and fix_y else ('<' if fix_x else '^'), s=23)
    ax.set(xlim=(-.09, 1.09), ylim=(-.09, 1.09), title=title)
    ax.set_axis_off()
    fig.colorbar(picture, ax=ax, shrink=.73)
    temporary = path.with_suffix('.tmp.png')
    fig.savefig(temporary, dpi=113)
    plt.close(fig)
    atomic_replace(temporary,path)
