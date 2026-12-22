import matplotlib.pyplot as plt
import numpy as np

from speckle import to_db


BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, SECONDARY, MUTED, GRID, AXIS, SURFACE = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'


def style() -> None:
    plt.rcParams.update(
        {
            'figure.facecolor': SURFACE,
            'axes.facecolor': SURFACE,
            'savefig.facecolor': SURFACE,
            'font.family': 'sans-serif',
            'font.size': 10,
            'text.color': INK,
            'axes.labelcolor': SECONDARY,
            'axes.edgecolor': AXIS,
            'axes.titlesize': 11,
            'axes.titleweight': 'bold',
            'axes.titlelocation': 'left',
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.grid': False,
            'grid.color': GRID,
            'grid.linewidth': 0.8,
            'xtick.color': MUTED,
            'ytick.color': MUTED,
            'legend.frameon': False,
            'lines.linewidth': 2,
        }
    )


def show_db(ax: plt.Axes, intensity: np.ndarray, title: str, limits: tuple[float, float]) -> plt.matplotlib.image.AxesImage:
    image = ax.imshow(to_db(intensity), cmap='gray', vmin=limits[0], vmax=limits[1], interpolation='nearest')
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return image


def show_ratio(
    ax: plt.Axes, noisy: np.ndarray, despeckled: np.ndarray, title: str, limit: float = 6.0
) -> plt.matplotlib.image.AxesImage:
    image = ax.imshow(to_db(noisy / despeckled), cmap='RdBu_r', vmin=-limit, vmax=limit, interpolation='nearest')
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return image


def bars(ax: plt.Axes, labels: list[str], values: list[float], unit: str, title: str) -> None:
    positions = np.arange(len(labels))[::-1]
    ax.barh(positions, values, height=0.5, color=BLUE)
    [
        ax.text(value, position, f'  {value:.2f} {unit}', va='center', color=INK)
        for position, value in zip(positions, values)
    ]
    ax.set_yticks(positions, labels, color=INK)
    ax.set_xlim(0, max(values) * 1.25)
    ax.set_xticks([])
    ax.spines['bottom'].set_visible(False)
    ax.tick_params(left=False)
    ax.set_title(title)


def spread(values: list[float], gap: float) -> list[float]:
    placed = []
    for value in sorted(values):
        placed.append(max(value, placed[-1] + gap) if placed else value)
    return placed


def block_origins(shape: tuple[int, int], block_size: int) -> list[tuple[int, int]]:
    return [(row, col) for row in range(0, shape[0], block_size) for col in range(0, shape[1], block_size)]


def draw_blocks(ax: plt.Axes, shape: tuple[int, int], block_size: int, halo: int, highlight: int = 0) -> None:
    origins = block_origins(shape, block_size)
    for row, col in origins:
        size = (min(block_size, shape[1] - col), min(block_size, shape[0] - row))
        ax.add_patch(plt.Rectangle((col, row), *size, fill=False, edgecolor=SURFACE, linewidth=1))
    row, col = origins[highlight]
    top, left = max(row - halo, 0), max(col - halo, 0)
    bottom, right = min(row + block_size + halo, shape[0]), min(col + block_size + halo, shape[1])
    kept = (min(block_size, shape[1] - col), min(block_size, shape[0] - row))
    ax.add_patch(plt.Rectangle((left, top), right - left, bottom - top, fill=False, edgecolor=ORANGE, linewidth=2))
    ax.add_patch(plt.Rectangle((col, row), *kept, fill=False, edgecolor=BLUE, linewidth=2))
