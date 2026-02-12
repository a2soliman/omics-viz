"""Plotting functions for spatial omics data visualization."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from typing import Optional, Tuple, List
import warnings


def plot_spatial_data(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    title: Optional[str] = None,
    cmap: str = 'viridis',
    figsize: Tuple[float, float] = (10, 8),
    show_colorbar: bool = True,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    **kwargs,
) -> Tuple[Figure, Axes]:
    """
    Plot spatial data as scatter plot.

    Parameters
    ----------
    x : np.ndarray
        X coordinates
    y : np.ndarray
        Y coordinates
    values : np.ndarray
        Values to plot
    title : str, optional
        Plot title
    cmap : str, default 'viridis'
        Colormap name
    figsize : tuple, default (10, 8)
        Figure size
    show_colorbar : bool, default True
        Whether to show colorbar
    vmin, vmax : float, optional
        Color scale limits
    **kwargs
        Additional arguments passed to scatter

    Returns
    -------
    fig : Figure
        Matplotlib figure
    ax : Axes
        Matplotlib axes
    """
    fig, ax = plt.subplots(figsize=figsize)

    scatter = ax.scatter(
        x, y, c=values,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        **kwargs,
    )

    if show_colorbar:
        plt.colorbar(scatter, ax=ax)

    if title:
        ax.set_title(title)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_aspect('equal')
    plt.tight_layout()

    return fig, ax


def plot_interpolation_comparison(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    grids: dict,
    titles: Optional[List[str]] = None,
    cmap: str = 'viridis',
    figsize: Optional[Tuple[float, float]] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> Tuple[Figure, np.ndarray]:
    """
    Plot comparison of multiple interpolation methods side by side.

    Parameters
    ----------
    grid_x : np.ndarray
        2D array of x coordinates
    grid_y : np.ndarray
        2D array of y coordinates
    grids : dict
        Dictionary mapping method names to 2D grid arrays
    titles : list of str, optional
        Custom titles for each subplot
    cmap : str, default 'viridis'
        Colormap name
    figsize : tuple, optional
        Figure size. If None, auto-calculated
    vmin, vmax : float, optional
        Shared color scale limits

    Returns
    -------
    fig : Figure
        Matplotlib figure
    axes : np.ndarray
        Array of matplotlib axes
    """
    n_methods = len(grids)

    if figsize is None:
        figsize = (6 * n_methods, 5)

    fig, axes = plt.subplots(1, n_methods, figsize=figsize)

    if n_methods == 1:
        axes = [axes]

    # Calculate shared vmin/vmax if not provided
    if vmin is None or vmax is None:
        all_values = np.concatenate([g.ravel() for g in grids.values()])
        all_values = all_values[~np.isnan(all_values)]
        if vmin is None:
            vmin = all_values.min()
        if vmax is None:
            vmax = all_values.max()

    extent = [grid_x.min(), grid_x.max(), grid_y.min(), grid_y.max()]

    for idx, (method, grid_values) in enumerate(grids.items()):
        ax = axes[idx]

        im = ax.imshow(
            grid_values,
            extent=extent,
            origin='lower',
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )

        if titles and idx < len(titles):
            ax.set_title(titles[idx])
        else:
            ax.set_title(method.capitalize())

        ax.set_xlabel('X')
        ax.set_ylabel('Y')

        plt.colorbar(im, ax=ax)

    plt.tight_layout()
    return fig, axes


def plot_hex_grid_overlay(
    x: np.ndarray,
    y: np.ndarray,
    values: Optional[np.ndarray] = None,
    hex_spacing: Optional[float] = None,
    figsize: Tuple[float, float] = (10, 8),
    show_hex_centers: bool = True,
    show_hex_edges: bool = False,
    cmap: str = 'viridis',
    **kwargs,
) -> Tuple[Figure, Axes]:
    """
    Plot hexagonal grid with optional overlay.

    Parameters
    ----------
    x : np.ndarray
        X coordinates of hex centers
    y : np.ndarray
        Y coordinates of hex centers
    values : np.ndarray, optional
        Values to color hexagons
    hex_spacing : float, optional
        Hexagonal spacing for drawing hexagons
    figsize : tuple, default (10, 8)
        Figure size
    show_hex_centers : bool, default True
        Whether to show center points
    show_hex_edges : bool, default False
        Whether to draw hexagon edges
    cmap : str, default 'viridis'
        Colormap name
    **kwargs
        Additional arguments

    Returns
    -------
    fig : Figure
        Matplotlib figure
    ax : Axes
        Matplotlib axes
    """
    from matplotlib.patches import RegularPolygon
    from matplotlib.collections import PatchCollection

    fig, ax = plt.subplots(figsize=figsize)

    if show_hex_edges and hex_spacing is not None:
        # Create hexagon patches
        patches = []
        for xi, yi in zip(x, y):
            hexagon = RegularPolygon(
                (xi, yi),
                numVertices=6,
                radius=hex_spacing / np.sqrt(3),
                orientation=0,
                facecolor='none',
                edgecolor='gray',
                linewidth=0.5,
            )
            patches.append(hexagon)

        collection = PatchCollection(patches, match_original=True)
        ax.add_collection(collection)

    if show_hex_centers:
        if values is not None:
            scatter = ax.scatter(x, y, c=values, cmap=cmap, **kwargs)
            plt.colorbar(scatter, ax=ax)
        else:
            ax.scatter(x, y, **kwargs)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_aspect('equal')
    plt.tight_layout()

    return fig, ax


def plot_histogram(
    values: np.ndarray,
    title: Optional[str] = None,
    xlabel: str = 'Value',
    bins: int = 50,
    figsize: Tuple[float, float] = (8, 5),
) -> Tuple[Figure, Axes]:
    """
    Plot histogram of values.

    Parameters
    ----------
    values : np.ndarray
        Values to plot
    title : str, optional
        Plot title
    xlabel : str, default 'Value'
        X-axis label
    bins : int, default 50
        Number of histogram bins
    figsize : tuple, default (8, 5)
        Figure size

    Returns
    -------
    fig : Figure
        Matplotlib figure
    ax : Axes
        Matplotlib axes
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Remove NaN values
    values_clean = values[~np.isnan(values)]

    ax.hist(values_clean, bins=bins, edgecolor='black', alpha=0.7)

    if title:
        ax.set_title(title)

    ax.set_xlabel(xlabel)
    ax.set_ylabel('Count')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    return fig, ax


def create_colormap_legend(
    cmap_name: str,
    vmin: float,
    vmax: float,
    label: str = '',
    figsize: Tuple[float, float] = (6, 1),
    orientation: str = 'horizontal',
) -> Tuple[Figure, Axes]:
    """
    Create a standalone colormap legend.

    Parameters
    ----------
    cmap_name : str
        Name of colormap
    vmin : float
        Minimum value
    vmax : float
        Maximum value
    label : str, default ''
        Label for colorbar
    figsize : tuple, default (6, 1)
        Figure size
    orientation : str, default 'horizontal'
        Colorbar orientation

    Returns
    -------
    fig : Figure
        Matplotlib figure
    ax : Axes
        Matplotlib axes
    """
    import matplotlib as mpl

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_visible(False)

    cmap = plt.get_cmap(cmap_name)
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=ax,
        orientation=orientation,
        label=label,
    )

    plt.tight_layout()
    return fig, ax
