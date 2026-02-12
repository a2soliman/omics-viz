"""Interpolation from hexagonal to square grids."""

import numpy as np
from scipy.interpolate import griddata
from typing import Tuple, Optional, Literal


def interpolate_to_grid(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    method: Literal['nearest', 'linear', 'cubic'] = 'linear',
    resolution: Optional[float] = None,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    fill_value: float = np.nan,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Interpolate scattered hexagonal data to a regular square grid.

    Parameters
    ----------
    x : np.ndarray
        X coordinates of input points (1D array)
    y : np.ndarray
        Y coordinates of input points (1D array)
    values : np.ndarray
        Values at input points (1D array)
    method : {'nearest', 'linear', 'cubic'}, default 'linear'
        Interpolation method:
        - 'nearest': Nearest neighbor (use for categorical data)
        - 'linear': Bilinear interpolation
        - 'cubic': Cubic interpolation
    resolution : float, optional
        Target grid spacing. If None, automatically determined from hex spacing
    bounds : tuple of (xmin, xmax, ymin, ymax), optional
        Bounds for output grid. If None, uses data extent
    fill_value : float, default np.nan
        Value to use for points outside convex hull of input points

    Returns
    -------
    grid_x : np.ndarray
        2D array of x coordinates for output grid
    grid_y : np.ndarray
        2D array of y coordinates for output grid
    grid_values : np.ndarray
        2D array of interpolated values

    Notes
    -----
    For best results with hexagonal data, the resolution should be 1.5-2x
    finer than the hexagonal spacing to avoid aliasing.
    """
    # Validate inputs
    if len(x) != len(y) or len(x) != len(values):
        raise ValueError("x, y, and values must have the same length")

    # Remove NaN values
    mask = ~(np.isnan(x) | np.isnan(y) | np.isnan(values))
    x = x[mask]
    y = y[mask]
    values = values[mask]

    if len(x) == 0:
        raise ValueError("No valid data points after removing NaNs")

    # Determine bounds
    if bounds is None:
        xmin, xmax = x.min(), x.max()
        ymin, ymax = y.min(), y.max()
    else:
        xmin, xmax, ymin, ymax = bounds

    # Determine resolution
    if resolution is None:
        # Auto-detect from spacing
        from .hexagonal import detect_hex_spacing
        hex_spacing = detect_hex_spacing(x, y)
        # Use 1.5x sampling rate (resolution = spacing / 1.5)
        resolution = hex_spacing / 1.5

    # Create target grid
    n_x = int(np.ceil((xmax - xmin) / resolution)) + 1
    n_y = int(np.ceil((ymax - ymin) / resolution)) + 1

    # Create meshgrid
    x_grid = np.linspace(xmin, xmax, n_x)
    y_grid = np.linspace(ymin, ymax, n_y)
    grid_x, grid_y = np.meshgrid(x_grid, y_grid)

    # Stack input coordinates
    points = np.column_stack([x, y])

    # Interpolate
    grid_values = griddata(
        points,
        values,
        (grid_x, grid_y),
        method=method,
        fill_value=fill_value,
    )

    return grid_x, grid_y, grid_values


def calculate_optimal_resolution(hex_spacing: float, sampling_rate: float = 1.5) -> float:
    """
    Calculate optimal grid resolution for interpolation.

    Parameters
    ----------
    hex_spacing : float
        Hexagonal grid spacing
    sampling_rate : float, default 1.5
        Oversampling rate relative to hex spacing
        Higher values give smoother results but larger output

    Returns
    -------
    resolution : float
        Target grid spacing for interpolation

    Notes
    -----
    A sampling rate of 1.5-2.0 is recommended to avoid aliasing while
    keeping output size reasonable.
    """
    return hex_spacing / sampling_rate


def get_grid_bounds(
    x: np.ndarray,
    y: np.ndarray,
    padding: float = 0.0,
) -> Tuple[float, float, float, float]:
    """
    Get bounds for interpolation grid with optional padding.

    Parameters
    ----------
    x : np.ndarray
        X coordinates
    y : np.ndarray
        Y coordinates
    padding : float, default 0.0
        Relative padding to add around data (0.1 = 10% padding)

    Returns
    -------
    xmin, xmax, ymin, ymax : tuple of float
        Bounds for grid
    """
    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()

    if padding > 0:
        x_range = xmax - xmin
        y_range = ymax - ymin
        xmin -= padding * x_range
        xmax += padding * x_range
        ymin -= padding * y_range
        ymax += padding * y_range

    return xmin, xmax, ymin, ymax


def mask_outside_hull(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    grid_values: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    buffer: float = 0.0,
) -> np.ndarray:
    """
    Mask grid values outside the convex hull of input points.

    Parameters
    ----------
    grid_x : np.ndarray
        2D array of grid x coordinates
    grid_y : np.ndarray
        2D array of grid y coordinates
    grid_values : np.ndarray
        2D array of grid values
    x : np.ndarray
        X coordinates of input points
    y : np.ndarray
        Y coordinates of input points
    buffer : float, default 0.0
        Buffer distance to expand hull

    Returns
    -------
    masked_values : np.ndarray
        Grid values with points outside hull set to NaN
    """
    from scipy.spatial import ConvexHull, Delaunay

    # Create convex hull
    points = np.column_stack([x, y])
    hull = ConvexHull(points)

    # Create Delaunay triangulation for point-in-hull test
    delaunay = Delaunay(points[hull.vertices])

    # Test grid points
    grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    inside = delaunay.find_simplex(grid_points) >= 0

    # Reshape to grid
    inside_grid = inside.reshape(grid_x.shape)

    # Apply mask
    masked_values = grid_values.copy()
    masked_values[~inside_grid] = np.nan

    return masked_values
