"""Hexagonal grid utilities for spatial data."""

import numpy as np
from scipy.spatial import KDTree
from typing import Tuple


def detect_hex_spacing(x: np.ndarray, y: np.ndarray) -> float:
    """
    Detect hexagonal grid spacing from point coordinates.

    Uses nearest neighbor distances to estimate the characteristic
    spacing of a regular hexagonal grid.

    Parameters
    ----------
    x : np.ndarray
        X coordinates of points
    y : np.ndarray
        Y coordinates of points

    Returns
    -------
    spacing : float
        Estimated hexagonal grid spacing

    Notes
    -----
    For a regular hexagonal grid, points have 6 nearest neighbors.
    The spacing is estimated as the median of nearest neighbor distances.
    """
    # Stack coordinates
    coords = np.column_stack([x, y])

    # Build KD-tree for efficient nearest neighbor search
    tree = KDTree(coords)

    # Query for 2 nearest neighbors (first is self, second is nearest neighbor)
    distances, _ = tree.query(coords, k=2)

    # Get nearest neighbor distances (excluding self)
    nn_distances = distances[:, 1]

    # Use median as robust estimate of spacing
    spacing = np.median(nn_distances)

    return spacing


def get_hex_neighbors(x: np.ndarray, y: np.ndarray, spacing: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get expected neighbor positions for a hexagonal grid.

    Parameters
    ----------
    x : float
        X coordinate of center point
    y : float
        Y coordinate of center point
    spacing : float
        Hexagonal grid spacing

    Returns
    -------
    neighbor_x : np.ndarray
        X coordinates of 6 neighbors
    neighbor_y : np.ndarray
        Y coordinates of 6 neighbors

    Notes
    -----
    For a regular hexagonal grid with flat-top orientation, the 6 neighbors
    are located at angles 0°, 60°, 120°, 180°, 240°, 300° from the center.
    """
    # Angles for 6 neighbors (in radians)
    angles = np.array([0, np.pi/3, 2*np.pi/3, np.pi, 4*np.pi/3, 5*np.pi/3])

    # Calculate neighbor positions
    neighbor_x = x + spacing * np.cos(angles)
    neighbor_y = y + spacing * np.sin(angles)

    return neighbor_x, neighbor_y


def validate_hex_grid(x: np.ndarray, y: np.ndarray, spacing: float, tolerance: float = 0.2) -> bool:
    """
    Validate that points form a regular hexagonal grid.

    Parameters
    ----------
    x : np.ndarray
        X coordinates of points
    y : np.ndarray
        Y coordinates of points
    spacing : float
        Expected hexagonal grid spacing
    tolerance : float, optional
        Relative tolerance for spacing variation (default 0.2 = 20%)

    Returns
    -------
    is_valid : bool
        True if points form a regular hexagonal grid within tolerance

    Notes
    -----
    Checks that nearest neighbor distances are consistent with the
    expected spacing within the specified tolerance.
    """
    # Stack coordinates
    coords = np.column_stack([x, y])

    # Build KD-tree
    tree = KDTree(coords)

    # Query for 7 nearest neighbors (self + 6 neighbors)
    # Some boundary points may have fewer neighbors
    k = min(7, len(coords))
    distances, _ = tree.query(coords, k=k)

    # Get nearest neighbor distances (excluding self)
    nn_distances = distances[:, 1:k]

    # Calculate relative deviation from expected spacing
    deviations = np.abs(nn_distances - spacing) / spacing

    # Check if most distances are within tolerance
    within_tolerance = np.sum(deviations < tolerance) / deviations.size

    # Consider valid if at least 80% of distances are within tolerance
    is_valid = within_tolerance > 0.8

    return is_valid
