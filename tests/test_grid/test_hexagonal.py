"""Tests for hexagonal grid utilities."""

import pytest
import numpy as np
from omics_viz.grid.hexagonal import (
    detect_hex_spacing,
    get_hex_neighbors,
    validate_hex_grid,
)


def test_detect_hex_spacing(hex_coords):
    """Test hexagonal spacing detection."""
    x, y = hex_coords

    spacing = detect_hex_spacing(x, y)

    # Should be close to 1.0 (the spacing used in fixture)
    assert 0.9 < spacing < 1.1


def test_detect_hex_spacing_scaled():
    """Test spacing detection with different scales."""
    # Create hex grid with spacing 2.0
    hex_spacing = 2.0
    rows = 5
    cols = 5

    x_coords = []
    y_coords = []

    for row in range(rows):
        for col in range(cols):
            x = col * hex_spacing
            if row % 2 == 1:
                x += hex_spacing / 2
            y = row * hex_spacing * np.sqrt(3) / 2
            x_coords.append(x)
            y_coords.append(y)

    x = np.array(x_coords)
    y = np.array(y_coords)

    spacing = detect_hex_spacing(x, y)

    assert 1.9 < spacing < 2.1


def test_get_hex_neighbors():
    """Test hex neighbor calculation."""
    x, y = 0.0, 0.0
    spacing = 1.0

    neighbor_x, neighbor_y = get_hex_neighbors(x, y, spacing)

    assert len(neighbor_x) == 6
    assert len(neighbor_y) == 6

    # Check that all neighbors are at distance ~spacing
    distances = np.sqrt(neighbor_x**2 + neighbor_y**2)
    np.testing.assert_array_almost_equal(distances, np.ones(6) * spacing, decimal=5)


def test_validate_hex_grid_valid(hex_coords):
    """Test validation of valid hex grid."""
    x, y = hex_coords
    spacing = detect_hex_spacing(x, y)

    is_valid = validate_hex_grid(x, y, spacing)

    assert is_valid


def test_validate_hex_grid_invalid():
    """Test validation of invalid (random) grid."""
    # Random points shouldn't form a hex grid
    np.random.seed(42)
    x = np.random.rand(20) * 10
    y = np.random.rand(20) * 10

    spacing = detect_hex_spacing(x, y)
    is_valid = validate_hex_grid(x, y, spacing)

    assert not is_valid


def test_validate_hex_grid_with_tolerance(hex_coords):
    """Test validation with custom tolerance."""
    x, y = hex_coords

    # Add small noise
    x_noisy = x + np.random.randn(len(x)) * 0.05
    y_noisy = y + np.random.randn(len(y)) * 0.05

    spacing = detect_hex_spacing(x_noisy, y_noisy)

    # Should be valid with generous tolerance
    assert validate_hex_grid(x_noisy, y_noisy, spacing, tolerance=0.3)

    # Might not be valid with strict tolerance
    # (depends on random noise, so we just test it doesn't crash)
    validate_hex_grid(x_noisy, y_noisy, spacing, tolerance=0.05)
