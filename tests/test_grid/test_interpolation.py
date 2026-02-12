"""Tests for interpolation functionality."""

import pytest
import numpy as np
from omics_viz.grid.interpolation import (
    interpolate_to_grid,
    calculate_optimal_resolution,
    get_grid_bounds,
    mask_outside_hull,
)


def test_interpolate_to_grid_linear(sample_continuous_data):
    """Test linear interpolation."""
    x, y, values = sample_continuous_data

    grid_x, grid_y, grid_values = interpolate_to_grid(
        x, y, values,
        method='linear',
        resolution=0.5,
    )

    assert grid_x.ndim == 2
    assert grid_y.ndim == 2
    assert grid_values.ndim == 2
    assert grid_x.shape == grid_y.shape == grid_values.shape


def test_interpolate_to_grid_nearest(sample_categorical_data):
    """Test nearest neighbor interpolation."""
    x, y, values = sample_categorical_data

    grid_x, grid_y, grid_values = interpolate_to_grid(
        x, y, values,
        method='nearest',
        resolution=0.5,
    )

    # Check that output values are from input values (for nearest)
    unique_input = set(values)
    unique_output = set(grid_values[~np.isnan(grid_values)])
    assert unique_output.issubset(unique_input)


def test_interpolate_to_grid_cubic(sample_continuous_data):
    """Test cubic interpolation."""
    x, y, values = sample_continuous_data

    grid_x, grid_y, grid_values = interpolate_to_grid(
        x, y, values,
        method='cubic',
        resolution=0.5,
    )

    assert grid_values.ndim == 2
    # Cubic can produce values outside input range
    assert not np.all(np.isnan(grid_values))


def test_interpolate_to_grid_auto_resolution(sample_continuous_data):
    """Test interpolation with auto resolution."""
    x, y, values = sample_continuous_data

    grid_x, grid_y, grid_values = interpolate_to_grid(
        x, y, values,
        method='linear',
    )

    # Should produce reasonable grid
    assert grid_values.shape[0] > 5
    assert grid_values.shape[1] > 5


def test_interpolate_to_grid_custom_bounds(sample_continuous_data):
    """Test interpolation with custom bounds."""
    x, y, values = sample_continuous_data

    bounds = (0, 10, 0, 10)

    grid_x, grid_y, grid_values = interpolate_to_grid(
        x, y, values,
        method='linear',
        resolution=1.0,
        bounds=bounds,
    )

    assert grid_x.min() >= bounds[0]
    assert grid_x.max() <= bounds[1]
    assert grid_y.min() >= bounds[2]
    assert grid_y.max() <= bounds[3]


def test_interpolate_to_grid_with_nans(sample_continuous_data):
    """Test interpolation with NaN values in input."""
    x, y, values = sample_continuous_data

    # Add some NaNs
    values = values.copy()
    values[0] = np.nan
    values[5] = np.nan

    grid_x, grid_y, grid_values = interpolate_to_grid(
        x, y, values,
        method='linear',
        resolution=0.5,
    )

    # Should still work
    assert not np.all(np.isnan(grid_values))


def test_interpolate_to_grid_invalid_method(sample_continuous_data):
    """Test error with invalid interpolation method."""
    x, y, values = sample_continuous_data

    with pytest.raises((ValueError, TypeError)):
        interpolate_to_grid(
            x, y, values,
            method='invalid_method',
        )


def test_interpolate_to_grid_mismatched_lengths():
    """Test error with mismatched input lengths."""
    x = np.array([1, 2, 3])
    y = np.array([1, 2])  # Wrong length
    values = np.array([10, 20, 30])

    with pytest.raises(ValueError, match="same length"):
        interpolate_to_grid(x, y, values)


def test_calculate_optimal_resolution():
    """Test optimal resolution calculation."""
    hex_spacing = 2.0
    sampling_rate = 1.5

    resolution = calculate_optimal_resolution(hex_spacing, sampling_rate)

    expected = hex_spacing / sampling_rate
    assert resolution == pytest.approx(expected)


def test_get_grid_bounds_no_padding(hex_coords):
    """Test grid bounds without padding."""
    x, y = hex_coords

    xmin, xmax, ymin, ymax = get_grid_bounds(x, y)

    assert xmin == x.min()
    assert xmax == x.max()
    assert ymin == y.min()
    assert ymax == y.max()


def test_get_grid_bounds_with_padding(hex_coords):
    """Test grid bounds with padding."""
    x, y = hex_coords
    padding = 0.1

    xmin, xmax, ymin, ymax = get_grid_bounds(x, y, padding=padding)

    x_range = x.max() - x.min()
    y_range = y.max() - y.min()

    assert xmin < x.min()
    assert xmax > x.max()
    assert xmin == pytest.approx(x.min() - padding * x_range)
    assert xmax == pytest.approx(x.max() + padding * x_range)


def test_mask_outside_hull(sample_continuous_data):
    """Test masking values outside convex hull."""
    x, y, values = sample_continuous_data

    # Create interpolated grid
    grid_x, grid_y, grid_values = interpolate_to_grid(
        x, y, values,
        method='linear',
        resolution=0.5,
    )

    # Mask outside hull
    masked = mask_outside_hull(grid_x, grid_y, grid_values, x, y)

    # Should have more NaNs than original (edges masked)
    original_nans = np.sum(np.isnan(grid_values))
    masked_nans = np.sum(np.isnan(masked))

    assert masked_nans >= original_nans
