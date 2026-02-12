"""Tests for plotting functions."""

import pytest
import numpy as np
import matplotlib.pyplot as plt
from omics_viz.visualization.plotting import (
    plot_spatial_data,
    plot_interpolation_comparison,
    plot_hex_grid_overlay,
    plot_histogram,
    create_colormap_legend,
)


def test_plot_spatial_data(sample_continuous_data):
    """Test basic spatial data plotting."""
    x, y, values = sample_continuous_data

    fig, ax = plot_spatial_data(x, y, values)

    assert fig is not None
    assert ax is not None
    assert len(ax.collections) > 0  # Should have scatter plot

    plt.close(fig)


def test_plot_spatial_data_with_title(sample_continuous_data):
    """Test plotting with custom title."""
    x, y, values = sample_continuous_data

    fig, ax = plot_spatial_data(x, y, values, title="Test Title")

    assert ax.get_title() == "Test Title"

    plt.close(fig)


def test_plot_spatial_data_custom_cmap(sample_continuous_data):
    """Test plotting with custom colormap."""
    x, y, values = sample_continuous_data

    fig, ax = plot_spatial_data(x, y, values, cmap='plasma')

    assert fig is not None

    plt.close(fig)


def test_plot_interpolation_comparison():
    """Test interpolation comparison plot."""
    # Create synthetic grids
    x = np.linspace(0, 10, 20)
    y = np.linspace(0, 10, 20)
    grid_x, grid_y = np.meshgrid(x, y)

    grid1 = grid_x + grid_y
    grid2 = grid_x * grid_y

    grids = {
        'Method 1': grid1,
        'Method 2': grid2,
    }

    fig, axes = plot_interpolation_comparison(grid_x, grid_y, grids)

    assert fig is not None
    assert len(axes) == 2

    plt.close(fig)


def test_plot_interpolation_comparison_single():
    """Test comparison plot with single method."""
    x = np.linspace(0, 10, 20)
    y = np.linspace(0, 10, 20)
    grid_x, grid_y = np.meshgrid(x, y)

    grids = {'Method 1': grid_x + grid_y}

    fig, axes = plot_interpolation_comparison(grid_x, grid_y, grids)

    assert fig is not None

    plt.close(fig)


def test_plot_interpolation_comparison_custom_titles():
    """Test comparison plot with custom titles."""
    x = np.linspace(0, 10, 20)
    y = np.linspace(0, 10, 20)
    grid_x, grid_y = np.meshgrid(x, y)

    grids = {'Method 1': grid_x + grid_y}
    titles = ['Custom Title']

    fig, axes = plot_interpolation_comparison(
        grid_x, grid_y, grids, titles=titles
    )

    assert axes[0].get_title() == 'Custom Title'

    plt.close(fig)


def test_plot_hex_grid_overlay(hex_coords):
    """Test hex grid overlay plot."""
    x, y = hex_coords

    fig, ax = plot_hex_grid_overlay(x, y)

    assert fig is not None
    assert ax is not None

    plt.close(fig)


def test_plot_hex_grid_overlay_with_values(hex_coords):
    """Test hex grid overlay with values."""
    x, y = hex_coords
    values = x + y

    fig, ax = plot_hex_grid_overlay(x, y, values=values)

    assert len(ax.collections) > 0  # Should have scatter plot

    plt.close(fig)


def test_plot_hex_grid_overlay_with_edges(hex_coords):
    """Test hex grid overlay with hex edges."""
    x, y = hex_coords

    fig, ax = plot_hex_grid_overlay(
        x, y,
        hex_spacing=1.0,
        show_hex_edges=True
    )

    assert fig is not None

    plt.close(fig)


def test_plot_histogram(sample_continuous_data):
    """Test histogram plotting."""
    _, _, values = sample_continuous_data

    fig, ax = plot_histogram(values)

    assert fig is not None
    assert ax is not None
    assert len(ax.patches) > 0  # Should have histogram bars

    plt.close(fig)


def test_plot_histogram_with_title(sample_continuous_data):
    """Test histogram with custom title."""
    _, _, values = sample_continuous_data

    fig, ax = plot_histogram(values, title="Test Histogram")

    assert ax.get_title() == "Test Histogram"

    plt.close(fig)


def test_plot_histogram_with_nans():
    """Test histogram with NaN values."""
    values = np.array([1, 2, 3, np.nan, 5, 6, np.nan])

    fig, ax = plot_histogram(values)

    # Should plot without error, excluding NaNs
    assert fig is not None

    plt.close(fig)


def test_create_colormap_legend():
    """Test colormap legend creation."""
    fig, ax = create_colormap_legend('viridis', 0, 100, label='Test')

    assert fig is not None

    plt.close(fig)


def test_create_colormap_legend_vertical():
    """Test vertical colormap legend."""
    fig, ax = create_colormap_legend(
        'plasma', 0, 1,
        orientation='vertical',
    )

    assert fig is not None

    plt.close(fig)
