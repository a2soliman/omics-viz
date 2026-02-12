"""Integration tests for full workflow."""

import pytest
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from omics_viz import SpatialOmicsData


def test_full_workflow_csv_to_plot(sample_csv_path, tmp_output_dir):
    """Test complete workflow from CSV to plot."""
    # Load data
    data = SpatialOmicsData.from_csv(
        str(sample_csv_path),
        x_col='x',
        y_col='y',
        categorical_cols=['categorical']
    )

    # Check basic properties
    assert data.hex_spacing > 0
    assert len(data.data) > 0
    assert 'categorical' in data.categorical_cols

    # Interpolate
    grid_x, grid_y, grid_values = data.interpolate('continuous1')

    assert grid_x.shape == grid_y.shape == grid_values.shape

    # Plot
    fig, ax = data.plot('continuous1')
    assert fig is not None
    plt.close(fig)


def test_load_and_save_tif(sample_csv_path, tmp_output_dir):
    """Test loading CSV and saving as TIFF."""
    data = SpatialOmicsData.from_csv(
        str(sample_csv_path),
        x_col='x',
        y_col='y',
    )

    output_path = tmp_output_dir / "test_output.tif"

    data.save(
        str(output_path),
        column='continuous1',
        format='tif',
        method='linear',
    )

    assert output_path.exists()


def test_load_and_save_png(sample_csv_path, tmp_output_dir):
    """Test loading CSV and saving as PNG."""
    data = SpatialOmicsData.from_csv(
        str(sample_csv_path),
        x_col='x',
        y_col='y',
    )

    output_path = tmp_output_dir / "test_output.png"

    data.save(
        str(output_path),
        column='continuous1',
        format='png',
        cmap='viridis',
    )

    assert output_path.exists()


def test_multiple_interpolation_methods(sample_csv_path):
    """Test interpolation with different methods."""
    data = SpatialOmicsData.from_csv(
        str(sample_csv_path),
        x_col='x',
        y_col='y',
    )

    methods = ['nearest', 'linear', 'cubic']

    for method in methods:
        grid_x, grid_y, grid_values = data.interpolate(
            'continuous1',
            method=method,
        )

        assert not np.all(np.isnan(grid_values))


def test_categorical_interpolation(sample_csv_path):
    """Test interpolation of categorical data."""
    data = SpatialOmicsData.from_csv(
        str(sample_csv_path),
        x_col='x',
        y_col='y',
        categorical_cols=['categorical']
    )

    # Should use nearest neighbor by default
    grid_x, grid_y, grid_values = data.interpolate('categorical')

    # Values should be from the original categories
    original_values = set(data.data['categorical'].values)
    interpolated_values = set(grid_values[~np.isnan(grid_values)])

    assert interpolated_values.issubset(original_values)


def test_validate_hex_grid(sample_csv_path):
    """Test hex grid validation."""
    data = SpatialOmicsData.from_csv(
        str(sample_csv_path),
        x_col='x',
        y_col='y',
    )

    is_valid = data.validate_hex_grid()

    # Our test data should form a valid hex grid
    assert is_valid


def test_get_data_columns(sample_csv_path):
    """Test getting data column names."""
    data = SpatialOmicsData.from_csv(
        str(sample_csv_path),
        x_col='x',
        y_col='y',
    )

    columns = data.get_data_columns()

    assert 'x' not in columns
    assert 'y' not in columns
    assert 'continuous1' in columns
    assert 'continuous2' in columns
    assert 'categorical' in columns


def test_interpolation_caching(sample_csv_path):
    """Test that interpolation results are cached."""
    data = SpatialOmicsData.from_csv(
        str(sample_csv_path),
        x_col='x',
        y_col='y',
    )

    # First interpolation
    grid1 = data.interpolate('continuous1', method='linear')

    # Second interpolation with same parameters
    grid2 = data.interpolate('continuous1', method='linear')

    # Should return same cached result
    assert grid1[0] is grid2[0]  # Same array object
    assert grid1[1] is grid2[1]
    assert grid1[2] is grid2[2]


def test_plot_with_points_overlay(sample_csv_path):
    """Test plotting with original points overlay."""
    data = SpatialOmicsData.from_csv(
        str(sample_csv_path),
        x_col='x',
        y_col='y',
    )

    fig, ax = data.plot('continuous1', show_points=True)

    # Should have both image and scatter plot
    assert len(ax.images) > 0
    assert len(ax.collections) > 0

    plt.close(fig)


def test_custom_resolution(sample_csv_path):
    """Test interpolation with custom resolution."""
    data = SpatialOmicsData.from_csv(
        str(sample_csv_path),
        x_col='x',
        y_col='y',
    )

    # Coarse resolution
    grid1_x, grid1_y, grid1_values = data.interpolate(
        'continuous1',
        resolution=2.0,
    )

    # Fine resolution
    grid2_x, grid2_y, grid2_values = data.interpolate(
        'continuous1',
        resolution=0.5,
    )

    # Fine resolution should have more points
    assert grid2_values.size > grid1_values.size


def test_repr(sample_csv_path):
    """Test string representation."""
    data = SpatialOmicsData.from_csv(
        str(sample_csv_path),
        x_col='x',
        y_col='y',
    )

    repr_str = repr(data)

    assert 'SpatialOmicsData' in repr_str
    assert 'n_points' in repr_str
    assert 'n_features' in repr_str
    assert 'hex_spacing' in repr_str


def test_save_with_normalization(sample_csv_path, tmp_output_dir):
    """Test saving with custom normalization."""
    data = SpatialOmicsData.from_csv(
        str(sample_csv_path),
        x_col='x',
        y_col='y',
    )

    output_path = tmp_output_dir / "normalized.tif"

    data.save(
        str(output_path),
        column='continuous1',
        format='tif',
        vmin=0,
        vmax=10,
    )

    assert output_path.exists()
