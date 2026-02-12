"""Tests for file writing functionality."""

import pytest
import numpy as np
from pathlib import Path
import tifffile
from PIL import Image

from omics_viz.io.writers import save_as_tif, save_as_png, normalize_data


def test_save_as_tif_basic(tmp_output_dir):
    """Test basic TIFF saving."""
    data = np.random.rand(10, 10).astype(np.float32)
    output_path = tmp_output_dir / "test.tif"

    save_as_tif(str(output_path), data)

    assert output_path.exists()

    # Read back and verify
    loaded = tifffile.imread(output_path)
    np.testing.assert_array_almost_equal(loaded, data)


def test_save_as_tif_with_metadata(tmp_output_dir):
    """Test TIFF saving with metadata."""
    data = np.random.rand(10, 10).astype(np.float32)
    output_path = tmp_output_dir / "test_metadata.tif"

    metadata = {
        'column_name': 'test_feature',
        'interpolation_method': 'linear',
        'hex_spacing': 1.5,
    }

    save_as_tif(
        str(output_path),
        data,
        metadata=metadata,
        vmin=0.0,
        vmax=1.0,
    )

    assert output_path.exists()

    # Read metadata
    with tifffile.TiffFile(output_path) as tif:
        page = tif.pages[0]
        # Check that ImageDescription exists
        assert 'ImageDescription' in page.tags


def test_save_as_tif_auto_extension(tmp_output_dir):
    """Test that .tif extension is added automatically."""
    data = np.random.rand(10, 10).astype(np.float32)
    output_path = tmp_output_dir / "test"

    save_as_tif(str(output_path), data)

    assert (tmp_output_dir / "test.tif").exists()


def test_save_as_png_basic(tmp_output_dir):
    """Test basic PNG saving."""
    data = np.random.rand(10, 10)
    output_path = tmp_output_dir / "test.png"

    save_as_png(str(output_path), data)

    assert output_path.exists()

    # Verify it's a valid PNG
    img = Image.open(output_path)
    assert img.format == 'PNG'


def test_save_as_png_with_colormap(tmp_output_dir):
    """Test PNG saving with colormap."""
    data = np.random.rand(10, 10)
    output_path = tmp_output_dir / "test_colormap.png"

    save_as_png(str(output_path), data, cmap='viridis')

    assert output_path.exists()

    # Verify it's RGB
    img = Image.open(output_path)
    assert img.mode == 'RGB'


def test_save_as_png_with_normalization(tmp_output_dir):
    """Test PNG saving with custom normalization."""
    data = np.linspace(0, 100, 100).reshape(10, 10)
    output_path = tmp_output_dir / "test_norm.png"

    save_as_png(str(output_path), data, vmin=0, vmax=100)

    assert output_path.exists()


def test_save_as_png_auto_extension(tmp_output_dir):
    """Test that .png extension is added automatically."""
    data = np.random.rand(10, 10)
    output_path = tmp_output_dir / "test"

    save_as_png(str(output_path), data)

    assert (tmp_output_dir / "test.png").exists()


def test_normalize_data():
    """Test data normalization."""
    data = np.array([0, 50, 100])

    normalized, vmin, vmax = normalize_data(data)

    assert vmin == 0
    assert vmax == 100
    np.testing.assert_array_almost_equal(normalized, [0, 0.5, 1.0])


def test_normalize_data_custom_range():
    """Test data normalization with custom range."""
    data = np.array([0, 50, 100])

    normalized, vmin, vmax = normalize_data(data, vmin=-50, vmax=150)

    assert vmin == -50
    assert vmax == 150
    assert normalized[0] == 0.25  # (0 - (-50)) / (150 - (-50))


def test_normalize_data_constant():
    """Test normalization of constant data."""
    data = np.array([5.0, 5.0, 5.0])

    normalized, vmin, vmax = normalize_data(data)

    assert vmin == 5.0
    assert vmax == 5.0
    np.testing.assert_array_equal(normalized, [0.0, 0.0, 0.0])
