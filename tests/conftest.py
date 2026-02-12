"""Pytest fixtures for testing."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
import tempfile


@pytest.fixture
def hex_coords():
    """Generate regular hexagonal grid coordinates."""
    # Create a small hex grid
    hex_spacing = 1.0
    rows = 5
    cols = 5

    x_coords = []
    y_coords = []

    for row in range(rows):
        for col in range(cols):
            # Offset every other row for hex pattern
            x = col * hex_spacing
            if row % 2 == 1:
                x += hex_spacing / 2
            y = row * hex_spacing * np.sqrt(3) / 2
            x_coords.append(x)
            y_coords.append(y)

    return np.array(x_coords), np.array(y_coords)


@pytest.fixture
def sample_continuous_data(hex_coords):
    """Generate sample continuous data on hex grid."""
    x, y = hex_coords
    # Create a gradient pattern
    values = x + y
    return x, y, values


@pytest.fixture
def sample_categorical_data(hex_coords):
    """Generate sample categorical data on hex grid."""
    x, y = hex_coords
    # Create categories based on position
    values = ((x + y) % 3).astype(int)
    return x, y, values


@pytest.fixture
def sample_dataframe(hex_coords):
    """Create sample DataFrame with hex coordinates and features."""
    x, y = hex_coords

    df = pd.DataFrame({
        'x': x,
        'y': y,
        'continuous1': x + y,
        'continuous2': x * y,
        'categorical': ((x + y) % 3).astype(int),
    })

    return df


@pytest.fixture
def sample_csv_path(sample_dataframe, tmp_path):
    """Create a temporary CSV file with sample data."""
    csv_path = tmp_path / "test_data.csv"
    sample_dataframe.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def tmp_output_dir(tmp_path):
    """Create temporary output directory."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    return output_dir
