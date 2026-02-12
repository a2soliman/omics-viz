"""Tests for CSV reading functionality."""

import pytest
import pandas as pd
import numpy as np
from omics_viz.io.readers import read_csv


def test_read_csv_basic(sample_csv_path):
    """Test basic CSV reading."""
    df = read_csv(sample_csv_path, 'x', 'y')

    assert isinstance(df, pd.DataFrame)
    assert 'x' in df.columns
    assert 'y' in df.columns
    assert len(df) > 0


def test_read_csv_with_data_cols(sample_csv_path):
    """Test reading specific data columns."""
    df = read_csv(sample_csv_path, 'x', 'y', data_cols=['continuous1'])

    assert 'continuous1' in df.columns
    assert 'continuous2' not in df.columns
    assert 'categorical' not in df.columns


def test_read_csv_with_categorical(sample_csv_path):
    """Test reading with categorical columns."""
    df = read_csv(
        sample_csv_path,
        'x', 'y',
        categorical_cols=['categorical']
    )

    assert df['categorical'].dtype.name == 'category'


def test_read_csv_missing_x_col(sample_csv_path):
    """Test error when x column is missing."""
    with pytest.raises(ValueError, match="X coordinate column.*not found"):
        read_csv(sample_csv_path, 'missing_x', 'y')


def test_read_csv_missing_y_col(sample_csv_path):
    """Test error when y column is missing."""
    with pytest.raises(ValueError, match="Y coordinate column.*not found"):
        read_csv(sample_csv_path, 'x', 'missing_y')


def test_read_csv_missing_file():
    """Test error when file doesn't exist."""
    with pytest.raises(FileNotFoundError):
        read_csv('nonexistent_file.csv', 'x', 'y')


def test_read_csv_non_numeric_coords(tmp_path):
    """Test error when coordinates are not numeric."""
    # Create CSV with non-numeric x column
    df = pd.DataFrame({
        'x': ['a', 'b', 'c'],
        'y': [1.0, 2.0, 3.0],
        'value': [10, 20, 30],
    })
    csv_path = tmp_path / "bad_coords.csv"
    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="must be numeric"):
        read_csv(csv_path, 'x', 'y')


def test_read_csv_missing_data_cols(sample_csv_path):
    """Test error when specified data columns don't exist."""
    with pytest.raises(ValueError, match="Data columns not found"):
        read_csv(sample_csv_path, 'x', 'y', data_cols=['nonexistent_col'])
