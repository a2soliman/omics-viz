"""Generate example CSV files with synthetic hexagonal grid data."""

import numpy as np
import pandas as pd
from pathlib import Path


def create_hex_grid(rows=10, cols=10, spacing=1.0):
    """
    Create regular hexagonal grid coordinates.

    Parameters
    ----------
    rows : int
        Number of rows
    cols : int
        Number of columns
    spacing : float
        Hexagonal spacing

    Returns
    -------
    x, y : np.ndarray
        Coordinate arrays
    """
    x_coords = []
    y_coords = []

    for row in range(rows):
        for col in range(cols):
            # Offset every other row for hex pattern
            x = col * spacing
            if row % 2 == 1:
                x += spacing / 2
            y = row * spacing * np.sqrt(3) / 2
            x_coords.append(x)
            y_coords.append(y)

    return np.array(x_coords), np.array(y_coords)


def create_continuous_data(output_path='../data/example_continuous.csv'):
    """Create example continuous data with known patterns."""
    print("Generating continuous data...")

    # Create hex grid
    x, y = create_hex_grid(rows=15, cols=15, spacing=1.0)

    # Create synthetic features with different patterns
    # 1. Linear gradient
    feature1 = x + y

    # 2. Radial pattern
    center_x, center_y = x.mean(), y.mean()
    feature2 = np.sqrt((x - center_x)**2 + (y - center_y)**2)

    # 3. Sinusoidal pattern
    feature3 = 10 + 5 * np.sin(x) * np.cos(y)

    # 4. Random with spatial correlation (simulate omics data)
    np.random.seed(42)
    # Add smooth spatial variation
    feature4 = (
        10 * np.exp(-((x - center_x)**2 + (y - center_y)**2) / 20) +
        np.random.randn(len(x)) * 0.5
    )

    # 5. Quadratic pattern
    feature5 = (x - center_x)**2 + (y - center_y)**2

    # Create DataFrame
    df = pd.DataFrame({
        'x': x,
        'y': y,
        'linear_gradient': feature1,
        'radial_distance': feature2,
        'sinusoidal': feature3,
        'expression_level': np.abs(feature4),  # Make positive like expression data
        'quadratic': feature5,
    })

    # Save to CSV
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"  Saved to: {output_path}")
    print(f"  Shape: {df.shape}")
    print(f"  Features: {list(df.columns)}")


def create_categorical_data(output_path='../data/example_categorical.csv'):
    """Create example categorical data."""
    print("\nGenerating categorical data...")

    # Create hex grid
    x, y = create_hex_grid(rows=15, cols=15, spacing=1.0)

    # Create categorical features
    # 1. Simple spatial regions (quadrants)
    center_x, center_y = x.mean(), y.mean()
    category = np.zeros(len(x), dtype=int)
    category[(x >= center_x) & (y >= center_y)] = 0  # Top-right
    category[(x < center_x) & (y >= center_y)] = 1   # Top-left
    category[(x < center_x) & (y < center_y)] = 2    # Bottom-left
    category[(x >= center_x) & (y < center_y)] = 3   # Bottom-right

    # 2. Ring pattern (distance-based categories)
    radial_dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    max_dist = radial_dist.max()
    ring_category = (radial_dist / max_dist * 4).astype(int)
    ring_category = np.clip(ring_category, 0, 4)

    # 3. Checkerboard pattern
    checkerboard = ((x // 2).astype(int) + (y // 2).astype(int)) % 2

    # Create DataFrame
    df = pd.DataFrame({
        'x': x,
        'y': y,
        'category': category,
        'ring_pattern': ring_category,
        'checkerboard': checkerboard,
    })

    # Save to CSV
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"  Saved to: {output_path}")
    print(f"  Shape: {df.shape}")
    print(f"  Features: {list(df.columns)}")
    print(f"  Categories in 'category': {sorted(df['category'].unique())}")


def create_mixed_data(output_path='../data/example_mixed.csv'):
    """Create example data with both continuous and categorical features."""
    print("\nGenerating mixed data...")

    # Create hex grid
    x, y = create_hex_grid(rows=12, cols=12, spacing=1.0)

    # Continuous features
    center_x, center_y = x.mean(), y.mean()
    continuous1 = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    continuous2 = x * y

    # Categorical features
    category = ((x + y) % 3).astype(int)

    # Create DataFrame
    df = pd.DataFrame({
        'x': x,
        'y': y,
        'distance': continuous1,
        'product': continuous2,
        'tissue_type': category,
    })

    # Save to CSV
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"  Saved to: {output_path}")
    print(f"  Shape: {df.shape}")
    print(f"  Features: {list(df.columns)}")


def main():
    """Generate all example data files."""
    print("=" * 60)
    print("Generating Example Data for Spatial Omics Visualization")
    print("=" * 60)

    create_continuous_data('../data/example_continuous.csv')
    create_categorical_data('../data/example_categorical.csv')
    create_mixed_data('../data/example_mixed.csv')

    print("\n" + "=" * 60)
    print("Done! Example data files created in ../data/")
    print("=" * 60)


if __name__ == '__main__':
    main()
