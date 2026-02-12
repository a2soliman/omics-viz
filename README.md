# Spatial Omics Visualization Tool

A Python package for visualizing spatial omics data with hexagonal to square grid interpolation.

## Features

- **Load spatial omics data** from CSV files with hexagonal coordinates
- **Auto-detect hexagonal grid spacing** from coordinate data
- **Interpolate to regular square grids** using multiple methods:
  - Nearest neighbor (for categorical data)
  - Bilinear interpolation (for smooth continuous data)
  - Cubic interpolation (for very smooth results)
- **Visualize** interpolated data with matplotlib
- **Export** results as TIFF (with metadata) or PNG files
- **Compare** different interpolation methods side-by-side

## Installation

### Option 1: Using Conda (Recommended)

```bash
# Clone the repository
git clone https://github.com/a2soliman/omics-viz.git
cd omics-viz

# Create and activate conda environment
conda env create -f environment.yml
conda activate omics-viz
```

### Option 2: Using pip

```bash
# Clone the repository
git clone https://github.com/a2soliman/omics-viz.git
cd omics-viz

# Install in development mode
pip install -e .

# Or install with development dependencies
pip install -e ".[dev]"
```

## Quick Start

```python
from omics_viz import SpatialOmicsData

# Load data from CSV
data = SpatialOmicsData.from_csv(
    'your_data.csv',
    x_col='x',
    y_col='y',
    categorical_cols=['cell_type']  # optional
)

# Interpolate to square grid
grid_x, grid_y, grid_values = data.interpolate(
    'feature_name',
    method='linear'  # or 'nearest', 'cubic'
)

# Visualize
fig, ax = data.plot('feature_name', cmap='viridis')

# Save results
data.save('output.tif', column='feature_name', format='tif')
```

## Example Data

Generate synthetic example data for testing:

```bash
python scripts/generate_example_data.py
```

This creates:
- `data/example_continuous.csv` - Continuous features with various spatial patterns
- `data/example_categorical.csv` - Categorical features (tissue types, regions)
- `data/example_mixed.csv` - Mixed continuous and categorical features

## Notebooks

Example Jupyter notebooks are provided in the `notebooks/` directory:

1. **01_basic_usage.ipynb** - Introduction to basic functionality
2. **02_interpolation_comparison.ipynb** - Comparison of interpolation methods

## Project Structure

```
omics_viz/
├── src/omics_viz/
│   ├── core/
│   │   └── spatial_data.py      # Main SpatialOmicsData class
│   ├── io/
│   │   ├── readers.py            # CSV loading
│   │   └── writers.py            # TIF/PNG export
│   ├── grid/
│   │   ├── hexagonal.py          # Hex grid utilities
│   │   └── interpolation.py     # Interpolation functions
│   └── visualization/
│       └── plotting.py           # Plotting utilities
├── tests/                        # Unit and integration tests
├── notebooks/                    # Example notebooks
├── scripts/                      # Utility scripts
└── data/                         # Example data files
```

## Testing

Run the test suite:

```bash
pytest tests/
```

## Key Design Decisions

- **Regular hexagonal grids only**: Assumes input data forms a regular hex grid
- **Auto-detection**: Automatically detects hex spacing from nearest neighbors
- **Global normalization**: Consistent color scaling across all features
- **Lazy interpolation**: Results cached per column for efficiency
- **Metadata preservation**: TIFF exports include interpolation method, spacing, bounds

## Use Cases

- Visualizing spatial transcriptomics data
- Converting Visium spatial omics data to regular grids
- Comparing different interpolation methods for spatial data
- Exporting spatial data for downstream image analysis
- Creating publication-ready figures from spatial omics experiments

## Dependencies

- pandas >= 1.3.0
- numpy >= 1.21.0
- scipy >= 1.7.0
- matplotlib >= 3.4.0
- Pillow >= 8.3.0
- tifffile >= 2021.7.0

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License

## Citation

If you use this tool in your research, please cite:

```
[Citation to be added]
```

## Contact

For questions or issues, please open an issue on GitHub.
