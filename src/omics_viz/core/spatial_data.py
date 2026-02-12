"""Main SpatialOmicsData class for spatial omics visualization."""

import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Tuple, Literal
from pathlib import Path

from ..io.readers import read_csv
from ..io.writers import save_as_tif, save_as_png
from ..grid.hexagonal import detect_hex_spacing, validate_hex_grid
from ..grid.interpolation import (
    interpolate_to_grid,
    calculate_optimal_resolution,
    get_grid_bounds,
)


class SpatialOmicsData:
    """
    Main class for spatial omics data with hexagonal to square grid interpolation.

    Attributes
    ----------
    data : pd.DataFrame
        Original data with coordinates and features
    x_col : str
        Name of x coordinate column
    y_col : str
        Name of y coordinate column
    categorical_cols : list of str
        Names of categorical columns
    hex_spacing : float
        Detected hexagonal grid spacing
    interpolated_grids : dict
        Cache of interpolated grids per column
    """

    def __init__(
        self,
        data: pd.DataFrame,
        x_col: str,
        y_col: str,
        categorical_cols: Optional[List[str]] = None,
    ):
        """
        Initialize SpatialOmicsData.

        Parameters
        ----------
        data : pd.DataFrame
            DataFrame with spatial coordinates and feature data
        x_col : str
            Name of column containing x coordinates
        y_col : str
            Name of column containing y coordinates
        categorical_cols : list of str, optional
            Names of columns that are categorical
        """
        self.data = data
        self.x_col = x_col
        self.y_col = y_col
        self.categorical_cols = categorical_cols or []

        # Detect hex spacing
        self.hex_spacing = detect_hex_spacing(
            data[x_col].values,
            data[y_col].values,
        )

        # Cache for interpolated grids
        self.interpolated_grids: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        # Store bounds
        self.bounds = get_grid_bounds(
            data[x_col].values,
            data[y_col].values,
        )

    @classmethod
    def from_csv(
        cls,
        filepath: str,
        x_col: str,
        y_col: str,
        data_cols: Optional[List[str]] = None,
        categorical_cols: Optional[List[str]] = None,
        **kwargs,
    ) -> 'SpatialOmicsData':
        """
        Load spatial omics data from CSV file.

        Parameters
        ----------
        filepath : str
            Path to CSV file
        x_col : str
            Name of column containing x coordinates
        y_col : str
            Name of column containing y coordinates
        data_cols : list of str, optional
            List of data columns to load. If None, loads all columns
        categorical_cols : list of str, optional
            List of categorical column names
        **kwargs
            Additional arguments passed to read_csv

        Returns
        -------
        SpatialOmicsData
            Initialized SpatialOmicsData object
        """
        data = read_csv(
            filepath,
            x_col,
            y_col,
            data_cols=data_cols,
            categorical_cols=categorical_cols,
            **kwargs,
        )

        return cls(data, x_col, y_col, categorical_cols=categorical_cols)

    def get_data_columns(self) -> List[str]:
        """
        Get list of data column names (excluding coordinates).

        Returns
        -------
        list of str
            Names of data columns
        """
        return [col for col in self.data.columns if col not in [self.x_col, self.y_col]]

    def interpolate(
        self,
        column: str,
        method: Optional[Literal['nearest', 'linear', 'cubic']] = None,
        resolution: Optional[float] = None,
        sampling_rate: float = 1.5,
        force_recompute: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Interpolate data column to regular square grid.

        Parameters
        ----------
        column : str
            Name of data column to interpolate
        method : {'nearest', 'linear', 'cubic'}, optional
            Interpolation method. If None, uses 'nearest' for categorical
            columns and 'linear' for continuous columns
        resolution : float, optional
            Target grid spacing. If None, calculated from hex_spacing
        sampling_rate : float, default 1.5
            Oversampling rate if resolution not specified
        force_recompute : bool, default False
            If True, recompute even if cached

        Returns
        -------
        grid_x : np.ndarray
            2D array of x coordinates
        grid_y : np.ndarray
            2D array of y coordinates
        grid_values : np.ndarray
            2D array of interpolated values
        """
        if column not in self.data.columns:
            raise ValueError(f"Column '{column}' not found in data")

        # Check cache
        cache_key = f"{column}_{method}_{resolution}_{sampling_rate}"
        if cache_key in self.interpolated_grids and not force_recompute:
            return self.interpolated_grids[cache_key]

        # Determine method
        if method is None:
            method = 'nearest' if column in self.categorical_cols else 'linear'

        # Calculate resolution
        if resolution is None:
            resolution = calculate_optimal_resolution(self.hex_spacing, sampling_rate)

        # Get data
        x = self.data[self.x_col].values
        y = self.data[self.y_col].values
        values = self.data[column].values

        # Interpolate
        grid_x, grid_y, grid_values = interpolate_to_grid(
            x, y, values,
            method=method,
            resolution=resolution,
            bounds=self.bounds,
        )

        # Cache result
        self.interpolated_grids[cache_key] = (grid_x, grid_y, grid_values)

        return grid_x, grid_y, grid_values

    def plot(
        self,
        column: str,
        method: Optional[Literal['nearest', 'linear', 'cubic']] = None,
        resolution: Optional[float] = None,
        cmap: str = 'viridis',
        show_points: bool = False,
        figsize: Tuple[float, float] = (10, 8),
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        **kwargs,
    ):
        """
        Plot interpolated data.

        Parameters
        ----------
        column : str
            Name of column to plot
        method : {'nearest', 'linear', 'cubic'}, optional
            Interpolation method
        resolution : float, optional
            Target grid spacing
        cmap : str, default 'viridis'
            Colormap name
        show_points : bool, default False
            If True, overlay original point locations
        figsize : tuple, default (10, 8)
            Figure size
        vmin, vmax : float, optional
            Color scale limits
        **kwargs
            Additional arguments passed to imshow

        Returns
        -------
        fig, ax
            Matplotlib figure and axes
        """
        import matplotlib.pyplot as plt

        # Get interpolated data
        grid_x, grid_y, grid_values = self.interpolate(
            column, method=method, resolution=resolution
        )

        # Create figure
        fig, ax = plt.subplots(figsize=figsize)

        # Plot interpolated grid
        im = ax.imshow(
            grid_values,
            extent=[grid_x.min(), grid_x.max(), grid_y.min(), grid_y.max()],
            origin='lower',
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            **kwargs,
        )

        # Overlay original points
        if show_points:
            ax.scatter(
                self.data[self.x_col],
                self.data[self.y_col],
                c='red',
                s=10,
                alpha=0.5,
                marker='.',
            )

        # Labels and colorbar
        ax.set_xlabel(self.x_col)
        ax.set_ylabel(self.y_col)
        ax.set_title(f'{column} (method: {method or "auto"})')
        plt.colorbar(im, ax=ax, label=column)

        plt.tight_layout()
        return fig, ax

    def save(
        self,
        filepath: str,
        column: str,
        format: Literal['tif', 'png'] = 'tif',
        method: Optional[Literal['nearest', 'linear', 'cubic']] = None,
        resolution: Optional[float] = None,
        cmap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
    ) -> None:
        """
        Save interpolated data to file.

        Parameters
        ----------
        filepath : str
            Output file path
        column : str
            Name of column to save
        format : {'tif', 'png'}, default 'tif'
            Output format
        method : {'nearest', 'linear', 'cubic'}, optional
            Interpolation method
        resolution : float, optional
            Target grid spacing
        cmap : str, optional
            Colormap for PNG output
        vmin, vmax : float, optional
            Value range for normalization

        Returns
        -------
        None
        """
        # Get interpolated data
        grid_x, grid_y, grid_values = self.interpolate(
            column, method=method, resolution=resolution
        )

        # Ensure correct extension
        filepath = Path(filepath)
        if format == 'tif' and filepath.suffix not in ['.tif', '.tiff']:
            filepath = filepath.with_suffix('.tif')
        elif format == 'png' and filepath.suffix != '.png':
            filepath = filepath.with_suffix('.png')

        # Prepare metadata
        metadata = {
            'column_name': column,
            'interpolation_method': method or 'auto',
            'hex_spacing': float(self.hex_spacing),
            'bounds': {
                'xmin': float(self.bounds[0]),
                'xmax': float(self.bounds[1]),
                'ymin': float(self.bounds[2]),
                'ymax': float(self.bounds[3]),
            },
        }

        # Calculate resolution for metadata
        pixel_resolution = (
            grid_x[0, 1] - grid_x[0, 0],
            grid_y[1, 0] - grid_y[0, 0],
        )

        # Save based on format
        if format == 'tif':
            save_as_tif(
                str(filepath),
                grid_values,
                metadata=metadata,
                resolution=pixel_resolution,
                vmin=vmin,
                vmax=vmax,
            )
        elif format == 'png':
            save_as_png(
                str(filepath),
                grid_values,
                vmin=vmin,
                vmax=vmax,
                cmap=cmap,
            )
        else:
            raise ValueError(f"Unsupported format: {format}")

    def validate_hex_grid(self, tolerance: float = 0.2) -> bool:
        """
        Validate that data forms a regular hexagonal grid.

        Parameters
        ----------
        tolerance : float, default 0.2
            Relative tolerance for spacing variation

        Returns
        -------
        bool
            True if data forms regular hex grid
        """
        return validate_hex_grid(
            self.data[self.x_col].values,
            self.data[self.y_col].values,
            self.hex_spacing,
            tolerance=tolerance,
        )

    def __repr__(self) -> str:
        n_points = len(self.data)
        n_features = len(self.get_data_columns())
        return (
            f"SpatialOmicsData(n_points={n_points}, n_features={n_features}, "
            f"hex_spacing={self.hex_spacing:.3f})"
        )
