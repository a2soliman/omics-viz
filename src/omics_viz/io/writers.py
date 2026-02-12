"""Export functions for TIF and PNG formats with metadata."""

import json
import numpy as np
from PIL import Image
import tifffile
from typing import Optional, Dict, Any, Tuple


def save_as_tif(
    filepath: str,
    data: np.ndarray,
    metadata: Optional[Dict[str, Any]] = None,
    resolution: Optional[Tuple[float, float]] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> None:
    """
    Save data as TIFF file with metadata.

    Parameters
    ----------
    filepath : str
        Output file path (should end with .tif or .tiff)
    data : np.ndarray
        2D array to save
    metadata : dict, optional
        Metadata dictionary to include in ImageDescription as JSON
        Should contain: column_name, interpolation_method, hex_spacing, bounds
    resolution : tuple of (float, float), optional
        Pixel spacing in coordinate units (x_spacing, y_spacing)
    vmin : float, optional
        Minimum value for normalization range
    vmax : float, optional
        Maximum value for normalization range

    Returns
    -------
    None
    """
    if not filepath.endswith(('.tif', '.tiff')):
        filepath += '.tif'

    # Prepare metadata
    full_metadata = metadata.copy() if metadata else {}
    if vmin is not None:
        full_metadata['vmin'] = float(vmin)
    if vmax is not None:
        full_metadata['vmax'] = float(vmax)
    full_metadata['software'] = 'omics_viz v0.1.0'

    # Convert metadata to JSON string for ImageDescription
    description = json.dumps(full_metadata, indent=2)

    # Prepare TIFF metadata dict
    tiff_metadata = {
        'ImageDescription': description,
        'Software': 'omics_viz v0.1.0',
    }

    # Add resolution if provided
    if resolution is not None:
        x_spacing, y_spacing = resolution
        # Resolution in TIFF is pixels per unit, we have units per pixel
        # So we need to invert and convert to a standard unit
        # Using pixels per micrometer as default unit
        tiff_metadata['XResolution'] = (10000, int(10000 * x_spacing))
        tiff_metadata['YResolution'] = (10000, int(10000 * y_spacing))
        tiff_metadata['ResolutionUnit'] = 1  # None/arbitrary units

    # Save TIFF
    tifffile.imwrite(
        filepath,
        data.astype(np.float32),
        metadata=tiff_metadata,
    )


def save_as_png(
    filepath: str,
    data: np.ndarray,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: Optional[str] = None,
) -> None:
    """
    Save data as PNG file with 8-bit normalization.

    Parameters
    ----------
    filepath : str
        Output file path (should end with .png)
    data : np.ndarray
        2D array to save
    vmin : float, optional
        Minimum value for normalization. If None, uses data.min()
    vmax : float, optional
        Maximum value for normalization. If None, uses data.max()
    cmap : str, optional
        Matplotlib colormap name to apply. If None, saves as grayscale

    Returns
    -------
    None
    """
    if not filepath.endswith('.png'):
        filepath += '.png'

    # Normalize to 0-255
    if vmin is None:
        vmin = np.nanmin(data)
    if vmax is None:
        vmax = np.nanmax(data)

    # Handle case where vmin == vmax
    if vmax == vmin:
        normalized = np.zeros_like(data, dtype=np.uint8)
    else:
        normalized = ((data - vmin) / (vmax - vmin) * 255).clip(0, 255).astype(np.uint8)

    # Apply colormap if specified
    if cmap is not None:
        import matplotlib.pyplot as plt
        colormap = plt.get_cmap(cmap)
        # Normalize to 0-1 for colormap
        norm_float = normalized / 255.0
        # Apply colormap (returns RGBA)
        colored = colormap(norm_float)
        # Convert to RGB (drop alpha) and scale to 0-255
        rgb_data = (colored[:, :, :3] * 255).astype(np.uint8)
        img = Image.fromarray(rgb_data, mode='RGB')
    else:
        # Grayscale
        img = Image.fromarray(normalized, mode='L')

    img.save(filepath)


def normalize_data(
    data: np.ndarray,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> Tuple[np.ndarray, float, float]:
    """
    Normalize data to a specified range.

    Parameters
    ----------
    data : np.ndarray
        Data to normalize
    vmin : float, optional
        Minimum value for normalization. If None, uses data.min()
    vmax : float, optional
        Maximum value for normalization. If None, uses data.max()

    Returns
    -------
    normalized : np.ndarray
        Normalized data
    vmin : float
        Minimum value used
    vmax : float
        Maximum value used
    """
    if vmin is None:
        vmin = np.nanmin(data)
    if vmax is None:
        vmax = np.nanmax(data)

    if vmax == vmin:
        return np.zeros_like(data), vmin, vmax

    normalized = (data - vmin) / (vmax - vmin)
    return normalized, vmin, vmax
