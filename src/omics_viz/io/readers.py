"""CSV reader with validation for spatial omics data."""

import pandas as pd
from typing import List, Optional


def read_csv(
    filepath: str,
    x_col: str,
    y_col: str,
    data_cols: Optional[List[str]] = None,
    categorical_cols: Optional[List[str]] = None,
    **kwargs
) -> pd.DataFrame:
    """
    Read CSV file with spatial omics data and validate required columns.

    Parameters
    ----------
    filepath : str
        Path to CSV file
    x_col : str
        Name of column containing x coordinates
    y_col : str
        Name of column containing y coordinates
    data_cols : list of str, optional
        List of data column names to load. If None, loads all columns except x/y
    categorical_cols : list of str, optional
        List of columns that should be treated as categorical
    **kwargs
        Additional arguments passed to pd.read_csv()

    Returns
    -------
    pd.DataFrame
        DataFrame with validated columns

    Raises
    ------
    ValueError
        If required columns are missing or invalid
    FileNotFoundError
        If file does not exist
    """
    # Read CSV
    try:
        df = pd.read_csv(filepath, **kwargs)
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {filepath}")
    except Exception as e:
        raise ValueError(f"Error reading CSV file: {e}")

    # Validate x and y columns exist
    if x_col not in df.columns:
        raise ValueError(f"X coordinate column '{x_col}' not found in CSV. Available columns: {list(df.columns)}")
    if y_col not in df.columns:
        raise ValueError(f"Y coordinate column '{y_col}' not found in CSV. Available columns: {list(df.columns)}")

    # Validate x and y are numeric
    if not pd.api.types.is_numeric_dtype(df[x_col]):
        raise ValueError(f"X coordinate column '{x_col}' must be numeric")
    if not pd.api.types.is_numeric_dtype(df[y_col]):
        raise ValueError(f"Y coordinate column '{y_col}' must be numeric")

    # Select data columns if specified
    if data_cols is not None:
        missing_cols = set(data_cols) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Data columns not found in CSV: {missing_cols}")
        df = df[[x_col, y_col] + data_cols]

    # Convert categorical columns
    if categorical_cols is not None:
        for col in categorical_cols:
            if col not in df.columns:
                raise ValueError(f"Categorical column '{col}' not found in DataFrame")
            df[col] = df[col].astype('category')

    return df
