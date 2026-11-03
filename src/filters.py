"""Filter helpers for obs (rows) and var (columns) of the IMPC AnnData."""

import logging

import anndata as ad
import pandas as pd

log = logging.getLogger(__name__)


def column_filter_mask(adata: ad.AnnData, column: str, values: list[str]) -> pd.Series:
    """Build a boolean mask for a single obs column against selected values.

    Args:
        adata: The full AnnData object.
        column: Name of the obs column to filter on.
        values: Selected values for the column (empty = no restriction, all True).

    Returns:
        Boolean Series aligned to adata.obs_names.
    """
    obs = adata.obs
    if not values:
        return pd.Series(True, index=obs.index)
    return obs[column].isin(values)


def build_obs_mask(
    adata: ad.AnnData,
    centers: list[str],
    sexes: list[str],
    cohort_types: list[str],
    zygosities: list[str],
    genes: list[str],
) -> pd.Series:
    """Build a boolean mask over obs rows according to the given filter criteria.

    Args:
        adata: The full AnnData object.
        centers: Selected center names (empty = all).
        sexes: Selected sex values (empty = all).
        cohort_types: Selected cohort types (empty = all).
        zygosities: Selected zygosity values (empty = all).
        genes: Selected gene symbols (empty = all).

    Returns:
        Boolean Series aligned to adata.obs_names.
    """
    obs = adata.obs
    mask = pd.Series(True, index=obs.index)
    mask &= column_filter_mask(adata, "gene_symbol", genes)
    mask &= column_filter_mask(adata, "center", centers)
    mask &= column_filter_mask(adata, "sex", sexes)
    mask &= column_filter_mask(adata, "cohort_type", cohort_types)
    mask &= column_filter_mask(adata, "zygosity", zygosities)

    n_selected = int(mask.sum())
    log.info("Obs filter: %d of %d mice selected", n_selected, len(obs))
    return mask


def get_obs_column_values(
    adata: ad.AnnData,
    column: str,
    obs_mask: pd.Series | None = None,
) -> list[str]:
    """Return sorted unique string values for a given obs column.

    Args:
        adata: The full AnnData object.
        column: Name of the obs column to read values from.
        obs_mask: Optional boolean Series to restrict rows before collecting
            unique values (e.g. to cascade one filter's options through the
            selections already made in a preceding filter). If None, all rows
            are used.

    Returns:
        Sorted list of unique string values.
    """
    obs = adata.obs if obs_mask is None else adata.obs.loc[obs_mask]
    return sorted(obs[column].astype(str).unique().tolist())
