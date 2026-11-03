"""Load and cache the IMPC AnnData file; provide lookup helpers."""

import logging
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import streamlit as st

from src.config import PaginationConfig
from src.config import get_project_config

log = logging.getLogger(__name__)

def get_category_colors() -> dict[str, str]:
    """Load the combined-category (cohort_type x sex x zygosity) color map.

    Returns:
        Mapping from category key (e.g. "mutants_male_hom", "controls_female")
        to hex color string, as defined under `streamlit.display` in
        config.yaml.
    """
    return get_project_config().streamlit.category_colors.copy()


@st.cache_resource(show_spinner="Loading IMPC data …")
def load_adata() -> ad.AnnData:
    """Load AnnData from disk once and keep it in memory for the session."""
    config = get_project_config()
    path = Path(__file__).parent.parent / config.global_config.h5ad_file
    log.info("Loading AnnData: %s", path)
    adata = ad.read_h5ad(path)
    _normalise_cohort_type(adata)
    log.info("Loaded: %d mice × %d parameters", adata.n_obs, adata.n_vars)
    return adata


def get_procedures(adata: ad.AnnData) -> list[str]:
    """Return sorted list of valid procedure codes derived from var_names prefixes."""
    prefixes = adata.var_names.str.split("_").str[0].unique()
    exclusions = get_project_config().global_config.procedure_exclusions
    valid = sorted(prefix for prefix in prefixes if prefix not in exclusions)
    return valid


def get_parameters_for_procedure(adata: ad.AnnData, procedures: list[str]) -> pd.DataFrame:
    """Return var rows matching the given procedure codes.

    Returns a DataFrame with index = var index, columns = work_name.
    """
    mask = adata.var_names.str.split("_").str[0].isin(procedures)
    return adata.var.loc[mask, ["work_name"]]


def get_metabolic_parameters(adata: ad.AnnData) -> pd.DataFrame:
    """Return var rows flagged as metabolic (is_metabo == True).

    Returns a DataFrame with index = var index, columns = work_name.
    """
    mask = adata.var["is_metabo"].fillna(False)
    return adata.var.loc[mask, ["work_name"]]


def get_weight_parameters() -> dict[str, str]:
    """Load the derived weight-parameter var-index mapping.

    Returns:
        Mapping from parameter key ("early_weight", "late_weight",
        "weight_gain") to the corresponding var-index string, as defined
        under `global.weight_parameters` in config.yaml.
    """
    return get_project_config().global_config.weight_parameters.copy()


def get_pagination_config() -> PaginationConfig:
    """Load and validate ranking-table pagination settings from config.yaml."""
    return get_project_config().streamlit.pagination


def get_multi_center_genes(adata: ad.AnnData) -> pd.DataFrame:
    """Return genes observed in more than one center, across the full dataset.

    Returns:
        DataFrame with columns 'gene_symbol' and '# of centers', sorted by
        gene_symbol ascending.
    """
    counts = adata.obs.groupby("gene_symbol", observed=True)["center"].nunique()
    counts = counts[counts > 1]
    result = counts.reset_index()
    result.columns = ["gene_symbol", "# of centers"]
    return result.sort_values(by="gene_symbol").reset_index(drop=True)


def get_layer_data(
    adata: ad.AnnData,
    var_indices: list[str],
    obs_mask: pd.Series,
    layer: str,
) -> pd.DataFrame:
    """Extract a (obs × var) DataFrame for the given layer, obs mask and var indices.

    Args:
        adata: The full AnnData object.
        var_indices: List of var index values (parameter IDs) to select.
        obs_mask: Boolean Series aligned to adata.obs_names.
        layer: Configured global layer key.

    Returns:
        DataFrame with obs_names as index and var_indices as columns.
    """
    obs_idx = np.where(np.asarray(obs_mask.values, dtype=bool))[0]
    var_idx = [adata.var_names.get_loc(v) for v in var_indices]

    mat = get_layer_matrix(adata, layer)[np.ix_(obs_idx, var_idx)]

    if hasattr(mat, "toarray"):
        mat = mat.toarray()

    df = pd.DataFrame(
        mat,
        index=adata.obs_names[obs_idx],
        columns=var_indices,
    )
    return df


def get_layer_matrix(adata: ad.AnnData, layer_key: str) -> object:
    """Return the configured AnnData matrix for a global layer key."""
    layer_name = get_project_config().global_config.layers[layer_key]
    return adata.X if layer_name == "X" else adata.layers[layer_name]


def _normalise_cohort_type(adata: ad.AnnData) -> None:
    """Map source cohort labels to the canonical app labels in memory only."""
    config = get_project_config().global_config
    source_to_app = {
        config.source_control_cohort: config.control_cohort,
        config.source_mutant_cohort: config.mutant_cohort,
    }
    source_values = adata.obs["cohort_type"].astype("string")
    unknown_values = sorted(set(source_values.dropna()) - set(source_to_app))
    if unknown_values or source_values.isna().any():
        raise ValueError(
            "The source data contains cohort_type values without a configured app mapping: "
            f"{unknown_values}."
        )
    adata.obs = adata.obs.assign(cohort_type=source_values.map(source_to_app))
