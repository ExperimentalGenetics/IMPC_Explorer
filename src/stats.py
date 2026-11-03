"""Summary statistics for the export view."""

import logging

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import get_project_config
from src.data_loader import get_layer_data
from src.data_loader import get_layer_matrix

log = logging.getLogger(__name__)


def build_mouse_counts_table(obs: pd.DataFrame) -> pd.DataFrame:
    """Build a pivot table: rows = center + Total, columns = (sex, cohort_type) combis.

    Args:
        obs: Filtered obs DataFrame.

    Returns:
        DataFrame with MultiIndex columns (sex, cohort_type) and a 'Total' total column.
        Last row is the total across all centers.
    """
    pivot = (
        obs.groupby(["center", "sex", "cohort_type"], observed=True)
        .size()
        .reset_index(name="n")
        .pivot_table(index="center", columns=["sex", "cohort_type"], values="n", fill_value=0, observed=True)
    )

    # Total per center (row sum)
    pivot[("", "Total")] = pivot.sum(axis=1)

    # Total row (column sums)
    total_row = pivot.sum(axis=0).rename(("Total", ""))
    pivot = pd.concat([pivot, total_row.to_frame().T])
    pivot.index = list(pivot.index[:-1]) + ["Total"]
    pivot.index.name = "Center"

    return pivot.astype(int)


def compute_completeness(
    adata: ad.AnnData,
    obs_mask: pd.Series,
    var_indices: list[str],
    layer: str,
) -> float:
    """Compute the fraction of non-null entries across the selected obs × var slice.

    Args:
        adata: The full AnnData object.
        obs_mask: Boolean Series selecting the desired obs rows.
        var_indices: List of var index values to include.
        layer: 'X' or a key in adata.layers.

    Returns:
        Float in [0, 1]: share of non-missing values.
    """
    obs_idx = np.where(np.asarray(obs_mask.values, dtype=bool))[0]
    var_idx = [adata.var_names.get_loc(v) for v in var_indices]

    mat = get_layer_matrix(adata, layer)[np.ix_(obs_idx, var_idx)]

    if sp.issparse(mat):
        mat = mat.toarray()

    total = mat.size
    if total == 0:
        return 0.0

    n_valid = int(np.count_nonzero(~np.isnan(mat)))
    return n_valid / total


def build_extreme_weight_candidates(
    adata: ad.AnnData,
    var_index: str,
    layer: str,
    direction: str,
) -> pd.DataFrame:
    """Rank (gene_symbol, center, sex) groups of mutant mice by their median
    value of one weight parameter, to surface gene-knockout candidates with
    an extreme phenotype (e.g. unusually high or low early/late body weight).

    Only mutant mice across the whole dataset are considered,
    independent of the sidebar mouse filters - this is a dataset-wide
    candidate search, not a filtered view.

    Args:
        adata: The full AnnData object.
        var_index: var-index (parameter id) whose value is aggregated, e.g. "min_6-8".
        layer: 'X' for original values, or a key in adata.layers (e.g. 'zscore').
        direction: 'highest' to rank by descending median, 'lowest' for ascending.

    Returns:
        DataFrame with columns 'gene_symbol', 'sex', 'center', 'median',
        '# mice_in_group', one row per group, sorted by 'direction' (not
        limited in size - pagination is a display concern). Empty (with
        these columns) if no finite values are available for the
        parameter/layer.
    """
    result_columns = ["gene_symbol", "sex", "center", "median", "# mice_in_group"]
    mutant_mask = pd.Series(
        adata.obs["cohort_type"].to_numpy()
        == get_project_config().global_config.mutant_cohort,
        index=adata.obs.index,
    )

    values_df = get_layer_data(adata, [var_index], mutant_mask, layer)
    finite_values = values_df[var_index].dropna()
    if finite_values.empty:
        return pd.DataFrame(columns=result_columns)

    groups_df = adata.obs.loc[finite_values.index, ["gene_symbol", "center", "sex"]].assign(
        value=finite_values.to_numpy()
    )

    ascending = direction == "lowest"
    aggregated = (
        groups_df.groupby(["gene_symbol", "center", "sex"], observed=True)["value"]
        .agg(median="median", n_mice="count")
        .reset_index()
        .sort_values(by="median", ascending=ascending)
        .rename(columns={"n_mice": "# mice_in_group"})
        .loc[:, result_columns]
        .reset_index(drop=True)
    )
    return aggregated


def build_sex_weight_difference_candidates(
    adata: ad.AnnData,
    var_index: str,
    layer: str,
    direction: str,
) -> pd.DataFrame:
    """Rank (gene_symbol, center) groups of mutant mice by how much heavier
    females are than males for one weight parameter, to surface candidate
    genes with a sex-dimorphic phenotype.

    For each group with both sexes represented, the difference
    median(female) - median(male) is computed; a positive value means
    females are heavier. Only mutant mice across the whole
    dataset are considered, independent of the sidebar mouse filters - like
    the other weight-candidate tabs, this is a dataset-wide candidate search.

    Args:
        adata: The full AnnData object.
        var_index: var-index (parameter id) to compare, e.g. "max_14-16".
        layer: 'X' for original values, or a key in adata.layers (e.g. 'zscore').
        direction: 'highest' ranks by the largest female-minus-male
            difference first (females much heavier), 'lowest' the other
            way round.

    Returns:
        DataFrame with columns 'gene_symbol', 'center', 'difference',
        '# mice_in_group' (mice from both sexes combined), one row per
        group with both sexes present, sorted by 'direction'. Empty (with
        these columns) if no group has both sexes represented.
    """
    result_columns = ["gene_symbol", "center", "difference", "# mice_in_group"]
    mutant_mask = pd.Series(
        adata.obs["cohort_type"].to_numpy()
        == get_project_config().global_config.mutant_cohort,
        index=adata.obs.index,
    )

    values_df = get_layer_data(adata, [var_index], mutant_mask, layer)
    finite_values = values_df[var_index].dropna()
    if finite_values.empty:
        return pd.DataFrame(columns=result_columns)

    groups_df = adata.obs.loc[finite_values.index, ["gene_symbol", "center", "sex"]].assign(
        value=finite_values.to_numpy()
    )

    medians_by_sex = (
        groups_df.groupby(["gene_symbol", "center", "sex"], observed=True)["value"]
        .median()
        .unstack("sex")
    )
    if "female" not in medians_by_sex.columns or "male" not in medians_by_sex.columns:
        return pd.DataFrame(columns=result_columns)

    both_sexes_present = medians_by_sex[["female", "male"]].dropna()
    mice_per_group = groups_df.groupby(["gene_symbol", "center"], observed=True).size()

    ascending = direction == "lowest"
    aggregated = (
        both_sexes_present.assign(difference=lambda d: d["female"] - d["male"])
        .join(mice_per_group.rename("# mice_in_group"))
        .reset_index()
        .sort_values(by="difference", ascending=ascending)
        .loc[:, result_columns]
        .reset_index(drop=True)
    )
    return aggregated
