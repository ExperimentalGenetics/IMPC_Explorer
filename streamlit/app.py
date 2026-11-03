"""Streamlit app – interactive IMPC data exploration and export tool."""

import logging
import sys
from pathlib import Path

import anndata as ad
import pandas as pd
import streamlit as st

# Allow imports from src/ when running via `streamlit run streamlit/app.py`
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.comparison_data import (
    build_comparison_boxplot_dataframe,
    build_comparison_dataframe,
    build_parallel_plot_dataframe,
)
from src.config import get_project_config
from src.controls import (
    get_assigned_controls,
    get_control_points,
    get_mutant_points,
    get_measurement_dates,
    get_same_week_control_points,
)
from src.data_loader import (
    get_category_colors,
    get_layer_data,
    get_metabolic_parameters,
    get_multi_center_genes,
    get_pagination_config,
    get_parameters_for_procedure,
    get_procedures,
    get_weight_parameters,
    load_adata,
)
from src.export import (
    build_export_dataframe,
    build_weight_trajectory_export_dataframe,
    export_filename,
    to_csv_bytes,
)
from src.filters import build_obs_mask, column_filter_mask, get_obs_column_values
from src.plots import (
    plot_bulk_histogram,
    plot_bulk_timeseries,
    plot_group_boxplot,
    plot_parallel_coordinates,
    plot_parameter_comparison,
    plot_single_gene_timeseries,
    plot_weight_trajectory_bands,
    plot_weight_trajectory_by_week,
)
from src.stats import (
    build_extreme_weight_candidates,
    build_mouse_counts_table,
    build_sex_weight_difference_candidates,
    compute_completeness,
)
from src.weight_data import get_weight_trajectory_points, list_centers_for_gene

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

_COMPARISON_PARAMETER_1_KEY = "comparison_parameter_1"
_COMPARISON_PARAMETER_2_KEY = "comparison_parameter_2"


def _prune_selection(key: str, valid_options: list[str]) -> None:
    """Drop values from a multiselect's session state that are no longer valid.

    Used to keep cascading sidebar filters consistent: when an upstream filter
    narrows the option list of a downstream filter, any previously selected
    value that fell out of the new options is silently removed instead of
    raising a Streamlit widget error.

    Args:
        key: Session state key of the multiselect widget.
        valid_options: Options currently allowed for that widget.
    """
    current = st.session_state.get(key, [])
    pruned = [v for v in current if v in valid_options]
    if pruned != current:
        st.session_state[key] = pruned


def _swap_comparison_parameters() -> None:
    """Swap the two Comparison-tab parameter selections in session state."""
    parameter_1 = st.session_state.get(_COMPARISON_PARAMETER_1_KEY)
    parameter_2 = st.session_state.get(_COMPARISON_PARAMETER_2_KEY)
    if isinstance(parameter_1, str) and isinstance(parameter_2, str):
        st.session_state[_COMPARISON_PARAMETER_1_KEY] = parameter_2
        st.session_state[_COMPARISON_PARAMETER_2_KEY] = parameter_1


def _paginate(
    df: pd.DataFrame,
    key_prefix: str,
    sort_key: tuple[str | int, ...],
    page_size: int,
) -> pd.DataFrame:
    """Slice a sorted DataFrame to the current page, rendering Prev/Next navigation.

    Resets to page 1 whenever `sort_key` changes (e.g. a layer/ranking
    selection that changes the row order/content), so the user doesn't end
    up on a stale, out-of-range page.

    Args:
        df: Already-sorted DataFrame to paginate.
        key_prefix: Short prefix used to namespace the page/session-state
            and widget keys, so multiple tabs can paginate independently.
        sort_key: Tuple identifying the current sort/filter state; a change
            triggers a reset to page 1.
        page_size: Number of rows per page.

    Returns:
        The DataFrame slice for the current page, with a fresh 0-based index.
    """
    if st.session_state.get(f"{key_prefix}_last_params") != sort_key:
        st.session_state[f"{key_prefix}_last_params"] = sort_key
        st.session_state[f"{key_prefix}_page"] = 1

    total_pages = max(1, -(-len(df) // page_size))
    page = min(st.session_state.get(f"{key_prefix}_page", 1), total_pages)

    nav_prev, nav_label, nav_next = st.columns([1, 2, 1])
    with nav_prev:
        if st.button("◀ Previous", disabled=page <= 1, key=f"{key_prefix}_prev_button"):
            st.session_state[f"{key_prefix}_page"] = page - 1
            st.rerun()
    with nav_label:
        st.markdown(f"Page {page} of {total_pages}")
    with nav_next:
        if st.button("Next ▶", disabled=page >= total_pages, key=f"{key_prefix}_next_button"):
            st.session_state[f"{key_prefix}_page"] = page + 1
            st.rerun()

    return df.iloc[(page - 1) * page_size : page * page_size].reset_index(drop=True)


def _table_height(
    row_count: int,
    row_height_pixels: int,
    header_height_pixels: int,
    header_rows: int = 1,
) -> int:
    """Return the pixel height needed to show dataframe headers and all rows."""
    return header_rows * header_height_pixels + row_count * row_height_pixels


def _render_weight_candidate_tab(
    adata: ad.AnnData,
    var_index: str,
    key_prefix: str,
    target_tab_label: str,
    page_size_options: list[int],
    default_page_size: int,
    row_height_pixels: int,
    header_height_pixels: int,
    layer_options: list[str],
    default_layer: str,
) -> None:
    """Render a "gene-knockout candidates by extreme weight parameter" tab.

    Shows a layer selector, a Highest/Lowest ranking toggle, and a paginated
    table of (gene_symbol, center, sex) groups ranked by their median value
    of `var_index` among mutant mice. Selecting a row sets Gene, Center and
    Sex in the sidebar filter (single selection, via the pending-selection +
    st.rerun() pattern also used by the "Multi-center genes" tab).

    Args:
        adata: The full AnnData object.
        var_index: var-index (parameter id) to rank groups by, e.g. "min_6-8".
        key_prefix: Short prefix (e.g. "ew", "lw") used to namespace all
            Streamlit widget/session-state keys, so this function can be
            called for multiple tabs without key collisions.
        target_tab_label: Name of the tab a row selection should point the
            user to, shown in the confirmation message.
        page_size_options: Configured selectable number of rows per page.
        default_page_size: Configured default number of rows per page.
        row_height_pixels: Configured height of one displayed row in pixels.
        header_height_pixels: Configured height of the dataframe header in pixels.
        layer_options: Configured source layers available for the ranking.
        default_layer: Data source pre-selected in the "Data source" radio,
            e.g. `raw` for a parameter whose z-score layers are
            not populated yet.
    """
    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        layer = st.radio(
            "Data source",
            options=layer_options,
            format_func=lambda key: streamlit_config.layer_labels.get(key, key),
            index=layer_options.index(default_layer),
            horizontal=True,
            key=f"{key_prefix}_layer",
        )
    with col2:
        direction_label = st.radio(
            "Ranking",
            options=["Highest", "Lowest"],
            index=0,
            horizontal=True,
            key=f"{key_prefix}_direction",
        )
    with col3:
        page_size = st.radio(
            "Rows per page",
            options=page_size_options,
            index=page_size_options.index(default_page_size),
            horizontal=True,
            key=f"{key_prefix}_page_size",
        )
    direction = direction_label.lower()

    candidates_df = build_extreme_weight_candidates(adata, var_index, layer, direction)
    if candidates_df.empty:
        st.info("No data available for this parameter and layer.")
        return

    page_df = _paginate(candidates_df, key_prefix, (layer, direction, page_size), page_size)

    selection = st.dataframe(
        page_df,
        use_container_width=True,
        hide_index=True,
        height=_table_height(len(page_df), row_height_pixels, header_height_pixels),
        key=f"{key_prefix}_weight_table",
        on_select="rerun",
        selection_mode="single-row",
        column_config={"median": st.column_config.NumberColumn("median", format="%.2f")},
    )
    selected_rows = selection["selection"]["rows"]
    if not selected_rows:
        return

    row = page_df.iloc[selected_rows[0]]
    selected = (row["gene_symbol"], row["center"], row["sex"])
    # The dataframe keeps its row selection across reruns, so only act once
    # per new selection to avoid an infinite rerun loop.
    if st.session_state.get(f"last_{key_prefix}_weight_selection") != selected:
        st.session_state[f"last_{key_prefix}_weight_selection"] = selected
        st.session_state["pending_gene_selection"] = [row["gene_symbol"]]
        st.session_state["pending_center_selection"] = [row["center"]]
        st.session_state["pending_sex_selection"] = [row["sex"]]
        st.rerun()
    st.info(
        f"Gene '{row['gene_symbol']}', center '{row['center']}' and sex "
        f"'{row['sex']}' selected in the side panel. Switch to the "
        f"'{target_tab_label}' tab to view them."
    )


def _render_sex_difference_tab(
    adata: ad.AnnData,
    var_index: str,
    key_prefix: str,
    target_tab_label: str,
    page_size_options: list[int],
    default_page_size: int,
    row_height_pixels: int,
    header_height_pixels: int,
    layer_options: list[str],
    default_layer: str,
) -> None:
    """Render a "gene candidates for sex-dimorphic weight" tab.

    Shows a layer selector, a Highest/Lowest ranking toggle (by the
    female-minus-male median difference), and a paginated table of
    (gene_symbol, center) groups. Selecting a row sets Gene and Center in
    the sidebar filter - sex is intentionally left untouched, since the
    comparison spans both sexes.

    Args:
        adata: The full AnnData object.
        var_index: var-index (parameter id) to compare, e.g. "max_14-16".
        key_prefix: Short prefix used to namespace all Streamlit widget/
            session-state keys, so this function can be called for
            multiple tabs without key collisions.
        target_tab_label: Name of the tab a row selection should point the
            user to, shown in the confirmation message.
        page_size_options: Configured selectable number of rows per page.
        default_page_size: Configured default number of rows per page.
        row_height_pixels: Configured height of one displayed row in pixels.
        header_height_pixels: Configured height of the dataframe header in pixels.
        layer_options: Configured source layers available for the ranking.
        default_layer: Data source pre-selected in the "Data source" radio.
    """
    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        layer = st.radio(
            "Data source",
            options=layer_options,
            format_func=lambda key: streamlit_config.layer_labels.get(key, key),
            index=layer_options.index(default_layer),
            horizontal=True,
            key=f"{key_prefix}_layer",
        )
    with col2:
        direction_label = st.radio(
            "Ranking",
            options=["Highest", "Lowest"],
            index=0,
            horizontal=True,
            key=f"{key_prefix}_direction",
        )
    with col3:
        page_size = st.radio(
            "Rows per page",
            options=page_size_options,
            index=page_size_options.index(default_page_size),
            horizontal=True,
            key=f"{key_prefix}_page_size",
        )
    direction = direction_label.lower()

    candidates_df = build_sex_weight_difference_candidates(adata, var_index, layer, direction)
    if candidates_df.empty:
        st.info("No data available for this parameter and layer.")
        return

    page_df = _paginate(candidates_df, key_prefix, (layer, direction, page_size), page_size)

    selection = st.dataframe(
        page_df,
        use_container_width=True,
        hide_index=True,
        height=_table_height(len(page_df), row_height_pixels, header_height_pixels),
        key=f"{key_prefix}_weight_table",
        on_select="rerun",
        selection_mode="single-row",
        column_config={"difference": st.column_config.NumberColumn("difference", format="%.2f")},
    )
    selected_rows = selection["selection"]["rows"]
    if not selected_rows:
        return

    row = page_df.iloc[selected_rows[0]]
    selected = (row["gene_symbol"], row["center"])
    # The dataframe keeps its row selection across reruns, so only act once
    # per new selection to avoid an infinite rerun loop.
    if st.session_state.get(f"last_{key_prefix}_weight_selection") != selected:
        st.session_state[f"last_{key_prefix}_weight_selection"] = selected
        st.session_state["pending_gene_selection"] = [row["gene_symbol"]]
        st.session_state["pending_center_selection"] = [row["center"]]
        st.rerun()
    st.info(
        f"Gene '{row['gene_symbol']}' and center '{row['center']}' selected in the "
        f"side panel. Switch to the '{target_tab_label}' tab to view them."
    )


# ── Page configuration ────────────────────────────────────────────────────────
project_config = get_project_config()
streamlit_config = project_config.streamlit
st.set_page_config(
    page_title=streamlit_config.page_title,
    page_icon=streamlit_config.page_icon,
    layout=streamlit_config.layout,
)
st.title(streamlit_config.title)

# ── Load data ─────────────────────────────────────────────────────────────────
adata = load_adata()
category_colors = get_category_colors()
pagination_config = get_pagination_config()

# Consume a pending gene selection (set by the "Multi-center genes" tab) before
# the sidebar's Gene filter widget is instantiated below.
if "pending_gene_selection" in st.session_state:
    st.session_state["filter_genes"] = st.session_state.pop("pending_gene_selection")
if "pending_center_selection" in st.session_state:
    st.session_state["filter_centers"] = st.session_state.pop("pending_center_selection")
if "pending_sex_selection" in st.session_state:
    st.session_state["filter_sexes"] = st.session_state.pop("pending_sex_selection")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    # 1. Select mice
    st.subheader("1. Select mice")

    genes = st.multiselect(
        "Gene",
        options=get_obs_column_values(adata, "gene_symbol"),
        key="filter_genes",
        placeholder="All genes",
    )
    mask_after_genes = column_filter_mask(adata, "gene_symbol", genes)

    center_options = get_obs_column_values(adata, "center", mask_after_genes)
    _prune_selection("filter_centers", center_options)
    centers = st.multiselect(
        "Center",
        options=center_options,
        key="filter_centers",
        placeholder="All centers",
    )
    mask_after_centers = mask_after_genes & column_filter_mask(adata, "center", centers)

    sex_options = get_obs_column_values(adata, "sex", mask_after_centers)
    _prune_selection("filter_sexes", sex_options)
    sexes = st.multiselect(
        "Sex",
        options=sex_options,
        key="filter_sexes",
        placeholder="All",
    )
    mask_after_sexes = mask_after_centers & column_filter_mask(adata, "sex", sexes)

    cohort_options = get_obs_column_values(adata, "cohort_type", mask_after_sexes)
    _prune_selection("filter_cohorts", cohort_options)
    cohort_types = st.multiselect(
        "Cohort type",
        options=cohort_options,
        key="filter_cohorts",
        placeholder="All",
    )
    mask_after_cohorts = mask_after_sexes & column_filter_mask(adata, "cohort_type", cohort_types)

    zygosity_options = get_obs_column_values(adata, "zygosity", mask_after_cohorts)
    _prune_selection("filter_zygosities", zygosity_options)
    zygosities = st.multiselect(
        "Zygosity",
        options=zygosity_options,
        key="filter_zygosities",
        placeholder="All",
    )

    # 2. Select parameters
    st.subheader("2. Select parameters")

    parameter_mode = st.radio(
        "Parameter source",
        options=["Metabolic Panel", "Custom"],
        index=0,
        horizontal=True,
    )

    if parameter_mode == "Metabolic Panel":
        param_df = get_metabolic_parameters(adata)
    else:
        all_procedures = get_procedures(adata)
        selected_procedures = st.multiselect(
            "Procedure",
            options=all_procedures,
            default=[],
            placeholder="Select procedure …",
        )
        param_df = (
            get_parameters_for_procedure(adata, selected_procedures)
            if selected_procedures
            else adata.var[["work_name"]]
        )

    mode_param_options = {f"({idx}) - {row['work_name']}": idx for idx, row in param_df.iterrows()}

    # Keep parameters selected in a previous mode/procedure available as options,
    # so switching "Parameter source" doesn't drop the existing selection.
    previously_selected_labels = st.session_state.get("selected_parameters", [])
    carried_over_options = {
        label: label.split(") - ", 1)[0][1:] for label in previously_selected_labels
    }
    param_options = {**carried_over_options, **mode_param_options}

    selected_param_names = st.multiselect(
        "Parameter",
        options=list(param_options.keys()),
        key="selected_parameters",
        placeholder="Select parameter …",
    )
    selected_var_indices = [param_options[n] for n in selected_param_names]

    # 3. Select data layer
    st.subheader("3. Select data layer")
    available_layers = [
        key
        for key in streamlit_config.layer_display_order
        if project_config.global_config.layers[key] == "X"
        or project_config.global_config.layers[key] in adata.layers
    ]
    layer = st.radio(
        "Data source",
        options=available_layers,
        format_func=lambda key: streamlit_config.layer_labels.get(key, key),
        index=0,
    )

    # 4. Controls
    st.subheader("4. Controls")
    control_method = st.radio(
        "Assigned controls",
        options=streamlit_config.control_methods,
        format_func=lambda key: streamlit_config.control_labels[key],
        index=streamlit_config.control_methods.index(streamlit_config.default_control_method),
    )

# ── Main area ─────────────────────────────────────────────────────────────────
obs_mask = build_obs_mask(
    adata,
    centers=centers,
    sexes=sexes,
    cohort_types=cohort_types,
    zygosities=zygosities,
    genes=genes,
)
n_mice = int(obs_mask.sum())

# "Bulk plots" ignores the sidebar Gene selection on purpose (see tab body).
bulk_obs_mask = build_obs_mask(
    adata,
    centers=centers,
    sexes=sexes,
    cohort_types=cohort_types,
    zygosities=zygosities,
    genes=[],
)

# Metrics row (always visible)
col_release, col1, col2, col3, col4 = st.columns(5)
col_release.metric("IMPC release", str(adata.uns.get("IMPC_release", "n/a")))
col1.metric("Mice", f"{n_mice:,}")
col2.metric("Centers", adata.obs.loc[obs_mask, "center"].nunique())
col3.metric("Genes", adata.obs.loc[obs_mask, "gene_symbol"].nunique())
col4.metric("Parameters selected", len(selected_var_indices))

st.divider()

if n_mice < streamlit_config.minimum_mice_warning:
    st.warning(
        "Too few mice after filtering "
        f"(< {streamlit_config.minimum_mice_warning}). Please adjust the filters."
    )

else:
    (
        tab_data,
        tab_plots,
        tab_single_gene,
        tab_comparison,
        tab_weight_curves,
        tab_multi_center,
        tab_early_weight,
        tab_late_weight,
        tab_weight_gain,
        tab_females_more,
    ) = st.tabs(
        [
            "Data",
            "Bulk plots",
            "Single gene plots",
            "Comparison",
            "Weight curves",
            "Multi-center genes",
            "Early weight",
            "Late weight",
            "Weight gain",
            "Females > males",
        ]
    )

    with tab_data:
        # ── Data tab ──────────────────────────────────────────────────────────
        st.subheader("Selection statistics")

        obs_subset = adata.obs.loc[obs_mask]

        # Pivot table: mice per center × (sex, cohort_type)
        counts_table = build_mouse_counts_table(obs_subset)
        st.markdown("**Number of mice per center and group (sex × cohort type)**")
        st.dataframe(
            counts_table,
            use_container_width=True,
            height=_table_height(
                len(counts_table),
                pagination_config.row_height_pixels,
                pagination_config.header_height_pixels,
                streamlit_config.selection_statistics_header_rows,
            ),
        )

        st.markdown(f"**Number of selected parameters:** {len(selected_var_indices)}")

        if selected_var_indices:
            completeness = compute_completeness(adata, obs_mask, selected_var_indices, layer)
            st.markdown(f"**Completeness (non-missing values):** {completeness:.1%}")
        else:
            st.info("Please select at least one parameter to compute completeness.")

        st.divider()

        # Export button + preview
        st.subheader("CSV export")
        if selected_var_indices:
            export_df = build_export_dataframe(adata, obs_mask, selected_var_indices, layer)
            csv_bytes = to_csv_bytes(export_df)
            fname = export_filename(selected_var_indices)
            st.markdown("**Preview (first 5 rows)**")
            st.dataframe(
                export_df.head(5),
                use_container_width=True,
                hide_index=True,
                column_config={col: st.column_config.Column(width="small") for col in export_df.columns},
            )

            st.download_button(
                label=f"⬇ Download CSV ({len(export_df):,} rows × {len(export_df.columns):,} columns)",
                data=csv_bytes,
                file_name=fname,
                mime="text/csv",
            )
            st.caption(f"File: `{fname}` · Format: comma-separated, decimal point `.`, strings quoted with `\"`")
        else:
            st.info("Please select at least one parameter to start the export.")

    with tab_plots:
        # ── Bulk plots tab ────────────────────────────────────────────────────────
        st.warning(
            "These plots show all data points for the selected parameter from "
            "all centers. Gene selections from the side panel will be ignored."
        )
        if not selected_var_indices:
            st.info("Please select at least one parameter.")
        else:
            # Visualization options
            vis_col1, vis_col2 = st.columns([1, 2])
            with vis_col1:
                plot_type = st.radio(
                    "Plot type",
                    options=["Histogram", "Time series"],
                    horizontal=True,
                )
            with vis_col2:
                st.caption("Coloring: control vs. mutant per sex (global category colors)")

            st.divider()

            if plot_type == "Histogram":
                hist_param_name = st.selectbox(
                    "Parameter", options=selected_param_names, key="bulk_hist_param"
                )
                hist_param_id = param_options[hist_param_name]
                data = get_layer_data(adata, [hist_param_id], bulk_obs_mask, layer)
                obs_subset = adata.obs.loc[bulk_obs_mask]
                if data[hist_param_id].dropna().empty:
                    st.info("No data available for this parameter with the current filters.")
                else:
                    fig = plot_bulk_histogram(
                        data,
                        obs_subset,
                        hist_param_id,
                        adata.var,
                        category_colors,
                        streamlit_config.bulk_plot_facet_vertical_spacing,
                        streamlit_config.bulk_plot_facet_title_yshift_pixels,
                    )
                    st.plotly_chart(fig, use_container_width=True, key="plots_histogram_chart")

            else:
                ts_param_name = st.selectbox(
                    "Parameter", options=selected_param_names, key="bulk_ts_param"
                )
                ts_param_id = param_options[ts_param_name]

                ts_values_df = get_layer_data(adata, [ts_param_id], bulk_obs_mask, layer)
                ts_dates = get_measurement_dates(adata, ts_param_id, bulk_obs_mask)
                ts_df = adata.obs.loc[
                    bulk_obs_mask, ["mouse_id", "sex", "cohort_type", "gene_symbol", "zygosity", "center"]
                ].reset_index(drop=True)
                ts_df = ts_df.assign(
                    measurement_date=ts_dates.to_numpy(),
                    value=ts_values_df[ts_param_id].to_numpy(),
                ).dropna(subset=["measurement_date", "value"])

                if ts_df.empty:
                    st.info("No data available for this parameter with the current filters.")
                else:
                    fig = plot_bulk_timeseries(
                        ts_df,
                        category_colors,
                        ts_param_id,
                        adata.var,
                        streamlit_config.bulk_plot_facet_vertical_spacing,
                    )
                    st.plotly_chart(fig, use_container_width=True, key="plots_timeseries_chart")

    with tab_single_gene:
        # ── Single gene tab ──────────────────────────────────────────────────────
        if not selected_var_indices:
            st.info("Please select at least one parameter.")
        else:
            # Visualization options
            vis_col1, vis_col2 = st.columns([1, 2])
            with vis_col1:
                plot_type = st.radio(
                    "Plot type",
                    options=["Boxplot", "Time series"],
                    horizontal=True,
                    key="sg_plot_type",
                )
            with vis_col2:
                st.caption("Coloring: control vs. mutant per sex (global category colors)")

            st.divider()

            if plot_type == "Boxplot":
                if not genes:
                    st.info("Please select gene(s) in the side panel first.")
                else:
                    bp_col1, bp_col2 = st.columns([1, 1])
                    with bp_col1:
                        bp_gene = st.selectbox("Gene", options=genes, index=0, key="sg_boxplot_gene")
                    bp_centers = list_centers_for_gene(adata, bp_gene)
                    if len(bp_centers) > 1:
                        with bp_col2:
                            bp_center = st.selectbox(
                                "Center", options=bp_centers, index=0, key="sg_boxplot_center"
                            )
                    else:
                        bp_center = bp_centers[0]
                        with bp_col2:
                            st.caption(f"Center: {bp_center}")

                    for param_id in selected_var_indices:
                        control_values_by_sex = {
                            "female": get_assigned_controls(
                                adata, control_method, param_id, bp_gene, bp_center, "female", layer
                            ),
                            "male": get_assigned_controls(
                                adata, control_method, param_id, bp_gene, bp_center, "male", layer
                            ),
                        }
                        mutant_points_by_sex = {
                            "female": get_mutant_points(
                                adata,
                                param_id,
                                bp_gene,
                                bp_center,
                                "female",
                                layer,
                                zygosities,
                            ),
                            "male": get_mutant_points(
                                adata,
                                param_id,
                                bp_gene,
                                bp_center,
                                "male",
                                layer,
                                zygosities,
                            ),
                        }
                        fig = plot_group_boxplot(
                            control_values_by_sex,
                            mutant_points_by_sex,
                            category_colors,
                            streamlit_config.mutant_zygosity_symbols,
                            streamlit_config.mutant_point_jitter_width,
                            streamlit_config.mutant_point_size,
                            param_id,
                            adata.var,
                            bp_gene,
                            bp_center,
                        )
                        st.plotly_chart(fig, use_container_width=True, key=f"sg_boxplot_{param_id}")

            else:
                if not genes:
                    st.info("Please select gene(s) in the side panel first.")
                else:
                    ts_col1, ts_col2, ts_col3, ts_col4 = st.columns([1, 1, 1, 1])
                    with ts_col1:
                        ts_gene = st.selectbox("Gene", options=genes, index=0, key="sg_ts_gene")
                    ts_centers = list_centers_for_gene(adata, ts_gene)
                    with ts_col2:
                        if len(ts_centers) > 1:
                            ts_center = st.selectbox(
                                "Center", options=ts_centers, index=0, key="sg_ts_center"
                            )
                        else:
                            ts_center = ts_centers[0]
                            st.caption(f"Center: {ts_center}")
                    with ts_col3:
                        ts_param_name = st.selectbox(
                            "Parameter",
                            options=selected_param_names,
                            key="sg_ts_param_name",
                        )
                    ts_param_id = param_options[ts_param_name]
                    with ts_col4:
                        ts_sex = st.selectbox(
                            "Sex", options=["(all)", "female", "male"], index=0, key="sg_ts_sex"
                        )

                    background_controls_df = get_control_points(
                        adata, ts_param_id, ts_center, ts_sex, layer
                    )
                    mutant_df = get_mutant_points(
                        adata, ts_param_id, ts_gene, ts_center, ts_sex, layer, zygosities
                    )
                    matched_controls_df = get_same_week_control_points(
                        adata, ts_param_id, ts_gene, ts_center, ts_sex, layer, zygosities
                    )
                    fig = plot_single_gene_timeseries(
                        background_controls_df,
                        mutant_df,
                        matched_controls_df,
                        category_colors,
                        ts_param_id,
                        adata.var,
                        ts_gene,
                        ts_center,
                    )
                    st.plotly_chart(fig, use_container_width=True, key="sg_timeseries_chart")

    with tab_comparison:
        # ── Paired parameter comparison tab ────────────────────────────────
        comparison_plot_type = st.radio(
            "Plot type",
            options=["Scatter plot", "Parallel plot"],
            index=0,
            horizontal=True,
            key="comparison_plot_type",
        )
        if comparison_plot_type == "Parallel plot":
            parallel_missing_requirements: list[str] = []
            if not genes:
                parallel_missing_requirements.append("at least one gene")
            if len(selected_var_indices) < 2:
                parallel_missing_requirements.append("at least two parameters")

            if parallel_missing_requirements:
                st.warning(
                    "Parallel plot requires "
                    + " and ".join(parallel_missing_requirements)
                    + " to be selected in the side panel."
                )
            else:
                if st.session_state.get("parallel_gene") not in genes:
                    st.session_state["parallel_gene"] = genes[0]

                parallel_gene_col, parallel_center_col, parallel_layer_col = st.columns(
                    [1, 1, 1]
                )
                with parallel_gene_col:
                    parallel_gene = st.selectbox(
                        "Gene",
                        options=genes,
                        key="parallel_gene",
                    )

                parallel_centers = list_centers_for_gene(adata, parallel_gene)
                if not parallel_centers:
                    st.warning("No phenotyping centre is available for the selected gene.")
                else:
                    if st.session_state.get("parallel_center") not in parallel_centers:
                        st.session_state["parallel_center"] = parallel_centers[0]
                    with parallel_center_col:
                        if len(parallel_centers) > 1:
                            parallel_center = st.selectbox(
                                "Center",
                                options=parallel_centers,
                                key="parallel_center",
                            )
                        else:
                            parallel_center = parallel_centers[0]
                            st.caption(f"Center: {parallel_center}")

                    parallel_layer_options = [
                        option
                        for option in streamlit_config.comparison_parallel_layer_options
                        if option in available_layers
                    ]
                    if not parallel_layer_options:
                        st.warning("No standardised data layer is available for the Parallel plot.")
                    else:
                        if st.session_state.get("parallel_layer") not in parallel_layer_options:
                            default_parallel_layer = (
                                streamlit_config.comparison_parallel_default_layer
                            )
                            st.session_state["parallel_layer"] = (
                                default_parallel_layer
                                if default_parallel_layer in parallel_layer_options
                                else parallel_layer_options[0]
                            )
                        with parallel_layer_col:
                            parallel_layer = st.radio(
                                "Data source",
                                options=parallel_layer_options,
                                format_func=lambda key: streamlit_config.layer_labels.get(
                                    key,
                                    key,
                                ),
                                key="parallel_layer",
                            )

                        parallel_df = build_parallel_plot_dataframe(
                            adata,
                            parallel_gene,
                            parallel_center,
                            selected_var_indices,
                            parallel_layer,
                            control_method,
                            sexes,
                            cohort_types,
                            zygosities,
                        )
                        if parallel_df.empty:
                            st.info(
                                "No mice have complete measurements across all selected "
                                "parameters for this selection and control-assignment method."
                            )
                        else:
                            st.caption(
                                f"{len(parallel_df):,} mice with complete trajectories across "
                                f"{len(selected_var_indices):,} parameters."
                            )
                            parallel_figure = plot_parallel_coordinates(
                                parallel_df,
                                selected_var_indices,
                                adata.var,
                                category_colors,
                                parallel_gene,
                                parallel_center,
                                streamlit_config.layer_labels.get(
                                    parallel_layer,
                                    parallel_layer,
                                ),
                                streamlit_config.comparison_parallel_minimum_width_pixels,
                                streamlit_config.comparison_parallel_width_per_parameter_pixels,
                                streamlit_config.comparison_parallel_height_pixels,
                                streamlit_config.comparison_parallel_line_width,
                                streamlit_config.comparison_parallel_line_opacity,
                            )
                            st.plotly_chart(
                                parallel_figure,
                                use_container_width=False,
                                key="comparison_parallel_chart",
                            )

        missing_requirements: list[str] = []
        if comparison_plot_type == "Scatter plot":
            if not genes:
                missing_requirements.append("at least one gene")
            if len(selected_var_indices) < 2:
                missing_requirements.append("at least two parameters")

        if comparison_plot_type == "Scatter plot" and missing_requirements:
            st.warning(
                "Comparison requires "
                + " and ".join(missing_requirements)
                + " to be selected in the side panel."
            )
        elif comparison_plot_type == "Scatter plot":
            if st.session_state.get("comparison_gene") not in genes:
                st.session_state["comparison_gene"] = genes[0]

            gene_col, center_col = st.columns([1, 1])
            with gene_col:
                comparison_gene = st.selectbox(
                    "Gene",
                    options=genes,
                    key="comparison_gene",
                )

            comparison_centers = list_centers_for_gene(adata, comparison_gene)
            if not comparison_centers:
                st.warning("No phenotyping centre is available for the selected gene.")
            else:
                if st.session_state.get("comparison_center") not in comparison_centers:
                    st.session_state["comparison_center"] = comparison_centers[0]
                with center_col:
                    if len(comparison_centers) > 1:
                        comparison_center = st.selectbox(
                            "Center",
                            options=comparison_centers,
                            key="comparison_center",
                        )
                    else:
                        comparison_center = comparison_centers[0]
                        st.caption(f"Center: {comparison_center}")

                if st.session_state.get(_COMPARISON_PARAMETER_1_KEY) not in selected_param_names:
                    st.session_state[_COMPARISON_PARAMETER_1_KEY] = selected_param_names[0]
                comparison_parameter_1_name = st.session_state[
                    _COMPARISON_PARAMETER_1_KEY
                ]
                parameter_2_options = [
                    name for name in selected_param_names if name != comparison_parameter_1_name
                ]
                if (
                    st.session_state.get(_COMPARISON_PARAMETER_2_KEY)
                    not in parameter_2_options
                ):
                    st.session_state[_COMPARISON_PARAMETER_2_KEY] = parameter_2_options[0]

                comparison_layer_options = [
                    option
                    for option in streamlit_config.comparison_layer_options
                    if option in available_layers
                ]
                if st.session_state.get("comparison_layer") not in comparison_layer_options:
                    default_comparison_layer = streamlit_config.comparison_default_layer
                    st.session_state["comparison_layer"] = (
                        default_comparison_layer
                        if default_comparison_layer in comparison_layer_options
                        else comparison_layer_options[0]
                    )

                parameter_1_col, parameter_2_col, swap_col, layer_col = st.columns(
                    [1.4, 1.4, 0.7, 1.2]
                )
                with parameter_1_col:
                    comparison_parameter_1_name = st.selectbox(
                        "Parameter 1",
                        options=selected_param_names,
                        key=_COMPARISON_PARAMETER_1_KEY,
                    )
                parameter_2_options = [
                    name for name in selected_param_names if name != comparison_parameter_1_name
                ]
                if (
                    st.session_state.get(_COMPARISON_PARAMETER_2_KEY)
                    not in parameter_2_options
                ):
                    st.session_state[_COMPARISON_PARAMETER_2_KEY] = parameter_2_options[0]
                with parameter_2_col:
                    comparison_parameter_2_name = st.selectbox(
                        "Parameter 2",
                        options=parameter_2_options,
                        key=_COMPARISON_PARAMETER_2_KEY,
                    )
                with swap_col:
                    st.button(
                        "⇄ Swap",
                        key="comparison_swap_parameters",
                        on_click=_swap_comparison_parameters,
                        use_container_width=True,
                    )
                with layer_col:
                    comparison_layer = st.radio(
                        "Data source",
                        options=comparison_layer_options,
                        format_func=lambda key: streamlit_config.layer_labels.get(key, key),
                        key="comparison_layer",
                    )

                comparison_parameter_1 = param_options[comparison_parameter_1_name]
                comparison_parameter_2 = param_options[comparison_parameter_2_name]
                comparison_df = build_comparison_dataframe(
                    adata,
                    comparison_gene,
                    comparison_center,
                    comparison_parameter_1,
                    comparison_parameter_2,
                    comparison_layer,
                    control_method,
                    sexes,
                    cohort_types,
                    zygosities,
                )
                parameter_1_boxplot_df = build_comparison_boxplot_dataframe(
                    adata,
                    comparison_gene,
                    comparison_center,
                    comparison_parameter_1,
                    comparison_layer,
                    control_method,
                    sexes,
                    cohort_types,
                    zygosities,
                )
                parameter_2_boxplot_df = build_comparison_boxplot_dataframe(
                    adata,
                    comparison_gene,
                    comparison_center,
                    comparison_parameter_2,
                    comparison_layer,
                    control_method,
                    sexes,
                    cohort_types,
                    zygosities,
                )

                st.info(
                    "The scatterplot shows only mice with measurements for both parameters. "
                    "Each boxplot includes all mice available for its individual parameter, "
                    "so the represented sample sets can differ."
                )
                if (
                    comparison_df.empty
                    and parameter_1_boxplot_df.empty
                    and parameter_2_boxplot_df.empty
                ):
                    st.info(
                        "No measurements are available for this selection and "
                        "control-assignment method."
                    )
                else:
                    if comparison_df.empty:
                        st.warning(
                            "No mice have valid paired measurements for the scatterplot. "
                            "Available single-parameter values are shown in the boxplots."
                        )
                    comparison_figure = plot_parameter_comparison(
                        comparison_df,
                        parameter_1_boxplot_df,
                        parameter_2_boxplot_df,
                        category_colors,
                        streamlit_config.comparison_sex_symbols,
                        streamlit_config.comparison_point_size,
                        streamlit_config.comparison_control_marker_line_width,
                        comparison_parameter_1,
                        comparison_parameter_2,
                        adata.var,
                        comparison_gene,
                        comparison_center,
                        streamlit_config.layer_labels.get(
                            comparison_layer,
                            comparison_layer,
                        ),
                        comparison_layer == "raw",
                        streamlit_config.comparison_figure_size_pixels,
                        streamlit_config.comparison_subplot_column_widths,
                        streamlit_config.comparison_subplot_row_heights,
                        streamlit_config.comparison_subplot_horizontal_spacing,
                        streamlit_config.comparison_subplot_vertical_spacing,
                    )
                    _, comparison_plot_col, _ = st.columns(
                        streamlit_config.comparison_layout_column_ratios
                    )
                    with comparison_plot_col:
                        st.plotly_chart(
                            comparison_figure,
                            use_container_width=False,
                            key="comparison_scatter_chart",
                        )

    with tab_weight_curves:
        # ── Weight curves tab ────────────────────────────────────────────────────
        if not genes:
            st.info("Please select gene(s) in the side panel first.")
        else:
            wc_col1, wc_col2 = st.columns([1, 1])
            with wc_col1:
                wc_gene = st.selectbox("Gene", options=genes, index=0)
            wc_centers = list_centers_for_gene(adata, wc_gene)
            if len(wc_centers) > 1:
                with wc_col2:
                    wc_center = st.selectbox("Center", options=wc_centers, index=0)
            else:
                wc_center = wc_centers[0]
                with wc_col2:
                    st.caption(f"Center: {wc_center}")

            trajectory_df = get_weight_trajectory_points(
                adata,
                wc_gene,
                wc_center,
                control_method,
                sexes,
                zygosities,
            )
            if trajectory_df.empty:
                st.info("No weight/age data available for this gene and center.")
            else:
                fig = plot_weight_trajectory_by_week(
                    trajectory_df,
                    category_colors,
                    wc_gene,
                    wc_center,
                )
                st.plotly_chart(fig, use_container_width=True, key="weight_trajectory_chart")

                fig_bands = plot_weight_trajectory_bands(
                    trajectory_df,
                    category_colors,
                    wc_gene,
                    wc_center,
                )
                st.plotly_chart(fig_bands, use_container_width=True, key="weight_trajectory_bands_chart")

                st.divider()
                st.subheader("CSV export")
                wc_export_df = build_weight_trajectory_export_dataframe(adata, trajectory_df)
                st.markdown("**Preview (first 5 rows)**")
                st.dataframe(
                    wc_export_df.head(5),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        col: st.column_config.Column(width="small") for col in wc_export_df.columns
                    },
                )
                wc_csv_bytes = to_csv_bytes(wc_export_df)
                wc_fname = export_filename([wc_gene, wc_center])
                st.download_button(
                    label=(
                        f"⬇ Download CSV ({len(wc_export_df):,} rows × "
                        f"{len(wc_export_df.columns):,} columns)"
                    ),
                    data=wc_csv_bytes,
                    file_name=wc_fname,
                    mime="text/csv",
                    key="weight_trajectory_download_button",
                )
                st.caption(
                    f"File: `{wc_fname}` · Format: comma-separated, decimal point `.`, "
                    'strings quoted with `"`'
                )

    with tab_multi_center:
        # ── Multi-center genes tab ───────────────────────────────────────────────
        multi_center_df = get_multi_center_genes(adata)
        st.caption(f"{len(multi_center_df):,} genes appear in more than one center.")

        selection = st.dataframe(
            multi_center_df,
            use_container_width=True,
            hide_index=True,
            key="multi_center_table",
            on_select="rerun",
            selection_mode="multi-row",
        )
        selected_rows = selection["selection"]["rows"]
        if selected_rows:
            selected_genes = sorted(multi_center_df.iloc[selected_rows]["gene_symbol"].tolist())
            # The dataframe keeps its row selection across reruns, so only act
            # once per new selection to avoid an infinite rerun loop.
            if st.session_state.get("last_multi_center_selection") != selected_genes:
                st.session_state["last_multi_center_selection"] = selected_genes
                st.session_state["pending_gene_selection"] = selected_genes
                st.rerun()
            st.info(
                f"{len(selected_genes)} gene(s) selected in the Gene filter: "
                f"{', '.join(selected_genes)}. Switch to the Data tab to view them."
            )

    with tab_early_weight:
        # ── Early weight tab ─────────────────────────────────────────────────────
        weight_parameters = get_weight_parameters()
        _render_weight_candidate_tab(
            adata,
            weight_parameters["early_weight"],
            "ew",
            "Weight curves",
            pagination_config.page_size_options,
            pagination_config.default_page_size,
            pagination_config.row_height_pixels,
            pagination_config.header_height_pixels,
            streamlit_config.ranking_layer_options,
            streamlit_config.ranking_default_layers["early_weight"],
        )

    with tab_late_weight:
        # ── Late weight tab ──────────────────────────────────────────────────────
        weight_parameters = get_weight_parameters()
        _render_weight_candidate_tab(
            adata,
            weight_parameters["late_weight"],
            "lw",
            "Weight curves",
            pagination_config.page_size_options,
            pagination_config.default_page_size,
            pagination_config.row_height_pixels,
            pagination_config.header_height_pixels,
            streamlit_config.ranking_layer_options,
            streamlit_config.ranking_default_layers["late_weight"],
        )

    with tab_weight_gain:
        # ── Weight gain tab ──────────────────────────────────────────────────────
        weight_parameters = get_weight_parameters()
        _render_weight_candidate_tab(
            adata,
            weight_parameters["weight_gain"],
            "wg",
            "Weight curves",
            pagination_config.page_size_options,
            pagination_config.default_page_size,
            pagination_config.row_height_pixels,
            pagination_config.header_height_pixels,
            streamlit_config.ranking_layer_options,
            streamlit_config.ranking_default_layers["weight_gain"],
        )

    with tab_females_more:
        # ── Females > males tab ──────────────────────────────────────────────────
        weight_parameters = get_weight_parameters()
        _render_sex_difference_tab(
            adata,
            weight_parameters["late_weight"],
            "fm",
            "Weight curves",
            pagination_config.page_size_options,
            pagination_config.default_page_size,
            pagination_config.row_height_pixels,
            pagination_config.header_height_pixels,
            streamlit_config.ranking_layer_options,
            streamlit_config.ranking_default_layers["late_weight"],
        )
