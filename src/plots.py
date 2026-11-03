"""Interactive Plotly charts for the IMPC Streamlit app."""

import logging

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from plotly.subplots import make_subplots

from src.config import get_project_config

log = logging.getLogger(__name__)

# Sex colors: female = orange, male = blue
_SEX_COLORS: dict[str, str] = {"female": "#FE6100", "male": "#648FFF"}
_SEX_COLOR_DEFAULT = "#785EF0"  # fallback for unknown values

# Palette for non-sex groupings (Okabe-Ito, colorblind-safe for all common
# types of color vision deficiency, no redundant hues)
_PALETTE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442",
            "#0072B2", "#D55E00", "#CC79A7", "#000000"]

# Deliberately longer than _PALETTE and of a different length, so cycling
# color (i % len(_PALETTE)) and symbol (i % len(_SYMBOLS)) independently never
# repeats the same color+symbol combination before 24 groups (lcm(8, 12)).
_SYMBOLS = ["circle", "square", "diamond", "triangle-up",
            "triangle-down", "triangle-left", "triangle-right", "pentagon",
            "hexagon", "star", "cross", "x"]

# Zygosity values treated as heterozygous for the combined category; all other
# values (homozygote, wildtype, baseline, missing) are treated as homozygous.
_ZYGOSITY_HET_VALUES = {"heterozygote", "hemizygote"}

# Nominal figure width used to scale the height of per-center faceted plots
# (height = n_centers * this / 2), since Streamlit's use_container_width
# stretches the actual displayed width independently of this value.
_BULK_FACET_REFERENCE_WIDTH = 1000

# Marker shape per sex (circle/square).
_SEX_SYMBOLS = {"female": "circle", "male": "square"}

# Deterministic per-mouse x-jitter for plot_weight_trajectory_by_week, so
# points don't move between Streamlit reruns.
_WEIGHT_TRAJECTORY_JITTER_SEED = 42
_WEIGHT_TRAJECTORY_JITTER_WIDTH = 0.15


def _sex_color_map(sexes: list[str]) -> dict[str, str]:
    """Return color mapping for sex values."""
    return {s: _SEX_COLORS.get(s, _SEX_COLOR_DEFAULT) for s in sexes}


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert a '#RRGGBB' color to an 'rgba(r, g, b, alpha)' string."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


def label_for_parameter(param_id: str, var_df: pd.DataFrame) -> str:
    """Return a human-readable label for a parameter ID."""
    if param_id in var_df.index:
        return str(var_df.loc[param_id, "work_name"]).replace("_", " ")
    return param_id


def _title_for_parameter(param_id: str, var_df: pd.DataFrame) -> str:
    """Return a sentence-style title for a parameter ID."""
    label = label_for_parameter(param_id, var_df)
    return label[:1].upper() + label[1:]


def _unit_label(param_id: str, var_df: pd.DataFrame) -> str:
    """Return a bracketed parameter unit, with `[-]` for missing units."""
    unit = var_df.loc[param_id, "unit"] if param_id in var_df.index else None
    if pd.isna(unit) or not str(unit).strip():
        return "[-]"
    return f"[{unit}]"


def _combined_control_mutant_category(obs: pd.DataFrame) -> pd.Series:
    """Return 'controls_{sex}' / 'mutants_{sex}_hom' per row, from the
    already-filtered population (no per-gene control matching).

    Zygosity is always collapsed to "hom" for mutants, consistent with
    `plot_group_boxplot`.

    Args:
        obs: DataFrame with 'cohort_type' and 'sex' columns.

    Returns:
        Series of category strings, aligned to obs.
    """
    control_cohort = get_project_config().global_config.control_cohort
    is_control = obs["cohort_type"].astype(str) == control_cohort
    categories = np.where(
        is_control,
        "controls_" + obs["sex"].astype(str),
        "mutants_" + obs["sex"].astype(str) + "_hom",
    )
    return pd.Series(categories, index=obs.index)


_COMPARISON_GROUP_ORDER = [
    "controls_female",
    "mutants_female_hom",
    "controls_male",
    "mutants_male_hom",
]
_COMPARISON_GROUP_LABELS = {
    "controls_female": "Female control",
    "mutants_female_hom": "Female mutant",
    "controls_male": "Male control",
    "mutants_male_hom": "Male mutant",
}
_COMPARISON_GROUP_SHORT_LABELS = {
    "controls_female": "F ctrl",
    "mutants_female_hom": "F mut",
    "controls_male": "M ctrl",
    "mutants_male_hom": "M mut",
}


def _add_compact_comparison_boxplots(
    figure: go.Figure,
    boxplot_df: pd.DataFrame,
    category_colors: dict[str, str],
    orientation: str,
    row: int,
    column: int,
    parameter_title: str,
) -> None:
    """Add compact group boxplots without individual observations."""
    if boxplot_df.empty:
        figure.add_annotation(
            text="No values",
            showarrow=False,
            x=0.5,
            y=0.5,
            row=row,
            col=column,
        )
        return

    config = get_project_config().global_config
    for category in _COMPARISON_GROUP_ORDER:
        sex = "female" if "female" in category else "male"
        cohort_type = (
            config.control_cohort
            if category.startswith("controls_")
            else config.mutant_cohort
        )
        group_values = boxplot_df.loc[
            (boxplot_df["sex"].astype(str) == sex)
            & (boxplot_df["cohort_type"].astype(str) == cohort_type),
            "value",
        ]
        if group_values.empty:
            continue

        color = category_colors.get(category, _SEX_COLORS.get(sex, _SEX_COLOR_DEFAULT))
        short_label = _COMPARISON_GROUP_SHORT_LABELS[category]
        if orientation == "v":
            box_trace = go.Box(
                x=[short_label] * len(group_values),
                y=group_values,
                boxpoints=False,
                fillcolor=_hex_to_rgba(color, 0.35),
                line={"color": color},
                marker={"color": color},
                name=_COMPARISON_GROUP_LABELS[category],
                orientation=orientation,
                showlegend=False,
                whiskerwidth=0.6,
                hovertemplate=(
                    f"{_COMPARISON_GROUP_LABELS[category]}<br>"
                    f"{parameter_title}: %{{y:.4g}}<extra></extra>"
                ),
            )
        else:
            box_trace = go.Box(
                x=group_values,
                y=[short_label] * len(group_values),
                boxpoints=False,
                fillcolor=_hex_to_rgba(color, 0.35),
                line={"color": color},
                marker={"color": color},
                name=_COMPARISON_GROUP_LABELS[category],
                orientation=orientation,
                showlegend=False,
                whiskerwidth=0.6,
                hovertemplate=(
                    f"{_COMPARISON_GROUP_LABELS[category]}<br>"
                    f"{parameter_title}: %{{x:.4g}}<extra></extra>"
                ),
            )
        figure.add_trace(box_trace, row=row, col=column)


def plot_parameter_comparison(
    comparison_df: pd.DataFrame,
    parameter_1_boxplot_df: pd.DataFrame,
    parameter_2_boxplot_df: pd.DataFrame,
    category_colors: dict[str, str],
    sex_symbols: dict[str, str],
    point_size: int,
    control_marker_line_width: float,
    parameter_1: str,
    parameter_2: str,
    var_df: pd.DataFrame,
    gene_symbol: str,
    center: str,
    layer_label: str,
    show_original_units: bool,
    figure_size_pixels: int,
    subplot_column_widths: list[float],
    subplot_row_heights: list[float],
    subplot_horizontal_spacing: float,
    subplot_vertical_spacing: float,
) -> go.Figure:
    """Create linked marginal boxplots and a paired-parameter scatterplot.

    The scatterplot contains mice with finite values for both parameters.
    Each compact marginal boxplot independently contains all values available
    for its parameter. Shared subplot axes keep the numeric scales aligned.

    Args:
        comparison_df: Paired values and mouse metadata.
        parameter_1_boxplot_df: All independently available parameter 1 values.
        parameter_2_boxplot_df: All independently available parameter 2 values.
        category_colors: Configured colours keyed by combined cohort/sex category.
        sex_symbols: Plotly marker symbols keyed by sex.
        point_size: Marker size in pixels.
        control_marker_line_width: Border width for hollow control markers.
        parameter_1: Parameter ID shown on the x-axis.
        parameter_2: Parameter ID shown on the y-axis.
        var_df: AnnData variable metadata indexed by parameter ID.
        gene_symbol: Selected mutant gene.
        center: Selected phenotyping centre.
        layer_label: User-facing label for the selected data layer.
        show_original_units: Whether parameter-specific units apply to the layer.
        figure_size_pixels: Equal nominal width and height of the complete figure.
        subplot_column_widths: Relative widths of boxplot and scatter columns.
        subplot_row_heights: Relative heights of scatter and boxplot rows.
        subplot_horizontal_spacing: Gap between subplot columns.
        subplot_vertical_spacing: Gap between subplot rows.

    Returns:
        Plotly Figure containing the three linked panels.
    """
    parameter_1_title = _title_for_parameter(parameter_1, var_df)
    parameter_2_title = _title_for_parameter(parameter_2, var_df)
    parameter_1_axis = parameter_1_title
    parameter_2_axis = parameter_2_title
    if show_original_units:
        parameter_1_axis = f"{parameter_1_axis} {_unit_label(parameter_1, var_df)}"
        parameter_2_axis = f"{parameter_2_axis} {_unit_label(parameter_2, var_df)}"
    else:
        parameter_1_axis = f"{parameter_1_axis} ({layer_label})"
        parameter_2_axis = f"{parameter_2_axis} ({layer_label})"

    config = get_project_config().global_config
    control_cohort = config.control_cohort
    mutant_cohort = config.mutant_cohort
    cohort_order = [control_cohort, mutant_cohort]
    observed_cohorts = comparison_df["cohort_type"].astype(str).unique().tolist()
    cohort_order.extend(cohort for cohort in sorted(observed_cohorts) if cohort not in cohort_order)

    figure = make_subplots(
        rows=2,
        cols=2,
        specs=[[{}, {}], [None, {}]],
        shared_xaxes="columns",
        shared_yaxes="rows",
        column_widths=subplot_column_widths,
        row_heights=subplot_row_heights,
        horizontal_spacing=subplot_horizontal_spacing,
        vertical_spacing=subplot_vertical_spacing,
    )
    _add_compact_comparison_boxplots(
        figure,
        parameter_2_boxplot_df,
        category_colors,
        "v",
        1,
        1,
        parameter_2_title,
    )
    _add_compact_comparison_boxplots(
        figure,
        parameter_1_boxplot_df,
        category_colors,
        "h",
        2,
        2,
        parameter_1_title,
    )
    for cohort_type in cohort_order:
        cohort_df = comparison_df[
            comparison_df["cohort_type"].astype(str) == cohort_type
        ]
        if cohort_df.empty:
            continue
        for sex in sorted(cohort_df["sex"].astype(str).unique()):
            group_df = cohort_df[cohort_df["sex"].astype(str) == sex].copy()
            category = (
                f"controls_{sex}" if cohort_type == control_cohort else f"mutants_{sex}_hom"
            )
            color = category_colors.get(category, _SEX_COLORS.get(sex, _SEX_COLOR_DEFAULT))
            is_control = cohort_type == control_cohort
            marker_color = "rgba(255,255,255,0)" if is_control else color
            marker_line_width = control_marker_line_width if is_control else 0
            marker_symbol = sex_symbols.get(sex, sex_symbols["unknown"])

            hover_df = group_df.assign(
                mouse_id=group_df["mouse_id"].astype("string").fillna("n/a"),
                gene_symbol=group_df["gene_symbol"].astype("string").fillna("n/a"),
                center=group_df["center"].astype("string").fillna("n/a"),
                sex=group_df["sex"].astype("string").fillna("n/a"),
                cohort_type=group_df["cohort_type"].astype("string").fillna("n/a"),
                zygosity=group_df["zygosity"].astype("string").fillna("n/a"),
                parameter_1_date=pd.to_datetime(
                    group_df["parameter_1_date"], errors="coerce"
                ).dt.strftime("%Y-%m-%d").fillna("n/a"),
                parameter_2_date=pd.to_datetime(
                    group_df["parameter_2_date"], errors="coerce"
                ).dt.strftime("%Y-%m-%d").fillna("n/a"),
            )
            customdata = hover_df[
                [
                    "mouse_id",
                    "gene_symbol",
                    "center",
                    "sex",
                    "cohort_type",
                    "zygosity",
                    "parameter_1_date",
                    "parameter_2_date",
                ]
            ].to_numpy()
            legend_name = f"{sex.title()} {cohort_type}"
            figure.add_trace(
                go.Scatter(
                    x=group_df["parameter_1_value"],
                    y=group_df["parameter_2_value"],
                    mode="markers",
                    name=legend_name,
                    marker={
                        "color": marker_color,
                        "line": {"color": color, "width": marker_line_width},
                        "size": point_size,
                        "symbol": marker_symbol,
                    },
                    customdata=customdata,
                    hovertemplate=(
                        "<b>Mouse: %{customdata[0]}</b><br>"
                        "Gene: %{customdata[1]}<br>"
                        "Center: %{customdata[2]}<br>"
                        "Sex: %{customdata[3]}<br>"
                        "Cohort: %{customdata[4]}<br>"
                        "Zygosity: %{customdata[5]}<br>"
                        f"{parameter_1_title}: %{{x:.4g}}<br>"
                        "Parameter 1 date: %{customdata[6]}<br>"
                        f"{parameter_2_title}: %{{y:.4g}}<br>"
                        "Parameter 2 date: %{customdata[7]}"
                        "<extra></extra>"
                    ),
                ),
                row=1,
                col=2,
            )

    compact_labels = [
        _COMPARISON_GROUP_SHORT_LABELS[category] for category in _COMPARISON_GROUP_ORDER
    ]
    figure.update_xaxes(
        categoryorder="array",
        categoryarray=compact_labels,
        tickangle=-90,
        row=1,
        col=1,
    )
    figure.update_yaxes(
        categoryorder="array",
        categoryarray=compact_labels,
        autorange="reversed",
        row=2,
        col=2,
    )
    figure.update_xaxes(showticklabels=False, row=1, col=2)
    figure.update_yaxes(showticklabels=False, row=1, col=2)
    figure.update_xaxes(title_text=parameter_1_axis, row=2, col=2)
    figure.update_yaxes(title_text=parameter_2_axis, row=1, col=1)
    figure.update_layout(
        title=f"{parameter_2_title} vs. {parameter_1_title} - {gene_symbol} [{center}]",
        legend_title_text="Sex and cohort",
        legend={
            "bgcolor": "rgba(255,255,255,0.8)",
            "x": 0.99,
            "xanchor": "right",
            "y": 0.99,
            "yanchor": "top",
        },
        hovermode="closest",
        width=figure_size_pixels,
        height=figure_size_pixels,
        margin={"l": 70, "r": 50, "t": 70, "b": 50},
    )
    return figure


def plot_parallel_coordinates(
    parallel_df: pd.DataFrame,
    parameters: list[str],
    var_df: pd.DataFrame,
    category_colors: dict[str, str],
    gene_symbol: str,
    center: str,
    layer_label: str,
    minimum_width_pixels: int,
    width_per_parameter_pixels: int,
    height_pixels: int,
    line_width: float,
    line_opacity: float,
) -> go.Figure:
    """Create complete per-mouse trajectories over standardised parameters.

    All mouse lines belonging to one sex/cohort group are combined into one
    WebGL trace with gaps between animals. This keeps the plot responsive and
    provides one standard Plotly legend toggle per group.

    Args:
        parallel_df: Complete trajectories with mouse metadata and parameter columns.
        parameters: Ordered parameter IDs represented on the x-axis.
        var_df: AnnData variable metadata indexed by parameter ID.
        category_colors: Configured colours keyed by combined cohort/sex category.
        gene_symbol: Selected mutant gene.
        center: Selected phenotyping centre.
        layer_label: User-facing label for the selected standardised layer.
        minimum_width_pixels: Lower bound for the figure width.
        width_per_parameter_pixels: Additional nominal width per parameter.
        height_pixels: Figure height.
        line_width: Width of individual mouse trajectories.
        line_opacity: Opacity applied to each group trace.

    Returns:
        Plotly Figure with one legend-toggleable trace per observed group.
    """
    parameter_labels = [
        f"{label_for_parameter(parameter, var_df)}<br>({parameter})"
        for parameter in parameters
    ]
    figure = go.Figure()
    config = get_project_config().global_config
    group_definitions = {
        "controls_female": (config.control_cohort, "female"),
        "mutants_female_hom": (config.mutant_cohort, "female"),
        "controls_male": (config.control_cohort, "male"),
        "mutants_male_hom": (config.mutant_cohort, "male"),
    }
    metadata_columns = [
        "mouse_id",
        "gene_symbol",
        "center",
        "sex",
        "cohort_type",
        "zygosity",
    ]
    parameter_count = len(parameters)

    for category in _COMPARISON_GROUP_ORDER:
        cohort_type, sex = group_definitions[category]
        group_df = parallel_df.loc[
            (parallel_df["cohort_type"].astype(str) == cohort_type)
            & (parallel_df["sex"].astype(str) == sex)
        ]
        if group_df.empty:
            continue

        mouse_count = len(group_df)
        x_values = np.empty((mouse_count, parameter_count + 1), dtype=object)
        x_values[:, :parameter_count] = np.tile(parameter_labels, (mouse_count, 1))
        x_values[:, parameter_count] = None

        y_values = np.full((mouse_count, parameter_count + 1), np.nan, dtype=float)
        y_values[:, :parameter_count] = group_df.loc[:, parameters].to_numpy(dtype=float)

        metadata = (
            group_df.loc[:, metadata_columns]
            .astype("string")
            .fillna("n/a")
            .to_numpy(dtype=object)
        )
        customdata = np.full(
            (mouse_count, parameter_count + 1, len(metadata_columns) + 1),
            "",
            dtype=object,
        )
        customdata[:, :parameter_count, : len(metadata_columns)] = np.repeat(
            metadata[:, np.newaxis, :],
            parameter_count,
            axis=1,
        )
        customdata[:, :parameter_count, len(metadata_columns)] = np.tile(
            np.asarray(parameters, dtype=object),
            (mouse_count, 1),
        )

        figure.add_trace(
            go.Scattergl(
                x=x_values.reshape(-1),
                y=y_values.reshape(-1),
                customdata=customdata.reshape(-1, len(metadata_columns) + 1),
                mode="lines",
                name=_COMPARISON_GROUP_LABELS[category],
                line={
                    "color": category_colors.get(category, _SEX_COLOR_DEFAULT),
                    "width": line_width,
                },
                opacity=line_opacity,
                connectgaps=False,
                hovertemplate=(
                    "<b>Mouse: %{customdata[0]}</b><br>"
                    "Gene: %{customdata[1]}<br>"
                    "Center: %{customdata[2]}<br>"
                    "Sex: %{customdata[3]}<br>"
                    "Cohort: %{customdata[4]}<br>"
                    "Zygosity: %{customdata[5]}<br>"
                    "Parameter: %{customdata[6]}<br>"
                    f"{layer_label}: %{{y:.4g}}<extra></extra>"
                ),
            )
        )

    figure_width = max(
        minimum_width_pixels,
        width_per_parameter_pixels * parameter_count,
    )
    figure.update_xaxes(
        categoryorder="array",
        categoryarray=parameter_labels,
        tickangle=-35,
        showgrid=True,
        gridwidth=1,
    )
    figure.update_yaxes(title_text=layer_label, zeroline=True)
    figure.update_layout(
        title=f"Parallel plot - {gene_symbol} [{center}]",
        width=figure_width,
        height=height_pixels,
        hovermode="closest",
        legend={"title": {"text": "Sex and cohort"}, "groupclick": "toggleitem"},
        margin={"l": 70, "r": 40, "t": 70, "b": 150},
    )
    return figure


# Fixed column order and display labels for plot_group_boxplot.
_GROUP_BOXPLOT_ORDER = ["controls_female", "mutants_female_hom", "controls_male", "mutants_male_hom"]
_GROUP_BOXPLOT_LABELS = {
    "controls_female": "Female control",
    "mutants_female_hom": "Female mutant",
    "controls_male": "Male control",
    "mutants_male_hom": "Male mutant",
}


def plot_group_boxplot(
    control_values_by_sex: dict[str, pd.Series],
    mutant_points_by_sex: dict[str, pd.DataFrame],
    category_colors: dict[str, str],
    mutant_zygosity_symbols: dict[str, str],
    mutant_point_jitter_width: float,
    mutant_point_size: int,
    param_id: str,
    var_df: pd.DataFrame,
    gene_symbol: str,
    center: str,
    point_suppress_threshold: int = 50,
) -> go.Figure:
    """Boxplot comparing controls vs. mutants, split by sex, for one parameter.

    Args:
        control_values_by_sex: Control values keyed by sex.
        mutant_points_by_sex: Mutant value and zygosity columns keyed by sex.
        category_colors: Combined-category color map from `streamlit.display`.
        mutant_zygosity_symbols: Plotly marker symbols keyed by visible zygosity.
        mutant_point_jitter_width: Maximum horizontal displacement of mutant points.
        mutant_point_size: Display size of mutant points.
        param_id: Parameter ID represented by the plot.
        var_df: AnnData variable metadata, including parameter names and units.
        gene_symbol: Gene represented by the mutant group.
        center: IMPC center represented by the plot.
        point_suppress_threshold: Individual points are hidden for a control
            column once it has more than this many values. Mutant points are
            rendered separately by zygosity.

    Returns:
        Plotly Figure with one box per group, in the fixed order
        female control, female mutant, male control, male mutant.
    """
    values_by_group = {
        "controls_female": control_values_by_sex["female"],
        "mutants_female_hom": mutant_points_by_sex["female"]["value"],
        "controls_male": control_values_by_sex["male"],
        "mutants_male_hom": mutant_points_by_sex["male"]["value"],
    }
    positions = {key: position for position, key in enumerate(_GROUP_BOXPLOT_ORDER)}
    fig = go.Figure()
    for key in _GROUP_BOXPLOT_ORDER:
        values = values_by_group[key]
        label = _GROUP_BOXPLOT_LABELS[key]
        show_points = key.startswith("controls_") and len(values) <= point_suppress_threshold
        fig.add_trace(
            go.Box(
                x=[positions[key]] * len(values),
                y=values,
                name=label,
                marker=dict(color=category_colors.get(key, _SEX_COLOR_DEFAULT)),
                boxpoints="all" if show_points else False,
                jitter=0.4,
                pointpos=0,
                showlegend=False,
            )
        )
        if len(values) > 0:
            fig.add_annotation(
                x=positions[key],
                y=values.max(),
                yshift=12,
                text=f"n={len(values)}",
                showarrow=False,
            )

    for sex in ["female", "male"]:
        mutant_key = f"mutants_{sex}_hom"
        mutant_points = mutant_points_by_sex[sex].loc[
            mutant_points_by_sex[sex]["zygosity"].astype("string").isin(mutant_zygosity_symbols)
        ]
        for zygosity, zygosity_points in mutant_points.groupby("zygosity", observed=True):
            point_count = len(zygosity_points)
            horizontal_offset = (
                np.array([0.0])
                if point_count == 1
                else np.linspace(-mutant_point_jitter_width, mutant_point_jitter_width, point_count)
            )
            symbol = mutant_zygosity_symbols[str(zygosity)]
            fig.add_trace(
                go.Scatter(
                    x=positions[mutant_key] + horizontal_offset,
                    y=zygosity_points["value"],
                    mode="markers",
                    name=f"{sex} mutant: {zygosity}",
                    marker=dict(
                        color=category_colors.get(mutant_key, _SEX_COLOR_DEFAULT),
                        symbol=symbol,
                        size=mutant_point_size,
                    ),
                    customdata=zygosity_points[["mouse_id", "zygosity"]],
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Zygosity: %{customdata[1]}<br>"
                        "Value: %{y:.4g}<extra></extra>"
                    ),
                )
            )

    fig.update_xaxes(
        tickmode="array",
        tickvals=[positions[key] for key in _GROUP_BOXPLOT_ORDER],
        ticktext=[_GROUP_BOXPLOT_LABELS[key] for key in _GROUP_BOXPLOT_ORDER],
    )
    parameter_title = _title_for_parameter(param_id, var_df)
    fig.update_layout(
        title=f"{parameter_title} - {gene_symbol} [{center}]",
        yaxis_title=f"{parameter_title} {_unit_label(param_id, var_df)}",
    )
    return fig


def plot_single_gene_timeseries(
    background_controls_df: pd.DataFrame,
    mutant_df: pd.DataFrame,
    matched_controls_df: pd.DataFrame,
    category_colors: dict[str, str],
    param_id: str,
    var_df: pd.DataFrame,
    gene_symbol: str,
    center: str,
) -> go.Figure:
    """Time series for one gene/center/parameter on a real time axis.

    Shows all control mice as faint background context, with the chosen
    gene's mutants and their "same week" matched controls highlighted in
    front.

    Args:
        background_controls_df: All control mice's points (see
            `src.controls.get_control_points`); columns 'mouse_id', 'sex',
            'cohort_type', 'zygosity', 'gene_symbol', 'measurement_date',
            'value'.
        mutant_df: The gene's mutant-mice points (see
            `src.controls.get_mutant_points`).
        matched_controls_df: The "same week" matched controls' points (see
            `src.controls.get_same_week_control_points`).
        category_colors: Combined-category color map (config.yaml `colors`).
        param_id: Parameter ID represented by the plot.
        var_df: AnnData variable metadata, including parameter names and units.
        gene_symbol: Gene represented by the mutant group.
        center: IMPC center represented by the plot.

    Returns:
        Plotly Figure with up to six traces (background/matched-control/
        mutant x female/male, only for sexes actually present).
    """
    fig = go.Figure()
    layers = [
        (background_controls_df, "Control (all)", "controls_{sex}", 4, 0.08, False),
        (matched_controls_df, "Matched control (same week)", "controls_{sex}", 10, 1.0, True),
        (mutant_df, "Mutant", "mutants_{sex}_hom", 10, 1.0, False),
    ]
    for df, label, color_key_template, size, opacity, hollow in layers:
        for sex in ["female", "male"]:
            sex_df = df[df["sex"] == sex]
            if sex_df.empty:
                continue
            color_key = color_key_template.format(sex=sex)
            symbol = _SEX_SYMBOLS[sex] + ("-open" if hollow else "")
            fig.add_trace(go.Scatter(
                x=sex_df["measurement_date"],
                y=sex_df["value"],
                mode="markers",
                name=f"{label} – {sex} (n={len(sex_df)})",
                marker=dict(
                    color=category_colors.get(color_key, _SEX_COLOR_DEFAULT),
                    symbol=symbol,
                    size=size,
                    opacity=opacity,
                    line=dict(width=2) if hollow else None,
                ),
                customdata=sex_df[["mouse_id", "sex", "cohort_type", "zygosity", "gene_symbol"]].values,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Sex: %{customdata[1]}<br>"
                    "Cohort: %{customdata[2]}<br>"
                    "Zygosity: %{customdata[3]}<br>"
                    "Gene: %{customdata[4]}<br>"
                    "Measurement date: %{x|%Y-%m-%d}<br>"
                    "Value: %{y:.4g}"
                    "<extra></extra>"
                ),
            ))

    parameter_title = _title_for_parameter(param_id, var_df)
    fig.update_layout(
        title=f"{parameter_title} - {gene_symbol} [{center}]",
        xaxis_title="time [year]",
        yaxis_title=f"{parameter_title} {_unit_label(param_id, var_df)}",
    )
    return fig


def plot_bulk_histogram(
    data: pd.DataFrame,
    obs: pd.DataFrame,
    param_id: str,
    var_df: pd.DataFrame,
    category_colors: dict[str, str],
    facet_vertical_spacing: float,
    facet_title_yshift_pixels: int,
) -> go.Figure:
    """Histogram of one parameter across the filtered population, faceted by
    center, split into four control/mutant x sex groups.

    Args:
        data: DataFrame (obs × [param_id, …]) with measurement values.
        obs: Filtered obs DataFrame aligned to data.index.
        param_id: The var index of the parameter to plot.
        var_df: Full var DataFrame for label lookup.
        category_colors: Combined-category color map (config.yaml `colors`).
        facet_vertical_spacing: Vertical spacing between center facets.
        facet_title_yshift_pixels: Distance between a facet and its title.

    Returns:
        Plotly Figure object, one row per center present in obs.
    """
    df = obs[["center", "sex", "cohort_type"]].copy()
    df["value"] = data[param_id].values
    df = df.dropna(subset=["value"])
    df["category"] = _combined_control_mutant_category(df)

    parameter_title = _title_for_parameter(param_id, var_df)
    unit_label = _unit_label(param_id, var_df)
    centers = sorted(df["center"].astype(str).unique())
    fig = px.histogram(
        df,
        x="value",
        color="category",
        facet_row="center",
        facet_row_spacing=facet_vertical_spacing,
        category_orders={"category": _GROUP_BOXPLOT_ORDER, "center": centers},
        color_discrete_map=category_colors,
        barmode="overlay",
        opacity=0.7,
        labels={"value": f"{parameter_title} {unit_label}", "category": "Group"},
    )
    for annotation in fig.layout.annotations:
        center = annotation.text.removeprefix("center=")
        facet_y_top = _facet_row_top(fig, annotation.y)
        annotation.update(
            text=f"<b>{parameter_title} [{center}]</b>",
            x=0.5,
            xref="paper",
            xanchor="center",
            y=facet_y_top,
            yanchor="bottom",
            yshift=facet_title_yshift_pixels,
            textangle=0,
        )
    fig.update_traces(marker_line_width=0.3, marker_line_color="black")
    fig.update_xaxes(
        title_text=f"{parameter_title} {unit_label}",
        showticklabels=True,
        matches=None,
    )
    fig.update_yaxes(title_text="count [-]", showticklabels=True, matches=None)
    # Each center gets its own facet row; without an explicit height, many
    # centers squash each row too flat to read.
    n_centers = max(df["center"].nunique(), 1)
    fig.update_layout(height=int(n_centers * _BULK_FACET_REFERENCE_WIDTH / 2))
    return fig


def plot_bulk_timeseries(
    df: pd.DataFrame,
    category_colors: dict[str, str],
    param_id: str,
    var_df: pd.DataFrame,
    facet_vertical_spacing: float,
) -> go.Figure:
    """Time series of one parameter across the filtered population, one
    subplot row per center, all sharing the same time-axis range.

    Caller must ensure df is non-empty (at least one center present).

    Args:
        df: Points with columns 'mouse_id', 'sex', 'cohort_type',
            'gene_symbol', 'zygosity', 'center', 'measurement_date', 'value'.
        category_colors: Combined-category color map (config.yaml `colors`).
        param_id: Var index of the displayed parameter.
        var_df: Full parameter metadata including units.
        facet_vertical_spacing: Vertical spacing between center subplots.

    Returns:
        Plotly Figure with one row per center present in df, all rows
        sharing an identical x-axis (measurement date) range.
    """
    df = df.assign(category=_combined_control_mutant_category(df))
    centers = sorted(df["center"].astype(str).unique())
    parameter_title = _title_for_parameter(param_id, var_df)
    unit_label = _unit_label(param_id, var_df)
    fig = make_subplots(
        rows=len(centers),
        cols=1,
        shared_xaxes=False,
        subplot_titles=[f"<b>{parameter_title} over time [{center}]</b>" for center in centers],
        vertical_spacing=facet_vertical_spacing,
    )

    x_min = df["measurement_date"].min()
    x_max = df["measurement_date"].max()
    shown_categories: set[str] = set()

    for row, center in enumerate(centers, start=1):
        center_df = df[df["center"].astype(str) == center]
        for category in _GROUP_BOXPLOT_ORDER:
            category_df = center_df[center_df["category"] == category]
            if category_df.empty:
                continue
            is_control = category.startswith("controls_")
            fig.add_trace(
                go.Scatter(
                    x=category_df["measurement_date"],
                    y=category_df["value"],
                    mode="markers",
                    name=_GROUP_BOXPLOT_LABELS[category],
                    legendgroup=category,
                    showlegend=category not in shown_categories,
                    marker=dict(
                        color=category_colors.get(category, _SEX_COLOR_DEFAULT),
                        size=6,
                        opacity=0.15,
                        symbol="circle-open" if is_control else "circle",
                        line=dict(width=1.5) if is_control else None,
                    ),
                    customdata=category_df[
                        ["mouse_id", "sex", "cohort_type", "zygosity", "gene_symbol"]
                    ].values,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Sex: %{customdata[1]}<br>"
                        "Cohort: %{customdata[2]}<br>"
                        "Zygosity: %{customdata[3]}<br>"
                        "Gene: %{customdata[4]}<br>"
                        "Measurement date: %{x|%Y-%m-%d}<br>"
                        "Value: %{y:.4g}"
                        "<extra></extra>"
                    ),
                ),
                row=row,
                col=1,
            )
            shown_categories.add(category)
        fig.update_xaxes(
            range=[x_min, x_max],
            tickformat="%Y",
            title_text="time [year]",
            showticklabels=True,
            row=row,
            col=1,
        )
        fig.update_yaxes(title_text=unit_label, row=row, col=1)

    fig.update_layout(
        height=max(300, 250 * len(centers)),
    )
    return fig


def _facet_row_top(fig: go.Figure, annotation_y: float | None) -> float:
    """Return the top paper coordinate of the facet containing an annotation."""
    if annotation_y is None:
        return 1.0
    for axis in fig.select_yaxes():
        if axis.domain is None:
            continue
        lower, upper = axis.domain
        if lower <= annotation_y <= upper:
            return upper
    return annotation_y


def _jitter_by_mouse(df: pd.DataFrame) -> dict[str, float]:
    """Deterministic per-mouse x-jitter (keyed by str(mouse_id)), so points
    don't move between Streamlit reruns."""
    mouse_ids = sorted(df["mouse_id"].astype(str).unique())
    rng = np.random.default_rng(_WEIGHT_TRAJECTORY_JITTER_SEED)
    return {
        mouse_id: rng.uniform(-_WEIGHT_TRAJECTORY_JITTER_WIDTH, _WEIGHT_TRAJECTORY_JITTER_WIDTH)
        for mouse_id in mouse_ids
    }


def _add_mutant_trajectory_traces(
    fig: go.Figure,
    df: pd.DataFrame,
    category_colors: dict[str, str],
    jitter_by_mouse: dict[str, float],
    shown_categories: set[str],
) -> None:
    """Add one filled, fully opaque line+marker trace per mutant animal.

    Mutates `fig` and `shown_categories` in place.
    """
    for category in ("mutants_female_hom", "mutants_male_hom"):
        category_df = df[df["category"] == category]
        if category_df.empty:
            continue
        sex = "female" if "female" in category else "male"
        color = category_colors.get(category, _SEX_COLOR_DEFAULT)
        n_animals = category_df["mouse_id"].nunique()

        for mouse_id, mouse_df in category_df.groupby("mouse_id", observed=True):
            mouse_df = mouse_df.sort_values("age_week")
            fig.add_trace(go.Scatter(
                x=mouse_df["age_week"] + jitter_by_mouse[str(mouse_id)],
                y=mouse_df["weight_g"],
                mode="lines+markers",
                name=f"{_GROUP_BOXPLOT_LABELS[category]} (n={n_animals})",
                legendgroup=category,
                showlegend=category not in shown_categories,
                line=dict(color=color, width=1),
                marker=dict(color=color, symbol=_SEX_SYMBOLS[sex], size=10, opacity=1.0),
            ))
            shown_categories.add(category)


def plot_weight_trajectory_by_week(
    df: pd.DataFrame,
    category_colors: dict[str, str],
    gene_symbol: str,
    center: str,
) -> go.Figure:
    """Per-animal body-weight trajectory by integer age-week.

    Args:
        df: Output of `src.weight_data.get_weight_trajectory_points`;
            columns 'mouse_id', 'sex', 'cohort_type', 'age_week', 'weight_g'.
        category_colors: Combined-category color map (config.yaml `colors`).
        gene_symbol: Gene represented by the mutant trajectories.
        center: IMPC center represented by the trajectories.

    Returns:
        Plotly Figure: one line+marker trace per animal, jittered along the
        continuous numeric age-week axis, legend grouped by category with
        animal counts. Control animals use hollow, semi-transparent markers;
        mutants use filled, fully opaque markers.
    """
    df = df.assign(category=_combined_control_mutant_category(df))
    jitter_by_mouse = _jitter_by_mouse(df)

    fig = go.Figure()
    shown_categories: set[str] = set()
    _add_mutant_trajectory_traces(fig, df, category_colors, jitter_by_mouse, shown_categories)

    for category in ("controls_female", "controls_male"):
        category_df = df[df["category"] == category]
        if category_df.empty:
            continue
        sex = "female" if "female" in category else "male"
        color = category_colors.get(category, _SEX_COLOR_DEFAULT)
        n_animals = category_df["mouse_id"].nunique()

        for mouse_id, mouse_df in category_df.groupby("mouse_id", observed=True):
            mouse_df = mouse_df.sort_values("age_week")
            fig.add_trace(go.Scatter(
                x=mouse_df["age_week"] + jitter_by_mouse[str(mouse_id)],
                y=mouse_df["weight_g"],
                mode="lines+markers",
                name=f"{_GROUP_BOXPLOT_LABELS[category]} (n={n_animals})",
                legendgroup=category,
                showlegend=category not in shown_categories,
                line=dict(color=color, width=1),
                marker=dict(
                    color=color,
                    symbol=_SEX_SYMBOLS[sex] + "-open",
                    size=5,
                    opacity=0.25,
                    line=dict(width=1.2),
                ),
            ))
            shown_categories.add(category)

    fig.update_layout(
        title=(
            "Bodyweight trajectory by age week, single-mouse trajectories - "
            f"{gene_symbol} [{center}]"
        ),
        xaxis_title="Age [weeks]",
        yaxis_title="Body weight [g]",
        height=int(450 * 1.5),
    )
    return fig


def _add_percentile_band(
    fig: go.Figure,
    band: pd.DataFrame,
    lower_col: str,
    upper_col: str,
    color: str,
    name: str,
    alpha: float,
) -> None:
    """Add a filled percentile band (lower_col to upper_col vs. age_week) to fig."""
    fig.add_trace(go.Scatter(
        x=band["age_week"],
        y=band[lower_col],
        mode="lines",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=band["age_week"],
        y=band[upper_col],
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor=_hex_to_rgba(color, alpha),
        name=name,
        hoverinfo="skip",
    ))


def plot_weight_trajectory_bands(
    df: pd.DataFrame,
    category_colors: dict[str, str],
    gene_symbol: str,
    center: str,
) -> go.Figure:
    """Mutant trajectories with control weights summarized as percentile bands.

    Args:
        df: Output of `src.weight_data.get_weight_trajectory_points`;
            columns 'mouse_id', 'sex', 'cohort_type', 'age_week', 'weight_g'.
        category_colors: Combined-category color map (config.yaml `colors`).
        gene_symbol: Gene represented by the mutant trajectories.
        center: IMPC center represented by the trajectories.

    Returns:
        Plotly Figure: mutants as individual trajectories (see
        `_add_mutant_trajectory_traces`), controls summarized per sex as two
        stacked percentile bands (10th-90th, palest; 25th-75th, less pale)
        instead of individual points.
    """
    df = df.assign(category=_combined_control_mutant_category(df))
    jitter_by_mouse = _jitter_by_mouse(df)

    fig = go.Figure()
    shown_categories: set[str] = set()
    _add_mutant_trajectory_traces(fig, df, category_colors, jitter_by_mouse, shown_categories)

    for sex in ["female", "male"]:
        category = f"controls_{sex}"
        sex_df = df[df["category"] == category]
        if sex_df.empty:
            continue
        color = category_colors.get(category, _SEX_COLOR_DEFAULT)
        label = _GROUP_BOXPLOT_LABELS[category]
        band = (
            sex_df.groupby("age_week")["weight_g"]
            .quantile([0.10, 0.25, 0.75, 0.90])
            .unstack()
            .rename(columns={0.10: "p10", 0.25: "p25", 0.75: "p75", 0.90: "p90"})
            .sort_index()
            .reset_index()
        )
        _add_percentile_band(fig, band, "p10", "p90", color, f"{label} 10th–90th percentile", alpha=0.15)
        _add_percentile_band(fig, band, "p25", "p75", color, f"{label} 25th–75th percentile", alpha=0.35)

    fig.update_layout(
        title=(
            "Bodyweight trajectory by age week, mutants with control percentile bands - "
            f"{gene_symbol} [{center}]"
        ),
        xaxis_title="Age [weeks]",
        yaxis_title="Body weight [g]",
        height=int(450 * 1.5),
    )
    return fig
