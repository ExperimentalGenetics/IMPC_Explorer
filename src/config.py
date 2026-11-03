"""Validated project configuration loaded from the central YAML file."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from omegaconf import OmegaConf


@dataclass(frozen=True)
class GlobalConfig:
    """Shared source-data and domain settings."""

    h5ad_file: str
    layers: dict[str, str]
    weight_parameters: dict[str, str]
    source_control_cohort: str
    source_mutant_cohort: str
    control_cohort: str
    mutant_cohort: str
    procedure_exclusions: set[str]
    age_week_days: int


@dataclass(frozen=True)
class NotebookConfig:
    """Settings used only by descriptive notebooks."""

    reported_layer_keys: list[str]


@dataclass(frozen=True)
class PaginationConfig:
    """Validated configuration for ranking-table pagination."""

    page_size_options: list[int]
    default_page_size: int
    row_height_pixels: int
    header_height_pixels: int


@dataclass(frozen=True)
class StreamlitConfig:
    """Settings used only by the Streamlit application."""

    page_title: str
    page_icon: str
    layout: str
    title: str
    layer_display_order: list[str]
    layer_labels: dict[str, str]
    control_methods: list[str]
    control_labels: dict[str, str]
    default_control_method: str
    ranking_layer_options: list[str]
    ranking_default_layers: dict[str, str]
    pagination: PaginationConfig
    minimum_mice_warning: int
    selection_statistics_header_rows: int
    category_colors: dict[str, str]
    bulk_plot_facet_vertical_spacing: float
    bulk_plot_facet_title_yshift_pixels: int
    mutant_zygosity_symbols: dict[str, str]
    mutant_point_jitter_width: float
    mutant_point_size: int
    comparison_layer_options: list[str]
    comparison_default_layer: str
    comparison_point_size: int
    comparison_control_marker_line_width: float
    comparison_figure_size_pixels: int
    comparison_layout_column_ratios: list[float]
    comparison_subplot_column_widths: list[float]
    comparison_subplot_row_heights: list[float]
    comparison_subplot_horizontal_spacing: float
    comparison_subplot_vertical_spacing: float
    comparison_parallel_layer_options: list[str]
    comparison_parallel_default_layer: str
    comparison_parallel_minimum_width_pixels: int
    comparison_parallel_width_per_parameter_pixels: int
    comparison_parallel_height_pixels: int
    comparison_parallel_line_width: float
    comparison_parallel_line_opacity: float
    comparison_sex_symbols: dict[str, str]


@dataclass(frozen=True)
class ProjectConfig:
    """Complete validated configuration for the project."""

    global_config: GlobalConfig
    notebook: NotebookConfig
    streamlit: StreamlitConfig


@lru_cache(maxsize=1)
def get_project_config() -> ProjectConfig:
    """Load and validate the central project configuration once per process."""
    root = Path(__file__).parent.parent
    cfg = OmegaConf.load(root / "config.yaml")
    global_cfg = cfg["global"]
    layers = {str(key): str(value) for key, value in global_cfg.data.layers.items()}
    pagination = PaginationConfig(
        page_size_options=[int(value) for value in cfg.streamlit.pagination.page_size_options],
        default_page_size=int(cfg.streamlit.pagination.default_page_size),
        row_height_pixels=int(cfg.streamlit.pagination.row_height_pixels),
        header_height_pixels=int(cfg.streamlit.pagination.header_height_pixels),
    )
    global_config = GlobalConfig(
        h5ad_file=str(global_cfg.data.h5ad_file),
        layers=layers,
        weight_parameters={
            str(key): str(value) for key, value in global_cfg.weight_parameters.items()
        },
        source_control_cohort=str(global_cfg.cohorts.source.control),
        source_mutant_cohort=str(global_cfg.cohorts.source.mutant),
        control_cohort=str(global_cfg.cohorts.app.control),
        mutant_cohort=str(global_cfg.cohorts.app.mutant),
        procedure_exclusions={str(value) for value in global_cfg.procedure_exclusions},
        age_week_days=int(global_cfg.age_week_days),
    )
    notebook_config = NotebookConfig(
        reported_layer_keys=[
            str(value) for value in cfg.notebook.descriptive_analysis.reported_layer_keys
        ]
    )
    streamlit_config = StreamlitConfig(
        page_title=str(cfg.streamlit.app.page_title),
        page_icon=str(cfg.streamlit.app.page_icon),
        layout=str(cfg.streamlit.app.layout),
        title=str(cfg.streamlit.app.title),
        layer_display_order=[
            str(value) for value in cfg.streamlit.data_source.layer_display_order
        ],
        layer_labels={
            str(key): str(value) for key, value in cfg.streamlit.data_source.layer_labels.items()
        },
        control_methods=[str(value) for value in cfg.streamlit.controls.methods],
        control_labels={
            str(key): str(value) for key, value in cfg.streamlit.controls.labels.items()
        },
        default_control_method=str(cfg.streamlit.controls.default_method),
        ranking_layer_options=[str(value) for value in cfg.streamlit.rankings.layer_options],
        ranking_default_layers={
            str(key): str(value) for key, value in cfg.streamlit.rankings.default_layers.items()
        },
        pagination=pagination,
        minimum_mice_warning=int(cfg.streamlit.display.minimum_mice_warning),
        selection_statistics_header_rows=int(
            cfg.streamlit.display.selection_statistics_header_rows
        ),
        category_colors={
            str(key): str(value) for key, value in cfg.streamlit.display.category_colors.items()
        },
        bulk_plot_facet_vertical_spacing=float(cfg.streamlit.bulk_plots.facet_vertical_spacing),
        bulk_plot_facet_title_yshift_pixels=int(
            cfg.streamlit.bulk_plots.facet_title_yshift_pixels
        ),
        mutant_zygosity_symbols={
            str(key): str(value)
            for key, value in cfg.streamlit.single_gene_plots.mutant_zygosity_symbols.items()
        },
        mutant_point_jitter_width=float(cfg.streamlit.single_gene_plots.mutant_point_jitter_width),
        mutant_point_size=int(cfg.streamlit.single_gene_plots.mutant_point_size),
        comparison_layer_options=[
            str(value) for value in cfg.streamlit.comparison.layer_options
        ],
        comparison_default_layer=str(cfg.streamlit.comparison.default_layer),
        comparison_point_size=int(cfg.streamlit.comparison.point_size),
        comparison_control_marker_line_width=float(
            cfg.streamlit.comparison.control_marker_line_width
        ),
        comparison_figure_size_pixels=int(cfg.streamlit.comparison.figure_size_pixels),
        comparison_layout_column_ratios=[
            float(value) for value in cfg.streamlit.comparison.layout_column_ratios
        ],
        comparison_subplot_column_widths=[
            float(value) for value in cfg.streamlit.comparison.subplot_column_widths
        ],
        comparison_subplot_row_heights=[
            float(value) for value in cfg.streamlit.comparison.subplot_row_heights
        ],
        comparison_subplot_horizontal_spacing=float(
            cfg.streamlit.comparison.subplot_horizontal_spacing
        ),
        comparison_subplot_vertical_spacing=float(
            cfg.streamlit.comparison.subplot_vertical_spacing
        ),
        comparison_parallel_layer_options=[
            str(value) for value in cfg.streamlit.comparison.parallel_layer_options
        ],
        comparison_parallel_default_layer=str(
            cfg.streamlit.comparison.parallel_default_layer
        ),
        comparison_parallel_minimum_width_pixels=int(
            cfg.streamlit.comparison.parallel_minimum_width_pixels
        ),
        comparison_parallel_width_per_parameter_pixels=int(
            cfg.streamlit.comparison.parallel_width_per_parameter_pixels
        ),
        comparison_parallel_height_pixels=int(
            cfg.streamlit.comparison.parallel_height_pixels
        ),
        comparison_parallel_line_width=float(
            cfg.streamlit.comparison.parallel_line_width
        ),
        comparison_parallel_line_opacity=float(
            cfg.streamlit.comparison.parallel_line_opacity
        ),
        comparison_sex_symbols={
            str(key): str(value) for key, value in cfg.streamlit.comparison.sex_symbols.items()
        },
    )
    _validate_config(global_config, notebook_config, streamlit_config)
    return ProjectConfig(
        global_config=global_config,
        notebook=notebook_config,
        streamlit=streamlit_config,
    )


def _validate_config(
    global_config: GlobalConfig,
    notebook_config: NotebookConfig,
    streamlit_config: StreamlitConfig,
) -> None:
    """Fail early when configured keys or numeric settings are inconsistent."""
    layer_keys = set(global_config.layers)
    if not {"raw", "age", "weight"}.issubset(layer_keys):
        raise ValueError("global.data.layers must define raw, age, and weight.")
    if not set(notebook_config.reported_layer_keys).issubset(layer_keys):
        raise ValueError("notebook reported_layer_keys must reference global data layers.")
    if not set(streamlit_config.layer_display_order).issubset(layer_keys):
        raise ValueError("streamlit layer_display_order must reference global data layers.")
    if not set(streamlit_config.layer_display_order).issubset(streamlit_config.layer_labels):
        raise ValueError("streamlit displayed layers must have labels.")
    if not set(streamlit_config.ranking_layer_options).issubset(layer_keys):
        raise ValueError("streamlit ranking layer_options must reference global data layers.")
    if not set(streamlit_config.ranking_default_layers).issubset(global_config.weight_parameters):
        raise ValueError("streamlit ranking defaults must reference configured weight parameters.")
    if not set(streamlit_config.ranking_default_layers.values()).issubset(
        set(streamlit_config.ranking_layer_options)
    ):
        raise ValueError("streamlit ranking default layers must be selectable ranking layers.")
    if streamlit_config.default_control_method not in streamlit_config.control_methods:
        raise ValueError("streamlit default control method must be a configured control method.")
    if not set(streamlit_config.control_methods).issubset(streamlit_config.control_labels):
        raise ValueError("streamlit control methods must have labels.")
    if not 0 < streamlit_config.bulk_plot_facet_vertical_spacing < 1:
        raise ValueError("streamlit bulk plot facet vertical spacing must be between zero and one.")
    if streamlit_config.bulk_plot_facet_title_yshift_pixels < 0:
        raise ValueError("streamlit bulk plot facet title shift must be non-negative.")
    if streamlit_config.selection_statistics_header_rows <= 0:
        raise ValueError("streamlit selection statistics header rows must be positive.")
    required_zygosity_symbols = {"homozygote", "heterozygote", "hemizygote"}
    if not required_zygosity_symbols.issubset(streamlit_config.mutant_zygosity_symbols):
        raise ValueError(
            "streamlit mutant zygosity symbols must cover the configured zygosity classes."
        )
    if (
        streamlit_config.mutant_point_jitter_width < 0
        or streamlit_config.mutant_point_size <= 0
    ):
        raise ValueError(
            "streamlit mutant point jitter and size must be non-negative and positive."
        )
    if not set(streamlit_config.comparison_layer_options).issubset(layer_keys):
        raise ValueError("streamlit comparison layer_options must reference global data layers.")
    if streamlit_config.comparison_default_layer not in streamlit_config.comparison_layer_options:
        raise ValueError("streamlit comparison default_layer must be selectable.")
    if (
        streamlit_config.comparison_point_size <= 0
        or streamlit_config.comparison_control_marker_line_width <= 0
        or streamlit_config.comparison_figure_size_pixels <= 0
    ):
        raise ValueError("streamlit comparison marker and figure sizes must be positive.")
    comparison_column_ratios = streamlit_config.comparison_layout_column_ratios
    if len(comparison_column_ratios) != 3 or any(
        ratio <= 0 for ratio in comparison_column_ratios
    ):
        raise ValueError(
            "streamlit comparison layout_column_ratios must contain three positive values."
        )
    comparison_subplot_widths = streamlit_config.comparison_subplot_column_widths
    comparison_subplot_heights = streamlit_config.comparison_subplot_row_heights
    if (
        len(comparison_subplot_widths) != 2
        or len(comparison_subplot_heights) != 2
        or any(value <= 0 for value in comparison_subplot_widths)
        or any(value <= 0 for value in comparison_subplot_heights)
    ):
        raise ValueError(
            "streamlit comparison subplot dimensions must contain two positive values."
        )
    comparison_subplot_spacings = {
        streamlit_config.comparison_subplot_horizontal_spacing,
        streamlit_config.comparison_subplot_vertical_spacing,
    }
    if any(not 0 <= value < 1 for value in comparison_subplot_spacings):
        raise ValueError("streamlit comparison subplot spacings must be in [0, 1).")
    parallel_layer_options = streamlit_config.comparison_parallel_layer_options
    if not set(parallel_layer_options).issubset(layer_keys):
        raise ValueError("streamlit comparison parallel layers must reference global layers.")
    if set(parallel_layer_options) != {"zscore", "robust_zscore"}:
        raise ValueError(
            "streamlit comparison parallel layers must be zscore and robust_zscore."
        )
    if streamlit_config.comparison_parallel_default_layer not in parallel_layer_options:
        raise ValueError("streamlit comparison parallel default layer must be selectable.")
    if (
        streamlit_config.comparison_parallel_minimum_width_pixels <= 0
        or streamlit_config.comparison_parallel_width_per_parameter_pixels <= 0
        or streamlit_config.comparison_parallel_height_pixels <= 0
        or streamlit_config.comparison_parallel_line_width <= 0
    ):
        raise ValueError("streamlit comparison parallel plot dimensions must be positive.")
    parallel_opacity = streamlit_config.comparison_parallel_line_opacity
    if not 0 < parallel_opacity <= 1:
        raise ValueError("streamlit comparison parallel line opacity must be in (0, 1].")
    required_comparison_symbols = {"female", "male", "unknown"}
    if not required_comparison_symbols.issubset(streamlit_config.comparison_sex_symbols):
        raise ValueError(
            "streamlit comparison sex_symbols must define female, male, and unknown."
        )
    pagination = streamlit_config.pagination
    if not pagination.page_size_options or any(
        value <= 0 for value in pagination.page_size_options
    ):
        raise ValueError("streamlit pagination page sizes must be positive integers.")
    if pagination.default_page_size not in pagination.page_size_options:
        raise ValueError("streamlit default page size must be selectable.")
    if pagination.row_height_pixels <= 0 or pagination.header_height_pixels <= 0:
        raise ValueError("streamlit pagination heights must be positive integers.")
    if global_config.age_week_days <= 0:
        raise ValueError("global age_week_days must be positive.")
    source_cohorts = {
        global_config.source_control_cohort,
        global_config.source_mutant_cohort,
    }
    app_cohorts = {global_config.control_cohort, global_config.mutant_cohort}
    if len(source_cohorts) != 2 or len(app_cohorts) != 2:
        raise ValueError("global source and app cohort labels must each be distinct.")
