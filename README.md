# IMPC Metabolic Data Explorer

An interactive [Streamlit](https://streamlit.io/) application for exploring
phenotype and body-weight measurements from the International Mouse
Phenotyping Consortium (IMPC). Filter measurements by gene, centre, sex,
cohort type, and zygosity; visualise results; and export the selected data as
CSV.

> The repository contains the application code, not the underlying phenotype
> data. Download the compatible AnnData (`.h5ad`) file from the
> Helmholtz Munich Repository at https://doi.org/10.82296/hmgu-nefeli.b5cz3-9vs76
> and place it in `data/` before starting the app.

## Features

- Filterable measurement table with CSV export.
- Distribution and time-series plots across centres.
- Single-gene boxplots and time-series plots.
- Body-weight trajectories with matched control percentile bands.
- Parallel-coordinate and scatter comparisons of phenotyping parameters.
- Rankings for early weight, late weight, weight gain, and sex differences.
- Multi-centre gene overview.

## Quick start

### Conda

```bash
conda env create -f environment.yml
conda activate impc_explorer
mkdir -p data
streamlit run streamlit/app.py
```

Download the `.h5ad` file from the
[Helmholtz Munich Repository](https://doi.org/10.82296/hmgu-nefeli.b5cz3-9vs76),
place it in `data/`, then set `global.data.h5ad_file` in `config.yaml` to its
relative path. The application is available at `http://localhost:8501`.

### Docker

```bash
docker build -t impc-explorer .
docker run --rm -p 8501:8501 \
  -v /path/to/data:/app/data \
  impc-explorer
```

The mounted folder must contain the file configured by
`global.data.h5ad_file` in `config.yaml`. The image intentionally does not
contain phenotype data.

## Data requirements

The application expects an [AnnData](https://anndata.readthedocs.io/) `.h5ad`
file with the following minimum structure:

- **`obs`**: one row per mouse, including `center`, `external_sample_id`,
  `mouse_id`, `strain`, `dob`, `sex` (`female` or `male`), `cohort_type`,
  `gene_symbol`, and `zygosity`.
- **`var`**: one row per parameter, including `description`, `is_bw`,
  `is_metabo`, `pipeline_id`, `type`, `value_type`, `week`, `work_name`,
  `number_of_centers_with_measurements`, and
  `number_of_mice_with_measurements`.
- **`layers`**: `X` for raw measurements, plus `zscore`, `robust_zscore`,
  `age`, and `weight`. The `age` and `weight` layers must have the same shape
  as `X` because they support the weight-trajectory views.

The parameter identifiers configured under `global.weight_parameters` must be
available in `var_names`. Their defaults are `min_6-8`, `max_14-16`, and
`weight_gain`.

## Configuration

`config.yaml` is the central configuration file. It controls, among other
things, the data-file path, layer labels, cohort mappings, weight parameters,
plot appearance, ranking defaults, pagination, and colour palette.

## Repository layout

```text
src/             Application and analysis logic
streamlit/       Streamlit entry point
config.yaml      Application configuration
environment.yml  Reproducible Conda environment
Dockerfile       Container build definition
```

## Data and attribution

The required AnnData file is available from the
[Helmholtz Munich Repository](https://doi.org/10.82296/hmgu-nefeli.b5cz3-9vs76).
Obtain, use, and redistribute IMPC data only in accordance with the applicable
repository and IMPC terms. Cite the relevant IMPC resource and data release in
work based on its data.
