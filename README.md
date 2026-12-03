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
> 
> For a detailed description of the application read our paper:
> 
> **"IMPC Metabolic Data Explorer: An Interactive Resource for Investigating Genetic Determinants of Metabolic Phenotypes in Mice"**
> ([10.64898/2026.12.01.770441 (bioRxiv)](https://doi.org/10.64898/2026.12.01.770441))

## Features

- Filterable measurement table with CSV export.
- Distribution and time-series plots across centres.
- Single-gene boxplots and time-series plots.
- Body-weight trajectories with matched control percentile bands.
- Parallel-coordinate and scatter comparisons of phenotyping parameters.
- Rankings for early weight, late weight, weight gain, and sex differences.
- Multi-centre gene overview.

## Quick start

### 1. Prepare and verify the data file

Complete this step before starting the app with either Conda or Docker.

1. Create the data directory in the repository root:

   ```bash
   mkdir -p data
   ```

2. Download the compatible AnnData (`.h5ad`) file from the
   [Helmholtz Munich Repository](https://doi.org/10.82296/hmgu-nefeli.b5cz3-9vs76)
   and place it in `data/`. Creating the directory alone does not provide the
   required data file.
3. Set `global.data.h5ad_file` in `config.yaml` to the file's path relative to
   the repository root. The default is:

   ```yaml
   global:
     data:
       h5ad_file: data/EO_data_DR24_2026-08-14.h5ad
   ```

4. Verify that the configured file exists, is readable, and is not empty
   (adjust the path below if you changed it):

   ```bash
   file=data/EO_data_DR24_2026-08-14.h5ad
   [[ -f "$file" && -r "$file" && -s "$file" ]] && echo "Data file is available."
   ```

   Continue only after this prints `Data file is available.`

### 2. Start the application

#### Conda

```bash
conda env create -f environment.yml
conda activate impc-metabolic-explorer
streamlit run streamlit/app.py
```

The application is available at `http://localhost:8501`.

#### Docker

```bash
docker build -t impc-metabolic-explorer .
docker run --rm -p 8501:8501 \
  -v /path/to/data:/app/data \
  impc-metabolic-explorer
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
requirements.txt Python dependencies for pip
Dockerfile       Container build definition
```

## Data and attribution

The required AnnData file is available from the
[Helmholtz Munich Repository](https://doi.org/10.82296/hmgu-nefeli.b5cz3-9vs76).
Obtain, use, and redistribute IMPC data only in accordance with the applicable
repository and IMPC terms. Cite the relevant IMPC resource and data release in
work based on its data.
