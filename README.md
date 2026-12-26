# Spatial reversal risk in temporary carbon dioxide removal portfolios

Analysis code for "Spatial reversal risk in temporary carbon dioxide removal portfolios", by Yajing Yuan, Masoud Rostami, Bijan Fallah and Li-Yun Fu.

The scripts in `analysis/` build gridded records of wildfire and other natural forest disturbance, fit the reversal hazard of each forest cell and its climate response, estimate how reversals co-occur across cells, derive the distribution of a portfolio's cooling and carbon losses, size the reserve that the portfolio needs under that dependence, compare it with current registry buffer rules, and test the results retrospectively. Run every script from the `analysis/` folder.

## Requirements

Python 3.12 with the packages in `requirements.txt`. The R scripts need R 4.6.1 with the packages in `R_packages.txt` (INLA from https://www.r-inla.org).

## Input data

The raw datasets are not part of this repository. The download scripts (`fetch_*.sh`, `fetch_*.py`) retrieve them from their public sources, which are listed at the top of each script. The code expects these folders next to `analysis/`, for example `../raw/GFC_v110/` for the Hansen forest-change data. Create `analysis/out/` and `analysis/log/` before the first run.

## Running

From `analysis/`, run the numbered scripts in order. The pipeline moves from data preparation to the hazard, dependence, loss, optimisation, registry and validation steps, and writes its results to `analysis/out/`.

## License

MIT, see `LICENSE`.
