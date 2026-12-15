# Labor Market Signals and Monthly Stock Return Prediction

This software fits expanding-window stock return models and evaluates forecast errors and state-dependent effects using paired moving-block resampling. The original test period spans January 2010 through December 2016.

## Run

The [prepared stock-month panel](data/prepared.csv) and [original results](results/run1/) are included. Run the following commands from the repository root with Python 3. Use a new output directory for each run.

```sh
python3 -m pip install -r requirements.txt
export VECLIB_MAXIMUM_THREADS=1
python3 fit.py outputs/run1 data/prepared.csv &&
python3 stats.py outputs/run1
```

Keep the exact CSV column order below because the model selects predictors by position. Use YYYY-MM months, set return_month one month after feature_month, mark held-out rows with test in split, and express returns as decimals.

```csv
permno,feature_month,return_month,split,additional_observation_month,prc,mve_f,cash,fgr5yr,baspread,retvol,RET,fred_INDPRO_log_diff,fred_SP500_log_diff,fred_T10YFFM,fred_BAA_minus_AAA,fred_MANEMP_log_diff,fred_NDMANEMP_log_diff,fred_CES1021000001_log_diff,RET_t_plus_1,archive_month,archive_member,eligible_12m,macro_backfilled
```

The original input has SHA-256 `8f6074339b909deec45eb58961cc41ac3ff02c2234379ff3d900410a38d469a5`.

The first script writes sample counts, selected penalties, forecasts and state estimates. The second writes losses in squared percentage points and inference results in `results.csv`. Bootstrap intervals condition on fitted predictions.

## Citation

Xu (2026). *Labor Market Signals and Monthly Stock Return Prediction* (Version 1.1.0) [Computer software and data]. Zenodo. [All versions](https://doi.org/10.5281/zenodo.25243369).

See [CITATION.cff](CITATION.cff) for machine-readable metadata.

The [MIT License](LICENSE) covers the software. It does not grant rights to third-party data.
