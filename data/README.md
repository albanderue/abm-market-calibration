# Data

Data files are not stored in this repository.

- **S&P 500**: downloaded automatically by `notebooks/02_prediction.ipynb` (Yahoo Finance, via `yfinance`).
- **NFT sales** (for `notebooks/03_trader_behaviour.ipynb`): place either of these here:
  - `nakamigos.csv`, the sales of the Nakamigos collection, or
  - `sales2.csv`, the full sales file, from which the notebook extracts `nakamigos.csv`.

Required columns: `closing_date`, `nft_collection`, `buyer`, `seller`, `log_usd_price`.
