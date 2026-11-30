import argparse
from pathlib import Path
import polars as pl


def convert_forecasts(csv_path: Path, parquet_path: Path) -> None:
    print(f"Converting {csv_path} -> {parquet_path} ...")
    (
        pl.scan_csv(str(csv_path), try_parse_dates=False)
        .with_columns(pl.col("timestamp").str.to_datetime(time_zone="UTC", strict=False))
        .sink_parquet(str(parquet_path))
    )
    print(f"  done -- {parquet_path.stat().st_size / 1024**2:.1f} MB "
          f"(was {csv_path.stat().st_size / 1024**2:.1f} MB as CSV)")


def convert_spot_features(csv_path: Path, parquet_path: Path) -> None:
    print(f"Converting {csv_path} -> {parquet_path} ...")
    (
        pl.scan_csv(str(csv_path), try_parse_dates=False)
        .with_columns(pl.col("timestamp").str.to_datetime(time_zone="UTC", strict=False))
        .sink_parquet(str(parquet_path))
    )
    print(f"  done -- {parquet_path.stat().st_size / 1024**2:.1f} MB "
          f"(was {csv_path.stat().st_size / 1024**2:.1f} MB as CSV)")


def convert_option_features(csv_path: Path, parquet_path: Path) -> None:
    print(f"Converting {csv_path} -> {parquet_path} ...")
    (
        pl.scan_csv(str(csv_path), try_parse_dates=False)
        .with_columns(pl.col("timestamp").str.to_datetime(time_zone="UTC", strict=False))
        .sink_parquet(str(parquet_path))
    )
    print(f"  done -- {parquet_path.stat().st_size / 1024**2:.1f} MB "
          f"(was {csv_path.stat().st_size / 1024**2:.1f} MB as CSV)")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='forecasts.csv -> forecasts.parquet (and, for a robustness run of '
                                                 'generate_results.py, its forecasts_*_market*.csv files merged first).')
    parser.add_argument('--target_path', type=str, default='./data_centre')
    parser.add_argument('--run', type=str, default=None,
                        help='Robustness run: crypto_option_spot/runs/<run> (e.g. extended, drop_exposure, refit1M).')
    args = parser.parse_args()
    folder = Path(args.target_path) / 'crypto_option_spot'
    if args.run:
        folder = folder / 'runs' / args.run
        parts = sorted(folder.glob('forecasts_*_market*.csv'))
        if parts:
            # the files have the same columns: concatenate them under one header
            pl.concat([pl.read_csv(str(p), infer_schema_length=0) for p in parts]).write_csv(str(folder / 'forecasts.csv'))
    convert_forecasts(folder / 'forecasts.csv', folder / 'forecasts.parquet')
