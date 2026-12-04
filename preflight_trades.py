"""Preflight of the trade detection (Q_13), run before the features: for every option chain file, the storage mode of
the prices and the share of snapshots with a new trade, with the rule of generate_features.py. Exits with status 1 if
a BTC or ETH file is not stored in USD at the underlying price (last_price_in_quote_units raises) or if the share of
snapshots with a new trade is implausible in any file, so that a full run never starts on mismeasured trades. Only the
files of the sample period [start_date, end_date) are checked: the pipeline reads no other file."""
import argparse
import glob
import sys
import polars as pl
from constants import SYMBOLS
from model.lab import last_price_in_quote_units, MAX_TRADE_SHARE

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--target_path', type=str, default='../data_centre')
    parser.add_argument('--start_date', type=str, default='2023-01-01')
    parser.add_argument('--end_date', type=str, default='2025-07-01', help='excluded')
    parser.add_argument('--rows', type=int, default=500_000, help='rows read per file')
    args = parser.parse_args()
    rows, failed = [], []
    for pair in SYMBOLS:
        files = sorted(glob.glob(f'{args.target_path}/{pair}/*/options/*-*-*'))
        outside = [f for f in files if not args.start_date <= f.split('/')[-1][:10] < args.end_date]
        files = [f for f in files if f not in set(outside)]
        print(f'[{pair}] {len(files)} chain files in [{args.start_date}, {args.end_date}) '
              f'({len(outside)} outside the sample, not checked)', flush=True)
        for path in files:
            name = path.split('/')[-1]
            try:
                frame = pl.scan_parquet(path).head(args.rows).sort(['symbol', 'timestamp'])
                frame, new_trade, _, mode = last_price_in_quote_units(frame)
                share = frame.select(new_trade.mean()).collect().item()
                status = 'ok' if share is None or share <= MAX_TRADE_SHARE else 'TRADE SHARE TOO HIGH'
            except Exception as error:
                mode, share, status = str(error), None, 'FAILED'
            rows.append(dict(pair=pair, file=name, mode=mode.split(' (')[0], share=share, status=status))
            if status != 'ok':
                failed.append(f'{pair} {name}: {status}: {mode}')
    summary = pl.DataFrame(rows)
    if summary.height:
        print(summary.group_by(['pair', 'mode', 'status']).agg(
            pl.len().alias('files'), (100 * pl.col('share')).min().alias('min %'),
            (100 * pl.col('share')).median().alias('median %'), (100 * pl.col('share')).max().alias('max %'))
            .sort(['pair', 'mode']), flush=True)
    for line in failed[:50]:
        print(line)
    if failed or summary.height == 0:
        print(f'PREFLIGHT FAILED: {len(failed)} file(s)' if failed else 'PREFLIGHT FAILED: no chain file found')
        sys.exit(1)
    print('PREFLIGHT OK')