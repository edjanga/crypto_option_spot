import os
import argparse
# --cpu_count must be known before polars is imported: polars sizes its thread pool once, at import
_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument('--cpu_count', type=int, default=None)
_cpu_count = _pre_parser.parse_known_args()[0].cpu_count
if _cpu_count:
    os.environ['POLARS_MAX_THREADS'] = str(_cpu_count)
import itertools
from datetime import date
from pathlib import Path
import pandas as pd
import numpy as np
from constants import DOTM, OTM, ITM, DITM, LABELS, SYMBOLS
import polars as pl

# pairs (columns) of the option summary table, in this order
OPTION_PAIRS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT']
YEARS = list(range(2023, 2026))
# sample of the paper: 1 January 2023 to 30 June 2025, both included (UTC dates)
START_DATE = date(2023, 1, 1)
END_DATE = date(2025, 6, 30)
# option files aggregated per query: one query per batch bounds the size of a query plan; the streaming engine
# bounds memory within a batch
FILES_PER_BATCH = 200
# the option files store log(S/K), S the spot price; the tables use the log-moneyness k = log(K/F) = -moneyness
# (F = S since r = 0), cut at the logs of the K/F ratios in constants.py
MONEYNESS_LOG_BINS = list(np.log([DOTM, OTM, ITM, DITM]))
TYPES = ['call', 'put']
# spot summary: returns are built from the last mid price of every SPOT_FREQ bar
SPOT_FREQ = '5m'
BARS_PER_DAY = 288
# days with fewer 5-minute returns than this are left out (incomplete days would understate the realised variance)
MIN_BARS_PER_DAY = BARS_PER_DAY // 2
# daily realised variance is printed in units of 10^-4 (multiplied by this factor), returns as they are
RV_SCALE = 1e4
SPOT_STATS = [('max', 'max'), ('mean', 'mean'), ('min', 'min'), ('75', r'75$^{\text{th}}$ percentile'),
              ('50', r'50$^{\text{th}}$ percentile'), ('25', r'25$^{\text{th}}$ percentile')]
STATS = ['max', 'mean', 'min']


# column headers of the summary tables, as in the paper
PAIR_NAMES = {'BTCUSDT': 'Bitcoin', 'ETHUSDT': 'Ethereum', 'SOLUSDT': 'Solana', 'BNBUSDT': 'Binance Coin'}


def pair_label(pair: str) -> str:
    return PAIR_NAMES.get(pair, pair[:-len('USDT')] + '/USDT' if pair.endswith('USDT') else pair)


def in_sample() -> pl.Expr:
    """Rows whose UTC date lies in [START_DATE, END_DATE]."""
    return pl.col('timestamp').dt.date().is_between(pl.lit(START_DATE), pl.lit(END_DATE), closed='both')


def sample_files(folder: Path) -> list:
    """Files of a folder named by date (YYYY-MM-DD) whose date lies in [START_DATE, END_DATE]; a file whose name is not a
    date is kept, its rows being filtered by timestamp anyway."""
    out = []
    for path in folder.glob('*-*-*'):
        try:
            day = date.fromisoformat(path.name[:10])
        except ValueError:
            out.append(str(path))
            continue
        if START_DATE <= day <= END_DATE:
            out.append(str(path))
    return out


def write_file(path: str, text: str) -> None:
    """Writes a table once it has been computed, through a temporary file, so that an interrupted run never leaves an
    empty or partial table behind."""
    tmp = f'{path}.tmp'
    with open(tmp, 'w') as file:
        file.write(text)
    os.replace(tmp, path)


def option_aggregation(paths: list) -> pl.LazyFrame:
    """One aggregation of a set of option files per (option type, moneyness category): number of rows, sum, count,
    min and max of log-moneyness, mark IV and time to maturity, and the distinct strikes."""
    chain = pl.scan_parquet(paths).select(['type', 'timestamp', 'strike_price', 'expiration', 'moneyness', 'mark_iv'])
    chain = chain.filter(in_sample())
    chain = chain.with_columns(pl.col('moneyness').neg())                 # k = log(K/F)
    # exact time to maturity in years of 360 days
    ttm = (pl.col('expiration') - pl.col('timestamp')).dt.total_milliseconds() / (86_400_000 * 360)
    # moneyness category 0..4 (DITM..DOTM for a call, DOTM..DITM for a put), intervals closed on the right as in
    # polars' cut
    category = pl.sum_horizontal([(pl.col('moneyness') > b).cast(pl.Int8) for b in MONEYNESS_LOG_BINS])
    category = pl.when(pl.col('moneyness').is_null()).then(None).otherwise(category)
    chain = chain.select('type', 'strike_price', category.alias('category'), pl.col('moneyness'),
                         pl.col('mark_iv').alias('iv'), ttm.alias('ttm'))
    return chain.group_by(['type', 'category']).agg(
        [pl.len().alias('n'), pl.col('strike_price').unique().alias('strikes')] +
        [expr for variable in ['moneyness', 'iv', 'ttm'] for expr in (
            pl.col(variable).sum().alias(f'{variable}_sum'), pl.col(variable).count().alias(f'{variable}_n'),
            pl.col(variable).min().alias(f'{variable}_min'), pl.col(variable).max().alias(f'{variable}_max'))])


def collect_fast(query: pl.LazyFrame) -> pl.DataFrame:
    """Runs a query on polars' streaming engine (bounded memory, all cores), or the default engine on old polars."""
    try:
        return query.collect(engine='streaming')
    except TypeError:
        return query.collect()


def spot_bars(paths: list, freq: str = SPOT_FREQ) -> pl.LazyFrame:
    """Last mid price of every freq bar of a set of spot files (bars labelled by their start)."""
    spot = pl.scan_parquet(paths).select([pl.col('timestamp').cast(pl.Datetime('ms')), pl.col('mid_price[0]').alias('mid')])
    spot = spot.filter((pl.col('mid') > 0) & in_sample())
    return spot.group_by(pl.col('timestamp').dt.truncate(freq).alias('bar')).agg(
        pl.col('mid').sort_by('timestamp').last(), pl.col('timestamp').max().alias('last_update'))

class EDA:

    def __init__(self, target_path: str):
        self._target_path = target_path

    def option_statistics(self) -> dict:
        """Exact summary statistics of the option chains of every pair and option type, over every option observation
        from START_DATE to END_DATE: number of observations per moneyness category and in total, (max, mean, min) of log-moneyness, mark IV
        and time to maturity (means over all observations), and number of distinct strikes.
        Every file is read once: a single aggregation query per batch of files, run on polars' streaming engine."""
        out = dict()
        for pair in OPTION_PAIRS:
            paths = sorted(path for year in YEARS
                           for path in sample_files(Path(f'{self._target_path}/{pair}/{year}/options')))
            if not paths:
                print(f'WARNING: no option file for {pair} from {START_DATE} to {END_DATE} -- its columns are left as NA.')
                continue
            parts = [collect_fast(option_aggregation(paths[start:start + FILES_PER_BATCH]))
                     for start in range(0, len(paths), FILES_PER_BATCH)]
            parts = pl.concat(parts)
            print(f'[EDA] {pair}: {len(paths)} option files read', flush=True)
            for option_type in TYPES:
                rows = parts.filter(pl.col('type') == option_type)
                labels = LABELS[::-1] if option_type == 'call' else LABELS   # a deep ITM call is a deep OTM put
                categories = dict((label, 0) for label in LABELS)
                for category_index, n in rows.filter(pl.col('category').is_not_null()).group_by('category').agg(
                        pl.col('n').sum()).iter_rows():
                    categories[labels[category_index]] += n
                stats = dict(categories=categories, total=int(rows['n'].sum()),
                             strikes=len(set(strike for strikes in rows['strikes'].to_list() for strike in strikes
                                               if strike is not None)))
                for variable in ['moneyness', 'iv', 'ttm']:
                    n = rows[f'{variable}_n'].sum()
                    stats[variable] = dict(max=rows[f'{variable}_max'].max(), mean=rows[f'{variable}_sum'].sum() / n,
                                           min=rows[f'{variable}_min'].min()) if n else None
                out[(pair, option_type)] = stats
        return out

    @staticmethod
    def option_latex(stats: dict) -> str:
        """The option summary table, in the layout of the paper."""
        columns = [(pair, option_type) for pair in OPTION_PAIRS for option_type in TYPES]

        def count(value):
            return 'NA' if value is None or value == 0 else f'{value:,}'

        def number(value):
            return 'NA' if value is None or not np.isfinite(value) else f'{value:.2f}'

        def row(label, name, values):
            return f' {label} & {name} & ' + ' & '.join(values) + r' \\'

        def get(column, *keys):
            value = stats.get(column)
            for key in keys:
                value = None if value is None else value.get(key) if isinstance(value, dict) else None
            return value

        lines = [r'\begin{table}[H]', r'\centering', r'\scriptsize', r'\setlength{\tabcolsep}{3.5pt}',
                 r'\begin{tabular}{l l ' + 'r' * len(columns) + '}', r'\toprule',
                 ' &  & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{pair_label(pair)}}}' for pair in OPTION_PAIRS)
                 + r' \\',
                 ' '.join(rf'\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}' for i in range(len(OPTION_PAIRS))),
                 ' &  & ' + ' & '.join(option_type.capitalize() for _, option_type in columns) + r' \\',
                 r'\midrule']
        for label in LABELS:
            lines.append(row('', label, [count(get(c, 'categories', label)) for c in columns]))
        lines += [r'\midrule', row('', 'Total', [count(get(c, 'total')) for c in columns]), r'\midrule']
        for variable, label in [('moneyness', r'$k$'), ('strikes', None), ('iv', 'IV'), ('ttm', 'TTM')]:
            if variable == 'strikes':
                lines += [row('', 'Strikes', [count(get(c, 'strikes')) for c in columns]), r'\midrule']
                continue
            for i, stat in enumerate(STATS):
                first = rf'\multirow[c]{{{len(STATS)}}}{{*}}{{{label}}}' if i == 0 else ''
                lines.append(row(first, stat, [number(get(c, variable, stat)) for c in columns]))
            lines.append(r'\midrule' if variable != 'ttm' else r'\bottomrule')
        lines += [r'\end{tabular}',
                  r'\caption{Summary statistics of option chain data. We report the total number of observations '
                  r'\mc{across each moneyness category}. The (max, mean, min) triplets represent the maximum, average, '
                  r'and minimum values of the variables \mc{across observations} in the dataset, whereas TTM stands for the '
                  r'annualized time-to-maturity. The figures reported '
                  r'across the different moneyness categories indicate the number of contracts classified into each '
                  r'category. Calls and puts share the same log-moneyness, strike, implied volatility, and time-to-maturity '
                  r'statistics because \deribit{} lists a call and a put for every strike and expiry, and both legs carry the '
                  r'same mark implied volatility. For the same reason, the moneyness counts of calls and puts mirror each other: '
                  r'a strike that is deep out of the money for the call is deep in the money for the put.}',
                  r'\label{tab:data_summary_option}', r'\label{tab:moneyness_obs}', r'\end{table}']
        return '\n'.join(lines) + '\n'

    def summary(self, options: bool = True) -> None:
        summary_eda = dict()
        if options:
            path = f'{self._target_path}/crypto_option_spot/data_summary_option.tex'
            write_file(path, self.option_latex(self.option_statistics()))
            print(f'[EXPORT]: Summary EDA table for options has been exported to {path}.')
            return
        path = f'{self._target_path}/crypto_option_spot/data_summary_spot.tex'
        write_file(path, self.spot_latex(self.spot_statistics()))
        print(f'[EXPORT]: Summary EDA table for the spot market has been exported to {path}.')

    def spot_statistics(self) -> dict:
        """Daily log returns and daily realised variance of every pair from START_DATE to END_DATE (both included),
        from 5-minute log returns of the mid price:
        the daily log return is the sum of the day's 5-minute log returns (close to close), the daily realised variance
        the sum of their squares. Returns {pair: {'returns': {stat: value}, 'rv': {stat: value}, 'days': n}}."""
        out = dict()
        for pair in OPTION_PAIRS:
            paths = sorted(path for year in YEARS
                           for path in sample_files(Path(f'{self._target_path}/{pair}/{year}/spot')))
            if not paths:
                print(f'WARNING: no spot file for {pair} from {START_DATE} to {END_DATE} -- its column is left as NA.')
                continue
            bars = pl.concat([collect_fast(spot_bars(paths[start:start + FILES_PER_BATCH]))
                              for start in range(0, len(paths), FILES_PER_BATCH)])
            # a bar split across two batches (files overlapping midnight) keeps its latest price
            bars = bars.sort(['bar', 'last_update']).group_by('bar', maintain_order=True).last()
            returns = bars.select('bar', pl.col('mid').log().diff().alias('r')).drop_nulls()
            daily = returns.group_by(pl.col('bar').dt.date().alias('date')).agg(
                pl.col('r').sum().alias('returns'), pl.col('r').pow(2).sum().alias('rv'), pl.len().alias('n_bars'))
            kept = daily.filter(pl.col('n_bars') >= MIN_BARS_PER_DAY)
            print(f'[EDA] {pair}: {len(paths)} spot files, {daily.height} days from {daily["date"].min()} to '
                  f'{daily["date"].max()}, {daily.height - kept.height} day(s) '
                  f'with fewer than {MIN_BARS_PER_DAY} 5-minute returns left out', flush=True)
            out[pair] = dict(days=kept.height)
            for variable in ['returns', 'rv']:
                x = kept[variable]
                out[pair][variable] = dict(max=x.max(), mean=x.mean(), min=x.min(),
                                           **dict((q, x.quantile(int(q) / 100, interpolation='linear'))
                                                  for q in ['75', '50', '25']))
        return out

    @staticmethod
    def spot_latex(stats: dict) -> str:
        """The spot summary table, in the layout of the paper."""
        def number(value, scale=1., decimals=4):
            return 'NA' if value is None or not np.isfinite(value) else f'{value * scale:.{decimals}f}'

        lines = [r'\begin{table}[H]', r'\centering', r'\small', r'\setlength{\tabcolsep}{4pt}',
                 r'\begin{tabular}{l l ' + 'r' * len(OPTION_PAIRS) + '}', r'\toprule',
                 ' &  & ' + ' & '.join(pair_label(pair) for pair in OPTION_PAIRS) + r' \\', r'\midrule']
        for i_variable, (variable, label, scale, decimals) in enumerate(
                [('returns', 'Returns', 1., 4), ('rv', 'RV', RV_SCALE, 2)]):
            if i_variable:
                lines.append(r'\midrule')
            for i, (stat, name) in enumerate(SPOT_STATS):
                first = rf'\multirow[c]{{{len(SPOT_STATS)}}}{{*}}{{{label}}}' if i == 0 else ''
                values = [number(stats.get(pair, {}).get(variable, {}).get(stat), scale, decimals)
                          for pair in OPTION_PAIRS]
                lines.append(f'{first} & {name} & ' + ' & '.join(values) + r' \\')
        lines += [r'\bottomrule', r'\end{tabular}',
                  r'\caption{Summary statistics for daily \mc{log-}returns and daily realized variance (RV). '
                  r'\edd{Both are computed from non-overlapping 5-minute log-returns of the mid price, 288 per day: the '
                  r'daily log-return is their sum and the daily RV the sum of their squares. RV is reported in units of '
                  r'$10^{-4}$.}}',
                  r'\label{tab:data_summary_spot}', r'\end{table}']
        return '\n'.join(lines) + '\n'

    ####################################################################################################################
    ## Robustness tables of the review: coverage (Q_5), liquidity (Q_7), data cleaning (Q_9), RV signature (Q_8)
    ####################################################################################################################
    def _option_paths(self, pair: str) -> list:
        return sorted(path for year in YEARS for path in sample_files(Path(f'{self._target_path}/{pair}/{year}/options')))

    def _spot_paths(self, pair: str) -> list:
        return sorted(path for year in YEARS for path in sample_files(Path(f'{self._target_path}/{pair}/{year}/spot')))

    def coverage(self) -> pd.DataFrame:
        """Q_5: first and last date with spot and option data of every pair, number of days with option data and, when
        crypto_option_spot/forecasts.parquet exists, the out-of-sample forecast period of every pair, horizon and
        feature set (the training window of the first forecast ends where it starts)."""
        rows = []
        for pair in OPTION_PAIRS:
            spot_days = [date.fromisoformat(Path(p).name[:10]) for p in self._spot_paths(pair)]
            option_days = [date.fromisoformat(Path(p).name[:10]) for p in self._option_paths(pair)]
            rows.append(dict(pair=pair, spot_first=min(spot_days, default=None), spot_last=max(spot_days, default=None),
                             options_first=min(option_days, default=None),
                             options_last=max(option_days, default=None), option_days=len(option_days)))
        out = pd.DataFrame(rows)
        forecasts = Path(f'{self._target_path}/crypto_option_spot/forecasts.parquet')
        if forecasts.exists():
            periods = (pl.scan_parquet(forecasts).filter(pl.col('underlying_name').is_in(OPTION_PAIRS)
                                                         & pl.col('regression').is_in(['lightgbm', 'mlp']))
                       .group_by(['underlying_name', 'D', 'market'])
                       .agg(pl.col('timestamp').min().alias('oos_first'), pl.col('timestamp').max().alias('oos_last'))
                       .collect().to_pandas())
            periods['market'] = periods['market'].map({0: 'X^S', 1: 'X^(S,O)'})
            periods = periods.pivot_table(index=['underlying_name', 'D'], columns='market',
                                          values=['oos_first', 'oos_last'], aggfunc='first')
            periods.columns = [f'{a}_{b}' for a, b in periods.columns]
            out = out.merge(periods.reset_index().rename(columns={'underlying_name': 'pair'}), on='pair', how='left')
        return out

    def _option_quality_query(self, paths: list) -> pl.LazyFrame:
        chain = pl.scan_parquet(paths)
        names = chain.collect_schema().names()
        chain = chain.filter(in_sample()).with_columns(pl.col('moneyness').neg())       # k = log(K/F)
        days = (pl.col('expiration') - pl.col('timestamp')).dt.total_milliseconds() / 86_400_000
        mid, spread = pl.col('mid_price'), pl.col('spread')
        bid, ask = mid - spread / 2, mid + spread / 2
        sizes = (pl.col('bid_amount') > 0) & (pl.col('ask_amount') > 0) if 'bid_amount' in names else pl.lit(True)
        valid = mid.is_not_null() & (mid > 0) & (bid > 0) & (spread >= 0) & sizes
        maturity = pl.when(days < 1).then(pl.lit('0DTE')).when(days < 7).then(pl.lit('<7d')) \
            .when(days < 30).then(pl.lit('7-30d')).otherwise(pl.lit('>30d'))
        category = pl.sum_horizontal([(pl.col('moneyness') > b).cast(pl.Int8) for b in MONEYNESS_LOG_BINS])
        stale = (mid == mid.shift().over('symbol')) & (pl.col('timestamp').dt.date() ==
                                                       pl.col('timestamp').shift().over('symbol').dt.date())
        # Q_7: a trade is detected when the contract's last traded price changes (as in generate_features.py)
        previous_last = pl.col('last_price').shift().over('symbol')
        trade = (pl.col('last_price').is_not_null() & previous_last.is_not_null()
                 & (pl.col('last_price') != previous_last)) if 'last_price' in names else pl.lit(False)
        open_interest = pl.col('open_interest').cast(pl.Float64) if 'open_interest' in names \
            else pl.lit(None, dtype=pl.Float64)
        chain = chain.sort(['symbol', 'timestamp']).with_columns(
            trade.alias('trade'), open_interest.alias('oi'),
            maturity.alias('maturity'), category.alias('category'), valid.alias('valid'), stale.alias('stale'),
            ((pl.col('bid_amount') + pl.col('ask_amount')) / 2 if 'bid_amount' in names else pl.lit(None))
            .alias('quoted_size'), (spread / mid).alias('relative_spread'), days.alias('days'))
        return chain.group_by(['type', 'maturity', 'category']).agg(
            pl.len().alias('n'), pl.col('valid').sum().alias('n_valid'),
            pl.col('relative_spread').filter(pl.col('valid')).sum().alias('rel_spread_sum'),
            pl.col('quoted_size').filter(pl.col('valid')).sum().alias('size_sum'),
            mid.is_null().sum().alias('n_missing_mid'), (bid <= 0).sum().alias('n_zero_bid'),
            (spread < 0).sum().alias('n_crossed'), (pl.col('days') <= 0).sum().alias('n_expired'),
            pl.col('stale').sum().alias('n_stale'), pl.col('timestamp').n_unique().alias('n_snapshots_batch'),
            pl.col('trade').sum().alias('n_trades'), pl.col('oi').sum().alias('oi_sum'),
            pl.col('oi').is_not_null().sum().alias('n_oi'))

    def option_quality(self) -> pd.DataFrame:
        """Q_7 and Q_9, per pair, option type, maturity bucket and moneyness category: observations, share of valid
        two-sided quotes (positive bid, non-negative spread, positive sizes), mean relative spread and quoted size of
        the valid quotes, and the shares of missing mid prices, zero bids, crossed quotes, expired contracts and stale
        quotes (mid unchanged since the contract's previous snapshot of the same day). No traded notional or open
        interest is available in the chain snapshots."""
        frames = []
        for pair in OPTION_PAIRS:
            paths = self._option_paths(pair)
            if not paths:
                continue
            parts = pl.concat([collect_fast(self._option_quality_query(paths[i:i + FILES_PER_BATCH]))
                               for i in range(0, len(paths), FILES_PER_BATCH)])
            parts = parts.group_by(['type', 'maturity', 'category']).agg(pl.all().exclude(
                ['type', 'maturity', 'category']).sum()).to_pandas()
            parts['pair'] = pair
            frames.append(parts)
        out = pd.concat(frames, ignore_index=True)
        out['moneyness'] = [(LABELS[::-1] if t == 'call' else LABELS)[int(c)] if pd.notna(c) else None
                            for t, c in zip(out['type'], out['category'])]
        out['share_valid'] = out['n_valid'] / out['n']
        out['mean_relative_spread'] = out['rel_spread_sum'] / out['n_valid']
        out['mean_quoted_size'] = out['size_sum'] / out['n_valid']
        for column in ['missing_mid', 'zero_bid', 'crossed', 'expired', 'stale']:
            out[f'share_{column}'] = out[f'n_{column}'] / out['n']
        return out.drop(columns=['category', 'rel_spread_sum', 'size_sum', 'n_snapshots_batch'])

    def spot_cleaning(self) -> pd.DataFrame:
        """Q_9, spot: days, days with fewer than MIN_BARS_PER_DAY 5-minute returns (left out of Table 1), share of
        missing 5-minute bars and longest gap between two prices."""
        rows = []
        for pair in OPTION_PAIRS:
            paths = self._spot_paths(pair)
            if not paths:
                continue
            bars = pl.concat([collect_fast(spot_bars(paths[i:i + FILES_PER_BATCH]))
                              for i in range(0, len(paths), FILES_PER_BATCH)]).sort('bar')
            per_day = bars.group_by(pl.col('bar').dt.date()).agg(pl.len().alias('n'))
            rows.append(dict(pair=pair, days=per_day.height,
                             short_days=int((per_day['n'] < MIN_BARS_PER_DAY).sum()),
                             share_missing_bars=1 - bars.height / (per_day.height * BARS_PER_DAY),
                             longest_gap_minutes=bars['bar'].diff().max().total_seconds() / 60
                             if bars.height > 1 else None))
        return pd.DataFrame(rows)

    def signature(self, intervals=('1m', '5m', '15m', '30m', '1h')) -> pd.DataFrame:
        """Q_8: volatility signature, the mean daily RV (x 10^4) of every pair computed from returns sampled at each
        interval (last mid price of every bar); a flat signature from 5 minutes on supports the 5-minute choice."""
        rows = []
        for pair in OPTION_PAIRS:
            paths = self._spot_paths(pair)
            if not paths:
                continue
            for interval in intervals:
                bars = pl.concat([collect_fast(spot_bars(paths[i:i + FILES_PER_BATCH], interval))
                                  for i in range(0, len(paths), FILES_PER_BATCH)])
                bars = bars.sort(['bar', 'last_update']).group_by('bar', maintain_order=True).last()
                daily = bars.select('bar', pl.col('mid').log().diff().pow(2).alias('r2')).drop_nulls() \
                    .group_by(pl.col('bar').dt.date()).agg(pl.col('r2').sum())
                rows.append(dict(pair=pair, interval=interval, mean_daily_rv=float(daily['r2'].mean()) * RV_SCALE))
        return pd.DataFrame(rows)

    def write_coverage(self) -> None:
        """Q_5: data_coverage.tex (per pair) and, once the forecasts exist, data_coverage_horizons.tex (per pair and
        horizon: first X^S and X^(S,O) forecast, last forecast and end of its target window). Run it after
        generate_results.py and csv_2_parquet.py, so that it reads the forecasts of the current run."""
        folder = f'{self._target_path}/crypto_option_spot'
        coverage = self.coverage()
        coverage.to_csv(f'{folder}/data_coverage.csv', index=False)
        table = coverage[['pair', 'spot_first', 'spot_last', 'options_first', 'options_last', 'option_days']] \
            .drop_duplicates('pair').assign(pair=lambda x: x['pair'].map(pair_label))
        oos = [c for c in coverage.columns if c.startswith('oos_first')]
        if oos:                                     # first out-of-sample forecast of each pair (any horizon)
            first = coverage.groupby('pair')[oos].min().min(axis=1).dt.date.rename('first forecast')
            table = table.merge(first.rename(index=pair_label), left_on='pair', right_index=True, how='left')
        table.columns = ['Pair', 'Spot from', 'Spot to', 'Options from', 'Options to', 'Option days'] + \
            (['First forecast'] if oos else [])
        write_file(f'{folder}/data_coverage.tex', table.to_latex(index=False, na_rep='--'))
        if oos:
            days = {'1D': 1, '1W': 7, '1M': 30}
            horizons = coverage.dropna(subset=['D']).copy()
            horizons['order'] = horizons['pair'].map(OPTION_PAIRS.index)
            horizons['h'] = horizons['D'].map(list(days).index)
            horizons = horizons.sort_values(['order', 'h'])
            date_of = lambda column: pd.to_datetime(horizons[column], utc=True).dt.date if column in horizons else None
            last = pd.concat([pd.to_datetime(horizons[c], utc=True) for c in horizons if c.startswith('oos_last')],
                             axis=1).max(axis=1)
            out = pd.DataFrame({
                'Pair': horizons['pair'].map(pair_label), 'Horizon': horizons['D'].str.lower(),
                'Options from': horizons['options_first'],
                'First $X^S$ forecast': date_of('oos_first_X^S'),
                'First $X^{(S,O)}$ forecast': date_of('oos_first_X^(S,O)'),
                'Last forecast': last.dt.date,
                'Last target end': (last + pd.to_timedelta(horizons['D'].map(days), unit='D')).dt.date})
            write_file(f'{folder}/data_coverage_horizons.tex', out.to_latex(index=False, na_rep='--'))
        print(f'[EXPORT]: coverage tables exported to {folder}.')

    def forward_moneyness(self, hour_only: bool = True) -> pd.DataFrame:
        """Q_6: sensitivity of the moneyness categories to the forward. For every snapshot (on the hour) and expiry,
        the put-call parity forward F = K* + C - P at the strike K* where the call and put prices are closest (prices
        in USD, r = 0), as in Step 1 of the Crypto SVIX; then the share of quotes whose moneyness category (and ATM
        membership) changes when k = log(K/F) replaces k = log(K/S), and the basis log(F/S)."""
        rows = []
        for pair in OPTION_PAIRS:
            paths = self._option_paths(pair)
            if not paths:
                continue
            parts = []
            for i in range(0, len(paths), FILES_PER_BATCH):
                chain = pl.scan_parquet(paths[i:i + FILES_PER_BATCH]).filter(in_sample())
                if hour_only:
                    chain = chain.filter(pl.col('timestamp').dt.minute() == 0)
                chain = chain.filter((pl.col('mid_price') > 0) & (pl.col('expiration') > pl.col('timestamp')))
                parts.append(collect_fast(chain.select(['timestamp', 'expiration', 'type', 'moneyness', 'mid_price',
                                                        'underlying_price'])))
            chain = pl.concat(parts)
            coin = chain.select((pl.col('mid_price') / pl.col('underlying_price')).median()).item() < 1e-4
            chain = chain.with_columns(
                (pl.col('mid_price') * (pl.col('underlying_price') if coin else 1.)).alias('mid_usd'),
                (pl.col('underlying_price') * (-pl.col('moneyness')).exp()).alias('K'),
                (-pl.col('moneyness')).alias('k_spot'))
            keys = ['timestamp', 'expiration']
            legs = chain.with_columns(pl.col('K').round(6).alias('K_round')).group_by(keys + ['K_round']).agg(
                pl.col('mid_usd').filter(pl.col('type') == 'call').first().alias('C'),
                pl.col('mid_usd').filter(pl.col('type') == 'put').first().alias('P'),
                pl.col('K').first()).drop_nulls(['C', 'P'])
            forward = (legs.with_columns((pl.col('C') - pl.col('P')).abs().alias('gap')).sort('gap')
                       .group_by(keys).first()
                       .select(keys + [(pl.col('K') + pl.col('C') - pl.col('P')).alias('F')])
                       .filter(pl.col('F') > 0))
            chain = chain.join(forward, on=keys, how='inner').with_columns(
                (pl.col('K') / pl.col('F')).log().alias('k_forward'),
                (pl.col('F') / pl.col('underlying_price')).log().alias('basis'))
            category = lambda k: pl.sum_horizontal([(pl.col(k) > b).cast(pl.Int8) for b in MONEYNESS_LOG_BINS])
            atm = lambda k: (pl.col(k) > MONEYNESS_LOG_BINS[1]) & (pl.col(k) <= MONEYNESS_LOG_BINS[2])
            stats = chain.select(
                pl.len().alias('quotes'), (100 * pl.col('basis').mean()).alias('mean_basis'),
                (100 * pl.col('basis').abs().median()).alias('median_abs_basis'),
                (100 * (category('k_spot') != category('k_forward')).mean()).alias('reclassified'),
                (100 * (atm('k_spot') != atm('k_forward')).mean()).alias('atm_changed')).row(0, named=True)
            rows.append(dict(pair=pair, **stats))
        return pd.DataFrame(rows)

    def robustness(self) -> None:
        folder = f'{self._target_path}/crypto_option_spot'
        self.write_coverage()
        forward = self.forward_moneyness()
        forward.to_csv(f'{folder}/forward_moneyness.csv', index=False)
        write_file(f'{folder}/forward_moneyness.tex', forward.assign(pair=forward['pair'].map(pair_label)).rename(
            columns={'pair': 'Pair', 'quotes': 'Quotes', 'mean_basis': r'Mean $\log(F/S)$ (\%)',
                     'median_abs_basis': r'Median $|\log(F/S)|$ (\%)', 'reclassified': r'Reclassified (\%)',
                     'atm_changed': r'ATM changed (\%)'}).to_latex(index=False, float_format='%.2f'))
        quality = self.option_quality()
        quality.to_csv(f'{folder}/option_quality.csv', index=False)
        by_maturity = quality.groupby(['pair', 'maturity']).apply(lambda g: pd.Series({
            'Observations': g['n'].sum(), 'Valid (\\%)': 100 * g['n_valid'].sum() / g['n'].sum(),
            'Rel. spread (\\%)': 100 * (g['mean_relative_spread'] * g['n_valid']).sum() / g['n_valid'].sum(),
            'Size': (g['mean_quoted_size'] * g['n_valid']).sum() / g['n_valid'].sum(),
            'Stale (\\%)': 100 * g['n_stale'].sum() / g['n'].sum(), 'Crossed (\\%)': 100 * g['n_crossed'].sum() / g['n'].sum(),
            'Zero bid (\\%)': 100 * g['n_zero_bid'].sum() / g['n'].sum(),
            'Trades': g['n_trades'].sum(),
            'Open int.': g['oi_sum'].sum() / g['n_oi'].sum() if g['n_oi'].sum() > 0 else np.nan}),
            include_groups=False)
        by_maturity = by_maturity.reset_index()                          # paper order: pairs, then maturities
        by_maturity = by_maturity.assign(order=by_maturity['pair'].map(OPTION_PAIRS.index),
                                         bucket=by_maturity['maturity'].map(['0DTE', '<7d', '7-30d', '>30d'].index))
        by_maturity = by_maturity.sort_values(['order', 'bucket']).drop(columns=['order', 'bucket'])
        by_maturity = by_maturity.assign(pair=lambda x: x['pair'].map(pair_label))
        by_maturity['Observations'] = by_maturity['Observations'].astype(int).map('{:,}'.format)
        by_maturity['Trades'] = by_maturity['Trades'].astype(int).map('{:,}'.format)
        if by_maturity['Open int.'].isna().all():          # no open interest in the chain files
            by_maturity = by_maturity.drop(columns='Open int.')
        write_file(f'{folder}/option_quality.tex', by_maturity.rename(columns={'pair': 'Pair', 'maturity': 'Maturity'})
                   .to_latex(index=False, float_format='%.2f').replace('<7d', '$<$7d').replace('>30d', '$>$30d'))
        spot = self.spot_cleaning()
        spot.to_csv(f'{folder}/spot_cleaning.csv', index=False)
        write_file(f'{folder}/spot_cleaning.tex', spot.assign(pair=spot['pair'].map(pair_label)).rename(columns={
            'pair': 'Pair', 'days': 'Days', 'short_days': 'Days with $<$144 returns',
            'share_missing_bars': 'Missing 5-min bars (\\%)', 'longest_gap_minutes': 'Longest gap (min)'})
                   .assign(**{'Missing 5-min bars (\\%)': lambda x: 100 * x['Missing 5-min bars (\\%)']})
                   .to_latex(index=False, float_format='%.2f'))
        signature = self.signature()
        signature.to_csv(f'{folder}/rv_signature.csv', index=False)
        wide = signature.pivot(index='interval', columns='pair', values='mean_daily_rv')
        wide = wide.reindex([i for i in ['1m', '5m', '15m', '30m', '1h'] if i in wide.index])
        wide = wide[[p for p in OPTION_PAIRS if p in wide.columns]]
        wide.columns.name, wide.index.name = None, 'Interval'
        write_file(f'{folder}/rv_signature.tex', wide.rename(columns=pair_label).to_latex(float_format='%.2f'))
        # signature plot, in plotly like the other figures of the paper
        import plotly.graph_objects as go
        import plotly.express as px
        fig = go.Figure()
        for i, pair in enumerate(wide.columns):
            fig.add_trace(go.Scatter(x=list(wide.index), y=wide[pair], mode='lines+markers', name=pair_label(pair),
                                     line=dict(color=px.colors.qualitative.Plotly[i], width=3), marker=dict(size=9)))
        fig.update_layout(width=900, height=600, paper_bgcolor='white', plot_bgcolor='white', font=dict(size=18),
                          xaxis_title='Sampling interval', yaxis_title='Mean daily RV (×10<sup>-4</sup>)',
                          legend=dict(orientation='h', yanchor='top', y=-0.18, xanchor='center', x=.5))
        fig.update_xaxes(showline=True, linewidth=2, linecolor='black', showgrid=False)
        fig.update_yaxes(showline=True, linewidth=2, linecolor='black', showgrid=False)
        fig.write_image(f'{folder}/rv_signature.pdf', format='pdf')
        print(f'[EXPORT]: coverage, option quality, spot cleaning and RV signature tables exported to {folder}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Script generating all performance tables.')
    parser.add_argument('--target_path', type=str, help='Directory where database is located',
                        default='../data_centre')
    parser.add_argument('--cpu_count', type=int, default=None,
                        help='Number of CPUs polars may use (default: all the CPUs it can see).')
    parser.add_argument('--table', type=str, default='both',
                        choices=['option', 'spot', 'both', 'robustness', 'all', 'coverage'],
                        help='Summary table(s) to export; robustness: coverage (Q_5), option liquidity and data '
                             'quality (Q_7, Q_9), spot cleaning (Q_9) and RV signature (Q_8).')
    args = parser.parse_args()
    print(f'polars uses {pl.thread_pool_size()} thread(s)', flush=True)
    eda_obj = EDA(target_path=args.target_path)
    if args.table in ('option', 'both', 'all'):
        eda_obj.summary(options=True)
    if args.table in ('spot', 'both', 'all'):
        eda_obj.summary(options=False)
    if args.table in ('robustness', 'all'):
        eda_obj.robustness()
    if args.table == 'coverage':                # after the forecasts of the current run exist (Q_5)
        eda_obj.write_coverage()