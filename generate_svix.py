import argparse
import os
from pathlib import Path
from typing import Dict, Optional, Union
import numpy as np
import pandas as pd
import polars as pl
from joblib import Parallel, delayed
from scipy.optimize import brentq
from scipy.stats import norm

MIN_SIGMA, MAX_SIGMA = 0.01, 3.0
REQUIRED_COLUMNS = ['symbol', 'timestamp', 'type', 'strike_price', 'expiration', 'underlying_price', 'mid_price']
IV_COLUMN = 'mark_iv'
TARGET_MATURITIES = {'1D': 1, '1W': 7, '1M': 30}
# a chain whose median mid price is below this share of the underlying price is quoted in coin (inverse options): its
# prices are converted to USD(T) before the forward price and the SVIX integral are computed
COIN_QUOTE_THRESHOLD = 1e-4
# aggregated = 2: mean of BTC/USDT and ETH/USDT only, a fixed composition (Q_38)
FIXED_AGGREGATE = ['BTCUSDT', 'ETHUSDT']
# log-moneyness points and tolerance of the calendar-arbitrage check of the fitted surface (Q_40)
CALENDAR_CHECK_M = np.linspace(-.2, .2, 9)
ARBITRAGE_TOLERANCE = 1e-8
# run settings (set from the command line; module-level so that the worker processes see them)
SETTINGS = dict(smile_smoothing=True, grid_multiplier=1.5, grid_cap=3.0, bracketed_only=False)

# Same Crypto SVIX as before, computed faster:
#   - every (pair, day) file is processed on its own, in parallel (--cpu_count), so the three years of option chains
#     are never in memory at once;
#   - the smile fit, the forward prices and the integration grid use numpy arrays instead of row-by-row loops (Black
#     prices of the 200 grid strikes in one call, no DataFrame.iterrows); the root search for an implied volatility
#     is only run for quotes without a mark_iv, as before.


def _bs76_price(forward: float, strike: float, tau: float, sigma: float, r: float,
                option_type: str) -> float:
    if tau <= 0 or sigma <= 0:
        intrinsic = max(forward - strike, 0) if option_type == 'call' else max(strike - forward, 0)
        return intrinsic * np.exp(-r * tau)
    d1 = (np.log(forward / strike) + 0.5 * sigma ** 2 * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    if option_type == 'call':
        return np.exp(-r * tau) * (forward * norm.cdf(d1) - strike * norm.cdf(d2))
    return np.exp(-r * tau) * (strike * norm.cdf(-d2) - forward * norm.cdf(-d1))


def _bs76_prices(forward: float, strikes: np.ndarray, tau: float, sigmas: np.ndarray, r: float,
                 is_call: np.ndarray) -> np.ndarray:
    """_bs76_price for arrays of strikes and volatilities (tau > 0 and sigma > 0, as on the integration grid)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        d1 = (np.log(forward / strikes) + 0.5 * sigmas ** 2 * tau) / (sigmas * np.sqrt(tau))
        d2 = d1 - sigmas * np.sqrt(tau)
        discount = np.exp(-r * tau)
        call = discount * (forward * norm.cdf(d1) - strikes * norm.cdf(d2))
        put = discount * (strikes * norm.cdf(-d2) - forward * norm.cdf(-d1))
    return np.where(is_call, call, put)


def _implied_vol(price: float, forward: float, strike: float, tau: float, r: float,
                 option_type: str) -> float:
    intrinsic = max(forward - strike, 0) if option_type == 'call' else max(strike - forward, 0)
    intrinsic *= np.exp(-r * tau)
    if tau <= 0 or price <= intrinsic:
        return np.nan
    try:
        return brentq(lambda s: _bs76_price(forward, strike, tau, s, r, option_type) - price, 1e-4, 10.0, xtol=1e-6)
    except ValueError:
        return np.nan


def _mean_by_strike(strikes: np.ndarray, prices: np.ndarray) -> tuple:
    """Mean price of every strike (duplicate strikes collapsed), strikes sorted; NaN prices are skipped."""
    unique, inverse = np.unique(strikes, return_inverse=True)
    finite = np.isfinite(prices)
    total = np.bincount(inverse, weights=np.where(finite, prices, 0.), minlength=len(unique))
    count = np.bincount(inverse, weights=finite.astype(float), minlength=len(unique))
    with np.errstate(invalid='ignore', divide='ignore'):
        return unique, np.where(count > 0, total / count, np.nan)


def _forward_price(strikes: np.ndarray, prices: np.ndarray, is_call: np.ndarray, is_put: np.ndarray, spot: float,
                   tau: float, r: float) -> float:
    """Put-call parity at the strike where call and put prices are closest (the first such strike)."""
    call_k, call_p = _mean_by_strike(strikes[is_call], prices[is_call])
    put_k, put_p = _mean_by_strike(strikes[is_put], prices[is_put])
    common, in_call, in_put = np.intersect1d(call_k, put_k, return_indices=True)
    diff = np.abs(call_p[in_call] - put_p[in_put])
    if len(common) == 0 or not np.isfinite(diff).any():
        return spot * np.exp(r * tau)
    i = int(np.nanargmin(diff))
    return float(common[i] + (call_p[in_call][i] - put_p[in_put][i]) * np.exp(r * tau))


def _fit_dumas_surface(tau: np.ndarray, strike: np.ndarray, mid: np.ndarray, iv_quoted: Optional[np.ndarray],
                       is_call: np.ndarray, is_put: np.ndarray, forward: np.ndarray, r: float) -> Optional[np.ndarray]:
    """Dumas-Fleming-Whaley smile iv = b0 + b1 m + b2 m^2 + b3 tau + b4 tau^2 + b5 m tau on the OTM quotes of one
    timestamp (m = log(K/F)); the quoted mark_iv is used when there is one, otherwise the implied volatility of the mid
    price. None when fewer than 8 usable quotes."""
    with np.errstate(invalid='ignore', divide='ignore'):
        usable = np.isfinite(forward) & (forward > 0) & np.isfinite(strike) & (strike > 0)
        otm = (is_put & (strike < forward)) | (is_call & (strike >= forward))
        rows = np.flatnonzero(usable & otm)
        if len(rows) == 0:
            return None
        iv = np.full(len(rows), np.nan)
        if iv_quoted is not None:
            iv = iv_quoted[rows].astype(float)
        for j in np.flatnonzero(np.isnan(iv)):                           # no quoted implied volatility
            k = rows[j]
            iv[j] = _implied_vol(mid[k], forward[k], strike[k], tau[k], r, 'call' if is_call[k] else 'put')
        m = np.log(strike[rows] / forward[rows])
        keep = ~np.isnan(iv) & (iv >= MIN_SIGMA) & (iv <= MAX_SIGMA) & np.isfinite(m)
    if keep.sum() < 8:
        return None
    m_arr, tau_arr, iv_arr = m[keep], tau[rows][keep], iv[keep]
    X = np.column_stack([np.ones_like(m_arr), m_arr, m_arr ** 2, tau_arr, tau_arr ** 2, m_arr * tau_arr])
    finite_rows = np.isfinite(X).all(axis=1) & np.isfinite(iv_arr)
    if finite_rows.sum() < 8:
        return None
    X, iv_arr = X[finite_rows], iv_arr[finite_rows]
    try:
        coeffs, *_ = np.linalg.lstsq(X, iv_arr, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(coeffs)):
        return None
    return coeffs


def _fitted_iv(coeffs: np.ndarray, m, tau) -> np.ndarray:
    X = np.column_stack([np.ones_like(m), m, m ** 2, np.full_like(m, tau), np.full_like(m, tau) ** 2, m * tau])
    return np.clip(X @ coeffs, MIN_SIGMA, MAX_SIGMA)


def _svix_squared_smoothed(tau: float, forward: float, spot: float, r: float, coeffs: np.ndarray,
                           observed_m: np.ndarray, n_grid_points: int, grid_multiplier: float,
                           diagnostics: dict = None) -> float:
    """svix^2 from the fitted smile on a strike grid: OTM prices weighted by 1/S^2 (SVIX, Martin 2017).
    diagnostics (Q_40, Q_41), filled when given: extrapolated_share, the share of the integral from strikes outside
    the listed range; butterfly_violations, the number of grid points where the call price implied by the fitted
    smile is not convex in the strike."""
    if tau <= 0 or len(observed_m) == 0:
        return np.nan
    observed_m = observed_m[np.isfinite(observed_m)]
    if len(observed_m) == 0:
        return np.nan
    half_width = grid_multiplier * max(np.abs(observed_m).max(), 1e-3)
    half_width = min(half_width, SETTINGS['grid_cap'])                    # cap the extrapolation
    m_grid = np.linspace(-half_width, half_width, n_grid_points)
    sigma_grid = _fitted_iv(coeffs, m_grid, tau)
    strikes = forward * np.exp(m_grid)
    otm = _bs76_prices(forward, strikes, tau, sigma_grid, r, ~(strikes < forward))
    d_k = np.empty(len(strikes))
    d_k[1:-1] = (strikes[2:] - strikes[:-2]) / 2
    d_k[0] = strikes[1] - strikes[0]
    d_k[-1] = strikes[-1] - strikes[-2]
    svix_integral = float(np.sum(d_k * otm))
    if diagnostics is not None:
        outside = (m_grid < observed_m.min()) | (m_grid > observed_m.max())
        diagnostics['extrapolated_share'] = float(np.sum((d_k * otm)[outside]) / svix_integral) if svix_integral > 0 \
            else np.nan
        call = np.where(strikes < forward, otm + forward - strikes, otm)          # put-call parity (r = 0)
        slopes = np.diff(call) / np.diff(strikes)
        diagnostics['butterfly_violations'] = int(np.sum(np.diff(slopes) < -ARBITRAGE_TOLERANCE))
    return (2 * np.exp(r * tau) / (spot ** 2 * tau)) * svix_integral


def _calendar_violations(coeffs: np.ndarray, taus: np.ndarray) -> int:
    """Q_40: number of (log-moneyness, consecutive expiries) pairs where the total implied variance sigma^2 tau of the
    fitted surface decreases with the maturity (calendar arbitrage)."""
    taus = np.sort(taus[taus > 0])
    if coeffs is None or len(taus) < 2:
        return 0
    total = np.array([_fitted_iv(coeffs, CALENDAR_CHECK_M, t) ** 2 * t for t in taus])
    return int(np.sum(np.diff(total, axis=0) < -ARBITRAGE_TOLERANCE))


def _svix_squared_raw(strikes_in: np.ndarray, prices: np.ndarray, is_call: np.ndarray, is_put: np.ndarray,
                      spot: float, tau: float, forward: float, r: float) -> float:
    """Fallback (no smile smoothing): integrate the listed-strike OTM prices directly."""
    call_k, call_p = _mean_by_strike(strikes_in[is_call], prices[is_call])
    put_k, put_p = _mean_by_strike(strikes_in[is_put], prices[is_put])
    calls, puts = dict(zip(call_k, call_p)), dict(zip(put_k, put_p))
    strikes = np.union1d(call_k, put_k)
    if len(strikes) < 2:
        return np.nan
    otm = np.full(len(strikes), np.nan)
    for i, k in enumerate(strikes):
        if k < forward:
            otm[i] = puts.get(k, np.nan)
        elif k > forward:
            otm[i] = calls.get(k, np.nan)
        else:
            vals = [v for v in (calls.get(k, np.nan), puts.get(k, np.nan)) if pd.notna(v)]
            otm[i] = np.mean(vals) if vals else np.nan
    valid = ~np.isnan(otm)
    strikes, otm = strikes[valid], otm[valid]
    if len(strikes) < 2:
        return np.nan
    d_k = np.empty(len(strikes))
    d_k[1:-1] = (strikes[2:] - strikes[:-2]) / 2
    d_k[0] = strikes[1] - strikes[0]
    d_k[-1] = strikes[-1] - strikes[-2]
    svix_integral = float(np.sum(d_k * otm))
    return (2 * np.exp(r * tau) / (spot ** 2 * tau)) * svix_integral


def _interpolate_to_target(taus: np.ndarray, sq_vals: np.ndarray, target_tau: float) -> float:
    """Volatility at target_tau, linear in total variance between the two surrounding expiries (flat outside; missing
    outside with --bracketed_only 1, Q_42)."""
    keep = ~np.isnan(sq_vals)
    taus, sq_vals = taus[keep], sq_vals[keep]
    if len(taus) == 0:
        return np.nan
    order = np.argsort(taus)
    taus, sq_vals = taus[order], sq_vals[order]
    if target_tau < taus[0] or target_tau > taus[-1]:
        if SETTINGS['bracketed_only']:
            return np.nan
    if target_tau <= taus[0]:
        return float(np.sqrt(sq_vals[0]))
    if target_tau >= taus[-1]:
        return float(np.sqrt(sq_vals[-1]))
    i = int(np.searchsorted(taus, target_tau))
    tau1, tau2 = taus[i - 1], taus[i]
    var1, var2 = sq_vals[i - 1] * tau1, sq_vals[i] * tau2
    w = (target_tau - tau1) / (tau2 - tau1)
    total_var = (1 - w) * var1 + w * var2
    return float(np.sqrt(total_var / target_tau))


def _svix_one_underlying(df: pd.DataFrame, target_maturities: Dict[str, int], risk_free_rate: float,
                         day_count: float, smile_smoothing: bool, iv_column: Optional[str], n_grid_points: int,
                         grid_multiplier: float, diagnostics: list = None) -> list:
    """Rows (D, timestamp, underlying_name, svix) of the snapshots of one underlying. diagnostics, when given, gets
    one row per (D, timestamp) (Q_40 - Q_42): whether the target maturity is bracketed by listed expiries, the
    extrapolated share of the SVIX integral at the nearest expiries, and the butterfly and calendar violations of the
    fitted surface."""
    r = risk_free_rate
    rows = []
    ts = df['timestamp'].to_numpy()
    order = np.argsort(ts, kind='stable')                    # timestamps in order, quotes in their original order
    starts = np.flatnonzero(np.r_[True, ts[order][1:] != ts[order][:-1]])
    ends = np.r_[starts[1:], len(order)]
    tau_all = df['tau'].to_numpy(dtype=float)[order]
    strike_all = df['strike'].to_numpy(dtype=float)[order]
    mid_all = df['mid_price'].to_numpy(dtype=float)[order]
    spot_all = df['underlying_price'].to_numpy(dtype=float)[order]
    type_all = df['type'].to_numpy()[order]
    iv_all = df[iv_column].to_numpy(dtype=float)[order] if iv_column is not None else None
    ts_sorted = df['timestamp'].iloc[order].reset_index(drop=True)
    underlying_name = df['underlying_name'].iloc[0]
    for a, b in zip(starts, ends):
        tau, strike, mid = tau_all[a:b], strike_all[a:b], mid_all[a:b]
        is_call, is_put = type_all[a:b] == 'call', type_all[a:b] == 'put'
        spot = float(spot_all[a])
        taus = np.unique(tau)
        tau_masks = [tau == t for t in taus]
        forwards = np.array([_forward_price(strike[mask], mid[mask], is_call[mask], is_put[mask], spot, t, r)
                             for t, mask in zip(taus, tau_masks)])
        forward_rows = forwards[np.searchsorted(taus, tau)]
        coeffs = _fit_dumas_surface(tau, strike, mid, iv_all[a:b] if iv_all is not None else None, is_call, is_put,
                                    forward_rows, r) if smile_smoothing else None
        sq = np.full(len(taus), np.nan)
        expiry_diagnostics = [dict() for _ in taus]
        for j, (t, mask) in enumerate(zip(taus, tau_masks)):
            forward = forwards[j]
            if coeffs is not None:
                with np.errstate(invalid='ignore', divide='ignore'):
                    observed_m = np.log(strike[mask] / forward)
                sq[j] = _svix_squared_smoothed(t, forward, spot, r, coeffs, observed_m, n_grid_points,
                                               grid_multiplier, expiry_diagnostics[j])
            else:
                sq[j] = _svix_squared_raw(strike[mask], mid[mask], is_call[mask], is_put[mask], spot, t, forward, r)
        timestamp = ts_sorted.iloc[a]
        calendar = _calendar_violations(coeffs, taus) if diagnostics is not None else 0
        for label, days in target_maturities.items():
            target_tau = days / day_count
            rows.append((label, timestamp, underlying_name, _interpolate_to_target(taus, sq, target_tau)))
            if diagnostics is not None:
                valid = taus[~np.isnan(sq)]
                nearest = [j for j in np.argsort(np.abs(taus - target_tau))[:2] if not np.isnan(sq[j])]
                diagnostics.append(dict(
                    D=label, timestamp=timestamp, underlying_name=underlying_name,
                    bracketed=bool(len(valid) and valid.min() <= target_tau <= valid.max()),
                    extrapolated_share=np.nanmean([expiry_diagnostics[j].get('extrapolated_share', np.nan)
                                                   for j in nearest]) if nearest else np.nan,
                    butterfly_violations=int(sum(d.get('butterfly_violations', 0) for d in expiry_diagnostics)),
                    calendar_violations=calendar))
    return rows


def _with_aggregates(result: pd.DataFrame) -> pd.DataFrame:
    """Adds the aggregated rows: the mean across underlyings of every (D, timestamp), repeated for each underlying
    (aggregated = 1, Crypto SVIX), and the mean of BTC/USDT and ETH/USDT only (aggregated = 2, fixed composition;
    Q_38)."""
    result = result.copy()
    result['aggregated'] = 0
    agg = result.copy()
    agg['svix'] = agg.groupby(['D', 'timestamp'])['svix'].transform('mean')
    agg['aggregated'] = 1
    fixed = result.copy()
    fixed_mean = result[result['underlying_name'].isin(FIXED_AGGREGATE)].groupby(['D', 'timestamp'])['svix'].mean()
    fixed['svix'] = fixed.set_index(['D', 'timestamp']).index.map(fixed_mean)
    fixed['aggregated'] = 2
    return pd.concat([result, agg, fixed], ignore_index=True)[['D', 'timestamp', 'svix', 'underlying_name',
                                                               'aggregated']]


def _prepare(df: pd.DataFrame, iv_column: Optional[str]) -> tuple:
    if 'strike' not in df.columns:
        df = df.assign(strike=df['underlying_price'] * np.exp(-df['moneyness']))
    if iv_column is not None and iv_column not in df.columns:
        iv_column = None
    return df, iv_column


def compute_svix(option_chain_data: Union[pl.LazyFrame, pl.DataFrame, pd.DataFrame],
                 target_maturities: Dict[str, int] = None,
                 risk_free_rate: float = 0.0, day_count: float = 360.0,
                 smile_smoothing: bool = True, iv_column: Optional[str] = 'mark_iv',
                 n_grid_points: int = 200, grid_multiplier: float = 1.5) -> pl.DataFrame:
    """Crypto SVIX of every (underlying, timestamp) of the option chain, at the target maturities, plus the
    aggregated rows (mean across underlyings). Columns: D, timestamp, svix, underlying_name, aggregated."""
    target_maturities = target_maturities or dict(TARGET_MATURITIES)
    if isinstance(option_chain_data, pl.LazyFrame):
        df = option_chain_data.collect().to_pandas()
    elif isinstance(option_chain_data, pl.DataFrame):
        df = option_chain_data.to_pandas()
    else:
        df = option_chain_data.copy()
    df, iv_column = _prepare(df, iv_column)
    rows = []
    for _, group in df.groupby('underlying_name', sort=True):
        rows += _svix_one_underlying(group, target_maturities, risk_free_rate, day_count, smile_smoothing, iv_column,
                                     n_grid_points, grid_multiplier)
    result = pd.DataFrame(rows, columns=['D', 'timestamp', 'underlying_name', 'svix'])
    return pl.from_pandas(_with_aggregates(result))


def svix_one_file(file_path: str, underlying_name: str, resample_freq: str,
                  settings: dict = None) -> Optional[tuple]:
    """Non-aggregated SVIX rows (D, timestamp, underlying_name, svix) of one daily option chain file and its
    diagnostics rows; None when the file cannot be used (a message says why)."""
    if settings is not None:
        SETTINGS.update(settings)
    raw = pl.scan_parquet(file_path)
    schema_names = raw.collect_schema().names()
    missing = [c for c in REQUIRED_COLUMNS if c not in schema_names]
    if missing:
        print(f"WARNING: {file_path} is missing required columns {missing} -- skipping.", flush=True)
        return None
    has_iv = IV_COLUMN in schema_names
    raw = raw.filter(pl.col('mid_price').is_not_null())
    raw = raw.with_columns([
        pl.col('strike_price').alias('strike'),
        ((pl.col('expiration') - pl.col('timestamp')).dt.total_seconds() / (86400 * 360)).alias('tau'),
    ])
    agg_exprs = [pl.col('type').last(), pl.col('strike').last(), pl.col('tau').last(),
                 pl.col('underlying_price').last(), pl.col('mid_price').last()]
    if has_iv:
        agg_exprs.append(pl.col(IV_COLUMN).last())
    raw = raw.sort(['symbol', 'timestamp'])
    raw = raw.group_by_dynamic(index_column='timestamp', every=resample_freq, group_by='symbol').agg(agg_exprs)
    raw = raw.filter(pl.col('tau') > 0)
    raw = raw.with_columns(pl.lit(underlying_name).alias('underlying_name'))
    if not has_iv:
        raw = raw.with_columns(pl.lit(None, dtype=pl.Float64).alias(IV_COLUMN))
    df = raw.collect().to_pandas()
    if df.empty:
        return None
    ratio = (df['mid_price'] / df['underlying_price']).median()
    if np.isfinite(ratio) and ratio < COIN_QUOTE_THRESHOLD:           # inverse options: prices in coin -> USD(T)
        df['mid_price'] = df['mid_price'] * df['underlying_price']
    df, iv_column = _prepare(df, IV_COLUMN)
    diagnostics = []
    rows = _svix_one_underlying(df, TARGET_MATURITIES, 0.0, 360.0, SETTINGS['smile_smoothing'], iv_column, 200,
                                SETTINGS['grid_multiplier'], diagnostics)
    return pd.DataFrame(rows, columns=['D', 'timestamp', 'underlying_name', 'svix']), pd.DataFrame(diagnostics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compute SVIX from raw option chain files.')
    parser.add_argument('--target_path', type=str, default='./data_centre')
    parser.add_argument('--underlying_names', type=str, nargs='+',
                        default=['BTCUSDT', 'ETHUSDT'])
    parser.add_argument('--start_date', type=str, required=True)
    parser.add_argument('--end_date', type=str, required=True)
    parser.add_argument('--resample_freq', type=str, default='15m')
    try:
        default_cpus = len(os.sched_getaffinity(0))          # the CPUs given to this job (e.g. by SLURM)
    except AttributeError:
        default_cpus = os.cpu_count() or 1
    parser.add_argument('--cpu_count', type=int, default=default_cpus,
                        help='Number of daily files processed at the same time (default: the CPUs of the job).')
    parser.add_argument('--smile_smoothing', type=int, default=1,
                        help='0: integrate the listed-strike quotes directly instead of the fitted smile (Q_40).')
    parser.add_argument('--grid_multiplier', type=float, default=1.5,
                        help='Integration grid half-width as a multiple of the largest listed |log-moneyness| (Q_41).')
    parser.add_argument('--grid_cap', type=float, default=3.0, help='Cap of the grid half-width (Q_41).')
    parser.add_argument('--bracketed_only', type=int, default=0,
                        help='1: SVIX only when the target maturity lies between two listed expiries (Q_42).')
    args = parser.parse_args()
    settings = dict(smile_smoothing=bool(args.smile_smoothing), grid_multiplier=args.grid_multiplier,
                    grid_cap=args.grid_cap, bracketed_only=bool(args.bracketed_only))
    # a robustness run writes svix_<tag>.parquet next to svix.parquet
    tag = '_'.join(f'{k}-{v}' for k, v in settings.items()
                   if v != dict(smile_smoothing=True, grid_multiplier=1.5, grid_cap=3.0, bracketed_only=False)[k])
    print(args, flush=True)
    os.environ.setdefault('POLARS_MAX_THREADS', '1')       # one thread per worker: the parallelism is across files
    date_range = pd.date_range(args.start_date, args.end_date, freq='1D', inclusive='left')
    tasks = []
    for underlying_name in args.underlying_names:
        for date in date_range:
            date_str = date.strftime('%Y-%m-%d')
            file_path = f'{args.target_path}/{underlying_name}/{date.year}/options/{date_str}'
            if not Path(file_path).exists():
                print(f"WARNING: no option chain file for {underlying_name} on {date_str} ({file_path}) -- skipping.")
                continue
            tasks.append((file_path, underlying_name))
    print(f'{len(tasks)} daily option chain file(s) to process with {args.cpu_count} worker(s).', flush=True)
    outputs = Parallel(n_jobs=args.cpu_count, backend='loky', verbose=5)(
        delayed(svix_one_file)(file_path, underlying_name, args.resample_freq, settings)
        for file_path, underlying_name in tasks)
    outputs = [output for output in outputs if output is not None and len(output[0])]
    frames = [frame for frame, _ in outputs]
    diagnostics = pd.concat([d for _, d in outputs if len(d)], ignore_index=True) if outputs else pd.DataFrame()
    if not frames:
        raise FileNotFoundError(
            f'No usable option chain files found for underlying_names={args.underlying_names} '
            f'between {args.start_date} and {args.end_date} under {args.target_path}')
    result = pd.concat(frames, ignore_index=True)
    # same row order as before: underlying, then time, then D in the order 1D, 1W, 1M
    result['_d'] = result['D'].map({label: i for i, label in enumerate(TARGET_MATURITIES)})
    result = result.sort_values(['underlying_name', 'timestamp', '_d'], kind='stable').drop(columns='_d')
    result = result.reset_index(drop=True)
    print(f'SVIX computed on {len(result) // len(TARGET_MATURITIES)} (underlying, timestamp) snapshot(s).', flush=True)
    svix = pl.from_pandas(_with_aggregates(result))
    # the aggregated rows are the means of the pair-specific rows (_with_aggregates)
    svix = svix.with_columns(pl.col('D').str.to_lowercase())
    svix = svix.to_pandas()
    out_path = f'{args.target_path}/crypto_option_spot/svix' + (f'_{tag}' if tag else '') + '.parquet'
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    svix.to_parquet(out_path)
    print(f'\nSaved to {out_path}')
    # Q_40 - Q_42: diagnostics per (pair, D, timestamp) and their summary per (pair, D)
    if len(diagnostics):
        diagnostics_path = out_path.replace('.parquet', '_diagnostics.parquet')
        diagnostics.to_parquet(diagnostics_path)
        summary = diagnostics.groupby(['underlying_name', 'D']).agg(
            snapshots=('bracketed', 'size'), share_bracketed=('bracketed', 'mean'),
            mean_extrapolated_share=('extrapolated_share', 'mean'),
            share_with_butterfly_violation=('butterfly_violations', lambda x: (x > 0).mean()),
            share_with_calendar_violation=('calendar_violations', lambda x: (x > 0).mean()))
        summary.to_csv(out_path.replace('.parquet', '_diagnostics_summary.csv'))
        print(f'Diagnostics: {diagnostics_path}\n{summary}')