import numpy as np
import torch
NUM_BOOST_ROUND = 1_000
STOPPING_ROUNDS = 3
MAX_ITER = 250
N_TRIALS = 100
N_JOBS = 1
EPOCH = 50
EARLY_STOPPING_PATIENCE = 10
DATE_FORMAT = '%Y-%m-%d'
DAYS_CONVERTER = {'1d': 1, '1D': 1, '1w': 7, '1W': 7, '1m': 30, '1M': 30, '2M': 60, '3M': 90, '6M': 180}
FREQUENCY_CONVERTER = {'1D': 360, '1W': 52}
zeroDTE, SHORT, MID = 1/360, 7/360, 30/360
MATURITY_BINS = [-np.inf, zeroDTE, SHORT, MID, np.inf]
MATURITY_LABELS = ['0DTE', 'Short', 'Mid', 'Long']
DOTM, OTM, ITM, DITM = .85, .95, 1.05, 1.15
# cut points of the log-moneyness k = log(K/F), F = S e^{r tau} = S since r = 0 (S: underlying spot price); every
# threshold is a log ratio (the two outer ones used not to be logged). The option files store log(S/K): readers use
# k = -moneyness.
MONEYNESS_BINS = list(np.log([DOTM, OTM, ITM, DITM]))
LABELS = ['DOTM', 'OTM', 'ATM', 'ITM', 'DITM']
SUPERSCRIPT = {1: 'st', 2: 'nd', 3: 'rd'}
EXPOSURE = ['gex', 'vax', 'vex', 'vox']
GREEKS_EXPOSURE = {exp: greek for exp, greek in zip(['gex'], ['gamma'])}
GREEKS_EXPOSURE.update({exp: None for exp in EXPOSURE[1:]})
# Trading fees, one-way (charged on every trade, entry and exit alike), standard tier (Q_46, Q_48)
BINANCE_TF = .001                   # Binance spot, taker: 0.1% of the traded notional
DERIBIT_OPTION_FEE_UNDERLYING = .0003  # Deribit options: 0.03% of the underlying per contract ...
DERIBIT_OPTION_FEE_CAP = .125       # ... capped at 12.5% of the option price
# Lags (Q_18): every lag is used for every horizon D. Intraday lags are rolling means over lag / BASE_FEATURE_FREQ
# bars (the features are built on the BASE_FEATURE_FREQ grid for every sampling frequency f), interday lags are the
# means of the previous calendar week / month.
INTRADAY_LAGS = ['15min', '30min', '1h', '1D']
INTERDAY_LAGS = ['1W', '1M']
BASE_RETURN_FREQ = '5m'             # prices are sampled every 5 minutes before returns are computed
BASE_FEATURE_FREQ = '15min'         # grid of the feature and target bars
MAX_RETURN_GAP = '30m'              # a 5-minute return spanning a longer gap in the prices is discarded (Q_9)
VOL_REGIMES = ['Low', 'Normal', 'High']
MARKETS = {'returns': 'spot', 'RV': 'options'}
TITLE_FONT_SIZE = 40
LABEL_AXIS_FONT_SIZE = 30
LEGEND_FONT_SIZE = 20
HEIGHT = 900
WIDTH = 1_300
SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT']
LOW_ATM_MONEYNESS = .85
HIGH_ATM_MONEYNESS = 1.15
NEAR_ATM_LOG_MONEYNESS = .05        # |k| bound of the near-ATM robustness band of the straddles (Q_64) and IV features
MIN_OPTION_PRICE_USD = 1.           # options cheaper than this are left out of relative spreads (Q_11)
SHORT_MATURITY_DAYS = 30            # maturity split of the exposure buckets (Q_15)
ATM_MONEYNESSES = \
    np.log(np.linspace(LOW_ATM_MONEYNESS, HIGH_ATM_MONEYNESS, int(100*(HIGH_ATM_MONEYNESS-LOW_ATM_MONEYNESS)+1)))
BINARY_PATTERN = ['retail', 'informed', 'institutions', 'is_']
DEVICE = 'cpu'
if torch.cuda.is_available():
    ENGINE = 'cuda'
elif torch.backends.mps.is_available():
    ENGINE = 'mps'
model_names = {'LGBMRegressor': 'lightgbm', 'SOFTS': 'softs'}
# option features of the paper (X^(S,O))
OPTION_PREFIXES = ('gex', 'vax', 'vex', 'vox', 'pcr', 'spread_', 'is_retail', 'is_informed', 'is_institutional')
# additional option features (generate_features.py --extended 1), used with generate_results.py --feature_set extended
EXTENDED_OPTION_PREFIXES = ('inv_', 'share_', 'expo_', 'rel_spread_', 'spcr', 'dflow', 'iv_')
# additional underlying-market features (Q_19), used with --feature_set extended in both X^S and X^(S,O)
EXTENDED_SPOT_PREFIXES = ('ret_', 'mkt_ret_', 'mkt_RV_', 'sspread_')
# feature groups removed one at a time by generate_results.py --drop_group (Q_35)
FEATURE_GROUPS = {'liquidity': ('spread_', 'rel_spread_'), 'activity': ('pcr', 'spcr', 'dflow', 'is_', 'share_'),
                  'exposure': ('gex', 'vax', 'vex', 'vox', 'inv_', 'expo_'), 'iv': ('iv_',),
                  # Q_30 (with --feature_set extended): the exposures of short-dated (< SHORT_MATURITY_DAYS) or of
                  # long-dated options alone
                  'short_dated': tuple(f'expo_{x}_short' for x in ('gex', 'vax', 'vex', 'vox')),
                  'long_dated': tuple(f'expo_{x}_long' for x in ('gex', 'vax', 'vex', 'vox'))}
D_HORIZONS = {'1d': 1, '1w': 7, '1m': 30}