# --- Imports ---
import numpy as np
import pandas as pd
import pandas_ta as pta
from pandas import DataFrame, Series
from datetime import datetime, time # Removed timedelta as it wasn't used directly
import logging # Optional: for strategy-specific logging

# Freqtrade specific imports
from freqtrade.strategy import (IStrategy, CategoricalParameter, DecimalParameter,
                                IntParameter, merge_informative_pair)
from freqtrade.persistence import Trade
# from freqtrade.exchange import timeframe_to_prev_date # Not directly used after changes

# --- Logging ---
# Optional: Configure logging for more detailed insights during development/debugging
# logger = logging.getLogger(__name__)
# logger.setLevel(logging.INFO) # Adjust level as needed (DEBUG, INFO, WARNING, ERROR)

# --- Strategy Class ---
class UltimateSMCStrategyManualTF_15m(IStrategy):
    """
    ICT/SMC Strategy for Freqtrade using manual fetching for informative TFs.
    Focuses on: MTFA, Liquidity Grabs, OBs, FVGs, Market Structure, Kill Zones

    Modifications:
    - Main timeframe fixed.
    - Mid and High informative timeframes are hyperoptable.
    - Uses get_pair_dataframe and manual merging for informative TFs (mid, high, daily).
    - @informative decorators removed for these TFs.
    - Hyperopted parameters from ict_smc2.json applied as defaults.
    - Addressed FutureWarning for fillna downcasting.

    Author: Gemini AI (Conceptual Implementation & Updates by User Request)
    Version: 2.4 - Addressed FutureWarning for fillna downcasting
    """

    # --- Strategy Configuration ---
    INTERFACE_VERSION = 3

    # --- Base Strategy Settings ---
    process_only_new_candles = True
    use_entry_signal = True
    use_exit_signal = True
    use_custom_stoploss = True # Enable custom stoploss function call

    # --- ROI Configuration (from hyperopt results) ---
    minimal_roi = {
        "0": 0.16899, # Adjusted to avoid potential floating point issues if exactness matters
        "20": 0.067,
        "51": 0.026,
        "156": 0
    }

    # --- Stoploss Configuration (from hyperopt results) ---
    stoploss = -0.33

    # --- Timeframe Configuration ---
    # Execution Timeframe (Fixed)
    timeframe = '15m' # Fixed main timeframe

    # Informative Timeframes (Hyperoptable for Mid/High, Fixed for Daily)
    # Note: User should ensure hyperopt space avoids inf_tf_mid >= inf_tf_high
    inf_tf_mid_options = ["30m", "1h", "2h"]
    inf_tf_mid = CategoricalParameter(inf_tf_mid_options, default="30m", space='buy', optimize=True, load=True)

    inf_tf_high_options = ["4h", "8h", "12h"]
    inf_tf_high = CategoricalParameter(inf_tf_high_options, default="2h", space='buy', optimize=True, load=True)

    inf_tf_daily = '1d' # Fixed daily informative timeframe

    # --- Data Configuration ---
    # Increased slightly for HTF calculations, adjust based on slowest informative TF
    startup_candle_count: int = 300 # Remains, should be generally sufficient

    # --- Kill Zone Definitions (Fixed UTC based on NY EDT = UTC-4, as of April 2025) ---
    # Ensure these align with current DST for NY time if applicable
    LONDON_KZ_START = time(6, 0)
    LONDON_KZ_END = time(9, 0)
    NY_KZ_START = time(11, 0)
    NY_KZ_END = time(14, 0)
    LONDON_CLOSE_KZ_START = time(14, 0)
    LONDON_CLOSE_KZ_END = time(16, 0)
    SILVER_BULLET_START = time(14, 0)
    SILVER_BULLET_END = time(15, 0)

    # --- Strategy Hyperoptable Parameters (Defaults from ict_smc2.json) ---

    # Max Open Trades (from hyperopt results)
    max_open_trades = IntParameter(1, 10, default=2, space='buy', optimize=False, load=True) # optimize=False if set by hyperopt result

    # General Toggles & Filters
    use_htf_bias_filter = CategoricalParameter([True, False], default=False, space='buy', optimize=True, load=True)
    htf_bias_mode = CategoricalParameter(['EMA', 'Structure', 'Both'], default='Structure', space='buy', optimize=True, load=True)
    htf_ema_len = IntParameter(20, 100, default=93, space='buy', optimize=True, load=True)
    htf_structure_lookback = IntParameter(5, 20, default=7, space='buy', optimize=True, load=True)
    htf_pd_array_lookback = IntParameter(20, 100, default=63, space='buy', optimize=True, load=True)

    # Trailing Stop Hyperoptable Parameters (these define the search space for the 'sell' space)
    trailing_stop_enabled_param = CategoricalParameter([True, False], default=False, space='sell', optimize=True, load=True)
    trailing_stop_positive_param = DecimalParameter(0.005, 0.05, default=0.033, decimals=3, space='sell', optimize=True, load=True)
    trailing_stop_positive_offset_param = DecimalParameter(0.01, 0.1, default=0.058, decimals=3, space='sell', optimize=True, load=True)
    trailing_only_offset_is_reached_param = CategoricalParameter([True, False], default=False, space='sell', optimize=True, load=True)


    # --- Market Structure (BOS/CHoCH) ---
    structure_lookback = IntParameter(5, 30, default=23, space='buy', optimize=True, load=True)
    structure_displacement_atr_factor = DecimalParameter(1.0, 3.0, default=2.067, space='buy', optimize=True, load=True)

    # --- Liquidity ---
    liq_sweep_atr_factor = DecimalParameter(0.1, 1.0, default=0.243, space='buy', optimize=True, load=True)
    session_hours_lookback = IntParameter(3, 12, default=11, space='buy', optimize=True, load=True)

    # --- Order Block (OB) ---
    ob_definition_mode = CategoricalParameter(['wick', 'body'], default='body', space='buy', optimize=True, load=True)
    ob_mitigation_check_candles = IntParameter(1, 10, default=2, space='buy', optimize=True, load=True)
    ob_find_displacement_atr = DecimalParameter(1.0, 3.0, default=1.08, space='buy', optimize=True, load=True)

    # --- Fair Value Gap (FVG) ---
    fvg_check_nearness_factor = DecimalParameter(0.0, 0.5, default=0.014, space='buy', optimize=True, load=True)
    fvg_min_size_atr_factor = DecimalParameter(0.1, 1.5, default=0.208, space='buy', optimize=True, load=True)
    fvg_mitigation_check_candles = IntParameter(1, 10, default=9, space='buy', optimize=True, load=True)

    # --- POI Prioritization ---
    prioritize_unmitigated_poi = CategoricalParameter([True, False], default=False, space='buy', optimize=True, load=True)

    # --- PD Array (Premium/Discount) ---
    pd_array_lookback = IntParameter(20, 200, default=83, space='buy', optimize=True, load=True)
    pd_zone_entry = CategoricalParameter(['discount', 'premium', 'both'], default='both', space='buy', optimize=True, load=True)

    # --- Specific Setups ---
    enable_silver_bullet = CategoricalParameter([True, False], default=False, space='buy', optimize=True, load=True)
    silver_bullet_liq_lookback = IntParameter(3, 24, default=11, space='buy', optimize=True, load=True)

    # --- Exits ---
    exit_on_opposing_structure = CategoricalParameter([True, False], default=True, space='sell', optimize=True, load=True)
    exit_use_custom_tp = CategoricalParameter([True, False], default=True, space='sell', optimize=True, load=True)
    exit_tp_target_liq = CategoricalParameter(['session', 'pdlh', 'both', 'none'], default='session', space='sell', optimize=True, load=True)
    exit_tp_nearness_factor = DecimalParameter(0.05, 0.5, default=0.49, decimals=2, space='sell', optimize=True, load=True)

    # --- Custom Stoploss ---
    sl_buffer_atr_factor = DecimalParameter(0.1, 1.5, default=0.183, space='buy', optimize=True, load=True)

    def informative_pairs(self):
        # get access to all pairs available in whitelist.
        pairs = self.dp.current_whitelist()
        # Assign tf to each pair so they can be downloaded and cached for strategy.
        informative_pairs = [(pair, self.inf_tf_mid.value) for pair in pairs]
        informative_pairs += [(pair, self.inf_tf_high.value) for pair in pairs]
        informative_pairs += [(pair, self.inf_tf_daily) for pair in pairs]
        return informative_pairs


    # --- Helper Function for Structure Calculation ---
    def calculate_structure(self, dataframe: DataFrame, lookback: int, atr_series: Series, displacement_factor: float) -> DataFrame:
        """Calculates swing points, BOS, and CHoCH."""
        df = dataframe.copy()
        sw_lookback = lookback

        try:
            if not atr_series.index.equals(df.index):
                 atr_series = atr_series.reindex(df.index, method='ffill').fillna(method='bfill') # Numeric, less likely to warn
            if atr_series.isnull().any():
                 # logger.warning("ATR series contains NaNs during swing calculation. Filling with mean.")
                 atr_series = atr_series.fillna(atr_series.mean()) # Numeric
            if atr_series.count() < lookback:
                 # logger.warning("Insufficient non-NaN ATR values for swing calculation lookback.")
                 df['is_swing_high'] = False
                 df['is_swing_low'] = False
                 df['last_swh_price'] = np.nan
                 df['last_swl_price'] = np.nan
                 df['bos_bullish'] = False
                 df['bos_bearish'] = False
                 df['choch_bullish'] = False
                 df['choch_bearish'] = False
                 result_cols = ['is_swing_high', 'is_swing_low', 'last_swh_price', 'last_swl_price',
                                'bos_bullish', 'bos_bearish', 'choch_bullish', 'choch_bearish']
                 for col in result_cols:
                     if col not in df: df[col] = np.nan if 'price' in col else False
                 return df[result_cols]

            swings = pta.swings(df['close'], high=df['high'], low=df['low'], length=sw_lookback, threshold=0.01)
            df['is_swing_high'] = swings['SWH'] == 1
            df['is_swing_low'] = swings['SWL'] == 1
        except Exception as e:
            # logger.warning(f"pta.swings failed: {e}. Using simple pivot fallback.")
            center_lookback = sw_lookback // 2 if sw_lookback > 0 else 1
            df['pivot_high'] = df['high'].rolling(window=sw_lookback*2+1 if sw_lookback > 0 else 3, center=True, min_periods=1).max()
            df['pivot_low'] = df['low'].rolling(window=sw_lookback*2+1 if sw_lookback > 0 else 3, center=True, min_periods=1).min()
            df['is_swing_high'] = (df['high'] == df['pivot_high'])
            df['is_swing_low'] = (df['low'] == df['pivot_low'])

        df['last_swh_price'] = np.nan
        df.loc[df['is_swing_high'], 'last_swh_price'] = df['high']
        df['last_swh_price'] = df['last_swh_price'].ffill() # Numeric, ffill is usually fine

        df['last_swl_price'] = np.nan
        df.loc[df['is_swing_low'], 'last_swl_price'] = df['low']
        df['last_swl_price'] = df['last_swl_price'].ffill() # Numeric

        if not atr_series.index.equals(df.index):
            atr_series = atr_series.reindex(df.index, method='ffill').fillna(method='bfill') # Numeric
        if atr_series.isnull().any():
            atr_series = atr_series.fillna(atr_series.mean()) # Numeric

        displacement_threshold = atr_series * displacement_factor

        if 'last_swh_price' in df.columns and 'last_swl_price' in df.columns:
            if not isinstance(displacement_threshold, pd.Series) or not displacement_threshold.index.equals(df.index):
                 displacement_threshold = pd.Series(displacement_threshold, index=df.index).fillna(atr_series.mean() * displacement_factor) # Numeric

            df['bos_bullish'] = (df['close'] > df['last_swh_price'].shift(1)) & \
                                      ((df['high'] - df['last_swh_price'].shift(1)) > displacement_threshold)
            df['bos_bearish'] = (df['close'] < df['last_swl_price'].shift(1)) & \
                                      ((df['last_swl_price'].shift(1) - df['low']) > displacement_threshold)
        else:
             df['bos_bullish'] = False
             df['bos_bearish'] = False

        internal_lookback = max(3, sw_lookback // 2 if sw_lookback > 0 else 1)
        df['internal_low'] = df['low'].rolling(internal_lookback, min_periods=1).min()
        df['internal_high'] = df['high'].rolling(internal_lookback, min_periods=1).max()

        if 'internal_high' in df.columns and 'internal_low' in df.columns and \
           'is_swing_low' in df.columns and 'is_swing_high' in df.columns and \
           'bos_bullish' in df.columns and 'bos_bearish' in df.columns:
            df['choch_bullish'] = (df['close'] > df['internal_high'].shift(1)) & \
                                        (df['is_swing_low'].rolling(internal_lookback*2 if internal_lookback > 0 else 2, min_periods=1).sum().shift(1) > 0) & \
                                        (~df['bos_bullish'])
            df['choch_bearish'] = (df['close'] < df['internal_low'].shift(1)) & \
                                         (df['is_swing_high'].rolling(internal_lookback*2 if internal_lookback > 0 else 2, min_periods=1).sum().shift(1) > 0) & \
                                         (~df['bos_bearish'])
        else:
             df['choch_bullish'] = False
             df['choch_bearish'] = False

        result_cols = ['is_swing_high', 'is_swing_low', 'last_swh_price', 'last_swl_price',
                       'bos_bullish', 'bos_bearish', 'choch_bullish', 'choch_bearish']
        for col in result_cols:
            if col not in df: df[col] = np.nan if 'price' in col else False
        return df[result_cols]

    # --- Helper function for PD Array Calculation ---
    def calculate_pd_array(self, dataframe: DataFrame, lookback: int) -> DataFrame:
        """Calculates Premium/Discount Array zones."""
        df = dataframe.copy()
        safe_lookback = max(1, lookback)
        min_p = max(1, safe_lookback // 2)

        pd_range_high = df['high'].rolling(safe_lookback, min_periods=min_p).max()
        pd_range_low = df['low'].rolling(safe_lookback, min_periods=min_p).min()
        df['pd_midpoint'] = (pd_range_high + pd_range_low) / 2
        df['is_discount'] = df['close'] < df['pd_midpoint']
        df['is_premium'] = df['close'] > df['pd_midpoint']
        return df[['pd_midpoint', 'is_discount', 'is_premium']]

    # --- Helper function to populate indicators for a given informative timeframe ---
    def _populate_indicators_for_tf(self, inf_df: DataFrame, tf_label: str) -> DataFrame:
        """
        Calculates EMA bias, Structure bias, and PD Array for the given informative dataframe.
        """
        ema_len = self.htf_ema_len.value
        structure_lookback = self.htf_structure_lookback.value
        displacement_factor = self.structure_displacement_atr_factor.value
        pd_array_lookback = self.htf_pd_array_lookback.value

        inf_df['atr_inf'] = pta.atr(inf_df['high'], inf_df['low'], inf_df['close'], length=14)
        inf_df['atr_inf'] = inf_df['atr_inf'].bfill().ffill().fillna(0.0001) # Numeric

        inf_df[f'ema_{ema_len}_inf'] = pta.ema(inf_df['close'], length=ema_len)

        # EMA Bias
        _ema_bias_bull_series = inf_df['close'] > inf_df[f'ema_{ema_len}_inf']
        inf_df[f'{tf_label}_ema_bias_bull'] = pd.Series(np.where(pd.isna(_ema_bias_bull_series), True, _ema_bias_bull_series), index=_ema_bias_bull_series.index).astype(bool)

        _ema_bias_bear_series = inf_df['close'] < inf_df[f'ema_{ema_len}_inf']
        inf_df[f'{tf_label}_ema_bias_bear'] = pd.Series(np.where(pd.isna(_ema_bias_bear_series), True, _ema_bias_bear_series), index=_ema_bias_bear_series.index).astype(bool)

        # Structure Bias
        structure_df_inf = self.calculate_structure(inf_df, structure_lookback, inf_df['atr_inf'], displacement_factor)
        inf_df[f'{tf_label}_bos_bullish'] = structure_df_inf['bos_bullish']
        inf_df[f'{tf_label}_choch_bullish'] = structure_df_inf['choch_bullish']
        inf_df[f'{tf_label}_bos_bearish'] = structure_df_inf['bos_bearish']
        inf_df[f'{tf_label}_choch_bearish'] = structure_df_inf['choch_bearish']

        _struct_bias_bull_series = inf_df[f'{tf_label}_bos_bullish'] | inf_df[f'{tf_label}_choch_bullish']
        inf_df[f'{tf_label}_struct_bias_bull'] = pd.Series(np.where(pd.isna(_struct_bias_bull_series), False, _struct_bias_bull_series), index=_struct_bias_bull_series.index).astype(bool)

        _struct_bias_bear_series = inf_df[f'{tf_label}_bos_bearish'] | inf_df[f'{tf_label}_choch_bearish']
        inf_df[f'{tf_label}_struct_bias_bear'] = pd.Series(np.where(pd.isna(_struct_bias_bear_series), False, _struct_bias_bear_series), index=_struct_bias_bear_series.index).astype(bool)

        # PD Array Bias
        pd_array_df_inf = self.calculate_pd_array(inf_df, pd_array_lookback)
        _is_discount_series = pd_array_df_inf['is_discount']
        inf_df[f'{tf_label}_is_discount'] = pd.Series(np.where(pd.isna(_is_discount_series), False, _is_discount_series), index=_is_discount_series.index).astype(bool)

        _is_premium_series = pd_array_df_inf['is_premium']
        inf_df[f'{tf_label}_is_premium'] = pd.Series(np.where(pd.isna(_is_premium_series), False, _is_premium_series), index=_is_premium_series.index).astype(bool)

        columns_to_return = ['date',
                             f'{tf_label}_ema_bias_bull', f'{tf_label}_ema_bias_bear',
                             f'{tf_label}_struct_bias_bull', f'{tf_label}_struct_bias_bear',
                             f'{tf_label}_is_discount', f'{tf_label}_is_premium']
        return inf_df[columns_to_return]


    # --- Main Indicator Population ---
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        pair = metadata['pair']

        # --- Fetch and Populate Informative Timeframes ---
        mid_tf_value = self.inf_tf_mid.value
        inf_mid_df = self.dp.get_pair_dataframe(pair, mid_tf_value)
        if not inf_mid_df.empty:
            mid_tf_indicators = self._populate_indicators_for_tf(inf_mid_df.copy(), 'mid')
            dataframe = merge_informative_pair(dataframe, mid_tf_indicators, self.timeframe, mid_tf_value, ffill=True)
        else:
            for col_suffix in ['ema_bias_bull', 'ema_bias_bear', 'struct_bias_bull', 'struct_bias_bear', 'is_discount', 'is_premium']:
                dataframe[f'mid_{col_suffix}_{mid_tf_value}'] = False


        high_tf_value = self.inf_tf_high.value
        tf_to_minutes = lambda tf_str: int(tf_str[:-1]) * ({'m': 1, 'h': 60, 'd': 1440}[tf_str[-1]])
        if tf_to_minutes(mid_tf_value) >= tf_to_minutes(high_tf_value):
            pass

        inf_high_df = self.dp.get_pair_dataframe(pair, high_tf_value)
        if not inf_high_df.empty:
            high_tf_indicators = self._populate_indicators_for_tf(inf_high_df.copy(), 'high')
            dataframe = merge_informative_pair(dataframe, high_tf_indicators, self.timeframe, high_tf_value, ffill=True)
        else:
            for col_suffix in ['ema_bias_bull', 'ema_bias_bear', 'struct_bias_bull', 'struct_bias_bear', 'is_discount', 'is_premium']:
                dataframe[f'high_{col_suffix}_{high_tf_value}'] = False


        inf_daily_df = self.dp.get_pair_dataframe(pair, self.inf_tf_daily)
        if not inf_daily_df.empty:
            daily_indicators = pd.DataFrame(index=inf_daily_df.index)
            daily_indicators['date'] = inf_daily_df['date']
            daily_indicators['pdh'] = inf_daily_df['high'].shift(1)
            daily_indicators['pdl'] = inf_daily_df['low'].shift(1)
            dataframe = merge_informative_pair(dataframe, daily_indicators[['date', 'pdh', 'pdl']],
                                               self.timeframe, self.inf_tf_daily, ffill=True)
        else:
            dataframe[f'pdh_{self.inf_tf_daily}'] = np.nan
            dataframe[f'pdl_{self.inf_tf_daily}'] = np.nan


        # --- Parameters for Execution Timeframe ---
        sw_lookback = self.structure_lookback.value
        structure_displacement_atr_factor = self.structure_displacement_atr_factor.value
        fvg_min_size_atr_factor = self.fvg_min_size_atr_factor.value
        fvg_check_nearness_factor = self.fvg_check_nearness_factor.value
        fvg_mitigation_check_candles = self.fvg_mitigation_check_candles.value
        ob_find_displacement_atr = self.ob_find_displacement_atr.value
        ob_definition_mode = self.ob_definition_mode.value
        ob_mitigation_check_candles_val = self.ob_mitigation_check_candles.value
        session_hours_lookback = self.session_hours_lookback.value
        liq_sweep_atr_factor = self.liq_sweep_atr_factor.value
        pd_array_lookback = self.pd_array_lookback.value
        pd_zone_entry = self.pd_zone_entry.value

        dataframe['atr'] = pta.atr(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        dataframe['atr'] = dataframe['atr'].bfill().ffill().fillna(0.0001) # Numeric

        dataframe['time_utc'] = dataframe['date'].dt.time
        dataframe['hour_utc'] = dataframe['date'].dt.hour
        dataframe['day_of_week'] = dataframe['date'].dt.dayofweek

        dataframe['is_london_kz'] = (dataframe['time_utc'] >= self.LONDON_KZ_START) & (dataframe['time_utc'] < self.LONDON_KZ_END)
        dataframe['is_ny_kz'] = (dataframe['time_utc'] >= self.NY_KZ_START) & (dataframe['time_utc'] < self.NY_KZ_END)
        dataframe['is_london_close_kz'] = (dataframe['time_utc'] >= self.LONDON_CLOSE_KZ_START) & (dataframe['time_utc'] < self.LONDON_CLOSE_KZ_END)
        dataframe['is_silver_bullet_time'] = (dataframe['time_utc'] >= self.SILVER_BULLET_START) & (dataframe['time_utc'] < self.SILVER_BULLET_END)
        dataframe['is_active_kz'] = dataframe['is_london_kz'] | dataframe['is_ny_kz'] | dataframe['is_london_close_kz']

        valid_atr = dataframe['atr'].fillna(0.0001) # Numeric
        structure_df = self.calculate_structure(dataframe, sw_lookback, valid_atr, structure_displacement_atr_factor)
        dataframe = pd.concat([dataframe, structure_df], axis=1)

        fvg_min_size = dataframe['atr'] * fvg_min_size_atr_factor
        dataframe['fvg_bull_high'] = dataframe['high'].shift(2)
        dataframe['fvg_bull_low'] = dataframe['low'].shift(0)
        dataframe['is_fvg_bull'] = (dataframe['fvg_bull_low'] > dataframe['fvg_bull_high']) & \
                                   ((dataframe['fvg_bull_low'] - dataframe['fvg_bull_high']) > fvg_min_size)
        dataframe.loc[~dataframe['is_fvg_bull'], ['fvg_bull_high', 'fvg_bull_low']] = np.nan
        dataframe['fvg_bull_ce'] = (dataframe['fvg_bull_high'] + dataframe['fvg_bull_low']) / 2
        dataframe['last_fvg_bull_high'] = dataframe['fvg_bull_high'].ffill() # Numeric
        dataframe['last_fvg_bull_low'] = dataframe['fvg_bull_low'].ffill()   # Numeric
        dataframe['last_fvg_bull_ce'] = dataframe['fvg_bull_ce'].ffill()     # Numeric
        dataframe['fvg_bull_mitigated_recent'] = dataframe['last_fvg_bull_low'].notna() & \
                                                 (dataframe['low'].rolling(fvg_mitigation_check_candles, min_periods=1).min() <= dataframe['last_fvg_bull_low'].shift(1))

        dataframe['fvg_bear_low'] = dataframe['low'].shift(2)
        dataframe['fvg_bear_high'] = dataframe['high'].shift(0)
        dataframe['is_fvg_bear'] = (dataframe['fvg_bear_high'] < dataframe['fvg_bear_low']) & \
                                   ((dataframe['fvg_bear_low'] - dataframe['fvg_bear_high']) > fvg_min_size)
        dataframe.loc[~dataframe['is_fvg_bear'], ['fvg_bear_low', 'fvg_bear_high']] = np.nan
        dataframe['fvg_bear_ce'] = (dataframe['fvg_bear_low'] + dataframe['fvg_bear_high']) / 2
        dataframe['last_fvg_bear_low'] = dataframe['fvg_bear_low'].ffill()   # Numeric
        dataframe['last_fvg_bear_high'] = dataframe['fvg_bear_high'].ffill() # Numeric
        dataframe['last_fvg_bear_ce'] = dataframe['fvg_bear_ce'].ffill()     # Numeric
        dataframe['fvg_bear_mitigated_recent'] = dataframe['last_fvg_bear_high'].notna() & \
                                                 (dataframe['high'].rolling(fvg_mitigation_check_candles, min_periods=1).max() >= dataframe['last_fvg_bear_high'].shift(1))

        near_factor = fvg_check_nearness_factor
        dataframe['price_near_fvg_bull'] = dataframe['last_fvg_bull_low'].notna() & dataframe['last_fvg_bull_high'].notna() & \
                                           (dataframe['low'] <= dataframe['last_fvg_bull_low'] * (1 + near_factor)) & \
                                           (dataframe['high'] >= dataframe['last_fvg_bull_high'] * (1 - near_factor))
        dataframe['price_near_fvg_bear'] = dataframe['last_fvg_bear_high'].notna() & dataframe['last_fvg_bear_low'].notna() & \
                                           (dataframe['high'] >= dataframe['last_fvg_bear_high'] * (1 - near_factor)) & \
                                           (dataframe['low'] <= dataframe['last_fvg_bear_low'] * (1 + near_factor))


        ob_displacement_threshold = dataframe['atr'] * ob_find_displacement_atr
        move_up = dataframe['high'] > dataframe['high'].shift(1) + ob_displacement_threshold
        is_down_candle = dataframe['close'] < dataframe['open']
        dataframe['is_ob_bull'] = is_down_candle.shift(1) & move_up
        dataframe['ob_bull_low'] = np.where(dataframe['is_ob_bull'], dataframe['low'].shift(1), np.nan)
        dataframe['ob_bull_high'] = np.where(dataframe['is_ob_bull'],
                                             dataframe['high'].shift(1) if ob_definition_mode == 'wick' else dataframe['open'].shift(1),
                                             np.nan)
        dataframe['last_ob_bull_low'] = dataframe['ob_bull_low'].ffill()   # Numeric
        dataframe['last_ob_bull_high'] = dataframe['ob_bull_high'].ffill() # Numeric

        move_down = dataframe['low'] < dataframe['low'].shift(1) - ob_displacement_threshold
        is_up_candle = dataframe['close'] > dataframe['open']
        dataframe['is_ob_bear'] = is_up_candle.shift(1) & move_down
        dataframe['ob_bear_low'] = np.where(dataframe['is_ob_bear'],
                                            dataframe['low'].shift(1) if ob_definition_mode == 'wick' else dataframe['open'].shift(1),
                                            np.nan)
        dataframe['ob_bear_high'] = np.where(dataframe['is_ob_bear'], dataframe['high'].shift(1), np.nan)
        dataframe['last_ob_bear_low'] = dataframe['ob_bear_low'].ffill()   # Numeric
        dataframe['last_ob_bear_high'] = dataframe['ob_bear_high'].ffill() # Numeric

        mit_candles = ob_mitigation_check_candles_val
        dataframe['ob_bull_mitigated_recent'] = dataframe['last_ob_bull_high'].notna() & \
                                                (dataframe['low'].rolling(mit_candles, min_periods=1).min() <= dataframe['last_ob_bull_high'].shift(1))
        dataframe['ob_bear_mitigated_recent'] = dataframe['last_ob_bear_low'].notna() & \
                                                (dataframe['high'].rolling(mit_candles, min_periods=1).max() >= dataframe['last_ob_bear_low'].shift(1))

        try:
            tf_val = str(self.timeframe)
            tf_minutes = int(tf_val[:-1]) if tf_val[-1] == 'm' else int(tf_val[:-1]) * 60
            session_candles = int(session_hours_lookback * (60 / tf_minutes)) if tf_minutes > 0 else session_hours_lookback * 12
            session_candles = max(1, session_candles)
        except ValueError:
            session_candles = 12 * 6

        dataframe['session_high'] = dataframe['high'].rolling(session_candles, min_periods=max(1,session_candles//2)).max().shift(1)
        dataframe['session_low'] = dataframe['low'].rolling(session_candles, min_periods=max(1,session_candles//2)).min().shift(1)

        dataframe['pdh'] = dataframe.get(f'pdh_{self.inf_tf_daily}')
        dataframe['pdl'] = dataframe.get(f'pdl_{self.inf_tf_daily}')


        sweep_dist = dataframe['atr'] * liq_sweep_atr_factor
        dataframe['sweep_session_low'] = False
        dataframe['sweep_pdl'] = False
        dataframe['sweep_low'] = False
        dataframe['sweep_session_high'] = False
        dataframe['sweep_pdh'] = False
        dataframe['sweep_high'] = False

        if 'session_low' in dataframe.columns and dataframe['session_low'].notna().any():
            dataframe['sweep_session_low'] = (dataframe['low'] < (dataframe['session_low'] - sweep_dist)) & \
                                             (dataframe['close'] > dataframe['session_low'])
        if 'session_high' in dataframe.columns and dataframe['session_high'].notna().any():
            dataframe['sweep_session_high'] = (dataframe['high'] > (dataframe['session_high'] + sweep_dist)) & \
                                              (dataframe['close'] < dataframe['session_high'])
        if 'pdl' in dataframe.columns and dataframe['pdl'].notna().any():
            dataframe['sweep_pdl'] = (dataframe['low'] < (dataframe['pdl'] - sweep_dist)) & (dataframe['close'] > dataframe['pdl'])
        if 'pdh' in dataframe.columns and dataframe['pdh'].notna().any():
            dataframe['sweep_pdh'] = (dataframe['high'] > (dataframe['pdh'] + sweep_dist)) & (dataframe['close'] < dataframe['pdh'])

        dataframe['sweep_low'] = dataframe['sweep_session_low'] | dataframe['sweep_pdl']
        dataframe['sweep_high'] = dataframe['sweep_session_high'] | dataframe['sweep_pdh']

        pd_array_df = self.calculate_pd_array(dataframe, pd_array_lookback)
        dataframe = pd.concat([dataframe, pd_array_df], axis=1)
        if pd_zone_entry == 'discount':
            dataframe['can_buy_zone'] = dataframe['is_discount']
            dataframe['can_sell_zone'] = False
        elif pd_zone_entry == 'premium':
            dataframe['can_buy_zone'] = False
            dataframe['can_sell_zone'] = dataframe['is_premium']
        else:
            dataframe['can_buy_zone'] = True
            dataframe['can_sell_zone'] = True

        htf_bias_bull = pd.Series(True, index=dataframe.index)
        htf_bias_bear = pd.Series(True, index=dataframe.index)

        high_tf_actual_value = self.inf_tf_high.value
        ema_bull_htf = dataframe.get(f'high_ema_bias_bull_{high_tf_actual_value}', pd.Series(True, index=dataframe.index))
        ema_bear_htf = dataframe.get(f'high_ema_bias_bear_{high_tf_actual_value}', pd.Series(True, index=dataframe.index))
        struct_bull_htf = dataframe.get(f'high_struct_bias_bull_{high_tf_actual_value}', pd.Series(True, index=dataframe.index))
        struct_bear_htf = dataframe.get(f'high_struct_bias_bear_{high_tf_actual_value}', pd.Series(True, index=dataframe.index))


        htf_mode = self.htf_bias_mode.value
        if htf_mode == 'EMA':
            htf_bias_bull = ema_bull_htf
            htf_bias_bear = ema_bear_htf
        elif htf_mode == 'Structure':
            htf_bias_bull = struct_bull_htf
            htf_bias_bear = struct_bear_htf
        elif htf_mode == 'Both':
            htf_bias_bull = ema_bull_htf & struct_bull_htf
            htf_bias_bear = ema_bear_htf & struct_bear_htf

        _htf_bias_bull_final_series = htf_bias_bull # This is already a boolean series from above logic
        dataframe['htf_bias_bull_final'] = pd.Series(np.where(pd.isna(_htf_bias_bull_final_series), True, _htf_bias_bull_final_series), index=_htf_bias_bull_final_series.index).astype(bool)

        _htf_bias_bear_final_series = htf_bias_bear # This is already a boolean series
        dataframe['htf_bias_bear_final'] = pd.Series(np.where(pd.isna(_htf_bias_bear_final_series), True, _htf_bias_bear_final_series), index=_htf_bias_bear_final_series.index).astype(bool)


        dataframe['enter_long_signal'] = False
        dataframe['enter_short_signal'] = False
        dataframe['exit_long_signal'] = False
        dataframe['exit_short_signal'] = False

        return dataframe

    # --- Entry Logic ---
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if not self.use_entry_signal:
            dataframe['enter_long'] = 0
            dataframe['enter_short'] = 0
            return dataframe

        def safe_get(df, col_name, default_val_false=False, default_val_true=True, default_val_nan=np.nan):
            if col_name in df.columns:
                return df[col_name]
            if isinstance(default_val_false, bool):
                 return pd.Series(default_val_false, index=df.index)
            return pd.Series(default_val_nan, index=df.index)


        htf_filter_long = True if not self.use_htf_bias_filter.value else safe_get(dataframe, 'htf_bias_bull_final', default_val_false=True)
        htf_filter_short = True if not self.use_htf_bias_filter.value else safe_get(dataframe, 'htf_bias_bear_final', default_val_false=True)

        poi_filter_long_ob = True if not self.prioritize_unmitigated_poi.value else ~safe_get(dataframe, 'ob_bull_mitigated_recent', default_val_false=False)
        poi_filter_short_ob = True if not self.prioritize_unmitigated_poi.value else ~safe_get(dataframe, 'ob_bear_mitigated_recent', default_val_false=False)
        poi_filter_long_fvg = True if not self.prioritize_unmitigated_poi.value else ~safe_get(dataframe, 'fvg_bull_mitigated_recent', default_val_false=False)
        poi_filter_short_fvg = True if not self.prioritize_unmitigated_poi.value else ~safe_get(dataframe, 'fvg_bear_mitigated_recent', default_val_false=False)


        enter_long_ob = (
            safe_get(dataframe, 'is_active_kz') &
            safe_get(dataframe, 'can_buy_zone', default_val_false=True) &
            htf_filter_long &
            poi_filter_long_ob &
            (safe_get(dataframe, 'choch_bullish').rolling(3, min_periods=1).sum() > 0) &
            safe_get(dataframe, 'ob_bull_mitigated_recent')
        )
        dataframe.loc[enter_long_ob, 'enter_long_signal'] = True

        enter_long_fvg = (
            safe_get(dataframe, 'is_active_kz') &
            safe_get(dataframe, 'can_buy_zone', default_val_false=True) &
            htf_filter_long &
            poi_filter_long_fvg &
            (safe_get(dataframe, 'bos_bullish').rolling(5, min_periods=1).sum() > 0) &
            safe_get(dataframe, 'price_near_fvg_bull') &
            safe_get(dataframe, 'last_fvg_bull_low', default_val_nan=np.nan).notna().shift(1, fill_value=False)
        )
        dataframe.loc[enter_long_fvg, 'enter_long_signal'] = True

        enter_long_sweep = (
            safe_get(dataframe, 'is_active_kz') &
            htf_filter_long &
            safe_get(dataframe, 'sweep_low') &
            safe_get(dataframe, 'choch_bullish')
        )
        dataframe.loc[enter_long_sweep, 'enter_long_signal'] = True

        if self.enable_silver_bullet.value:
            sb_liq_lookback = self.silver_bullet_liq_lookback.value
            if 'low' in dataframe.columns:
                recent_low_for_sb = dataframe['low'].rolling(max(1,sb_liq_lookback), min_periods=1).min().shift(1)
                sweep_low_for_sb = recent_low_for_sb.notna() & \
                                   ((dataframe['low'] < recent_low_for_sb) & (dataframe['close'] > recent_low_for_sb))
                sweep_low_for_sb = sweep_low_for_sb.rolling(3, min_periods=1).sum() > 0
            else:
                sweep_low_for_sb = pd.Series(False, index=dataframe.index)


            enter_long_sb = (
                safe_get(dataframe, 'is_silver_bullet_time') &
                htf_filter_long &
                sweep_low_for_sb &
                safe_get(dataframe, 'is_fvg_bull') &
                poi_filter_long_fvg &
                safe_get(dataframe, 'price_near_fvg_bull')
            )
            dataframe.loc[enter_long_sb, 'enter_long_signal'] = True

        enter_short_ob = (
            safe_get(dataframe, 'is_active_kz') &
            safe_get(dataframe, 'can_sell_zone', default_val_false=True) &
            htf_filter_short &
            poi_filter_short_ob &
            (safe_get(dataframe, 'choch_bearish').rolling(3, min_periods=1).sum() > 0) &
            safe_get(dataframe, 'ob_bear_mitigated_recent')
        )
        dataframe.loc[enter_short_ob, 'enter_short_signal'] = True

        enter_short_fvg = (
            safe_get(dataframe, 'is_active_kz') &
            safe_get(dataframe, 'can_sell_zone', default_val_false=True) &
            htf_filter_short &
            poi_filter_short_fvg &
            (safe_get(dataframe, 'bos_bearish').rolling(5, min_periods=1).sum() > 0) &
            safe_get(dataframe, 'price_near_fvg_bear') &
            safe_get(dataframe, 'last_fvg_bear_high', default_val_nan=np.nan).notna().shift(1, fill_value=False)
        )
        dataframe.loc[enter_short_fvg, 'enter_short_signal'] = True

        enter_short_sweep = (
            safe_get(dataframe, 'is_active_kz') &
            htf_filter_short &
            safe_get(dataframe, 'sweep_high') &
            safe_get(dataframe, 'choch_bearish')
        )
        dataframe.loc[enter_short_sweep, 'enter_short_signal'] = True

        if self.enable_silver_bullet.value:
            sb_liq_lookback = self.silver_bullet_liq_lookback.value
            if 'high' in dataframe.columns:
                recent_high_for_sb = dataframe['high'].rolling(max(1,sb_liq_lookback), min_periods=1).max().shift(1)
                sweep_high_for_sb = recent_high_for_sb.notna() & \
                                    ((dataframe['high'] > recent_high_for_sb) & (dataframe['close'] < recent_high_for_sb))
                sweep_high_for_sb = sweep_high_for_sb.rolling(3, min_periods=1).sum() > 0
            else:
                sweep_high_for_sb = pd.Series(False, index=dataframe.index)


            enter_short_sb = (
                safe_get(dataframe, 'is_silver_bullet_time') &
                htf_filter_short &
                sweep_high_for_sb &
                safe_get(dataframe, 'is_fvg_bear') &
                poi_filter_short_fvg &
                safe_get(dataframe, 'price_near_fvg_bear')
            )
            dataframe.loc[enter_short_sb, 'enter_short_signal'] = True

        # --- Final Assignments ---
        # Ensure signals are boolean before converting to int
        _long_sig_series = dataframe.get('enter_long_signal', pd.Series(False, index=dataframe.index))
        dataframe['enter_long_signal'] = pd.Series(
            np.where(pd.isna(_long_sig_series), False, _long_sig_series),
            index=_long_sig_series.index
        ).astype(bool)

        _short_sig_series = dataframe.get('enter_short_signal', pd.Series(False, index=dataframe.index))
        dataframe['enter_short_signal'] = pd.Series(
            np.where(pd.isna(_short_sig_series), False, _short_sig_series),
            index=_short_sig_series.index
        ).astype(bool)


        simultaneous_mask = dataframe['enter_long_signal'] & dataframe['enter_short_signal']
        dataframe.loc[simultaneous_mask, 'enter_long_signal'] = False
        dataframe.loc[simultaneous_mask, 'enter_short_signal'] = False


        dataframe['enter_long'] = dataframe['enter_long_signal'].astype('int')
        dataframe['enter_short'] = dataframe['enter_short_signal'].astype('int')

        return dataframe

    # --- Exit Logic ---
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if not self.use_exit_signal:
            dataframe['exit_long'] = 0
            dataframe['exit_short'] = 0
            return dataframe

        exit_long_signal = pd.Series(False, index=dataframe.index)
        exit_short_signal = pd.Series(False, index=dataframe.index)

        if self.exit_on_opposing_structure.value:
            choch_bearish = dataframe.get('choch_bearish', pd.Series(False, index=dataframe.index))
            bos_bearish = dataframe.get('bos_bearish', pd.Series(False, index=dataframe.index))
            choch_bullish = dataframe.get('choch_bullish', pd.Series(False, index=dataframe.index))
            bos_bullish = dataframe.get('bos_bullish', pd.Series(False, index=dataframe.index))

            exit_long_signal = exit_long_signal | choch_bearish | bos_bearish
            exit_short_signal = exit_short_signal | choch_bullish | bos_bullish

        if self.exit_use_custom_tp.value and self.exit_tp_target_liq.value != 'none':
            tp_target = self.exit_tp_target_liq.value
            valid_atr = dataframe.get('atr', pd.Series(0.0001, index=dataframe.index)).fillna(0.0001)
            tp_near_dist = valid_atr * self.exit_tp_nearness_factor.value

            target_session_high_sig = pd.Series(False, index=dataframe.index)
            target_pdh_sig = pd.Series(False, index=dataframe.index)
            target_session_low_sig = pd.Series(False, index=dataframe.index)
            target_pdl_sig = pd.Series(False, index=dataframe.index)

            session_high = dataframe.get('session_high', pd.Series(np.nan, index=dataframe.index))
            pdh = dataframe.get(f'pdh_{self.inf_tf_daily}', pd.Series(np.nan, index=dataframe.index))
            session_low = dataframe.get('session_low', pd.Series(np.nan, index=dataframe.index))
            pdl = dataframe.get(f'pdl_{self.inf_tf_daily}', pd.Series(np.nan, index=dataframe.index))

            if tp_target in ['session', 'both'] and session_high.notna().any():
                 target_session_high_sig = dataframe['high'] >= (session_high - tp_near_dist)
            if tp_target in ['pdlh', 'both'] and pdh.notna().any():
                 target_pdh_sig = dataframe['high'] >= (pdh - tp_near_dist)
            exit_long_signal = exit_long_signal | target_session_high_sig | target_pdh_sig

            if tp_target in ['session', 'both'] and session_low.notna().any():
                 target_session_low_sig = dataframe['low'] <= (session_low + tp_near_dist)
            if tp_target in ['pdlh', 'both'] and pdl.notna().any():
                 target_pdl_sig = dataframe['low'] <= (pdl + tp_near_dist)
            exit_short_signal = exit_short_signal | target_session_low_sig | target_pdl_sig

        dataframe['exit_long'] = pd.Series(
            np.where(pd.isna(exit_long_signal), False, exit_long_signal),
            index=exit_long_signal.index
        ).astype(bool).astype(int)

        dataframe['exit_short'] = pd.Series(
            np.where(pd.isna(exit_short_signal), False, exit_short_signal),
            index=exit_short_signal.index
        ).astype(bool).astype(int)

        return dataframe

    # --- Custom Stoploss ---
    def custom_stoploss(self, pair: str, trade: 'Trade', current_time: datetime,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        if not self.use_custom_stoploss:
            return -1

        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return -1

        try:
            if dataframe.index.tz is not None and current_time.tzinfo is None:
                current_time_utc = current_time.replace(tzinfo=datetime.timezone.utc)
            else:
                current_time_utc = current_time

            current_candle_idx_loc_arr = dataframe.index.get_indexer([current_time_utc], method='pad')
            if not current_candle_idx_loc_arr.size or current_candle_idx_loc_arr[0] == -1:
                 return -1
            current_candle_idx_loc = current_candle_idx_loc_arr[0]
            candle = dataframe.iloc[current_candle_idx_loc]

        except Exception as e:
            return -1

        try:
            entry_time_utc = trade.open_date_utc
            entry_candle_idx_loc_arr = dataframe.index.get_indexer([entry_time_utc], method='pad')
            if not entry_candle_idx_loc_arr.size or entry_candle_idx_loc_arr[0] == -1:
                entry_candle_idx_loc_arr = dataframe.index.get_indexer([entry_time_utc], method='ffill')
                if not entry_candle_idx_loc_arr.size or entry_candle_idx_loc_arr[0] == -1:
                    return -1
            entry_candle_idx_loc = entry_candle_idx_loc_arr[0]
            entry_candle = dataframe.iloc[entry_candle_idx_loc]
        except Exception as e:
            return -1

        entry_atr = entry_candle.get('atr', candle.get('atr', 0.0001))
        if pd.isna(entry_atr) or entry_atr == 0: entry_atr = 0.0001 * current_rate

        atr_buffer = entry_atr * self.sl_buffer_atr_factor.value
        if pd.isna(atr_buffer): atr_buffer = current_rate * 0.005

        sl_price = 0
        if trade.is_short:
            structure_high = entry_candle.get('last_swh_price', entry_candle.get('high', current_rate + atr_buffer))
            if pd.isna(structure_high): structure_high = current_rate + atr_buffer
            sl_price = structure_high + atr_buffer
        else:
            structure_low = entry_candle.get('last_swl_price', entry_candle.get('low', current_rate - atr_buffer))
            if pd.isna(structure_low): structure_low = current_rate - atr_buffer
            sl_price = structure_low - atr_buffer

        if pd.isna(sl_price) or sl_price <= 0 or current_rate <= 0:
            return -1

        min_sl_distance = atr_buffer * 0.5
        if trade.is_short:
            if sl_price < current_rate + min_sl_distance :
                sl_price = current_rate + min_sl_distance
            stoploss_pct = (sl_price / current_rate) - 1.0
        else:
            if sl_price > current_rate - min_sl_distance:
                sl_price = current_rate - min_sl_distance
            stoploss_pct = 1.0 - (sl_price / current_rate)

        if sl_price <=0:
            return -1

        return -abs(stoploss_pct) if stoploss_pct > 0 else -0.99

