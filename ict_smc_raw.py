# --- Imports ---
import numpy as np
import pandas as pd
import pandas_ta as pta
from pandas import DataFrame, Series
from datetime import datetime, time, timedelta
import logging

# Freqtrade specific imports
from freqtrade.strategy import (IStrategy, CategoricalParameter, DecimalParameter,
                                IntParameter, RealParameter, merge_informative_pair, informative) # Added informative decorator
from freqtrade.persistence import Trade
from freqtrade.exchange import timeframe_to_prev_date

# --- Logging ---
# Optional: Configure logging
# logger = logging.getLogger(__name__)
# logger.setLevel(logging.INFO)

# --- Strategy Class ---
class UltimateSMCStrategyUTCInformativeRaw(IStrategy):
    """
    ICT/SMC Strategy for Freqtrade using fixed UTC Kill Zones and @informative decorator.
    (Based on the original ict_smc.py.txt structure)
    Focuses on: MTFA, Liquidity Grabs, OBs, FVGs, Market Structure, Kill Zones
    Hyperoptable parameters for tuning core SMC concepts.
    Assumes Freqtrade server runs in UTC.

    Author: Gemini AI (Conceptual Implementation & Updates)
    Version: 0.5 - Implemented @informative decorator
    """

    # --- Strategy Configuration ---
    INTERFACE_VERSION = 3

    # --- Base Strategy Settings ---
    process_only_new_candles = True
    use_entry_signal = True
    use_exit_signal = True
    use_custom_stoploss = True

    # --- ROI Configuration ---
    minimal_roi = {"0": 100.0}

    # --- Stoploss Configuration ---
    stoploss = -0.10

    # --- Timeframe Configuration ---
    # Execution Timeframe (Hyperoptable)
    timeframe_options = ['1m', '3m', '5m', '15m']
    timeframe = CategoricalParameter(timeframe_options, default='5m', space='buy', optimize=True, load=True).value # Assign evaluated value

    # Informative Timeframes (Fixed for decorator usage)
    # inf_tf_mid = '1h' # Not explicitly used for indicators in this version, but kept for reference
    inf_tf_high = '4h' # Fixed high-term informative timeframe for EMA bias
    inf_tf_daily = '1d' # Fixed daily informative timeframe for PDH/PDL

    # --- Data Configuration ---
    startup_candle_count: int = 200 # Ensure enough data for longest lookback + HTF

    # --- Kill Zone Definitions (Fixed UTC) ---
    LONDON_KZ_START = time(6, 0)
    LONDON_KZ_END = time(9, 0)
    NY_KZ_START = time(11, 0)
    NY_KZ_END = time(14, 0)
    LONDON_CLOSE_KZ_START = time(14, 0)
    LONDON_CLOSE_KZ_END = time(16, 0)
    SILVER_BULLET_START = time(14, 0)
    SILVER_BULLET_END = time(15, 0)

    # --- Strategy Hyperoptable Parameters ---

    # NOTE: Informative timeframes (inf_tf_mid, inf_tf_high) are removed from hyperopt
    #       as they are fixed for the @informative decorators.

    # General Toggles & Filters
    use_htf_bias_filter = CategoricalParameter([True, False], default=True, space='buy', optimize=True, load=True)
    htf_ema_len = IntParameter(20, 100, default=50, space='buy', optimize=True, load=True)

    # Trailing Stop Hyperopt
    trailing_stop_enabled = CategoricalParameter([True, False], default=False, space='sell', optimize=True, load=True)
    trailing_stop_positive_opt = DecimalParameter(0.005, 0.05, default=0.01, decimals=3, space='sell', optimize=True, load=True)
    trailing_stop_positive_offset_opt = DecimalParameter(0.01, 0.1, default=0.03, decimals=3, space='sell', optimize=True, load=True)
    trailing_only_offset_is_reached_opt = CategoricalParameter([True, False], default=True, space='sell', optimize=True, load=True)

    # --- Market Structure (BOS/CHoCH) ---
    structure_lookback = IntParameter(5, 30, default=10, space='buy', optimize=True, load=True)
    structure_displacement_atr_factor = DecimalParameter(1.0, 3.0, default=1.5, space='buy', optimize=True, load=True)

    # --- Liquidity ---
    liq_sweep_atr_factor = DecimalParameter(0.1, 1.0, default=0.3, space='buy', optimize=True, load=True)
    session_hours_lookback = IntParameter(3, 12, default=6, space='buy', optimize=True, load=True)

    # --- Order Block (OB) ---
    ob_definition_mode = CategoricalParameter(['wick', 'body'], default='wick', space='buy', optimize=True, load=True)
    ob_mitigation_check_candles = IntParameter(1, 10, default=3, space='buy', optimize=True, load=True)
    ob_find_displacement_atr = DecimalParameter(1.0, 3.0, default=1.2, space='buy', optimize=True, load=True)

    # --- Fair Value Gap (FVG) ---
    fvg_check_nearness_factor = DecimalParameter(0.0, 0.5, default=0.1, space='buy', optimize=True, load=True)
    fvg_min_size_atr_factor = DecimalParameter(0.1, 1.5, default=0.5, space='buy', optimize=True, load=True)

    # --- PD Array (Premium/Discount) ---
    pd_array_lookback = IntParameter(20, 200, default=60, space='buy', optimize=True, load=True)
    pd_zone_entry = CategoricalParameter(['discount', 'premium', 'both'], default='both', space='buy', optimize=True, load=True)

    # --- Specific Setups ---
    enable_silver_bullet = CategoricalParameter([True, False], default=True, space='buy', optimize=True, load=True)
    silver_bullet_liq_lookback = IntParameter(3, 24, default=10, space='buy', optimize=True, load=True)

    # --- Exits ---
    exit_on_opposing_structure = CategoricalParameter([True, False], default=True, space='sell', optimize=True, load=True)

    # --- Custom Stoploss ---
    sl_buffer_atr_factor = DecimalParameter(0.1, 1.5, default=0.5, space='buy', optimize=True, load=True)

    # --- Method Definitions ---

    # Override trailing stop settings with optimized values
    trailing_stop = trailing_stop_enabled.value
    trailing_stop_positive = trailing_stop_positive_opt.value
    trailing_stop_positive_offset = trailing_stop_positive_offset_opt.value
    trailing_only_offset_is_reached = trailing_only_offset_is_reached_opt.value

    # --- Informative Indicator Calculations ---

    @informative(inf_tf_high) # Use the fixed '4h' timeframe
    def populate_indicators_4h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Calculate indicators on the 4h timeframe."""
        # -- Make parameters accessible --
        htf_ema_len = self.htf_ema_len.value

        # Calculate HTF EMA Bias
        dataframe[f'ema_{htf_ema_len}'] = pta.ema(dataframe['close'], length=htf_ema_len)
        dataframe['htf_bias_bull'] = dataframe['close'] > dataframe[f'ema_{htf_ema_len}']
        dataframe['htf_bias_bear'] = dataframe['close'] < dataframe[f'ema_{htf_ema_len}']
        # Handle potential NaNs at the beginning of EMA calculation using fillna
        dataframe['htf_bias_bull'] = dataframe['htf_bias_bull'].fillna(True)
        dataframe['htf_bias_bear'] = dataframe['htf_bias_bear'].fillna(True)

        # Select only the columns needed for merging (Freqtrade handles renaming)
        return dataframe[['date', 'htf_bias_bull', 'htf_bias_bear']] # Freqtrade adds _4h suffix

    @informative(inf_tf_daily) # Use the fixed '1d' timeframe
    def populate_indicators_1d(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Calculate Previous Day High/Low."""
        dataframe['pdh'] = dataframe['high'].shift(1)
        dataframe['pdl'] = dataframe['low'].shift(1)
        return dataframe[['date', 'pdh', 'pdl']] # Freqtrade adds _1d suffix

    # --- Main Indicator Population ---
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # --- Inside populate_indicators function ---

        # -- Make parameters accessible --
        sw_lookback = self.structure_lookback.value
        structure_displacement_atr_factor = self.structure_displacement_atr_factor.value
        fvg_min_size_atr_factor = self.fvg_min_size_atr_factor.value
        fvg_check_nearness_factor = self.fvg_check_nearness_factor.value
        ob_find_displacement_atr = self.ob_find_displacement_atr.value
        ob_definition_mode = self.ob_definition_mode.value
        ob_mitigation_check_candles = self.ob_mitigation_check_candles.value
        session_hours_lookback = self.session_hours_lookback.value
        liq_sweep_atr_factor = self.liq_sweep_atr_factor.value
        pd_array_lookback = self.pd_array_lookback.value
        pd_zone_entry = self.pd_zone_entry.value
        # htf_ema_len is used in populate_indicators_4h

        # --- Calculate ATR (for relative sizing) ---
        dataframe['atr'] = pta.atr(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        dataframe['atr'] = dataframe['atr'].bfill().fillna(0.0001) # Handle NaNs

        # --- Time-Based Features (UTC) ---
        dataframe['time_utc'] = dataframe['date'].dt.time
        dataframe['hour_utc'] = dataframe['date'].dt.hour
        dataframe['day_of_week'] = dataframe['date'].dt.dayofweek # Monday=0, Sunday=6

        # Check Kill Zones (using fixed UTC times defined in the class)
        dataframe['is_london_kz'] = (dataframe['time_utc'] >= self.LONDON_KZ_START) & (dataframe['time_utc'] < self.LONDON_KZ_END)
        dataframe['is_ny_kz'] = (dataframe['time_utc'] >= self.NY_KZ_START) & (dataframe['time_utc'] < self.NY_KZ_END)
        dataframe['is_london_close_kz'] = (dataframe['time_utc'] >= self.LONDON_CLOSE_KZ_START) & (dataframe['time_utc'] < self.LONDON_CLOSE_KZ_END)
        dataframe['is_silver_bullet_time'] = (dataframe['time_utc'] >= self.SILVER_BULLET_START) & (dataframe['time_utc'] < self.SILVER_BULLET_END)
        dataframe['is_active_kz'] = dataframe['is_london_kz'] | dataframe['is_ny_kz'] | dataframe['is_london_close_kz']

        # --- Identify Swing Highs/Lows ---
        # Simplified swing logic from the original file
        center_lookback = sw_lookback // 2
        dataframe['pivot_high'] = dataframe['high'].rolling(window=sw_lookback*2+1, center=True, min_periods=1).max()
        dataframe['pivot_low'] = dataframe['low'].rolling(window=sw_lookback*2+1, center=True, min_periods=1).min()
        dataframe['is_swing_high'] = (dataframe['high'] == dataframe['pivot_high'])
        dataframe['is_swing_low'] = (dataframe['low'] == dataframe['pivot_low'])

        # Propagate last swing point prices
        dataframe['last_swh_price'] = np.nan
        dataframe.loc[dataframe['is_swing_high'], 'last_swh_price'] = dataframe['high']
        dataframe['last_swh_price'] = dataframe['last_swh_price'].ffill()

        dataframe['last_swl_price'] = np.nan
        dataframe.loc[dataframe['is_swing_low'], 'last_swl_price'] = dataframe['low']
        dataframe['last_swl_price'] = dataframe['last_swl_price'].ffill()

        # --- Market Structure Shift (BOS / CHoCH - Simplified) ---
        displacement_threshold = dataframe['atr'] * structure_displacement_atr_factor
        # Bullish BOS
        dataframe['bos_bullish'] = (dataframe['close'] > dataframe['last_swh_price'].shift(1)) & \
                                ((dataframe['high'] - dataframe['last_swh_price'].shift(1)) > displacement_threshold)
        # Bearish BOS
        dataframe['bos_bearish'] = (dataframe['close'] < dataframe['last_swl_price'].shift(1)) & \
                                ((dataframe['last_swl_price'].shift(1) - dataframe['low']) > displacement_threshold)
        # CHoCH
        internal_lookback = max(3, sw_lookback // 2)
        dataframe['internal_low'] = dataframe['low'].rolling(internal_lookback, min_periods=1).min()
        dataframe['internal_high'] = dataframe['high'].rolling(internal_lookback, min_periods=1).max()
        dataframe['choch_bullish'] = (dataframe['close'] > dataframe['internal_high'].shift(1)) & \
                                    (dataframe['is_swing_low'].rolling(internal_lookback*2, min_periods=1).sum().shift(1) > 0) & \
                                    (dataframe['bos_bullish'] == False)
        dataframe['choch_bearish'] = (dataframe['close'] < dataframe['internal_low'].shift(1)) & \
                                    (dataframe['is_swing_high'].rolling(internal_lookback*2, min_periods=1).sum().shift(1) > 0) & \
                                    (dataframe['bos_bearish'] == False)

        # --- Fair Value Gaps (FVGs) ---
        fvg_min_size = dataframe['atr'] * fvg_min_size_atr_factor
        # Bullish FVG
        dataframe['fvg_bull_high'] = dataframe['high'].shift(2)
        dataframe['fvg_bull_low'] = dataframe['low'].shift(0)
        dataframe['is_fvg_bull'] = (dataframe['fvg_bull_low'] > dataframe['fvg_bull_high']) & \
                                ((dataframe['fvg_bull_low'] - dataframe['fvg_bull_high']) > fvg_min_size)
        dataframe.loc[~dataframe['is_fvg_bull'], ['fvg_bull_high', 'fvg_bull_low']] = np.nan
        dataframe['fvg_bull_ce'] = (dataframe['fvg_bull_high'] + dataframe['fvg_bull_low']) / 2
        dataframe['last_fvg_bull_high'] = dataframe['fvg_bull_high'].bfill().ffill()
        dataframe['last_fvg_bull_low'] = dataframe['fvg_bull_low'].bfill().ffill()
        dataframe['last_fvg_bull_ce'] = dataframe['fvg_bull_ce'].bfill().ffill()
        # Bearish FVG
        dataframe['fvg_bear_low'] = dataframe['low'].shift(2)
        dataframe['fvg_bear_high'] = dataframe['high'].shift(0)
        dataframe['is_fvg_bear'] = (dataframe['fvg_bear_high'] < dataframe['fvg_bear_low']) & \
                                ((dataframe['fvg_bear_low'] - dataframe['fvg_bear_high']) > fvg_min_size)
        dataframe.loc[~dataframe['is_fvg_bear'], ['fvg_bear_low', 'fvg_bear_high']] = np.nan
        dataframe['fvg_bear_ce'] = (dataframe['fvg_bear_low'] + dataframe['fvg_bear_high']) / 2
        dataframe['last_fvg_bear_low'] = dataframe['fvg_bear_low'].bfill().ffill()
        dataframe['last_fvg_bear_high'] = dataframe['fvg_bear_high'].bfill().ffill()
        dataframe['last_fvg_bear_ce'] = dataframe['fvg_bear_ce'].bfill().ffill()
        # Price near FVG
        near_factor = fvg_check_nearness_factor
        dataframe['price_near_fvg_bull'] = dataframe['last_fvg_bull_low'].notna() & dataframe['last_fvg_bull_high'].notna() & \
                                        (dataframe['low'] <= dataframe['last_fvg_bull_low'] * (1 + near_factor)) & \
                                        (dataframe['high'] >= dataframe['last_fvg_bull_high'] * (1 - near_factor))
        dataframe['price_near_fvg_bear'] = dataframe['last_fvg_bear_high'].notna() & dataframe['last_fvg_bear_low'].notna() & \
                                        (dataframe['high'] >= dataframe['last_fvg_bear_high'] * (1 - near_factor)) & \
                                        (dataframe['low'] <= dataframe['last_fvg_bear_low'] * (1 + near_factor))

        # --- Order Blocks (OBs - Simplified) ---
        ob_displacement_threshold = dataframe['atr'] * ob_find_displacement_atr
        # Bullish OB
        move_up = dataframe['high'] > dataframe['high'].shift(1) + ob_displacement_threshold
        is_down_candle = dataframe['close'] < dataframe['open']
        dataframe['is_ob_bull'] = is_down_candle.shift(1) & move_up
        dataframe['ob_bull_low'] = np.where(dataframe['is_ob_bull'], dataframe['low'].shift(1), np.nan)
        dataframe['ob_bull_high'] = np.where(dataframe['is_ob_bull'],
                                            dataframe['high'].shift(1) if ob_definition_mode == 'wick' else dataframe['open'].shift(1),
                                            np.nan)
        dataframe['last_ob_bull_low'] = dataframe['ob_bull_low'].bfill().ffill()
        dataframe['last_ob_bull_high'] = dataframe['ob_bull_high'].bfill().ffill()
        # Bearish OB
        move_down = dataframe['low'] < dataframe['low'].shift(1) - ob_displacement_threshold
        is_up_candle = dataframe['close'] > dataframe['open']
        dataframe['is_ob_bear'] = is_up_candle.shift(1) & move_down
        dataframe['ob_bear_low'] = np.where(dataframe['is_ob_bear'],
                                            dataframe['low'].shift(1) if ob_definition_mode == 'wick' else dataframe['open'].shift(1),
                                            np.nan)
        dataframe['ob_bear_high'] = np.where(dataframe['is_ob_bear'], dataframe['high'].shift(1), np.nan)
        dataframe['last_ob_bear_low'] = dataframe['ob_bear_low'].bfill().ffill()
        dataframe['last_ob_bear_high'] = dataframe['ob_bear_high'].bfill().ffill()
        # Mitigation Check
        mit_candles = ob_mitigation_check_candles
        dataframe['ob_bull_mitigated_recent'] = dataframe['last_ob_bull_high'].notna() & \
                                                (dataframe['low'].rolling(mit_candles, min_periods=1).min() <= dataframe['last_ob_bull_high'].shift(1))
        dataframe['ob_bear_mitigated_recent'] = dataframe['last_ob_bear_low'].notna() & \
                                                (dataframe['high'].rolling(mit_candles, min_periods=1).max() >= dataframe['last_ob_bear_low'].shift(1))

        # --- Liquidity Levels ---
        try:
            tf_minutes = int(self.timeframe[:-1]) if self.timeframe[-1] == 'm' else int(self.timeframe[:-1]) * 60
        except ValueError:
            tf_minutes = 5
        session_candles = int(session_hours_lookback * (60 / tf_minutes))
        dataframe['session_high'] = dataframe['high'].rolling(session_candles, min_periods=session_candles//2).max().shift(1)
        dataframe['session_low'] = dataframe['low'].rolling(session_candles, min_periods=session_candles//2).min().shift(1)

        # --- Previous Day High/Low ---
        # Data now comes from populate_indicators_1d
        # Use .get() for safe access to 'pdh_1d' and 'pdl_1d'
        dataframe['pdh'] = dataframe.get(f'pdh_{self.inf_tf_daily}')
        dataframe['pdl'] = dataframe.get(f'pdl_{self.inf_tf_daily}')

        # --- Liquidity Sweeps ---
        sweep_dist = dataframe['atr'] * liq_sweep_atr_factor
        dataframe['sweep_session_low'] = False
        dataframe['sweep_pdl'] = False
        dataframe['sweep_low'] = False
        dataframe['sweep_session_high'] = False
        dataframe['sweep_pdh'] = False
        dataframe['sweep_high'] = False
        # Calculate session sweeps
        if 'session_low' in dataframe.columns and 'session_high' in dataframe.columns:
            dataframe['sweep_session_low'] = dataframe['session_low'].notna() & \
                                             (dataframe['low'] < (dataframe['session_low'] - sweep_dist)) & \
                                             (dataframe['close'] > dataframe['session_low'])
            dataframe['sweep_session_high'] = dataframe['session_high'].notna() & \
                                              (dataframe['high'] > (dataframe['session_high'] + sweep_dist)) & \
                                              (dataframe['close'] < dataframe['session_high'])
        # Calculate PDL/PDH sweeps *only if columns exist*
        if 'pdl' in dataframe.columns and dataframe['pdl'].notna().any():
            pdl_valid = dataframe['pdl'].notna()
            dataframe['sweep_pdl'] = pdl_valid & (dataframe['low'] < (dataframe['pdl'] - sweep_dist)) & (dataframe['close'] > dataframe['pdl'])
        if 'pdh' in dataframe.columns and dataframe['pdh'].notna().any():
            pdh_valid = dataframe['pdh'].notna()
            dataframe['sweep_pdh'] = pdh_valid & (dataframe['high'] > (dataframe['pdh'] + sweep_dist)) & (dataframe['close'] < dataframe['pdh'])
        # Combine sweeps
        dataframe['sweep_low'] = dataframe['sweep_session_low'] | dataframe['sweep_pdl']
        dataframe['sweep_high'] = dataframe['sweep_session_high'] | dataframe['sweep_pdh']

        # --- Premium/Discount Array ---
        pd_range_high = dataframe['high'].rolling(pd_array_lookback, min_periods=pd_array_lookback//2).max()
        pd_range_low = dataframe['low'].rolling(pd_array_lookback, min_periods=pd_array_lookback//2).min()
        dataframe['pd_midpoint'] = (pd_range_high + pd_range_low) / 2
        dataframe['is_discount'] = dataframe['close'] < dataframe['pd_midpoint']
        dataframe['is_premium'] = dataframe['close'] > dataframe['pd_midpoint']
        # Determine valid entry zones
        if pd_zone_entry == 'discount':
            dataframe['can_buy_zone'] = dataframe['is_discount']
            dataframe['can_sell_zone'] = False
        elif pd_zone_entry == 'premium':
            dataframe['can_buy_zone'] = False
            dataframe['can_sell_zone'] = dataframe['is_premium']
        else: # 'both'
            dataframe['can_buy_zone'] = True
            dataframe['can_sell_zone'] = True

        # --- Higher Timeframe Bias ---
        # Data now comes from populate_indicators_4h
        # Use .get() for safe access to 'htf_bias_bull_4h' and 'htf_bias_bear_4h'
        dataframe['htf_bias_bull'] = dataframe.get(f'htf_bias_bull_{self.inf_tf_high}', True)
        dataframe['htf_bias_bear'] = dataframe.get(f'htf_bias_bear_{self.inf_tf_high}', True)

        # --- Final Signal Columns (Initialize) ---
        dataframe['enter_long_signal'] = False
        dataframe['enter_short_signal'] = False
        dataframe['exit_long_signal'] = False
        dataframe['exit_short_signal'] = False

        return dataframe
        # --- (End of populate_indicators function) ---

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:

        if not self.use_entry_signal:
             dataframe['enter_long'] = 0
             dataframe['enter_short'] = 0
             return dataframe

        # --- Conditions ---
        # Apply HTF Bias Filter if enabled
        htf_filter_long = True if not self.use_htf_bias_filter.value else dataframe.get('htf_bias_bull', True)
        htf_filter_short = True if not self.use_htf_bias_filter.value else dataframe.get('htf_bias_bear', True)

        # --- Base Entry Logic ---
        # Use .get() for safe access to potentially missing columns

        # Long Entry 1: OB Mitigation Entry
        enter_long_ob = (
            dataframe.get('is_active_kz', False) &
            dataframe.get('can_buy_zone', True) &
            htf_filter_long &
            (dataframe.get('choch_bullish', pd.Series(False, index=dataframe.index)).rolling(3, min_periods=1).sum() > 0) &
            dataframe.get('ob_bull_mitigated_recent', False)
        )
        dataframe.loc[enter_long_ob, 'enter_long_signal'] = True

        # Long Entry 2: FVG Entry
        enter_long_fvg = (
            dataframe.get('is_active_kz', False) &
            dataframe.get('can_buy_zone', True) &
            htf_filter_long &
            (dataframe.get('bos_bullish', pd.Series(False, index=dataframe.index)).rolling(5, min_periods=1).sum() > 0) &
            dataframe.get('price_near_fvg_bull', False) &
            dataframe.get('last_fvg_bull_low', pd.Series(np.nan, index=dataframe.index)).notna().shift(1, fill_value=False)
        )
        dataframe.loc[enter_long_fvg, 'enter_long_signal'] = True

        # Long Entry 3: Liquidity Sweep Entry (Turtle Soup)
        enter_long_sweep = (
            dataframe.get('is_active_kz', False) &
            htf_filter_long &
            dataframe.get('sweep_low', False) &
            dataframe.get('choch_bullish', False)
        )
        dataframe.loc[enter_long_sweep, 'enter_long_signal'] = True

        # Long Entry 4: Silver Bullet Long
        if self.enable_silver_bullet.value:
            sb_liq_lookback = self.silver_bullet_liq_lookback.value
            recent_low_for_sb = dataframe['low'].rolling(sb_liq_lookback, min_periods=1).min().shift(1)
            sweep_low_for_sb = recent_low_for_sb.notna() & \
                               ((dataframe['low'] < recent_low_for_sb) & (dataframe['close'] > recent_low_for_sb))
            sweep_low_for_sb = sweep_low_for_sb.rolling(3, min_periods=1).sum() > 0

            enter_long_sb = (
                dataframe.get('is_silver_bullet_time', False) &
                htf_filter_long &
                sweep_low_for_sb &
                dataframe.get('is_fvg_bull', False) &
                dataframe.get('price_near_fvg_bull', False)
            )
            dataframe.loc[enter_long_sb, 'enter_long_signal'] = True

        # --- Short Entry Logic (Mirrored) ---

        # Short Entry 1: OB Mitigation Entry
        enter_short_ob = (
            dataframe.get('is_active_kz', False) &
            dataframe.get('can_sell_zone', True) &
            htf_filter_short &
            (dataframe.get('choch_bearish', pd.Series(False, index=dataframe.index)).rolling(3, min_periods=1).sum() > 0) &
            dataframe.get('ob_bear_mitigated_recent', False)
        )
        dataframe.loc[enter_short_ob, 'enter_short_signal'] = True

        # Short Entry 2: FVG Entry
        enter_short_fvg = (
            dataframe.get('is_active_kz', False) &
            dataframe.get('can_sell_zone', True) &
            htf_filter_short &
            (dataframe.get('bos_bearish', pd.Series(False, index=dataframe.index)).rolling(5, min_periods=1).sum() > 0) &
            dataframe.get('price_near_fvg_bear', False) &
            dataframe.get('last_fvg_bear_high', pd.Series(np.nan, index=dataframe.index)).notna().shift(1, fill_value=False)
        )
        dataframe.loc[enter_short_fvg, 'enter_short_signal'] = True

        # Short Entry 3: Liquidity Sweep Entry (Turtle Soup)
        enter_short_sweep = (
            dataframe.get('is_active_kz', False) &
            htf_filter_short &
            dataframe.get('sweep_high', False) &
            dataframe.get('choch_bearish', False)
        )
        dataframe.loc[enter_short_sweep, 'enter_short_signal'] = True

        # Short Entry 4: Silver Bullet Short
        if self.enable_silver_bullet.value:
            sb_liq_lookback = self.silver_bullet_liq_lookback.value
            recent_high_for_sb = dataframe['high'].rolling(sb_liq_lookback, min_periods=1).max().shift(1)
            sweep_high_for_sb = recent_high_for_sb.notna() & \
                                ((dataframe['high'] > recent_high_for_sb) & (dataframe['close'] < recent_high_for_sb))
            sweep_high_for_sb = sweep_high_for_sb.rolling(3, min_periods=1).sum() > 0

            enter_short_sb = (
                dataframe.get('is_silver_bullet_time', False) &
                htf_filter_short &
                sweep_high_for_sb &
                dataframe.get('is_fvg_bear', False) &
                dataframe.get('price_near_fvg_bear', False)
            )
            dataframe.loc[enter_short_sb, 'enter_short_signal'] = True

        # --- Final Assignments ---
        long_sig = dataframe.get('enter_long_signal', pd.Series(False, index=dataframe.index))
        short_sig = dataframe.get('enter_short_signal', pd.Series(False, index=dataframe.index))
        dataframe.loc[long_sig & short_sig, ['enter_long_signal', 'enter_short_signal']] = False

        dataframe['enter_long'] = dataframe.get('enter_long_signal', False).astype('int')
        dataframe['enter_short'] = dataframe.get('enter_short_signal', False).astype('int')

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:

        if not self.use_exit_signal:
            dataframe['exit_long'] = 0
            dataframe['exit_short'] = 0
            return dataframe

        # --- Exit Conditions ---
        exit_long_signal = pd.Series(False, index=dataframe.index)
        exit_short_signal = pd.Series(False, index=dataframe.index)

        # Exit on opposing structure shift
        if self.exit_on_opposing_structure.value:
            choch_bearish = dataframe.get('choch_bearish', pd.Series(False, index=dataframe.index))
            bos_bearish = dataframe.get('bos_bearish', pd.Series(False, index=dataframe.index))
            choch_bullish = dataframe.get('choch_bullish', pd.Series(False, index=dataframe.index))
            bos_bullish = dataframe.get('bos_bullish', pd.Series(False, index=dataframe.index))

            exit_long_signal = exit_long_signal | choch_bearish | bos_bearish
            exit_short_signal = exit_short_signal | choch_bullish | bos_bullish

        # --- Final Assignments ---
        dataframe['exit_long'] = exit_long_signal.astype('int')
        dataframe['exit_short'] = exit_short_signal.astype('int')

        return dataframe

    # --- Custom Stoploss ---
    # (Remains the same as in original ict_smc.py.txt)
    def custom_stoploss(self, pair: str, trade: 'Trade', current_time: datetime,
                        current_rate: float, current_profit: float, **kwargs) -> float:

        if not self.use_custom_stoploss:
             return -1 # Use standard stoploss

        # Use the execution timeframe
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty: return -1

        # --- Robustly find index for current candle ---
        try:
            current_candle_idx_loc = dataframe.index.get_indexer([current_time], method='pad')[0]
            if current_candle_idx_loc < 0 or current_candle_idx_loc >= len(dataframe):
                return -1
            candle = dataframe.iloc[current_candle_idx_loc]
        except Exception as e:
            # logger.error(f"Error finding current candle index for {pair} at time {current_time}: {e}")
            return -1 # Fallback if lookup fails

        # --- Robustly find index for the entry candle ---
        try:
            entry_candle_idx_loc = dataframe.index.get_indexer([trade.open_date_utc], method='pad')[0]
            if entry_candle_idx_loc < 0:
                # logger.warning(f"Entry time {trade.open_date_utc} is before dataframe start for trade {trade.id}.")
                return -1 # Fallback needed
        except Exception as e:
            # logger.error(f"Error finding entry candle index for trade {trade.id} opened at {trade.open_date_utc}: {e}")
            return -1 # Fallback to default stoploss

        # --- Get Data from Entry Candle for SL Calculation ---
        try:
            entry_candle = dataframe.iloc[entry_candle_idx_loc]
            entry_atr = entry_candle.get('atr') # Use .get for safety
            if pd.isna(entry_atr):
                 entry_atr = candle.get('atr', 0.0001) # Use current candle's ATR or a small default
            if pd.isna(entry_atr):
                 entry_atr = 0.0001 # Final fallback if current ATR is also NaN
        except IndexError:
            # logger.error(f"IndexError getting entry candle data at index {entry_candle_idx_loc} for trade {trade.id}")
            return -1 # Fallback

        # Ensure atr_buffer is calculated with a valid number
        atr_buffer = entry_atr * self.sl_buffer_atr_factor.value
        if pd.isna(atr_buffer):
             # logger.warning(f"ATR buffer calculation resulted in NaN for trade {trade.id}. Using small default buffer.")
             atr_buffer = current_rate * 0.005 # Example: 0.5% buffer as fallback

        # Determine structure point based on trade direction using the *entry* candle's data
        sl_price = 0
        if trade.is_short:
            structure_high = entry_candle.get('last_swh_price') # Use last swing high known at entry candle
            if pd.isna(structure_high):
                 structure_high = entry_candle.get('high', current_rate + atr_buffer) # Fallback
            if pd.isna(structure_high):
                 # logger.warning(f"Could not determine structure_high for short SL trade {trade.id}. Using estimate.")
                 structure_high = current_rate + atr_buffer # Final fallback estimate
            sl_price = structure_high + atr_buffer

        else: # Long trade
            structure_low = entry_candle.get('last_swl_price') # Use last swing low known at entry candle
            if pd.isna(structure_low):
                 structure_low = entry_candle.get('low', current_rate - atr_buffer) # Fallback
            if pd.isna(structure_low):
                 # logger.warning(f"Could not determine structure_low for long SL trade {trade.id}. Using estimate.")
                 structure_low = current_rate - atr_buffer # Final fallback estimate
            sl_price = structure_low - atr_buffer

        # --- Validate and Return Stoploss ---
        if pd.isna(sl_price) or sl_price <= 0:
             # logger.warning(f"Calculated SL price is invalid ({sl_price}) for trade {trade.id}. Using default SL.")
             return -1

        if sl_price > 0:
            if current_rate <= 0:
                 # logger.error(f"Current rate is zero or negative ({current_rate}) for trade {trade.id}. Cannot calculate relative SL.")
                 return -1

            stoploss_pct = (sl_price / current_rate) - 1.0 if trade.is_short else 1.0 - (sl_price / current_rate)

            # Sanity check: Do not set SL that would cause immediate exit
            if trade.is_short and sl_price < current_rate:
                # logger.warning(f"Calculated SL {sl_price:.5f} already below current rate {current_rate:.5f} for short trade {trade.id}. Using default SL.")
                return -1
            if not trade.is_short and sl_price > current_rate:
                # logger.warning(f"Calculated SL {sl_price:.5f} already above current rate {current_rate:.5f} for long trade {trade.id}. Using default SL.")
                return -1

            return -abs(stoploss_pct)
        else:
            # logger.warning(f"Stoploss calculation failed (sl_price <= 0) for trade {trade.id}. Using default SL.")
            return -1 # Uses initial stoploss value from config

