# --- Imports ---
import numpy as np
import pandas as pd
import pandas_ta as pta
from pandas import DataFrame, Series
from datetime import datetime, time, timedelta
import logging

# Freqtrade specific imports
from freqtrade.strategy import (IStrategy, CategoricalParameter, DecimalParameter,
                                IntParameter, RealParameter, merge_informative_pair)
from freqtrade.persistence import Trade
from freqtrade.exchange import timeframe_to_prev_date

# --- Logging ---
# Optional: Configure logging for more detailed insights during development/debugging
# logger = logging.getLogger(__name__)
# logger.setLevel(logging.INFO) # Adjust level as needed (DEBUG, INFO, WARNING, ERROR)

# --- Strategy Class ---
class UltimateSMCStrategyUTCUpdated2(IStrategy):
    """
    ICT/SMC Strategy for Freqtrade using fixed UTC Kill Zones.
    Focuses on: MTFA, Liquidity Grabs, OBs, FVGs, Market Structure, Kill Zones

    Improvements based on analysis:
    - Enhanced HTF Context (Structure/PD Array option)
    - POI Mitigation Check (Option to prioritize unmitigated)
    - SMC Take Profit Logic (Targeting Liquidity)

    Hyperoptable parameters for tuning core SMC concepts.
    Assumes Freqtrade server runs in UTC.

    Author: Gemini AI (Conceptual Implementation & Updates)
    Version: 1.2 - Fixed AttributeError in TP logic & FutureWarnings
    """

    # --- Strategy Configuration ---
    INTERFACE_VERSION = 3

    # --- Base Strategy Settings ---
    process_only_new_candles = True
    use_entry_signal = True
    use_exit_signal = True
    use_custom_stoploss = True # Enable custom stoploss function call

    # --- ROI Configuration ---
    minimal_roi = {"0": 100.0} # Disable time-based ROI

    # --- Stoploss Configuration ---
    stoploss = -0.10 # Default fallback stoploss (required but may be overridden)

    # --- Timeframe Configuration ---
    timeframe = '5m' # Default execution timeframe, hyperoptable

    # --- Data Configuration ---
    startup_candle_count: int = 300 # Increased slightly for HTF calculations

    # --- Kill Zone Definitions (Fixed UTC based on NY EDT = UTC-4, as of April 2025) ---
    # Ensure these align with current DST for NY time if applicable
    # London KZ: 2:00-5:00 NY EDT -> 06:00-09:00 UTC
    LONDON_KZ_START = time(6, 0)
    LONDON_KZ_END = time(9, 0)
    # NY KZ: 7:00-10:00 NY EDT -> 11:00-14:00 UTC
    NY_KZ_START = time(11, 0)
    NY_KZ_END = time(14, 0)
    # London Close KZ: 10:00-12:00 NY EDT -> 14:00-16:00 UTC
    LONDON_CLOSE_KZ_START = time(14, 0)
    LONDON_CLOSE_KZ_END = time(16, 0)
    # Silver Bullet Time: 10:00-11:00 NY EDT -> 14:00-15:00 UTC
    SILVER_BULLET_START = time(14, 0)
    SILVER_BULLET_END = time(15, 0)

    # --- Strategy Hyperoptable Parameters ---

    # Timeframes
    timeframe_options = ['1m', '3m', '5m', '15m']
    timeframe_space = CategoricalParameter(timeframe_options, default='5m', space='buy', optimize=True, load=True)
    informative_tf_mid_options = ['15m', '30m', '1h', '2h']
    informative_tf_high_options = ['4h', '8h', '12h', '1d']
    inf_tf_mid = CategoricalParameter(informative_tf_mid_options, default='1h', space='buy', optimize=True, load=True)
    inf_tf_high = CategoricalParameter(informative_tf_high_options, default='4h', space='buy', optimize=True, load=True)

    # General Toggles & Filters
    use_htf_bias_filter = CategoricalParameter([True, False], default=True, space='buy', optimize=True, load=True) # Filter entries by HTF bias
    htf_bias_mode = CategoricalParameter(['EMA', 'Structure', 'Both'], default='Both', space='buy', optimize=True, load=True) # NEW: HTF Bias Method
    htf_ema_len = IntParameter(20, 100, default=50, space='buy', optimize=True, load=True) # EMA length for HTF bias calculation
    htf_structure_lookback = IntParameter(5, 20, default=10, space='buy', optimize=True, load=True) # Lookback for HTF structure calc
    htf_pd_array_lookback = IntParameter(20, 100, default=50, space='buy', optimize=True, load=True) # Lookback for HTF PD Array

    # Trailing Stop Hyperopt
    trailing_stop_enabled = CategoricalParameter([True, False], default=False, space='sell', optimize=True, load=True)
    trailing_stop_positive_opt = DecimalParameter(0.005, 0.05, default=0.01, decimals=3, space='sell', optimize=True, load=True) # Trail positive P/L starting threshold
    trailing_stop_positive_offset_opt = DecimalParameter(0.01, 0.1, default=0.03, decimals=3, space='sell', optimize=True, load=True) # Trail offset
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
    fvg_mitigation_check_candles = IntParameter(1, 10, default=3, space='buy', optimize=True, load=True) # NEW: Lookback for FVG mitigation

    # --- POI Prioritization ---
    prioritize_unmitigated_poi = CategoricalParameter([True, False], default=True, space='buy', optimize=True, load=True) # NEW: Prioritize unmitigated POIs

    # --- PD Array (Premium/Discount) ---
    pd_array_lookback = IntParameter(20, 200, default=60, space='buy', optimize=True, load=True)
    pd_zone_entry = CategoricalParameter(['discount', 'premium', 'both'], default='both', space='buy', optimize=True, load=True)

    # --- Specific Setups ---
    enable_silver_bullet = CategoricalParameter([True, False], default=True, space='buy', optimize=True, load=True)
    silver_bullet_liq_lookback = IntParameter(3, 24, default=10, space='buy', optimize=True, load=True)

    # --- Exits ---
    exit_on_opposing_structure = CategoricalParameter([True, False], default=True, space='sell', optimize=True, load=True)
    # NEW: Take Profit Parameters
    exit_use_custom_tp = CategoricalParameter([True, False], default=True, space='sell', optimize=True, load=True)
    exit_tp_target_liq = CategoricalParameter(['session', 'pdlh', 'both', 'none'], default='session', space='sell', optimize=True, load=True)
    exit_tp_nearness_factor = DecimalParameter(0.05, 0.5, default=0.15, decimals=2, space='sell', optimize=True, load=True) # Factor of ATR to check nearness to TP target

    # --- Custom Stoploss ---
    sl_buffer_atr_factor = DecimalParameter(0.1, 1.5, default=0.5, space='buy', optimize=True, load=True)

    # --- Method Definitions ---

    # Override trailing stop settings with optimized values
    trailing_stop = trailing_stop_enabled.value
    trailing_stop_positive = trailing_stop_positive_opt.value
    trailing_stop_positive_offset = trailing_stop_positive_offset_opt.value
    trailing_only_offset_is_reached = trailing_only_offset_is_reached_opt.value

    # --- Helper Function for Structure Calculation ---
    def calculate_structure(self, dataframe: DataFrame, lookback: int, atr_series: Series, displacement_factor: float) -> DataFrame:
        """Calculates swing points, BOS, and CHoCH."""
        df = dataframe.copy()
        sw_lookback = lookback # Use the provided lookback

        # Identify Swing Highs/Lows using pandas-ta (robust)
        try:
            # Ensure atr_series has the same index as df before using it
            if not atr_series.index.equals(df.index):
                 atr_series = atr_series.reindex(df.index, method='ffill') # Or appropriate method

            # Check if atr_series has NaN values that could cause issues
            if atr_series.isnull().any():
                 # logger.warning("ATR series contains NaNs during swing calculation. Filling with mean.")
                 atr_series = atr_series.fillna(atr_series.mean()) # Example fill strategy

            # Ensure atr_series has enough non-NaN values for calculations that might depend on it indirectly
            if atr_series.count() < lookback: # Example check
                 # logger.warning("Insufficient non-NaN ATR values for swing calculation lookback.")
                 # Handle this case, maybe return early or use simpler logic
                 df['is_swing_high'] = False
                 df['is_swing_low'] = False
                 # Initialize other columns to avoid errors later
                 df['last_swh_price'] = np.nan
                 df['last_swl_price'] = np.nan
                 df['bos_bullish'] = False
                 df['bos_bearish'] = False
                 df['choch_bullish'] = False
                 df['choch_bearish'] = False
                 # Return only expected columns
                 result_cols = ['is_swing_high', 'is_swing_low', 'last_swh_price', 'last_swl_price',
                                'bos_bullish', 'bos_bearish', 'choch_bullish', 'choch_bearish']
                 return df[result_cols]


            swings = pta.swings(df['close'], high=df['high'], low=df['low'], length=sw_lookback, threshold=0.01) # threshold might need tuning
            df['is_swing_high'] = swings['SWH'] == 1
            df['is_swing_low'] = swings['SWL'] == 1
        except Exception as e:
            # logger.warning(f"pta.swings failed: {e}. Using simple pivot fallback.")
            center_lookback = sw_lookback // 2
            df['pivot_high'] = df['high'].rolling(window=sw_lookback*2+1, center=True, min_periods=1).max()
            df['pivot_low'] = df['low'].rolling(window=sw_lookback*2+1, center=True, min_periods=1).min()
            df['is_swing_high'] = (df['high'] == df['pivot_high'])
            df['is_swing_low'] = (df['low'] == df['pivot_low'])

        # Propagate last swing point prices
        df['last_swh_price'] = np.nan
        df.loc[df['is_swing_high'], 'last_swh_price'] = df['high']
        df['last_swh_price'] = df['last_swh_price'].ffill()

        df['last_swl_price'] = np.nan
        df.loc[df['is_swing_low'], 'last_swl_price'] = df['low']
        df['last_swl_price'] = df['last_swl_price'].ffill()

        # Market Structure Shift (BOS / CHoCH)
        # Ensure atr_series is aligned and valid before using for displacement
        if not atr_series.index.equals(df.index):
            atr_series = atr_series.reindex(df.index, method='ffill')
        if atr_series.isnull().any():
            atr_series = atr_series.fillna(atr_series.mean()) # Or other suitable fill

        displacement_threshold = atr_series * displacement_factor

        # Check if last_swh_price/last_swl_price are available before calculating BOS
        if 'last_swh_price' in df.columns and 'last_swl_price' in df.columns:
            # Ensure displacement_threshold is a Series with the same index
            if not isinstance(displacement_threshold, pd.Series) or not displacement_threshold.index.equals(df.index):
                 displacement_threshold = pd.Series(displacement_threshold, index=df.index).fillna(atr_series.mean() * displacement_factor) # Example fallback

            # Bullish BOS: Close breaks above last swing high with displacement
            df['bos_bullish'] = (df['close'] > df['last_swh_price'].shift(1)) & \
                                      ((df['high'] - df['last_swh_price'].shift(1)) > displacement_threshold)

            # Bearish BOS: Close breaks below last swing low with displacement
            df['bos_bearish'] = (df['close'] < df['last_swl_price'].shift(1)) & \
                                      ((df['last_swl_price'].shift(1) - df['low']) > displacement_threshold)
        else:
             df['bos_bullish'] = False
             df['bos_bearish'] = False


        # CHoCH (Change of Character)
        internal_lookback = max(3, sw_lookback // 2)
        df['internal_low'] = df['low'].rolling(internal_lookback, min_periods=1).min()
        df['internal_high'] = df['high'].rolling(internal_lookback, min_periods=1).max()

        # Check if required columns exist before calculating CHoCH
        if 'internal_high' in df.columns and 'internal_low' in df.columns and \
           'is_swing_low' in df.columns and 'is_swing_high' in df.columns and \
           'bos_bullish' in df.columns and 'bos_bearish' in df.columns:

            # Bullish CHoCH: After a swing low, price breaks recent internal high
            df['choch_bullish'] = (df['close'] > df['internal_high'].shift(1)) & \
                                        (df['is_swing_low'].rolling(internal_lookback*2, min_periods=1).sum().shift(1) > 0) & \
                                        (df['bos_bullish'] == False) # Distinguish from BOS

            # Bearish CHoCH: After a swing high, price breaks recent internal low
            df['choch_bearish'] = (df['close'] < df['internal_low'].shift(1)) & \
                                         (df['is_swing_high'].rolling(internal_lookback*2, min_periods=1).sum().shift(1) > 0) & \
                                         (df['bos_bearish'] == False) # Distinguish from BOS
        else:
             df['choch_bullish'] = False
             df['choch_bearish'] = False


        # Ensure all expected columns are returned, even if calculations failed partially
        result_cols = ['is_swing_high', 'is_swing_low', 'last_swh_price', 'last_swl_price',
                       'bos_bullish', 'bos_bearish', 'choch_bullish', 'choch_bearish']
        for col in result_cols:
            if col not in df:
                df[col] = np.nan if 'price' in col else False # Default appropriately

        return df[result_cols]

    # --- Helper function for PD Array Calculation ---
    def calculate_pd_array(self, dataframe: DataFrame, lookback: int) -> DataFrame:
        """Calculates Premium/Discount Array zones."""
        df = dataframe.copy()
        pd_range_high = df['high'].rolling(lookback, min_periods=lookback//2).max()
        pd_range_low = df['low'].rolling(lookback, min_periods=lookback//2).min()
        df['pd_midpoint'] = (pd_range_high + pd_range_low) / 2
        df['is_discount'] = df['close'] < df['pd_midpoint']
        df['is_premium'] = df['close'] > df['pd_midpoint']
        return df[['pd_midpoint', 'is_discount', 'is_premium']]

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:

        # -- Make parameters accessible --
        inf_tf_mid = self.inf_tf_mid.value
        inf_tf_high = self.inf_tf_high.value
        sw_lookback = self.structure_lookback.value
        structure_displacement_atr_factor = self.structure_displacement_atr_factor.value
        fvg_min_size_atr_factor = self.fvg_min_size_atr_factor.value
        fvg_check_nearness_factor = self.fvg_check_nearness_factor.value
        fvg_mitigation_check_candles = self.fvg_mitigation_check_candles.value # New
        ob_find_displacement_atr = self.ob_find_displacement_atr.value
        ob_definition_mode = self.ob_definition_mode.value
        ob_mitigation_check_candles = self.ob_mitigation_check_candles.value
        session_hours_lookback = self.session_hours_lookback.value
        liq_sweep_atr_factor = self.liq_sweep_atr_factor.value
        pd_array_lookback = self.pd_array_lookback.value
        pd_zone_entry = self.pd_zone_entry.value
        htf_ema_len = self.htf_ema_len.value
        htf_structure_lookback = self.htf_structure_lookback.value # New
        htf_pd_array_lookback = self.htf_pd_array_lookback.value # New

        # -- Get Informative Timeframes --
        inf_mid = self.dp.get_pair_dataframe(pair=metadata['pair'], timeframe=inf_tf_mid)
        inf_high = self.dp.get_pair_dataframe(pair=metadata['pair'], timeframe=inf_tf_high)

        # --- Calculate ATR (for relative sizing) ---
        dataframe['atr'] = pta.atr(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        # Handle potential NaNs in ATR early
        if dataframe['atr'].isnull().any():
            # logger.warning("Initial ATR calculation resulted in NaNs. Filling with rolling mean.")
            dataframe['atr'] = dataframe['atr'].fillna(dataframe['atr'].rolling(14, min_periods=1).mean())
            # If still NaN (very short history), fill with a small constant or backfill
            # FIX FutureWarning: Use .bfill() instead of fillna(method='bfill')
            dataframe['atr'] = dataframe['atr'].bfill().fillna(0.0001) # Example fallback


        # --- Time-Based Features (UTC) ---
        dataframe['time_utc'] = dataframe['date'].dt.time
        dataframe['hour_utc'] = dataframe['date'].dt.hour
        dataframe['day_of_week'] = dataframe['date'].dt.dayofweek # Monday=0, Sunday=6

        # Check Kill Zones
        dataframe['is_london_kz'] = (dataframe['time_utc'] >= self.LONDON_KZ_START) & (dataframe['time_utc'] < self.LONDON_KZ_END)
        dataframe['is_ny_kz'] = (dataframe['time_utc'] >= self.NY_KZ_START) & (dataframe['time_utc'] < self.NY_KZ_END)
        dataframe['is_london_close_kz'] = (dataframe['time_utc'] >= self.LONDON_CLOSE_KZ_START) & (dataframe['time_utc'] < self.LONDON_CLOSE_KZ_END)
        dataframe['is_silver_bullet_time'] = (dataframe['time_utc'] >= self.SILVER_BULLET_START) & (dataframe['time_utc'] < self.SILVER_BULLET_END)
        dataframe['is_active_kz'] = dataframe['is_london_kz'] | dataframe['is_ny_kz'] | dataframe['is_london_close_kz']

        # --- Calculate Execution Timeframe Market Structure ---
        # Ensure ATR used here is valid
        valid_atr = dataframe['atr'].fillna(0.0001) # Use fallback ATR if needed
        structure_df = self.calculate_structure(dataframe, sw_lookback, valid_atr, structure_displacement_atr_factor)
        dataframe = pd.concat([dataframe, structure_df], axis=1)

        # --- Fair Value Gaps (FVGs) ---
        fvg_min_size = dataframe['atr'] * fvg_min_size_atr_factor

        # Bullish FVG: low[i] > high[i-2]
        dataframe['fvg_bull_high'] = dataframe['high'].shift(2) # Potential bottom of gap
        dataframe['fvg_bull_low'] = dataframe['low'].shift(0)   # Potential top of gap
        dataframe['is_fvg_bull'] = (dataframe['fvg_bull_low'] > dataframe['fvg_bull_high']) & \
                                   ((dataframe['fvg_bull_low'] - dataframe['fvg_bull_high']) > fvg_min_size)
        dataframe.loc[~dataframe['is_fvg_bull'], ['fvg_bull_high', 'fvg_bull_low']] = np.nan
        dataframe['fvg_bull_ce'] = (dataframe['fvg_bull_high'] + dataframe['fvg_bull_low']) / 2
        # Get the *most recent* valid FVG levels
        dataframe['last_fvg_bull_high'] = dataframe['fvg_bull_high'].bfill().ffill()
        dataframe['last_fvg_bull_low'] = dataframe['fvg_bull_low'].bfill().ffill()
        dataframe['last_fvg_bull_ce'] = dataframe['fvg_bull_ce'].bfill().ffill()
        # NEW: Check recent mitigation of last Bullish FVG
        # Ensure last_fvg_bull_low exists and is not NaN before comparison
        dataframe['fvg_bull_mitigated_recent'] = dataframe['last_fvg_bull_low'].notna() & \
                                                 (dataframe['low'].rolling(fvg_mitigation_check_candles, min_periods=1).min() <= dataframe['last_fvg_bull_low'].shift(1))


        # Bearish FVG: high[i] < low[i-2]
        dataframe['fvg_bear_low'] = dataframe['low'].shift(2)   # Potential top of gap
        dataframe['fvg_bear_high'] = dataframe['high'].shift(0)  # Potential bottom of gap
        dataframe['is_fvg_bear'] = (dataframe['fvg_bear_high'] < dataframe['fvg_bear_low']) & \
                                   ((dataframe['fvg_bear_low'] - dataframe['fvg_bear_high']) > fvg_min_size)
        dataframe.loc[~dataframe['is_fvg_bear'], ['fvg_bear_low', 'fvg_bear_high']] = np.nan
        dataframe['fvg_bear_ce'] = (dataframe['fvg_bear_low'] + dataframe['fvg_bear_high']) / 2
        # Get the *most recent* valid FVG levels
        dataframe['last_fvg_bear_low'] = dataframe['fvg_bear_low'].bfill().ffill()
        dataframe['last_fvg_bear_high'] = dataframe['fvg_bear_high'].bfill().ffill()
        dataframe['last_fvg_bear_ce'] = dataframe['fvg_bear_ce'].bfill().ffill()
        # NEW: Check recent mitigation of last Bearish FVG
        # Ensure last_fvg_bear_high exists and is not NaN before comparison
        dataframe['fvg_bear_mitigated_recent'] = dataframe['last_fvg_bear_high'].notna() & \
                                                 (dataframe['high'].rolling(fvg_mitigation_check_candles, min_periods=1).max() >= dataframe['last_fvg_bear_high'].shift(1))


        # Check if price is near/inside the last known FVG
        near_factor = fvg_check_nearness_factor
        # Add .notna() checks for safety before multiplication/comparison
        dataframe['price_near_fvg_bull'] = dataframe['last_fvg_bull_low'].notna() & dataframe['last_fvg_bull_high'].notna() & \
                                           (dataframe['low'] <= dataframe['last_fvg_bull_low'] * (1 + near_factor)) & \
                                           (dataframe['high'] >= dataframe['last_fvg_bull_high'] * (1 - near_factor))
        dataframe['price_near_fvg_bear'] = dataframe['last_fvg_bear_high'].notna() & dataframe['last_fvg_bear_low'].notna() & \
                                           (dataframe['high'] >= dataframe['last_fvg_bear_high'] * (1 - near_factor)) & \
                                           (dataframe['low'] <= dataframe['last_fvg_bear_low'] * (1 + near_factor))

        # --- Order Blocks (OBs - Simplified) ---
        ob_displacement_threshold = dataframe['atr'] * ob_find_displacement_atr

        # Bullish OB: Last down candle before a strong up move
        move_up = dataframe['high'] > dataframe['high'].shift(1) + ob_displacement_threshold
        is_down_candle = dataframe['close'] < dataframe['open']
        dataframe['is_ob_bull'] = is_down_candle.shift(1) & move_up
        dataframe['ob_bull_low'] = np.where(dataframe['is_ob_bull'], dataframe['low'].shift(1), np.nan)
        dataframe['ob_bull_high'] = np.where(dataframe['is_ob_bull'],
                                             dataframe['high'].shift(1) if ob_definition_mode == 'wick' else dataframe['open'].shift(1),
                                             np.nan)
        dataframe['last_ob_bull_low'] = dataframe['ob_bull_low'].bfill().ffill()
        dataframe['last_ob_bull_high'] = dataframe['ob_bull_high'].bfill().ffill()

        # Bearish OB: Last up candle before a strong down move
        move_down = dataframe['low'] < dataframe['low'].shift(1) - ob_displacement_threshold
        is_up_candle = dataframe['close'] > dataframe['open']
        dataframe['is_ob_bear'] = is_up_candle.shift(1) & move_down
        dataframe['ob_bear_low'] = np.where(dataframe['is_ob_bear'],
                                            dataframe['low'].shift(1) if ob_definition_mode == 'wick' else dataframe['open'].shift(1),
                                            np.nan)
        dataframe['ob_bear_high'] = np.where(dataframe['is_ob_bear'], dataframe['high'].shift(1), np.nan)
        dataframe['last_ob_bear_low'] = dataframe['ob_bear_low'].bfill().ffill()
        dataframe['last_ob_bear_high'] = dataframe['ob_bear_high'].bfill().ffill()

        # Check recent mitigation/touch of last OB
        mit_candles = ob_mitigation_check_candles
        # Add .notna() checks for safety
        dataframe['ob_bull_mitigated_recent'] = dataframe['last_ob_bull_high'].notna() & \
                                                (dataframe['low'].rolling(mit_candles, min_periods=1).min() <= dataframe['last_ob_bull_high'].shift(1))
        dataframe['ob_bear_mitigated_recent'] = dataframe['last_ob_bear_low'].notna() & \
                                                (dataframe['high'].rolling(mit_candles, min_periods=1).max() >= dataframe['last_ob_bear_low'].shift(1))

        # --- Liquidity Levels ---
        try:
            tf_minutes = int(self.timeframe[:-1])
        except ValueError:
            tf_minutes = 5 # Default fallback
        session_candles = int(session_hours_lookback * (60 / tf_minutes))
        dataframe['session_high'] = dataframe['high'].rolling(session_candles, min_periods=session_candles//2).max().shift(1)
        dataframe['session_low'] = dataframe['low'].rolling(session_candles, min_periods=session_candles//2).min().shift(1)

        # Previous Day High/Low
        inf_1d = self.dp.get_pair_dataframe(pair=metadata['pair'], timeframe='1d')
        if not inf_1d.empty:
            inf_1d['pdh'] = inf_1d['high'].shift(1)
            inf_1d['pdl'] = inf_1d['low'].shift(1)
            # Ensure columns exist before merging
            if 'pdh' in inf_1d.columns and 'pdl' in inf_1d.columns:
                 dataframe = merge_informative_pair(dataframe, inf_1d[['date', 'pdh', 'pdl']], self.timeframe, '1d', ffill=True)
            else:
                 # Handle case where calculation failed in inf_1d
                 if 'pdh' not in dataframe.columns: dataframe['pdh'] = np.nan
                 if 'pdl' not in dataframe.columns: dataframe['pdl'] = np.nan
        else:
            # Fallback: Ensure columns exist even if inf_1d is empty
            if 'pdh' not in dataframe.columns: dataframe['pdh'] = np.nan
            if 'pdl' not in dataframe.columns: dataframe['pdl'] = np.nan
            # logger.warning(f"Could not load '1d' informative timeframe for {metadata['pair']}")

        # --- Liquidity Sweeps --- [Fix was applied in v1.1]
        sweep_dist = dataframe['atr'] * liq_sweep_atr_factor

        # Default sweeps to False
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
        if 'pdl' in dataframe.columns:
            pdl_valid = dataframe['pdl'].notna()
            dataframe['sweep_pdl'] = pdl_valid & (dataframe['low'] < (dataframe['pdl'] - sweep_dist)) & (dataframe['close'] > dataframe['pdl'])
        if 'pdh' in dataframe.columns:
            pdh_valid = dataframe['pdh'].notna()
            dataframe['sweep_pdh'] = pdh_valid & (dataframe['high'] > (dataframe['pdh'] + sweep_dist)) & (dataframe['close'] < dataframe['pdh'])

        # Combine sweeps
        dataframe['sweep_low'] = dataframe['sweep_session_low'] | dataframe['sweep_pdl']
        dataframe['sweep_high'] = dataframe['sweep_session_high'] | dataframe['sweep_pdh']
        # --- End of Liquidity Sweeps Section ---


        # --- Execution Timeframe Premium/Discount Array ---
        pd_array_df = self.calculate_pd_array(dataframe, pd_array_lookback)
        dataframe = pd.concat([dataframe, pd_array_df], axis=1)

        # Determine if the current zone is valid for entry based on hyperopt param
        if pd_zone_entry == 'discount':
            dataframe['can_buy_zone'] = dataframe['is_discount']
            dataframe['can_sell_zone'] = False
        elif pd_zone_entry == 'premium':
            dataframe['can_buy_zone'] = False
            dataframe['can_sell_zone'] = dataframe['is_premium']
        else: # 'both'
            dataframe['can_buy_zone'] = True
            dataframe['can_sell_zone'] = True

        # --- Higher Timeframe Context (Bias) ---
        htf_bias_bull = pd.Series(True, index=dataframe.index) # Default true if not calculated
        htf_bias_bear = pd.Series(True, index=dataframe.index)

        if not inf_high.empty:
            # Calculate HTF ATR for displacement checks
            inf_high['atr'] = pta.atr(inf_high['high'], inf_high['low'], inf_high['close'], length=14)
            # FIX FutureWarning: Use .bfill() instead of fillna(method='bfill')
            inf_high['atr'] = inf_high['atr'].bfill().fillna(0.0001) # Handle NaNs

            # Calculate HTF EMA Bias
            htf_ema_col = f'ema_{htf_ema_len}'
            inf_high[htf_ema_col] = pta.ema(inf_high['close'], length=htf_ema_len)
            inf_high['htf_ema_bias_bull'] = inf_high['close'] > inf_high[htf_ema_col]
            inf_high['htf_ema_bias_bear'] = inf_high['close'] < inf_high[htf_ema_col]
            # Handle potential NaNs at the start of EMA
            inf_high['htf_ema_bias_bull'] = inf_high['htf_ema_bias_bull'].fillna(True)
            inf_high['htf_ema_bias_bear'] = inf_high['htf_ema_bias_bear'].fillna(True)


            # Calculate HTF Structure Bias
            # Ensure HTF ATR is valid before passing
            valid_htf_atr = inf_high['atr'].fillna(0.0001)
            htf_structure = self.calculate_structure(inf_high, htf_structure_lookback, valid_htf_atr, structure_displacement_atr_factor)
            inf_high = pd.concat([inf_high, htf_structure], axis=1)
            # Simple HTF structure bias: bullish if last structure break was bullish, bearish if last was bearish
            inf_high['htf_struct_bias_bull'] = inf_high['bos_bullish'] | inf_high['choch_bullish']
            inf_high['htf_struct_bias_bear'] = inf_high['bos_bearish'] | inf_high['choch_bearish']
            # Propagate the bias forward until the opposite signal occurs
            inf_high['htf_struct_bias'] = np.select(
                [inf_high['htf_struct_bias_bull'], inf_high['htf_struct_bias_bear']],
                [1, -1], # 1 for bull, -1 for bear
                default=0 # 0 for neutral/undetermined
            )
            # FIX FutureWarning: Use .replace(0, np.nan).ffill() instead of replace(0, method='ffill')
            inf_high['htf_struct_bias'] = inf_high['htf_struct_bias'].replace(0, np.nan).ffill().fillna(0)
            inf_high['htf_struct_bias_bull'] = inf_high['htf_struct_bias'] == 1
            inf_high['htf_struct_bias_bear'] = inf_high['htf_struct_bias'] == -1


            # Calculate HTF PD Array Bias
            htf_pd_array = self.calculate_pd_array(inf_high, htf_pd_array_lookback)
            inf_high = pd.concat([inf_high, htf_pd_array.add_suffix('_htf_pd')], axis=1) # Suffix to avoid name clash

            # Merge required HTF columns
            merge_cols = ['date', 'htf_ema_bias_bull', 'htf_ema_bias_bear',
                          'htf_struct_bias_bull', 'htf_struct_bias_bear',
                          'is_discount_htf_pd', 'is_premium_htf_pd']
            # Ensure columns exist before merging
            merge_cols_exist = [col for col in merge_cols if col in inf_high.columns]
            if len(merge_cols_exist) > 1: # Need at least 'date' and one signal
                 try:
                     # Only merge columns that actually exist in inf_high
                     dataframe = merge_informative_pair(dataframe, inf_high[merge_cols_exist], self.timeframe, inf_tf_high, ffill=True)
                 except ValueError as e:
                     # logger.error(f"Could not merge informative timeframe {inf_tf_high}. Error: {e}")
                     # Set flags to True if merge fails to avoid filtering everything
                     for col in merge_cols_exist:
                         if col != 'date' and col not in dataframe.columns: dataframe[col] = True
            else:
                 # logger.warning(f"No HTF signal columns found in {inf_tf_high} to merge.")
                 # Ensure defaults exist if merge doesn't happen
                 for col in merge_cols:
                      if col != 'date' and col not in dataframe.columns: dataframe[col] = True


            # Determine final HTF bias based on mode
            htf_mode = self.htf_bias_mode.value
            # Use .get() for safe access in case merge failed or columns missing
            ema_bull = dataframe.get('htf_ema_bias_bull', True)
            ema_bear = dataframe.get('htf_ema_bias_bear', True)
            struct_bull = dataframe.get('htf_struct_bias_bull', True)
            struct_bear = dataframe.get('htf_struct_bias_bear', True)

            if htf_mode == 'EMA':
                htf_bias_bull = ema_bull
                htf_bias_bear = ema_bear
            elif htf_mode == 'Structure':
                htf_bias_bull = struct_bull
                htf_bias_bear = struct_bear
                # Optional: Add PD Array condition
                # htf_bias_bull = struct_bull & dataframe.get('is_discount_htf_pd', True)
                # htf_bias_bear = struct_bear & dataframe.get('is_premium_htf_pd', True)
            elif htf_mode == 'Both':
                htf_bias_bull = ema_bull & struct_bull
                htf_bias_bear = ema_bear & struct_bear
            else: # Default to True if mode is somehow invalid
                 htf_bias_bull = True
                 htf_bias_bear = True

        else: # If inf_high is empty
            # logger.warning(f"Could not load informative timeframe {inf_tf_high}. HTF Bias disabled.")
            htf_bias_bull = True
            htf_bias_bear = True

        dataframe['htf_bias_bull_final'] = htf_bias_bull
        dataframe['htf_bias_bear_final'] = htf_bias_bear


        # --- Final Signal Columns (Initialize) ---
        dataframe['enter_long_signal'] = False
        dataframe['enter_short_signal'] = False
        dataframe['exit_long_signal'] = False
        dataframe['exit_short_signal'] = False

        # Optional: Print dataframe columns for debugging
        # print(dataframe.columns)
        # print(dataframe.tail())

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:

        if not self.use_entry_signal:
            dataframe['enter_long'] = 0
            dataframe['enter_short'] = 0
            return dataframe

        # --- Conditions ---
        # Apply HTF Bias Filter if enabled
        # Use .get for safety in case column calculation failed
        htf_filter_long = True if not self.use_htf_bias_filter.value else dataframe.get('htf_bias_bull_final', True)
        htf_filter_short = True if not self.use_htf_bias_filter.value else dataframe.get('htf_bias_bear_final', True)

        # Apply POI Mitigation Filter if enabled
        # Use .get for safety
        poi_filter_long_ob = True if not self.prioritize_unmitigated_poi.value else ~dataframe.get('ob_bull_mitigated_recent', False)
        poi_filter_short_ob = True if not self.prioritize_unmitigated_poi.value else ~dataframe.get('ob_bear_mitigated_recent', False)
        poi_filter_long_fvg = True if not self.prioritize_unmitigated_poi.value else ~dataframe.get('fvg_bull_mitigated_recent', False)
        poi_filter_short_fvg = True if not self.prioritize_unmitigated_poi.value else ~dataframe.get('fvg_bear_mitigated_recent', False)

        # --- Base Entry Logic ---
        # Use .get for safe access to potentially missing columns

        # Long Entry 1: OB Mitigation Entry
        enter_long_ob = (
            dataframe.get('is_active_kz', False) &
            dataframe.get('can_buy_zone', True) &
            htf_filter_long &
            poi_filter_long_ob &
            (dataframe.get('choch_bullish', pd.Series(False, index=dataframe.index)).rolling(3, min_periods=1).sum() > 0) & # Ensure rolling on Series
            dataframe.get('ob_bull_mitigated_recent', False)
        )
        dataframe.loc[enter_long_ob, 'enter_long_signal'] = True

        # Long Entry 2: FVG Entry
        enter_long_fvg = (
            dataframe.get('is_active_kz', False) &
            dataframe.get('can_buy_zone', True) &
            htf_filter_long &
            poi_filter_long_fvg &
            (dataframe.get('bos_bullish', pd.Series(False, index=dataframe.index)).rolling(5, min_periods=1).sum() > 0) & # Ensure rolling on Series
            dataframe.get('price_near_fvg_bull', False) &
            dataframe.get('last_fvg_bull_low', pd.Series(np.nan, index=dataframe.index)).notna().shift(1, fill_value=False) # Ensure shift on Series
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
            # Ensure comparison is valid even if recent_low_for_sb is NaN
            sweep_low_for_sb = recent_low_for_sb.notna() & \
                               ((dataframe['low'] < recent_low_for_sb) & (dataframe['close'] > recent_low_for_sb))
            sweep_low_for_sb = sweep_low_for_sb.rolling(3, min_periods=1).sum() > 0

            enter_long_sb = (
                dataframe.get('is_silver_bullet_time', False) &
                htf_filter_long &
                sweep_low_for_sb &
                dataframe.get('is_fvg_bull', False) &
                poi_filter_long_fvg &
                dataframe.get('price_near_fvg_bull', False)
            )
            dataframe.loc[enter_long_sb, 'enter_long_signal'] = True

        # --- Short Entry Logic (Mirrored) ---

        # Short Entry 1: OB Mitigation Entry
        enter_short_ob = (
            dataframe.get('is_active_kz', False) &
            dataframe.get('can_sell_zone', True) &
            htf_filter_short &
            poi_filter_short_ob &
            (dataframe.get('choch_bearish', pd.Series(False, index=dataframe.index)).rolling(3, min_periods=1).sum() > 0) & # Ensure rolling on Series
            dataframe.get('ob_bear_mitigated_recent', False)
        )
        dataframe.loc[enter_short_ob, 'enter_short_signal'] = True

        # Short Entry 2: FVG Entry
        enter_short_fvg = (
            dataframe.get('is_active_kz', False) &
            dataframe.get('can_sell_zone', True) &
            htf_filter_short &
            poi_filter_short_fvg &
            (dataframe.get('bos_bearish', pd.Series(False, index=dataframe.index)).rolling(5, min_periods=1).sum() > 0) & # Ensure rolling on Series
            dataframe.get('price_near_fvg_bear', False) &
            dataframe.get('last_fvg_bear_high', pd.Series(np.nan, index=dataframe.index)).notna().shift(1, fill_value=False) # Ensure shift on Series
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
            # Ensure comparison is valid even if recent_high_for_sb is NaN
            sweep_high_for_sb = recent_high_for_sb.notna() & \
                                ((dataframe['high'] > recent_high_for_sb) & (dataframe['close'] < recent_high_for_sb))
            sweep_high_for_sb = sweep_high_for_sb.rolling(3, min_periods=1).sum() > 0

            enter_short_sb = (
                dataframe.get('is_silver_bullet_time', False) &
                htf_filter_short &
                sweep_high_for_sb &
                dataframe.get('is_fvg_bear', False) &
                poi_filter_short_fvg &
                dataframe.get('price_near_fvg_bear', False)
            )
            dataframe.loc[enter_short_sb, 'enter_short_signal'] = True

        # --- Final Assignments ---
        # Ensure signals are boolean Series before logical AND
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

        # Exit 1: Opposing structure shift (Invalidation)
        # Use .get for safe access
        if self.exit_on_opposing_structure.value:
            choch_bearish = dataframe.get('choch_bearish', False)
            bos_bearish = dataframe.get('bos_bearish', False)
            choch_bullish = dataframe.get('choch_bullish', False)
            bos_bullish = dataframe.get('bos_bullish', False)

            # Ensure these are Series before combining
            if isinstance(choch_bearish, bool): choch_bearish = pd.Series(choch_bearish, index=dataframe.index)
            if isinstance(bos_bearish, bool): bos_bearish = pd.Series(bos_bearish, index=dataframe.index)
            if isinstance(choch_bullish, bool): choch_bullish = pd.Series(choch_bullish, index=dataframe.index)
            if isinstance(bos_bullish, bool): bos_bullish = pd.Series(bos_bullish, index=dataframe.index)

            exit_long_signal = exit_long_signal | choch_bearish | bos_bearish
            exit_short_signal = exit_short_signal | choch_bullish | bos_bullish

        # Exit 2: Take Profit based on Liquidity Targets
        # Use .get for safe access
        if self.exit_use_custom_tp.value and self.exit_tp_target_liq.value != 'none':
            tp_target = self.exit_tp_target_liq.value
            # Ensure ATR exists and is valid before using for TP distance
            valid_atr = dataframe.get('atr', pd.Series(0.0001, index=dataframe.index)).fillna(0.0001)
            tp_near_dist = valid_atr * self.exit_tp_nearness_factor.value

            # FIX AttributeError: Initialize targets as Series
            target_session_high = pd.Series(False, index=dataframe.index)
            target_pdh = pd.Series(False, index=dataframe.index)
            target_session_low = pd.Series(False, index=dataframe.index)
            target_pdl = pd.Series(False, index=dataframe.index)

            session_high = dataframe.get('session_high', pd.Series(np.nan, index=dataframe.index))
            pdh = dataframe.get('pdh', pd.Series(np.nan, index=dataframe.index))
            session_low = dataframe.get('session_low', pd.Series(np.nan, index=dataframe.index))
            pdl = dataframe.get('pdl', pd.Series(np.nan, index=dataframe.index))

            # Long TP Targets
            if tp_target in ['session', 'both'] and session_high.notna().any():
                 # Calculation result is already a Series
                 target_session_high = dataframe['high'] >= (session_high - tp_near_dist)
            if tp_target in ['pdlh', 'both'] and pdh.notna().any():
                 # Calculation result is already a Series
                 target_pdh = dataframe['high'] >= (pdh - tp_near_dist)
            # Combine Series safely using | operator (already handles NaNs implicitly as False in boolean context)
            exit_long_signal = exit_long_signal | target_session_high | target_pdh


            # Short TP Targets
            if tp_target in ['session', 'both'] and session_low.notna().any():
                 # Calculation result is already a Series
                 target_session_low = dataframe['low'] <= (session_low + tp_near_dist)
            if tp_target in ['pdlh', 'both'] and pdl.notna().any():
                 # Calculation result is already a Series
                 target_pdl = dataframe['low'] <= (pdl + tp_near_dist)
            # Combine Series safely
            exit_short_signal = exit_short_signal | target_session_low | target_pdl


        # --- Final Assignments ---
        dataframe['exit_long'] = exit_long_signal.astype('int')
        dataframe['exit_short'] = exit_short_signal.astype('int')

        return dataframe

    # --- Custom Stoploss (No changes needed here for reported errors) ---
    def custom_stoploss(self, pair: str, trade: 'Trade', current_time: datetime,
                        current_rate: float, current_profit: float, **kwargs) -> float:

        if not self.use_custom_stoploss:
            return -1 # Use standard stoploss

        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            # logger.warning(f"Analyzed dataframe empty for {pair} in custom_stoploss.")
            return -1 # Fallback if dataframe is empty

        # --- Robustly find index for current candle ---
        try:
            current_candle_idx_loc = dataframe.index.get_indexer([current_time], method='pad')[0]
            if current_candle_idx_loc < 0 or current_candle_idx_loc >= len(dataframe):
                # logger.warning(f"Current candle index out of bounds for {pair} at {current_time}.")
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

    def informative_pairs(self):
        # get access to all pairs available in whitelist.
        pairs = self.dp.current_whitelist()
        # Assign tf to each pair so they can be downloaded and cached for strategy.
        informative_pairs = [(pair, self.timeframe_space.value) for pair in pairs]
        informative_pairs += [(pair, self.inf_tf_mid.value) for pair in pairs]
        informative_pairs += [(pair, self.inf_tf_high.value) for pair in pairs]
        informative_pairs += [(pair, '1d') for pair in pairs]
        return informative_pairs