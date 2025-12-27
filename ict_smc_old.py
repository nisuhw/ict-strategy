# --- Imports ---
import numpy as np
import pandas as pd
import pandas_ta as pta
from pandas import DataFrame, Series
from datetime import datetime, time, timedelta

# Freqtrade specific imports
from freqtrade.strategy import (IStrategy, CategoricalParameter, DecimalParameter, 
                                IntParameter, RealParameter, merge_informative_pair)
from freqtrade.persistence import Trade
from freqtrade.exchange import timeframe_to_prev_date

# --- Strategy Class ---
class UltimateSMCStrategyUTC_old(IStrategy):
    """
    ICT/SMC Strategy for Freqtrade using fixed UTC Kill Zones.
    Focuses on: MTFA, Liquidity Grabs, OBs, FVGs, Market Structure, Kill Zones
    Hyperoptable parameters for tuning core SMC concepts.
    Assumes Freqtrade server runs in UTC.

    Author: Gemini AI (Conceptual Implementation)
    Version: 0.4 - Fixed use_entry/exit_signal config validation error
    """

    # --- Strategy Configuration ---
    INTERFACE_VERSION = 3 
    
    # --- Base Strategy Settings (Not Hyperoptable Here) ---
    # These flags tell freqtrade whether to call the corresponding methods
    process_only_new_candles = True # Recommended for performance
    use_entry_signal = True  # Set as plain boolean
    use_exit_signal = True   # Set as plain boolean
    use_custom_stoploss = True # Enable custom stoploss function call
    
    # --- ROI Configuration ---
    minimal_roi = {"0": 100.0} # Disable time-based ROI

    # --- Stoploss Configuration ---
    stoploss = -0.10 # Default fallback stoploss (required but may be overridden)

    # --- Trailing Stoploss Configuration ---
    # Keep trailing stop as an optional safety net, tunable via hyperopt if desired,
    # but the primary mechanism here relies on custom SL and potentially custom exits.
    # Let's make the trailing stop itself hyperoptable.
    # trailing_stop = False # Default, let hyperopt enable if useful

    # --- Timeframe Configuration ---
    timeframe = '5m' # Default execution timeframe, hyperoptable

    # --- Data Configuration ---
    startup_candle_count: int = 200 # Ensure enough data

    # --- Kill Zone Definitions (Fixed UTC based on NY EDT = UTC-4, as of April 2025) ---
    # These are fixed based on ICT principles and current DST. Not hyperoptable.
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
    informative_tf_high_options = ['4h', '6h', '8h', '12h', '1d']
    inf_tf_mid = CategoricalParameter(informative_tf_mid_options, default='1h', space='buy', optimize=True, load=True)
    inf_tf_high = CategoricalParameter(informative_tf_high_options, default='4h', space='buy', optimize=True, load=True)

    # General Toggles & Filters
    use_htf_bias_filter = CategoricalParameter([True, False], default=True, space='buy', optimize=True, load=True) # Filter entries by HTF bias
    htf_ema_len = IntParameter(20, 100, default=50, space='buy', optimize=True, load=True) # EMA length for HTF bias calculation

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

    # --- PD Array (Premium/Discount) ---
    pd_array_lookback = IntParameter(20, 200, default=60, space='buy', optimize=True, load=True) 
    pd_zone_entry = CategoricalParameter(['discount', 'premium', 'both'], default='both', space='buy', optimize=True, load=True) 

    # --- Specific Setups ---
    enable_silver_bullet = CategoricalParameter([True, False], default=True, space='buy', optimize=True, load=True)
    silver_bullet_liq_lookback = IntParameter(3, 24, default=10, space='buy', optimize=True, load=True) 

    # --- Exits ---
    # Toggle for custom exit logic based on structure shift
    exit_on_opposing_structure = CategoricalParameter([True, False], default=True, space='sell', optimize=True, load=True)
    # exit_target_htf_poi_factor = DecimalParameter(1.0, 5.0, default=2.0, space='sell', optimize=True, load=True) # Removed, complex/less reliable

    # --- Custom Stoploss ---
    sl_buffer_atr_factor = DecimalParameter(0.1, 1.5, default=0.5, space='buy', optimize=True, load=True) 

    # --- Method Definitions (populate_indicators, etc.) ---

    # Override trailing stop settings with optimized values
    trailing_stop = trailing_stop_enabled.value
    trailing_stop_positive = trailing_stop_positive_opt.value
    trailing_stop_positive_offset = trailing_stop_positive_offset_opt.value
    trailing_only_offset_is_reached = trailing_only_offset_is_reached_opt.value

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # --- Inside populate_indicators function ---

        # -- Make parameters accessible --
        # Ensure hyperoptable parameters are accessed via .value
        inf_tf_mid = self.inf_tf_mid.value
        inf_tf_high = self.inf_tf_high.value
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
        htf_ema_len = self.htf_ema_len.value

        # -- Get Informative Timeframes --
        # Fetch the dataframes first
        inf_mid = self.dp.get_pair_dataframe(pair=metadata['pair'], timeframe=inf_tf_mid)
        inf_high = self.dp.get_pair_dataframe(pair=metadata['pair'], timeframe=inf_tf_high)

        # --- Calculate ATR (for relative sizing) ---
        dataframe['atr'] = pta.atr(dataframe['high'], dataframe['low'], dataframe['close'], length=14)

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
        try: # Using pandas-ta swings (preferred)
            swings = pta.swings(dataframe['close'], high=dataframe['high'], low=dataframe['low'], length=sw_lookback, threshold=0.01)
            dataframe['is_swing_high'] = swings['SWH'] == 1
            dataframe['is_swing_low'] = swings['SWL'] == 1
        except Exception: # Fallback if pta.swings fails
            center_lookback = sw_lookback // 2
            dataframe['pivot_high'] = dataframe['high'].rolling(window=sw_lookback*2+1, center=True).max()
            dataframe['pivot_low'] = dataframe['low'].rolling(window=sw_lookback*2+1, center=True).min()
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
        dataframe['bos_bullish'] = (dataframe['close'] > dataframe['last_swh_price'].shift(1)) & \
                                ((dataframe['high'] - dataframe['last_swh_price'].shift(1)) > displacement_threshold)
        dataframe['bos_bearish'] = (dataframe['close'] < dataframe['last_swl_price'].shift(1)) & \
                                ((dataframe['last_swl_price'].shift(1) - dataframe['low']) > displacement_threshold)
        internal_lookback = max(3, sw_lookback // 2)
        dataframe['internal_low'] = dataframe['low'].rolling(internal_lookback).min()
        dataframe['internal_high'] = dataframe['high'].rolling(internal_lookback).max()
        dataframe['choch_bullish'] = (dataframe['close'] > dataframe['internal_high'].shift(1)) & \
                                    (dataframe['is_swing_low'].rolling(internal_lookback*2).sum().shift(1) > 0) & \
                                    (dataframe['bos_bullish'] == False)
        dataframe['choch_bearish'] = (dataframe['close'] < dataframe['internal_low'].shift(1)) & \
                                    (dataframe['is_swing_high'].rolling(internal_lookback*2).sum().shift(1) > 0) & \
                                    (dataframe['bos_bearish'] == False)

        # --- Fair Value Gaps (FVGs) ---
        fvg_min_size = dataframe['atr'] * fvg_min_size_atr_factor
        dataframe['fvg_bull_high'] = dataframe['high'].shift(2)
        dataframe['fvg_bull_low'] = dataframe['low'].shift(0)
        dataframe['is_fvg_bull'] = (dataframe['fvg_bull_low'] > dataframe['fvg_bull_high']) & \
                                ((dataframe['fvg_bull_low'] - dataframe['fvg_bull_high']) > fvg_min_size)
        dataframe.loc[~dataframe['is_fvg_bull'], ['fvg_bull_high', 'fvg_bull_low']] = np.nan
        dataframe['fvg_bull_ce'] = (dataframe['fvg_bull_high'] + dataframe['fvg_bull_low']) / 2
        dataframe['last_fvg_bull_high'] = dataframe['fvg_bull_high'].bfill().ffill()
        dataframe['last_fvg_bull_low'] = dataframe['fvg_bull_low'].bfill().ffill()
        dataframe['last_fvg_bull_ce'] = dataframe['fvg_bull_ce'].bfill().ffill()
        dataframe['fvg_bear_low'] = dataframe['low'].shift(2)
        dataframe['fvg_bear_high'] = dataframe['high'].shift(0)
        dataframe['is_fvg_bear'] = (dataframe['fvg_bear_high'] < dataframe['fvg_bear_low']) & \
                                ((dataframe['fvg_bear_low'] - dataframe['fvg_bear_high']) > fvg_min_size)
        dataframe.loc[~dataframe['is_fvg_bear'], ['fvg_bear_low', 'fvg_bear_high']] = np.nan
        dataframe['fvg_bear_ce'] = (dataframe['fvg_bear_low'] + dataframe['fvg_bear_high']) / 2
        dataframe['last_fvg_bear_low'] = dataframe['fvg_bear_low'].bfill().ffill()
        dataframe['last_fvg_bear_high'] = dataframe['fvg_bear_high'].bfill().ffill()
        dataframe['last_fvg_bear_ce'] = dataframe['fvg_bear_ce'].bfill().ffill()
        near_factor = fvg_check_nearness_factor
        dataframe['price_near_fvg_bull'] = (dataframe['low'] <= dataframe['last_fvg_bull_low'] * (1 + near_factor)) & \
                                        (dataframe['high'] >= dataframe['last_fvg_bull_high'] * (1 - near_factor))
        dataframe['price_near_fvg_bear'] = (dataframe['high'] >= dataframe['last_fvg_bear_high'] * (1 - near_factor)) & \
                                        (dataframe['low'] <= dataframe['last_fvg_bear_low'] * (1 + near_factor))

        # --- Order Blocks (OBs - Simplified) ---
        ob_displacement_threshold = dataframe['atr'] * ob_find_displacement_atr
        move_up = dataframe['high'] > dataframe['high'].shift(1) + ob_displacement_threshold
        is_down_candle = dataframe['close'] < dataframe['open']
        dataframe['is_ob_bull'] = is_down_candle.shift(1) & move_up
        dataframe['ob_bull_low'] = np.where(dataframe['is_ob_bull'], dataframe['low'].shift(1), np.nan)
        dataframe['ob_bull_high'] = np.where(dataframe['is_ob_bull'],
                                            dataframe['high'].shift(1) if ob_definition_mode == 'wick' else dataframe['open'].shift(1),
                                            np.nan)
        dataframe['last_ob_bull_low'] = dataframe['ob_bull_low'].bfill().ffill()
        dataframe['last_ob_bull_high'] = dataframe['ob_bull_high'].bfill().ffill()
        move_down = dataframe['low'] < dataframe['low'].shift(1) - ob_displacement_threshold
        is_up_candle = dataframe['close'] > dataframe['open']
        dataframe['is_ob_bear'] = is_up_candle.shift(1) & move_down
        dataframe['ob_bear_low'] = np.where(dataframe['is_ob_bear'],
                                            dataframe['low'].shift(1) if ob_definition_mode == 'wick' else dataframe['open'].shift(1),
                                            np.nan)
        dataframe['ob_bear_high'] = np.where(dataframe['is_ob_bear'], dataframe['high'].shift(1), np.nan)
        dataframe['last_ob_bear_low'] = dataframe['ob_bear_low'].bfill().ffill()
        dataframe['last_ob_bear_high'] = dataframe['ob_bear_high'].bfill().ffill()
        mit_candles = ob_mitigation_check_candles
        dataframe['ob_bull_mitigated_recent'] = dataframe['low'].rolling(mit_candles).min() <= dataframe['last_ob_bull_high'].shift(1)
        dataframe['ob_bear_mitigated_recent'] = dataframe['high'].rolling(mit_candles).max() >= dataframe['last_ob_bear_low'].shift(1)

        # --- Liquidity Levels ---
        try:
            tf_minutes = int(self.timeframe[:-1])
        except ValueError:
            tf_minutes = 5
        session_candles = int(session_hours_lookback * (60 / tf_minutes))
        dataframe['session_high'] = dataframe['high'].rolling(session_candles, min_periods=session_candles//2).max().shift(1)
        dataframe['session_low'] = dataframe['low'].rolling(session_candles, min_periods=session_candles//2).min().shift(1)

        # --- Previous Day High/Low ---
        dataframe['pdh'] = np.nan
        dataframe['pdl'] = np.nan
        inf_1d = self.dp.get_pair_dataframe(pair=metadata['pair'], timeframe='1d')
        if not inf_1d.empty:
            inf_1d['pdh_inf'] = inf_1d['high'].shift(1)
            inf_1d['pdl_inf'] = inf_1d['low'].shift(1)
            try:
                temp_df = merge_informative_pair(dataframe, inf_1d[['date', 'pdh_inf', 'pdl_inf']],
                                                self.timeframe, '1d', ffill=True) # No suffix, append_timeframe defaults ok here
                if 'pdh_inf' in temp_df.columns: dataframe['pdh'] = temp_df['pdh_inf']
                if 'pdl_inf' in temp_df.columns: dataframe['pdl'] = temp_df['pdl_inf']
            except ValueError as e:
                print(f"Warning: Error merging '1d' informative timeframe for {metadata['pair']}: {e}. PDH/PDL might remain NaN.")

        # --- Liquidity Sweeps ---
        sweep_dist = dataframe['atr'] * liq_sweep_atr_factor
        dataframe['sweep_session_low'] = (dataframe['low'] < (dataframe['session_low'] - sweep_dist)) & \
                                        (dataframe['close'] > dataframe['session_low'])
        dataframe['sweep_pdl'] = False
        dataframe.loc[dataframe['pdl'].notna(), 'sweep_pdl'] = \
            (dataframe['low'] < (dataframe['pdl'] - sweep_dist)) & \
            (dataframe['close'] > dataframe['pdl'])
        dataframe['sweep_low'] = dataframe['sweep_session_low'] | dataframe['sweep_pdl']
        dataframe['sweep_session_high'] = (dataframe['high'] > (dataframe['session_high'] + sweep_dist)) & \
                                        (dataframe['close'] < dataframe['session_high'])
        dataframe['sweep_pdh'] = False
        dataframe.loc[dataframe['pdh'].notna(), 'sweep_pdh'] = \
            (dataframe['high'] > (dataframe['pdh'] + sweep_dist)) & \
            (dataframe['close'] < dataframe['pdh'])
        dataframe['sweep_high'] = dataframe['sweep_session_high'] | dataframe['sweep_pdh']

        # --- Premium/Discount Array ---
        pd_range_high = dataframe['high'].rolling(pd_array_lookback, min_periods=pd_array_lookback//2).max()
        pd_range_low = dataframe['low'].rolling(pd_array_lookback, min_periods=pd_array_lookback//2).min()
        dataframe['pd_midpoint'] = (pd_range_high + pd_range_low) / 2
        dataframe['is_discount'] = dataframe['close'] < dataframe['pd_midpoint']
        dataframe['is_premium'] = dataframe['close'] > dataframe['pd_midpoint']
        can_buy_zone = True
        if pd_zone_entry == 'discount': can_buy_zone = dataframe['is_discount']
        elif pd_zone_entry == 'premium': can_buy_zone = False
        dataframe['can_buy_zone'] = can_buy_zone
        can_sell_zone = True
        if pd_zone_entry == 'premium': can_sell_zone = dataframe['is_premium']
        elif pd_zone_entry == 'discount': can_sell_zone = False
        dataframe['can_sell_zone'] = can_sell_zone

        # --- Higher Timeframe Bias ---
        # Merge HTF data first, explicitly setting append_timeframe=False when using suffix
        try:
            if not inf_mid.empty:
                # FIX: Add append_timeframe=False
                dataframe = merge_informative_pair(dataframe, inf_mid, self.timeframe, inf_tf_mid,
                                                    ffill=True, suffix=f'_{inf_tf_mid}', append_timeframe=False)
        except ValueError as e:
            # This warning might still appear if other issues occur, but the specific error should be gone
            print(f"Warning: Could not merge informative timeframe {inf_tf_mid}. Error: {e}")
        try:
            if not inf_high.empty:
                # FIX: Add append_timeframe=False
                dataframe = merge_informative_pair(dataframe, inf_high, self.timeframe, inf_tf_high,
                                                    ffill=True, suffix=f'_{inf_tf_high}', append_timeframe=False)
        except ValueError as e:
            # This warning might still appear if other issues occur, but the specific error should be gone
            print(f"Warning: Could not merge informative timeframe {inf_tf_high}. Error: {e}")

        # Calculate HTF EMA for bias (check if column exists after merge attempt)
        # This part relies on the suffix being correctly applied now
        htf_close_col = f'close_{inf_tf_high}'
        htf_ema_col = f'ema_{htf_ema_len}_{inf_tf_high}'

        # Ensure the column exists and has enough data before calculating EMA
        if htf_close_col in dataframe.columns and dataframe[htf_close_col].notna().sum() > htf_ema_len:
            dataframe[htf_ema_col] = pta.ema(dataframe[htf_close_col], length=htf_ema_len)
            dataframe['htf_bias_bull'] = dataframe['close'] > dataframe[htf_ema_col]
            dataframe['htf_bias_bear'] = dataframe['close'] < dataframe[htf_ema_col]
            # Handle potential NaNs at the beginning of EMA calculation using fillna
            dataframe['htf_bias_bull'] = dataframe['htf_bias_bull'].fillna(True)
            dataframe['htf_bias_bear'] = dataframe['htf_bias_bear'].fillna(True)
        else: # Fallback if HTF data/column is missing or insufficient after merge attempt
            # print(f"Warning: HTF close column '{htf_close_col}' not found or insufficient data after merge attempt. Disabling HTF bias.")
            dataframe['htf_bias_bull'] = True # No bias filter applied
            dataframe['htf_bias_bear'] = True # No bias filter applied

        # --- Final Signal Columns (Initialize) ---
        dataframe['enter_long_signal'] = False
        dataframe['enter_short_signal'] = False
        dataframe['exit_long_signal'] = False
        dataframe['exit_short_signal'] = False

        return dataframe

        # --- (End of populate_indicators function) ---
        


    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        
        # Check the class attribute - if False, skip all entry logic
        if not self.use_entry_signal: 
             dataframe['enter_long'] = 0
             dataframe['enter_short'] = 0
             return dataframe
            
        # --- Conditions ---
        # Apply HTF Bias Filter if enabled (using the hyperoptable param .value)
        htf_filter_long = True if not self.use_htf_bias_filter.value else dataframe['htf_bias_bull']
        htf_filter_short = True if not self.use_htf_bias_filter.value else dataframe['htf_bias_bear']

        # --- Base Entry Logic ---
        
        # Long Entry 1: OB Mitigation Entry
        enter_long_ob = (
            dataframe['is_active_kz'] &
            dataframe['can_buy_zone'] &
            htf_filter_long &
            (dataframe['choch_bullish'].rolling(3).sum() > 0) & # Recent bullish structure shift
            dataframe['ob_bull_mitigated_recent'] 
        )
        dataframe.loc[enter_long_ob, 'enter_long_signal'] = True

        # Long Entry 2: FVG Entry
        enter_long_fvg = (
            dataframe['is_active_kz'] &
            dataframe['can_buy_zone'] &
            htf_filter_long &
            (dataframe['bos_bullish'].rolling(5).sum() > 0) & # Preferably after a BOS confirms trend
            dataframe['price_near_fvg_bull'] &
            dataframe['last_fvg_bull_low'].notna().shift(1) # Ensure FVG exists before entry
        )
        dataframe.loc[enter_long_fvg, 'enter_long_signal'] = True

        # Long Entry 3: Liquidity Sweep Entry (Turtle Soup)
        enter_long_sweep = (
            dataframe['is_active_kz'] &
            htf_filter_long &
            dataframe['sweep_low'] &
            dataframe['choch_bullish'] 
        )
        dataframe.loc[enter_long_sweep, 'enter_long_signal'] = True

        # Long Entry 4: Silver Bullet Long
        if self.enable_silver_bullet.value:
            sb_liq_lookback = self.silver_bullet_liq_lookback.value
            recent_low_for_sb = dataframe['low'].rolling(sb_liq_lookback).min().shift(1)
            # Check sweep during SB time or just before
            sweep_low_for_sb = ((dataframe['low'] < recent_low_for_sb) & (dataframe['close'] > recent_low_for_sb)).rolling(3).sum() > 0 
            
            enter_long_sb = (
                dataframe['is_silver_bullet_time'] &
                htf_filter_long &
                sweep_low_for_sb & # Sweep of recent low near SB time
                dataframe['is_fvg_bull'] & # FVG formed after sweep
                dataframe['price_near_fvg_bull'] # Entry on pullback
            )
            dataframe.loc[enter_long_sb, 'enter_long_signal'] = True
            
        # --- Short Entry Logic (Mirrored) ---

        # Short Entry 1: OB Mitigation Entry
        enter_short_ob = (
            dataframe['is_active_kz'] &
            dataframe['can_sell_zone'] &
            htf_filter_short &
            (dataframe['choch_bearish'].rolling(3).sum() > 0) & # Recent bearish structure shift
            dataframe['ob_bear_mitigated_recent'] 
        )
        dataframe.loc[enter_short_ob, 'enter_short_signal'] = True

        # Short Entry 2: FVG Entry
        enter_short_fvg = (
            dataframe['is_active_kz'] &
            dataframe['can_sell_zone'] &
            htf_filter_short &
            (dataframe['bos_bearish'].rolling(5).sum() > 0) & # Preferably after a BOS
            dataframe['price_near_fvg_bear'] &
            dataframe['last_fvg_bear_high'].notna().shift(1) # Ensure FVG exists
        )
        dataframe.loc[enter_short_fvg, 'enter_short_signal'] = True

        # Short Entry 3: Liquidity Sweep Entry (Turtle Soup)
        enter_short_sweep = (
            dataframe['is_active_kz'] &
            htf_filter_short &
            dataframe['sweep_high'] &
            dataframe['choch_bearish'] 
        )
        dataframe.loc[enter_short_sweep, 'enter_short_signal'] = True
        
        # Short Entry 4: Silver Bullet Short
        if self.enable_silver_bullet.value:
            sb_liq_lookback = self.silver_bullet_liq_lookback.value
            recent_high_for_sb = dataframe['high'].rolling(sb_liq_lookback).max().shift(1)
            sweep_high_for_sb = ((dataframe['high'] > recent_high_for_sb) & (dataframe['close'] < recent_high_for_sb)).rolling(3).sum() > 0
            
            enter_short_sb = (
                dataframe['is_silver_bullet_time'] &
                htf_filter_short &
                sweep_high_for_sb & # Sweep of recent high near SB time
                dataframe['is_fvg_bear'] & # FVG formed after sweep
                dataframe['price_near_fvg_bear'] # Entry on pullback
            )
            dataframe.loc[enter_short_sb, 'enter_short_signal'] = True

        # --- Final Assignments ---
        # Ensure only one signal per candle (optional, depends on preference)
        dataframe.loc[dataframe['enter_long_signal'] & dataframe['enter_short_signal'], ['enter_long_signal', 'enter_short_signal']] = False 

        dataframe['enter_long'] = dataframe['enter_long_signal'].astype('int')
        dataframe['enter_short'] = dataframe['enter_short_signal'].astype('int')

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        
        # Check the class attribute - if False, skip all exit logic
        if not self.use_exit_signal: 
            dataframe['exit_long'] = 0
            dataframe['exit_short'] = 0
            return dataframe

        # --- Exit Conditions (Using hyperoptable parameters via .value) ---
        exit_long_signal = pd.Series(False, index=dataframe.index)
        exit_short_signal = pd.Series(False, index=dataframe.index)

        # Exit on opposing structure shift (if enabled via hyperopt)
        if self.exit_on_opposing_structure.value:
            exit_long_signal = exit_long_signal | dataframe['choch_bearish'] | dataframe['bos_bearish']
            exit_short_signal = exit_short_signal | dataframe['choch_bullish'] | dataframe['bos_bullish']

        # --- Final Assignments ---
        dataframe['exit_long'] = exit_long_signal.astype('int')
        dataframe['exit_short'] = exit_short_signal.astype('int')
        
        return dataframe

    # --- Custom Stoploss ---
    def custom_stoploss(self, pair: str, trade: 'Trade', current_time: datetime,
                        current_rate: float, current_profit: float, **kwargs) -> float:

        # Check the class attribute - if False, use standard stoploss
        if not self.use_custom_stoploss:
             return -1 # Return -1 to use standard stoploss configuration

        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty: return -1

        # --- Robustly find index for current candle ---
        # Use 'pad' to get the latest candle at or before current_time
        try:
            current_candle_idx_loc = dataframe.index.get_indexer([current_time], method='pad')[0]
            # Ensure index is within bounds
            if current_candle_idx_loc < 0 or current_candle_idx_loc >= len(dataframe):
                return -1
            candle = dataframe.iloc[current_candle_idx_loc]
        except Exception as e:
            # Log error or handle potential issues finding current candle index
            # print(f"Error finding current candle index for time {current_time}: {e}")
            return -1 # Fallback if lookup fails

        # --- Robustly find index for the entry candle ---
        try:
            # Use 'pad' or 'ffill' to find the index of the candle active at or just before trade open time
            entry_candle_idx_loc = dataframe.index.get_indexer([trade.open_date_utc], method='pad')[0]
            # Ensure index is valid
            if entry_candle_idx_loc < 0:
                # This might happen if trade opened before the start of the loaded dataframe history
                # print(f"Warning: Entry time {trade.open_date_utc} is before dataframe start for trade {trade.id}.")
                return -1 # Fallback needed
        except Exception as e:
            # Log error or handle potential issues finding entry candle index
            # print(f"Error finding entry candle index for trade {trade.id} opened at {trade.open_date_utc}: {e}")
            return -1 # Fallback to default stoploss

        # --- Get Data from Entry Candle for SL Calculation ---
        try:
            entry_candle = dataframe.iloc[entry_candle_idx_loc]
            # Need ATR at the entry time for buffer calculation
            entry_atr = entry_candle.get('atr') # Use .get for safety
            if pd.isna(entry_atr): entry_atr = candle.get('atr', 0.01) # Fallback to current ATR if entry ATR is NaN
            if pd.isna(entry_atr): entry_atr = 0.01 # Final fallback if current ATR is also NaN
        except IndexError:
            # This should theoretically not happen if idx_loc is valid, but handle defensively
            # print(f"IndexError getting entry candle data at index {entry_candle_idx_loc}")
            return -1 # Fallback

        atr_buffer = entry_atr * self.sl_buffer_atr_factor.value

        # Determine structure point based on trade direction using the *entry* candle's data
        sl_price = 0
        if trade.is_short:
            # SL above relevant high (e.g., last swing high known *at entry*, or entry candle high)
            structure_high = entry_candle.get('last_swh_price') # Use last swing high known at entry candle
            if pd.isna(structure_high): structure_high = entry_candle.get('high', current_rate + atr_buffer) # Fallback to entry candle high
            sl_price = structure_high + atr_buffer
        else: # Long trade
            # SL below relevant low (e.g., last swing low known *at entry*, or entry candle low)
            structure_low = entry_candle.get('last_swl_price') # Use last swing low known at entry candle
            if pd.isna(structure_low): structure_low = entry_candle.get('low', current_rate - atr_buffer) # Fallback to entry candle low
            sl_price = structure_low - atr_buffer

        # --- Validate and Return Stoploss ---
        if sl_price > 0:
            # Convert absolute price to relative stoploss value (negative value)
            stoploss_pct = (sl_price / current_rate) - 1.0 if trade.is_short else 1.0 - (sl_price / current_rate)

            # Sanity check: Do not set SL that would cause immediate exit
            # If SL is already breached by current rate, return initial stoploss value (-1 signifies using config value)
            # Or adjust slightly beyond current rate if that's preferred (more complex)
            if trade.is_short and sl_price < current_rate:
                # print(f"Calculated SL {sl_price} already below current rate {current_rate} for short trade {trade.id}. Using default SL.")
                return -1
            if not trade.is_short and sl_price > current_rate:
                # print(f"Calculated SL {sl_price} already above current rate {current_rate} for long trade {trade.id}. Using default SL.")
                return -1

            # Return the calculated stoploss relative percentage (negative value)
            return -abs(stoploss_pct)
        else:
            # Fallback if calculation failed (e.g., structure points were NaN and fallbacks failed)
            # print(f"Stoploss calculation failed for trade {trade.id}. Using default SL.")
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