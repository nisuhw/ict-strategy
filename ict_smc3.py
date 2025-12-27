# --- Imports ---
import logging
from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd
import pandas_ta as pta
from pandas import DataFrame, Series  # type: ignore

from freqtrade.persistence import Trade

# Freqtrade specific imports
from freqtrade.strategy import (
    CategoricalParameter,
    DecimalParameter,
    IntParameter,  # merge_informative_pair is not explicitly needed with @informative
    IStrategy,
    RealParameter,
    informative,
)


# from freqtrade.exchange import timeframe_to_prev_date # Not used in this version

# --- Logging ---
# Optional: Configure logging
# logger = logging.getLogger(__name__)
# logger.setLevel(logging.INFO)


# --- Strategy Class ---
class UltimateSMCStrategyUTCInformative3(IStrategy):
    """
    ICT/SMC Strategy for Freqtrade using fixed UTC Kill Zones and @informative decorator.
    Focuses on: MTFA, Liquidity Grabs, OBs, FVGs, Market Structure, Kill Zones
    Hyperoptable parameters for tuning core SMC concepts.
    Assumes Freqtrade server runs in UTC.

    Author: Gemini AI (Conceptual Implementation & Updates)
    Version: 0.7 - Updated default parameters from previous hyperopt results
    """

    # --- Strategy Configuration ---
    INTERFACE_VERSION = 3

    # --- Base Strategy Settings ---
    process_only_new_candles = True
    use_entry_signal = True
    use_exit_signal = True
    use_custom_stoploss = True

    # --- ROI Configuration ---
    # Updated from hyperopt results:
    # "roi": {
    #   "0": 0.244,
    #   "13": 0.051,
    #   "48": 0.018,
    #   "145": 0
    # },
    minimal_roi = {"0": 0.244, "13": 0.051, "48": 0.018, "145": 0}

    # --- Stoploss Configuration ---
    # Updated from hyperopt results: "stoploss": -0.215
    stoploss = -0.215  # Default, custom_stoploss will try to override

    # --- Timeframe Configuration ---
    # Execution Timeframe (Hyperoptable) - Assuming '5m' was used or is a good default
    # The hyperopt file doesn't specify the 'timeframe' directly, so we keep the existing options
    # and a reasonable default. If hyperopt ran on a specific timeframe, that could be set here.
    timeframe_options = ["1m", "3m", "5m", "15m"]
    timeframe = CategoricalParameter(
        timeframe_options, default="5m", space="buy", optimize=True, load=True
    ).value

    # Informative Timeframes
    inf_tf_daily = "1d"  # Fixed daily informative timeframe for PDH/PDL

    # --- Static strings for @informative decorators (required by Freqtrade) ---
    _inf_tf_15m_str = "15m"
    _inf_tf_30m_str = "30m"
    _inf_tf_1h_str = "1h"
    _inf_tf_2h_str = "2h"
    _inf_tf_4h_str = "4h"

    # --- Data Configuration ---
    startup_candle_count: int = 200

    # --- Kill Zone Definitions (Fixed UTC) ---
    LONDON_KZ_START = time(6, 0)
    LONDON_KZ_END = time(9, 0)
    NY_KZ_START = time(11, 0)
    NY_KZ_END = time(14, 0)
    LONDON_CLOSE_KZ_START = time(14, 0)
    LONDON_CLOSE_KZ_END = time(16, 0)
    SILVER_BULLET_START = time(14, 0)
    SILVER_BULLET_END = time(15, 0)

    # --- Strategy Hyperoptable Parameters (Defaults Updated from ict_smc.json) ---

    # General Toggles & Filters (from "buy" section of JSON)
    # "use_htf_bias_filter": false
    use_htf_bias_filter = CategoricalParameter(
        [True, False], default=False, space="buy", optimize=True, load=True
    )
    # "htf_ema_len": 29
    htf_ema_len = IntParameter(20, 100, default=29, space="buy", optimize=True, load=True)
    # NEW: Selectable HTF for bias calculation - Defaulting to '1h' as a sensible start, hyperopt will tune this.
    # The JSON doesn't have this parameter, so we keep a reasonable default.
    selected_htf_for_bias = CategoricalParameter(
        [_inf_tf_15m_str, _inf_tf_30m_str, _inf_tf_1h_str, _inf_tf_2h_str, _inf_tf_4h_str],
        default=_inf_tf_1h_str,
        space="buy",
        optimize=True,
        load=True,
    )

    # Trailing Stop Hyperopt (from "sell" section of JSON)
    # "trailing_stop_enabled": false
    trailing_stop_enabled = CategoricalParameter(
        [True, False], default=False, space="sell", optimize=True, load=True
    )
    # "trailing_stop_positive_opt": 0.027
    trailing_stop_positive_opt = DecimalParameter(
        0.005, 0.05, default=0.027, decimals=3, space="sell", optimize=True, load=True
    )
    # "trailing_stop_positive_offset_opt": 0.023
    trailing_stop_positive_offset_opt = DecimalParameter(
        0.01, 0.1, default=0.023, decimals=3, space="sell", optimize=True, load=True
    )
    # "trailing_only_offset_is_reached_opt": true
    trailing_only_offset_is_reached_opt = CategoricalParameter(
        [True, False], default=True, space="sell", optimize=True, load=True
    )

    # --- Market Structure (BOS/CHoCH) (from "buy" section of JSON) ---
    # "structure_lookback": 6
    structure_lookback = IntParameter(5, 30, default=6, space="buy", optimize=True, load=True)
    # "structure_displacement_atr_factor": 1.427
    structure_displacement_atr_factor = DecimalParameter(
        1.0, 3.0, default=1.427, space="buy", optimize=True, load=True
    )

    # --- Liquidity (from "buy" section of JSON) ---
    # "liq_sweep_atr_factor": 0.106
    liq_sweep_atr_factor = DecimalParameter(
        0.1, 1.0, default=0.106, space="buy", optimize=True, load=True
    )
    # "session_hours_lookback": 3
    session_hours_lookback = IntParameter(3, 12, default=3, space="buy", optimize=True, load=True)

    # --- Order Block (OB) (from "buy" section of JSON) ---
    # "ob_definition_mode": "body"
    ob_definition_mode = CategoricalParameter(
        ["wick", "body"], default="body", space="buy", optimize=True, load=True
    )
    # "ob_mitigation_check_candles": 9
    ob_mitigation_check_candles = IntParameter(
        1, 10, default=9, space="buy", optimize=True, load=True
    )
    # "ob_find_displacement_atr": 1.779
    ob_find_displacement_atr = DecimalParameter(
        1.0, 3.0, default=1.779, space="buy", optimize=True, load=True
    )

    # --- Fair Value Gap (FVG) (from "buy" section of JSON) ---
    # "fvg_check_nearness_factor": 0.001
    fvg_check_nearness_factor = DecimalParameter(
        0.0, 0.5, default=0.001, space="buy", optimize=True, load=True
    )
    # "fvg_min_size_atr_factor": 1.407
    fvg_min_size_atr_factor = DecimalParameter(
        0.1, 1.5, default=1.407, space="buy", optimize=True, load=True
    )

    # --- PD Array (Premium/Discount) (from "buy" section of JSON) ---
    # "pd_array_lookback": 40
    pd_array_lookback = IntParameter(20, 200, default=40, space="buy", optimize=True, load=True)
    # "pd_zone_entry": "discount"
    pd_zone_entry = CategoricalParameter(
        ["discount", "premium", "both"], default="discount", space="buy", optimize=True, load=True
    )

    # --- Specific Setups (from "buy" section of JSON) ---
    # "enable_silver_bullet": true
    enable_silver_bullet = CategoricalParameter(
        [True, False], default=True, space="buy", optimize=True, load=True
    )
    # "silver_bullet_liq_lookback": 19
    silver_bullet_liq_lookback = IntParameter(
        3, 24, default=19, space="buy", optimize=True, load=True
    )

    # --- Exits (from "sell" section of JSON) ---
    # "exit_on_opposing_structure": false
    exit_on_opposing_structure = CategoricalParameter(
        [True, False], default=False, space="sell", optimize=True, load=True
    )

    # --- Custom Stoploss (from "buy" section of JSON) ---
    # "sl_buffer_atr_factor": 0.885
    sl_buffer_atr_factor = DecimalParameter(
        0.1, 1.5, default=0.885, space="buy", optimize=True, load=True
    )

    # --- Method Definitions ---

    # Note: The global Freqtrade trailing stop settings from the JSON's top-level "trailing" section
    # (e.g., "trailing_stop": true, "trailing_stop_positive": 0.01)
    # will typically override these if `bot.config['trailing_stop']` is True in the bot's config.
    # The parameters below control the strategy's *own* internal trailing stop logic,
    # which is only active if `trailing_stop_enabled.value` is True.
    if trailing_stop_enabled.value:
        trailing_stop = True  # This refers to IStrategy.trailing_stop
        trailing_stop_positive = trailing_stop_positive_opt.value
        trailing_stop_positive_offset = trailing_stop_positive_offset_opt.value
        trailing_only_offset_is_reached = trailing_only_offset_is_reached_opt.value
    else:
        trailing_stop = False
        trailing_stop_positive = None
        trailing_stop_positive_offset = None
        trailing_only_offset_is_reached = None

    # --- Informative Indicator Calculations ---

    def _calculate_bias_indicators(self, dataframe: DataFrame, timeframe_suffix: str) -> DataFrame:
        htf_ema_len = self.htf_ema_len.value
        ema_col_name = f"ema_{htf_ema_len}_bias_source_{timeframe_suffix}"
        dataframe[ema_col_name] = pta.ema(dataframe["close"], length=htf_ema_len)
        dataframe[f"htf_bias_bull_source"] = dataframe["close"] > dataframe[ema_col_name]
        dataframe[f"htf_bias_bear_source"] = dataframe["close"] < dataframe[ema_col_name]
        dataframe[f"htf_bias_bull_source"] = dataframe[f"htf_bias_bull_source"].fillna(True)
        dataframe[f"htf_bias_bear_source"] = dataframe[f"htf_bias_bear_source"].fillna(True)
        return dataframe[["date", f"htf_bias_bull_source", f"htf_bias_bear_source"]]

    @informative(_inf_tf_15m_str)
    def populate_indicators_bias_15m(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return self._calculate_bias_indicators(dataframe, "15m")

    @informative(_inf_tf_30m_str)
    def populate_indicators_bias_30m(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return self._calculate_bias_indicators(dataframe, "30m")

    @informative(_inf_tf_1h_str)
    def populate_indicators_bias_1h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return self._calculate_bias_indicators(dataframe, "1h")

    @informative(_inf_tf_2h_str)
    def populate_indicators_bias_2h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return self._calculate_bias_indicators(dataframe, "2h")

    @informative(_inf_tf_4h_str)
    def populate_indicators_bias_4h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return self._calculate_bias_indicators(dataframe, "4h")

    @informative(inf_tf_daily)
    def populate_indicators_1d(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["pdh_source"] = dataframe["high"].shift(1)
        dataframe["pdl_source"] = dataframe["low"].shift(1)
        return dataframe[["date", "pdh_source", "pdl_source"]]

    # --- Main Indicator Population ---
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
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

        dataframe["atr"] = pta.atr(
            dataframe["high"], dataframe["low"], dataframe["close"], length=14
        )
        dataframe["atr"] = dataframe["atr"].bfill().fillna(0.0001)

        dataframe["time_utc"] = dataframe["date"].dt.time
        dataframe["hour_utc"] = dataframe["date"].dt.hour
        dataframe["day_of_week"] = dataframe["date"].dt.dayofweek

        dataframe["is_london_kz"] = (dataframe["time_utc"] >= self.LONDON_KZ_START) & (
            dataframe["time_utc"] < self.LONDON_KZ_END
        )
        dataframe["is_ny_kz"] = (dataframe["time_utc"] >= self.NY_KZ_START) & (
            dataframe["time_utc"] < self.NY_KZ_END
        )
        dataframe["is_london_close_kz"] = (dataframe["time_utc"] >= self.LONDON_CLOSE_KZ_START) & (
            dataframe["time_utc"] < self.LONDON_CLOSE_KZ_END
        )
        dataframe["is_silver_bullet_time"] = (dataframe["time_utc"] >= self.SILVER_BULLET_START) & (
            dataframe["time_utc"] < self.SILVER_BULLET_END
        )
        dataframe["is_active_kz"] = (
            dataframe["is_london_kz"] | dataframe["is_ny_kz"] | dataframe["is_london_close_kz"]
        )

        dataframe["pivot_high"] = (
            dataframe["high"].rolling(window=sw_lookback * 2 + 1, center=True, min_periods=1).max()
        )
        dataframe["pivot_low"] = (
            dataframe["low"].rolling(window=sw_lookback * 2 + 1, center=True, min_periods=1).min()
        )
        dataframe["is_swing_high"] = dataframe["high"] == dataframe["pivot_high"]
        dataframe["is_swing_low"] = dataframe["low"] == dataframe["pivot_low"]

        dataframe["last_swh_price"] = np.nan
        dataframe.loc[dataframe["is_swing_high"], "last_swh_price"] = dataframe["high"]
        dataframe["last_swh_price"] = dataframe["last_swh_price"].ffill()

        dataframe["last_swl_price"] = np.nan
        dataframe.loc[dataframe["is_swing_low"], "last_swl_price"] = dataframe["low"]
        dataframe["last_swl_price"] = dataframe["last_swl_price"].ffill()

        displacement_threshold = dataframe["atr"] * structure_displacement_atr_factor
        dataframe["bos_bullish"] = (dataframe["close"] > dataframe["last_swh_price"].shift(1)) & (
            (dataframe["high"] - dataframe["last_swh_price"].shift(1)) > displacement_threshold
        )
        dataframe["bos_bearish"] = (dataframe["close"] < dataframe["last_swl_price"].shift(1)) & (
            (dataframe["last_swl_price"].shift(1) - dataframe["low"]) > displacement_threshold
        )
        internal_lookback = max(3, sw_lookback // 2)
        dataframe["internal_low"] = dataframe["low"].rolling(internal_lookback, min_periods=1).min()
        dataframe["internal_high"] = (
            dataframe["high"].rolling(internal_lookback, min_periods=1).max()
        )
        dataframe["choch_bullish"] = (
            (dataframe["close"] > dataframe["internal_high"].shift(1))
            & (
                dataframe["is_swing_low"]
                .rolling(internal_lookback * 2, min_periods=1)
                .sum()
                .shift(1)
                > 0
            )
            & (dataframe["bos_bullish"] == False)
        )
        dataframe["choch_bearish"] = (
            (dataframe["close"] < dataframe["internal_low"].shift(1))
            & (
                dataframe["is_swing_high"]
                .rolling(internal_lookback * 2, min_periods=1)
                .sum()
                .shift(1)
                > 0
            )
            & (dataframe["bos_bearish"] == False)
        )

        fvg_min_size = dataframe["atr"] * fvg_min_size_atr_factor
        dataframe["fvg_bull_high"] = dataframe["high"].shift(2)
        dataframe["fvg_bull_low"] = dataframe["low"].shift(0)
        dataframe["is_fvg_bull"] = (dataframe["fvg_bull_low"] > dataframe["fvg_bull_high"]) & (
            (dataframe["fvg_bull_low"] - dataframe["fvg_bull_high"]) > fvg_min_size
        )
        dataframe.loc[~dataframe["is_fvg_bull"], ["fvg_bull_high", "fvg_bull_low"]] = np.nan
        dataframe["fvg_bull_ce"] = (dataframe["fvg_bull_high"] + dataframe["fvg_bull_low"]) / 2
        dataframe["last_fvg_bull_high"] = dataframe["fvg_bull_high"].bfill().ffill()
        dataframe["last_fvg_bull_low"] = dataframe["fvg_bull_low"].bfill().ffill()
        dataframe["last_fvg_bull_ce"] = dataframe["fvg_bull_ce"].bfill().ffill()

        dataframe["fvg_bear_low"] = dataframe["low"].shift(2)
        dataframe["fvg_bear_high"] = dataframe["high"].shift(0)
        dataframe["is_fvg_bear"] = (dataframe["fvg_bear_high"] < dataframe["fvg_bear_low"]) & (
            (dataframe["fvg_bear_low"] - dataframe["fvg_bear_high"]) > fvg_min_size
        )
        dataframe.loc[~dataframe["is_fvg_bear"], ["fvg_bear_low", "fvg_bear_high"]] = np.nan
        dataframe["fvg_bear_ce"] = (dataframe["fvg_bear_low"] + dataframe["fvg_bear_high"]) / 2
        dataframe["last_fvg_bear_low"] = dataframe["fvg_bear_low"].bfill().ffill()
        dataframe["last_fvg_bear_high"] = dataframe["fvg_bear_high"].bfill().ffill()
        dataframe["last_fvg_bear_ce"] = dataframe["fvg_bear_ce"].bfill().ffill()

        near_factor = fvg_check_nearness_factor
        dataframe["price_near_fvg_bull"] = (
            dataframe["last_fvg_bull_low"].notna()
            & dataframe["last_fvg_bull_high"].notna()
            & (dataframe["low"] <= dataframe["last_fvg_bull_low"] * (1 + near_factor))
            & (dataframe["high"] >= dataframe["last_fvg_bull_high"] * (1 - near_factor))
        )
        dataframe["price_near_fvg_bear"] = (
            dataframe["last_fvg_bear_high"].notna()
            & dataframe["last_fvg_bear_low"].notna()
            & (dataframe["high"] >= dataframe["last_fvg_bear_high"] * (1 - near_factor))
            & (dataframe["low"] <= dataframe["last_fvg_bear_low"] * (1 + near_factor))
        )

        ob_displacement_threshold = dataframe["atr"] * ob_find_displacement_atr
        move_up = dataframe["high"] > dataframe["high"].shift(1) + ob_displacement_threshold
        is_down_candle = dataframe["close"] < dataframe["open"]
        dataframe["is_ob_bull"] = is_down_candle.shift(1) & move_up
        dataframe["ob_bull_low"] = np.where(
            dataframe["is_ob_bull"], dataframe["low"].shift(1), np.nan
        )
        dataframe["ob_bull_high"] = np.where(
            dataframe["is_ob_bull"],
            dataframe["high"].shift(1)
            if ob_definition_mode == "wick"
            else dataframe["open"].shift(1),
            np.nan,
        )
        dataframe["last_ob_bull_low"] = dataframe["ob_bull_low"].bfill().ffill()
        dataframe["last_ob_bull_high"] = dataframe["ob_bull_high"].bfill().ffill()

        move_down = dataframe["low"] < dataframe["low"].shift(1) - ob_displacement_threshold
        is_up_candle = dataframe["close"] > dataframe["open"]
        dataframe["is_ob_bear"] = is_up_candle.shift(1) & move_down
        dataframe["ob_bear_low"] = np.where(
            dataframe["is_ob_bear"],
            dataframe["low"].shift(1)
            if ob_definition_mode == "wick"
            else dataframe["open"].shift(1),
            np.nan,
        )
        dataframe["ob_bear_high"] = np.where(
            dataframe["is_ob_bear"], dataframe["high"].shift(1), np.nan
        )
        dataframe["last_ob_bear_low"] = dataframe["ob_bear_low"].bfill().ffill()
        dataframe["last_ob_bear_high"] = dataframe["ob_bear_high"].bfill().ffill()

        mit_candles = ob_mitigation_check_candles
        dataframe["ob_bull_mitigated_recent"] = dataframe["last_ob_bull_high"].notna() & (
            dataframe["low"].rolling(mit_candles, min_periods=1).min()
            <= dataframe["last_ob_bull_high"].shift(1)
        )
        dataframe["ob_bear_mitigated_recent"] = dataframe["last_ob_bear_low"].notna() & (
            dataframe["high"].rolling(mit_candles, min_periods=1).max()
            >= dataframe["last_ob_bear_low"].shift(1)
        )

        try:
            tf_val = int(self.timeframe[:-1])
            tf_unit = self.timeframe[-1]
            if tf_unit == "h":
                tf_minutes = tf_val * 60
            elif tf_unit == "d":
                tf_minutes = tf_val * 60 * 24
            else:  # 'm'
                tf_minutes = tf_val
        except ValueError:
            tf_minutes = 5
        session_candles = int(session_hours_lookback * (60 / tf_minutes)) if tf_minutes > 0 else 1
        dataframe["session_high"] = (
            dataframe["high"]
            .rolling(session_candles, min_periods=max(1, session_candles // 2))
            .max()
            .shift(1)
        )
        dataframe["session_low"] = (
            dataframe["low"]
            .rolling(session_candles, min_periods=max(1, session_candles // 2))
            .min()
            .shift(1)
        )

        dataframe["pdh"] = dataframe.get(f"pdh_source_{self.inf_tf_daily}")
        dataframe["pdl"] = dataframe.get(f"pdl_source_{self.inf_tf_daily}")

        sweep_dist = dataframe["atr"] * liq_sweep_atr_factor
        dataframe["sweep_session_low"] = False
        dataframe["sweep_pdl"] = False
        dataframe["sweep_low"] = False
        dataframe["sweep_session_high"] = False
        dataframe["sweep_pdh"] = False
        dataframe["sweep_high"] = False

        if "session_low" in dataframe.columns and "session_high" in dataframe.columns:
            dataframe["sweep_session_low"] = (
                dataframe["session_low"].notna()
                & (dataframe["low"] < (dataframe["session_low"] - sweep_dist))
                & (dataframe["close"] > dataframe["session_low"])
            )
            dataframe["sweep_session_high"] = (
                dataframe["session_high"].notna()
                & (dataframe["high"] > (dataframe["session_high"] + sweep_dist))
                & (dataframe["close"] < dataframe["session_high"])
            )
        if "pdl" in dataframe.columns and dataframe["pdl"].notna().any():
            pdl_valid = dataframe["pdl"].notna()
            dataframe["sweep_pdl"] = (
                pdl_valid
                & (dataframe["low"] < (dataframe["pdl"] - sweep_dist))
                & (dataframe["close"] > dataframe["pdl"])
            )
        if "pdh" in dataframe.columns and dataframe["pdh"].notna().any():
            pdh_valid = dataframe["pdh"].notna()
            dataframe["sweep_pdh"] = (
                pdh_valid
                & (dataframe["high"] > (dataframe["pdh"] + sweep_dist))
                & (dataframe["close"] < dataframe["pdh"])
            )
        dataframe["sweep_low"] = dataframe["sweep_session_low"] | dataframe["sweep_pdl"]
        dataframe["sweep_high"] = dataframe["sweep_session_high"] | dataframe["sweep_pdh"]

        pd_range_high = (
            dataframe["high"]
            .rolling(pd_array_lookback, min_periods=max(1, pd_array_lookback // 2))
            .max()
        )
        pd_range_low = (
            dataframe["low"]
            .rolling(pd_array_lookback, min_periods=max(1, pd_array_lookback // 2))
            .min()
        )
        dataframe["pd_midpoint"] = (pd_range_high + pd_range_low) / 2
        dataframe["is_discount"] = dataframe["close"] < dataframe["pd_midpoint"]
        dataframe["is_premium"] = dataframe["close"] > dataframe["pd_midpoint"]

        if pd_zone_entry == "discount":
            dataframe["can_buy_zone"] = dataframe["is_discount"]
            dataframe["can_sell_zone"] = False
        elif pd_zone_entry == "premium":
            dataframe["can_buy_zone"] = False
            dataframe["can_sell_zone"] = dataframe["is_premium"]
        else:  # 'both'
            dataframe["can_buy_zone"] = True
            dataframe["can_sell_zone"] = True

        chosen_bias_tf_suffix = f"_{self.selected_htf_for_bias.value}"
        dataframe["htf_bias_bull"] = dataframe.get(
            f"htf_bias_bull_source{chosen_bias_tf_suffix}", True
        )
        dataframe["htf_bias_bear"] = dataframe.get(
            f"htf_bias_bear_source{chosen_bias_tf_suffix}", True
        )

        dataframe["enter_long_signal"] = False
        dataframe["enter_short_signal"] = False
        dataframe["exit_long_signal"] = False
        dataframe["exit_short_signal"] = False

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if not self.use_entry_signal:
            dataframe["enter_long"] = 0
            dataframe["enter_short"] = 0
            return dataframe

        htf_filter_long = (
            True if not self.use_htf_bias_filter.value else dataframe.get("htf_bias_bull", True)
        )
        htf_filter_short = (
            True if not self.use_htf_bias_filter.value else dataframe.get("htf_bias_bear", True)
        )

        enter_long_ob = (
            dataframe.get("is_active_kz", False)
            & dataframe.get("can_buy_zone", True)
            & htf_filter_long
            & (
                dataframe.get("choch_bullish", pd.Series(False, index=dataframe.index))
                .rolling(3, min_periods=1)
                .sum()
                > 0
            )  # type: ignore
            & dataframe.get("ob_bull_mitigated_recent", False)
        )
        dataframe.loc[enter_long_ob, "enter_long_signal"] = True

        enter_long_fvg = (
            dataframe.get("is_active_kz", False)
            & dataframe.get("can_buy_zone", True)
            & htf_filter_long
            & (
                dataframe.get("bos_bullish", pd.Series(False, index=dataframe.index))
                .rolling(5, min_periods=1)
                .sum()
                > 0
            )  # type: ignore
            & dataframe.get("price_near_fvg_bull", False)
            & dataframe.get("last_fvg_bull_low", pd.Series(np.nan, index=dataframe.index))
            .notna()
            .shift(1, fill_value=False)  # type: ignore
        )
        dataframe.loc[enter_long_fvg, "enter_long_signal"] = True

        enter_long_sweep = (
            dataframe.get("is_active_kz", False)
            & htf_filter_long
            & dataframe.get("sweep_low", False)
            & dataframe.get("choch_bullish", False)
        )
        dataframe.loc[enter_long_sweep, "enter_long_signal"] = True

        if self.enable_silver_bullet.value:
            sb_liq_lookback = self.silver_bullet_liq_lookback.value
            recent_low_for_sb = (
                dataframe["low"].rolling(sb_liq_lookback, min_periods=1).min().shift(1)
            )
            sweep_low_for_sb_condition = recent_low_for_sb.notna() & (
                (dataframe["low"] < recent_low_for_sb) & (dataframe["close"] > recent_low_for_sb)
            )
            sweep_low_for_sb = sweep_low_for_sb_condition.rolling(3, min_periods=1).sum() > 0  # type: ignore

            enter_long_sb = (
                dataframe.get("is_silver_bullet_time", False)
                & htf_filter_long
                & sweep_low_for_sb
                & dataframe.get("is_fvg_bull", False)
                & dataframe.get("price_near_fvg_bull", False)
            )
            dataframe.loc[enter_long_sb, "enter_long_signal"] = True

        enter_short_ob = (
            dataframe.get("is_active_kz", False)
            & dataframe.get("can_sell_zone", True)
            & htf_filter_short
            & (
                dataframe.get("choch_bearish", pd.Series(False, index=dataframe.index))
                .rolling(3, min_periods=1)
                .sum()
                > 0
            )  # type: ignore
            & dataframe.get("ob_bear_mitigated_recent", False)
        )
        dataframe.loc[enter_short_ob, "enter_short_signal"] = True

        enter_short_fvg = (
            dataframe.get("is_active_kz", False)
            & dataframe.get("can_sell_zone", True)
            & htf_filter_short
            & (
                dataframe.get("bos_bearish", pd.Series(False, index=dataframe.index))
                .rolling(5, min_periods=1)
                .sum()
                > 0
            )  # type: ignore
            & dataframe.get("price_near_fvg_bear", False)
            & dataframe.get("last_fvg_bear_high", pd.Series(np.nan, index=dataframe.index))
            .notna()
            .shift(1, fill_value=False)  # type: ignore
        )
        dataframe.loc[enter_short_fvg, "enter_short_signal"] = True

        enter_short_sweep = (
            dataframe.get("is_active_kz", False)
            & htf_filter_short
            & dataframe.get("sweep_high", False)
            & dataframe.get("choch_bearish", False)
        )
        dataframe.loc[enter_short_sweep, "enter_short_signal"] = True

        if self.enable_silver_bullet.value:
            sb_liq_lookback = self.silver_bullet_liq_lookback.value
            recent_high_for_sb = (
                dataframe["high"].rolling(sb_liq_lookback, min_periods=1).max().shift(1)
            )
            sweep_high_for_sb_condition = recent_high_for_sb.notna() & (
                (dataframe["high"] > recent_high_for_sb) & (dataframe["close"] < recent_high_for_sb)
            )
            sweep_high_for_sb = sweep_high_for_sb_condition.rolling(3, min_periods=1).sum() > 0  # type: ignore

            enter_short_sb = (
                dataframe.get("is_silver_bullet_time", False)
                & htf_filter_short
                & sweep_high_for_sb
                & dataframe.get("is_fvg_bear", False)
                & dataframe.get("price_near_fvg_bear", False)
            )
            dataframe.loc[enter_short_sb, "enter_short_signal"] = True

        long_sig = dataframe.get("enter_long_signal", pd.Series(False, index=dataframe.index))
        short_sig = dataframe.get("enter_short_signal", pd.Series(False, index=dataframe.index))
        dataframe.loc[long_sig & short_sig, ["enter_long_signal", "enter_short_signal"]] = False  # type: ignore

        dataframe["enter_long"] = dataframe.get("enter_long_signal", False).astype("int")
        dataframe["enter_short"] = dataframe.get("enter_short_signal", False).astype("int")

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if not self.use_exit_signal:
            dataframe["exit_long"] = 0
            dataframe["exit_short"] = 0
            return dataframe

        exit_long_signal = pd.Series(False, index=dataframe.index)
        exit_short_signal = pd.Series(False, index=dataframe.index)

        if self.exit_on_opposing_structure.value:
            choch_bearish = dataframe.get("choch_bearish", pd.Series(False, index=dataframe.index))
            bos_bearish = dataframe.get("bos_bearish", pd.Series(False, index=dataframe.index))
            choch_bullish = dataframe.get("choch_bullish", pd.Series(False, index=dataframe.index))
            bos_bullish = dataframe.get("bos_bullish", pd.Series(False, index=dataframe.index))

            exit_long_signal = exit_long_signal | choch_bearish | bos_bearish  # type: ignore
            exit_short_signal = exit_short_signal | choch_bullish | bos_bullish  # type: ignore

        dataframe["exit_long"] = exit_long_signal.astype("int")
        dataframe["exit_short"] = exit_short_signal.astype("int")

        return dataframe

    def custom_stoploss(
        self,
        pair: str,
        trade: "Trade",
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> float:
        if not self.use_custom_stoploss:
            return -1.0

        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return -1.0

        try:
            if dataframe.index.tz is not None and current_time.tzinfo is None:
                current_time_utc = current_time.replace(tzinfo=dataframe.index.tz)
            else:
                current_time_utc = current_time

            current_candle_idx_loc = dataframe.index.get_indexer([current_time_utc], method="pad")[
                0
            ]
            if current_candle_idx_loc < 0 or current_candle_idx_loc >= len(dataframe):
                return -1.0
        except Exception:
            return -1.0

        try:
            entry_date_utc = trade.open_date_utc
            entry_candle_idx_loc = dataframe.index.get_indexer([entry_date_utc], method="pad")[0]
            if entry_candle_idx_loc < 0:
                return -1.0
        except Exception:
            return -1.0

        try:
            entry_candle = dataframe.iloc[entry_candle_idx_loc]
            entry_atr = entry_candle.get("atr")
            if pd.isna(entry_atr) or entry_atr == 0:
                current_candle_atr = dataframe.iloc[current_candle_idx_loc].get("atr", 0.0001)
                entry_atr = (
                    current_candle_atr
                    if pd.notna(current_candle_atr) and current_candle_atr > 0
                    else 0.0001
                )
        except IndexError:
            return -1.0

        atr_buffer = entry_atr * self.sl_buffer_atr_factor.value
        if pd.isna(atr_buffer):
            atr_buffer = current_rate * 0.005

        sl_price = 0.0
        if trade.is_short:
            structure_high = entry_candle.get("last_swh_price")
            if pd.isna(structure_high):
                structure_high = entry_candle.get("high", current_rate + atr_buffer)
            sl_price = structure_high + atr_buffer
        else:  # Long trade
            structure_low = entry_candle.get("last_swl_price")
            if pd.isna(structure_low):
                structure_low = entry_candle.get("low", current_rate - atr_buffer)
            sl_price = structure_low - atr_buffer

        if pd.isna(sl_price) or sl_price <= 0:
            return -1.0

        if current_rate <= 0:
            return -1.0

        stoploss_pct: float
        if trade.is_short:
            if sl_price < current_rate:
                return -1.0
            stoploss_pct = (sl_price / current_rate) - 1.0
        else:  # Long
            if sl_price > current_rate:
                return -1.0
            stoploss_pct = 1.0 - (sl_price / current_rate)

        if stoploss_pct <= 0.0001:  # Ensure stoploss is meaningful, not zero or negative
            return -1.0

        return -abs(stoploss_pct)
