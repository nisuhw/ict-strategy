# --- Imports ---
import logging
from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd
import pandas_ta as pta
from pandas import DataFrame, Series

from freqtrade.exchange import timeframe_to_prev_date
from freqtrade.persistence import Trade

# Freqtrade specific imports
from freqtrade.strategy import (
    CategoricalParameter,
    DecimalParameter,
    IntParameter,  # Removed informative decorator
    IStrategy,
    RealParameter,
    merge_informative_pair,
)


# --- Logging ---
# Optional: Configure logging for more detailed insights during development/debugging
# logger = logging.getLogger(__name__)
# logger.setLevel(logging.INFO) # Adjust level as needed (DEBUG, INFO, WARNING, ERROR)


# --- Strategy Class ---
class UltimateSMCStrategyHyperoptReady(IStrategy):
    """
    ICT/SMC Strategy for Freqtrade, prepared for comprehensive hyperoptimization,
    including informative timeframes.
    Focuses on: MTFA, Liquidity Grabs, OBs, FVGs, Market Structure, Kill Zones

    Version: 1.5.1 - Corrected DataProvider method to get_pair_dataframe.
                     Removed CategoricalParameter from main timeframe.
                     Re-enabled Silver Bullet by default.
    """

    # --- Strategy Configuration ---
    INTERFACE_VERSION = 3

    # --- Base Strategy Settings ---
    process_only_new_candles = True
    use_entry_signal = True
    use_exit_signal = True
    use_custom_stoploss = True

    # --- ROI Configuration (Defaults from previous hyperopt, can be re-optimized) ---
    minimal_roi = {"0": 0.16899, "20": 0.067, "51": 0.026, "156": 0}

    # --- Stoploss Configuration (Defaults from previous hyperopt, can be re-optimized) ---
    stoploss = -0.33

    # --- Timeframe Configuration ---
    # Main execution timeframe - THIS SHOULD BE SET VIA COMMAND LINE OR CONFIG FOR HYPEROPT
    # Example: '5m'. This strategy file will use '5m' if not overridden.
    timeframe = "15m"

    # --- Informative Timeframe Options for Hyperopt ---
    # These are now hyperoptable.
    # The general rule of thumb is HTF is 3-6x LTF.
    # Assuming common execution TFs like 1m, 3m, 5m, 15m:
    # Mid TF options: 5m, 15m, 30m, 1h
    # High TF options: 1h, 2h, 4h, 6h
    # Daily TF options: 12h, 1d (1d is often fixed for PDH/PDL)

    inf_tf_mid_options = ["15m", "30m", "1h"]
    inf_tf_high_options = ["1h", "2h", "4h"]  # Ensure these are > inf_tf_mid selected
    inf_tf_daily_options = ["1d"]  # Typically fixed for PDH/PDL, but can be made optable

    # --- Data Configuration ---
    startup_candle_count: int = 300  # Adjust if using very long informative lookbacks

    # --- Kill Zone Definitions (Fixed UTC) ---
    LONDON_KZ_START = time(6, 0)
    LONDON_KZ_END = time(9, 0)
    NY_KZ_START = time(11, 0)
    NY_KZ_END = time(14, 0)
    LONDON_CLOSE_KZ_START = time(14, 0)
    LONDON_CLOSE_KZ_END = time(16, 0)
    SILVER_BULLET_START = time(14, 0)
    SILVER_BULLET_END = time(15, 0)

    # --- Strategy Hyperoptable Parameters (Defaults can be from previous best or generic) ---

    # Informative Timeframe Parameters
    # Note: The selected values for these will be used in informative_pairs()
    # It's crucial that hyperopt doesn't select, e.g., inf_tf_high that's shorter than inf_tf_mid.
    # This logical constraint needs to be managed during hyperopt or by careful option selection.
    # For simplicity here, we assume options are chosen wisely or hyperopt space is constrained.
    opt_inf_tf_mid = CategoricalParameter(
        inf_tf_mid_options, default="1h", space="buy", optimize=True, load=True
    )
    opt_inf_tf_high = CategoricalParameter(
        inf_tf_high_options, default="4h", space="buy", optimize=True, load=True
    )
    # opt_inf_tf_daily = CategoricalParameter(inf_tf_daily_options, default='1d', space='buy', optimize=True, load=True) # Usually fixed

    # General Toggles & Filters
    use_htf_bias_filter = CategoricalParameter(
        [True, False], default=False, space="buy", optimize=True, load=True
    )
    htf_bias_mode = CategoricalParameter(
        ["EMA", "Structure", "Both"], default="Structure", space="buy", optimize=True, load=True
    )
    htf_ema_len = IntParameter(20, 100, default=93, space="buy", optimize=True, load=True)
    htf_structure_lookback = IntParameter(5, 20, default=7, space="buy", optimize=True, load=True)
    htf_pd_array_lookback = IntParameter(20, 100, default=63, space="buy", optimize=True, load=True)

    # Trailing Stop Hyperopt Parameters
    trailing_stop_enabled_opt = CategoricalParameter(
        [True, False], default=False, space="sell", optimize=True, load=True
    )
    trailing_stop_positive_opt = DecimalParameter(
        0.005, 0.05, default=0.033, decimals=3, space="sell", optimize=True, load=True
    )
    trailing_stop_positive_offset_opt = DecimalParameter(
        0.01, 0.1, default=0.058, decimals=3, space="sell", optimize=True, load=True
    )
    trailing_only_offset_is_reached_opt = CategoricalParameter(
        [True, False], default=False, space="sell", optimize=True, load=True
    )

    # Market Structure (BOS/CHoCH)
    structure_lookback = IntParameter(5, 30, default=23, space="buy", optimize=True, load=True)
    structure_displacement_atr_factor = DecimalParameter(
        1.0, 3.0, default=2.067, space="buy", optimize=True, load=True
    )

    # Liquidity
    liq_sweep_atr_factor = DecimalParameter(
        0.1, 1.0, default=0.243, space="buy", optimize=True, load=True
    )
    session_hours_lookback = IntParameter(3, 12, default=11, space="buy", optimize=True, load=True)

    # Order Block (OB)
    ob_definition_mode = CategoricalParameter(
        ["wick", "body"], default="body", space="buy", optimize=True, load=True
    )
    ob_mitigation_check_candles = IntParameter(
        1, 10, default=2, space="buy", optimize=True, load=True
    )
    ob_find_displacement_atr = DecimalParameter(
        1.0, 3.0, default=1.08, space="buy", optimize=True, load=True
    )

    # Fair Value Gap (FVG)
    fvg_check_nearness_factor = DecimalParameter(
        0.0, 0.5, default=0.014, space="buy", optimize=True, load=True
    )
    fvg_min_size_atr_factor = DecimalParameter(
        0.1, 1.5, default=0.208, space="buy", optimize=True, load=True
    )
    fvg_mitigation_check_candles = IntParameter(
        1, 10, default=9, space="buy", optimize=True, load=True
    )

    # POI Prioritization
    prioritize_unmitigated_poi = CategoricalParameter(
        [True, False], default=False, space="buy", optimize=True, load=True
    )

    # PD Array (Premium/Discount)
    pd_array_lookback = IntParameter(20, 200, default=83, space="buy", optimize=True, load=True)
    pd_zone_entry = CategoricalParameter(
        ["discount", "premium", "both"], default="both", space="buy", optimize=True, load=True
    )

    # Specific Setups
    enable_silver_bullet = CategoricalParameter(
        [True, False], default=True, space="buy", optimize=True, load=True
    )  # Re-enabled
    silver_bullet_liq_lookback = IntParameter(
        3, 24, default=11, space="buy", optimize=True, load=True
    )

    # Exits
    exit_on_opposing_structure = CategoricalParameter(
        [True, False], default=True, space="sell", optimize=True, load=True
    )
    exit_use_custom_tp = CategoricalParameter(
        [True, False], default=True, space="sell", optimize=True, load=True
    )
    exit_tp_target_liq = CategoricalParameter(
        ["session", "pdlh", "both", "none"],
        default="session",
        space="sell",
        optimize=True,
        load=True,
    )
    exit_tp_nearness_factor = DecimalParameter(
        0.05, 0.5, default=0.49, decimals=2, space="sell", optimize=True, load=True
    )

    # Custom Stoploss
    sl_buffer_atr_factor = DecimalParameter(
        0.1, 1.5, default=0.183, space="buy", optimize=True, load=True
    )

    # --- Effective Trailing Stop Settings (from previous hyperopt, can be re-optimized) ---
    trailing_stop = True
    trailing_stop_positive = 0.01
    trailing_stop_positive_offset = 0.079
    trailing_only_offset_is_reached = True

    # --- Informative Pairs Configuration ---
    def informative_pairs(self):
        """
        Define informative timeframe pairs.
        The timeframes are now taken from the optimized CategoricalParameters.
        """
        pairs = self.dp.current_whitelist()
        informative_pairs_set = set()  # Use a set to avoid duplicates

        # Get the values from the optimized parameters
        inf_mid_tf = self.opt_inf_tf_mid.value
        inf_high_tf = self.opt_inf_tf_high.value

        for pair in pairs:
            informative_pairs_set.add((pair, inf_mid_tf))
            # Only add high_tf if it's different from mid_tf to avoid redundant data loading
            if inf_high_tf != inf_mid_tf:
                informative_pairs_set.add((pair, inf_high_tf))
            informative_pairs_set.add((pair, "1d"))  # Keep 1d fixed for PDH/PDL

        return list(informative_pairs_set)

    # --- Helper Function for Structure Calculation ---
    def calculate_structure(
        self, dataframe: DataFrame, lookback: int, atr_series: Series, displacement_factor: float
    ) -> DataFrame:
        """Calculates swing points, BOS, and CHoCH."""
        df = dataframe.copy()
        sw_lookback = lookback

        try:
            if not atr_series.index.equals(df.index):
                atr_series = atr_series.reindex(df.index, method="ffill")
            if atr_series.isnull().any():
                atr_series = atr_series.fillna(atr_series.mean())
            if atr_series.count() < lookback:
                df["is_swing_high"] = False
                df["is_swing_low"] = False
                df["last_swh_price"] = np.nan
                df["last_swl_price"] = np.nan
                df["bos_bullish"] = False
                df["bos_bearish"] = False
                df["choch_bullish"] = False
                df["choch_bearish"] = False
                return df[
                    [
                        "is_swing_high",
                        "is_swing_low",
                        "last_swh_price",
                        "last_swl_price",
                        "bos_bullish",
                        "bos_bearish",
                        "choch_bullish",
                        "choch_bearish",
                    ]
                ]

            swings = pta.swings(
                df["close"], high=df["high"], low=df["low"], length=sw_lookback, threshold=0.01
            )
            df["is_swing_high"] = swings["SWH"] == 1
            df["is_swing_low"] = swings["SWL"] == 1
        except Exception as e:
            center_lookback = sw_lookback // 2
            df["pivot_high"] = (
                df["high"].rolling(window=sw_lookback * 2 + 1, center=True, min_periods=1).max()
            )
            df["pivot_low"] = (
                df["low"].rolling(window=sw_lookback * 2 + 1, center=True, min_periods=1).min()
            )
            df["is_swing_high"] = df["high"] == df["pivot_high"]
            df["is_swing_low"] = df["low"] == df["pivot_low"]

        df["last_swh_price"] = np.nan
        df.loc[df["is_swing_high"], "last_swh_price"] = df["high"]
        df["last_swh_price"] = df["last_swh_price"].ffill()

        df["last_swl_price"] = np.nan
        df.loc[df["is_swing_low"], "last_swl_price"] = df["low"]
        df["last_swl_price"] = df["last_swl_price"].ffill()

        if not atr_series.index.equals(df.index):
            atr_series = atr_series.reindex(df.index, method="ffill")
        if atr_series.isnull().any():
            atr_series = atr_series.fillna(atr_series.mean())

        displacement_threshold = atr_series * displacement_factor

        if "last_swh_price" in df.columns and "last_swl_price" in df.columns:
            if not isinstance(
                displacement_threshold, pd.Series
            ) or not displacement_threshold.index.equals(df.index):
                displacement_threshold = pd.Series(displacement_threshold, index=df.index).fillna(
                    atr_series.mean() * displacement_factor
                )

            df["bos_bullish"] = (df["close"] > df["last_swh_price"].shift(1)) & (
                (df["high"] - df["last_swh_price"].shift(1)) > displacement_threshold
            )
            df["bos_bearish"] = (df["close"] < df["last_swl_price"].shift(1)) & (
                (df["last_swl_price"].shift(1) - df["low"]) > displacement_threshold
            )
        else:
            df["bos_bullish"] = False
            df["bos_bearish"] = False

        internal_lookback = max(3, sw_lookback // 2)
        df["internal_low"] = df["low"].rolling(internal_lookback, min_periods=1).min()
        df["internal_high"] = df["high"].rolling(internal_lookback, min_periods=1).max()

        if (
            "internal_high" in df.columns
            and "internal_low" in df.columns
            and "is_swing_low" in df.columns
            and "is_swing_high" in df.columns
            and "bos_bullish" in df.columns
            and "bos_bearish" in df.columns
        ):
            df["choch_bullish"] = (
                (df["close"] > df["internal_high"].shift(1))
                & (
                    df["is_swing_low"].rolling(internal_lookback * 2, min_periods=1).sum().shift(1)
                    > 0
                )
                & (df["bos_bullish"] == False)
            )
            df["choch_bearish"] = (
                (df["close"] < df["internal_low"].shift(1))
                & (
                    df["is_swing_high"].rolling(internal_lookback * 2, min_periods=1).sum().shift(1)
                    > 0
                )
                & (df["bos_bearish"] == False)
            )
        else:
            df["choch_bullish"] = False
            df["choch_bearish"] = False

        result_cols = [
            "is_swing_high",
            "is_swing_low",
            "last_swh_price",
            "last_swl_price",
            "bos_bullish",
            "bos_bearish",
            "choch_bullish",
            "choch_bearish",
        ]
        for col in result_cols:
            if col not in df:
                df[col] = np.nan if "price" in col else False
        return df[result_cols]

    # --- Helper function for PD Array Calculation ---
    def calculate_pd_array(self, dataframe: DataFrame, lookback: int) -> DataFrame:
        """Calculates Premium/Discount Array zones."""
        df = dataframe.copy()
        pd_range_high = df["high"].rolling(lookback, min_periods=lookback // 2).max()
        pd_range_low = df["low"].rolling(lookback, min_periods=lookback // 2).min()
        df["pd_midpoint"] = (pd_range_high + pd_range_low) / 2
        df["is_discount"] = df["close"] < df["pd_midpoint"]
        df["is_premium"] = df["close"] > df["pd_midpoint"]
        return df[["pd_midpoint", "is_discount", "is_premium"]]

    # --- Main Indicator Population ---
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # --- Get Informative Dataframes ---
        inf_tf_mid_val = self.opt_inf_tf_mid.value
        inf_tf_high_val = self.opt_inf_tf_high.value
        inf_tf_daily_val = "1d"  # Kept fixed for now

        # CORRECTED METHOD: get_pair_dataframe
        inf_df_mid = self.dp.get_pair_dataframe(pair=metadata["pair"], timeframe=inf_tf_mid_val)
        if inf_tf_high_val != inf_tf_mid_val:  # Avoid loading same data twice if TFs are identical
            inf_df_high = self.dp.get_pair_dataframe(
                pair=metadata["pair"], timeframe=inf_tf_high_val
            )
        else:
            inf_df_high = inf_df_mid  # Reference same dataframe if TFs are the same

        inf_df_daily = self.dp.get_pair_dataframe(pair=metadata["pair"], timeframe=inf_tf_daily_val)

        # --- Populate Indicators on Informative Timeframes ---
        htf_ema_len_val = self.htf_ema_len.value
        htf_structure_lookback_val = self.htf_structure_lookback.value
        htf_pd_array_lookback_val = self.htf_pd_array_lookback.value
        structure_displacement_atr_factor_val = self.structure_displacement_atr_factor.value

        # Populate for inf_df_mid
        inf_df_mid["atr"] = (
            pta.atr(inf_df_mid["high"], inf_df_mid["low"], inf_df_mid["close"], length=14)
            .bfill()
            .fillna(0.0001)
        )
        inf_df_mid[f"ema_{htf_ema_len_val}"] = pta.ema(inf_df_mid["close"], length=htf_ema_len_val)
        inf_df_mid["mid_ema_bias_bull"] = inf_df_mid["close"] > inf_df_mid[f"ema_{htf_ema_len_val}"]
        inf_df_mid["mid_ema_bias_bear"] = inf_df_mid["close"] < inf_df_mid[f"ema_{htf_ema_len_val}"]
        mid_structure = self.calculate_structure(
            inf_df_mid,
            htf_structure_lookback_val,
            inf_df_mid["atr"],
            structure_displacement_atr_factor_val,
        )
        inf_df_mid = pd.concat(
            [inf_df_mid, mid_structure.rename(columns=lambda c: f"mid_{c}")], axis=1
        )
        inf_df_mid["mid_struct_bias_bull"] = inf_df_mid.get(
            "mid_bos_bullish", False
        ) | inf_df_mid.get("mid_choch_bullish", False)
        inf_df_mid["mid_struct_bias_bear"] = inf_df_mid.get(
            "mid_bos_bearish", False
        ) | inf_df_mid.get("mid_choch_bearish", False)
        mid_pd_array = self.calculate_pd_array(inf_df_mid, htf_pd_array_lookback_val)
        inf_df_mid = pd.concat(
            [inf_df_mid, mid_pd_array.rename(columns=lambda c: f"mid_{c}")], axis=1
        )
        inf_df_mid_selected = inf_df_mid[
            [
                "date",
                "mid_ema_bias_bull",
                "mid_ema_bias_bear",
                "mid_struct_bias_bull",
                "mid_struct_bias_bear",
                "mid_is_discount",
                "mid_is_premium",
            ]
        ].copy()
        dataframe = merge_informative_pair(
            dataframe, inf_df_mid_selected, self.timeframe, inf_tf_mid_val, ffill=True
        )

        # Populate for inf_df_high
        if inf_tf_high_val != inf_tf_mid_val:  # Only process if high_tf is different
            inf_df_high["atr"] = (
                pta.atr(inf_df_high["high"], inf_df_high["low"], inf_df_high["close"], length=14)
                .bfill()
                .fillna(0.0001)
            )
            inf_df_high[f"ema_{htf_ema_len_val}"] = pta.ema(
                inf_df_high["close"], length=htf_ema_len_val
            )
            inf_df_high["high_ema_bias_bull"] = (
                inf_df_high["close"] > inf_df_high[f"ema_{htf_ema_len_val}"]
            )
            inf_df_high["high_ema_bias_bear"] = (
                inf_df_high["close"] < inf_df_high[f"ema_{htf_ema_len_val}"]
            )
            high_structure = self.calculate_structure(
                inf_df_high,
                htf_structure_lookback_val,
                inf_df_high["atr"],
                structure_displacement_atr_factor_val,
            )
            inf_df_high = pd.concat(
                [inf_df_high, high_structure.rename(columns=lambda c: f"high_{c}")], axis=1
            )
            inf_df_high["high_struct_bias_bull"] = inf_df_high.get(
                "high_bos_bullish", False
            ) | inf_df_high.get("high_choch_bullish", False)
            inf_df_high["high_struct_bias_bear"] = inf_df_high.get(
                "high_bos_bearish", False
            ) | inf_df_high.get("high_choch_bearish", False)
            high_pd_array = self.calculate_pd_array(inf_df_high, htf_pd_array_lookback_val)
            inf_df_high = pd.concat(
                [inf_df_high, high_pd_array.rename(columns=lambda c: f"high_{c}")], axis=1
            )
            inf_df_high_selected = inf_df_high[
                [
                    "date",
                    "high_ema_bias_bull",
                    "high_ema_bias_bear",
                    "high_struct_bias_bull",
                    "high_struct_bias_bear",
                    "high_is_discount",
                    "high_is_premium",
                ]
            ].copy()
            dataframe = merge_informative_pair(
                dataframe, inf_df_high_selected, self.timeframe, inf_tf_high_val, ffill=True
            )
        else:  # If high_tf is same as mid_tf, copy mid_tf columns with high_tf prefix for consistency in later logic
            for col in [
                "ema_bias_bull",
                "ema_bias_bear",
                "struct_bias_bull",
                "struct_bias_bear",
                "is_discount",
                "is_premium",
            ]:
                dataframe[f"high_{col}_{inf_tf_high_val}"] = dataframe.get(
                    f"mid_{col}_{inf_tf_mid_val}"
                )

        # Populate for inf_df_daily (1d)
        inf_df_daily["pdh"] = inf_df_daily["high"].shift(1)
        inf_df_daily["pdl"] = inf_df_daily["low"].shift(1)
        inf_df_daily_selected = inf_df_daily[["date", "pdh", "pdl"]].copy()
        dataframe = merge_informative_pair(
            dataframe, inf_df_daily_selected, self.timeframe, inf_tf_daily_val, ffill=True
        )

        # --- Execution Timeframe Indicators ---
        sw_lookback = self.structure_lookback.value
        fvg_min_size_atr_factor_val = self.fvg_min_size_atr_factor.value
        fvg_check_nearness_factor_val = self.fvg_check_nearness_factor.value
        fvg_mitigation_check_candles_val = self.fvg_mitigation_check_candles.value
        ob_find_displacement_atr_val = self.ob_find_displacement_atr.value
        ob_definition_mode_val = self.ob_definition_mode.value
        ob_mitigation_check_candles_val = self.ob_mitigation_check_candles.value
        session_hours_lookback_val = self.session_hours_lookback.value
        liq_sweep_atr_factor_val = self.liq_sweep_atr_factor.value
        pd_array_lookback_val_exec = self.pd_array_lookback.value
        pd_zone_entry_val = self.pd_zone_entry.value

        dataframe["atr"] = (
            pta.atr(dataframe["high"], dataframe["low"], dataframe["close"], length=14)
            .bfill()
            .fillna(0.0001)
        )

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

        valid_atr = dataframe["atr"].fillna(0.0001)
        structure_df = self.calculate_structure(
            dataframe, sw_lookback, valid_atr, structure_displacement_atr_factor_val
        )
        dataframe = pd.concat([dataframe, structure_df], axis=1)

        fvg_min_size = dataframe["atr"] * fvg_min_size_atr_factor_val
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
        dataframe["fvg_bull_mitigated_recent"] = dataframe["last_fvg_bull_low"].notna() & (
            dataframe["low"].rolling(fvg_mitigation_check_candles_val, min_periods=1).min()
            <= dataframe["last_fvg_bull_low"].shift(1)
        )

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
        dataframe["fvg_bear_mitigated_recent"] = dataframe["last_fvg_bear_high"].notna() & (
            dataframe["high"].rolling(fvg_mitigation_check_candles_val, min_periods=1).max()
            >= dataframe["last_fvg_bear_high"].shift(1)
        )

        near_factor = fvg_check_nearness_factor_val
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

        ob_displacement_threshold = dataframe["atr"] * ob_find_displacement_atr_val
        move_up = dataframe["high"] > dataframe["high"].shift(1) + ob_displacement_threshold
        is_down_candle = dataframe["close"] < dataframe["open"]
        dataframe["is_ob_bull"] = is_down_candle.shift(1) & move_up
        dataframe["ob_bull_low"] = np.where(
            dataframe["is_ob_bull"], dataframe["low"].shift(1), np.nan
        )
        dataframe["ob_bull_high"] = np.where(
            dataframe["is_ob_bull"],
            dataframe["high"].shift(1)
            if ob_definition_mode_val == "wick"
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
            if ob_definition_mode_val == "wick"
            else dataframe["open"].shift(1),
            np.nan,
        )
        dataframe["ob_bear_high"] = np.where(
            dataframe["is_ob_bear"], dataframe["high"].shift(1), np.nan
        )
        dataframe["last_ob_bear_low"] = dataframe["ob_bear_low"].bfill().ffill()
        dataframe["last_ob_bear_high"] = dataframe["ob_bear_high"].bfill().ffill()

        mit_candles = ob_mitigation_check_candles_val
        dataframe["ob_bull_mitigated_recent"] = dataframe["last_ob_bull_high"].notna() & (
            dataframe["low"].rolling(mit_candles, min_periods=1).min()
            <= dataframe["last_ob_bull_high"].shift(1)
        )
        dataframe["ob_bear_mitigated_recent"] = dataframe["last_ob_bear_low"].notna() & (
            dataframe["high"].rolling(mit_candles, min_periods=1).max()
            >= dataframe["last_ob_bear_low"].shift(1)
        )

        try:
            tf_minutes_main = (
                int(self.timeframe[:-1])
                if self.timeframe[-1] == "m"
                else int(self.timeframe[:-1]) * 60
            )
        except ValueError:
            tf_minutes_main = 5
        session_candles = int(session_hours_lookback_val * (60 / tf_minutes_main))
        dataframe["session_high"] = (
            dataframe["high"]
            .rolling(session_candles, min_periods=session_candles // 2)
            .max()
            .shift(1)
        )
        dataframe["session_low"] = (
            dataframe["low"]
            .rolling(session_candles, min_periods=session_candles // 2)
            .min()
            .shift(1)
        )

        dataframe["pdh_final"] = dataframe.get(f"pdh_{inf_tf_daily_val}")
        dataframe["pdl_final"] = dataframe.get(f"pdl_{inf_tf_daily_val}")

        sweep_dist = dataframe["atr"] * liq_sweep_atr_factor_val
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
        if "pdl_final" in dataframe.columns and dataframe["pdl_final"].notna().any():
            pdl_valid = dataframe["pdl_final"].notna()
            dataframe["sweep_pdl"] = (
                pdl_valid
                & (dataframe["low"] < (dataframe["pdl_final"] - sweep_dist))
                & (dataframe["close"] > dataframe["pdl_final"])
            )
        if "pdh_final" in dataframe.columns and dataframe["pdh_final"].notna().any():
            pdh_valid = dataframe["pdh_final"].notna()
            dataframe["sweep_pdh"] = (
                pdh_valid
                & (dataframe["high"] > (dataframe["pdh_final"] + sweep_dist))
                & (dataframe["close"] < dataframe["pdh_final"])
            )
        dataframe["sweep_low"] = dataframe["sweep_session_low"] | dataframe["sweep_pdl"]
        dataframe["sweep_high"] = dataframe["sweep_session_high"] | dataframe["sweep_pdh"]

        pd_array_df_exec = self.calculate_pd_array(dataframe, pd_array_lookback_val_exec)
        dataframe = pd.concat([dataframe, pd_array_df_exec], axis=1)
        if pd_zone_entry_val == "discount":
            dataframe["can_buy_zone"] = dataframe["is_discount"]
            dataframe["can_sell_zone"] = False
        elif pd_zone_entry_val == "premium":
            dataframe["can_buy_zone"] = False
            dataframe["can_sell_zone"] = dataframe["is_premium"]
        else:  # 'both'
            dataframe["can_buy_zone"] = True
            dataframe["can_sell_zone"] = True

        # --- Higher Timeframe Context (Bias) ---
        htf_bias_bull = pd.Series(True, index=dataframe.index)
        htf_bias_bear = pd.Series(True, index=dataframe.index)

        ema_bull_htf = dataframe.get(f"high_ema_bias_bull_{inf_tf_high_val}", True)
        ema_bear_htf = dataframe.get(f"high_ema_bias_bear_{inf_tf_high_val}", True)
        struct_bull_htf = dataframe.get(f"high_struct_bias_bull_{inf_tf_high_val}", True)
        struct_bear_htf = dataframe.get(f"high_struct_bias_bear_{inf_tf_high_val}", True)

        htf_mode = self.htf_bias_mode.value
        if htf_mode == "EMA":
            htf_bias_bull = ema_bull_htf
            htf_bias_bear = ema_bear_htf
        elif htf_mode == "Structure":
            htf_bias_bull = struct_bull_htf
            htf_bias_bear = struct_bear_htf
        elif htf_mode == "Both":
            htf_bias_bull = ema_bull_htf & struct_bull_htf
            htf_bias_bear = ema_bear_htf & struct_bear_htf

        dataframe["htf_bias_bull_final"] = htf_bias_bull
        dataframe["htf_bias_bear_final"] = htf_bias_bear

        dataframe["enter_long_signal"] = False
        dataframe["enter_short_signal"] = False
        dataframe["exit_long_signal"] = False
        dataframe["exit_short_signal"] = False

        return dataframe

    # --- Entry Logic ---
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if not self.use_entry_signal:
            dataframe["enter_long"] = 0
            dataframe["enter_short"] = 0
            return dataframe

        htf_filter_long = (
            True
            if not self.use_htf_bias_filter.value
            else dataframe.get(f"htf_bias_bull_final", True)
        )
        htf_filter_short = (
            True
            if not self.use_htf_bias_filter.value
            else dataframe.get(f"htf_bias_bear_final", True)
        )

        poi_filter_long_ob = (
            True
            if not self.prioritize_unmitigated_poi.value
            else ~dataframe.get("ob_bull_mitigated_recent", False)
        )
        poi_filter_short_ob = (
            True
            if not self.prioritize_unmitigated_poi.value
            else ~dataframe.get("ob_bear_mitigated_recent", False)
        )
        poi_filter_long_fvg = (
            True
            if not self.prioritize_unmitigated_poi.value
            else ~dataframe.get("fvg_bull_mitigated_recent", False)
        )
        poi_filter_short_fvg = (
            True
            if not self.prioritize_unmitigated_poi.value
            else ~dataframe.get("fvg_bear_mitigated_recent", False)
        )

        enter_long_ob = (
            dataframe.get("is_active_kz", False)
            & dataframe.get("can_buy_zone", True)
            & htf_filter_long
            & poi_filter_long_ob
            & (
                dataframe.get("choch_bullish", pd.Series(False, index=dataframe.index))
                .rolling(3, min_periods=1)
                .sum()
                > 0
            )
            & dataframe.get("ob_bull_mitigated_recent", False)
        )
        dataframe.loc[enter_long_ob, "enter_long_signal"] = True

        enter_long_fvg = (
            dataframe.get("is_active_kz", False)
            & dataframe.get("can_buy_zone", True)
            & htf_filter_long
            & poi_filter_long_fvg
            & (
                dataframe.get("bos_bullish", pd.Series(False, index=dataframe.index))
                .rolling(5, min_periods=1)
                .sum()
                > 0
            )
            & dataframe.get("price_near_fvg_bull", False)
            & dataframe.get("last_fvg_bull_low", pd.Series(np.nan, index=dataframe.index))
            .notna()
            .shift(1, fill_value=False)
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
            sweep_low_for_sb_cond = recent_low_for_sb.notna() & (
                (dataframe["low"] < recent_low_for_sb) & (dataframe["close"] > recent_low_for_sb)
            )
            if not isinstance(sweep_low_for_sb_cond, pd.Series):
                sweep_low_for_sb_cond = pd.Series(sweep_low_for_sb_cond, index=dataframe.index)
            sweep_low_for_sb = sweep_low_for_sb_cond.rolling(3, min_periods=1).sum() > 0

            enter_long_sb = (
                dataframe.get("is_silver_bullet_time", False)
                & htf_filter_long
                & sweep_low_for_sb
                & dataframe.get("is_fvg_bull", False)
                & poi_filter_long_fvg
                & dataframe.get("price_near_fvg_bull", False)
            )
            dataframe.loc[enter_long_sb, "enter_long_signal"] = True

        enter_short_ob = (
            dataframe.get("is_active_kz", False)
            & dataframe.get("can_sell_zone", True)
            & htf_filter_short
            & poi_filter_short_ob
            & (
                dataframe.get("choch_bearish", pd.Series(False, index=dataframe.index))
                .rolling(3, min_periods=1)
                .sum()
                > 0
            )
            & dataframe.get("ob_bear_mitigated_recent", False)
        )
        dataframe.loc[enter_short_ob, "enter_short_signal"] = True

        enter_short_fvg = (
            dataframe.get("is_active_kz", False)
            & dataframe.get("can_sell_zone", True)
            & htf_filter_short
            & poi_filter_short_fvg
            & (
                dataframe.get("bos_bearish", pd.Series(False, index=dataframe.index))
                .rolling(5, min_periods=1)
                .sum()
                > 0
            )
            & dataframe.get("price_near_fvg_bear", False)
            & dataframe.get("last_fvg_bear_high", pd.Series(np.nan, index=dataframe.index))
            .notna()
            .shift(1, fill_value=False)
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
            sweep_high_for_sb_cond = recent_high_for_sb.notna() & (
                (dataframe["high"] > recent_high_for_sb) & (dataframe["close"] < recent_high_for_sb)
            )
            if not isinstance(sweep_high_for_sb_cond, pd.Series):
                sweep_high_for_sb_cond = pd.Series(sweep_high_for_sb_cond, index=dataframe.index)
            sweep_high_for_sb = sweep_high_for_sb_cond.rolling(3, min_periods=1).sum() > 0

            enter_short_sb = (
                dataframe.get("is_silver_bullet_time", False)
                & htf_filter_short
                & sweep_high_for_sb
                & dataframe.get("is_fvg_bear", False)
                & poi_filter_short_fvg
                & dataframe.get("price_near_fvg_bear", False)
            )
            dataframe.loc[enter_short_sb, "enter_short_signal"] = True

        long_sig = dataframe.get("enter_long_signal", pd.Series(False, index=dataframe.index))
        short_sig = dataframe.get("enter_short_signal", pd.Series(False, index=dataframe.index))
        dataframe.loc[long_sig & short_sig, ["enter_long_signal", "enter_short_signal"]] = False

        dataframe["enter_long"] = dataframe.get("enter_long_signal", False).astype("int")
        dataframe["enter_short"] = dataframe.get("enter_short_signal", False).astype("int")

        return dataframe

    # --- Exit Logic ---
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if not self.use_exit_signal:
            dataframe["exit_long"] = 0
            dataframe["exit_short"] = 0
            return dataframe

        exit_long_signal = pd.Series(False, index=dataframe.index)
        exit_short_signal = pd.Series(False, index=dataframe.index)
        inf_tf_daily_val = "1d"

        if self.exit_on_opposing_structure.value:
            choch_bearish = dataframe.get("choch_bearish", pd.Series(False, index=dataframe.index))
            bos_bearish = dataframe.get("bos_bearish", pd.Series(False, index=dataframe.index))
            choch_bullish = dataframe.get("choch_bullish", pd.Series(False, index=dataframe.index))
            bos_bullish = dataframe.get("bos_bullish", pd.Series(False, index=dataframe.index))

            exit_long_signal = exit_long_signal | choch_bearish | bos_bearish
            exit_short_signal = exit_short_signal | choch_bullish | bos_bullish

        if self.exit_use_custom_tp.value and self.exit_tp_target_liq.value != "none":
            tp_target = self.exit_tp_target_liq.value
            valid_atr = dataframe.get("atr", pd.Series(0.0001, index=dataframe.index)).fillna(
                0.0001
            )
            tp_near_dist = valid_atr * self.exit_tp_nearness_factor.value

            target_session_high_sig = pd.Series(False, index=dataframe.index)
            target_pdh_sig = pd.Series(False, index=dataframe.index)
            target_session_low_sig = pd.Series(False, index=dataframe.index)
            target_pdl_sig = pd.Series(False, index=dataframe.index)

            session_high = dataframe.get("session_high", pd.Series(np.nan, index=dataframe.index))
            pdh = dataframe.get(f"pdh_{inf_tf_daily_val}", pd.Series(np.nan, index=dataframe.index))
            session_low = dataframe.get("session_low", pd.Series(np.nan, index=dataframe.index))
            pdl = dataframe.get(f"pdl_{inf_tf_daily_val}", pd.Series(np.nan, index=dataframe.index))

            if tp_target in ["session", "both"] and session_high.notna().any():
                target_session_high_sig = dataframe["high"] >= (session_high - tp_near_dist)
            if tp_target in ["pdlh", "both"] and pdh.notna().any():
                target_pdh_sig = dataframe["high"] >= (pdh - tp_near_dist)
            exit_long_signal = exit_long_signal | target_session_high_sig | target_pdh_sig

            if tp_target in ["session", "both"] and session_low.notna().any():
                target_session_low_sig = dataframe["low"] <= (session_low + tp_near_dist)
            if tp_target in ["pdlh", "both"] and pdl.notna().any():
                target_pdl_sig = dataframe["low"] <= (pdl + tp_near_dist)
            exit_short_signal = exit_short_signal | target_session_low_sig | target_pdl_sig

        dataframe["exit_long"] = exit_long_signal.astype("int")
        dataframe["exit_short"] = exit_short_signal.astype("int")

        return dataframe

    # --- Custom Stoploss ---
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
            return -1

        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return -1

        try:
            if dataframe.index.tz is not None and current_time.tzinfo is None:
                current_time = current_time.replace(tzinfo=dataframe.index.tz)
            current_candle_idx_loc = dataframe.index.get_indexer([current_time], method="pad")[0]
            if current_candle_idx_loc < 0 or current_candle_idx_loc >= len(dataframe):
                return -1
        except Exception:
            return -1

        try:
            open_date_utc = trade.open_date_utc
            if dataframe.index.tz is not None and open_date_utc.tzinfo is None:
                open_date_utc = open_date_utc.replace(tzinfo=dataframe.index.tz)
            entry_candle_idx_loc = dataframe.index.get_indexer([open_date_utc], method="pad")[0]
            if entry_candle_idx_loc < 0:
                return -1
        except Exception:
            return -1

        try:
            entry_candle = dataframe.iloc[entry_candle_idx_loc]
            entry_atr = entry_candle.get("atr")
            if pd.isna(entry_atr):
                current_candle_data = dataframe.iloc[current_candle_idx_loc]
                entry_atr = current_candle_data.get("atr", 0.0001)
            if pd.isna(entry_atr):
                entry_atr = 0.0001
        except IndexError:
            return -1

        atr_buffer = entry_atr * self.sl_buffer_atr_factor.value
        if pd.isna(atr_buffer):
            atr_buffer = current_rate * 0.005

        sl_price = 0
        if trade.is_short:
            structure_high = entry_candle.get("last_swh_price")
            if pd.isna(structure_high):
                structure_high = entry_candle.get("high", current_rate + atr_buffer)
            if pd.isna(structure_high):
                structure_high = current_rate + atr_buffer
            sl_price = structure_high + atr_buffer
        else:  # Long trade
            structure_low = entry_candle.get("last_swl_price")
            if pd.isna(structure_low):
                structure_low = entry_candle.get("low", current_rate - atr_buffer)
            if pd.isna(structure_low):
                structure_low = current_rate - atr_buffer
            sl_price = structure_low - atr_buffer

        if pd.isna(sl_price) or sl_price <= 0:
            return -1

        if current_rate <= 0:
            return -1

        if trade.is_short:
            if sl_price < current_rate:
                return -1
            stoploss_pct = (sl_price / current_rate) - 1.0
        else:  # Long
            if sl_price > current_rate:
                return -1
            stoploss_pct = 1.0 - (sl_price / current_rate)

        return -abs(stoploss_pct)
