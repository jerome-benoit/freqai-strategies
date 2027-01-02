import datetime
import logging
from functools import reduce
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import pandas as pd
from freqtrade.constants import LongShort
from freqtrade.enums import RunMode
from freqtrade.freqai.RL.Base5ActionRLEnv import Actions
from freqtrade.persistence import Trade
from freqtrade.resolvers.iresolver import PathModifier
from freqtrade.strategy import IStrategy
from pandas import DataFrame

TradingMode = Literal["margin", "futures", "spot"]

logger = logging.getLogger(__name__)

ACTION_COLUMN: Final = "&-action"


_EPOCH_MS_MIN = 1_262_304_000_000  # 2010-01-01T00:00:00Z
_EPOCH_MS_MAX = 2_051_222_400_000  # 2035-01-01T00:00:00Z


def _ensure_datetime_series(series: pd.Series | None) -> pd.Series:
    """Ensure a date series is datetime64[ms, UTC], following freqtrade's data handler pattern."""
    if series is None:
        raise ValueError(
            "Data: expected a date Series but received None. "
            "The 'date' column is missing from the dataframe."
        )
    if pd.api.types.is_integer_dtype(series):
        sample = series.dropna()
        if sample.empty:
            return pd.to_datetime(series, unit="ms", utc=True).dt.as_unit("ms")
        probe = int(sample.iat[0])
        if not (_EPOCH_MS_MIN <= probe <= _EPOCH_MS_MAX):
            raise ValueError(
                f"Data: integer date column value {probe} is outside the expected epoch-ms "
                f"range [{_EPOCH_MS_MIN}, {_EPOCH_MS_MAX}]. "
                "Data is likely corrupted or uses a different unit."
            )
        return pd.to_datetime(series, unit="ms", utc=True).dt.as_unit("ms")
    return series.dt.as_unit("ms")


class RLAgentStrategy(IStrategy):
    """
    RLAgentStrategy
    """

    INTERFACE_VERSION = 3

    _TRADING_MODES: Final[tuple[TradingMode, ...]] = ("margin", "futures", "spot")
    _TRADING_MODE_MARGIN: Final[str] = _TRADING_MODES[0]  # "margin"
    _TRADING_MODE_FUTURES: Final[str] = _TRADING_MODES[1]  # "futures"
    _TRADING_MODE_SPOT: Final[str] = _TRADING_MODES[2]  # "spot"
    _TRADE_DIRECTIONS: Final[tuple[LongShort, ...]] = ("long", "short")
    _TRADE_LONG: Final[LongShort] = _TRADE_DIRECTIONS[0]  # "long"
    _TRADE_SHORT: Final[LongShort] = _TRADE_DIRECTIONS[1]  # "short"
    _ACTION_ENTER_LONG: Final[int] = Actions.Long_enter.value
    _ACTION_EXIT_LONG: Final[int] = Actions.Long_exit.value
    _ACTION_ENTER_SHORT: Final[int] = Actions.Short_enter.value
    _ACTION_EXIT_SHORT: Final[int] = Actions.Short_exit.value
    _leverage_warning_state: tuple[str, str] | None = None

    def __init__(self, config: dict[str, Any], *args, **kwargs) -> None:
        super().__init__(config, *args, **kwargs)
        if config.get("runmode") in (RunMode.BACKTEST, RunMode.HYPEROPT):
            # Archive charts run in WEBSERVER mode and need no external cache helper.
            with PathModifier(Path(__file__).parent):
                from BacktestIdentity import bind_backtest_implementation

            bind_backtest_implementation(self)

    @property
    def can_short(self) -> bool:
        return self.is_short_allowed()

    @property
    def protections(self) -> list[dict[str, Any]]:
        custom_protections = self.config.get("custom_protections", [])
        if not isinstance(custom_protections, list) or not all(
            isinstance(protection, dict) and isinstance(protection.get("method"), str)
            for protection in custom_protections
        ):
            raise ValueError(
                "Config: 'custom_protections' must be a list of protection objects, "
                "each with a 'method' string."
            )
        return custom_protections

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict[str, Any], **kwargs
    ) -> DataFrame:
        close_values = dataframe["close"].to_numpy(dtype=float)
        valid = np.isfinite(close_values) & (close_values > 0.0)
        invalid_close_count = int(np.count_nonzero(~valid))
        if invalid_close_count:
            logger.debug(
                "feature_engineering_expand_basic: %d close values are non-finite or non-positive; close log return is NaN at those positions",
                invalid_close_count,
            )
        with np.errstate(divide="ignore", invalid="ignore"):
            dataframe["%-close_log_return"] = pd.Series(
                np.where(valid, np.log(close_values), np.nan), index=dataframe.index
            ).diff()
        dataframe["%-raw_volume"] = dataframe.get("volume")

        return dataframe

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict[str, Any], **kwargs
    ) -> DataFrame:
        dates = _ensure_datetime_series(dataframe.get("date"))
        dataframe["%-day_of_week"] = (dates.dt.dayofweek + 1) / 7
        dataframe["%-hour_of_day"] = (dates.dt.hour + 1) / 25

        dataframe["%-raw_close"] = dataframe.get("close")
        dataframe["%-raw_open"] = dataframe.get("open")
        dataframe["%-raw_high"] = dataframe.get("high")
        dataframe["%-raw_low"] = dataframe.get("low")

        return dataframe

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict[str, Any], **kwargs
    ) -> DataFrame:
        dataframe[ACTION_COLUMN] = 0

        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict[str, Any]) -> DataFrame:
        dataframe = self.freqai.start(dataframe, metadata, self)

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict[str, Any]) -> DataFrame:
        enter_long_conditions = [
            dataframe.get("do_predict") == 1,
            dataframe.get(ACTION_COLUMN) == RLAgentStrategy._ACTION_ENTER_LONG,  # 1,
        ]
        dataframe.loc[
            reduce(lambda x, y: x & y, enter_long_conditions),
            ["enter_long", "enter_tag"],
        ] = (1, RLAgentStrategy._TRADE_LONG)  # "long"

        enter_short_conditions = [
            dataframe.get("do_predict") == 1,
            dataframe.get(ACTION_COLUMN) == RLAgentStrategy._ACTION_ENTER_SHORT,  # 3,
        ]
        dataframe.loc[
            reduce(lambda x, y: x & y, enter_short_conditions),
            ["enter_short", "enter_tag"],
        ] = (1, RLAgentStrategy._TRADE_SHORT)  # "short"

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict[str, Any]) -> DataFrame:
        exit_long_conditions = [
            dataframe.get("do_predict") == 1,
            dataframe.get(ACTION_COLUMN) == RLAgentStrategy._ACTION_EXIT_LONG,  # 2,
        ]
        dataframe.loc[reduce(lambda x, y: x & y, exit_long_conditions), "exit_long"] = 1

        exit_short_conditions = [
            dataframe.get("do_predict") == 1,
            dataframe.get(ACTION_COLUMN) == RLAgentStrategy._ACTION_EXIT_SHORT,  # 4,
        ]
        dataframe.loc[reduce(lambda x, y: x & y, exit_short_conditions), "exit_short"] = 1

        last_candle = dataframe.iloc[-1]
        if last_candle.get("do_predict") == 2:
            trades = Trade.get_trades_proxy(pair=metadata.get("pair"), is_open=True)
            for trade in trades:
                last_index = dataframe.index[-1]
                if trade.is_short:
                    dataframe.at[last_index, "exit_short"] = 1
                else:
                    dataframe.at[last_index, "exit_long"] = 1

        return dataframe

    def leverage(
        self,
        pair: str,
        current_time: datetime.datetime,
        current_rate: float,
        proposed_leverage: float,
        max_leverage: float,
        entry_tag: str | None,
        side: str,
        **kwargs: Any,
    ) -> float:
        """
        Customize leverage for each new trade. This method is only called in trading modes
        which allow leverage (margin / futures). The strategy is expected to return a
        leverage value between 1.0 and max_leverage.

        :param pair: Pair that's currently analyzed
        :param current_time: datetime object, containing the current datetime
        :param current_rate: Rate, calculated based on pricing settings in exit_pricing.
        :param proposed_leverage: A leverage proposed by the bot.
        :param max_leverage: Max leverage allowed on this pair
        :param entry_tag: Optional entry_tag (buy_tag) if provided with the buy signal.
        :param side: 'long' or 'short' - indicating the direction of the proposed trade
        :return: A leverage amount, which will be between 1.0 and max_leverage.
        """
        configured = self.config.get("leverage")
        warning_kind: str | None = None
        if configured is None:
            requested = proposed_leverage
        else:
            try:
                requested = float(configured)
            except (TypeError, ValueError, OverflowError):
                requested = float("nan")
            if isinstance(configured, bool) or not np.isfinite(requested):
                warning_kind = "invalid"
                requested = proposed_leverage
            elif requested < 1.0:
                warning_kind = "below_minimum"

        warning_state = (warning_kind, repr(configured)) if warning_kind else None
        if warning_state is not None and warning_state != self._leverage_warning_state:
            if warning_kind == "invalid":
                logger.warning("Invalid leverage value %r; using proposed leverage", configured)
            else:
                logger.warning(
                    "Invalid leverage value %r; must be >= 1.0, clamping to 1.0", configured
                )
        self._leverage_warning_state = warning_state
        return float(max(1.0, min(requested, max_leverage)))

    def is_short_allowed(self) -> bool:
        trading_mode = self.config.get("trading_mode")
        # "margin", "futures"
        if trading_mode in {
            RLAgentStrategy._TRADING_MODE_MARGIN,
            RLAgentStrategy._TRADING_MODE_FUTURES,
        }:
            return True
        # "spot"
        elif trading_mode == RLAgentStrategy._TRADING_MODE_SPOT:
            return False
        else:
            raise ValueError(
                f"Config: invalid trading_mode '{trading_mode}'. "
                f"Expected one of: {list(RLAgentStrategy._TRADING_MODES)}"
            )
