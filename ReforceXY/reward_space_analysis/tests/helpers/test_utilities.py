#!/usr/bin/env python3
"""Regression checks for data loading and numerical helper behavior."""

import pickle
import unittest
import warnings
from pathlib import Path

import pandas as pd

from reward_space_analysis import (
    _resolve_operator_path,
    _restricted_loads,
    _RestrictedUnpickler,
    load_real_episodes,
)

from ..constants import TOLERANCE
from ..test_base import RewardSpaceTestBase


class TestLoadRealEpisodes(RewardSpaceTestBase):
    """Unit tests for load_real_episodes."""

    def test_malicious_pickle_payload_is_rejected(self):
        """A pickle that would execute a callable must not be deserialized."""

        class _Explode:
            def __reduce__(self):
                import os

                return (os.system, ("touch /tmp/reward_son_security_pwned",))

        p = Path(self.temp_dir) / "evil.pkl"
        with p.open("wb") as fh:
            pickle.dump(_Explode(), fh)
        with self.assertRaises(ValueError):
            load_real_episodes(p)
        self.assertFalse(Path("/tmp/reward_son_security_pwned").exists())

    def test_restricted_loads_accepts_data_containers(self):
        """DataFrame, dict and list payloads round-trip through the restriction."""
        df = pd.DataFrame({"pnl": [0.01], "trade_duration": [10]})
        self.assertEqual(
            _restricted_loads(pickle.dumps({"transitions": df}))["transitions"].shape, (1, 2)
        )
        self.assertEqual(_restricted_loads(pickle.dumps([{"pnl": 1.0}])), [{"pnl": 1.0}])

    def test_restricted_loads_rejects_pandas_callables(self):
        """pandas callables such as read_pickle are not allowlisted."""
        with self.assertRaises(pickle.UnpicklingError):
            _restricted_loads(b"cpandas\nread_pickle\n(S'things.pkl'\ntR.")

    def test_restricted_loads_protocol2_bytes_roundtrip(self):
        """Protocol 2 bytes values load through the _codecs.encode primitive."""
        records = [{"pnl": 0.01, "episode_id": b"ep-1"}]
        loaded = _restricted_loads(pickle.dumps(records, protocol=2))
        self.assertEqual(loaded, records)

    def test_restricted_loads_indexed_frames_roundtrip(self):
        """Datetime and MultiIndex frames round-trip through the restriction."""
        df = pd.DataFrame(
            {"pnl": [0.01, -0.02]},
            index=pd.MultiIndex.from_tuples([(0, "a"), (1, "b")], names=["g", "k"]),
        )
        loaded = _restricted_loads(pickle.dumps(df))
        pd.testing.assert_frame_equal(loaded, df)
        dated = pd.DataFrame(
            {"pnl": [0.01]}, index=pd.date_range("2024-01-01", periods=1, freq="h")
        )
        pd.testing.assert_frame_equal(_restricted_loads(pickle.dumps(dated)), dated)

    def test_restricted_loads_nullable_arrays_roundtrip(self):
        """Nullable Int64/Float64/boolean frames round-trip through the restriction."""
        df = pd.DataFrame(
            {
                "count": pd.array([1, None], dtype="Int64"),
                "score": pd.array([0.5, None], dtype="Float64"),
                "flag": pd.array([True, None], dtype="boolean"),
            }
        )
        pd.testing.assert_frame_equal(_restricted_loads(pickle.dumps(df)), df)

    def test_restricted_unpickler_accepts_historical_globals(self):
        """Older pandas module paths resolve to the same data classes."""
        import io

        unpickler = _RestrictedUnpickler(io.BytesIO(b""))
        self.assertIs(unpickler.find_class("pandas.core.frame", "DataFrame"), pd.DataFrame)
        self.assertIs(unpickler.find_class("pandas.core.series", "Series"), pd.Series)
        self.assertIs(unpickler.find_class("pandas.core.indexes.base", "Index"), pd.Index)
        self.assertIs(
            unpickler.find_class("pandas.core.indexes.range", "RangeIndex"), pd.RangeIndex
        )

    def test_relative_path_escape_is_rejected(self):
        """A relative path escaping the working directory is rejected."""
        with self.assertRaises(ValueError):
            _resolve_operator_path(Path("..") / "escape.pkl")
        self.assertEqual(
            _resolve_operator_path(Path("sub") / "file.pkl"),
            (Path.cwd() / "sub" / "file.pkl").resolve(),
        )

    def test_repeated_transitions_preserve_multiplicity(self):
        """Repeated values can be distinct transitions and must retain empirical weight."""
        df = pd.DataFrame(
            {
                "pnl": [0.01, 0.01, -0.02],  # first two duplicate
                "trade_duration": [10, 10, 20],
                "idle_duration": [5, 5, 0],
                "position": [1.0, 1.0, 0.0],
                "action": [2.0, 2.0, 0.0],
                "reward": [1.0, 1.0, -0.5],
            }
        )
        p = Path(self.temp_dir) / "dupes.pkl"
        self.write_pickle(df, p)
        loaded = load_real_episodes(p)
        pd.testing.assert_frame_equal(loaded[df.columns], df)

    def test_missing_multiple_required_columns_single_warning(self):
        """Invariant 109: enforce_columns=False fills all missing required cols with NaN and single warning."""
        transitions = [
            {"pnl": 0.02, "trade_duration": 12},  # Missing idle_duration, position, action, reward
            {"pnl": -0.01, "trade_duration": 3},
        ]
        p = Path(self.temp_dir) / "missing_multi.pkl"
        self.write_pickle(transitions, p)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            loaded = load_real_episodes(p, enforce_columns=False)
        required = {"idle_duration", "position", "action", "reward"}
        for col in required:
            self.assertIn(col, loaded.columns)
            self.assertTrue(loaded[col].isna().all(), f"Column {col} should be all NaN")
        msgs = [str(warning.message) for warning in w]
        miss_msgs = [m for m in msgs if "missing columns" in m]
        self.assertEqual(
            len(miss_msgs), 1, f"Expected single missing columns warning (got {miss_msgs})"
        )

    def write_pickle(self, obj, path: Path):
        with path.open("wb") as f:
            pickle.dump(obj, f)

    def test_top_level_dict_transitions(self):
        """Load episodes from pickle with top-level dict containing transitions key."""
        df = pd.DataFrame(
            {
                "pnl": [0.01],
                "trade_duration": [10],
                "idle_duration": [5],
                "position": [1.0],
                "action": [2.0],
                "reward": [1.0],
            }
        )
        p = Path(self.temp_dir) / "top.pkl"
        self.write_pickle({"transitions": df}, p)
        loaded = load_real_episodes(p)
        self.assertIsInstance(loaded, pd.DataFrame)
        self.assertEqual(list(loaded.columns).count("pnl"), 1)
        self.assertEqual(len(loaded), 1)

    def test_mixed_episode_list_warns_and_flattens(self):
        """Load episodes from list with mixed structure (some with transitions, some without)."""
        ep1 = {"episode_id": 1}
        ep2 = {
            "episode_id": 2,
            "transitions": [
                {
                    "pnl": 0.02,
                    "trade_duration": 5,
                    "idle_duration": 0,
                    "position": 1.0,
                    "action": 2.0,
                    "reward": 2.0,
                }
            ],
        }
        p = Path(self.temp_dir) / "mixed.pkl"
        self.write_pickle([ep1, ep2], p)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            loaded = load_real_episodes(p)
            _ = w
        self.assertEqual(len(loaded), 1)
        self.assertPlacesEqual(
            float(loaded.iloc[0]["pnl"]), 0.02, places=TOLERANCE.DECIMAL_PLACES_DATA_LOADING
        )

    def test_non_iterable_transitions_raises(self):
        """Verify ValueError raised when transitions value is not iterable."""
        bad = {"transitions": 123}
        p = Path(self.temp_dir) / "bad.pkl"
        self.write_pickle(bad, p)
        with self.assertRaises(ValueError):
            load_real_episodes(p)

    def test_enforce_columns_false_fills_na(self):
        """Verify enforce_columns=False fills missing required columns with NaN."""
        trans = [
            {"pnl": 0.03, "trade_duration": 10, "idle_duration": 0, "position": 1.0, "action": 2.0}
        ]
        p = Path(self.temp_dir) / "fill.pkl"
        self.write_pickle(trans, p)
        loaded = load_real_episodes(p, enforce_columns=False)
        self.assertIn("reward", loaded.columns)
        self.assertTrue(loaded["reward"].isna().all())

    def test_casting_numeric_strings(self):
        """Verify numeric strings are correctly cast to numeric types during loading."""
        trans = [
            {
                "pnl": "0.04",
                "trade_duration": "20",
                "idle_duration": "0",
                "position": "1.0",
                "action": "2.0",
                "reward": "3.0",
            }
        ]
        p = Path(self.temp_dir) / "strs.pkl"
        self.write_pickle(trans, p)
        loaded = load_real_episodes(p)
        self.assertIn("pnl", loaded.columns)
        self.assertIn(loaded["pnl"].dtype.kind, ("f", "i"))
        self.assertPlacesEqual(
            float(loaded.iloc[0]["pnl"]), 0.04, places=TOLERANCE.DECIMAL_PLACES_DATA_LOADING
        )

    def test_pickled_dataframe_loads(self):
        """Verify pickled DataFrame loads correctly with all required columns."""
        test_episodes = pd.DataFrame(
            {
                "pnl": [0.01, -0.02, 0.03],
                "trade_duration": [10, 20, 15],
                "idle_duration": [5, 0, 8],
                "position": [1.0, 0.0, 1.0],
                "action": [2.0, 0.0, 2.0],
                "reward": [10.5, -5.2, 15.8],
            }
        )
        p = Path(self.temp_dir) / "test_episodes.pkl"
        self.write_pickle(test_episodes, p)
        loaded_data = load_real_episodes(p)
        self.assertIsInstance(loaded_data, pd.DataFrame)
        self.assertEqual(len(loaded_data), 3)
        self.assertIn("pnl", loaded_data.columns)

    def test_nonfinite_numeric_episodes_are_marked_missing(self):
        """Keep transition multiplicity but mark infinite numeric observations missing."""
        episodes = pd.DataFrame(
            {
                "pnl": [0.01, float("inf"), -0.02],
                "trade_duration": [1, 2, 3],
                "idle_duration": [0, 0, 0],
                "position": [1.0, 1.0, 1.0],
                "action": [0.0, 0.0, 0.0],
                "reward": [1.0, 1.0, 1.0],
                "reward_exit": [0.0, float("-inf"), 0.0],
            }
        )
        path = Path(self.temp_dir) / "nonfinite.pkl"
        self.write_pickle(episodes, path)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = load_real_episodes(path)
        self.assertEqual(len(loaded), len(episodes))
        self.assertTrue(pd.isna(loaded.loc[1, "pnl"]))
        self.assertTrue(pd.isna(loaded.loc[1, "reward_exit"]))
        self.assertTrue(any("non-finite" in str(w.message) for w in caught))


if __name__ == "__main__":
    unittest.main()
