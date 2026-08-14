"""run_my_dt_atari 的轻量统计与数据窗口测试。"""

from __future__ import annotations

import unittest

import numpy as np

from run_my_dt_atari import (
    METHOD_SPECS,
    OFFLINE_PREDICTION_REPEATS,
    TRAINING_SEEDS,
    TrainingWindowDataset,
    classification_rows,
    metric_axis_limits,
    repeat_token_weights,
    tail_action_ids,
)


class RunMyDTAtariTest(unittest.TestCase):
    def test_rollout_runtime_dependencies_are_packaged(self) -> None:
        from atari_dt.config import MAX_EPISODE_STEPS
        from atari_dt.environment import make_vector_evaluation_env

        self.assertGreater(MAX_EPISODE_STEPS, 0)
        self.assertTrue(callable(make_vector_evaluation_env))

    def test_metric_axis_uses_local_data_range(self) -> None:
        lower, upper = metric_axis_limits([0.40, 0.45, 0.50], [0.01, 0.01, 0.01])

        self.assertGreater(lower, 0.0)
        self.assertLess(upper, 1.0)
        self.assertLess(lower, 0.39)
        self.assertGreater(upper, 0.51)

    def test_context_and_seed_protocol(self) -> None:
        # 1. 四个对比方法固定 K=10，单独保留 DT K=50。
        for method in ("baseline", "scope", "game_tars", "outsample"):
            self.assertEqual(METHOD_SPECS[method].context_length, 10)
        self.assertEqual(METHOD_SPECS["dt_k50"].context_length, 50)
        self.assertEqual(METHOD_SPECS["outsample"].checkpoint_source, "baseline")
        self.assertEqual(OFFLINE_PREDICTION_REPEATS, 3)
        self.assertEqual(TRAINING_SEEDS, (123,))

    def test_repeat_weights_reset_at_episode_boundary(self) -> None:
        actions = np.asarray([1, 1, 1, 1, 1, 2], dtype=np.int64)
        done_idxs = np.asarray([3, 6], dtype=np.int64)

        weights = repeat_token_weights(actions, done_idxs)

        np.testing.assert_allclose(weights, [1.0, 0.5, 0.25, 1.0, 0.5, 1.0])

    def test_training_windows_do_not_cross_episodes(self) -> None:
        observations = [
            np.full((4, 2, 2), index, dtype=np.uint8) for index in range(8)
        ]
        actions = np.arange(8, dtype=np.int64) % 4
        done_idxs = np.asarray([4, 8], dtype=np.int64)
        rtgs = np.arange(8, dtype=np.float32)
        timesteps = np.asarray([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)

        dataset = TrainingWindowDataset(
            observations, actions, done_idxs, rtgs, timesteps, context_length=3
        )

        self.assertEqual(dataset.starts.tolist(), [0, 1, 4, 5])
        self.assertEqual(len(dataset), 4)

    def test_scope_selects_exact_top_fifteen_percent(self) -> None:
        episode_length = 22
        observations = [
            np.zeros((4, 2, 2), dtype=np.uint8) for _ in range(episode_length)
        ]
        actions = np.tile(np.asarray([0, 1], dtype=np.int64), episode_length // 2)
        done_idxs = np.asarray([episode_length], dtype=np.int64)
        rtgs = np.zeros(episode_length, dtype=np.float32)
        timesteps = np.arange(episode_length, dtype=np.int64)
        dataset = TrainingWindowDataset(
            observations, actions, done_idxs, rtgs, timesteps, context_length=3
        )

        weights = dataset.scope_sampling_weights()

        self.assertEqual(len(weights), 20)
        self.assertEqual(int(np.count_nonzero(weights == 3.0)), 3)
        self.assertTrue(np.all(np.isin(weights, [1.0, 3.0])))

    def test_tail_is_lowest_frequency_half(self) -> None:
        actions = np.asarray([0] * 8 + [1] * 6 + [2] * 3 + [3], dtype=np.int64)

        tails = tail_action_ids(actions, action_size=4)

        self.assertEqual(tails, (3, 2))

    def test_group_metrics_sum_action_level_tp_fp_fn(self) -> None:
        # 1. 真实 0 被预测成 1 时仍是 Head 内的一次 FP 和一次 FN。
        confusion = np.asarray(
            [
                [1, 1, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 1, 1],
            ],
            dtype=np.int64,
        )
        expert_counts = confusion.sum(axis=1)

        _, groups = classification_rows([confusion], expert_counts, tails=(2, 3))

        head = next(row for row in groups if row["Group"] == "Head")
        tail = next(row for row in groups if row["Group"] == "Tail")
        self.assertEqual(head["TrueCount"], 3)
        self.assertEqual(head["PredCount"], 3.0)
        self.assertEqual(head["TP"], 2.0)
        self.assertEqual(head["FP"], 1.0)
        self.assertEqual(head["FN"], 1.0)
        self.assertAlmostEqual(
            head["Pexpert"], (head["TP"] + head["FN"]) / 6.0
        )
        self.assertAlmostEqual(head["Ppred"], (head["TP"] + head["FP"]) / 6.0)
        self.assertAlmostEqual(head["Precision"], 2.0 / 3.0)
        self.assertAlmostEqual(head["Recall"], 2.0 / 3.0)
        self.assertEqual(tail["TrueCount"], 3)
        self.assertEqual(tail["PredCount"], 3.0)
        self.assertEqual(tail["TP"], 2.0)

    def test_outsample_metrics_average_repeats(self) -> None:
        first = np.asarray([[2, 0], [0, 2]], dtype=np.int64)
        second = np.asarray([[1, 1], [1, 1]], dtype=np.int64)
        third = np.asarray([[0, 2], [2, 0]], dtype=np.int64)

        actions, _ = classification_rows(
            [first, second, third], np.asarray([2, 2]), tails=(1,)
        )

        action_zero = next(row for row in actions if row["Action"] == 0)
        self.assertEqual(action_zero["PredCount"], 2.0)
        self.assertAlmostEqual(action_zero["Precision"], 0.5)
        self.assertAlmostEqual(action_zero["Recall"], 0.5)
        self.assertAlmostEqual(action_zero["F1"], 0.5)


if __name__ == "__main__":
    unittest.main()
