import unittest

from replay import Context, Rating, prepare, replay


class ReplayTests(unittest.TestCase):
    def test_future_ratings_do_not_enter_training_and_logger_is_repeatable(self):
        rows = [Rating(1 + i % 2, i, 4.0, i) for i in range(40)]
        train, stream = prepare(rows, 42, 2)
        self.assertEqual((train, stream), prepare(rows, 42, 2))
        self.assertLess(max(row.timestamp for row in train), 32)
        self.assertTrue(all(min(ctx.candidates) >= 32 for ctx in stream))
        self.assertTrue(all(ctx.logged_action in ctx.candidates for ctx in stream))

    def test_policy_does_not_get_reward_for_unlogged_actions(self):
        train = [Rating(1, 10, 4, 1), Rating(2, 10, 5, 2), Rating(2, 11, 1, 3)]
        stream = [Context(1, (10, 11), 11, 1)]
        report = replay(train, stream)
        self.assertEqual(report["popularity"]["matched"], 0)
        self.assertIsNone(report["popularity"]["mean_reward"])
