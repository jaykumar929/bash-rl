import unittest

from ordering import order_ids
from validation import check_id


class Scheduler(unittest.TestCase):
    def test_ids(self):
        with self.assertRaises(ValueError):
            check_id(-1)

    def test_priority(self):
        self.assertEqual(order_ids(["12", "3", "3"]), ["3", "3", "12"])

    def test_zero(self):
        self.assertEqual(check_id(0), 0)

    def test_no_jobs(self):
        self.assertEqual(order_ids([]), [])
