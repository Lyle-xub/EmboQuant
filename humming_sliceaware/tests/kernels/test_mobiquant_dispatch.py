import unittest
from humming.mobiquant_dispatch import replace_exact_rows, replace_interval_rows


def lookup(rows,t):
    for lo,hi,kid,sms in rows:
        if lo<t<=(hi if hi>0 else 1<<30):
            return kid,sms
    raise ValueError(t)


class TestExactSliceDispatch(unittest.TestCase):
    def test_open_end_and_boundaries(self):
        limit=1<<30
        for sentinel in (0,-1):
            old=[[0,8,3,2],[8,sentinel,7,0]]
            for overrides in ({1:(11,4),8:(12,3),9:(13,2),97:(14,0)}, {limit:(19,1)}, {}):
                changed=replace_exact_rows(old,overrides)
                self.assertEqual(changed[-1][1],sentinel)
                for t in (*range(1,112),limit-1,limit):
                    self.assertEqual(lookup(changed,t),overrides.get(t,lookup(old,t)))
                with self.assertRaises(ValueError):lookup(changed,limit+1)
            with self.assertRaises(ValueError):replace_exact_rows(old,{limit+1:(5,2)})

    def test_validated_interval_crosses_original_boundary(self):
        old = [[0, 32, 1, 0], [32, 64, 2, 0], [64, -1, 3, 0]]
        measured = {(30, 37): (9, 0), (60, 64): (10, 4)}
        result = replace_interval_rows(old, measured)
        for t in range(1,101):
            expected = next((entry for (lo,hi),entry in measured.items() if lo<=t<=hi),lookup(old,t))
            self.assertEqual(lookup(result,t),expected)
        with self.assertRaisesRegex(ValueError,"overlap"):
            replace_interval_rows(old, {(30,37):(9,0), (37,38):(8,0)})
        with self.assertRaisesRegex(ValueError,"outside"):
            replace_interval_rows([[0,8,1,0],[9,-1,2,0]], {(8,10):(9,0)})


if __name__=="__main__":unittest.main()
