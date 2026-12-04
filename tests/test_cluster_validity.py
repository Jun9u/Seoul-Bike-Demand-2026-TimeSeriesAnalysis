import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from validity_future import predict
from validity_methods import dtw_block, fuzzy, representation
from validity_screen import agreement
from validity_shape import normalized, nearest, sbd_matrix


class ValidityTests(unittest.TestCase):
    def test_band_against_scalar_dynamic_program(self):
        rng = np.random.default_rng(8)
        a, b = rng.random((2,7)), rng.random((3,7))
        for r in (0,1,2):
            expected = np.zeros((2,3))
            for i, left in enumerate(a):
                for j, right in enumerate(b):
                    d = np.full((8,8), np.inf)
                    d[0,0] = 0
                    for x in range(1,8):
                        for y in range(1,8):
                            if abs(x-y) <= r:
                                d[x,y] = (left[x-1]-right[y-1])**2+min(d[x-1,y],d[x,y-1],d[x-1,y-1])
                    expected[i,j] = d[-1,-1]
            np.testing.assert_allclose(dtw_block(a,b,r),expected)

    def test_circular_smoothing_keeps_day_types_separate(self):
        p = np.zeros((1,48))
        p[0,23], p[0,35] = 2, 1
        cols = [f"{d}_{h:02}" for d in ("weekday_original","weekend_original") for h in range(24)]
        _, z = representation(pd.DataFrame(p,columns=cols),"joint","moving3")
        self.assertAlmostEqual(z[0,0], 2/9)
        self.assertAlmostEqual(z[0,24], 0)
        self.assertAlmostEqual(z[0,24:].sum(), 1/3)

    def test_fuzzy_partition_and_alignment(self):
        x = np.array([[0.],[.05],[.1],[2.],[2.05],[2.1]])
        u, _, diag = fuzzy(x,2,1.5,7)
        np.testing.assert_allclose(u.sum(axis=1),1)
        self.assertTrue(diag["converged"])
        self.assertGreater(u.max(axis=1).min(),.95)
        self.assertAlmostEqual(agreement(u,u[:,::-1])["membership_tv_mean"],0)

    def test_sbd_matches_all_zero_padded_lags(self):
        x = np.random.default_rng(13).normal(size=(5,24))
        z = normalized(x)
        expected = np.array([[1-np.correlate(a,b,"full").max() for b in z] for a in z])
        np.testing.assert_allclose(sbd_matrix(x),expected,atol=1e-12)
        np.testing.assert_allclose(nearest(z,z)[0],expected,atol=1e-12)

    def test_import_additional_policy_checks_calendar_and_joins_by_id(self):
        import validity_inputs as inputs
        ids = pd.Index(["101","209"], name="station_id")
        dates = pd.date_range("2023-07-01","2024-12-31")
        values = np.ones((2,550,24))
        values[1,0,0] = np.nan
        with TemporaryDirectory() as tmp, patch.object(inputs,"frame",return_value=pd.DataFrame(index=ids)), \
                patch.object(inputs,"collect") as collect:
            path = Path(tmp)/"policy.npz"
            np.savez(path,station_id=ids[::-1].to_numpy(dtype=str),dates=dates.to_numpy(),values=values)
            inputs.import_policy(path,"other")
            np.testing.assert_allclose(collect.call_args.args[1],values[::-1],equal_nan=True)
            np.savez(path,station_id=ids.to_numpy(dtype=str),dates=(dates+pd.Timedelta(days=1)).to_numpy(),values=values)
            with self.assertRaises(ValueError):
                inputs.import_policy(path,"other")

    def test_mixed_templates_use_only_supplied_history(self):
        y = np.array([[.7,.3],[.2,.8]])
        u = np.array([[.9,.1],[.4,.6]])
        weighted = u**1.5
        c = np.stack([np.average(y,axis=0,weights=z) for z in weighted.T])
        predicted,_ = predict([(y,u)],1.5)
        np.testing.assert_allclose(predicted,u@c)


if __name__ == "__main__":
    unittest.main()
