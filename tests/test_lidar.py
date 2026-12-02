"""LiDAR intake checks: real 6-row public CSV schema + controlled synthetic surfaces."""
import io
import importlib.util
import unittest

import numpy as np

from closedloop import lidar as L


SOURCE = b"index,id,X,Y,Z,Intensity,ReturnNumber,NumberOfReturns,Classification,GpsTime\n" \
         b"0,0,637012.24,849028.31,431.66,143,1,1,1,245381\n" \
         b"1,1,636896.33,849087.7,446.39,18,1,2,1,245381\n" \
         b"2,2,636784.74,849106.66,426.71,118,1,1,1,245382\n" \
         b"3,3,636699.38,848991.01,425.39,100,1,1,1,245383\n" \
         b"4,4,636601.87,849018.6,425.1,124,1,1,1,245383\n" \
         b"5,5,636451.97,849250.59,435.17,48,1,1,1,245384\n"


class LiDARIntakeTest(unittest.TestCase):
    def test_pdal_excerpt_parses_without_inventing_observations(self):
        c = L.read_cloud(SOURCE, "source.csv")
        self.assertEqual(c["total_points"], 6)
        self.assertEqual(c["sampled_points"], 6)
        self.assertAlmostEqual(c["z"].max(), 446.39)
        self.assertEqual(int(c["intensity"][0]), 143)
        with self.assertRaisesRegex(ValueError, "Need at least"):
            L.profiles(c, bins=24, min_per_bin=1)

    def test_spatial_profiles_are_reproducible_and_axis_sensitive(self):
        c = L.demo_cloud(seed=8)
        a = L.profiles(c, bins=48, min_per_bin=5)
        b = L.profiles(c, bins=48, min_per_bin=5)
        self.assertEqual(set(a["series"]), set(b["series"]))
        self.assertTrue(a["axes"]["x"]["valid"])
        self.assertTrue(a["axes"]["y"]["valid"])
        for k in a["series"]:
            np.testing.assert_array_equal(a["series"][k], b["series"][k])
            self.assertEqual(len(a["series"][k]), 48)
            self.assertTrue(np.isfinite(a["series"][k]).all())
        self.assertEqual(int(sum(a["series"]["X point count"])), c["total_points"])
        self.assertGreater(np.std(a["series"]["X mean Z"]), 0.4)

    def test_empty_bins_are_not_interpolated(self):
        c = L.demo_cloud(n=1000, seed=3)
        c["x"] = np.r_[np.linspace(0, 1, 500), np.linspace(9, 10, 500)]
        a = L.profiles(c, bins=24, min_per_bin=2)
        self.assertFalse(a["axes"]["x"]["valid"])
        self.assertNotIn("X mean Z", a["series"])

    def test_sampling_is_deterministic_unique_and_bounded(self):
        idx = L._selection(1_000_000, 10_000, seed=61)
        self.assertEqual(len(idx), 10_000)
        self.assertTrue(np.all(np.diff(idx) > 0))
        np.testing.assert_array_equal(idx, L._selection(1_000_000, 10_000, seed=61))

    def test_invalid_points_are_explicitly_counted(self):
        data = b"X,Y,Z\n1,2,3\n4,5,NaN\n7,8,9\n"
        c = L.read_cloud(data, "points.csv")
        self.assertEqual(c["sampled_points"], 2)
        self.assertEqual(c["removed_invalid_xyz"], 1)

    @unittest.skipUnless(importlib.util.find_spec("laspy"), "laspy installed in repository requirements")
    def test_las_ingest_with_coordinates_and_classification(self):
        import laspy
        hdr = laspy.LasHeader(point_format=3, version="1.2")
        hdr.scales = [0.001, 0.001, 0.001]
        obj = laspy.LasData(hdr)
        obj.x = np.linspace(0, 100, 150)
        obj.y = np.linspace(50, 70, 150)
        obj.z = np.linspace(300, 310, 150)
        obj.intensity = np.arange(150, dtype=np.uint16)
        obj.classification = np.ones(150, dtype=np.uint8)
        buff = io.BytesIO()
        obj.write(buff)
        c = L.read_cloud(buff.getvalue(), "mini.las", max_points=50, seed=1)
        self.assertEqual(c["total_points"], 150)
        self.assertEqual(c["sampled_points"], 50)
        self.assertTrue(np.isfinite(c["z"]).all())
        self.assertTrue((c["classification"] == 1).all())

    def test_rotation_consumes_profiles_without_fake_time_claims(self):
        try:
            from closedloop import rotation as R
        except ImportError:
            self.skipTest("rotation module not in standalone staging directory; runs in actual repository CI")
        p = L.profiles(L.demo_cloud(n=5000, seed=4), bins=24, min_per_bin=4)
        out = R.rotate({"X mean Z": p["series"]["X mean Z"]},
                       curve=None, n_fakes=30, seed=8, max_on=False)
        self.assertEqual(len(out["log"]), len(R.LENSES))
        self.assertTrue(all("stat" in e for e in out["log"]))


if __name__ == "__main__":
    unittest.main()
