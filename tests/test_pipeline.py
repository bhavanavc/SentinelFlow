import unittest
import numpy as np
import pandas as pd
from sentinel.demo import generate
from sentinel.data import normalize_frame, labels_from, split_data, choose_features
from sentinel.model import train, explain, benchmark, calibrate

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate(600)
        cls.det, cls.report, cls.pred = train(cls.df, holdout="unseen_pattern",trees=20)
    def test_holdout_isolation(self):
        names,y = labels_from(self.df)
        tr,va,te,held = split_data(self.df,names,y,holdout="unseen_pattern")
        self.assertFalse(held.iloc[tr].any())
        self.assertFalse(held.iloc[va].any())
        self.assertEqual(int(held.iloc[te].sum()),int(held.sum()))
        self.assertEqual(len(set(tr)&set(te)),0)
    def test_calibration_budget(self):
        self.assertLessEqual(self.report["calibration"]["false_positive_rate"], .05+1e-10)
    def test_zero_budget(self):
        p,a = calibrate(np.array([.9,.1]),np.array([.8,.3]),np.array([0,1]),0)
        self.assertFalse((.9>=p) or (.8>a))
    def test_predictions(self):
        x = self.det.predict(self.df.iloc[:10].drop(columns="label"))
        self.assertEqual(len(x),10)
        self.assertTrue(x.prediction.isin([0,1]).all())
        self.assertTrue((x.prediction == (x.rf_alert|x.anomaly_alert).astype(int)).all())
    def test_explanation(self):
        x = explain(self.det,self.df.iloc[[0]])
        self.assertEqual(len(x),5)
        self.assertTrue(set(x.feature).issubset(self.det.features))
    def test_benchmark(self):
        x = benchmark(self.det,self.df.iloc[:20],8)
        self.assertEqual(x["rows"],20)
        self.assertGreater(x["throughput_rows_per_second"],0)
    def test_missing_feature(self):
        with self.assertRaises(ValueError):
            self.det.predict(self.df.drop(columns=self.det.features[0]))
    def test_label_exclusion(self):
        x = self.df.assign(src_ip=123, attack_cat=1, custom_label=1)
        self.assertNotIn("src_ip",choose_features(x))
        self.assertNotIn("attack_cat",choose_features(x))
    def test_invalid_label(self):
        with self.assertRaises(ValueError):
            labels_from(self.df.assign(label="benign"))
    def test_normalization_collision(self):
        with self.assertRaises(ValueError):
            normalize_frame(pd.DataFrame([[1,2]],columns=["A B","a_b"]))
    def test_held_out_report(self):
        self.assertIn("unseen_attack_recall",self.report)
        self.assertGreater(self.report["metadata"]["held_out_rows"],0)
    def test_feature_reduction(self):
        model,report,_ = train(self.df,holdout="unseen_pattern",max_features=3,trees=10)
        self.assertEqual(len(model.features),3)
if __name__ == "__main__":
    unittest.main()
