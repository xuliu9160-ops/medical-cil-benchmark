"""Small numerical checks for selection and paired operating-point semantics."""
import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/retention_analysis"))
from selection import select, source_balanced_average

try:
    import numpy as np
    from analyze import analyze, rank, weighted_rank
    from fit_thresholds import fit, thresholds
except ImportError:
    np = None


class SelectionTests(unittest.TestCase):
    def test_equal_source_weight_differs_from_equal_cell_weight(self):
        cells = [dict(source="CXR", class_id=0, AP=.9)] + [dict(source="CT", class_id=c, AP=.1) for c in range(3)]
        self.assertAlmostEqual(source_balanced_average(cells, sources=("CXR", "CT")), .5)

    def test_boundary_tie_and_no_feasible(self):
        rows = [dict(config_key="z", dev_mAP=.5, dev_Fws=.02),
                dict(config_key="b", dev_mAP=.5+5e-13, dev_Fws=.01),
                dict(config_key="a", dev_mAP=.5, dev_Fws=.01)]
        self.assertEqual(select(rows, "constrained")["config_key"], "a")
        self.assertEqual(select(rows[:1], "constrained")["config_key"], "z")
        self.assertEqual(select(rows, "constrained", .009)["status"], "NO_FEASIBLE")
        self.assertEqual(select(rows+[dict(config_key="bad", dev_mAP=None, dev_Fws=.01)])["status"], "INDETERMINATE")

    def test_balanced_ap_and_no_test_selection(self):
        rows = [dict(config_key="a", dev_mAP=.6, dev_Fws=.03, dev_source_balanced_AP=.5, test_mAP=0),
                dict(config_key="b", dev_mAP=.5, dev_Fws=.01, dev_source_balanced_AP=.7, test_mAP=1)]
        self.assertEqual(select(rows)["config_key"], "a")
        self.assertEqual(select(rows, "max_source_balanced_AP")["config_key"], "b")
        rows[0]["test_mAP"], rows[1]["test_mAP"] = 100, -100
        self.assertEqual(select(rows, "max_source_balanced_AP")["config_key"], "b")


@unittest.skipIf(np is None, "NumPy is required for prediction-level analysis tests")
class PredictionTests(unittest.TestCase):
    def test_weighted_rank_matches_pairwise_auc_and_tie_group_ap(self):
        y = np.array([1, 0, 1, 0, 1])
        p = np.array([.8, .8, .3, .2, .3])
        weights = np.array([[1, 1, 1, 1, 1], [2, 3, 0, 1, 2], [0, 2, 0, 1, 0]])
        actual = weighted_rank(y, p, weights)
        for i, w in enumerate(weights):
            positives, negatives = w[y == 1].sum(), w[y == 0].sum()
            if not positives:
                self.assertTrue(np.isnan(actual[i]).all())
                continue
            numerator = sum(w[a]*w[b]*(float(p[a] > p[b])+.5*float(p[a] == p[b]))
                            for a in np.flatnonzero(y == 1) for b in np.flatnonzero(y == 0))
            self.assertAlmostEqual(actual[i, 1], numerator/(positives*negatives))
            ap = 0.
            for score in set(p):
                selected = p >= score
                if w[selected].sum():
                    precision = w[selected & (y == 1)].sum()/w[selected].sum()
                    ap += precision*w[(p == score) & (y == 1)].sum()/positives
            self.assertAlmostEqual(actual[i, 0], ap)
        np.testing.assert_allclose(rank(y, p), actual[0])

    def test_thresholds_empirical_ties_and_unsupported_class(self):
        result = thresholds(np.array([0, 1, 0, 1]), np.array([.1, .9, .2, .8]))
        self.assertEqual(result, {"sensitivity90": .8, "youden": .8})
        # All predictions tied: Youden ties choose specificity, then threshold.
        tied = thresholds(np.array([0, 1]), np.array([.5, .5]))
        self.assertEqual(tied["sensitivity90"], .5)
        self.assertEqual(tied["youden"], np.nextafter(.5, np.inf))
        self.assertIsNone(thresholds(np.ones(3), np.array([0., .5, 1.]))["youden"])
        with self.assertRaisesRegex(ValueError, "internal_development"):
            fit({"partition": "external_test", "sources": {}}, Path("."))

    def make_fixture(self, directory):
        np.savez(directory/"predictions.npz", sample_ids=np.array(["a", "b", "c", "d"]),
                 patient_ids=np.array(["p1", "p2", "p3", "p4"]),
                 targets=np.array([[1], [1], [1], [0]]), valid=np.ones((4, 1), bool),
                 first=np.array([[.8], [.4], [.9], [.1]]),
                 A=np.array([[.4], [.2], [.7], [.05]]), C=np.array([[.6], [.2], [.7], [.05]]))
        runs = {}
        for role in ("A", "C"):
            for policy, threshold in (("F", .5), ("U", .3)):
                runs[role+"_"+policy] = dict(seed=2027, first="first", final=role, anchors={"CM": "T0"},
                                           first_thresholds={"CM": .5}, final_thresholds={"CM": threshold})
        config = dict(sources={"CXR": dict(npz="predictions.npz", classes=["CM"], monitored=["CM"],
                                           label_views={"main": dict(targets="targets", valid_mask="valid")},
                                           bootstrap=dict(seed=271828, mode="multinomial"), runs=runs)},
                      pairs=[dict(pool="14", seed=2027, policy=p, A="A_"+p, C="C_"+p) for p in ("F", "U")],
                      policy_comparisons=[dict(pool="14", seed=2027, fixed="F", updated="U")])
        return config

    def test_updated_policy_preserves_first_decisions_and_shared_draw_contrast(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            config = self.make_fixture(path)
            analyze(config, path, path/"output", 128)
            with (path/"output/arm_metrics.csv").open() as stream:
                arms = list(csv.DictReader(stream))
            value = lambda run, metric: float(next(r["estimate"] for r in arms if r["run"] == run and r["metric"] == metric))
            self.assertAlmostEqual(value("A_U", "first_sensitivity"), 2/3)
            self.assertEqual(value("A_F", "lost_count"), 1)
            self.assertEqual(value("A_U", "lost_count"), 0)
            self.assertEqual(value("A_U", "sensitivity_change"), 0)
            with (path/"output/policy_metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            contrast = next(r for r in rows if r["metric"] == "L_A_minus_L_C")
            self.assertAlmostEqual(float(contrast["estimate"]), -1/3)
            # Independent expression: only patient p1 changes the lost-positive
            # contrast; denominator is all observed positives in each shared draw.
            w = np.random.default_rng(271828).multinomial(4, [.25]*4, size=128)
            denominator = w[:, :3].sum(1)
            draws = -w[denominator > 0, 0]/denominator[denominator > 0]
            bounds = np.quantile(draws, [.025, .975], method="linear")
            np.testing.assert_allclose([float(contrast["CI_low"]), float(contrast["CI_high"])], bounds)
            self.assertEqual(int(contrast["valid"]), len(draws))
            identities = json.loads((path/"output/input_identity.json").read_text())
            self.assertEqual(identities["sources"]["CXR"]["patients"], 4)

    def test_changed_initial_threshold_is_rejected_for_policy_contrast(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            config = self.make_fixture(path)
            config["sources"]["CXR"]["runs"]["A_U"]["first_thresholds"]["CM"] = .3
            with self.assertRaisesRegex(ValueError, "preserve first-stage"):
                analyze(config, path, path/"output", 128)

    def test_internal_fit_exports_distinct_stage_thresholds_and_input_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            config = self.make_fixture(path)
            source = config["sources"]["CXR"]
            source["fit_view"] = "main"
            result = fit(dict(partition="internal_development", sources={"CXR": source}), path)
            values = result["sources"]["CXR"]["A_F"]["criteria"]["sensitivity90"]
            self.assertEqual(values["first_thresholds"], {"CM": .4})
            self.assertEqual(values["final_thresholds"], {"CM": .2})
            self.assertEqual(len(result["inputs"]["CXR"]["npz_sha256"]), 64)
            self.assertEqual(result["sources"]["CXR"]["A_F"]["support"]["CM"]["positive"], 3)

    def test_legacy_fixed_thresholds_equal_explicit_fixed_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            config = self.make_fixture(path)
            config["pairs"] = [dict(pool="14", seed=2027, A="A_F", C="C_F")]
            config.pop("policy_comparisons")
            config["sources"]["CXR"]["runs"] = {k:v for k,v in config["sources"]["CXR"]["runs"].items() if k.endswith("_F")}
            legacy = copy.deepcopy(config)
            for run in legacy["sources"]["CXR"]["runs"].values():
                run["thresholds"] = run.pop("first_thresholds")
                run.pop("final_thresholds")
            analyze(config, path, path/"explicit", 128)
            analyze(legacy, path, path/"legacy", 128)
            for name in ("arm_metrics.csv", "paired_metrics.csv", "paired_seed_summary.csv"):
                self.assertEqual((path/"explicit"/name).read_bytes(), (path/"legacy"/name).read_bytes())


if __name__ == "__main__":
    unittest.main()
