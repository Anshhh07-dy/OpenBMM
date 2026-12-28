from baselines.crf.train_crf import leak_free_split, train_and_eval_crf
from experiments.run_smoke_pipeline import make_synthetic_records
from experiments.transfer_matrix import compute_transfer_deltas


def test_crf_pipeline_runs_with_leak_free_split_and_constrained_bio():
    recs = make_synthetic_records()
    tr, dv, te = leak_free_split(recs, train_ratio=0.65, dev_ratio=0.10, seed=7)
    assert len(tr) + len(dv) + len(te) == len(recs)
    _, preds, rep = train_and_eval_crf(tr, te, c1=0.1, c2=0.01, constrain_bio=True, seed=7)
    assert len(preds) == len(te)
    assert rep["strict_span"]["illegal_bio_transitions"] == 0
    assert 0.0 <= rep["strict_span"]["micro_f1"] <= 1.0


def test_transfer_matrix_flags_negative_transfer():
    res = compute_transfer_deltas(
        {
            "mono_bho": {"mbert": [0.70, 0.72]},
            "hi_to_bho": {"mbert": [0.60, 0.62]},
            "joint_bmm": {"mbert": [0.75, 0.77]},
        },
        baseline_key="mono_bho",
    )
    assert res["hi_to_bho"]["mbert"]["negative_transfer"] is True
    assert res["joint_bmm"]["mbert"]["negative_transfer"] is False
