"""Patient weighting, rate exclusion and confidence intervals survive CSV reloads."""
import pytest
from roi_codec.analysis import paired_intervals, summarize_records
from roi_codec.io import write_csv


def test_patient_weighting_and_csv_false_flag(tmp_path):
    rows = [dict(method="jpeg2000", gain="1", subject_id=subject,
                 total_bytes="10", pixels="100", roi_psnr=str(score), rate_matched=flag)
            for subject, score, flag in (("a", 10, "True"), ("a", 20, "False"), ("b", 60, "True"))]
    result = summarize_records(rows)[0]
    assert result["roi_psnr"] == 37.5  # Mean of patient means: (15 + 60) / 2.
    assert result["achieved_bpp"] == .8
    assert result["rate_match_failures"] == 1
    assert result["background_psnr"] is None
    rows[0]["rate_matched"] = ""
    assert summarize_records(rows)[0]["rate_match_failures"] == 1


def test_bootstrap_excludes_unmatched_pairs(tmp_path):
    rows = []
    for identity, subject, difference, matched in (("1", "a", 2, True), ("2", "b", 2, True), ("3", "c", 100, False)):
        for method, score in (("jpeg2000", 20), ("roi_gain", 20 + difference)):
            rows.append(dict(id=identity, subject_id=subject, gain=1, method=method,
                             rate_matched=matched, roi_psnr=score, background_psnr=score, global_psnr=score))
    path = tmp_path / "pairs.csv"
    write_csv(path, rows)
    result = paired_intervals(path)[0]
    assert (result["images"], result["subjects"], result["excluded_rate_mismatches"]) == (2, 2, 1)
    assert result["roi_psnr_delta"] == result["roi_psnr_ci95_low"] == result["roi_psnr_ci95_high"] == 2


def test_weighted_loss_is_normalized_and_differentiable():
    import torch
    from roi_codec.losses import weighted_mse
    reconstruction = torch.tensor([1., 0.], requires_grad=True)
    reference = torch.zeros(2)
    mask = torch.tensor([1., 0.])
    loss = weighted_mse(reconstruction, reference, mask, alpha=4)
    assert loss.item() == pytest.approx(5 / 6)
    loss.backward()
    torch.testing.assert_close(reconstruction.grad, torch.tensor([5 / 3, 0.]))
