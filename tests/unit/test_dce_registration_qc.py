"""Test registration QC with masks supplied on different image grids."""

import shutil
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pytest


def _save_volume(path: Path, data: np.ndarray, affine: np.ndarray) -> None:
    nib.save(nib.Nifti1Image(data, affine), str(path))


def _identity_flirt_mat(path: Path) -> None:
    np.savetxt(str(path), np.eye(4), fmt="%.6f")


class TestTransformMaskToGrid:
    """Helper-level test for transform_mask_to_grid same-space shortcut."""

    def test_same_space_shortcut_produces_dce_grid_mask(
        self, tmp_path: Path
    ) -> None:
        """Matching grids use NumPy binarization and SciPy hole filling."""
        from pmriprep.utils.registration import transform_mask_to_grid

        affine = np.diag([2.0, 2.0, 2.0, 1.0])
        mask_data = np.zeros((8, 8, 4), dtype=np.uint8)
        mask_data[2:6, 2:6, 1:3] = 1
        ref_data = np.ones((8, 8, 4), dtype=np.float32)

        mask_file = tmp_path / "mask.nii.gz"
        ref_file = tmp_path / "ref.nii.gz"
        mat_file = tmp_path / "identity.mat"
        _save_volume(mask_file, mask_data, affine)
        _save_volume(ref_file, ref_data, affine)
        _identity_flirt_mat(mat_file)

        out = transform_mask_to_grid(
            str(mask_file),
            str(ref_file),
            str(mat_file),
            out_dir=tmp_path,
        )
        assert out
        out_img = nib.load(out)
        assert out_img.shape == (8, 8, 4)
        out_data = np.asarray(out_img.dataobj)
        np.testing.assert_array_equal(out_data, mask_data)

    def test_returns_empty_when_mask_unset(self, tmp_path: Path) -> None:
        """Unset mask returns "" so downstream traits.Str ports accept it."""
        from pmriprep.utils.registration import transform_mask_to_grid

        ref_file = tmp_path / "ref.nii.gz"
        _save_volume(
            ref_file,
            np.ones((4, 4, 2), dtype=np.float32),
            np.eye(4),
        )
        assert transform_mask_to_grid(None, str(ref_file), None) == ""


class TestDCERegistrationQCMaskRegression:
    """QC resamples an anatomical-grid mask to the DCE image grid before scoring."""

    def test_qc_metrics_populate_when_input_mask_in_anat_space(
        self, tmp_path: Path
    ) -> None:
        from pmriprep.interfaces.dce import DCERegistration

        # DCE-space images (8,8,4 grid) — identical so metrics are well-defined
        dce_affine = np.diag([2.0, 2.0, 2.0, 1.0])
        rng = np.random.default_rng(0)
        dce_mean_data = rng.uniform(50.0, 200.0, size=(8, 8, 4)).astype(np.float32)
        registered_t1w_data = dce_mean_data.copy()

        # Anat-space mask on a different grid (16,16,8) — the shape that
        # exercises the cross-grid mask path.
        anat_affine = np.diag([1.0, 1.0, 1.0, 1.0])
        anat_mask_data = np.zeros((16, 16, 8), dtype=np.uint8)
        anat_mask_data[2:14, 2:14, 1:7] = 1

        # DCE-grid mask that the resampler is expected to produce.
        dce_mask_data = np.ones((8, 8, 4), dtype=np.int16)
        native_mask_data = np.zeros((8, 8, 4), dtype=np.int16)
        native_mask_data[2:6, 2:6, 1:3] = 1

        t1w_file = tmp_path / "t1w.nii.gz"
        dce_mean_file = tmp_path / "dce_mean.nii.gz"
        registered_t1w_file = tmp_path / "registered_t1w.nii.gz"
        anat_mask_file = tmp_path / "brain_mask_anat.nii.gz"
        dce_mask_file = tmp_path / "brain_mask_dce.nii.gz"
        native_mask_file = tmp_path / "native_brain_mask_dce.nii.gz"
        out_matrix = tmp_path / "registration.mat"

        _save_volume(t1w_file, anat_mask_data.astype(np.float32), anat_affine)
        _save_volume(dce_mean_file, dce_mean_data, dce_affine)
        _save_volume(registered_t1w_file, registered_t1w_data, dce_affine)
        _save_volume(anat_mask_file, anat_mask_data, anat_affine)
        _save_volume(dce_mask_file, dce_mask_data, dce_affine)
        _save_volume(native_mask_file, native_mask_data, dce_affine)
        _identity_flirt_mat(out_matrix)

        interface = DCERegistration()
        interface.inputs.t1w_file = str(t1w_file)
        interface.inputs.dce_mean = str(dce_mean_file)
        interface.inputs.brain_mask = str(anat_mask_file)
        interface.inputs.native_brain_mask = str(native_mask_file)
        interface.inputs.out_file = str(registered_t1w_file)
        interface.inputs.out_matrix = str(out_matrix)

        # Patch transform_mask_to_grid where _compute_qc_metrics imports
        # it (inside the method body) so the test does not depend on
        # FLIRT being installed.
        with patch(
            "pmriprep.utils.registration.transform_mask_to_grid",
            return_value=str(dce_mask_file),
        ):
            qc_metrics = interface._compute_qc_metrics(
                str(registered_t1w_file),
                str(dce_mean_file),
                foreground_dice=0.95,
            )

        assert "nmi" in qc_metrics, qc_metrics
        assert "correlation" in qc_metrics, qc_metrics
        assert "dice" in qc_metrics, qc_metrics
        assert np.isfinite(qc_metrics["nmi"])
        assert np.isfinite(qc_metrics["correlation"])
        assert np.isfinite(qc_metrics["dice"])

        assert qc_metrics["qc_status"] == "PASS", qc_metrics
        assert qc_metrics["dice_source"] == "brain_mask"
        assert qc_metrics["brain_mask_used"] is True
        assert qc_metrics["native_perfusion_mask_metrics_role"] == (
            "descriptive_not_gated"
        )
        assert qc_metrics["native_perfusion_mask_used"] is True
        assert qc_metrics["native_perfusion_mask_dice"] < 0.5
        assert qc_metrics["native_perfusion_mask_correlation"] == pytest.approx(1.0)
        assert np.isfinite(qc_metrics["native_perfusion_mask_nmi"])

    def test_qc_status_unknown_when_mask_resample_returns_empty(
        self, tmp_path: Path
    ) -> None:
        """If the resampler returns "" (transform unavailable), the DICE
        branch short-circuits but NMI/Correlation still compute unmasked.
        ``brain_mask_used`` reports False and the quantitative gate fails closed.
        """
        from pmriprep.interfaces.dce import DCERegistration

        dce_affine = np.diag([2.0, 2.0, 2.0, 1.0])
        anat_affine = np.diag([1.0, 1.0, 1.0, 1.0])
        rng = np.random.default_rng(1)
        dce_mean_data = rng.uniform(50.0, 200.0, size=(8, 8, 4)).astype(np.float32)
        registered_t1w_data = dce_mean_data.copy()

        anat_mask_data = np.ones((16, 16, 8), dtype=np.uint8)

        t1w_file = tmp_path / "t1w.nii.gz"
        dce_mean_file = tmp_path / "dce_mean.nii.gz"
        registered_t1w_file = tmp_path / "registered_t1w.nii.gz"
        anat_mask_file = tmp_path / "brain_mask_anat.nii.gz"
        out_matrix = tmp_path / "registration.mat"

        _save_volume(t1w_file, anat_mask_data.astype(np.float32), anat_affine)
        _save_volume(dce_mean_file, dce_mean_data, dce_affine)
        _save_volume(registered_t1w_file, registered_t1w_data, dce_affine)
        _save_volume(anat_mask_file, anat_mask_data, anat_affine)
        _identity_flirt_mat(out_matrix)

        interface = DCERegistration()
        interface.inputs.t1w_file = str(t1w_file)
        interface.inputs.dce_mean = str(dce_mean_file)
        interface.inputs.brain_mask = str(anat_mask_file)
        interface.inputs.out_file = str(registered_t1w_file)
        interface.inputs.out_matrix = str(out_matrix)

        with patch(
            "pmriprep.utils.registration.transform_mask_to_grid",
            return_value="",
        ):
            qc_metrics = interface._compute_qc_metrics(
                str(registered_t1w_file),
                str(dce_mean_file),
                foreground_dice=0.95,
            )

        # NMI / Correlation still compute (unmasked); DICE absent.
        assert "nmi" in qc_metrics
        assert "correlation" in qc_metrics
        assert "dice" not in qc_metrics
        assert qc_metrics["dice_source"] == "brain_mask"
        assert qc_metrics["brain_mask_used"] is False
        assert qc_metrics["missing_required_metrics"] == ["dice"]
        assert qc_metrics["qc_status"] == "UNKNOWN"


def test_header_alignment_retained_when_fitted_overlap_is_worse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Registration optimization cannot replace a clearly better header alignment."""
    from pmriprep.interfaces.dce import DCERegistration
    from pmriprep.utils import registration

    paths = {
        name: tmp_path / name
        for name in (
            "header.nii.gz",
            "header.mat",
            "path_a.nii.gz",
            "path_a.mat",
            "path_b.nii.gz",
            "path_b.mat",
            "dce_mean.nii.gz",
        )
    }
    for path in paths.values():
        path.touch()

    overlap = {
        str(paths["header.nii.gz"]): 0.947,
        str(paths["path_a.nii.gz"]): 0.055,
        str(paths["path_b.nii.gz"]): 0.055,
    }
    monkeypatch.setattr(
        registration,
        "compute_dice_for_selection",
        lambda moving, _fixed: overlap[moving],
    )

    selected = DCERegistration()._select_best_path(
        header_aligned_file=str(paths["header.nii.gz"]),
        header_matrix=str(paths["header.mat"]),
        out_file_a=str(paths["path_a.nii.gz"]),
        out_matrix_a=str(paths["path_a.mat"]),
        out_file_b=str(paths["path_b.nii.gz"]),
        out_matrix_b=str(paths["path_b.mat"]),
        dce_mean=str(paths["dce_mean.nii.gz"]),
    )

    assert selected == (
        str(paths["header.nii.gz"]),
        str(paths["header.mat"]),
        0.947,
        0.055,
        0.055,
        "header",
        0.947,
    )


def test_header_alignment_retained_for_submargin_fitted_improvement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A negligible fitted-overlap gain does not displace header alignment."""
    from pmriprep.interfaces.dce import DCERegistration
    from pmriprep.utils import registration

    paths = {
        name: tmp_path / name
        for name in (
            "header.nii.gz",
            "header.mat",
            "path_a.nii.gz",
            "path_a.mat",
            "path_b.nii.gz",
            "path_b.mat",
            "dce_mean.nii.gz",
        )
    }
    for path in paths.values():
        path.touch()
    overlap = {
        str(paths["header.nii.gz"]): 0.925,
        str(paths["path_a.nii.gz"]): 0.930,
        str(paths["path_b.nii.gz"]): 0.900,
    }
    monkeypatch.setattr(
        registration,
        "compute_dice_for_selection",
        lambda moving, _fixed: overlap[moving],
    )

    selected = DCERegistration()._select_best_path(
        header_aligned_file=str(paths["header.nii.gz"]),
        header_matrix=str(paths["header.mat"]),
        out_file_a=str(paths["path_a.nii.gz"]),
        out_matrix_a=str(paths["path_a.mat"]),
        out_file_b=str(paths["path_b.nii.gz"]),
        out_matrix_b=str(paths["path_b.mat"]),
        dce_mean=str(paths["dce_mean.nii.gz"]),
    )

    assert selected[-2] == "header"
    assert selected[-1] == 0.925


def test_fitted_registration_selected_for_material_overlap_improvement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fitted path replaces header alignment when overlap clearly improves."""
    from pmriprep.interfaces.dce import DCERegistration
    from pmriprep.utils import registration

    paths = {
        name: tmp_path / name
        for name in (
            "header.nii.gz",
            "header.mat",
            "path_a.nii.gz",
            "path_a.mat",
            "path_b.nii.gz",
            "path_b.mat",
            "dce_mean.nii.gz",
        )
    }
    for path in paths.values():
        path.touch()
    overlap = {
        str(paths["header.nii.gz"]): 0.925,
        str(paths["path_a.nii.gz"]): 0.950,
        str(paths["path_b.nii.gz"]): 0.900,
    }
    monkeypatch.setattr(
        registration,
        "compute_dice_for_selection",
        lambda moving, _fixed: overlap[moving],
    )

    selected = DCERegistration()._select_best_path(
        header_aligned_file=str(paths["header.nii.gz"]),
        header_matrix=str(paths["header.mat"]),
        out_file_a=str(paths["path_a.nii.gz"]),
        out_matrix_a=str(paths["path_a.mat"]),
        out_file_b=str(paths["path_b.nii.gz"]),
        out_matrix_b=str(paths["path_b.mat"]),
        dce_mean=str(paths["dce_mean.nii.gz"]),
    )

    assert selected[-2] == "A"
    assert selected[-1] == 0.950


def test_transform_offset_from_header_reports_physical_motion(
    tmp_path: Path,
) -> None:
    """Registration offset is reported in physical units without a QC cutoff."""
    from pmriprep.interfaces.dce import DCERegistration
    from pmriprep.utils.registration import write_ras_transform_to_fsl

    moving = tmp_path / "moving.nii.gz"
    reference = tmp_path / "reference.nii.gz"
    header_matrix = tmp_path / "header.mat"
    selected_matrix = tmp_path / "selected.mat"
    affine = np.diag([2.0, 2.0, 3.0, 1.0])
    _save_volume(moving, np.ones((8, 8, 6)), affine)
    _save_volume(reference, np.ones((8, 8, 6)), affine)
    write_ras_transform_to_fsl(
        np.eye(4), moving, reference, header_matrix
    )
    selected_ras = np.eye(4)
    selected_ras[:3, 3] = [3.0, 4.0, 0.0]
    write_ras_transform_to_fsl(
        selected_ras, moving, reference, selected_matrix
    )

    metrics = DCERegistration._transform_offset_from_header(
        selected_matrix=str(selected_matrix),
        header_matrix=str(header_matrix),
        moving_file=str(moving),
        reference_file=str(reference),
    )

    assert metrics["selected_vs_header_origin_translation_mm"] == pytest.approx(5.0)
    assert metrics["selected_vs_header_rotation_degrees"] == pytest.approx(0.0)
    assert metrics["selected_vs_header_rms_displacement_mm"] == pytest.approx(5.0)


def test_fsl_header_matrix_is_identity_in_original_moving_frame(
    tmp_path: Path,
) -> None:
    """Header transfer matrix represents world identity for the original source."""
    from nitransforms.linear import Affine

    from pmriprep.utils.registration import write_ras_transform_to_fsl

    moving = tmp_path / "moving.nii.gz"
    reference = tmp_path / "reference.nii.gz"
    matrix = tmp_path / "header.mat"
    moving_affine = np.array([
        [1.0, 0.0, 0.0, -88.0],
        [0.0, 1.0, 0.0, -105.0],
        [0.0, 0.0, 1.0, -70.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    reference_affine = np.array([
        [2.5, 0.0, 0.0, -68.0],
        [0.0, 2.5, 0.0, -90.0],
        [0.0, 0.0, 4.0, -60.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    _save_volume(moving, np.ones((16, 16, 16)), moving_affine)
    _save_volume(reference, np.ones((8, 8, 8)), reference_affine)

    write_ras_transform_to_fsl(np.eye(4), moving, reference, matrix)
    decoded = Affine.from_filename(
        matrix,
        fmt="fsl",
        reference=reference,
        moving=moving,
    )

    np.testing.assert_allclose(decoded.matrix, np.eye(4), atol=1e-7)


def test_reframed_path_a_preserves_world_transform(tmp_path: Path) -> None:
    """Path-A matrix retains its world transform for the original source grid."""
    from nitransforms.linear import Affine

    from pmriprep.utils.registration import (
        reframe_fsl_transform,
        write_ras_transform_to_fsl,
    )

    original = tmp_path / "original.nii.gz"
    header = tmp_path / "header.nii.gz"
    reference = tmp_path / "reference.nii.gz"
    path_a_header = tmp_path / "path_a_header.mat"
    path_a_original = tmp_path / "path_a_original.mat"
    _save_volume(original, np.ones((16, 16, 16)), np.diag([1.0, 1.0, 1.0, 1.0]))
    _save_volume(header, np.ones((8, 8, 8)), np.diag([2.0, 2.0, 2.0, 1.0]))
    _save_volume(reference, np.ones((8, 8, 8)), np.diag([2.0, 2.0, 2.0, 1.0]))
    ras_transform = np.eye(4)
    ras_transform[:3, 3] = [2.0, -3.0, 1.5]
    write_ras_transform_to_fsl(
        ras_transform, header, reference, path_a_header
    )

    reframe_fsl_transform(
        path_a_header,
        header,
        original,
        reference,
        path_a_original,
    )
    decoded = Affine.from_filename(
        path_a_original,
        fmt="fsl",
        reference=reference,
        moving=original,
    )

    np.testing.assert_allclose(decoded.matrix, ras_transform, atol=1e-7)


@pytest.mark.skipif(shutil.which("flirt") is None, reason="FSL FLIRT unavailable")
def test_header_matrix_applies_original_source_to_reference_grid(
    tmp_path: Path,
) -> None:
    """Published header matrix reproduces header transfer from the original grid."""
    import subprocess

    from pmriprep.interfaces.dce import DCERegistration

    moving = tmp_path / "moving.nii.gz"
    reference = tmp_path / "reference.nii.gz"
    matrix = tmp_path / "header.mat"
    reapplied = tmp_path / "reapplied.nii.gz"
    moving_data = np.zeros((16, 16, 16), dtype=np.float32)
    moving_data[4:12, 5:13, 3:11] = 100.0
    moving_affine = np.array([
        [1.0, 0.0, 0.0, -8.0],
        [0.0, 1.0, 0.0, -8.0],
        [0.0, 0.0, 1.0, -8.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    reference_affine = np.array([
        [2.0, 0.0, 0.0, -6.0],
        [0.0, 2.0, 0.0, -7.0],
        [0.0, 0.0, 2.0, -5.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    _save_volume(moving, moving_data, moving_affine)
    _save_volume(reference, np.ones((8, 8, 8)), reference_affine)
    expected = tmp_path / "header_aligned.nii.gz"
    DCERegistration._run_header_alignment(
        str(moving),
        str(reference),
        str(expected),
        str(matrix),
    )

    subprocess.run(
        [
            "flirt",
            "-in",
            str(moving),
            "-ref",
            str(reference),
            "-applyxfm",
            "-init",
            str(matrix),
            "-interp",
            "trilinear",
            "-out",
            str(reapplied),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    expected_data = np.asarray(nib.load(expected).dataobj)
    reapplied_data = np.asarray(nib.load(reapplied).dataobj)
    np.testing.assert_allclose(reapplied_data, expected_data, atol=1e-4)


@pytest.mark.parametrize("rounding_mm", [0., 1.5e-5])
def test_matching_header_grids_preserve_border_voxels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rounding_mm: float,
) -> None:
    """Header rounding preserves all samples and publishes their voxel mapping."""
    from nitransforms.linear import Affine
    from pmriprep.interfaces.dce import DCERegistration

    moving = tmp_path / "moving.nii.gz"
    reference = tmp_path / "reference.nii.gz"
    output = tmp_path / "aligned.nii.gz"
    matrix = tmp_path / "header.mat"
    data = np.arange(1, 513, dtype=np.float32).reshape((8, 8, 8))
    moving_affine = np.diag([1.25, 1.25, 4., 1.])
    moving_affine[:3, 3] = [-100., -90., -40.]
    reference_affine = moving_affine.copy()
    reference_affine[2, 3] -= rounding_mm
    _save_volume(moving, data, moving_affine)
    _save_volume(reference, np.ones_like(data), reference_affine)

    def unexpected_resampling(*args, **kwargs):
        raise AssertionError("Matching grids must preserve the original samples")

    monkeypatch.setattr("pmriprep.interfaces.dce.FLIRT.run", unexpected_resampling)
    DCERegistration._run_header_alignment(
        str(moving), str(reference), str(output), str(matrix),
    )
    result = nib.load(output)
    np.testing.assert_array_equal(result.get_fdata(), data)
    np.testing.assert_array_equal(result.affine, nib.load(reference).affine)
    assert result.get_data_dtype() == np.dtype("float32")
    transform = Affine.from_filename(matrix, fmt="fsl", moving=moving, reference=reference)
    voxel_mapping = (
        np.linalg.inv(nib.load(moving).affine)
        @ transform.matrix @ nib.load(reference).affine
    )
    np.testing.assert_allclose(voxel_mapping, np.eye(4), atol=1e-10)


class TestDCERegistrationQCStatusGating:
    """qc_status routing under the recalibrated cross-modal thresholds.

    Stubs the metric helpers so the test exercises only the threshold
    table + decision block — independent of FSL availability.
    """

    @pytest.mark.parametrize(
        "dice,corr,nmi,det,expected",
        [
            (0.96, 0.08, 0.04, 1.00, "PASS"),
            (0.96, 0.02, 0.04, 1.00, "POOR"),
            (0.96, 0.05, 0.04, 1.00, "PASS"),
            (0.70, 0.20, 0.05, 1.00, "POOR"),
            (0.96, 0.20, 0.05, 1.30, "WARN"),
            (0.96, 0.40, 0.50, 1.00, "PASS"),
        ],
        ids=[
            "clean_cross_modal",
            "corr_below_floor",
            "corr_in_advisory_band",
            "dice_below_min",
            "det_out_of_range",
            "high_nmi_no_warning",
        ],
    )
    def test_qc_status_routing(
        self, tmp_path, dice, corr, nmi, det, expected,
    ):
        from pmriprep.interfaces.dce import DCERegistration

        dce_affine = np.diag([2.0, 2.0, 2.0, 1.0])
        rng = np.random.default_rng(0)
        dce_mean_data = rng.uniform(50.0, 200.0, size=(8, 8, 4)).astype(np.float32)
        registered_t1w_data = dce_mean_data.copy()
        anat_mask_data = np.ones((8, 8, 4), dtype=np.uint8)

        t1w_file = tmp_path / "t1w.nii.gz"
        dce_mean_file = tmp_path / "dce_mean.nii.gz"
        registered_t1w_file = tmp_path / "registered_t1w.nii.gz"
        anat_mask_file = tmp_path / "brain_mask.nii.gz"
        out_matrix = tmp_path / "registration.mat"

        _save_volume(t1w_file, anat_mask_data.astype(np.float32), dce_affine)
        _save_volume(dce_mean_file, dce_mean_data, dce_affine)
        _save_volume(registered_t1w_file, registered_t1w_data, dce_affine)
        _save_volume(anat_mask_file, anat_mask_data, dce_affine)
        _identity_flirt_mat(out_matrix)

        interface = DCERegistration()
        interface.inputs.t1w_file = str(t1w_file)
        interface.inputs.dce_mean = str(dce_mean_file)
        interface.inputs.brain_mask = str(anat_mask_file)
        interface.inputs.out_file = str(registered_t1w_file)
        interface.inputs.out_matrix = str(out_matrix)

        with patch(
            "pmriprep.utils.registration.transform_mask_to_grid",
            return_value=str(anat_mask_file),
        ), patch(
            "pmriprep.utils.registration.calculate_nmi_from_files",
            return_value=nmi,
        ), patch(
            "pmriprep.utils.registration.calculate_correlation_from_files",
            return_value=corr,
        ), patch(
            "pmriprep.utils.registration.calculate_dice",
            return_value=dice,
        ), patch.object(
            DCERegistration, "_check_transform_determinant",
            return_value=det,
        ):
            qc_metrics = interface._compute_qc_metrics(
                str(registered_t1w_file), str(dce_mean_file)
            )

        assert qc_metrics["qc_status"] == expected, qc_metrics
        assert qc_metrics["qc_status_basis"] == (
            "final_dce_space_brain_mask_dice_and_correlation"
        )
        assert qc_metrics["dice_source"] == "brain_mask"
        assert qc_metrics["qc_status_thresholds"] == {
            "dice_min": 0.80,
            "correlation_min": 0.03,
        }
        assert "missing_required_metrics" not in qc_metrics

    @pytest.mark.parametrize(
        "foreground_dice,expected",
        [(0.85, "PASS"), (0.75, "POOR"), (None, "UNKNOWN")],
        ids=["accepted", "rejected", "unavailable"],
    )
    def test_unmasked_registration_uses_selected_foreground_overlap(
        self,
        tmp_path: Path,
        foreground_dice: float | None,
        expected: str,
    ) -> None:
        """Unmasked VFA/AFI registrations use labelled foreground overlap."""
        from pmriprep.interfaces.dce import DCERegistration

        affine = np.eye(4)
        data = np.random.default_rng(29).uniform(10.0, 100.0, size=(6, 6, 4))
        t1w_file = tmp_path / "t1w.nii.gz"
        dce_mean_file = tmp_path / "dce_mean.nii.gz"
        registered_t1w_file = tmp_path / "registered_t1w.nii.gz"
        out_matrix = tmp_path / "registration.mat"
        _save_volume(t1w_file, data, affine)
        _save_volume(dce_mean_file, data, affine)
        _save_volume(registered_t1w_file, data, affine)
        _identity_flirt_mat(out_matrix)

        interface = DCERegistration()
        interface.inputs.t1w_file = str(t1w_file)
        interface.inputs.dce_mean = str(dce_mean_file)
        interface.inputs.out_file = str(registered_t1w_file)
        interface.inputs.out_matrix = str(out_matrix)

        with patch(
            "pmriprep.utils.registration.calculate_nmi_from_files",
            return_value=0.5,
        ), patch(
            "pmriprep.utils.registration.calculate_correlation_from_files",
            return_value=0.9,
        ), patch.object(
            DCERegistration, "_check_transform_determinant", return_value=1.0,
        ):
            qc_metrics = interface._compute_qc_metrics(
                str(registered_t1w_file),
                str(dce_mean_file),
                foreground_dice=foreground_dice,
            )

        assert qc_metrics["dice_source"] == "foreground_overlap"
        assert qc_metrics["qc_status_basis"] == (
            "final_dce_space_foreground_overlap_and_correlation"
        )
        assert qc_metrics["brain_mask_used"] is False
        assert qc_metrics["qc_status"] == expected
        if foreground_dice is None:
            assert "dice" not in qc_metrics
            assert qc_metrics["missing_required_metrics"] == ["dice"]
        else:
            assert qc_metrics["dice"] == pytest.approx(foreground_dice)

    def test_qc_status_unknown_when_required_metric_fails(
        self, tmp_path: Path,
    ) -> None:
        """A metric implementation error cannot default the transfer gate to PASS."""
        from pmriprep.interfaces.dce import DCERegistration

        affine = np.eye(4)
        data = np.random.default_rng(23).uniform(10.0, 100.0, size=(6, 6, 4))
        mask = np.ones(data.shape, dtype=np.uint8)
        t1w_file = tmp_path / "t1w.nii.gz"
        dce_mean_file = tmp_path / "dce_mean.nii.gz"
        registered_t1w_file = tmp_path / "registered_t1w.nii.gz"
        mask_file = tmp_path / "brain_mask.nii.gz"
        out_matrix = tmp_path / "registration.mat"
        _save_volume(t1w_file, data, affine)
        _save_volume(dce_mean_file, data, affine)
        _save_volume(registered_t1w_file, data, affine)
        _save_volume(mask_file, mask, affine)
        _identity_flirt_mat(out_matrix)

        interface = DCERegistration()
        interface.inputs.t1w_file = str(t1w_file)
        interface.inputs.dce_mean = str(dce_mean_file)
        interface.inputs.brain_mask = str(mask_file)
        interface.inputs.out_file = str(registered_t1w_file)
        interface.inputs.out_matrix = str(out_matrix)

        with patch(
            "pmriprep.utils.registration.transform_mask_to_grid",
            return_value=str(mask_file),
        ), patch(
            "pmriprep.utils.registration.calculate_correlation_from_files",
            side_effect=RuntimeError("injected correlation failure"),
        ):
            qc_metrics = interface._compute_qc_metrics(
                str(registered_t1w_file), str(dce_mean_file)
            )

        assert np.isfinite(qc_metrics["dice"])
        assert qc_metrics["dice_source"] == "brain_mask"
        assert "correlation" not in qc_metrics
        assert qc_metrics["missing_required_metrics"] == ["correlation"]
        assert qc_metrics["qc_status"] == "UNKNOWN"


@pytest.mark.parametrize("selected", ["header", "A", "B"])
def test_registration_reports_applied_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selected: str,
) -> None:
    """Public provenance follows the selected transform and copied image."""
    from types import SimpleNamespace
    from pmriprep.interfaces.dce import DCERegistration
    from pmriprep.utils import registration, transforms

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source.nii.gz"
    _save_volume(source, np.ones((3, 3, 3)), np.eye(4))
    interface = DCERegistration(t1w_file=str(source), dce_mean=str(source))

    def header(moving: str, fixed: str, image: str, matrix: str) -> None:
        _save_volume(Path(image), np.ones((3, 3, 3)), np.eye(4))
        _identity_flirt_mat(Path(matrix))

    def fitted(**kwargs: object) -> None:
        for suffix, value in (("a", 2.0), ("b", 3.0)):
            _save_volume(Path(str(kwargs[f"out_file_{suffix}"])),
                         np.full((3, 3, 3), value), np.eye(4))
            _identity_flirt_mat(Path(str(kwargs[f"out_matrix_{suffix}"])))

    def overlap(moving: str, fixed: str) -> float:
        tag = "A" if "pathA" in moving else "B" if "pathB" in moving else "header"
        return 0.98 if tag == selected else 0.90

    monkeypatch.setattr(interface, "_run_header_alignment", header)
    monkeypatch.setattr(interface, "_run_flirt_dual_path", fitted)
    monkeypatch.setattr(interface, "_compute_qc_metrics", lambda *a, **k: {})
    monkeypatch.setattr(registration, "compute_dice_for_selection", overlap)
    monkeypatch.setattr(transforms, "fsl_to_x5", lambda *a, **k: "transform.h5")
    interface._run_interface(SimpleNamespace())
    qc = interface._results["qc_metrics"]
    assert qc["path_selection"]["selected"] == selected
    assert qc["registration_method"] == ("header" if selected == "header" else "flirt")
    from pmriprep.utils.sidecar_builders import filter_pipeline_qc

    public = filter_pipeline_qc({"registration": qc})["registration"]["path_selection"]
    displacement_fields = {key for key in qc["path_selection"] if key.startswith("selected_vs_header_")}
    assert len(displacement_fields) == 3
    assert all((key in public) == (selected != "header") for key in displacement_fields)
    np.testing.assert_array_equal(
        nib.load(interface._results["out_file"]).get_fdata(),
        {"header": 1.0, "A": 2.0, "B": 3.0}[selected],
    )
