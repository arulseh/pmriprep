"""Construction contracts for DCE T1/B1 preparation."""

from pathlib import Path

import pytest

from pmriprep.config.dce import DCEConfig
from pmriprep.workflows.dce.base import (
    init_dce_anatomical_masks_wf,
    init_dce_brain_extraction_wf,
    init_dce_dsc_resampling_wf,
    init_dce_dsc_validation_wf,
    init_dce_lesion_masks_wf,
    init_dce_atlas_transform_wf,
    init_dce_native_input_wf,
    init_dce_preprocessing_wf,
    init_dce_qc_collection_wf,
    init_dce_registration_wf,
    init_dce_underlays_wf,
    init_dce_t1_b1_wf,
)


def _names(config: DCEConfig) -> set[str]:
    workflow = init_dce_t1_b1_wf(
        config=config, subject_id="0001", session_id="0001",
    )
    return set(workflow.list_node_names())


@pytest.mark.parametrize("reject_b1", [False, True])
def test_optional_b1_crosses_t1_workflow_handoff(
    tmp_path: Path, reject_b1: bool,
) -> None:
    """An absent correction reaches nominal-angle fitting through cached outputs."""
    import nibabel as nib
    import numpy as np
    from traits.trait_errors import TraitError

    workflow = init_dce_t1_b1_wf(
        config=DCEConfig(), subject_id="synthetic", session_id=None,
    )
    shape = (8, 8, 8)
    angles = [3., 10., 20.]
    files = []
    e1 = np.exp(-20. / 1200.)
    for i, angle in enumerate(angles):
        alpha = np.deg2rad(angle * (1. if reject_b1 else 1.1))
        signal = 1000. * (1. - e1) * np.sin(alpha) / (1. - e1 * np.cos(alpha))
        file = tmp_path / f"vfa_{i}.nii.gz"
        nib.save(nib.Nifti1Image(np.full(shape, signal), np.eye(4)), file)
        files.append(str(file))
    b1 = tmp_path / "b1.nii.gz"
    nib.save(nib.Nifti1Image(np.full(shape, 1.1), np.eye(4)), b1)
    transform = workflow.get_node("transform_b1_to_vfa")
    transform.base_dir = str(tmp_path / "work")
    transform.inputs.b1_map_file = str(b1)
    transform.inputs.vfa_ref_file = files[0]
    if reject_b1:
        matrix = tmp_path / "identity.mat"
        np.savetxt(matrix, np.eye(4))
        transform.inputs.transform_matrix = str(matrix)
        transform.inputs.registration_qc = {"qc_status": "POOR"}
    transform.run()
    mapping = workflow.get_node("t1_mapping")
    assert workflow._graph.get_edge_data(transform, mapping)["connect"] == [
        ("out_file", "b1_map"),
    ]
    mapping.base_dir = str(tmp_path / "work")
    mapping.inputs.vfa_files = files
    mapping.inputs.brain_mask = str(b1)
    mapping.inputs.flip_angles = angles
    mapping.inputs.tr = 20.
    mapping.inputs.t1_method = "wlls"
    mapping.inputs.t1_correction_mode = "none"
    mapping.input_source = {
        "b1_map": (
            str(Path(transform.output_dir()) / "result_transform_b1_to_vfa.pklz"),
            "out_file",
        ),
    }
    result = mapping.run()
    assert result.outputs.qc_metrics["b1_corrected"] is (not reject_b1)
    assert result.outputs.qc_metrics["b1_valid_fraction"] == (0. if reject_b1 else 1.)
    assert Path(result.outputs.out_file).is_file()
    with pytest.raises(TraitError):
        mapping.set_input("b1_map", str(tmp_path / "missing.nii.gz"))


def test_t1_b1_workflow_vfa_mode() -> None:
    """VFA mode constructs the complete B1-corrected T1 chain."""
    assert _names(DCEConfig()) == {
        "inputnode", "outputnode", "b1_mapping", "vfa_reorient",
        "vfa_preprocess", "vfa_to_dce_registration", "transform_b1_to_vfa",
        "t1_mapping",
    }
    assert "vfa_qc" in (
        init_dce_t1_b1_wf(
            config=DCEConfig(), subject_id="0001", session_id="0001",
        )
        .get_node("outputnode")
        .interface._fields
    )


def test_t1_b1_workflow_afi_registers_magnitude_to_vfa() -> None:
    """AFI B1 uses its magnitude reference for transfer into VFA space."""
    assert _names(DCEConfig(b1_method="afi")) == {
        "inputnode", "outputnode", "b1_mapping", "vfa_reorient",
        "vfa_preprocess", "vfa_to_dce_registration", "afi_to_vfa_registration",
        "transform_b1_to_vfa", "t1_mapping",
    }
    assert "vfa_reference" in (
        init_dce_t1_b1_wf(
            config=DCEConfig(), subject_id="0001", session_id="0001",
        )
        .get_node("outputnode")
        .interface._fields
    )


def test_precomputed_b1_uses_dce_to_vfa_transform() -> None:
    """A DCE-aligned precomputed B1 map reaches VFA through the inverse transform."""
    workflow = init_dce_t1_b1_wf(
        config=DCEConfig(b1_method="precomputed"),
        subject_id="0001",
        session_id="0001",
    )
    registration = workflow.get_node("vfa_to_dce_registration")
    inverse = workflow.get_node("invert_vfa_to_dce_xfm")
    transform = workflow.get_node("transform_b1_to_vfa")
    inverse_input = workflow._graph.get_edge_data(registration, inverse)["connect"]
    transform_input = workflow._graph.get_edge_data(inverse, transform)["connect"]

    assert ("out_matrix", "in_file") in inverse_input
    assert ("out_file", "transform_matrix") in transform_input
    assert transform.inputs.registration_required is True


def test_t1_b1_workflow_external_t1_mode() -> None:
    """External T1 retains B1 preparation without constructing VFA fitting."""
    config = DCEConfig(t1_map_file=Path("external_t1map.nii.gz"))
    assert _names(config) == {"inputnode", "outputnode", "b1_mapping"}


def test_t1_b1_workflow_external_t1_afi_exposes_reference() -> None:
    """AFI magnitude remains available when VFA T1 fitting is inactive."""
    config = DCEConfig(
        t1_map_file=Path("external_t1map.nii.gz"), b1_method="afi",
    )
    workflow = init_dce_t1_b1_wf(
        config=config, subject_id="0001", session_id="0001",
    )
    assert "afi_reference" in workflow.get_node("outputnode").interface._fields


def test_t1_b1_workflow_no_t1_mode() -> None:
    """No-T1 mode retains B1 correction for DCE signal conversion."""
    assert _names(DCEConfig(no_t1=True)) == {
        "inputnode", "outputnode", "b1_mapping",
    }


def test_t1_b1_workflow_no_t1_no_b1_mode() -> None:
    """Explicit B1 opt-out leaves the no-T1 preparation contract empty."""
    assert _names(DCEConfig(no_t1=True, b1_method="none")) == {
        "inputnode", "outputnode",
    }


def test_dce_native_input_workflow_contract() -> None:
    """Native input preparation retains reorientation and early-reference nodes."""
    workflow = init_dce_native_input_wf()
    assert set(workflow.list_node_names()) == {
        "inputnode", "outputnode", "dce_reorient", "dce_early_mean",
    }
    assert set(workflow.get_node("outputnode").interface._fields) == {
        "dce_file", "early_mean",
    }


def test_dce_brain_extraction_workflow_contract() -> None:
    """Brain extraction exposes the complete native-space result contract."""
    workflow = init_dce_brain_extraction_wf(config=DCEConfig(), mem_gb=2.0)
    assert set(workflow.list_node_names()) == {
        "inputnode", "outputnode", "dce_brain_extract",
    }
    assert set(workflow.get_node("outputnode").interface._fields) == {
        "out_brain", "out_mask", "method_used", "qc_metrics",
    }


def test_dce_preprocessing_workflow_contract() -> None:
    """Preprocessing exposes every motion/baseline result consumed downstream."""
    workflow = init_dce_preprocessing_wf(config=DCEConfig(), mem_gb=6.0)
    assert set(workflow.list_node_names()) == {
        "inputnode", "outputnode", "dce_preprocess",
    }
    assert set(workflow.get_node("outputnode").interface._fields) == {
        "out_file", "out_params", "mean_img", "baseline_mean_img",
        "baseline_frames", "bolus_arrival_frame", "fd", "qc_metrics",
    }


def test_dce_registration_workflow_contract() -> None:
    """Registration exposes transforms, registered image, and QC provenance."""
    workflow = init_dce_registration_wf(mem_gb=2.0)
    assert set(workflow.list_node_names()) == {
        "inputnode", "outputnode", "dce_registration", "invert_dce_xfm",
        "convert_inverse_h5",
    }
    assert set(workflow.get_node("outputnode").interface._fields) == {
        "out_file", "out_matrix", "t1w_to_dce_h5", "dce_to_t1w_h5", "qc_metrics",
    }


def test_dce_atlas_transform_workflow_contract() -> None:
    """Atlas preparation preserves the ordered transformed-mask list contract."""
    workflow = init_dce_atlas_transform_wf()
    assert set(workflow.list_node_names()) == {
        "inputnode", "outputnode", "transform_atlas_cascade",
    }
    assert workflow.get_node("outputnode").interface._fields == ["out_files"]


def test_dce_anatomical_masks_workflow_contract() -> None:
    """Anatomical masks retain distinct binary and probability transforms."""
    workflow = init_dce_anatomical_masks_wf(has_tissue_seg=True)
    assert set(workflow.list_node_names()) == {
        "inputnode", "outputnode", "transform_brain_mask",
        "transform_csf_probseg", "transform_wm_probseg", "transform_gm_probseg",
    }
    no_tissue = init_dce_anatomical_masks_wf(has_tissue_seg=False)
    assert set(no_tissue.list_node_names()) == {
        "inputnode", "outputnode", "transform_brain_mask",
    }


def test_dce_dsc_resampling_workflow_contract() -> None:
    """DSC resampling preserves distinct relative-CBV and nCBV paths."""
    workflow = init_dce_dsc_resampling_wf()
    assert set(workflow.list_node_names()) == {
        "inputnode", "outputnode", "resample_dsc_cbv", "resample_dsc_ncbv",
    }
    assert set(workflow.get_node("outputnode").interface._fields) == {
        "dsc_cbv_file", "dsc_ncbv_file",
    }


def test_dce_dsc_validation_workflow_contract() -> None:
    """Cross-validation exposes its quantitative result and plot."""
    workflow = init_dce_dsc_validation_wf(
        config=DCEConfig(), subject_id="0001", session_id="0001",
    )
    assert set(workflow.list_node_names()) == {
        "inputnode", "outputnode", "dsc_dce_validation", "dsc_dce_xval_plot",
    }
    assert set(workflow.get_node("outputnode").interface._fields) == {
        "validation_result", "plot_file",
        "region_plot_file",
    }
    assert "dsc_cbv_file" in workflow.get_node(
        "dsc_dce_validation"
    ).interface.inputs.traits()


def test_dce_pk_node_reserves_internal_worker_count() -> None:
    """Nipype reserves the processors used by the internal fitting pool."""
    from pmriprep.workflows.dce.base import init_dce_pk_modeling_wf

    workflow = init_dce_pk_modeling_wf(pk_kwargs={"n_procs": 6}, mem_gb=1.0)
    assert workflow.get_node("pk_modeling").n_procs == 6


def test_dce_underlays_workflow_contract() -> None:
    """Underlay construction remains independently conditional per modality."""
    empty = init_dce_underlays_wf(config=DCEConfig())
    assert set(empty.list_node_names()) == {"inputnode", "outputnode"}
    full = init_dce_underlays_wf(
        config=DCEConfig(underlays=[
            "t1w_precon", "t1w_postcon", "t1w_subtraction",
            "flair_precon", "flair_postcon", "t2w",
        ])
    )
    assert set(full.list_node_names()) == {
        "inputnode", "outputnode", "transform_t1w_underlay",
        "transform_t1w_postcon_underlay", "transform_t1w_subtraction_underlay",
        "transform_flair_underlay", "transform_flair_postcon_underlay",
        "transform_t2w_underlay",
    }


def test_dce_qc_collection_workflow_contract() -> None:
    """QC aggregation exposes one collected metrics dictionary."""
    workflow = init_dce_qc_collection_wf(config=DCEConfig())
    assert set(workflow.list_node_names()) == {
        "inputnode", "outputnode", "collect_qc_metrics",
    }
    assert workflow.get_node("outputnode").interface._fields == ["qc_metrics"]


def test_dce_lesion_masks_workflow_contract() -> None:
    """Lesion preparation preserves validation, transform, and priority nodes."""
    workflow = init_dce_lesion_masks_wf()
    assert set(workflow.list_node_names()) == {
        "inputnode", "outputnode", "transform_nawm_mask", "validate_roi_mask",
        "validate_user_lesion_mask", "transform_non_enhancing_mask",
        "transform_enhancing_mask", "transform_lesion", "select_aif_exclusion",
        "combine_masks", "transform_stats_lesion",
    }
    assert set(workflow.get_node("outputnode").interface._fields) == {
        "nawm_mask", "roi_mask", "user_lesion_mask", "enhancing_mask",
        "non_enhancing_mask", "aif_exclusion_mask", "lesion_mask", "mask_origin",
    }
