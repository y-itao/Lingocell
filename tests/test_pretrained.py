"""Regression tests against reference outputs of the released weights.

These tests are skipped unless the checkpoint bundles are present in ``checkpoints/`` (or in the
directory given by the environment variable ``LINGOCELL_CHECKPOINTS``). The reference values in
``tests/data/reference_outputs.npz`` were produced with the released weights on an NVIDIA GPU; small
numerical deviations between hardware and library versions are expected and tolerated.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = Path(os.environ.get("LINGOCELL_CHECKPOINTS", ROOT / "checkpoints"))
REFERENCE = ROOT / "tests" / "data" / "reference_outputs.npz"
SC = CHECKPOINTS / "lingocell-sc"
DESCRIPTION = CHECKPOINTS / "lingocell-description"
SPATIAL = CHECKPOINTS / "lingocell-spatial"


def _cosine(a, b):
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


@pytest.fixture(scope="module")
def reference():
    if not REFERENCE.exists():
        pytest.skip("reference outputs not available")
    return np.load(REFERENCE, allow_pickle=False)


@pytest.mark.skipif(not (SC / "config.json").exists(), reason="single-cell checkpoint not downloaded")
def test_single_cell_embeddings(reference):
    import anndata as ad

    import lingocell as lc

    model = lc.LingoCell.from_pretrained(SC)
    adata = ad.read_h5ad(ROOT / "examples" / "data" / "demo_cells.h5ad")
    z = model.embed(adata, obs_indices=list(range(16)), batch_size=8)
    assert z.shape == (16, 512)
    assert np.allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-4)
    assert _cosine(z, reference["sc_identity"]).min() > 0.9999
    masked = model.embed(adata, obs_indices=list(range(16)), batch_size=8, mask_ratio=0.4, shared_rng=True)
    assert _cosine(masked, reference["sc_identity_masked"]).min() > 0.9999
    assert _cosine(masked, z).min() < 0.9999  # hiding 40% of the expression levels changes the embedding
    t = model.encode_text([str(s) for s in reference["texts"]])
    assert _cosine(t, reference["sc_text"]).min() > 0.9999
    assert len(model.cell_types) == model.prototypes["expression"].shape[0] == 785


@pytest.mark.skipif(not (SPATIAL / "config.json").exists(), reason="spatial checkpoint not downloaded")
def test_spatial_embeddings(reference):
    import anndata as ad

    import lingocell as lc

    model = lc.LingoCellSpatial.from_pretrained(SPATIAL)
    adata = ad.read_h5ad(ROOT / "examples" / "data" / "demo_visiumhd_colon.h5ad")
    emb = model.embed(adata, batch_size=64)
    assert emb.identity.shape == emb.niche.shape == (adata.n_obs, 512)
    assert _cosine(emb.identity[:32], reference["spatial_identity"]).min() > 0.9999
    assert _cosine(emb.niche[:32], reference["spatial_niche"]).min() > 0.999
    assert np.abs(_cosine(emb.niche, emb.states)).max() < 1e-3  # niche is orthogonal to identity
    assert len(model.cell_types) == 786
    # candidate prototypes of the annotation and the prototypes of the malignancy rule
    from lingocell.tl import spatial_annotate as sa

    assert len(sa.candidate_prototypes(model.cell_types, tissue="colon")) == 123
    assert np.flatnonzero([sa.is_malignant_name(n) for n in model.cell_types]).tolist() == [471, 558]
    table = sa.annotate_spatial(model, emb.identity, tissue="colon", total_counts=adata.obs["total_counts"].to_numpy())
    assert table["passes_qc"].any() and table["confidence"].between(-1, 1).all()
    assert set(table["lineage"]) <= set(sa.LINEAGES) and "malignant_similarity" in table.columns


@pytest.mark.skipif(not (DESCRIPTION / "config.json").exists() or os.environ.get("LINGOCELL_TEST_DECODER") != "1",
                    reason="set LINGOCELL_TEST_DECODER=1 to test description generation (needs the base language model)")
def test_description_generation():
    import anndata as ad

    import lingocell as lc

    expected = json.loads((ROOT / "tests" / "data" / "reference_descriptions.json").read_text())
    model = lc.LingoCellDescriber.from_pretrained(DESCRIPTION)
    adata = ad.read_h5ad(ROOT / "examples" / "data" / "demo_cells.h5ad")
    texts = model.describe(adata, obs_indices=expected["cells"], batch_size=4, max_new_tokens=expected["max_new_tokens"])
    assert texts == expected["descriptions"]
