"""Unit tests that do not require the pretrained weights."""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from lingocell.nn.decoder import CaptionDecoder, GeneAdapter
from lingocell.nn.expression import ExpressionEncoder
from lingocell.nn.spatial import NicheHead, SpatialEncoder
from lingocell.preprocess import MASK_VALUE, ExpressionTokenizer, bin_expression, detect_input_type, mask_expression
from lingocell.spatial.graph import spatial_neighbors
from lingocell.tl import describe, niche, perturb, programs, query, spatial_annotate, spatial_perturb
from lingocell.tokenizer import GeneVocab


def make_vocab(n_genes=300):
    tokens = {f"G{i}": i for i in range(n_genes)}
    tokens.update({"<pad>": n_genes, "<cls>": n_genes + 1})
    return GeneVocab(tokens)


# ---------------------------------------------------------------------------------- preprocessing
def test_bin_expression_levels():
    values = np.log1p(np.arange(1, 201, dtype=np.float32))
    binned = bin_expression(values, n_bins=51)
    assert binned.min() == 1 and binned.max() == 50
    assert np.all(np.diff(binned) >= 0)  # monotone in expression
    assert np.array_equal(bin_expression(np.zeros(5, dtype=np.float32)), np.zeros(5, dtype=np.float32))


def test_tokenizer_layout_and_invariance():
    rng = np.random.default_rng(0)
    vocab = make_vocab(300)
    counts = sp.random(20, 300, density=0.3, random_state=0, data_rvs=lambda n: rng.integers(1, 30, n)).tocsr()
    counts = counts.astype(np.float32)
    tok = ExpressionTokenizer(vocab, max_genes=50, n_bins=51)
    ids = vocab.encode([f"G{i}" for i in range(300)])
    out = tok.tokenize_matrix(counts, ids, input_type="counts")
    assert out.gene_ids.shape == (20, 51) and np.all(out.gene_ids[:, 0] == vocab.cls_id)
    assert np.all(out.values[:, 0] == 0) and out.n_genes.max() <= 50
    assert np.all((out.gene_ids == vocab.pad_id) == (np.arange(51)[None, :] > out.n_genes[:, None]))
    # deterministic gene subsampling
    again = tok.tokenize_matrix(counts, ids, input_type="counts")
    assert np.array_equal(out.gene_ids, again.gene_ids) and np.array_equal(out.values, again.values)
    # levels are within-cell ranks: identical for raw counts and for log-normalised input
    total = np.asarray(counts.sum(1)).ravel()
    lognorm = sp.csr_matrix(np.log1p(counts.toarray() / total[:, None] * 1e4).astype(np.float32))
    assert detect_input_type(counts) == "counts" and detect_input_type(lognorm) == "log1p"
    from_log = tok.tokenize_matrix(lognorm, ids, input_type="log1p")
    assert np.array_equal(out.gene_ids, from_log.gene_ids) and np.array_equal(out.values, from_log.values)


def test_spatial_neighbors():
    xs, ys = np.meshgrid(np.arange(5) * 10.0, np.arange(5) * 10.0)
    coords = np.c_[xs.ravel(), ys.ravel()]
    coords = np.vstack([coords, [[1000.0, 1000.0]]])  # isolated cell
    graph = spatial_neighbors(coords, k=4, max_distance=15.0)
    assert graph.indices.shape == (26, 4)
    centre = 12  # grid centre: four neighbours at distance 10
    assert graph.mask[centre].all() and np.allclose(graph.distances[centre], 10.0)
    assert not graph.mask[25].any() and np.all(graph.indices[25] == -1)
    assert not np.any(graph.indices == np.arange(26)[:, None])  # a cell is never its own neighbour


# ---------------------------------------------------------------------------------- modules
def test_expression_encoder_attention_paths_agree():
    torch.manual_seed(0)
    enc = ExpressionEncoder(vocab_size=52, pad_id=50, d_model=32, n_heads=4, n_layers=2, d_ff=32).eval()
    gene_ids = torch.randint(0, 50, (3, 12))
    gene_ids[:, 0] = 51
    gene_ids[0, 8:] = 50
    values = torch.randint(0, 51, (3, 12)).float()
    with torch.no_grad():
        fast = enc(gene_ids, values)["cls"]
        enc.reference_attention = True
        ref = enc(gene_ids, values)["cls"]
    assert torch.allclose(fast, ref, atol=1e-5)
    assert torch.allclose(enc.identity(ref).norm(dim=-1), torch.ones(3), atol=1e-5)


def test_decoder_cache_matches_full_recompute():
    torch.manual_seed(0)
    dec = CaptionDecoder(vocab_size=97, hidden_size=64, intermediate_size=128, n_layers=4, n_heads=8, n_kv_heads=2,
                         n_cross_attention_layers=2).eval()
    adapter = GeneAdapter(32, 64).eval()
    memory = adapter(torch.randn(2, 9, 32))
    pad = torch.zeros(2, 9, dtype=torch.bool)
    pad[1, 6:] = True
    prompt = torch.randint(3, 97, (1, 5))
    a = dec.generate(memory, pad, prompt, max_new_tokens=12, use_cache=True, eos_token_id=2)
    b = dec.generate(memory, pad, prompt, max_new_tokens=12, use_cache=False, eos_token_id=2)
    assert torch.equal(a, b)
    logits, maps = dec(torch.cat([prompt.expand(2, -1), a], dim=1), memory, pad, return_cross_attentions=True)
    assert len(maps) == 2 and maps[0].shape[-1] == 9
    assert torch.allclose(maps[0].sum(-1), torch.ones_like(maps[0].sum(-1)), atol=1e-5)
    assert float(maps[0][1, :, :, 6:].abs().max()) == 0.0  # padded gene positions receive no attention


def test_niche_is_orthogonal_to_identity():
    torch.manual_seed(0)
    spatial = SpatialEncoder(d_model=32, n_heads=4, n_neighbors=5, image_feature_dim=16).eval()
    center = torch.randn(7, 32)
    mask = torch.ones(7, 5, dtype=torch.bool)
    mask[0, 3:] = False
    out = spatial(center, torch.randn(7, 5, 32), torch.rand(7, 5) * 50, mask)
    cos = torch.nn.functional.cosine_similarity(out["niche"], center, dim=-1)
    assert float(cos.abs().max()) < 1e-5
    assert out["attention"].shape == (7, 9) and float(out["attention"][0, 3:5].abs().max()) == 0.0
    head = NicheHead(32)
    assert head(torch.randn(4, 32), torch.randn(4, 32)).shape == (4, 32)


# ---------------------------------------------------------------------------------- analysis tools
class LinearModel:
    """Stand-in model whose embedding is linear in the expression levels (no interactions)."""

    def __init__(self, vocab, dim=8, max_genes=20):
        self.vocab, self.max_level, self.embedding_dim, self.device = vocab, 50, dim, torch.device("cpu")
        g = torch.Generator().manual_seed(0)
        self.w = torch.randn(len(vocab), dim, generator=g)

    def encode_tokens(self, gene_ids, values, **kwargs):
        gene_ids = torch.as_tensor(gene_ids, dtype=torch.long)
        values = torch.as_tensor(values, dtype=torch.float32)
        return (self.w[gene_ids] * values.unsqueeze(-1)).sum(1)


def test_perturbation_scan_and_additivity():
    vocab = make_vocab(40)
    tok = ExpressionTokenizer(vocab, max_genes=20)
    rng = np.random.default_rng(1)
    counts = sp.csr_matrix(rng.integers(0, 6, size=(6, 40)).astype(np.float32))
    tokens = tok.tokenize_matrix(counts, vocab.encode([f"G{i}" for i in range(40)]), input_type="counts")
    model = LinearModel(vocab)
    scan = perturb.scan_genes(model, tokens, doses=(2, 5), dtype=np.float32, batch_size=16)
    assert scan.doses == (-5, -2, 2, 5) and len(scan.genes) == int(tokens.n_genes.sum())
    direction = np.ones(8, dtype=np.float32)
    table = perturb.responses(scan, direction, correct_common_response=False)
    assert set(scan.doses) <= set(table.columns)
    matrix = perturb.dose_response_matrix(scan, direction, min_fraction=0.0, exclude_technical=False)
    assert list(matrix.columns[:2]) == ["loading", "n_cells"] and 0 in matrix.columns
    # exclusion rules: basic rule, extended rule and user-defined rules
    assert perturb.is_technical_gene("RPL13") and perturb.is_technical_gene("MT-CO1") and perturb.is_technical_gene("LINC00511")
    assert not perturb.is_technical_gene("AQP5") and not perturb.is_technical_gene("EEF1A1P5", housekeeping=False)
    assert perturb.is_technical_gene("EEF1A1P5", extended=True) and perturb.is_technical_gene("AQP5", extended=True)
    assert not perturb.is_technical_gene("MALAT1", housekeeping=False, dissociation=False)
    assert perturb.is_technical_gene("MALAT1", extended=True) and perturb.is_technical_gene("MTND1P23", extended=True)
    ranked = perturb.nominate_genes(scan, direction, dose=5, min_fraction=0.0, exclude_technical=False)
    assert list(ranked.columns) == ["response", "raw_response", "n_cells", "fraction"]
    assert ranked["response"].is_monotonic_decreasing and len(ranked) == len(matrix)
    assert np.allclose(ranked["raw_response"].sort_index(), table.groupby("gene")[5].mean().sort_index())
    try:
        perturb.nominate_genes(scan, direction)
        raise AssertionError("a scan with two upward doses needs an explicit dose")
    except ValueError:
        pass
    custom = perturb.dose_response_matrix(scan, direction, min_fraction=0.0, exclude_technical=lambda g: g in ("G1", "G2"))
    assert set(matrix.index) - set(custom.index) == {"G1", "G2"} & set(matrix.index)
    clusters = perturb.cluster_response_profiles(matrix, n_clusters=3)
    assert clusters["representative"].sum() == clusters["cluster"].nunique()
    # clustering features can be a subset of the doses; the default uses all non-zero doses
    subset = perturb.cluster_response_profiles(matrix, n_clusters=3, doses=[-2, 2])
    assert subset["representative"].sum() == subset["cluster"].nunique() and len(subset) == len(matrix)
    explicit = perturb.cluster_response_profiles(matrix, n_clusters=3, doses=[-5, -2, 2, 5], representative_doses=[-5, -2, 0, 2, 5])
    assert explicit.equals(clusters)
    # a linear model has no interaction as long as edits are not clipped
    genes = [g for g in ("G1", "G2", "G3") if g in vocab]
    pair = perturb.scan_pair(model, tokens, genes[0], genes[1], levels=(1, 2), dtype=np.float32)
    summary, per_cell = perturb.pair_interaction(pair, direction)
    assert len(summary) == 4
    if len(pair.cells):
        assert float(np.abs(per_cell["interaction"]).max()) < 1e-3


def test_description_parsing_and_queries():
    text = ("This sample consists of a mast cell, a cell found in most tissues. "
            "It originates from the lung of a female with COVID-19 during adulthood. This cell is associated with X.")
    parsed = describe.parse_description(text)
    assert parsed == {"cell_type": "mast cell", "tissue": "lung", "disease": "COVID-19", "sex": "female", "stage": "adulthood"}
    normal = describe.parse_description("This sample consists of a B cell. It originates from the blood of a normal male.")
    assert normal["disease"] == "normal" and normal["tissue"] == "blood"
    reference, target = query.disease_prompts("B cell", "blood", "COVID-19")
    assert reference.endswith("of a normal adult.") and target.endswith("of a patient with COVID-19.")
    assert reference.startswith("This sample consists of a B cell, ")  # bundled ontology definition by default
    plain = query.disease_prompts("B cell", "blood", "COVID-19", definition=None)
    assert plain[0] == "This sample consists of a B cell. It originates from blood of a normal adult."
    custom = query.disease_prompts("B cell", "blood", "COVID-19", definition="a lymphocyte")
    assert custom[1] == "This sample consists of a B cell, a lymphocyte. It originates from blood of a patient with COVID-19."
    extended = query.disease_prompts("B cell", "blood", "COVID-19", definition=None, style="extended")
    assert extended[0] == ("This sample consists of a B cell. It originates from blood of a normal adult human during adulthood. "
                           "This cell is associated with Genes involved in intracellular transport. "
                           "Additionally, it involves Genes involved in RNA processing.")
    assert extended[1].startswith("This sample consists of a B cell. It originates from blood of an adult human with COVID-19 "
                                  "during adulthood. This cell is associated with ")
    assert extended[0].split("during adulthood.")[1] == extended[1].split("during adulthood.")[1]
    with pytest.raises(ValueError):
        query.disease_prompts("B cell", "blood", "COVID-19", style="other")
    metrics = describe.field_metrics([text], [text])
    assert np.allclose(metrics["accuracy"], 1.0)


def test_masking_and_random_streams():
    vocab = make_vocab(60)
    rng = np.random.default_rng(3)
    counts = sp.csr_matrix(rng.integers(0, 4, size=(8, 60)).astype(np.float32))
    ids = vocab.encode([f"G{i}" for i in range(60)])
    tok = ExpressionTokenizer(vocab, max_genes=20)
    tokens = tok.tokenize_matrix(counts, ids, input_type="counts")
    # masking: only expressed genes, never <cls> or padding, max(1, int(ratio * n)) levels per cell
    masked = mask_expression(tokens.gene_ids, tokens.values, vocab.pad_id, 0.4, seeds=np.arange(8))
    hidden = masked == MASK_VALUE
    assert np.array_equal(hidden.sum(1), np.maximum(1, (tokens.n_genes * 0.4).astype(int)))
    assert not hidden[:, 0].any() and not hidden[tokens.gene_ids == vocab.pad_id].any()
    assert np.array_equal(masked[~hidden], tokens.values[~hidden])
    # per-cell seeds do not depend on the composition of the batch
    alone = mask_expression(tokens.gene_ids[3:4], tokens.values[3:4], vocab.pad_id, 0.4, seeds=[3])
    assert np.array_equal(alone[0], masked[3])
    # a shared generator is consumed cell by cell, independently of the batch size
    shared = mask_expression(tokens.gene_ids, tokens.values, vocab.pad_id, 0.4, generator=torch.Generator().manual_seed(42))
    g = torch.Generator().manual_seed(42)
    parts = [mask_expression(tokens.gene_ids[s:s + 3], tokens.values[s:s + 3], vocab.pad_id, 0.4, generator=g) for s in (0, 3, 6)]
    assert np.array_equal(shared, np.concatenate(parts))
    assert np.array_equal(mask_expression(tokens.gene_ids, tokens.values, vocab.pad_id, 0.0), tokens.values)
    with pytest.raises(ValueError):
        mask_expression(tokens.gene_ids, tokens.values, vocab.pad_id, 0.4)
    # gene subsampling: per-cell streams (two generator families) and one shared stream
    assert (tokens.n_genes == 20).all()  # every cell expresses more genes than fit into the input
    legacy = ExpressionTokenizer(vocab, max_genes=20, legacy_generator=True).tokenize_matrix(counts, ids, input_type="counts")
    assert not np.array_equal(legacy.gene_ids, tokens.gene_ids)
    row = counts.getrow(5)
    expected = ids[np.sort(row.indices)][np.random.RandomState(42 + 5).permutation(row.nnz)[:20]]
    assert np.array_equal(legacy.gene_ids[5, 1:], expected)
    stream = tok.tokenize_matrix(counts, ids, input_type="counts", rng=np.random.default_rng(42))
    replay = np.random.default_rng(42)
    for i in range(8):
        row = counts.getrow(i)
        assert np.array_equal(stream.gene_ids[i, 1:], ids[np.sort(row.indices)][replay.permutation(row.nnz)[:20]])


class PrototypeModel:
    """Stand-in for the spatial model in annotation tests."""

    def __init__(self, names, dim=24, seed=0):
        self.cell_types = list(names)
        self.prototypes = {"expression": np.random.default_rng(seed).normal(size=(len(names), dim)).astype(np.float32)}


def test_spatial_annotation_rules():
    sa = spatial_annotate
    assert sa.major_type("CD8-positive, alpha-beta T cell") == "CD8 T" and sa.major_type("colonocyte") == "Colonocyte/Enterocyte"
    assert sa.major_type("fibroblast of lung") == "Fibroblast" and sa.major_type("malignant cell") == "Malignant"
    assert sa.major_type("capillary endothelial cell") == "Capillary endothelial" and sa.major_type("unknown") == "Other"
    assert sa.lineage("fibroblast of lung") == "Fibroblast" and sa.lineage("capillary endothelial cell") == "Endothelial"
    assert sa.lineage("colonocyte") == "Epithelial" and sa.lineage("CD8-positive, alpha-beta T cell") == "T_NK"
    assert sa.lineage("intraepithelial lymphocyte") == "T_NK"
    assert sa.lineage("plasma cell") == "B_Plasma" and sa.lineage("unknown") == "Other"
    # curated candidate lists
    assert {"colon", "kidney", "lung"} <= set(sa.curated_tissues()) and "colonocyte" in sa.curated_cell_types("colon")
    names = ["colonocyte", "fibroblast", "T cell", "malignant cell", "plasma cell", "colonocyte", "hepatocyte"]
    assert sa.candidate_prototypes(names).tolist() == [0, 1, 2, 4, 5, 6]
    assert sa.candidate_prototypes(names, include_malignant=True).tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert sa.candidate_prototypes(names, candidates=["colonocyte", "T cell"]).tolist() == [0, 2, 5]  # duplicated names kept
    assert 6 not in sa.candidate_prototypes(names, tissue="colon") and 0 in sa.candidate_prototypes(names, tissue="colon")
    with pytest.raises(KeyError):
        sa.candidate_prototypes(names, tissue="no such tissue")
    # assignment, quality control and continuous malignancy similarity
    model = PrototypeModel(names)
    rng = np.random.default_rng(1)
    truth = rng.choice([0, 1, 2, 4], size=120)
    identity = model.prototypes["expression"][truth] + 0.05 * rng.normal(size=(120, 24)).astype(np.float32)
    counts = np.where(np.arange(120) < 10, 20, 500)
    table = sa.annotate_spatial(model, identity, candidates=["colonocyte", "fibroblast", "T cell", "plasma cell"],
                                total_counts=counts)
    assert list(table.columns) == ["prototype", "cell_type", "confidence", "major_type", "lineage",
                                   "malignant_similarity", "passes_qc"]
    assert np.array_equal(table["prototype"].to_numpy(), truth) and not table["passes_qc"].iloc[:10].any()
    assert table["passes_qc"].iloc[10:].all()
    assert table.attrs["n_candidate_prototypes"] == 5
    assert np.allclose(sa.malignant_similarity(model, identity), table["malignant_similarity"], atol=1e-6)


def test_niche_utilities():
    rng = np.random.default_rng(0)
    coords = rng.uniform(0, 200, size=(300, 2))
    labels = np.where(coords[:, 0] > 100, "a", "b")
    neighbors = niche.spatial_knn(coords, k=10)
    assert neighbors.shape == (300, 10) and not np.any(neighbors == np.arange(300)[:, None])
    composition = niche.neighbor_composition(neighbors, labels, categories=("a", "b"))
    assert composition.shape == (300, 2) and np.allclose(composition.sum(1), 1.0)
    assert niche.neighbor_composition(neighbors, labels).shape == (300, len(niche.COMPOSITION_LINEAGES))
    group_a, group_b = np.flatnonzero(labels == "a"), np.flatnonzero(labels == "b")
    match = niche.match_composition(composition[group_a], composition[group_b])
    assert len(match["index_a"]) == len(match["index_b"]) > 0
    assert len(set(match["index_a"].tolist())) == len(match["index_a"]) == len(set(match["index_b"].tolist()))
    assert match["l1_after"] <= match["l1_before"] + 1e-9
    emb = rng.normal(size=(300, 16)).astype(np.float32)
    groups = niche.stratify_niche(emb, n_groups=3)
    assert set(groups) == {0, 1, 2}
    assert {"silhouette_identity", "silhouette_niche"} == set(niche.niche_separation(emb, emb, groups))
    stats = niche.niche_state_correlation(emb, emb[:, 0], composition)
    assert {"pearson_r", "partial_r", "n"} <= set(stats) and stats["pearson_r"] >= 0
    expr = programs.log_normalize(sp.csr_matrix(rng.poisson(1.0, size=(300, 30)).astype(np.float32)))
    genes = [f"g{i}" for i in range(30)]
    state = niche.molecular_axis(expr, genes, neighbors, positive=("g3", "absent"), negative=("g7",))
    assert np.allclose(state, niche.neighbor_mean(neighbors, expr[:, 3]) - niche.neighbor_mean(neighbors, expr[:, 7]))
    with pytest.raises(ValueError):
        niche.molecular_axis(expr, genes, neighbors, positive=("absent",), negative=("g7",))


def test_program_utilities():
    rng = np.random.default_rng(0)
    n = 600
    latent = rng.normal(size=n)
    counts = rng.poisson(1.0, size=(n, 40)).astype(np.float32)
    counts[:, :8] = rng.poisson(np.exp(0.7 * latent)[:, None] * np.ones((1, 8))).astype(np.float32)
    expression = np.log1p(counts)
    genes = [f"g{i}" for i in range(40)]
    influence = latent + rng.normal(scale=0.5, size=n)
    folds = rng.integers(0, 2, size=n)
    program = programs.discover_program(expression, genes, influence, folds, min_detection=0.0)
    assert program.orientation == 1 and 6 <= len(program) <= 12 and set(program.genes) <= set(genes[:8])
    assert {"rho_discovery", "rho_validation", "q_discovery", "p_validation", "selected"} <= set(program.table.columns)
    reverse = programs.discover_program(sp.csr_matrix(expression), genes, -influence, folds, min_detection=0.0)
    assert reverse.orientation == -1 and set(reverse.genes) == set(program.genes)
    noise = programs.discover_program(expression, genes, rng.normal(size=n), folds, min_detection=0.0)
    assert noise.genes == []  # nothing replicates across folds
    selective = programs.selective_influence({"x": influence, "y": rng.normal(size=n), "z": rng.normal(size=n)}, "x")
    assert selective.shape == (n,) and np.corrcoef(selective, influence)[0, 1] > 0.5
    # scoring of fixed programs
    raw = sp.csr_matrix(rng.poisson(1.0, size=(300, 30)).astype(np.float32))
    expr = programs.log_normalize(raw)
    names = [f"g{i}" for i in range(30)]
    assert programs.log_normalize(raw, dense=False).shape == (300, 30)
    assert programs.program_score(expr, names, ["g3", "missing"]).shape == (300,)
    assert np.allclose(programs.program_score(raw, names, ["g3"], log_normalized=False), expr[:, 3], atol=1e-6)
    with pytest.raises(ValueError):
        programs.program_score(expr, names, ["g3", "missing"], require_all=True)
    spots = programs.spot_program_score(expr, names, ["g3", "g7"])
    assert abs(spots.mean()) < 0.01 and np.abs(spots).max() <= 4.0
    # covariate-matched comparison of a program score between two environments
    coords = rng.uniform(0, 200, size=(300, 2))
    in_a = coords[:, 1] > 100
    score = rng.normal(size=300) + 1.0 * in_a
    covariates = np.c_[coords[:, 0], expr.sum(axis=1)]
    for method in ("greedy", "optimal"):
        result = programs.matched_difference(score, in_a, covariates, method=method)
        assert 0 < result["n_pairs"] <= min(in_a.sum(), (~in_a).sum()) and result["median_difference"] > 0.5
        assert result["p_value"] < 1e-6


class MeanNeighbourModel(LinearModel):
    """Stand-in spatial model: the niche embedding is the mean state of the valid neighbours."""

    def gather_neighborhood(self, states, graph, rows, neighbor_states=None):
        bank = states if neighbor_states is None else neighbor_states
        index, mask = graph.indices[rows], graph.mask[rows]
        return states[rows], bank[np.clip(index, 0, None)] * mask[..., None], graph.distances[rows], mask

    def niche_from_inputs(self, center, neighbors, distances, neighbor_mask, image_features=None, amp=False):
        neighbors = torch.as_tensor(neighbors, dtype=torch.float32)
        mask = torch.as_tensor(neighbor_mask, dtype=torch.bool)
        return {"niche": (neighbors * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)}


def test_spatial_perturbation_workflow():
    sp_ = spatial_perturb
    q = sp_.benjamini_hochberg([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(q[:3], [0.03, 0.04, 0.04]) and np.isnan(q[3])
    axis = sp_.TissueAxis(np.zeros(4), np.array([2.0, 0, 0, 0]))
    assert np.allclose(axis.coordinate(np.array([[0.0, 1, 1, 1], [2.0, 5, 5, 5], [1.0, 0, 0, 0]])), [0, 100, 50])
    assert np.allclose(axis.coordinate(torch.tensor([[1.0, 0, 0, 0]])).numpy(), [50])

    rng = np.random.default_rng(0)
    xs, ys = np.meshgrid(np.arange(30) * 10.0, np.arange(20) * 10.0)
    coords = np.c_[xs.ravel(), ys.ravel()] + rng.uniform(-1, 1, size=(600, 2))
    labels = np.asarray(["obs", "don", "oth"], dtype=object)[rng.integers(0, 3, size=600)]
    graph = spatial_neighbors(coords, k=8, max_distance=25.0)
    # poles: observers next to the left / right edge of the region
    left, right = np.flatnonzero(coords[:, 0] < 15), np.flatnonzero(coords[:, 0] > 275)
    poles = sp_.environment_poles(coords, labels == "obs", left, right, radii=(5.0, 60.0), min_per_pole=30)
    assert poles["radius"] == 60.0 and len(poles["negative"]) >= 30 and len(poles["positive"]) >= 30
    assert coords[poles["negative"], 0].max() < 150 < coords[poles["positive"], 0].min()
    assert (labels[poles["negative"]] == "obs").all()
    # replaceable slots: the nearest neighbours of the donor type
    slot_mask, evaluable = sp_.replacement_slots(graph, labels, ["don"], n_slots=2)
    assert slot_mask.shape == graph.indices.shape and set(slot_mask.sum(1)) <= {0, 2} and evaluable.any()
    row = int(np.flatnonzero(evaluable)[0])
    donors_near = np.flatnonzero(graph.mask[row] & (labels[np.clip(graph.indices[row], 0, None)] == "don"))
    assert slot_mask[row, donors_near[:2]].all()  # neighbours are sorted by distance
    chosen = sp_.select_observers(coords, poles["negative"], poles["positive"], evaluable=evaluable, n_per_side=6, grid_um=40.0)
    rows = chosen["rows"]
    assert len(rows) == 12 and np.all(np.diff(rows) > 0) and (chosen["side"] == "negative").sum() == 6 and evaluable[rows].all()
    donors = sp_.sample_donors(coords, np.flatnonzero(labels == "don"), n=40, grid_um=50.0, per_grid_cap=3)
    assert len(donors) <= 40 and np.all(np.diff(donors) > 0) and (labels[donors] == "don").all()
    grid = np.floor(coords[donors] / 50.0).astype(int)
    assert pd.Series(map(tuple, grid)).value_counts().max() <= 3
    folds = sp_.spatial_folds(coords)
    assert set(folds) == {0, 1} and np.array_equal(folds, sp_.spatial_folds(coords))
    squares = pd.DataFrame({"x": np.floor(coords[:, 0] / 100).astype(int), "y": np.floor(coords[:, 1] / 100).astype(int), "f": folds})
    assert (squares.groupby(["x", "y"])["f"].nunique() == 1).all()

    # donor replacement with a model whose niche is the mean neighbour state: the shift is known exactly
    vocab = make_vocab(40)
    model = MeanNeighbourModel(vocab)
    states = rng.normal(size=(600, 8)).astype(np.float32)
    niche_all = model.niche_from_inputs(*model.gather_neighborhood(states, graph, np.arange(600)))["niche"].numpy()
    axis = sp_.TissueAxis.from_groups(niche_all[poles["negative"]], niche_all[poles["positive"]])
    assert axis.separation(niche_all[labels == "obs"], niche_all[poles["negative"]], niche_all[poles["positive"]]) > 0
    observers = sp_.prepare_observers(model, states, graph, rows, slot_mask[rows], axis)
    assert len(observers) == 12 and observers.evaluable.all()
    assert np.allclose(observers.baseline, axis.coordinate(niche_all[rows]), atol=1e-3)
    influence, shifts = sp_.donor_influence(model, observers, states[donors[:5]], batch_size=2, return_shifts=True)
    diff = axis.positive - axis.negative
    for j, d in enumerate(donors[:5]):
        for i, r in enumerate(rows):
            replaced = graph.indices[r][slot_mask[r]]
            delta = (states[d][None, :] - states[replaced]).sum(0) / graph.mask[r].sum()
            assert shifts[j, i] == pytest.approx(100.0 * float(delta @ diff) / float(diff @ diff), abs=2e-3)
        assert influence[j] == pytest.approx(np.median(shifts[j]), abs=1e-3)

    # program editing on the donors' expression input
    tok = ExpressionTokenizer(vocab, max_genes=20)
    counts = sp.csr_matrix(rng.integers(0, 6, size=(30, 40)).astype(np.float32))
    tokens = tok.tokenize_matrix(counts, vocab.encode([f"G{i}" for i in range(40)]), input_type="counts")
    stats = sp_.token_statistics(tokens, vocab)
    assert {"prevalence", "mean_level", "raise_level", "lower_level"} == set(stats.columns) and (stats["raise_level"] >= stats["lower_level"]).all()
    program = ["G1", "G2", "G3"]
    raised, n_up = sp_.edit_program(tokens, vocab, program, "raise")
    lowered, n_down = sp_.edit_program(tokens, vocab, program, "lower")
    in_program = np.isin(tokens.gene_ids, vocab.encode(program))
    assert np.array_equal(raised[~in_program], tokens.values[~in_program]) and np.array_equal(lowered[~in_program], tokens.values[~in_program])
    assert (raised >= tokens.values).all() and (lowered <= tokens.values).all() and (lowered[in_program] >= 1).all()
    assert np.array_equal(n_up, ((raised != tokens.values) & in_program).sum(1)) and n_up.max() <= 3 and n_down.max() <= 3
    for gene in program:
        hit = tokens.gene_ids == vocab[gene]
        assert raised[hit].min() >= stats.loc[gene, "raise_level"] and lowered[hit].max() <= max(stats.loc[gene, "lower_level"], 1)
    with pytest.raises(KeyError):
        sp_.edit_program(tokens, vocab, ["not a gene"], "raise")
    effect = sp_.program_effect(model, observers, tokens, program, batch_size=16)
    assert list(effect.columns) == ["influence", "influence_raise", "delta_raise", "n_changed_raise",
                                    "influence_lower", "delta_lower", "n_changed_lower"]
    assert np.isnan(effect.loc[effect["n_changed_raise"] == 0, "delta_raise"]).all()
    controls = sp_.matched_control_programs(tokens, vocab, program, n_sets=3)
    assert len(controls) == 3 and all(len(c) == 3 and not set(c) & set(program) for c in controls)
    # summary on held-out donors
    table = pd.DataFrame({"delta_raise": np.r_[np.linspace(0.1, 1.0, 20), np.full(20, -5.0)],
                          "n_changed_raise": np.r_[np.ones(15), np.zeros(5), np.ones(20)].astype(int),
                          "delta_lower": np.r_[-np.linspace(0.1, 1.0, 20), np.full(20, 5.0)],
                          "n_changed_lower": np.ones(40, dtype=int)})
    donor_folds = np.r_[np.ones(20), np.zeros(20)].astype(int)
    summary = sp_.summarize_program_effect(table, orientation=1, folds=donor_folds).set_index("direction")
    assert summary.loc["raise", "n_donors"] == 15 and summary.loc["lower", "n_donors"] == 20
    assert summary.loc["raise", "expected_sign"] == 1 and summary.loc["lower", "expected_sign"] == -1
    assert (summary["fraction_expected"] == 1.0).all() and (summary["p_adjusted"] < 1e-3).all()
    opposite = sp_.summarize_program_effect(table, orientation=-1, folds=donor_folds, correction="bonferroni")
    assert (opposite["fraction_expected"] == 0.0).all() and (opposite["p_adjusted"] > 0.5).all()


def test_gene_phrase_relevance_and_association():
    text = "This sample consists of a mast cell, found in tissues."
    assert describe.identity_phrase(text) == ("mast cell", 26, 35)
    assert describe.identity_phrase("This sample consists of an endothelial cell, x.") is None
    assert describe.is_abundant_gene("MALAT1") and describe.is_abundant_gene("RPL3") and not describe.is_abundant_gene("KIT")
    tokens = {"KIT": 0, "CPA3": 1, "ALB": 2, "MALAT1": 3, "RPL3": 4, "<pad>": 5, "<cls>": 6}
    vocab = GeneVocab(tokens)
    words = ["This", " sample", " consists", " of", " a", " mast", " cell", ",", " found", " in", " tissues", "."]
    ends = np.cumsum([len(w) for w in words])
    spans = np.c_[ends - [len(w) for w in words], ends]
    gene_ids = np.array([6, 0, 1, 2, 3, 4, 5, 5])
    attention = np.full((2, len(words), len(gene_ids)), 0.01, dtype=np.float32)
    attention[:, 5:7, 1] = 0.5  # KIT is attended while "mast cell" is written
    attention[:, 5:7, 2] = 0.3  # CPA3 second
    attention[:, 5:7, 4] = 0.9  # MALAT1 is attended most but does not take part in the ranking
    attention[:, 8:, 3] = 0.9  # ALB is attended elsewhere in the sentence only
    cell = {"attention": attention, "token_spans": spans, "gene_ids": gene_ids, "text": text}
    relevance = describe.phrase_relevance(cell, vocab)
    assert list(relevance.sort_values(ascending=False).index) == ["KIT", "CPA3", "ALB"]
    assert relevance["KIT"] == 1.0 and relevance["ALB"] == 0.0
    everything = describe.phrase_relevance(cell, vocab, exclude=None)
    assert set(everything.index) == {"KIT", "CPA3", "ALB", "MALAT1", "RPL3"} and everything["MALAT1"] == 1.0
    elsewhere = describe.phrase_relevance(cell, vocab, phrase="found in tissues")
    assert elsewhere.idxmax() == "ALB"
    with pytest.raises(ValueError):
        describe.phrase_relevance(cell, vocab, phrase="not in the text")
    # association of genes with phrases across cells
    table = pd.DataFrame({"A": [0.9, 0.8, 0.1, np.nan], "B": [0.2, np.nan, 0.7, 0.9]})
    out = describe.gene_phrase_association(table, ["x", "X ", "y", "y"], min_cells=1)
    row = out[(out.phrase == "x") & (out.gene == "A")].iloc[0]
    assert row["association"] == pytest.approx(0.85 - 0.1) and row["prevalence"] == 1.0
    assert row["n_cells_gene_present"] == 2 and row["n_cells_gene_present_other"] == 1 and row["n_cells_phrase"] == 2
    assert describe.gene_phrase_association(table, ["x", "x", "y", "y"]).empty  # default: at least 20 cells per group


def test_semantic_direction_truncation_warning():
    class TextModel:
        def __init__(self):
            self.max_length = None

        def encode_text(self, texts, max_length=None):
            self.max_length = max_length
            limit = max_length or 1000
            return np.asarray([[float(len(t[:limit])), 1.0] for t in texts], dtype=np.float32)

    model = TextModel()
    direction = query.semantic_direction(model, "a longer target text", "a reference")
    assert model.max_length == 128 and direction.shape == (2,) and direction[0] > 0
    several = query.semantic_direction(model, ["target one", "target number two"], "reference", max_length=None)
    assert model.max_length is None and several.shape == (2, 2)
    with pytest.warns(UserWarning):  # both texts are cut before they differ
        query.semantic_direction(model, "same start, target", "same start, source", max_length=5)
