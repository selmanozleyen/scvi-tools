import json

import numpy as np
import pytest
import torch
from mudata import MuData

from scvi.data import synthetic_iid
from scvi.external import GIMVI
from scvi.model import SCANVI, SCVI, TOTALVI, AmortizedLDA

pytest.importorskip("modelbinder")


def _adata():
    adata = synthetic_iid()
    rng = np.random.default_rng(0)
    adata.obs["cont"] = rng.random(adata.n_obs)
    adata.obs["cat"] = rng.choice(["x", "y"], adata.n_obs)
    adata.obs["num"] = rng.choice([3, 7], adata.n_obs)  # its categories are ints, not strings
    return adata


def _setup(adata, cls=SCVI):
    labels = {"unlabeled_category": "label_0"} if cls is SCANVI else {}
    cls.setup_anndata(
        adata,
        batch_key="batch",
        labels_key="labels",
        continuous_covariate_keys=["cont"],
        categorical_covariate_keys=["cat", "num"],
        **labels,
    )


def _trained(adata, cls=SCVI, **kwargs):
    _setup(adata, cls)
    model = cls(adata, n_latent=5, **kwargs)
    model.train(max_epochs=1)
    return model


@pytest.mark.parametrize("cls", [SCVI, SCANVI])
def test_save_and_load_pretrained_round_trip(tmp_path, cls):
    raw = _adata()
    adata = raw.copy()
    # library-size priors are weights too
    model = _trained(adata, cls, use_observed_lib_size=False)
    model.save_pretrained(tmp_path / "out")

    saved = sorted(str(p.relative_to(tmp_path / "out")) for p in (tmp_path / "out").rglob("*"))
    assert saved == ["README.md", "config.json", "module", "module/model.safetensors"]
    config = json.loads((tmp_path / "out/config.json").read_text())
    assert config["type"] == "scvi.model"
    assert config["is_trained"] is True
    assert config["init_params"]["non_kwargs"]["n_latent"] == 5
    assert config["registry"]["model_name"] == cls.__name__
    assert config["registry"]["setup_args"]["batch_key"] == "batch"

    new = raw.copy()  # not set up: from_pretrained sets it up as the saved model was
    loaded = cls.from_pretrained(tmp_path / "out", new)
    assert loaded.is_trained_
    np.testing.assert_array_equal(
        loaded.get_latent_representation(new), model.get_latent_representation(adata)
    )
    for key, value in model.module.state_dict().items():
        torch.testing.assert_close(loaded.module.state_dict()[key], value, rtol=0, atol=0)

    # a reloaded model saves the same config
    loaded.save_pretrained(tmp_path / "again")
    assert (tmp_path / "again/config.json").read_text() == (
        tmp_path / "out/config.json"
    ).read_text()


def _arrays(registry, path=()):
    if isinstance(registry, dict):
        for key, value in registry.items():
            yield from _arrays(value, (*path, key))
    elif isinstance(registry, np.ndarray):
        yield path, registry


def _at(registry, path):
    for key in path:
        registry = registry[key]
    return registry


def test_load_pretrained_without_adata(tmp_path):
    adata = _adata()
    # observed library sizes: without data, SCVI cannot set library-size priors
    model = _trained(adata)
    model.save_pretrained(tmp_path / "out")
    loaded = SCVI.from_pretrained(tmp_path / "out")
    assert loaded.adata is None
    assert loaded.summary_stats.n_vars == adata.n_vars
    arrays = dict(_arrays(model.registry_))
    assert {path[-1] for path in arrays} >= {
        "categorical_mapping",
        "column_names",
        "columns",
        "num",
    }
    for path, array in arrays.items():  # the arrays come back as arrays of the same dtype
        restored = _at(loaded.registry_, path)
        assert isinstance(restored, np.ndarray), path
        assert restored.dtype == array.dtype, path
        np.testing.assert_array_equal(restored, array)
    assert loaded.get_latent_representation(adata).shape == (adata.n_obs, 5)


def test_from_pretrained_without_adata_refuses_a_model_that_needs_it(tmp_path):
    adata = synthetic_iid()
    TOTALVI.setup_anndata(adata, protein_expression_obsm_key="protein_expression")
    TOTALVI(adata).save_pretrained(tmp_path / "out")
    with pytest.raises(ValueError, match="TOTALVI needs `adata`"):
        TOTALVI.from_pretrained(tmp_path / "out")
    assert TOTALVI.from_pretrained(tmp_path / "out", adata).module is not None


def _minified(adata):
    model = _trained(adata)
    qzm, qzv = model.get_latent_representation(give_mean=False, return_dist=True)
    adata.obsm["X_latent_qzm"], adata.obsm["X_latent_qzv"] = qzm, qzv
    model.minify_adata()
    return model


def test_from_pretrained_refuses_minified_data(tmp_path):
    adata = _adata()
    _trained(adata.copy()).save_pretrained(tmp_path / "out")
    minified = _minified(adata).adata  # minify_adata gives the model a new AnnData
    with pytest.raises(NotImplementedError, match="full data"):
        SCVI.from_pretrained(tmp_path / "out", minified)


def test_load_pretrained_from_a_subfolder(tmp_path):
    adata = _adata()
    _setup(adata)
    SCVI(adata).save_pretrained(tmp_path / "repo/small")
    loaded = SCVI.from_pretrained(tmp_path / "repo", subfolder="small")
    assert loaded.summary_stats.n_batch == 2


def test_save_pretrained_refuses_to_overwrite_unless_asked(tmp_path):
    adata = _adata()
    _setup(adata)
    SCVI(adata, n_latent=5).save_pretrained(tmp_path / "out")
    with pytest.raises(FileExistsError):
        SCVI(adata, n_latent=3).save_pretrained(tmp_path / "out")
    assert SCVI.from_pretrained(tmp_path / "out").module.n_latent == 5
    assert not SCVI.from_pretrained(tmp_path / "out").is_trained_
    SCVI(adata, n_latent=3).save_pretrained(tmp_path / "out", overwrite=True)
    assert SCVI.from_pretrained(tmp_path / "out").module.n_latent == 3


def test_from_pretrained_refuses_another_class(tmp_path):
    adata = _adata()
    _setup(adata)
    SCVI(adata).save_pretrained(tmp_path / "out")
    with pytest.raises(ValueError, match="different class"):
        SCANVI.from_pretrained(tmp_path / "out")


def _pyro():
    adata = _adata()
    AmortizedLDA.setup_anndata(adata)
    return AmortizedLDA(adata, n_topics=3)


def _gimvi():
    seq, spatial = synthetic_iid(), synthetic_iid()
    GIMVI.setup_anndata(seq, batch_key="batch")
    GIMVI.setup_anndata(spatial, batch_key="batch")
    return GIMVI(seq, spatial)


def _mudata():
    protein = synthetic_iid()
    protein.var_names = protein.uns["protein_names"]
    mdata = MuData({"rna": synthetic_iid(), "protein": protein})
    TOTALVI.setup_mudata(mdata, modalities={"rna_layer": "rna", "protein_layer": "protein"})
    return TOTALVI(mdata)


def _not_torch():
    adata = _adata()
    _setup(adata)
    model = SCVI(adata)
    model.module = object()
    return model


@pytest.mark.parametrize(
    "make",
    [_pyro, _gimvi, _mudata, _not_torch, lambda: _minified(_adata())],
    ids=["pyro", "two-anndata", "mudata", "not-torch", "minified"],
)
def test_save_pretrained_refuses_unsupported_models(tmp_path, make):
    with pytest.raises(NotImplementedError, match="use save"):
        make().save_pretrained(tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_from_pretrained_warns_about_other_genes(tmp_path):
    adata = _adata()
    _setup(adata)
    SCVI(adata).save_pretrained(tmp_path / "out")
    other = _adata()
    other.var_names = [f"other_{i}" for i in range(other.n_vars)]
    with pytest.warns(UserWarning, match="var_names"):
        SCVI.from_pretrained(tmp_path / "out", other)


def test_save_pretrained_refuses_a_non_json_init_param(tmp_path):
    adata = _adata()
    _setup(adata)
    model = SCVI(adata, extra_encoder_kwargs={"activation_fn": torch.nn.ReLU})
    with pytest.raises(TypeError, match="not JSON"):
        model.save_pretrained(tmp_path / "out")
