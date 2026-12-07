import json
import subprocess
import sys
import warnings

import numpy as np
import pytest
import torch
from mudata import MuData

from scvi.data import synthetic_iid
from scvi.external import GIMVI, SysVI
from scvi.model import SCANVI, SCVI, TOTALVI, AmortizedLDA

ModelConfig = pytest.importorskip("scvi.model.base._pretrained").ModelConfig  # needs modelbinder


def _adata():
    adata = synthetic_iid()
    rng = np.random.default_rng(0)
    adata.obs["cont"] = rng.random(adata.n_obs)
    adata.obs["cat"] = rng.choice(["x", "y"], adata.n_obs)
    adata.obs["num"] = rng.choice([3, 7], adata.n_obs)  # its categories are ints, not strings
    return adata


def _setup(adata, cls=SCVI, **kwargs):
    cls.setup_anndata(
        adata,
        batch_key="batch",
        labels_key="labels",
        continuous_covariate_keys=["cont"],
        categorical_covariate_keys=["cat", "num"],
        **kwargs,
    )


def _trained(adata):
    _setup(adata)
    model = SCVI(adata, n_latent=5)
    model.train(max_epochs=1)
    return model


def _assert_same(a, b, path=()):
    if isinstance(a, dict):  # setup builds defaultdicts
        assert isinstance(b, dict), path
        assert a.keys() == b.keys(), path
        for key in a:
            _assert_same(a[key], b[key], (*path, key))
        return
    assert type(a) is type(b), path
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype, path
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b, path


def _registry(model):
    return {k: v for k, v in model.registry_.items() if k != "_scvi_uuid"}


@pytest.mark.parametrize(
    ("cls", "setup_kwargs"), [(SCVI, {}), (SCANVI, {"unlabeled_category": "label_0"})]
)
def test_save_and_load_pretrained_round_trip(tmp_path, cls, setup_kwargs):
    raw = _adata()
    adata = raw.copy()
    _setup(adata, cls, **setup_kwargs)
    # a numpy int, and library-size priors, which are weights too
    model = cls(adata, n_latent=np.int64(5), use_observed_lib_size=False)
    model.train(max_epochs=1)
    model.save_pretrained(tmp_path / "out")

    saved = sorted(str(p.relative_to(tmp_path / "out")) for p in (tmp_path / "out").rglob("*"))
    assert saved == ["config.json", "module", "module/model.safetensors"]
    config = json.loads((tmp_path / "out/config.json").read_text())
    assert config["type"] == "scvi.model"
    assert config["is_trained"] is True
    assert config["init_params"]["non_kwargs"]["n_latent"] == 5
    assert config["registry"]["model_name"] == cls.__name__
    assert config["registry"]["setup_args"]["batch_key"] == "batch"

    new = raw.copy()  # not set up: from_pretrained sets it up as the saved model was
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        loaded = cls.from_pretrained(tmp_path / "out", new)
    assert not [w for w in record if "var_names" in str(w.message)]
    assert loaded.is_trained_
    _assert_same(_registry(loaded), _registry(model))
    np.testing.assert_array_equal(
        loaded.get_latent_representation(new), model.get_latent_representation(adata)
    )
    torch.testing.assert_close(
        loaded.module.state_dict(), model.module.state_dict(), rtol=0, atol=0
    )

    loaded.save_pretrained(tmp_path / "again")
    assert (tmp_path / "again/config.json").read_text() == (
        tmp_path / "out/config.json"
    ).read_text()


def test_from_pretrained_restores_obsm_column_names(tmp_path):
    adata = synthetic_iid()
    TOTALVI.setup_anndata(adata, protein_expression_obsm_key="protein_expression")
    model = TOTALVI(adata)
    model.save_pretrained(tmp_path / "out")
    _assert_same(_registry(TOTALVI.from_pretrained(tmp_path / "out", adata)), _registry(model))


def test_load_pretrained_without_adata(tmp_path):
    adata = _adata()
    model = _trained(adata)
    model.save_pretrained(tmp_path / "out")
    loaded = SCVI.from_pretrained(tmp_path / "out")
    assert loaded.adata is None
    _assert_same(_registry(loaded), _registry(model))
    assert loaded.get_latent_representation(adata).shape == (adata.n_obs, 5)


def test_from_pretrained_without_adata_refuses_a_model_that_needs_it(tmp_path):
    adata = synthetic_iid()
    TOTALVI.setup_anndata(adata, protein_expression_obsm_key="protein_expression")
    TOTALVI(adata).save_pretrained(tmp_path / "out")
    with pytest.raises(ValueError, match="TOTALVI needs `adata`"):
        TOTALVI.from_pretrained(tmp_path / "out")


def _sysvi():
    adata = synthetic_iid()
    SysVI.setup_anndata(adata, batch_key="batch")
    # the vamp prior's pseudoinput indices: an array init param, not of the default dtype
    return adata, SysVI(adata, pseudoinputs_data_indices=np.arange(5, dtype=np.int32))


def test_save_pretrained_keeps_array_init_params(tmp_path):
    _, model = _sysvi()
    model.save_pretrained(tmp_path / "out")
    config, _ = ModelConfig.load_folder(tmp_path / "out")
    key = "pseudoinputs_data_indices"
    _assert_same(
        config.scvi_init_params()["non_kwargs"][key], model.init_params_["non_kwargs"][key]
    )


@pytest.mark.xfail(
    raises=RuntimeError,
    strict=True,
    reason="safetensors/safetensors#1052: a shared BatchNorm fails strict loading",
)
def test_load_pretrained_sysvi(tmp_path):
    adata, model = _sysvi()
    model.save_pretrained(tmp_path / "out")
    loaded = SysVI.from_pretrained(tmp_path / "out", adata)
    torch.testing.assert_close(
        loaded.module.state_dict(), model.module.state_dict(), rtol=0, atol=0
    )


def test_modelbinder_finds_the_config_through_the_entry_point(tmp_path):
    adata = _adata()
    _setup(adata)
    SCVI(adata).save_pretrained(tmp_path / "out")
    code = (
        "import sys; from modelbinder.pretrained import PretrainedConfig; "
        "print(type(PretrainedConfig.load_folder(sys.argv[1])[0]).__name__)"
    )
    run = subprocess.run(
        [sys.executable, "-c", code, tmp_path / "out"], capture_output=True, text=True, check=True
    )
    assert run.stdout.strip() == "ModelConfig"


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
    loaded = SCVI.from_pretrained(tmp_path / "repo", adata, subfolder="small")
    assert loaded.summary_stats.n_batch == 2


def test_save_pretrained_refuses_to_overwrite_unless_asked(tmp_path):
    adata = _adata()
    _setup(adata)
    SCVI(adata, n_latent=5).save_pretrained(tmp_path / "out")
    with pytest.raises(FileExistsError):
        SCVI(adata, n_latent=3).save_pretrained(tmp_path / "out")
    loaded = SCVI.from_pretrained(tmp_path / "out", adata)
    assert loaded.module.n_latent == 5
    assert not loaded.is_trained_
    SCVI(adata, n_latent=3).save_pretrained(tmp_path / "out", overwrite=True)
    assert SCVI.from_pretrained(tmp_path / "out", adata).module.n_latent == 3


def test_from_pretrained_points_a_saved_model_to_load(tmp_path):
    adata = _adata()
    _setup(adata)
    SCVI(adata).save(tmp_path / "out")
    with pytest.raises(FileNotFoundError, match="loads with load"):
        SCVI.from_pretrained(tmp_path / "out", adata)


def test_from_pretrained_refuses_another_class(tmp_path):
    adata = _adata()
    _setup(adata)
    SCVI(adata).save_pretrained(tmp_path / "out")
    with pytest.raises(ValueError, match="different class"):
        SCANVI.from_pretrained(tmp_path / "out", adata)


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
    with pytest.raises(TypeError, match="type is not JSON"):
        model.save_pretrained(tmp_path / "out")


def test_save_pretrained_refuses_a_nested_array_init_param(tmp_path):
    adata = _adata()
    _setup(adata)
    model = SCVI(adata)
    model.init_params_["non_kwargs"]["extra_encoder_kwargs"] = {"indices": np.arange(3)}
    with pytest.raises(TypeError, match="ndarray is not JSON"):
        model.save_pretrained(tmp_path / "out")
