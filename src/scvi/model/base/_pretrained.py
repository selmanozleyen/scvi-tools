"""The ``config.json`` of :meth:`~scvi.model.base.BaseModelClass.save_pretrained`."""

import copy
import json
from typing import TYPE_CHECKING, Any

import numpy as np
from modelbinder.pretrained import PretrainedConfig
from modelbinder.registry import component

from scvi.data._constants import (
    _FIELD_REGISTRIES_KEY,
    _MODEL_NAME_KEY,
    _SCVI_UUID_KEY,
    _STATE_REGISTRY_KEY,
)
from scvi.data.fields import (
    CategoricalJointObsField,
    CategoricalObsField,
    LayerField,
    NumericalJointObsField,
)

if TYPE_CHECKING:
    from scvi.model.base import BaseModelClass

# the state-registry entries that the data fields keep as numpy arrays
_ARRAY_KEYS = (
    CategoricalObsField.CATEGORICAL_MAPPING_KEY,
    LayerField.COLUMN_NAMES_KEY,
    NumericalJointObsField.COLUMNS_KEY,
)
_MAPPINGS = CategoricalJointObsField.MAPPINGS_KEY


def _to_json(value: Any, *, arrays: bool) -> Any:
    """``value`` with numpy scalars as Python scalars, tuples (and ``arrays``) as lists."""

    def default(obj):
        if isinstance(obj, np.generic) or (arrays and isinstance(obj, np.ndarray)):
            return obj.tolist()
        raise TypeError(f"A {type(obj).__name__} is not JSON; save this model with save instead.")

    return json.loads(json.dumps(value, default=default))


def _as_array(values: list) -> np.ndarray:
    return np.asarray(values, dtype=object if all(isinstance(v, str) for v in values) else None)


@component("scvi.model")
class ModelConfig(PretrainedConfig):
    """What :meth:`~scvi.model.base.BaseModelClass.from_pretrained` needs to rebuild a model."""

    init_params: dict[str, Any]
    """The model's ``init_params_``. Arrays are lists."""
    init_param_dtypes: dict[str, str] = {}
    """The dtypes of the init parameters that are arrays, such as SysVI's pseudoinput indices."""
    registry: dict[str, Any]
    """The model's ``registry_``: its setup arguments, fields and genes. Arrays are lists."""
    is_trained: bool

    @classmethod
    def from_model(cls, model: "BaseModelClass") -> "ModelConfig":
        """The config of a model."""
        non_kwargs = model.init_params_["non_kwargs"]
        dtypes = {k: str(v.dtype) for k, v in non_kwargs.items() if isinstance(v, np.ndarray)}
        init_params = {
            **model.init_params_,
            "non_kwargs": {k: v.tolist() if k in dtypes else v for k, v in non_kwargs.items()},
        }
        return cls(
            init_params=_to_json(init_params, arrays=False),
            init_param_dtypes=dtypes,
            # an ID of the training AnnData, meaningless elsewhere
            registry=_to_json(
                {k: v for k, v in model.registry_.items() if k != _SCVI_UUID_KEY}, arrays=True
            ),
            is_trained=model.is_trained_,
        )

    def scvi_init_params(self) -> dict:
        """The init parameters as the model keeps them, its arrays restored."""
        init_params = copy.deepcopy(self.init_params)
        non_kwargs = init_params["non_kwargs"]
        for key, dtype in self.init_param_dtypes.items():
            non_kwargs[key] = np.asarray(non_kwargs[key], dtype=dtype)
        return init_params

    def scvi_registry(self) -> dict:
        """The registry as the model keeps it, its arrays restored."""
        registry = copy.deepcopy(self.registry)
        for field in registry[_FIELD_REGISTRIES_KEY].values():
            state = field[_STATE_REGISTRY_KEY]
            for key in _ARRAY_KEYS:
                if key in state:
                    state[key] = _as_array(state[key])
            if _MAPPINGS in state:
                state[_MAPPINGS] = {k: _as_array(v) for k, v in state[_MAPPINGS].items()}
        return registry

    def generate_model_card(self) -> str:
        """The folder's ``README.md``: an scvi-tools model and how to load it."""
        name = self.registry[_MODEL_NAME_KEY]
        return (
            f"---\nlibrary_name: scvi-tools\ntags:\n- {name}\n---\n\n"
            f"An scvi-tools `{name}` model. Load with `{name}.from_pretrained(repo_id, adata)`, "
            "adding `subfolder=` for a model in a subfolder.\n"
        )
