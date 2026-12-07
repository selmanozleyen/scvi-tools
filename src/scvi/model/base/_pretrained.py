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


def _to_json(value: Any) -> Any:
    """``value`` with numpy arrays and scalars as lists and Python scalars, tuples as lists."""

    def default(obj):
        if isinstance(obj, np.ndarray | np.generic):
            return obj.tolist()
        raise TypeError(f"{obj!r} is not JSON; save this model with save instead.")

    return json.loads(json.dumps(value, default=default))


def _as_array(values: list) -> np.ndarray:
    return np.asarray(values, dtype=object if all(isinstance(v, str) for v in values) else None)


@component("scvi.model")
class ModelConfig(PretrainedConfig):
    """What :meth:`~scvi.model.base.BaseModelClass.from_pretrained` needs to rebuild a model."""

    init_params: dict[str, Any]
    """The model's ``init_params_``."""
    registry: dict[str, Any]
    """The model's ``registry_``: its setup arguments, fields and genes. Arrays are lists."""
    is_trained: bool

    @classmethod
    def from_model(cls, model: "BaseModelClass") -> "ModelConfig":
        """The config of a model."""
        return cls(
            init_params=_to_json(model.init_params_),
            # an ID of the training AnnData, meaningless elsewhere
            registry=_to_json({k: v for k, v in model.registry_.items() if k != _SCVI_UUID_KEY}),
            is_trained=model.is_trained_,
        )

    def scvi_registry(self) -> dict:
        """The registry as the model keeps it, its arrays restored."""
        registry = copy.deepcopy(self.registry)
        mappings = CategoricalJointObsField.MAPPINGS_KEY
        for field in registry[_FIELD_REGISTRIES_KEY].values():
            state = field[_STATE_REGISTRY_KEY]
            for key in _ARRAY_KEYS:
                if key in state:
                    state[key] = _as_array(state[key])
            if mappings in state:
                state[mappings] = {k: _as_array(v) for k, v in state[mappings].items()}
        return registry

    def generate_model_card(self) -> str:
        """The folder's ``README.md``: an scvi-tools model and how to load it."""
        name = self.registry[_MODEL_NAME_KEY]
        return (
            f"---\nlibrary_name: scvi-tools\ntags:\n- {name}\n---\n\n"
            f"An scvi-tools `{name}` model. Load with `{name}.from_pretrained(repo_id, adata)`, "
            "adding `subfolder=` for a model in a subfolder.\n"
        )
