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
from scvi.data.fields import CategoricalJointObsField, LayerField

if TYPE_CHECKING:
    from scvi.model.base import BaseModelClass

# the arrays that setup with a source registry copies into the new registry
_COLUMN_NAMES = LayerField.COLUMN_NAMES_KEY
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
    """The model's ``init_params_``."""
    registry: dict[str, Any]
    """The model's ``registry_``: its setup arguments, fields and genes. Arrays are lists."""
    is_trained: bool

    @classmethod
    def from_model(cls, model: "BaseModelClass") -> "ModelConfig":
        """The config of a model."""
        return cls(
            init_params=_to_json(model.init_params_, arrays=False),
            # an ID of the training AnnData, meaningless elsewhere
            registry=_to_json(
                {k: v for k, v in model.registry_.items() if k != _SCVI_UUID_KEY}, arrays=True
            ),
            is_trained=model.is_trained_,
        )

    def scvi_registry(self) -> dict:
        """The registry as the model keeps it, its arrays restored."""
        registry = copy.deepcopy(self.registry)
        for field in registry[_FIELD_REGISTRIES_KEY].values():
            state = field[_STATE_REGISTRY_KEY]
            if _COLUMN_NAMES in state:
                state[_COLUMN_NAMES] = _as_array(state[_COLUMN_NAMES])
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
