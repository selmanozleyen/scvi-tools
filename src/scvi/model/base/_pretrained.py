"""scvi-tools models as :mod:`modelbinder` folders, in the Hugging Face Hub layout.

A folder holds ``config.json`` (:class:`ModelConfig`), ``module/model.safetensors`` (the module's
weights) and a ``README.md``. Nothing is pickled.
"""

import json
from typing import TYPE_CHECKING, Any

from modelbinder.pretrained import PretrainedConfig
from modelbinder.registry import component

from scvi.data._constants import _SCVI_UUID_KEY

if TYPE_CHECKING:
    from scvi.model.base import BaseModelClass


def _to_json(value: Any) -> Any:
    """``value`` with numpy arrays and scalars as lists and Python scalars, tuples as lists."""
    return json.loads(json.dumps(value, default=lambda obj: obj.tolist()))


@component("scvi.model")
class ModelConfig(PretrainedConfig):
    """What ``config.json`` holds: what :meth:`~scvi.model.base.BaseModelClass.load` reads.

    The training history and the train/validation/test indices stay out.
    """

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
            # the training AnnData's ID in this session; a new AnnData gets its own
            registry=_to_json({k: v for k, v in model.registry_.items() if k != _SCVI_UUID_KEY}),
            is_trained=model.is_trained_,
        )

    def generate_model_card(self) -> str:
        """The folder's ``README.md``: an scvi-tools model and how to load it."""
        name = self.registry["model_name"]
        return (
            f"---\nlibrary_name: scvi-tools\ntags:\n- {name}\n---\n\n"
            f"An scvi-tools `{name}` model. Load with `{name}.from_pretrained(repo_id, adata)`, "
            "adding `subfolder=` for a model in a subfolder.\n"
        )
