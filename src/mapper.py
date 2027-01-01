from .model.patch_transformer import PatchTransformer
from .model.new_transformer import NewTransformer
from .model.cs_gate_transformer import CSGateTransformer
from .model.extra_controls import (
    ScaleOnlyTransformer,
    BiasOnlyTransformer,
    ResMLPTransformer,
)

model_mapper = {
    "new_transformer": NewTransformer,
    "patch_transformer": PatchTransformer,
    "cs_gate_transformer": CSGateTransformer,
    "scale_transformer": ScaleOnlyTransformer,
    "bias_transformer": BiasOnlyTransformer,
    "resmlp_transformer": ResMLPTransformer,
}
