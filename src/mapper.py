from .model.patch_transformer import PatchTransformer
from .model.new_transformer import NewTransformer

model_mapper = {
    "new_transformer": NewTransformer,
    "patch_transformer": PatchTransformer,
}
