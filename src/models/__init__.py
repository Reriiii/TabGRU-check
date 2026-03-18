from .rnn import RNNModel
from .gru import GRUModel
from .bigru import BiGRUModel
from .transformer import TransformerModel
from .trans_gru import TransGRUModel
from .tabgru import TabGRUModel

MODEL_REGISTRY = {
    "RNN": RNNModel,
    "GRU": GRUModel,
    "BiGRU": BiGRUModel,
    "Transformer": TransformerModel,
    "Trans-GRU": TransGRUModel,
    "TabGRU": TabGRUModel,
}
