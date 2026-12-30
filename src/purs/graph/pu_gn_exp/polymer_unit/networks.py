"""PU graph network for one continuous property."""

from collections import OrderedDict

from torch import nn
from torch.utils.data._utils import collate as torch_collate_utils
import torchgraphs as tg

# torchgraphs imports this former PyTorch flag at batch collation time.
# We use single-process loaders, which never request shared storage.
if not hasattr(torch_collate_utils, "_use_shared_memory"):
    torch_collate_utils._use_shared_memory = False


class SolubilityGN(nn.Module):
    """The historical class name is retained for configuration compatibility."""

    def __init__(self, num_layers, hidden_bias, hidden_node, dropout, aggregation, output_dim=1):
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be a probability in [0, 1)")
        if output_dim != 1 or hidden_node < 8 or num_layers < 0:
            raise ValueError("Require output_dim=1, hidden_node>=8 and num_layers>=0")
        hidden_edge = hidden_node // 4
        hidden_global = hidden_node // 8
        self.encoder = nn.Sequential(OrderedDict({
            "edge": tg.EdgeLinear(hidden_edge, edge_features=8),
            "edge_relu": tg.EdgeReLU(),
            "node": tg.NodeLinear(hidden_node, node_features=167),
            "node_relu": tg.NodeReLU(),
            "global": tg.GlobalLinear(hidden_global, node_features=hidden_node,
                                      edge_features=hidden_edge, aggregation=aggregation),
            "global_relu": tg.GlobalReLU(),
        }))
        self.hidden = nn.Sequential(OrderedDict({
            f"hidden_{i}": nn.Sequential(OrderedDict({
                "edge": tg.EdgeLinear(hidden_edge, edge_features=hidden_edge,
                                      sender_features=hidden_node, bias=hidden_bias),
                "edge_relu": tg.EdgeReLU(),
                "edge_dropout": tg.EdgeDropout(p=dropout),
                "node": tg.NodeLinear(hidden_node, node_features=hidden_node, incoming_features=hidden_edge,
                                      aggregation=aggregation, bias=hidden_bias),
                "node_relu": tg.NodeReLU(),
                "node_dropout": tg.NodeDropout(p=dropout),
                "global": tg.GlobalLinear(hidden_global, node_features=hidden_node, edge_features=hidden_edge,
                                          global_features=hidden_global, aggregation=aggregation, bias=hidden_bias),
                "global_relu": tg.GlobalReLU(),
                "global_dropout": tg.GlobalDropout(p=dropout),
            }))
            for i in range(num_layers)
        }))
        self.readout_globals = tg.GlobalLinear(output_dim, global_features=hidden_global, bias=True)

    def forward(self, graphs):
        return self.readout_globals(self.hidden(self.encoder(graphs)))
