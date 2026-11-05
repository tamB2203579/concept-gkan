import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.nn import GraphConv, RGCNConv

from .dialogueRNN import DialogueRNN


class MaskedEdgeAttention(nn.Module):
    def __init__(self, input_dim, max_seq_len, no_cuda=False):
        """
        Method to compute the edge weights, as in Equation 1 in the paper.
        attn_type = 'attn1' refers to the equation in the paper.
        """
        super(MaskedEdgeAttention, self).__init__()

        self.input_dim = input_dim
        self.max_seq_len = max_seq_len
        self.scalar = nn.Linear(self.input_dim, self.max_seq_len, bias=False)
        self.no_cuda = no_cuda

    def forward(self, M, lengths=None, edge_ind=None):
        """
        M -> (seq_len, batch, vector)
        lengths -> length of the sequences in the batch (optional for compatibility)
        edge_ind -> list of edge index pairs per dialogue in batch
        """
        _ = lengths
        # Support calling as att_model(M, edge_ind) or att_model(M, lengths, edge_ind)
        if edge_ind is None and lengths is not None:
            edge_ind = lengths

        attn_type = "attn1"

        if attn_type == "attn1":
            scale = self.scalar(M)
            alpha = F.softmax(scale, dim=0).permute(1, 2, 0)

            device = torch.device("cpu") if self.no_cuda else M.device
            mask = torch.ones(alpha.size(), device=device) * 1e-10
            mask_copy = torch.zeros(alpha.size(), device=device)

            edge_ind_ = []
            for i, j in enumerate(edge_ind):
                for x in j:
                    edge_ind_.append([i, x[0], x[1]])

            if len(edge_ind_) > 0:
                edge_ind_ = np.array(edge_ind_).transpose()
                mask[tuple(edge_ind_)] = 1
                mask_copy[tuple(edge_ind_)] = 1

            masked_alpha = alpha * mask
            _sums = masked_alpha.sum(-1, keepdim=True)
            scores = masked_alpha.div(_sums) * mask_copy

        return scores


def pad(tensor, length, no_cuda=False):
    """
    Pad tensor along sequence dimension up to length.
    """
    device = torch.device("cpu") if no_cuda else tensor.device
    if tensor.device != device:
        tensor = tensor.to(device)

    if length > tensor.size(0):
        pad_shape = (length - tensor.size(0), *tensor.size()[1:])
        pad_tensor = torch.zeros(pad_shape, dtype=tensor.dtype, device=device)
        return torch.cat([tensor, pad_tensor], dim=0)
    else:
        return tensor


def edge_perms(l, window_past, window_future):
    """
    Method to construct the edges considering the past and future window.
    """
    all_perms = set()
    array = np.arange(l)
    for j in range(l):
        perms = set()
        if window_past == -1 and window_future == -1:
            eff_array = array
        elif window_past == -1:
            eff_array = array[: min(l, j + window_future + 1)]
        elif window_future == -1:
            eff_array = array[max(0, j - window_past) :]
        else:
            eff_array = array[max(0, j - window_past) : min(l, j + window_future + 1)]

        for item in eff_array:
            perms.add((j, item))
        all_perms = all_perms.union(perms)
    return list(all_perms)


def batch_graphify(
    features,
    qmask,
    lengths,
    window_past,
    window_future,
    edge_type_mapping,
    att_model,
    no_cuda=False,
):
    """
    Method to prepare the data format required for the GCN network.
    Creates a single graph for a mini-batch of dialogue instances.
    """
    device = torch.device("cpu") if no_cuda else features.device
    if features.device != device:
        features = features.to(device)

    edge_index, edge_norm, edge_type, node_features = [], [], [], []
    batch_size = features.size(1)
    length_sum = 0
    edge_ind = []
    edge_index_lengths = []

    for j in range(batch_size):
        edge_ind.append(edge_perms(lengths[j], window_past, window_future))

    # scores are the edge weights
    scores = att_model(features, lengths, edge_ind)

    for j in range(batch_size):
        node_features.append(features[: lengths[j], j, :])

        perms1 = edge_perms(lengths[j], window_past, window_future)
        perms2 = [(item[0] + length_sum, item[1] + length_sum) for item in perms1]
        length_sum += lengths[j]

        edge_index_lengths.append(len(perms1))

        for item1, item2 in zip(perms1, perms2):
            edge_index.append(torch.tensor([item2[0], item2[1]], device=device))
            edge_norm.append(scores[j, item1[0], item1[1]])

            speaker0 = (qmask[item1[0], j, :] == 1).nonzero()[0][0].tolist()
            speaker1 = (qmask[item1[1], j, :] == 1).nonzero()[0][0].tolist()

            if item1[0] < item1[1]:
                edge_type.append(edge_type_mapping[str(speaker0) + str(speaker1) + "0"])
            else:
                edge_type.append(edge_type_mapping[str(speaker0) + str(speaker1) + "1"])

    node_features = torch.cat(node_features, dim=0)

    if len(edge_index) > 0:
        edge_index = torch.stack(edge_index).transpose(0, 1)
        edge_norm = torch.stack(edge_norm)
        edge_type = torch.tensor(edge_type, device=device)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
        edge_norm = torch.empty((0,), dtype=torch.float, device=device)
        edge_type = torch.empty((0,), dtype=torch.long, device=device)

    return node_features, edge_index, edge_norm, edge_type, edge_index_lengths


def classify_node_features(
    emotions,
    seq_lengths=None,
    umask=None,
    matchatt_layer=None,
    linear_layer=None,
    dropout_layer=None,
    smax_fc_layer=None,
    nodal_attn=False,
    avec=False,
    no_cuda=False,
):
    """
    Function for final classification directly on node features without LMAM.
    Adapts official DialogueGCN node classification to run without LMAM.
    """
    _ = (matchatt_layer, umask, nodal_attn, seq_lengths)

    # Support backward-compatible signature: classify_node_features(emotions, linear_layer, dropout_layer, smax_fc_layer, avec=False)
    if isinstance(seq_lengths, nn.Module):
        linear_layer = seq_lengths
        dropout_layer = umask
        smax_fc_layer = matchatt_layer
        avec = bool(linear_layer) if isinstance(linear_layer, bool) else avec

    if no_cuda and emotions.is_cuda:
        emotions = emotions.cpu()

    hidden = F.relu(linear_layer(emotions))
    hidden = dropout_layer(hidden)
    hidden = smax_fc_layer(hidden)

    if avec:
        return hidden

    log_prob = F.log_softmax(hidden, dim=-1)
    return log_prob


class GraphNetwork(nn.Module):
    def __init__(
        self,
        num_features,
        num_classes,
        num_relations,
        max_seq_len=None,
        hidden_size=64,
        dropout=0.5,
        no_cuda=False,
    ):
        """
        The Speaker-level context encoder in the form of a 2 layer GCN adapted without LMAM.
        """
        super(GraphNetwork, self).__init__()

        self.max_seq_len = max_seq_len
        self.no_cuda = no_cuda
        self.conv1 = RGCNConv(num_features, hidden_size, num_relations, num_bases=30)
        self.conv2 = GraphConv(hidden_size, hidden_size)
        self.linear = nn.Linear(num_features + hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.smax_fc = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        x,
        edge_index,
        edge_norm=None,
        edge_type=None,
        seq_lengths=None,
        umask=None,
        nodal_attn=False,
        avec=False,
    ):
        _ = (edge_norm, self.max_seq_len)
        device = torch.device("cpu") if self.no_cuda else x.device
        if x.device != device:
            x = x.to(device)
        if edge_index.device != device:
            edge_index = edge_index.to(device)
        if edge_type is not None and edge_type.device != device:
            edge_type = edge_type.to(device)

        out = self.conv1(x, edge_index, edge_type)
        out = self.conv2(out, edge_index)
        emotions = torch.cat([x, out], dim=-1)

        log_prob = classify_node_features(
            emotions=emotions,
            seq_lengths=seq_lengths,
            umask=umask,
            matchatt_layer=None,
            linear_layer=self.linear,
            dropout_layer=self.dropout,
            smax_fc_layer=self.smax_fc,
            nodal_attn=nodal_attn,
            avec=avec,
            no_cuda=self.no_cuda,
        )

        return log_prob


class DialogueGCNModel(nn.Module):
    def __init__(
        self,
        base_model,
        D_m,
        D_e,
        graph_hidden_size,
        n_speakers,
        max_seq_len,
        window_past,
        window_future,
        n_classes=7,
        dropout=0.5,
        nodal_attention=False,
        avec=False,
        no_cuda=False,
    ):
        super(DialogueGCNModel, self).__init__()

        self.base_model = base_model
        self.avec = avec
        self.no_cuda = no_cuda
        self.nodal_attention = nodal_attention

        if base_model in ("DialogueRNN", "DialogRNN"):
            self.dialogue_rnn_f = DialogueRNN(D_m, D_e, D_e, D_e, n_speakers=n_speakers, dropout=dropout)
            if not self.avec:
                self.dialogue_rnn_r = DialogueRNN(D_m, D_e, D_e, D_e, n_speakers=n_speakers, dropout=dropout)
        elif base_model == "LSTM":
            self.lstm = nn.LSTM(input_size=D_m, hidden_size=D_e, num_layers=2, bidirectional=True, dropout=dropout)
        elif base_model == "GRU":
            self.gru = nn.GRU(input_size=D_m, hidden_size=D_e, num_layers=2, bidirectional=True, dropout=dropout)
        elif base_model == "None":
            self.base_linear = nn.Linear(D_m, 2 * D_e)
        else:
            raise ValueError(f"Unsupported base_model: {self.base_model}")

        n_relations = 2 * n_speakers ** 2
        self.window_past = window_past
        self.window_future = window_future

        self.att_model = MaskedEdgeAttention(2 * D_e, max_seq_len, no_cuda=self.no_cuda)
        self.graph_net = GraphNetwork(
            num_features=2 * D_e,
            num_classes=n_classes,
            num_relations=n_relations,
            max_seq_len=max_seq_len,
            hidden_size=graph_hidden_size,
            dropout=dropout,
            no_cuda=self.no_cuda,
        )

        edge_type_mapping = {}
        for j in range(n_speakers):
            for k in range(n_speakers):
                edge_type_mapping[str(j) + str(k) + "0"] = len(edge_type_mapping)
                edge_type_mapping[str(j) + str(k) + "1"] = len(edge_type_mapping)

        self.edge_type_mapping = edge_type_mapping

    def _reverse_seq(self, X, mask):
        """
        X -> seq_len, batch, dim
        mask -> batch, seq_len
        """
        X_ = X.transpose(0, 1)
        mask_sum = torch.sum(mask, 1).int()

        xfs = []
        for x, c in zip(X_, mask_sum):
            xf = torch.flip(x[:c], [0])
            xfs.append(xf)

        return pad_sequence(xfs)

    def forward(self, U, qmask, umask, seq_lengths, visuf=None, acouf=None):
        """
        U -> seq_len, batch, D_m
        qmask -> seq_len, batch, party
        umask -> batch, seq_len
        seq_lengths -> list of sequence lengths in the batch
        visuf -> optional visual features
        acouf -> optional acoustic features
        """
        if visuf is not None and acouf is not None:
            U = torch.cat((U, qmask, visuf, acouf), dim=2)

        if self.base_model in ("DialogRNN", "DialogueRNN"):
            if self.avec:
                emotions, _ = self.dialogue_rnn_f(U, qmask)
            else:
                emotions_f, _ = self.dialogue_rnn_f(U, qmask)  # seq_len, batch, D_e
                rev_U = self._reverse_seq(U, umask)
                rev_qmask = self._reverse_seq(qmask, umask)
                emotions_b, _ = self.dialogue_rnn_r(rev_U, rev_qmask)
                emotions_b = self._reverse_seq(emotions_b, umask)
                emotions = torch.cat([emotions_f, emotions_b], dim=-1)

        elif self.base_model == "LSTM":
            emotions, _ = self.lstm(U)

        elif self.base_model == "GRU":
            emotions, _ = self.gru(U)

        elif self.base_model == "None":
            emotions = self.base_linear(U)
        else:
            raise ValueError(f"Unsupported base_model: {self.base_model}")

        features, edge_index, edge_norm, edge_type, edge_index_lengths = batch_graphify(
            features=emotions,
            qmask=qmask,
            lengths=seq_lengths,
            window_past=self.window_past,
            window_future=self.window_future,
            edge_type_mapping=self.edge_type_mapping,
            att_model=self.att_model,
            no_cuda=self.no_cuda,
        )

        log_prob = self.graph_net(
            x=features,
            edge_index=edge_index,
            edge_norm=edge_norm,
            edge_type=edge_type,
            seq_lengths=seq_lengths,
            umask=umask,
            nodal_attn=self.nodal_attention,
            avec=self.avec,
        )

        return log_prob, edge_index, edge_norm, edge_type, edge_index_lengths
