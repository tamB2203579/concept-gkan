import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence


class SimpleAttention(nn.Module):
    def __init__(self, input_dim):
        super(SimpleAttention, self).__init__()
        self.input_dim = input_dim
        self.scalar = nn.Linear(self.input_dim, 1, bias=False)

    def forward(self, M, x=None):
        """
        M -> (seq_len, batch, vector)
        x -> dummy argument for compatibility
        """
        _ = x
        scale = self.scalar(M)  # (seq_len, batch, 1)
        alpha = F.softmax(scale, dim=0).permute(1, 2, 0)  # (batch, 1, seq_len)
        attn_pool = torch.bmm(alpha, M.transpose(0, 1))[:, 0, :]  # (batch, vector)

        return attn_pool, alpha


class DialogueRNNCell(nn.Module):
    def __init__(self, D_m, D_g, D_p, D_e, listener_state=False, D_a=100, dropout=0.5):
        super(DialogueRNNCell, self).__init__()

        self.D_m = D_m
        self.D_g = D_g
        self.D_p = D_p
        self.D_e = D_e
        self.D_a = D_a
        self.listener_state = listener_state

        self.g_cell = nn.GRUCell(D_m + D_p, D_g)
        self.p_cell = nn.GRUCell(D_m + D_g, D_p)
        self.e_cell = nn.GRUCell(D_p, D_e)
        if listener_state:
            self.l_cell = nn.GRUCell(D_m + D_p, D_p)

        self.dropout = nn.Dropout(dropout)
        self.attention = SimpleAttention(D_g)

    def _select_parties(self, X, indices):
        return X[torch.arange(X.size(0), device=X.device), indices]

    def forward(self, U, qmask, g_hist, q0, e0):
        """
        U -> (batch, D_m)
        qmask -> (batch, party)
        g_hist -> (history_len, batch, D_g) or None / empty tensor
        q0 -> (batch, party, D_p)
        e0 -> (batch, D_e)
        """
        _ = self.D_a
        qm_idx = torch.argmax(qmask, dim=1)
        q0_sel = self._select_parties(q0, qm_idx)

        device = U.device
        dtype = U.dtype
        batch_size = U.size(0)

        if g_hist is None or (isinstance(g_hist, torch.Tensor) and g_hist.numel() == 0) or len(g_hist) == 0:
            g_prev = torch.zeros(batch_size, self.D_g, device=device, dtype=dtype)
        else:
            g_prev = g_hist[-1]

        g_ = self.g_cell(torch.cat([U, q0_sel], dim=1), g_prev)
        g_ = self.dropout(g_)

        if g_hist is None or (isinstance(g_hist, torch.Tensor) and g_hist.numel() == 0) or len(g_hist) == 0:
            c_ = torch.zeros(batch_size, self.D_g, device=device, dtype=dtype)
            alpha = None
        else:
            c_, alpha = self.attention(g_hist, U)

        num_parties = qmask.size(1)
        U_c_ = torch.cat([U, c_], dim=1).unsqueeze(1).expand(-1, num_parties, -1)
        qs_ = self.p_cell(
            U_c_.contiguous().view(-1, self.D_m + self.D_g),
            q0.contiguous().view(-1, self.D_p),
        ).view(batch_size, -1, self.D_p)
        qs_ = self.dropout(qs_)

        if self.listener_state:
            U_ = U.unsqueeze(1).expand(-1, num_parties, -1).contiguous().view(-1, self.D_m)
            ss_ = self._select_parties(qs_, qm_idx).unsqueeze(1).expand(-1, num_parties, -1).contiguous().view(-1, self.D_p)
            U_ss_ = torch.cat([U_, ss_], 1)
            ql_ = self.l_cell(
                U_ss_,
                q0.contiguous().view(-1, self.D_p),
            ).view(batch_size, -1, self.D_p)
            ql_ = self.dropout(ql_)
        else:
            ql_ = q0

        qmask_ = qmask.unsqueeze(2)
        q_ = ql_ * (1 - qmask_) + qs_ * qmask_

        if e0 is None or (isinstance(e0, torch.Tensor) and e0.numel() == 0) or len(e0) == 0:
            e0_in = torch.zeros(batch_size, self.D_e, device=device, dtype=dtype)
        else:
            e0_in = e0

        e_ = self.e_cell(self._select_parties(q_, qm_idx), e0_in)
        e_ = self.dropout(e_)

        return g_, q_, e_, alpha


class DialogueRNN(nn.Module):
    def __init__(
        self,
        D_m,
        D_g,
        D_p,
        D_e,
        n_classes=None,
        listener_state=False,
        attention=None,
        D_a=100,
        dropout=0.5,
        n_speakers=2,
    ):
        super(DialogueRNN, self).__init__()

        self.D_m = D_m
        self.D_p = D_p
        self.D_e = D_e
        self.attention = attention
        self.D_a = D_a
        self.dropout = nn.Dropout(dropout)
        self.n_speakers = n_speakers

        self.dialogue_cell = DialogueRNNCell(
            D_m=self.D_m,
            D_g=D_g,
            D_p=D_p,
            D_e=D_e,
            listener_state=listener_state,
            D_a=D_a,
            dropout=dropout,
        )

        if n_classes is not None:
            self.fc4 = nn.Linear(D_e, 512)
            self.smax_fc = nn.Linear(512, n_classes)
        else:
            self.fc4 = None
            self.smax_fc = None

    def forward(self, textf, acouf=None, visuf=None, qmask=None, umask=None, return_emotions=None):
        """
        Supports:
        1. Sequence feature processor: forward(U, qmask) -> emotions, alphas
        2. Full multimodal classifier: forward(textf, acouf, visuf, qmask, umask) -> log_prob
        """
        _ = (self.attention, self.D_a)

        # If called as forward(U, qmask)
        if qmask is None and acouf is not None and visuf is None:
            U = textf
            qmask = acouf
            is_two_arg_call = True
        else:
            is_two_arg_call = False
            if isinstance(textf, (list, tuple)):
                textf = sum(textf) / len(textf)

            if acouf is not None and visuf is not None:
                U = torch.cat([textf, acouf, visuf], dim=-1)
            else:
                U = textf

        seq_len, batch_size = U.size(0), U.size(1)
        n_parties = qmask.size(2) if qmask.dim() == 3 else self.n_speakers
        device = U.device
        dtype = U.dtype

        q_ = torch.zeros(batch_size, n_parties, self.D_p, device=device, dtype=dtype)
        e_ = torch.zeros(batch_size, self.D_e, device=device, dtype=dtype)

        g_states = []
        e_states = []
        alphas = []

        for t in range(seq_len):
            u_t = U[t]
            qmask_t = qmask[t]
            g_hist = torch.stack(g_states, dim=0) if len(g_states) > 0 else None

            g_t, q_, e_, alpha_ = self.dialogue_cell(u_t, qmask_t, g_hist, q_, e_)
            g_states.append(g_t)
            e_states.append(e_)
            if alpha_ is not None:
                alphas.append(alpha_)

        emotions = torch.stack(e_states, dim=0)

        if return_emotions is True or (return_emotions is None and is_two_arg_call) or (self.smax_fc is None):
            return emotions, alphas

        _ = umask
        e_proj = F.relu(self.fc4(emotions))
        e_proj = self.dropout(e_proj)
        logits = self.smax_fc(e_proj)
        log_prob = F.log_softmax(logits, dim=-1)
        return log_prob


class DialogueRNNModel(nn.Module):
    """
    Standalone DialogueRNN classifier model for emotion recognition in conversation without LMAM.
    """
    def __init__(
        self,
        D_m,
        D_g,
        D_p,
        D_e,
        n_speakers=2,
        n_classes=7,
        listener_state=False,
        dropout=0.5,
        bidirectional=True,
    ):
        super(DialogueRNNModel, self).__init__()

        self.bidirectional = bidirectional
        self.dialogue_rnn_f = DialogueRNN(
            D_m=D_m,
            D_g=D_g,
            D_p=D_p,
            D_e=D_e,
            listener_state=listener_state,
            dropout=dropout,
            n_speakers=n_speakers,
        )
        if bidirectional:
            self.dialogue_rnn_r = DialogueRNN(
                D_m=D_m,
                D_g=D_g,
                D_p=D_p,
                D_e=D_e,
                listener_state=listener_state,
                dropout=dropout,
                n_speakers=n_speakers,
            )
            out_dim = 2 * D_e
        else:
            out_dim = D_e

        self.smax_fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim, n_classes),
        )

    def _reverse_seq(self, X, mask):
        X_ = X.transpose(0, 1)
        mask_sum = torch.sum(mask, 1).int()
        xfs = []
        for x, c in zip(X_, mask_sum):
            xf = torch.flip(x[:c], [0])
            xfs.append(xf)
        return pad_sequence(xfs)

    def forward(self, U, qmask, umask, seq_lengths):
        if self.bidirectional:
            emotions_f, _ = self.dialogue_rnn_f(U, qmask)
            rev_U = self._reverse_seq(U, umask)
            rev_qmask = self._reverse_seq(qmask, umask)
            emotions_b, _ = self.dialogue_rnn_r(rev_U, rev_qmask)
            emotions_b = self._reverse_seq(emotions_b, umask)
            emotions = torch.cat([emotions_f, emotions_b], dim=-1)
        else:
            emotions, _ = self.dialogue_rnn_f(U, qmask)

        valid_emotions = []
        for j, length in enumerate(seq_lengths):
            valid_emotions.append(emotions[:length, j, :])
        valid_emotions = torch.cat(valid_emotions, dim=0)

        logits = self.smax_fc(valid_emotions)
        log_prob = F.log_softmax(logits, dim=-1)
        return log_prob
