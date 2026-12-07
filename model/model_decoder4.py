import torch, os
from torch import nn
import math
from torch.nn.init import xavier_uniform_
import copy
from torch import Tensor
from typing import Optional

from torch.nn import functional as F

from .BSSI import (
        ChangeTokenGenerator,
        SemanticPrototypeBuilder,
        SemanticReferenceBuilder,)

class resblock(nn.Module):
    '''
    module: Residual Block
    '''

    def __init__(self, inchannel, outchannel, stride=1, shortcut=None):
        super(resblock, self).__init__()
        self.left = nn.Sequential(
            nn.Conv2d(inchannel, int(outchannel / 2), kernel_size=1),
            # nn.LayerNorm(int(outchannel/2),dim=1),
            nn.BatchNorm2d(int(outchannel / 2)),
            nn.ReLU(),
            nn.Conv2d(int(outchannel / 2), int(outchannel / 2), kernel_size=3, stride=1, padding=1),
            # nn.LayerNorm(int(outchannel/2),dim=1),
            nn.BatchNorm2d(int(outchannel / 2)),
            nn.ReLU(),
            nn.Conv2d(int(outchannel / 2), outchannel, kernel_size=1),
            # nn.LayerNorm(int(outchannel / 1),dim=1)
            nn.BatchNorm2d(outchannel)
        )
        self.right = shortcut

    def forward(self, x):
        out = self.left(x)
        residual = x
        out = out + residual
        return F.relu(out)


class PositionalEncoding(nn.Module):

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

        self.embedding_1D = nn.Embedding(52, int(d_model))

    def forward(self, x):
        # fixed
        x = x + self.pe[:x.size(0), :]
        # learnable
        # x = x + self.embedding_1D(torch.arange(52).cuda()).unsqueeze(1).repeat(1,x.size(1),  1)
        return self.dropout(x)


class Mesh_TransformerDecoderLayer(nn.Module):
    __constants__ = ['batch_first', 'norm_first']

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 layer_norm_eps=1e-5, batch_first=False, norm_first=False,
                 device=None, dtype=None) -> None:
        factory_kwargs = {'device': device, 'dtype': dtype}
        super(Mesh_TransformerDecoderLayer, self).__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(int(d_model), nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm_first = norm_first
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = nn.ReLU()

        self.fc_alpha1 = nn.Linear(d_model + d_model, d_model)
        self.fc_alpha2 = nn.Linear(d_model + d_model, d_model)
        self.fc_alpha3 = nn.Linear(d_model + d_model, d_model)

        self.init_weights()

    def init_weights(self):
        nn.init.xavier_uniform_(self.fc_alpha1.weight)
        nn.init.xavier_uniform_(self.fc_alpha2.weight)
        nn.init.xavier_uniform_(self.fc_alpha3.weight)
        nn.init.constant_(self.fc_alpha1.bias, 0)
        nn.init.constant_(self.fc_alpha2.bias, 0)
        nn.init.constant_(self.fc_alpha3.bias, 0)

    def forward(self, tgt: Tensor, memory: Tensor, tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        self_att_tgt = self.norm1(tgt + self._sa_block(tgt, tgt_mask, tgt_key_padding_mask))
        # # cross self-attention
        enc_att, att_weight = self._mha_block(self_att_tgt,
                                              memory, memory_mask,
                                              memory_key_padding_mask)

        x = self.norm2(self_att_tgt + enc_att)
        x = self.norm3(x + self._ff_block(x))
        return x + tgt
        # return x

    # self-attention block
    def _sa_block(self, x: Tensor,
                  attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor]) -> Tensor:
        x = self.self_attn(x, x, x,
                           attn_mask=attn_mask,
                           key_padding_mask=key_padding_mask,
                           need_weights=False)[0]
        return self.dropout1(x)

    # multihead attention block
    def _mha_block(self, x: Tensor, mem: Tensor,
                   attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor]) -> Tensor:
        x, att_weight = self.multihead_attn(x, mem, mem,
                                            attn_mask=attn_mask,
                                            key_padding_mask=key_padding_mask,
                                            need_weights=True)
        return self.dropout2(x), att_weight

    # feed forward block
    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout3(x)


class StackTransformer(nn.Module):
    r"""StackTransformer is a stack of N decoder layers

    """
    __constants__ = ['norm']

    def __init__(self, decoder_layer, num_layers, norm=None):
        super(StackTransformer, self).__init__()
        self.layers = torch.nn.modules.transformer._get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, tgt: Tensor, memory: Tensor, tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None, tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None) -> Tensor:

        output = tgt

        for mod in self.layers:
            output = mod(output, memory, tgt_mask=tgt_mask,
                         memory_mask=memory_mask,
                         tgt_key_padding_mask=tgt_key_padding_mask,
                         memory_key_padding_mask=memory_key_padding_mask)

        if self.norm is not None:
            output = self.norm(output)

        return output

class DecoderTransformer(nn.Module):
    """
    Decoder with Transformer.
    """

    def __init__(self, encoder_dim, feature_dim, vocab_size, max_lengths, word_vocab, n_head, n_layers, dropout,
                 num_prototypes=16, cd_feat_dim=128, pool_scales=(1, 2)):
        """
        :param n_head: number of attention heads
        :param n_layers: number of transformer layers
        :param num_prototypes: number of semantic prototypes K
        :param cd_feat_dim: channel width of the CD pixel feature (AttentiveEncoder.cd_feature_dim)
        :param pool_scales: change token pooling scales, total tokens N = sum(k^2)
        """
        super(DecoderTransformer, self).__init__()

        # n_layers = 1
        print("decoder_n_layers=", n_layers)

        self.n_head = n_head

        self.feature_dim = feature_dim
        self.embed_dim = feature_dim
        self.vocab_size = vocab_size
        self.max_lengths = max_lengths
        self.word_vocab = word_vocab
        self.dropout = dropout
        self.Conv1 = nn.Conv2d(encoder_dim * 2, feature_dim, kernel_size=1)
        self.LN = resblock(feature_dim, feature_dim)
        # embedding layer
        self.vocab_embedding = nn.Embedding(vocab_size, self.embed_dim)  # vocaburaly embedding
        # Transformer layer
        decoder_layer = Mesh_TransformerDecoderLayer(feature_dim, n_head, dim_feedforward=feature_dim * 4,
                                                     dropout=self.dropout)
        self.transformer = StackTransformer(decoder_layer, n_layers)
        self.position_encoding = PositionalEncoding(feature_dim, max_len=max_lengths)

        # Linear layer to find scores over vocabulary
        self.wdc = nn.Linear(feature_dim, vocab_size)
        self.dropout = nn.Dropout(p=self.dropout)
        self.cos = torch.nn.CosineSimilarity(dim=1)

        # ============================================================
        # Change token generator (CD -> CC spatial guidance)
        # ============================================================
        self.change_token_gen = ChangeTokenGenerator(cd_feat_dim, feature_dim, pool_scales)
        self.num_change_tokens = self.change_token_gen.num_tokens

        # ============================================================
        # Semantic prototype bank + pixel-level semantic reference (CC -> CD)
        # ============================================================
        self.num_prototypes = num_prototypes
        self.prototype_builder = SemanticPrototypeBuilder(feature_dim, num_prototypes)
        self.reference_builder = SemanticReferenceBuilder(cd_feat_dim, feature_dim)

        # ============================================================
        # Learnable scale of the change prior (B_sp = alpha * Broadcast(W_patch))
        #   alpha acts on logits before softmax, only lifting change patches,
        #   K / V stay untouched so the SAR scattering representation is kept.
        # ============================================================
        self.bias_scale = nn.Parameter(torch.tensor(1.0))

        self.init_weights()  # initialize some layers with the uniform distribution

    def init_weights(self):
        """
        Initializes some parameters with values from the uniform distribution, for easier convergence
        """
        self.vocab_embedding.weight.data.uniform_(-0.1, 0.1)

        self.wdc.bias.data.fill_(0)
        self.wdc.weight.data.uniform_(-0.1, 0.1)

    # ------------------------------------------------------------------
    # Interface: CC hidden states H_cc
    # ------------------------------------------------------------------
    def _build_memory(self, x1, x2):
        """Turn the paired CC features into the transformer memory."""
        x = torch.cat([x1, x2], dim=1)
        x = self.LN(self.Conv1(x))
        batch, channel = x.size(0), x.size(1)
        # (batch, feature_dim, hw) -> (hw, batch, feature_dim)
        return x.view(batch, channel, -1).permute(2, 0, 1)

    # ------------------------------------------------------------------
    # Interface: change token prefix prompt + cross-attention spatial bias
    # ------------------------------------------------------------------
    @staticmethod
    def _prefix_causal_mask(n_prefix, n_text, device):
        """Attention mask [L, L] for the prefix + text sequence (L = n_prefix + n_text).

        - prefix tokens see each other (they are one hint set, not a sequence)
        - text tokens see all prefixes and are causal among themselves
        n_prefix=0 falls back to the standard causal mask.
        """
        L = n_prefix + n_text
        idx = torch.arange(L, device=device)
        # idx[None, :] is key position j, idx[:, None] is query position i
        allowed = (idx[None, :] <= idx[:, None]) | (idx[None, :] < n_prefix)
        mask = torch.zeros(L, L, device=device)
        mask.masked_fill_(~allowed, float('-inf'))
        return mask

    def _build_memory_bias(self, weight, mem_size, n_prefix, n_text):
        """Resize the change probability map W to the patch grid and expand it to B_sp.
        """
        w_patch = F.adaptive_avg_pool2d(weight, mem_size).flatten(1)     # [B, S]
        # W_patch is in [0,1] and alpha is clamped to +-10, so B_sp stays in [-10, 10]:
        # no all -inf attention and no locked attention from a drifting alpha
        with torch.no_grad():
            self.bias_scale.data.clamp_(-10.0, 10.0)
        B, S = w_patch.shape
        L = n_prefix + n_text
        bias = self.bias_scale * w_patch                                 # [B, S]  B_sp
        # all query positions share one spatial bias -> [B*num_heads, L, S]
        bias = bias[:, None, None, :].expand(B, self.n_head, L, S)
        return bias.reshape(B * self.n_head, L, S)

    def _prepare_change_tokens(self, cd_feat, seg_logits, mem_size, n_text):
        """Generate change tokens plus the matching prefix mask and cross-attention bias.

        """
        if cd_feat is None or seg_logits is None:
            return None, None, 0, None
        tokens, weight = self.change_token_gen(cd_feat, seg_logits)      # [B,N,D], [B,1,h,w]
        n_prefix = tokens.size(1)
        prefix = tokens.transpose(0, 1).contiguous()                     # [N,B,D]
        mem_bias = self._build_memory_bias(weight, mem_size, n_prefix, n_text)
        return prefix, mem_bias, n_prefix, weight

    def encode_caption(self, x1, x2, tokens, cd_feat=None, seg_logits=None):
        """Return the decoder hidden states H_cc for a given token sequence.

        Reused after sampling so training and inference see the same H_cc.
        """
        memory = self._build_memory(x1, x2)
        # sampled sequences are <START> + max_lengths, crop to the positional capacity
        if tokens.size(1) > self.max_lengths:
            tokens = tokens[:, :self.max_lengths]
        length = tokens.size(1)
        device = tokens.device

        word_emb = self.vocab_embedding(tokens).transpose(1, 0)
        word_emb = self.position_encoding(word_emb)

        prefix, mem_bias, n_prefix, _ = self._prepare_change_tokens(
            cd_feat, seg_logits, x1.shape[-2:], length)

        if n_prefix > 0:
            tgt = torch.cat([prefix, word_emb], dim=0)
            tgt_pad_mask = torch.cat([
                torch.zeros(tokens.size(0), n_prefix,
                            dtype=torch.bool, device=device),
                tokens == self.word_vocab['<NULL>']], dim=1)
        else:
            tgt = word_emb
            tgt_pad_mask = tokens == self.word_vocab['<NULL>']

        mask = self._prefix_causal_mask(n_prefix, length, device)
        pred = self.transformer(
            tgt, memory, tgt_mask=mask, tgt_key_padding_mask=tgt_pad_mask,
            memory_mask=mem_bias
        )
        if n_prefix > 0:
            pred = pred[n_prefix:]
        hidden = pred.transpose(0, 1).contiguous()  # [B, T, D]

        valid = tokens != self.word_vocab['<NULL>']
        for special in ('<START>', '<END>'):
            if special in self.word_vocab:
                valid = valid & (tokens != self.word_vocab[special])
        if '<END>' in self.word_vocab:
            # positions after <END> do not join the semantic aggregation
            is_end = tokens == self.word_vocab['<END>']
            valid = valid & (is_end.cumsum(dim=1) == 0)
        return hidden, valid

    # ------------------------------------------------------------------
    # Interface: semantic prototypes / semantic reference
    # ------------------------------------------------------------------
    def caption_valid_mask(self, tokens):
        """Return [B, T] bool, True for tokens used in semantic aggregation.

        Same rule as encode_caption, so training and inference stay consistent.
        """
        valid = tokens != self.word_vocab['<NULL>']
        for special in ('<START>', '<END>'):
            if special in self.word_vocab:
                valid = valid & (tokens != self.word_vocab[special])
        if '<END>' in self.word_vocab:
            is_end = tokens == self.word_vocab['<END>']
            valid = valid & (is_end.cumsum(dim=1) == 0)
        return valid

    def build_semantics(self, caption_hidden, caption_mask, cd_feat):
        """CC hidden states -> semantic prototypes -> full-image semantic reference map.

        Args:
            caption_hidden: [B, T, d] CC decoder hidden states H_cc
            caption_mask:   [B, T] bool valid token mask
            cd_feat:        [B, cd_dim, H, W] CD pixel feature F

        Returns:
            reference_map: [B, cd_dim, H, W] semantic reference R
        """
        prototypes, _ = self.prototype_builder(caption_hidden, caption_mask)
        return self.reference_builder(cd_feat, prototypes)

    def forward(self, x1, x2, encoded_captions, caption_lengths,
                cd_feat=None, seg_logits=None):
        """
        :param x1, x2: encoded images, a tensor of dimension (batch_size, channel, enc_image_size, enc_image_size)
        :param encoded_captions: a tensor of dimension (batch_size, max_caption_length)
        :param caption_lengths: a tensor of dimension (batch_size)
        :param cd_feat:    [B, cd_dim, h, w] CD pixel feature F, enables the change token prefix
        :param seg_logits: [B, 2, H, W]      change logits M, enables the change token prefix

        :return:
            pred_sorted:            [B, T, vocab_size]
            encoded_captions_sorted:[B, T]
            decode_lengths:         list
            sort_ind:               [B]
            caption_hidden:         [B, T, feature_dim] CC hidden states H_cc
                                    (original batch order, aligned with CD features)
        """
        x = self._build_memory(x1, x2)

        word_length = encoded_captions.size(1)
        text_pad_mask = (encoded_captions == self.word_vocab['<NULL>']) | \
                        (encoded_captions == self.word_vocab['<END>'])

        word_emb = self.vocab_embedding(encoded_captions)  # (batch, length, feature_dim)
        word_emb = word_emb.transpose(1, 0)  # (length, batch, feature_dim)

        # positional encoding applies to the text segment only
        word_emb = self.position_encoding(word_emb)  # (length, batch, feature_dim)

        # ------------------------------------------------------------
        # change token prefix prompt + cross-attention spatial bias
        # ------------------------------------------------------------
        prefix, mem_bias, n_prefix, _ = self._prepare_change_tokens(
            cd_feat, seg_logits, x1.shape[-2:], word_length)

        if n_prefix > 0:
            tgt = torch.cat([prefix, word_emb], dim=0)                # [N+T, B, D]
            tgt_pad_mask = torch.cat([
                torch.zeros(encoded_captions.size(0), n_prefix,
                            dtype=text_pad_mask.dtype, device=x.device),
                text_pad_mask], dim=1)                                # [B, N+T]
        else:
            tgt = word_emb
            tgt_pad_mask = text_pad_mask

        mask = self._prefix_causal_mask(n_prefix, word_length, x.device)

        pred = self.transformer(tgt, x, tgt_mask=mask,
                                tgt_key_padding_mask=tgt_pad_mask,
                                memory_mask=mem_bias)                 # [N+T, B, D]

        # drop the prefix, keep the text segment
        if n_prefix > 0:
            pred = pred[n_prefix:]

        # language hidden states in original batch order, aligned with CD features
        caption_hidden = pred.transpose(0, 1).contiguous()
        # [B, T, D]

        # caption token logits
        pred = self.wdc(self.dropout(pred))
        # [T, B, vocab_size]

        pred = pred.permute(1, 0, 2)
        # [B, T, vocab_size]

        # keep the original caption loss sorting
        caption_lengths_sorted, sort_ind = caption_lengths.sort(
            dim=0, descending=True
        )

        encoded_captions_sorted = encoded_captions[sort_ind]
        pred_sorted = pred[sort_ind]

        decode_lengths = (caption_lengths_sorted - 1).tolist()

        return pred_sorted, encoded_captions_sorted, decode_lengths, sort_ind, caption_hidden

    def sample(self, x1, x2, k=1, return_hidden=False, cd_feat=None, seg_logits=None):
        """
        :param x1, x2: encoded images, a tensor of dimension (batch_size, channel, enc_image_size, enc_image_size)
        :param return_hidden: if True, also return H_cc and the valid token mask
        :param cd_feat / seg_logits: when given, the change token prefix is enabled

        :return:
            return_hidden=False -> seqs
            return_hidden=True  -> (seqs, caption_hidden, caption_mask)
        """
        x = self._build_memory(x1, x2)
        batch = x1.size(0)
        device = x1.device

        # change token prefix prompt
        prefix, mem_bias, n_prefix, _ = self._prepare_change_tokens(
            cd_feat, seg_logits, x1.shape[-2:], self.max_lengths)

        tgt = torch.zeros(batch, self.max_lengths, dtype=torch.int64, device=device)

        mask = self._prefix_causal_mask(n_prefix, self.max_lengths, device)
        prefix_pad = torch.zeros(batch, n_prefix, dtype=torch.bool, device=device)
        tgt[:, 0] = torch.full((batch,), self.word_vocab['<START>'], dtype=torch.int64, device=device)
        seqs = torch.full((batch, 1), self.word_vocab['<START>'], dtype=torch.int64, device=device)
        for step in range(self.max_lengths):
            text_pad_mask = (tgt == self.word_vocab['<NULL>'])
            tgt_pad_mask = torch.cat([prefix_pad, text_pad_mask], dim=1) if n_prefix > 0 else text_pad_mask
            word_emb = self.vocab_embedding(tgt)
            word_emb = word_emb.transpose(1, 0)  # (length, batch, feature_dim)

            word_emb = self.position_encoding(word_emb)
            tgt_emb = torch.cat([prefix, word_emb], dim=0) if n_prefix > 0 else word_emb
            pred = self.transformer(tgt_emb, x, tgt_mask=mask,
                                    tgt_key_padding_mask=tgt_pad_mask,
                                    memory_mask=mem_bias)

            pred = self.wdc(self.dropout(pred))  # (length, batch, vocab_size)
            scores = pred.permute(1, 0, 2)  # (batch, length, vocab_size)
            scores = scores[:, n_prefix + step, :].squeeze(1)  # [batch, vocab_size]
            predicted_id = torch.argmax(scores, dim=-1)
            seqs = torch.cat([seqs, predicted_id.unsqueeze(1)], dim=-1)
            if bool((predicted_id == self.word_vocab['<END>']).all()):
                break
            if step < (self.max_lengths - 1):  # except <END> node
                tgt[:, step + 1] = predicted_id

        seqs = seqs.squeeze(0)
        seqs = seqs.tolist()

        if return_hidden:
            # re-encode the generated sequence to get the training-consistent H_cc
            tokens = torch.tensor(seqs, dtype=torch.int64, device=device).view(1, -1)
            caption_hidden, caption_mask = self.encode_caption(
                x1, x2, tokens, cd_feat=cd_feat, seg_logits=seg_logits)
            return seqs, caption_hidden, caption_mask
        return seqs

    def sample_beam(self, x1, x2, k=1, cd_feat=None, seg_logits=None):
        """
        :param x1, x2: encoded images, a tensor of dimension (batch_size, channel, enc_image_size, enc_image_size)
        :param max_lengths: maximum length of the generated captions
        :param k: beam_size
        :param cd_feat / seg_logits: when given, the change token prefix is enabled
        """

        memory = self._build_memory(x1, x2)  # [hw, batch, feature_dim]
        batch, channel, h, w = x1.shape
        device = x1.device
        assert batch == 1, "batch size must be 1"
        # [hw, batch, C] -> [hw, batch*k, C]
        x = memory.expand(-1, k, -1).contiguous()

        # change token prefix (batch=1, expanded over the beam dim)
        prefix, mem_bias, n_prefix, _ = self._prepare_change_tokens(
            cd_feat, seg_logits, (h, w), self.max_lengths)
        if n_prefix > 0:
            prefix = prefix.expand(-1, k, -1).contiguous()       # [N, k, D]
            Lb, Sb = mem_bias.size(1), mem_bias.size(2)
            mem_bias = mem_bias.view(1, self.n_head, Lb, Sb) \
                               .expand(k, -1, -1, -1) \
                               .reshape(k * self.n_head, Lb, Sb)
        else:
            Lb = Sb = 0

        tgt = torch.zeros(k * batch, self.max_lengths, dtype=torch.int64,
                          device=device)  # (batch_size*k, self.max_lengths)

        mask = self._prefix_causal_mask(n_prefix, self.max_lengths, device)
        tgt[:, 0] = torch.full((batch * k,), self.word_vocab['<START>'], dtype=torch.int64,
                               device=device)  # (batch_size*k, 1)
        seqs = torch.full((batch * k, 1), self.word_vocab['<START>'], dtype=torch.int64, device=device)
        top_k_scores = torch.zeros(k * batch, 1, device=device)
        complete_seqs = []
        complete_seqs_scores = []
        for step in range(self.max_lengths):
            word_emb = self.vocab_embedding(tgt)
            word_emb = word_emb.transpose(1, 0)
            word_emb = self.position_encoding(word_emb)
            tgt_emb = torch.cat([prefix, word_emb], dim=0) if n_prefix > 0 else word_emb
            pred = self.transformer(tgt_emb, x, tgt_mask=mask, memory_mask=mem_bias)
            pred = self.wdc(self.dropout(pred))  # (length, batch, vocab_size)
            scores = pred.permute(1, 0, 2)  # (batch, length, vocab_size)
            scores = scores[:, n_prefix + step, :].squeeze(1)  # [batch, vocab_size]
            scores = F.log_softmax(scores, dim=1)
            scores = top_k_scores.expand_as(scores) + scores
            if step == 0:
                top_k_scores, top_k_words = scores[0].topk(k, 0, True, True)
            else:
                top_k_scores, top_k_words = scores.view(-1).topk(k, 0, True, True)  # (s)

            # Convert unrolled indices to actual indices of scores
            # prev_word_inds = top_k_words // vocab_size  # (s)
            prev_word_inds = torch.div(top_k_words, self.vocab_size, rounding_mode='floor')
            next_word_inds = top_k_words % self.vocab_size  # (s)
            # Add new words to sequences
            seqs = torch.cat([seqs[prev_word_inds], next_word_inds.unsqueeze(1)], dim=1)
            # Which sequences are incomplete (didn't reach <end>)?
            incomplete_inds = [ind for ind, next_word in enumerate(next_word_inds) if
                               next_word != self.word_vocab['<END>']]
            complete_inds = list(set(range(len(next_word_inds))) - set(incomplete_inds))
            if len(complete_inds) > 0:
                complete_seqs.extend(seqs[complete_inds].tolist())
                complete_seqs_scores.extend(top_k_scores[complete_inds])
            k -= len(complete_inds)  # reduce beam length accordingly
            if k == 0:
                break
            seqs = seqs[incomplete_inds]
            x = x[:, prev_word_inds[incomplete_inds]]
            top_k_scores = top_k_scores[incomplete_inds].unsqueeze(1)
            tgt = tgt[incomplete_inds]
            if n_prefix > 0:
                # beam shrinks over time, prefix and bias must be cropped alike
                prefix = prefix[:, incomplete_inds]
                mem_bias = mem_bias.view(-1, self.n_head, Lb, Sb)[incomplete_inds] \
                                   .reshape(-1, Lb, Sb)
            if step < self.max_lengths - 1:
                tgt[:, :step + 2] = seqs

        if complete_seqs == []:
            complete_seqs.extend(seqs[incomplete_inds].tolist())
            complete_seqs_scores.extend(top_k_scores[incomplete_inds])
        i = complete_seqs_scores.index(max(complete_seqs_scores))
        seq = complete_seqs[i]
        return seq

    def fine_tune(self, fine_tune=True):
        for p in self.parameters():
            p.requires_grad = fine_tune
