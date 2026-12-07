import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "SemanticPrototypeBuilder",
    "SemanticReferenceBuilder",
    "SemanticGateFusion",
    "ChangeTokenGenerator",
]

# ---------------------------------------------------------------------------
# Semantic prototype builder
# ---------------------------------------------------------------------------
class SemanticPrototypeBuilder(nn.Module):
    """Extract K semantic prototypes from caption hidden states H_cc.

    K learnable queries attend over the caption tokens, so different prototypes
    can describe different semantic factors of the change description.
    """

    def __init__(self, cc_dim, num_prototypes):
        super(SemanticPrototypeBuilder, self).__init__()
        self.cc_dim = cc_dim
        self.num_prototypes = num_prototypes
        # Q_s in R^{K x d}
        self.semantic_queries = nn.Parameter(torch.randn(num_prototypes, cc_dim))
        # learnable temperature: logits are scaled by exp(logit_scale)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(2.0)))

    def forward(self, caption_hidden, caption_mask=None):
        """
        Args:
            caption_hidden: [B, T, d] caption decoder hidden states H_cc
            caption_mask:   [B, T] bool, True for valid tokens
        Returns:
            prototypes: [B, K, d]
            attention:  [B, K, T]
        """
        # A_s = Softmax(Q_s H_cc^T / sqrt(d))
        scores = torch.matmul(
            self.semantic_queries, caption_hidden.transpose(1, 2)
        ) / math.sqrt(self.cc_dim)

        # Scale calibration: normalise rows by their std so softmax stays
        with torch.no_grad():
            self.logit_scale.data.clamp_(max=math.log(50.0), min=math.log(0.1))
            row_std = scores.detach().std(dim=-1, keepdim=True).mean()
            row_std = row_std.clamp_min(1e-3)
        scale = self.logit_scale.exp().clamp(0.1, 50.0)
        scores = (scores / row_std).clamp(-30.0, 30.0) * scale

        if caption_mask is not None:
            valid = caption_mask.bool().unsqueeze(1)          # [B, 1, T]
            scores = scores.masked_fill(~valid, -1e9)
            # fully masked row -> uniform attention instead of all -inf
            all_masked = (~valid).all(dim=-1, keepdim=True)
            scores = torch.where(all_masked, torch.zeros_like(scores), scores)

        attention = torch.softmax(scores, dim=-1)             # [B, K, T]
        prototypes = torch.matmul(attention, caption_hidden)  # [B, K, d]
        return prototypes, attention

# ---------------------------------------------------------------------------
# Pixel-level semantic reference
# ---------------------------------------------------------------------------
class SemanticReferenceBuilder(nn.Module):
    """Match CD pixel features with semantic prototypes to build a semantic reference.
    Three projections:
        match_proj     : cd_dim -> match_dim, used only for match weights (chunked rows)
        match_sem_proj : cc_dim -> match_dim, prototypes projected into match space
        ref_proj       : cc_dim -> cd_dim,  W_r, maps the reference back to CD channels

    The low-dim match space only carries the weights; the reference itself is
    built from the projected prototypes in CD channels.
    """

    def __init__(self, cd_dim, cc_dim, chunk_rows=16):
        super(SemanticReferenceBuilder, self).__init__()
        self.cd_dim = cd_dim
        self.cc_dim = cc_dim
        # match space follows the CD channel width by default
        self.match_dim = int(cd_dim)
        self.chunk_rows = int(chunk_rows)

        # 1x1 conv = channel-wise linear projection, works on maps and sequences
        self.match_proj = nn.Conv2d(cd_dim, self.match_dim, kernel_size=1, bias=False)
        self.match_sem_proj = nn.Linear(cc_dim, self.match_dim, bias=False)
        self.ref_proj = nn.Linear(cc_dim, cd_dim, bias=False)
        self.scale = self.match_dim ** -0.5

    def forward(self, cd_feat, prototypes, chunk_rows=None):
        """Build the full-image semantic reference map R (used by gated fusion).
        Rows are processed in chunks, so peak memory stays close to one chunk
        of match_dim feature map.
        """
        B, _, H, W = cd_feat.shape
        chunk_rows = int(chunk_rows) if chunk_rows else self.chunk_rows
        chunk_rows = max(chunk_rows, 1)

        z_match = self.match_sem_proj(prototypes)      # [B, K, md]
        z_cd = self.ref_proj(prototypes)               # [B, K, cd]

        ref_chunks = []
        for h0 in range(0, H, chunk_rows):
            h1 = min(h0 + chunk_rows, H)
            f = self.match_proj(cd_feat[:, :, h0:h1, :])          # [B, md, c, W]
            f = f.flatten(2).transpose(1, 2)                      # [B, c*W, md]
            scores = torch.einsum('bmc,bkc->bmk', f, z_match) * self.scale
            a = torch.softmax(scores, dim=-1)                     # [B, c*W, K]
            ref_chunks.append(torch.einsum('bmk,bkc->bmc', a, z_cd))

        ref = torch.cat(ref_chunks, dim=1)                        # [B, N, cd]
        ref = ref.transpose(1, 2).reshape(B, self.cd_dim, H, W).contiguous()
        return ref

# ---------------------------------------------------------------------------
# Gated semantic fusion (CC -> CD main path)
# ---------------------------------------------------------------------------
class SemanticGateFusion(nn.Module):
    """
    Fuse the semantic reference R into the CD feature F before mask prediction.
    """

    def __init__(self, cd_dim, gate_bias=-2.0):
        super(SemanticGateFusion, self).__init__()
        self.cd_dim = cd_dim
        self.gate = nn.Conv2d(2 * cd_dim, cd_dim, kernel_size=1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, float(gate_bias))

    def forward(self, feat, semantic_ref):
        """
        Args:
            feat:         [B, cd_dim, H, W] CD feature F
            semantic_ref: [B, cd_dim, H, W] semantic reference R
        Returns:
            fused: [B, cd_dim, H, W]
            gate:  [B, cd_dim, H, W]
        """
        assert feat.shape == semantic_ref.shape, (
            'SemanticGateFusion expects matching shapes, got %s vs %s'
            % (tuple(feat.shape), tuple(semantic_ref.shape))
        )
        gate = torch.sigmoid(self.gate(torch.cat([feat, semantic_ref], dim=1)))
        fused = feat + gate * semantic_ref
        return fused, gate

# ---------------------------------------------------------------------------
# Change tokens (CD -> CC prefix guidance)
# ---------------------------------------------------------------------------
class ChangeTokenGenerator(nn.Module):
    """Build multi-scale change tokens from CD change feature F_change.
    Example: pool_scales=(1, 2) -> 1 global token + 4 region tokens = 5 tokens.
    """

    def __init__(self, feat_dim, out_dim, pool_scales=(1, 2)):
        super(ChangeTokenGenerator, self).__init__()
        self.feat_dim = feat_dim
        self.out_dim = out_dim
        self.pool_scales = tuple(int(k) for k in pool_scales)
        assert len(self.pool_scales) > 0, 'pool_scales must not be empty'
        self.num_tokens = sum(k * k for k in self.pool_scales)
        self.proj = nn.Linear(feat_dim, out_dim)
        # one learnable role embedding per token (global vs region tokens)
        self.token_embed = nn.Parameter(torch.randn(self.num_tokens, out_dim) * 0.02)

    def forward(self, cd_feat, seg_logits):
        """
        Args:
            cd_feat:    [B, C, h, w] CD pixel feature F
            seg_logits: [B, 2, H, W] change logits M
        Returns:
            tokens: [B, N, D]
            weight: [B, 1, h, w] change probability map W (aligned to F)
        """
        # 1. change probability map W
        weight = torch.softmax(seg_logits, dim=1)[:, 1:2]
        if weight.shape[-2:] != cd_feat.shape[-2:]:
            weight = F.adaptive_avg_pool2d(weight, cd_feat.shape[-2:])

        # 2. soft weighting
        f_change = cd_feat * weight

        # 3. multi-scale pooling
        feats = []
        for k in self.pool_scales:
            t = F.adaptive_avg_pool2d(f_change, (k, k))
            feats.append(t.flatten(2).transpose(1, 2))            # [B, k*k, C]
        feats = torch.cat(feats, dim=1)                            # [B, N, C]

        # 4. projection + role embedding
        tokens = self.proj(feats) + self.token_embed.unsqueeze(0)
        return tokens, weight
