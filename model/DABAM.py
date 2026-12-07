import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class FeatModulator(nn.Module):
    """
    Frequency-Domain Change Enhancement
    Based on the latest paper formulation.
    """

    def __init__(self, dim, reduction=4, feat_h=7, feat_w=7):
        super().__init__()

        self.dim = dim
        self.feat_h = feat_h
        self.feat_w = feat_w

        hidden_dim = dim // reduction

        # Differential gating
        self.gate_net = nn.Sequential(
            nn.Linear(dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, dim),
            nn.Sigmoid()
        )

        self.out_norm = nn.LayerNorm(dim)

        # Frequency attention:
        # Input: concat([S_t, S_rel]) -> 2*dim channels
        self.freq_attention = nn.Sequential(
            nn.Conv2d(
                dim * 2,
                dim,
                kernel_size=3,
                padding=1,
                groups=dim
            ),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.Sigmoid()
        )

        self.freq_eps = 1e-5

        # Orthonormal DCT-II matrices
        self.register_buffer(
            "dct_mat_h",
            self._dct_matrix(feat_h)
        )

        self.register_buffer(
            "dct_mat_w",
            self._dct_matrix(feat_w)
        )

    def _dct_matrix(self, N):
        """
        Construct an orthonormal DCT-II transformation matrix.
        """
        n = torch.arange(N, dtype=torch.float32)
        k = torch.arange(N, dtype=torch.float32).unsqueeze(1)

        mat = torch.cos(math.pi / N * (n + 0.5) * k)
        mat[0] = mat[0] / math.sqrt(N)
        if N > 1:
            mat[1:] = mat[1:] * math.sqrt(2.0 / N)

        return mat

    def _dct2d(self, x):
        """
        2D orthonormal DCT-II.

        x: [B, C, H, W]
        """
        x = torch.einsum('uh,bchw->bcuw',self.dct_mat_h,x)

        x = torch.einsum('vw,bcuw->bcuv',self.dct_mat_w,x)

        return x

    def _idct2d(self, x):
        """
        Inverse 2D DCT.
        """
        x = torch.einsum('hu,bcuw->bchw',self.dct_mat_h.transpose(0, 1), x)

        x = torch.einsum('wv,bchv->bchw',self.dct_mat_w.transpose(0, 1), x)

        return x

    def _freq_dual_enhance(self, x1_2d, x2_2d):

        # 1. DCT transformation
        S1 = self._dct2d(x1_2d)
        S2 = self._dct2d(x2_2d)

        # 2. Normalized relative frequency change
        S_rel = (
            torch.abs(S1 - S2) /
            (torch.abs(S1) + torch.abs(S2) + self.freq_eps))

        # 3. Time-specific frequency attention
        # [S1; S_rel] and [S2; S_rel]
        freq_input_1 = torch.cat(
            [S1, S_rel],
            dim=1)

        freq_input_2 = torch.cat(
            [S2, S_rel],
            dim=1)

        Omega1 = self.freq_attention(freq_input_1)
        Omega2 = self.freq_attention(freq_input_2)

        # 4. Weight relative frequency changes
        weighted_freq_1 = Omega1 * S_rel
        weighted_freq_2 = Omega2 * S_rel

        # 5. Inverse DCT
        A1 = self._idct2d(weighted_freq_1)
        A2 = self._idct2d(weighted_freq_2)

        return A1, A2

    def forward(self, feat_before, feat_after):

        B, L, D = feat_before.shape

        assert D == self.dim
        assert L == self.feat_h * self.feat_w

        # Restore spatial feature maps
        feat_before_2d = (
            feat_before.transpose(1, 2)
            .reshape(B, D, self.feat_h, self.feat_w)
        )

        feat_after_2d = (
            feat_after.transpose(1, 2)
            .reshape(B, D, self.feat_h, self.feat_w)
        )

        # Frequency-domain change enhancement
        freq_delta_before, freq_delta_after = (
            self._freq_dual_enhance(
                feat_before_2d,
                feat_after_2d
            )
        )

        # Restore token sequences
        freq_delta_b_seq = (
            freq_delta_before.reshape(B, D, -1)
            .transpose(1, 2)
        )

        freq_delta_a_seq = (
            freq_delta_after.reshape(B, D, -1)
            .transpose(1, 2)
        )

        # Residual frequency enhancement
        base_before = feat_before + freq_delta_b_seq
        base_after = feat_after + freq_delta_a_seq

        base_before = self.out_norm(base_before)
        base_after = self.out_norm(base_after)

        # Differential feature extraction
        diff = torch.abs(base_before - base_after)

        gate = self.gate_net(
            torch.cat(
                [base_before, base_after],
                dim=-1
            )
        )

        change_attn = gate * diff

        # Symmetric change enhancement
        enhanced_before = base_before + change_attn
        enhanced_after = base_after + change_attn

        return enhanced_before, enhanced_after, change_attn

class BidirectionalDiffModule(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Cross: Before -> After, added-object branch
        self.q_b = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_a = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_a = nn.Linear(dim, dim, bias=qkv_bias)

        # Cross: After -> Before, removed-object branch
        self.q_a = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_b = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_b = nn.Linear(dim, dim, bias=qkv_bias)

        self.fuse_gate_b = nn.Linear(dim * 2, dim)
        self.fuse_gate_a = nn.Linear(dim * 2, dim)
        self.proj_b = nn.Linear(dim, dim)
        self.proj_a = nn.Linear(dim, dim)

    def forward(self, feat_before, feat_after):
        B, L, D = feat_before.shape

        def reshape(x):
            return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        q_b = reshape(self.q_b(feat_before))
        k_a = reshape(self.k_a(feat_after))
        v_a = reshape(self.v_a(feat_after))

        q_a = reshape(self.q_a(feat_after))
        k_b = reshape(self.k_b(feat_before))
        v_b = reshape(self.v_b(feat_before))

        score_b2a = (q_b @ k_a.transpose(-2, -1)) * self.scale
        score_a2b = (q_a @ k_b.transpose(-2, -1)) * self.scale

        attn_b2a = F.softmax(score_b2a, dim=-1)
        attn_a2b = F.softmax(score_a2b, dim=-1)

        attn_add = attn_b2a
        attn_del = attn_a2b

        out_add = (attn_add @ v_a).transpose(1, 2).reshape(B, L, D)
        out_del = (attn_del @ v_b).transpose(1, 2).reshape(B, L, D)

        gate_b = torch.sigmoid(self.fuse_gate_b(torch.cat([feat_before, out_del], dim=-1)))
        output_b = self.proj_b(gate_b * out_del + (1 - gate_b) * feat_before)

        gate_a = torch.sigmoid(self.fuse_gate_a(torch.cat([feat_after, out_add], dim=-1)))
        output_a = self.proj_a(gate_a * out_add + (1 - gate_a) * feat_after)

        return output_b, output_a

class DABAM(nn.Module):
    """
    DABAM: Differential‑Amplifier Bidirectional Attention Module
    """
    def __init__(self, dim, n_layers, feature_size, dropout=.1, num_heads=8, reduction=4):
        super().__init__()
        self.n_layers = n_layers
        h_feat, w_feat, channels = feature_size
        self.h_feat = h_feat
        self.w_feat = w_feat
        self.channels = channels

        self.feat_modulators = nn.ModuleList([])
        self.bidiff_modules = nn.ModuleList([])
        self.norm_b_list = nn.ModuleList([])
        self.norm_a_list = nn.ModuleList([])

        for i in range(n_layers):
            self.feat_modulators.append(FeatModulator(dim, reduction, feat_h=self.h_feat, feat_w=self.w_feat))
            self.bidiff_modules.append(BidirectionalDiffModule(dim, num_heads))
            self.norm_b_list.append(nn.LayerNorm(dim))
            self.norm_a_list.append(nn.LayerNorm(dim))

        self.mlp_ad = nn.Linear(dim, dim)
        self.mlp_ac = nn.Linear(dim, dim)

    def forward(self, feat_before, feat_after):
        b, a = feat_before, feat_after
        B, L, D = a.shape
        assert L == self.h_feat * self.w_feat, (
            'DABAM expects L == h_feat*w_feat (%d*%d=%d), got L=%d.'
            % (self.h_feat, self.w_feat, self.h_feat * self.w_feat, L)
        )

        for l in range(self.n_layers):
            enhanced_b, enhanced_a, change_attn = self.feat_modulators[l](b, a)

            F_diff = enhanced_b - enhanced_a
            F_comm = (enhanced_b + enhanced_a) / 2.0

            A_d = 1.0 + torch.sigmoid(self.mlp_ad(change_attn))   # (1, 2) amplify the difference mode
            A_c = torch.sigmoid(self.mlp_ac(change_attn))          # (0, 1) suppress the common mode

            F_diff_tilde = A_d * F_diff
            F_comm_tilde = A_c * F_comm

            tilde_enhanced_b = F_comm_tilde + 0.5 * F_diff_tilde
            tilde_enhanced_a = F_comm_tilde - 0.5 * F_diff_tilde

            refined_b, refined_a = self.bidiff_modules[l](tilde_enhanced_b, tilde_enhanced_a)

            b = self.norm_b_list[l](refined_b)
            a = self.norm_a_list[l](refined_a)

        return b, a

if __name__ == "__main__":
    B = 2
    L = 49
    D = 128
    model = DABAM(dim=D, n_layers=2, feature_size=(7, 7, 128), num_heads=8)
    f_b = torch.randn(B, L, D)
    f_a = torch.randn(B, L, D)
    out_b, out_a = model(f_b, f_a)
    print(f"out_b shape: {out_b.shape}")
    print(f"out_a shape: {out_a.shape}")
