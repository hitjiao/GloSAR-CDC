import torch
from torch import nn
import torchvision.models as models

from model.DABAM import DABAM
from model.segformer import Segformer_baseline
from .BSSI import SemanticGateFusion


class Encoder(nn.Module):
    def __init__(self, network):
        super(Encoder, self).__init__()
        self.network = network
        if self.network=='alexnet': #256,7,7
            cnn = models.alexnet(pretrained=True)
            modules = list(cnn.children())[:-2]
        elif self.network=='resnet50': #2048,1/32H,1/32W
            cnn = models.resnet50(pretrained=True)  
            modules = list(cnn.children())[:-2]
        elif self.network=='resnet101':  #2048,1/32H,1/32W
            cnn = models.resnet101(pretrained=True)
            modules = list(cnn.children())[:-2]
        elif 'segformer' in self.network:
            self.cnn = Segformer_baseline(backbone=self.network.split('-')[-1])
        if 'segformer' not in self.network:
           self.cnn = nn.Sequential(*modules)
        self.fine_tune()

    def forward(self, imageA, imageB):
        if 'segformer' not in self.network:
            feat1 = imageA
            feat2 = imageB
            feat1_list = []
            feat2_list = []
            cnn_list = list(self.cnn.children())
            for module in cnn_list:
                feat1 = module(feat1)
                feat2 = module(feat2)
                feat1_list.append(feat1)
                feat2_list.append(feat2)
            feat1_list = feat1_list[-4:]
            feat2_list = feat2_list[-4:]
        else:
            feat1_list, feat1 = self.cnn.segformer.stage_123(imageA)
            feat2_list, feat2 = self.cnn.segformer.stage_123(imageB)
            feat1_CD = self.cnn.segformer.stage_4(feat1)
            feat2_CD = self.cnn.segformer.stage_4(feat2)
            feat1_list.append(feat1_CD)
            feat2_list.append(feat2_CD)

        return feat1_list, feat2_list

    def fine_tune(self, fine_tune=True):
        if 'segformer' in self.network:
            for p in self.cnn.parameters():
                p.requires_grad = fine_tune

        else:
            for p in self.cnn.parameters():
                p.requires_grad = False
            for c in list(self.cnn.children())[:]:
                for p in c.parameters():
                    p.requires_grad = fine_tune

class AttentiveEncoder(nn.Module):
    def __init__(self, train_stage, n_layers, feature_size, heads,
                 dims=[64, 128, 320, 512], num_classes=2):
        super(AttentiveEncoder, self).__init__()
        h_feat, w_feat, channels = feature_size
        self.train_stage = train_stage
        self.num_classes = num_classes
        self.dims = dims
        # ============================================================
        #                    CC / Captioning branch
        # ============================================================
        self.h_embedding = nn.Embedding(h_feat, channels // 2)
        self.w_embedding = nn.Embedding(w_feat, channels // 2)
        # ------------------------------------------------------------
        # CC Transformer
        # ------------------------------------------------------------
        self.Transformer_CC = DABAM(
            dim=channels,
            n_layers=n_layers,
            feature_size=feature_size,
            num_heads=heads,
            reduction=4,
        )

        # ============================================================
        #                    CD / Detection branch
        # ============================================================
        self.h_embedding_CD = nn.Embedding(h_feat, channels // 2)
        self.w_embedding_CD = nn.Embedding(w_feat, channels // 2)
        # ------------------------------------------------------------
        # CD Transformer
        # ------------------------------------------------------------
        self.Transformer_CD = DABAM(
            dim=dims[-1],
            n_layers=n_layers,
            feature_size=(h_feat, w_feat, dims[-1]),
            num_heads=heads,
            reduction=4,
        )
        # ------------------------------------------------------------
        # Difference feature
        # ------------------------------------------------------------
        self.conv_dif = nn.ModuleList([
            nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1), nn.BatchNorm2d(dim))
            for dim in dims
        ])
        # ------------------------------------------------------------
        # Feature fusion
        # ------------------------------------------------------------
        self.conv_fuse = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(3 * dim, 2 * dim, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(2 * dim),
                nn.ReLU(),
                nn.Conv2d(2 * dim, 2 * dim, kernel_size=1)
            )
            for dim in dims
        ])
        # ------------------------------------------------------------
        # Cosine similarity
        # ------------------------------------------------------------
        self.cos = nn.CosineSimilarity(dim=1)
        # ------------------------------------------------------------
        # Multi-scale decoder
        # ------------------------------------------------------------
        self.to_fused = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(2 * dim, 2 * dim, kernel_size=1),
                nn.BatchNorm2d(2 * dim),
                nn.ReLU(),
                nn.ConvTranspose2d(2 * dim, 2 * dims[max(i - 1, 0)], kernel_size=4, stride=2, padding=1)
            )
            for i, dim in enumerate(dims)
        ])
        # ------------------------------------------------------------
        # Segmentation head
        # ------------------------------------------------------------
        self.cd_feature_dim = dims[0] * 2
        self.cd_head_upsample = 2
        self.to_seg = nn.Sequential(
            nn.ConvTranspose2d(dims[0] * 2, dims[0], kernel_size=4, stride=2, padding=1),
            nn.Conv2d(dims[0], num_classes, kernel_size=1)
        )
        # ============================================================
        # CC -> CD main path: gated semantic fusion
        # ============================================================
        self.semantic_fusion = SemanticGateFusion(self.cd_feature_dim)
        # ============================================================
        #                  Module groups for fine-tuning
        # ============================================================
        self.cap_modules_list = [
            self.h_embedding,
            self.w_embedding,
            self.Transformer_CC
        ]
        self.CD_modules_list = [
            self.h_embedding_CD,
            self.w_embedding_CD,
            self.Transformer_CD,
            self.conv_dif,
            self.conv_fuse,
            self.to_fused,
            self.semantic_fusion,
            self.to_seg
        ]
        self._reset_parameters()

    def _reset_parameters(self):
        """
        Initialize parameters in the encoder.
        """
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def add_pos_embedding(self, x):
        batch, c, h, w = x.shape

        pos_h = torch.arange(h, device=x.device)
        pos_w = torch.arange(w, device=x.device)

        embed_h = self.h_embedding(pos_h)
        embed_w = self.w_embedding(pos_w)

        pos_embedding = torch.cat(
            [
                embed_h.unsqueeze(1).expand(h, w, -1),
                embed_w.unsqueeze(0).expand(h, w, -1)
            ],
            dim=-1
        )

        pos_embedding = pos_embedding.permute(2, 0, 1).unsqueeze(0)

        return x + pos_embedding

    def add_pos_embedding_CD(self, x):
        batch, c, h, w = x.shape

        pos_h = torch.arange(h, device=x.device)
        pos_w = torch.arange(w, device=x.device)

        embed_h = self.h_embedding_CD(pos_h)
        embed_w = self.w_embedding_CD(pos_w)

        pos_embedding = torch.cat(
            [
                embed_w.unsqueeze(0).expand(h, w, -1),
                embed_h.unsqueeze(1).expand(h, w, -1)
            ],
            dim=-1
        )

        pos_embedding = pos_embedding.permute(2, 0, 1).unsqueeze(0)

        return x + pos_embedding

    def prepare_caption(self, img1, img2, CD_feat_list=None):
        batch, c, h, w = img1.shape

        feat_before = img1.reshape(batch, c, -1).transpose(-1, 1)
        feat_after = img2.reshape(batch, c, -1).transpose(-1, 1)

        feat_sa1, feat_sa2 = self.Transformer_CC(feat_before, feat_after)

        img1_enh = feat_sa1.transpose(-1, 1).reshape(batch, c, h, w)
        img2_enh = feat_sa2.transpose(-1, 1).reshape(batch, c, h, w)
        feat_list = [img1_enh, img2_enh]
        return img1_enh, img2_enh, feat_list

    def change_detection(self, img1_list, img2_list, CC_feat_list=None):
        feat_num = len(img1_list)

        assert feat_num == len(self.dims), "number of input scales does not match dims"

        img_fus_list = []
        for k in range(feat_num):
            dif = (self.conv_dif[k](img2_list[k] - img1_list[k]) +
                   self.cos(img1_list[k], img2_list[k]).unsqueeze(1))

            fus = torch.cat([img1_list[k], dif, img2_list[k]], dim=1)
            fus = self.conv_fuse[k](fus)
            img_fus_list.append(fus)

        up = self.to_fused[-1](img_fus_list[-1])
        for i in range(feat_num - 2, -1, -1):
            up = img_fus_list[i] + up
            up = self.to_fused[i](up)

        cd_feature = up
        seg = self.to_seg(cd_feature)

        return seg, cd_feature

    def fuse_and_predict(self, cd_feature, semantic_ref):
        """CC -> CD main path: fuse the semantic reference, then re-predict the mask.
        """
        fused_feat, gate = self.semantic_fusion(cd_feature, semantic_ref)
        seg = self.to_seg(fused_feat)
        return seg, fused_feat, gate

    def CC_neck_s0(self, feat_1_last, feat_2_last):
        feat_1_last = self.add_pos_embedding(feat_1_last)
        feat_2_last = self.add_pos_embedding(feat_2_last)
        feat = [feat_1_last, feat_2_last]
        return feat_1_last, feat_2_last, feat

    def CD_neck_s0(self, img1_list, img2_list):
        feat_1_last = self.add_pos_embedding_CD(img1_list[-1])
        feat_2_last = self.add_pos_embedding_CD(img2_list[-1])
        b, c, h, w = feat_1_last.size()

        feat_before = feat_1_last.reshape(b, c, -1).transpose(-1, 1)
        feat_after = feat_2_last.reshape(b, c, -1).transpose(-1, 1)

        feat_1_enh, feat_2_enh = self.Transformer_CD(feat_before, feat_after)

        feat_1_last = feat_1_enh.transpose(-1, 1).reshape(b, c, h, w)
        feat_2_last = feat_2_enh.transpose(-1, 1).reshape(b, c, h, w)

        img1_list[-1] = feat_1_last
        img2_list[-1] = feat_2_last
        feat = [img1_list[-1], img2_list[-1]]
        return img1_list, img2_list, feat

    def forward(self, img1_list, img2_list):
        # ============================================================
        # 1. Backbone features
        # ============================================================
        CD_img1_list = img1_list[:4]
        CD_img2_list = img2_list[:4]
        # CC uses the deepest feature
        CC_img1_feat = img1_list[-1]
        CC_img2_feat = img2_list[-1]
        # ============================================================
        # 2. neck
        # ============================================================
        CD_img1_list, CD_img2_list, _ = self.CD_neck_s0(CD_img1_list, CD_img2_list)
        CC_img1_feat, CC_img2_feat, _ = self.CC_neck_s0(CC_img1_feat, CC_img2_feat)
        # ============================================================
        # 3. Captioning branch
        # ============================================================
        img1_cap, img2_cap, CC_feat_list = self.prepare_caption(
            CC_img1_feat,
            CC_img2_feat,
            None
        )
        # ============================================================
        # 4. Change detection branch
        # ============================================================
        seg, cd_feature = self.change_detection(
            CD_img1_list,
            CD_img2_list,
            None
        )
        # ============================================================
        # 5. Output
        # ============================================================
        return img1_cap, img2_cap, seg, cd_feature

    def fine_tune(self, goal, fine_tune=True):
        """
        Control which branch is trainable.
        """
        assert goal in [0, 1]

        # ============================================================
        # 1. Freeze EVERYTHING first
        # ============================================================
        for p in self.parameters():
            p.requires_grad = False

        # ============================================================
        # 2. CC fine-tuning
        # ============================================================
        if goal == 1:
            for m in self.cap_modules_list:
                m.train()
                for p in m.parameters():
                    p.requires_grad = True
            for m in self.CD_modules_list:
                m.eval()

        # ============================================================
        # 3. CD fine-tuning
        # ============================================================
        elif goal == 0:
            for m in self.CD_modules_list:
                m.train()
                for p in m.parameters():
                    p.requires_grad = True
            for m in self.cap_modules_list:
                m.eval()

        # ============================================================
        # 4. Global freeze override
        # ============================================================
        if not fine_tune:
            for p in self.parameters():
                p.requires_grad = False
            self.eval()
