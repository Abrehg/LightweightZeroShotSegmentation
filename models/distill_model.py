import torch
import torch.nn as nn
import torch.nn.functional as F
import os

EOS_ID = 49407          # CLIP's end-of-text id, which is also its padding id: a 5-word caption is 7 real tokens followed by 70 copies of it


def create_Student(text_transformer_layers=7, max_memory_length=9, num_encoder_layers=3, num_decoder_layers=8,
                   use_pad_mask=False, prior_head=False, kd_mode="l1", kd_weight=1.0, kd_temp=1.0):
    """The defaults give exactly the student of the first student probes. The new arguments are the teacher-influence changes of CHANGES.md 7zzm:
      use_pad_mask  the text transformer and the mask decoder's cross-attention ignore the padding of the 77-token caption (without it about 91% of what they attend to is padding)
      prior_head    a training-only readout from the text features that predicts the TEACHER's Prior grid (14 x 14 x 768, the pretrained text-to-image-feature map): a dense target for the text pathway
      kd_mode       how the teacher's mask is used: 'l1' (L1 between probabilities, the original), 'bce' (soft-label cross-entropy to the teacher's probabilities, with temperature kd_temp)
      kd_weight     the weight of that term against the supervised loss"""
    return DistilledMemoryStudent(
        text_transformer_layers=text_transformer_layers,
        max_memory_length=max_memory_length,
        num_decoder_layers=num_decoder_layers,
        num_encoder_layers=num_encoder_layers,
        use_pad_mask=use_pad_mask, prior_head=prior_head, kd_mode=kd_mode, kd_weight=kd_weight, kd_temp=kd_temp
    )

# Loss for overall model (Binary Cross Entropy + IoU Loss)
# pred_masks -> model output
# true_masks -> masks in dataset
def iou_loss(pred_masks, true_masks):
    true_masks = true_masks.float().view_as(pred_masks)
    if true_masks.shape != pred_masks.shape:
        B = pred_masks.shape[0]
        H, W = pred_masks.shape[-2], pred_masks.shape[-1]
        true_masks = F.interpolate(
            true_masks.reshape(B, 1, *true_masks.shape[-2:]),
            size=(H, W),
            mode='nearest'
        ).reshape_as(pred_masks)
    bce = F.binary_cross_entropy_with_logits(pred_masks, true_masks)

    pred_prob = torch.sigmoid(pred_masks)
    true = true_masks.float()
    
    pred_flat = pred_prob.flatten(start_dim=1)
    true_flat = true.flatten(start_dim=1)
    
    intersection = (pred_flat * true_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + true_flat.sum(dim=1) - intersection
    
    iou = (intersection + 1e-6) / (union + 1e-6)
    return (1.0 - iou.mean()) + bce

class PatchVisionEncoder(nn.Module):
    def __init__(self, image_feature_dim=128, patch_size=16,
                 num_transformer_layers=2, num_heads=4):
        super().__init__()
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(
            3, image_feature_dim,
            kernel_size=patch_size, stride=patch_size
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=image_feature_dim,
            nhead=num_heads,
            dim_feedforward=image_feature_dim * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_transformer_layers
        )
 
    def forward(self, x):
        # x: [B, 3, H, W]
        x = self.patch_embed(x)
        B, C, Hp, Wp = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.transformer(x)
        x = x.transpose(1, 2).reshape(B, C, Hp, Wp)
        return x

class PriorHead(nn.Module):
    """Training-only readout: learned grid queries cross-attend into the student's text features and a linear layer predicts the teacher's Prior grid (14 x 14 cells of 768 values).
    The Prior is a function of the caption alone (the frozen CLIP text encoder, then the 12-layer Prior), so this asks the student's own text encoder to learn what the teacher's
    pretrained text pathway knows. It is not used when the student predicts masks."""

    def __init__(self, dim=128, out_dim=768, grid=14, heads=4):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, grid * grid, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, out_dim)

    def forward(self, text_features, pad_mask=None):
        q = self.queries.expand(text_features.shape[0], -1, -1)
        out, _ = self.attn(q, text_features, text_features, key_padding_mask=pad_mask, need_weights=False)
        return self.proj(self.norm(out + q))


class DistilledMemoryStudent(nn.Module):
    def __init__(self,
                 vocab_size=49408,
                 text_seq_len=77,
                 text_embed_dim=128,
                 text_transformer_layers=2,
                 text_transformer_heads=4,
                 image_feature_dim=128,
                 output_mask_channels=1, 
                 fixed_intermediate_spatial_size=(16, 16),
                 max_memory_length=10,
                 num_encoder_layers=2,
                 num_decoder_layers=2,
                 use_pad_mask=False, prior_head=False, kd_mode="l1", kd_weight=1.0, kd_temp=1.0):
        super().__init__()
        if kd_mode not in ("l1", "bce"):
            raise ValueError(f"kd_mode must be 'l1' or 'bce', got {kd_mode!r}")
        self.use_pad_mask, self.kd_mode, self.kd_weight, self.kd_temp = use_pad_mask, kd_mode, kd_weight, kd_temp
        self._prior_pred = None

        self.text_embed_dim = text_embed_dim
        self.image_feature_dim = image_feature_dim
        self.max_memory_length = max_memory_length
        self.fixed_intermediate_H, self.fixed_intermediate_W = fixed_intermediate_spatial_size
        
        # --- Text Encoder ---
        self.token_embed = nn.Embedding(vocab_size, text_embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, text_seq_len, text_embed_dim)) 
        
        transformer_encoder_layer = nn.TransformerEncoderLayer(
            d_model=text_embed_dim,
            nhead=text_transformer_heads,
            dim_feedforward=text_embed_dim * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True
        )
        # enable_nested_tensor=False: with a padding mask, torch 2.0 (the cluster's) runs an eval / no-grad forward through a nested-tensor fast path that returns the sequence cut to the longest
        # caption of the batch (25 positions instead of 77), which no longer matches the mask (job 4937081 died on it at its first validation). Parameters are the same either way.
        self.text_transformer = nn.TransformerEncoder(
            encoder_layer=transformer_encoder_layer,
            num_layers=text_transformer_layers,
            enable_nested_tensor=False
        )

        # --- Image Encoder ---
        self.image_encoder = PatchVisionEncoder(
            image_feature_dim=image_feature_dim,
            patch_size=16,
            num_transformer_layers=num_encoder_layers,
            num_heads=max(1, image_feature_dim // 32)
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d(fixed_intermediate_spatial_size)

        # --- Mask Cross Attention ---
        fusion_dim = image_feature_dim
        self.temporal_enc = nn.Embedding(512, fusion_dim)
        num_spatial_tokens = self.fixed_intermediate_H * self.fixed_intermediate_W
        self.spatial_pos_embed = nn.Parameter(
            torch.randn(1, num_spatial_tokens, fusion_dim) * 0.02
        )
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=fusion_dim,
            nhead=text_transformer_heads,
            dim_feedforward=fusion_dim * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.fusion_decoder = nn.TransformerDecoder(
            decoder_layer=decoder_layer,
            num_layers=num_decoder_layers
        )
        self.fusion_norm = nn.LayerNorm(fusion_dim)
 
        # --- Mask Decoder ---
        self.mask_decoder = nn.Sequential(
            nn.ConvTranspose2d(fusion_dim, 128, kernel_size=2, stride=2), # 16->32
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2), # 32->64
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2), # 64->128
            nn.GELU(),
            nn.Conv2d(32, output_mask_channels, kernel_size=1)
        )
        # created after everything else, so a student without it draws exactly the weights it always did
        self.prior_head = PriorHead(dim=text_embed_dim, heads=text_transformer_heads) if prior_head else None

    def _pad_mask(self, tokens):
        """True at the padding positions of a CLIP-tokenised caption: everything after the first end-of-text id (the id is also the padding id). A row without one is all real text."""
        eos = tokens == EOS_ID
        first = torch.where(eos.any(dim=1), eos.int().argmax(dim=1), torch.full_like(tokens[:, 0], tokens.size(1) - 1))
        return torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0) > first.unsqueeze(1)

    def init_memory(self, batch_size, device):
        return torch.zeros(
            batch_size, 0, self.image_feature_dim,
            self.fixed_intermediate_H, self.fixed_intermediate_W,
            device=device
        )
        
    def forward(self, image, text_tokens, memory_queue=None, frame_idx=0):
        if image.ndim == 5:
            assert image.shape[1] == 1, "Iterate T in the caller; pass one frame at a time."
            image = image.squeeze(1)
        
        B, C, H, W = image.shape
        device = image.device

        if memory_queue is None:
            self.init_memory(B, device)
        fusion_dim = self.image_feature_dim

        # 1. Process Text
        text_embeds = self.token_embed(text_tokens)
        text_embeds = text_embeds + self.pos_embed[:, :text_tokens.size(1), :]
        pad = self._pad_mask(text_tokens) if self.use_pad_mask else None
        text_features_seq = self.text_transformer(text_embeds, src_key_padding_mask=pad)
        if pad is not None and text_features_seq.size(1) != pad.size(1):       # belt and braces: the mask follows whatever length the encoder returned (the cut positions are all padding)
            pad = pad[:, :text_features_seq.size(1)]
        self._prior_pred = self.prior_head(text_features_seq, pad) if (self.prior_head is not None and self.training) else None

        # 2. Process Frame
        img_feats_raw = self.image_encoder(image)
        img_feats_pooled = self.adaptive_pool(img_feats_raw)
        img_tokens = img_feats_pooled.flatten(2).transpose(1, 2)
        img_tokens = img_tokens + self.spatial_pos_embed
 
        # 3. Combine and Generate Mask 
        fused_tokens = self.fusion_decoder(
            tgt=img_tokens,
            memory=text_features_seq,
            memory_key_padding_mask=pad
        )
        fused_tokens = self.fusion_norm(fused_tokens)
        fused_spatial = fused_tokens.transpose(1, 2).view(
            B, fusion_dim, self.fixed_intermediate_H, self.fixed_intermediate_W
        )
        t_id = torch.clamp(torch.tensor([frame_idx], device=device), 0, 511)
        t_emb = self.temporal_enc(t_id)
        t_emb = t_emb.view(1, fusion_dim, 1, 1).expand(B, -1,
                    self.fixed_intermediate_H, self.fixed_intermediate_W)
        fused_spatial = fused_spatial + t_emb

        if self.max_memory_length > 0:
            memory_queue = torch.cat(
                [memory_queue, fused_spatial.unsqueeze(1)], dim=1
            )
            if memory_queue.shape[1] > self.max_memory_length:
                memory_queue = memory_queue[:, -self.max_memory_length:]
            features_for_decoder = memory_queue.mean(dim=1)
        else:
            features_for_decoder = fused_spatial

        mask_logits = self.mask_decoder(features_for_decoder)
        mask_final = F.interpolate(
            mask_logits, 
            size=(H, W), 
            mode='bilinear', 
            align_corners=False
        )
        
        return mask_final.squeeze(1), memory_queue
            
    def kd_loss(self, student_masks, teacher_masks):
        """The teacher's mask term. 'l1': mean |p_student - p_teacher| (the original; its gradient is about a quarter of the supervised loss's and mostly parallel to it, because the teacher's mask is a
        blurred version of the truth, CHANGES.md 7zzm). 'bce': cross-entropy of the student's logits to the teacher's soft probabilities at temperature kd_temp (times T^2, Hinton's scaling)."""
        if self.kd_mode == "l1":
            return F.l1_loss(torch.sigmoid(student_masks), torch.sigmoid(teacher_masks))
        T = self.kd_temp
        return F.binary_cross_entropy_with_logits(student_masks / T, torch.sigmoid(teacher_masks / T)) * (T * T)

    def prior_loss(self, prior_target):
        """1 - cosine between the student's predicted Prior grid and the teacher's, averaged over the 196 cells. Needs a training-mode forward with prior_head on; consumes its prediction."""
        pred, self._prior_pred = self._prior_pred, None
        if pred is None:
            raise RuntimeError("prior_loss needs a forward pass in training mode on a student built with prior_head=True")
        return (1.0 - F.cosine_similarity(pred.float(), prior_target.detach().float(), dim=-1)).mean()

    def compute_distill_loss(self, student_masks, teacher_masks, true_masks, sup_weight=1.0, kd_scale=1.0):
        # Distillation (the teacher's mask) + supervised (the truth). sup_weight = 0 trains on the teacher alone, for masks whose truth is not to be trusted (the distillation-only
        # entries, CHANGES.md 7zzn); kd_scale scales the teacher's term for such samples, where it is the only signal.
        distill_loss = self.kd_loss(student_masks, teacher_masks)
        supervised_loss = iou_loss(student_masks, true_masks)
        self.last_parts = {"kd": distill_loss.detach(), "sup": supervised_loss.detach()}      # read by train.py for the study's loss curves (student_telemetry.py); the loss itself is unchanged
        return self.kd_weight * kd_scale * distill_loss + sup_weight * supervised_loss
    
    def sam3_kd_loss(self, student_masks, sam3_masks):
        """The frozen SAM 3 teacher's term: binary cross-entropy of the student's logits to SAM 3's mask. SAM 3's mask is a 0/1 PROBABILITY map, not logits, so it must not go through the
        logit path of kd_loss (which applied a sigmoid to it: targets 0.5 and 0.73 instead of 0 and 1, CHANGES.md 7zzq)."""
        return F.binary_cross_entropy_with_logits(student_masks, sam3_masks.float())

    def compute_sam3_loss(self, student_masks, sam3_masks, true_masks, kd_weight=1.0, sup_weight=1.0):
        """The truth (iou_loss, exactly as for the ablation) + kd_weight x SAM 3's mask term. sup_weight=0 trains on SAM 3's mask alone (an entry whose truth is not trusted)."""
        kd, sup = self.sam3_kd_loss(student_masks, sam3_masks), iou_loss(student_masks, true_masks)
        self.last_parts = {"kd": kd.detach(), "sup": sup.detach()}                              # for the study's loss curves, see compute_distill_loss
        return kd_weight * kd + sup_weight * sup

    def load_weights(self, filename):
        if os.path.exists(filename):
            state_dict = torch.load(filename, map_location="cpu")
            self.load_state_dict(state_dict)

    def store_weights(self, path, filename):
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
        # Written under a dot-name and renamed, so a job killed mid-write (the 48 h limit) never leaves a half-written file that looks like the
        # newest checkpoint: resume picks checkpoints by name, and a dot-name matches none of the patterns.
        tmp = os.path.join(path, f".{filename}.tmp{os.getpid()}")
        torch.save(self.state_dict(), tmp)
        os.replace(tmp, os.path.join(path, filename))

# from SAM_model import VideoSAM
# from clip_model import create_text_encoder, CLIPTokenize
# from prior_model import create_prior

# class TeacherModel(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.text_encoder = create_text_encoder()
#         self.prior = create_prior()
#         self.sam_decoder = VideoSAM()

#     def forward(self, x, text_tokens):
#         text_emb = self.text_encoder(text_tokens)
#         prior_emb = self.prior(text_emb)
#         return self.sam_decoder(x, prior_emb)

# student = DistilledMemoryStudent()
# teacher = TeacherModel()

# print(student)
# print(teacher)

# # Training step
# student.train()
# video_input = torch.randn(2, 5, 3, 256, 256)

# inputText = ["Test Input", "Another Test Input"]
# text_input = CLIPTokenize(inputText)

# # Forward passes
# student_out = student(video_input, text_input)
# teacher_out = teacher(video_input, text_input)

# print(f"Teacher output shape: {teacher_out.size()}")
# print(f"Student output shape: {student_out.size()}")

# student.store_weights("/Users/adityaasuratkal/Downloads/GitHub/ImgResearch/models", "StudentWeights")

# newStudent = create_Student()
# newStudent.load_weights("/Users/adityaasuratkal/Downloads/GitHub/ImgResearch/models/StudentWeights")

# student_out = student(video_input, text_input)

# print(f"Student output shape: {student_out.size()}")