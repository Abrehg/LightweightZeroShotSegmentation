import torch
import torch.nn as nn
import torch.nn.functional as F
import os

SAM_VARIANTS = ("legacy", "grid", "grid28")


def create_SAM(max_memory_length=3, enc_num_layers=None, dec_num_layers=None, variant=None):
    """The mask decoder. variant (or the environment variable SAM_VARIANT; default "legacy"):
      legacy  VideoSAM: the decoder of job 4919984 (one random transformer layer over the image pooled to 14 x 14, one object query, masks at 14 x 14). Checkpoints of that run load into it.
      grid    GridSAM: the image is resized to 224 x 224 and cut into 14 x 14 patches, the Prior's 14 x 14 grid is used cell by cell and as keys for cross-attention, 4 + 4 layers,
              a learned upsampling head (masks at 56 x 56 before the final resize). Same inputs and outputs as VideoSAM.
      grid28  the same with a 28 x 28 patch grid (448 x 448 input; the Prior's grid is upsampled to match): 4 times the tokens, finer masks.
    The layer arguments default to what each variant uses (legacy 1 and 4, grid 4 and 4); tune.py passes its own."""
    variant = variant or os.environ.get("SAM_VARIANT", "legacy")
    if variant not in SAM_VARIANTS:
        raise ValueError(f"SAM_VARIANT must be one of {SAM_VARIANTS}, got {variant!r}")
    if variant == "legacy":
        return VideoSAM(
            max_memory_length=max_memory_length,
            enc_num_layers=1 if enc_num_layers is None else enc_num_layers,
            dec_num_layers=4 if dec_num_layers is None else dec_num_layers
            )
    return GridSAM(grid=14 if variant == "grid" else 28, max_memory_length=max_memory_length,
                   enc_layers=4 if enc_num_layers is None else enc_num_layers, dec_layers=4 if dec_num_layers is None else dec_num_layers)


def make_optimizer(model, lr, weight_decay, kind="adam"):
    """kind:
      adam           torch.optim.Adam with weight_decay: the decay is ADDED TO THE GRADIENT and Adam then divides by the gradient's size, so a weight whose loss-gradient is small is pulled to
                     zero at about `lr` per step whatever weight_decay is. This is what trained the decoder of job 4919984, whose weights all ended below 0.17 (CHANGES.md 7zw). Kept as the default
                     so that nothing changes unless asked.
      adamw          decoupled decay (lr * weight_decay * w per step) on every tensor: what the project already uses for CLIP and the Prior.
      adamw_grouped  decoupled, and no decay on biases, norm gains, position/temporal embeddings and queries (the usual practice for transformers)."""
    params = [p for p in model.parameters() if p.requires_grad]
    if kind == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if kind == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if kind == "adamw_grouped":
        no_decay_keys = ("pos_", "temporal", "queries", "spatial_enc")
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            if p.requires_grad:
                (no_decay if (p.ndim < 2 or any(k in name for k in no_decay_keys)) else decay).append(p)
        return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    raise ValueError(f"optimizer kind must be adam, adamw or adamw_grouped, got {kind!r}")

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

class UnifiedPositionalEncoding(nn.Module):
    def __init__(self, embed_dim=512, max_frames=32, initial_spatial_size=16):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_frames = max_frames
        
        # Temporal encoding
        self.temporal_enc = nn.Embedding(max_frames, embed_dim)
        
        # Learnable spatial encoding parameter
        self.spatial_enc = nn.Parameter(torch.randn(1, embed_dim, initial_spatial_size, initial_spatial_size))

    def forward(self, x: torch.Tensor, t: int):
        if x.ndim == 3:
            x = x.unsqueeze(0)
            
        C, H, W = x.shape[1:]
        
        # Spatial encoding
        spatial_encoding = F.interpolate(self.spatial_enc, size=(H, W), mode='bilinear', align_corners=False)
        
        # Temporal encoding
        time_id = torch.clamp(torch.tensor([t], device=x.device), 0, self.max_frames - 1)
        temporal_encoding_vec = self.temporal_enc(time_id)
        temporal_encoding = temporal_encoding_vec.view(1, self.embed_dim, 1, 1).expand(x.shape[0], -1, H, W)

        return x + spatial_encoding + temporal_encoding

class PatchVisionEncoder(nn.Module):
    def __init__(self, embed_dim=768, patch_size=16, num_layers = 2, num_heads = 8):
        super().__init__()
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(
            3, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        x = self.patch_embed(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.transformer(x)
        x = x.transpose(1, 2).reshape(B, C, H, W)
        return x

class FrameTransformerDecoder(nn.Module):
    def __init__(self, embed_dim=768, num_layers=2, num_heads=8, mask_decoder_intermediate_channels=128):
        super().__init__()
        self.embed_dim = embed_dim
        
        # Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=embed_dim * 4,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(embed_dim)

        # Upsampling Head for Mask Generation (ViT-style output generation)
        self.mask_upsample = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, mask_decoder_intermediate_channels, kernel_size=2, stride=2),
            nn.GroupNorm(8, mask_decoder_intermediate_channels),
            nn.GELU(),
            nn.ConvTranspose2d(mask_decoder_intermediate_channels, mask_decoder_intermediate_channels // 2, kernel_size=2, stride=2),
            nn.GELU(),
            nn.Conv2d(mask_decoder_intermediate_channels // 2, 1, kernel_size=1)
        )
        
        self.controller = nn.Linear(embed_dim, embed_dim)

    def forward(self, 
                current_image_features: torch.Tensor, 
                memory_queue: torch.Tensor, 
                object_queries: torch.Tensor,
                original_size: tuple):
        B, C, H, W = current_image_features.shape

        image_flat = current_image_features.flatten(2).transpose(1, 2)
        
        # Concatenate Image Features with Memory Queue along sequence dimension
        if memory_queue is not None and memory_queue.shape[1] > 0:
            transformer_context = torch.cat([image_flat, memory_queue], dim=1)
        else:
            transformer_context = image_flat

        updated_queries = self.transformer(tgt=object_queries, memory=transformer_context)
        updated_queries = self.output_norm(updated_queries)

        # Generate Mask via dynamic filters
        query_filters = self.controller(updated_queries)
        mask_logits = torch.bmm(query_filters, current_image_features.flatten(2))
        mask_logits = mask_logits / (self.embed_dim ** 0.5)
        mask_logits = mask_logits.view(B, -1, H, W)
        
        masks = F.interpolate(
            mask_logits, 
            size=original_size, 
            mode='bilinear', 
            align_corners=False
        )

        return masks, updated_queries

class VideoSAM(nn.Module):
    def __init__(self, 
                 embed_dim=768, 
                 prior_dim=768,
                 mem_size=1,
                 max_memory_length=10,
                 fixed_encoder_size=(14, 14),
                 dec_num_layers = 2,
                 enc_num_layers = 2):
        super().__init__()
        self.embed_dim = embed_dim
        self.mem_size = mem_size
        self.max_memory_length = max_memory_length
        self.fixed_encoder_size = fixed_encoder_size

        self.image_encoder = PatchVisionEncoder(embed_dim=embed_dim, num_layers=enc_num_layers, num_heads = max(1, embed_dim // 96))
        
        if embed_dim == prior_dim:
            self.prior_proj = nn.Identity()
        else:
            self.prior_proj = nn.Linear(prior_dim, embed_dim)
        
        self.pos_enc = UnifiedPositionalEncoding(embed_dim=embed_dim)
        self.adaptive_pool = nn.AdaptiveAvgPool2d(fixed_encoder_size)

        self.object_queries = nn.Parameter(torch.randn(1, mem_size, embed_dim))
        self.decoder = FrameTransformerDecoder(embed_dim=embed_dim, num_layers=dec_num_layers)

    def init_memory(self, batch_size, device):
        return torch.zeros(batch_size, 0, self.embed_dim, device=device)

    def forward(self, image: torch.Tensor, prior_grid: torch.Tensor, memory_queue=None, frame_idx=0):
        if image.ndim == 5:
            assert image.shape[1] == 1, "Iterate T in the caller; pass one frame at a time."
            image = image.squeeze(1)
            
        B, C, H, W = image.shape
        device = image.device

        if memory_queue is None:
            memory_queue = self.init_memory(B, device)

        # 1. Process Prior grid
        prior_embed = self.prior_proj(prior_grid)
        H_grid, W_grid = self.fixed_encoder_size
        prior_spatial = prior_embed.transpose(1, 2).reshape(B, self.embed_dim, H_grid, W_grid)

        # 2. Process Frame
        img_feat = self.image_encoder(image)
        img_feat = self.adaptive_pool(img_feat)
            
        # 3. Combine and generate mask
        conditioned_feat = img_feat + prior_spatial
        encoded_context = self.pos_enc(conditioned_feat, frame_idx)
        mask_logits, updated_query = self.decoder(
            current_image_features=encoded_context,
            memory_queue=memory_queue,
            object_queries=self.object_queries.expand(B, -1, -1),
            original_size=(H, W)
        )

        # 4. Update memory
        if self.max_memory_length > 0:
            memory_queue = torch.cat([memory_queue, updated_query], dim=1)
            cap = self.max_memory_length * self.mem_size
            if memory_queue.shape[1] > cap:
                memory_queue = memory_queue[:, -cap:]
         
        return mask_logits.squeeze(1), memory_queue
    
    def load_weights(self, filename):
        state_dict = torch.load(filename, map_location="cpu")      # a checkpoint saved from cuda:0 must not land on cuda:0 of every rank
        self.load_state_dict(state_dict)

    def store_weights(self, path, filename):
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
        # Written under a dot-name and renamed, so a job killed mid-write (the 48 h limit) never leaves a half-written file that looks like the
        # newest checkpoint: resume picks checkpoints by name, and a dot-name matches none of the patterns.
        tmp = os.path.join(path, f".{filename}.tmp{os.getpid()}")
        torch.save(self.state_dict(), tmp)
        os.replace(tmp, os.path.join(path, filename))


class GridSAM(nn.Module):
    """A decoder that works on the 14 x 14 grid directly (CHANGES.md 7zx). Same call as VideoSAM: forward(image, prior_grid, memory_queue, frame_idx) -> (mask logits [B, H, W], memory_queue).

      image        [B, 3, H, W] in 0..1, any size. It is resized to (16 * grid) squared (224 for grid=14) and cut into grid x grid patches by a 16-pixel convolution: the image tokens ARE the
                   grid, there is no pooling from some other number of patches.
      prior_grid   [B, 196, 768]: the Prior's 14 x 14 grid for the caption. Used directly in two ways: added to the image token of the SAME cell (after a LayerNorm and a linear layer), and
                   as the keys and values of cross-attention in every decoder layer, so that each image token can look at the whole predicted grid.
      encoder      `enc_layers` transformer layers over the image tokens (global attention); decoder `dec_layers` layers with self-attention over the image tokens and cross-attention to
                   the Prior's tokens (and, for video, the memory of earlier frames).
      head         a coarse logit per cell plus a learned x4 upsampling head (two transposed convolutions): masks at 4 * grid before the final bilinear resize to (H, W).
    No dropout (so that training and evaluation run the same arithmetic), pre-norm layers, bias of the final logits at log(0.12 / 0.88) so that the first prediction is the average mask size
    (the loss of 'predict the average' instead of the loss of random noise). The image is normalised with the CLIP statistics inside the model."""

    def __init__(self, embed_dim=512, prior_dim=768, grid=14, patch_size=16, enc_layers=4, dec_layers=4, num_heads=8, max_memory_length=3, prior_grid=14,
                 head_channels=128, max_frames=32):
        super().__init__()
        self.embed_dim, self.grid, self.patch_size, self.prior_grid = embed_dim, grid, patch_size, prior_grid
        self.size = grid * patch_size
        self.max_memory_length, self.max_frames = max_memory_length, max_frames
        self.register_buffer("img_mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1), persistent=False)

        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_img = nn.Parameter(torch.randn(1, grid * grid, embed_dim) * 0.02)
        enc = nn.TransformerEncoderLayer(embed_dim, num_heads, embed_dim * 4, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, enc_layers, enable_nested_tensor=False)

        self.prior_proj = nn.Sequential(nn.LayerNorm(prior_dim), nn.Linear(prior_dim, embed_dim))
        self.pos_prior = nn.Parameter(torch.randn(1, prior_grid * prior_grid, embed_dim) * 0.02)
        self.fuse = nn.Linear(embed_dim, embed_dim)
        self.temporal = nn.Embedding(max_frames, embed_dim)
        nn.init.normal_(self.temporal.weight, std=0.02)

        dec = nn.TransformerDecoderLayer(embed_dim, num_heads, embed_dim * 4, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, dec_layers)
        self.out_norm = nn.LayerNorm(embed_dim)
        self.coarse = nn.Linear(embed_dim, 1)
        self.up = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, head_channels, kernel_size=2, stride=2),
            nn.GroupNorm(8, head_channels),
            nn.GELU(),
            nn.ConvTranspose2d(head_channels, head_channels // 2, kernel_size=2, stride=2),
            nn.GELU(),
            nn.Conv2d(head_channels // 2, 1, kernel_size=1),
        )
        nn.init.constant_(self.coarse.bias, -2.0)           # log(0.12 / 0.88): the average mask covers about 12% of the image
        nn.init.zeros_(self.up[-1].bias)

    def init_memory(self, batch_size, device):
        return torch.zeros(batch_size, 0, self.embed_dim, device=device)

    def forward(self, image: torch.Tensor, prior_grid: torch.Tensor, memory_queue=None, frame_idx=0):
        if image.ndim == 5:
            assert image.shape[1] == 1, "Iterate T in the caller; pass one frame at a time."
            image = image.squeeze(1)
        B, C, H, W = image.shape
        G, D = self.grid, self.embed_dim
        if memory_queue is None:
            memory_queue = self.init_memory(B, image.device)

        x = image.float()
        if (H, W) != (self.size, self.size):
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False, antialias=True)
        x = (x - self.img_mean) / self.img_std
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_img                    # [B, G*G, D]: the grid
        tokens = self.encoder(tokens)

        prior = self.prior_proj(prior_grid.float()) + self.pos_prior                                # [B, 196, D]: the Prior's grid
        if self.prior_grid == G:
            aligned = prior
        else:                                                                                       # a finer image grid: the Prior's grid spread over it
            aligned = F.interpolate(prior.transpose(1, 2).reshape(B, D, self.prior_grid, self.prior_grid), size=(G, G), mode="bilinear",
                                    align_corners=False).flatten(2).transpose(1, 2)
        t_id = torch.tensor([min(max(int(frame_idx), 0), self.max_frames - 1)], device=image.device)
        tokens = tokens + self.fuse(aligned) + self.temporal(t_id).view(1, 1, D)
        keys = prior if memory_queue.shape[1] == 0 else torch.cat([prior, memory_queue], dim=1)
        tokens = self.out_norm(self.decoder(tgt=tokens, memory=keys))

        coarse = self.coarse(tokens).transpose(1, 2).reshape(B, 1, G, G)
        fmap = tokens.transpose(1, 2).reshape(B, D, G, G)
        logits = self.up(fmap) + F.interpolate(coarse, size=(4 * G, 4 * G), mode="bilinear", align_corners=False)
        logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)

        if self.max_memory_length > 0:                                                              # video: a summary of this frame for the next ones
            memory_queue = torch.cat([memory_queue, tokens.mean(dim=1, keepdim=True)], dim=1)[:, -self.max_memory_length:]
        return logits.squeeze(1), memory_queue

    def load_weights(self, filename):
        try:
            self.load_state_dict(torch.load(filename, map_location="cpu"))
        except RuntimeError as e:
            raise RuntimeError(f"{filename} does not fit this decoder (GridSAM, {self.grid} x {self.grid} grid). It was most likely written by a different "
                               f"SAM_VARIANT (legacy, grid or grid28): use a CHECKPOINT_DIR that only holds decoders of the variant you are training. "
                               f"Original error: {e}") from e

    def store_weights(self, path, filename):
        os.makedirs(path, exist_ok=True)
        tmp = os.path.join(path, f".{filename}.tmp{os.getpid()}")
        torch.save(self.state_dict(), tmp)
        os.replace(tmp, os.path.join(path, filename))


# # input: (batch, num_frames (1 for images), num_channels, height, width) (height and width have to be greater than 16 and divisible by 8)
# # output: (batch, num_frames (1 for images), height, width)

# from clip_model import create_text_encoder, CLIPTokenize
# from prior_model import create_prior
# model = create_SAM()
# text_encoder = create_text_encoder()
# prior = create_prior()
# input_texts = ["Input string","Another input string"]
# tokens = CLIPTokenize(input_texts)
# encodings = text_encoder(tokens)
# prior_emb = prior(encodings)

# # Test with image input
# image = torch.randn(2, 1, 3, 224, 224)  # Batch of 2 images (B, 1, C, H, W)
# masks = model(image, prior_emb)
# print(f"Image test output shape: {masks.size()}")  # Should output: torch.Size([2, 1, 224, 224])

# # Test with video input
# video = torch.randn(2, 8, 3, 512, 512)  # Batch of 2 videos (B, T, C, H, W)
# masks = model(video, prior_emb)
# print(f"Video test output shape {masks.size()}")  # Should output: torch.Size([2, 8, 512, 512])

# model.store_weights("/Users/adityaasuratkal/Downloads/GitHub/ImgResearch/models", "SAMWeights")

# new_model = create_SAM()
# new_model.load_weights("/Users/adityaasuratkal/Downloads/GitHub/ImgResearch/models/SAMWeights")

# # Test with image input
# image = torch.randn(2, 1, 3, 224, 224)  # Batch of 2 images (B, 1, C, H, W)
# new_masks = new_model(image, prior_emb)
# print(f"New Image test output shape: {new_masks.size()}")  # Should output: torch.Size([2, 1, 224, 224])

# # Test with video input
# video = torch.randn(2, 8, 3, 512, 512)  # Batch of 2 videos (B, T, C, H, W)
# new_masks = new_model(video, prior_emb)
# print(f"New Video test output shape {new_masks.size()}")  # Should output: torch.Size([2, 8, 512, 512])