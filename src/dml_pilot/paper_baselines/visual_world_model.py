"""Pinned V-JEPA 2 interface for our independent Foresight reconstruction.

The upstream predictor is retained at 24 x 1024 / 16 heads. State tokens are
constant zeros: no privileged robot state or future observation enters them.
All frames are independently encoded as duplicated two-frame clips, following
the released AC training code. This alignment is a declared reconstruction
choice, not a claim to recover the authors' unreleased temporal preprocessing.
"""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
import subprocess
import sys

import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import functional as F

REVISION = "204698b45b3712590f06245fbfba32d3be539812"
CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def upstream_modules(source: Path):
    source = Path(source).resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError("V-JEPA source revision does not match the pinned implementation")
    # Unrelated case-colliding 2.1 configs are not imported. Check all executable
    # source against git, so a local edit cannot masquerade as the pinned code.
    changed = subprocess.check_output(["git", "-C", str(source), "diff", "HEAD", "--", "src"], text=True)
    if changed:
        raise ValueError("V-JEPA executable source is modified")
    sys.path.insert(0, str(source))
    encoder = importlib.import_module("src.models.vision_transformer")
    predictor = importlib.import_module("src.models.ac_predictor")
    for module in (encoder, predictor):
        if not Path(module.__file__).resolve().is_relative_to(source):
            raise RuntimeError("Another 'src' package shadowed the pinned V-JEPA source")
    return encoder, predictor


class FrozenFrameEncoder(nn.Module):
    """RGB uint8 [B,T,H,W,3] -> normalized spatial tokens [B,T,256,1408]."""

    def __init__(self, encoder: nn.Module, *, microbatch: int = 1):
        super().__init__()
        if microbatch < 1:
            raise ValueError("Positive encoder microbatch required")
        self.encoder = encoder.requires_grad_(False).eval()
        self.microbatch = microbatch

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def forward(self, rgb: torch.Tensor):
        if rgb.ndim != 5 or rgb.shape[-1] != 3 or rgb.dtype != torch.uint8:
            raise ValueError("Expected RGB uint8 [B,T,H,W,3]")
        b, t = rgb.shape[:2]
        if b == 0 or t == 0:
            raise ValueError("Empty image sequence")
        images = rgb.flatten(0, 1).permute(0, 3, 1, 2)
        result = []
        for chunk in images.split(self.microbatch):
            x = F.interpolate(chunk.float() / 255, (256, 256), mode="bilinear", align_corners=False, antialias=True)
            mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
            std = x.new_tensor([.229, .224, .225])[None, :, None, None]
            x = ((x - mean) / std).unsqueeze(2).expand(-1, -1, 2, -1, -1).contiguous()
            z = self.encoder(x)
            if z.shape[1:] != (256, 1408):
                raise ValueError(f"Unexpected encoder token layout: {z.shape}")
            result.append(F.layer_norm(z.float(), (1408,)))
        return torch.cat(result).reshape(b, t, 256, 1408)


def load_encoder(source: Path, checkpoint: Path, *, microbatch: int = 1):
    enc, _ = upstream_modules(source)
    model = enc.vit_giant_xformers(img_size=(256, 256), patch_size=16,
                                 num_frames=16, tubelet_size=2, use_sdpa=True,
                                 use_SiLU=False, wide_SiLU=True,
                                 uniform_power=False, use_rope=True)
    data = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    weights = {k.replace("module.", "").replace("backbone.", ""): v for k, v in data["encoder"].items()}
    # Strictly fail on missing/unexpected keys, unlike the permissive hub loader.
    model.load_state_dict(weights, strict=True)
    return FrozenFrameEncoder(model, microbatch=microbatch)


class ActionLatentPredictor(nn.Module):
    def __init__(self, predictor: nn.Module, *, action_dim: int, context_frames: int = 8):
        super().__init__()
        self.predictor = predictor
        self.action_dim = action_dim
        self.context_frames = context_frames

    def forward(self, observed: torch.Tensor, commands: torch.Tensor):
        if observed.ndim != 4 or commands.ndim != 3 or observed.shape[:2] != commands.shape[:2]:
            raise ValueError("Need aligned [B,T,spatial,feature] and [B,T,action] inputs")
        if not 0 < observed.shape[1] <= self.context_frames or commands.shape[-1] != self.action_dim:
            raise ValueError("Context or command dimension violates the declared contract")
        if not torch.isfinite(observed).all() or not torch.isfinite(commands).all():
            raise ValueError("Nonfinite prediction input")
        prediction = self.predictor(observed.flatten(1, 2), commands, torch.zeros_like(commands))
        return F.layer_norm(prediction.float(), (prediction.shape[-1],)).reshape_as(observed)

    def teacher_and_autoregressive_loss(self, frames: torch.Tensor, commands: torch.Tensor):
        """Upstream TF + two-step AR loss; future RGB is a detached target only.

        frames has T+1 observations and commands has T executed commands. This
        method requires fully executed, aligned transitions; callers must not
        pad a truncated action chunk and label it as fully executed.
        """
        if frames.shape[1] != commands.shape[1] + 1 or commands.shape[1] < 2:
            raise ValueError("Two-step training needs T>=2 commands and T+1 frames")
        z = frames.detach()
        tf = self(z[:, :-1], commands)
        first = tf[:, :1]
        ar_context = torch.cat([z[:, :1], first], dim=1)
        second = self(ar_context, commands[:, :2])[:, -1:]
        ar = torch.cat([first, second], dim=1)
        teacher_loss = F.l1_loss(tf, z[:, 1:])
        ar_loss = F.l1_loss(ar, z[:, 1:3])
        return teacher_loss + ar_loss, {"teacher": teacher_loss, "autoregressive": ar_loss}

    @torch.inference_mode()
    def candidate_prefixes(self, observed_history: torch.Tensor,
                           executed_history: torch.Tensor, candidates: torch.Tensor):
        """Our chunk-transfer adapter, not a published Foresight selector.

        Inputs: [T,P,D] observed tokens, [T-1,A] past executed commands, and
        [K,L,A] candidate prefixes known at the decision. Returns [K,L,P,D]
        predicted future tokens. Every branch starts from the same observed
        history; future contexts use predicted latents, never realized images
        or future policy queries. All L executable commands are represented.
        """
        if self.training:
            raise ValueError("Candidate branching requires eval mode")
        if (observed_history.ndim != 3 or not 0 < len(observed_history) <= self.context_frames
                or executed_history.shape != (len(observed_history) - 1, self.action_dim)
                or candidates.ndim != 3 or candidates.shape[-1] != self.action_dim
                or candidates.shape[0] == 0 or candidates.shape[1] == 0):
            raise ValueError("Invalid observed/executed history or candidate prefix shape")
        k, length = candidates.shape[:2]
        z = observed_history[None].expand(k, -1, -1, -1)
        a = executed_history[None].expand(k, -1, -1)
        future = []
        for j in range(length):
            a = torch.cat([a, candidates[:, j:j+1]], dim=1)
            next_z = self(z, a)[:, -1:]
            future.append(next_z)
            z = torch.cat([z, next_z], dim=1)[:, -self.context_frames:]
            a = a[:, -(z.shape[1] - 1):] if z.shape[1] > 1 else a[:, :0]
        return torch.cat(future, dim=1)


def build_predictor(source: Path, *, action_dim: int = 7, context_frames: int = 8):
    _, pred = upstream_modules(source)
    # num_frames is the pre-tubelet count; eight encoded frames need 16 here.
    model = pred.vit_ac_predictor(img_size=(256, 256), patch_size=16,
        num_frames=context_frames * 2, tubelet_size=2, embed_dim=1408,
        predictor_embed_dim=1024, depth=24, num_heads=16,
        action_embed_dim=action_dim, is_frame_causal=True,
        use_activation_checkpointing=True, use_rope=True, use_extrinsics=False)
    return ActionLatentPredictor(model, action_dim=action_dim, context_frames=context_frames)
