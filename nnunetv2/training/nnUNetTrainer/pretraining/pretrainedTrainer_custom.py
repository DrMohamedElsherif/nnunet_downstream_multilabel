from typing import Union, List, Tuple

import numpy as np
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch._dynamo import OptimizedModule

from nnunetv2.training.nnUNetTrainer.pretraining.pretrainedTrainer import PretrainedTrainer
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerPeaks import nnUNetTrainerPeaks
from nnunetv2.training.lr_scheduler.warmup import (
    Lin_incr_LRScheduler,
    Lin_incr_offset_LRScheduler,
    PolyLRScheduler_offset,
)
import torch


class PretrainedTrainer_HighOversample(PretrainedTrainer):
    """
    PretrainedTrainer with higher foreground oversampling and lower initial LR
    to avoid Dice collapse when segmenting small structures.
    """

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        use_pretrained_weights: bool = True,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, use_pretrained_weights, device)
        # Higher oversampling: with batch_size=2, this guarantees both samples
        # contain foreground (round(2 * (1-0.67)) = round(0.66) = 1 -> 1 random, 1 oversampled)
        # At 1.0, ALL samples are forced to contain foreground
        self.oversample_foreground_percent = 0.67

        # Lower initial LR for gentler warmup (avoids Dice collapse)
        self.initial_lr = 5e-4

        # Longer warmup so LR ramp is more gradual
        self.warmup_duration_whole_net = 100


class PretrainedTrainer_DecoderFirst(PretrainedTrainer):
    """
    Two-phase fine-tuning that prevents DC-loss collapse when using pretrained encoders.

    Root cause of collapse: the randomly initialised decoder and the pretrained encoder
    adapt simultaneously. The random decoder finds the all-background fixed point of the
    DC+CE loss (Dice=0 → loss=0) within 1-2 epochs and never recovers, regardless of
    how long training continues.

    Fix — "linear probing → fine-tuning" (standard MAE/ViT protocol):

      Phase 1  (epochs 0 … decoder_warmup_epochs-1)
        Encoder frozen.  Only the decoder is trained (linear warmup from 0 → initial_lr).
        The decoder learns to map pretrained encoder features to correct segmentations.

      Phase 2  (epochs decoder_warmup_epochs … num_epochs)
        Encoder unfrozen.  Full network fine-tuned.  The encoder uses
        encoder_lr_scale × (decoder LR) so the pretrained features are not destroyed.
        Linear LR warmup for warmup_duration_whole_net epochs, then poly decay.

    Usage:
        nnUNetv2_train_pretrained <dataset> 3d_fullres 0 \\
            -tr PretrainedTrainer_DecoderFirst \\
            -plans <ptPlans>
    """

    # --- tuneable class-level defaults (override in a subclass if needed) ---
    decoder_warmup_epochs: int = 50   # length of phase 1
    encoder_lr_scale: float = 0.1     # encoder LR = decoder LR × this in phase 2

    # ------------------------------------------------------------------ helpers

    def _raw_net(self) -> nn.Module:
        """Unwrap DDP / torch.compile to reach the real nn.Module."""
        net = self.network
        if isinstance(net, DDP):
            net = net.module
        if isinstance(net, OptimizedModule):
            net = net._orig_mod
        return net

    # ------------------------------------------------------------ initialisation

    def initialize(self):
        # Let the parent build the network and load pretrained weights.
        super().initialize()

        if not self.use_pretrained_weights:
            return  # nothing to freeze; train normally

        # Freeze every encoder parameter (stem + stages).
        for name, p in self._raw_net().named_parameters():
            if 'encoder' in name:
                p.requires_grad = False

        n_frozen = sum(1 for n, _ in self._raw_net().named_parameters() if 'encoder' in n)
        self.print_to_log_file(
            f'DecoderFirst: {n_frozen} encoder param tensors frozen '
            f'for phase 1 ({self.decoder_warmup_epochs} epoch(s)).'
        )

        # The parent built the optimizer with ALL params before we froze the encoder.
        # Rebuild it with decoder-only params so frozen params don't accumulate state.
        dec_params = [p for n, p in self._raw_net().named_parameters() if 'encoder' not in n]
        self.optimizer = torch.optim.SGD(
            dec_params, self.initial_lr,
            weight_decay=self.weight_decay, momentum=0.99, nesterov=True,
        )
        self.lr_scheduler = Lin_incr_LRScheduler(
            self.optimizer, self.initial_lr, self.decoder_warmup_epochs,
        )
        self.training_stage = 'warmup_decoder'

    # ----------------------------------------------------------------- training

    def on_train_epoch_start(self):
        if self.current_epoch == self.decoder_warmup_epochs:
            # ---- Phase 2 starts: unfreeze encoder ----
            for name, p in self._raw_net().named_parameters():
                if 'encoder' in name:
                    p.requires_grad = True

            # Two param groups so we can scale encoder LR independently.
            enc_params = [p for n, p in self._raw_net().named_parameters() if 'encoder' in n]
            dec_params = [p for n, p in self._raw_net().named_parameters() if 'encoder' not in n]
            self.optimizer = torch.optim.SGD(
                [{'params': enc_params}, {'params': dec_params}],
                self.initial_lr,
                weight_decay=self.weight_decay, momentum=0.99, nesterov=True,
            )
            # Linear warmup for phase 2, using absolute epoch numbers.
            self.lr_scheduler = Lin_incr_offset_LRScheduler(
                self.optimizer, self.initial_lr,
                max_steps=self.decoder_warmup_epochs + self.warmup_duration_whole_net,
                start_step=self.decoder_warmup_epochs,
            )
            self.training_stage = 'warmup_all'
            self.print_to_log_file(
                f'DecoderFirst: encoder unfrozen at epoch {self.current_epoch}. '
                f'Full fine-tuning: encoder LR = {self.encoder_lr_scale}× decoder LR.'
            )

        elif self.current_epoch == self.decoder_warmup_epochs + self.warmup_duration_whole_net:
            # ---- Phase 2b: switch warmup → poly decay ----
            # Keep the existing optimizer so accumulated momentum is preserved.
            self.lr_scheduler = PolyLRScheduler_offset(
                self.optimizer, self.initial_lr, self.num_epochs,
                start_step=self.decoder_warmup_epochs + self.warmup_duration_whole_net,
            )
            self.training_stage = 'train'

        # Skip PretrainedTrainer.on_train_epoch_start (it would overwrite our
        # carefully built optimizer/scheduler).  Call nnUNetTrainer's version
        # directly: it sets network.train() and calls lr_scheduler.step(epoch).
        super(PretrainedTrainer, self).on_train_epoch_start()

        # After the scheduler updates both param groups to the same LR,
        # scale the encoder group down so it trains more conservatively.
        if self.current_epoch >= self.decoder_warmup_epochs:
            dec_lr = self.optimizer.param_groups[1]['lr']
            self.optimizer.param_groups[0]['lr'] = dec_lr * self.encoder_lr_scale


class PretrainedTrainer_DecoderFirst_Peaks(PretrainedTrainer_DecoderFirst):
    """
    DecoderFirst variant tuned for 9-channel peaks fine-tuning.

    Differences from the default DecoderFirst:
      - decoder_warmup_epochs = 100  (2× longer linear-probing phase)
        Peaks has 9 correlated directional channels; the randomly initialised
        decoder needs more time to find a good starting point before the encoder
        is unfrozen.
      - encoder_lr_scale = 0.05  (half as aggressive as default 0.1)
        The Peaks SSL pretraining converges to higher loss than DWI, meaning
        the encoder features are less polished. A smaller scale prevents the
        noisy gradient signal from the decoder corrupting them too quickly.
      - warmup_duration_whole_net = 100  (matches the longer phase-1 duration)
    """
    decoder_warmup_epochs: int = 100
    encoder_lr_scale: float = 0.05

    def __init__(self, plans, configuration, fold, dataset_json, use_pretrained_weights=True, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, use_pretrained_weights, device)
        self.warmup_duration_whole_net = 100


class PretrainedTrainerPeaks(PretrainedTrainer):
    """
    PretrainedTrainer with peaks-aware data augmentation.

    Identical to PretrainedTrainer in every way except the augmentation pipeline:
      - Rotation uses PeakSpatialTransform, which applies the rotation matrix R to
        both the voxel sampling grid AND the (x,y,z) vector component channels so
        peak directions stay geometrically consistent with the rotated image.
      - Mirroring uses PeakMirrorTransform, which negates the appropriate vector
        component channels whenever a spatial axis is flipped.
      - All intensity augmentations (noise, blur, brightness, contrast, simulated
        low-resolution, gamma) are removed — they are meaningless for vector fields.

    Use this trainer whenever the input data are 9-channel fiber orientation peaks
    (channel layout: [p0_x, p0_y, p0_z, p1_x, p1_y, p1_z, p2_x, p2_y, p2_z]).

    Usage:
        nnUNetv2_train_pretrained <dataset> 3d_fullres 0 -tr PretrainedTrainerPeaks -p <ptPlans>
        # or equivalently with the --peaks flag when -tr is PretrainedTrainer:
        nnUNetv2_train_pretrained <dataset> 3d_fullres 0 -tr PretrainedTrainer -p <ptPlans> --peaks
    """

    NUM_PEAKS = nnUNetTrainerPeaks.NUM_PEAKS
    NUM_COMPONENTS = nnUNetTrainerPeaks.NUM_COMPONENTS

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        self.print_to_log_file(
            'PretrainedTrainerPeaks: rotation ENABLED via PeakSpatialTransform '
            '(peak vectors rotated consistently with the image grid)'
        )
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes

    @staticmethod
    def get_training_transforms(
            patch_size: Union[np.ndarray, Tuple[int]],
            rotation_for_DA,
            deep_supervision_scales: Union[List, Tuple, None],
            mirror_axes: Tuple[int, ...],
            do_dummy_2d_data_aug: bool,
            use_mask_for_norm: List[bool] = None,
            is_cascaded: bool = False,
            foreground_labels: Union[Tuple[int, ...], List[int]] = None,
            regions: List[Union[List[int], Tuple[int, ...], int]] = None,
            ignore_label: int = None,
    ):
        return nnUNetTrainerPeaks.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales,
            mirror_axes, do_dummy_2d_data_aug, use_mask_for_norm,
            is_cascaded, foreground_labels, regions, ignore_label,
        )
