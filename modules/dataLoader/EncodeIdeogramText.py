from mgds.pipelineModules.EncodeIdeogramText import EncodeIdeogramText as MgdsEncodeIdeogramText

import torch

from diffusers import Ideogram4Pipeline


class EncodeIdeogramText(MgdsEncodeIdeogramText):
    """Avoid running Qwen over 2048 tokens for each short cached caption."""

    def get_item(self, variation: int, index: int, requested_name: str = None) -> dict:
        tokens = self._get_previous_item(variation, self.tokens_name, index)
        mask = self._get_previous_item(variation, self.tokens_attention_mask_in_name, index)
        # Ideogram uses right padding. Bucket lengths to limit kernel shape
        # proliferation, while preserving all real tokens and their positions.
        length = max(1, int(mask.sum().item()))
        length = min(tokens.shape[0], (length + 63) // 64 * 64)
        tokens = tokens[:length].unsqueeze(0)
        mask = mask[:length].unsqueeze(0)
        with self._all_contexts(self.autocast_contexts):
            position_ids = torch.arange(length, device=tokens.device).unsqueeze(0)
            selected = Ideogram4Pipeline._get_text_encoder_hidden_states(
                self.text_encoder, tokens, mask.to(dtype=self.dtype), position_ids,
            )
            # Preserve the upstream [hidden dim, layer] interleaving.
            hidden = torch.stack(selected, dim=0).permute(1, 2, 3, 0).reshape(1, length, -1)
        return {
            self.tokens_name: tokens.squeeze(0),
            self.tokens_attention_mask_out_name: mask.squeeze(0),
            self.hidden_state_out_name: hidden.squeeze(0),
        }
