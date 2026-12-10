import torch
import torch.nn.functional as F

from diffusers import Ideogram4Transformer2DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_ideogram4 import LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR


class IdeogramTransformer(Ideogram4Transformer2DModel):
    """The upstream forward with an optional, already normalized/projected text input.

    Keep the raw path (including sampling) upstream-owned. The projected path must
    track the pinned diffusers forward; tests compare outputs and block gradients.
    No modules are replaced, so LoRA targets and saved checkpoint keys stay intact.
    """

    def forward(
            self,
            hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            encoder_hidden_states: torch.Tensor | None,
            position_ids: torch.Tensor,
            segment_ids: torch.Tensor,
            indicator: torch.Tensor,
            attention_kwargs: dict | None = None,
            return_dict: bool = True,
            projected_text_features: torch.Tensor | None = None,
    ):
        if projected_text_features is None:
            return super().forward(
                hidden_states, timestep, encoder_hidden_states, position_ids,
                segment_ids, indicator, attention_kwargs, return_dict,
            )
        if encoder_hidden_states is not None:
            raise ValueError("Pass either raw or projected Ideogram text features, not both")
        if hidden_states.shape[-1] != self.in_channels:
            raise ValueError(f"Expected last dim {self.in_channels}, got {hidden_states.shape[-1]}.")
        if projected_text_features.shape != (*hidden_states.shape[:2], self.hidden_size):
            raise ValueError("Invalid projected Ideogram text feature shape")

        llm_token_mask = (indicator == LLM_TOKEN_INDICATOR).to(hidden_states.dtype).unsqueeze(-1)
        output_image_mask = (indicator == OUTPUT_IMAGE_INDICATOR).to(hidden_states.dtype).unsqueeze(-1)
        hidden_states = hidden_states * output_image_mask
        hidden_states = self.input_proj(hidden_states) * output_image_mask
        t_cond = self.t_embedding(timestep)
        if timestep.dim() == 1:
            t_cond = t_cond.unsqueeze(1)
        adaln_input = F.silu(self.adaln_proj(t_cond))

        # Reapply the role mask: the projection has a bias, but image/pad
        # positions must contribute zero text conditioning, never that bias.
        hidden_states = hidden_states + projected_text_features * llm_token_mask
        hidden_states = hidden_states + self.embed_image_indicator((indicator == OUTPUT_IMAGE_INDICATOR).to(torch.long))
        cos, sin = self.rotary_emb(position_ids)
        image_rotary_emb = (cos.to(hidden_states.dtype), sin.to(hidden_states.dtype))
        attention_mask = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)
        for block in self.layers:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states = self._gradient_checkpointing_func(
                    block, hidden_states, attention_mask, image_rotary_emb, adaln_input,
                )
            else:
                hidden_states = block(hidden_states, attention_mask, image_rotary_emb, adaln_input)
        output = self.final_layer(hidden_states, conditioning=adaln_input)
        return Transformer2DModelOutput(sample=output) if return_dict else (output,)
