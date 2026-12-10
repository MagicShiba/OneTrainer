from modules.util.ideogram_text_cache import PROJECTED_TEXT_FEATURES, TEXT_FEATURES

from mgds.PipelineModule import PipelineModule
from mgds.pipelineModuleTypes.RandomAccessPipelineModule import RandomAccessPipelineModule

import torch


class ProjectIdeogramText(PipelineModule, RandomAccessPipelineModule):
    """Project only real tokens, after pruning and before the disk-cache boundary."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def length(self):
        return self._get_previous_length(TEXT_FEATURES)

    def get_inputs(self):
        return [TEXT_FEATURES]

    def get_outputs(self):
        return [PROJECTED_TEXT_FEATURES]

    def get_item(self, variation, index, requested_name=None):
        hidden = self._get_previous_item(variation, TEXT_FEATURES, index)
        with torch.no_grad(), self.model.autocast_context:
            # Match predict's cast before the transformer norm/projection. Keep
            # tokenwise W8A8 on its >16-token kernel, even for tiny captions.
            n = hidden.shape[0]
            hidden = hidden.to(dtype=self.model.train_dtype.torch_dtype())
            if n <= 16:
                hidden = torch.nn.functional.pad(hidden, (0, 0, 0, 17 - n))
            projected = self.model.text_projection_cache(hidden)[:n]
        return {PROJECTED_TEXT_FEATURES: projected}
