import os

from modules.dataLoader.BaseDataLoader import BaseDataLoader
from modules.dataLoader.EncodeIdeogramText import EncodeIdeogramText
from modules.dataLoader.mixin.DataLoaderText2ImageMixin import DataLoaderText2ImageMixin
from modules.dataLoader.ProjectIdeogramText import ProjectIdeogramText
from modules.model.IdeogramModel import PROMPT_MAX_LENGTH, IdeogramModel
from modules.modelSetup.BaseIdeogramSetup import BaseIdeogramSetup
from modules.util import factory
from modules.util.config.TrainConfig import TrainConfig
from modules.util.enum.ModelType import ModelType
from modules.util.ideogram_text_cache import (
    PROJECTED_TEXT_FEATURES,
    TEXT_FEATURES,
    create_projection_snapshot,
    projection_cache_reason,
)
from modules.util.TrainProgress import TrainProgress

from mgds.pipelineModules.DecodeTokens import DecodeTokens
from mgds.pipelineModules.DecodeVAE import DecodeVAE
from mgds.pipelineModules.EncodeIdeogramText import EncodeIdeogramText as MgdsEncodeIdeogramText
from mgds.pipelineModules.EncodeVAE import EncodeVAE
from mgds.pipelineModules.PadMaskedTokens import PadMaskedTokens
from mgds.pipelineModules.PruneMaskedTokens import PruneMaskedTokens
from mgds.pipelineModules.RescaleImageChannels import RescaleImageChannels
from mgds.pipelineModules.SampleVAEDistribution import SampleVAEDistribution
from mgds.pipelineModules.SaveImage import SaveImage
from mgds.pipelineModules.SaveText import SaveText
from mgds.pipelineModules.ScaleImage import ScaleImage
from mgds.pipelineModules.Tokenize import Tokenize

import torch


@factory.register(BaseDataLoader, ModelType.IDEOGRAM_4_6)
@factory.register(BaseDataLoader, ModelType.IDEOGRAM_4)
class IdeogramBaseDataLoader(
    BaseDataLoader,
    DataLoaderText2ImageMixin,
):
    def _preparation_modules(self, config: TrainConfig, model: IdeogramModel):
        rescale_image = RescaleImageChannels(image_in_name='image', image_out_name='image', in_range_min=0, in_range_max=1, out_range_min=-1, out_range_max=1)
        encode_image = EncodeVAE(in_name='image', out_name='latent_image_distribution', vae=model.vae, autocast_contexts=[model.autocast_context], dtype=model.train_dtype.torch_dtype())
        image_sample = SampleVAEDistribution(in_name='latent_image_distribution', out_name='latent_image', mode='mean')
        downscale_mask = ScaleImage(in_name='mask', out_name='latent_mask', factor=0.125)

        # Ideogram wraps each prompt in the Qwen chat template (mirrors Ideogram4Pipeline.encode_prompt / encode_text).
        # EncodeIdeogramText uses a plain arange for RoPE positions, and encode_text left-aligns by reading [:, :n],
        # both of which require the real tokens to come first — relies on the tokenizer's default right-padding.
        tokenize_prompt = Tokenize(
            in_name='prompt', tokens_out_name='tokens', mask_out_name='tokens_mask',
            tokenizer=model.tokenizer, max_token_length=PROMPT_MAX_LENGTH,
            apply_chat_template=lambda prompt: [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            apply_chat_template_kwargs={'add_generation_prompt': True},
        )
        # Only cached samples can have variable sequence lengths: the uncached
        # path needs fixed shapes for the default batch collator.
        encoder_class = EncodeIdeogramText if config.latent_caching else MgdsEncodeIdeogramText
        encode_prompt = encoder_class(
            tokens_name='tokens', tokens_attention_mask_in_name='tokens_mask',
            hidden_state_out_name='text_encoder_hidden_state', tokens_attention_mask_out_name='tokens_mask',
            text_encoder=model.text_encoder, autocast_contexts=[model.autocast_context], dtype=model.train_dtype.torch_dtype(),
        )
        prune_masked_tokens = PruneMaskedTokens(tokens_name='tokens', tokens_mask_name='tokens_mask', hidden_state_name='text_encoder_hidden_state')

        modules = [rescale_image, encode_image, image_sample]
        if config.masked_training or config.model_type.has_mask_input():
            modules.append(downscale_mask)
        modules += [tokenize_prompt, encode_prompt]

        if config.latent_caching:
            modules.append(prune_masked_tokens)
            if model.text_projection_cache is not None:
                modules.append(ProjectIdeogramText(model))

        return modules

    def _cache_modules(self, config: TrainConfig, model: IdeogramModel, model_setup: BaseIdeogramSetup):
        image_split_names = ['latent_image', 'original_resolution', 'crop_offset']

        if config.masked_training or config.model_type.has_mask_input():
            image_split_names.append('latent_mask')

        image_aggregate_names = ['crop_resolution', 'image_path']

        feature_name = PROJECTED_TEXT_FEATURES if model.text_projection_cache is not None else TEXT_FEATURES
        text_split_names = []

        sort_names = image_aggregate_names + image_split_names + [
            'prompt', 'tokens', 'tokens_mask', feature_name,
            'concept'
        ]

        text_split_names += ['tokens', 'tokens_mask', feature_name]

        return self._cache_modules_from_names(
            model, model_setup,
            image_split_names=image_split_names,
            image_aggregate_names=image_aggregate_names,
            text_split_names=text_split_names,
            sort_names=sort_names,
            config=config,
            text_caching=True,
        )

    def _output_modules(self, config: TrainConfig, model: IdeogramModel, model_setup: BaseIdeogramSetup):
        feature_name = PROJECTED_TEXT_FEATURES if model.text_projection_cache is not None else TEXT_FEATURES
        pad_masked_tokens = PadMaskedTokens(tokens_name='tokens', tokens_mask_name='tokens_mask', hidden_state_name=feature_name, max_length=PROMPT_MAX_LENGTH)

        output_names = [
            'image_path', 'latent_image',
            'prompt',
            'tokens',
            'tokens_mask',
            'original_resolution', 'crop_resolution', 'crop_offset',
        ]

        if config.masked_training or config.model_type.has_mask_input():
            output_names.append('latent_mask')

        output_names.append(feature_name)

        output_module_list = self._output_modules_from_out_names(
            model, model_setup,
            output_names=output_names,
            config=config,
            use_conditioning_image=False,
            vae=model.vae,
            autocast_context=[model.autocast_context],
            train_dtype=model.train_dtype,
        )

        if config.latent_caching:
            output_module_list = [pad_masked_tokens] + output_module_list

        return output_module_list

    def _debug_modules(self, config: TrainConfig, model: IdeogramModel):
        debug_dir = os.path.join(config.debug_dir, "dataloader")

        def before_save_fun():
            model.materialize("vae")

        decode_image = DecodeVAE(in_name='latent_image', out_name='decoded_image', vae=model.vae, autocast_contexts=[model.autocast_context], dtype=model.train_dtype.torch_dtype())
        upscale_mask = ScaleImage(in_name='latent_mask', out_name='decoded_mask', factor=8)
        decode_prompt = DecodeTokens(in_name='tokens', out_name='decoded_prompt', tokenizer=model.tokenizer)
        save_image = SaveImage(image_in_name='decoded_image', original_path_in_name='image_path', path=debug_dir, in_range_min=-1, in_range_max=1, before_save_fun=before_save_fun)
        save_mask = SaveImage(image_in_name='decoded_mask', original_path_in_name='image_path', path=debug_dir, in_range_min=0, in_range_max=1, before_save_fun=before_save_fun)
        save_prompt = SaveText(text_in_name='decoded_prompt', original_path_in_name='image_path', path=debug_dir, before_save_fun=before_save_fun)

        modules = []

        modules.append(decode_image)
        modules.append(save_image)

        if config.masked_training or config.model_type.has_mask_input():
            modules.append(upscale_mask)
            modules.append(save_mask)

        modules.append(decode_prompt)
        modules.append(save_prompt)

        return modules

    def _create_dataset(
            self,
            config: TrainConfig,
            model: IdeogramModel,
            model_setup: BaseIdeogramSetup,
            train_progress: TrainProgress,
            is_validation: bool = False,
    ):
        # setup_model has already expanded the user's effective filters and
        # installed PEFT adapters. Check once before any cache is opened, even
        # on a cache hit; train/validation share the same frozen snapshot.
        if not model.text_projection_cache_checked:
            reason = projection_cache_reason(model, config)
            if reason is None:
                model.text_projection_cache = create_projection_snapshot(model)
                print('Ideogram text cache: frozen norm+projection, '
                      f'{model.transformer.config.llm_features_dim} -> {model.transformer.hidden_size} features/token')
            else:
                print(f'Ideogram text cache: raw encoder features ({reason})')
            model.text_projection_cache_checked = True
        if config.model_type.is_ideogram_4_6() and config.text_encoder.dropout_probability > 0 and model.empty_text_features is None:
            # Cache hits skip prepare_text_caching, but dropout still needs the
            # actual empty chat prompt, not zero features or a truncated caption.
            model_setup.prepare_text_caching(model, config)
            with torch.no_grad(), model.autocast_context:
                features, _ = model.encode_text(model_setup.train_device, text='')
                model.empty_text_features = features[0].detach().cpu()
                if model.text_projection_cache is not None:
                    hidden = features[0].to(dtype=model.train_dtype.torch_dtype())
                    n = hidden.shape[0]
                    if n <= 16:
                        hidden = torch.nn.functional.pad(hidden, (0, 0, 0, 17 - n))
                    model.empty_projected_text_features = model.text_projection_cache(hidden)[:n].detach().cpu()
            if model.text_projection_cache is not None:
                model.text_projection_cache.to(device='cpu')
        return DataLoaderText2ImageMixin._create_dataset(self,
            config, model, model_setup, train_progress, is_validation,
            aspect_bucketing_quantization=64,
        )
