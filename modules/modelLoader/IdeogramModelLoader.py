import os
import traceback

from modules.model.IdeogramModel import IdeogramModel
from modules.modelLoader.GenericFineTuneModelLoader import make_fine_tune_model_loader
from modules.modelLoader.GenericLoRAModelLoader import make_lora_model_loader
from modules.modelLoader.mixin.HFModelLoaderMixin import HFModelLoaderMixin
from modules.modelLoader.mixin.LoRALoaderMixin import LoRALoaderMixin
from modules.module.IdeogramTransformer import IdeogramTransformer
from modules.module.TrainingAdapter import (
    ADAPTER_DISABLED_VALUES,
    DEFAULT_IDEOGRAM_4_6_TRAINING_ADAPTER_FILE,
    DEFAULT_IDEOGRAM_4_6_TRAINING_ADAPTER_REPO,
    TrainingAdapter,
)
from modules.util import huggingface_util
from modules.util.config.TrainConfig import QuantizationConfig
from modules.util.convrot_quant_util import dequantize_entry, dequantize_file, read_quantization_map
from modules.util.enum.DataType import DataType
from modules.util.enum.ModelType import ModelType
from modules.util.ideogram_single_file_util import (
    read_checkpoint_shapes,
    read_safetensors_file,
    text_encoder_key_plan,
    text_encoder_state_dict_to_transformers,
    transformer_config_from_state_dict,
    transformer_key_plan,
    transformer_state_dict_to_diffusers,
    vae_config_from_state_dict,
)
from modules.util.ModelNames import ModelNames
from modules.util.ModelWeightDtypes import ModelWeightDtypes

import torch

from diffusers import (
    AutoencoderKLFlux2,
    FlowMatchEulerDiscreteScheduler,
)
from transformers import AutoTokenizer, Qwen3VLConfig, Qwen3VLModel

import accelerate
import huggingface_hub
from huggingface_hub import hf_hub_download

# the text encoder is stock Qwen3-VL-8B-Instruct: a single-file text encoder has no config of its own, so the
# config (and the tokenizer, when no base repository is given) comes from the public Qwen repo
QWEN3_VL_TEXT_ENCODER_REPO = "Qwen/Qwen3-VL-8B-Instruct"

# prefix a comfy VAE repack may carry in front of the diffusers key layout
_VAE_PREFIXES = ("first_stage_model.", "vae.")


def _sample_keys(keys: list[str], limit: int = 5) -> str:
    shown = ", ".join(keys[:limit])
    return shown + (f" (+{len(keys) - limit} more)" if len(keys) > limit else "")


def _checkpoint_tensor_hook(dequant_spec, rows: tuple[int, int] | None):
    """Rebuild one streamed tensor from what the file actually stores."""
    def hook(value: torch.Tensor, handle) -> torch.Tensor:
        if dequant_spec is not None:
            scale_key, config = dequant_spec
            scale = handle.get_tensor(scale_key)
            # The streaming reader already sliced the codes before this hook. Match its rows in the
            # per-output-row scale as well, but leave a per-tensor scalar scale unchanged.
            if rows is not None and scale.numel() != 1:
                scale = scale.reshape(-1)[rows[0]:rows[1]]
            value = dequantize_entry(value, scale, config, torch.float32)
        return value

    return hook


class IdeogramModelLoader(
    HFModelLoaderMixin,
):
    def __init__(self):
        super().__init__()

    def __load_internal(
            self,
            model: IdeogramModel,
            model_type: ModelType,
            weight_dtypes: ModelWeightDtypes,
            base_model_name: str,
            vae_model_name: str,
            include_unconditional_transformer: bool,
            quantization: QuantizationConfig,
            stream_from_disk: bool,
    ):
        if os.path.isfile(os.path.join(base_model_name, "meta.json")):
            self.__load_diffusers(
                model, model_type, weight_dtypes, base_model_name, vae_model_name, include_unconditional_transformer,
                quantization, stream_from_disk)
        else:
            raise Exception("not an internal model")

    def __load_diffusers(
            self,
            model: IdeogramModel,
            model_type: ModelType,
            weight_dtypes: ModelWeightDtypes,
            base_model_name: str,
            vae_model_name: str,
            include_unconditional_transformer: bool,
            quantization: QuantizationConfig,
            stream_from_disk: bool,
    ):
        model.transformer, model.materialize_fn["transformer"] = self._load_transformer(
            IdeogramTransformer,
            weight_dtypes,
            base_model_name,
            "",
            quantization,
            stream_from_disk=stream_from_disk,
        )
        # the unconditional transformer is frozen and only used for the negative branch of the dual-network CFG at
        # sampling, so it has its own weight dtype independent of the trainable transformer's. It is optional. It uses
        # _load_diffusers_sub_module directly (not _load_transformer) because of its own subfolder and dtype.
        # Ideogram 4.6 ships none: it is distilled to run at guidance 1.0, so there is no negative branch.
        if include_unconditional_transformer and not model_type.is_ideogram_4_6():
            model.unconditional_transformer, model.materialize_fn["unconditional_transformer"] = \
                self._load_diffusers_sub_module(
                    IdeogramTransformer,
                    weight_dtypes.unconditional_transformer,
                    weight_dtypes.train_dtype,
                    base_model_name,
                    "unconditional_transformer",
                    quantization,
                    stream_from_disk=stream_from_disk,
                )
        else:
            if include_unconditional_transformer:
                print("Ideogram 4.6 has no unconditional transformer, sampling will use plain CFG")
            model.unconditional_transformer = None

        model.text_encoder, model.materialize_fn["text_encoder"] = self._load_text_encoder(
            Qwen3VLModel,
            weight_dtypes.text_encoder,
            weight_dtypes.fallback_train_dtype,
            base_model_name,
            "text_encoder",
            stream_from_disk=stream_from_disk,
        )

        model.tokenizer = AutoTokenizer.from_pretrained(
            base_model_name,
            subfolder="tokenizer",
        )

        model.noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            base_model_name,
            subfolder="scheduler",
        )

        model.vae = self._load_vae(
            AutoencoderKLFlux2,
            weight_dtypes.vae,
            weight_dtypes.train_dtype,
            base_model_name,
            vae_model_name,
        )

    # ===== component files (one .safetensors per component) =====
    #
    # Ideogram has no diffusers ``from_single_file`` converter (upstream registers none for it), and its
    # components are three different layouts, so one file cannot be handed to a single pipeline loader.
    # Instead each component resolves on its own: the given file, else the base repository's subfolder.
    # Only components actually given as files pay a conversion cost.

    @staticmethod
    def _is_single_file(name: str) -> bool:
        return bool(name) and name.lower().endswith(".safetensors")

    @staticmethod
    def _resolve_single_file(name: str) -> str:
        if os.path.isfile(name):
            return name
        hub = huggingface_util.split_hub_path(name)
        if hub is None or not hub[1]:
            raise ValueError(
                f"'{name}' is neither a local file nor an 'org/repo/file.safetensors' reference"
            )
        return hf_hub_download(repo_id=hub[0], filename=hub[1])

    @staticmethod
    def _uses_component_files(model_names: ModelNames) -> bool:
        # a file anywhere, or any per-component override: the diffusers path below reads only the base
        # repository, so an override given there would otherwise be silently ignored
        return (
            any(
                IdeogramModelLoader._is_single_file(name) for name in (
                    model_names.base_model,
                    model_names.transformer_model,
                    model_names.text_encoder_model,
                    model_names.vae_model,
                )
            )
            or bool(model_names.transformer_model)
            or bool(model_names.text_encoder_model)
            or bool(model_names.vae_model)
        )

    @staticmethod
    def _base_is_source(base_model_name: str) -> bool:
        """Whether the base model can supply the components that were not given as files."""
        return bool(base_model_name) and not IdeogramModelLoader._is_single_file(base_model_name)

    @staticmethod
    def __assign_state_dict(module, state_dict: dict, label: str, ignore_missing_prefixes: tuple[str, ...] = ()):
        # assign=True drops the checkpoint tensors straight into the meta module, so no second full copy of
        # the weights is ever built; strict=False only so the two lists can be reported together with names
        missing, unexpected = module.load_state_dict(state_dict, strict=False, assign=True)

        unexpected = [key for key in unexpected if not key.startswith(ignore_missing_prefixes)]
        missing = [key for key in missing if not key.startswith(ignore_missing_prefixes)]
        if unexpected:
            raise ValueError(f"{label} checkpoint has tensors the model does not have: {_sample_keys(unexpected)}")
        if missing:
            raise ValueError(f"{label} checkpoint is missing tensors: {_sample_keys(missing)}")

    def __read_component(self, path: str, label: str) -> dict[str, torch.Tensor]:
        """Resolve, read and dequantize one component file; the status lines are shared by all three."""
        path = self._resolve_single_file(path)
        print(f"Loading {label} from {path}")

        state_dict, dequantized = dequantize_file(path, torch.bfloat16)
        if dequantized:
            print(f"  - dequantized {dequantized} convrot quantized modules")
        return state_dict

    def __load_transformer_file(
            self,
            path: str,
            dtype: DataType,
            train_dtype: DataType,
            quantization: QuantizationConfig,
    ) -> IdeogramTransformer:
        state_dict = self.__read_component(path, "transformer")

        state_dict, dropped_reference = transformer_state_dict_to_diffusers(state_dict)
        if dropped_reference:
            print(
                f"  - ignored {dropped_reference} reference-image tensors (text-to-image training only)"
            )

        config = transformer_config_from_state_dict(state_dict)
        with accelerate.init_empty_weights():
            transformer = IdeogramTransformer(**config)
        self.__assign_state_dict(transformer, state_dict, "transformer")
        # the checkpoint tensors now live in the module; dropping the dict lets a quantizing pass below free them
        del state_dict

        return self._convert_diffusers_sub_module_to_dtype(transformer, dtype, train_dtype, quantization)

    def __load_transformer_streamed(
            self,
            path: str,
            dtype: DataType,
            train_dtype: DataType,
            quantization: QuantizationConfig,
    ):
        # Same conversion as above, but planned from the file header and applied one tensor at a time while the
        # skeleton is filled: neither the bf16 checkpoint nor its dequantized form is ever fully resident.
        path = self._resolve_single_file(path)
        print(f"Streaming transformer from {path}")

        shapes = read_checkpoint_shapes(path)
        with accelerate.init_empty_weights():
            transformer = IdeogramTransformer(**transformer_config_from_state_dict(shapes))
        self._prepare_streamed_skeleton(transformer, dtype, [], quantization)

        key_map, row_ranges, dropped_reference = transformer_key_plan(shapes)
        if dropped_reference:
            print(
                f"  - ignored {dropped_reference} reference-image tensors (text-to-image training only)"
            )

        return self._finish_sub_module_load(
            transformer, dtype, train_dtype, [], dict.fromkeys(key_map, path),
            source_key_map=key_map,
            quantization=quantization,
            tensor_hooks=self.__tensor_hooks(path, key_map, row_ranges),
            tensor_slices=row_ranges,
        )

    @staticmethod
    def __tensor_hooks(path: str, key_map: dict[str, str], row_ranges: dict[str, tuple[int, int]]):
        """Per-key rebuilds the streaming reader applies after it reads the raw tensor.

        Quantized weights need their scale read alongside and dequantization applied. For fused qkv the
        generic reader pre-slices the codes; only the matching scale rows still need slicing here.
        """
        quantized = read_quantization_map(path)
        hooks = {}
        for target, source in key_map.items():
            spec = quantized.get(source)
            if spec is not None:
                hooks[target] = _checkpoint_tensor_hook(spec, row_ranges.get(target))
        return hooks

    def __load_text_encoder_file(
            self,
            path: str,
            dtype: DataType,
            train_dtype: DataType,
    ) -> Qwen3VLModel:
        state_dict = self.__read_component(path, "text encoder")
        state_dict = {
            key: value for key, value in text_encoder_state_dict_to_transformers(state_dict).items()
            if not key.startswith("visual.")
        }

        config = Qwen3VLConfig.from_pretrained(
            QWEN3_VL_TEXT_ENCODER_REPO,
            token=huggingface_hub.get_token(),
        )
        with accelerate.init_empty_weights():
            text_encoder = Qwen3VLModel(config)
        # Text-only repacks need no vision tower. Remove it rather than leaving uninitialized meta weights
        # that would fail on a later .to(device), and keep missing language weights subject to strict checks.
        text_encoder.visual = None
        self.__assign_state_dict(text_encoder, state_dict, "text encoder")
        # the checkpoint tensors now live in the module; dropping the dict lets a quantizing pass below free them
        del state_dict

        return self._convert_transformers_sub_module_to_dtype(text_encoder, dtype, train_dtype)

    def __load_text_encoder_streamed(
            self,
            path: str,
            dtype: DataType,
            train_dtype: DataType,
    ):
        path = self._resolve_single_file(path)
        print(f"Streaming text encoder from {path}")

        shapes = read_checkpoint_shapes(path)
        key_map = {
            target: source for target, source in text_encoder_key_plan(shapes.keys()).items()
            if not target.startswith("visual.")
        }

        config = Qwen3VLConfig.from_pretrained(
            QWEN3_VL_TEXT_ENCODER_REPO,
            token=huggingface_hub.get_token(),
        )
        with accelerate.init_empty_weights():
            text_encoder = Qwen3VLModel(config)
        text_encoder.visual = None
        self._prepare_streamed_skeleton(text_encoder, dtype, [])

        # All remaining text weights must be present; there is no meta vision tower to exempt.
        return self._finish_sub_module_load(
            text_encoder, dtype, train_dtype, [], dict.fromkeys(key_map, path),
            source_key_map=key_map,
            tensor_hooks=self.__tensor_hooks(path, key_map, {}),
        )

    def __load_vae_file(
            self,
            path: str,
            base_model_name: str,
            dtype: DataType,
            train_dtype: DataType,
    ) -> AutoencoderKLFlux2:
        state_dict = self.__read_component(path, "VAE")
        for prefix in _VAE_PREFIXES:
            if state_dict and all(key.startswith(prefix) for key in state_dict):
                state_dict = {key[len(prefix):]: value for key, value in state_dict.items()}
                break

        if self._base_is_source(base_model_name):
            # the base repository still owns the VAE config; the file only replaces the weights
            config = AutoencoderKLFlux2.load_config(base_model_name, subfolder="vae")
            with accelerate.init_empty_weights():
                vae = AutoencoderKLFlux2.from_config(config)
        else:
            with accelerate.init_empty_weights():
                vae = AutoencoderKLFlux2(**vae_config_from_state_dict(state_dict))

        self.__assign_state_dict(vae, state_dict, "VAE")

        return self._convert_diffusers_sub_module_to_dtype(vae, dtype, train_dtype)

    def __load_component_files(
            self,
            model: IdeogramModel,
            model_type: ModelType,
            weight_dtypes: ModelWeightDtypes,
            model_names: ModelNames,
            quantization: QuantizationConfig,
            stream_from_disk: bool,
    ):
        base_model_name = model_names.base_model
        base_is_source = self._base_is_source(base_model_name)

        if weight_dtypes.transformer.is_gguf():
            raise ValueError("GGUF checkpoints are not supported for Ideogram")

        # transformer: explicit file, else explicit diffusers source, else the base model itself
        if self._is_single_file(model_names.transformer_model) or (
                self._is_single_file(base_model_name) and not model_names.transformer_model):
            transformer_source = model_names.transformer_model or base_model_name
            if stream_from_disk:
                model.transformer, model.materialize_fn["transformer"] = self.__load_transformer_streamed(
                    transformer_source,
                    weight_dtypes.transformer,
                    weight_dtypes.train_dtype,
                    quantization,
                )
            else:
                model.transformer = self.__load_transformer_file(
                    transformer_source,
                    weight_dtypes.transformer,
                    weight_dtypes.train_dtype,
                    quantization,
                )
                model.materialize_fn["transformer"] = None
        elif model_names.transformer_model:
            model.transformer, model.materialize_fn["transformer"] = self._load_diffusers_sub_module(
                IdeogramTransformer,
                weight_dtypes.transformer,
                weight_dtypes.train_dtype,
                model_names.transformer_model,
                None,
                quantization,
                stream_from_disk=stream_from_disk,
            )
        elif base_is_source:
            model.transformer, model.materialize_fn["transformer"] = self._load_transformer(
                IdeogramTransformer,
                weight_dtypes,
                base_model_name,
                "",
                quantization,
                stream_from_disk=stream_from_disk,
            )
        else:
            raise ValueError("no transformer source: set a base model or a transformer file")

        # text encoder
        text_encoder_source = model_names.text_encoder_model or (base_model_name if base_is_source else "")
        if self._is_single_file(text_encoder_source):
            if stream_from_disk:
                model.text_encoder, model.materialize_fn["text_encoder"] = self.__load_text_encoder_streamed(
                    text_encoder_source,
                    weight_dtypes.text_encoder,
                    weight_dtypes.fallback_train_dtype,
                )
            else:
                model.text_encoder = self.__load_text_encoder_file(
                    text_encoder_source,
                    weight_dtypes.text_encoder,
                    weight_dtypes.fallback_train_dtype,
                )
                model.materialize_fn["text_encoder"] = None
        elif text_encoder_source:
            model.text_encoder, model.materialize_fn["text_encoder"] = self._load_text_encoder(
                Qwen3VLModel,
                weight_dtypes.text_encoder,
                weight_dtypes.fallback_train_dtype,
                text_encoder_source,
                "" if text_encoder_source != base_model_name else "text_encoder",
                stream_from_disk=stream_from_disk,
            )
        else:
            raise ValueError(
                "no text encoder source: set a text encoder file, or a base model that contains one"
            )

        # tokenizer: a repository base owns one; a from-files run falls back to the public Qwen repo the
        # text encoder is taken from
        if base_is_source:
            model.tokenizer = AutoTokenizer.from_pretrained(base_model_name, subfolder="tokenizer")
        elif model_names.text_encoder_model and not self._is_single_file(model_names.text_encoder_model):
            model.tokenizer = AutoTokenizer.from_pretrained(model_names.text_encoder_model)
        else:
            model.tokenizer = AutoTokenizer.from_pretrained(
                QWEN3_VL_TEXT_ENCODER_REPO,
                token=huggingface_hub.get_token(),
            )

        # scheduler: training samples the flow-matching timestep itself and the sampler overrides the sigmas,
        # so without a repository to read the config from the defaults are all that is ever used
        if base_is_source:
            model.noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
                base_model_name,
                subfolder="scheduler",
            )
        else:
            model.noise_scheduler = FlowMatchEulerDiscreteScheduler()

        # unconditional transformer: only a 4.0 repository ships one; 4.6 is distilled to run at guidance 1.0
        # and its single-file releases contain no unconditional transformer either
        if model_names.include_unconditional_transformer and base_is_source and not model_type.is_ideogram_4_6():
            model.unconditional_transformer, model.materialize_fn["unconditional_transformer"] = \
                self._load_diffusers_sub_module(
                    IdeogramTransformer,
                    weight_dtypes.unconditional_transformer,
                    weight_dtypes.train_dtype,
                    base_model_name,
                    "unconditional_transformer",
                    quantization,
                    stream_from_disk=stream_from_disk,
                )
        else:
            if model_names.include_unconditional_transformer and not model_type.is_ideogram_4_6():
                print("no unconditional transformer available from component files, sampling will use plain CFG")
            model.unconditional_transformer = None

        # vae
        vae_source = model_names.vae_model or (base_model_name if base_is_source else "")
        if self._is_single_file(vae_source):
            model.vae = self.__load_vae_file(
                vae_source,
                base_model_name,
                weight_dtypes.vae,
                weight_dtypes.train_dtype,
            )
        elif vae_source:
            model.vae = self._load_vae(
                AutoencoderKLFlux2,
                weight_dtypes.vae,
                weight_dtypes.train_dtype,
                base_model_name,
                model_names.vae_model,
            )
        else:
            raise ValueError("no VAE source: set a VAE file, or a base model that contains one")

    def __load_safetensors(
            self,
            model: IdeogramModel,
            model_type: ModelType,
            weight_dtypes: ModelWeightDtypes,
            base_model_name: str,
            quantization: QuantizationConfig,
    ):
        raise NotImplementedError(
            "Loading a single-file safetensors model for Ideogram is not supported. "
            "Set the .safetensors file under 'Base Model' instead."
        )

    def load(
            self,
            model: IdeogramModel,
            model_type: ModelType,
            model_names: ModelNames,
            weight_dtypes: ModelWeightDtypes,
            quantization: QuantizationConfig,
            stream_from_disk: bool = False,
    ):
        # a component given as a file, or any per-component override, routes through the per-component
        # loader; a plain diffusers repository (or a local diffusers folder) still takes the original path
        # below. The branches are exclusive: falling back from a failed component load would only replace
        # its error with a misleading "not a diffusers checkpoint" one.
        if self._uses_component_files(model_names):
            self.__load_component_files(
                model, model_type, weight_dtypes, model_names, quantization, stream_from_disk,
            )
        else:
            stacktraces = []

            for load_attempt in (
                lambda: self.__load_internal(
                    model, model_type, weight_dtypes, model_names.base_model, model_names.vae_model,
                    model_names.include_unconditional_transformer, quantization, stream_from_disk,
                ),
                lambda: self.__load_diffusers(
                    model, model_type, weight_dtypes, model_names.base_model, model_names.vae_model,
                    model_names.include_unconditional_transformer, quantization, stream_from_disk,
                ),
                lambda: self.__load_safetensors(
                    model, model_type, weight_dtypes, model_names.base_model, quantization,
                ),
            ):
                try:
                    load_attempt()
                    break
                except Exception:
                    stacktraces.append(traceback.format_exc())
            else:
                for stacktrace in stacktraces:
                    print(stacktrace)
                raise Exception("could not load model: " + model_names.base_model)

        self.__load_training_adapter(model, model_type, model_names.training_adapter_model)

    def __load_training_adapter(self, model: IdeogramModel, model_type: ModelType, adapter_path: str):
        adapter_path = (adapter_path or "").strip()

        if adapter_path.lower() in ADAPTER_DISABLED_VALUES:
            print("Training adapter disabled, training on the distilled checkpoint alone")
            return

        is_default = not adapter_path
        if is_default:
            if not model_type.is_ideogram_4_6():
                return
            # 4.6 is a 12-step distill: training on it without the adapter undershoots badly, so the
            # adapter is treated as part of the model and fetched by default instead of being left to
            # the user. It is a few MB, and it is only ever a runtime wrapper, never trained or saved.
            print("No training adapter set, using the default Ideogram 4.6 training adapter")
            adapter_path = DEFAULT_IDEOGRAM_4_6_TRAINING_ADAPTER_REPO

        try:
            path = self._resolve_training_adapter(adapter_path)
        except ValueError:
            if not is_default:
                raise
            # an explicit reference is the user's call and must fail loudly; the default one is a
            # convenience, so a failed download (offline, no token for a gated mirror) only warns
            print(
                "WARNING: could not download the default training adapter, continuing without it. "
                "4.6 trains noticeably worse on the distilled checkpoint alone; set 'Training Adapter' "
                "to a local .safetensors file, or to 'none' to silence this."
            )
            return

        print(f"Loading training adapter from {path}")
        state_dict = read_safetensors_file(path)
        model.training_adapter = TrainingAdapter(model.transformer, state_dict)
        print(
            f"  - {len(model.training_adapter)} layers adapted, active while training and off while sampling"
        )

    @staticmethod
    def _resolve_training_adapter(name: str) -> str:
        """A local .safetensors file, or a Hub reference.

        ``org/repo`` names the repository and pulls its default adapter file; ``org/repo/file.safetensors``
        and the matching https URL pull that file. A local path is always used as given.
        """
        if os.path.isfile(name):
            return name

        hub = huggingface_util.split_hub_path(name)
        if hub is None:
            raise ValueError(
                f"The training adapter '{name}' is neither an existing .safetensors file nor a Hub "
                "reference ('org/repo' or 'org/repo/file.safetensors')."
            )

        repo_id, filename = hub
        filename = filename or DEFAULT_IDEOGRAM_4_6_TRAINING_ADAPTER_FILE
        if not filename.lower().endswith(".safetensors"):
            raise ValueError(f"The training adapter must be a .safetensors file, not '{filename}'.")

        print(f"Downloading training adapter {repo_id}/{filename} if it is not cached")
        try:
            return hf_hub_download(repo_id=repo_id, filename=filename)
        except Exception as e:
            raise ValueError(
                f"Could not get the training adapter '{repo_id}/{filename}': {e}\n"
                "Point 'Training Adapter' at a local .safetensors file, or set it to 'none' to train "
                "without the adapter (4.6 then trains on the distilled checkpoint alone)."
            ) from e


class IdeogramLoRALoader(
    LoRALoaderMixin
):
    def __init__(self):
        super().__init__()

    def load(
            self,
            model: IdeogramModel,
            model_names: ModelNames,
    ):
        return self._load(model, model_names)


IdeogramLoRAModelLoader = make_lora_model_loader(
    model_spec_map={
        ModelType.IDEOGRAM_4: "resources/sd_model_spec/ideogram_4-lora.json",
        ModelType.IDEOGRAM_4_6: "resources/sd_model_spec/ideogram_4_6-lora.json",
    },
    model_class=IdeogramModel,
    model_loader_class=IdeogramModelLoader,
    lora_loader_class=IdeogramLoRALoader,
    embedding_loader_class=None,
)

IdeogramFineTuneModelLoader = make_fine_tune_model_loader(
    model_spec_map={
        ModelType.IDEOGRAM_4: "resources/sd_model_spec/ideogram_4.json",
        ModelType.IDEOGRAM_4_6: "resources/sd_model_spec/ideogram_4_6.json",
    },
    model_class=IdeogramModel,
    model_loader_class=IdeogramModelLoader,
    embedding_loader_class=None,
)
