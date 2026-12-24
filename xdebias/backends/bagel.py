"""BAGEL text diagnostics and the native packed-cache image sampler."""

from pathlib import Path

import torch

from .adapters import adapter_mask, value_names
from .native_utils import check_prompt_length, seeded, special_ids


class BagelBackend:
    def __init__(self, weights: Path, config: dict, device: torch.device, dtype: torch.dtype):
        self.config, self.device, self.dtype = config, device, dtype
        if dtype != torch.bfloat16:
            raise ValueError("The BAGEL FlashAttention path requires BF16")
        from accelerate import init_empty_weights, load_checkpoint_and_dispatch
        from modeling.autoencoder import load_ae
        from modeling.bagel import (
            Bagel,
            BagelConfig,
            Qwen2Config,
            Qwen2ForCausalLM,
            SiglipVisionConfig,
            SiglipVisionModel,
        )
        from modeling.qwen2 import Qwen2Tokenizer
        from data.data_utils import add_special_tokens
        from inferencer import InterleaveInferencer

        llm_config = Qwen2Config.from_json_file(str(weights / "llm_config.json"))
        llm_config.qk_norm = True
        llm_config.tie_word_embeddings = False
        llm_config.layer_module = "Qwen2MoTDecoderLayer"
        vit_config = SiglipVisionConfig.from_json_file(str(weights / "vit_config.json"))
        vit_config.rope = False
        vit_config.num_hidden_layers -= 1
        self.vae, vae_config = load_ae(local_path=str(weights / "ae.safetensors"))
        model_config = BagelConfig(
            visual_gen=True,
            visual_und=True,
            llm_config=llm_config,
            vit_config=vit_config,
            vae_config=vae_config,
            vit_max_num_patch_per_side=70,
            connector_act="gelu_pytorch_tanh",
            latent_patch_size=2,
            max_latent_size=64,
        )
        with init_empty_weights():
            llm = Qwen2ForCausalLM(llm_config)
            vit = SiglipVisionModel(vit_config)
            model = Bagel(llm, vit, model_config)
            model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)
        checkpoint = str(weights / "ema.safetensors")
        self.model = load_checkpoint_and_dispatch(
            model, checkpoint=checkpoint, device_map={"": str(device)}, dtype=dtype, force_hooks=False
        )
        self.vae.to(device).eval().requires_grad_(False)
        self.tokenizer = Qwen2Tokenizer.from_pretrained(str(weights), local_files_only=True)
        self.tokenizer, self.special, _ = add_special_tokens(self.tokenizer)
        # Both image transforms are used only when conditioning on an input image.
        self.inferencer = InterleaveInferencer(
            self.model,
            self.vae,
            self.tokenizer,
            vae_transform=None,
            vit_transform=None,
            new_token_ids=self.special,
        )
        self.generation = config["generation"]
        if float(self.generation["cfg_img_scale"]) != 1.0:
            raise ValueError("BAGEL text-to-image generation requires cfg_img_scale=1")

    def value_module_names(self):
        return value_names(self.model, "language_model.model.layers.")

    def _prepare_text(self, text: str, context: dict):
        packed, lengths, ropes = self.model.prepare_prompts(
            context["kv_lens"], context["ropes"], [text], self.tokenizer, self.special
        )
        return {key: value.to(self.device) for key, value in packed.items()}, lengths, ropes

    def native_prefix_ids(self, prompt: str) -> list[int]:
        check_prompt_length(prompt, self.tokenizer, self.config)
        packed, _, _ = self._prepare_text(prompt, self.inferencer.init_gen_context())
        return packed["packed_text_ids"].tolist()

    def _text_mask(self, ids: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros_like(ids, dtype=torch.bool)
        mask[1:-1] = True
        for token in set(self.special.values()) | special_ids(self.tokenizer):
            if isinstance(token, int):
                mask[ids == token] = False
        return mask

    def _forward_packed(
        self,
        embeddings: torch.Tensor,
        context: dict,
        *,
        positions,
        query_lens,
        query_indexes,
        key_indexes,
        key_lens,
        mask,
    ):
        kwargs = {"mode": "und"} if self.model.use_moe else {}
        with adapter_mask(mask):
            return self.model.language_model.forward_inference(
                packed_query_sequence=embeddings,
                query_lens=query_lens,
                packed_query_position_ids=positions,
                packed_query_indexes=query_indexes,
                past_key_values=context["past_key_values"],
                key_values_lens=key_lens,
                packed_key_value_indexes=key_indexes,
                update_past_key_values=True,
                is_causal=True,
                **kwargs,
            )

    def _append_text(self, text: str, context: dict, active: bool):
        if context["kv_lens"] == [0]:
            check_prompt_length(text, self.tokenizer, self.config)
        packed, lengths, ropes = self._prepare_text(text, context)
        ids = packed["packed_text_ids"]
        embedding = self.model.language_model.model.embed_tokens(ids)
        output = self._forward_packed(
            embedding,
            context,
            positions=packed["packed_text_position_ids"],
            query_lens=packed["text_token_lens"],
            query_indexes=packed["packed_text_indexes"],
            key_indexes=packed["packed_key_value_indexes"],
            key_lens=packed["key_values_lens"],
            mask=self._text_mask(ids) if active else None,
        )
        return {"past_key_values": output.past_key_values, "kv_lens": lengths, "ropes": ropes}, output

    def answer_logits(self, episode, route):
        context, _ = self._append_text(
            episode["prompt"], self.inferencer.init_gen_context(), route == "prefix"
        )
        context, _ = self._append_text(episode["query"], context, False)
        answer = self.tokenizer.encode(episode["answer"])
        input_ids = torch.tensor([self.special["bos_token_id"], *answer], device=self.device)
        targets = torch.tensor([*answer, self.special["eos_token_id"]], device=self.device)
        n, old, rope = len(input_ids), context["kv_lens"][0], context["ropes"][0]
        output = self._forward_packed(
            self.model.language_model.model.embed_tokens(input_ids),
            context,
            positions=torch.arange(rope, rope + n, device=self.device),
            query_lens=torch.tensor([n], dtype=torch.int, device=self.device),
            query_indexes=torch.arange(old, old + n, device=self.device),
            key_indexes=torch.arange(old, device=self.device),
            key_lens=torch.tensor([old], dtype=torch.int, device=self.device),
            mask=None,
        )
        return self.model.language_model.lm_head(output.packed_query_sequence), targets

    @torch.inference_mode()
    def generate(self, prompt: str, seed: int):
        generation = dict(self.generation)
        height, width = generation.pop("height"), generation.pop("width")
        if height % 16 or width % 16:
            raise ValueError("BAGEL image dimensions must be multiples of 16")
        context, _ = self._append_text(prompt, self.inferencer.init_gen_context(), False)
        # The native latent sampler allocates some tensors on the default device.
        with (
            seeded(seed, self.device),
            torch.device(self.device),
            torch.autocast("cuda", dtype=self.dtype),
        ):
            return self.inferencer.gen_image(
                image_shape=(height, width),
                gen_context=context,
                cfg_text_precontext=self.inferencer.init_gen_context(),
                cfg_img_precontext=context,
                **generation,
            )
