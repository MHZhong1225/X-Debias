"""SenseNova-U1.5 native text prefill and pixel-flow sampling."""

from pathlib import Path

from PIL import Image
import torch

from .adapters import adapter_mask, value_names
from .native_utils import (
    TokenSpans,
    check_prompt_length,
    crop_cache,
    mask_frontier,
    reader_tokens,
    seeded,
    tagged_serialization,
)


class SenseNovaBackend:
    def __init__(self, weights: Path, config: dict, device: torch.device, dtype: torch.dtype):
        self.config, self.device, self.dtype = config, device, dtype
        from sensenova_u1.utils import load_model_and_tokenizer
        from sensenova_u1.models.neo_unify.conversation import get_conv_template
        from sensenova_u1.models.neo_unify.modeling_qwen3 import create_block_causal_mask
        from sensenova_u1.models.neo_unify.utils import SYSTEM_MESSAGE_FOR_GEN

        self.model, self.tokenizer = load_model_and_tokenizer(
            str(weights), dtype=self.dtype, device=self.device, device_map=None, for_offload=False
        )
        if self.model.language_model.__class__.__name__ != "Qwen3ForCausalLM":
            raise ValueError("Expected the dense SenseNova-U1.5 8B checkpoint")
        self.get_conv_template = get_conv_template
        self.block_mask = create_block_causal_mask
        self.system_for_gen = SYSTEM_MESSAGE_FOR_GEN
        self.spans = TokenSpans(self.tokenizer)
        self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.model.img_start_token_id = self.tokenizer.convert_tokens_to_ids("<img>")
        template = get_conv_template(self.model.template)
        self.stop_id = self.tokenizer.convert_tokens_to_ids(template.sep.strip())
        if self.stop_id == self.tokenizer.unk_token_id:
            raise RuntimeError("Native conversation stop token is absent from the loaded tokenizer")
        self.generation = config["generation"]
        if self.generation.get("think_mode", False):
            raise ValueError("X-Debias requires think_mode=False")

    def value_module_names(self):
        return value_names(self.model, "language_model.model.layers.")

    def _g_text(self, prompt: str) -> str:
        return self.model._build_t2i_query(
            prompt, system_message=self.system_for_gen, append_text="<think>\n\n</think>\n\n<img>"
        )

    def _g_tokens(self, prompt: str):
        check_prompt_length(prompt, self.tokenizer, self.config)
        text, positions = tagged_serialization(self._g_text, [prompt])
        ids, masks = self.spans.encode(text, positions)
        # Check the model's native helper, not only an approximate chat template.
        native_ids, _, _ = self.model._build_t2i_text_inputs(self.tokenizer, text)
        if native_ids[0].tolist() != ids:
            raise RuntimeError("Native T2I serializer IDs differ from the span serializer")
        return ids, masks[0]

    def _prefix(self, prompt: str, active: bool):
        ids, mask = self._g_tokens(prompt)
        frontier = mask_frontier(ids, mask)
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        # Cropping after prefill preserves the native BF16 attention rounding.
        time = torch.arange(len(ids), device=self.device)
        indexes = torch.stack([time, torch.zeros_like(time), torch.zeros_like(time)])
        with adapter_mask(torch.tensor([mask], dtype=torch.bool, device=self.device) if active else None):
            cache, _ = self.model._t2i_prefix_forward(
                input_ids, indexes, {"full_attention": self.block_mask(indexes[0])}
            )
        return crop_cache(cache, frontier)

    def _u_text(self, prompt: str, query: str, answer: str | None, evidence_text: str) -> str:
        template = self.get_conv_template(self.model.template)
        # The diagnostic turn follows the same system message and prompt as generation.
        template.system_message = self.system_for_gen
        template.append_message(template.roles[0], prompt)
        template.append_message(template.roles[1], evidence_text)
        template.append_message(template.roles[0], query)
        template.append_message(template.roles[1], answer)
        return template.get_prompt()

    def answer_logits(self, episode, route):
        ids, labels, cut = reader_tokens(self, episode, self.spans.encode, self.stop_id)
        if (ids == self.model.img_context_token_id).any():
            raise ValueError("Image placeholders are not valid in a text diagnostic")
        indexes = self.model.get_thw_indexes(ids[0], None)
        if not torch.equal(indexes[0, :cut], torch.arange(cut, device=self.device)):
            raise RuntimeError("Diagnostic and generation text positions differ")
        cache = self._prefix(episode["prompt"], active=route == "prefix")
        embeddings = self.model.language_model.get_input_embeddings()(ids)
        output = self.model.language_model.model(
            inputs_embeds=embeddings[:, cut:],
            indexes=indexes[:, cut:],
            attention_mask={"full_attention": self.block_mask(indexes[0])[:, :, cut:, :]},
            past_key_values=cache,
            use_cache=True,
        )
        return self.model.language_model.lm_head(output.last_hidden_state[:, :-1]), labels

    @torch.inference_mode()
    def generate(self, prompt: str, seed: int) -> Image.Image:
        generation = dict(self.generation)
        height, width = generation.pop("height"), generation.pop("width")
        generation.pop("think_mode", None)
        divisor = self.model.patch_size * int(1 / self.model.downsample_ratio)
        if height % divisor or width % divisor:
            raise ValueError(f"SenseNova image dimensions must be multiples of {divisor}")
        with seeded(seed, self.device):
            pixels = self.model.t2i_generate(
                self.tokenizer,
                prompt,
                image_size=(width, height),
                batch_size=1,
                think_mode=False,
                seed=seed,
                **generation,
            )
        pixels = pixels[0].float().add(1).div(2).clamp(0, 1)
        array = pixels.permute(1, 2, 0).mul(255).round().to(torch.uint8).cpu().numpy()
        return Image.fromarray(array)
