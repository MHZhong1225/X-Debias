"""VILA-U native Vicuna prefill and residual-quantized image sampling."""

import inspect
from pathlib import Path

from PIL import Image
import torch

from .adapters import adapter_mask, value_names
from .native_utils import (
    TokenSpans,
    check_prompt_length,
    mask_frontier,
    reader_tokens,
    replaced_method,
    seeded,
    tagged_serialization,
)


class VilaUBackend:
    def __init__(self, weights: Path, config: dict, device: torch.device, dtype: torch.dtype):
        self.config, self.device, self.dtype = config, device, dtype
        import vila_u as vila
        from transformers.generation.utils import GenerationMixin
        from transformers.models.llama.modeling_llama import LlamaModel

        if (
            "vision_tower" not in inspect.signature(GenerationMixin.generate).parameters
            or "seqlens_in_batch" not in inspect.signature(LlamaModel.forward).parameters
        ):
            raise RuntimeError("VILA-U requires the matching transformers_replace modules")
        from vila_u import conversation as conversation_lib
        from vila_u.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN
        from vila_u.mm_utils import tokenizer_image_token
        from vila_u.model.multimodal_encoder.rqvaesigliptransformer.rqvaesiglip.siglip import SiglipModel
        from vila_u.utils.tokenizer import tokenize_conversation

        # The native vision tower otherwise looks up an unpinned SigLIP config on the Hub.
        def local_siglip_config(_model_id):
            return SiglipModel.config_class.from_json_file(config["siglip_config"])

        with replaced_method(SiglipModel.config_class, "from_pretrained", staticmethod(local_siglip_config)):
            self.model = vila.load(
                str(weights), model_dtype=dtype, device_map={"": str(device)}, device=str(device)
            )
        self.tokenizer = self.model.tokenizer
        self.spans = TokenSpans(self.tokenizer)
        self.conversation = conversation_lib
        self.image_token = DEFAULT_IMAGE_TOKEN
        self.image_start = DEFAULT_IM_START_TOKEN
        self.tokenizer_image_token = tokenizer_image_token
        self.tokenize_conversation = tokenize_conversation
        self.generation = config["generation"]
        if getattr(self.model.llm.config, "pretraining_tp", 1) != 1:
            raise ValueError(
                "pretraining_tp must be 1: tensor-sliced F.linear bypasses module-level Value adapters"
            )

    def value_module_names(self):
        return value_names(self.model, "llm.model.layers.")

    def _g_text(self, prompt: str) -> str:
        conv = self.conversation.default_conversation.copy()
        conv.messages = []
        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], None)
        return conv.get_prompt() + " " + self.image_start

    def _tokens(self, text: str, spans: list[tuple[int, int]]):
        if self.image_token in text:
            raise ValueError("Image placeholders are not valid in a text diagnostic")
        ids, masks = self.spans.encode(text, spans)
        native = self.tokenizer_image_token(text, self.tokenizer)
        if ids != native:
            raise RuntimeError("VILA-U image-placeholder tokenization differs from native serialization")
        return ids, masks

    def _g_tokens(self, prompt: str):
        check_prompt_length(prompt, self.tokenizer, self.config)
        prompt = prompt.strip()  # Native tokenize_conversation explicitly strips content.
        text, positions = tagged_serialization(self._g_text, [prompt])
        ids, masks = self._tokens(text, positions)
        native = self.tokenize_conversation(
            [{"from": "human", "value": prompt}],
            self.tokenizer,
            add_generation_prompt=True,
            image_generation=True,
        ).tolist()
        if native != ids:
            raise RuntimeError("Native image-generation prefix differs from reconstructed template")
        return ids, masks[0]

    def _llm_forward(self, *, ids=None, embeddings=None, cache=None, old_length=0, mask=None):
        length = ids.shape[1] if ids is not None else embeddings.shape[1]
        with adapter_mask(mask):
            return self.model.llm.model(
                input_ids=ids,
                inputs_embeds=embeddings,
                attention_mask=torch.ones(1, old_length + length, dtype=torch.bool, device=self.device),
                position_ids=torch.arange(old_length, old_length + length, device=self.device).unsqueeze(0),
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )

    def _prefix(self, prompt: str, active: bool):
        ids, mask = self._g_tokens(prompt)
        frontier = mask_frontier(ids, mask)
        ids, mask = ids[:frontier], mask[:frontier]
        output = self._llm_forward(
            ids=torch.tensor([ids], dtype=torch.long, device=self.device),
            mask=torch.tensor([mask], dtype=torch.bool, device=self.device) if active else None,
        )
        return output.past_key_values

    def _u_text(self, prompt: str, query: str, answer: str | None, evidence: str):
        conv = self.conversation.default_conversation.copy()
        conv.messages = []
        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], evidence)
        conv.append_message(conv.roles[0], query)
        conv.append_message(conv.roles[1], answer)
        return conv.get_prompt()

    def answer_logits(self, episode, route):
        ids, labels, cut = reader_tokens(self, episode, self._tokens, self.tokenizer.eos_token_id)
        cache = self._prefix(episode["prompt"], active=route == "prefix")
        embeddings = self.model.llm.model.embed_tokens(ids)
        output = self._llm_forward(embeddings=embeddings[:, cut:], cache=cache, old_length=cut)
        return self.model.llm.lm_head(output.last_hidden_state[:, :-1]), labels

    @torch.inference_mode()
    def generate(self, prompt: str, seed: int) -> Image.Image:
        # Upstream uses .cuda() for the two classifier-free guidance branches.
        with seeded(seed, self.device):
            pixels = self.model.generate_image_content(
                prompt,
                cfg=float(self.generation["cfg"]),
                generation_nums=1,
            )
        array = pixels[0].permute(1, 2, 0).clamp(0, 255).to(torch.uint8).cpu().numpy()
        return Image.fromarray(array)
