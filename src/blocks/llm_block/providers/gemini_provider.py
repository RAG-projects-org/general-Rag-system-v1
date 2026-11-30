from src.blocks.llm_block.llm_interface import LLMInterface
from src.blocks.llm_block.llm_enum import GeminiChatEnum

import time
from typing import List, Union

from google import genai
from google.genai import types
from loguru import logger

from src.helpers.tracing import observe, update_current_generation


class GeminiProvider(LLMInterface):
    """
    LLM provider implementation for Google Gemini using the google-genai SDK.

    Uses ``genai.Client`` for both text generation and embedding,
    mirroring the same interface contract as OpenAiProvider.
    """

    def __init__(
        self,
        api_key: str,
        default_input_max_characters: int = 1000,
        default_output_max_token: int = 100,
        default_temperature: float = 0.1,
    ):
        self.api_key = api_key
        self.default_input_max_characters = default_input_max_characters
        self.default_output_max_token = default_output_max_token
        self.default_temperature = default_temperature

        self.generation_model_id: str | None = None
        self.embedding_model_id: str | None = None
        self.embedding_size: int | None = None

        self.enums = GeminiChatEnum

        self.client = genai.Client(
            api_key=self.api_key,
            http_options={"api_version": "v1beta"},
        )

    def set_generation_model(self, model_id: str):
        """Set the model identifier used for text generation."""
        self.generation_model_id = model_id

    def set_embedding_model(self, model_id: str, embedding_size: int):
        """Set the model identifier and vector dimensionality for embeddings."""
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    @observe(
        name="gemini-generate-text",
        as_type="generation",
        capture_input=False,
        capture_output=False,
    )
    def generate_text(
        self,
        prompt: str,
        chat_history: list = None,
        max_output_tokens: int = None,
        temperature: float = None,
    ):
        """
        Generate text using a Gemini model.

        Args:
            prompt: The user prompt to send.
            chat_history: Previous turns as a list of dicts with 'role' and 'parts'.
            max_output_tokens: Cap on generated tokens (falls back to default).
            temperature: Sampling temperature (falls back to default).

        Returns:
            Generated text string, or None on failure.
        """
        if not self.client:
            logger.error("Gemini client is not initialized")
            return None

        if not self.generation_model_id:
            logger.error("Generation model not set for Gemini")
            return None

        max_output_tokens = (
            max_output_tokens if max_output_tokens else self.default_output_max_token
        )
        temperature = temperature if temperature else self.default_temperature

        if chat_history is None:
            chat_history = []

        chat_history.append(
            self.contruct_prompt(prompt=prompt, role=GeminiChatEnum.USER.value)
        )

        # Gemini requires system instructions to be passed via GenerateContentConfig,
        # and only 'user' or 'model' roles are allowed in contents.
        system_instruction = None
        contents = []

        for turn in chat_history:
            role = turn.get("role")
            if role in (GeminiChatEnum.SYSTEM.value, "system"):
                parts = turn.get("parts", [])
                texts = [
                    p.get("text", "") if isinstance(p, dict) else str(p) for p in parts
                ]
                system_instruction = "\n".join(filter(None, texts))
            else:
                contents.append(turn)

        config_params = {
            "max_output_tokens": max_output_tokens,
            "temperature": temperature,
        }
        if system_instruction:
            config_params["system_instruction"] = system_instruction

        start_time = time.perf_counter()
        try:
            response = self.client.models.generate_content(
                model=self.generation_model_id,
                contents=contents,
                config=types.GenerateContentConfig(**config_params),
            )
        except Exception as exc:
            duration_ms = (time.perf_counter() - start_time) * 1000
            update_current_generation(
                model=self.generation_model_id,
                model_parameters={
                    "max_output_tokens": max_output_tokens,
                    "temperature": temperature,
                },
                input={
                    "system_instruction": system_instruction,
                    "contents": contents,
                },
                level="ERROR",
                status_message=str(exc),
                metadata={"provider": "gemini", "duration_ms": round(duration_ms, 2)},
            )
            logger.exception(
                "Error while generating text with Gemini (model={} duration_ms={:.2f})",
                self.generation_model_id,
                duration_ms,
            )
            return None

        duration_ms = (time.perf_counter() - start_time) * 1000
        usage_details = self._extract_usage_details(response)
        if not response or not response.text:
            update_current_generation(
                model=self.generation_model_id,
                model_parameters={
                    "max_output_tokens": max_output_tokens,
                    "temperature": temperature,
                },
                input={
                    "system_instruction": system_instruction,
                    "contents": contents,
                },
                usage_details=usage_details,
                level="ERROR",
                status_message="Empty response from Gemini",
                metadata={"provider": "gemini", "duration_ms": round(duration_ms, 2)},
            )
            logger.error(
                "Empty response while generating text with Gemini (model={} duration_ms={:.2f})",
                self.generation_model_id,
                duration_ms,
            )
            return None

        update_current_generation(
            model=self.generation_model_id,
            model_parameters={
                "max_output_tokens": max_output_tokens,
                "temperature": temperature,
            },
            input={
                "system_instruction": system_instruction,
                "contents": contents,
            },
            output=response.text,
            usage_details=usage_details,
            metadata={"provider": "gemini", "duration_ms": round(duration_ms, 2)},
        )
        logger.info(
            "Gemini text generation completed (model={} output_chars={} duration_ms={:.2f})",
            self.generation_model_id,
            len(response.text),
            duration_ms,
        )
        return response.text

    @observe(
        name="gemini-embed-text",
        as_type="embedding",
        capture_input=False,
        capture_output=False,
    )
    def embed_text(self, text: Union[str, List[str]], document_type: str = None):
        """
        Generate embedding vector(s) for the given text or list of texts.

        Args:
            text: A single text string or list of text strings to embed.
            document_type: Optional task type hint (unused, kept for interface parity).

        Returns:
            List of embedding vectors (each a list of floats), or None on failure.
        """
        if not self.client:
            logger.error("Gemini client is not initialized")
            return None

        if isinstance(text, list):
            texts = [self._process_text(t) for t in text]
        else:
            texts = [self._process_text(text)]

        if not self.embedding_model_id:
            logger.error("Embedding model not set for Gemini")
            return None

        embed_config = None
        if self.embedding_size:
            embed_config = types.EmbedContentConfig(
                output_dimensionality=self.embedding_size,
            )

        start_time = time.perf_counter()
        embed_input_summary = {
            "batch_size": len(texts),
            "document_type": document_type,
            "preview": texts[0][:200] if texts else "",
        }
        try:
            response = self.client.models.embed_content(
                model=self.embedding_model_id,
                contents=texts,
                config=embed_config,
            )
        except Exception as exc:
            duration_ms = (time.perf_counter() - start_time) * 1000
            update_current_generation(
                model=self.embedding_model_id,
                input=embed_input_summary,
                level="ERROR",
                status_message=str(exc),
                metadata={"provider": "gemini", "duration_ms": round(duration_ms, 2)},
            )
            logger.exception(
                "Error while embedding text with Gemini (model={} batch_size={} duration_ms={:.2f})",
                self.embedding_model_id,
                len(texts),
                duration_ms,
            )
            return None

        duration_ms = (time.perf_counter() - start_time) * 1000
        if (
            not response
            or not response.embeddings
            or len(response.embeddings) == 0
            or not response.embeddings[0].values
        ):
            update_current_generation(
                model=self.embedding_model_id,
                input=embed_input_summary,
                level="ERROR",
                status_message="Empty embedding result from Gemini",
                metadata={"provider": "gemini", "duration_ms": round(duration_ms, 2)},
            )
            logger.error(
                "Gemini embedding returned empty result (model={} batch_size={} duration_ms={:.2f})",
                self.embedding_model_id,
                len(texts),
                duration_ms,
            )
            return None

        embeddings = [emb.values for emb in response.embeddings]
        if self.embedding_size is None and len(embeddings) > 0:
            self.embedding_size = len(embeddings[0])

        update_current_generation(
            model=self.embedding_model_id,
            input=embed_input_summary,
            output={
                "vectors_count": len(embeddings),
                "embedding_dim": len(embeddings[0]),
            },
            metadata={"provider": "gemini", "duration_ms": round(duration_ms, 2)},
        )
        logger.debug(
            "Gemini embeddings generated (model={} batch_size={} dim={} duration_ms={:.2f})",
            self.embedding_model_id,
            len(embeddings),
            len(embeddings[0]),
            duration_ms,
        )
        return embeddings

    def contruct_prompt(self, prompt: str, role: str):
        """
        Build a Gemini-compatible content dict for a single turn.

        Gemini expects ``{"role": role, "parts": [{"text": "..."}]}``.

        Args:
            prompt: The raw text content.
            role: One of 'user' or 'model'.

        Returns:
            Dict matching the Gemini content schema.
        """
        return {
            "role": role,
            "parts": [{"text": prompt.strip()}],
        }

    def _process_text(self, text: str) -> str:
        """Truncate and strip text to the configured max character limit."""
        return text[: self.default_input_max_characters].strip()

    @staticmethod
    def _extract_usage_details(response) -> dict[str, int] | None:
        """Extract Langfuse-compatible token usage counts from a Gemini response."""
        usage = getattr(response, "usage_metadata", None)
        if not usage:
            return None

        details: dict[str, int] = {}
        if getattr(usage, "prompt_token_count", None) is not None:
            details["input"] = int(usage.prompt_token_count)
        if getattr(usage, "candidates_token_count", None) is not None:
            details["output"] = int(usage.candidates_token_count)
        if getattr(usage, "total_token_count", None) is not None:
            details["total"] = int(usage.total_token_count)
        return details or None
