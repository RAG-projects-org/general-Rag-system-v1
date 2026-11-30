from src.blocks.llm_block.llm_interface import LLMInterface
from src.blocks.llm_block.llm_enum import GeneralChatEnum, CoHereEnums, DocumentTypeEnum

import time
from typing import List, Union

import cohere
from loguru import logger

from src.helpers.tracing import observe, update_current_generation


class CohereProvider(LLMInterface):
    """
    LLM provider implementation for Cohere using the cohere SDK (V2 API).

    Uses ``cohere.ClientV2`` for text generation and embedding,
    mirroring the same interface contract as OpenAiProvider and GeminiProvider.
    """

    def __init__(
        self,
        api_key: str,
        default_input_max_characters: int = 5000,
        default_output_max_token: int = 500,
        default_temperature: float = 0.1,
    ):
        self.api_key = api_key
        self.default_input_max_characters = default_input_max_characters
        self.default_output_max_token = default_output_max_token
        self.default_temperature = default_temperature

        self.generation_model_id: str | None = None
        self.embedding_model_id: str | None = None
        self.embedding_size: int | None = None

        self.enums = GeneralChatEnum

        self.client = cohere.ClientV2(api_key=self.api_key)

    def set_generation_model(self, model_id: str):
        """Set the model identifier used for text generation."""
        self.generation_model_id = model_id

    def set_embedding_model(self, model_id: str, embedding_size: int):
        """Set the model identifier and vector dimensionality for embeddings."""
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    @observe(
        name="cohere-generate-text",
        as_type="generation",
        capture_input=False,
        capture_output=False,
    )
    def generate_text(
        self,
        prompt: str,
        chat_history: list = [],
        max_output_tokens: int = None,
        temperature: float = None,
    ):
        """
        Generate text using a Cohere model via the V2 chat endpoint.

        Args:
            prompt: The user prompt to send.
            chat_history: Previous turns as a list of dicts with 'role' and 'content'.
            max_output_tokens: Cap on generated tokens (falls back to default).
            temperature: Sampling temperature (falls back to default).

        Returns:
            Generated text string, or None on failure.
        """
        if not self.client:
            logger.error("Cohere client is not initialized")
            return None

        if not self.generation_model_id:
            logger.error("Generation model not set for Cohere")
            return None

        max_output_tokens = (
            max_output_tokens if max_output_tokens else self.default_output_max_token
        )
        temperature = temperature if temperature else self.default_temperature

        chat_history.append(
            self.contruct_prompt(prompt=prompt, role=GeneralChatEnum.USER.value)
        )

        start_time = time.perf_counter()
        try:
            response = self.client.chat(
                model=self.generation_model_id,
                messages=chat_history,
                max_tokens=max_output_tokens,
                temperature=temperature,
            )
        except Exception as exc:
            duration_ms = (time.perf_counter() - start_time) * 1000
            update_current_generation(
                model=self.generation_model_id,
                model_parameters={
                    "max_tokens": max_output_tokens,
                    "temperature": temperature,
                },
                input=chat_history,
                level="ERROR",
                status_message=str(exc),
                metadata={"provider": "cohere", "duration_ms": round(duration_ms, 2)},
            )
            logger.exception(
                "Cohere text generation failed (model={} duration_ms={:.2f})",
                self.generation_model_id,
                duration_ms,
            )
            raise

        duration_ms = (time.perf_counter() - start_time) * 1000
        usage_details = self._extract_chat_usage_details(response)
        if (
            not response
            or not response.message
            or not response.message.content
            or len(response.message.content) == 0
            or not response.message.content[0].text
        ):
            update_current_generation(
                model=self.generation_model_id,
                model_parameters={
                    "max_tokens": max_output_tokens,
                    "temperature": temperature,
                },
                input=chat_history,
                usage_details=usage_details,
                level="ERROR",
                status_message="Empty response from Cohere",
                metadata={"provider": "cohere", "duration_ms": round(duration_ms, 2)},
            )
            logger.error(
                "Empty response while generating text with Cohere (model={} duration_ms={:.2f})",
                self.generation_model_id,
                duration_ms,
            )
            return None

        generated_text = response.message.content[0].text
        update_current_generation(
            model=self.generation_model_id,
            model_parameters={
                "max_tokens": max_output_tokens,
                "temperature": temperature,
            },
            input=chat_history,
            output=generated_text,
            usage_details=usage_details,
            metadata={"provider": "cohere", "duration_ms": round(duration_ms, 2)},
        )
        logger.info(
            "Cohere text generation completed (model={} output_chars={} duration_ms={:.2f})",
            self.generation_model_id,
            len(generated_text),
            duration_ms,
        )
        return generated_text

    @observe(
        name="cohere-embed-text",
        as_type="embedding",
        capture_input=False,
        capture_output=False,
    )
    def embed_text(self, text: Union[str, List[str]], document_type: str = None):
        """
        Generate an embedding vector for the given text.

        Args:
            text: The text to embed.
            document_type: Cohere input_type hint (e.g. 'search_query',
                'search_document'). Defaults to 'search_document'.

        Returns:
            List of floats representing the embedding, or None on failure.
        """
        if not self.client:
            logger.error("Cohere client is not initialized")
            return None

        if isinstance(text, list):
            texts = [self._process_text(t) for t in text]
        else:
            texts = [self._process_text(text)]

        if not self.embedding_model_id:
            logger.error("Embedding model not set for Cohere")
            return None

        input_type = CoHereEnums.DOCUMENT.value
        if document_type == DocumentTypeEnum.QUERY:
            input_type = CoHereEnums.QUERY.value

        embed_kwargs = {
            "model": self.embedding_model_id,
            "texts": texts,
            "input_type": input_type,
            "embedding_types": ["float"],
        }
        if self.embedding_size:
            embed_kwargs["output_dimension"] = self.embedding_size

        start_time = time.perf_counter()
        embed_input_summary = {
            "batch_size": len(texts),
            "input_type": input_type,
            "preview": texts[0][:200] if texts else "",
        }
        try:
            response = self.client.embed(**embed_kwargs)
        except Exception as e:
            if self.embedding_size and "output_dimension" in str(e).lower():
                logger.warning(
                    "Cohere model rejected output_dimension={}; retrying without it (model={})",
                    self.embedding_size,
                    self.embedding_model_id,
                )
                embed_kwargs.pop("output_dimension", None)
                response = self.client.embed(**embed_kwargs)
            else:
                duration_ms = (time.perf_counter() - start_time) * 1000
                update_current_generation(
                    model=self.embedding_model_id,
                    input=embed_input_summary,
                    level="ERROR",
                    status_message=str(e),
                    metadata={
                        "provider": "cohere",
                        "duration_ms": round(duration_ms, 2),
                    },
                )
                logger.exception(
                    "Cohere embedding request failed (model={} batch_size={} duration_ms={:.2f})",
                    self.embedding_model_id,
                    len(texts),
                    duration_ms,
                )
                raise

        duration_ms = (time.perf_counter() - start_time) * 1000
        usage_details = self._extract_embed_usage_details(response)
        if (
            not response
            or not response.embeddings
            or not response.embeddings.float
            or len(response.embeddings.float) == 0
        ):
            update_current_generation(
                model=self.embedding_model_id,
                input=embed_input_summary,
                usage_details=usage_details,
                level="ERROR",
                status_message="Empty embedding result from Cohere",
                metadata={"provider": "cohere", "duration_ms": round(duration_ms, 2)},
            )
            logger.error(
                "Cohere embedding returned empty result (model={} batch_size={} duration_ms={:.2f})",
                self.embedding_model_id,
                len(texts),
                duration_ms,
            )
            return None

        embeddings = [emb for emb in response.embeddings.float]
        if self.embedding_size is None and len(embeddings) > 0:
            self.embedding_size = len(embeddings[0])

        update_current_generation(
            model=self.embedding_model_id,
            input=embed_input_summary,
            output={
                "vectors_count": len(embeddings),
                "embedding_dim": len(embeddings[0]),
            },
            usage_details=usage_details,
            metadata={"provider": "cohere", "duration_ms": round(duration_ms, 2)},
        )
        logger.debug(
            "Cohere embeddings generated (model={} batch_size={} dim={} duration_ms={:.2f})",
            self.embedding_model_id,
            len(embeddings),
            len(embeddings[0]),
            duration_ms,
        )
        return embeddings

    def contruct_prompt(self, prompt: str, role: str):
        """
        Build a Cohere V2-compatible message dict for a single turn.

        Cohere V2 expects ``{"role": role, "content": "..."}``.

        Args:
            prompt: The raw text content.
            role: One of 'system', 'user', or 'assistant'.

        Returns:
            Dict matching the Cohere V2 message schema.
        """
        return {"role": role, "content": prompt.strip()}

    def _process_text(self, text: str) -> str:
        """Truncate and strip text to the configured max character limit."""
        return text[: self.default_input_max_characters].strip()

    @staticmethod
    def _extract_chat_usage_details(response) -> dict[str, int] | None:
        """Extract Langfuse-compatible token usage counts from a Cohere V2 chat response."""
        usage = getattr(response, "usage", None)
        tokens = getattr(usage, "tokens", None) or getattr(usage, "billed_units", None)
        if not tokens:
            return None

        details: dict[str, int] = {}
        input_tokens = getattr(tokens, "input_tokens", None)
        output_tokens = getattr(tokens, "output_tokens", None)
        if input_tokens is not None:
            details["input"] = int(input_tokens)
        if output_tokens is not None:
            details["output"] = int(output_tokens)
        if "input" in details and "output" in details:
            details["total"] = details["input"] + details["output"]
        return details or None

    @staticmethod
    def _extract_embed_usage_details(response) -> dict[str, int] | None:
        """Extract Langfuse-compatible token usage counts from a Cohere embed response."""
        meta = getattr(response, "meta", None)
        billed_units = getattr(meta, "billed_units", None)
        if not billed_units:
            return None

        input_tokens = getattr(billed_units, "input_tokens", None)
        if input_tokens is None:
            return None
        return {"input": int(input_tokens), "total": int(input_tokens)}
