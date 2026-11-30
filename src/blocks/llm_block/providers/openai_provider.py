from src.blocks.llm_block.llm_interface import LLMInterface
from src.blocks.llm_block.llm_enum import GeneralChatEnum

import time
from typing import List, Union

from openai import OpenAI
from loguru import logger

from src.helpers.tracing import observe, update_current_generation


class OpenAiProvider(LLMInterface):
    def __init__(
        self,
        api_key: str,
        api_url: str = None,
        default_input_max_characters: int = 1000,
        default_output_max_token: int = 100,
        default_temperature: float = 0.1,
    ):
        self.api_key = api_key
        self.api_url = api_url
        self.default_input_max_characters = default_input_max_characters
        self.default_output_max_token = default_output_max_token
        self.default_temperature = default_temperature

        self.generation_model_id = None
        self.embedding_model_id = None
        self.embedding_size = None

        self.enums = GeneralChatEnum

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.api_url if self.api_url and len(self.api_url) > 0 else None,
        )

    def set_generation_model(self, model_id: str):
        self.generation_model_id = model_id

    def set_embedding_model(self, model_id: str, embedding_size: int):
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    @observe(
        name="openai-generate-text",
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
        if not self.client:
            logger.error("OpenAI client is not initialized")
            return None

        if not self.generation_model_id:
            logger.error("generation model not set for OpenAI")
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
            response = self.client.chat.completions.create(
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
                metadata={"provider": "openai", "duration_ms": round(duration_ms, 2)},
            )
            logger.exception(
                "OpenAI text generation failed (model={} duration_ms={:.2f})",
                self.generation_model_id,
                duration_ms,
            )
            raise

        duration_ms = (time.perf_counter() - start_time) * 1000
        usage_details = self._extract_usage_details(response)
        if (
            not response
            or not response.choices
            or len(response.choices) == 0
            or not response.choices[0].message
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
                status_message="Empty response from OpenAI",
                metadata={"provider": "openai", "duration_ms": round(duration_ms, 2)},
            )
            logger.error(
                "Empty response while generating text with OpenAI (model={} duration_ms={:.2f})",
                self.generation_model_id,
                duration_ms,
            )
            return None

        content = response.choices[0].message.content
        update_current_generation(
            model=self.generation_model_id,
            model_parameters={
                "max_tokens": max_output_tokens,
                "temperature": temperature,
            },
            input=chat_history,
            output=content,
            usage_details=usage_details,
            metadata={"provider": "openai", "duration_ms": round(duration_ms, 2)},
        )
        logger.info(
            "OpenAI text generation completed (model={} output_chars={} duration_ms={:.2f})",
            self.generation_model_id,
            len(content) if content else 0,
            duration_ms,
        )
        return content

    @observe(
        name="openai-embed-text",
        as_type="embedding",
        capture_input=False,
        capture_output=False,
    )
    def embed_text(self, text: Union[str, List[str]], document_type: str = None):
        if not self.client:
            logger.error("OpenAI client is not initialized")
            return None

        if isinstance(text, list):
            texts = [self._process_text(t) for t in text]
        else:
            texts = [self._process_text(text)]

        if not self.embedding_model_id:
            logger.error("Embedding model not set for OpenAI")
            return None

        start_time = time.perf_counter()
        embed_input_summary = {
            "batch_size": len(texts),
            "document_type": document_type,
            "preview": texts[0][:200] if texts else "",
        }
        try:
            response = self.client.embeddings.create(
                input=texts, model=self.embedding_model_id
            )
        except Exception as exc:
            duration_ms = (time.perf_counter() - start_time) * 1000
            update_current_generation(
                model=self.embedding_model_id,
                input=embed_input_summary,
                level="ERROR",
                status_message=str(exc),
                metadata={"provider": "openai", "duration_ms": round(duration_ms, 2)},
            )
            logger.exception(
                "OpenAI embedding request failed (model={} batch_size={} duration_ms={:.2f})",
                self.embedding_model_id,
                len(texts),
                duration_ms,
            )
            raise

        duration_ms = (time.perf_counter() - start_time) * 1000
        usage_details = self._extract_usage_details(response)
        if (
            not response
            or not response.data
            or len(response.data) == 0
            or not response.data[0].embedding
        ):
            update_current_generation(
                model=self.embedding_model_id,
                input=embed_input_summary,
                usage_details=usage_details,
                level="ERROR",
                status_message="Empty embedding result from OpenAI",
                metadata={"provider": "openai", "duration_ms": round(duration_ms, 2)},
            )
            logger.error(
                "OpenAI embedding returned empty result (model={} batch_size={} duration_ms={:.2f})",
                self.embedding_model_id,
                len(texts),
                duration_ms,
            )
            return None

        embeddings = [rec.embedding for rec in response.data]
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
            metadata={"provider": "openai", "duration_ms": round(duration_ms, 2)},
        )
        logger.debug(
            "OpenAI embeddings generated (model={} batch_size={} dim={} duration_ms={:.2f})",
            self.embedding_model_id,
            len(embeddings),
            len(embeddings[0]),
            duration_ms,
        )
        return embeddings

    def contruct_prompt(self, prompt: str, role: str):
        return {"role": role, "content": prompt}

    def _process_text(self, text: str):
        return text[: self.default_input_max_characters].strip()

    @staticmethod
    def _extract_usage_details(response) -> dict[str, int] | None:
        """Extract Langfuse-compatible token usage counts from an OpenAI response."""
        usage = getattr(response, "usage", None)
        if not usage:
            return None

        details: dict[str, int] = {}
        if getattr(usage, "prompt_tokens", None) is not None:
            details["input"] = int(usage.prompt_tokens)
        if getattr(usage, "completion_tokens", None) is not None:
            details["output"] = int(usage.completion_tokens)
        if getattr(usage, "total_tokens", None) is not None:
            details["total"] = int(usage.total_tokens)
        return details or None
