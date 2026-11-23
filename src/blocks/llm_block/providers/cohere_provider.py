from src.blocks.llm_block.llm_interface import LLMInterface
from src.blocks.llm_block.llm_enum import GeneralChatEnum, CoHereEnums, DocumentTypeEnum

import cohere
from loguru import logger
from typing import List, Union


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

        response = self.client.chat(
            model=self.generation_model_id,
            messages=chat_history,
            max_tokens=max_output_tokens,
            temperature=temperature,
        )

        if (
            not response
            or not response.message
            or not response.message.content
            or len(response.message.content) == 0
            or not response.message.content[0].text
        ):
            logger.error("Error while generating text with Cohere")
            return None

        return response.message.content[0].text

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

        try:
            response = self.client.embed(**embed_kwargs)
        except Exception as e:
            if self.embedding_size and "output_dimension" in str(e).lower():
                embed_kwargs.pop("output_dimension", None)
                response = self.client.embed(**embed_kwargs)
            else:
                raise

        if (
            not response
            or not response.embeddings
            or not response.embeddings.float
            or len(response.embeddings.float) == 0
        ):
            logger.error("Error: Embed text failed from Cohere")
            return None

        embeddings = [emb for emb in response.embeddings.float]
        if self.embedding_size is None and len(embeddings) > 0:
            self.embedding_size = len(embeddings[0])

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
