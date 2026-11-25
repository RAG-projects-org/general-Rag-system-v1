from src.blocks.llm_block.llm_interface import LLMInterface
from src.blocks.llm_block.llm_enum import GeneralChatEnum

from openai import OpenAI
from loguru import logger
from typing import List, Union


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

        response = self.client.chat.completions.create(
            model=self.generation_model_id,
            messages=chat_history,
            max_tokens=max_output_tokens,
            temperature=temperature,
        )

        if (
            not response
            or not response.choices
            or len(response.choices) == 0
            or not response.choices[0].message
        ):
            logger.error("Error while generating text with OpenAI")
            return None

        return response.choices[0].message.content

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

        response = self.client.embeddings.create(
            input=texts, model=self.embedding_model_id
        )

        if (
            not response
            or not response.data
            or len(response.data) == 0
            or not response.data[0].embedding
        ):
            logger.error("ERROR: Embed Text Failed from OpenAi ")
            return None

        embeddings = [rec.embedding for rec in response.data]
        if self.embedding_size is None and len(embeddings) > 0:
            self.embedding_size = len(embeddings[0])

        return embeddings

    def contruct_prompt(self, prompt: str, role: str):
        return {"role": role, "content": prompt}

    def _process_text(self, text: str):
        return text[: self.default_input_max_characters].strip()
