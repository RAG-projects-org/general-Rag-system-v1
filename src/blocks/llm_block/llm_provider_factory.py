from loguru import logger

from src.helpers.config import Settings
from src.blocks.llm_block.llm_enum import LLMProviderENum
from src.blocks.llm_block.providers import (
    CohereProvider,
    GeminiProvider,
    OpenAiProvider,
)


class LLMProviderFactory:
    def __init__(self, config: dict):
        self.config = config

    def create(self, provider: str):
        logger.debug("Creating LLM provider (provider={})", provider)
        if provider == LLMProviderENum.OPENAI.value:
            return OpenAiProvider(
                api_key=self.config.OPENAI_API_KEY,
                api_url=getattr(
                    self.config,
                    "OPENAI_BASE_URL",
                    getattr(self.config, "OPENAI_API_URL", None),
                ),
                default_input_max_characters=self.config.INPUT_DAFAULT_MAX_CHARACTERS,
                default_output_max_token=self.config.GENERATION_DAFAULT_MAX_TOKENS,
                default_temperature=self.config.GENERATION_DAFAULT_TEMPERATURE,
            )

        if provider == LLMProviderENum.GEMINI.value:
            return GeminiProvider(
                api_key=self.config.GEMINI_API_KEY,
                default_input_max_characters=self.config.INPUT_DAFAULT_MAX_CHARACTERS,
                default_output_max_token=self.config.GENERATION_DAFAULT_MAX_TOKENS,
                default_temperature=self.config.GENERATION_DAFAULT_TEMPERATURE,
            )

        if provider == LLMProviderENum.COHERE.value:
            return CohereProvider(
                api_key=self.config.COHERE_API_KEY,
                default_input_max_characters=self.config.INPUT_DAFAULT_MAX_CHARACTERS,
                default_output_max_token=self.config.GENERATION_DAFAULT_MAX_TOKENS,
                default_temperature=self.config.GENERATION_DAFAULT_TEMPERATURE,
            )

        logger.error("Unsupported LLM provider requested (provider={})", provider)
        return None
