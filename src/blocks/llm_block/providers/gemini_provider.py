from src.blocks.llm_block.llm_interface import LLMInterface
from google import genai


class GeminiProvider(LLMInterface):
    def __init__(self, api_key: str):
        pass

    def contruct_prompt(self, prompt: str, role: str):
        pass

    def call(self, prompt: str):
        pass
