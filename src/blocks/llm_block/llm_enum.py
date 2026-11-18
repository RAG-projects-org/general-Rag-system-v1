from enum import Enum


class LLMENum(Enum):
    GEMINI = "gemini"
    COHERE = "cohere"


class OpenAiEnum(Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
