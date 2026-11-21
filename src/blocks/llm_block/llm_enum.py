from enum import Enum


class LLMProviderENum(Enum):
    OPENAI = "openai"
    GEMINI = "gemini"
    COHERE = "cohere"


class GeneralChatEnum(Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class GeminiChatEnum(Enum):
    USER = "user"
    MODEL = "model"
    SYSTEM = "system"
    ASSISTANT = "model"


class CoHereEnums(Enum):
    DOCUMENT = "search_document"
    QUERY = "search_query"


class DocumentTypeEnum(Enum):
    DOCUMENT = "document"
    QUERY = "query"
