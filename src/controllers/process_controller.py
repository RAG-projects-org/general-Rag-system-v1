from .base_controller import BaseController
from .project_controller import ProjectController
import os
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyMuPDFLoader
from loguru import logger
from src.models import ProcessingEnum
from typing import List
from dataclasses import dataclass


@dataclass
class Document:
    page_content: str
    metadata: dict


class ProcessController(BaseController):
    def __init__(self, project_id: str):
        super().__init__()

        self.project_id = project_id
        self.project_path = ProjectController().get_project_path(project_id=project_id)

    def get_file_extension(self, file_id: str):
        return os.path.splitext(file_id)[-1]

    def get_file_loader(self, file_id: str):
        file_ext = self.get_file_extension(file_id=file_id)
        file_path = os.path.join(self.project_path, file_id)

        if not os.path.exists(file_path):
            logger.warning(
                "File does not exist on disk (project_id={} file_id={} path={})",
                self.project_id,
                file_id,
                file_path,
            )
            return None

        if file_ext == ProcessingEnum.TXT.value:
            return TextLoader(file_path, encoding="utf-8")

        if file_ext == ProcessingEnum.PDF.value:
            return PyMuPDFLoader(file_path)

        logger.warning(
            "Unsupported file extension for processing (project_id={} file_id={} ext={})",
            self.project_id,
            file_id,
            file_ext,
        )
        return None

    def get_file_content(self, file_id: str):
        loader = self.get_file_loader(file_id=file_id)
        if not loader:
            return None

        try:
            documents = loader.load()
            logger.debug(
                "Loaded file content (project_id={} file_id={} pages={})",
                self.project_id,
                file_id,
                len(documents),
            )
            return documents
        except Exception:
            logger.exception(
                "Failed to load file content (project_id={} file_id={})",
                self.project_id,
                file_id,
            )
            return None

    def process_file_content(
        self,
        file_content: list,
        file_id: str,
        chunk_size: int = 100,
        overlap_size: int = 20,
    ):
        file_content_texts = [rec.page_content for rec in file_content]

        file_content_metadata = [rec.metadata for rec in file_content]

        # chunks = text_splitter.create_documents(
        #     file_content_texts, metadatas=file_content_metadata
        # )

        chunks = self.process_simple_splitter(
            file_content_texts,
            file_content_metadata,
            chunk_size,
        )

        logger.debug(
            "Split file into chunks (project_id={} file_id={} chunk_count={} chunk_size={})",
            self.project_id,
            file_id,
            len(chunks),
            chunk_size,
        )
        return chunks

    def process_simple_splitter(
        self,
        texts: List[str],
        metadata: List[dict],
        chunk_size: int,
        splitter: str = "\n",
    ):
        full_text = " ".join(texts)

        lines = [
            doc.strip() for doc in full_text.split(splitter) if len(doc.strip()) > 1
        ]

        chunks = []

        current_chunk = ""

        for line in lines:
            current_chunk += line + splitter
            if len(current_chunk) >= chunk_size:
                chunks.append(Document(page_content=current_chunk.strip(), metadata={}))
                current_chunk = ""

        if len(current_chunk) > 1:
            chunks.append(Document(page_content=current_chunk.strip(), metadata={}))

        return chunks
