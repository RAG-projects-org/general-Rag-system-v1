from pathlib import Path
import re
from fastapi import UploadFile
from loguru import logger

from src.models import ResponseSignal
from .base_controller import BaseController
from .project_controller import ProjectController


class DataController(BaseController):
    """Controller handling data and file upload operations."""

    def __init__(self):
        super().__init__()
        self.size_scale = 1048576  # convert MB to bytes

    def validate_uploaded_file(self, file: UploadFile) -> tuple[bool, str]:
        """
        Validate an uploaded file against allowed types and maximum file size.

        Args:
            file: The uploaded file instance.

        Returns:
            tuple[bool, str]: Validation status and corresponding response signal.
        """
        content_type = file.content_type
        file_size = file.size

        if content_type not in self.app_settings.FILE_ALLOWED_TYPES:
            logger.warning(
                "Unsupported file content type (filename={} content_type={} allowed={})",
                file.filename,
                content_type,
                self.app_settings.FILE_ALLOWED_TYPES,
            )
            return False, ResponseSignal.FILE_TYPE_NOT_SUPPORTED.value

        max_bytes = self.app_settings.FILE_MAX_SIZE * self.size_scale
        if file_size > max_bytes:
            logger.warning(
                "Uploaded file exceeds max size (filename={} file_size={} max_bytes={})",
                file.filename,
                file_size,
                max_bytes,
            )
            return False, ResponseSignal.FILE_SIZE_TOO_BIG.value

        logger.debug(
            "File validated successfully (filename={} content_type={} size={})",
            file.filename,
            content_type,
            file_size,
        )
        return True, ResponseSignal.FILE_VALIDATED_SUCCESS.value

    def generate_unique_file_path(
        self, orig_file_name: str, project_id: str
    ) -> tuple[Path, str]:
        """
        Generate a unique file path and file name for a project.

        Args:
            orig_file_name: Original name of the uploaded file.
            project_id: Unique project identifier.

        Returns:
            tuple[Path, str]: The target Path and the unique file name.
        """
        random_filename = self.generate_random_string()
        project_path = ProjectController().get_project_path(project_id)
        cleaned_file_name = self.get_clean_file_name(orig_file_name)

        new_file_path = project_path / f"{random_filename}_{cleaned_file_name}"

        while new_file_path.exists():
            random_filename = self.generate_random_string()
            new_file_path = project_path / f"{random_filename}_{cleaned_file_name}"

        unique_name = f"{random_filename}_{cleaned_file_name}"
        logger.debug(
            "Generated unique file path (project_id={} file_id={} path={})",
            project_id,
            unique_name,
            new_file_path,
        )
        return new_file_path, unique_name

    def get_clean_file_name(self, orig_file_name: str) -> str:
        """
        Sanitize original file name by removing special characters and replacing spaces.

        Args:
            orig_file_name: Original file name.

        Returns:
            str: Cleaned and sanitized file name.
        """
        # Replace spaces with underscores
        cleaned_file_name = orig_file_name.strip().replace(" ", "_")

        # Keep only alphanumeric characters, underscores, and dots
        cleaned_file_name = re.sub(r"[^\w.]", "", cleaned_file_name)

        return cleaned_file_name


