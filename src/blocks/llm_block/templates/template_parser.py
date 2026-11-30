import importlib
import os
from string import Template
from typing import Any, Dict, Optional
try:
    from loguru import logger
except ImportError:
    import logging

    logger = logging.getLogger(__name__)


class TemplateParser:
    """
    Parses and loads prompt templates based on language localization.
    """

    def __init__(
        self,
        language: Optional[str] = None,
        default_language: str = "en",
    ) -> None:
        """
        Initialize TemplateParser.

        Args:
            language: Desired language code (e.g., 'en', 'ar').
            default_language: Fallback language code.
        """
        self.current_path = os.path.dirname(os.path.abspath(__file__))
        self.default_language = default_language
        self.language = default_language
        self.set_language(language)

    def set_language(self, language: Optional[str]) -> None:
        """
        Set the active language if supported, otherwise fallback to default.

        Args:
            language: Language code to set.
        """
        target_language = language or self.default_language
        language_path = os.path.join(self.current_path, "locales", target_language)

        if os.path.exists(language_path):
            self.language = target_language
        else:
            logger.warning(
                "Requested locale '{}' not found; falling back to default '{}'",
                target_language,
                self.default_language,
            )
            self.language = self.default_language

    def get_template(self, template_name: str) -> str:
        """
        Read and return plain text template from the active locale.

        Args:
            template_name: Base name of the template file (without .txt).

        Returns:
            The template text content.

        Raises:
            FileNotFoundError: If the template file does not exist.
        """
        template_path = os.path.join(
            self.current_path, "locales", self.language, f"{template_name}.txt"
        )
        if os.path.exists(template_path):
            with open(template_path, "r", encoding="utf-8") as f:
                return f.read()

        raise FileNotFoundError(f"Template not found: {template_path}")

    def _import_module(self, target_language: str, group: str):
        """
        Dynamically import group module across project namespace variants.
        """
        module_paths = [
            f"src.blocks.llm_block.templates.locales.{target_language}.{group}",
            f"blocks.llm_block.templates.locales.{target_language}.{group}",
        ]
        for module_path in module_paths:
            try:
                return importlib.import_module(module_path)
            except ModuleNotFoundError:
                continue
        return None

    def get(
        self,
        group: str,
        key: str,
        vars: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Retrieve a template from a localized group module and substitute variables.

        Args:
            group: Group module name (e.g., 'rag').
            key: Template variable name within the group module.
            vars: Dictionary of variables for template substitution.

        Returns:
            Substituted string template, or None if not found.
        """
        if not group or not key:
            return None

        variables = vars or {}
        targeted_language = self.language

        group_path = os.path.join(
            self.current_path, "locales", targeted_language, f"{group}.py"
        )
        if not os.path.exists(group_path):
            targeted_language = self.default_language
            group_path = os.path.join(
                self.current_path, "locales", targeted_language, f"{group}.py"
            )

        if not os.path.exists(group_path):
            logger.warning(
                f"Locale group file not found for group '{group}' in '{self.language}' or '{self.default_language}'"
            )
            return None

        module = self._import_module(targeted_language, group)
        if not module:
            logger.warning(f"Failed to import locale module for group '{group}'")
            return None

        # Look up key with case-insensitive and plural/singular fallback
        key_candidates = [
            key,
            key.upper(),
            key.lower(),
        ]
        if key.endswith("s"):
            key_candidates.append(key[:-1])
        else:
            key_candidates.append(key + "s")

        key_attribute = None
        for candidate in key_candidates:
            if hasattr(module, candidate):
                key_attribute = getattr(module, candidate)
                break

        if key_attribute is None:
            logger.warning(f"Key '{key}' not found in template group '{group}'")
            return None

        if isinstance(key_attribute, Template):
            return key_attribute.safe_substitute(variables)

        if isinstance(key_attribute, str):
            if variables:
                return Template(key_attribute).safe_substitute(variables)
            return key_attribute

        return str(key_attribute)
