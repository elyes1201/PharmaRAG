"""
Model routing configuration for the pharma-rag-agent system.

This module provides a centralized way to select Mistral models based on task type.
Different tasks require different model capabilities and cost tradeoffs.
"""

import os  # Used to read environment variables like MISTRAL_API_KEY
from dotenv import load_dotenv  # Loads variables from .env file into environment
from langchain_mistralai import ChatMistralAI  # LangChain wrapper for Mistral API

load_dotenv()  # Load .env file so MISTRAL_API_KEY is available


class ModelRouter:
    """
    Routes tasks to appropriate Mistral models based on complexity and cost.

    Why a router? Different tasks need different models:
    - Complex reasoning (architecture) needs the most capable model (mistral-large)
    - Routine tasks (code, review, debug, routing) use the efficient model (mistral-small)
    """

    # Maps task names to Mistral model identifiers
    # Keys: task type strings used throughout the codebase
    # Values: official Mistral model IDs
    MODEL_MAP: dict[str, str] = {
        "architect": "mistral-large-latest",    # Complex reasoning, system design, analysis
        "code": "mistral-small-latest",         # Code generation, balanced speed/quality
        "debug": "mistral-small-latest",        # Fast debugging, error analysis
        "review": "mistral-small-latest",       # Code review, documentation review
        "router": "mistral-small-latest",       # Query classification, fast routing decisions
    }

    def get_model_name(self, task: str) -> str:
        """
        Returns the model name string for a given task.

        Args:
            task: One of the keys in MODEL_MAP (architect, code, debug, review, router)

        Returns:
            The Mistral model ID string (e.g., "mistral-small-latest")

        Raises:
            KeyError: If task is not in MODEL_MAP
        """
        if task not in self.MODEL_MAP:  # Validate task exists before lookup
            valid_tasks = list(self.MODEL_MAP.keys())  # Get list of valid options
            raise KeyError(f"Unknown task '{task}'. Valid tasks: {valid_tasks}")
        return self.MODEL_MAP[task]  # Return the model ID string

    def get_model(self, task: str) -> ChatMistralAI:
        """
        Returns an initialized ChatMistralAI instance for the given task.

        This is the main method you'll use in your agents and chains.
        ChatMistralAI is LangChain's wrapper around the Mistral API.

        Args:
            task: One of the keys in MODEL_MAP (architect, code, debug, review, router)

        Returns:
            A ChatMistralAI instance ready to use with LangChain chains

        Example:
            >>> router = ModelRouter()
            >>> llm = router.get_model("code")
            >>> response = llm.invoke("Write a hello world function")
        """
        model_name = self.get_model_name(task)  # Get the model ID for this task
        return ChatMistralAI(
            model=model_name,  # The Mistral model to use
            temperature=0,    # 0 = deterministic output, good for consistent results
            max_tokens=4096,  # Maximum response length (adjust based on task needs)
        )  # Returns a LangChain-compatible chat model


# Module-level singleton instance
# Use this throughout the codebase instead of creating new ModelRouter instances
# Example: from config.models import router; llm = router.get_model("code")
router = ModelRouter()
