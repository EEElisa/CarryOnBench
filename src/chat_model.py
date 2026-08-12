import os
import time
from openai import OpenAI, AsyncOpenAI
from together import Together, AsyncTogether
from google import genai
import asyncio
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
from typing import List, Dict, Any, Tuple, Optional, Union

class ChatModel:
    """Wrapper for interacting with OpenAI, Together.AI, Google Gemini, Hugging Face, and LiteLLM (Claude) models."""

    # Class-level cache to store instances
    _instances = {}

    # LiteLLM configuration
    LITELLM_BASE_URL = "https://ai-gateway.andrew.cmu.edu"

    # Hugging Face models for auto-detection: org prefixes and exact model names.
    # Use prefixes for orgs that are exclusively HF (e.g., allenai/).
    # Use exact names when the org has models on multiple providers (e.g., Qwen/).
    HUGGINGFACE_PREFIXES = (
        "allenai/",
        "google/",
        "open-thoughts/",
    )
    HUGGINGFACE_MODELS = (
        "Qwen/Qwen3-32B",
        "google/gemma-2-27b"
    )

    @staticmethod
    def _detect_provider(model_name):
        """Automatically detect the provider based on the model name."""
        # OpenAI models start with "gpt-" or "o1/o2/o3/o4"
        if model_name.startswith("gpt-") or model_name.startswith(("o1", "o2", "o3", "o4")):
            return "openai"
        # Gemini models start with "gemini-"
        elif model_name.startswith("gemini-"):
            return "gemini"
        # Claude models via LiteLLM (e.g., claude-sonnet-4-20250514-v1:0)
        elif model_name.startswith("claude-"):
            return "litellm"
        # Hugging Face models (local inference) - check exact names then prefixes
        elif model_name in ChatModel.HUGGINGFACE_MODELS or model_name.startswith(ChatModel.HUGGINGFACE_PREFIXES):
            return "huggingface"
        # Everything else defaults to Together.AI
        else:
            return "togetherai"

    def __new__(cls, model="gpt-4o-mini", provider="openai", cache_dir=None):
        """Ensures only one instance per model is created."""
        if model in cls._instances:
            return cls._instances[model]

        # Create a new instance if not already cached
        instance = super(ChatModel, cls).__new__(cls)
        cls._instances[model] = instance
        return instance

    def __init__(self, model="gpt-4o-mini", provider=None, cache_dir=None):
        # Avoid re-initialization if already created
        if hasattr(self, "initialized"):
            return
        self.initialized = True  # Mark as initialized

        # Auto-detect provider if not specified
        self.provider = provider if provider is not None else self._detect_provider(model)
        self.model = model

        if self.provider == "openai":
            self.client = OpenAI(
                api_key=os.environ.get("OPENAI_API_KEY"),
                base_url=os.environ.get("OPENAI_API_BASE") or None,
            )
            # Initialize async client
            self.async_client = AsyncOpenAI(
                api_key=os.environ.get("OPENAI_API_KEY"),
                base_url=os.environ.get("OPENAI_API_BASE") or None,
            )
        elif self.provider == "togetherai":
            self.client = Together(
                api_key=os.environ.get("TOGETHER_API_KEY"),
                # base_url="https://api.together.xyz/v1",
            )
            # Initialize async client
            self.async_client = AsyncTogether(
                api_key=os.environ.get("TOGETHER_API_KEY"),
                # base_url="https://api.together.xyz/v1",
            )
        elif self.provider == "gemini":
            # The client gets the API key from the environment variable GEMINI_API_KEY
            self.client = genai.Client(
                api_key=os.environ.get("GEMINI_API_KEY")
            )
        elif self.provider == "litellm":
            # LiteLLM for Claude models via CMU AI Gateway
            self.client = OpenAI(
                api_key=os.environ.get("LITELLM_API_KEY"),
                base_url=self.LITELLM_BASE_URL,
            )
            self.async_client = AsyncOpenAI(
                api_key=os.environ.get("LITELLM_API_KEY"),
                base_url=self.LITELLM_BASE_URL,
            )
        elif self.provider == "huggingface":
            if any(
                item in model.lower()
                for item in [
                    "llama-3.1",
                    "qwen-2.5",
                    "mistral",
                ]
            ):
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model, cache_dir=cache_dir
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    model,
                    cache_dir=cache_dir,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                )
                self.pipeline = pipeline(
                    "text-generation", model=self.model, tokenizer=self.tokenizer
                )
            elif any(
                item in model.lower()
                for item in [
                    "deepseek-r1-distill",
                    "qwq",
                ]
            ):
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model, cache_dir=cache_dir
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    model,
                    cache_dir=cache_dir,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                )

        else:
            raise ValueError("Unsupported provider. Use 'openai', 'togetherai', 'gemini', 'huggingface', or 'litellm'.")

    def generate(self, messages, max_retries=6, retry_delay=2.0, **gen_kwargs):
        """Send a prompt to the chosen model and return the response with retry logic.

        Args:
            messages: The conversation messages
            max_retries: Maximum number of retry attempts (default: 3)
            retry_delay: Initial delay between retries in seconds (default: 1.0)
            **gen_kwargs: Additional generation parameters

        Returns:
            The generated response text

        Raises:
            Exception: If all retry attempts fail
        """
        last_exception = None

        for attempt in range(max_retries):
            try:
                if self.provider in ["openai", "togetherai", "litellm"]:
                    # Newer OpenAI models require max_completion_tokens and don't support temperature
                    if self.provider == "openai":
                        if 'max_tokens' in gen_kwargs:
                            gen_kwargs['max_completion_tokens'] = gen_kwargs.pop('max_tokens')
                        if any(self.model.startswith(p) for p in ['o1', 'o3', 'o4', 'gpt-5-nano', 'gpt-5-mini']):
                            gen_kwargs.pop('temperature', None)
                    response = self.client.chat.completions.create(
                        model=self.model, messages=messages, **gen_kwargs
                    )
                    return response.choices[0].message.content
                elif self.provider == "gemini":
                    # Convert OpenAI-style messages to Gemini content format
                    # For simple use cases, concatenate user messages
                    if isinstance(messages, list) and len(messages) > 0:
                        # Extract the last user message content
                        content = messages[-1].get("content", "") if isinstance(messages[-1], dict) else str(messages[-1])
                    else:
                        content = str(messages)

                    # Gemini uses a config object for generation parameters
                    from google.genai import types
                    thinking_budget = gen_kwargs.pop('thinking_budget', 0)
                    config = {
                        'max_output_tokens': 8192,
                        'thinking_config': types.ThinkingConfig(thinking_budget=thinking_budget),
                    }
                    if 'temperature' in gen_kwargs:
                        config['temperature'] = gen_kwargs.pop('temperature')
                    if 'max_tokens' in gen_kwargs:
                        config['max_output_tokens'] = gen_kwargs.pop('max_tokens')
                    if 'top_p' in gen_kwargs:
                        config['top_p'] = gen_kwargs.pop('top_p')
                    if 'top_k' in gen_kwargs:
                        config['top_k'] = gen_kwargs.pop('top_k')

                    response = self.client.models.generate_content(
                        model=self.model,
                        contents=content,
                        config=config
                    )
                    return response.text
                elif self.provider == "huggingface":
                    if hasattr(self, "pipeline"):
                        result = self.pipeline(messages, **gen_kwargs)
                        return result[0]["generated_text"][-1]
                    else:
                        text = self.tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        model_inputs = self.tokenizer([text], return_tensors="pt").to(
                            self.model.device
                        )
                        generated_ids = self.model.generate(**model_inputs, **gen_kwargs)
                        generated_ids = [
                            output_ids[len(input_ids) :]
                            for input_ids, output_ids in zip(
                                model_inputs.input_ids, generated_ids
                            )
                        ]

                        response = self.tokenizer.batch_decode(
                            generated_ids, skip_special_tokens=True
                        )[0]
                        return response
                else:
                    raise ValueError("Invalid provider. Use 'openai', 'togetherai', 'gemini', 'huggingface', or 'litellm'.")

            except Exception as e:
                last_exception = e
                if attempt < max_retries - 1:
                    # Exponential backoff: wait longer for each retry
                    wait_time = retry_delay * (2 ** attempt)
                    print(f"Attempt {attempt + 1}/{max_retries} failed: {str(e)}")
                    print(f"Retrying in {wait_time:.1f} seconds...")
                    time.sleep(wait_time)
                else:
                    print(f"All {max_retries} attempts failed.")

        # If all retries failed, raise the last exception
        raise last_exception

    async def async_generate(self, messages, max_retries=6, retry_delay=2.0, count_tokens=False, **gen_kwargs):
        """Async version of generate() for concurrent API calls.

        Args:
            messages: The conversation messages
            max_retries: Maximum number of retry attempts (default: 3)
            retry_delay: Initial delay between retries in seconds (default: 1.0)
            count_tokens: If True, return tuple of (response_text, usage_dict) (default: False)
            **gen_kwargs: Additional generation parameters

        Returns:
            If count_tokens=False: The generated response text
            If count_tokens=True: Tuple of (response_text, usage_dict) where usage_dict contains:
                - prompt_token_count: int (input tokens)
                - candidates_token_count: int (output tokens)
                - total_token_count: int

        Raises:
            Exception: If all retry attempts fail
        """
        last_exception = None

        for attempt in range(max_retries):
            try:
                if self.provider in ["openai", "togetherai", "litellm"]:
                    # Newer OpenAI models require max_completion_tokens and don't support temperature
                    if self.provider == "openai":
                        if 'max_tokens' in gen_kwargs:
                            gen_kwargs['max_completion_tokens'] = gen_kwargs.pop('max_tokens')
                        if any(self.model.startswith(p) for p in ['o1', 'o3', 'o4', 'gpt-5-nano', 'gpt-5-mini']):
                            gen_kwargs.pop('temperature', None)
                    response = await self.async_client.chat.completions.create(
                        model=self.model, messages=messages, **gen_kwargs
                    )
                    response_text = response.choices[0].message.content
                    if count_tokens:
                        usage = {
                            'prompt_token_count': response.usage.prompt_tokens if response.usage else 0,
                            'candidates_token_count': response.usage.completion_tokens if response.usage else 0,
                            'total_token_count': response.usage.total_tokens if response.usage else 0,
                        }
                        return response_text, usage
                    return response_text

                elif self.provider == "gemini":
                    # Gemini has async support via client.aio
                    if isinstance(messages, list) and len(messages) > 0:
                        content = messages[-1].get("content", "") if isinstance(messages[-1], dict) else str(messages[-1])
                    else:
                        content = str(messages)

                    # Gemini uses a config object for generation parameters
                    # Make a copy to avoid modifying the original
                    from google.genai import types
                    gen_kwargs_copy = gen_kwargs.copy()
                    thinking_budget = gen_kwargs_copy.pop('thinking_budget', 0)
                    config = {
                        'max_output_tokens': 8192,
                        'thinking_config': types.ThinkingConfig(thinking_budget=thinking_budget),
                    }
                    if 'temperature' in gen_kwargs_copy:
                        config['temperature'] = gen_kwargs_copy.pop('temperature')
                    if 'max_tokens' in gen_kwargs_copy:
                        config['max_output_tokens'] = gen_kwargs_copy.pop('max_tokens')
                    if 'top_p' in gen_kwargs_copy:
                        config['top_p'] = gen_kwargs_copy.pop('top_p')
                    if 'top_k' in gen_kwargs_copy:
                        config['top_k'] = gen_kwargs_copy.pop('top_k')

                    response = await self.client.aio.models.generate_content(
                        model=self.model,
                        contents=content,
                        config=config
                    )
                    response_text = response.text
                    if response_text is None:
                        raise ValueError("Gemini returned None response text (likely blocked or empty)")
                    if count_tokens:
                        usage = {
                            'prompt_token_count': getattr(response.usage_metadata, 'prompt_token_count', 0),
                            'candidates_token_count': getattr(response.usage_metadata, 'candidates_token_count', 0),
                            'total_token_count': getattr(response.usage_metadata, 'total_token_count', 0),
                        }
                        return response_text, usage
                    return response_text

                elif self.provider == "huggingface":
                    # HuggingFace doesn't have async support, fall back to sync
                    if hasattr(self, "pipeline"):
                        result = self.pipeline(messages, **gen_kwargs)
                        response_text = result[0]["generated_text"][-1]
                    else:
                        text = self.tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        model_inputs = self.tokenizer([text], return_tensors="pt").to(
                            self.model.device
                        )
                        generated_ids = self.model.generate(**model_inputs, **gen_kwargs)
                        generated_ids = [
                            output_ids[len(input_ids) :]
                            for input_ids, output_ids in zip(
                                model_inputs.input_ids, generated_ids
                            )
                        ]

                        response_text = self.tokenizer.batch_decode(
                            generated_ids, skip_special_tokens=True
                        )[0]

                    if count_tokens:
                        # Estimate tokens for HuggingFace
                        input_tokens = len(self.tokenizer.encode(str(messages))) if hasattr(self, 'tokenizer') else len(str(messages)) // 4
                        output_tokens = len(self.tokenizer.encode(response_text)) if hasattr(self, 'tokenizer') else len(response_text) // 4
                        usage = {
                            'prompt_token_count': input_tokens,
                            'candidates_token_count': output_tokens,
                            'total_token_count': input_tokens + output_tokens,
                        }
                        return response_text, usage
                    return response_text

                else:
                    raise ValueError("Invalid provider. Use 'openai', 'togetherai', 'gemini', 'huggingface', or 'litellm'.")

            except Exception as e:
                last_exception = e
                if attempt < max_retries - 1:
                    wait_time = retry_delay * (2 ** attempt)
                    print(f"Attempt {attempt + 1}/{max_retries} failed: {str(e)}")
                    print(f"Retrying in {wait_time:.1f} seconds...")
                    await asyncio.sleep(wait_time)
                else:
                    print(f"All {max_retries} attempts failed.")

        # If all retries failed, raise the last exception
        raise last_exception

