import time
from typing import Optional
from openai import OpenAI

from src.config import config


class LLMClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ):
        self.api_key = api_key or config.LLM_API_KEY
        self.base_url = base_url or config.LLM_BASE_URL
        self.timeout = timeout
        self.max_retries = max_retries
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
            max_retries=0,
        )
        self.model_name = model_name or config.LLM_MODEL_NAME
        self.temperature = float(temperature) if temperature is not None else config.LLM_TEMPERATURE

    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> str:
        temp = float(temperature) if temperature is not None else self.temperature
        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=model or self.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt or "You are a helpful assistant.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=temp,
                    stream=False,
                )
                return response.choices[0].message.content or ""
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    wait_time = 2 ** attempt
                    print(f"  [LLMClient] Attempt {attempt} failed ({e}). Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    break
        raise Exception(f"Error while calling LLM client after {self.max_retries} attempts: {last_err}")
