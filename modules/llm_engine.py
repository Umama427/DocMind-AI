
import os
import requests
import time


# ==========================================
# OLLAMA LLM CONFIGURATION
# ==========================================

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

# Opt in to the candidate model per PowerShell session. A restart is
# required after changing this value; never silently switch models mid-answer.
LLM_MODEL = os.environ.get("DOCUMIND_LLM_MODEL", "qwen2.5:1.5b").strip()
if LLM_MODEL not in {"qwen2.5:1.5b", "qwen2.5:3b"}:
    raise ValueError("DOCUMIND_LLM_MODEL must be qwen2.5:1.5b or qwen2.5:3b.")

CONTEXT_WINDOW = 4096 if LLM_MODEL == "qwen2.5:3b" else 2048


# ==========================================
# GENERATE AI RESPONSE
# ==========================================

def generate_response(
    prompt,
    system_prompt=None,
    temperature=0.1,
    max_tokens=256,
    response_format=None
):
    """
    Generate a response using the local Qwen model.

    Supports:
    - Normal text generation
    - JSON output
    - JSON schema-based structured output
    - Performance analytics
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    if system_prompt is None:
        system_prompt = (
            "You are DocuMind AI, an intelligent "
            "document assistant. Provide clear, "
            "accurate and concise answers. "
            "Do not invent information."
        )

    # ==========================================
    # PREPARE OLLAMA REQUEST
    # ==========================================

    payload = {
        "model": LLM_MODEL,

        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": prompt.strip()
            }
        ],

        "stream": False,

        "keep_alive": "2m",

        "options": {
            "temperature": temperature,
            "num_ctx": CONTEXT_WINDOW,
            "num_predict": max_tokens,
            "seed": 42
        }
    }

    # Optional structured output
    if response_format is not None:

        if response_format != "json" and not isinstance(
            response_format, dict
        ):
            raise ValueError(
                "Response format must be 'json' "
                "or a JSON schema dictionary."
            )

        payload["format"] = response_format

    try:

        start_time = time.perf_counter()

        # Send request to local Ollama
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=180
        )

        response.raise_for_status()

        result = response.json()

        answer = result["message"]["content"].strip()

        response_time = (
            time.perf_counter() - start_time
        )

        if not answer:
            raise ValueError(
                "The AI model returned an empty answer."
            )

        if not result.get("done", False):
            raise RuntimeError(
                "AI generation did not complete."
            )

        # ==========================================
        # PERFORMANCE ANALYTICS
        # ==========================================

        generated_tokens = result.get(
            "eval_count", 0
        )

        input_tokens = result.get(
            "prompt_eval_count", 0
        )

        generation_duration = (
            result.get("eval_duration", 0)
            / 1_000_000_000
        )

        tokens_per_second = (
            generated_tokens / generation_duration
            if generation_duration > 0
            else 0
        )

        # ==========================================
        # RETURN STRUCTURED RESULT
        # ==========================================

        return {
            "answer": answer,

            "model": LLM_MODEL,

            "response_time": round(
                response_time, 3
            ),

            "input_tokens": input_tokens,

            "generated_tokens": generated_tokens,

            "tokens_per_second": round(
                tokens_per_second, 2
            ),

            "completed": result.get(
                "done", False
            ),

            "finish_reason": result.get(
                "done_reason", "unknown"
            )
        }

    except requests.exceptions.ConnectionError as error:

        raise RuntimeError(
            "Cannot connect to Ollama. "
            "Please make sure Ollama is running."
        ) from error

    except requests.exceptions.Timeout as error:

        raise RuntimeError(
            "AI response timed out."
        ) from error

    except requests.exceptions.RequestException as error:

        raise RuntimeError(
            f"Ollama API error: {error}"
        ) from error
