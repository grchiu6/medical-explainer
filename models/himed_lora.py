"""HiMed-8B + a Phase B LoRA adapter (path in the HIMED_ADAPTER environment variable).

Same prompt formatting, generation defaults and decoding as models/himed.py; only the weights differ.
A separate module name keeps tuned-model outputs (himed_lora_<condition>_raw.csv) apart from the base model's.
MODEL_ID records the adapter path in the run config.
"""

import os

from models import himed

_loaded_adapter = None


def _adapter() -> str:
    path = os.environ.get("HIMED_ADAPTER")
    if not path:
        raise RuntimeError("HIMED_ADAPTER is not set: export HIMED_ADAPTER=<checkpoint dir> before running himed_lora")
    return path


MODEL_ID = f"{himed._MODEL_NAME}+lora:{os.environ.get('HIMED_ADAPTER', '<unset>')}"


def _load() -> None:
    global _loaded_adapter
    path = _adapter()
    if _loaded_adapter == path:
        return
    from peft import PeftModel

    himed._load_model()
    print(f"Loading LoRA adapter {path}")
    himed._model = PeftModel.from_pretrained(himed._model, path)
    himed._model.eval()
    _loaded_adapter = path


def get_answer(prompt: str, gen_kwargs: dict | None = None, system_prompt: str | None = None) -> str:
    _load()
    return himed.get_answer(prompt, gen_kwargs=gen_kwargs, system_prompt=system_prompt)
