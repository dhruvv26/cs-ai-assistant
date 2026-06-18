from typing import Optional
from llama_cpp import Llama

def generate_with_llama(prompt: str, model_path: str, max_tokens: int = 256):
    try:
        from llama_cpp import Llama
    except Exception as e:
        raise RuntimeError("llama-cpp-python not installed. Run `pip install llama-cpp-python`") from e

    llm = Llama(model_path=model_path, verbose=False)
    
    template = f"[INST] {prompt} [/INST]"
    
    r = llm.create_completion(
        prompt=template,
        max_tokens=max_tokens,
        temperature=0.7,
        top_p=0.5,
        repeat_penalty=1.2,
        stop=["</s>", "[/INST]"],
        stream=False,
    )
    
    return r["choices"][0]["text"].strip()

def generate_with_gpt4all(prompt: str, model_name: str = "gpt4all-lora"):
    raise NotImplementedError("GPT4All not implemented yet. Please use llama-cpp-python.")