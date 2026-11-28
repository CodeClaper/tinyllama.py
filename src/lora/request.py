from dataclasses import dataclass

@dataclass
class LoRARequest:
    """ Request for LoRA adapter. """

    lora_name: str
    lora_id: int
    lora_local_path: str

