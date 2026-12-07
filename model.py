"""
LoRA Fine-Tune a Tiny Chat Model with Unsloth

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_base_model_and_tokenizer
from unsloth import FastLanguageModel
def load_base_model_and_tokenizer(model_name='unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit', max_seq_length=256):
    """Load a 4-bit quantized causal LM and its tokenizer via Unsloth.

    Returns:
        (model, tokenizer)
    """
    # TODO: call FastLanguageModel.from_pretrained with 4-bit loading and return (model, tokenizer)
    model, tokenizer =  FastLanguageModel.from_pretrained(model_name, max_seq_length = max_seq_length, load_in_4bit=True)
    return (model, tokenizer)

# Step 2 - count_total_parameters
def count_total_parameters(model):
    """Return the total number of parameters in `model` as a Python int."""
    # TODO: sum p.numel() over every parameter tensor in the module
    return sum(p.numel() for p in model.parameters())

# Step 3 - is_model_4bit_quantized
import bitsandbytes as bnb

def is_model_4bit_quantized(model):
    """Return True if any submodule of `model` is a bitsandbytes 4-bit linear layer."""
    # TODO: walk the model's submodules and check for a bitsandbytes Linear4bit instance
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and not isinstance(module, bnb.nn.Linear4bit) and name != 'lm_head':
            return False
    return True

# Step 4 - ensure_pad_token
def ensure_pad_token(tokenizer):
    """Guarantee tokenizer.pad_token is not None; fall back to eos_token."""
    # TODO: if the tokenizer is missing a pad token, reuse its eos token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

# Step 5 - get_lora_target_modules
def get_lora_target_modules():
    """Return the attention projection module name suffixes for LoRA."""
    # TODO: return the list of attention projection module names LoRA should adapt
    return ['q_proj', 'k_proj', 'v_proj', 'o_proj']

# Step 6 - attach_lora_adapters
def attach_lora_adapters(model, r=8, lora_alpha=16, target_modules=None):
    """Wrap the base model with LoRA adapters and return the PEFT model."""
    # TODO: wrap `model` with LoRA via FastLanguageModel.get_peft_model using r, lora_alpha, target_modules
    model = FastLanguageModel.get_peft_model(
        model,
        r = r,
        lora_alpha = lora_alpha,
        target_modules = get_lora_target_modules() if target_modules == None else target_modules,
        lora_dropout = 0,
        bias = "none",
    )
    return model

# Step 7 - count_trainable_parameters
def count_trainable_parameters(model):
    """Return the number of trainable parameters in `model`."""
    # TODO: sum p.numel() over model.parameters() where requires_grad is True
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Step 8 - trainable_fraction
def trainable_fraction(trainable_count, total_count):
    # TODO: return the fraction of parameters that are trainable.
    return float(trainable_count / total_count)

# Step 9 - build_instruction_examples
def build_instruction_examples():
    """Return a small list of {'instruction', 'response'} dicts for SFT."""
    # TODO: return a tiny hand-written list of instruction/response example dicts.
    return [
        {'instruction' : 'How could we slow down the energy depletion',
        'response' : 'We can focus on EV and dispensible sources by saving renewables, biogas instead of fuels etc.'},
        {'instruction' : 'How is GPT 3 better than GPT 2',
        'response' : 'GPT 3 is post trained by RLHF with better architectural learning than GPT 2'},
        {'instruction' : 'What is 2 + 7',
        'response' : '0 in Z3, 1 in Z4 and Z2, 2 in Z7, 3 in Z6, 4 in Z5, and 9 in all other rings'}    
    ]

# Step 10 - format_instruction_example
def format_instruction_example(example):
    """Return a single training string with role markers for instruction and response."""
    # TODO: combine example['instruction'] and example['response'] into one string
    return f"### Instruction:\n{example['instruction']}\n\n### Response:\n{example['response']}"

# Step 11 - format_all_examples
def format_all_examples(examples):
    """Format each instruction/response dict into a training string."""
    # TODO: apply format_instruction_example to every example and return the list
    return_str = []
    for x in examples:
        return_str.append(format_instruction_example(x))
    return return_str

# Step 12 - build_text_dataset
from datasets import Dataset as d
import numpy as np
def build_text_dataset(texts):
    """Wrap a list of training strings in a HF Dataset with a 'text' column."""
    # TODO: return a datasets.Dataset with one 'text' column holding the given strings
    data = {"text" : texts}
    return d.from_dict(data)

# Step 13 - tokenize_text
def tokenize_text(tokenizer, text):
    """Tokenize a single string and return a list[int] of input ids."""
    # TODO: call the tokenizer on text and return its input_ids as a plain list
    return list(tokenizer(text)['input_ids'])

# Step 14 - count_tokens
def count_tokens(input_ids):
    """Return the number of tokens in a tokenized example."""
    # TODO: return the length of the input_ids sequence
    return len(input_ids)

# Step 15 - build_training_arguments
from transformers import TrainingArguments
def build_training_arguments(output_dir='./sft_out', max_steps=5, learning_rate=2e-4):
    """Return featherweight TrainingArguments for the SFT run."""
    # TODO: build TrainingArguments with batch size 1, given max_steps, given lr, bf16 or fp16.
    return TrainingArguments(
        output_dir = output_dir,
        per_device_train_batch_size = 1,
        max_steps=max_steps,
        learning_rate=learning_rate,
        logging_steps=1,
        fp16 = False if torch.cuda.is_bf16_supported() else True,
        bf16 = True if torch.cuda.is_bf16_supported() else False,
        optim='adamw_8bit'
    )

# Step 16 - build_sft_trainer
from trl import SFTTrainer
def build_sft_trainer(model, tokenizer, dataset, training_args, max_seq_length=256):
    """Construct a trl SFTTrainer over dataset['text'] ready to .train()."""
    # TODO: wire model, tokenizer, dataset, and training_args into an SFTTrainer
    
    trainer = SFTTrainer(model, processing_class = tokenizer, train_dataset = dataset, args=training_args)
    return trainer

# Step 17 - run_sft_training
def run_sft_training(trainer):
    """Run a few SFT steps and return the final training loss as a float."""
    # TODO: drive the trainer through its short optimization run and return the final loss
    Trainoutput = trainer.train()
    return Trainoutput.training_loss

# Step 18 - switch_to_inference_mode
def switch_to_inference_mode(model):
    """Switch the LoRA-tuned model into Unsloth's fast inference mode and return it."""
    # TODO: call the Unsloth helper that prepares the model for fast generation
    FastLanguageModel.for_inference(model)
    return model

# Step 19 - build_chat_prompt
def build_chat_prompt(tokenizer, instruction):
    """Return a chat-template prompt string ready for assistant generation."""
    # TODO: wrap the instruction as a user turn and produce the assistant-generation prompt string
    messages = [
        {"role" : "user", "content" : instruction}
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    return prompt_text

# Step 20 - generate_reply
def generate_reply(model, tokenizer, prompt, max_new_tokens=32):
    """Greedy-generate a reply for `prompt` and return the decoded text."""
    # TODO: tokenize prompt, run model.generate with do_sample=False, decode new tokens only
    input_tokens_ids = tokenizer(prompt, return_tensors='pt').to(model.device)
    prompt_length = input_tokens_ids["input_ids"].shape[1]

    with torch.no_grad():
        output_ids = model.generate(
            **input_tokens_ids,
            max_new_tokens = max_new_tokens,
            do_sample = False,
        )
    new_token_ids = output_ids[0][prompt_length:]
    return tokenizer.decode(new_token_ids, skip_special_tokens=True)

