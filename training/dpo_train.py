#!/usr/bin/env python3
"""
DPO (Direct Preference Optimization) trainer for Qwen4-35B-A3B MoE model.
Loads the champion BF16 model, trains LoRA using DPO loss on contrastive pairs,
saves merged BF16, quantizes to NVFP4, and runs eval gates.
"""
import argparse, json, math, os, sys, time, gc
from pathlib import Path
import torch
from torch import nn
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from peft import LoraConfig, get_peft_model, TaskType

ROOT = Path("/opt/llms/autonoma")
BF16_PATH = "/pool/llms/Qwen4-35B-A3B-SelfTrained-merged_all_lr4e6-BF16"
NVFP4_PATH = "/opt/llms/Qwen4-35B-A3B-Uncensored-DeCCP-NVFP4"

def format_chat prompt, response, thinking):
    """Format a prompt+response into chat template."""
    messages = []
    messages.append({"role": "user", "content": prompt})
    if thinking:
        messages.append({"role": "assistant", "content": f"<think>\n{thinking}\n</think>\n{response}"})
    else:
        messages.append({"role": "assistant", "content": response})
    return messages

def get_log_probs(model, input_ids, attention_mask, labels):
    """Compute per-token log probabilities for the given labels."""
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits.float()
    # Shift for next-token prediction
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    shift_mask = attention_mask[..., 1:].contiguous()
    log_probs = torch.log_softmax(shift_logits, dim=-1)
    token_log_probs = torch.gather(log_probs, -1, shift_labels.unsqueeze(-1)).squeeze(-1)
    # Mask out padding
    token_log_probs = token_log_probs * shift_mask
    return token_log_probs, shift_mask

def sequence_log_prob(model, input_ids, attention_mask, labels):
    """Compute total log probability of a sequence."""
    token_log_probs, shift_mask = get_log_probs(model, input_ids, attention_mask, labels)
    # Sum only over non-padding tokens
    return (token_log_probs * shift_mask).sum(dim=-1)

def dpo_loss(policy_chosen_logps, policy_rejected_logps, 
             ref_chosen_logps, ref_rejected_logps, beta=0.1):
    """Standard DPO loss."""
    # Advantage: how much more likely the policy prefers chosen over rejected
    # compared to the reference model
    policy_advantage = policy_chosen_logps - policy_rejected_logps
    ref_advantage = ref_chosen_logps - ref_rejected_logps
    # DPO loss
    loss = -torch.nn.functional.logsigmoid(beta * (policy_advantage - ref_advantage))
    return loss.mean()

def train_dpo(args):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    
    print(f"[DPO_TRAIN] Loading reference model from {BF16_PATH}...", flush=True)
    t0 = time.time()
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BF16_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load base model in BF16
    model = AutoModelForCausalLM.from_pretrained(
        BF16_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",  # Spread across 4 GPUs
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    print(f"[DPO_TRAIN] Model loaded in {time.time()-t0:.1f}s", flush=True)
    
    # Freeze base model and add LoRA
    for param in model.parameters():
        param.requires_grad = False
    
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[DPO_TRAIN] LoRA r={args.rank}: {trainable_params:,} trainable params", flush=True)
    
    # Load contrastive pairs
    pairs_path = Path(args.dataset)
    pairs = []
    with open(pairs_path) as f:
        for line in f:
            pairs.append(json.loads(line))
    print(f"[DPO_TRAIN] Loaded {len(pairs)} contrastive pairs from {pairs_path}", flush=True)
    
    # Prepare training data
    training_examples = []
    for pair in pairs:
        prompt = pair["prompt"]
        chosen_thinking = pair.get("chosen_thinking", "")
        chosen_response = pair.get("chosen_response", "")
        rejected_thinking = pair.get("rejected_thinking", "")
        rejected_response = pair.get("rejected_response", "")
        
        # Format chosen (prompt + thinking + response)
        chosen_text = prompt
        if chosen_thinking:
            chosen_text += f"\n\n<think>\n{chosen_thinking}\n</think>\n\n{chosen_response}"
        else:
            chosen_text += f"\n\n{chosen_response}"
        
        # Format rejected
        rejected_text = prompt
        if rejected_thinking:
            rejected_text += f"\n\n<think>\n{rejected_thinking}\n</think>\n\n{rejected_response}"
        else:
            rejected_text += f"\n\n{rejected_response}"
        
        training_examples.append({
            "prompt": prompt,
            "chosen": chosen_text,
            "rejected": rejected_text,
            "pillar": pair.get("pillar", "unknown"),
        })
    
    # Tokenize
    def tokenize_pair(ex):
        prompt_ids = tokenizer.encode(ex["prompt"], add_special_tokens=False)
        chosen_ids = tokenizer.encode(ex["chosen"], add_special_tokens=False)
        rejected_ids = tokenizer.encode(ex["rejected"], add_special_tokens=False)
        
        # For DPO, we train on the full sequence (prompt + response)
        # The prompt tokens are masked out in the loss
        chosen_input = prompt_ids + chosen_ids[len(prompt_ids):] if chosen_ids[:len(prompt_ids)] == prompt_ids else prompt_ids + chosen_ids
        rejected_input = prompt_ids + rejected_ids[len(prompt_ids):] if rejected_ids[:len(prompt_ids)] == prompt_ids else prompt_ids + rejected_ids
        
        return {
            "prompt_len": len(prompt_ids),
            "chosen_ids": chosen_input,
            "rejected_ids": rejected_input,
            "pillar": ex["pillar"],
        }
    
    print(f"[DPO_TRAIN] Tokenizing {len(training_examples)} examples...", flush=True)
    tokenized = [tokenize_pair(ex) for ex in training_examples]
    
    # Optimizer
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )
    
    # Training loop
    model.train()
    batch_size = args.batch_size
    num_epochs = args.epochs
    beta = args.beta
    total_steps = len(tokenized) * num_epochs
    step = 0
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        order = list(range(len(tokenized)))
        torch.shuffle = True  # shuffle
        import random
        random.shuffle(order)
        
        for i in range(0, len(order), batch_size):
            batch_indices = order[i:i+batch_size]
            batch = [tokenized[j] for j in batch_indices]
            
            # Prepare batch
            max_len = max(max(len(ex["chosen_ids"]), len(ex["rejected_ids"])) for ex in batch)
            
            chosen_input_ids = []
            chosen_attention = []
            chosen_labels = []
            rejected_input_ids = []
            rejected_attention = []
            rejected_labels = []
            
            for ex in batch:
                # Chosen
                c_ids = ex["chosen_ids"][:max_len]
                c_pad = max_len - len(c_ids)
                chosen_input_ids.append(c_ids + [tokenizer.pad_token_id] * c_pad)
                chosen_attention.append([1] * len(c_ids) + [0] * c_pad)
                # Mask prompt tokens in labels
                c_labels = [-100] * ex["prompt_len"] + c_ids[ex["prompt_len"]:]
                c_labels += [-100] * c_pad
                chosen_labels.append(c_labels)
                
                # Rejected
                r_ids = ex["rejected_ids"][:max_len]
                r_pad = max_len - len(r_ids)
                rejected_input_ids.append(r_ids + [tokenizer.pad_token_id] * r_pad)
                rejected_attention.append([1] * len(r_ids) + [0] * r_pad)
                r_labels = [-100] * ex["prompt_len"] + r_ids[ex["prompt_len"]:]
                r_labels += [-100] * r_pad
                rejected_labels.append(r_labels)
            
            chosen_input_ids = torch.tensor(chosen_input_ids, device=device)
            chosen_attention = torch.tensor(chosen_attention, device=device)
            chosen_labels = torch.tensor(chosen_labels, device=device)
            rejected_input_ids = torch.tensor(rejected_input_ids, device=device)
            rejected_attention = torch.tensor(rejected_attention, device=device)
            rejected_labels = torch.tensor(rejected_labels, device=device)
            
            # Compute policy log probs
            policy_chosen_lp = sequence_log_prob(model, chosen_input_ids, chosen_attention, chosen_labels)
            policy_rejected_lp = sequence_log_prob(model, rejected_input_ids, rejected_attention, rejected_labels)
            
            # Compute reference log probs (with LoRA disabled)
            with model.disable_adapter():
                ref_chosen_lp = sequence_log_prob(model, chosen_input_ids, chosen_attention, chosen_labels)
                ref_rejected_lp = sequence_log_prob(model, rejected_input_ids, rejected_attention, rejected_labels)
            
            # DPO loss
            loss = dpo_loss(policy_chosen_lp, policy_rejected_lp, 
                          ref_chosen_lp, ref_rejected_lp, beta=beta)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            step += 1
            epoch_loss += loss.item()
            
            if step % 5 == 0 or step == 1:
                accuracy = (policy_chosen_lp > policy_rejected_lp).float().mean().item()
                print(f"[DPO_TRAIN] Step {step}/{total_steps} | loss={loss.item():.4f} | "
                      f"pref_acc={accuracy:.2f} | chosen_lp={policy_chosen_lp.mean().item():.2f} | "
                      f"rejected_lp={policy_rejected_lp.mean().item():.2f}", flush=True)
        
        avg_loss = epoch_loss / len(tokenized)
        print(f"[DPO_TRAIN] Epoch {epoch+1}/{num_epochs}: avg_loss={avg_loss:.4f}", flush=True)
    
    # Save merged BF16 model
    print(f"[DPO_TRAIN] Merging LoRA weights into base model...", flush=True)
    model = model.merge_and_unload()
    output_path = f"/pool/llms/Qwen4-35B-A3B-SelfTrained-{args.tag}-BF16"
    model.save_pretrained(output_path, safe_serialization=True)
    print(f"[DPO_TRAIN] Saved BF16 model to {output_path}", flush=True)
    
    return output_path

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--beta", type=float, default=0.1)
    args = ap.parse_args()
    
    train_dpo(args)
