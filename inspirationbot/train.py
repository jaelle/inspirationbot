"""Fine-tune GPT-2 on prepared, genre-tagged book summaries."""
import argparse
import json
from pathlib import Path
import random


def train(data_dir, output_dir, *, checkpoint='openai-community/gpt2', epochs=1, batch_size=2, block_size=128, max_steps=None, learning_rate=5e-5, seed=1):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if epochs < 1 or batch_size < 1 or block_size < 16 or (max_steps is not None and max_steps < 1):
        raise ValueError('Epochs, batch size, and steps must be positive; block size must be at least 16.')
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError('Output directory is not empty. Choose a new directory to preserve an existing model.')
    genres = json.loads((data_dir/'genres.json').read_text(encoding='utf-8'))
    random.seed(seed); torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=False)
    tokenizer.add_special_tokens({'additional_special_tokens':[f'<{tag}_bos>' for tag in genres], 'eos_token':'<eos>', 'pad_token':'<pad>'})
    model = AutoModelForCausalLM.from_pretrained(checkpoint, trust_remote_code=False)
    model.resize_token_embeddings(len(tokenizer))
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    context = getattr(model.config, 'max_position_embeddings', 1024)
    if block_size > context:
        raise ValueError(f'Block size exceeds this model’s {context}-token context.')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu': torch.set_num_threads(min(torch.get_num_threads(),4))
    model.to(device)
    def encode(split):
        records = [json.loads(line) for line in (data_dir/(split+'.jsonl')).read_text(encoding='utf-8').splitlines() if line.strip()]
        if not records: raise ValueError(f'The {split} split is empty.')
        return tokenizer([r['text'] for r in records], truncation=True, max_length=block_size)['input_ids']
    def collate(rows):
        batch = tokenizer.pad({'input_ids':rows}, padding=True, return_tensors='pt')
        batch['labels'] = batch['input_ids'].clone()
        batch['labels'][batch['attention_mask']==0] = -100
        return {key:value.to(device) for key,value in batch.items()}
    train_loader = DataLoader(encode('train'), batch_size=batch_size, shuffle=True, collate_fn=collate)
    validation_loader = DataLoader(encode('validation'), batch_size=batch_size, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    step = 0
    model.train()
    for epoch in range(epochs):
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            if not torch.isfinite(loss): raise RuntimeError('Training produced a non-finite loss.')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            step += 1
            if step == 1 or step % 25 == 0: print(f'Step {step}: training loss {loss.item():.4f}', flush=True)
            if max_steps and step >= max_steps: break
        if max_steps and step >= max_steps: break
    model.eval()
    total_loss = total_tokens = 0
    with torch.inference_mode():
        for batch in validation_loader:
            tokens = (batch['labels'][:,1:] != -100).sum().item()
            loss = model(**batch).loss.item()
            total_loss += loss*tokens; total_tokens += tokens
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir); tokenizer.save_pretrained(output_dir)
    metadata = {'genres':genres, 'base_checkpoint':checkpoint, 'training_steps':step, 'seed':seed, 'block_size':block_size, 'validation_loss':total_loss/total_tokens if total_tokens else None, 'source':'https://www.cs.cmu.edu/~dbamman/booksummaries.html'}
    (output_dir/'inspirationbot.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(metadata,indent=2))
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data/genres'))
    parser.add_argument('--output',type=Path,default=Path('models/genre-model'))
    parser.add_argument('--checkpoint',default='openai-community/gpt2')
    parser.add_argument('--epochs',type=int,default=1)
    parser.add_argument('--batch-size',type=int,default=2)
    parser.add_argument('--block-size',type=int,default=128)
    parser.add_argument('--max-steps',type=int)
    args = parser.parse_args()
    train(args.data,args.output,checkpoint=args.checkpoint,epochs=args.epochs,batch_size=args.batch_size,block_size=args.block_size,max_steps=args.max_steps)


if __name__ == '__main__': main()
