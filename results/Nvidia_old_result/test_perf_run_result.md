## scripts/test_perf.py 测试
测试命令：
```bash
python python/infinilm/server/inference_server.py --device nvidia --model /data/9g_8b_thinking/ &

python scripts/test_perf.py --verbose
```

```bash
=== 📊 性能指标汇总 () ===
------------------------------------------------------------
并发数                     : 20
请求总数                    : 64
成功请求数                   : 64
总耗时                     : 609.50 s
总输出token数               : 29224
请求速率 (RPS)              : 0.11 requests/s
------------------------------------------------------------
Average latency         : 162.32 s
Average TTFT            : 152.83 s
Avg time per token      : 413.04 ms/token
Avg Token generation speed: 4.19 tokens/s
```

## jiuge_ppl.py 测试
jiuge_ppl.py 测试脚本有transformer，tokenlizer等兼容性的问题，换了一下我重写的跑的结果

```python
root@097874a72cb1:/data/InfiniLM# python -c "
import torch, math
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
model_path = '/data/9g_8b_thinking/'
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.float16).to('cuda')
model.eval()
dataset = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')
seq_len = 512
texts = [t.strip() for t in dataset['text'] if len(t.strip()) > 0]
input_ids_list = []
for t in texts:
    ids = tokenizer.encode(t)
    for i in range(0, len(ids) - seq_len + 1, seq_len):
        input_ids_list.append(ids[i:i+seq_len])
total_nll = 0
total_tokens = 0
with torch.no_grad():
    for ids in input_ids_list:
        input_ids = torch.tensor(ids, device='cuda')
        inputs = input_ids[:-1].unsqueeze(0)
        labels = input_ids[1:].unsqueeze(0)
        logits = model(inputs, use_cache=False).logits
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        nll = -log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1).sum().item()
        total_nll += nll
        total_tokens += labels.numel()
ppl = math.exp(total_nll / total_tokens)
print(f'Torch Perplexity: {ppl:.2f}')
"
You are attempting to use Flash Attention 2.0 with a model not initialized on GPU. Make sure to move the model to GPU after initializing it on CPU with `model.to('cuda')`.
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████| 4/4 [00:01<00:00,  2.21it/s]
Torch Perplexity: 12.86
```
