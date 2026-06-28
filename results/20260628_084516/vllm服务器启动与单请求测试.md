启动服务：
```bash
python python/infinilm/server/inference_server.py --device ascend --model=/workspace/9g_8b_thinking --temperature 1.0 --top-p 0.8 --top-k 1 --port 8102 --tp 1 --max-new-tokens 4096 --num-blocks 6144 --max-batch-size 64 --ignore-eos
```

vllm测评结果：
```bash
vllm bench serve \
    --backend openai-chat \
    --model 9g_8b_thinking \
    --tokenizer /workspace/9g_8b_thinking \
    --trust-remote-code \
    --endpoint /v1/chat/completions \
    --request-rate inf \
    --port 8102 \
    --num-prompts 1 \
    --max-concurrency 1 \
    --random-input-len 32 \
    --extra-body '{"max_tokens": 256}'
INFO 06-28 08:34:30 [__init__.py:44] Available plugins for group vllm.platform_plugins:
INFO 06-28 08:34:30 [__init__.py:46] - ascend -> vllm_ascend:register
INFO 06-28 08:34:30 [__init__.py:49] All plugins in this group will be loaded. Set `VLLM_PLUGINS` to control which plugins to load.
INFO 06-28 08:34:30 [__init__.py:238] Platform plugin ascend is activated
INFO 06-28 08:34:30 [platform.py:61] [vllm-ascend] - Breakable cudagraph is force disabled on Ascend because DeepSeek V4 PIECEWISE cudagraph is not supported yet.
/usr/local/python3.12.13/lib/python3.12/site-packages/transformers/loss/loss_for_object_detection.py:27: UserWarning: A NumPy version >=1.22.4 and <2.3.0 is required for this version of SciPy (detected version 2.4.6)
  from scipy.optimize import linear_sum_assignment
2026-06-28 08:34:34,866 - 12899 - ServiceProfiler - INFO - VLLM_USE_V1 not set, auto-detected via vLLM 0.21.0+empty: default 1
WARNING 06-28 08:34:35 [registry.py:960] Model architecture DeepseekV4ForCausalLM is already registered, and will be overwritten by the new model class vllm_ascend.models.deepseek_v4:AscendDeepseekV4ForCausalLM.
WARNING 06-28 08:34:35 [registry.py:960] Model architecture DeepSeekV4MTPModel is already registered, and will be overwritten by the new model class vllm_ascend.models.deepseek_v4_mtp:DeepSeekV4MTP.
INFO 06-28 08:34:35 [__init__.py:110] Registered model loader `<class 'vllm_ascend.model_loader.netloader.netloader.ModelNetLoaderElastic'>` with load format `netloader`
INFO 06-28 08:34:35 [__init__.py:110] Registered model loader `<class 'vllm_ascend.model_loader.rfork.rfork_loader.RForkModelLoader'>` with load format `rfork`
Namespace(subparser='bench', bench_type='serve', dispatch_function=<function BenchmarkServingSubcommand.cmd at 0xfffeb0dd9940>, trust_remote_code=True, seed=0, num_prompts=1, dataset_name='random', no_stream=False, dataset_path=None, no_oversample=False, skip_chat_template=False, enable_multimodal_chat=False, disable_shuffle=False, custom_output_len=256, spec_bench_output_len=256, spec_bench_category=None, sonnet_input_len=550, sonnet_output_len=150, sonnet_prefix_len=200, sharegpt_output_len=None, blazedit_min_distance=0.0, blazedit_max_distance=1.0, asr_max_audio_len_sec=inf, asr_min_audio_len_sec=0.0, random_input_len=32, random_output_len=128, random_range_ratio='0.0', random_prefix_len=0, random_batch_size=1, no_reranker=False, random_mm_base_items_per_request=1, random_mm_num_mm_items_range_ratio=0.0, random_mm_limit_mm_per_prompt={'image': 255, 'video': 1}, random_mm_bucket_config={(256, 256, 1): 0.5, (720, 1280, 1): 0.5, (720, 1280, 16): 0.0}, hf_subset=None, hf_split=None, hf_name=None, hf_output_len=None, prefix_repetition_prefix_len=256, prefix_repetition_suffix_len=256, prefix_repetition_num_prefixes=10, prefix_repetition_output_len=128, speed_bench_dataset_subset='qualitative', speed_bench_output_len=4096, speed_bench_category=None, label=None, backend='openai-chat', base_url=None, host='127.0.0.1', port=8102, endpoint='/v1/chat/completions', header=None, max_concurrency=1, model='9g_8b_thinking', input_len=None, output_len=None, tokenizer='/workspace/9g_8b_thinking', tokenizer_mode='auto', use_beam_search=False, logprobs=None, request_rate=inf, burstiness=1.0, disable_tqdm=False, num_warmups=0, profile=False, save_result=False, save_detailed=False, append_result=False, metadata=None, result_dir=None, result_filename=None, ignore_eos=False, percentile_metrics=None, metric_percentiles='99', goodput=None, request_id_prefix='bench-40bfb737-', top_p=None, top_k=None, min_p=None, temperature=None, frequency_penalty=None, presence_penalty=None, repetition_penalty=None, served_model_name=None, lora_modules=None, lora_assignment='random', ramp_up_strategy=None, ramp_up_start_rps=None, ramp_up_end_rps=None, ready_check_timeout_sec=0, extra_body={'max_tokens': 256}, skip_tokenizer_init=False, insecure=False, plot_timeline=False, timeline_itl_thresholds='25,50', plot_dataset_stats=False)
INFO 06-28 08:34:36 [utils.py:90] Sampling input_len from [31, 31] and output_len from [128, 128]
WARNING: vllm bench serve no longer sets temperature==0 (greedy) in requests by default. The default will be determined on the server side and can be model/API specific. For the old behavior, include --temperature=0.
Starting initial single prompt test run...
Skipping endpoint ready check.
Starting main benchmark run...
Traffic request rate: inf
Burstiness factor: 1.0 (Poisson process)
Maximum request concurrency: 1
100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 1/1 [00:19<00:00, 19.89s/it]
tip: install termplotlib and gnuplot to plot the metrics
============ Serving Benchmark Result ============
Successful requests:                     1
Failed requests:                         0
Maximum request concurrency:             1
Benchmark duration (s):                  19.89
Total input tokens:                      31
Total generated tokens:                  255
Request throughput (req/s):              0.05
Output token throughput (tok/s):         12.82
Peak output token throughput (tok/s):    14.00
Peak concurrent requests:                1.00
Total token throughput (tok/s):          14.38
---------------Time to First Token----------------
Mean TTFT (ms):                          722.91
Median TTFT (ms):                        722.91
P99 TTFT (ms):                           722.91
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          75.46
Median TPOT (ms):                        75.46
P99 TPOT (ms):                           75.46
---------------Inter-token Latency----------------
Mean ITL (ms):                           75.16
Median ITL (ms):                         75.14
P99 ITL (ms):                            76.65
==================================================
sys:1: DeprecationWarning: builtin type swigvarlink has no __module__ attribute
```
