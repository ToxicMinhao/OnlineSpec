"""Portable CPU-test recipe; model and request files are created by each test."""

CONFIG_TOML = '''
[models]
target = "target"
draft = "draft"

[collection]
requests = "requests.json"

[online]
output_dir = "online-output"
events = 2

[evaluation]
requests = "evaluation-inputs.json"
repeats = 1

[training]
seed = 17
responses_per_event = 128
passes_per_event = 2
microbatch_size = 1
accumulation_steps = 2
context_limit = 4096
max_anchors_per_response = 512
projection_chunk_blocks = 8
learning_rate = 3e-4
weight_decay = 0.01
max_grad_norm = 1.0
loss_decay_gamma = 7.0
shuffle_responses = true
parameter_dtype = "bfloat16"
probability_dtype = "bfloat16"
optimizer = "bf16_adamw"
learning_rate_schedule = "constant"
attention_backend = "flex_attention"

[objective]
first_error_redistribution_fraction = 0.5
prefix_probability_smoothing = 0.5
prefix_relative_cap = 0.25
denominator_epsilon = 1e-6

[serving]
runtime = "sglang"
context_limit = 4096
block_size = 16
max_new_tokens = 2048
concurrency = 1
greedy = true
parameter_dtype = "bfloat16"
attention_backend = "fa3"
memory_fraction = 0.88
chunked_prefill_tokens = 4096
cuda_graphs = true
cuda_graph_max_batch_size = 1
'''
