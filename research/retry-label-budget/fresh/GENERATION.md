# Fresh candidate generation

Used the author-published [Qwen2.5-1.5B-Instruct Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/main), [llama.cpp b12994](https://github.com/ggml-org/llama.cpp/releases/tag/b12994), and [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/). No data was sent to an inference provider. Five CPU threads and one model slot were used; latency here is diagnostic only. The frozen manifest defines the 48-article panel and excludes questions from the prior pilot's article sets.

In a clean run folder, copy generate_fresh.py and prior-pilot-exclusions.json, get the official SQuAD train-v2.0.json, and verify the model hash in model.sha256. Run `python generate_fresh.py train-v2.0.json prior-pilot-exclusions.json --freeze` before starting inference. Then run llama-server with `-m qwen.gguf --host 127.0.0.1 --port 17862 -c 1536 -t 5 -np 1` and run the same Python command without `--freeze`. For a smaller software-only check use the tracked scored candidate indicators and skip generation.

