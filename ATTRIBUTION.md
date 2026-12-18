# Attribution & Provenance

This adapter (`Ornith-1.5-9B-pi`) is released under the **MIT License** and builds cleanly on permissively licensed open-weights foundations:

1. **Base Model (`MIT`):**
   - [ornith-ai/Ornith-1.5-9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B) (and official GGUF [ornith-ai/Ornith-1.5-9B-GGUF](https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF)), `qwen3_5` hybrid GDN + full-attention architecture.
2. **Local Trajectory Teacher Stack (`Apache-2.0`):**
   - Base teacher weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`Apache-2.0`).
   - Upstream `pi` harness RL LoRA component: [harness-hub/Qwen4-35B-A3B-pi-adapted](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) (`Apache-2.0`), composed orthogonally (`cosine = -0.0001`) with local `qwen4-m3pro-turbo` `shorter_think_lora` (`r=16`) into an exact `r=48` local teacher.
3. **Agent Harness & Runtime:**
   - [pi coding agent](https://github.com/earendil-works/pi)
   - [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`convert_lora_to_gguf.py` and `llama-server`)
4. **Training & Evaluation Data:**
   - All 80 rejection-sampled training trajectories and 16 independent dev-validation trajectories were synthesized and hidden-test verified locally on fresh Python-stdlib repositories with zero overlap against the 27 held-out evaluation tasks (16 multi-file repos + 11 short coding/audit tasks).
