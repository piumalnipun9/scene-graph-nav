#!/bin/bash
# The language model behind the spoken commands: our own Ollama server, apart from the machine's shared one.
#   bash scripts/llm.sh start <gpu> | pull <model> | log | stop
# A newer Ollama than the machine has: unpack its release into $SGN_LLM_DIR/app, it is used if it is there.
# Models go to $SGN_LLM_DIR (default data/llm); address 127.0.0.1:$SGN_LLM_PORT (default 11500)
cd "$(dirname "$0")/.." || exit 1
dir=${SGN_LLM_DIR:-$PWD/data/llm}; port=${SGN_LLM_PORT:-11500}
mkdir -p "$dir"
export OLLAMA_HOST=127.0.0.1:$port OLLAMA_MODELS=$dir/models
[ -x "$dir/app/bin/ollama" ] && PATH=$dir/app/bin:$PATH
case $1 in
  start)
    if [ -f "$dir/pid" ] && kill -0 "$(cat "$dir/pid")" 2>/dev/null; then echo "already running"; exit 0; fi
    id=$(nvidia-smi -i "${2:?which GPU}" --query-gpu=uuid --format=csv,noheader) || exit 1
    # cuda_v12: its cuda_v13 has no code for GPUs as old as the RTX 5000 and compiles for minutes at the first use.
    # Newer versions also find the GPUs through Vulkan, which does not look at CUDA_VISIBLE_DEVICES
    CUDA_VISIBLE_DEVICES=$id OLLAMA_LLM_LIBRARY=${SGN_LLM_LIBRARY:-cuda_v12} OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1 OLLAMA_KEEP_ALIVE=-1 OLLAMA_NUM_PARALLEL=1 \
      OLLAMA_FLASH_ATTENTION=1 nohup ollama serve > "$dir/log" 2>&1 </dev/null &
    echo $! > "$dir/pid"
    for _ in $(seq 80); do grep -q "inference compute" "$dir/log" && break; sleep 0.5; done
    sleep 1
    if [ "$(grep -c "inference compute" "$dir/log")" != 1 ] || ! grep "inference compute" "$dir/log" | grep -q "library=CUDA"; then
      echo "not exactly one CUDA GPU:"; grep "inference compute" "$dir/log"; kill "$(cat "$dir/pid")"; rm "$dir/pid"; exit 1
    fi
    echo "ready on $OLLAMA_HOST, GPU $2" ;;
  pull) ollama pull "${2:?which model}" 2>&1 | tail -n 1 ;;
  log) tail -n "${2:-30}" "$dir/log" ;;
  stop) [ -f "$dir/pid" ] && kill "$(cat "$dir/pid")" && rm "$dir/pid" && echo stopped ;;
  *) sed -n 2,5p "$0" ;;
esac
