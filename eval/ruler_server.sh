# Append ENABLE_SP and SPEC_CONFIG_PATH if nececssary
# export SPEC_CONFIG_PATH=../configs/config_p1_full_lah8.yaml
# export SPEC_CONFIG_PATH=../configs/config_p3_full_lah8.yaml
# export SPEC_CONFIG_PATH=../configs/config_p1_full.yaml
# export SPEC_CONFIG_PATH=../configs/config_p3_full.yaml
export SPEC_CONFIG_PATH=../configs/config_p5_full.yaml
# export SPEC_CONFIG_PATH=../configs/config_p5_full_lah8.yaml
# export SPEC_CONFIG_PATH=../configs/config_p7_full.yaml
# export SPEC_CONFIG_PATH=../configs/config_p7_full_lah8.yaml
# export SPEC_CONFIG_PATH=../configs/config_p9_full.yaml

# export ENABLE_SP=/nvmedata/hf_checkpoints/Llama-3.2-1B-Instruct
# MODEL_PATH=/nvmedata/hf_checkpoints/Meta-Llama-3.1-8B-Instruct
export ENABLE_SP=/nvmedata/hf_checkpoints/Qwen3-4B-Instruct-2507
MODEL_PATH=Qwen/Qwen3-32B
PORT=5000

export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1     # only needed if vLLM complains about max_model_len

CUDA_VISIBLE_DEVICES=0,1,2,3 python ruler_server.py \
    --rope-scaling '{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}' \
    --model $MODEL_PATH \
    --tensor-parallel-size 4 \
    --gpu-memory-utilization 0.95 \
    --port $PORT
