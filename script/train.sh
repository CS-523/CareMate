export SWIFT_PATCH_CONV3D=1
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
export IMAGE_MAX_TOKEN_NUM=1024
export CUDA_VISIBLE_DEVICES=0

swift sft \
    --model Qwen/Qwen3-VL-2B-Instruct \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#2000' \
    --train_type lora \
    --torch_dtype float16 \
    --quant_bits 4 \
    --quant_method bnb \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --attn_impl sdpa \
    --freeze_vit true \
    --freeze_aligner true \
    --target_modules all-linear \
    --lora_rank 8 \
    --lora_alpha 32 \
    --gradient_checkpointing true \
    --max_length 2048 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --save_steps 50 \
    --logging_steps 5 \
    --output_dir output_demo \
    --dataset_num_proc 4
	
