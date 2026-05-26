# 项目总结

## vLLM V1 一轮推理主线

vLLM V1 一轮推理就是：

EngineCore.step 调 Scheduler 选 token 和分配 KV block；

GPUModelRunner 根据 SchedulerOutput 准备 input_ids、positions、block_tables、slot_mappings；

模型 forward 得到 hidden_states；

sample_tokens 根据 logits_indices 取最后位置算 logits 并采样；

postprocess 把 sampled token 写回 request state，供下一轮继续生成。
