#!/bin/bash
# 合并模型分片
# 用法: bash merge_model.sh
cat llm_model_v2_epoch7_aa llm_model_v2_epoch7_ab > llm_model_v2_resume_epoch_7.pth
echo "✅ 合并完成: llm_model_v2_resume_epoch_7.pth ($(ls -lh llm_model_v2_resume_epoch_7.pth | awk '{print $5}'))"