欢迎大家来到我的wiki，这里我将展示我的学习笔记。

## PyTorch教程

- [数据加载](https://github.com/wangdongxuking61/AI_note/wiki/PyTorch%E6%95%B0%E6%8D%AE%E5%8A%A0%E8%BD%BD)
- [分布式训练](https://github.com/wangdongxuking61/AI_note/wiki/PyTorch%E5%88%86%E5%B8%83%E5%BC%8F%E8%AE%AD%E7%BB%83)
- [半精度训练](https://github.com/wangdongxuking61/AI_note/wiki/PyTorch%E5%8D%8A%E7%B2%BE%E5%BA%A6%E8%AE%AD%E7%BB%83)
- [混合精度训练](https://github.com/wangdongxuking61/AI_note/wiki/PyTorch%E6%B7%B7%E5%90%88%E7%B2%BE%E5%BA%A6%E8%AE%AD%E7%BB%83)

## 数据生成

- （TODO）(半)自动化标注
- GAN样本生成

## 模型训练

- 单卡性能优化
  - [数据加载IO优化](https://github.com/wangdongxuking61/AI_note/wiki/%E6%95%B0%E6%8D%AE%E5%8A%A0%E8%BD%BDIO%E4%BC%98%E5%8C%96)
  - （TODO）混合精度训练
  - 卷积加速等基于GPU/FPGA/D芯片的优化加速
  - 算子融合
- 分布式训练
  - 梯度聚合算法优化
  - （TODO）梯度pipeline
  - 基于RDMA的传输优化
  - 基于NVLink的传输优化
  - （TODO）梯度压缩
  - 模型并行场景下的子图任务调度
  - EASGD梯度下降方法优化
- 模型精度优化
  - 学习速率调整
    - （TODO）LARS
  - 动量修正
- autoML
  - （TODO）超参数自动调优
  - （TODO）搜索网络
    - google
    - 旷视

## 模型部署

- 模型压缩
  - （TODO）DEEP COMPRESSION
    - prune
    - quantize
    - Huffman coding
  - 低秩分解
  - 压缩卷积滤波器
  - 知识精炼
- （TODO）模型runtime(TensorRT、onnxruntime)
  - 算子融合
- 对抗样本攻击（to write）
  - 反演到训练时

## 算法

- （TODO）机器学习
- CV
  - （TODO）目标检测
  - 人脸
- NLP
- （TODO）知识图谱