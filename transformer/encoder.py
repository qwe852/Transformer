import torch
from torch import nn
import math
from transformer.components import MultiHeadAttention, FeedForwardNetwork, ResidualConnection, LayerNorm

class EncoderBlock(nn.Module):
     
    def __init__(self, 
                 features: int, # 特征维度d_model
                 self_attention : MultiHeadAttention, # 多头自注意力模块
                 FFN : FeedForwardNetwork, # 前馈神经网络模块
                 dropout :float):# dropout率
        super().__init__()       # 初始化父类
        self.self_attention = self_attention
        self.FFN = FFN
        self.residual_conn = nn.ModuleList([ResidualConnection(features, dropout) for _ in range (2)])
        # 使用ModuleList存储两个残差连接模块，分别用于自注意力和前馈神经网络的残差连接
        # 定义forword方法
    def forward(self, x, src_mask):
        x = self.residual_conn[0](x, lambda x : self.self_attention(x, x, x, src_mask))
        # 调用自注意力模块，并与之前保存的x进行残差连接，得到新的x
        x = self.residual_conn[1](x, self.FFN)
        #  调用前馈神经网络模块，并与之前保存的x进行残差连接，得到新的x
        return x
        # 返回最终的x，作为编码器块的输出
    
class Encoder(nn.Module):

    def __init__(self, features: int, layers : nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNorm(features)
        # 进行层归一化，确保输出的特征维度为features

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
            # 依次通过每个编码器块，更新x的值
        return self.norm(x)
