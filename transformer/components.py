import torch
from torch import nn
import math

class InputEmbeddings(nn.Module):

    def __init__(self, d_model :int, vocab_size :int):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)

class PositionalEncodings(nn.Module):
    
    def __init__(self, d_model :int, seq_len :int, dropout :float):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(seq_len, d_model) 
        # 初始化一个全零张量pe，形状为 (seq_len, d_model)
        position = torch.arange(0,seq_len, dtype=torch.float).unsqueeze(1)
        # position是一个形状为 (seq_len, 1) 的张量，包含从0到seq_len-1的整数，表示每个位置的索引
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        # 生成从0到d_model-1的偶数索引的张量，形状为 (d_model/2,)并将其乘以一个缩放因子，得到div_term
        pe[:, 0::2] = torch.sin(position * div_term)
        # 选取所有行（位置）和偶数列，赋值为sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # 对于偶数 d_model 索引使用正弦，对于奇数索引使用余弦

        pe = pe.unsqueeze(0)
        # 将pe的形状从 (seq_len, d_model) 扩展为 (1, seq_len, d_model)，以便在后续的计算中进行广播
        self.register_buffer("pe", pe)
        # 将pe注册为模型的缓冲区，这意味着它不会被视为模型的参数，不会在训练过程中更新，但会随模型一起保存和加载
    def forward(self, x):      # x的形状为 (batch, seq_len, d_model)
        x = x + self.pe[:, :x.shape[1], :].detach()
        # 将输入x与位置编码相加，位置编码通过切片操作选择与输入序列长度匹配的部分，并使用detach()方法确保位置编码在反向传播过程中不更新
        return self.dropout(x)

class LayerNorm(nn.Module):

    def __init__(self, features: int, eps :float = 10**-6):
        super().__init__()
        self.eps = eps #保存eps，供向前传播使用
        self.alpha = nn.Parameter(torch.ones(features)) # 保存可学习的缩放参数alpha，初始化为全1，维度为features
        self.beta = nn.Parameter(torch.ones(features)) # 保存可学习的偏移参数beta，初始化为全1，维度为features

    def forward(self, x):
        mean = x.mean(dim = -1, keepdim = True)
        std = x.std(dim = -1, keepdim = True)
        # 计算输入x的均值和标准差，沿着最后一个维度计算，并保持维度不变（keepdim=True），以便后续的广播操作
        return self.alpha * ((x - mean)/(std + self.eps)) + self.beta
    # 对输入x进行层归一化处理，首先将x减去均值并除以标准差（加上一个小的eps以避免除零），然后乘以可学习的缩放参数alpha，并加上可学习的偏移参数beta，最后返回归一化后的结果
    # 是一个均值为0，标准差为1的归一化结果，并且通过alpha和beta进行缩放和平移，
    # 从而让模型能够自适应地调整数据分布，恢复必要的表达能力
class FeedForwardNetwork(nn.Module):
    # 前馈神经网络模块，包含两个线性层和一个ReLU激活函数
    def __init__(self, d_model :int, d_ff :int, dropout :float):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff) # 512 --> 2048 with W1 and b1
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model) # 2048 --> 512 with W2 and b2

    def forward(self, x):
        # (batch, seq_len, d_model) --> (batch, seq_len, d_ff) --> (batch, seq_len, d_model)
        return self.linear2(self.dropout(torch.relu(self.linear1(x))))
    
class MultiHeadAttention(nn.Module):

    def __init__(self, d_model :int, h :int,  dropout :float):
        super().__init__()
        self.d_model = d_model
        self.h = h

        assert d_model % h == 0, "d_model not divisible by h"
        self.d_k = d_model // h
        # d_k是每个头的维度，等于d_model除以h，确保每个头的维度相等且总维度为d_model

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        # 创建四个线性变换层，并且输入和输出的维度都是d_model
        self.dropout = nn.Dropout(dropout)
    
    @staticmethod
    def attention(query, key, value, mask, dropout :nn.Dropout):
        d_k  = query.shape[-1]

        # (batch, h, seq_len, d_k) --> (batch, h, seq_len, seq_len)
        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)
        # 计算注意力分数Attni，首先将查询（query）与键（key）的转置进行矩阵乘法，然后除以d_k的平方根进行缩放，以稳定梯度。
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        # 如果掩码不为None，则将掩码位置的注意力分数设置为一个非常大的负数（-1e9），
        # 以确保这些位置在softmax后得到的权重接近于0，从而在计算加权平均时被忽略。
        attention_scores = attention_scores.softmax(dim = -1)
        # 沿着最后一个维度进行softmax计算
        # 对注意力分数进行softmax归一化，使得每个位置的分数转换为概率分布
        if dropout is not None:
            attention_scores = dropout(attention_scores)
        
        return (attention_scores @ value), attention_scores
        # 最后将注意力权重与值（value）进行矩阵乘法，得到加权平均后的输出Zi
    
    def forward(self, q, k, v, mask):
        query = self.W_q(q) # (batch, seq_len, d_model)
        key = self.W_k(k)
        value = self.W_v(v)

        # (batch, seq_len, d_model) -split to smaller matrices-> (batch, seq_length, h , d_k) -transpose-> (batch, h, seq_len, d_k)
        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1, 2)
        # 使用view切分多头
        x, self.attention_scores = MultiHeadAttention.attention(query, key, value, mask, self.dropout)
        # 调用静态方法attention
        # (batch, h, seq_len, d_k) --> (batch, seq_len, h, d_k) -concat all heads-> (batch, seq_len, d_model)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k)
        # -1表示自动推断维度，h * d_k等于d_model
        # (batch, seq_len, d_model)
        return self.W_o(x)
    
class ResidualConnection(nn.Module):

    def __init__(self, features: int, dropout :float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNorm(features)
        # LayerNorm来保证输入和输出的特征维度一致，以便进行残差连接

    def forward(self, x, sublayer):
        # apply layer norm first then add sublayer
        return x + self.dropout(sublayer(self.norm(x)))
    # 先对输入进行层归一化，然后将归一化后的输入传递给子层（sublayer），最后将子层的输出与原始输入x进行残差连接，并应用dropout。
    # 相加，形成残差连接。这有助于缓解梯度消失问题，让信息更直接地流过深层网络