import torch
from torch import nn
import math
from transformer.components import InputEmbeddings, PositionalEncodings, MultiHeadAttention, FeedForwardNetwork, ResidualConnection, LayerNorm
from transformer.encoder import EncoderBlock, Encoder
from transformer.decoder import DecoderBlock, Decoder, ProjectionLayer

class Transformer(nn.Module):

    def __init__(self,
                 encoder : Encoder,
                 decoder : Decoder,
                 src_embed : InputEmbeddings,
                 trgt_embed : InputEmbeddings,
                 src_pos : PositionalEncodings,
                 trgt_pos : PositionalEncodings,
                 proj_layer : ProjectionLayer):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.trgt_embed = trgt_embed
        self.src_pos = src_pos
        self.trgt_pos = trgt_pos
        self.proj_layer = proj_layer
    
    def encode(self, src, src_mask):
        src = self.src_embed(src)
        src = self.src_pos(src)
        return self.encoder(src, src_mask)
    
    def decode(self, encoder_output, src_mask, trgt, trgt_mask):
        trgt = self.trgt_embed(trgt)
        trgt = self.trgt_pos(trgt)
        return self.decoder(trgt, encoder_output, src_mask, trgt_mask)
    
    def project(self, x):
        return self.proj_layer(x)

def build_model(src_vocab_size :int, trgt_vocab_size :int, src_seq_len :int, trgt_seq_len :int, d_model :int = 512, d_ff :int = 2048,N :int = 6, h :int = 8, dropout :float = 0.25):

    src_embed = InputEmbeddings(d_model, src_vocab_size)
    trgt_embed = InputEmbeddings(d_model, trgt_vocab_size)
    # 输入嵌入层的输入参数包括特征维度d_model和词汇表大小vocab_size，分别用于源语言和目标语言的输入嵌入层

    src_pos = PositionalEncodings(d_model, src_seq_len, dropout)
    trgt_pos = PositionalEncodings(d_model, trgt_seq_len, dropout)
    # 位置编码器的输入参数包括特征维度d_model、序列长度seq_len和dropout率，分别用于源语言和目标语言的位置编码器

    encoder_blocks = []
    for _ in range(N):
        self_attention = MultiHeadAttention(d_model, h, dropout)
        ffn = FeedForwardNetwork(d_model , d_ff, dropout)
        encoder_block = EncoderBlock(d_model, self_attention, ffn, dropout)
        encoder_blocks.append(encoder_block)
    
    decoder_blocks = []
    for _ in range(N):
        self_attention = MultiHeadAttention(d_model, h, dropout)
        cross_attention = MultiHeadAttention(d_model, h, dropout)
        ffn = FeedForwardNetwork(d_model , d_ff, dropout)
        decoder_block = DecoderBlock(d_model, self_attention, cross_attention, ffn, dropout)
        decoder_blocks.append(decoder_block)
    # 构建编码器块和解码器块的列表，使用循环来创建N个编码器块和N个解码器块，每个块都包含多头自注意力模块、前馈神经网络模块和残差连接模块
    encoder = Encoder(d_model, nn.ModuleList(encoder_blocks))
    decoder = Decoder(d_model, nn.ModuleList(decoder_blocks))
    # 创建编码器和解码器实例，传入特征维度d_model和编码器块列表、解码器块列表
    projection_layer = ProjectionLayer(d_model, trgt_vocab_size)
    # 创建投影层实例，传入特征维度d_model和目标语言的词汇表大小trgt_vocab_size
    transformer = Transformer(encoder, decoder, src_embed, trgt_embed, src_pos, trgt_pos, projection_layer)
    # 创建Transformer模型实例，传入编码器、解码器、输入嵌入层、位置编码器和投影层

    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    # 对模型的参数进行初始化，使用Xavier均匀分布初始化权重参数，条件是参数的维度大于1（即权重矩阵而非偏置向量）
    
    return transformer
    


