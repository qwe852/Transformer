import warnings
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace
from pathlib import Path
from data_prep import DataPrep, causal_mask
from transformer.transformer import build_model
from config import get_config, get_weights_file_path
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import torchmetrics

# ensures that during inference the encoder operates only once on encoder_input
def greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_trgt, max_len, device):
    sos_idx = tokenizer_trgt.token_to_id('[SOS]')
    eos_idx = tokenizer_trgt.token_to_id('[EOS]')

    # Precompute the encoder output and reuse it for every step
    encoder_output = model.encode(source, source_mask)

    # Initialize the decoder input with the sos token
    decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(source).to(device)

    while True:
        if decoder_input.size(1) == max_len:
            break

        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)
        out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)

        # get next token
        prob = model.project(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        decoder_input = torch.cat(
            [decoder_input, torch.empty(1, 1).type_as(source).fill_(next_word.item()).to(device)], dim=1
        )

        if next_word == eos_idx:
            break

    return decoder_input.squeeze(0)


def run_validation(model, val_ds, tokenizer_src, tokenizer_trgt, max_len, device, print_msg, global_step, writer, num_samples=5):
    model.eval()
    count = 0

    source_texts = []
    ground_truth = []
    predicted = []

    with torch.no_grad():
        for batch in val_ds:
            count += 1
            encoder_input = batch['encoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)

            assert encoder_input.size(0) == 1, "Batch size must be 1 for validation"

            model_output = greedy_decode(model, encoder_input, encoder_mask, tokenizer_src, tokenizer_trgt, max_len , device)

            source_text = batch['src_text'][0]
            target_text = batch['trgt_text'][0]
            model_output_text = tokenizer_trgt.decode(model_output.detach().cpu().numpy())

            source_texts.append(source_text)
            ground_truth.append(target_text)
            predicted.append(model_output_text)
            
            # Print the source, target and model output
            print_msg(f"{f'SOURCE: ':>12}{source_text}")
            print_msg(f"{f'TARGET: ':>12}{target_text}")
            print_msg(f"{f'PREDICTED: ':>12}{model_output_text}")

            if count == num_samples:
                break

        if writer:

            # Compute the BLEU metric
            metric = torchmetrics.BLEUScore()
            bleu = metric(predicted, ground_truth)
            writer.add_scalar('validation BLEU', bleu, global_step)
            writer.flush()


def get_all_sentences(dataset, lang):
    for item in dataset:
        yield item['translation'][lang]

def build_tokenizer(config, dataset, lang):
    # 构造tokenizer
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        tokenizer = Tokenizer(WordLevel(unk_token = '[UNK]'))
        # 创建Tokenizer对象，将每个词作为一个token，将未知词划为Unkown
        tokenizer.pre_tokenizer = Whitespace()
        # 设置预分词器为 Whitespace(),在遍历数据集时，将句子分割成单词，然后再将单词转换为token id
        trainer = WordLevelTrainer(special_tokens = ['[UNK]','[PAD]','[EOS]','[SOS]'], min_frequency=2)
        # 创建WordLevelTrainer对象，指定特殊token和最小词频。特殊token包括未知词、填充符、句子结束符和句子开始符。
        tokenizer.train_from_iterator(get_all_sentences(dataset, lang), trainer = trainer)
        # 使用迭代器来获取并训练数据集，并返回一个迭代器
        tokenizer.save(str(tokenizer_path))# 保存
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        # 从文件加载tokenizer
    
    return tokenizer

def get_dataset(config):
    raw_ds = load_dataset('Helsinki-NLP/opus_books', f'{config["lang_src"]}-{config["lang_trgt"]}', split = 'train')
    # 加载数据集，从config中获取翻译语言和目标语言
    tokenizer_src = build_tokenizer(config, raw_ds, config['lang_src'])
    tokenizer_trgt = build_tokenizer(config, raw_ds, config['lang_trgt'])
    # 创建源语言和目标语言token
    train_size = int(0.9 * len(raw_ds))
    train_ds_raw, val_ds_raw = random_split(raw_ds, [train_size, len(raw_ds)-train_size])
    # 切分训练集和测试集
    train_ds = DataPrep(train_ds_raw, tokenizer_src, tokenizer_trgt, config['lang_src'], config['lang_trgt'], config['seq_len'])
    val_ds = DataPrep(val_ds_raw, tokenizer_src, tokenizer_trgt, config['lang_src'], config['lang_trgt'], config['seq_len'])
    # 创建DataPrep对象，传入原始数据集、tokenizer、源语言和目标语言、以及最大序列长度等参数。
    # DataPrep类会对数据进行预处理，包括将文本转换为token id、创建输入和标签等。
    # get max seq_len for src and trgt sentences
    max_len_src = 0
    max_len_trgt = 0

    for item in raw_ds:
        src_ids = tokenizer_src.encode(item['translation'][config['lang_src']]).ids
        trgt_ids = tokenizer_trgt.encode(item['translation'][config['lang_trgt']]).ids
        # 使用tokenizer对源语言文本进行编码，得到对应的token id列表
        max_len_src = max(max_len_src, len(src_ids))
        max_len_trgt = max(max_len_trgt, len(trgt_ids))
    
    train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    val_dataloader = DataLoader(val_ds, batch_size=1, shuffle=True)

    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_trgt

def get_model(config, vocab_src_len, vocab_trgt_len):
    model = build_model(vocab_src_len, vocab_trgt_len, config['seq_len'], config['seq_len'], config['d_model'])
    return model

def train_model(config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    Path(config['model_folder']).mkdir(parents=True, exist_ok=True)
    # 如果不存在模型文件，则使用pathlib.Path 创建模型保存文件夹。parents=True 表示如果父目录也不存在则一并创建，
    # exist_ok=True 表示如果文件夹已存在则不报错。

    train_dataloader, val_dataloader, tokenizer_src, tokenizer_trgt = get_dataset(config)
    # 获取训练数据加载器、验证数据加载器以及源语言和目标语言的 tokenizer
    model = get_model(config, tokenizer_src.get_vocab_size(), tokenizer_trgt.get_vocab_size()).to(device)
    # 构建Transformer模型，传入配置和源/目标语言的词汇表大小，并将模型移动到指定的设备（GPU 或 CPU）
    writer = SummaryWriter(config['experiment_name'])
    # 创建一个SummaryWriter对象，用于将训练过程中的指标和模型参数记录到 TensorBoard 中。experiment_name 参数指定了 TensorBoard 日志文件的保存路径。
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], eps=1e-9)
    # 使用Adam优化器，传入模型参数，学习率从配置中获取，epsilon 设为 1e-9
    initial_epoch = 0
    global_step = 0
    if config['preload']:
        model_filename = get_weights_file_path(config, config['preload'])
        print(f'preloading {model_filename}')
        state = torch.load(model_filename)
        initial_epoch = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer_state_dict'])
        global_step = state['global_step']

    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer_src.token_to_id('[PAD]'), label_smoothing=0.1).to(device)

    for epoch in range(initial_epoch, config['num_epochs']):
        model.train()
        batch_iterator = tqdm(train_dataloader, desc=f'Processing epoch {epoch:02d}')
        # 使用tqdm包装训练数据加载器，显示进度条，描述当前 epoch
        for batch in batch_iterator:

            encoder_input = batch['encoder_input'].to(device) # (batch_size, seq_len) 即token ID序列
            decoder_input = batch['decoder_input'].to(device) # (batch_size, seq_len)
            
            encoder_mask = batch['encoder_mask'].to(device) 
            # (batch_size, 1, 1, seq_len) as it only masks [PAD] tokens
            # 编码器掩码形状为 (batch, 1, 1, seq_len)，用于掩盖填充位置，使其在注意力计算中不起作用
            decoder_mask = batch['decoder_mask'].to(device) 
            # (batch_size, 1, seq_len, seq_len) it masks [PAD] and 'future' tokens
            # 解码器掩码形状为 (batch, 1, seq_len, seq_len)，用于掩盖填充位置和未来位置，使其在自注意力计算中不起作用

            encoder_output = model.encode(encoder_input, encoder_mask) 
            # (batch_size, seq_len, d_model)接受编码器输入和掩码，返回编码器输出
            decoder_output = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
            # 接受编码器输出、编码器掩码、解码器输入和解码器掩码，返回解码器输出，形状 (batch, seq_len, d_model)
        
            proj_output = model.project(decoder_output)
            # 得到每个位置对目标词汇的logits
            label = batch['label'].to(device)
            # ground truth
            # (batch_size, trgt_vocab_size) --> (B * seq_len, trgt_vocab_size)
            loss = loss_fn(proj_output.view(-1, tokenizer_trgt.get_vocab_size()), label.view(-1))
            batch_iterator.set_postfix({f"loss" : f"{loss.item():6.3f}"})
            # 显示当前轮次的损失值
            # logging
            writer.add_scalar("train loss", loss.item(), global_step)
            writer.flush()
            # 将当前损失记录到 TensorBoard，横坐标为全局步数，并刷新写入器
            # Backpropagation
            loss.backward()
            # 反向传播
            # Update weights
            optimizer.step()
            optimizer.zero_grad()
            # 更新模型参数，然后将优化器的梯度清零

            global_step += 1
        
        run_validation(model, val_dataloader, tokenizer_src, tokenizer_trgt, config['seq_len'], device, lambda msg: batch_iterator.write(msg), global_step, writer)
        # 在每个 epoch 结束后运行验证，传入模型、验证数据加载器、tokenizer、最大序列长度、设备、一个用于打印消息的函数（这里使用 tqdm 的 write 方法来避免与进度条冲突）、全局步数和 TensorBoard 写入器
        model_filename = get_weights_file_path(config, f'{epoch:02d}')
        torch.save({
            'epoch' : epoch,
            'model_state_dict' : model.state_dict(),
            'optimizer_state_dict' : optimizer.state_dict(),
            'global_step' : global_step
        }, model_filename)
        # 保存模型状态，包括当前 epoch、模型参数、优化器状态和全局步数，文件名根据配置和当前 epoch 生成

if __name__=="__main__":
    #warnings.filterwarnings('ignore')
    config = get_config()
    train_model(config)
