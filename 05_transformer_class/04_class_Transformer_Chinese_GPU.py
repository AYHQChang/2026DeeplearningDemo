# -*- coding: utf-8 -*-
"""
基于 Transformer 的中文情感分类（GPU 版）

本脚本以 class_Transformer_GPU.py 为基础改写，主要改动：
1. 数据集：由英文 IMDB 替换为中文 ChnSentiCorp 酒店评论数据集
   （原始 7766 条中文酒店评论，去重后 7765 条，1=正面，0=负面，
   是最常用的中文情感二分类数据集之一）；
2. 新增中文分词模块：使用 jieba 对中文句子进行分词，再构建词表；
3. 模型细节：句首加入 <cls>，用其输出作为句向量，并用 padding mask
   忽略补齐的 <pad> 位置（比原脚本直接取最后一个时间步更稳定）；
4. 其余流程（词表构建、Dataset/DataLoader、Transformer/LSTM 模型、GPU 训练、
   预测示例）与原脚本保持一致，便于对比学习。

运行环境：
    pip install torch jieba matplotlib

运行方式：
    python class_Transformer_Chinese_GPU.py
"""

import os
import re
import csv
import random
import logging
import shutil
import urllib.request

import jieba
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from collections import Counter

# 让 matplotlib 正常显示中文
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

# jieba 首次加载词典时会输出日志，这里只保留警告信息
jieba.setLogLevel(logging.WARNING)

# 固定随机种子，保证每次运行结果尽量一致
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# -------------------------- 0. 设备选择（GPU优先）--------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备：{device}")
if device.type == "cuda":
    print(f"GPU型号：{torch.cuda.get_device_name(0)}")
    torch.backends.cudnn.benchmark = True  # 加速卷积/矩阵运算

# -------------------------- 1. 数据集准备（中文 ChnSentiCorp）--------------------------
DATA_FILE = "ChnSentiCorp_htl_all.csv"

# 数据集下载地址（按顺序尝试，哪个能通就用哪个）
DOWNLOAD_URLS = [
    "https://cdn.jsdelivr.net/gh/SophonPlus/ChineseNlpCorpus@master/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv",
    "https://raw.githubusercontent.com/SophonPlus/ChineseNlpCorpus/master/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv",
]


def download_dataset():
    """若本地没有数据文件，则自动从网络下载 ChnSentiCorp 数据集"""
    if os.path.exists(DATA_FILE) and os.path.getsize(DATA_FILE) > 100_000:
        print(f"检测到本地数据集：{DATA_FILE}")
        return DATA_FILE

    last_error = None
    for url in DOWNLOAD_URLS:
        tmp_file = DATA_FILE + ".part"
        try:
            print(f"正在下载数据集：{url}")
            with urllib.request.urlopen(url, timeout=60) as response, \
                    open(tmp_file, "wb") as f:
                shutil.copyfileobj(response, f)

            if os.path.getsize(tmp_file) < 100_000:
                raise RuntimeError("下载文件过小，可能下载失败")

            os.replace(tmp_file, DATA_FILE)
            print("数据集下载完成")
            return DATA_FILE
        except Exception as e:
            last_error = e
            print(f"下载失败：{e}")
            if os.path.exists(tmp_file):
                os.remove(tmp_file)

    raise RuntimeError(
        f"无法下载数据集，请手动下载 ChnSentiCorp_htl_all.csv 放到当前目录。\n"
        f"下载地址：{DOWNLOAD_URLS[0]}\n最后错误：{last_error}"
    )


def read_chnsenticorp(path):
    """读取 CSV 文件，返回评论文本列表和标签列表（1=正面，0=负面）"""
    rows = None
    # 该数据集通常是 UTF-8，但网上流传的版本也可能是 GB18030，这里都兼容
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            with open(path, "r", encoding=encoding, newline="") as f:
                rows = list(csv.DictReader(f))
            break
        except UnicodeDecodeError:
            continue

    if rows is None:
        raise RuntimeError("无法识别数据集编码，请检查文件是否完整")

    texts, labels = [], []
    seen = set()
    for row in rows:
        review = (row.get("review") or "").strip()
        label = (row.get("label") or "").strip()
        if not review or label not in ("0", "1"):
            continue
        # 去掉完全重复的样本，避免训练集/测试集泄漏
        key = (review, label)
        if key in seen:
            continue
        seen.add(key)
        texts.append(review)
        labels.append(int(label))

    return texts, labels


def split_dataset(texts, labels, test_size=0.2, seed=SEED):
    """按标签分层划分训练集/测试集，保持正负样本比例一致"""
    random.seed(seed)
    train_texts, train_labels = [], []
    test_texts, test_labels = [], []

    for label in (0, 1):
        indices = [i for i, y in enumerate(labels) if y == label]
        random.shuffle(indices)
        n_test = max(1, int(len(indices) * test_size))

        for i in indices[:n_test]:
            test_texts.append(texts[i])
            test_labels.append(labels[i])
        for i in indices[n_test:]:
            train_texts.append(texts[i])
            train_labels.append(labels[i])

    # 打乱顺序，避免同类样本连续出现
    train_data = list(zip(train_texts, train_labels))
    test_data = list(zip(test_texts, test_labels))
    random.shuffle(train_data)
    random.shuffle(test_data)

    train_texts, train_labels = zip(*train_data)
    test_texts, test_labels = zip(*test_data)
    return list(train_texts), list(train_labels), list(test_texts), list(test_labels)


# 加载数据
data_path = download_dataset()
all_texts, all_labels = read_chnsenticorp(data_path)
train_texts, train_labels, test_texts, test_labels = split_dataset(all_texts, all_labels)

print(f"数据集总数：{len(all_texts)}")
print(f"训练集：{len(train_texts)} 条，测试集：{len(test_texts)} 条")
print(f"训练集标签分布：正面 {sum(train_labels)} 条，负面 {len(train_labels) - sum(train_labels)} 条")

# -------------------------- 2. 中文文本预处理（新增 jieba 分词）--------------------------
def preprocess_text(text):
    """
    中文文本预处理：
    1. 转小写；
    2. 只保留汉字、英文字母和数字，去掉标点、表情等噪声；
    3. 使用 jieba 进行中文分词；
    4. 过滤空白词和纯数字词。
    """
    text = text.lower()
    # \u4e00-\u9fa5 是常用汉字的 Unicode 范围
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]+", " ", text)

    words = jieba.lcut(text)
    words = [word.strip() for word in words if word.strip()]
    words = [word for word in words if not word.isdigit()]
    return words


print("\n正在进行中文分词...")
train_texts_processed = [preprocess_text(text) for text in train_texts]
test_texts_processed = [preprocess_text(text) for text in test_texts]

# 查看分词效果
print("分词示例：")
for text, words in zip(train_texts[:3], train_texts_processed[:3]):
    print(f"  原文：{text[:50]}")
    print(f"  分词：{' / '.join(words[:30])}")
    print("-" * 30)

# -------------------------- 3. 构建词汇表（保持不变）--------------------------
def build_vocab(texts, max_vocab_size=20000, min_freq=2):
    """构建词汇表：词→索引映射（中文词表通常比英文大，这里取 20000）"""
    word_counter = Counter()
    for words in texts:
        word_counter.update(words)
    # 只保留出现次数不少于 min_freq 的词，减少生僻词/错别字带来的噪声
    common_words = [(word, freq) for word, freq in word_counter.most_common(max_vocab_size)
                    if freq >= min_freq]
    # <cls> 放在句首，用它的输出作为整句话的表示
    word2idx = {"<pad>": 0, "<unk>": 1, "<cls>": 2}
    for idx, (word, _) in enumerate(common_words, start=3):
        word2idx[word] = idx
    return word2idx


vocab = build_vocab(train_texts_processed, max_vocab_size=20000)
vocab_size = len(vocab)
print(f"词汇表大小：{vocab_size}")

# -------------------------- 4. 文本转索引序列（保持不变）--------------------------
def text_to_sequence(words, word2idx, max_seq_len=100):
    """将词语列表转为固定长度的索引序列（句首加 <cls>，不足补 <pad>，超出截断）"""
    # 句首加入 <cls>，Transformer 用它的输出作为整句话的语义表示
    indices = [word2idx["<cls>"]] + [word2idx.get(word, 1) for word in words]
    if len(indices) > max_seq_len:
        indices = indices[:max_seq_len]
    else:
        indices = indices + [0] * (max_seq_len - len(indices))
    return torch.tensor(indices, dtype=torch.long)


max_seq_len = 100

train_sequences = [text_to_sequence(words, vocab, max_seq_len) for words in train_texts_processed]
test_sequences = [text_to_sequence(words, vocab, max_seq_len) for words in test_texts_processed]

train_labels_tensor = torch.tensor(train_labels, dtype=torch.long)
test_labels_tensor = torch.tensor(test_labels, dtype=torch.long)

# -------------------------- 5. 自定义数据集（保持不变）--------------------------
class SentimentDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


batch_size = 64
train_dataset = SentimentDataset(train_sequences, train_labels_tensor)
test_dataset = SentimentDataset(test_sequences, test_labels_tensor)

# 若使用GPU，可开启pin_memory配合non_blocking加速数据传输
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                          pin_memory=(device.type == "cuda"))
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                         pin_memory=(device.type == "cuda"))

# -------------------------- 6. 模型定义（替换为Transformer）--------------------------
class TransformerClassifier(nn.Module):
    """基于Transformer的情感分类模型"""
    def __init__(self, vocab_size, embedding_dim, num_heads, hidden_dim, num_layers, output_dim,
                 max_seq_len=100, dropout=0.3):
        super().__init__()
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # 位置编码（Transformer需要位置信息）
        self.pos_encoder = nn.Embedding(max_seq_len, embedding_dim)

        # Transformer编码器层
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,      # 防止小数据集过拟合
            batch_first=True      # 使输入格式为 (batch, seq, feature)
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)

        # 分类头
        self.fc = nn.Linear(embedding_dim, output_dim)

        self.max_seq_len = max_seq_len

    def forward(self, x):
        # x: (batch_size, max_seq_len)
        batch_size, seq_len = x.size()

        # 计算 padding mask：True 表示该位置是 <pad>，注意力计算时会被忽略
        padding_mask = (x == 0)  # (batch_size, seq_len)

        # 生成位置索引（已在forward内部使用x.device，自动跟随输入设备）
        pos_indices = torch.arange(seq_len, device=x.device).unsqueeze(0).repeat(batch_size, 1)  # (batch_size, seq_len)

        # 词嵌入 + 位置编码
        embed = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        pos_embed = self.pos_encoder(pos_indices)  # (batch_size, seq_len, embedding_dim)
        x = embed + pos_embed  # (batch_size, seq_len, embedding_dim)

        # Transformer编码（忽略 padding 位置）
        transformer_out = self.transformer_encoder(x, src_key_padding_mask=padding_mask)  # (batch_size, seq_len, embedding_dim)

        # 取句首 [CLS] 位置的输出作为整句话的表示
        cls_out = transformer_out[:, 0, :]  # (batch_size, embedding_dim)

        # 分类输出
        out = self.fc(cls_out)  # (batch_size, output_dim)
        return out


class SimpleLSTM(nn.Module):
    """保留LSTM模型作为对比（使用掩码平均池化，避免 <pad> 影响句向量）"""
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        mask = (x != 0).unsqueeze(-1).float()  # (batch_size, seq_len, 1)
        embed = self.embedding(x)  # (batch_size, max_seq_len, embedding_dim)
        lstm_out, (hidden, cell) = self.lstm(embed)  # lstm_out: (batch_size, seq_len, hidden_dim)

        # 只对真实词位置求平均，忽略 padding
        summed = (lstm_out * mask).sum(dim=1)  # (batch_size, hidden_dim)
        lengths = mask.sum(dim=1).clamp(min=1.0)  # (batch_size, 1)
        sentence_vec = summed / lengths
        out = self.fc(sentence_vec)  # (batch_size, output_dim)
        return out

# -------------------------- 7. 模型训练与测试（改为GPU训练）--------------------------
def train_model(model, train_loader, test_loader, epochs=5, lr=0.001, weight_decay=0.0, device=device):
    """模型训练通用函数（支持GPU）"""
    model = model.to(device)  # 将模型移动到设备
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_losses = []
    test_accs = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for sequences, labels in train_loader:
            # 将数据移动到设备
            sequences = sequences.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for sequences, labels in test_loader:
                sequences = sequences.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                outputs = model(sequences)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        test_acc = correct / total
        test_accs.append(test_acc)

        print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {avg_train_loss:.4f}, Test Acc: {test_acc:.4f}")

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="训练损失")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(test_accs, label="测试准确率", color="orange")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return model

# -------------------------- 8. 运行模型（Transformer vs LSTM）--------------------------
# 超参数设置
embedding_dim = 128  # Transformer通常需要更大的嵌入维度
hidden_dim = 256     # Transformer前馈网络维度
num_heads = 4        # 多头注意力头数
num_layers = 2       # Transformer编码器层数
output_dim = 2       # 输出维度（二分类）

# 1. 训练Transformer模型
print("=" * 50)
print("训练Transformer模型（中文情感分类）...")
transformer_model = TransformerClassifier(
    vocab_size,
    embedding_dim,
    num_heads,
    hidden_dim,
    num_layers,
    output_dim,
    max_seq_len
)
transformer_model = train_model(transformer_model, train_loader, test_loader,
                                epochs=5, lr=0.001, weight_decay=1e-4)  # 使用较小的学习率和权重衰减
# 模型保存
torch.save(transformer_model.state_dict(), "transformer_model_zh.pt")
print("Transformer模型已保存为 transformer_model_zh.pt")

# 2. 训练LSTM模型作为对比
print("\n" + "=" * 50)
print("训练LSTM模型（中文情感分类）...")
lstm_model = SimpleLSTM(vocab_size, embedding_dim, hidden_dim, output_dim)
lstm_model = train_model(lstm_model, train_loader, test_loader, epochs=5,
                         lr=0.001, weight_decay=1e-4)

# -------------------------- 9. 简单预测示例（改为GPU）--------------------------
def predict_sentiment(model, text, vocab, max_seq_len=100, device=device):
    """预测单条中文评论的情感（支持GPU）"""
    model.eval()
    words = preprocess_text(text)
    sequence = text_to_sequence(words, vocab, max_seq_len)
    sequence = sequence.unsqueeze(0).to(device)  # 将输入移动到设备
    with torch.no_grad():
        output = model(sequence)
        prob = torch.softmax(output, dim=1)
        confidence, predicted = torch.max(prob, 1)
    label = "正面评论" if predicted.item() == 1 else "负面评论"
    return label, confidence.item()


test_comments = [
    "这家酒店位置很好，服务热情，房间干净整洁，下次还会入住。",   # 正面
    "房间又小又脏，隔音很差，前台态度恶劣，非常失望。",             # 负面
    "早餐品种丰富，但房间设施比较陈旧，整体感觉一般。",             # 混合评价（有一定争议）
    "带孩子来度假，酒店环境优美，服务员很贴心，性价比很高。",       # 正面
]

print("\n" + "=" * 50)
print("预测示例...")
for comment in test_comments:
    transformer_pred, transformer_conf = predict_sentiment(transformer_model, comment, vocab)
    lstm_pred, lstm_conf = predict_sentiment(lstm_model, comment, vocab)
    print(f"评论：{comment}")
    print(f"Transformer预测：{transformer_pred}（置信度 {transformer_conf:.4f}）")
    print(f"LSTM预测：{lstm_pred}（置信度 {lstm_conf:.4f}）")
    print("-" * 30)
