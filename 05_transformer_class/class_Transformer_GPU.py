import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import re

# -------------------------- 0. 设备选择（GPU优先）--------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备：{device}")
if device.type == "cuda":
    print(f"GPU型号：{torch.cuda.get_device_name(0)}")
    torch.backends.cudnn.benchmark = True  # 加速卷积/矩阵运算

# -------------------------- 1. 数据集准备（保持不变）--------------------------
def load_imdb_data():
    """从网络自动下载IMDB数据集（简单版，无需torchtext）"""
    import urllib.request
    import zipfile
    import os

    # 读取训练/测试数据
    def read_reviews(folder_path):
        reviews = []
        labels = []
        # 正面评论（label=1）
        pos_folder = os.path.join(folder_path, "pos")
        for file in os.listdir(pos_folder):
            with open(os.path.join(pos_folder, file), 'r', encoding='utf-8') as f:
                reviews.append(f.read())
                labels.append(1)
        # 负面评论（label=0）
        neg_folder = os.path.join(folder_path, "neg")
        for file in os.listdir(neg_folder):
            with open(os.path.join(neg_folder, file), 'r', encoding='utf-8') as f:
                reviews.append(f.read())
                labels.append(0)
        return reviews, labels

    train_reviews, train_labels = read_reviews("aclImdb_v1/aclImdb/train")
    test_reviews, test_labels = read_reviews("aclImdb_v1/aclImdb/test")
    
    return (train_reviews, train_labels), (test_reviews, test_labels)

# 加载数据
(train_texts, train_labels), (test_texts, test_labels) = load_imdb_data()

# -------------------------- 2. 文本预处理（保持不变）--------------------------
def preprocess_text(text):
    """简单文本预处理：小写、去除标点、分词"""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    words = [word for word in words if len(word) > 1]
    return words

train_texts_processed = [preprocess_text(text) for text in train_texts]
test_texts_processed = [preprocess_text(text) for text in test_texts]

# -------------------------- 3. 构建词汇表（保持不变）--------------------------
def build_vocab(texts, max_vocab_size=10000):
    """构建词汇表：词→索引映射"""
    word_counter = Counter()
    for words in texts:
        word_counter.update(words)
    common_words = word_counter.most_common(max_vocab_size)
    word2idx = {"<pad>": 0, "<unk>": 1}
    for idx, (word, _) in enumerate(common_words, start=2):
        word2idx[word] = idx
    return word2idx

vocab = build_vocab(train_texts_processed, max_vocab_size=10000)
vocab_size = len(vocab)
print(f"词汇表大小：{vocab_size}")

# -------------------------- 4. 文本转索引序列（保持不变）--------------------------
def text_to_sequence(words, word2idx, max_seq_len=100):
    """将词语列表转为固定长度的索引序列"""
    indices = [word2idx.get(word, 1) for word in words]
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
    def __init__(self, vocab_size, embedding_dim, num_heads, hidden_dim, num_layers, output_dim, max_seq_len=100):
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
            batch_first=True  # 使输入格式为 (batch, seq, feature)
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        # 分类头
        self.fc = nn.Linear(embedding_dim, output_dim)
        
        self.max_seq_len = max_seq_len

    def forward(self, x):
        # x: (batch_size, max_seq_len)
        batch_size, seq_len = x.size()
        
        # 生成位置索引（已在forward内部使用x.device，自动跟随输入设备）
        pos_indices = torch.arange(seq_len, device=x.device).unsqueeze(0).repeat(batch_size, 1)  # (batch_size, seq_len)
        
        # 词嵌入 + 位置编码
        embed = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        pos_embed = self.pos_encoder(pos_indices)  # (batch_size, seq_len, embedding_dim)
        x = embed + pos_embed  # (batch_size, seq_len, embedding_dim)
        
        # Transformer编码
        transformer_out = self.transformer_encoder(x)  # (batch_size, seq_len, embedding_dim)
        
        # 取[CLS]位置的输出（这里简化处理，取最后一个时间步）
        cls_out = transformer_out[:, -1, :]  # (batch_size, embedding_dim)
        
        # 分类输出
        out = self.fc(cls_out)  # (batch_size, output_dim)
        return out

class SimpleLSTM(nn.Module):
    """保留LSTM模型作为对比"""
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        embed = self.embedding(x)  # (batch_size, max_seq_len, embedding_dim)
        lstm_out, (hidden, cell) = self.lstm(embed)  # hidden: (1, batch_size, hidden_dim)
        out = self.fc(hidden.squeeze(0))  # (batch_size, output_dim)
        return out

# -------------------------- 7. 模型训练与测试（改为GPU训练）--------------------------
def train_model(model, train_loader, test_loader, epochs=5, lr=0.001, device=device):
    """模型训练通用函数（支持GPU）"""
    model = model.to(device)  # 将模型移动到设备
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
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
    plt.plot(train_losses, label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(test_accs, label='Test Accuracy', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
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
print("="*50)
print("训练Transformer模型...")
transformer_model = TransformerClassifier(
    vocab_size, 
    embedding_dim, 
    num_heads, 
    hidden_dim, 
    num_layers, 
    output_dim,
    max_seq_len
)
transformer_model = train_model(transformer_model, train_loader, test_loader, epochs=5, lr=0.0001)  # Transformer通常需要较小的学习率
#模型保存
torch.save(transformer_model.state_dict(), 'transformer_model.pt')
# 2. 训练LSTM模型作为对比
print("\n" + "="*50)
print("训练LSTM模型...")
lstm_model = SimpleLSTM(vocab_size, embedding_dim, hidden_dim, output_dim)
lstm_model = train_model(lstm_model, train_loader, test_loader, epochs=5)

# -------------------------- 9. 简单预测示例（改为GPU）--------------------------
def predict_sentiment(model, text, vocab, max_seq_len=100, device=device):
    """预测单条评论的情感（支持GPU）"""
    model.eval()
    words = preprocess_text(text)
    sequence = text_to_sequence(words, vocab, max_seq_len)
    sequence = sequence.unsqueeze(0).to(device)  # 将输入移动到设备
    with torch.no_grad():
        output = model(sequence)
        _, predicted = torch.max(output, 1)
    return "正面评论" if predicted.item() == 1 else "负面评论"

test_comments = [
    "This movie is amazing! I love it so much.",  # 正面
    "Terrible film, waste of time and money.",   # 负面
    "The acting is good, but the plot is boring."# 负面
]

print("\n" + "="*50)
print("预测示例...")
for comment in test_comments:
    transformer_pred = predict_sentiment(transformer_model, comment, vocab)
    lstm_pred = predict_sentiment(lstm_model, comment, vocab)
    print(f"评论：{comment}")
    print(f"Transformer预测：{transformer_pred}, LSTM预测：{lstm_pred}")
    print("-"*30)
