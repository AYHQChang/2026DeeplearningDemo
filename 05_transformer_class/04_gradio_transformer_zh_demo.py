# -*- coding: utf-8 -*-
"""
文件名：gradio_transformer_zh_demo.py

在 class_Transformer_Chinese_GPU.py 的基础上，为中文情感分类模型增加 Gradio 可视化界面。

界面功能：
    1. “测试集样本展示”页：从 ChnSentiCorp 测试集中抽取三条评论，显示评论原文、
       jieba 分词结果、真实标签、模型预测标签和置信度，并可点击按钮换一组样本；
    2. “文本预测”页：输入任意中文评论，实时输出“正面/负面”的预测结果、概率和分词结果；
    3. 可选：在完整测试集上评估模型准确率。

运行方式（在存放 ChnSentiCorp_htl_all.csv 和 transformer_model_zh.pt 的文件夹下执行）：
    python gradio_transformer_zh_demo.py                # 直接加载已训练好的模型权重
    python gradio_transformer_zh_demo.py --port 7862 --share
    python gradio_transformer_zh_demo.py --train        # 强制重新训练模型

依赖：
    pip install torch jieba gradio

说明：
    本文件中的分词、词汇表构建、数据集划分、模型结构均与 class_Transformer_Chinese_GPU.py
    完全一致（同样的随机种子 42、同样的 8:2 分层划分），因此训练脚本保存的
    transformer_model_zh.pt 可以直接被本文件加载，词表也能原样复现。
"""

import argparse
import csv
import logging
import os
import pickle
import random
import re
import shutil
import urllib.request
import warnings
from collections import Counter
from pathlib import Path

import jieba
import torch
import torch.nn as nn
import gradio as gr

# torch 2.9 在使用 src_key_padding_mask 时会打印 nested tensor 原型提示，与结果无关，这里静音
warnings.filterwarnings("ignore", message=".*nested tensors is in prototype stage.*")

# jieba 首次加载词典时会输出日志，这里只保留警告信息
jieba.setLogLevel(logging.WARNING)

# -------------------------- 0. 路径与超参数（与 class_Transformer_Chinese_GPU.py 保持一致）--------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "ChnSentiCorp_htl_all.csv"     # 中文酒店评论数据集
MODEL_PATH = BASE_DIR / "transformer_model_zh.pt"     # 模型权重文件
VOCAB_PATH = BASE_DIR / "vocab_zh.pkl"                # 词汇表缓存文件

SEED = 42          # 与训练脚本相同的随机种子，保证数据划分一致
TEST_SIZE = 0.2    # 8:2 分层划分
MAX_VOCAB_SIZE = 20000
MIN_FREQ = 2
MAX_SEQ_LEN = 100
BATCH_SIZE = 64

# 模型超参数（必须与训练时一致）
EMBEDDING_DIM = 128
HIDDEN_DIM = 256
NUM_HEADS = 4
NUM_LAYERS = 2
OUTPUT_DIM = 2
DROPOUT = 0.3

# 数据集下载地址（本地没有 CSV 时自动下载）
DOWNLOAD_URLS = [
    "https://cdn.jsdelivr.net/gh/SophonPlus/ChineseNlpCorpus@master/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv",
    "https://raw.githubusercontent.com/SophonPlus/ChineseNlpCorpus/master/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv",
]

# 设备选择（GPU 优先）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABEL_NAMES = {0: "负面评论", 1: "正面评论"}


# -------------------------- 1. 数据读取与划分（与训练脚本相同）--------------------------
def download_dataset():
    """若本地没有数据文件，则自动从网络下载 ChnSentiCorp 数据集"""
    if DATA_FILE.exists() and DATA_FILE.stat().st_size > 100_000:
        print(f"检测到本地数据集：{DATA_FILE.name}")
        return DATA_FILE

    last_error = None
    for url in DOWNLOAD_URLS:
        tmp_file = str(DATA_FILE) + ".part"
        try:
            print(f"正在下载数据集：{url}")
            with urllib.request.urlopen(url, timeout=60) as response, open(tmp_file, "wb") as f:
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
        f"无法下载数据集，请手动下载 ChnSentiCorp_htl_all.csv 放到 {BASE_DIR}\n"
        f"下载地址：{DOWNLOAD_URLS[0]}\n最后错误：{last_error}"
    )


def read_chnsenticorp(path):
    """读取 CSV 文件，返回评论文本列表和标签列表（1=正面，0=负面）"""
    rows = None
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
        key = (review, label)
        if key in seen:      # 去重，避免训练集/测试集泄漏
            continue
        seen.add(key)
        texts.append(review)
        labels.append(int(label))
    return texts, labels


def split_dataset(texts, labels, test_size=TEST_SIZE, seed=SEED):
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

    train_data = list(zip(train_texts, train_labels))
    test_data = list(zip(test_texts, test_labels))
    random.shuffle(train_data)
    random.shuffle(test_data)

    train_texts, train_labels = zip(*train_data)
    test_texts, test_labels = zip(*test_data)
    return list(train_texts), list(train_labels), list(test_texts), list(test_labels)


# -------------------------- 2. 中文文本预处理（jieba 分词，与训练脚本相同）--------------------------
def preprocess_text(text):
    """中文文本预处理：转小写、只保留汉字/字母/数字、jieba 分词、过滤纯数字"""
    text = (text or "").lower()
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]+", " ", text)
    words = jieba.lcut(text)
    words = [word.strip() for word in words if word.strip()]
    words = [word for word in words if not word.isdigit()]
    return words


def build_vocab(texts, max_vocab_size=MAX_VOCAB_SIZE, min_freq=MIN_FREQ):
    """构建词汇表：<pad>=0, <unk>=1, <cls>=2，其余按词频排序"""
    word_counter = Counter()
    for words in texts:
        word_counter.update(words)
    common_words = [(word, freq) for word, freq in word_counter.most_common(max_vocab_size)
                    if freq >= min_freq]
    word2idx = {"<pad>": 0, "<unk>": 1, "<cls>": 2}
    for idx, (word, _) in enumerate(common_words, start=3):
        word2idx[word] = idx
    return word2idx


def text_to_sequence(words, word2idx, max_seq_len=MAX_SEQ_LEN):
    """将词语列表转为固定长度索引序列（句首加 <cls>，不足补 <pad>，超出截断）"""
    indices = [word2idx["<cls>"]] + [word2idx.get(word, 1) for word in words]
    if len(indices) > max_seq_len:
        indices = indices[:max_seq_len]
    else:
        indices = indices + [0] * (max_seq_len - len(indices))
    return torch.tensor(indices, dtype=torch.long)


# -------------------------- 3. 模型结构（与训练脚本相同）--------------------------
class TransformerClassifier(nn.Module):
    """基于 Transformer 的中文情感分类模型（CLS + padding mask）"""

    def __init__(self, vocab_size, embedding_dim, num_heads, hidden_dim, num_layers, output_dim,
                 max_seq_len=MAX_SEQ_LEN, dropout=DROPOUT):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.pos_encoder = nn.Embedding(max_seq_len, embedding_dim)

        encoder_layers = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        self.fc = nn.Linear(embedding_dim, output_dim)
        self.max_seq_len = max_seq_len

    def forward(self, x):
        batch_size, seq_len = x.size()
        padding_mask = (x == 0)  # True 表示 <pad>，注意力计算时忽略
        pos_indices = torch.arange(seq_len, device=x.device).unsqueeze(0).repeat(batch_size, 1)

        x = self.embedding(x) + self.pos_encoder(pos_indices)
        transformer_out = self.transformer_encoder(x, src_key_padding_mask=padding_mask)

        cls_out = transformer_out[:, 0, :]   # 取句首 <cls> 的输出作为句向量
        return self.fc(cls_out)


# -------------------------- 4. 资源加载（数据集 / 词汇表 / 模型）--------------------------
print(f"使用设备：{device}")
if device.type == "cuda":
    print(f"GPU型号：{torch.cuda.get_device_name(0)}")

print("正在读取中文数据集 ...")
ALL_TEXTS, ALL_LABELS = read_chnsenticorp(download_dataset())
TRAIN_TEXTS, TRAIN_LABELS, TEST_TEXTS, TEST_LABELS = split_dataset(ALL_TEXTS, ALL_LABELS)
print(f"数据集总数：{len(ALL_TEXTS)}，训练集：{len(TRAIN_TEXTS)}，测试集：{len(TEST_TEXTS)}")


def get_vocab():
    """获取词汇表：优先读取缓存文件，其次用训练集重新构建（与训练脚本一致）"""
    if VOCAB_PATH.exists():
        with open(VOCAB_PATH, "rb") as f:
            vocab = pickle.load(f)
        print(f"已从 {VOCAB_PATH.name} 加载词汇表，大小：{len(vocab)}")
        return vocab

    print("正在用训练集构建词汇表（需要 jieba 分词，首次运行约需十几秒）...")
    train_processed = [preprocess_text(t) for t in TRAIN_TEXTS]
    vocab = build_vocab(train_processed)
    with open(VOCAB_PATH, "wb") as f:
        pickle.dump(vocab, f)
    print(f"词汇表构建完成，大小：{len(vocab)}，已缓存到 {VOCAB_PATH.name}")
    return vocab


def build_model(vocab):
    return TransformerClassifier(
        vocab_size=len(vocab),
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        output_dim=OUTPUT_DIM,
        max_seq_len=MAX_SEQ_LEN,
        dropout=DROPOUT,
    )


def load_model(vocab, epochs=5, lr=0.001, force_train=False):
    """加载已保存的模型权重；权重不存在或 force_train=True 时重新训练"""
    model = build_model(vocab).to(device)

    if MODEL_PATH.exists() and not force_train:
        try:
            ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        except TypeError:  # 兼容旧版本 torch
            ckpt = torch.load(MODEL_PATH, map_location=device)

        # 兼容两种保存格式：纯 state_dict 或 {'state_dict': ..., 'vocab': ...}
        state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state_dict)
        model.eval()
        print(f"已加载模型权重：{MODEL_PATH.name}")
        return model

    print("未找到模型权重，开始训练模型（可先用 class_Transformer_Chinese_GPU.py 训练并保存）...")
    from torch.utils.data import DataLoader, Dataset

    class SentimentDataset(Dataset):
        def __init__(self, sequences, labels):
            self.sequences = sequences
            self.labels = labels

        def __len__(self):
            return len(self.sequences)

        def __getitem__(self, idx):
            return self.sequences[idx], self.labels[idx]

    train_sequences = [text_to_sequence(preprocess_text(t), vocab) for t in TRAIN_TEXTS]
    test_sequences = [text_to_sequence(preprocess_text(t), vocab) for t in TEST_TEXTS]

    train_loader = DataLoader(
        SentimentDataset(train_sequences, torch.tensor(TRAIN_LABELS)),
        batch_size=BATCH_SIZE, shuffle=True, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(
        SentimentDataset(test_sequences, torch.tensor(TEST_LABELS)),
        batch_size=BATCH_SIZE, shuffle=False, pin_memory=(device.type == "cuda"))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for sequences, labels in train_loader:
            sequences = sequences.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(sequences), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for sequences, labels in test_loader:
                sequences = sequences.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                pred = model(sequences).argmax(dim=1)
                total += labels.size(0)
                correct += (pred == labels).sum().item()
        model.train()
        print(f"Epoch [{epoch + 1}/{epochs}]  Loss: {total_loss / len(train_loader):.4f}  "
              f"Test Acc: {correct / total:.4f}")

    model.eval()
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"训练完成，权重已保存到 {MODEL_PATH.name}")
    return model


VOCAB = get_vocab()
MODEL = load_model(VOCAB)
TEST_SEQUENCES_CACHE = None   # 完整测试集的索引序列（评估时才计算）


# -------------------------- 5. 推理函数 ---------------------------
@torch.no_grad()
def predict_proba(text):
    """返回一条中文文本的类别概率 {'负面评论': p0, '正面评论': p1} 及 jieba 分词结果"""
    words = preprocess_text(text)
    if not words:   # 空输入或全是标点
        return {"负面评论": 0.5, "正面评论": 0.5}, words

    sequence = text_to_sequence(words, VOCAB, MAX_SEQ_LEN).unsqueeze(0).to(device)
    probs = torch.softmax(MODEL(sequence), dim=1)[0].cpu()
    return {LABEL_NAMES[0]: float(probs[0]), LABEL_NAMES[1]: float(probs[1])}, words


def predict_text(text):
    """界面回调：输入中文文本 → 概率条形图 + 详细结果说明"""
    if not (text or "").strip():
        return None, "⚠️ 请先输入一段中文评论（例如：*这家酒店位置很好，服务热情。*）"

    proba, words = predict_proba(text)
    if not words:
        return None, "⚠️ 输入中没有可识别的汉字、字母或数字，请重新输入。"

    pred_label = max(proba, key=proba.get)
    conf = proba[pred_label]
    icon = "😀" if pred_label == "正面评论" else "😞"
    seg = " / ".join(words[:30]) + (" …" if len(words) > 30 else "")

    detail = (
        f"### {icon} 预测结果：**{pred_label}**\n\n"
        f"| 类别 | 概率 |\n"
        f"| :--- | ---: |\n"
        f"| 😀 正面评论 | {proba['正面评论']:.2%} |\n"
        f"| 😞 负面评论 | {proba['负面评论']:.2%} |\n\n"
        f"- 预测置信度：**{conf:.2%}**\n"
        f"- 分词结果（jieba，共 {len(words)} 个词）：\n\n  `{seg}`"
        + ("\n\n  > 超过 99 个词的部分会被截断（含句首 `<cls>` 共 100 个位置）"
           if len(words) > MAX_SEQ_LEN - 1 else "")
    )
    return proba, detail


# -------------------------- 6. 测试集样本展示 ---------------------------
def refresh_samples(seed=None):
    """随机抽取三条测试集样本，返回种子、表格、概要以及三条样本的详细信息

    seed 为 None 时自动生成随机种子，生成结果同时显示在"随机种子"输入框中，
    这样每次点击都能换一组样本，而记录下种子后又能复现同一组样本。
    """
    seed = int(seed) if seed not in (None, "") else random.randint(0, 999999)
    rng = random.Random(seed)
    # 一条正面 + 一条负面 + 一条随机，保证课堂上三种情况都能看到
    indices = [rng.choice(POS_INDICES), rng.choice(NEG_INDICES), rng.randrange(len(TEST_TEXTS))]
    rng.shuffle(indices)

    rows, details = [], []
    correct = 0
    for order, idx in enumerate(indices, start=1):
        text = TEST_TEXTS[idx]
        true_label = LABEL_NAMES[TEST_LABELS[idx]]
        proba, words = predict_proba(text)
        pred_label = max(proba, key=proba.get)
        conf = proba[pred_label]
        ok = pred_label == true_label
        correct += int(ok)

        # 表格里内容过长会撑高行高，超过 60 字做截断，完整内容在下方文本框中显示
        brief = text if len(text) <= 60 else text[:60] + " …"
        rows.append([
            order,
            f"#{idx}",
            brief,
            true_label,
            pred_label,
            f"{conf:.2%}",
            "✅ 正确" if ok else "❌ 错误",
        ])
        details.append((
            text,
            f"**样本 {order}**（测试集索引 #{idx}）\n\n"
            f"- 真实标签：**{true_label}**\n"
            f"- 预测标签：**{pred_label}**\n"
            f"- 预测置信度：**{conf:.2%}**（正面 {proba['正面评论']:.2%} ｜ 负面 {proba['负面评论']:.2%}）\n"
            f"- 判断结果：{'✅ 预测正确' if ok else '❌ 预测错误'}\n\n"
            f"- jieba 分词：`{' / '.join(words[:25])}{' …' if len(words) > 25 else ''}`",
        ))

    summary = (
        f"**随机种子：{seed}** ｜ 本组 3 条样本中预测正确 **{correct}** 条"
        f"，准确率 **{correct / 3:.2%}**"
    )
    return (seed, rows, summary,
            details[0][0], details[0][1],
            details[1][0], details[1][1],
            details[2][0], details[2][1])


# -------------------------- 7. 完整测试集评估 ---------------------------
@torch.no_grad()
def evaluate_on_test_set():
    """在完整测试集上计算准确率（结果缓存索引序列，避免重复分词）"""
    global TEST_SEQUENCES_CACHE

    if TEST_SEQUENCES_CACHE is None:
        TEST_SEQUENCES_CACHE = torch.stack(
            [text_to_sequence(preprocess_text(t), VOCAB, MAX_SEQ_LEN) for t in TEST_TEXTS]
        )
    labels = torch.tensor(TEST_LABELS, dtype=torch.long)

    MODEL.eval()
    correct = 0
    for start in range(0, len(TEST_SEQUENCES_CACHE), 256):
        batch = TEST_SEQUENCES_CACHE[start:start + 256].to(device)
        pred = MODEL(batch).argmax(dim=1).cpu()
        correct += (pred == labels[start:start + 256]).sum().item()

    acc = correct / len(labels)
    return f"### 完整测试集评估结果\n\n- 测试样本总数：**{len(labels)}**\n" \
           f"- 预测正确：**{correct}**\n- 准确率（Accuracy）：**{acc:.4f}（{acc:.2%}）**"


# -------------------------- 8. Gradio 界面 ---------------------------
HEADERS = ["序号", "测试集索引", "评论内容（简要）", "真实标签", "预测标签", "置信度", "判断"]

EXAMPLES = [
    ["这家酒店位置很好，服务热情，房间干净整洁，下次还会入住。"],
    ["房间又小又脏，隔音很差，前台态度恶劣，非常失望。"],
    ["早餐品种丰富，但房间设施比较陈旧，整体感觉一般。"],
    ["带孩子来度假，酒店环境优美，服务员很贴心，性价比很高。"],
    ["空调噪音太大，热水时有时无，体验非常糟糕。"],
]

# 按标签分组，抽样时保证三条样本中至少有一条正面、一条负面，便于课堂对比
POS_INDICES = [i for i, y in enumerate(TEST_LABELS) if y == 1]
NEG_INDICES = [i for i, y in enumerate(TEST_LABELS) if y == 0]

# 界面首次打开时默认展示的三条样本（随机种子固定为 42，保证每次运行结果一致）
(INIT_SEED, INIT_ROWS, INIT_SUMMARY,
 INIT_T1, INIT_D1, INIT_T2, INIT_D2, INIT_T3, INIT_D3) = refresh_samples(42)

with gr.Blocks(title="Transformer 中文情感分类演示") as demo:
    gr.Markdown(
        "# 🏨 基于 Transformer 的中文情感分类（ChnSentiCorp 酒店评论）\n"
        f"**运行设备**：`{device}` ｜ **词汇表大小**：{len(VOCAB)} ｜ "
        f"**数据集**：{len(ALL_TEXTS)} 条中文酒店评论（训练 {len(TRAIN_TEXTS)} / 测试 {len(TEST_TEXTS)}）\n\n"
        f"**模型结构**：{NUM_LAYERS} 层 Transformer 编码器，{NUM_HEADS} 头注意力，"
        f"d_model={EMBEDDING_DIM}，序列长度 {MAX_SEQ_LEN}，分词工具 jieba\n\n"
        "> 标签说明：**正面评论** = 好评（label=1），**负面评论** = 差评（label=0）。"
    )

    with gr.Tabs():
        # ---------- 页签 1：测试集样本展示 ----------
        with gr.Tab("📊 测试集样本展示"):
            gr.Markdown("从中文测试集中随机抽取 **3 条**评论，同时显示评论内容与模型的分类结果。")
            with gr.Row():
                seed_box = gr.Number(value=INIT_SEED, precision=0, label="随机种子（填入种子后回车即可复现该组样本）")
                refresh_btn = gr.Button("🔄 换一组样本", variant="primary")

            summary_md = gr.Markdown(INIT_SUMMARY)
            sample_table = gr.Dataframe(
                headers=HEADERS,
                datatype=["number", "str", "str", "str", "str", "str", "str"],
                value=INIT_ROWS,
                wrap=True,
                interactive=False,
                label="测试集样本与分类结果",
            )

            gr.Markdown("### 样本完整内容与分类结果")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### 样本 1")
                    s1_text = gr.Textbox(lines=8, label="评论内容", interactive=False, value=INIT_T1)
                    s1_md = gr.Markdown(INIT_D1)
                with gr.Column():
                    gr.Markdown("#### 样本 2")
                    s2_text = gr.Textbox(lines=8, label="评论内容", interactive=False, value=INIT_T2)
                    s2_md = gr.Markdown(INIT_D2)
                with gr.Column():
                    gr.Markdown("#### 样本 3")
                    s3_text = gr.Textbox(lines=8, label="评论内容", interactive=False, value=INIT_T3)
                    s3_md = gr.Markdown(INIT_D3)

            refresh_btn.click(
                fn=refresh_samples,
                inputs=None,
                outputs=[seed_box, sample_table, summary_md,
                         s1_text, s1_md, s2_text, s2_md, s3_text, s3_md],
            )
            # 在种子框中回车：按指定种子抽取样本，用于复现某一组结果
            seed_box.submit(
                fn=refresh_samples,
                inputs=[seed_box],
                outputs=[seed_box, sample_table, summary_md,
                         s1_text, s1_md, s2_text, s2_md, s3_text, s3_md],
            )

            eval_btn = gr.Button(f"📈 在完整测试集（{len(TEST_TEXTS)} 条）上评估准确率")
            eval_md = gr.Markdown()
            eval_btn.click(fn=evaluate_on_test_set, inputs=None, outputs=eval_md)

        # ---------- 页签 2：自定义文本预测 ----------
        with gr.Tab("✍️ 中文文本情感预测"):
            gr.Markdown("在下面的文本框中输入一段**中文**评论（酒店、商品、影评等都可以），点击按钮即可得到分类结果。")
            with gr.Row():
                with gr.Column(scale=3):
                    input_text = gr.Textbox(
                        lines=8,
                        placeholder="例如：这家酒店位置很好，服务热情，房间干净整洁，下次还会入住。",
                        label="输入文本",
                    )
                    with gr.Row():
                        predict_btn = gr.Button("🔍 开始预测", variant="primary")
                        clear_btn = gr.Button("🗑️ 清空")
                    gr.Examples(examples=EXAMPLES, inputs=[input_text], label="示例文本（点击直接填入）")
                with gr.Column(scale=2):
                    prob_label = gr.Label(num_top_classes=2, label="分类概率")
                    result_md = gr.Markdown("预测结果会显示在这里 …")

            predict_btn.click(fn=predict_text, inputs=[input_text], outputs=[prob_label, result_md])
            input_text.submit(fn=predict_text, inputs=[input_text], outputs=[prob_label, result_md])
            clear_btn.click(
                fn=lambda: ("", None, "预测结果会显示在这里 …"),
                inputs=None,
                outputs=[input_text, prob_label, result_md],
            )

    gr.Markdown("---\n*课程示例：Transformer 中文文本分类（jieba 分词）+ Gradio 交互界面*")


def launch_with_port_fallback(demo, port, share=False, inbrowser=True, tries=10):
    """启动界面；端口被占用时自动向后顺延，避免 "Cannot find empty port" 报错"""
    for p in range(port, port + tries):
        try:
            demo.launch(server_name="127.0.0.1", server_port=p,
                        share=share, inbrowser=inbrowser)
            return
        except OSError as e:
            print(f"端口 {p} 不可用（{e}），尝试 {p + 1} ...")
    raise OSError(f"{port}-{port + tries - 1} 端口都被占用，请用 --port 指定其他端口")


def main():
    parser = argparse.ArgumentParser(description="Transformer 中文情感分类 Gradio 演示")
    parser.add_argument("--port", type=int, default=7862, help="服务端口，默认 7862（被占用时自动顺延）")
    parser.add_argument("--share", action="store_true", help="生成可公网访问的临时链接")
    parser.add_argument("--train", action="store_true", help="强制重新训练模型")
    parser.add_argument("--epochs", type=int, default=5, help="重新训练时的轮数，默认 5")
    parser.add_argument("--no-browser", action="store_true", help="启动时不自动打开浏览器")
    args = parser.parse_args()

    if args.train:
        global MODEL
        MODEL = load_model(VOCAB, epochs=args.epochs, force_train=True)

    launch_with_port_fallback(demo, args.port, share=args.share, inbrowser=not args.no_browser)


if __name__ == "__main__":
    main()
