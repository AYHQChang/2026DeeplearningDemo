# -*- coding: utf-8 -*-
"""
文件名：gradio_transformer_demo.py

在 class_Transformer_GPU.py 的基础上，为 Transformer 情感分类模型增加 Gradio 可视化界面。

界面功能：
    1. “测试集样本展示”页：从 IMDB 测试集中抽取三条评论，显示评论原文、真实标签、
       模型预测标签和置信度，并可点击按钮换一组样本；
    2. “文本预测”页：输入任意英文评论，实时输出“正面/负面”的预测结果和概率；
    3. 可选：在完整测试集上评估模型准确率。

运行方式（在存放 aclImdb_v1 目录和 transformer_model.pt 的文件夹下执行）：
    python gradio_transformer_demo.py                 # 直接加载已训练好的模型权重
    python gradio_transformer_demo.py --port 7860 --share
    python gradio_transformer_demo.py --train         # 没有权重文件时，先训练再启动界面

依赖：
    pip install torch gradio

说明：
    本文件中的文本预处理、词汇表构建、模型结构均与 class_Transformer_GPU.py 完全一致，
    因此 class_Transformer_GPU.py 训练得到的 transformer_model.pt 可以直接被本文件加载。
"""

import argparse
import os
import pickle
import random
import re
import warnings
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import gradio as gr

# torch 2.9 在使用 src_key_padding_mask 时会打印 nested tensor 原型提示，与结果无关，这里静音
warnings.filterwarnings("ignore", message=".*nested tensors is in prototype stage.*")

# -------------------------- 0. 路径与超参数（与 class_Transformer_GPU.py 保持一致）--------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "aclImdb_v1" / "aclImdb"   # 数据集根目录（train / test 两个子目录）
MODEL_PATH = BASE_DIR / "transformer_model.pt"   # 模型权重文件
VOCAB_PATH = BASE_DIR / "vocab.pkl"              # 词汇表缓存文件

MAX_VOCAB_SIZE = 10000
MAX_SEQ_LEN = 100
BATCH_SIZE = 64

# 模型超参数（必须与训练时一致）
EMBEDDING_DIM = 128
HIDDEN_DIM = 256
NUM_HEADS = 4
NUM_LAYERS = 2
OUTPUT_DIM = 2

# 设备选择（GPU 优先）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABEL_NAMES = {0: "负面评论", 1: "正面评论"}


# -------------------------- 1. 数据读取与预处理（与训练脚本相同）--------------------------
def read_reviews(folder_path):
    """读取某个目录下的 pos / neg 两类评论文本及标签"""
    reviews, labels = [], []
    for label, sub in ((1, "pos"), (0, "neg")):
        sub_folder = folder_path / sub
        if not sub_folder.exists():
            continue
        for file in os.listdir(sub_folder):
            with open(sub_folder / file, "r", encoding="utf-8") as f:
                reviews.append(f.read())
                labels.append(label)
    return reviews, labels


def preprocess_text(text):
    """简单文本预处理：小写、去除标点、分词（与训练脚本完全一致）"""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    words = text.split()
    words = [word for word in words if len(word) > 1]
    return words


def build_vocab(texts, max_vocab_size=MAX_VOCAB_SIZE):
    """构建词汇表：词 → 索引映射（与训练脚本完全一致）"""
    word_counter = Counter()
    for words in texts:
        word_counter.update(words)
    common_words = word_counter.most_common(max_vocab_size)
    word2idx = {"<pad>": 0, "<unk>": 1}
    for idx, (word, _) in enumerate(common_words, start=2):
        word2idx[word] = idx
    return word2idx


def text_to_sequence(words, word2idx, max_seq_len=MAX_SEQ_LEN):
    """将词语列表转为固定长度的索引序列（与训练脚本完全一致）"""
    indices = [word2idx.get(word, 1) for word in words]
    if len(indices) > max_seq_len:
        indices = indices[:max_seq_len]
    else:
        indices = indices + [0] * (max_seq_len - len(indices))
    return torch.tensor(indices, dtype=torch.long)


# -------------------------- 2. 模型结构（与训练脚本相同）--------------------------
class TransformerClassifier(nn.Module):
    """基于 Transformer 的情感分类模型"""

    def __init__(self, vocab_size, embedding_dim, num_heads, hidden_dim,
                 num_layers, output_dim, max_seq_len=MAX_SEQ_LEN):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.pos_encoder = nn.Embedding(max_seq_len, embedding_dim)

        encoder_layers = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        self.fc = nn.Linear(embedding_dim, output_dim)
        self.max_seq_len = max_seq_len

    def forward(self, x):
        batch_size, seq_len = x.size()
        pos_indices = torch.arange(seq_len, device=x.device).unsqueeze(0).repeat(batch_size, 1)
        embed = self.embedding(x)
        pos_embed = self.pos_encoder(pos_indices)
        x = embed + pos_embed
        transformer_out = self.transformer_encoder(x)
        cls_out = transformer_out[:, -1, :]
        return self.fc(cls_out)


# -------------------------- 3. 资源加载（词汇表 / 测试集 / 模型）--------------------------
print(f"使用设备：{device}")
if device.type == "cuda":
    print(f"GPU型号：{torch.cuda.get_device_name(0)}")


def get_vocab():
    """获取词汇表：优先读取缓存文件，其次用训练集重新构建"""
    if VOCAB_PATH.exists():
        with open(VOCAB_PATH, "rb") as f:
            vocab = pickle.load(f)
        print(f"已从 {VOCAB_PATH.name} 加载词汇表，大小：{len(vocab)}")
        return vocab

    print("正在用训练集构建词汇表（首次运行需要几十秒）...")
    train_texts, _ = read_reviews(DATA_DIR / "train")
    train_processed = [preprocess_text(t) for t in train_texts]
    vocab = build_vocab(train_processed, MAX_VOCAB_SIZE)
    with open(VOCAB_PATH, "wb") as f:
        pickle.dump(vocab, f)
    print(f"词汇表构建完成，大小：{len(vocab)}，已缓存到 {VOCAB_PATH.name}")
    return vocab


def get_test_data():
    """读取测试集（用于样本展示与整体评估）"""
    print("正在读取测试集...")
    texts, labels = read_reviews(DATA_DIR / "test")
    print(f"测试集样本数：{len(texts)}")
    return texts, labels


def build_model(vocab):
    """按训练时的超参数创建模型并返回"""
    model = TransformerClassifier(
        vocab_size=len(vocab),
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        output_dim=OUTPUT_DIM,
        max_seq_len=MAX_SEQ_LEN,
    )
    return model


def load_model(vocab, epochs=5, lr=0.0001, force_train=False):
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

    # ---------- 没有权重文件时，现场训练 ----------
    print("未找到模型权重，开始训练模型（可先用 class_Transformer_GPU.py 训练并保存）...")
    from torch.utils.data import DataLoader, Dataset

    class SentimentDataset(Dataset):
        def __init__(self, sequences, labels):
            self.sequences = sequences
            self.labels = labels

        def __len__(self):
            return len(self.sequences)

        def __getitem__(self, idx):
            return self.sequences[idx], self.labels[idx]

    train_texts, train_labels = read_reviews(DATA_DIR / "train")
    train_sequences = [text_to_sequence(preprocess_text(t), vocab) for t in train_texts]
    test_texts, test_labels = get_test_data()
    test_sequences = [text_to_sequence(preprocess_text(t), vocab) for t in test_texts]

    train_loader = DataLoader(
        SentimentDataset(train_sequences, torch.tensor(train_labels)),
        batch_size=BATCH_SIZE, shuffle=True,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        SentimentDataset(test_sequences, torch.tensor(test_labels)),
        batch_size=BATCH_SIZE, shuffle=False,
        pin_memory=(device.type == "cuda"),
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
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


# 全局资源：界面启动前一次性准备好，后续所有回调直接复用
print("正在初始化模型与数据，请稍候 ...")
VOCAB = get_vocab()
MODEL = load_model(VOCAB)
TEST_TEXTS, TEST_LABELS = get_test_data()
TEST_SEQUENCES_CACHE = None  # 完整测试集的索引序列（评估时才计算）


# -------------------------- 4. 推理函数 ---------------------------
@torch.no_grad()
def predict_proba(text):
    """返回一条文本的类别概率 {'负面评论': p0, '正面评论': p1} 及分词结果"""
    words = preprocess_text(text or "")
    if not words:  # 空输入或全是标点
        return {"负面评论": 0.5, "正面评论": 0.5}, words

    sequence = text_to_sequence(words, VOCAB, MAX_SEQ_LEN).unsqueeze(0).to(device)
    logits = MODEL(sequence)
    probs = torch.softmax(logits, dim=1)[0].cpu()
    return {LABEL_NAMES[0]: float(probs[0]), LABEL_NAMES[1]: float(probs[1])}, words


def predict_text(text):
    """界面回调：输入文本 → 概率条形图 + 详细结果说明"""
    if not (text or "").strip():
        return None, "⚠️ 请先输入一段英文评论（例如：*This movie is amazing!*）"

    proba, words = predict_proba(text)
    pred_label = max(proba, key=proba.get)
    conf = proba[pred_label]
    icon = "😀" if pred_label == "正面评论" else "😞"

    detail = (
        f"### {icon} 预测结果：**{pred_label}**\n\n"
        f"| 类别 | 概率 |\n"
        f"| :--- | ---: |\n"
        f"| 😀 正面评论 | {proba['正面评论']:.2%} |\n"
        f"| 😞 负面评论 | {proba['负面评论']:.2%} |\n\n"
        f"- 预测置信度：**{conf:.2%}**\n"
        f"- 预处理后词数：{len(words)}"
        + ("（超过 100 个词的部分会被截断）" if len(words) > MAX_SEQ_LEN else "")
    )
    return proba, detail


# -------------------------- 5. 测试集样本展示 ---------------------------
def refresh_samples(seed=None):
    """随机抽取三条测试集样本，返回表格、概要以及三条样本的详细信息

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
        proba, _ = predict_proba(text)
        pred_label = max(proba, key=proba.get)
        conf = proba[pred_label]
        ok = pred_label == true_label
        correct += int(ok)

        # 表格里内容过长会撑高行高，超过 300 字符做截断，完整内容在下方文本框中显示
        brief = text if len(text) <= 300 else text[:300] + " ..."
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
            f"- 评论长度：{len(text)} 字符（预处理后 {len(preprocess_text(text))} 个词）",
        ))

    summary = (
        f"**随机种子：{seed}** ｜ 本组 3 条样本中预测正确 **{correct}** 条"
        f"，准确率 **{correct / 3:.2%}**"
    )
    return (seed, rows, summary,
            details[0][0], details[0][1],
            details[1][0], details[1][1],
            details[2][0], details[2][1])


# -------------------------- 6. 完整测试集评估 ---------------------------
def evaluate_on_test_set():
    """在完整测试集上计算准确率（结果缓存索引序列，避免重复预处理）"""
    global TEST_SEQUENCES_CACHE

    if TEST_SEQUENCES_CACHE is None:
        TEST_SEQUENCES_CACHE = torch.stack(
            [text_to_sequence(preprocess_text(t), VOCAB, MAX_SEQ_LEN) for t in TEST_TEXTS]
        )
    labels = torch.tensor(TEST_LABELS, dtype=torch.long)

    MODEL.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(TEST_SEQUENCES_CACHE), 512):
            batch = TEST_SEQUENCES_CACHE[start:start + 512].to(device)
            pred = MODEL(batch).argmax(dim=1).cpu()
            correct += (pred == labels[start:start + 512]).sum().item()

    acc = correct / len(labels)
    return f"### 完整测试集评估结果\n\n- 测试样本总数：**{len(labels)}**\n" \
           f"- 预测正确：**{correct}**\n- 准确率（Accuracy）：**{acc:.4f}（{acc:.2%}）**"


# -------------------------- 7. Gradio 界面 ---------------------------
HEADERS = ["序号", "测试集索引", "评论内容（简要）", "真实标签", "预测标签", "置信度", "判断"]

EXAMPLES = [
    ["This movie is amazing! I love it so much."],
    ["Terrible film, waste of time and money."],
    ["The acting is good, but the plot is boring."],
    ["A wonderful story with brilliant performances, I would watch it again."],
    ["I nearly fell asleep in the cinema, the script is awful."],
]

# 按标签分组，抽样时保证三条样本中至少有一条正面、一条负面，便于课堂对比
POS_INDICES = [i for i, y in enumerate(TEST_LABELS) if y == 1]
NEG_INDICES = [i for i, y in enumerate(TEST_LABELS) if y == 0]

# 界面首次打开时默认展示的三条样本（随机种子固定为 42，保证每次运行结果一致）
(INIT_SEED, INIT_ROWS, INIT_SUMMARY,
 INIT_T1, INIT_D1, INIT_T2, INIT_D2, INIT_T3, INIT_D3) = refresh_samples(42)

with gr.Blocks(title="Transformer 情感分类演示") as demo:
    gr.Markdown(
        "# 🎬 基于 Transformer 的 IMDB 电影评论情感分类\n"
        f"**运行设备**：`{device}` ｜ **词汇表大小**：{len(VOCAB)} ｜ "
        f"**模型结构**：{NUM_LAYERS} 层 Transformer 编码器，{NUM_HEADS} 头注意力，d_model={EMBEDDING_DIM}，"
        f"序列长度 {MAX_SEQ_LEN}\n\n"
        "> 标签说明：**正面评论** = 评分 ≥ 7 的影评，**负面评论** = 评分 ≤ 4 的影评。"
    )

    with gr.Tabs():
        # ---------- 页签 1：测试集样本展示 ----------
        with gr.Tab("📊 测试集样本展示"):
            gr.Markdown("从测试集中随机抽取 **3 条**评论，同时显示评论内容与模型的分类结果。")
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

            eval_btn = gr.Button("📈 在完整测试集（25000 条）上评估准确率")
            eval_md = gr.Markdown()
            eval_btn.click(fn=evaluate_on_test_set, inputs=None, outputs=eval_md)

        # ---------- 页签 2：自定义文本预测 ----------
        with gr.Tab("✍️ 文本情感预测"):
            gr.Markdown("在下面的文本框中输入一段**英文**影评，点击按钮即可得到分类结果。")
            with gr.Row():
                with gr.Column(scale=3):
                    input_text = gr.Textbox(
                        lines=8,
                        placeholder="例如：This movie is amazing! I love it so much.",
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

    gr.Markdown("---\n*课程示例：Transformer 文本分类 + Gradio 交互界面*")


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
    parser = argparse.ArgumentParser(description="Transformer 情感分类 Gradio 演示")
    parser.add_argument("--port", type=int, default=7860, help="服务端口，默认 7860（被占用时自动顺延）")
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
