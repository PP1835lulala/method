# -*- coding: utf-8 -*-
"""
刘敏论文复刻 · 优化版分析脚本
==============================
改进：过滤标点、扩充停用词、词性过滤、情感词典优化
"""
import csv
import os
import math
import re
from collections import Counter

# ---------- 配置 ----------
CSV_PATH = r"C:/Users/Zpphz/Desktop/新建文件夹/data_10cats/online_shopping_10_cats.csv"
OUT_DIR = r"C:/Users/Zpphz/Desktop/新建文件夹/output"
os.makedirs(OUT_DIR, exist_ok=True)

import jieba
import jieba.posseg as pseg

# ---------- 停用词（扩充版） ----------
STOPWORDS = set("""
的 了 是 我 你 他 她 它 们 这 那 就 都 也 还 又 很 太 不 好 呢 吧 啊 呀 哦 嘛 吗 啦
一个 一种 一下 一些 这个 那个 这样 那样 我们 你们 他们 自己 什么 怎么 为什么
因为 所以 但是 可是 然后 而且 或者 如果 虽然 只是 就是 还是 可以 应该 已经
没有 不是 不要 觉得 感觉 比较 非常 特别 真的 挺 有点 特别 蛮 贼 超级
买 买到 购买 下单 收到 收货 到 货 东西 商品 产品 不错 喜欢 满意 值得
京东 物流 快递 配送 包装 质量 价格 服务 客服 卖家 商家 店铺
吃 有 在 个 给 说 再 比 大 小 没 会 能 把 被 让 从 对 和 与 及 或 而 但 却
要 想 看 来 去 上 下 里 中 出 过 起 用 做 为 之 其 此 等 都 还 又 才 刚 已经
这次 第一次 第 次 后 前 现在 时候 时候 有点 一点 一些 大家 感觉 觉得 真的
""".split())

# 过滤词性（只保留名词、动词、形容词、副词等实词）
KEEP_POS = {"n", "nr", "ns", "nt", "nz", "v", "vn", "a", "ad", "an", "d", "i", "l"}

# ---------- 生鲜/物流领域情感词典 ----------
POS_WORDS = set("""
新鲜 香甜 好吃 美味 好喝 甜 脆 水分 多汁 鲜嫩 可口 饱满 诱人 水灵 甘甜 香甜
满意 好评 赞 棒 优秀 给力 划算 实惠 便宜 值 超值 惊喜 完美 一流 出色 不错
快 迅速 及时 快捷 高效 稳 安全 放心 干净 整洁 完好 无损 保温 冰袋 冷链
热情 耐心 周到 贴心 负责 认真 专业 靠谱 信赖 推荐 回购 复购 五星 甜而不腻
个头大 果肉 甜度 香气 色泽 口感 新鲜度 品质 良心 实在 诚意 惊艳 绝了 顶
""".split())

NEG_WORDS = set("""
烂 坏 变质 腐烂 发霉 发黑 不新鲜 蔫 软 苦 酸 涩 干 空 空心 缩水 掉色 坏果
失望 差评 垃圾 糟 差 坑 骗 假 山寨 翻车 踩雷 无语 恶心 生气 愤怒
慢 拖延 迟 晚 破损 损坏 压坏 碰伤 磕碰 开裂 漏水 漏 洒 变形 融化 臭 馊
冷漠 敷衍 推诿 恶劣 差劲 态度差 退货 退款 投诉 硬 生 不熟 青 酸涩 寡淡
""".split())

def load_fruit_reviews():
    reviews = []
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) < 3:
                continue
            cat, label, review = row[0], row[1], row[2]
            if cat == "水果":
                reviews.append((int(label), review.strip()))
    return reviews

def tokenize(text):
    """jieba 分词 + 词性过滤 + 停用词过滤 + 标点过滤"""
    words = []
    for word, flag in pseg.cut(text):
        word = word.strip()
        # 过滤标点、数字、单字符、停用词
        if not word or len(word) < 2:
            continue
        if word in STOPWORDS:
            continue
        if flag in KEEP_POS:
            words.append(word)
    return words

def sentiment_score(text):
    pos = sum(1 for w in POS_WORDS if w in text)
    neg = sum(1 for w in NEG_WORDS if w in text)
    if pos + neg == 0:
        return 0, 0, 0.0
    return pos, neg, (pos - neg) / (pos + neg)

def main():
    print("=" * 60)
    print("刘敏论文复刻 · 水果类评论文本分析（优化版）")
    print("=" * 60)

    reviews = load_fruit_reviews()
    print(f"\n[1] 水果类评论: {len(reviews)} 条（正/负各 5000）")

    # 词频统计（实词）
    word_freq = Counter()
    for label, text in reviews:
        for w in tokenize(text):
            word_freq[w] += 1
    print(f"\n[2] 词频统计: 共 {len(word_freq)} 个实词")
    print("    Top 40 高频词:")
    for w, c in word_freq.most_common(40):
        print(f"      {w}: {c}")

    # 情感分析
    print(f"\n[3] 情感词典分析:")
    tp = fp = tn = fn = 0
    for label, text in reviews:
        p, n, s = sentiment_score(text)
        pred = 1 if s >= 0 else 0
        if label == 1 and pred == 1: tp += 1
        elif label == 1 and pred == 0: fn += 1
        elif label == 0 and pred == 0: tn += 1
        else: fp += 1
    acc = (tp + tn) / len(reviews)
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    print(f"    准确率: {acc:.2%}")
    print(f"    精确率: {precision:.2%}  召回率: {recall:.2%}  F1: {f1:.2%}")
    print(f"    混淆矩阵: TP={tp} FP={fp} TN={tn} FN={fn}")

    # TF-IDF
    print(f"\n[4] TF-IDF 关键词权重 (Top 30):")
    docs = [text for _, text in reviews]
    tok_docs = [" ".join(tokenize(d)) for d in docs]
    N = len(docs)
    df = Counter()
    for doc in tok_docs:
        for w in set(doc.split()):
            df[w] += 1
    tfidf = Counter()
    for doc in tok_docs:
        words = doc.split()
        tf = Counter(words)
        for w in set(words):
            idf = math.log((N + 1) / (df[w] + 1)) + 1
            tfidf[w] += tf[w] * idf
    top_tfidf = tfidf.most_common(30)
    for w, s in top_tfidf:
        print(f"      {w}: {s:.2f}")

    # 保存
    with open(os.path.join(OUT_DIR, "词频统计_top100.txt"), "w", encoding="utf-8") as f:
        for w, c in word_freq.most_common(100):
            f.write(f"{w}\t{c}\n")
    with open(os.path.join(OUT_DIR, "tfidf关键词_top30.txt"), "w", encoding="utf-8") as f:
        for w, s in top_tfidf:
            f.write(f"{w}\t{s:.2f}\n")
    with open(os.path.join(OUT_DIR, "情感分析结果.txt"), "w", encoding="utf-8") as f:
        f.write(f"准确率: {acc:.2%}\n精确率: {precision:.2%}\n召回率: {recall:.2%}\nF1: {f1:.2%}\n")
        f.write(f"混淆矩阵: TP={tp} FP={fp} TN={tn} FN={fn}\n")
    print(f"\n结果已保存到 {OUT_DIR}")

    # 额外：正负面评论高频词对比
    print(f"\n[5] 正/负面评论关键词对比:")
    pos_freq = Counter()
    neg_freq = Counter()
    for label, text in reviews:
        for w in tokenize(text):
            if label == 1:
                pos_freq[w] += 1
            else:
                neg_freq[w] += 1
    print("    正面评论高频词 Top 15:")
    for w, c in pos_freq.most_common(15):
        print(f"      {w}: {c}")
    print("    负面评论高频词 Top 15:")
    for w, c in neg_freq.most_common(15):
        print(f"      {w}: {c}")

    # 保存正负对比
    with open(os.path.join(OUT_DIR, "正负面关键词对比.txt"), "w", encoding="utf-8") as f:
        f.write("正面评论高频词:\n")
        for w, c in pos_freq.most_common(30):
            f.write(f"{w}\t{c}\n")
        f.write("\n负面评论高频词:\n")
        for w, c in neg_freq.most_common(30):
            f.write(f"{w}\t{c}\n")

    print("\n" + "=" * 60)
    print("分析完成！")

if __name__ == "__main__":
    main()
