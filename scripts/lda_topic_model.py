# -*- coding: utf-8 -*-
"""
LDA 主题模型 · 纯标准库实现（Collapsed Gibbs Sampling）
========================================================
不依赖 numpy/gensim，复刻刘敏论文的 LDA 主题模型环节。
从水果类评论中抽取主题，得到"主题-关键词"表，用于构建物流服务质量评价指标。

参考：Griffiths & Steyvers (2004) 的吉布斯采样 LDA
"""
import csv
import os
import random
from collections import Counter, defaultdict
import jieba
import jieba.posseg as pseg

CSV_PATH = r"C:/Users/Zpphz/Desktop/新建文件夹/data_10cats/online_shopping_10_cats.csv"
OUT_DIR = r"C:/Users/Zpphz/Desktop/新建文件夹/output"
os.makedirs(OUT_DIR, exist_ok=True)

STOPWORDS = set("""
的 了 是 我 你 他 她 它 们 这 那 就 都 也 还 又 很 太 不 好 呢 吧 啊 呀 哦 嘛 吗 啦
一个 一种 一下 一些 这个 那个 这样 那样 我们 你们 他们 自己 什么 怎么 为什么
因为 所以 但是 可是 然后 而且 或者 如果 虽然 只是 就是 还是 可以 应该 已经
没有 不是 不要 觉得 感觉 比较 非常 特别 真的 挺 有点 特别 蛮 贼 超级
买 买到 购买 下单 收到 收货 到 货 东西 商品 产品 不错 喜欢 满意 值得
京东 物流 快递 配送 包装 质量 价格 服务 客服 卖家 商家 店铺
吃 有 在 个 给 说 再 比 大 小 没 会 能 把 被 让 从 对 和 与 及 或 而 但 却
要 想 看 来 去 上 下 里 中 出 过 起 用 做 为 之 其 此 等 都 还 又 才 刚 已经
这次 第一次 第 次 后 前 现在 时候 有点 一点 一些 大家 感觉 觉得 真的
苹果 水果 好吃 味道 口感 新鲜
""".split())

KEEP_POS = {"n", "nr", "ns", "nt", "nz", "v", "vn", "a", "ad", "an", "d"}

def load_fruit(limit=2000):
    reviews = []
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if len(row) >= 3 and row[0] == "水果":
                reviews.append(row[2].strip())
                if len(reviews) >= limit:
                    break
    return reviews

def tokenize(text):
    words = []
    for w, flag in pseg.cut(text):
        w = w.strip()
        if len(w) < 2 or w in STOPWORDS or flag not in KEEP_POS:
            continue
        words.append(w)
    return words

class GibbsLDA:
    def __init__(self, K, alpha=0.1, beta=0.01):
        self.K = K
        self.alpha = alpha
        self.beta = beta

    def fit(self, docs, iterations=50, seed=42):
        random.seed(seed)
        self.docs = docs
        self.D = len(docs)
        # 构建词表
        vocab = set()
        for d in docs:
            vocab.update(d)
        self.vocab = list(vocab)
        self.w2id = {w: i for i, w in enumerate(self.vocab)}
        self.V = len(self.vocab)

        # 文档转词ID
        self.corpus = [[self.w2id[w] for w in d] for d in docs]

        # 初始化主题分配
        self.z = []
        self.ndk = [[0] * self.K for _ in range(self.D)]  # 文档-主题计数
        self.nkw = [[0] * self.V for _ in range(self.K)]  # 主题-词计数
        self.nk = [0] * self.K

        for d, doc in enumerate(self.corpus):
            zd = []
            for w in doc:
                k = random.randrange(self.K)
                zd.append(k)
                self.ndk[d][k] += 1
                self.nkw[k][w] += 1
                self.nk[k] += 1
            self.z.append(zd)

        # 吉布斯采样
        for it in range(iterations):
            for d, doc in enumerate(self.corpus):
                for n, w in enumerate(doc):
                    k = self.z[d][n]
                    self.ndk[d][k] -= 1
                    self.nkw[k][w] -= 1
                    self.nk[k] -= 1
                    # 计算概率
                    probs = []
                    for kk in range(self.K):
                        p = (self.nkw[kk][w] + self.beta) / (self.nk[kk] + self.beta * self.V)
                        p *= (self.ndk[d][kk] + self.alpha)
                        probs.append(p)
                    # 归一化抽样
                    total = sum(probs)
                    r = random.random() * total
                    cum = 0
                    new_k = self.K - 1
                    for kk, p in enumerate(probs):
                        cum += p
                        if r < cum:
                            new_k = kk
                            break
                    self.z[d][n] = new_k
                    self.ndk[d][new_k] += 1
                    self.nkw[new_k][w] += 1
                    self.nk[new_k] += 1
            if (it + 1) % 10 == 0:
                print(f"    迭代 {it+1}/{iterations} 完成")

    def get_topics(self, top_n=10):
        """返回每个主题的 top 关键词"""
        topics = []
        for k in range(self.K):
            words = sorted(range(self.V), key=lambda i: -self.nkw[k][i])[:top_n]
            topics.append([(self.vocab[i], self.nkw[k][i]) for i in words])
        return topics

    def get_doc_topics(self, top_n=2):
        """返回每篇文档的主题分布"""
        doc_topics = []
        for d in range(self.D):
            dist = [(k, self.ndk[d][k]) for k in range(self.K)]
            dist.sort(key=lambda x: -x[1])
            doc_topics.append(dist[:top_n])
        return doc_topics

def main():
    print("=" * 60)
    print("LDA 主题模型 · 水果类评论（纯标准库吉布斯采样）")
    print("=" * 60)

    reviews = load_fruit(limit=2000)
    print(f"\n[1] 加载评论: {len(reviews)} 条（抽样用于演示）")

    docs = [tokenize(t) for t in reviews]
    docs = [d for d in docs if len(d) >= 3]
    print(f"    有效文档: {len(docs)} 条")

    K = 5  # 主题数（对应物流服务的几个维度）
    print(f"\n[2] 训练 LDA 模型（主题数 K={K}）...")
    lda = GibbsLDA(K=K, alpha=0.5, beta=0.01)
    lda.fit(docs, iterations=30)

    print(f"\n[3] 主题-关键词表（每个主题 Top 10 关键词）:")
    topics = lda.get_topics(top_n=10)
    for k, topic in enumerate(topics):
        words = "、".join(w for w, _ in topic)
        print(f"    主题 {k+1}: {words}")

    # 保存结果
    out_path = os.path.join(OUT_DIR, "LDA主题模型结果.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("LDA 主题模型结果（主题数 K=5，纯标准库吉布斯采样）\n\n")
        for k, topic in enumerate(topics):
            f.write(f"主题 {k+1}:\n")
            for w, c in topic:
                f.write(f"  {w}\t{c}\n")
            f.write("\n")
    print(f"\n    结果已保存到 {out_path}")

    # 给主题命名建议
    print("\n[4] 主题解读（对应物流服务评价维度）:")
    naming_hints = {
        0: "（请根据关键词判断）",
        1: "（请根据关键词判断）",
        2: "（请根据关键词判断）",
        3: "（请根据关键词判断）",
        4: "（请根据关键词判断）",
    }
    for k, topic in enumerate(topics):
        words = "、".join(w for w, _ in topic[:5])
        print(f"    主题 {k+1}（{words}）→ 可对应评价维度，如：商品品质/配送速度/包装保鲜/客服态度等")

    print("\n" + "=" * 60)
    print("LDA 主题模型复刻完成！")

if __name__ == "__main__":
    main()
