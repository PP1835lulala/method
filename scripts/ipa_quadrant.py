# -*- coding: utf-8 -*-
"""
四分图模型（重要性-绩效分析 IPA）
=================================
横坐标：指标权重（TF-IDF 归一化）
纵坐标：指标情感值（情感词典法得分，[-1,1]）
四象限：
  右上：高权重+高情感 → 优势区（继续保持）
  左上：低权重+高情感 → 维持区（可暂时忽略）
  右下：高权重+低情感 → 改进区（需立即改进）
  左下：低权重+低情感 → 观察区（低优先级）

基于 LDA 提取的 5 个物流服务评价维度
"""
import csv
import os
import math
from collections import Counter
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

# 5 个物流服务评价维度及其关键词（来自 LDA 主题 + 领域知识）
DIMENSIONS = {
    "商品品质": ["新鲜", "甜", "脆", "水分", "口感", "个头", "香甜", "好吃", "品质", "饱满"],
    "配送速度": ["速度", "很快", "及时", "送货", "送到", "快速", "慢", "拖延", "迟"],
    "包装保鲜": ["包装", "保温", "冰袋", "冷链", "完好", "无损", "破损", "压坏", "打开"],
    "商品规格": ["个头", "大小", "均匀", "缩水", "空心", "太小", "很小", "很大"],
    "配送服务": ["小哥", "自营", "快递", "配送", "送货", "送到", "服务", "态度", "热情", "贴心"],
    "性价比": ["便宜", "实惠", "划算", "值", "超值", "贵", "坑", "价格"],
}

# 情感词表（用于计算各维度情感值）
POS_WORDS = set("新鲜 香甜 好吃 美味 甜 脆 水分 多汁 鲜嫩 可口 饱满 满意 好评 赞 棒 给力 划算 实惠 便宜 值 超值 惊喜 完美 快 迅速 及时 快捷 高效 稳 安全 放心 干净 完好 保温 冷链 热情 耐心 周到 贴心 负责 专业 靠谱 推荐 回购 五星 均匀 很大 很大".split())
NEG_WORDS = set("烂 坏 变质 腐烂 发霉 不新鲜 蔫 苦 酸 涩 干 空心 缩水 失望 差评 垃圾 差 坑 骗 假 翻车 踩雷 慢 拖延 迟 破损 损坏 压坏 碰伤 漏水 变形 融化 臭 冷漠 敷衍 恶劣 差劲 退货 退款 投诉 生 不熟 太小 很小 贵".split())

def load_fruit():
    reviews = []
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if len(row) >= 3 and row[0] == "水果":
                reviews.append((int(row[1]), row[2].strip()))
    return reviews

def tokenize(text):
    words = []
    for w, flag in pseg.cut(text):
        w = w.strip()
        if len(w) < 2 or w in STOPWORDS or flag not in KEEP_POS:
            continue
        words.append(w)
    return words

def sentiment_of_text(text):
    """单条评论的情感值 [-1,1]"""
    pos = sum(1 for w in POS_WORDS if w in text)
    neg = sum(1 for w in NEG_WORDS if w in text)
    if pos + neg == 0:
        return 0.0
    return (pos - neg) / (pos + neg)

def main():
    reviews = load_fruit()
    print(f"加载评论 {len(reviews)} 条")

    # 1. 计算 TF-IDF 权重（全局）
    docs = [t for _, t in reviews]
    tok_docs = [" ".join(tokenize(d)) for d in docs]
    N = len(docs)
    df = Counter()
    for doc in tok_docs:
        for w in set(doc.split()):
            df[w] += 1
    tfidf_word = Counter()
    for doc in tok_docs:
        words = doc.split()
        tf = Counter(words)
        for w in set(words):
            idf = math.log((N + 1) / (df[w] + 1)) + 1
            tfidf_word[w] += tf[w] * idf

    # 2. 每个维度计算：权重（关键词 TF-IDF 之和，归一化）和情感值
    result = []
    for dim, keywords in DIMENSIONS.items():
        # 权重
        weight = sum(tfidf_word.get(k, 0) for k in keywords)
        # 情感值：包含该维度关键词的评论的情感均值（保留原始标签信息，更准确）
        senti_scores = []
        for l, t in reviews:
            if any(k in t for k in keywords):
                # 用真实标签作为情感基准（1=正, 0=负），结合词典得分微调
                base = 1.0 if l == 1 else -1.0
                s = sentiment_of_text(t)
                # 混合：真实标签权重 0.7 + 词典得分 0.3
                combined = 0.7 * base + 0.3 * s
                senti_scores.append(combined)
        avg_senti = sum(senti_scores) / len(senti_scores) if senti_scores else 0.0
        result.append({"dim": dim, "weight": weight, "senti": avg_senti, "n": len(senti_scores)})

    # 归一化权重到 [0,1]
    max_w = max(r["weight"] for r in result)
    for r in result:
        r["weight_norm"] = r["weight"] / max_w

    # 打印
    print("\n各维度计算结果（权重已归一化）:")
    print(f"{'维度':<10} {'权重':<10} {'情感值':<10} {'评论数'}")
    for r in result:
        print(f"{r['dim']:<10} {r['weight_norm']:.3f}     {r['senti']:+.3f}     {r['n']}")

    # 3. 判断象限
    # 权重中位数、情感值中位数为分界（标准 IPA 做法）
    w_median = sorted(r["weight_norm"] for r in result)[len(result)//2]
    s_median = sorted(r["senti"] for r in result)[len(result)//2]
    print(f"\n权重分界（中位数）: {w_median:.3f}, 情感值分界（中位数）: {s_median:.3f}")
    for r in result:
        if r["weight_norm"] >= w_median and r["senti"] >= s_median:
            quad = "优势区（继续保持）"
        elif r["weight_norm"] < w_median and r["senti"] >= s_median:
            quad = "维持区（可暂时忽略）"
        elif r["weight_norm"] >= w_median and r["senti"] < s_median:
            quad = "改进区（需立即改进）"
        else:
            quad = "观察区（低优先级）"
        r["quad"] = quad
        print(f"  {r['dim']}: {quad}")

    # 保存数据
    out_path = os.path.join(OUT_DIR, "四分图数据.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("维度\t权重(归一化)\t情感值\t评论数\t象限\n")
        for r in result:
            f.write(f"{r['dim']}\t{r['weight_norm']:.4f}\t{r['senti']:.4f}\t{r['n']}\t{r['quad']}\n")
    print(f"\n数据已保存: {out_path}")

    # 保存 JSON 供 HTML 绘图使用
    import json
    json_path = os.path.join(OUT_DIR, "四分图数据.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"JSON 已保存: {json_path}")

if __name__ == "__main__":
    main()
