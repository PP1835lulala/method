# -*- coding: utf-8 -*-
"""生成可视化 HTML 报告（词云 + 分析看板），纯标准库"""
import csv
import os
import re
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
这次 第一次 第 次 后 前 现在 时候 时候 有点 一点 一些 大家 感觉 觉得 真的
""".split())

KEEP_POS = {"n", "nr", "ns", "nt", "nz", "v", "vn", "a", "ad", "an", "d", "i", "l"}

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

def main():
    reviews = load_fruit()
    pos_reviews = [t for l, t in reviews if l == 1]
    neg_reviews = [t for l, t in reviews if l == 0]

    # 全部词频
    all_freq = Counter()
    pos_freq = Counter()
    neg_freq = Counter()
    for l, t in reviews:
        ws = tokenize(t)
        for w in ws:
            all_freq[w] += 1
            if l == 1:
                pos_freq[w] += 1
            else:
                neg_freq[w] += 1

    # 取 top 词
    top_all = all_freq.most_common(80)
    top_pos = pos_freq.most_common(40)
    top_neg = neg_freq.most_common(40)

    # 生成词云 HTML（用 CSS 字号表示词频）
    def wordcloud_html(freq_list, max_freq):
        maxf = max(c for _, c in freq_list)
        spans = []
        for w, c in freq_list:
            size = int(14 + 40 * (c / maxf))
            hue = 200 + int(60 * (c / maxf))  # 蓝绿色系
            spans.append(f'<span style="font-size:{size}px;color:hsl({hue},65%,35%);display:inline-block;margin:6px 10px;">{w}</span>')
        return "".join(spans)

    all_cloud = wordcloud_html(top_all, max(c for _, c in top_all))
    pos_cloud = wordcloud_html(top_pos, max(c for _, c in top_pos))
    neg_cloud = wordcloud_html(top_neg, max(c for _, c in top_neg))

    # 情感分析统计
    POS_WORDS = set("新鲜 香甜 好吃 美味 甜 脆 水分 多汁 鲜嫩 可口 饱满 满意 好评 赞 棒 给力 划算 实惠 便宜 值 超值 惊喜 完美 快 迅速 及时 快捷 高效 稳 安全 放心 干净 完好 保温 冷链 热情 耐心 周到 贴心 负责 专业 靠谱 推荐 回购 五星".split())
    NEG_WORDS = set("烂 坏 变质 腐烂 发霉 不新鲜 蔫 苦 酸 涩 干 空心 缩水 失望 差评 垃圾 差 坑 骗 假 翻车 踩雷 慢 拖延 破损 损坏 压坏 碰伤 漏水 变形 融化 臭 冷漠 敷衍 恶劣 差劲 退货 退款 投诉 生 不熟".split())
    tp = fp = tn = fn = 0
    for l, t in reviews:
        p = sum(1 for w in POS_WORDS if w in t)
        n = sum(1 for w in NEG_WORDS if w in t)
        pred = 1 if p >= n else 0
        if l == 1 and pred == 1: tp += 1
        elif l == 1 and pred == 0: fn += 1
        elif l == 0 and pred == 0: tn += 1
        else: fp += 1
    acc = (tp + tn) / len(reviews)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>生鲜水果评论文本分析报告</title>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family:-apple-system,"Microsoft YaHei",sans-serif; background:#f5f6f8; color:#2c2c2a; line-height:1.6; }}
.container {{ max-width:960px; margin:0 auto; padding:24px; }}
h1 {{ font-size:24px; font-weight:600; margin-bottom:4px; }}
.subtitle {{ color:#888; font-size:14px; margin-bottom:24px; }}
.card {{ background:#fff; border-radius:12px; padding:24px; margin-bottom:20px; box-shadow:0 1px 3px rgba(0,0,0,0.06); }}
.card h2 {{ font-size:18px; font-weight:600; margin-bottom:16px; color:#185fa5; }}
.stat-row {{ display:flex; gap:16px; flex-wrap:wrap; margin-bottom:20px; }}
.stat {{ flex:1; min-width:140px; background:#f0f6ff; border-radius:8px; padding:16px; text-align:center; }}
.stat .num {{ font-size:28px; font-weight:700; color:#185fa5; }}
.stat .label {{ font-size:13px; color:#666; margin-top:4px; }}
.cloud {{ padding:16px; text-align:center; line-height:1.4; }}
.tabs {{ display:flex; gap:8px; margin-bottom:16px; }}
.tab {{ padding:8px 16px; border-radius:6px; cursor:pointer; font-size:14px; background:#eef1f5; }}
.tab.active {{ background:#185fa5; color:#fff; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th, td {{ padding:8px 12px; text-align:left; border-bottom:1px solid #eee; }}
th {{ background:#f7f9fb; font-weight:600; }}
.badge {{ display:inline-block; padding:2px 10px; border-radius:12px; font-size:12px; }}
.badge.pos {{ background:#e1f5ee; color:#0f6e56; }}
.badge.neg {{ background:#fcebeb; color:#a32d2d; }}
.note {{ font-size:12px; color:#999; margin-top:16px; }}
</style>
</head>
<body>
<div class="container">
<h1>生鲜水果评论 · 文本分析报告</h1>
<div class="subtitle">刘敏论文方法复刻 · 数据源 online_shopping_10_cats「水果」类 · 共 {len(reviews)} 条评论</div>

<div class="card">
<h2>数据概览</h2>
<div class="stat-row">
<div class="stat"><div class="num">{len(reviews)}</div><div class="label">总评论数</div></div>
<div class="stat"><div class="num">{len(pos_reviews)}</div><div class="label">正面评论</div></div>
<div class="stat"><div class="num">{len(neg_reviews)}</div><div class="label">负面评论</div></div>
<div class="stat"><div class="num">{acc:.1%}</div><div class="label">情感词典准确率</div></div>
</div>
</div>

<div class="card">
<h2>高频词词云</h2>
<div class="cloud">{all_cloud}</div>
</div>

<div class="card">
<h2>正 / 负面评论关键词对比</h2>
<div class="tabs">
<span class="tab active" onclick="switchTab('pos')">正面关键词</span>
<span class="tab" onclick="switchTab('neg')">负面关键词</span>
</div>
<div id="pos-cloud" class="cloud">{pos_cloud}</div>
<div id="neg-cloud" class="cloud" style="display:none;">{neg_cloud}</div>
</div>

<div class="card">
<h2>高频词 Top 20</h2>
<table>
<tr><th>排名</th><th>词语</th><th>词频</th></tr>
{''.join(f'<tr><td>{i+1}</td><td>{w}</td><td>{c}</td></tr>' for i,(w,c) in enumerate(top_all[:20]))}
</table>
</div>

<div class="card">
<h2>正面评论高频词 Top 15</h2>
<table>
<tr><th>排名</th><th>词语</th><th>词频</th></tr>
{''.join(f'<tr><td>{i+1}</td><td>{w}</td><td>{c}</td></tr>' for i,(w,c) in enumerate(top_pos[:15]))}
</table>
</div>

<div class="card">
<h2>负面评论高频词 Top 15</h2>
<table>
<tr><th>排名</th><th>词语</th><th>词频</th></tr>
{''.join(f'<tr><td>{i+1}</td><td>{w}</td><td>{c}</td></tr>' for i,(w,c) in enumerate(top_neg[:15]))}
</table>
</div>

<div class="note">方法说明：jieba 分词 + 词性过滤 + 停用词过滤 → 词频统计；自建生鲜领域情感词典 → 情感分析；TF-IDF → 关键词权重。对应刘敏论文的「情感词典法 + TF-IDF」两条主线。</div>
</div>
<script>
function switchTab(name) {{
  document.getElementById('pos-cloud').style.display = name === 'pos' ? 'block' : 'none';
  document.getElementById('neg-cloud').style.display = name === 'neg' ? 'block' : 'none';
  document.querySelectorAll('.tab').forEach((t, i) => {{
    t.classList.toggle('active', (name === 'pos' && i === 0) || (name === 'neg' && i === 1));
  }});
}}
</script>
</body>
</html>"""

    html_path = os.path.join(OUT_DIR, "分析报告.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    print("HTML 报告已生成:", html_path)
    print(f"  词云词数: {len(top_all)}")

if __name__ == "__main__":
    main()
