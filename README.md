# method — 文本分析方法复刻（生鲜电商物流服务质量评价）

复刻论文：《基于在线评论的T公司生鲜产品物流服务质量评价及其改进研究》（刘敏）

## 方法链路

京东/电商水果评论（10000 条，正负各半）→ jieba 分词 → LDA 主题模型（纯 Python 吉布斯采样实现）→ 情感词典法 + TF-IDF 权重 → 四分图（IPA）评价模型 → 改进建议

## 核心结果

- 情感词典准确率 74.3%（F1 78.6%）
- LDA 分离出 5 个主题，对应物流配送、包装冷链、商品品质等评价维度
- 四分图：商品规格落在**改进区**（需立即改进），配送速度/配送服务落在**优势区**

## 文件说明

| 文件 | 内容 |
|---|---|
| `docx/基于在线评论的生鲜物流服务质量评价方法复刻报告.docx` | 最终 Word 作业报告 |
| `对话记录_刘敏论文复刻.md` | 完整对话记录与成果总结 |
| `scripts/analyze_fruit.py` | 分词/词频/情感词典/TF-IDF |
| `scripts/lda_topic_model.py` | LDA 主题模型（纯标准库吉布斯采样） |
| `scripts/ipa_quadrant.py` | 四分图模型计算 |
| `scripts/gen_full_report.py` / `gen_report.py` | HTML 报告生成 |
| `results/` | LDA 主题表、词频、TF-IDF、情感分析、四分图数据 |
| `reports/` | HTML 可视化报告 |

数据来源：[SophonPlus/ChineseNlpCorpus](https://github.com/SophonPlus/ChineseNlpCorpus) 的 `online_shopping_10_cats`（水果类），仅用于学术研究。
