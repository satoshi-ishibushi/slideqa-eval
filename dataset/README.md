# データの配置

JSONL を qa/ 配下、画像を images/ 配下に置きます。既定設定での対応例は以下です。

- dataset/slide-hierarchical-qa_v1/qa/eval_slide_0015/page_066/qa.jsonl
- dataset/slide-hierarchical-qa_v1/images/eval_slide_0015/page_066/slide.png
- JSONL 内の image_path は ../../../images/eval_slide_0015/page_066/slide.png

1行1問。最小例を示します。

```json
{"slide_id":"eval_slide_0015","image_path":"../../../images/eval_slide_0015/page_066/slide.png","qa_id":"qa_001","level":"L4","question":"左上の文字は？","answer":"A","main_category":{"category_id":"CU","subcategory_id":"CU-02"},"dependent_qa_ids":[]}
```

generation_mode、target_group_ids、evidence_refs、auxiliary_categories などの追加フィールドは詳細出力に残ります。同じ slide_id・画像内で qa_id は一意にしてください。
image_root がある場合、strip_prefix を先頭から一度除去して結合します。ルート外への参照は拒否します。
元の相対配置を維持する場合は image_root: null で各 JSONL の親から解決します。この場合は信頼できる入力のみを使用してください。
