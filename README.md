# SlideQA Eval

スライド画像と日本語QAの評価環境。1 GPU にモデル全体をロードし、設問を Slurm のグローバル rank で分割します。選択したモデルを各プロセスが順に実行します。モデル並列は行いません。GPU 1枚に重み、画像トークン、KVキャッシュが収まる構成を使ってください。

## 初回の準備

プロジェクト直下で実行します。Docker、NVIDIA Container Toolkit、CUDA 12.8 対応ドライバを想定しています。

```bash
mkdir -p models dataset/qa dataset/images runs
cp -n .env.template .env
chmod 600 .env
docker build -f docker/Dockerfile -t slideqa:1 .
docker run --rm slideqa:1 python -m unittest discover -s tests
```

1. [データ配置](dataset/README.md)に沿ってファイルを置きます。[config/eval.yaml](config/eval.yaml) の jsonl は単一ファイルまたは再帰 glob に対応します。相対パスはプロジェクト直下基準です。
2. 以下のモデルの完全な Hugging Face 形式のディレクトリを models/ 直下に置きます。重み、設定、processor、tokenizer、chat template を含めてください。シンボリックリンクはマウント内で完結させます。各モデルの利用条件は配布元で確認してください。

| YAML 名 | 配布元 | コンテナ内 |
|---|---|---|
| qwen35-4b | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | /models/Qwen3.5-4B |
| qwen35-9b | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | /models/Qwen3.5-9B |
| gemma4-e4b | [Gemma 4 E4B IT](https://huggingface.co/google/gemma-4-E4B-it) | /models/gemma-4-E4B-it |

3. .env の OPENAI_API_KEY にキーを設定します。Judge 実行時に質問・参照回答・モデル回答を OpenAI に送信し、API費用が発生します。画像や依存QAは送りません。すべて exact / normalized にすればキー不要です。
4. selected で対象を指定します。各スクリプトで --model を繰り返すと上書きできます。別設定は --config config/別名.yaml で全段に共通指定します。コンテナでは config、dataset、runs がマウントされます。別の場所を使用する場合は scripts/container.sh のマウントも合わせます。

## まず1モデルで実行

Slurm 外の Docker ホストで GPU 0 を使う例です。

```bash
export CONTAINER=slideqa:1 MODEL_DIR="$PWD/models"
CUDA_VISIBLE_DEVICES=0 bash scripts/container.sh infer --model qwen35-4b
bash scripts/container.sh evaluate --model qwen35-4b
bash scripts/container.sh analyze --model qwen35-4b
```

Docker 内や環境構築済みのホストでは下記を個別に実行できます。ホストでは YAML のモデルパスを実際の配置に合わせます。Python 3.11 以上、PyTorch 2.8 と対応する torchvision および requirements.txt を想定します。

```bash
bash scripts/infer.sh
bash scripts/evaluate.sh
bash scripts/analyze.sh
```

## CPUでの推論

`config/eval_cpu.yaml` は device: cpu、dtype: float32、選択モデル qwen35-4b を設定しています。
出力は runs/cpu に分離します。モデルの追加・選択は YAML または --model で変更できます。

CPU版Dockerイメージの作成・実行例（Linux x86_64 を想定）。

```bash
mkdir -p models dataset/qa dataset/images runs
docker build -f docker/Dockerfile.cpu -t slideqa:cpu .
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/models:/models:ro" \
  -v "$PWD/dataset:/app/dataset:ro" \
  -v "$PWD/config:/app/config:ro" \
  -v "$PWD/runs:/app/runs" \
  -e OMP_NUM_THREADS=8 \
  slideqa:cpu bash scripts/infer.sh --config config/eval_cpu.yaml
```

推論終了後、同じCPUイメージで評価と分析を実行できます。
LLM-as-a-Judge を使う場合は .env と外部通信が必要です。

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/.env:/app/.env:ro" \
  -v "$PWD/dataset:/app/dataset:ro" \
  -v "$PWD/config:/app/config:ro" \
  -v "$PWD/runs:/app/runs" \
  slideqa:cpu bash scripts/evaluate.sh --config config/eval_cpu.yaml

docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/dataset:/app/dataset:ro" \
  -v "$PWD/config:/app/config:ro" \
  -v "$PWD/runs:/app/runs" \
  slideqa:cpu bash scripts/analyze.sh --config config/eval_cpu.yaml
```

### Linux ホストの `.venv` で実行する

Docker を使わずに CPU で試す場合は、プロジェクト直下で以下を実行します。Python 3.11 以上と `venv` が必要です。Ubuntu / Debian で `venv` が使えない場合は、使用する Python に対応する `python3-venv` などをインストールしてください。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
bash scripts/infer.sh --help
python -m unittest discover -s tests
```

ここまではモデルや API キーがなくても確認できます。実データで推論するときは、データとモデルを配置し、同梱のホスト用設定 [config/eval_cpu_local.yaml](config/eval_cpu_local.yaml) を使います。設定をコピーする必要はありません。

既定では `models/Qwen3.5-4B` からモデルを読み込み、`runs/cpu-local` に結果を保存します。モデルを別の場所に置いた場合は `models.qwen35-4b.path` を変更してください。最初は `dataset.jsonl` に単一の QA ファイルを指定すると、対象を絞って試せます。

```bash
bash scripts/infer.sh --config config/eval_cpu_local.yaml
bash scripts/evaluate.sh --config config/eval_cpu_local.yaml
bash scripts/analyze.sh --config config/eval_cpu_local.yaml
```

CPUはGPUより処理に時間がかかり、4BのFP32重みだけでも約16GBのメモリを使用します。追加メモリを含め十分なRAMを確保してください。bfloat16 も指定可能ですが、CPUとモデルの対応に依存します。GPU用の scripts/container.sh と scripts/submit.sh は従来どおりGPU推論専用です。CPU推論時は上記の直接起動を使用してください。実機でのモデル推論とDockerビルドは未検証です。

## Slurm

全ノードで共有するリポジトリ、データ、runs と、各ノードで同じ Docker イメージ・モデルを用意します。Docker 実行が許可されたクラスタ向けです。各タスクの CUDA_VISIBLE_DEVICES がホストの GPU 番号または UUID 1個になることを確認してください。cgroup 内で全タスクが 0 に再採番される環境では管理者指定のランタイムに合わせて container.sh の GPU 指定を変更してください。

```bash
# 2ノード × 4 GPU、採点は2 CPUタスク、分析は1タスク。依存条件は afterok
NODES=2 GPUS_PER_NODE=4 EVAL_TASKS=2 MODEL_DIR=/shared/models bash scripts/submit.sh

# 各段を独立に再実行する場合は前段の完了を確認してから次を実行
sbatch --gpus-per-task=1 -N2 --ntasks-per-node=4 scripts/slurm.sbatch infer
sbatch -N1 --ntasks-per-node=2 scripts/slurm.sbatch evaluate
sbatch -N1 --ntasks-per-node=1 scripts/slurm.sbatch analyze
```

partition、account、時間制限は施設の設定に合わせてください。採点は外部通信が可能な CPU で十分です。EVAL_TASKS は同時 API 要求数の上限にもなります。計算ノードで外部通信できない場合は推論のみ投入し、共有領域を参照できる通信可能なホストで後段を実行します。

## 採点と分析

- L1 と L2 は judge。参照回答に対する二値判定と短い理由を構造化出力で保存します。空回答は API を呼ばず誤答です。拒否、通信失敗、未完了は処理を停止し、誤答に含めません。
- L3 と L4 は exact。デコード後の前後空白を除いた出力と参照文字列を比較します。normalized では両方に NFKC、空白除去、casefold、末尾の句点・ピリオド除去を適用します。文章の言い換えは不一致になるため、必要なら evaluation.levels の L3 を judge に変更できます。
- runs/v1/summary.csv は選択モデルごとの件数・正解数・誤答数・正解率です。overall は設問単位の平均です。level、category、subcategory、level_category、metric、generation_mode、dependencies、outcome を収録します。outcome は件数を参照してください。settings.json に分析時の設定を記録します。
- モデル別 details.jsonl と failures.jsonl で正解、予測、判定理由、出典を照合できます。format_only_candidate は正規化すれば一致する例です。token_limit_candidate は生成上限到達時の誤答です。いずれも原因の確定には個別確認が必要です。
- dependencies は同じ画像・スライド内の直接の dependent_qa_ids を照合します。all_pass の親誤答は統合処理の失敗候補、any_fail は下位にも誤答があるケースです。参照不足は missing、依存なしは none とします。因果関係は判定しません。

## 再開と再現性

入力を各 rank で読み込み、画像ごとに SHA-256 を計算します。predictions と scores は1問1ファイルで一時ファイルから置換します。中断後は同じコマンドを再投入できます。分割数の変更も可能です。未完了のまま分析するとエラーになります。同一出力先への同一段の重複投入は避けてください。

評価設定を変更すると推論は再利用し、全採点を再実行します。API費用に注意してください。同一パスでの重み交換やコード更新は自動検出しないので、実験ごとに output を変更してください。コンテナ内の画像絶対パスは全段で統一します。大量データでは共有ストレージの inode 数と全 rank の読み込み負荷を確認してください。

## CPU テスト

```bash
python -m pip install PyYAML pillow 'pydantic>=2.10,<3'
python -m unittest discover -s tests
```

一時画像と模擬推論・模擬 Judge を使います。GPU、API キー、モデルは不要です。テスト値はモデル性能を表しません。
