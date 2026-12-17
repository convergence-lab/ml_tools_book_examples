# 『機械学習エンジニアの道具箱』サンプルコード

Fashion-MNISTの画像分類を題材に、Hydra・MLflow・Optunaを使って実験条件を管理し、MLPとCNNの比較から再学習までをCPUで試せます。

## はじめに

Git、Python 3.12、uvを使います。以下はbashまたはzshでの実行例です。書籍の `examples` は、このリポジトリのルートに対応します。

```bash
git clone https://github.com/convergence-lab/ml_tools_book_examples.git
cd ml_tools_book_examples
uv sync --locked
uv run --locked python -m pytest -q test_workflow.py
uv run --locked python train.py
```

初回はパッケージとデータの取得が必要です。CPU上で実行しますが、環境によってはGPU関連の依存関係もダウンロードされます。テストは人工入力で行い、データの取得は学習開始時です。

## 章別の入口

| 章 | ファイル | 試すこと |
|---|---|---|
| 3 | [train.py](train.py) | 2層のMLPを10エポック学習。分割を `split.json` に出力 |
| 4 | [settings.py](settings.py) | `uv run python settings.py lr=0.003` で検査し `resolved.yaml` を保存 |
| 5 | [experiment.py](experiment.py) | `uv run python experiment.py model=cnn` で1エポックの動作確認。`profile=full` は10エポック |
| 6・7 | [track.py](track.py) | MLflowに条件、分割、毎回の正解率と学習率を記録 |
| 8 | [study.py](study.py) | 二次関数のStudyを保存し、同じコマンドで3試行ずつ追加 |
| 9 | [search.py](search.py) | 初期学習率を4回探索し、最良のRunから再実行 |
| 10 | DVC（書籍第10章） | 練習用の別リポジトリでCSVを2版作る |
| 11 | [compose.yaml](compose.yaml) | 学習コンテナとUIコンテナで記録を共有 |
| 12 | [テスト](test_workflow.py)・[CI例](workflow.yml) | 独立したサンプルリポジトリ向け。Workflowは自動登録されない |
| 13 | [models.py](models.py) | 2層のCNNとMLPの切り替え |
| 14 | [compare.py](compare.py)・[errors.py](errors.py) | 8条件を記録なしで再計算、またはコサイン減衰の2モデルで誤分類を集計 |
| 15 | [finalize.py](finalize.py) | 選んだRunを再現し、最終学習・保存・テスト評価 |

## MLflowに8条件を記録する

```bash
export MLFLOW_TRACKING_URI="sqlite:///$PWD/comparison.db"
uv run python track.py -m model_name=mlp,cnn activation=relu,swish schedule=constant,cosine lr=0.003
uv run mlflow server --backend-store-uri "$MLFLOW_TRACKING_URI" --host 127.0.0.1 --port 5050
```

[ローカルUI](http://127.0.0.1:5050)でModel training → fashion → Runsと進みます。比較用DBは以前の実装と混ぜないように新しく作ります。第14章の図では `cnn-swish-cosine` と `mlp-swish-cosine` を選択しています。`errors.py` もこの二件と同じ条件で学習し直します。

## 探索と最終評価

サーバーの動いている端末はそのままにして、別の端末で同じディレクトリを開きます。次の探索は第9章の実習です。第14章の八条件から選んで最終評価だけを行う場合は、探索を飛ばして比較用DBを指定します。

```bash
export MLFLOW_TRACKING_URI="sqlite:///$PWD/search.db"
uv run python search.py
```

探索は起動のたびに新しいStudyを作り、`best.yaml` を更新します。比較実験のDBに戻してから、自分の環境で採用したRun IDを使って最終評価します。書籍で採用したRun名は `cnn-swish-constant` です。

```bash
export MLFLOW_TRACKING_URI="sqlite:///$PWD/comparison.db"
uv run python finalize.py "手元のRun ID"
```

10エポックの検証履歴・学習率と分割を照合し、6,000枚で学習し直します。保存した重みを読み戻し、テスト用10,000枚で評価します。テスト結果は条件選定に使いません。学習率は各エポック開始時の値を記録します。既定値はSwishとコサイン減衰で、比較のためReLUと固定学習率も選べます。

[検証記録（CSV）](results/validation.csv) は第14章の8条件を各10エポック実行した記録です。learning_rate はそのエポックの更新に使った値、valid_accuracy は更新後の検証正解率（0〜1）です。
