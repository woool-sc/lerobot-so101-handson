# Ubuntu 22.04 + RTX 3090 で LeRobot / pi0 を学習する手順

SO-ARM101での模倣学習ハンズオンの一環として、`woool0824/so101_dice_pan_to_plate` データセットを使い、
大型VLAモデル pi0 をローカルGPU（RTX 3090, 24GB VRAM）でファインチューンするための手順。

## 前提

- Ubuntu 22.04
- NVIDIA GPU: RTX 3090 (24GB VRAM)
- NVIDIAドライバ・CUDAがインストール済みであること

pi0は約3B パラメータ（PaliGemma: Gemma-2B + Visionエンコーダ）のVLAモデルで、LoRA/PEFT非対応の
フルファインチューニングのみをサポートする。24GBのVRAMはフルファインチューニングとしてはボーダーラインの
容量のため、`gradient_checkpointing` の有効化とバッチサイズを絞った設定で運用する。

## 1. GPU・ドライバの確認

```bash
nvidia-smi
```
GPU名（RTX 3090）とドライバ・CUDAバージョンが表示されることを確認する。

## 2. Minicondaのインストール（未導入の場合）

```bash
wget https://repo.anaconda.com/miniconda3/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh
bash ~/miniconda.sh -b -p $HOME/miniconda3
source $HOME/miniconda3/bin/activate
```

## 3. Python仮想環境の作成

LeRobotの `main` ブランチは Python 3.12 以上が必須。

```bash
conda create -y -n lerobot python=3.12
conda activate lerobot
```

## 4. システム依存パッケージのインストール

```bash
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
    build-essential cmake \
    libglib2.0-0 libgl1-mesa-glx libegl1-mesa \
    ffmpeg git
```

## 5. LeRobotのクローン

```bash
git clone https://github.com/huggingface/lerobot.git ~/lerobot
cd ~/lerobot
```

再現性を優先する場合は、特定のコミット/タグに固定することを推奨する（`main` は頻繁に更新され、
互換性が壊れることがある）:
```bash
# 例: 特定コミットに固定する場合
# git checkout <commit-hash>
```

## 6. LeRobotのインストール

pi0の学習に必要な `pi` エクストラと、データセット/CLI関連の `core_scripts` を含める。
実機（SO-ARM101）をこのマシンには接続しない前提なら `feetech` は不要だが、念のため含めておいてもよい。

```bash
pip install -e ".[core_scripts,pi]"
# 実機を接続する場合は以下も追加
# pip install -e ".[core_scripts,pi,feetech]"
```

## 7. インストール確認

```bash
python -c "import lerobot; print(lerobot.__version__)"
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```
`CUDA available: True` と `NVIDIA GeForce RTX 3090` が表示されることを確認する。

## 8. Hugging Face ログイン

Write権限のあるアクセストークンを https://huggingface.co/settings/tokens で発行し、ログインする。

```bash
export HUGGING_FACE_TOKEN=<取得したトークン>
hf auth login --token ${HUGGING_FACE_TOKEN} --add-to-git-credential
hf auth whoami
```

## 9. (任意) Weights & Biases

学習進捗をダッシュボードで見たい場合のみ。不要なら学習コマンドで `--wandb.enable=false` を指定する。
```bash
wandb login
```

## 10. pi0の学習実行

`--policy.gradient_checkpointing=true` でメモリ使用量を抑え、`--batch_size` を小さめ（4）に設定する。
それでもOOM（メモリ不足）になる場合は `--batch_size=2` までさらに下げるか、
`--accelerator.gradient_accumulation.steps` で見かけ上のバッチサイズを補う。

```bash
lerobot-train \
  --dataset.repo_id=woool0824/so101_dice_pan_to_plate \
  --policy.repo_id=woool0824/pi0_so101_dice_pan_to_plate \
  --policy.type=pi0 \
  --policy.gradient_checkpointing=true \
  --output_dir=outputs/train/pi0_so101_dice_pan_to_plate \
  --job_name=pi0_so101_dice_pan_to_plate \
  --policy.device=cuda \
  --wandb.enable=false \
  --policy.push_to_hub=true \
  --steps=60000 \
  --save_freq=10000 \
  --batch_size=4
```

OOMになった場合の調整例（バッチサイズを2に下げ、勾配蓄積で実効バッチサイズ4を維持）:
```bash
lerobot-train \
  --dataset.repo_id=woool0824/so101_dice_pan_to_plate \
  --policy.repo_id=woool0824/pi0_so101_dice_pan_to_plate \
  --policy.type=pi0 \
  --policy.gradient_checkpointing=true \
  --output_dir=outputs/train/pi0_so101_dice_pan_to_plate \
  --job_name=pi0_so101_dice_pan_to_plate \
  --policy.device=cuda \
  --wandb.enable=false \
  --policy.push_to_hub=true \
  --steps=60000 \
  --save_freq=10000 \
  --batch_size=2 \
  --accelerator.gradient_accumulation.steps=2
```

## 11. アップロードが失敗した場合の手動対応

`push_to_hub` がトークン関連のエラー（401 Unauthorizedなど）で失敗した場合、学習自体は
`outputs/train/pi0_so101_dice_pan_to_plate/checkpoints/060000/pretrained_model` にローカル保存されているので、
以下で手動アップロードできる（再学習は不要）。

```python
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(repo_id="woool0824/pi0_so101_dice_pan_to_plate", exist_ok=True)
api.upload_folder(
    folder_path="outputs/train/pi0_so101_dice_pan_to_plate/checkpoints/060000/pretrained_model",
    repo_id="woool0824/pi0_so101_dice_pan_to_plate",
)
```

## トラブルシューティング

- **`CUDA out of memory`**: バッチサイズを下げる（4→2→1）。それでも厳しければ画像解像度を下げる
  （データセット収集時のカメラ設定に依存するため、根本対応には撮り直しが必要になる場合がある）。
- **`ImportError: 'datasets' is required...`**: `core_scripts` エクストラを含めずインストールした場合に発生。
  `pip install -e ".[core_scripts,pi]"` を再実行する。
- **学習速度が遅い**: `nvidia-smi` でGPU使用率を確認し、CPU側（データローディング）がボトルネックに
  なっていないか `--num_workers` を増やして確認する。
