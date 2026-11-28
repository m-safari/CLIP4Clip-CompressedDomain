# CLIP4Clip in the Compressed Domain

This project investigates video-text retrieval with [CLIP4Clip](https://github.com/ArrowLuo/CLIP4Clip) using compressed-domain I-frames, residuals, and motion vectors instead of decoded RGB as model inputs, and evaluates zero-shot action recognition on HMDB51. 

## Quick start

```bash
cd compressed_domain
pip install -r env/requirements.txt
```

Training is implemented in PyTorch. Install `ffmpeg` and the CoViAR `coviar` extension by following the [CoViAR Getting Started guide](https://github.com/chaoyuaw/pytorch-coviar/blob/master/GETTING_STARTED.md). MLflow logs metrics and checkpoints; by default it stores the tracking database and artifacts under `--output_dir`. Set `--mlflow_tracking_uri` to use another tracking store.

### Prepare data

Each preparation module downloads (where supported), extracts, and re-encodes data for the compressed-domain loaders:

```bash
python dataloaders/prepare_msrvtt_dataset.py --download-path ../data/msrvtt
python dataloaders/prepare_hmdb51_dataset.py --download-path ../data/hmdb51
python dataloaders/prepare_msvd_dataset.py --download-path ../data/msvd
```

MSR-VTT is used for training. Make a video-disjoint validation split from its training CSV, keeping `MSRVTT_JSFUSION_test.csv` held out:

```bash
python dataloaders/make_msrvtt_val_split.py \
  --train_csv /path/to/MSRVTT_train.9k.csv \
  --data_path /path/to/MSRVTT_data.json \
  --test_csv /path/to/MSRVTT_JSFUSION_test.csv
```

### Reproduce the reported MSR-VTT run

From `compressed_domain/`, run the reproduction command with your dataset paths:

```bash
python -m main_task_retrieval --do_train \
--epochs=6 --epochs_per_session 1 --batch_size=16 --n_display=50 \
--train_csv ${DATA_PATH}/MSRVTT_train.8k.csv \
--val_csv ${DATA_PATH}/MSRVTT_val.1k.csv \
--test_csv ${DATA_PATH}/MSRVTT_JSFUSION_test.csv \
--data_path ${DATA_PATH}/MSRVTT_data.json \
--features_path ${DATA_PATH}/mpeg4_videos \
--lr 1e-4 --max_words 32 --max_frames 4 --batch_size_val 16 \
--expand_msrvtt_sentences --max_train_samples 32000 --feature_framerate 1 \
--coef_lr 1e-3 --freeze_layer_num 0 --freeze_text 1 --slice_framepos 2 \
--pretrained_clip_name ViT-B/32 --grad_checkpoint --num_thread_reader 6 \
--resume_model auto --residual_per_gop 6 --mv_per_gop 2 \
--residual_arch vit --residual_coef_lr 0.1 --mv_arch cnn --modality_loss_weight 0.5 \
--output_dir /storage/ckpts/msrvtt_small_arch
```

`--output_dir` is required. With `--epochs_per_session 1`, rerun the command six times, keeping the output directory and training arguments unchanged; `--resume_model auto` resumes the run between sessions. Evaluate the held-out MSR-VTT test split with `--do_eval --eval_on test` and the same `--output_dir`.

### Evaluation datasets

- **HMDB51 zero-shot:** run `reports/hmdb51_action_recognition.ipynb` with an MSR-VTT checkpoint and the prepared HMDB51 index/videos. No HMDB51 fine-tuning is used.

- **MSVD:** prepare with `dataloaders/prepare_msvd_dataset.py`, then evaluate its test split:
  
  ```bash
  python main_task_retrieval.py --do_eval --datatype msvd --eval_on test \
    --init_model /path/to/MSRVTT_checkpoint --data_path /path/to/msvd/msvd_data \
    --features_path /path/to/msvd/mpeg4_videos --output_dir runs/msvd_eval
  ```

## Experimental results

Retrieval recalls are percentages. MSVD results are zero-shot; We evaluated our method on HMDB51 without further fine-tuning.

| Dataset | Method / direction | R@1  | R@5  | R@10 | MdR | MnR   |
| ------- | ------------------ | ----:| ----:| ----:| ---:| -----:|
| MSR-VTT | CLIP4Clip, T2V     | 42.1 | 71.9 | 81.4 | 2   | 15.7  |
| MSR-VTT | Proposed, T2V      | 34.0 | 58.6 | 70.3 | 3   | 32.33 |
| MSR-VTT | CLIP4Clip, V2T     | 43.1 | 70.5 | 81.2 | 2   | 12.4  |
| MSR-VTT | Proposed, V2T      | 33.5 | 58.4 | 69.8 | 3   | —     |
| MSVD    | CLIP4Clip, T2V     | 46.2 | —    | —    | —   | —     |
| MSVD    | Proposed, T2V      | 38.1 | —    | —    | —   | —     |
| MSVD    | CLIP4Clip, V2T     | 56.6 | 79.7 | 84.3 | —   | —     |
| MSVD    | Proposed, V2T      | 57.5 | 84.6 | 90.0 | —   | —     |

| HMDB51 prompt          | Top-1 | Top-5 | Top-10 | Mean class accuracy | Median rank | Mean rank |
| ---------------------- | -----:| -----:| ------:| -------------------:| -----------:| ---------:|
| Class label            | 36.88 | 65.66 | 78.06  | 36.88               | 3.0         | 6.63      |
| Action phrase          | 44.44 | 76.97 | 88.39  | 44.44               | 2.0         | 4.51      |
| “A person is {phrase}” | 46.99 | 79.39 | 90.26  | 46.99               | 2.0         | 4.00      |
