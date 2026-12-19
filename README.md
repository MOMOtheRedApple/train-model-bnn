# RF-DETR Automatic Multi-Stage Training

Pipeline otomatis untuk mengekstrak dataset COCO dari file ZIP dan menjalankan training **RF-DETR** (Instance Segmentation maupun Object Detection) secara bertahap (**multi-stage**) tanpa perlu konfigurasi manual antar tahap.

## Struktur Project

- `config_stages.yaml` — Konfigurasi path dataset, default hyperparameter, dan daftar stage training.
- `prepare_dataset.py` — Mengekstrak zip, mendeteksi struktur COCO (`Annotated 20261216/train` & `valid`), memvalidasi anotasi, serta otomatis membuat folder `test/` dari `valid/` (junction/symlink tanpa duplikasi file) agar kompatibel dengan RF-DETR.
- `train_staged.py` — Script utama training multi-stage dengan menu pemilihan model interaktif, mode `finetune` & `resume`, serta pelacakan status (`pipeline_state.json`) untuk pemulihan jika training terhenti.
- `requirements.txt` — Daftar dependensi Python.

## 1. Instalasi & Login Weights & Biases (W&B)

### A. Instalasi Dependensi

> **Catatan GPU (NVIDIA CUDA):** Di PC/server Windows atau Linux yang masih baru, **pasang PyTorch versi CUDA terlebih dahulu** sebelum menjalankan `requirements.txt` agar tidak terpasang versi CPU-only.

```powershell
# 1. Install PyTorch CUDA (sesuaikan cu121 / cu124 / cu126 dengan versi CUDA driver NVIDIA Anda)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2. Install dependensi proyek
pip install -r requirements.txt
```

- Jika menggunakan **Google Colab / Kaggle / RunPod** (yang sudah memiliki PyTorch CUDA), Anda bisa langsung menjalankan langkah ke-2 (`pip install -r requirements.txt`).
- Isi `requirements.txt` sengaja ringkas karena `rfdetr[train,loggers]` otomatis menarik seluruh dependensi utamanya (`torch`, `torchvision`, `lightning`, `supervision`, `pycocotools`, `albumentations`, `tensorboard`, `wandb`, `pillow`, `numpy`, dll.).
- **Opsional (untuk export model setelah training):**
  - Export ONNX: `pip install "rfdetr[onnx]"`
  - Export TensorRT: `pip install "rfdetr[tensorrt]"`

### B. Login Weights & Biases (W&B)

Login ke akun Weights & Biases Anda (cukup sekali per mesin — ambil API key di https://wandb.ai/authorize):

```powershell
wandb login
```

Atau menggunakan environment variable:

```powershell
$env:WANDB_API_KEY="api_key_anda_disini"
```

Secara default, W&B sudah aktif di `config_stages.yaml` (`wandb.enabled: true`, `project: rfdetr-bnn-seg`). Setiap stage (`stage1`, `stage2`, dst.) akan otomatis:
- Tercatat sebagai run terpisah dengan nama rapi (mis. `<run_name>_s01_stage1_initial`, `<run_name>_s02_stage2_finetune`).
- Dikelompokkan dalam satu **W&B Group** yang sama agar grafik loss & mAP antar stage mudah dibandingkan.
- Ditutup dengan rapi (`wandb.finish()`) saat berpindah ke stage berikutnya.

Opsi CLI terkait W&B:
- Ubah nama project: `--wandb-project nama-project-anda`
- Ubah entity/team: `--wandb-entity nama-team`
- Mode offline (sync belakangan): `--wandb-mode offline`
- Matikan W&B sementara: `--no-wandb`

## 2. Cara Menjalankan

### A. Mode Interaktif (Pilih Ukuran Model Saat Dijalankan)

Secara default `model: null` di `config_stages.yaml`, sehingga saat dijalankan akan muncul menu pilihan ukuran model (`seg-nano`, `seg-small`, `seg-medium`, `seg-large`, `seg-xlarge`, `seg-2xlarge`, atau varian deteksi):

```powershell
python train_staged.py
```

### B. Cek Rencana Training Terlebih Dahulu (`--dry-run`)

Validasi konfigurasi, dataset, dan urutan seluruh stage tanpa memulai training:

```powershell
python train_staged.py --model seg-medium --dry-run
```

### C. Menentukan Model & Stage Cepat Lewat CLI

Contoh otomatis menjalankan **Stage 1 (100 epoch) -> Stage 2 (50 epoch)**:

- **Mode Fine-Tuning berantai** (Stage 2 memuat bobot terbaik `checkpoint_best_total.pth` dari Stage 1 dengan learning rate lebih kecil):
  ```powershell
  python train_staged.py --model seg-medium --stages 100,50 --transition finetune
  ```

- **Mode Resume berantai** (Stage 2 melanjutkan `last.ckpt` / `checkpoint.pth` dari Stage 1, termasuk optimizer, scheduler, dan hitungan epoch 100 -> 150):
  ```powershell
  python train_staged.py --model seg-medium --stages 100,50 --transition resume
  ```

- **Mode Fresh berantai / Eksperimen Independen dari Awal** (contoh: jalankan training 50 epoch dari awal, lalu otomatis lanjut training 100 epoch dari awal lagi — keduanya tetap masuk W&B Group yang sama agar mudah dibandingkan):
  ```powershell
  python train_staged.py --model seg-medium --stages 50,100 --transition fresh
  ```

### D. Kustomisasi Penuh via `config_stages.yaml`

Anda bisa mencampur mode `fresh`, `finetune`, dan `resume` secara bebas pada tiap stage di `config_stages.yaml` (misalnya Stage 1: 100 epoch `fresh` -> Stage 2: 50 epoch `finetune` -> Stage 3: 30 epoch `resume`), lalu jalankan:

```powershell
python train_staged.py --config config_stages.yaml
```

### E. Ganti Dataset Antar Stage (Data A → Data B)

Anda bisa menentukan dataset berbeda untuk setiap stage di `config_stages.yaml` (baik file `.zip` maupun folder COCO yang sudah diekstrak):

```yaml
stages:
  - name: stage1_data_A
    mode: fresh
    epochs: 100
    lr: 1.0e-4
    dataset:
      zip_path: 'C:\Users\62896\Downloads\dataset_A.zip'
      extract_dir: dataset_A

  - name: stage2_data_B
    mode: finetune   # atau `fresh` jika ingin mulai dari awal lagi di Data B
    epochs: 50
    lr: 5.0e-5
    dataset:
      zip_path: 'C:\Users\62896\Downloads\dataset_B.zip'
      extract_dir: dataset_B
```

Atau versi singkat (*shorthand*): cukup tulis `dataset: 'C:\path\ke\dataset_B.zip'` (otomatis diekstrak ke `datasets/dataset_B/`) atau `dataset: 'C:\path\ke\folder_dataset_B'`.

## 3. Melanjutkan Pipeline yang Terhenti atau Menambah Stage Baru

Setiap run menyimpan `pipeline_state.json` dan `resolved_config.yaml` di dalam `runs/<nama_run>/`. Jika PC mati di tengah jalan atau Anda ingin menambahkan Stage 3 di `config_stages.yaml`:

```powershell
python train_staged.py --resume-pipeline runs/<nama_run>
```

- Stage yang sudah `completed` akan otomatis dilewati.
- Stage yang sempat terhenti akan otomatis dilanjutkan dari checkpoint terakhirnya.
- Stage baru akan otomatis mengambil checkpoint dari stage sebelumnya.

## 4. Ekstrak Dataset Secara Terpisah (Opsional)

Jika ingin mengekstrak & memeriksa dataset terlebih dahulu sebelum training:

```powershell
python prepare_dataset.py --zip-path "C:\Users\62896\Downloads\OneDrive_2026-12-18.zip" --extract-dir dataset
```
