# TT SFUDA FOR LEAF

Target and Task-specific Source-Free Domain Adaptation (SFUDA) for leaf segmentation.

Link Dataset: https://drive.google.com/drive/folders/1BXbctBk2bHzed_l2q7sYuadTn5cqC2Iy?usp=drive_link

## Quick Start (3 lenh)

```powershell
cd E:\Python\Master
python train_source.py --dataset leaf_hrf_style --arch UNet --epochs 50 --batch_size 4 --lr 1e-4 --img-ext .jpg --missing-mask-strategy error --auto-pos-weight --num-workers 0
python tt_sfuda_2d.py --source leaf_hrf_style_unet --target leaf_rite_style --max-train-steps 0
```

## 1. Muc tieu du an

Du an nay dung mo hinh segmentation (UNet family) de:
- Train source model tren domain co nhan.
- Adapt sang target domain khong can source data (source-free).
- Danh gia ket qua segmentation tren target domain.

Pipeline chinh nam o `tt_sfuda_2d.py` va `train_source.py`.

## 2. Cau truc thu muc

```
tt_sfuda_leaf/
|- tt_sfuda_2d.py
|- train_source.py
|- dataset.py
|- archs.py
|- losses.py
|- metrics.py
|- utils.py
|- configs/
|- inputs/
|- models/
|- outputs/
|- results/
|- requirements.txt
|- requirements_win.txt
```

## 3. Yeu cau he thong

- Python: 3.9+ (khuyen nghi 3.10)
- OS: Windows hoac Linux
- GPU CUDA (khuyen nghi) de train nhanh
- Git

## 4. Cai dat moi truong

### 4.1 Tao virtual environment (Windows PowerShell)

```powershell
cd E:\Python\Master
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Neu bi chan script execution:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 4.2 Cai dependencies

```powershell
pip install --upgrade pip
pip install -r requirements_win.txt
```

Neu ban dung Linux/macOS:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Chuan bi du lieu (bat buoc truoc khi chay 2 script)

Root du lieu dung cho repo nay la:

`Master\inputs\inputs`

Hai script (`train_source.py`, `tt_sfuda_2d.py`) se doc theo cau truc sau:

```text
E:\Python\Master\inputs\inputs\
  <dataset_name>\
    train\
      images\
        xxx.jpg or xxx.png
      masks\
        0\
          xxx.png
    test\
      images\
        yyy.jpg or yyy.png
      masks\
        0\
          yyy.png
```

Luu y quan trong:
- train_source.py hien dang train nhi phan voi num_classes = 1, nen bat buoc co mask trong thu muc masks/0/.
- Ten file mask phai trung ten file image (khac extension duoc, nhung cung base name).
- --img-ext phai khop voi extension anh that (.jpg hoac .png). Sai extension se dan den khong tim thay sample.

Hai loai data ban dang dung trong repo nay:
- leaf_hrf_style:
	- Vai tro: source domain (co nhan day du) de train source model ban dau.
	- Dac diem: anh la phong cach HRF-style, dung de hoc dac trung seg goc.
	- Dung o buoc: train_source.py voi --dataset leaf_hrf_style.
- leaf_rite_style:
	- Vai tro: target domain de adaptation source-free.
	- Dac diem: anh la phong cach RITE-style (domain shift so voi HRF-style).
	- Dung o buoc: tt_sfuda_2d.py voi --target leaf_rite_style.
	- Script van can mask test de tinh metric va xuat ket qua danh gia.



## 6. Huong dan chi tiet chay train_source.py

### 6.1 Muc dich

train_source.py dung de train source segmentation model, danh gia tren test split, export mask du doan, va luu source checkpoint de dung cho SFUDA.

### 6.2 Tat ca tham so quan trong

```text
--dataset                 Ten dataset trong inputs/inputs/<dataset>
--arch                    Kien truc, mac dinh UNet
--epochs                  So epoch train source
--batch_size              Batch size
--lr                      Learning rate
--img-ext                 Duoi anh input (.png hoac .jpg)
--missing-mask-strategy   error | zeros
--export-dir              Thu muc xuat ket qua eval source
--pred-threshold          Nguong nhi phan hoa cho export mask
--auto-pos-weight         Tu dong tinh pos_weight theo ti le foreground
--pos-weight              Pos weight thu cong neu khong auto
--max-pos-weight          Tran tren khi auto-pos-weight
--num-workers             So DataLoader workers (Windows nen de 0)
--disable-amp             Tat AMP
--pin-memory              Bat pin_memory
--no-persistent-workers   Tat persistent_workers
--morph-close             Hau xu ly close kernel size
--morph-open              Hau xu ly open kernel size
--min-area                Xoa thanh phan nho hon nguong nay
```

### 6.3 Lenh chay khuyen nghi (Windows)

```powershell
cd Master
python train_source.py --dataset leaf_hrf_style --arch UNet --epochs 50 --batch_size 4 --lr 1e-4 --img-ext .jpg --missing-mask-strategy error --auto-pos-weight --num-workers 0
```

### 6.4 Lenh smoke test nhanh

```powershell
python train_source.py --dataset leaf_hrf_style --arch UNet --epochs 2 --batch_size 2 --img-ext .jpg --missing-mask-strategy zeros --num-workers 0
```

### 6.5 Output sau khi chay

- Model source:
	- models/<dataset>_<arch_lower>/model.pth
- Config cho adaptation:
	- models/<dataset>_<arch_lower>/config_rite.yml
	- models/<dataset>_<arch_lower>/config_hrf.yml
	- models/<dataset>_<arch_lower>/config_chase.yml
	- models/<dataset>_<arch_lower>/config_leafandmask_trial.yml
	- models/<dataset>_<arch_lower>/config_leafandmask_full.yml
- Ket qua eval source:
	- results/<dataset>_<arch_lower>_source_eval/metrics.txt
	- mask png du doan trong cung thu muc tren

### 6.6 Cach doc nhanh ket qua

```powershell
Get-Content .\results\leaf_hrf_style_unet_source_eval\metrics.txt
```

## 7. Huong dan chi tiet chay tt_sfuda_2d.py

### 7.1 Muc dich

tt_sfuda_2d.py thuc hien Source-Free Domain Adaptation tu source model da train sang target domain gom 2 stage:
- Stage 1: Target specific adaptation
- Stage 2: Target model refinement

### 7.2 Dieu kien truoc khi chay

Ban phai co source model tu train_source.py:
- models/<source_name>/model.pth

Va phai co config file dung ten target:
- models/<source_name>/config_<target>.yml

Trong code hien tai, train_source.py chi tao san 5 target config: rite, hrf, chase, leafandmask_trial, leafandmask_full.
Vi target ban dung la leaf_rite_style, can tao them config_leaf_rite_style.yml.

Tao file config cho target leaf_rite_style nhu sau:

```powershell
Copy-Item .\models\leaf_hrf_style_unet\config_leafandmask_full.yml .\models\leaf_hrf_style_unet\config_leaf_rite_style.yml
```

Sau do sua noi dung ben trong file config moi neu can.

### 7.3 Tham so script

```text
--source            Ten source model folder trong models/
--target            Ten target dataset trong inputs/inputs/<target>
--max-train-steps   Gioi han so step moi epoch de test nhanh (0 = full)
```

### 7.4 Lenh chay co ban

```powershell
cd E:\Python\Master
python tt_sfuda_2d.py --source leaf_hrf_style_unet --target leaf_rite_style
```

### 7.5 Lenh chay nhanh de debug

```powershell
python tt_sfuda_2d.py --source leaf_hrf_style_unet --target leaf_rite_style --max-train-steps 120
```

### 7.6 Output sau adaptation

- Source eval (in terminal): Source_only dice: ...
- Adapted eval (in terminal): Adapted target model dice: ...
- Mask output:
	- results_<target>_masks/*.png
- Adapted model:
	- adapted_target_model_<target>.pth

## 8. Quy trinh day du de chay tu dau den cuoi

1. Train source model:

```powershell
python train_source.py --dataset leaf_hrf_style --arch UNet --epochs 50 --batch_size 4 --img-ext .jpg --missing-mask-strategy error --auto-pos-weight --num-workers 0
```

2. Tao config theo target thuc te neu target khong nam trong danh sach san co:

```powershell
Copy-Item .\models\leaf_hrf_style_unet\config_leafandmask_full.yml .\models\leaf_hrf_style_unet\config_leaf_rite_style.yml
```

3. Chay SFUDA adaptation:

```powershell
python tt_sfuda_2d.py --source leaf_hrf_style_unet --target leaf_rite_style --max-train-steps 0
```

4. Kiem tra file output:

```powershell
Get-ChildItem .\results_leaf_rite_style_masks | Select-Object -First 5
Get-Item .\adapted_target_model_leaf_rite_style.pth
```

## 9. Danh gia hien tai

Cap nhat theo artifact dang co trong repo (May 15, 2026):

- Source eval co file metrics da luu:
	- file: `leafandmask_full_source_eval_fix8/metrics.txt`
	- test_samples: 118
	- loss: 0.995973
	- iou: 0.353348
	- dice: 0.484718
	- pred_fg_ratio_avg: 0.349571
	- pred_prob_mean_avg: 0.372096
	- train_fg_ratio: 0.149937
	- pred_threshold: 0.5000
	- pos_weight: 5.669462

- Adaptation outputs hien co:
	- `results_leaf_hrf_style_masks`: 118 mask PNG
	- `results_leaf_rite_style_masks`: 118 mask PNG
	- `adapted_target_model_leaf_hrf_style.pth` (LastWriteTime: 2026-05-13 21:41:12)
	- `adapted_target_model_leaf_rite_style.pth` (LastWriteTime: 2026-05-15 19:10:07)

Luu y:
- Hien chua co file metrics rieng theo ten `leaf_hrf_style_unet_source_eval/metrics.txt`.
- Neu ban muon dong bo so lieu chinh xac cho cap `leaf_hrf_style -> leaf_rite_style`, hay chay lai train/eval va luu metrics theo 1 duong dan co dinh (vi du `results/leaf_hrf_style_unet_source_eval/metrics.txt`).



