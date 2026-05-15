# tt_sfuda_leaf

Target and Task-specific Source-Free Domain Adaptation (SFUDA) for leaf segmentation.

Link Dataset : https://drive.google.com/drive/folders/1BXbctBk2bHzed_l2q7sYuadTn5cqC2Iy?usp=drive_link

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
cd E:\Python\.Master\tt_sfuda_leaf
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

## 5. Chuan bi du lieu

Dat du lieu theo cau hinh trong thu muc `configs/` va code loader trong `dataset.py`.
Thong thuong can:
- Thu muc anh source/target
- Thu muc mask ground-truth (cho source train va eval)
- Dung dung duoi file anh (`.png`/`.jpg`) voi config

Ban nen kiem tra nhanh:

```powershell
python -c "import os; print('configs:', os.listdir('configs'))"
```

## 6. Chay train source model

Lenh mau (ten tham so co the khac tuy parser trong script):

```powershell
python train_source.py
```

Neu script co argparse, xem day du options:

```powershell
python train_source.py --help
```

Sau khi train xong, weight source thuong duoc luu vao `models/` hoac file `.pth` trong root.

## 7. Chay adaptation SFUDA

Lenh co ban:

```powershell
python tt_sfuda_2d.py --source hrf_unet --target rite
```

Lenh test nhanh de rut ngan thoi gian:

```powershell
python tt_sfuda_2d.py --source hrf_unet --target rite --max-train-steps 120
```

Trong qua trinh train, theo doi:
- Stage 1 adaptation
- Stage 2 refinement
- Gia tri loss/metric trong terminal

Output thong thuong:
- `adapted_target_model_<target>.pth`
- Thu muc ket qua segmentation trong `results_*`

## 8. Danh gia va suy luan

Neu repo co script danh gia rieng, chay theo pattern:

```powershell
python <ten_script_eval>.py --help
```

Suy luan 1 anh/nhieu anh thuong dung script inference (neu co).
Hien tai ban co the dung truc tiep model da adapt trong code hien co.

