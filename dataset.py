import os
import cv2
import argparse
import numpy as np
import torch
import torch.utils.data

# Dataset Information: https://github.com/tqwei05/PlantSeg/blob/main/mmseg/datasets/plantseg115.py
# PlantSeg: 115 diseases + background: 116 classes
PLANTSEG_DISEASE_MAP = {
    'apple':       ['black rot', 'mosaic virus', 'rust', 'scab'],
    'banana':      ['anthracnose', 'black leaf streak', 'bunchy top',
                    'cigar end rot', 'cordana leaf spot', 'panama disease'],
    'basil':       ['downy mildew'],
    'bean':        ['halo blight', 'mosaic virus', 'rust'],
    'bell pepper': ['bacterial spot', 'blossom end rot',
                    'frogeye leaf spot', 'powdery mildew'],
    'blueberry':   ['anthracnose', 'botrytis blight', 'mummy berry',
                    'rust', 'scorch'],
    'broccoli':    ['alternaria leaf spot', 'downy mildew', 'ring spot'],
    'cabbage':     ['alternaria leaf spot', 'black rot', 'downy mildew'],
    'carrot':      ['alternaria leaf blight', 'cavity spot',
                    'cercospora leaf blight'],
    'cauliflower': ['alternaria leaf spot', 'bacterial soft rot'],
    'celery':      ['anthracnose', 'early blight'],
    'cherry':      ['leaf spot', 'powdery mildew'],
    'citrus':      ['canker', 'greening disease'],
    'coffee':      ['berry blotch', 'black rot', 'brown eye spot', 'leaf rust'],
    'corn':        ['gray leaf spot', 'northern leaf blight', 'rust', 'smut'],
    'cucumber':    ['angular leaf spot', 'bacterial wilt', 'powdery mildew'],
    'eggplant':    ['cercospora leaf spot', 'phomopsis fruit rot',
                    'phytophthora blight'],
    'garlic':      ['leaf blight', 'rust'],
    'ginger':      ['leaf spot', 'sheath blight'],
    'grape':       ['black rot', 'downy mildew', 'leaf spot'],
    'grapevine':   ['leafroll disease'],
    'lettuce':     ['downy mildew', 'mosaic virus'],
    'maple':       ['tar spot'],
    'peach':       ['anthracnose', 'brown rot', 'leaf curl', 'rust', 'scab'],
    'plum':        ['bacterial spot', 'brown rot', 'pocket disease',
                    'pox virus', 'rust'],
    'potato':      ['early blight', 'late blight'],
    'raspberry':   ['fire blight', 'gray mold', 'leaf spot', 'yellow rust'],
    'rice':        ['blast', 'sheath blight'],
    'soybean':     ['bacterial blight', 'brown spot', 'downy mildew',
                    'frog eye leaf spot', 'mosaic', 'rust'],
    'squash':      ['powdery mildew'],
    'strawberry':  ['anthracnose', 'leaf scorch'],
    'tobacco':     ['blue mold', 'brown spot', 'frogeye leaf spot',
                    'mosaic virus'],
    'tomato':      ['bacterial leaf spot', 'early blight', 'late blight',
                    'leaf mold', 'mosaic virus', 'septoria leaf spot',
                    'yellow leaf curl virus'],
    'wheat':       ['bacterial leaf streak (black chaff)', 'head scab',
                    'leaf rust', 'loose smut', 'powdery mildew',
                    'septoria blotch', 'stem rust', 'stripe rust'],
    'zucchini':    ['bacterial wilt', 'downy mildew', 'powdery mildew',
                    'yellow mosaic virus'],
}

PLANTSEG_CLASSES = ('background',) + tuple(
    f'{plant} {disease}'
    for plant, diseases in PLANTSEG_DISEASE_MAP.items()
    for disease in diseases
)


class Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        img_ids,
        img_dir,
        mask_dir,
        img_ext,
        mask_ext,
        num_classes,
        transform=None,
    ):
        self.img_ids = img_ids
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_ext = img_ext
        self.mask_ext = mask_ext
        self.num_classes = num_classes
        self.transform = transform

    def _resolve_sample(self, sample):
        if not isinstance(sample, dict):
            sample = {'img_id': str(sample)}

        img_id = sample.get('img_id') or sample.get('id')
        if img_id is None:
            raise KeyError('Sample dict must include "img_id".')

        return {
            'img_id':   str(img_id),
            'save_id':  str(sample.get('save_id', img_id)),
            'img_dir':  sample.get('img_dir',  self.img_dir),
            'mask_dir': sample.get('mask_dir', self.mask_dir),
            'img_ext':  sample.get('img_ext',  self.img_ext),
            'mask_ext': sample.get('mask_ext', self.mask_ext),
        }

    def _load_mask(self, sample):
        mask_path = os.path.join(
            sample['mask_dir'], sample['img_id'] + sample['mask_ext'])
        label_map = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if label_map is None:
            raise FileNotFoundError(
                f"Mask not found or unreadable: {mask_path}")
        classes = np.arange(self.num_classes, dtype=label_map.dtype)
        return (label_map[:, :, None] == classes).astype(np.uint8) * 255

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        sample = self._resolve_sample(self.img_ids[idx])

        img_path = os.path.join(
            sample['img_dir'], sample['img_id'] + sample['img_ext'])
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(
                f"Image not found or unreadable: {img_path}")

        mask = self._load_mask(sample)

        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']

        img = img.astype('float32') / 255
        img = img.transpose(2, 0, 1)
        mask = mask.astype('float32') / 255
        mask = mask.transpose(2, 0, 1)

        return img, mask, {'img_id': sample['save_id']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize PlantSeg dataset.')
    parser.add_argument('--root',     default='plantsegv3',
                        help='Dataset root directory')
    parser.add_argument('--split',    default='test',
                        choices=['train', 'val', 'test'])
    parser.add_argument('--n',        type=int, default=5,
                        help='Number of samples to load')
    parser.add_argument('--nclasses', type=int, default=116,
                        help='Number of classes (116 classes)')
    parser.add_argument('--out',      default='mask_output',
                        help='Output folder for visualizations')
    args = parser.parse_args()

    img_dir = os.path.join(args.root, 'images',      args.split)
    mask_dir = os.path.join(args.root, 'annotations', args.split)
    os.makedirs(args.out, exist_ok=True)

    img_ids = sorted(
        os.path.splitext(f)[0]
        for f in os.listdir(img_dir)
        if f.lower().endswith('.jpg')
    )[:args.n]

    ds = Dataset(
        img_ids=img_ids,
        img_dir=img_dir,
        mask_dir=mask_dir,
        img_ext='.jpg',
        mask_ext='.png',
        num_classes=args.nclasses,
    )

    # Colour palette: background black, random colour per class.
    rng = np.random.default_rng(42)
    palette = rng.integers(80, 255, size=(args.nclasses, 3)).astype(np.uint8)
    palette[0] = [0, 0, 0]

    out_img = os.path.join(args.out, 'images')
    out_mask = os.path.join(args.out, 'masks')
    os.makedirs(out_img,  exist_ok=True)
    os.makedirs(out_mask, exist_ok=True)

    print(
        f'Split: {args.split}  |  samples: {args.n}  |  classes: {args.nclasses}')
    print(f'images: {os.path.abspath(out_img)}')
    print(f'masks: {os.path.abspath(out_mask)}')
    print(f'{"─"*60}')

    for i, (img, mask, meta) in enumerate(ds):
        active = [PLANTSEG_CLASSES[c]
                  for c in range(args.nclasses) if mask[c].max() > 0]

        img_bgr = (img.transpose(1, 2, 0) * 255).astype(np.uint8)

        # Convert one-hot mask to label map then to pure colour mask.
        label_map = mask.argmax(axis=0).astype(np.uint8)   # (H, W)
        colour_mask = palette[label_map]                    # (H, W, 3)

        cv2.imwrite(os.path.join(out_img,  f'{meta["img_id"]}.jpg'), img_bgr)
        cv2.imwrite(os.path.join(
            out_mask, f'{meta["img_id"]}.png'), colour_mask)

        print(f'[{i:>2}] {meta["img_id"]}  classes={active}')

    print(f'\nDone. {len(ds)} samples saved.')
