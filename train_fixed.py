"""
CUAS Drone Detection - Fixed YOLOv8 Training Script
Trains on Urban + Rural starter datasets using CUDA GPU
Fixed for Windows multiprocessing + 3-class labels (drone, bird, manned_aircraft)
Phase 1: EO-only detection (evaluated only on drone class 0)
"""

import subprocess
import sys
import shutil
from pathlib import Path


def main():
    # ─── Step 1: Check dependencies ──────────────────────────────────────────────
    print("="*60)
    print("STEP 1: Checking environment...")
    print("="*60)

    try:
        from ultralytics import YOLO
        import ultralytics
        print(f"ultralytics {ultralytics.__version__} ✓")
    except ImportError:
        print("Installing ultralytics...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics", "-q"])
        from ultralytics import YOLO

    import torch
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        device = 0
    else:
        print("Using CPU")
        device = "cpu"

    # ─── Step 2: Setup paths ─────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 2: Dataset Configuration")
    print("="*60)

    BASE_DIR     = Path("D:/task")
    OUTPUT_DIR   = BASE_DIR / "training_output"
    COMBINED_DIR = BASE_DIR / "combined_dataset"
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Setup combined dataset directories
    for split in ["train", "val"]:
        for subdir in ["images", "labels"]:
            p = COMBINED_DIR / split / subdir
            p.mkdir(parents=True, exist_ok=True)

    def copy_dataset(src_images, src_labels, dst_images, dst_labels, prefix=""):
        count = 0
        src_img_dir = Path(src_images)
        src_lbl_dir = Path(src_labels)
        dst_img_dir = Path(dst_images)
        dst_lbl_dir = Path(dst_labels)
        
        for img in src_img_dir.glob("*.png"):
            lbl = src_lbl_dir / img.with_suffix(".txt").name
            dst_img = dst_img_dir / f"{prefix}{img.name}"
            dst_lbl = dst_lbl_dir / f"{prefix}{img.with_suffix('.txt').name}"
            if not dst_img.exists():
                shutil.copy2(img, dst_img)
            if lbl.exists() and not dst_lbl.exists():
                shutil.copy2(lbl, dst_lbl)
            count += 1
        return count

    # Count source images
    rural_train = list(Path("D:/task/RuralEO/RuralEO_data/train/images").glob("*.png"))
    rural_val   = list(Path("D:/task/RuralEO/RuralEO_data/val/images").glob("*.png"))
    urban_train = list(Path("D:/task/UrbanEO/UrbanEO_data/train/images").glob("*.png"))
    urban_val   = list(Path("D:/task/UrbanEO/UrbanEO_data/val/images").glob("*.png"))

    print(f"Rural  → train: {len(rural_train)}, val: {len(rural_val)}")
    print(f"Urban  → train: {len(urban_train)}, val: {len(urban_val)}")

    # Copy datasets (skip if already done)
    print("\nCopying datasets to combined folder...")
    n1 = copy_dataset(
        "D:/task/UrbanEO/UrbanEO_data/train/images",
        "D:/task/UrbanEO/UrbanEO_data/train/labels",
        COMBINED_DIR / "train" / "images",
        COMBINED_DIR / "train" / "labels",
        prefix="urban_"
    )
    n2 = copy_dataset(
        "D:/task/RuralEO/RuralEO_data/train/images",
        "D:/task/RuralEO/RuralEO_data/train/labels",
        COMBINED_DIR / "train" / "images",
        COMBINED_DIR / "train" / "labels",
        prefix="rural_"
    )
    n3 = copy_dataset(
        "D:/task/UrbanEO/UrbanEO_data/val/images",
        "D:/task/UrbanEO/UrbanEO_data/val/labels",
        COMBINED_DIR / "val" / "images",
        COMBINED_DIR / "val" / "labels",
        prefix="urban_"
    )
    n4 = copy_dataset(
        "D:/task/RuralEO/RuralEO_data/val/images",
        "D:/task/RuralEO/RuralEO_data/val/labels",
        COMBINED_DIR / "val" / "images",
        COMBINED_DIR / "val" / "labels",
        prefix="rural_"
    )

    existing_train = list((COMBINED_DIR / "train" / "images").glob("*.png"))
    existing_val   = list((COMBINED_DIR / "val" / "images").glob("*.png"))
    print(f"Combined → train: {len(existing_train)}, val: {len(existing_val)}")

    # ─── Scan actual label classes used ──────────────────────────────────────────
    print("\nScanning label files for class IDs used...")
    all_classes = set()
    for lbl in (COMBINED_DIR / "train" / "labels").glob("*.txt"):
        try:
            with open(lbl) as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        all_classes.add(int(parts[0]))
        except Exception:
            pass
    print(f"Classes found in labels: {sorted(all_classes)}")
    max_class = max(all_classes) if all_classes else 0

    # Build class name list:
    # class 0 = drone (evaluated), class 1 = bird (clutter), class 2 = manned_aircraft (clutter)
    class_names = ["drone", "bird", "manned_aircraft"]
    nc = max(max_class + 1, len(class_names))
    names_for_yaml = "\n".join(f"  - {class_names[i] if i < len(class_names) else f'class{i}'}" for i in range(nc))

    # Write YAML with correct nc
    combined_yaml_content = f"""path: D:/task/combined_dataset
train: train/images
val: val/images
nc: {nc}
names:
{names_for_yaml}
"""
    combined_yaml = BASE_DIR / "data_combined.yaml"
    combined_yaml.write_text(combined_yaml_content)
    print(f"\nYAML written: nc={nc}, names={[class_names[i] if i < len(class_names) else f'class{i}' for i in range(nc)]}")
    print(f"YAML path: {combined_yaml}")

    # ─── Step 3: Train YOLOv8n ────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 3: Training YOLOv8n on Combined Dataset")
    print(f"  nc={nc} classes (evaluation only on class 0: drone)")
    print(f"  Total images: train={len(existing_train)}, val={len(existing_val)}")
    print("="*60)

    from ultralytics import YOLO
    model = YOLO("D:/task/yolov8n.pt")

    results = model.train(
        data=str(combined_yaml),
        epochs=150,
        imgsz=640,
        batch=16,
        device=device,
        project=str(OUTPUT_DIR),
        name="cuas_yolov8n_fixed",
        exist_ok=True,
        patience=30,
        save=True,
        save_period=10,
        plots=True,
        verbose=True,
        workers=0,           # Windows: use 0 workers to avoid multiprocessing issues
        # ── Augmentation tuned for sim-to-real drone detection ──
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,
        translate=0.1,
        scale=0.6,
        shear=2.0,
        perspective=0.0002,
        flipud=0.2,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.15,
        # ── Training hyperparameters ──
        lr0=0.01,
        lrf=0.001,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        amp=True,
        close_mosaic=15,
    )

    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    best_path = OUTPUT_DIR / "cuas_yolov8n_fixed" / "weights" / "best.pt"
    print(f"Best model weights: {best_path}")

    # ─── Step 4: Validate ────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 4: Validation")
    print("="*60)

    if best_path.exists():
        best_model = YOLO(str(best_path))
        val_results = best_model.val(data=str(combined_yaml), device=device, workers=0)
        print(f"\nmAP50      : {val_results.box.map50:.4f}")
        print(f"mAP50-95   : {val_results.box.map:.4f}")
        print(f"Precision  : {val_results.box.mp:.4f}")
        print(f"Recall     : {val_results.box.mr:.4f}")
    else:
        print(f"WARNING: Best weights not found at {best_path}")

    print("\n✅ All done!")
    print(f"Model: {best_path}")


if __name__ == '__main__':
    main()
