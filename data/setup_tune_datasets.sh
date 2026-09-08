#!/bin/bash
# Prerequisites:
#   - git-lfs installed (for HuggingFace downloads)
#   - wget or curl
#   - unzip
#   - ~25GB free disk space
#
# Downloads the finetune-stage datasets (gRefCOCO, COCO train2014 images,
# Ref-YouTube-VOS) onto shared GPFS scratch, not into the repo checkout -- same
# convention as LAION_LOCAL_DIR / SEG_LOCAL_DIR. Override any of GREFCOCO_LOCAL_DIR
# / COCO_IMAGE_LOCAL_DIR / REFYTVOS_LOCAL_DIR before running this script if you
# want a different location; Finetune.py reads the exact same env vars, so set
# them the same way in both places (or leave both on the defaults below).
#
# Usage:
#   ./setup_tune_datasets.sh
# ============================================================

set -e  # Exit on error

export http_proxy=http://proxy:8888
export https_proxy=$http_proxy

PROJECT_DIR="$(pwd)"
GREFCOCO_DIR="${GREFCOCO_LOCAL_DIR:-/gpfs/u/home/ZSIS/ZSISsrtk/scratch/grefcoco}"
COCO_IMAGE_DIR="${COCO_IMAGE_LOCAL_DIR:-/gpfs/u/home/ZSIS/ZSISsrtk/scratch/coco_images/train2014}"
REFYTVOS_DIR="${REFYTVOS_LOCAL_DIR:-/gpfs/u/home/ZSIS/ZSISsrtk/scratch/ref-youtube-vos}"
COCO_IMAGE_PARENT_DIR="$(dirname "$COCO_IMAGE_DIR")"

mkdir -p "$GREFCOCO_DIR" "$COCO_IMAGE_PARENT_DIR" "$REFYTVOS_DIR"

echo "Project directory:    $PROJECT_DIR"
echo "gRefCOCO directory:   $GREFCOCO_DIR"
echo "COCO images directory: $COCO_IMAGE_DIR"
echo "Ref-YouTube-VOS directory: $REFYTVOS_DIR"
echo ""

# ---- Directory structure ----

echo "  Directory tree:"
echo "  \$PROJECT_DIR/data/          <-- repo checkout, unchanged"
echo "  ├── __init__.py"
echo "  ├── referring.py              <-- your dataset file"
echo "  └── Helpers/"
echo "      ├── __init__.py"
echo "      └── grefer.py             <-- gRefCOCO helper"
echo ""
echo "  \$GREFCOCO_DIR/               (shared scratch, not the repo)"
echo "  ├── grefs(unc).json           <-- from HuggingFace"
echo "  └── instances.json            <-- from HuggingFace"
echo ""
echo "  \$COCO_IMAGE_DIR/             (shared scratch, not the repo)"
echo "  └── COCO_train2014_000000XXXXXX.jpg ..."
echo ""
echo "  \$REFYTVOS_DIR/               (shared scratch, not the repo)"
echo "  ├── train/"
echo "  │   ├── JPEGImages/<video_id>/XXXXX.jpg ..."
echo "  │   └── Annotations/<video_id>/XXXXX.png ..."
echo "  └── meta_expressions/train/meta_expressions.json"
echo ""

# ---- Download gRefCOCO ----
echo "[1/4] Downloading gRefCOCO from HuggingFace..."
echo "  This requires git-lfs. Install with: sudo apt install git-lfs && git lfs install"
echo ""

if [ ! -f "$GREFCOCO_DIR/grefs(unc).json" ] || [ ! -f "$GREFCOCO_DIR/instances.json" ]; then
    # Method 1: Direct download via wget (simpler, no git-lfs needed)
    echo "  Downloading grefs(unc).json (~59 MB)..."
    wget -q --show-progress -O "$GREFCOCO_DIR/grefs(unc).json" \
        "https://huggingface.co/datasets/FudanCVL/gRefCOCO/resolve/main/grefs(unc).json" \
        2>&1 || echo "  WARNING: wget failed. See manual instructions below."

    echo "  Downloading instances.json (~120 MB)..."
    wget -q --show-progress -O "$GREFCOCO_DIR/instances.json" \
        "https://huggingface.co/datasets/FudanCVL/gRefCOCO/resolve/main/instances.json" \
        2>&1 || echo "  WARNING: wget failed. See manual instructions below."
else
    echo "  gRefCOCO files already exist, skipping download."
fi

echo ""

# ---- Download COCO train2014 images ----
echo "[2/4] Downloading COCO train2014 images..."
echo "  This is ~13 GB and will take a while."
echo ""

if [ ! -d "$COCO_IMAGE_DIR" ] || [ -z "$(ls -A "$COCO_IMAGE_DIR" 2>/dev/null)" ]; then
    echo "  Downloading train2014.zip from COCO..."
    wget -q --show-progress -O "$COCO_IMAGE_PARENT_DIR/train2014.zip" \
        "http://images.cocodataset.org/zips/train2014.zip" \
        2>&1 || echo "  WARNING: wget failed. See manual instructions below."

    if [ -f "$COCO_IMAGE_PARENT_DIR/train2014.zip" ]; then
        echo "  Extracting train2014.zip..."
        unzip -q "$COCO_IMAGE_PARENT_DIR/train2014.zip" -d "$COCO_IMAGE_PARENT_DIR/"
        rm "$COCO_IMAGE_PARENT_DIR/train2014.zip"
        echo "  Extracted $(ls "$COCO_IMAGE_DIR/" | wc -l) images."
    fi
else
    echo "  COCO train2014 images already exist, skipping download."
fi

echo ""

# ---- Set up Ref-YouTube-VOS ----
echo "[3/4] Setting up Ref-YouTube-VOS..."
echo ""
echo "  Ref-YouTube-VOS must be downloaded manually from the competition page:"
echo "    https://competitions.codalab.org/competitions/29139"
echo ""
echo "  You need to register and download the training set zip file."
echo ""
echo "  After downloading, extract it so the structure looks like:"
echo "    \$REFYTVOS_DIR/"
echo "    ├── train/"
echo "    │   ├── JPEGImages/<video_id>/*.jpg"
echo "    │   └── Annotations/<video_id>/*.png"
echo "    └── meta_expressions/"
echo "        └── train/"
echo "            └── meta_expressions.json"
echo ""

# If the user has already downloaded a zip, try to find and extract it
REFYTVOS_ZIP=$(find "$REFYTVOS_DIR" "$PROJECT_DIR" -maxdepth 2 -name "train.zip" -o -name "*rvos*.zip" 2>/dev/null | head -1)
if [ -n "$REFYTVOS_ZIP" ]; then
    echo "  Found zip file: $REFYTVOS_ZIP"
    echo "  Extracting to $REFYTVOS_DIR/..."
    unzip -q -o "$REFYTVOS_ZIP" -d "$REFYTVOS_DIR/"
    echo "  Done."
elif [ -d "$REFYTVOS_DIR/train/JPEGImages" ]; then
    echo "  Ref-YouTube-VOS data already exists."
else
    echo "  No zip file found. Please download and extract manually."
    echo "  Then re-run this script or just ensure the directory structure matches above."
fi

echo ""

# ---- Verify setup ----
echo "[4/4] Verifying dataset setup..."
echo ""

ERRORS=0

# Check gRefCOCO
if [ -f "$GREFCOCO_DIR/grefs(unc).json" ]; then
    echo "  [OK] grefs(unc).json found ($(du -h "$GREFCOCO_DIR/grefs(unc).json" | cut -f1))"
else
    echo "  [MISSING] grefs(unc).json"
    ERRORS=$((ERRORS + 1))
fi

if [ -f "$GREFCOCO_DIR/instances.json" ]; then
    echo "  [OK] instances.json found ($(du -h "$GREFCOCO_DIR/instances.json" | cut -f1))"
else
    echo "  [MISSING] instances.json"
    ERRORS=$((ERRORS + 1))
fi

# Check COCO images
if [ -d "$COCO_IMAGE_DIR" ]; then
    IMG_COUNT=$(ls "$COCO_IMAGE_DIR/" 2>/dev/null | wc -l)
    if [ "$IMG_COUNT" -gt 80000 ]; then
        echo "  [OK] COCO train2014: $IMG_COUNT images (expected ~82,783)"
    else
        echo "  [WARN] COCO train2014: only $IMG_COUNT images (expected ~82,783)"
    fi
else
    echo "  [MISSING] COCO train2014 images directory"
    ERRORS=$((ERRORS + 1))
fi

# Check Ref-YouTube-VOS
if [ -d "$REFYTVOS_DIR/train/JPEGImages" ]; then
    VID_COUNT=$(ls "$REFYTVOS_DIR/train/JPEGImages/" 2>/dev/null | wc -l)
    echo "  [OK] Ref-YouTube-VOS JPEGImages: $VID_COUNT videos"
else
    echo "  [MISSING] Ref-YouTube-VOS train/JPEGImages"
    ERRORS=$((ERRORS + 1))
fi

if [ -d "$REFYTVOS_DIR/train/Annotations" ]; then
    echo "  [OK] Ref-YouTube-VOS Annotations directory found"
else
    echo "  [MISSING] Ref-YouTube-VOS train/Annotations"
    ERRORS=$((ERRORS + 1))
fi

META_FILE="$REFYTVOS_DIR/meta_expressions/train/meta_expressions.json"
if [ -f "$META_FILE" ]; then
    echo "  [OK] meta_expressions.json found ($(du -h "$META_FILE" | cut -f1))"
else
    echo "  [MISSING] meta_expressions.json"
    echo "           Expected at: $META_FILE"
    ERRORS=$((ERRORS + 1))
fi

# Check Python package files (these stay in the repo checkout, not scratch)
if [ -f "$PROJECT_DIR/data/__init__.py" ] && [ -f "$PROJECT_DIR/data/Helpers/__init__.py" ]; then
    echo "  [OK] Python __init__.py files present"
else
    echo "  [MISSING] __init__.py files"
    ERRORS=$((ERRORS + 1))
fi

echo ""
if [ $ERRORS -eq 0 ]; then
    echo "============================================"
    echo "  All datasets ready!"
    echo "============================================"
else
    echo "============================================"
    echo "  Setup incomplete: $ERRORS issue(s) found."
    echo "  Fix the issues above and re-run."
    echo "============================================"
fi
