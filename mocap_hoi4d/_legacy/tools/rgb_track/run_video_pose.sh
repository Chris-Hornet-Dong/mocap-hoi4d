#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# _legacy/tools/rgb_track → _legacy/tools → _legacy → mocap_hoi4d → project root
MOCAP_HOI4D_DIR_DEFAULT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PROJECT_ROOT_DEFAULT="$(cd "${MOCAP_HOI4D_DIR_DEFAULT}/.." && pwd)"
RGBTRACK_DIR_DEFAULT="${PROJECT_ROOT_DEFAULT}/RGBTrack"

IMAGE_NAME="foundationpose"
MOCAP_HOI4D_DIR="${MOCAP_HOI4D_DIR_DEFAULT}"
PROJECT_ROOT="${PROJECT_ROOT_DEFAULT}"
RGBTRACK_DIR="${RGBTRACK_DIR_DEFAULT}"

MESH_FILE=""
DEPTH_DIR=""
MASK_DIR=""
FRAMES_DIR=""
VIDEO_PATH=""
OUTPUT_DIR=""
OBJECT_ID="1"
SCENE_NAME="scene_from_video"
EST_REFINE_ITER="5"
TRACK_REFINE_ITER="2"
DEBUG_LEVEL="0"
VIS_MODE="bbox"
VIS_FPS="30"

usage() {
  cat <<'EOF'
Usage:
  bash mocap_hoi4d/tools/rgb_track/run_video_pose.sh \
    --mesh-file /abs/path/to/object_mesh.obj \
    --depth-dir /abs/path/to/depth_npz \
    --mask-dir /abs/path/to/object_masks \
    --frames-dir /abs/path/to/rgb_frames \
    --output-dir /abs/path/to/output

Required:
  --mesh-file          Object mesh path (.obj/.ply/...)
  --depth-dir          Directory containing frame_*.npz from get_video_depths.py
  --mask-dir           Directory containing frame_XXXXX_obj_YYYY.png masks
  --output-dir         Output directory

One of these is required for RGB input:
  --frames-dir         Directory with RGB frames (00000.jpg / frame_00000.jpg / png)
  --video-path         Video file path (used if --frames-dir is not given)

Optional:
  --object-id          Object id in mask names (default: 1)
  --scene-name         Name under output-dir for generated scene (default: scene_from_video)
  --est-refine-iter    RGBTrack registration refine iters (default: 5)
  --track-refine-iter  RGBTrack tracking refine iters (default: 2)
  --debug              RGBTrack debug level (default: 0; headless-safe)
  --vis-mode           Visualization mode: bbox (fast) or rendered (slower) (default: bbox)
  --vis-fps            FPS for exported overlay mp4 (default: 30)
  --image-name         Docker image name (default: foundationpose)
  --mocap-hoi4d-dir    Path to mocap_hoi4d directory
  --rgbtrack-dir       Path to cloned RGBTrack directory
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mesh-file)
      MESH_FILE="$2"; shift 2 ;;
    --depth-dir)
      DEPTH_DIR="$2"; shift 2 ;;
    --mask-dir)
      MASK_DIR="$2"; shift 2 ;;
    --frames-dir)
      FRAMES_DIR="$2"; shift 2 ;;
    --video-path)
      VIDEO_PATH="$2"; shift 2 ;;
    --output-dir)
      OUTPUT_DIR="$2"; shift 2 ;;
    --object-id)
      OBJECT_ID="$2"; shift 2 ;;
    --scene-name)
      SCENE_NAME="$2"; shift 2 ;;
    --est-refine-iter)
      EST_REFINE_ITER="$2"; shift 2 ;;
    --track-refine-iter)
      TRACK_REFINE_ITER="$2"; shift 2 ;;
    --debug)
      DEBUG_LEVEL="$2"; shift 2 ;;
    --vis-mode)
      VIS_MODE="$2"; shift 2 ;;
    --vis-fps)
      VIS_FPS="$2"; shift 2 ;;
    --image-name)
      IMAGE_NAME="$2"; shift 2 ;;
    --mocap-hoi4d-dir)
      MOCAP_HOI4D_DIR="$2"; shift 2 ;;
    --rgbtrack-dir)
      RGBTRACK_DIR="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1 ;;
  esac
done

if [[ -z "$MESH_FILE" || -z "$DEPTH_DIR" || -z "$MASK_DIR" || -z "$OUTPUT_DIR" ]]; then
  echo "Error: --mesh-file, --depth-dir, --mask-dir, --output-dir are required." >&2
  usage
  exit 1
fi

if [[ -z "$FRAMES_DIR" && -z "$VIDEO_PATH" ]]; then
  echo "Error: provide either --frames-dir or --video-path for RGB images." >&2
  usage
  exit 1
fi

resolve_path() {
  local p="$1"
  if [[ "$p" == ~* ]]; then
    p="$HOME${p:1}"
  fi
  realpath -m "$p"
}

MESH_FILE="$(resolve_path "$MESH_FILE")"
DEPTH_DIR="$(resolve_path "$DEPTH_DIR")"
MASK_DIR="$(resolve_path "$MASK_DIR")"
OUTPUT_DIR="$(resolve_path "$OUTPUT_DIR")"
MOCAP_HOI4D_DIR="$(resolve_path "$MOCAP_HOI4D_DIR")"
PROJECT_ROOT="$(resolve_path "$PROJECT_ROOT")"
RGBTRACK_DIR="$(resolve_path "$RGBTRACK_DIR")"
if [[ -n "$FRAMES_DIR" ]]; then
  FRAMES_DIR="$(resolve_path "$FRAMES_DIR")"
fi
if [[ -n "$VIDEO_PATH" ]]; then
  VIDEO_PATH="$(resolve_path "$VIDEO_PATH")"
fi

[[ -f "$MESH_FILE" ]] || { echo "mesh file not found: $MESH_FILE" >&2; exit 1; }
[[ -d "$DEPTH_DIR" ]] || { echo "depth dir not found: $DEPTH_DIR" >&2; exit 1; }
[[ -d "$MASK_DIR" ]] || { echo "mask dir not found: $MASK_DIR" >&2; exit 1; }
[[ -d "$MOCAP_HOI4D_DIR" ]] || { echo "mocap_hoi4d dir not found: $MOCAP_HOI4D_DIR" >&2; exit 1; }
[[ -d "$RGBTRACK_DIR" ]] || { echo "RGBTrack dir not found: $RGBTRACK_DIR" >&2; exit 1; }
if [[ -n "$FRAMES_DIR" && ! -d "$FRAMES_DIR" ]]; then
  echo "frames dir not found: $FRAMES_DIR" >&2
  exit 1
fi
if [[ -n "$VIDEO_PATH" && ! -f "$VIDEO_PATH" ]]; then
  echo "video path not found: $VIDEO_PATH" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"

RGBTRACK_SCRIPT=""
if [[ -f "$RGBTRACK_DIR/run_demo_unknown_scale.py" ]]; then
  RGBTRACK_SCRIPT="$RGBTRACK_DIR/run_demo_unknown_scale.py"
elif [[ -f "$RGBTRACK_DIR/run_demo_unkown_scale.py" ]]; then
  RGBTRACK_SCRIPT="$RGBTRACK_DIR/run_demo_unkown_scale.py"
else
  echo "RGBTrack demo script not found under: $RGBTRACK_DIR (expect run_demo_unknown_scale.py or run_demo_unkown_scale.py)" >&2
  exit 1
fi

echo "[run_video_pose_rgbtrack] Preparing scene and running docker image: $IMAGE_NAME"

DOCKER_MOUNTS=(
  -v "$PROJECT_ROOT:$PROJECT_ROOT"
  -v "$RGBTRACK_DIR:$RGBTRACK_DIR"
  -v "$MOCAP_HOI4D_DIR:$MOCAP_HOI4D_DIR"
  -v /tmp:/tmp
)
if [[ -d /home ]]; then
  DOCKER_MOUNTS+=( -v /home:/home )
fi
if [[ -d /mnt ]]; then
  DOCKER_MOUNTS+=( -v /mnt:/mnt )
fi

docker run --rm \
  --gpus all \
  --env NVIDIA_DISABLE_REQUIRE=1 \
  --env HOME=/tmp \
  --env TORCH_EXTENSIONS_DIR=/tmp/torch_extensions \
  --env MPLCONFIGDIR=/tmp/matplotlib \
  --user "$(id -u):$(id -g)" \
  --network=host \
  "${DOCKER_MOUNTS[@]}" \
  -w "$RGBTRACK_DIR" \
  "$IMAGE_NAME" \
  bash -lc "
set -euo pipefail

if [ ! -f '$OUTPUT_DIR/$SCENE_NAME/done' ]; then
    echo '[run_video_pose_rgbtrack] Preparing RGBTrack input scene'

    python '$MOCAP_HOI4D_DIR/_legacy/tools/foundationpose/prepare_video_pose_scene.py' \
    --mesh-file '$MESH_FILE' \
    --depth-dir '$DEPTH_DIR' \
    --mask-dir '$MASK_DIR' \
    --output-dir '$OUTPUT_DIR' \
    --scene-name '$SCENE_NAME' \
    --object-id '$OBJECT_ID' \
    --frames-dir '$FRAMES_DIR' \
    --video-path '$VIDEO_PATH'

    if [[ ! -d '$OUTPUT_DIR/$SCENE_NAME/rgb' ]]; then
        echo '[run_video_pose_rgbtrack] scene rgb dir not found: $OUTPUT_DIR/$SCENE_NAME/rgb' >&2
        exit 1
    fi

    touch '$OUTPUT_DIR/$SCENE_NAME/done'
else
    echo '[run_video_pose_rgbtrack] scene already prepared'
fi

# export http_proxy=http://127.0.0.1:7890; export htts_proxy=http://127.0.0.1:7890
# unset http_proxy
# unset https_proxy
# pip install filterpy
# pip install git+https://github.com/thodan/bop_toolkit.git
# cd bop_toolkit && pip install .

echo '[run_video_pose_rgbtrack] Checking RGBTrack Python imports'
python - <<'PY'
import importlib.util
import sys
import traceback

script_path = r'$RGBTRACK_SCRIPT'
spec = importlib.util.spec_from_file_location('rgbtrack_demo_unknown_scale', script_path)
module = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(module)
except Exception as e:
    print(f'[run_video_pose_rgbtrack] Import check failed for {script_path}: {e}', file=sys.stderr)
    traceback.print_exc()
    sys.exit(2)
print('[run_video_pose_rgbtrack] Import check passed')
PY

echo '[run_video_pose_rgbtrack] Running RGBTrack script: $RGBTRACK_SCRIPT'
python '$RGBTRACK_SCRIPT' \
  --mesh_file '$MESH_FILE' \
  --test_scene_dir '$OUTPUT_DIR/$SCENE_NAME' \
  --est_refine_iter '$EST_REFINE_ITER' \
  --track_refine_iter '$TRACK_REFINE_ITER' \
  --debug '$DEBUG_LEVEL' \
  --debug_dir '$OUTPUT_DIR/debug'

exit;

POSE_DIR='$OUTPUT_DIR/debug/ob_in_cam'
if [[ ! -d "\$POSE_DIR" ]]; then
  echo 'RGBTrack pose directory not found: '\$POSE_DIR >&2
  exit 1
fi
if ! find "\$POSE_DIR" -maxdepth 1 -type f -name '*.txt' | grep -q .; then
  echo 'RGBTrack did not produce pose txt files under: '\$POSE_DIR >&2
  exit 1
fi

python '$MOCAP_HOI4D_DIR/_legacy/tools/foundationpose/export_posed_meshes.py' \
  --mesh-file '$MESH_FILE' \
  --pose-dir "\$POSE_DIR" \
  --output-dir '$OUTPUT_DIR/posed_meshes_flipped' \
  --flip-yz

python '$MOCAP_HOI4D_DIR/_legacy/tools/foundationpose/render_pose_track_vis.py' \
  --mesh-file '$MESH_FILE' \
  --scene-dir '$OUTPUT_DIR/$SCENE_NAME' \
  --pose-dir "\$POSE_DIR" \
  --output-dir '$OUTPUT_DIR/debug/track_vis' \
  --vis-mode '$VIS_MODE' \
  --fps '$VIS_FPS'
"

POSE_DIR="$OUTPUT_DIR/debug/ob_in_cam"

if command -v ffmpeg >/dev/null 2>&1; then
  ffmpeg -y \
    -framerate "$VIS_FPS" \
    -pattern_type glob -i "$OUTPUT_DIR/debug/track_vis/*.png" \
    -c:v libx264 -pix_fmt yuv420p \
    "$OUTPUT_DIR/debug/track_vis.mp4"
else
  echo '[run_video_pose_rgbtrack] WARNING: ffmpeg not found on host, skipping mp4 export.'
fi

echo "[run_video_pose_rgbtrack] Done. Poses are in: $POSE_DIR"
echo "[run_video_pose_rgbtrack] Done. Posed meshes are in: $OUTPUT_DIR/posed_meshes_flipped"
