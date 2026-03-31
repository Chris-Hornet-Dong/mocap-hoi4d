#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# coarse_align/backends/depth_align/foundationpose → depth_align → backends → coarse_align → mocap_hoi4d → project root
MOCAP_HOI4D_DIR_DEFAULT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
PROJECT_ROOT_DEFAULT="$(cd "${MOCAP_HOI4D_DIR_DEFAULT}/.." && pwd)"
FOUNDATIONPOSE_DIR_DEFAULT="${PROJECT_ROOT_DEFAULT}/external/FoundationPose"

IMAGE_NAME="foundationpose"
MOCAP_HOI4D_DIR="${MOCAP_HOI4D_DIR_DEFAULT}"
PROJECT_ROOT="${PROJECT_ROOT_DEFAULT}"
FOUNDATIONPOSE_DIR="${FOUNDATIONPOSE_DIR_DEFAULT}"
FOUNDATIONPOSE_PYTHON=""
HOST_PYTHON="python"

MESH_FILE=""
DEPTH_DIR=""
MASK_DIR=""
FRAMES_DIR=""
VIDEO_PATH=""
OUTPUT_DIR=""
OBJECT_ID="1"
EST_REFINE_ITER="10"
TRACK_REFINE_ITER="5"
DEBUG_LEVEL="0"
SCENE_NAME="scene_from_video"
VIS_FPS="30"
SMOOTH_POSES="0"
SMOOTH_METHOD="centered"
SMOOTH_WINDOW_SIZE="7"
SMOOTH_ALPHA_TRANS="0.8"
SMOOTH_ALPHA_ROT="0.85"
AUTO_SCALE_SEARCH="1"
SCALE_MIN="0.90"
SCALE_MAX="1.10"
SCALE_STEPS="9"

usage() {
  cat <<'EOF'
Usage:
  bash mocap_hoi4d/tools/foundationpose/run_video_pose.sh \
    --mesh-file /abs/path/to/object_mesh.obj \
    --depth-dir /abs/path/to/depth_npz \
    --mask-dir /abs/path/to/object_masks \
    --frames-dir /abs/path/to/rgb_frames \
    --output-dir /abs/path/to/output

Required:
  --mesh-file           Object mesh path (.obj/.ply/...)
  --depth-dir           Directory containing frame_*.npz from get_video_depths.py
  --mask-dir            Directory containing frame_XXXXX_obj_YYYY.png masks
  --output-dir          Output directory

One of these is required for RGB input:
  --frames-dir          Directory with RGB frames (00000.jpg / frame_00000.jpg / png)
  --video-path          Video file path (used if --frames-dir is not given)

Optional:
  --object-id           Object id in mask names (default: 1)
  --image-name          Docker image name (default: foundationpose)
  --mocap-hoi4d-dir     Path to mocap_hoi4d directory
  --foundationpose-dir  Path to cloned FoundationPose directory
  --foundationpose-python
                        Python executable from a dedicated FoundationPose env.
                        If set, run locally instead of via Docker.
  --host-python         Python executable for mocap_hoi4d helper scripts
                        on the host (default: python)
  --scene-name          Name under output-dir for generated scene (default: scene_from_video)
  --est-refine-iter     FoundationPose registration refine iters (default: 5)
  --track-refine-iter   FoundationPose tracking refine iters (default: 2)
  --debug               FoundationPose debug level (default: 0; headless-safe)
  --vis-fps             FPS for exported overlay mp4 (default: 30)
  --smooth-poses        Enable post-process pose smoothing before visualization
  --smooth-method       Smoothing method: centered (no-lag) or ema (default: centered)
  --smooth-window-size  Odd window size for centered smoothing (default: 7)
  --smooth-alpha-trans  Translation EMA alpha in [0,1], higher is smoother (default: 0.8)
  --smooth-alpha-rot    Rotation EMA alpha in [0,1], higher is smoother (default: 0.85)
  --no-auto-scale-search Disable first-frame mesh auto scale tuning
  --scale-min           Min scale for auto tuning (default: 0.90)
  --scale-max           Max scale for auto tuning (default: 1.10)
  --scale-steps         Number of scale candidates (default: 9)

Outputs:
  - Per-frame pose txt (OpenCV): <output-dir>/debug/ob_in_cam
  - Per-frame pose txt (OpenGL): <output-dir>/debug/ob_in_cam_gl (or ob_in_cam_gl_smoothed)
  - Auto-scale report:           <output-dir>/debug/mesh_autoscaled.json (if auto-scale enabled)
  - Per-frame posed meshes:      <output-dir>/posed_meshes/*.ply (OpenGL convention)

Example:
  bash mocap_hoi4d/tools/foundationpose/run_video_pose.sh \
    --mesh-file /home/me/outputs/obj/mesh.ply \
    --depth-dir /home/me/outputs/video/depth \
    --mask-dir /home/me/outputs/video/masks/object \
    --foundationpose-python /home/me/miniconda3/envs/foundationpose/bin/python \
    --frames-dir /home/me/outputs/video/masks/frames \
    --output-dir /home/me/outputs/video/foundationpose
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
    --image-name)
      IMAGE_NAME="$2"; shift 2 ;;
    --mocap-hoi4d-dir)
      MOCAP_HOI4D_DIR="$2"; shift 2 ;;
    --foundationpose-dir)
      FOUNDATIONPOSE_DIR="$2"; shift 2 ;;
    --foundationpose-python)
      FOUNDATIONPOSE_PYTHON="$2"; shift 2 ;;
    --host-python)
      HOST_PYTHON="$2"; shift 2 ;;
    --scene-name)
      SCENE_NAME="$2"; shift 2 ;;
    --est-refine-iter)
      EST_REFINE_ITER="$2"; shift 2 ;;
    --track-refine-iter)
      TRACK_REFINE_ITER="$2"; shift 2 ;;
    --debug)
      DEBUG_LEVEL="$2"; shift 2 ;;
    --vis-fps)
      VIS_FPS="$2"; shift 2 ;;
    --smooth-poses)
      SMOOTH_POSES="1"; shift 1 ;;
    --smooth-method)
      SMOOTH_METHOD="$2"; shift 2 ;;
    --smooth-window-size)
      SMOOTH_WINDOW_SIZE="$2"; shift 2 ;;
    --smooth-alpha-trans)
      SMOOTH_ALPHA_TRANS="$2"; shift 2 ;;
    --smooth-alpha-rot)
      SMOOTH_ALPHA_ROT="$2"; shift 2 ;;
    --no-auto-scale-search)
      AUTO_SCALE_SEARCH="0"; shift 1 ;;
    --scale-min)
      SCALE_MIN="$2"; shift 2 ;;
    --scale-max)
      SCALE_MAX="$2"; shift 2 ;;
    --scale-steps)
      SCALE_STEPS="$2"; shift 2 ;;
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
FOUNDATIONPOSE_DIR="$(resolve_path "$FOUNDATIONPOSE_DIR")"
PROJECT_ROOT="$(resolve_path "$PROJECT_ROOT")"
if [[ -n "$FRAMES_DIR" ]]; then
  FRAMES_DIR="$(resolve_path "$FRAMES_DIR")"
fi
if [[ -n "$VIDEO_PATH" ]]; then
  VIDEO_PATH="$(resolve_path "$VIDEO_PATH")"
fi
if [[ -n "$FOUNDATIONPOSE_PYTHON" ]]; then
  FOUNDATIONPOSE_PYTHON="$(resolve_path "$FOUNDATIONPOSE_PYTHON")"
fi
if [[ -n "$HOST_PYTHON" && "$HOST_PYTHON" == /* ]]; then
  HOST_PYTHON="$(resolve_path "$HOST_PYTHON")"
fi

[[ -f "$MESH_FILE" ]] || { echo "mesh file not found: $MESH_FILE" >&2; exit 1; }
[[ -d "$DEPTH_DIR" ]] || { echo "depth dir not found: $DEPTH_DIR" >&2; exit 1; }
[[ -d "$MASK_DIR" ]] || { echo "mask dir not found: $MASK_DIR" >&2; exit 1; }
[[ -d "$MOCAP_HOI4D_DIR" ]] || { echo "mocap_hoi4d dir not found: $MOCAP_HOI4D_DIR" >&2; exit 1; }
[[ -d "$FOUNDATIONPOSE_DIR" ]] || { echo "FoundationPose dir not found: $FOUNDATIONPOSE_DIR" >&2; exit 1; }
[[ -f "$FOUNDATIONPOSE_DIR/run_demo.py" ]] || { echo "run_demo.py not found under: $FOUNDATIONPOSE_DIR" >&2; exit 1; }
if [[ -n "$FOUNDATIONPOSE_PYTHON" && ! -f "$FOUNDATIONPOSE_PYTHON" ]]; then
  echo "foundationpose python not found: $FOUNDATIONPOSE_PYTHON" >&2
  exit 1
fi
if [[ -n "$HOST_PYTHON" && "$HOST_PYTHON" == /* && ! -f "$HOST_PYTHON" ]]; then
  echo "host python not found: $HOST_PYTHON" >&2
  exit 1
fi
if [[ -n "$FRAMES_DIR" && ! -d "$FRAMES_DIR" ]]; then
  echo "frames dir not found: $FRAMES_DIR" >&2
  exit 1
fi
if [[ -n "$VIDEO_PATH" && ! -f "$VIDEO_PATH" ]]; then
  echo "video path not found: $VIDEO_PATH" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"

FP_ENV_DIR=""
FP_TORCH_LIB_DIR=""
FP_CUDA_HOME=""

if [[ -n "$FOUNDATIONPOSE_PYTHON" ]]; then
  FP_ENV_DIR="$(cd "$(dirname "$FOUNDATIONPOSE_PYTHON")/.." && pwd)"
  for d in "$FP_ENV_DIR"/lib/python*/site-packages/torch/lib; do
    if [[ -d "$d" ]]; then
      FP_TORCH_LIB_DIR="$d"
      break
    fi
  done
  if [[ -z "$FP_TORCH_LIB_DIR" ]]; then
    echo "torch/lib not found under FoundationPose env: $FP_ENV_DIR" >&2
    exit 1
  fi

  if [[ -n "${CUDA_HOME:-}" && -d "${CUDA_HOME:-}" ]]; then
    FP_CUDA_HOME="${CUDA_HOME}"
  elif [[ -d /usr/local/cuda-11.8 ]]; then
    FP_CUDA_HOME="/usr/local/cuda-11.8"
  elif [[ -d /usr/local/cuda ]]; then
    FP_CUDA_HOME="/usr/local/cuda"
  fi
fi

run_foundationpose_python() {
  local path_value="$PATH"
  local ld_value="$FP_ENV_DIR/lib:$FP_TORCH_LIB_DIR:${LD_LIBRARY_PATH:-}"
  local env_args=(
    "PATH=$path_value"
    "LD_LIBRARY_PATH=$ld_value"
    "MPLCONFIGDIR=/tmp/matplotlib"
    "TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.9}"
  )

  if [[ -n "$FP_CUDA_HOME" ]]; then
    path_value="$FP_CUDA_HOME/bin:$path_value"
    ld_value="$FP_CUDA_HOME/lib64:$ld_value"
    env_args=(
      "PATH=$path_value"
      "LD_LIBRARY_PATH=$ld_value"
      "MPLCONFIGDIR=/tmp/matplotlib"
      "TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.9}"
      "CUDA_HOME=$FP_CUDA_HOME"
    )
  fi

  env "${env_args[@]}" "$FOUNDATIONPOSE_PYTHON" "$@"
}

echo "[run_video_pose] Preparing FoundationPose input scene"

if [[ ! -f "$OUTPUT_DIR/$SCENE_NAME/done" ]]; then
  echo "Prepare scene"
  "$HOST_PYTHON" "$MOCAP_HOI4D_DIR/coarse_align/backends/depth_align/foundationpose/prepare_video_pose_scene.py" \
    --mesh-file "$MESH_FILE" \
    --depth-dir "$DEPTH_DIR" \
    --mask-dir "$MASK_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --scene-name "$SCENE_NAME" \
    --object-id "$OBJECT_ID" \
    --frames-dir "$FRAMES_DIR" \
    --video-path "$VIDEO_PATH"
  touch "$OUTPUT_DIR/$SCENE_NAME/done"
else
  echo "Scene already prepared."
fi

if [[ -n "$FOUNDATIONPOSE_PYTHON" ]]; then
  echo "[run_video_pose] Running FoundationPose via local python: $FOUNDATIONPOSE_PYTHON"

  MESH_FILE_FOR_FP="$MESH_FILE"
  if [[ "$AUTO_SCALE_SEARCH" == "1" ]]; then
    run_foundationpose_python \
      "$MOCAP_HOI4D_DIR/coarse_align/backends/depth_align/foundationpose/auto_tune_mesh_scale.py" \
      --mesh-file "$MESH_FILE" \
      --scene-dir "$OUTPUT_DIR/$SCENE_NAME" \
      --output-mesh "$OUTPUT_DIR/mesh_autoscaled.ply" \
      --output-json "$OUTPUT_DIR/mesh_autoscaled.json" \
      --est-refine-iter "$EST_REFINE_ITER" \
      --scale-min "$SCALE_MIN" \
      --scale-max "$SCALE_MAX" \
      --scale-steps "$SCALE_STEPS"
    MESH_FILE_FOR_FP="$OUTPUT_DIR/mesh_autoscaled.ply"
  fi

  (
    cd "$FOUNDATIONPOSE_DIR"
    run_foundationpose_python \
      run_demo.py \
      --mesh_file "$MESH_FILE_FOR_FP" \
      --test_scene_dir "$OUTPUT_DIR/$SCENE_NAME" \
      --est_refine_iter "$EST_REFINE_ITER" \
      --track_refine_iter "$TRACK_REFINE_ITER" \
      --debug "$DEBUG_LEVEL" \
      --debug_dir "$OUTPUT_DIR/debug"
  )

  "$HOST_PYTHON" "$MOCAP_HOI4D_DIR/coarse_align/backends/depth_align/foundationpose/convert_poses_opencv_to_opengl.py" \
    --input-dir "$OUTPUT_DIR/debug/ob_in_cam" \
    --output-dir "$OUTPUT_DIR/debug/ob_in_cam_gl"

  POSE_DIR_FOR_VIS="$OUTPUT_DIR/debug/ob_in_cam_gl"
  if [[ "$SMOOTH_POSES" == "1" ]]; then
    "$HOST_PYTHON" "$MOCAP_HOI4D_DIR/coarse_align/backends/depth_align/foundationpose/smooth_pose_sequence.py" \
      --input-dir "$OUTPUT_DIR/debug/ob_in_cam_gl" \
      --output-dir "$OUTPUT_DIR/debug/ob_in_cam_gl_smoothed" \
      --method "$SMOOTH_METHOD" \
      --window-size "$SMOOTH_WINDOW_SIZE" \
      --alpha-trans "$SMOOTH_ALPHA_TRANS" \
      --alpha-rot "$SMOOTH_ALPHA_ROT"
    POSE_DIR_FOR_VIS="$OUTPUT_DIR/debug/ob_in_cam_gl_smoothed"
  fi

  "$HOST_PYTHON" "$MOCAP_HOI4D_DIR/coarse_align/backends/depth_align/foundationpose/export_posed_meshes.py" \
    --mesh-file "$MESH_FILE_FOR_FP" \
    --pose-dir "$POSE_DIR_FOR_VIS" \
    --output-dir "$OUTPUT_DIR/posed_meshes"

  echo "[run_video_pose] Done. Poses (OpenCV): $OUTPUT_DIR/debug/ob_in_cam"
  echo "[run_video_pose] Done. Poses (OpenGL): $POSE_DIR_FOR_VIS"
  echo "[run_video_pose] Done. Posed meshes: $OUTPUT_DIR/posed_meshes"
  echo "[run_video_pose] Mesh used for pose: $MESH_FILE_FOR_FP"
else
  echo "[run_video_pose] Running docker image: $IMAGE_NAME"

DOCKER_MOUNTS=(
  -v "$PROJECT_ROOT:$PROJECT_ROOT"
  -v "$FOUNDATIONPOSE_DIR:$FOUNDATIONPOSE_DIR"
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
  -w "$FOUNDATIONPOSE_DIR" \
  "$IMAGE_NAME" \
  bash -lc "
set -euo pipefail

if [ ! -f '$OUTPUT_DIR/$SCENE_NAME/done' ]; then
echo 'Prepare scene'
python '$MOCAP_HOI4D_DIR/coarse_align/backends/depth_align/foundationpose/prepare_video_pose_scene.py' \
  --mesh-file '$MESH_FILE' \
  --depth-dir '$DEPTH_DIR' \
  --mask-dir '$MASK_DIR' \
  --output-dir '$OUTPUT_DIR' \
  --scene-name '$SCENE_NAME' \
  --object-id '$OBJECT_ID' \
  --frames-dir '$FRAMES_DIR' \
  --video-path '$VIDEO_PATH'
touch '$OUTPUT_DIR/$SCENE_NAME/done'
else
echo 'Scene already prepared.'
fi

MESH_FILE_FOR_FP='$MESH_FILE'
if [[ '$AUTO_SCALE_SEARCH' == '1' ]]; then
  python '$MOCAP_HOI4D_DIR/coarse_align/backends/depth_align/foundationpose/auto_tune_mesh_scale.py' \
    --mesh-file '$MESH_FILE' \
    --scene-dir '$OUTPUT_DIR/$SCENE_NAME' \
    --output-mesh '$OUTPUT_DIR/mesh_autoscaled.ply' \
    --output-json '$OUTPUT_DIR/mesh_autoscaled.json' \
    --est-refine-iter '$EST_REFINE_ITER' \
    --scale-min '$SCALE_MIN' \
    --scale-max '$SCALE_MAX' \
    --scale-steps '$SCALE_STEPS'
  MESH_FILE_FOR_FP='$OUTPUT_DIR/mesh_autoscaled.ply'
fi

python run_demo.py \
  --mesh_file "\$MESH_FILE_FOR_FP" \
  --test_scene_dir '$OUTPUT_DIR/$SCENE_NAME' \
  --est_refine_iter '$EST_REFINE_ITER' \
  --track_refine_iter '$TRACK_REFINE_ITER' \
  --debug '$DEBUG_LEVEL' \
  --debug_dir '$OUTPUT_DIR/debug'

# Convert ob_in_cam poses from OpenCV convention to OpenGL convention
python '$MOCAP_HOI4D_DIR/coarse_align/backends/depth_align/foundationpose/convert_poses_opencv_to_opengl.py' \
  --input-dir '$OUTPUT_DIR/debug/ob_in_cam' \
  --output-dir '$OUTPUT_DIR/debug/ob_in_cam_gl'

POSE_DIR_FOR_VIS='$OUTPUT_DIR/debug/ob_in_cam_gl'
if [[ '$SMOOTH_POSES' == '1' ]]; then
  python '$MOCAP_HOI4D_DIR/coarse_align/backends/depth_align/foundationpose/smooth_pose_sequence.py' \
    --input-dir '$OUTPUT_DIR/debug/ob_in_cam_gl' \
    --output-dir '$OUTPUT_DIR/debug/ob_in_cam_gl_smoothed' \
    --method '$SMOOTH_METHOD' \
    --window-size '$SMOOTH_WINDOW_SIZE' \
    --alpha-trans '$SMOOTH_ALPHA_TRANS' \
    --alpha-rot '$SMOOTH_ALPHA_ROT'
  POSE_DIR_FOR_VIS='$OUTPUT_DIR/debug/ob_in_cam_gl_smoothed'
fi

python '$MOCAP_HOI4D_DIR/coarse_align/backends/depth_align/foundationpose/export_posed_meshes.py' \
  --mesh-file "\$MESH_FILE_FOR_FP" \
  --pose-dir "\$POSE_DIR_FOR_VIS" \
  --output-dir '$OUTPUT_DIR/posed_meshes'

echo '[run_video_pose] Done. Poses (OpenCV): $OUTPUT_DIR/debug/ob_in_cam'
echo '[run_video_pose] Done. Poses (OpenGL): \$POSE_DIR_FOR_VIS'
echo '[run_video_pose] Done. Posed meshes: $OUTPUT_DIR/posed_meshes'
echo '[run_video_pose] Mesh used for pose: \$MESH_FILE_FOR_FP'
"
fi

# ---- Determine MESH_FILE_FOR_FP and POSE_DIR_FOR_VIS on the host ----
MESH_FILE_FOR_FP="$MESH_FILE"
if [[ "$AUTO_SCALE_SEARCH" == "1" && -f "$OUTPUT_DIR/mesh_autoscaled.ply" ]]; then
  MESH_FILE_FOR_FP="$OUTPUT_DIR/mesh_autoscaled.ply"
fi

POSE_DIR_FOR_VIS="$OUTPUT_DIR/debug/ob_in_cam_gl"
if [[ "$SMOOTH_POSES" == "1" && -d "$OUTPUT_DIR/debug/ob_in_cam_gl_smoothed" ]]; then
  POSE_DIR_FOR_VIS="$OUTPUT_DIR/debug/ob_in_cam_gl_smoothed"
fi

# ---- Visualization using pyrender (runs on host, not in Docker) ----
echo "[run_video_pose] Rendering overlay frames with pyrender ..."
"$HOST_PYTHON" "$MOCAP_HOI4D_DIR/coarse_align/backends/depth_align/foundationpose/render_pose_track_vis.py" \
  --mesh-file "$MESH_FILE_FOR_FP" \
  --scene-dir "$OUTPUT_DIR/$SCENE_NAME" \
  --pose-dir "$POSE_DIR_FOR_VIS" \
  --output-dir "$OUTPUT_DIR/posed_meshes_vis" \
  --fps "$VIS_FPS"

if command -v ffmpeg >/dev/null 2>&1; then
  ffmpeg -y \
    -framerate "$VIS_FPS" \
    -pattern_type glob -i "$OUTPUT_DIR/posed_meshes_vis/*.png" \
    -c:v libx264 -pix_fmt yuv420p \
    "$OUTPUT_DIR/posed_vis.mp4"
else
  echo '[run_video_pose] WARNING: ffmpeg not found on host, skipping mp4 export.'
fi
