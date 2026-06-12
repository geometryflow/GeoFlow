import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import imageio
import numpy as np
import torch
from accelerate import Accelerator
from tqdm import tqdm

# Add repo root to path to allow importing geoflow
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from geoflow import rewards

# Metrics that take the whole video as input (1, T, C, H, W); all other
# metrics are computed per-frame and averaged over the video.
VIDEO_METRICS = {'epipolar', 'met3r', 'raft_flow', 'geo', 'geo_remote',
                 'gemini_consistency', 'gemini_semantic', 'gemini_dynamic'}

# Metrics that are API/remote-based (no local GPU needed, can run on CPU)
API_METRICS = {'gemini_consistency', 'gemini_semantic', 'gemini_dynamic', 'geo_remote'}


def load_video(path, sample_rate=1):
    """
    Loads a video and returns a tensor of shape (T, C, H, W) in range [0, 1].
    """
    try:
        reader = imageio.get_reader(path, 'ffmpeg')
    except Exception as e:
        print(f"Error loading video {path}: {e}")
        return None

    frames = []
    for i, im in enumerate(reader):
        if i % sample_rate == 0:
            frames.append(im)

    if not frames:
        return None

    # Stack frames -> (T, H, W, C)
    frames = np.array(frames)

    # Convert to Tensor (T, C, H, W), float [0, 1]
    video_tensor = torch.from_numpy(frames).float() / 255.0
    video_tensor = video_tensor.permute(0, 3, 1, 2)

    return video_tensor


def get_prompt_for_video(video_path, prompt_map, default_prompt=""):
    """
    Determines the prompt for a video file.
    Priority:
    1. Entry in prompt_map (from JSON)
    2. Companion .txt file
    3. --prompt fallback (empty string if not given)
    """
    basename = os.path.basename(video_path)
    if basename in prompt_map:
        return prompt_map[basename]

    # Try companion txt
    txt_path = os.path.splitext(video_path)[0] + ".txt"
    if os.path.exists(txt_path):
        with open(txt_path, 'r') as f:
            return f.read().strip()

    return default_prompt


VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.gif')


def collect_videos(paths, video_dir):
    """Resolve positional paths (files or directories) and --video_dir into a
    sorted, de-duplicated list of video files."""
    all_videos = []
    dirs = list(paths) if paths else []
    if video_dir:
        dirs.append(video_dir)

    for path in dirs:
        if os.path.isdir(path):
            for ext in VIDEO_EXTENSIONS:
                all_videos.extend(glob.glob(os.path.join(path, f"*{ext}")))
        elif os.path.isfile(path):
            if not path.lower().endswith(VIDEO_EXTENSIONS):
                print(f"Skipping {path}: unsupported extension (expected one of {', '.join(VIDEO_EXTENSIONS)})")
                continue
            all_videos.append(path)
        else:
            print(f"Skipping {path}: no such file or directory")

    # De-duplicate and sort for determinism
    return sorted(set(all_videos))


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate videos with multiple metrics.",
        epilog="Examples:\n"
               "  python scripts/eval/evaluate_videos.py my_video.mp4 --metrics epipolar\n"
               "  python scripts/eval/evaluate_videos.py clips/*.mp4 --metrics epipolar,met3r\n"
               "  accelerate launch scripts/eval/evaluate_videos.py --video_dir generations/geoflow\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("videos", nargs="*", help="Video files and/or directories to evaluate.")
    parser.add_argument("--video_dir", type=str, default=None, help="Directory containing videos (alternative to positional paths).")
    parser.add_argument("--metrics", type=str, default="epipolar,met3r", help="Comma-separated list of metrics to compute.")
    parser.add_argument("--prompt_file", type=str, default=None, help="Optional JSON file mapping video filenames to prompts (e.g. prompts.json written by the sampler).")
    parser.add_argument("--prompt", type=str, default="", help="Fallback prompt applied to videos not covered by --prompt_file or a companion .txt file.")
    parser.add_argument("--output_file", type=str, default="evaluation_results.jsonl", help="Output file for results.")
    parser.add_argument("--sample_rate", type=int, default=1, help="Frame sampling rate (process every k-th frame).")
    parser.add_argument("--mixed_precision", type=str, default="no", choices=["no", "fp16", "bf16"], help="Mixed precision.")
    parser.add_argument("--categories_file", type=str, default=None, help="Optional JSON file mapping categories to video index ranges [start, end).")

    args = parser.parse_args()

    if not args.videos and not args.video_dir:
        parser.error("provide video files/directories as positional arguments or via --video_dir")

    accelerator = Accelerator(mixed_precision=args.mixed_precision)

    # Parse metrics
    metric_names = [m.strip() for m in args.metrics.split(",") if m.strip()]

    # If ALL metrics are API-based, force CPU to avoid CUDA requirements
    all_api = all(m in API_METRICS for m in metric_names)
    device = "cpu" if all_api else accelerator.device

    # Load prompt map if provided
    prompt_map = {}
    if args.prompt_file:
        with open(args.prompt_file, 'r') as f:
            prompt_map = json.load(f)

    all_videos = collect_videos(args.videos, args.video_dir)

    if not all_videos:
        accelerator.print("No videos found.")
        return

    filename_to_category = {}
    if args.categories_file:
        with open(args.categories_file, 'r') as f:
            categories_map = json.load(f)

        idx_to_cat = {}
        for cat_name, (start_idx, end_idx) in categories_map.items():
            for i in range(start_idx, end_idx):
                idx_to_cat[i] = cat_name

        for video_path in all_videos:
            basename = os.path.basename(video_path)
            prefix = basename.split('_')[0].split('.')[0]
            if prefix.isdigit():
                idx = int(prefix)
                if idx in idx_to_cat:
                    filename_to_category[basename] = idx_to_cat[idx]

    # Distribute videos across processes
    my_videos = all_videos[accelerator.process_index::accelerator.num_processes]
    results = []

    accelerator.print(f"Initializing metrics: {metric_names} on {device}")

    video_scorer_fn = None
    image_scorer_fn = None

    video_group_metrics = {m: 1.0 for m in metric_names if m in VIDEO_METRICS}
    image_group_metrics = {m: 1.0 for m in metric_names if m not in VIDEO_METRICS}

    if video_group_metrics:
        video_scorer_fn = rewards.multi_score(device, video_group_metrics)

    if image_group_metrics:
        image_scorer_fn = rewards.multi_score(device, image_group_metrics)

    for video_path in tqdm(my_videos, disable=not accelerator.is_local_main_process):
        video_tensor = load_video(video_path, sample_rate=args.sample_rate)
        if video_tensor is None:
            continue

        prompt = get_prompt_for_video(video_path, prompt_map, default_prompt=args.prompt)
        # Only move to GPU if we have non-API metrics; API metrics work on CPU
        if not all_api:
            video_tensor = video_tensor.to(device)

        current_result = {"video_file": os.path.basename(video_path)}

        # Image metrics: pass (T, C, H, W) and average the per-frame scores
        if image_scorer_fn:
            T = video_tensor.shape[0]
            prompts_expanded = [prompt] * T
            metadatas = [{}] * T

            image_scores, _ = image_scorer_fn(video_tensor, prompts_expanded, metadatas)

            for m in image_group_metrics:
                if m in image_scores:
                    vals = image_scores[m]
                    if len(vals) > 0:
                        current_result[m] = float(np.mean(vals))
                    else:
                        current_result[m] = float('nan')

        # Video metrics: pass (1, T, C, H, W)
        if video_scorer_fn:
            video_batch = video_tensor.unsqueeze(0)
            prompts_batch = [prompt]
            metadatas_batch = [{}]

            video_scores, _ = video_scorer_fn(video_batch, prompts_batch, metadatas_batch)

            for m in video_group_metrics:
                if m in video_scores:
                    vals = video_scores[m]
                    if len(vals) > 0:
                        current_result[m] = float(vals[0])
                    else:
                        current_result[m] = float('nan')

            # Capture extra metrics (e.g. epipolar_mean_matches) returned by scorers
            for k, vals in video_scores.items():
                if k != 'avg' and k not in current_result:
                    if len(vals) > 0:
                        try:
                            current_result[k] = float(vals[0])
                        except (TypeError, ValueError):
                            pass  # skip non-scalar extras (e.g. detail dicts)
                    else:
                        current_result[k] = float('nan')

        results.append(current_result)

    # Each process writes a part file; the main process merges them afterwards
    output_path = f"{args.output_file}.part{accelerator.process_index}"
    with open(output_path, 'w') as f:
        for res in results:
            f.write(json.dumps(res) + "\n")

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        # Merge files
        with open(args.output_file, 'w') as outfile:
            for i in range(accelerator.num_processes):
                part_file = f"{args.output_file}.part{i}"
                if os.path.exists(part_file):
                    with open(part_file, 'r') as infile:
                        for line in infile:
                            outfile.write(line)
                    os.remove(part_file)
        accelerator.print(f"Evaluation complete. Results saved to {args.output_file}")

        # Compute and print averages
        metrics_sum = defaultdict(float)
        metrics_count = defaultdict(int)

        cat_metrics_sum = defaultdict(lambda: defaultdict(float))
        cat_metrics_count = defaultdict(lambda: defaultdict(int))

        with open(args.output_file, 'r') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    filename = data.get("video_file", "")
                    cat_name = filename_to_category.get(filename, "unknown") if args.categories_file is not None else None

                    for key, value in data.items():
                        if isinstance(value, (int, float)) and not np.isnan(value):
                            metrics_sum[key] += value
                            metrics_count[key] += 1
                            if cat_name is not None:
                                cat_metrics_sum[cat_name][key] += value
                                cat_metrics_count[cat_name][key] += 1
                except json.JSONDecodeError:
                    continue

        print("\n" + "=" * 50)
        print("Global Averages:")
        print("-" * 50)

        output_summary = {
            "global": {},
            "categories": {}
        }

        for key in sorted(metrics_sum.keys()):
            if metrics_count[key] > 0:
                avg = metrics_sum[key] / metrics_count[key]
                output_summary["global"][key] = avg
                print(f"{key}: {avg:.4f}")

        if args.categories_file is not None:
            print("\n" + "=" * 50)
            print("Category Averages:")
            print("-" * 50)
            for cat_name in sorted(cat_metrics_sum.keys()):
                output_summary["categories"][cat_name] = {}
                print(f"[{cat_name}]")
                for key in sorted(cat_metrics_sum[cat_name].keys()):
                    if cat_metrics_count[cat_name][key] > 0:
                        cat_avg = cat_metrics_sum[cat_name][key] / cat_metrics_count[cat_name][key]
                        output_summary["categories"][cat_name][key] = cat_avg
                        print(f"  {key}: {cat_avg:.4f}")
        print("=" * 50 + "\n")

        # Save aggregated summary next to the per-video results
        if args.output_file.endswith('.jsonl'):
            summary_file = args.output_file[:-6] + "_summary.json"
        else:
            summary_file = os.path.splitext(args.output_file)[0] + "_summary.json"

        with open(summary_file, 'w') as f:
            json.dump(output_summary, f, indent=4)
        print(f"Aggregated summary saved to: {summary_file}")


if __name__ == "__main__":
    main()
