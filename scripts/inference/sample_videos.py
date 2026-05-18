import argparse
import json
import os

import imageio
import numpy as np
import torch
from PIL import Image
from accelerate import Accelerator
from diffusers import WanPipeline
from diffusers.utils import export_to_video
from peft import PeftModel
from tqdm import tqdm


def load_prompts(prompt_file):
    """Load prompts from .txt or .jsonl."""
    prompts = []
    with open(prompt_file, "r") as f:
        if prompt_file.endswith(".jsonl"):
            for line in f:
                data = json.loads(line)
                if "prompt" in data:
                    prompts.append(data["prompt"])
        else:
            for line in f:
                if line.strip():
                    prompts.append(line.strip())
    return prompts


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sample videos from Wan2.1 with an optional GeoFlow LoRA."
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--lora_path", type=str, default=None)
    parser.add_argument("--prompt_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="generated_videos")
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="bf16",
        choices=["no", "fp16", "bf16"],
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument(
        "--num_noises",
        type=int,
        default=1,
        help="Number of independent noise samples to generate per prompt.",
    )
    return parser.parse_args()


def get_torch_dtype(mixed_precision):
    if mixed_precision == "fp16":
        return torch.float16
    if mixed_precision == "bf16":
        return torch.bfloat16
    return torch.float32


def load_pipeline(args, accelerator):
    accelerator.print(f"Loading base model from {args.model_path}...")
    pipeline = WanPipeline.from_pretrained(
        args.model_path,
        torch_dtype=get_torch_dtype(args.mixed_precision),
    )

    if args.lora_path:
        accelerator.print(f"Loading LoRA from {args.lora_path}...")
        pipeline.transformer = PeftModel.from_pretrained(pipeline.transformer, args.lora_path)
        pipeline.transformer.set_adapter("default")

    pipeline.to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def save_video(video_frames, save_path, fps):
    if isinstance(video_frames, torch.Tensor):
        video_frames = video_frames.cpu().numpy()

    if isinstance(video_frames, list) and video_frames and isinstance(video_frames[0], Image.Image):
        imageio.mimsave(save_path, [np.array(frame) for frame in video_frames], fps=fps)
        return True

    if isinstance(video_frames, np.ndarray):
        if video_frames.dtype in (np.float32, np.float64):
            video_frames = (video_frames * 255).astype(np.uint8)
        imageio.mimsave(save_path, video_frames, fps=fps)
        return True

    export_to_video(video_frames, save_path, fps=fps)
    return True


def main():
    args = parse_args()
    accelerator = Accelerator(mixed_precision=args.mixed_precision)

    if args.batch_size < 1:
        raise ValueError("--batch_size must be at least 1")
    if args.num_noises < 1:
        raise ValueError("--num_noises must be at least 1")

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    pipeline = load_pipeline(args, accelerator)

    all_prompts = list(enumerate(load_prompts(args.prompt_file)))
    accelerator.print(f"Loaded {len(all_prompts)} prompts.")

    my_prompts = all_prompts[accelerator.process_index::accelerator.num_processes]
    generated_results = []

    num_batches = int(np.ceil(len(my_prompts) / args.batch_size))
    for noise_idx in range(args.num_noises):
        for i in tqdm(
            range(num_batches),
            disable=not accelerator.is_local_main_process,
            desc=f"Noise {noise_idx + 1}/{args.num_noises}",
        ):
            batch_data = my_prompts[i * args.batch_size : (i + 1) * args.batch_size]
            if not batch_data:
                continue

            batch_indices = [p[0] for p in batch_data]
            batch_prompts = [p[1] for p in batch_data]

            # This intentionally shares a noise stream across batches for each rank/noise index.
            generator = torch.Generator(device=accelerator.device).manual_seed(
                accelerator.process_index * args.num_noises + noise_idx
            )

            with torch.no_grad():
                output = pipeline(
                    prompt=batch_prompts,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    num_frames=args.num_frames,
                    height=args.height,
                    width=args.width,
                    generator=generator,
                )

            for j, video_frames in enumerate(output.frames):
                prompt = batch_prompts[j]
                video_filename = f"{batch_indices[j]}_noise{noise_idx}.mp4"
                save_path = os.path.join(args.output_dir, video_filename)

                try:
                    save_video(video_frames, save_path, fps=args.fps)
                except Exception as exc:
                    accelerator.print(f"Failed to save {video_filename}: {exc}")
                    continue

                generated_results.append({"video_file": video_filename, "prompt": prompt})

    map_file = os.path.join(args.output_dir, f"prompts_rank{accelerator.process_index}.json")
    with open(map_file, "w") as f:
        json.dump({res["video_file"]: res["prompt"] for res in generated_results}, f)

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        final_map = {}
        for i in range(accelerator.num_processes):
            part_map_file = os.path.join(args.output_dir, f"prompts_rank{i}.json")
            if os.path.exists(part_map_file):
                with open(part_map_file, "r") as f:
                    final_map.update(json.load(f))

        final_map_path = os.path.join(args.output_dir, "prompts.json")
        with open(final_map_path, "w") as f:
            json.dump(final_map, f, indent=2)

        accelerator.print(f"Sampling complete. Prompts saved to {final_map_path}")

    accelerator.end_training()


if __name__ == "__main__":
    main()
