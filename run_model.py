import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

# os.environ["HF_HOME"] = "../hf_home"
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

class VeSVDataset(Dataset):
    def __init__(self, split_txt_path, images_dir, annotations_dict, vocab, min_limit_size=-1, max_limit_size=-1):
        self.images_dir = Path(images_dir)
        self.tasks = ["make", "model", "type"]
        
        with open(split_txt_path, 'r') as f:
            self.image_ids = [line.strip() for line in f if line.strip()]

        if min_limit_size != -1 and max_limit_size != -1:
            self.image_ids = self.image_ids[min_limit_size:max_limit_size]
        elif min_limit_size != -1:
            self.image_ids = self.image_ids[min_limit_size:]
        elif max_limit_size != -1:
            self.image_ids = self.image_ids[:max_limit_size]
            
        self.samples = []
        for img_id in self.image_ids:
            if img_id in annotations_dict:
                ann = annotations_dict[img_id]
                
                # Generate a specific prompt for each of the 3 vehicle properties
                # task_prompts = {
                #     "make": "What is the vehicle make (manufacturer/brand) in this image? Answer with just the make name without any model.",
                #     "model": "What is the vehicle model in this image? Answer with just the model name without any make.",
                #     "type": "What is the vehicle type (e.g., SUV, sedan, truck, hatchback) in this image? Answer with just the category."
                # }

                task_prompts = {
                    "make": f"What is the vehicle make (manufacturer/brand) in this image? Answer with just the make. Choose from: {', '.join(vocab['make']['classes'])}",
                    "model": f"What is the vehicle model in this image? Answer with just the model. Choose from: {', '.join(vocab['model']['classes'])}",
                    "type": f"What is the vehicle type in this image? Answer with just the type. Choose from: {', '.join(vocab['type']['classes'])}"
                }

                # task_prompts = {
                #     "make": f"What is the vehicle make (manufacturer/brand) in this image? Order the following classes from most likely to least likely: {', '.join(vocab['make']['classes'])}",
                #     "model": f"What is the vehicle model in this image? Order the following classes from most likely to least likely: {', '.join(vocab['model']['classes'])}",
                #     "type": f"What is the vehicle type in this image? Order the following classes from most likely to least likely: {', '.join(vocab['type']['classes'])}"
                # }

                for task in self.tasks:
                    if task in ann and ann[task] is not None:
                        self.samples.append({
                            "image_id": img_id,
                            "task": task,
                            "prompt": task_prompts[task],
                            "ground_truth": str(ann[task]).strip()
                        })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_id = sample["image_id"]
        
        img_path = self.images_dir / img_id
        if not img_path.exists():
            for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.PNG']:
                if (self.images_dir / (img_id + ext)).exists():
                    img_path = self.images_dir / (img_id + ext)
                    break

        image = Image.open(img_path).convert("RGB")
        image = ImageOps.contain(image, (960, 960))
        
        return {
            "image": image,
            "prompt": sample["prompt"],
            "ground_truth": sample["ground_truth"],
            "image_id": img_id,
            "task": sample["task"]
        }

def collate_fn(batch, processor):
    images = [item["image"] for item in batch]
    prompts = [item["prompt"] for item in batch]
    ground_truths = [item["ground_truth"] for item in batch]
    image_ids = [item["image_id"] for item in batch]
    tasks = [item["task"] for item in batch]

    formatted_texts = []
    for prompt in prompts:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        text = processor.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        formatted_texts.append(text)

    # Pass text layouts and PIL images together into the processor
    inputs = processor(
        text=formatted_texts,
        images=images,
        return_tensors="pt",
        padding=True
    )

    return inputs, ground_truths, image_ids, tasks

def parse_intervals(interval_str: str) -> list[tuple[int, int]]:
    """
    Converts a string of intervals/numbers (e.g., '0-3, 4, 6-9') 
    into a list of tuples [(0, 3), (4, 4), (6, 9)].
    """
    intervals = []
    for part in interval_str.split(","):
        part = part.strip()
        if not part:
            continue
            
        if "-" in part:
            start, end = part.split("-")
            intervals.append((int(start.strip()), int(end.strip())))
        else:
            val = int(part)
            intervals.append((val, val))
            
    return intervals

def main():
    parser = argparse.ArgumentParser(description="Vehicle Make, Model, Type VLM Evaluation")
    parser.add_argument("--fold", type=str, required=True, default="0-9", help="Fold index (0-9)")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-0.8B", help="Hugging Face model ID or local path")
    parser.add_argument("--images_dir", type=str, default="../UFPR-VeSV/images", help="Path to images directory")
    parser.add_argument("--splits_dir", type=str, default="../UFPR-VeSV/splits", help="Path to splits directory")
    parser.add_argument("--annotations", type=str, default="../UFPR-VeSV/annotations.json", help="Path to annotations.json")
    parser.add_argument("--output_dir", type=str, default="./results", help="Directory to save npz results")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size (keep low for high-res vehicle images)")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to run the model")
    parser.add_argument("--min_limit_size", type=int, default=-1, help="Limit starting point of fold to run")
    parser.add_argument("--max_limit_size", type=int, default=-1, help="Limit ending point of fold to run")
    parser.add_argument("--splits", type=str, default="val", help="splits to run inside each fold")
    parser.add_argument("--resume_batch", type=int, default=-1, help="Batch to resume from")
    parser.add_argument("--batch_save_step", type=int, default=10, help="Save run every BATCH_SAVE_STEP batches")
    args = parser.parse_args()

    print(f"--- Running Vehicle Evaluation for Fold {args.fold} ---")
    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading annotations...")
    with open(args.annotations, 'r') as f:
        annotations_list = json.load(f)

    with open('./vocab.json', 'r') as f:
        vocabulary = json.load(f)
    
    annotations_dict = {str(item.get("filename")): item for item in annotations_list}

    tasks_to_eval = ["make", "model", "type"]

    print(f"Loading model: {args.model}")
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, padding_side="left")
    
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map=args.device,
        trust_remote_code=True
    )
    model.eval()

    folds = parse_intervals(args.fold)

    for s, e in folds:
        for fold in range(s, e+1):
            splits_path = Path(args.splits_dir) / str(fold)
            split_types = ["val", "test"]
            fold_results = {}

            os.makedirs(Path(args.output_dir) / f"{args.model}", exist_ok=True)
            output_path = Path(args.output_dir) / f"{args.model}" / f"fold_{fold}_results.npz"

            if os.path.exists(output_path):
                print(f"Skipped fold {fold} as the results file already exists.")
                continue

            start_time = time.time()

            for split_type in split_types:
                split_txt = splits_path / f"{split_type}.txt"
                if not split_txt.exists():
                    print(f"Skipping {split_type} (file not found: {split_txt})")
                    continue

                print(f"\nProcessing split: {split_type}")
                dataset = VeSVDataset(split_txt, args.images_dir, annotations_dict, vocabulary, args.min_limit_size, args.max_limit_size)
                
                dataloader = DataLoader(
                    dataset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=0,
                    collate_fn=lambda b: collate_fn(b, processor)
                )

                task_data = {task: {"preds": [], "gts": [], "ids": []} for task in tasks_to_eval}

                with torch.inference_mode():
                    for batch_idx, (batch_inputs, ground_truths, image_ids, batch_tasks) in tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Fold {fold} [{split_type}]"):
                        if batch_idx < args.resume_batch:
                            # print(f"Skipped Batch {batch_idx} as the results file already exists.")
                            continue
                        if batch_idx % args.batch_save_step == 0:
                            batch_results = {}
                            for task in tasks_to_eval:
                                batch_results[f"{split_type}_{task}_preds"] = np.array(task_data[task]["preds"], dtype=object)
                                batch_results[f"{split_type}_{task}_gts"] = np.array(task_data[task]["gts"], dtype=object)
                                batch_results[f"{split_type}_{task}_ids"] = np.array(task_data[task]["ids"], dtype=object)
                            np.savez_compressed(Path(args.output_dir) / f"{args.model}" / f"batch_{batch_idx}_fold_{fold}_results.npz", **batch_results)
                        batch_inputs = {k: v.to(model.device) for k, v in batch_inputs.items()}

                        generated_ids = model.generate(
                            **batch_inputs,
                            max_new_tokens=32,
                            do_sample=False
                        )

                        input_len = batch_inputs["input_ids"].shape[1]
                        generated_ids_trimmed = [out_ids[input_len:] for out_ids in generated_ids]
                        
                        predictions = processor.batch_decode(
                            generated_ids_trimmed, 
                            skip_special_tokens=True, 
                            clean_up_tokenization_spaces=True
                        )

                        for pred, gt, img_id, task in zip(predictions, ground_truths, image_ids, batch_tasks):
                            if task in task_data:
                                task_data[task]["preds"].append(vocabulary[task]['class_to_idx'][pred.strip()])
                                task_data[task]["gts"].append(vocabulary[task]['class_to_idx'][gt])
                                task_data[task]["ids"].append(img_id)

                        del batch_inputs
                        del generated_ids
                        del generated_ids_trimmed
                        # torch.cuda.empty_cache()

                for task in tasks_to_eval:
                    fold_results[f"{split_type}_{task}_preds"] = np.array(task_data[task]["preds"], dtype=object)
                    fold_results[f"{split_type}_{task}_gts"] = np.array(task_data[task]["gts"], dtype=object)
                    fold_results[f"{split_type}_{task}_ids"] = np.array(task_data[task]["ids"], dtype=object)

            end_time = time.time()
            np.savez_compressed(output_path, **fold_results)
            print(f"\nSuccessfully saved vehicle classification results for Fold {fold} to {output_path}, ran for {end_time - start_time} seconds")

if __name__ == "__main__":
    main()