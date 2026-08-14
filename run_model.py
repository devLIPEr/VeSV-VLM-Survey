from torch.utils.data import DataLoader
import torch
import argparse
import numpy as np
from torchvision import transforms
from transformers import AutoProcessor, AutoModelForZeroShotImageClassification, AutoModelForMultimodalLM
import time
import json
import os

from dataset import VeSVDataset

AVAILABLE_TASKS = ["type", "make", "model", "color", "plate", "corners"]
TASKS_PROMPT = [
    ""
]
ZERO_SHOT_MODELS = ["openai/clip-vit-base-patch32"]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='openai/clip-vit-base-patch32', help='huggingface model name')
    parser.add_argument('--img-dir', default='../UFPR-VeSV/images')
    parser.add_argument('--split-dir', default='../UFPR-VeSV/splits')
    parser.add_argument('--splits', default='0-9')
    parser.add_argument("--annotations", default="../UFPR-VeSV/annotations.json")
    parser.add_argument("--out-dir", default="./logits")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-model", type=bool, default=False)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64, help="MICRO-batch")
    parser.add_argument("--accum-steps", type=int, default=1, help="batch EFETIVO = batch-size * accum-steps")
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--task-weights", nargs=6, type=float,
                        default=[1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                        metavar=("W_TYPE", "W_MAKE", "W_MODEL", "W_COLOR", "W_PLATE", "W_PLATE_CORNERS"),
                        help="Peso para tasks do dataset")
    parser.add_argument("--amp-dtype", choices=["bf16", "fp16"], default="bf16",
                    help="precisao do autocast. bf16 (padrao) = comportamento original. "
                        "fp16 existe para GPUs sem circuito bf16 (Volta/sm_70, onde bf16 e "
                        "EMULADO: 9,5 vs 89,3 TFLOPS medidos numa TITAN V). fp16 tem alcance "
                        "menor que bf16, entao gradientes pequenos escoam para zero -- por "
                        "isso o GradScaler e ligado JUNTO, e so nesse modo. ATENCAO: trocar a "
                        "precisao no meio de uma serie de seeds contamina o desvio-padrao.")
    return parser.parse_args()

def get_model(hf_model):
    processor = AutoProcessor.from_pretrained(hf_model)

    model_type = 0
    if hf_model in ZERO_SHOT_MODELS:
        model_type = 1
        model = AutoModelForZeroShotImageClassification.from_pretrained(hf_model)
    else:
        model = AutoModelForMultimodalLM.from_pretrained(hf_model)

    return model_type, processor, model

def get_message_input(model_type, processor, device, prompt, image):
    # If the image is a CUDA tensor, move it to CPU first for the processor
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu()
        single_image_tensor = image

        mean = torch.tensor([0.485, 0.456, 0.406], device=single_image_tensor.device).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=single_image_tensor.device).view(3, 1, 1)
        unnormalized_tensor = torch.clamp(single_image_tensor * std + mean, 0, 1)

        to_pil = transforms.ToPILImage()
        image = to_pil(unnormalized_tensor.detach().cpu())

    match model_type:
        case 1:
            candidate_labels = [prompt] if isinstance(prompt, str) else prompt
            return processor(
                images=image,
                text=candidate_labels,
                return_tensors="pt",
                padding=True
            ).to(device)
        case _:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            text_prompt = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False
            )
            inputs = processor(images=image, text=text_prompt, return_tensors="pt")
            return {
                k: v.to(device) if isinstance(v, torch.Tensor) else v 
                for k, v in inputs.items()
            }

def build_global_vocabularies(annotations_path):
    if os.path.isfile('./vocab.json'):
        with open('./vocab.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    
    """Extracts a global mapping of classes for categorical tasks from the main annotations file."""
    categorical_keys = ["make", "model", "color", "type"]
    with open(annotations_path, 'r', encoding='utf-8') as f:
        raw_annotations = json.load(f)
    
    vocabularies = {}
    for key in categorical_keys:
        unique_values = sorted(list(set(str(sample.get(key, "unknown")) for sample in raw_annotations)))
        vocabularies[key] = {
            "classes": unique_values,
            "class_to_idx": {val: idx for idx, val in enumerate(unique_values)},
            "idx_to_class": {idx: val for idx, val in enumerate(unique_values)}
        }

    with open("./vocab.json", 'w', encoding='utf-8') as f:
        json.dump(vocabularies, f, ensure_ascii=False, indent=4)

    return vocabularies

def main():
    args = parse_args()
    os.makedirs(f"{args.out_dir}/{args.model}", exist_ok=True)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")

    task_weight_map = dict(zip(AVAILABLE_TASKS, args.task_weights))
    active_tasks = {task: weight for task, weight in task_weight_map.items() if weight > 0.0}

    print(f"Active Multi-Tasks Enabled: {active_tasks}")
    
    global_vocab = build_global_vocabularies(args.annotations)

    dataloaders = []
    splits = [args.splits]
    start_time = time.time()
    if ',' in args.splits:
        args.splits = args.splits.replace(' ', '')
        splits = args.splits.split(',')
    for splt in splits:
        start_split, end_split = 0, 9
        if '-' in splt:
            start_split, end_split = splt.split('-')
            start_split, end_split = int(start_split), int(end_split)
        for i in range(start_split, end_split+1):
            train_dataset = VeSVDataset(images_dir=args.img_dir, annotations_path=args.annotations, split_path=f"{args.split_dir}/{i}/train.txt", transform=transform)
            test_dataset = VeSVDataset(images_dir=args.img_dir, annotations_path=args.annotations, split_path=f"{args.split_dir}/{i}/test.txt", transform=transform)
            val_dataset = VeSVDataset(images_dir=args.img_dir, annotations_path=args.annotations, split_path=f"{args.split_dir}/{i}/val.txt", transform=transform)
            dataloaders.append((
                f"Split-{i}",
                DataLoader(train_dataset, batch_size=args.batch_size * args.accum_steps, shuffle=True, num_workers=4) if args.train_model else None,
                DataLoader(test_dataset, batch_size=args.batch_size * args.accum_steps, shuffle=False, num_workers=4),
                DataLoader(val_dataset, batch_size=args.batch_size * args.accum_steps, shuffle=False, num_workers=4)
            ))
    end_time = time.time()
    print(f"Loaded dataset in {end_time-start_time}s")

    model_type, processor, model = get_model(args.model)
    model.to(dev)
    model.eval()

    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        if processor.tokenizer.pad_token_id is not None:
            model.config.pad_token_id = processor.tokenizer.pad_token_id
    elif hasattr(processor, "pad_token_id") and processor.pad_token_id is not None:
        model.config.pad_token_id = processor.pad_token_id

    for split_name, train_dataloader, test_dataloader, val_dataloader in dataloaders:
        print(f"\n=== Processing {split_name} ===")
        
        out_filename = '-'.join(active_tasks.keys())
        out_filename = f'{args.out_dir}/report-{split_name}-{out_filename}.npz'
        if os.path.isfile(out_filename):
            print(f"Skiped {split_name}")
            continue

        full_metrics = {}
        full_metrics['zero_shot'] = {f"{task}": {"predicted": [], "target": [], "filename": [], "accuracy": 0} for task in active_tasks.keys()}
        full_metrics['test'] = {f"{task}": {"predicted": [], "target": [], "filename": [], "accuracy": 0} for task in active_tasks.keys()}

        print(f"\nRunning Zero-Shot Evaluation for {split_name}...")
        val_dataset = val_dataloader.dataset
        val_metrics = {task: {"correct": 0, "total": 0} for task in active_tasks.keys()}
        
        model.eval()
        start_time = time.time()
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_dataloader):
                if batch_idx % 10 == 0:
                    print(f"Batch {batch_idx}/{len(val_dataloader)}")

                images = batch["image"]
                tasks_data = batch["tasks"]
                batch_size = len(batch["filename"])

                if isinstance(images, list):
                    images = torch.stack(images)
                images = images.to(dev)

                for task_name in active_tasks.keys():
                    full_metrics['zero_shot'][task_name]['filename'].extend(batch["filename"])
                    if task_name not in tasks_data:
                        continue
                    
                    target_vals = [str(val) for val in tasks_data[task_name]]

                    if model_type == 1:
                        candidate_classes = val_dataset.get_task_classes(task_name)

                        inputs = processor(
                            text=candidate_classes,
                            images=images,
                            return_tensors="pt",
                            padding=True
                        ).to(dev)

                        outputs = model(**inputs)
                        logits_per_image = outputs.logits_per_image 
                        predicted_indices = logits_per_image.argmax(dim=-1).cpu().tolist()

                        for i, pred_idx in enumerate(predicted_indices):
                            predicted_label = str(candidate_classes[pred_idx])
                            target_val = target_vals[i]

                            full_metrics['zero_shot'][task_name]['predicted'].append(predicted_label)
                            full_metrics['zero_shot'][task_name]['target'].append(target_val)
                            
                            val_metrics[task_name]["total"] += 1
                            if predicted_label.lower() == target_val.lower():
                                val_metrics[task_name]["correct"] += 1
                    else:
                        for i in range(batch_size):
                            single_image = images[i]
                            target_val = target_vals[i]
                            prompt = f"Identify the vehicle {task_name} for this image."
                            
                            inputs = get_message_input(model_type, processor, dev, prompt, single_image)
                            outputs = model.generate(**inputs, max_new_tokens=20)
                            predicted_label = processor.batch_decode(outputs, skip_special_tokens=True)[0].strip()

                            full_metrics['zero_shot'][task_name]['predicted'].append(predicted_label)
                            full_metrics['zero_shot'][task_name]['target'].append(target_val)
                            
                            val_metrics[task_name]["total"] += 1
                            if predicted_label.lower() == target_val.lower():
                                val_metrics[task_name]["correct"] += 1

        end_time = time.time()
        print(f"\t--- Zero-Shot Accuracy Report for {split_name} ({end_time - start_time}s) ---")
        for task_name, metrics in val_metrics.items():
            total = metrics["total"]
            correct = metrics["correct"]
            acc = (correct / total) * 100 if total > 0 else 0.0
            full_metrics['zero_shot'][task_name]['accuracy'] = acc
            print(f"\t\t - Task '{task_name}': {acc:.2f}% ({correct}/{total})")

        if train_dataloader is not None and args.train_model:
            # full_metrics['training'] = {f"{task}": {"predicted": [], "target": [], "filename": [], "accuracy": 0} for task in active_tasks.keys()}
            full_metrics['validation'] = {f"{task}": {"predicted": [], "target": [], "filename": [], "accuracy": 0} for task in active_tasks.keys()}
            # add training procedure
            
            # validation after training
            print(f"\nRunning Validation Evaluation for {split_name}...")
            val_dataset = val_dataloader.dataset
            val_metrics = {task: {"correct": 0, "total": 0} for task in active_tasks.keys()}
            
            model.eval()
            start_time = time.time()
            with torch.no_grad():
                for batch in val_dataloader:
                    images = batch["image"]
                    tasks_data = batch["tasks"]
                    batch_size = len(batch["filename"])

                    if isinstance(images, list):
                        images = torch.stack(images)
                    images = images.to(dev)

                    for task_name in active_tasks.keys():
                        full_metrics['validation'][task_name]['filename'].extend(batch["filename"])
                        if task_name not in tasks_data:
                            continue
                        
                        target_vals = [str(val) for val in tasks_data[task_name]]

                        if model_type == 1:
                            candidate_classes = val_dataset.get_task_classes(task_name)

                            inputs = processor(
                                text=candidate_classes,
                                images=images,
                                return_tensors="pt",
                                padding=True
                            ).to(dev)

                            outputs = model(**inputs)
                            logits_per_image = outputs.logits_per_image 
                            predicted_indices = logits_per_image.argmax(dim=-1).cpu().tolist()

                            for i, pred_idx in enumerate(predicted_indices):
                                predicted_label = str(candidate_classes[pred_idx])
                                target_val = target_vals[i]

                                full_metrics['validation'][task_name]['predicted'].append(predicted_label)
                                full_metrics['validation'][task_name]['target'].append(target_val)
                                
                                val_metrics[task_name]["total"] += 1
                                if predicted_label.lower() == target_val.lower():
                                    val_metrics[task_name]["correct"] += 1
                        else:
                            for i in range(batch_size):
                                single_image = images[i]
                                target_val = target_vals[i]
                                prompt = f"Identify the vehicle {task_name} for this image."
                                
                                inputs = get_message_input(model_type, processor, dev, prompt, single_image)
                                outputs = model.generate(**inputs, max_new_tokens=20)
                                predicted_label = processor.batch_decode(outputs, skip_special_tokens=True)[0].strip()

                                full_metrics['validation'][task_name]['predicted'].append(predicted_label)
                                full_metrics['validation'][task_name]['target'].append(target_val)
                                
                                val_metrics[task_name]["total"] += 1
                                if predicted_label.lower() == target_val.lower():
                                    val_metrics[task_name]["correct"] += 1

            end_time = time.time()
            print(f"\t--- Validation Accuracy Report for {split_name} ({end_time - start_time}s) ---")
            for task_name, metrics in val_metrics.items():
                total = metrics["total"]
                correct = metrics["correct"]
                acc = (correct / total) * 100 if total > 0 else 0.0
                full_metrics['validation'][task_name]['accuracy'] = acc
                print(f"\t\t - Task '{task_name}': {acc:.2f}% ({correct}/{total})")

        print(f"\nRunning Test Evaluation for {split_name}...")
        test_dataset = test_dataloader.dataset
        test_metrics = {task: {"correct": 0, "total": 0} for task in active_tasks.keys()}
        
        start_time = time.time()
        with torch.no_grad():
            for batch in test_dataloader:
                images = batch["image"]
                tasks_data = batch["tasks"]
                batch_size = len(batch["filename"])

                if isinstance(images, list):
                    images = torch.stack(images)
                images = images.to(dev)

                for task_name in active_tasks.keys():
                    full_metrics['test'][task_name]['filename'].extend(batch["filename"])
                    if task_name not in tasks_data:
                        continue
                    
                    target_vals = [str(val) for val in tasks_data[task_name]]

                    if model_type == 1:
                        candidate_classes = test_dataset.get_task_classes(task_name)

                        inputs = processor(
                            text=candidate_classes,
                            images=images,
                            return_tensors="pt",
                            padding=True
                        ).to(dev)

                        outputs = model(**inputs)
                        logits_per_image = outputs.logits_per_image 
                        predicted_indices = logits_per_image.argmax(dim=-1).cpu().tolist()

                        for i, pred_idx in enumerate(predicted_indices):
                            predicted_label = str(candidate_classes[pred_idx])
                            target_val = target_vals[i]

                            full_metrics['test'][task_name]['predicted'].append(predicted_label)
                            full_metrics['test'][task_name]['target'].append(target_val)
                            
                            test_metrics[task_name]["total"] += 1
                            if predicted_label.lower() == target_val.lower():
                                test_metrics[task_name]["correct"] += 1
                    else:
                        for i in range(batch_size):
                            single_image = images[i]
                            target_val = target_vals[i]
                            prompt = f"Identify the vehicle {task_name} for this image."
                            
                            inputs = get_message_input(model_type, processor, dev, prompt, single_image)
                            outputs = model.generate(**inputs, max_new_tokens=20)
                            predicted_label = processor.batch_decode(outputs, skip_special_tokens=True)[0].strip()

                            full_metrics['test'][task_name]['predicted'].append(predicted_label)
                            full_metrics['test'][task_name]['target'].append(target_val)
                            
                            test_metrics[task_name]["total"] += 1
                            if predicted_label.lower() == target_val.lower():
                                test_metrics[task_name]["correct"] += 1

        end_time = time.time()
        print(f"\t--- Test Accuracy Report for {split_name} ({end_time - start_time}s) ---")
        for task_name, metrics in test_metrics.items():
            total = metrics["total"]
            correct = metrics["correct"]
            acc = (correct / total) * 100 if total > 0 else 0.0
            full_metrics['test'][task_name]['accuracy'] = acc
            print(f"\t\t - Task '{task_name}': {acc:.2f}% ({correct}/{total})")

        # Prepare and save arrays into an NPZ file with global class indices mapping
        npz_payload = {}
        for eval_type in ['zero_shot', 'test']:
            if eval_type not in full_metrics:
                continue
            for task_name in active_tasks.keys():
                task_data = full_metrics[eval_type][task_name]
                if not task_data['target']:
                    continue
                
                # Convert string predictions & targets to global numerical index values
                class2idx = global_vocab.get(task_name, {}).get("class_to_idx", {})
                
                pred_indices = [class2idx.get(str(p), 0) for p in task_data['predicted']]
                target_indices = [class2idx.get(str(t), 0) for t in task_data['target']]
                
                npz_payload[f"{eval_type}_{task_name}_predicted"] = np.array(pred_indices, dtype=np.int32)
                npz_payload[f"{eval_type}_{task_name}_target"] = np.array(target_indices, dtype=np.int32)
                npz_payload[f"{eval_type}_{task_name}_filenames"] = np.array(task_data['filename'], dtype=str)
                
                # Safely handle accuracy whether it is a float, scalar, or GPU tensor
                acc_val = task_data['accuracy']
                if isinstance(acc_val, torch.Tensor):
                    acc_val = acc_val.detach().cpu().item()
                elif hasattr(acc_val, "item"):
                    acc_val = acc_val.item()
                
                npz_payload[f"{eval_type}_{task_name}_accuracy"] = np.array(acc_val, dtype=np.float32)

        np.savez_compressed(out_filename, **npz_payload)

if __name__ == "__main__":
    main()