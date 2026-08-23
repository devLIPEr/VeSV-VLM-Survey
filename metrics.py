import numpy as np
from pathlib import Path
import argparse
from sklearn.metrics import (
    accuracy_score, 
    f1_score, 
    precision_score, 
    recall_score, 
    mean_squared_error, 
    mean_absolute_error
)

def build_graph(file):
    graph = {}

    with open(file, 'r') as f:
        for line in f.readlines():
            line = line.replace('\n', '')
            graph[line] = line.split(' ')
    
    return graph

def BFS(graph, type_logits, make_logits, model_logits):
    probs = []

    for k in graph.keys():
        curr = graph[k]
        prob = type_logits[0][int(curr[0])] + make_logits[0][int(curr[1])] + model_logits[0][int(curr[2])]
        probs.append((curr, prob))

    probs = sorted(probs, key=lambda x: x[1])

    return probs

def evaluate_results(npz_path, tasks_to_eval, split_types=["val"]):
    """
    Loads model results from a .npz compressed file and computes evaluation metrics,
    including individual tasks and a combined joint task (Make Model Type).
    """
    graph = build_graph('./valid_tuples.txt')

    npz_path = Path(npz_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"Results file not found at: {npz_path}")
    
    # Load data (allow_pickle=True is required since arrays were saved with dtype=object)
    data = np.load(npz_path, allow_pickle=True)
    
    evaluation_results = {}

    for split_type in split_types:
        print(f"\n========================================")
        print(f"       SPLIT: {split_type.upper()}")
        print(f"========================================")
        
        split_preds_dict = {}
        split_gts_dict = {}
        
        all_logits = []

        for task in tasks_to_eval:
            logits_key = f"{split_type}_{task}_logits"
            preds_key = f"{split_type}_{task}_preds"
            gts_key = f"{split_type}_{task}_gts"
            ids_key = f"{split_type}_{task}_ids"
            
            if preds_key not in data or gts_key not in data:
                print(f"Skipping [{split_type} | {task}]: Keys not found in .npz file.")
                continue
                
            preds = [str(pred).lower().strip() for pred in data[preds_key]]
            gts = [str(gt).lower().strip() for gt in data[gts_key]]
            ids = data[ids_key] if ids_key in data else None
            logits = data[logits_key] if logits_key in data else None
            all_logits.append(logits)
            
            # Store for combined task evaluation later
            split_preds_dict[task] = preds
            split_gts_dict[task] = gts
            
            print(f"\n--- Task: {task.upper()} ---")
            print(preds, gts)
            print(f"Total samples: {len(preds)}")
            
            try:
                # Attempt conversion to numeric arrays for automated metric selection
                preds_numeric = np.array(preds, dtype=float)
                gts_numeric = np.array(gts, dtype=float)
                
                # Heuristic: Check if targets are discrete integers (classification) vs continuous (regression)
                is_classification = np.array_equal(gts_numeric, gts_numeric.astype(int)) and len(np.unique(gts_numeric)) < 100
                
                if is_classification:
                    preds_int = preds_numeric.astype(int)
                    gts_int = gts_numeric.astype(int)
                    
                    metrics = {
                        "accuracy": accuracy_score(gts_int, preds_int),
                        "f1_score": f1_score(gts_int, preds_int, average="weighted", zero_division=0),
                        "precision": precision_score(gts_int, preds_int, average="weighted", zero_division=0),
                        "recall": recall_score(gts_int, preds_int, average="weighted", zero_division=0)
                    }
                else:
                    mse = mean_squared_error(gts_numeric, preds_numeric)
                    metrics = {
                        "mse": mse,
                        "rmse": np.sqrt(mse),
                        "mae": mean_absolute_error(gts_numeric, preds_numeric)
                    }
            except (ValueError, TypeError):
                # Fallback for string/categorical labels (e.g., NLP classification tasks)
                metrics = {
                    "accuracy": accuracy_score(gts, preds),
                    "f1_score": f1_score(gts, preds, average="weighted", zero_division=0)
                }
            
            evaluation_results[f"{split_type}_{task}"] = metrics
            
            for metric_name, value in metrics.items():
                print(f"  {metric_name.upper()}: {value:.4f}")

        # --- Combined Task Evaluation (Make Model Type) ---
        if len(split_preds_dict) == len(tasks_to_eval) and len(tasks_to_eval) > 1:
            combined_task_name = "_".join(tasks_to_eval)
            print(f"\n--- COMBINED TASK: {combined_task_name.upper()} (Make Model Type) [SIMPLE AND] ---")
            
            num_samples = len(next(iter(split_preds_dict.values())))
            
            # Combine individual string outputs element-wise into joint strings (e.g., "toyota_camry_sedan")
            combined_preds = [
                "_".join(str(split_preds_dict[task][i]) for task in tasks_to_eval)
                for i in range(num_samples)
            ]
            combined_gts = [
                "_".join(str(split_gts_dict[task][i]) for task in tasks_to_eval)
                for i in range(num_samples)
            ]
            
            combined_metrics = {
                "accuracy": accuracy_score(combined_gts, combined_preds),
                "f1_score": f1_score(combined_gts, combined_preds, average="weighted", zero_division=0),
                "precision": precision_score(combined_gts, combined_preds, average="weighted", zero_division=0),
                "recall": recall_score(combined_gts, combined_preds, average="weighted", zero_division=0)
            }
            
            evaluation_results[f"{split_type}_{combined_task_name}_combined"] = combined_metrics
            
            for metric_name, value in combined_metrics.items():
                print(f"  COMBINED {metric_name.upper()}: {value:.4f}")

            print(f"\n--- COMBINED TASK: {combined_task_name.upper()} (Make Model Type) (Top-{args.top_k}) [BASED ON LOGITS AND VALID TUPLES] ---")
            
            type_logits, make_logits, model_logits = all_logits
            sorted_tuples = BFS(graph, type_logits, make_logits, model_logits)[::-1]

            combined_preds = [
                "_".join(tuple_[0])
                for tuple_ in sorted_tuples
            ]
            combined_gts = [
                "_".join(str(split_gts_dict[task][i]) for task in tasks_to_eval)
                for i in range(num_samples)
            ]

            combined_metrics = {
                "accuracy": -1,
                "f1_score": -1,
                "precision": -1,
                "recall": -1
            }

            for k in range(1, args.top_k+1):
                combined_metrics["accuracy"] = max(combined_metrics["accuracy"], accuracy_score(combined_gts, combined_preds[k-1:k]))
                combined_metrics["f1_score"] = max(combined_metrics["f1_score"], f1_score(combined_gts, combined_preds[k-1:k], average="weighted", zero_division=0))
                combined_metrics["precision"] = max(combined_metrics["precision"], precision_score(combined_gts, combined_preds[k-1:k], average="weighted", zero_division=0))
                combined_metrics["recall"] = max(combined_metrics["recall"], recall_score(combined_gts, combined_preds[k-1:k], average="weighted", zero_division=0))
                
            evaluation_results[f"{split_type}_{combined_task_name}_combined_logits"] = combined_metrics
            
            for metric_name, value in combined_metrics.items():
                print(f"  COMBINED {metric_name.upper()}: {value:.4f}")

    return evaluation_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run evaluation metrics on saved .npz model results with combined task support.")
    parser.add_argument("--npz_path", type=str, required=True, help="Path to fold_X_results.npz")
    parser.add_argument("--tasks", nargs="+", required=True, help="List of component tasks to evaluate and combine (e.g., make model type)")
    parser.add_argument("--splits", nargs="+", default=["val"], help="List of split types (default: val test)")
    parser.add_argument("--top_k", type=int, default=1, help="Test if result is in top k of predicted classes")
    
    args = parser.parse_args()
    
    evaluate_results(
        npz_path=args.npz_path,
        tasks_to_eval=args.tasks,
        split_types=args.splits
    )