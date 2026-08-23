import argparse
import glob
import os
import numpy as np


def parse_arguments():
  parser = argparse.ArgumentParser(
      description=(
          "Merge and deduplicate incremental .npz result files based on IDs."
      )
  )
  parser.add_argument(
      "--folder_path",
      type=str,
      default=".",
      help="Directory where the .npz files are stored.",
  )
  parser.add_argument(
      "--file_pattern",
      type=str,
      default="batch_*_fold_{fold}_results.npz",
      help=(
          "Filename pattern template. Use '{fold}' as a placeholder for the"
          " fold number."
      ),
  )
  parser.add_argument(
      "--fold",
      type=str,
      required=True,
      help="Fold number or identifier to inject into the file pattern.",
  )
  parser.add_argument(
      "--output_filename",
      type=str,
      default="final_merged_results.npz",
      help="Path and name for the final merged .npz file.",
  )
  parser.add_argument(
      "--split_types",
      type=str,
      required=True,
      help="Comma-separated list of split types (e.g., val,train,test).",
  )
  parser.add_argument(
      "--tasks",
      type=str,
      required=True,
      help="Comma-separated list of tasks (e.g., classification,segmentation).",
  )
  return parser.parse_args()


def main():
  args = parse_arguments()

  # Parse comma-separated strings into lists
  splits = [s.strip() for s in args.split_types.split(",")]
  tasks = [t.strip() for t in args.tasks.split(",")]

  # Format the file pattern with the provided fold, then search
  formatted_pattern = args.file_pattern.format(fold=args.fold)
  search_path = os.path.join(args.folder_path, formatted_pattern)
  file_list = sorted(glob.glob(search_path))

  if not file_list:
    print(f"No files found matching pattern: {search_path}")
    return

  print(f"Found {len(file_list)} files for fold {args.fold} to process.")

  # Dictionary to hold final combined data for all split/task combinations
  final_output = {}

  for split_type in splits:
    for task in tasks:
      pred_key = f"{split_type}_{task}_preds"
      gt_key = f"{split_type}_{task}_gts"
      id_key = f"{split_type}_{task}_ids"

      all_preds, all_gts, all_ids = [], [], []

      # Load data from all matching incremental files
      for file_path in file_list:
        with np.load(file_path, allow_pickle=True) as data:
          if id_key in data:
            all_preds.extend(data[pred_key])
            all_gts.extend(data[gt_key])
            all_ids.extend(data[id_key])

      if not all_ids:
        print(f"Skipping {split_type} - {task}: Keys not found in files.")
        continue

      # Convert to numpy arrays
      all_preds = np.array(all_preds, dtype=object)
      all_gts = np.array(all_gts, dtype=object)
      all_ids = np.array(all_ids, dtype=object)

      print(
          f"[{split_type} | {task}] Entries before deduplication:"
          f" {len(all_ids)}"
      )

      # Deduplicate based on unique IDs, keeping relative order
      _, unique_indices = np.unique(all_ids, return_index=True)
      unique_indices = np.sort(unique_indices)

      final_output[pred_key] = all_preds[unique_indices]
      final_output[gt_key] = all_gts[unique_indices]
      final_output[id_key] = all_ids[unique_indices]

      print(
          f"[{split_type} | {task}] Entries after deduplication:"
          f" {len(unique_indices)}"
      )

  # Save everything into a single compressed .npz archivedd
  # (Tip: You can also include the fold in the output filename if you run multiple folds)
  output_filename = args.output_filename.format(fold=args.fold)
  output_path = os.path.join(args.folder_path, output_filename)
  np.savez_compressed(output_path, **final_output)
  print(f"\nSuccessfully saved all merged results to: {output_path}")


if __name__ == "__main__":
  main()