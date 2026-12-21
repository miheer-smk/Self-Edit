import torch
from safetensors.torch import load_file, save_file

def repair_qwen_checkpoint(input_path: str, output_path: str):
    # Load the corrupted checkpoint
    tensors = load_file(input_path)
    
    # Extract all down_proj weights from layers 0 to 23
    down_projs = []
    rms_values = []
    
    for i in range(24):
        key = f"model.layers.{i}.mlp.down_proj.weight"
        if key not in tensors:
            raise ValueError(f"Missing expected tensor: {key}")
        
        tensor = tensors[key]
        assert tensor.dtype == torch.bfloat16, "Tensor dtype must be bfloat16"
        assert tensor.is_contiguous(), "Tensor must be contiguous"
        
        # Compute RMS (sqrt of mean of squares)
        rms = torch.sqrt(torch.mean(tensor.pow(2))).item()
        rms_values.append(rms)
        down_projs.append(tensor.clone())
    
    # Detect the outlier using the Interquartile Range (IQR) method
    sorted_rms = sorted(rms_values)
    n = len(sorted_rms)
    q1_idx = int(n * 0.25)
    q3_idx = int(n * 0.75)
    
    q1 = sorted_rms[q1_idx]
    q3 = sorted_rms[q3_idx]
    iqr = q3 - q1
    
    # Define threshold (typically 1.5 * IQR)
    threshold = 1.5 * iqr
    
    # Find the outlier index
    outlier_idx = -1
    for idx, val in enumerate(rms_values):
        if abs(val - (q1 + q3) / 2) > threshold:
            outlier_idx = idx
            break
    
    if outlier_idx == -1:
        # Fallback: find the value furthest from the median if IQR fails
        median = sorted_rms[n // 2]
        max_diff = 0
        for idx, val in enumerate(rms_values):
            diff = abs(val - median)
            if diff > max_diff:
                max_diff = diff
                outlier_idx = idx
        
        threshold = max_diff * 0.5
    
    print(f"Detected outlier at layer index: {outlier_idx}")
    print(f"Outlier RMS: {rms_values[outlier_idx]:.6f}")
    
    # Calculate target RMS (median of the other 23 layers)
    others_rms = [rms_values[i] for i in range(24) if i != outlier_idx]
    target_rms = sum(others_rms) / len(others_rms)
    print(f"Target RMS (median of others): {target_rms:.6f}")
    
    # Rescale the outlier tensor
    current_rms = rms_values[outlier_idx]
    scale_factor = target_rms / current_rms
    print(f"Rescale factor applied: {scale_factor:.6f}")
    
    # Apply scaling
    down_projs[outlier_idx] = down_projs[outlier_idx] * scale_factor
    
    # Prepare output dictionary
    output_tensors = {}
    for k, v in tensors.items():
        output_tensors[k] = v
    
    # Replace the corrupted tensor
    output_tensors[f"model.layers.{outlier_idx}.mlp.down_proj.weight"] = down_projs[outlier_idx]
    
    # Ensure lm_head is still tied (it was already in the original load, so just overwrite with original or keep as is)
    # Since we loaded 'tensors' directly, lm_head is already there. We just need to make sure we didn't drop it.
    # The loop above copies everything, so lm_head is included.
    
    # Save the repaired checkpoint
    save_file(output_tensors, output_path)
    print(f"Repaired checkpoint saved to {output_path}")

if __name__ == "__main__":
    repair_qwen_checkpoint("/work/corrupted.safetensors", "/work/repaired.safetensors")
