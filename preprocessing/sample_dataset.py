import json
import random
import sys

def sample_json_data(file_path, num_samples=25000):
    """
    Loads JSON data from a file, randomly samples a specified number of items
    from the 'data' list, and returns the sampled JSON.

    Args:
        file_path (str): The path to the JSON file.
        num_samples (int): The number of samples to randomly select.

    Returns:
        dict: A dictionary containing the base paths and the randomly sampled data.
              Returns None if the file is not found or if 'data' key is missing.
    """
    try:
        with open(file_path, 'r') as f:
            full_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return None
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {file_path}")
        return None

    if "data" not in full_data:
        print("Error: 'data' key not found in the JSON file.")
        return None

    data_list = full_data["data"]
    num_available_samples = len(data_list)

    if num_samples > num_available_samples:
        print(f"Warning: Requested {num_samples} samples, but only {num_available_samples} available. Sampling all available.")
        sampled_data = data_list
    else:
        sampled_data = random.sample(data_list, num_samples)

    sampled_json = {
        "image_base_path": full_data.get("image_base_path"),
        "audio_base_path": full_data.get("audio_base_path"),
        "data": sampled_data
    }

    return sampled_json

# Specify the path to your JSON file
json_file_path = sys.argv[1]  # Replace with the actual path to your file
out_file_path = sys.argv[2]
# Sample the data
sampled_result = sample_json_data(json_file_path)

with open(out_file_path,'w') as f:
    json.dump(sampled_result,f,indent=4)