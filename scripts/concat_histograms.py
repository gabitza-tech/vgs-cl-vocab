import os
from PIL import Image, ImageDraw, ImageFont

def concatenate_images_with_labels(dir1, dir2, dir3, output_dir):
    """
    Concatenate images vertically from dir1, dir2, and dir3 and label each segment.
    
    Parameters:
        dir1 (str): Path to the first directory.
        dir2 (str): Path to the second directory.
        dir3 (str): Path to the third directory.
        output_dir (str): Path to the output directory.
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Get common file names (assuming .jpg extension)
    files1 = set(os.listdir(dir1))
    files2 = set(os.listdir(dir2))
    files3 = set(os.listdir(dir3))
    common_files = files1 & files2 & files3

    print(common_files)
    
    for file_name in common_files:
        print(file_name)
        img1 = Image.open(os.path.join(dir1, file_name))
        img2 = Image.open(os.path.join(dir2, file_name))
        img3 = Image.open(os.path.join(dir3, file_name))
        
        # Extract labels from directories
        label1 = os.path.basename(dir1).split("_")[-1]
        label2 = os.path.basename(dir2).split("_")[-1]
        label3 = os.path.basename(dir3).split("_")[-1]

        # Add labels to images
        img1 = add_label_to_image(img1, label1)
        img2 = add_label_to_image(img2, label2)
        img3 = add_label_to_image(img3, label3)

        # Concatenate images vertically
        total_height = img1.height + img2.height + img3.height
        max_width = max(img1.width, img2.width, img3.width)
        concat_image = Image.new("RGB", (max_width, total_height))

        concat_image.paste(img1, (0, 0))
        concat_image.paste(img2, (0, img1.height))
        concat_image.paste(img3, (0, img1.height + img2.height))

        # Save the concatenated image
        output_path = os.path.join(output_dir, file_name)
        concat_image.save(output_path)
        print(f"Saved concatenated image: {output_path}")

def add_label_to_image(image, label):
    """
    Add a label to the left of an image.
    
    Parameters:
        image (PIL.Image): The image to annotate.
        label (str): The text to write on the left side of the image.
        
    Returns:
        PIL.Image: The annotated image.
    """
    # Create a new image with space for the label
    label_width = 800  # Fixed width for label
    new_image = Image.new("RGB", (image.width + label_width, image.height), "white")
    
    # Paste the original image
    new_image.paste(image, (label_width, 0))
    
    # Draw the label
    draw = ImageDraw.Draw(new_image)
    font_size = 200  # Adjust as needed
    try:
        font = ImageFont.truetype("arial.ttf", font_size)  # Requires the Arial font
    except IOError:
        font = ImageFont.load_default()  # Use default font if Arial is not available
    
    text_x = 10  # Padding from left edge
    text_y = (new_image.height - font_size) // 2  # Vertically center text
    draw.text((text_x, text_y), label, fill="black", font=font)
    
    return new_image

# Example Usage
dir1 = "/home/gpirlogeanu/git_repos/multilingual_aligner/histograms_dir_english_building_VADbefore_th4_larger_th_0.5"
dir2 = "/home/gpirlogeanu/git_repos/multilingual_aligner/histograms_dir_english_building_VADbefore_th4_larger_th_0.3"
dir3 = "/home/gpirlogeanu/git_repos/multilingual_aligner/histograms_dir_english_building_VADbefore_th4_larger_no_th"
output_dir = "output_concat_histo"

concatenate_images_with_labels(dir1, dir2, dir3, output_dir)
