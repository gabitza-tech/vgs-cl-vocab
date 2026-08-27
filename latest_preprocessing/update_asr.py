import json
import nemo.collections.asr as nemo_asr
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
import os 
from tqdm import tqdm
import sys
import torch
import jax.numpy as jnp
from transformers import pipeline

lang = sys.argv[3]
device = torch.device('cuda:0')
# Load ASR and translation models

if lang == 'en':
    asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt_ctc-110m")
    asr_model.to(device) # Ensure ASR model is on the selected device
    asr_model.eval() # Set ASR model to evaluation mode for inference
"""
if lang == 'hi':
    asr_model = nemo_asr.models.EncDecCTCModelBPE.restore_from("models/stt_hi_conformer_ctc_large.nemo")
    asr_model.to(device) # Ensure ASR model is on the selected device
    asr_model.eval() # Set ASR model to evaluation mode for inference
if lang == 'ja':
    asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt_ctc-0.6b-ja")
    asr_model.to(device) # Ensure ASR model is on the selected device
    asr_model.eval() # Set ASR model to evaluation mode for inference

if lang == 'hi' or lang == 'ja':
    translation_model = M2M100ForConditionalGeneration.from_pretrained("facebook/m2m100_1.2B").to(device)
    translation_model.eval()
    tokenizer = M2M100Tokenizer.from_pretrained("facebook/m2m100_1.2B")
"""



# Function to transcribe and translate each audio file
def process_audio_entry(entry,input_dir):
    filepath = os.path.join(input_dir,entry["wav"])
    # Generate transcription
    
    try:
        with torch.no_grad():
            if lang == 'hi':
                transcript = asr_model.transcribe([filepath], return_hypotheses=False)[0] # HINDI
                #transcript = transcribe(filepath)["text"]
            else:
                transcript = asr_model.transcribe([filepath], return_hypotheses=False)[0][0] # ENGLISH/JAPANESE
        entry["updated_asr_text"] = transcript
        print(transcript)
    except:
        entry["updated_asr_text"] = ""
        entry["translation"] = ""
        return entry
    
    """
    if lang == 'en':
        return entry    
    
    # Set source language to Hindi and encode the transcript
    tokenizer.src_lang = lang
    encoded_input = tokenizer(entry["updated_asr_text"], return_tensors="pt").to(device)

    # Generate English translation
    try:
        with torch.no_grad():
            generated_tokens = translation_model.generate(**encoded_input, forced_bos_token_id=tokenizer.get_lang_id("en"))
        english_translation = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
        entry["translation"] = english_translation
    except:
        entry["translation"] = english_translation
    """
    
    return entry
    

# Load JSON data
with open(sys.argv[1], "r", encoding="utf-8") as file:
    data = json.load(file)

out_data = {}
out_data["image_base_path"] = data['image_base_path'] 
out_data['audio_base_path'] = data['audio_base_path']
out_data['data'] = []

# Process each entry in the JSON data
for entry in tqdm(data["data"]):
    out_data['data'].append(process_audio_entry(entry,out_data['audio_base_path']))

# Save the updated data to a new JSON file
with open(sys.argv[2], "w", encoding="utf-8") as file:
    json.dump(out_data, file, ensure_ascii=False, indent=4)

print("Processing complete. Updated JSON saved to output.json")