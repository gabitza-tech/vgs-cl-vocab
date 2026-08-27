import json
import nemo.collections.asr as nemo_asr
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
import os 
from tqdm import tqdm
import sys

# Load ASR and translation models
#asr_model = nemo_asr.models.EncDecCTCModelBPE.restore_from("models/stt_hi_conformer_ctc_large.nemo")
#asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt_ctc-0.6b-ja")4
asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt_ctc-110m")
#translation_model = M2M100ForConditionalGeneration.from_pretrained("facebook/m2m100_1.2B")
#tokenizer = M2M100Tokenizer.from_pretrained("facebook/m2m100_1.2B")

# Function to transcribe and translate each audio file
def process_audio_entry(entry,input_dir):
    filepath = os.path.join(input_dir,entry["wav"])
    # Generate transcription
    #transcript = asr_model.transcribe([filepath], return_hypotheses=False)[0] # HINDI
    transcript = asr_model.transcribe([filepath], return_hypotheses=False)[0][0] # ENGLISH/JAPANESE
    entry["updated_asr_text"] = transcript

    # Set source language to Hindi and encode the transcript
    #tokenizer.src_lang = "ja" #hi
    #encoded_input = tokenizer(transcript, return_tensors="pt")

    # Generate English translation
    #generated_tokens = translation_model.generate(**encoded_input, forced_bos_token_id=tokenizer.get_lang_id("en"))
    #english_translation = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]

    #entry["translation"] = english_translation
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