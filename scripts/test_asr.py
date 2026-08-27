import json
import nemo.collections.asr as nemo_asr
import sys
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
import os 
from tqdm import tqdm

# Load ASR and translation models
asr_model = nemo_asr.models.EncDecCTCModelBPE.restore_from("models/stt_hi_conformer_ctc_large.nemo")
#asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt_ctc-0.6b-ja")
translation_model = M2M100ForConditionalGeneration.from_pretrained("facebook/m2m100_1.2B")
tokenizer = M2M100Tokenizer.from_pretrained("facebook/m2m100_1.2B")

filepath = sys.argv[1]

transcript = asr_model.transcribe([filepath], return_hypotheses=True ) # JAPANESE
# Set source language to Hindi and encode the transcript
print(transcript[0])
exit(0)
transcript = transcript[0][0]
tokenizer.src_lang = "ja" #hi
encoded_input = tokenizer(transcript, return_tensors="pt")

# Generate English translation
generated_tokens = translation_model.generate(**encoded_input, forced_bos_token_id=tokenizer.get_lang_id("en"))
english_translation = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
print(english_translation)