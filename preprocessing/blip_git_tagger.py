import pdb
import os
import click
import torch
import json
from tqdm import tqdm

from PIL import Image
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    AutoModelForCausalLM,
    BlipProcessor,
    BlipForConditionalGeneration,
    Blip2Processor,
    Blip2ForConditionalGeneration,
)

GENERATE_CONFIGS = {
    "diverse": {
        "num_return_sequences": 5,
        "num_beams": 5,
        "num_beam_groups": 5,
        "diversity_penalty": 1.0,
    },
    "sample1": {
        "num_return_sequences": 5,
        "num_beams": 1,
        "do_sample": True,
    },
    "sample1x10": {
        "num_return_sequences": 10,
        "num_beams": 1,
        "do_sample": True,
    },
    "sample": {
        "num_return_sequences": 5,
        "num_beams": 5,
        "do_sample": True,
    },
    "topk": {
        "num_return_sequences": 3, #5
        "num_beams": 3, #5
        "do_sample": False,
    },
}


class Blip:
    def __init__(self, name):
        self.name = name
        self.load()

    def load(self):
        self.processor = BlipProcessor.from_pretrained(self.name)
        self.model = BlipForConditionalGeneration.from_pretrained(self.name)
        self.model = self.model.to("cuda:0")

    def __call__(self, raw_image, config_generate):
        inputs = self.processor(raw_image, return_tensors="pt")
        inputs = inputs.to("cuda:0")
        out = self.model.generate(**inputs, **config_generate)
        return self.processor.batch_decode(out, skip_special_tokens=True)


class Blip2:
    def __init__(self, name):
        self.name = name
        self.dtype = torch.float16
        self.load()

    def load(self):
        self.processor = Blip2Processor.from_pretrained(self.name)
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            self.name,
            device_map="cuda:0",
            torch_dtype=self.dtype,
        )

    def __call__(self, raw_image, config_generate):
        inputs = self.processor(raw_image, return_tensors="pt")
        inputs = inputs.to("cuda:0", self.dtype)
        out = self.model.generate(**inputs, **config_generate)
        return self.processor.batch_decode(out, skip_special_tokens=True)


class Git:
    def __init__(self, name):
        self.name = name
        self.load()

    def load(self):
        self.processor = AutoProcessor.from_pretrained(self.name)
        self.model = AutoModelForCausalLM.from_pretrained(self.name)
        self.model = self.model.to("cuda:0")

    def __call__(self, raw_image, config_generate):
        inputs = self.processor(images=raw_image, return_tensors="pt")
        inputs = inputs.to("cuda:0")
        out = self.model.generate(**inputs, **config_generate)
        return self.processor.batch_decode(out, skip_special_tokens=True)


MODEL_CONFIGS = {
    "blip-base": {
        "name": "Salesforce/blip-image-captioning-base",
        "model": Blip,
    },
    "blip-large": {
        "name": "Salesforce/blip-image-captioning-large",
        "model": Blip,
    },
    "blip2-opt-2.7b": {
        "name": "Salesforce/blip2-opt-2.7b",
        "model": Blip2,
    },
    "git-base-coco": {
        "name": "microsoft/git-base-coco",
        "model": Git,
    },
    "git-large-coco": {
        "name": "microsoft/git-large-coco",
        "model": Git,
    },
}


@click.command()
@click.option("-m", "--model", "model_name", default="git-large-coco")#blip2-opt-2.7b")#
@click.option("-g", "--generation", "generation_name", default="topk")
@click.option("-i", "--input_json", "input_json", default="dataset/PlacesEnglish400k_train_2020_random10k_UPDATED_ASR+tags.json")
def main(model_name, generation_name,input_json):
    with open(input_json,'r') as f:
        data = json.load(f)
        
    entries = data['data']
    input_dir = '/mnt/private-share/speechDatabases/Places205/data/vision/torralba/deeplearning/images256'
    out_file = os.path.splitext(input_json)[0] + "_" + model_name + ".json"
    config = MODEL_CONFIGS[model_name]
    config_generate = GENERATE_CONFIGS[generation_name]

    model_name_full = config["name"]
    model = config["model"](model_name_full)
    out_dict = {}
    out_dict["image_base_path"] = data['image_base_path']
    out_dict["audio_base_path"] = data['audio_base_path']
    out_dict['data'] = []
    
    for entry in tqdm(entries):
        image_path = os.path.join(input_dir,entry['image'])
        
        raw_image = Image.open(image_path)
        raw_image = raw_image.convert("RGB")

        generated_captions = model(raw_image, config_generate)
        print(f"{generated_captions} - {image_path}")
        
        caption_key = model_name + "_" + generation_name +  "_caption"
        entry[caption_key] = generated_captions[0]
        out_dict['data'].append(entry)
        
    with open(out_file,'w') as f:
        json.dump(out_dict,f,indent=4)
    

if __name__ == "__main__":
    main()