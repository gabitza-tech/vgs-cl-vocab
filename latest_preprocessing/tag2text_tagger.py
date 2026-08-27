'''
 * The Tag2Text Model
 * Written by Xinyu Huang
'''
import argparse
import numpy as np
import random

import torch
import json
from tqdm import tqdm

from PIL import Image
from ram.models import tag2text
from ram import inference_tag2text as inference
from ram import get_transform
import os


parser = argparse.ArgumentParser(
    description='Tag2Text inferece for tagging and captioning')
parser.add_argument('--input_json',
                    metavar='DIR',
                    help='path to dataset',
                    required=True)
parser.add_argument('--input_dir',
                    metavar='DIR',
                    help='path to dataset',
                    default='/mnt/private-share/speechDatabases/Places205/data/vision/torralba/deeplearning/images256',
                    )
parser.add_argument('--pretrained',
                    metavar='DIR',
                    help='path to pretrained model',
                    default='pretrained/tag2text_swin_14m.pth')
parser.add_argument('--image-size',
                    default=384,
                    type=int,
                    metavar='N',
                    help='input image size (default: 384)')
parser.add_argument('--thre',
                    default=0.68,
                    type=float,
                    metavar='N',
                    help='threshold value')
parser.add_argument('--out',
                    default='out.json',
                    )
parser.add_argument('--specified-tags',
                    default='None',
                    help='User input specified tags')


if __name__ == "__main__":

    args = parser.parse_args()

    device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')

    places_input = args.input_json
    out_file = args.out
    
    delete_tag_index = [127,2961, 3351, 3265, 3338, 3355, 3359]

    #######load model
    model = tag2text(pretrained=args.pretrained,
                    image_size=args.image_size,
                    vit='swin_b',
                    delete_tag_index=delete_tag_index)
    model.threshold = args.thre  # threshold for tagging
    model.eval()
    model = model.to(device)
    
    transform = get_transform(image_size=args.image_size)
    
    with open(places_input,'r') as f:
        data = json.loads(f.read())
    
    out_data = []
    dict_out = {}
    dict_out['image_base_path'] = data['image_base_path']
    dict_out['audio_base_path'] = data['audio_base_path']
    dict_out['data'] = []
    for entry in tqdm(data['data']):
        
        image = os.path.join(args.input_dir,entry['image'])
        print(image)
        # delete some tags that may disturb captioning
        # 127: "quarter"; 2961: "back", 3351: "two"; 3265: "three"; 3338: "four"; 3355: "five"; 3359: "one"
        image = transform(Image.open(image)).unsqueeze(0).to(device)

        res = inference(image, model, args.specified_tags)
        print(res)
        entry['tags'] = str(res[0]).replace(' | ',',')
        entry['tag2text_caption'] = str(res[2])
        dict_out['data'].append(entry)
        
    with open(out_file,'w') as f:
        json.dump(dict_out,f,indent=4)
        
    """
        dict_out = {}
        dict_out['image'] = entry['image']
        dict_out['tags'] = str(res[0]).replace(' | ',',')
        dict_out['caption'] = str(res[2])
        
        out_data.append(dict_out)
        
    
    with open(out_file,'a') as f:
        for out in out_data:
            json.dump(out,f)
            f.write('\n')
    """