# References: https://github.com/Tsingularity/dift
import os
import json

import torch
import argparse
import numpy as np
from PIL import Image
import torch.nn as nn
from tqdm import tqdm
from torch.nn import functional as F
from transformers import AutoProcessor

from models.dino import ViTExtractor
from models.sd2 import SDFeaturizer4Eval
from models.sd3 import SD3FeatureExtractor
from models.siglip import SigLipFeatureExtractor


def get_cosmap(src_ft, trg_ft, x, y):
    _, num_channel, h, w = trg_ft.size()
    src_vec = src_ft[0, :, y, x].view(1, num_channel)  # 1, C
    trg_vec = trg_ft.view(num_channel, -1).transpose(0, 1)  # HW, C
    src_vec = F.normalize(src_vec).transpose(0, 1)  # c, 1
    trg_vec = F.normalize(trg_vec)  # HW, c
    cos_map = torch.mm(trg_vec, src_vec).view(h, w) / num_channel ** 0.737
    return cos_map


def get_confidence_score(cos_map):
    max_val = cos_map.max()
    min_val = cos_map.min()
    cos_map = (cos_map - min_val) / (max_val - min_val)
    max_val = cos_map.max()
    avg_val = cos_map.mean()
    return (max_val - avg_val).unsqueeze(0)


# noinspection PyCallingNonCallable
@torch.no_grad()
def extract_feature_maps(model_name, cat2img, all_cats, image_floder, device, args):
    dataset_path = args.dataset_path

    # Loading model...
    if model_name == 'sd3':
        print("Loading SD3 model...")
        model_type = None
        model = SD3FeatureExtractor(device=device, sd3_id='stabilityai/stable-diffusion-3.5-large').to(device)
        processor = None
        print("Loading SD3 model done.")
        os.makedirs(args.sd3_save_path, exist_ok=True)
        save_path = args.sd3_save_path
        print(f"Directory created or already exists at: {args.sd3_save_path}")

    elif model_name == 'sd2':
        print("Loading SD2 model...")
        model_type = None
        model = SDFeaturizer4Eval(sd_id='stabilityai/stable-diffusion-2-1', cat_list=all_cats)
        processor = None
        print("Loading SD2 model done.")
        os.makedirs(args.sd2_save_path, exist_ok=True)
        save_path = args.sd2_save_path
        print(f"Directory created or already exists at: {args.sd2_save_path}")

    elif model_name == 'dinov2':
        print("Loading DINOv2 model...")
        model_dict = {
            'small': 'dinov2_vits14',
            'base': 'dinov2_vitb14',
            'large': 'dinov2_vitl14',
            'giant': 'dinov2_vitg14'
        }
        model_type = model_dict[args.dinov2_size]
        model = ViTExtractor(model_type, stride=14, device=device)
        processor = None
        print("Loading DINOv2 model done.")
        os.makedirs(args.dinov2_save_path, exist_ok=True)
        save_path = args.dinov2_save_path
        print(f"Directory created or already exists at: {args.dinov2_save_path}")

    elif model_name == 'dinov1':
        print("Loading DINOv1 model...")
        model_type = 'dino_vits8'
        model = ViTExtractor(model_type, stride=4, device=device)
        processor = None
        print("Loading DINOv1 model done.")
        os.makedirs(args.dinov1_save_path, exist_ok=True)
        save_path = args.dinov1_save_path
        print(f"Directory created or already exists at: {args.dinov1_save_path}")

    elif model_name == 'siglip':
        print("Loading SigLip model...")
        model_type = None
        if args.siglip_size == 'large':
            siglip_model_id = 'google/siglip-so400m-patch14-384'
        else:
            siglip_model_id = 'google/data/siglip-base-patch16-224'
        model = SigLipFeatureExtractor.from_pretrained(siglip_model_id).to(device)
        processor = AutoProcessor.from_pretrained(siglip_model_id)
        print("Loading SigLip model done.")
        os.makedirs(args.siglip_save_path, exist_ok=True)
        save_path = args.siglip_save_path
        print(f"Directory created or already exists at: {args.siglip_save_path}")

    else:
        raise NotImplementedError

    # Extracting features...
    if model_name == 'sd3':
        print("\nStart extracting features from SD3 model...")
    elif model_name == 'sd2':
        print("\nStart extracting features from SD2 model...")
    elif model_name == 'dinov2':
        print("\nStart extracting features from DINOv2 model...")
    elif model_name == 'dinov1':
        print("\nStart extracting features from DINOv1 model...")
    elif model_name == 'siglip':
        print("\nStart extracting features from SigLip model...")
    else:
        raise NotImplementedError

    for cat in all_cats:
        cat_save_path = os.path.join(save_path, f"{cat}.pth")

        if args.load_from_local:
            if os.path.exists(cat_save_path):
                continue

        output_dic = {}
        image_list = cat2img[cat]
        for image_path in tqdm(image_list):
            img = Image.open(os.path.join(dataset_path, image_floder, cat, image_path))

            if model_name == 'sd3':
                assert isinstance(model, SD3FeatureExtractor)

                features = []
                for t in args.sd3_t:
                    features.append(
                        model(img, t, cat,
                              img_size=args.sd3_img_size,
                              ensemble_size=args.ensemble_size,
                              layers=args.sd3_layers,  # [9, 11, 13] for medium
                              facets=args.sd3_facets,
                              guidance_scale=0.
                              ).detach()
                    )
                # ensembles, timesteps 取 mean
                features = torch.mean(torch.cat(features, dim=0), dim=0, keepdim=True)

            elif model_name == 'sd2':
                assert isinstance(model, SDFeaturizer4Eval)
                features = model.forward(
                    img,category=cat,
                    img_size=args.sd2_img_size,
                    t=args.sd2_t,
                    up_ft_index=args.up_ft_index,
                    ensemble_size=args.ensemble_size
                ).detach()

            elif model_name == 'dinov2':
                assert isinstance(model, ViTExtractor)
                assert model_type is not None

                dinov2_layer = 11
                if 'l' in model_type:
                    dinov2_layer = 23
                elif 'g' in model_type:
                    dinov2_layer = 39

                img = img.resize(args.dinov2_img_size)
                img_tensor = model.preprocess_pil(img)
                features = model.extract_descriptors(img_tensor.to(device), layer=dinov2_layer, facet='token')

            elif model_name == 'dinov1':
                assert isinstance(model, ViTExtractor)

                dinov1_layer = 9
                img = img.resize(args.dinov1_img_size)
                img_tensor = model.preprocess_pil(img)
                features = model.extract_descriptors(img_tensor.to(device), layer=dinov1_layer, facet='key', bin=True)

            elif model_name == 'siglip':
                inputs = processor(images=img, return_tensors="pt").to(device)
                features = model.get_image_features(layers=args.siglip_layers, **inputs)

            else:
                raise NotImplementedError

            output_dic[image_path] = features.cpu()
        torch.save(output_dic, cat_save_path)  # save features

    del model


@torch.no_grad()
def main(args):
    torch.manual_seed(3407)

    for arg in vars(args):
        value = getattr(args, arg)
        if value is not None:
            print('%s: %s' % (str(arg), str(value)))

    print()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dataset_path = args.dataset_path
    image_folder = 'JPEGImages' if args.dataset_name == 'SPair71k' else 'JPEGImages_'
    test_path = 'PairAnnotation/test'
    json_list = os.listdir(os.path.join(dataset_path, test_path))
    all_cats = os.listdir(os.path.join(dataset_path, image_folder))
    cat2json = {}

    for cat in all_cats:
        cat_list = []
        for i in json_list:
            if cat in i:
                cat_list.append(i)
        cat2json[cat] = cat_list

    # get test image path for all cats
    cat2img = {}
    for cat in all_cats:
        cat2img[cat] = []
        cat_list = cat2json[cat]
        for json_path in cat_list:
            with open(os.path.join(dataset_path, test_path, json_path)) as temp_f:
                data = json.load(temp_f)
                temp_f.close()
            src_imname = data['src_imname']
            trg_imname = data['trg_imname']
            if src_imname not in cat2img[cat]:
                cat2img[cat].append(src_imname)
            if trg_imname not in cat2img[cat]:
                cat2img[cat].append(trg_imname)

    if args.category is not None:
        all_cats = args.category

    # extracting model features
    for model_name in args.model_names:
        extract_feature_maps(model_name, cat2img, all_cats, image_folder, device, args)

    total_pck = []
    all_correct = 0
    all_total = 0

    model_name_list = ''
    for model_name in args.model_names:
        model_name_list += f'{model_name} '
    print(f"Start evaluating {model_name_list}fusion model...")
    # Evaluation
    for cat in all_cats:
        output_dict = {}

        cat_list = cat2json[cat]
        if 'sd3' in args.model_names:
            output_dict['sd3'] = torch.load(os.path.join(args.sd3_save_path, f'{cat}.pth'), weights_only=True)
        if 'sd2' in args.model_names:
            output_dict['sd2'] = torch.load(os.path.join(args.sd2_save_path, f'{cat}.pth'), weights_only=True)
        if 'dinov1' in args.model_names:
            output_dict['dinov1'] = torch.load(os.path.join(args.dinov1_save_path, f'{cat}.pth'), weights_only=True)
        if 'dinov2' in args.model_names:
            output_dict['dinov2'] = torch.load(os.path.join(args.dinov2_save_path, f'{cat}.pth'), weights_only=True)
        if 'siglip' in args.model_names:
            output_dict['siglip'] = torch.load(os.path.join(args.siglip_save_path, f'{cat}.pth'), weights_only=True)

        cat_pck = []
        cat_correct = 0
        cat_total = 0

        for json_path in tqdm(cat_list):
            with open(os.path.join(dataset_path, test_path, json_path)) as temp_f:
                data = json.load(temp_f)

            src_img_size = data['src_imsize'][:2][::-1]
            trg_img_size = data['trg_imsize'][:2][::-1]

            src_ft_list = []
            trg_ft_list = []
            src_ft = None
            trg_ft = None

            for model_name in args.model_names:
                src_ft = output_dict[model_name][data['src_imname']].to(device).to(torch.bfloat16)
                trg_ft = output_dict[model_name][data['trg_imname']].to(device).to(torch.bfloat16)
                src_ft = F.normalize(src_ft)
                trg_ft = F.normalize(trg_ft)

                src_ft = nn.Upsample(size=src_img_size, mode='bilinear')(src_ft)
                trg_ft = nn.Upsample(size=trg_img_size, mode='bilinear')(trg_ft)
                src_ft_list.append(src_ft)
                trg_ft_list.append(trg_ft)

            assert src_ft is not None
            assert trg_ft is not None

            h = trg_ft.shape[-2]
            w = trg_ft.shape[-1]

            assert len(src_ft_list) == len(trg_ft_list) > 0
            src_ft = torch.cat(src_ft_list, dim=1)
            trg_ft = torch.cat(trg_ft_list, dim=1)
            src_ft = F.normalize(src_ft)
            trg_ft = F.normalize(trg_ft)

            if args.dataset_name == 'SPair71k':
                trg_bndbox = data['trg_bndbox']
                threshold = max(trg_bndbox[3] - trg_bndbox[1], trg_bndbox[2] - trg_bndbox[0])
            else:
                threshold = max(trg_img_size[0], trg_img_size[1])

            total = 0
            correct = 0

            for idx in range(len(data['src_kps'])):
                total += 1
                cat_total += 1
                all_total += 1
                src_point = data['src_kps'][idx]  # [w, h]
                trg_point = data['trg_kps'][idx]

                if not args.use_con:
                    cos_map = get_cosmap(src_ft, trg_ft, src_point[0], src_point[1])  # H, W
                    cos_map = cos_map.float().cpu().numpy()
                else:
                    cos_map_list = []
                    confidence_scores = []

                    # compute cosine map and confidence score for every feature map pair
                    for src_ft, trg_ft in zip(src_ft_list, trg_ft_list):
                        cos_map = get_cosmap(src_ft, trg_ft, src_point[0], src_point[1])
                        confidence_score = get_confidence_score(cos_map)
                        cos_map_list.append(cos_map)
                        confidence_scores.append(confidence_score)

                    confidence_scores = torch.cat(confidence_scores, dim=0)
                    norm_confidence_scores = torch.softmax(confidence_scores, dim=0)

                    # fuse cosine map via weighted sum
                    cos_map = torch.zeros([h, w], device=device)
                    for i in range(len(cos_map_list)):
                        cos_map += cos_map_list[i] * norm_confidence_scores[i]
                    cos_map = cos_map.cpu().numpy()

                max_yx = np.unravel_index(cos_map.argmax(), cos_map.shape)
                dist = ((max_yx[1] - trg_point[0]) ** 2 + (max_yx[0] - trg_point[1]) ** 2) ** 0.5

                if (dist / threshold) <= 0.1:
                    correct += 1
                    cat_correct += 1
                    all_correct += 1

            del src_ft, trg_ft

            cat_pck.append(correct / total)
        total_pck.extend(cat_pck)

        print(f'{cat} per image PCK@0.1: {np.mean(cat_pck) * 100:.2f}')
        print(f'{cat} per point PCK@0.1: {cat_correct / cat_total * 100:.2f}')

    print(f'All per image PCK@0.1: {np.mean(total_pck) * 100:.2f}')
    print(f'All per point PCK@0.1: {all_correct / all_total * 100:.2f}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Fuse2Match Evaluation Script')
    parser.add_argument('--model_names', type=str, nargs='+', default=['sd3', 'sd2', 'dinov2'])
    parser.add_argument('--dataset_name', type=str, default='SPair71k')
    parser.add_argument('--dataset_path', type=str, default='/root/autodl-fs/datasets/SPair-71k')

    parser.add_argument('--sd3_save_path', type=str, default='sd3')
    parser.add_argument('--sd3_img_size', type=int, default=[1024, 1024])
    parser.add_argument('--sd3_t', type=int, nargs='+', default=[721, 621, 521])
    parser.add_argument('--sd3_layers', type=int, nargs='+', default=[24, 25])
    parser.add_argument('--sd3_facets', type=str, nargs='+', default=['query', 'value'])

    parser.add_argument('--sd2_save_path', type=str, default='sd2')
    parser.add_argument('--sd2_img_size', type=int, nargs='+', default=[768, 768])
    parser.add_argument('--sd2_t', default=261, type=int)
    parser.add_argument('--up_ft_index', default=1, type=int)

    parser.add_argument('--dinov2_save_path', type=str, default='dinov2')
    parser.add_argument('--dinov2_img_size', type=int, default=[840, 840])
    parser.add_argument('--dinov2_size', type=str, default='large')

    parser.add_argument('--dinov1_save_path', type=str, default='dinov1')
    parser.add_argument('--dinov1_img_size', type=int, default=[224, 224])

    parser.add_argument('--siglip_save_path', type=str, default='siglip')
    parser.add_argument('--siglip_layers', type=int, nargs='+', default=[17])
    parser.add_argument('--siglip_size', type=str, default='large')

    parser.add_argument('--ensemble_size', default=8, type=int)
    parser.add_argument('--use_con', action='store_true')
    parser.add_argument('--load_from_local', action='store_true')
    parser.add_argument('--category', type=str, nargs='+', default=None)
    args = parser.parse_args()

    assert len(args.model_names) > 0
    for model_name in args.model_names:
        assert model_name in ['sd3', 'sd2', 'dinov1', 'dinov2', 'siglip']

    for facet in args.sd3_facets:
        assert facet in ['token', 'query', 'key', 'value', 'joint attn', 'self attn', 'cross attn']

    if len(args.model_names) == 1:
        args.use_con = False

    args.sd3_save_path = os.path.join(args.dataset_path, 'features', args.sd3_save_path)
    args.sd2_save_path = os.path.join(args.dataset_path, 'features', args.sd2_save_path)
    args.dinov2_save_path = os.path.join(args.dataset_path, 'features', args.dinov2_save_path)
    args.dinov1_save_path = os.path.join(args.dataset_path, 'features', args.dinov1_save_path)
    args.siglip_save_path = os.path.join(args.dataset_path, 'features', args.siglip_save_path)

    main(args)
