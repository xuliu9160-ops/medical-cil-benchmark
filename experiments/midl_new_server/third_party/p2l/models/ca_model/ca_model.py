import torch
from torch import nn
import copy
import timm

from functools import partial
import torch
import torch.nn as nn
import copy
from torch.nn import functional as F

from models.ca_model.vit_adapter_21k import VisionTransformer_adapter
from models.ca_p2l.clip.prompt_learner import cfgc, load_clip_to_cpu, TextEncoder, PromptLearner, load_clip_adapter_to_cpu
# todo create coco class name
# from utils.class_names import core50_classnames, domainnet_classnames, cddb_classnames


class CA_model(nn.Module):
    def __init__(self, args, classnames):
        super().__init__()
        # adapter parameters setting
        from easydict import EasyDict
        tuning_config = EasyDict(
            ffn_adapt=True,
            ffn_option="parallel",
            ffn_adapter_layernorm_option="none",
            ffn_adapter_init_option="lora",
            ffn_adapter_scalar="0.1",
            ffn_num=args.ffn_num,
            d_model=768,
            vpt_on=False,
            vpt_num=0,
            num_adapter_layers=args.num_adapter_layers
        )

        # fix model params except adapter inside
        cfg = cfgc()
        self.args = args
        
        # load 21k pretrained VIT model
        model = VisionTransformer_adapter(
                patch_size=16,
                embed_dim=args.embed_dim,
                depth=12,
                num_heads=12,
                mlp_ratio=4, 
                qkv_bias=True,
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                tuning_config=tuning_config,
                use_text_feature=args.use_text_feature,
                use_prompt_classify=args.use_prompt_classify,
                num_classes=len(classnames)
            )
        
        checkpoint_model=timm.create_model("vit_base_patch16_224_in21k", pretrained=True, num_classes=0)
        state_dict = checkpoint_model.state_dict()
        for key in list(state_dict.keys()):
            if 'qkv.weight' in key:
                qkv_weight = state_dict.pop(key)
                q_weight = qkv_weight[:768]
                k_weight = qkv_weight[768:768*2]
                v_weight = qkv_weight[768*2:]
                state_dict[key.replace('qkv.weight', 'q_proj.weight')] = q_weight
                state_dict[key.replace('qkv.weight', 'k_proj.weight')] = k_weight
                state_dict[key.replace('qkv.weight', 'v_proj.weight')] = v_weight
            elif 'qkv.bias' in key:
                qkv_bias = state_dict.pop(key)
                q_bias = qkv_bias[:768]
                k_bias = qkv_bias[768:768*2]
                v_bias = qkv_bias[768*2:]
                state_dict[key.replace('qkv.bias', 'q_proj.bias')] = q_bias
                state_dict[key.replace('qkv.bias', 'k_proj.bias')] = k_bias
                state_dict[key.replace('qkv.bias', 'v_proj.bias')] = v_bias
        for key in list(state_dict.keys()):
            if 'mlp.fc' in key:
                fc_weight = state_dict.pop(key)
                state_dict[key.replace('mlp.', '')] = fc_weight

        msg = model.load_state_dict(state_dict, strict=False)
        print(msg)

        for name, p in model.named_parameters():
            if name in msg.missing_keys:
                p.requires_grad = True
            else:
                p.requires_grad = False 
        
        self.convnet = model
        
        if args.use_text_feature:
            clip_model_adapter = load_clip_adapter_to_cpu(cfg, tuning_config=tuning_config, 
                                                        use_text_feature=args.use_text_feature, use_prompt_classify = args.use_prompt_classify,
                                                        num_classes=len(classnames))
            self.prompt_learner = PromptLearner(cfg, classnames, clip_model_adapter, args=args)
            self.tokenized_prompts = self.prompt_learner.tokenized_prompts
            self.text_encoder = TextEncoder(clip_model_adapter)

            self.text_proj = nn.Linear(512, 768, bias=False)
            for n, p in self.text_encoder.named_parameters():
                p.requires_grad = False
        
        self.fc = normalLinear(768, len(classnames))
    

    def forward(self, image):
        if self.args.use_text_feature:
            prompts = self.prompt_learner()
            tokenized_prompts = self.tokenized_prompts
            text_features = self.text_encoder(prompts, tokenized_prompts)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            text_features = self.text_proj(text_features)
            text_features = text_features.unsqueeze(0).expand(image.shape[0], -1, -1)

            image_features = self.convnet(image, text_features, insert_layer=self.args.text_insert_layer)
        else:
            image_features = self.convnet(image)

        out = self.fc(image_features)

        if self.args.use_text_feature and self.args.use_prompt_classify:
            diag_mask = torch.eye(out['logits'].size(1)).unsqueeze(0).repeat(out['logits'].size(0),1,1).cuda()
            out['logits'] = (out['logits']*diag_mask).sum(-1)

        out.update({"features": image_features})

        return out
    

class normalLinear(nn.Linear):
    def forward(self, input):
        out = F.linear(input, self.weight, self.bias)
        return {'logits': out}
    