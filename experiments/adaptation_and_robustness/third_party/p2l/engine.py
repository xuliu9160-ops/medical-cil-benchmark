# ------------------------------------------
# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
# ------------------------------------------
# Modification:
# Added code for l2p implementation
# -- Jaeho Lee, dlwogh9344@khu.ac.kr
# ------------------------------------------
"""
Train and eval functions used in main.py
"""
import math
import sys
import os
import datetime
import json
from typing import Iterable
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset
import torch.distributed as dist

import numpy as np

from timm.utils import accuracy
from timm.optim import create_optimizer
from misc.metrics_compute import mAP, calculate_metrics
from misc.buffer import COCOBuffer
from misc.buffer_voc import VOCBuffer
from datasets import build_transform

from torchvision import transforms
import copy

import utils
from torch.optim.lr_scheduler import OneCycleLR
from torch.cuda.amp import autocast

def train_one_epoch(model: torch.nn.Module, original_model: torch.nn.Module, 
                    criterion, data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, 
                    set_training_mode=True, task_id=-1, class_mask=None, args=None, old_model=None,
                    low_range=0, high_range=80, logger=None, lr_scheduler = None, 
                    pseudo_label_thre=0):

    total_params = sum(p.numel() for p in model.parameters())
    learnable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info('number of all params:{}, requires_grad params:{}'.format(total_params, learnable_params))

    old_output = None
    model.train(set_training_mode)
    if original_model is not None:
        original_model.eval()

    if args.distributed and utils.get_world_size() > 1:
        data_loader.sampler.set_epoch(epoch)

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('loss', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    metric_logger.add_meter('cls_loss', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))

    header = f'Train: Epoch[{epoch+1:{int(math.log10(args.epochs))+1}}/{args.epochs}]'
    

    for input, target in metric_logger.log_every(data_loader, args.print_freq, header, logger):
        input = input.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        # calculate old output and assign pseudo label
        if (args.pseudo_label or args.use_kd) and old_model is not None:
             with torch.no_grad():
                old_output = old_model(input)
                if args.pseudo_label:
                    old_logits = old_output['logits']
                    old_logits = torch.sigmoid(old_logits)
                    target[:, :low_range][old_logits[:, :low_range] > pseudo_label_thre] = 1


        # with autocast():
        output = model(input)
        logits = output['logits']

        # here is the trick to mask out classes of non-current tasks
        if args.train_mask and class_mask is not None:
            if args.learn_new_logits == True:
                mask = [*range(low_range, 80)]
            else:
                mask = class_mask[task_id]
            not_mask = np.setdiff1d(np.arange(args.nb_classes), mask)
            not_mask = torch.tensor(not_mask, dtype=torch.int64).to(device)
            logits = logits.index_fill(dim=1, index=not_mask, value=float('-inf'))
        else:
            target = target[:, :high_range]
        
        
        # loss computation
        loss = criterion(logits, target) # base criterion (ASL loss)
        metric_logger.update(cls_loss=loss.item())

        if not math.isfinite(loss.item()):
            logger.info("loss is {}, stopping training".format(loss.item()))
            sys.exit(1)

        optimizer.zero_grad()
        loss.backward() 
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()

        torch.cuda.synchronize()
        metric_logger.update(loss=loss.item())
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        if lr_scheduler is not None:
            lr_scheduler.step()
        
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    logger.info("Averaged stats:{}".format(metric_logger))
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model: torch.nn.Module, original_model: torch.nn.Module, data_loader: dict, 
            device, low_range, high_range, task_id=-1, class_mask=None, args=None, logger=None, only_seen=False):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test: [Task {}]'.format(task_id)

    # switch to evaluation mode
    model.eval()
    if original_model is not None:
        original_model.eval()

    clip_classes = {
        'base': (0, args.base_classes),
        'seen': (0, high_range),
        'new': (low_range, high_range),
    }

    with torch.no_grad():
        for name, loader in data_loader.items():
            preds = []
            targets = []
            if 'train' in name:
                continue
            elif 'val' in name:
                name = name[len('val_'):]
                if only_seen and name != "seen":
                    continue
                for input, target in metric_logger.log_every(loader, args.print_freq, header, logger):
                    input = input.to(device, non_blocking=True)
                    target = target.to(device, non_blocking=True)

                    # compute output
                    output = model(input)
                    logits = output['logits']                 
         
                    if args.train_mask == False:
                        target = target[:, :high_range]

                    loss = criterion(logits, target)
                    metric_logger.meters['loss'].update(loss.item())
                    
                    clip_low, clip_high = clip_classes[name]
                    targets.append(target[:, clip_low:clip_high])
                    preds.append(logits[:, clip_low:clip_high])

                mAP_score_regular, score_regular = mAP(torch.cat(targets).cpu().numpy(),
                                                        torch.cat(preds).cpu().numpy())
                mean_p_c, mean_r_c, mean_f_c, precision_o, recall_o, f1_o = calculate_metrics(
                        torch.cat(preds).cpu(), torch.cat(targets).cpu(), thre=0.8)
                
                metric_logger.meters[f'mAP_{name}'].update(mAP_score_regular)
                metric_logger.meters[f'mean_p_c'].update(mean_p_c)
                metric_logger.meters[f'mean_r_c'].update(mean_r_c)
                metric_logger.meters[f'mean_f_c'].update(mean_f_c)
                metric_logger.meters[f'precision_o'].update(precision_o)
                metric_logger.meters[f'recall_o'].update(recall_o)
                metric_logger.meters[f'f1_o'].update(f1_o)

                logger.info('Task {task_id}: mAP_{name}: {mAP}'.format(task_id=task_id, name=name, mAP=mAP_score_regular))
                logger.info('current other metrics:, mean_p_c:{}, mean_r_c:{}, mean_f_c:{}, precision_o:{}, recall_o:{}, f1_o:{}'.format(
                    mean_p_c, mean_r_c, mean_f_c, precision_o, recall_o, f1_o
                ))

    for metric_name in ['mAP_seen', 'mAP_base', 'mAP_new']:
        if only_seen and metric_name != 'mAP_seen':
            continue
        logger.info('* {metric_name} {mAP.global_avg:.3f} loss {losses.global_avg:.3f}'
            .format(metric_name=metric_name, mAP=metric_logger.meters[metric_name], losses=metric_logger.meters['loss']))

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def train_and_evaluate(model: torch.nn.Module, model_without_ddp: torch.nn.Module, original_model: torch.nn.Module, 
                    criterion, data_loader: Iterable, optimizer: torch.optim.Optimizer, lr_scheduler, device: torch.device, 
                    class_mask=None, args=None, dataset_train=None, incremental_stages=None, log_writer=None, logger=None, 
                    mAP_list=[], metrics=[]):

    # maintain old model after each session
    old_model = None
    buffer = None
    ori_model_without_ddp = original_model if original_model else None

    if hasattr(args, "unfix_backbone") and args.unfix_backbone:
        for name, p in model.named_parameters():
            p.requires_grad = True

    for task_id in range(args.num_tasks):
        low_range, high_range = incremental_stages[task_id]

        # -------------------------------------------------
        #   before task
        # -------------------------------------------------

        # prepare current task train dataloader
        if args.dataset == "Split-CIFAR100":
            data_loader_train = data_loader[task_id]['train']
        else:
            dataset_train_cur = dataset_train[task_id]
            if args.rehearsal:
                if task_id == 0:
                    if args.dataset == "coco2014":
                        buffer = COCOBuffer(args)
                    elif args.dataset == "voc2007":
                        buffer = VOCBuffer(args)
                        
                elif task_id > 0:
                    dataset_train_cur = ConcatDataset([dataset_train_cur, buffer])

            sampler_train = torch.utils.data.DistributedSampler(dataset_train_cur, num_replicas=utils.get_world_size(), 
                                                                    rank=utils.get_rank(), shuffle=True)
            data_loader_train = torch.utils.data.DataLoader(
                    dataset_train_cur, sampler=sampler_train, batch_size=args.batch_size,
                    num_workers=args.num_workers, pin_memory=args.pin_mem,
                )
            buffer_length = len(buffer) if args.rehearsal else 0
            logger.info('Task {}: Train dataset length:{}, Buffer length:{}, Total:{}'.format(
                task_id, len(dataset_train[task_id]), buffer_length, len(dataset_train_cur)))
        
        # Base session
        # general prompt
        if task_id > 0:
            if args.fix_general_prompt:
                for n, p in model_without_ddp.named_parameters():
                    if not(n.startswith('fc')):
                        p.requires_grad = False
            else:
                for n, p in model_without_ddp.named_parameters():
                    if not(n.startswith('fc') or n.startswith('prompt_learner')):
                        p.requires_grad = False
        # task prompt
        if args.task_specific_prompt and args.fix_other_prompt:
            model_without_ddp.prompt_learner.freezeCtxVector(task_id=task_id)
        
        # class-wise prompt
        if args.class_specific_prompt and args.fix_other_prompt:
            model_without_ddp.prompt_learner.freezeCtxVector(class_mask=class_mask[task_id])
        
        if args.learnable_adapter:
            logger.info('Task {} Learnable params:'.format(task_id))
            for n, p in model.named_parameters():
                if 'adaptmlp' in n and int(n.split('.')[3]) >= 12-args.learnable_adapter:
                    p.requires_grad = True
                    logger.info(n)

        # Create new optimizer for each task to clear optimizer status
        if task_id > 0 and args.reinit_optimizer:
            args.weight_decay = 0.0 # no wd for after sessions
            optimizer = create_optimizer(args, model)
            if args.sched == 'cosine':
                lr_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)

        if args.sched == 'onecycle':
            lr_scheduler = OneCycleLR(optimizer, max_lr=args.lr, steps_per_epoch=len(data_loader_train), 
                                    epochs=args.epochs, pct_start=0.2)

        pseudo_label_thre = 0
        if args.pseudo_label and old_model:
            pseudo_label_thre = calculateThre(old_model, data_loader_train, low_range, logger, args)

        if args.train_mask:
            logger.info("class mask: {}".format(class_mask[task_id]))
        
        # -------------------------------------------------
        # train task
        # -------------------------------------------------
        for epoch in range(args.epochs):            
            train_stats = train_one_epoch(model=model, original_model=original_model, criterion=criterion, 
                                        data_loader=data_loader_train, optimizer=optimizer, 
                                        device=device, epoch=epoch, max_norm=args.clip_grad, 
                                        set_training_mode=True, task_id=task_id, class_mask=class_mask, args=args, 
                                        old_model=old_model, low_range=low_range, high_range=high_range, 
                                        logger=logger, lr_scheduler=lr_scheduler, pseudo_label_thre=pseudo_label_thre)
            
            if (epoch+1) % args.eval_freq == 0 and (epoch+1)!=args.epochs and utils.is_main_process(): 
                test_stats = evaluate(model_without_ddp, ori_model_without_ddp, data_loader=data_loader[task_id], device=device, 
                                    low_range=low_range, high_range=high_range, task_id=task_id, class_mask=None, 
                                    args=args, logger=logger, only_seen=args.only_seen or task_id == 0)
                
                log_writer.add_scalar(f"mAP_seen/{low_range}-{high_range}", test_stats['mAP_seen'], global_step=epoch)
                if not (args.only_seen or task_id == 0):
                    log_writer.add_scalar(f"mAP/{low_range}-{high_range}", test_stats['mAP_base'], global_step=epoch)
                    log_writer.add_scalar(f"mAP/{low_range}-{high_range}", test_stats['mAP_new'], global_step=epoch)
            
            if utils.is_main_process():
                log_writer.add_scalar(f"Loss_train/{low_range}-{high_range}", train_stats['loss'], global_step=epoch)
                
            dist.barrier()
        # todo construct dual net 

        # -------------------------------------------------
        #   after task
        # -------------------------------------------------
        # sample buffer on main process and other process load it
        if args.rehearsal:
            Path(os.path.join(args.output_dir, 'buffer')).mkdir(parents=True, exist_ok=True)
            buffer_path = os.path.join(args.output_dir, 'buffer/task{}_buffer.pth'.format(task_id))

            if utils.is_main_process():
                buffer.sample_dataset(model.module, dataset_train[task_id], args.anchors_per_cls, 
                                    low_range, high_range, args, method='icarl')
                utils.save_on_master(buffer, buffer_path)
            
            dist.barrier()
            if not utils.is_main_process():
                buffer = torch.load(buffer_path)
        
        if args.use_kd or args.pseudo_label:
            old_model = copy.deepcopy(model).eval()

            
                
        # -------------------------------------------------
        #   evaluate on main process
        # -------------------------------------------------
        if args.output_dir and utils.is_main_process():
            test_stats = evaluate(model_without_ddp, ori_model_without_ddp, data_loader=data_loader[task_id], device=device, 
                                    low_range=low_range, high_range=high_range, task_id=task_id, class_mask=None, 
                                    args=args, logger=logger, only_seen=args.only_seen or task_id == 0)
            # tensorboard
            
            log_writer.add_scalar("mAP/seen", test_stats['mAP_seen'], global_step=high_range)
            if not (args.only_seen or task_id == 0):
                log_writer.add_scalar("mAP/base", test_stats['mAP_base'], global_step=high_range)
                log_writer.add_scalar("mAP/new", test_stats['mAP_new'], global_step=high_range)

            # excel result
            mAP_list[(high_range-args.base_classes)//args.task_size] = test_stats['mAP_seen'] 
            for i, metric in enumerate(['mean_p_c', 'mean_r_c', 'mean_f_c', 'precision_o', 'recall_o', 'f1_o']):
                metrics[i] = test_stats[metric]

            # save checkpoint
            Path(os.path.join(args.output_dir, 'checkpoint')).mkdir(parents=True, exist_ok=True)
            checkpoint_path = os.path.join(args.output_dir, 'checkpoint/task{}_checkpoint.pth'.format(task_id))
            state_dict = {
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'args': args,
                    'mAP_list': mAP_list,
                }
            
            if args.sched is not None and args.sched != 'constant':
                state_dict['lr_scheduler'] = lr_scheduler.state_dict()
            
            utils.save_on_master(state_dict, checkpoint_path)
            if log_writer is not None:
                log_writer.flush()

        dist.barrier()
        
        if args.output_dir and utils.is_main_process():
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                **{f'test_{k}': v for k, v in test_stats.items()},
                'epoch': epoch,}
            with open(os.path.join(args.output_dir, '{}_stats.txt'.format(datetime.datetime.now().strftime('log_%Y_%m_%d_%H_%M'))), 'a') as f:
                f.write(json.dumps(log_stats) + '\n')


def calculateThre(old_model, train_loader, low_range, logger, args):
    logger.info('Start calculating pseudo label threshold') 
    if args.dataset == "voc2007":
        if args.base_classes == 10:
            target_label_num = 2 * low_range / 20
        elif args.base_classes == 4:
            target_label_num = 1 * low_range / 20
    elif args.dataset == "coco2014":
        target_label_num = 2.9 * low_range / 80
    old_logits_list = []
    targets_list = []
    for i, (image, target) in enumerate(train_loader):
        image = image.cuda(non_blocking=True)
        with torch.no_grad():
            old_output = old_model(image)
            old_logits_list.append(old_output['logits'])
            targets_list.append(target)
    
    old_logits = torch.concat(old_logits_list)
    targets = torch.concat(targets_list)

    _thre = 0.8
    times = 0
    while times < 500:
        old_sigmoid = torch.sigmoid(old_logits)
        num_pseudo_avg = (old_sigmoid > _thre).sum() / old_sigmoid.shape[0]
        logger.info('num_pseudo_avg{:.2f}'.format(num_pseudo_avg))
        if num_pseudo_avg > target_label_num + 0.1:
            _thre = min(0.999999, _thre+0.005)
        elif num_pseudo_avg < target_label_num - 0.1:
            _thre = max(0.0001, _thre-0.005)
        else:
            logger.info('Calculate Thre: {:.2f}'.format(_thre))
            logger.info('Calculate Average pseudo label: {:.2f}'.format(num_pseudo_avg))
            logger.info('Current Avg target num: {:.2f}'.format(targets.sum()/targets.shape[0]))

            return _thre

        times += 1
    raise Exception(f'Error! Calculate Pseudo Label timeout. Current thre:{_thre}, \
                    Average Numeber of PseudoLabel:{num_pseudo_avg}')