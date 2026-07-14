"""
train_lite.py with Normalized Reconstruction Loss + Uncertainty Weighting + Modality Attention

主要改进：
1. 添加了重构损失归一化（消除维度影响）
2. 添加了不确定性自动加权（自动学习最优权重）
3. 保持了早停功能和其他原有功能
4. 新增：模态注意力加权融合（用于行为学预测）
"""

from .model_lite import *
from .utils import *
from MultiOmicsPredictor.utils import correye
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data_utils

import os
import platform
import time
from datetime import datetime
import re
from collections import OrderedDict
import json

import numpy as np
from scipy.io import loadmat, savemat
from scipy.spatial.distance import cdist as scipy_cdist



def train_network(
    trainpath_list,
    training_params,
    trainthreads=16,
    display_epochs=20,
    checkpoint_epochs=0,
    output_file_prefix="wdxcjnb",
    extra_trainrecord_dict={},
    early_stopping=False,
    early_stopping_patience=50,
    early_stopping_min_delta=1e-6,
):
    """
    JOINT ONLY 训练函数
    
    改进：
        - 添加了重构损失归一化
        - 添加了不确定性自动加权
        - 保持了早停功能
        - 新增：模态注意力加权融合
    
    参数（可选）:
        use_normalized_recon: 是否使用归一化重构损失（默认True）
        use_uncertainty_weighting: 是否使用不确定性加权（默认True）
        use_modality_attention: 是否使用模态注意力（默认True）
        attention_temperature: 注意力温度参数（默认1.0）
    """

    tp = trainpath_list[0]
    conn_names = tp["conn_names"]
    M = len(conn_names)

    # ===== device / threads =====
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        torch.set_num_threads(int(trainthreads))

    # ===== 训练超参 =====
    latentsize = int(training_params.get("latentsize"))
    hiddenlayers = training_params.get("hiddenlayersizes") or training_params.get("hiddenlayers")
    dropout = float(training_params.get("dropout"))

    lr = float(training_params.get("learningrate", training_params.get("learning_rate", 1e-3)))
    nbepochs = int(training_params.get("nbepochs", training_params.get("epochs", 200)))

    recon_weight = float(training_params.get("recon_weight"))
    latent_sim_weight = float(training_params.get("latent_sim_weight"))
    contrastive_weight = float(training_params.get("contrastive_weight"))
    optimizer_name = str(training_params.get("optimizer_name", "adam")).lower()
    weight_decay = float(training_params.get("weight_decay", training_params.get("adam_decay")))
    pairwise_latentsim = bool(training_params.get("pairwise_latentsim"))
    behavior_weight = float(training_params.get("behavior_loss_weight"))
    
    # ========== 归一化和不确定性加权的开关 ==========
    use_normalized_recon = bool(training_params.get("use_normalized_recon", True))
    use_uncertainty_weighting = bool(training_params.get("use_uncertainty_weighting", True))
    
    print("\n" + "="*70)
    print("Reconstruction Loss Configuration:")
    print("="*70)
    print(f"  Normalized Reconstruction: {use_normalized_recon}")
    print(f"  Uncertainty Weighting:     {use_uncertainty_weighting}")
    print("="*70 + "\n")

    # ===== build net =====
    coencoder_size_list = [tp["input_dim_dict"][name] for name in conn_names]
    net = MultiOmicsPredictor(
        coencoder_size_list,
        latentsize=latentsize,
        hiddenlayers=hiddenlayers,
        dropout=dropout,
        latent_activation=training_params.get("latent_activation"),
        latent_normalize=training_params.get("latent_normalize"),
        dropout_final_layer=training_params.get("dropout_final_layer"),
        linear_include_bias=training_params.get("linear_include_bias"),
        behavior_out_dim=training_params.get("behavior_out_dim"),
        # ========== 新增：模态注意力参数 ==========
        use_modality_attention=training_params.get("use_modality_attention", True),
        attention_temperature=training_params.get("attention_temperature", 1.0),
    )

    net = net.to(device)
    
    # ========== 打印模态注意力配置 ==========
    if net.use_modality_attention:
        print("="*70)
        print("Modality Attention Configuration:")
        print("="*70)
        print(f"  Use Modality Attention: {net.use_modality_attention}")
        print(f"  Attention Temperature:  {net.attention_temperature}")
        print(f"  Number of Modalities:   {net.num_modalities}")
        print("="*70 + "\n")
    
    # ========== 创建基于Loss的动态权重模块 ==========
    weight_adjuster = None
    dynamic_weight_mode = str(training_params.get("dynamic_weight_mode", "linear"))
    
    if use_uncertainty_weighting:
        weight_adjuster = LossBasedDynamicWeights(
            M, 
            mode=dynamic_weight_mode,
            alpha=0.9,
            update_interval=1
        )

    # ========== 优化器 ==========
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError("Unknown optimizer_name=%s" % (optimizer_name))

    trainloader = tp["trainloader"]
    valloader = tp["valloader"]
    testloader = tp.get("testloader", None)
    
    # ========== 计算各模态的统计信息 ==========
    modality_stds = None
    if use_normalized_recon:
        print("Computing modality statistics for normalization...")
        modality_stds = []
        
        for i in range(M):
            all_data = []
            for batch in trainloader:
                x_i = batch[i]
                if torch.is_tensor(x_i):
                    all_data.append(x_i.cpu().numpy())
                else:
                    all_data.append(np.array(x_i))
            
            data = np.concatenate(all_data, axis=0)
            std = float(np.std(data))
            modality_stds.append(std)
            
            print(f"  Modal {i} ({conn_names[i]:15s}): "
                  f"shape={data.shape}, std={std:.6f}")
        
        modality_stds = torch.tensor(modality_stds, device=device, dtype=torch.float32)
        print("Modality statistics computed.\n")

    def _to_dev(x):
        if x is None:
            return None
        if not torch.is_tensor(x):
            x = torch.tensor(x, dtype=torch.float32)
        return x.to(device, non_blocking=True)

    def _pearson_mean(yhat, y, eps=1e-12):
        """计算 Pearson 相关系数（按列平均）"""
        yhat = yhat - yhat.mean(dim=0, keepdim=True)
        y = y - y.mean(dim=0, keepdim=True)

        yhat_std = torch.sqrt(torch.sum(yhat ** 2, dim=0) + eps)
        y_std = torch.sqrt(torch.sum(y ** 2, dim=0) + eps)

        mask = (yhat_std > eps) & (y_std > eps)

        num = torch.sum(yhat * y, dim=0)
        r = torch.zeros_like(num)
        r[mask] = num[mask] / (yhat_std[mask] * y_std[mask] + eps)

        return torch.mean(r)

    def _r2_mean(yhat, y, eps=1e-12):
        """计算 R² 系数（按列平均）"""
        ss_res = torch.sum((y - yhat) ** 2, dim=0)
        ss_tot = torch.sum((y - y.mean(dim=0, keepdim=True)) ** 2, dim=0)

        mask = ss_tot > eps
        r2 = torch.zeros_like(ss_tot)
        r2[mask] = 1.0 - ss_res[mask] / (ss_tot[mask] + eps)

        return torch.mean(r2)

    # ========== 初始化早停器 ==========
    early_stopper = None
    if early_stopping:
        early_stopper = EarlyStopping(
            patience=early_stopping_patience,
            min_delta=early_stopping_min_delta,
            verbose=True
        )
        print(f"[Early Stopping] Enabled with patience={early_stopping_patience}")

    # ===== record buffers =====
    loss_train = np.full(nbepochs, np.nan, dtype=float)
    loss_val = np.full(nbepochs, np.nan, dtype=float)
    loss_test = np.full(nbepochs, np.nan, dtype=float)

    loss_train_recon = np.full(nbepochs, np.nan, dtype=float)
    loss_train_latentsim = np.full(nbepochs, np.nan, dtype=float)
    loss_train_contrast = np.full(nbepochs, np.nan, dtype=float)
    loss_train_behavior = np.full(nbepochs, np.nan, dtype=float)

    loss_val_recon = np.full(nbepochs, np.nan, dtype=float)
    loss_val_latentsim = np.full(nbepochs, np.nan, dtype=float)
    loss_val_contrast = np.full(nbepochs, np.nan, dtype=float)
    loss_val_behavior = np.full(nbepochs, np.nan, dtype=float)

    loss_test_recon = np.full(nbepochs, np.nan, dtype=float)
    loss_test_latentsim = np.full(nbepochs, np.nan, dtype=float)
    loss_test_contrast = np.full(nbepochs, np.nan, dtype=float)
    loss_test_behavior = np.full(nbepochs, np.nan, dtype=float)

    train_behavior_mse = np.full(nbepochs, np.nan, dtype=float)
    train_behavior_pearson = np.full(nbepochs, np.nan, dtype=float)
    train_behavior_r2 = np.full(nbepochs, np.nan, dtype=float)

    val_behavior_mse = np.full(nbepochs, np.nan, dtype=float)
    val_behavior_pearson = np.full(nbepochs, np.nan, dtype=float)
    val_behavior_r2 = np.full(nbepochs, np.nan, dtype=float)

    test_behavior_mse = np.full(nbepochs, np.nan, dtype=float)
    test_behavior_pearson = np.full(nbepochs, np.nan, dtype=float)
    test_behavior_r2 = np.full(nbepochs, np.nan, dtype=float)
    
    # ========== 记录各模态的详细loss和权重 ==========
    modal_loss_train = np.full((M, nbepochs), np.nan, dtype=float)
    modal_loss_val = np.full((M, nbepochs), np.nan, dtype=float)
    modal_weights_train = np.full((M, nbepochs), np.nan, dtype=float)
    
    # ========== 新增：记录模态注意力权重历史 ==========
    modality_attention_history = np.full((M, nbepochs), np.nan, dtype=float)

    # ===== filenames =====
    data_string = tp.get("data_string", "data")
    timestamp_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
    recordfile = "%s_trainrecord_%s_%s.mat" % (output_file_prefix, data_string, timestamp_suffix)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_dir = os.path.join(base_dir, "model_dict", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    checkpoint_base = os.path.join(ckpt_dir, "%s_chkpt_%s_%s" % (output_file_prefix, data_string, timestamp_suffix))
    starttime = time.time()
    timestamp_last_display = starttime

    best_val_loss = np.inf
    best_epoch = -1
    epoch_time_sec = np.full(nbepochs, np.nan, dtype=float)

    model_dir = os.path.join(os.path.dirname(__file__), "model_dict")
    os.makedirs(model_dir, exist_ok=True)
    best_model_file = os.path.join(model_dir, "%s_best_%s.pt" % (output_file_prefix, data_string))
    best_state_dict = None

    # =========================================================
    # 主训练循环
    # =========================================================
    for epoch in range(nbepochs):
        t_ep0 = time.time()

        net.train()
        batch_total = []
        batch_recon = []
        batch_latentsim = []
        batch_contrast = []
        batch_beh = []

        batch_train_beh_mse = []
        batch_train_beh_pr = []
        batch_train_beh_r2 = []
        
        # ========== 记录各模态loss ==========
        batch_modal_losses = [[] for _ in range(M)]
        batch_modal_weights = [[] for _ in range(M)]

        for batch in trainloader:
            if (not isinstance(batch, (tuple, list))) or (len(batch) not in (M, M + 1)):
                raise RuntimeError("Train batch must be (x1,...,xM[, y]) with M=%d, but got len=%s" % (M, str(len(batch))))

            x_list = [_to_dev(batch[i]) for i in range(M)]
            yb = _to_dev(batch[-1]) if (len(batch) == M + 1) else None

            optimizer.zero_grad(set_to_none=True)

            # ===== 1) recon + collect z =====
            z_list = []
            xhat_list = []

            for i in range(M):
                z_i, xhat_i = net(x_list[i], i, i)
                z_list.append(z_i)
                xhat_list.append(xhat_i)
            
            # ========== 计算重构损失（归一化 + 不确定性加权）==========
            if use_normalized_recon and modality_stds is not None:
                modal_recon_losses = []
                for i in range(M):
                    loss_i = normalized_recon_loss(xhat_list[i], x_list[i], modality_stds[i])
                    modal_recon_losses.append(loss_i)
                    batch_modal_losses[i].append(loss_i.item())
                
                if use_uncertainty_weighting and weight_adjuster is not None:
                    current_losses = [l.item() for l in modal_recon_losses]
                    current_weights = weight_adjuster.update(current_losses)
                    recon = sum(w * l for w, l in zip(current_weights, modal_recon_losses))
                    for i in range(M):
                        batch_modal_weights[i].append(current_weights[i])
                else:
                    recon = sum(modal_recon_losses)
                    for i in range(M):
                        batch_modal_weights[i].append(1.0)
            else:
                recon = x_list[0].new_tensor(0.0)
                for i in range(M):
                    loss_i = F.mse_loss(xhat_list[i], x_list[i])
                    recon = recon + loss_i
                    batch_modal_losses[i].append(loss_i.item())
                    batch_modal_weights[i].append(1.0)

            # ===== 2) latentsim (align) =====
            if (latent_sim_weight > 0.0) and (M > 1):
                if not pairwise_latentsim:
                    z_mean = torch.stack(z_list, dim=0).mean(dim=0)
                    latentsim = z_list[0].new_tensor(0.0)
                    for z in z_list:
                        latentsim = latentsim + F.mse_loss(z, z_mean)
                    latentsim = latentsim / float(M)
                else:
                    latentsim = z_list[0].new_tensor(0.0)
                    cnt = 0
                    for i in range(M):
                        for j in range(i + 1, M):
                            latentsim = latentsim + F.mse_loss(z_list[i], z_list[j])
                            cnt += 1
                    latentsim = latentsim / float(max(1, cnt))
            else:
                latentsim = z_list[0].new_tensor(0.0)

            # ===== 3) sample-level contrastive loss =====
            if (contrastive_weight > 0.0) and (M > 1):
                # 使用模态注意力加权融合
                if hasattr(net, 'fuse_latents') and net.use_modality_attention:
                    z_fused = net.fuse_latents(z_list)
                else:
                    z_fused = torch.stack(z_list, dim=0).mean(dim=0)
                
                batch_size = z_fused.shape[0]
                temperature = 0.5
                z_norm = F.normalize(z_fused, p=2, dim=1)
                sim_matrix = torch.mm(z_norm, z_norm.t()) / temperature
                labels = torch.arange(batch_size, device=z_fused.device)
                conloss = F.cross_entropy(sim_matrix, labels)
            else:
                conloss = z_list[0].new_tensor(0.0)

            # ===== 4) behavior =====
            if (behavior_weight > 0.0) and (yb is not None):
                # ========== 使用模态注意力加权融合 ==========
                if hasattr(net, 'fuse_latents') and net.use_modality_attention:
                    z_fused = net.fuse_latents(z_list)
                else:
                    z_fused = torch.stack(z_list, dim=0).mean(dim=0)

                y_hat = None
                if getattr(net, "behavior_head", None) is not None:
                    y_hat = net.behavior_head(z_fused)
                elif hasattr(net, "predict_behavior"):
                    y_hat = net.predict_behavior(z_fused)

                if y_hat is not None:
                    beh_loss = F.mse_loss(y_hat, yb)
                    batch_train_beh_mse.append(float(beh_loss.cpu().item()))
                    batch_train_beh_pr.append(float(_pearson_mean(y_hat, yb).cpu().item()))
                    batch_train_beh_r2.append(float(_r2_mean(y_hat, yb).cpu().item()))
                else:
                    beh_loss = z_list[0].new_tensor(0.0)
            else:
                beh_loss = z_list[0].new_tensor(0.0)


            # ===== total =====
            loss = (recon_weight * recon) + (latent_sim_weight * latentsim) + (contrastive_weight * conloss) + (behavior_weight * beh_loss) 
            
            loss.backward()
            optimizer.step()

            batch_total.append(float(loss.detach().cpu().item()))
            batch_recon.append(float(recon.detach().cpu().item()))
            batch_latentsim.append(float(latentsim.detach().cpu().item()))
            batch_contrast.append(float(conloss.detach().cpu().item()))
            batch_beh.append(float(beh_loss.detach().cpu().item()))

        loss_train[epoch] = float(np.mean(batch_total)) if batch_total else np.nan
        loss_train_recon[epoch] = float(np.mean(batch_recon)) if batch_recon else np.nan
        loss_train_latentsim[epoch] = float(np.mean(batch_latentsim)) if batch_latentsim else np.nan
        loss_train_contrast[epoch] = float(np.mean(batch_contrast)) if batch_contrast else np.nan
        loss_train_behavior[epoch] = float(np.mean(batch_beh)) if batch_beh else np.nan

        train_behavior_mse[epoch] = float(np.mean(batch_train_beh_mse)) if batch_train_beh_mse else np.nan
        train_behavior_pearson[epoch] = float(np.mean(batch_train_beh_pr)) if batch_train_beh_pr else np.nan
        train_behavior_r2[epoch] = float(np.mean(batch_train_beh_r2)) if batch_train_beh_r2 else np.nan
        
        # ========== 记录各模态loss和权重 ==========
        for i in range(M):
            if batch_modal_losses[i]:
                modal_loss_train[i, epoch] = float(np.mean(batch_modal_losses[i]))
            if batch_modal_weights[i]:
                modal_weights_train[i, epoch] = float(np.mean(batch_modal_weights[i]))
        
        # ========== 新增：记录模态注意力权重 ==========
        if net.use_modality_attention:
            with torch.no_grad():
                attn_weights = net.get_attention_weights().cpu().numpy()
                for i in range(M):
                    modality_attention_history[i, epoch] = attn_weights[i]

        # =========================================================
        # Validation
        # =========================================================
        net.eval()
        vlosses = []
        v_recon_list = []
        v_latentsim_list = []
        v_contrast_list = []
        v_beh_list = []

        v_mse_list = []
        v_pr_list = []
        v_r2_list = []
        
        # ========== 验证时的模态loss ==========
        val_modal_losses = [[] for _ in range(M)]

        with torch.no_grad():
            for batch in valloader:
                if (not isinstance(batch, (tuple, list))) or (len(batch) not in (M, M + 1)):
                    raise RuntimeError("Val batch must be (x1,xM[, y]) with M=%d, but got len=%s" % (M, str(len(batch))))

                x_list = [_to_dev(batch[i]) for i in range(M)]
                yb = _to_dev(batch[-1]) if (len(batch) == M + 1) else None

                z_list = []
                xhat_list = []

                for i in range(M):
                    z_i, xhat_i = net(x_list[i], i, i)
                    z_list.append(z_i)
                    xhat_list.append(xhat_i)
                
                # ========== 验证时的重构损失（与训练一致）==========
                if use_normalized_recon and modality_stds is not None:
                    modal_recon_losses = []
                    for i in range(M):
                        loss_i = normalized_recon_loss(xhat_list[i], x_list[i], modality_stds[i])
                        modal_recon_losses.append(loss_i)
                        val_modal_losses[i].append(loss_i.item())
                    
                    if use_uncertainty_weighting and weight_adjuster is not None:
                        current_weights = weight_adjuster.get_weights()
                        recon = sum(w * l for w, l in zip(current_weights, modal_recon_losses))
                    else:
                        recon = sum(modal_recon_losses)
                else:
                    recon = x_list[0].new_tensor(0.0)
                    for i in range(M):
                        loss_i = F.mse_loss(xhat_list[i], x_list[i])
                        recon = recon + loss_i
                        val_modal_losses[i].append(loss_i.item())
        
                if (latent_sim_weight > 0.0) and (M > 1):
                    if not pairwise_latentsim:
                        z_mean = torch.stack(z_list, dim=0).mean(dim=0)
                        latentsim = z_list[0].new_tensor(0.0)
                        for z in z_list:
                            latentsim = latentsim + F.mse_loss(z, z_mean)
                        latentsim = latentsim / float(M)
                    else:
                        latentsim = z_list[0].new_tensor(0.0)
                        cnt = 0
                        for i in range(M):
                            for j in range(i + 1, M):
                                latentsim = latentsim + F.mse_loss(z_list[i], z_list[j])
                                cnt += 1
                        latentsim = latentsim / float(max(1, cnt))
                else:
                    latentsim = z_list[0].new_tensor(0.0)

                if (contrastive_weight > 0.0) and (M > 1):
                    # 使用模态注意力加权融合
                    if hasattr(net, 'fuse_latents') and net.use_modality_attention:
                        z_fused_val = net.fuse_latents(z_list)
                    else:
                        z_fused_val = torch.stack(z_list, dim=0).mean(dim=0)
                    
                    batch_size = z_fused_val.shape[0]
                    temperature = 0.5
                    z_norm = F.normalize(z_fused_val, p=2, dim=1)
                    sim_matrix = torch.mm(z_norm, z_norm.t()) / temperature
                    labels = torch.arange(batch_size, device=z_fused_val.device)
                    conloss = F.cross_entropy(sim_matrix, labels)
                else:
                    conloss = z_list[0].new_tensor(0.0)

                if (behavior_weight > 0.0) and (yb is not None):
                    # ========== 使用模态注意力加权融合 ==========
                    if hasattr(net, 'fuse_latents') and net.use_modality_attention:
                        z_fused = net.fuse_latents(z_list)
                    else:
                        z_fused = torch.stack(z_list, dim=0).mean(dim=0)
                        
                    if hasattr(net, "predict_behavior"):
                        y_hat = net.predict_behavior(z_fused)
                    elif hasattr(net, "behavior_head"):
                        y_hat = net.behavior_head(z_fused)
                    else:
                        y_hat = None

                    if y_hat is not None:
                        beh_loss = F.mse_loss(y_hat, yb)
                        v_mse_list.append(float(beh_loss.cpu().item()))
                        v_pr_list.append(float(_pearson_mean(y_hat, yb).cpu().item()))
                        v_r2_list.append(float(_r2_mean(y_hat, yb).cpu().item()))
                    else:
                        beh_loss = z_list[0].new_tensor(0.0)
                else:
                    beh_loss = z_list[0].new_tensor(0.0)

                vloss = (recon_weight * recon) + (latent_sim_weight * latentsim) + (contrastive_weight * conloss) + (behavior_weight * beh_loss) 

                v_recon_list.append(float(recon.cpu().item()))
                v_latentsim_list.append(float(latentsim.cpu().item()))
                v_contrast_list.append(float(conloss.cpu().item()))
                v_beh_list.append(float(beh_loss.cpu().item()))
                vlosses.append(float(vloss.cpu().item()))

        loss_val[epoch] = float(np.mean(vlosses)) if vlosses else np.nan
        loss_val_recon[epoch] = float(np.mean(v_recon_list)) if v_recon_list else np.nan
        loss_val_latentsim[epoch] = float(np.mean(v_latentsim_list)) if v_latentsim_list else np.nan
        loss_val_contrast[epoch] = float(np.mean(v_contrast_list)) if v_contrast_list else np.nan
        loss_val_behavior[epoch] = float(np.mean(v_beh_list)) if v_beh_list else np.nan

        val_behavior_mse[epoch] = float(np.mean(v_mse_list)) if v_mse_list else np.nan
        val_behavior_pearson[epoch] = float(np.mean(v_pr_list)) if v_pr_list else np.nan
        val_behavior_r2[epoch] = float(np.mean(v_r2_list)) if v_r2_list else np.nan
        
        # ========== 记录验证时的模态loss ==========
        for i in range(M):
            if val_modal_losses[i]:
                modal_loss_val[i, epoch] = float(np.mean(val_modal_losses[i]))

        epoch_time_sec[epoch] = time.time() - t_ep0

        # ========== save best model ==========
        if loss_val[epoch] < best_val_loss:
            best_val_loss = loss_val[epoch]
            best_epoch = epoch
            best_state_dict = {k: v.cpu().clone() for k, v in net.state_dict().items()}
            
            # ========== 保存动态权重 ==========
            if use_uncertainty_weighting and weight_adjuster is not None:
                best_state_dict['dynamic_weights'] = weight_adjuster.get_weights()
                best_state_dict['loss_ema'] = weight_adjuster.get_loss_ema()

        # ========== 打印各模态的详细信息 ==========
        if (epoch + 1) % display_epochs == 0 or epoch == 0:
            elapsed = time.time() - starttime
            print(f"\n{'='*70}")
            print(f"Epoch {epoch+1}/{nbepochs} | Time: {elapsed:.1f}s")
            print(f"{'='*70}")
            print(f"Train Loss: {loss_train[epoch]:.6f} | Val Loss: {loss_val[epoch]:.6f} | Best: {best_val_loss:.6f} @{best_epoch+1}")

            # ========== 新增：先打印各损失项分解（train/val） ==========
            print(f"\n{'Loss Breakdown (Train/Val)':^70}")
            print(f"{'-'*70}")
            print(f"{'Component':<18} | {'Train':>15} | {'Val':>15}")
            print(f"{'-'*70}")
            print(f"{'Recon':<18} | {loss_train_recon[epoch]:>15.6f} | {loss_val_recon[epoch]:>15.6f}")
            print(f"{'LatentSim':<18} | {loss_train_latentsim[epoch]:>15.6f} | {loss_val_latentsim[epoch]:>15.6f}")
            print(f"{'Contrastive':<18} | {loss_train_contrast[epoch]:>15.6f} | {loss_val_contrast[epoch]:>15.6f}")
            print(f"{'Behavior':<18} | {loss_train_behavior[epoch]:>15.6f} | {loss_val_behavior[epoch]:>15.6f}")
            print(f"{'-'*70}")

            # 打印各模态详细信息
            if use_normalized_recon or use_uncertainty_weighting:
                print(f"\n{'Modal Details':^70}")
                print(f"{'-'*70}")
                print(f"{'Modal':<15} | {'Train Loss':>12} | {'Val Loss':>12} | {'Weight':>10}")
                print(f"{'-'*70}")
                for i in range(M):
                    modal_name = conn_names[i][:12]
                    train_l = modal_loss_train[i, epoch]
                    val_l = modal_loss_val[i, epoch]
                    weight = modal_weights_train[i, epoch]

                    print(f"{modal_name:<15} | {train_l:>12.6f} | {val_l:>12.6f} | {weight:>10.4f}")
                print(f"{'-'*70}")

            # ========== 新增：打印模态注意力权重 ==========
            if net.use_modality_attention:
                print(f"\n{'Modality Attention Weights':^70}")
                print(f"{'-'*70}")
                with torch.no_grad():
                    attn_weights = net.get_attention_weights().detach().cpu().numpy()
                sorted_idx = attn_weights.argsort()[::-1]
                # 动态计算列宽，保证对齐
                name_w = max(len(n) for n in conn_names)
                rank_w = len(str(M))
                bar_len = 24  # 条形图长度（你可以调大/调小）
                for rank, idx in enumerate(sorted_idx, start=1):
                    w = float(attn_weights[idx])
                    bar = "█" * int(w * bar_len)  # 用 ASCII，避免终端字符宽度问题
                    print(f"  {rank:>{rank_w}d}. {conn_names[idx]:<{name_w}s} : {w:>6.4f} ({w*100:>5.1f}%) {bar}")
                print(f"{'-'*70}")

            # ========== 打印行为学预测指标 ==========
            if behavior_weight > 0 and net.behavior_head is not None:
                print(f"\n{'Behavior Prediction Metrics':^70}")
                print(f"{'-'*70}")
                print(f"{'Metric':<20} | {'Train':>15} | {'Val':>15}")
                print(f"{'-'*70}")
                print(f"{'MSE':<20} | {train_behavior_mse[epoch]:>15.6f} | {val_behavior_mse[epoch]:>15.6f}")
                print(f"{'Pearson r':<20} | {train_behavior_pearson[epoch]:>15.6f} | {val_behavior_pearson[epoch]:>15.6f}")
                print(f"{'R²':<20} | {train_behavior_r2[epoch]:>15.6f} | {val_behavior_r2[epoch]:>15.6f}")
                print(f"{'-'*70}")

            print(f"{'='*70}\n")


        # ========== early stopping check ==========
        if early_stopper is not None:
            if early_stopper(loss_val[epoch], epoch):
                print(f"\n[Early Stopping] Training stopped at epoch {epoch+1}")
                loss_train = loss_train[:epoch+1]
                loss_val = loss_val[:epoch+1]
                break

    # ========== 测试集评估（使用最佳模型）==========
    if best_state_dict is not None:
        net.load_state_dict({k: v for k, v in best_state_dict.items() 
                            if not k.startswith(('dynamic_weights', 'loss_ema'))})
        
        if use_uncertainty_weighting and weight_adjuster is not None:
            if 'dynamic_weights' in best_state_dict:
                weight_adjuster.weights = best_state_dict['dynamic_weights']
            if 'loss_ema' in best_state_dict:
                weight_adjuster.loss_ema = best_state_dict['loss_ema']
        
        net = net.to(device)

    # ========== 测试集评估 ==========
    best_test_loss = np.nan
    best_test_recon = np.nan
    best_test_latentsim = np.nan
    best_test_contrast = np.nan
    best_test_behavior = np.nan
    best_test_beh_mse = np.nan
    best_test_beh_pearson = np.nan
    best_test_beh_r2 = np.nan
    
    if testloader is not None:
        print("\n" + "="*70)
        print("EVALUATING ON TEST SET (with best model)")
        print("="*70)
        
        net.eval()
        test_recon_losses = []
        test_latentsim_losses = []
        test_contrast_losses = []
        test_behavior_losses = []
        
        test_y_true_list = []
        test_y_pred_list = []
        
        with torch.no_grad():
            for batch in testloader:
                x_list = [_to_dev(batch[i]) for i in range(M)]
                y_behav = _to_dev(batch[M]) if len(batch) > M else None
                
                z_list = []
                yhat_list = []
                for i in range(M):
                    z_i, yhat_i = net(x_list[i], encoder_index=i, decoder_index=i)
                    z_list.append(z_i)
                    yhat_list.append(yhat_i)
                
                batch_recon = 0.0
                for i in range(M):
                    if use_normalized_recon and modality_stds is not None:
                        loss_i = normalized_recon_loss(yhat_list[i], x_list[i], modality_stds[i])
                    else:
                        loss_i = F.mse_loss(yhat_list[i], x_list[i])
                    batch_recon += loss_i.item()
                test_recon_losses.append(batch_recon)
                
                if latent_sim_weight > 0:
                    if pairwise_latentsim:
                        sim_loss = 0.0
                        count = 0
                        for i in range(M):
                            for j in range(i+1, M):
                                sim_loss += F.mse_loss(z_list[i], z_list[j]).item()
                                count += 1
                        sim_loss = sim_loss / count if count > 0 else 0.0
                    else:
                        z_mean = torch.stack(z_list, dim=0).mean(dim=0)
                        sim_loss = sum(F.mse_loss(z_i, z_mean).item() for z_i in z_list) / M
                    test_latentsim_losses.append(sim_loss)
                else:
                    test_latentsim_losses.append(0.0)
                
                if contrastive_weight > 0:
                    test_contrast_losses.append(0.0)
                else:
                    test_contrast_losses.append(0.0)
                
                # 行为学预测损失
                if behavior_weight > 0 and y_behav is not None and net.behavior_head is not None:
                    # ========== 使用模态注意力加权融合 ==========
                    if hasattr(net, 'fuse_latents') and net.use_modality_attention:
                        z_fused = net.fuse_latents(z_list)
                    else:
                        z_fused = torch.stack(z_list, dim=0).mean(dim=0)
                        
                    y_pred = net.predict_behavior(z_fused)
                    behav_loss = F.mse_loss(y_pred, y_behav).item()
                    test_behavior_losses.append(behav_loss)
                    
                    test_y_true_list.append(y_behav.cpu())
                    test_y_pred_list.append(y_pred.cpu())
                else:
                    test_behavior_losses.append(0.0)
        
        best_test_recon = float(np.mean(test_recon_losses))
        best_test_latentsim = float(np.mean(test_latentsim_losses))
        best_test_contrast = float(np.mean(test_contrast_losses))
        best_test_behavior = float(np.mean(test_behavior_losses))
        
        best_test_loss = (recon_weight * best_test_recon + 
                         latent_sim_weight * best_test_latentsim + 
                         contrastive_weight * best_test_contrast + 
                         behavior_weight * best_test_behavior)
        
        if len(test_y_true_list) > 0:
            y_true_all = torch.cat(test_y_true_list, dim=0)
            y_pred_all = torch.cat(test_y_pred_list, dim=0)
            
            best_test_beh_mse = F.mse_loss(y_pred_all, y_true_all).item()
            best_test_beh_pearson = _pearson_mean(y_pred_all, y_true_all).item()
            best_test_beh_r2 = _r2_mean(y_pred_all, y_true_all).item()
        
        print(f"\n{'Test Set Results':^70}")
        print(f"{'-'*70}")
        print(f"Total Loss:           {best_test_loss:.6f}")
        print(f"Reconstruction Loss:  {best_test_recon:.6f}")
        print(f"Latent Sim Loss:      {best_test_latentsim:.6f}")
        if contrastive_weight > 0:
            print(f"Contrastive Loss:     {best_test_contrast:.6f}")
        if behavior_weight > 0:
            print(f"Behavior Loss:        {best_test_behavior:.6f}")
            print(f"\n{'Behavior Prediction Performance':^70}")
            print(f"{'-'*70}")
            print(f"MSE:                  {best_test_beh_mse:.6f}")
            print(f"Pearson r:            {best_test_beh_pearson:.6f}")
            print(f"R²:                   {best_test_beh_r2:.6f}")
        print(f"{'-'*70}")
        
        # ========== 新增：打印最终模态重要性 ==========
        if net.use_modality_attention:
            print(f"\n{'='*70}")
            print(f"{'FINAL MODALITY IMPORTANCE WEIGHTS':^70}")
            print(f"{'='*70}")
            net.print_modality_importance(conn_names)
        
        print(f"{'='*70}\n")
    
    # ========== 统一数组长度（处理early stopping）==========
    actual_epochs = len(loss_train)
    
    loss_val = loss_val[:actual_epochs]
    loss_test = loss_test[:actual_epochs]
    
    loss_train_recon = loss_train_recon[:actual_epochs]
    loss_train_latentsim = loss_train_latentsim[:actual_epochs]
    loss_train_contrast = loss_train_contrast[:actual_epochs]
    loss_train_behavior = loss_train_behavior[:actual_epochs]
    
    loss_val_recon = loss_val_recon[:actual_epochs]
    loss_val_latentsim = loss_val_latentsim[:actual_epochs]
    loss_val_contrast = loss_val_contrast[:actual_epochs]
    loss_val_behavior = loss_val_behavior[:actual_epochs]
    
    loss_test_recon = loss_test_recon[:actual_epochs]
    loss_test_latentsim = loss_test_latentsim[:actual_epochs]
    loss_test_contrast = loss_test_contrast[:actual_epochs]
    loss_test_behavior = loss_test_behavior[:actual_epochs]
    
    train_behavior_mse = train_behavior_mse[:actual_epochs]
    train_behavior_pearson = train_behavior_pearson[:actual_epochs]
    train_behavior_r2 = train_behavior_r2[:actual_epochs]
    
    val_behavior_mse = val_behavior_mse[:actual_epochs]
    val_behavior_pearson = val_behavior_pearson[:actual_epochs]
    val_behavior_r2 = val_behavior_r2[:actual_epochs]
    
    test_behavior_mse = test_behavior_mse[:actual_epochs]
    test_behavior_pearson = test_behavior_pearson[:actual_epochs]
    test_behavior_r2 = test_behavior_r2[:actual_epochs]
    
    epoch_time_sec = epoch_time_sec[:actual_epochs]
    
    modal_loss_train = modal_loss_train[:, :actual_epochs]
    modal_loss_val = modal_loss_val[:, :actual_epochs]
    modal_weights_train = modal_weights_train[:, :actual_epochs]
    modality_attention_history = modality_attention_history[:, :actual_epochs]
    
    avg_modal_loss_train = loss_train_recon / float(M) if M > 0 else loss_train_recon
    avg_modal_loss_val = loss_val_recon / float(M) if M > 0 else loss_val_recon

    # 返回最终记录
    trainrecord = {
        "timestamp": timestamp_suffix,
        "data_string": data_string,
        "conn_names": list(conn_names),
        "input_dim_dict": dict(tp["input_dim_dict"]),
        "training_params": dict(training_params),

        "loss_train": loss_train,
        "loss_val": loss_val,
        "loss_test": loss_test,

        "loss_train_recon": loss_train_recon,
        "loss_train_latentsim": loss_train_latentsim,
        "loss_train_contrast": loss_train_contrast,
        "loss_train_behavior": loss_train_behavior,

        "loss_val_recon": loss_val_recon,
        "loss_val_latentsim": loss_val_latentsim,
        "loss_val_contrast": loss_val_contrast,
        "loss_val_behavior": loss_val_behavior,

        "loss_test_recon": loss_test_recon,
        "loss_test_latentsim": loss_test_latentsim,
        "loss_test_contrast": loss_test_contrast,
        "loss_test_behavior": loss_test_behavior,

        "train_behavior_mse": train_behavior_mse,
        "train_behavior_pearson": train_behavior_pearson,
        "train_behavior_r2": train_behavior_r2,

        "val_behavior_mse": val_behavior_mse,
        "val_behavior_pearson": val_behavior_pearson,
        "val_behavior_r2": val_behavior_r2,

        "test_behavior_mse": test_behavior_mse,
        "test_behavior_pearson": test_behavior_pearson,
        "test_behavior_r2": test_behavior_r2,

        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "epoch_time_sec": epoch_time_sec,

        "best_model_file": best_model_file,

        "best_test_loss": best_test_loss,
        "best_test_recon": best_test_recon,
        "best_test_latentsim": best_test_latentsim,
        "best_test_contrast": best_test_contrast,
        "best_test_behavior": best_test_behavior,
        "best_test_behavior_mse": best_test_beh_mse,
        "best_test_behavior_pearson": best_test_beh_pearson,
        "best_test_behavior_r2": best_test_beh_r2,

        "recordfile": recordfile,
        
        # ========== 模态相关记录 ==========
        "modal_loss_train": modal_loss_train,
        "modal_loss_val": modal_loss_val,
        "modal_weights_train": modal_weights_train,
        "modality_stds": modality_stds.cpu().numpy() if modality_stds is not None else None,
        
        # ========== 平均模态loss（用于绘图）==========
        "avg_modal_loss_train": avg_modal_loss_train,
        "avg_modal_loss_val": avg_modal_loss_val,
        
        # ========== 配置信息 ==========
        "use_normalized_recon": use_normalized_recon,
        "use_uncertainty_weighting": use_uncertainty_weighting,
        
        # ========== 早停信息 ==========
        "early_stopping_enabled": early_stopping,
        "early_stopping_patience": early_stopping_patience if early_stopping else None,
        "early_stopping_triggered": early_stopper.early_stop if early_stopper else False,
    }
    
    # ========== 新增：记录模态注意力权重 ==========
    if net.use_modality_attention:
        with torch.no_grad():
            final_attn_weights = net.get_attention_weights().cpu().numpy()
        trainrecord["modality_attention_weights"] = final_attn_weights.tolist()
        trainrecord["modality_attention_history"] = modality_attention_history
        trainrecord["use_modality_attention"] = True
        trainrecord["attention_temperature"] = net.attention_temperature
    else:
        trainrecord["use_modality_attention"] = False
    
    # 训练完成后，可视化测试集
    print("\n" + "="*70)
    print("开始可视化融合特征分布...")
    print("="*70)

    z_fused, labels, stats = visualize_fusion_features_complete(
        net=net,
        test_loader=testloader,
        device=device,
        M=len(conn_names),
        output_dir='result/fusion_feature_analysis',
    )
    print("\n可视化完成！请查看 result/fusion_feature_analysis/ 目录")


    # ========== 动态权重信息 ==========
    if use_uncertainty_weighting and weight_adjuster is not None:
        trainrecord["final_dynamic_weights"] = weight_adjuster.get_weights().tolist()
        trainrecord["final_loss_ema"] = weight_adjuster.get_loss_ema().tolist()
        trainrecord["dynamic_weight_mode"] = dynamic_weight_mode

    if extra_trainrecord_dict:
        for k, v in extra_trainrecord_dict.items():
            trainrecord[k] = v

    return net, trainrecord