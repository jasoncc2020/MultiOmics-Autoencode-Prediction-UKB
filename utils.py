import os
import numpy as np
from scipy.io import loadmat
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data_utils
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def random_train_val_test_split(numsubj=None, subjlist=None, ratios=(0.8, 0.1, 0.1), seed=None):
    if subjlist is not None:
        subjlist = np.asarray(subjlist)
        numsubj = len(subjlist)
    else:
        subjlist = np.arange(numsubj)

    r = np.asarray(ratios, dtype=float).ravel()
    if r.size != 3:
        raise ValueError("ratios 必须是长度为 3 的 (train, val, test)")
    if np.any(r < 0):
        raise ValueError("ratios 不能为负数")
    if not np.isclose(r.sum(), 1.0):
        raise ValueError(f"ratios 三者之和必须为 1，但当前为 {r.sum()}")

    rng = np.random.RandomState(seed) if seed is not None else np.random
    perm = rng.permutation(numsubj)

    n_train = int(np.floor(numsubj * r[0]))
    n_val   = int(np.floor(numsubj * r[1]))

    idx_train = perm[:n_train]
    idx_val   = perm[n_train:n_train + n_val]
    idx_test  = perm[n_train + n_val:]

    return subjlist[idx_train], subjlist[idx_val], subjlist[idx_test]


# =========================================================
# utils
# =========================================================
def flatten(v):
    if isinstance(v, int):
        return [v]
    
    if isinstance(v, (list, tuple)):
        return [item for sublist in v for item in (flatten(sublist) if isinstance(sublist, (list, tuple)) else [sublist])]
    
    return v

def stable_intersection(first_order, others):
    base = [int(e) for e in np.asarray(first_order).reshape(-1).tolist()]
    common = set(base)
    for arr in others:
        common &= set(int(e) for e in np.asarray(arr).reshape(-1).tolist())
    return np.asarray([e for e in base if e in common], dtype=np.int64)

def reindex_by_common(eid, common_eid):
    eid = np.asarray(eid).reshape(-1)
    common_eid = np.asarray(common_eid).reshape(-1)
    idx_map = {int(e): i for i, e in enumerate(eid.tolist())}
    ia = np.empty(common_eid.shape[0], dtype=np.int64)
    for i, e in enumerate(common_eid.tolist()):
        j = idx_map.get(int(e), -1)
        if j < 0: 
            raise ValueError("对齐失败：common_eid 不完全包含在该模态 eid 中")
        ia[i] = j
    return ia

    
def load_behav(behavior_file, behavior_vars=["y"]):
    if behavior_file is None:
        return None
    if isinstance(behavior_file, list):
        behavior_file = behavior_file[0]
    fn = os.path.expanduser(behavior_file)
    if not os.path.exists(fn):
        raise FileNotFoundError(f"行为学文件不存在: {fn}")
    ext = os.path.splitext(fn)[1].lower()
    if ext != ".mat":
        raise ValueError(f"不支持的行为学文件扩展名: {ext} (仅支持 .mat)")
    M = loadmat(fn, simplify_cells=True)
    if "behavior_data" not in M:
        raise KeyError(f"行为学文件 (.mat) 缺少 'behavior_data'，可用变量: {list(M.keys())[:30]}")
    behavior_data = M["behavior_data"]
    
    # -------- 1) y: 支持多列，统一为 (N, K) --------
    y_cols = []
    for var in behavior_vars:
        if var not in behavior_data:
            raise KeyError(f"行为学文件 (.mat) 缺少变量 '{var}'，可用变量: {list(behavior_data.keys())[:30]}")
        y_cols.append(np.asarray(behavior_data[var]).reshape(-1))
    y = np.column_stack(y_cols)
    
    # -------- 2) subjects/eid: 先在 behavior_data 里找，再去 M 顶层找 --------
    subs = None
    cand_keys = ["subjects", "subject", "eid", "EID", "subj", "subjid", "ids", "ID", "Id", "participant_id", "participant", "id"]
    for key in cand_keys:
        if key in behavior_data:
            subs = np.asarray(behavior_data[key]).reshape(-1)
            break
    if subs is None:
        for key in cand_keys:
            if key in M:
                subs = np.asarray(M[key]).reshape(-1)
                break
    
    #  强制要求必须有 subjects
    if subs is None:
        raise ValueError(
            f"行为学文件缺少被试标识符（subjects/eid）！\n"
            f"请确保文件中包含以下任一字段：{cand_keys}\n"
            f"当前文件可用字段：{list(M.keys())[:30]}"
        )
    
    return {"y": y, "subjects": subs}


def align_behav_to_subjects(behav_pack, subjects):
    if behav_pack is None: 
        return None
    subjects = np.asarray(subjects).reshape(-1)
    y = np.asarray(behav_pack["y"])
    subs = behav_pack.get("subjects", None)
    y2 = y.reshape(y.shape[0], -1) if y.ndim > 1 else y.reshape(-1, 1)
    
    #移除不安全的按顺序对齐逻辑
    if subs is None:
        raise ValueError(
            "行为学数据缺少被试标识符（subjects/eid）！\n"
            "不支持按顺序对齐，这可能导致标签错配。\n"
            "请确保行为学文件包含 subjects/eid 字段。"
        )
    
    # ===== behavfile 有 subjects/eid：按 subjects 挑选对应行（允许数量不一致）=====
    subs = np.asarray(subs).reshape(-1)
    if y2.shape[0] != subs.shape[0]:
        raise ValueError(f"behav y length != behav subjects length: y={y2.shape[0]} vs subs={subs.shape[0]}")
    
    idx_map = {int(e): i for i, e in enumerate(subs.tolist())}
    ia = []
    subj_common = []
    for e in subjects.tolist():
        j = idx_map.get(int(e), None)
        if j is None:
            continue
        ia.append(j)
        subj_common.append(int(e))

    if len(ia) == 0:
        raise ValueError("behav 对齐失败：subjects 与 behav subjects 没有交集（common=0）")
    
    ia = np.asarray(ia, dtype=np.int64)
    subj_common = np.asarray(subj_common, dtype=subjects.dtype)
    return {"y": y2[ia].astype(np.float32, copy=False), "subjects": subj_common.copy()}


#####################################
# JOINT：生成训练路径（每个 batch 输出 (x1,...,xM[, y_behavior])）
#####################################
def generate_training_paths(
    conndata_alltypes,
    conn_names,
    subjects,
    subjidx_train,
    subjidx_val,
    subjidx_test,
    data_string=None,
    batch_size=40,
    keep_origscale_data=False,
    quiet=False,
    create_data_loader=True,
    behav_key=None,
    zscore_x=True,   # ：是否对输入 X 做 z-score（默认 True，保持你原逻辑）
    zscore_y=False,  # ：是否对标签 y 做 z-score（默认 False，避免改变旧行为；需要时手动开）
):
    """
    joint-only:
      1) train/val(/test) 切分
      2) 每模态按训练集 mean/std 做 z-score（防止数据泄漏）[可开关 zscore_x]
      3) y(behavior) 也可按训练集 mean/std 做 z-score [可开关 zscore_y]
      4) joint DataLoader：每个 batch 输出 (x_mod1, ..., x_modM[, y_behavior])
    """

    # 如果传递了 behav_key，就使用它；否则按默认方式自动猜
    if behav_key is None:
        behav_key = next((cand for cand in ["behavior", "behav", "y", "targets"]
                          if (cand in conndata_alltypes) and (cand not in conn_names) and ("data" in conndata_alltypes[cand])), None)

    to_float = lambda x: x.float() if torch.is_tensor(x) else torch.tensor(x, dtype=torch.float32)

    # Default data string
    data_string = str(data_string or f"mm_{len(conn_names)}mod")
    if zscore_x:
        data_string = data_string + "_xZ"
    else:
        data_string = data_string + "_xRAW"
    if zscore_y:
        data_string = data_string + "_yZ"
    else:
        data_string = data_string + "_yRAW"

    # Initialize dictionaries to store data
    traindata_list, valdata_list, testdata_list = {}, {}, {}
    traindata_origscale_list, valdata_origscale_list, testdata_origscale_list = {}, {}, {}
    data_transformer_info_list = {}

    # ===== 逐模态处理（zscore_x=True 时才做训练集 z-score）=====
    for name in conn_names:
        if name not in conndata_alltypes or "data" not in conndata_alltypes[name]:
            raise KeyError(f"conndata_alltypes['{name}']['data'] not found")

        X_all = to_float(conndata_alltypes[name]["data"])
        X_train_raw = X_all[subjidx_train]
        X_val_raw = X_all[subjidx_val]
        X_test_raw = X_all[subjidx_test] if subjidx_test is not None else None

        if keep_origscale_data:
            traindata_origscale_list[name] = X_train_raw.clone()
            valdata_origscale_list[name] = X_val_raw.clone()
            if X_test_raw is not None:
                testdata_origscale_list[name] = X_test_raw.clone()

        if zscore_x:
            mean = X_train_raw.mean(dim=0, keepdim=True)
            std = X_train_raw.std(dim=0, keepdim=True, unbiased=False).clamp(min=1e-8)

            traindata_list[name] = (X_train_raw - mean) / std
            valdata_list[name] = (X_val_raw - mean) / std
            if X_test_raw is not None:
                testdata_list[name] = (X_test_raw - mean) / std

            data_transformer_info_list[name] = {
                "type": "zscore",
                "mean": mean.detach().cpu(),
                "std": std.detach().cpu(),
            }

        else:
            # 不做标准化
            traindata_list[name] = X_train_raw.clone()
            valdata_list[name] = X_val_raw.clone()
            if X_test_raw is not None:
                testdata_list[name] = X_test_raw.clone()

            data_transformer_info_list[name] = {
                "type": "none",
                "mean": None,
                "std": None,
            }

    # ===== 处理行为学标签 y（如果需要的话）=====
    train_behavior = None
    val_behavior = None
    test_behavior = None
    y_mean = None
    y_std = None

    if behav_key is not None and behav_key in conndata_alltypes:
        y_all = to_float(conndata_alltypes[behav_key]["data"])

        y_train_raw = y_all[subjidx_train]
        y_val_raw = y_all[subjidx_val]
        y_test_raw = y_all[subjidx_test] if subjidx_test is not None else None

        if zscore_y:
            y_mean = y_train_raw.mean(dim=0, keepdim=True)
            y_std = y_train_raw.std(dim=0, keepdim=True, unbiased=False).clamp(min=1e-8)

            train_behavior = (y_train_raw - y_mean) / y_std
            val_behavior = (y_val_raw - y_mean) / y_std
            if y_test_raw is not None:
                test_behavior = (y_test_raw - y_mean) / y_std

        else:
            train_behavior = y_train_raw.clone()
            val_behavior = y_val_raw.clone()
            if y_test_raw is not None:
                test_behavior = y_test_raw.clone()

    # ===== 构造 joint DataLoader =====
    def build_joint_dataset(data_dict, behavior_tensor=None):
        """将多个模态的张量拼成 TensorDataset"""
        tensors = [data_dict[name] for name in conn_names]
        if behavior_tensor is not None:
            tensors.append(behavior_tensor)
        return data_utils.TensorDataset(*tensors)

    trainloader = None
    valloader = None
    testloader = None

    if create_data_loader:
        train_ds = build_joint_dataset(traindata_list, train_behavior)
        val_ds = build_joint_dataset(valdata_list, val_behavior)

        trainloader = data_utils.DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
        valloader = data_utils.DataLoader(val_ds, batch_size=len(val_ds), shuffle=False)

        if subjidx_test is not None and test_behavior is not None:
            test_ds = build_joint_dataset(testdata_list, test_behavior)
            testloader = data_utils.DataLoader(test_ds, batch_size=len(test_ds), shuffle=False)

    # ===== 返回单条训练路径（模拟 multi-path 格式）=====
    input_dim_dict = {name: traindata_list[name].shape[1] for name in conn_names}

    trainpath_list = [{
        "conn_names": conn_names,
        "data_string": data_string,
        "input_dim_dict": input_dim_dict,
        "batch_size": batch_size,

        "trainloader": trainloader,
        "valloader": valloader,
        "testloader": testloader,

        "traindata_list": traindata_list,
        "valdata_list": valdata_list,
        "testdata_list": testdata_list,

        # 行为学相关
        "behav_key": behav_key,
        "train_behavior": train_behavior,
        "val_behavior": val_behavior,
        "test_behavior": test_behavior,

        # y 的统计量仅在 zscore_y=True 时有意义
        "behavior_mean": (y_mean.detach().cpu() if y_mean is not None else None),
        "behavior_std": (y_std.detach().cpu() if y_std is not None else None),

        # 记录开关，方便你训练阶段知道当前到底标准化了什么
        "zscore_x": bool(zscore_x),
        "zscore_y": bool(zscore_y),
    }]

    data_origscale_list = None
    if keep_origscale_data:
        data_origscale_list = {
            "traindata_origscale_mean": {name: traindata_origscale_list[name].mean(dim=0, keepdim=True) for name in conn_names},
            "traindata_origscale": traindata_origscale_list,
            "valdata_origscale": valdata_origscale_list,
        }
        if subjidx_test is not None:
            data_origscale_list["testdata_origscale"] = testdata_origscale_list

    return trainpath_list, data_origscale_list, data_origscale_list, data_transformer_info_list



def init_weights(model: nn.Module):
    """
    初始化策略：
    - Linear.weight：Xavier uniform
    - Linear.bias：0
    """
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def xycorr(x, y, eps=1e-12):
    """
    计算两个矩阵 x 和 y 的样本间相关性矩阵。
    
    参数:
    - x: (batch_size, feature_dim) 第一个模态的 latent
    - y: (batch_size, feature_dim) 第二个模态的 latent
    
    返回:
    - corr: (batch_size, batch_size) 相关性矩阵
    """
    # 中心化
    x_centered = x - x.mean(dim=1, keepdim=True)
    y_centered = y - y.mean(dim=1, keepdim=True)
    
    # 计算相关性矩阵：corr[i,j] = correlation(x[i], y[j])
    num = torch.mm(x_centered, y_centered.t())  # (batch, batch)
    
    # 计算标准差
    x_std = torch.sqrt(torch.sum(x_centered ** 2, dim=1, keepdim=True) + eps)  # (batch, 1)
    y_std = torch.sqrt(torch.sum(y_centered ** 2, dim=1, keepdim=True) + eps)  # (batch, 1)
    
    den = torch.mm(x_std, y_std.t())  # (batch, batch)
    
    corr = num / (den + eps)
    return corr


def correye(x, y):
    """
    损失函数: xycorr(x,y) 的成对相关性矩阵与单位矩阵（Identity Matrix）之间的均方误差。
    
    目标：
    1. 对角线接近 1 (自我相关性高)。
    2. 非对角线接近 0 (与其他人的相关性低，即不同被试间尽量正交/区分开)。
    这通常被称为 "Identifiability Loss" 或 "Orthogonality Loss"。
    """
    cc = xycorr(x, y)
    # 计算 cc 矩阵与单位矩阵的差的范数
    loss = torch.norm(cc - torch.eye(cc.shape[0], device=cc.device), p='fro')
    return loss


def make_latent_activation(latent_activation):
    """
    latent 激活（独立函数版）：
    - None / 'none'：不加激活
    - 'tanh'：Tanh
    - 'sigmoid'：Sigmoid
    """
    if latent_activation is None or latent_activation == "none":
        return None
    if latent_activation == "tanh":
        return nn.Tanh()
    if latent_activation == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"Unknown latent_activation={latent_activation}")



def visualize_reconstruction(net, tp, out_dir="result/recon_vis", max_points=20000, sample_idx=0):
    """
    可视化每个模态的重构效果（散点/误差分布/单样本曲线）
    - net: 训练好的模型（建议已 load best 权重）
    - tp: trainpath_list[0]（里面有 conn_names, valloader 等）
    - out_dir: 保存图片的文件夹
    - max_points: 散点图最多取多少个点（展开维度后点会很多）
    - sample_idx: 画曲线时选第几个样本
    """
    import os
    import numpy as np
    import torch
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    conn_names = tp["conn_names"]
    M = len(conn_names)
    valloader = tp["valloader"]

    device = next(net.parameters()).device
    net.eval()

    # --- 取一批验证数据（你 valloader 通常是整批：batch_size = Nval） ---
    with torch.no_grad():
        batch = next(iter(valloader))
        x_list = [batch[i].to(device) for i in range(M)]

        xhat_list = []
        mse_per_sample = []
        corr_per_sample = []

        for i in range(M):
            z_i, xhat_i = net(x_list[i], i, i)
            xhat_list.append(xhat_i)

            # per-sample MSE
            mse_i = ((xhat_i - x_list[i]) ** 2).mean(dim=1).detach().cpu().numpy()
            mse_per_sample.append(mse_i)

            # per-sample corr (防止全常数导致 nan)
            x = x_list[i].detach().cpu().numpy()
            xh = xhat_i.detach().cpu().numpy()
            c = []
            for n in range(x.shape[0]):
                xs = x[n]
                xhs = xh[n]
                if np.std(xs) < 1e-12 or np.std(xhs) < 1e-12:
                    c.append(0.0)
                else:
                    c.append(float(np.corrcoef(xs, xhs)[0, 1]))
            corr_per_sample.append(np.array(c, dtype=float))

    # --- 逐模态画图 ---
    for i, name in enumerate(conn_names):
        x = x_list[i].detach().cpu().numpy()
        xh = xhat_list[i].detach().cpu().numpy()

        # A) 散点：展开为一维点云
        x_flat = x.reshape(-1)
        xh_flat = xh.reshape(-1)

        # 下采样，避免点太多卡死
        npts = x_flat.shape[0]
        if npts > max_points:
            idx = np.random.choice(npts, size=int(max_points), replace=False)
            x_plot = x_flat[idx]
            xh_plot = xh_flat[idx]
        else:
            x_plot = x_flat
            xh_plot = xh_flat

        plt.figure()
        plt.scatter(x_plot, xh_plot, s=3, alpha=0.3)
        lo = float(min(x_plot.min(), xh_plot.min()))
        hi = float(max(x_plot.max(), xh_plot.max()))
        plt.plot([lo, hi], [lo, hi])
        plt.xlabel("x (true)")
        plt.ylabel("x_hat (recon)")
        plt.title(f"{name} recon scatter")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{name}_scatter.png"), dpi=200)
        plt.close()

        # B) 每样本 MSE 分布
        plt.figure()
        plt.hist(mse_per_sample[i], bins=50)
        plt.xlabel("per-sample MSE")
        plt.ylabel("count")
        plt.title(f"{name} per-sample MSE hist (mean={mse_per_sample[i].mean():.4f})")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{name}_mse_hist.png"), dpi=200)
        plt.close()

        # C) 每样本 corr 分布
        plt.figure()
        plt.hist(corr_per_sample[i], bins=50)
        plt.xlabel("per-sample corr(x, x_hat)")
        plt.ylabel("count")
        plt.title(f"{name} per-sample corr hist (mean={np.nanmean(corr_per_sample[i]):.4f})")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{name}_corr_hist.png"), dpi=200)
        plt.close()

        # D) 单样本曲线：x vs xhat（按维度）
        sidx = int(np.clip(sample_idx, 0, x.shape[0] - 1))
        plt.figure()
        plt.plot(x[sidx], label="x")
        plt.plot(xh[sidx], label="x_hat")
        plt.legend()
        plt.xlabel("feature dim")
        plt.ylabel("value")
        plt.title(f"{name} sample#{sidx} curve")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{name}_sample_curve_{sidx}.png"), dpi=200)
        plt.close()

    print(f"[OK] Saved recon visualization to: {os.path.abspath(out_dir)}")


# ========== ：多模态Loss曲线可视化函数 ==========
# ========== 优化版：多模态Loss曲线可视化函数 ==========
def plot_modality_loss_curves(trainrecord, out_dir="result/loss_curves_analysis", conn_names=None):
    """
    可视化不同模态的训练loss曲线（优化版 - 删除冗余图表）
    
    优化：
    1. 删除冗余图表（从8个精简到5个）
    2. 保留最有价值的图表
    3. 信息损失为0
    
    生成的图表：
    1. comprehensive_metrics.png - 综合仪表盘（最重要）
    2. individual_modal_losses.png - 各模态对比 
    3. modal_weights_evolution.png - 动态权重（条件生成）
    4. loss_components.png - 损失分解 
    5. training_summary.txt - 文字总结 
    
    参数:
    - trainrecord: train_network 返回的训练记录字典
    - out_dir: 保存图片的文件夹
    - conn_names: 模态名称列表（如果为None，从trainrecord中获取）
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    
    os.makedirs(out_dir, exist_ok=True)
    
    # 获取模态名称
    if conn_names is None:
        conn_names = trainrecord.get("conn_names", [])
    
    M = len(conn_names)
    if M == 0:
        print("[WARNING] No modality names found, skipping loss curve visualization")
        return
    
    # 提取损失曲线数据
    epochs = np.arange(len(trainrecord["loss_train"]))
    best_epoch = trainrecord.get("best_epoch", -1)
    
    # ========== 1. 综合仪表盘（2×3核心指标） ==========
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Comprehensive Training Metrics Overview", fontsize=16, fontweight='bold', y=0.995)
    
    # 1.1 总损失
    ax = axes[0, 0]
    ax.plot(epochs, trainrecord["loss_train"], label="Train", linewidth=2, color='#1f77b4')
    ax.plot(epochs, trainrecord["loss_val"], label="Val", linewidth=2, color='#ff7f0e')
    if best_epoch >= 0:
        ax.axvline(x=best_epoch, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
        best_val = trainrecord["loss_val"][best_epoch]
        ax.scatter([best_epoch], [best_val], color='red', s=100, zorder=5, label=f'Best @{best_epoch}')
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Loss", fontsize=11)
    ax.set_title("Total Loss", fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # 1.2 平均模态损失
    ax = axes[0, 1]
    if "avg_modal_loss_train" in trainrecord:
        avg_train = trainrecord["avg_modal_loss_train"]
        avg_val = trainrecord["avg_modal_loss_val"]
        min_len = min(len(epochs), len(avg_train), len(avg_val))
        ax.plot(epochs[:min_len], avg_train[:min_len], label="Train", linewidth=2, color='#1f77b4')
        ax.plot(epochs[:min_len], avg_val[:min_len], label="Val", linewidth=2, color='#ff7f0e')
        if best_epoch >= 0 and best_epoch < min_len:
            ax.axvline(x=best_epoch, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
            ax.scatter([best_epoch], [avg_val[best_epoch]], color='red', s=100, zorder=5)
        ax.legend(fontsize=9)
    else:
        ax.text(0.5, 0.5, "No Avg Modal Loss", ha='center', va='center', 
               transform=ax.transAxes, color='gray', fontsize=11)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Loss", fontsize=11)
    ax.set_title("Average Modal Loss", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # 1.3 行为学MSE
    ax = axes[0, 2]
    train_beh_mse = trainrecord.get("train_behavior_mse", [])
    val_beh_mse = trainrecord.get("val_behavior_mse", [])
    if len(train_beh_mse) > 0 and not np.all(np.isnan(train_beh_mse)):
        ax.plot(epochs, train_beh_mse, label="Train", linewidth=2, color='#1f77b4')
        ax.plot(epochs, val_beh_mse, label="Val", linewidth=2, color='#ff7f0e')
        if best_epoch >= 0:
            ax.axvline(x=best_epoch, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
            ax.scatter([best_epoch], [val_beh_mse[best_epoch]], color='red', s=100, zorder=5)
        ax.legend(fontsize=9)
    else:
        ax.text(0.5, 0.5, "No Behavior MSE", ha='center', va='center', 
               transform=ax.transAxes, color='gray', fontsize=11)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("MSE", fontsize=11)
    ax.set_title("Behavior MSE", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # 1.4 Latent相似度损失
    ax = axes[1, 0]
    train_lat = trainrecord.get("loss_train_latentsim", [])
    val_lat = trainrecord.get("loss_val_latentsim", [])
    if len(train_lat) > 0 and np.any(np.array(train_lat) != 0):
        ax.plot(epochs, train_lat, label="Train", linewidth=2, color='#1f77b4')
        ax.plot(epochs, val_lat, label="Val", linewidth=2, color='#ff7f0e')
        if best_epoch >= 0:
            ax.axvline(x=best_epoch, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
            ax.scatter([best_epoch], [val_lat[best_epoch]], color='red', s=100, zorder=5)
        ax.legend(fontsize=9)
    else:
        ax.text(0.5, 0.5, "No LatentSim Loss", ha='center', va='center', 
               transform=ax.transAxes, color='gray', fontsize=11)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Loss", fontsize=11)
    ax.set_title("Latent Similarity Loss", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # 1.5 Pearson相关系数
    ax = axes[1, 1]
    train_pear = trainrecord.get("train_behavior_pearson", [])
    val_pear = trainrecord.get("val_behavior_pearson", [])
    if len(train_pear) > 0 and not np.all(np.isnan(train_pear)):
        ax.plot(epochs, train_pear, label="Train", linewidth=2, color='#1f77b4')
        ax.plot(epochs, val_pear, label="Val", linewidth=2, color='#ff7f0e')
        if best_epoch >= 0:
            ax.axvline(x=best_epoch, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
            ax.scatter([best_epoch], [val_pear[best_epoch]], color='red', s=100, zorder=5)
        ax.legend(fontsize=9)
    else:
        ax.text(0.5, 0.5, "No Pearson r", ha='center', va='center', 
               transform=ax.transAxes, color='gray', fontsize=11)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Pearson r", fontsize=11)
    ax.set_title("Behavior Pearson Correlation", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # 1.6 R²系数
    ax = axes[1, 2]
    train_r2 = trainrecord.get("train_behavior_r2", [])
    val_r2 = trainrecord.get("val_behavior_r2", [])
    if len(train_r2) > 0 and not np.all(np.isnan(train_r2)):
        ax.plot(epochs, train_r2, label="Train", linewidth=2, color='#1f77b4')
        ax.plot(epochs, val_r2, label="Val", linewidth=2, color='#ff7f0e')
        if best_epoch >= 0:
            ax.axvline(x=best_epoch, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
            ax.scatter([best_epoch], [val_r2[best_epoch]], color='red', s=100, zorder=5)
        ax.legend(fontsize=9)
    else:
        ax.text(0.5, 0.5, "No R² data", ha='center', va='center', 
               transform=ax.transAxes, color='gray', fontsize=11)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("R²", fontsize=11)
    ax.set_title("Behavior R²", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "comprehensive_metrics.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {os.path.join(out_dir, 'comprehensive_metrics.png')}   MAIN DASHBOARD")
    
    # ========== 2. 各模态Loss对比图  ==========
    if "modal_loss_train" in trainrecord and "modal_loss_val" in trainrecord:
        modal_loss_train = trainrecord["modal_loss_train"]
        modal_loss_val = trainrecord["modal_loss_val"]
        
        min_len = min(epochs.shape[0], modal_loss_train.shape[1], modal_loss_val.shape[1])
        epochs_plot = epochs[:min_len]
        
        fig = plt.figure(figsize=(16, 10))
        gs = GridSpec(2, 1, figure=fig, hspace=0.3)
        
        # 训练loss
        ax1 = fig.add_subplot(gs[0])
        for i in range(M):
            modal_name = conn_names[i][:20] if i < len(conn_names) else f"Modal_{i}"
            train_loss = modal_loss_train[i, :min_len]
            ax1.plot(epochs_plot, train_loss, label=modal_name, linewidth=2, alpha=0.8)
        
        ax1.set_xlabel("Epoch", fontsize=11)
        ax1.set_ylabel("Normalized Loss", fontsize=11)
        ax1.set_title("Training: Individual Modal Losses", fontsize=13, fontweight='bold')
        ax1.legend(fontsize=9, loc='upper right', ncol=2)
        ax1.grid(True, alpha=0.3)
        
        # 验证loss
        ax2 = fig.add_subplot(gs[1])
        for i in range(M):
            modal_name = conn_names[i][:20] if i < len(conn_names) else f"Modal_{i}"
            val_loss = modal_loss_val[i, :min_len]
            ax2.plot(epochs_plot, val_loss, label=modal_name, linewidth=2, alpha=0.8)
        
        if best_epoch >= 0 and best_epoch < min_len:
            ax2.axvline(x=best_epoch, color='red', linestyle='--', linewidth=1.5, alpha=0.7,
                       label=f'Best Epoch ({best_epoch})')
        
        ax2.set_xlabel("Epoch", fontsize=11)
        ax2.set_ylabel("Normalized Loss", fontsize=11)
        ax2.set_title("Validation: Individual Modal Losses", fontsize=13, fontweight='bold')
        ax2.legend(fontsize=9, loc='upper right', ncol=2)
        ax2.grid(True, alpha=0.3)
        
        plt.savefig(os.path.join(out_dir, "individual_modal_losses.png"), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[OK] Saved: {os.path.join(out_dir, 'individual_modal_losses.png')}  (Compare Modalities)")
    
    # ========== 3. 各模态权重变化图（条件生成） ==========
    if "modal_weights_train" in trainrecord and trainrecord.get("use_uncertainty_weighting", False):
        modal_weights = trainrecord["modal_weights_train"]
        
        min_len = min(epochs.shape[0], modal_weights.shape[1])
        epochs_plot = epochs[:min_len]
        
        fig, ax = plt.subplots(figsize=(14, 7))
        
        for i in range(M):
            modal_name = conn_names[i][:20] if i < len(conn_names) else f"Modal_{i}"
            weights = modal_weights[i, :min_len]
            ax.plot(epochs_plot, weights, label=modal_name, linewidth=2.5, 
                   marker='o', markersize=3, markevery=max(1, len(epochs_plot)//40), alpha=0.9)
        
        ax.axhline(y=1.0, color='gray', linestyle='--', linewidth=2, alpha=0.6, 
                  label='Baseline (1.0)', zorder=1)
        
        if best_epoch >= 0 and best_epoch < min_len:
            ax.axvline(x=best_epoch, color='red', linestyle='--', linewidth=1.5, alpha=0.7,
                      label=f'Best Epoch ({best_epoch})')
        
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("Weight", fontsize=12)
        ax.set_title("Dynamic Modal Weights Evolution\n(Higher Loss → Higher Weight)", 
                    fontsize=13, fontweight='bold')
        ax.legend(fontsize=10, loc='best', ncol=2)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "modal_weights_evolution.png"), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[OK] Saved: {os.path.join(out_dir, 'modal_weights_evolution.png')}  (Dynamic Weights)")
    
    # ========== 4. 分解损失曲线（Recon, LatentSim, Contrast, Behavior） ==========
    loss_components = [
        ("loss_train_recon", "loss_val_recon", "Reconstruction Loss", '#2ca02c'),
        ("loss_train_latentsim", "loss_val_latentsim", "Latent Similarity Loss", '#d62728'),
        ("loss_train_contrast", "loss_val_contrast", "Contrastive Loss", '#9467bd'),
        ("loss_train_behavior", "loss_val_behavior", "Behavior Loss", '#ff7f0e'),
    ]
    
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    for idx, (train_key, val_key, title, color) in enumerate(loss_components):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        
        train_loss = np.array(trainrecord.get(train_key, []))
        val_loss = np.array(trainrecord.get(val_key, []))
        
        # 检查是否有有效数据
        if len(train_loss) > 0 and not np.all(np.isnan(train_loss)) and np.any(train_loss != 0):
            ax.plot(epochs, train_loss, label="Train", linewidth=2.5, color=color, alpha=0.8)
            ax.plot(epochs, val_loss, label="Val", linewidth=2.5, color=color, alpha=0.5, linestyle='--')
            
            if best_epoch >= 0 and best_epoch < len(epochs):
                ax.axvline(x=best_epoch, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
                if not np.isnan(val_loss[best_epoch]):
                    ax.scatter([best_epoch], [val_loss[best_epoch]], color='red', s=100, zorder=5,
                             label=f'Best @{best_epoch}')
            
            ax.set_xlabel("Epoch", fontsize=11)
            ax.set_ylabel("Loss", fontsize=11)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.legend(fontsize=9, loc='best')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, f"No {title} data\n(weight=0 or not tracked)", 
                   ha='center', va='center', fontsize=11, color='gray',
                   transform=ax.transAxes)
            ax.set_xlabel("Epoch", fontsize=11)
            ax.set_ylabel("Loss", fontsize=11)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
    
    plt.savefig(os.path.join(out_dir, "loss_components.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {os.path.join(out_dir, 'loss_components.png')}  (Loss Breakdown)")
    
    # ========== 5. 保存训练摘要信息  ==========
    summary_file = os.path.join(out_dir, "training_summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("TRAINING SUMMARY\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Total Epochs:         {len(trainrecord['loss_train'])}\n")
        f.write(f"Best Epoch:           {trainrecord.get('best_epoch', 'N/A')}\n")
        f.write(f"Best Val Loss:        {trainrecord.get('best_val_loss', 'N/A'):.6f}\n")
        f.write(f"Early Stopping:       {'Enabled' if trainrecord.get('early_stopping_enabled', False) else 'Disabled'}\n")
        if trainrecord.get('early_stopping_triggered', False):
            f.write(f"Early Stop Triggered: Yes\n")
        f.write(f"\nModalities:           {', '.join(conn_names)}\n")
        f.write(f"Number of Modalities: {M}\n")
        
        # 动态权重信息
        if trainrecord.get("use_uncertainty_weighting", False):
            f.write(f"\n{'='*80}\n")
            f.write("DYNAMIC WEIGHTS (Final)\n")
            f.write(f"{'='*80}\n")
            final_weights = trainrecord.get("final_dynamic_weights", [])
            final_losses = trainrecord.get("final_loss_ema", [])
            
            if final_weights and final_losses:
                f.write(f"{'Modal':<20s} | {'Final Loss':>12s} | {'Weight':>10s}\n")
                f.write(f"{'-'*80}\n")
                for i, (name, loss, weight) in enumerate(zip(conn_names, final_losses, final_weights)):
                    f.write(f"{name:<20s} | {loss:>12.6f} | {weight:>10.4f}\n")
        
        f.write("\n" + "-"*80 + "\n")
        f.write("FINAL METRICS (at best epoch)\n")
        f.write("-"*80 + "\n")
        
        best_epoch = trainrecord.get('best_epoch', -1)
        if best_epoch >= 0 and best_epoch < len(trainrecord["loss_train"]):
            f.write(f"Train Total Loss:     {trainrecord['loss_train'][best_epoch]:.6f}\n")
            f.write(f"Val Total Loss:       {trainrecord['loss_val'][best_epoch]:.6f}\n")
            
            # 平均模态loss
            if "avg_modal_loss_train" in trainrecord:
                avg_train = trainrecord["avg_modal_loss_train"]
                avg_val = trainrecord["avg_modal_loss_val"]
                if best_epoch < len(avg_train):
                    f.write(f"Train Avg Modal Loss: {avg_train[best_epoch]:.6f}\n")
                    f.write(f"Val Avg Modal Loss:   {avg_val[best_epoch]:.6f}\n")
            
            # 各损失项
            if len(trainrecord.get('loss_train_recon', [])) > 0:
                f.write(f"\nLoss Components:\n")
                f.write(f"  Train Recon:        {trainrecord['loss_train_recon'][best_epoch]:.6f}\n")
                f.write(f"  Val Recon:          {trainrecord['loss_val_recon'][best_epoch]:.6f}\n")
            
            if len(trainrecord.get('loss_train_latentsim', [])) > 0:
                f.write(f"  Train LatentSim:    {trainrecord['loss_train_latentsim'][best_epoch]:.6f}\n")
                f.write(f"  Val LatentSim:      {trainrecord['loss_val_latentsim'][best_epoch]:.6f}\n")
            
            if len(trainrecord.get('loss_train_behavior', [])) > 0:
                f.write(f"  Train Behavior:     {trainrecord['loss_train_behavior'][best_epoch]:.6f}\n")
                f.write(f"  Val Behavior:       {trainrecord['loss_val_behavior'][best_epoch]:.6f}\n")
            
            # 行为学指标
            if len(trainrecord.get('train_behavior_mse', [])) > 0:
                f.write(f"\nBehavior Prediction:\n")
                f.write(f"  Train MSE:          {trainrecord['train_behavior_mse'][best_epoch]:.6f}\n")
                f.write(f"  Val MSE:            {trainrecord['val_behavior_mse'][best_epoch]:.6f}\n")
                f.write(f"  Train Pearson r:    {trainrecord['train_behavior_pearson'][best_epoch]:.6f}\n")
                f.write(f"  Val Pearson r:      {trainrecord['val_behavior_pearson'][best_epoch]:.6f}\n")
                f.write(f"  Train R²:           {trainrecord['train_behavior_r2'][best_epoch]:.6f}\n")
                f.write(f"  Val R²:             {trainrecord['val_behavior_r2'][best_epoch]:.6f}\n")
        
        # 测试集结果
        if 'best_test_loss' in trainrecord and not np.isnan(trainrecord['best_test_loss']):
            f.write("\n" + "-"*80 + "\n")
            f.write("TEST SET PERFORMANCE\n")
            f.write("-"*80 + "\n")
            f.write(f"Test Total Loss:      {trainrecord['best_test_loss']:.6f}\n")
            f.write(f"Test Recon Loss:      {trainrecord.get('best_test_recon', np.nan):.6f}\n")
            
            if not np.isnan(trainrecord.get('best_test_behavior_mse', np.nan)):
                f.write(f"\nTest Behavior Prediction:\n")
                f.write(f"  MSE:                {trainrecord['best_test_behavior_mse']:.6f}\n")
                f.write(f"  Pearson r:          {trainrecord['best_test_behavior_pearson']:.6f}\n")
                f.write(f"  R²:                 {trainrecord['best_test_behavior_r2']:.6f}\n")
        
        f.write("\n" + "="*80 + "\n")
    
    print(f"[OK] Saved: {summary_file}  (Text Summary)")
    
    # ========== 最终输出提示 ==========
    print(f"\n{'='*80}")
    print(f" All visualizations saved to: {os.path.abspath(out_dir)}")
    print(f"{'='*80}")
    print(f"\n Generated Files (5 total, optimized from 8):")
    print(f"  1. comprehensive_metrics.png      Main dashboard (all key metrics)")
    print(f"  2. individual_modal_losses.png   (Compare each modality)")
    if trainrecord.get("use_uncertainty_weighting", False):
        print(f"  3. modal_weights_evolution.png   (Dynamic weights over time)")
    print(f"  4. loss_components.png           (Recon/LatentSim/Contrast/Behavior)")
    print(f"  5. training_summary.txt          (Detailed text report)")
    print(f"\n Tip: Start with comprehensive_metrics.png for quick overview!")
    print(f"{'='*80}\n")

# ========== ：归一化重构损失函数 ==========
def normalized_recon_loss(pred, target, feature_std, eps=1e-8):
    """
    归一化的重构损失（RMSE / std）
    
    消除不同模态维度和尺度的影响
    
    Args:
        pred: 预测值 [batch, features]
        target: 真实值 [batch, features]
        feature_std: 该模态的特征标准差
        eps: 数值稳定项
    
    Returns:
        归一化的损失值
    """
    mse = F.mse_loss(pred, target)
    rmse = torch.sqrt(mse + eps)
    return rmse / (feature_std + eps)


# ========== ：基于Loss的动态权重模块 ==========
class LossBasedDynamicWeights:
    """
    基于loss大小动态调整权重
    
    策略：loss越大，权重越大（让高loss模态获得更多关注）
    
    Args:
        num_modalities: 模态数量
        mode: 权重计算模式
            - 'linear': 线性关系 (weight ~ loss)
            - 'square': 二次关系 (weight ~ loss^2, 更激进)
            - 'sqrt': 平方根关系 (weight ~ sqrt(loss), 更温和)
        alpha: 平滑系数（EMA），用于稳定权重变化
        update_interval: 多少个epoch更新一次权重
    """
    def __init__(self, num_modalities, mode='linear', alpha=0.9, update_interval=1):
        self.M = num_modalities
        self.mode = mode
        self.alpha = alpha
        self.update_interval = update_interval
        
        # 初始权重均为1
        self.weights = np.ones(num_modalities)
        self.loss_ema = None
        self.epoch = 0
        
        print(f"\n[Dynamic Weights] Initialized with mode='{mode}'")
        print(f"  Strategy: Higher loss → Higher weight")
        print(f"  Update interval: every {update_interval} epoch(s)\n")
    
    def update(self, current_losses):
        """
        根据当前loss更新权重
        
        策略：权重 >= 1.0（1是底线）
        - loss小 → 权重略大于1（如1.1-1.3）
        - loss大 → 权重大幅增加（如1.5-3.0）
        
        Args:
            current_losses: [loss1, loss2, ..., lossM] (list of floats)
        
        Returns:
            weights: [w1, w2, ..., wM] (numpy array)
        """
        current_losses = np.array(current_losses)
        
        # 初始化EMA
        if self.loss_ema is None:
            self.loss_ema = current_losses.copy()
        else:
            # 指数移动平均，平滑loss变化
            self.loss_ema = self.alpha * self.loss_ema + (1 - self.alpha) * current_losses
        
        self.epoch += 1
        
        # 定期更新权重
        if self.epoch % self.update_interval == 0:
            min_loss = np.min(self.loss_ema)
            max_loss = np.max(self.loss_ema)
            loss_range = max_loss - min_loss
            
            if loss_range < 1e-8:
                # 所有loss相同，权重都是1
                new_weights = np.ones(self.M)
            else:
                if self.mode == 'linear':
                    # 线性映射：将loss映射到 [1.0, 1.0 + scale] 范围
                    # loss最小的 → weight = 1.0
                    # loss最大的 → weight = 1.0 + scale
                    scale = 3.0  # 可以调整，越大权重差异越大
                    normalized = (self.loss_ema - min_loss) / loss_range
                    new_weights = 1.0 + scale * normalized
                    
                elif self.mode == 'square':
                    # 二次关系（更激进）
                    # loss最小的 → weight = 1.0
                    # loss最大的 → weight = 1.0 + scale
                    scale = 4.0
                    normalized = (self.loss_ema - min_loss) / loss_range
                    new_weights = 1.0 + scale * (normalized ** 2)
                    
                elif self.mode == 'sqrt':
                    # 平方根关系（更温和）
                    scale = 2.0
                    normalized = (self.loss_ema - min_loss) / loss_range
                    new_weights = 1.0 + scale * np.sqrt(normalized)
                
                else:
                    raise ValueError(f"Unknown mode: {self.mode}")
            
            self.weights = new_weights
        
        return self.weights.copy()
    
    def get_weights(self):
        """获取当前权重"""
        return self.weights.copy()
    
    def get_loss_ema(self):
        """获取当前的EMA loss"""
        return self.loss_ema.copy() if self.loss_ema is not None else None


# ========== 早停类（保持不变）==========
class EarlyStopping:
    """早停策略"""
    def __init__(self, patience=50, min_delta=1e-6, verbose=True):
        """
        Args:
            patience: 容忍多少个epoch没有改善
            min_delta: 认为有改善的最小变化量
            verbose: 是否打印早停信息
        """
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
        
    def __call__(self, val_loss, epoch):
        """
        检查是否应该早停
        
        Args:
            val_loss: 当前验证损失
            epoch: 当前epoch
        
        Returns:
            bool: 是否触发早停
        """
        score = -val_loss  # 转换为越大越好
        
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False
        
        if score > self.best_score + self.min_delta:
            # 有改善
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        else:
            # 没有改善
            self.counter += 1
            if self.counter >= self.patience:
                if self.verbose:
                    print(f"\n[Early Stopping] Triggered at epoch {epoch}")
                    print(f"[Early Stopping] Best epoch was {self.best_epoch} with val_loss={-self.best_score:.6f}")
                self.early_stop = True
                return True
        
        return False


def extract_fusion_features(net, dataloader, device, M):
    """
    提取所有样本的融合特征
    
    Args:
        net: 训练好的模型
        dataloader: 数据加载器
        device: 设备
        M: 模态数量
    
    Returns:
        all_z_fused: [N, latent] 所有样本的融合特征
        all_labels: [N, behavior_dim] 行为标签（如果有）
    """
    net.eval()
    all_z_fused = []
    all_labels = []
    
    print("Extracting fusion features from test set...")
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            # 获取输入
            x_list = []
            for i in range(M):
                x_i = batch[i]
                if not torch.is_tensor(x_i):
                    x_i = torch.tensor(x_i, dtype=torch.float32)
                x_list.append(x_i.to(device))
            
            # 获取标签（如果有）
            if len(batch) > M:
                y_batch = batch[M]
                if not torch.is_tensor(y_batch):
                    y_batch = torch.tensor(y_batch, dtype=torch.float32)
                all_labels.append(y_batch.cpu())
            
            # 前向传播获取潜在表示
            z_list = []
            for i in range(M):
                z_i, _ = net(x_list[i], encoder_index=i, decoder_index=i)
                z_list.append(z_i)
            
            # 融合
            z_fused = torch.stack(z_list, dim=0).mean(dim=0)
            all_z_fused.append(z_fused.cpu())
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed {batch_idx + 1} batches...")
    
    # 拼接所有batch
    all_z_fused = torch.cat(all_z_fused, dim=0)
    
    if all_labels:
        all_labels = torch.cat(all_labels, dim=0)
    else:
        all_labels = None
    
    print(f"✓ Extracted {all_z_fused.shape[0]} samples")
    print(f"  Feature dimension: {all_z_fused.shape[1]}")
    
    return all_z_fused, all_labels


def compute_distance_statistics(z_fused):
    """
    计算样本间距离统计
    """
    print("\nComputing pairwise distances...")
    
    # 计算欧氏距离矩阵
    distances = torch.cdist(z_fused, z_fused, p=2)
    
    # 去掉对角线（自己与自己的距离）
    mask = ~torch.eye(distances.shape[0], dtype=torch.bool)
    neg_distances = distances[mask]
    
    # 统计
    stats = {
        'mean': float(neg_distances.mean()),
        'std': float(neg_distances.std()),
        'min': float(neg_distances.min()),
        'max': float(neg_distances.max()),
        'median': float(neg_distances.median()),
        'q25': float(torch.quantile(neg_distances, 0.25)),
        'q75': float(torch.quantile(neg_distances, 0.75)),
        'distance_matrix': distances.numpy(),
        'neg_distances': neg_distances.numpy(),
    }
    
    print(f"\n{'='*60}")
    print("样本间距离统计 (Test Set)")
    print(f"{'='*60}")
    print(f"平均距离:   {stats['mean']:.4f}")
    print(f"标准差:     {stats['std']:.4f}")
    print(f"最小距离:   {stats['min']:.4f}")
    print(f"中位数:     {stats['median']:.4f}")
    print(f"最大距离:   {stats['max']:.4f}")
    print(f"25分位数:   {stats['q25']:.4f}")
    print(f"75分位数:   {stats['q75']:.4f}")
    print(f"{'='*60}")
    
    # 评估对比学习效果
    print(f"\n对比学习效果评估:")
    if stats['mean'] > 2.0:
        print("  ✓✓✓ 优秀 - 样本分离度很好")
    elif stats['mean'] > 1.5:
        print("  ✓✓ 良好 - 样本有明显分离")
    elif stats['mean'] > 1.0:
        print("  ✓ 一般 - 样本分离度中等")
    else:
        print("  ✗ 较差 - 样本过于聚集")
    
    if stats['min'] > 0.5:
        print("  ✓ 没有严重重叠的样本")
    elif stats['min'] > 0.3:
        print("  ⚠ 存在部分重叠样本")
    else:
        print("  ✗ 样本重叠严重")
    
    return stats


def plot_tsne_visualization(z_fused, labels=None, save_path='tsne_fusion_features.png'):
    """
    t-SNE降维可视化（推荐用于看分离效果）
    """
    print(f"\nPerforming t-SNE (may take a few minutes)...")
    
    # t-SNE降维到2D
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(z_fused)-1))
    z_2d = tsne.fit_transform(z_fused.numpy())
    
    # 创建图形
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # 左图：不带标签的散点图
    ax1 = axes[0]
    scatter1 = ax1.scatter(z_2d[:, 0], z_2d[:, 1], 
                          alpha=0.6, s=50, c='blue', edgecolors='black', linewidth=0.5)
    
    # 添加样本编号（只显示部分，避免太密集）
    n_samples = len(z_2d)
    step = max(1, n_samples // 20)  # 最多显示20个标签
    for i in range(0, n_samples, step):
        ax1.annotate(f'{i}', (z_2d[i, 0], z_2d[i, 1]), 
                    fontsize=8, alpha=0.5)
    
    ax1.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax1.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax1.set_title('t-SNE Visualization of Fusion Features (All Samples)', 
                 fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 右图：带行为标签的散点图（如果有）
    ax2 = axes[1]
    if labels is not None and len(labels.shape) > 0:
        if labels.shape[1] == 1:
            # 单个行为变量
            scatter2 = ax2.scatter(z_2d[:, 0], z_2d[:, 1], 
                                  c=labels.numpy()[:, 0],
                                  cmap='viridis', alpha=0.6, s=50, 
                                  edgecolors='black', linewidth=0.5)
            plt.colorbar(scatter2, ax=ax2, label='Behavior Value')
            ax2.set_title('t-SNE colored by Behavior Label', 
                         fontsize=14, fontweight='bold')
        else:
            # 多个行为变量，使用第一个
            scatter2 = ax2.scatter(z_2d[:, 0], z_2d[:, 1], 
                                  c=labels.numpy()[:, 0],
                                  cmap='viridis', alpha=0.6, s=50,
                                  edgecolors='black', linewidth=0.5)
            plt.colorbar(scatter2, ax=ax2, label='Behavior Var 1')
            ax2.set_title('t-SNE colored by Behavior (1st variable)', 
                         fontsize=14, fontweight='bold')
    else:
        # 没有标签，使用随机颜色区分
        colors = plt.cm.tab20(np.linspace(0, 1, len(z_2d)))
        scatter2 = ax2.scatter(z_2d[:, 0], z_2d[:, 1], 
                              c=colors, alpha=0.6, s=50,
                              edgecolors='black', linewidth=0.5)
        ax2.set_title('t-SNE with Random Colors (Each Sample)', 
                     fontsize=14, fontweight='bold')
    
    ax2.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax2.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved t-SNE visualization: {save_path}")


def plot_pca_visualization(z_fused, labels=None, save_path='pca_fusion_features.png'):
    """
    PCA降维可视化
    """
    print(f"\nPerforming PCA...")
    
    # PCA降维到2D
    pca = PCA(n_components=2)
    z_2d = pca.fit_transform(z_fused.numpy())
    
    # 创建图形
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # 左图：散点图
    ax1 = axes[0]
    scatter1 = ax1.scatter(z_2d[:, 0], z_2d[:, 1], 
                          alpha=0.6, s=50, c='blue', edgecolors='black', linewidth=0.5)
    
    ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} var)', fontsize=12)
    ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} var)', fontsize=12)
    ax1.set_title('PCA Visualization of Fusion Features', 
                 fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 右图：带行为标签
    ax2 = axes[1]
    if labels is not None and len(labels.shape) > 0:
        if labels.shape[1] == 1:
            scatter2 = ax2.scatter(z_2d[:, 0], z_2d[:, 1], 
                                  c=labels.numpy()[:, 0],
                                  cmap='viridis', alpha=0.6, s=50,
                                  edgecolors='black', linewidth=0.5)
            plt.colorbar(scatter2, ax=ax2, label='Behavior Value')
        else:
            scatter2 = ax2.scatter(z_2d[:, 0], z_2d[:, 1], 
                                  c=labels.numpy()[:, 0],
                                  cmap='viridis', alpha=0.6, s=50,
                                  edgecolors='black', linewidth=0.5)
            plt.colorbar(scatter2, ax=ax2, label='Behavior Var 1')
    else:
        colors = plt.cm.tab20(np.linspace(0, 1, len(z_2d)))
        scatter2 = ax2.scatter(z_2d[:, 0], z_2d[:, 1], 
                              c=colors, alpha=0.6, s=50,
                              edgecolors='black', linewidth=0.5)
    
    ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} var)', fontsize=12)
    ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} var)', fontsize=12)
    ax2.set_title('PCA colored by Behavior', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved PCA visualization: {save_path}")


def plot_distance_distribution(stats, save_path='distance_distribution.png'):
    """
    绘制样本间距离分布直方图
    """
    print(f"\nPlotting distance distribution...")
    
    distances = stats['neg_distances']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左图：直方图
    ax1 = axes[0]
    ax1.hist(distances, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
    ax1.axvline(stats['mean'], color='red', linestyle='--', linewidth=2, 
               label=f"Mean: {stats['mean']:.3f}")
    ax1.axvline(stats['median'], color='orange', linestyle='--', linewidth=2,
               label=f"Median: {stats['median']:.3f}")
    ax1.set_xlabel('Pairwise Distance', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Distribution of Pairwise Distances', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 右图：累积分布
    ax2 = axes[1]
    sorted_distances = np.sort(distances)
    cumulative = np.arange(1, len(sorted_distances) + 1) / len(sorted_distances)
    ax2.plot(sorted_distances, cumulative, linewidth=2, color='steelblue')
    ax2.axvline(stats['mean'], color='red', linestyle='--', linewidth=2,
               label=f"Mean: {stats['mean']:.3f}")
    ax2.axhline(0.5, color='gray', linestyle=':', alpha=0.5)
    ax2.set_xlabel('Pairwise Distance', fontsize=12)
    ax2.set_ylabel('Cumulative Probability', fontsize=12)
    ax2.set_title('Cumulative Distribution of Distances', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved distance distribution: {save_path}")


def plot_similarity_heatmap(stats, max_samples=100, save_path='similarity_heatmap.png'):
    """
    绘制样本间相似度矩阵热图
    """
    print(f"\nPlotting similarity heatmap...")
    
    distance_matrix = stats['distance_matrix']
    
    # 如果样本太多，只显示前max_samples个
    if distance_matrix.shape[0] > max_samples:
        distance_matrix = distance_matrix[:max_samples, :max_samples]
        print(f"  (Showing first {max_samples} samples)")
    
    # 转换为相似度（距离越小，相似度越高）
    # similarity = 1 / (1 + distance)
    similarity_matrix = 1.0 / (1.0 + distance_matrix)
    
    # 绘制热图
    plt.figure(figsize=(12, 10))
    sns.heatmap(similarity_matrix, 
                cmap='RdYlBu_r',  # 红色=相似，蓝色=不相似
                cbar_kws={'label': 'Similarity (higher = more similar)'},
                xticklabels=False, yticklabels=False,
                square=True)
    
    plt.title('Pairwise Similarity Matrix (Test Set)', 
             fontsize=14, fontweight='bold')
    plt.xlabel('Sample Index', fontsize=12)
    plt.ylabel('Sample Index', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved similarity heatmap: {save_path}")


def visualize_fusion_features_complete(
    net, 
    test_loader, 
    device, 
    M,
    output_dir='result/fusion_feature_analysis',
    contrastive_loss_image=None
):
    """
    完整的融合特征可视化分析流程
    
    Args:
        net: 训练好的模型
        test_loader: 测试集数据加载器
        device: 设备
        M: 模态数量
        output_dir: 输出目录
        contrastive_loss_image: 对比损失曲线图路径（可选）
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("融合特征完整分析")
    print("="*60)
    
    # 分析对比损失曲线（如果提供）
    if contrastive_loss_image:
        analyze_contrastive_loss_curve(contrastive_loss_image)
    
    # 1. 提取特征
    z_fused, labels = extract_fusion_features(net, test_loader, device, M)
    
    # 2. 计算距离统计
    stats = compute_distance_statistics(z_fused)
    
    # 3. t-SNE可视化（最重要）
    plot_tsne_visualization(
        z_fused, 
        labels, 
        save_path=os.path.join(output_dir, 'tsne_fusion_features.png')
    )
    
    # 4. PCA可视化
    plot_pca_visualization(
        z_fused, 
        labels, 
        save_path=os.path.join(output_dir, 'pca_fusion_features.png')
    )
    
    # 5. 距离分布
    plot_distance_distribution(
        stats, 
        save_path=os.path.join(output_dir, 'distance_distribution.png')
    )
    
    # 6. 相似度热图
    plot_similarity_heatmap(
        stats, 
        max_samples=100,
        save_path=os.path.join(output_dir, 'similarity_heatmap.png')
    )
    
    # 7. 保存统计信息
    stats_file = os.path.join(output_dir, 'distance_statistics.txt')
    with open(stats_file, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("Sample Distance Statistics (Test Set)\n")
        f.write("="*60 + "\n")
        f.write(f"Number of samples:   {len(z_fused)}\n")
        f.write(f"Feature dimension:   {z_fused.shape[1]}\n")
        f.write(f"Mean distance:       {stats['mean']:.4f}\n")
        f.write(f"Std deviation:       {stats['std']:.4f}\n")
        f.write(f"Min distance:        {stats['min']:.4f}\n")
        f.write(f"Median distance:     {stats['median']:.4f}\n")
        f.write(f"Max distance:        {stats['max']:.4f}\n")
        f.write(f"25th percentile:     {stats['q25']:.4f}\n")
        f.write(f"75th percentile:     {stats['q75']:.4f}\n")
        f.write("="*60 + "\n")
    
    print(f"\n{'='*60}")
    print(f"分析完成！所有结果保存在: {os.path.abspath(output_dir)}")
    print(f"{'='*60}")
    print(f"\n生成的文件:")
    print(f"  1. tsne_fusion_features.png      - t-SNE可视化 (主要)")
    print(f"  2. pca_fusion_features.png       - PCA可视化")
    print(f"  3. distance_distribution.png     - 距离分布直方图")
    print(f"  4. similarity_heatmap.png        - 相似度热图")
    print(f"  5. distance_statistics.txt       - 统计数据")
    print(f"{'='*60}\n")
    
    return z_fused, labels, stats

__all__ = [
    "random_train_val_test_split",
    "flatten",
    "stable_intersection",
    "reindex_by_common",
    "load_behav",
    "align_behav_to_subjects",
    "generate_training_paths",
    "init_weights",
    "xycorr",
    "correye",
    "make_latent_activation",
    "visualize_reconstruction",
    "plot_modality_loss_curves",  # 
    "normalized_recon_loss",
    "EarlyStopping",
    "LossBasedDynamicWeights",
    "visualize_fusion_features_complete",
    "extract_fusion_features",
    "compute_distance_statistics",
    "plot_tsne_visualization",
    "plot_pca_visualization",
    "plot_distance_distribution",
    "plot_similarity_heatmap",
]