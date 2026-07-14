import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List
from MultiOmicsPredictor.utils import init_weights, make_latent_activation

# ========== 版本号（可选）==========
try:
    from .utils import get_version
except ImportError:
    def get_version(include_date=False):
        return "Lite"


# ========== 工具层：Normalize ==========
class Normalize(nn.Module):
    def __init__(self, p=2, dim=1, eps=1e-12):
        super().__init__()
        self.p = p
        self.dim = dim
        self.eps = eps

    def forward(self, x):
        return F.normalize(x, p=self.p, dim=self.dim, eps=self.eps)


# ========== 行为学预测头 ==========
class BehaviorHead(nn.Module):
    """
    改进的行为学预测头
    
    结构: Linear -> LayerNorm -> GELU -> Dropout -> Linear
    
    相比原版（单层Linear）的改进：
    1. 增加一个隐藏层，提升非线性表达能力
    2. LayerNorm 稳定训练
    3. Dropout 防止过拟合
    """
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.5,
    ):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ========== MultiOmicsPredictor ==========
class MultiOmicsPredictor(nn.Module):
    """
    多模态自编码器（Joint Only）
    
    功能：
    - 模态级全局注意力权重
    - 改进的行为学预测头（增加隐藏层+Dropout）
    """
    def __init__(
        self,
        inputsize_list,
        latentsize=128,
        hiddenlayers=None,
        dropout=0.0,
        latent_activation=None,
        latent_normalize=False,
        linear_include_bias=True,
        no_bias_for_outer_layers=False,
        dropout_final_layer=None,
        behavior_out_dim=None,
        # ========== 模态注意力参数 ==========
        use_modality_attention=True,
        attention_temperature=1.0,
        # ========== 新增：行为学预测头参数 ==========
        behavior_hidden_dim=128,      # 预测头隐藏层维度
        behavior_dropout=0.5,         # 预测头dropout（建议0.3-0.5）
    ):
        super().__init__()

        # ---------- 参数标准化 ----------
        if hiddenlayers is None:
            hiddenlayers = []

        if latent_activation == "none":
            latent_activation = None
        
        self.inputsize_list = list(inputsize_list)
        self.num_modalities = len(self.inputsize_list)
        self.latentsize = int(latentsize)
        self.hiddenlayers = list(hiddenlayers)
        self.dropout = float(dropout)
        self.latent_activation = latent_activation
        self.latent_normalize = bool(latent_normalize)
        self.linear_include_bias = bool(linear_include_bias)
        self.no_bias_for_outer_layers = bool(no_bias_for_outer_layers)
        self.dropout_final_layer = dropout_final_layer
        
        # ========== 模态注意力参数 ==========
        self.use_modality_attention = use_modality_attention
        self.attention_temperature = attention_temperature
        
        # ========== 行为学预测头参数 ==========
        self.behavior_hidden_dim = behavior_hidden_dim
        self.behavior_dropout = behavior_dropout
    
        # ---------- 结构容器 ----------
        self.encoder_list = nn.ModuleList()
        self.decoder_list = nn.ModuleList()
        self._latent_normalizer = Normalize(p=2, dim=1, eps=1e-12)

        # ========== 全局模态权重 ==========
        if self.use_modality_attention:
            self.modality_weights = nn.Parameter(torch.zeros(self.num_modalities))
        else:
            self.modality_weights = None

        # ========== 构建每个模态的 encoder/decoder ==========
        for i_input, inputsize in enumerate(self.inputsize_list):
            enc_size_list = [int(inputsize)] + self.hiddenlayers + [self.latentsize]
            dec_size_list = enc_size_list[::-1]

            # -------------------- Encoder --------------------
            enc_layers = []
            for li in range(len(enc_size_list) - 1):
                in_dim, out_dim = enc_size_list[li], enc_size_list[li + 1]

                do_bias = self.linear_include_bias
                if li == 0 and self.no_bias_for_outer_layers:
                    do_bias = False

                enc_layers.append(nn.Linear(in_dim, out_dim, bias=do_bias))

                is_last = (li == len(enc_size_list) - 2)
                if not is_last:
                    if self.dropout > 0:
                        enc_layers.append(nn.Dropout(self.dropout))
                    enc_layers.append(nn.GELU())

            lat_act = make_latent_activation(self.latent_activation)
            if lat_act is not None:
                enc_layers.append(lat_act)

            if self.latent_normalize:
                enc_layers.append(self._latent_normalizer)

            self.encoder_list.append(nn.Sequential(*enc_layers))

            # -------------------- Decoder --------------------
            dec_layers = []

            for li in range(len(dec_size_list) - 1):
                in_dim, out_dim = dec_size_list[li], dec_size_list[li + 1]

                do_bias = self.linear_include_bias
                if li == (len(dec_size_list) - 2) and self.no_bias_for_outer_layers:
                    do_bias = False

                dec_layers.append(nn.Linear(in_dim, out_dim, bias=do_bias))

                is_last = (li == len(dec_size_list) - 2)
                if not is_last:
                    if self.dropout > 0:
                        dec_layers.append(nn.Dropout(self.dropout))
                    dec_layers.append(nn.GELU())
                else:
                    dfinal = self.dropout_final_layer
                    if dfinal is not None and float(dfinal) > 0:
                        dec_layers.append(nn.Dropout(float(dfinal)))

            self.decoder_list.append(nn.Sequential(*dec_layers))

        # ---------- 初始化参数 ----------
        init_weights(self)
        
        # ========== 初始化 behavior_head ==========
        self.behavior_out_dim = behavior_out_dim
        self.behavior_head = None
        
        if behavior_out_dim is not None and int(behavior_out_dim) > 0:
            self.behavior_head = BehaviorHead(
                input_dim=self.latentsize,
                output_dim=int(behavior_out_dim),
                hidden_dim=self.behavior_hidden_dim,
                dropout=self.behavior_dropout,
            )
            
            # 打印预测头配置
            num_params = sum(p.numel() for p in self.behavior_head.parameters())
            print(f"[BehaviorHead] {self.latentsize} -> {self.behavior_hidden_dim} -> {behavior_out_dim}, "
                  f"dropout={self.behavior_dropout}, params={num_params:,}")

    # ========== 获取归一化后的模态权重 ==========
    def get_attention_weights(self) -> torch.Tensor:
        if self.modality_weights is None:
            return torch.ones(self.num_modalities, device=next(self.parameters()).device) / self.num_modalities
        return F.softmax(self.modality_weights / self.attention_temperature, dim=0)
    
    # ========== 融合多模态latent ==========
    def fuse_latents(self, z_list: List[torch.Tensor]) -> torch.Tensor:
        weights = self.get_attention_weights()
        z_stack = torch.stack(z_list, dim=0)
        z_fused = (weights.view(-1, 1, 1) * z_stack).sum(dim=0)
        return z_fused

    def predict_behavior(self, z_fused):
        if self.behavior_head is None:
            raise RuntimeError("behavior_head is None. Please set behavior_out_dim>0.")
        return self.behavior_head(z_fused)

    def forward(self, x, encoder_index, decoder_index):
        encoder_index = int(encoder_index)
        decoder_index = int(decoder_index)

        z = self.encoder_list[encoder_index](x)
        yhat = self.decoder_list[decoder_index](z)
        return z, yhat

    # ========== 打印模态重要性 ==========
    def print_modality_importance(self, modality_names: List[str] = None):
        with torch.no_grad():
            weights = self.get_attention_weights().cpu().numpy()
        
        if modality_names is None:
            modality_names = [f"Modality_{i}" for i in range(self.num_modalities)]
        
        print("\n" + "="*60)
        print("模态重要性权重 (Modality Importance Weights)")
        print("="*60)
        
        sorted_idx = weights.argsort()[::-1]
        
        for rank, idx in enumerate(sorted_idx):
            bar = "█" * int(weights[idx] * 40)
            print(f"  {rank+1}. {modality_names[idx]:25s}: {weights[idx]:.4f} ({weights[idx]*100:.1f}%) {bar}")
        
        print("="*60 + "\n")
        
        return weights

    def prettystring(self):
        out = f"latent{self.latentsize}"
        if len(self.hiddenlayers) == 0:
            out += "_0layer"
        else:
            out += "_layers" + "-".join([str(x) for x in self.hiddenlayers])

        out += "_GELU"

        if not self.linear_include_bias:
            out += "_nobias"
        if self.linear_include_bias and self.no_bias_for_outer_layers:
            out += "_nobiasio"

        if self.latent_normalize:
            out += "_latentunit"
        if self.latent_activation is not None and self.latent_activation != "none":
            out += "_latent." + str(self.latent_activation)

        if self.dropout > 0:
            out += f"_drop{self.dropout:g}"

        if self.dropout_final_layer is not None:
            out += f"x{float(self.dropout_final_layer):g}"
        
        if self.use_modality_attention:
            out += f"_attn-t{self.attention_temperature}"

        return out

    # ========== checkpoint：保存 / 加载 ==========
    def save_checkpoint(self, filename, extra_dict=None):
        checkpoint = {"state_dict": self.state_dict()}
        checkpoint["krakencoder_version"] = get_version(include_date=True)
        checkpoint["input_size_list"] = self.inputsize_list
        checkpoint["latentsize"] = self.latentsize
        checkpoint["hiddenlayers"] = self.hiddenlayers
        checkpoint["dropout"] = self.dropout
        checkpoint["latent_activation"] = self.latent_activation
        checkpoint["latent_normalize"] = self.latent_normalize
        checkpoint["linear_include_bias"] = self.linear_include_bias
        checkpoint["no_bias_for_outer_layers"] = self.no_bias_for_outer_layers
        checkpoint["dropout_final_layer"] = self.dropout_final_layer
        checkpoint["behavior_out_dim"] = self.behavior_out_dim
        checkpoint["use_modality_attention"] = self.use_modality_attention
        checkpoint["attention_temperature"] = self.attention_temperature
        # 新增
        checkpoint["behavior_hidden_dim"] = self.behavior_hidden_dim
        checkpoint["behavior_dropout"] = self.behavior_dropout

        if extra_dict is not None:
            checkpoint.update(extra_dict)

        torch.save(checkpoint, filename)

    @staticmethod
    def load_checkpoint(filename, checkpoint_override=None, eval_mode=False):
        checkpoint = torch.load(filename, map_location="cpu")

        checkpoint.setdefault("linear_include_bias", True)
        checkpoint.setdefault("no_bias_for_outer_layers", False)
        checkpoint.setdefault("dropout_final_layer", None)
        checkpoint.setdefault("behavior_out_dim", None)
        checkpoint.setdefault("use_modality_attention", False)
        checkpoint.setdefault("attention_temperature", 1.0)
        # 新增参数默认值（兼容旧模型）
        checkpoint.setdefault("behavior_hidden_dim", 128)
        checkpoint.setdefault("behavior_dropout", 0.5)
        
        for old_param in ["skip_GELU", "leakyGELU_negative_slope", "GELU_tanh_alternate"]:
            checkpoint.pop(old_param, None)

        if checkpoint_override is not None:
            checkpoint.update(checkpoint_override)

        net = MultiOmicsPredictor(
            checkpoint["input_size_list"],
            latentsize=checkpoint["latentsize"],
            hiddenlayers=checkpoint["hiddenlayers"],
            dropout=checkpoint["dropout"],
            latent_activation=checkpoint["latent_activation"],
            latent_normalize=checkpoint["latent_normalize"],
            linear_include_bias=checkpoint["linear_include_bias"],
            no_bias_for_outer_layers=checkpoint["no_bias_for_outer_layers"],
            dropout_final_layer=checkpoint["dropout_final_layer"],
            behavior_out_dim=checkpoint["behavior_out_dim"],
            use_modality_attention=checkpoint["use_modality_attention"],
            attention_temperature=checkpoint["attention_temperature"],
            behavior_hidden_dim=checkpoint["behavior_hidden_dim"],
            behavior_dropout=checkpoint["behavior_dropout"],
        )

        net.load_state_dict(checkpoint["state_dict"])

        if eval_mode:
            net.eval()

        extra_dict = checkpoint.copy()
        del extra_dict["state_dict"]
        return net, extra_dict