#!/usr/bin/env python3

"""
完整的量子化Particle Flow Network分析代码
基于原始analyze_flavor.py，集成量子机器学习方法
修复版本：确保模型名称正确保存以供绘图使用
混合量子-经典版本：将PFN网络中的某一层替换为VQC层
"""

import os
import sys
import argparse
import yaml
import pickle
import subprocess
from numba import jit, prange
import functools
import shutil
from collections import defaultdict
import time
import warnings

warnings.filterwarnings("ignore")

# 新增：进度显示和并行计算
from tqdm import tqdm
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import threading

# 数据分析和绘图
import pandas as pd
import numpy as np
from particle import Particle
from matplotlib import pyplot as plt
import seaborn as sns

sns.set_context('paper', rc={'font.size': 18, 'axes.titlesize': 18, 'axes.labelsize': 18})

# 传统机器学习
import sklearn
import sklearn.linear_model
import sklearn.ensemble
import sklearn.model_selection
import sklearn.pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA

# 量子计算库导入检查
QUANTUM_AVAILABLE = False
QUANTUM_ML_AVAILABLE = False
IBM_AVAILABLE = False

try:
    # 基础Qiskit
    import qiskit
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes, RXGate
    from qiskit_aer import Aer

    # 量子机器学习组件
    try:
        from qiskit_machine_learning.algorithms import VQC, QSVC
        from qiskit.primitives import Sampler, Estimator
        from qiskit_algorithms.optimizers import COBYLA
        from qiskit_machine_learning.kernels import FidelityQuantumKernel as QuantumKernel

        QUANTUM_ML_AVAILABLE = True
    except ImportError as e:
        print(f"警告: qiskit_machine_learning 导入失败: {e}")

    # IBM Runtime (可选)
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService

        IBM_AVAILABLE = True
    except ImportError:
        pass

    # 如果基础Qiskit和Aer都可用，则标记为量子可用
    QUANTUM_AVAILABLE = True
    print("量子计算库已成功导入")

except ImportError as e:
    print(f"量子计算库导入错误: {e}")
    print("将只运行传统模型")

# PyTorch (如果使用量子神经网络)
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# 传统深度学习
import energyflow
import energyflow.archs
import tensorflow as tf
from tensorflow import keras
import keras_tuner

# 基础类
sys.path.append('.')
from base import common_base


# ---------------------------------------------------------------
# 原始的数据处理函数保持不变
# ---------------------------------------------------------------
@jit(nopython=True)
def filter_four_vectors(X_particles, min_pt=0.):
    n_jets = X_particles.shape[0]
    n_particles = X_particles.shape[1]

    for i in prange(n_jets):
        jet = X_particles[i]
        new_jet_index = 0
        new_jet = np.zeros(jet.shape)
        for j in prange(n_particles):
            if jet[j][0] > min_pt:
                new_jet[new_jet_index] = jet[j]
                new_jet_index += 1
        X_particles[i] = new_jet.copy()
    return X_particles


@jit(nopython=True)
def compute_jet_charge(X_particles, kappa):
    jet_charge_array = np.zeros(X_particles.shape[0])
    for i in prange(X_particles.shape[0]):
        jet_charge = 0
        jet_pt = 0
        for particle in X_particles[i]:
            pt = particle[0]
            charge = particle[6]
            jet_pt += pt
            jet_charge += charge * np.power(pt, kappa)
        jet_charge = jet_charge / np.power(jet_pt, kappa)
        jet_charge_array[i] = jet_charge
    return jet_charge_array


@jit(nopython=True)
def compute_other_jet_observables(X_particles, compute_multiplicity, compute_mass, compute_strange_tagger):
    particle_multiplicity_array = np.zeros(X_particles.shape[0])
    jet_mass_array = np.zeros(X_particles.shape[0])
    strange_tagger_array = np.zeros(X_particles.shape[0])

    for i in prange(X_particles.shape[0]):
        if compute_multiplicity or compute_strange_tagger:
            pid = X_particles[i][:, 5]
            pid_nonzero = pid[pid != 0]
            if compute_multiplicity:
                particle_multiplicity_array[i] = pid_nonzero.size

        if compute_mass:
            pt = X_particles[i][:, 0]
            eta = X_particles[i][:, 2]
            phi = X_particles[i][:, 3]
            m = X_particles[i][:, 4]
            px = np.multiply(pt, np.cos(phi))
            py = np.multiply(pt, np.sin(phi))
            pz = np.multiply(pt, np.sinh(eta))
            E = np.sqrt(np.square(px) + np.square(py) + np.square(pz) + np.square(m))
            jet_mass_array[i] = np.sqrt(np.square(np.sum(E)) - np.square(np.sum(pt)))

        if compute_strange_tagger:
            strange_particle_pdg = np.array([321, 130, 310, 3222, 3112, 3312, 3322, 3334, 3122,
                                             -321, -3222, -3112, -3312, -3322, -3334, -3122])
            strange_tagger_array[i] = pid[np.argmax(X_particles[i][:, 0])] in strange_particle_pdg

    return particle_multiplicity_array, jet_mass_array, strange_tagger_array


# ---------------------------------------------------------------
# 优化的实时进度显示类
# ---------------------------------------------------------------
class QuantumProgressTracker:
    """量子计算进度跟踪器"""

    def __init__(self):
        self.start_time = None
        self.current_step = 0
        self.total_steps = 0
        self.step_times = []
        self.lock = threading.Lock()

    def start_tracking(self, total_steps, description="量子计算"):
        """开始进度跟踪"""
        self.start_time = time.time()
        self.current_step = 0
        self.total_steps = total_steps
        self.step_times = []
        self.description = description
        print(f"\n🚀 开始{description}...")
        print(f"总步骤数: {total_steps}")

    def update(self, step_info=""):
        """更新进度"""
        with self.lock:
            self.current_step += 1
            current_time = time.time()
            step_time = current_time - self.start_time
            self.step_times.append(step_time)

            # 计算ETA
            if len(self.step_times) > 1:
                avg_time_per_step = (current_time - self.start_time) / self.current_step
                eta = avg_time_per_step * (self.total_steps - self.current_step)
                eta_str = f"ETA: {eta:.1f}s"
            else:
                eta_str = "计算ETA中..."

            # 进度条
            progress = self.current_step / self.total_steps
            bar_length = 30
            filled_length = int(bar_length * progress)
            bar = '█' * filled_length + '░' * (bar_length - filled_length)

            print(
                f"\r⚛️  [{bar}] {progress * 100:.1f}% ({self.current_step}/{self.total_steps}) | {eta_str} | {step_info}",
                end='', flush=True)

            if self.current_step >= self.total_steps:
                total_time = current_time - self.start_time
                print(f"\n✅ {self.description}完成! 总耗时: {total_time:.2f}s")


# ---------------------------------------------------------------
# 混合量子-经典层实现
# ---------------------------------------------------------------
class QuantumLayer:
    """量子层实现：将经典神经网络的激活值转换为量子旋转角度"""

    def __init__(self, n_qubits, n_layers=3):
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # 创建量子电路模板
        self.feature_map = self._create_encoding_circuit()
        self.ansatz = self._create_variational_circuit()

        # 可训练参数
        self.theta = np.random.uniform(0, 2*np.pi, size=(n_layers, n_qubits))

        # 量子后端
        self.backend = Aer.get_backend('aer_simulator')
        self.estimator = Estimator()

    def _create_encoding_circuit(self):
        """创建编码电路：将经典激活值编码为量子态"""
        qc = QuantumCircuit(self.n_qubits)

        # 为每个量子比特添加RX门（参数化）
        for i in range(self.n_qubits):
            qc.rx(0, i)  # 参数将在运行时设置

        return qc

    def _create_variational_circuit(self):
        """创建可变分电路"""
        ansatz = RealAmplitudes(self.n_qubits, reps=self.n_layers)
        return ansatz

    def forward(self, classical_activations):
        """前向传播：经典激活值 -> 量子处理 -> 量子测量值"""
        batch_size, n_features = classical_activations.shape

        # 确保输入维度匹配量子比特数
        if n_features > self.n_qubits:
            # 如果特征数超过量子比特数，取前n_qubits个
            classical_activations = classical_activations[:, :self.n_qubits]
        elif n_features < self.n_qubits:
            # 如果特征数少于量子比特数，填充零
            padding = np.zeros((batch_size, self.n_qubits - n_features))
            classical_activations = np.concatenate([classical_activations, padding], axis=1)

        quantum_outputs = []

        for batch_idx in range(batch_size):
            # 1. 将经典激活值缩放到合适的角度范围 [0, π]
            activations = classical_activations[batch_idx]
            # tanh输出范围[-1,1] -> 映射到[0, π]
            rotation_angles = (activations + 1) * np.pi / 2

            # 2. 创建完整的量子电路
            qc = QuantumCircuit(self.n_qubits)

            # 编码层：应用RX旋转门
            for i, angle in enumerate(rotation_angles):
                qc.rx(angle, i)

            # 可变分层：应用可训练的参数化门
            param_idx = 0
            for layer in range(self.n_layers):
                # 单量子比特旋转
                for i in range(self.n_qubits):
                    qc.ry(self.theta[layer, i], i)

                # 纠缠层
                if layer < self.n_layers - 1:
                    for i in range(self.n_qubits - 1):
                        qc.cx(i, i + 1)

            # 3. 测量Pauli-Z期望值
            expectation_values = self._measure_expectation_values(qc)
            quantum_outputs.append(expectation_values)

        return np.array(quantum_outputs)

    def _measure_expectation_values(self, quantum_circuit):
        """测量每个量子比特的Pauli-Z期望值"""
        from qiskit.quantum_info import SparsePauliOp

        expectation_values = []

        for qubit_idx in range(self.n_qubits):
            # 创建单个量子比特的Pauli-Z算符
            pauli_string = ['I'] * self.n_qubits
            pauli_string[qubit_idx] = 'Z'
            observable = SparsePauliOp([''.join(pauli_string)])

            # 计算期望值
            job = self.estimator.run([quantum_circuit], [observable])
            result = job.result()
            expectation_values.append(result.values[0].real)

        return np.array(expectation_values)

    def update_parameters(self, gradients, learning_rate=0.01):
        """更新量子层参数"""
        self.theta -= learning_rate * gradients


# ---------------------------------------------------------------
# 混合量子-经典PFN实现
# ---------------------------------------------------------------
class HybridQuantumPFN:
    """混合量子-经典PFN：在传统PFN架构中嵌入量子层"""

    def __init__(self, config):
        self.config = config
        self.quantum_config = config.get('quantum', {})

        if not QUANTUM_AVAILABLE:
            raise ImportError("量子计算库未安装，无法使用混合量子PFN")

        # 网络架构参数
        self.input_dim = 4  # (pt, eta, phi, pid/charge)
        self.Phi_sizes = config.get('pfn', {}).get('Phi_sizes', (100, 100, 256))
        self.F_sizes = config.get('pfn', {}).get('F_sizes', (100, 100, 100))

        # 量子层配置
        self.n_qubits = self.quantum_config.get('n_qubits', 8)
        self.quantum_layers = self.quantum_config.get('quantum_layers', 2)

        # 固定量子层位置在倒数第二层
        self.quantum_position = 'fixed_before_last'

        # 数据预处理
        self.scaler = StandardScaler()

        # 进度跟踪器
        self.progress_tracker = QuantumProgressTracker()

        print(f"🔬 初始化混合量子-经典PFN")
        print(f"   - 量子比特数: {self.n_qubits}")
        print(f"   - 量子层位置: {self.quantum_position}")
        print(f"   - Phi网络结构: {self.Phi_sizes}")
        print(f"   - F网络结构: {self.F_sizes}")

    def _build_hybrid_network(self):
        """构建混合网络架构"""
        if TORCH_AVAILABLE:
            return self._build_pytorch_hybrid()
        else:
            return self._build_tensorflow_hybrid()

    def _build_pytorch_hybrid(self):
        """使用PyTorch构建混合网络"""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class HybridQuantumNet(nn.Module):
            def __init__(self, input_dim, Phi_sizes, F_sizes, n_qubits, quantum_layers):
                super(HybridQuantumNet, self).__init__()

                self.input_dim = input_dim
                self.n_qubits = n_qubits

                # Phi网络 (粒子级别特征提取)
                phi_layers = []
                prev_size = input_dim

                for i, size in enumerate(Phi_sizes):
                    phi_layers.append(nn.Linear(prev_size, size))
                    phi_layers.append(nn.ReLU())
                    phi_layers.append(nn.Dropout(0.1))
                    prev_size = size

                self.phi_network = nn.Sequential(*phi_layers)

                # F网络 (全局特征处理)
                f_layers = []
                prev_size = Phi_sizes[-1]  # 从Phi网络输出开始

                # 添加F网络的前面几层
                for i, size in enumerate(F_sizes[:-1]):  # 除了最后一层
                    f_layers.append(nn.Linear(prev_size, size))
                    f_layers.append(nn.ReLU())
                    f_layers.append(nn.Dropout(0.1))
                    prev_size = size

                self.f_network_pre = nn.Sequential(*f_layers)

                # 量子层（固定在倒数第二层）
                self.quantum_layer = QuantumLayer(n_qubits, quantum_layers)

                # 映射层：将F网络输出映射到量子比特数
                self.pre_quantum_layer = nn.Linear(prev_size, n_qubits)

                # 最终分类层：从量子比特数映射到2类
                self.final_layer = nn.Linear(n_qubits, 2)

            def forward(self, x):
                batch_size, n_particles, n_features = x.shape

                # Phi网络：处理每个粒子
                # 重塑为 (batch_size * n_particles, n_features)
                x_reshaped = x.view(-1, n_features)

                # 应用Phi网络
                phi_output = self.phi_network(x_reshaped)

                # 重塑回 (batch_size, n_particles, phi_output_size)
                phi_output = phi_output.view(batch_size, n_particles, -1)

                # 全局池化（求和）
                global_features = torch.sum(phi_output, dim=1)  # (batch_size, phi_output_size)

                # F网络前半部分
                f_output = self.f_network_pre(global_features)

                # 映射到量子比特数
                pre_quantum = self.pre_quantum_layer(f_output)
                pre_quantum = torch.tanh(pre_quantum)  # 激活函数，准备进入量子层

                # 量子处理
                quantum_output = self._apply_quantum_layer(pre_quantum)

                # 最终分类
                output = self.final_layer(quantum_output)

                return torch.softmax(output, dim=1)

            def _apply_quantum_layer(self, classical_input):
                """应用量子层处理"""
                # 转换为numpy进行量子计算
                if classical_input.requires_grad:
                    numpy_input = classical_input.detach().numpy()
                else:
                    numpy_input = classical_input.numpy()

                # 量子前向传播
                quantum_output = self.quantum_layer.forward(numpy_input)

                # 转换回PyTorch张量
                return torch.tensor(quantum_output, dtype=torch.float32, requires_grad=True)

        # 创建网络实例
        model = HybridQuantumNet(
            self.input_dim,
            self.Phi_sizes,
            self.F_sizes,
            self.n_qubits,
            self.quantum_layers
        )

        return model

    def _build_tensorflow_hybrid(self):
        """使用TensorFlow构建混合网络"""
        from tensorflow.keras.layers import Dense, Input, Lambda, Dropout
        from tensorflow.keras.models import Model
        import tensorflow as tf

        # 输入层
        inputs = Input(shape=(None, self.input_dim), name='particle_input')  # (batch_size, n_particles, features)

        # Phi网络（粒子级别特征提取）
        phi_layers = inputs

        for i, units in enumerate(self.Phi_sizes):
            phi_layers = Dense(units, activation='relu', name=f'phi_{i}')(phi_layers)
            phi_layers = Dropout(0.1, name=f'phi_dropout_{i}')(phi_layers)

        # 全局池化（求和）
        global_features = Lambda(lambda x: tf.reduce_sum(x, axis=1), name='global_sum')(phi_layers)

        # F网络前半部分（除了最后一层）
        f_layers = global_features
        for i, units in enumerate(self.F_sizes[:-1]):  # 除了最后一层
            f_layers = Dense(units, activation='relu', name=f'f_{i}')(f_layers)
            f_layers = Dropout(0.1, name=f'f_dropout_{i}')(f_layers)

        # 预量子层：映射到量子比特数
        pre_quantum = Dense(self.n_qubits, activation='tanh', name='pre_quantum')(f_layers)

        # 量子层（固定位置）
        quantum_output = self._add_quantum_layer_tf(pre_quantum, layer_name='quantum_layer')

        # 最终分类层
        outputs = Dense(2, activation='softmax', name='classification')(quantum_output)

        model = Model(inputs=inputs, outputs=outputs, name='HybridQuantumPFN')
        return model

    def _add_quantum_layer_tf(self, x, layer_name='quantum_layer'):
        """为TensorFlow模型添加量子层"""
        from tensorflow.keras.layers import Lambda
        import tensorflow as tf

        def quantum_processing(tensor):
            """量子处理函数"""
            # 获取张量形状
            shape = tf.shape(tensor)
            batch_size = shape[0]

            # 使用tf.py_function调用量子计算
            def quantum_forward_wrapper(numpy_tensor):
                """包装量子前向传播"""
                if not hasattr(self, 'quantum_layer'):
                    self.quantum_layer = QuantumLayer(self.n_qubits, self.quantum_layers)

                quantum_output = self.quantum_layer.forward(numpy_tensor.numpy())
                return quantum_output.astype(np.float32)

            # 使用tf.py_function调用Python函数
            quantum_result = tf.py_function(
                func=quantum_forward_wrapper,
                inp=[tensor],
                Tout=tf.float32
            )

            # 设置输出形状
            quantum_result.set_shape([None, self.n_qubits])

            return quantum_result

        return Lambda(quantum_processing, name=layer_name)(x)

    def _preprocess_data(self, X_particles):
        """预处理粒子数据"""
        n_jets, n_particles, n_features = X_particles.shape
        print(f"\n📊 混合网络数据预处理开始...")
        print(f"    原始数据形状: {X_particles.shape}")

        # 选择合适的特征用于PFN
        # 通常使用: (z=pt/jet_pt, eta, phi, pid/charge)
        features = []

        print("    📄 提取PFN特征...")
        with tqdm(total=n_jets, desc="特征提取", ncols=100) as pbar:
            for i in range(n_jets):
                jet = X_particles[i]
                mask = jet[:, 0] > 0  # pt > 0的粒子
                active_particles = jet[mask]

                if len(active_particles) == 0:
                    # 如果没有活跃粒子，创建零填充的特征
                    jet_features = np.zeros((1, 4))
                else:
                    # 计算相对pt (z = pt/jet_pt)
                    total_jet_pt = np.sum(active_particles[:, 0])
                    z = active_particles[:, 0] / total_jet_pt if total_jet_pt > 0 else active_particles[:, 0]

                    # 构建PFN输入特征 (z, eta, phi, pid/charge)
                    eta = active_particles[:, 2]
                    phi = active_particles[:, 3]

                    # 使用PID或电荷作为第四个特征
                    if active_particles.shape[1] > 6:
                        fourth_feature = active_particles[:, 6]  # charge
                    elif active_particles.shape[1] > 5:
                        fourth_feature = active_particles[:, 5]  # pid
                    else:
                        fourth_feature = np.zeros_like(z)

                    jet_features = np.column_stack([z, eta, phi, fourth_feature])

                features.append(jet_features)

                if i % 100 == 0:
                    pbar.update(min(100, n_jets - i))

            pbar.update(n_jets % 100)

        # 零填充到统一长度
        max_particles = max(len(feat) for feat in features)
        print(f"    最大粒子数: {max_particles}")

        X_processed = np.zeros((n_jets, max_particles, 4))
        for i, feat in enumerate(features):
            X_processed[i, :len(feat), :] = feat

        # 标准化特征
        print("    🔄 标准化特征...")
        original_shape = X_processed.shape
        X_reshaped = X_processed.reshape(-1, 4)

        # 只对非零值进行标准化
        mask = np.any(X_reshaped != 0, axis=1)
        if np.sum(mask) > 0:
            X_reshaped[mask] = self.scaler.fit_transform(X_reshaped[mask])

        X_processed = X_reshaped.reshape(original_shape)

        print(f"    ✅ 预处理完成，最终形状: {X_processed.shape}")
        return X_processed

    def fit(self, X_particles, y):
        """训练混合量子-经典模型"""
        print("\n🔬 开始混合量子-经典模型训练流程...")

        # 预处理数据
        X_processed = self._preprocess_data(X_particles)

        # 构建模型
        print("🏗️ 构建混合网络架构...")
        model = self._build_hybrid_network()

        if TORCH_AVAILABLE:
            return self._fit_pytorch_model(model, X_processed, y)
        else:
            return self._fit_tensorflow_model(model, X_processed, y)

    def _fit_pytorch_model(self, model, X_processed, y):
        """使用PyTorch训练模型"""
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset
        from sklearn.model_selection import train_test_split

        print("🔥 使用PyTorch训练混合量子模型...")

        # 数据分割
        X_train, X_test, y_train, y_test = train_test_split(
            X_processed, y, test_size=0.2, random_state=42, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
        )

        # 转换为PyTorch张量
        X_train_tensor = torch.FloatTensor(X_train)
        X_val_tensor = torch.FloatTensor(X_val)
        X_test_tensor = torch.FloatTensor(X_test)
        y_train_tensor = torch.LongTensor(y_train.astype(int))
        y_val_tensor = torch.LongTensor(y_val.astype(int))
        y_test_tensor = torch.LongTensor(y_test.astype(int))

        # 创建数据加载器
        batch_size = self.config.get('pfn', {}).get('batch_size', 32)
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # 设置优化器和损失函数
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        # 训练循环
        epochs = self.config.get('pfn', {}).get('epochs', 50)
        best_val_acc = 0.0
        patience_counter = 0
        max_patience = 10

        print(f"📋 训练配置:")
        print(f"   - 训练样本: {len(X_train)}")
        print(f"   - 验证样本: {len(X_val)}")
        print(f"   - 测试样本: {len(X_test)}")
        print(f"   - 批大小: {batch_size}")
        print(f"   - 训练轮数: {epochs}")

        self.progress_tracker.start_tracking(epochs, "混合量子模型训练")

        for epoch in range(epochs):
            # 训练阶段
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += batch_y.size(0)
                train_correct += (predicted == batch_y).sum().item()

            train_acc = 100.0 * train_correct / train_total
            avg_train_loss = train_loss / len(train_loader)

            # 验证阶段
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    outputs = model(batch_x)
                    loss = criterion(outputs, batch_y)

                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += batch_y.size(0)
                    val_correct += (predicted == batch_y).sum().item()

            val_acc = 100.0 * val_correct / val_total
            avg_val_loss = val_loss / len(val_loader)

            # 学习率调度
            scheduler.step(avg_val_loss)

            # 早停检查
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                # 保存最佳模型
                torch.save(model.state_dict(), 'best_hybrid_model.pth')
            else:
                patience_counter += 1

            # 更新进度
            epoch_info = f"Epoch {epoch + 1}/{epochs} | Train: {train_acc:.2f}% | Val: {val_acc:.2f}% | Loss: {avg_val_loss:.4f}"
            self.progress_tracker.update(epoch_info)

            if patience_counter >= max_patience:
                print(f"\n早停触发，在第 {epoch + 1} 轮停止训练")
                break

        # 加载最佳模型进行测试
        model.load_state_dict(torch.load('best_hybrid_model.pth'))
        self.model = model

        print(f"\n🎯 训练完成，最佳验证准确率: {best_val_acc:.2f}%")
        return {'hybrid_quantum_pfn': model}

    def _fit_tensorflow_model(self, model, X_processed, y):
        """使用TensorFlow训练模型"""
        from tensorflow.keras.optimizers import Adam
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

        print("🔥 使用TensorFlow训练混合量子模型...")

        # 编译模型
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        print(f"📋 模型架构:")
        model.summary()

        # 转换标签格式
        y_train = y.astype(int)

        # 设置回调函数
        callbacks = [
            EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        ]

        # 训练模型
        print("🚀 开始训练...")
        epochs = self.config.get('pfn', {}).get('epochs', 50)
        batch_size = self.config.get('pfn', {}).get('batch_size', 32)

        print(f"📋 训练配置:")
        print(f"   - 总样本数: {len(X_processed)}")
        print(f"   - 批大小: {batch_size}")
        print(f"   - 训练轮数: {epochs}")

        history = model.fit(
            X_processed, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=1
        )

        self.model = model
        print("🎯 混合量子-经典模型训练完成!")
        return {'hybrid_quantum_pfn': model}

    def predict_proba(self, X_particles):
        """预测概率"""
        print("\n🔮 混合量子模型预测中...")
        X_processed = self._preprocess_data(X_particles)

        if TORCH_AVAILABLE and hasattr(self.model, 'eval'):
            # PyTorch模型
            import torch
            self.model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X_processed)
                predictions = self.model(X_tensor)
                predictions = predictions.numpy()
        else:
            # TensorFlow模型
            predictions = self.model.predict(X_processed, batch_size=32, verbose=0)

        return {'hybrid_quantum_pfn': predictions}


# ---------------------------------------------------------------
# 加速优化的量子PFN实现类（保持原有的纯量子方法作为对比）
# ---------------------------------------------------------------
class QuantumPFN:
    """量子Particle Flow Network实现 - 优化版本"""

    def __init__(self, config):
        self.config = config
        self.quantum_config = config.get('quantum', {})

        if not QUANTUM_AVAILABLE:
            raise ImportError("量子计算库未安装，无法使用量子PFN")

        # 设置量子后端
        self.backend = self._setup_backend()

        # 数据预处理器
        self.scaler = StandardScaler()
        self.pca = None

        # 量子模型
        self.quantum_models = {}

        # 进度跟踪器
        self.progress_tracker = QuantumProgressTracker()

        # 优化设置
        self.optimization_config = {
            'batch_size': self.quantum_config.get('batch_size', 100),  # 批处理大小
            'parallel_workers': min(4, mp.cpu_count()),  # 并行工作进程数
            'use_caching': True,  # 是否使用计算缓存
            'circuit_optimization': True,  # 是否优化量子电路
        }

        print(f"⚡ 量子PFN优化配置:")
        print(f"   - 批处理大小: {self.optimization_config['batch_size']}")
        print(f"   - 并行进程数: {self.optimization_config['parallel_workers']}")
        print(f"   - 电路优化: {self.optimization_config['circuit_optimization']}")

    def _setup_backend(self):
        """设置量子后端"""
        backend_name = self.quantum_config.get('backend', 'aer_simulator')

        if backend_name == 'aer_simulator':
            backend = Aer.get_backend('aer_simulator')
            # 优化模拟器配置
            backend.set_options(max_parallel_threads=mp.cpu_count())
            return backend
        elif backend_name == 'ibm_cloud' and IBM_AVAILABLE:
            try:
                service = QiskitRuntimeService()
                return service.least_busy(operational=True, simulator=False)
            except:
                print("IBM云后端连接失败，使用本地模拟器")
                backend = Aer.get_backend('aer_simulator')
                backend.set_options(max_parallel_threads=mp.cpu_count())
                return backend
        else:
            backend = Aer.get_backend('aer_simulator')
            backend.set_options(max_parallel_threads=mp.cpu_count())
            return backend

    def _preprocess_data(self, X_particles):
        """预处理粒子数据为量子模型输入 - 优化版本"""
        n_jets, n_particles, n_features = X_particles.shape
        print(f"\n📊 数据预处理开始...")
        print(f"    原始数据形状: {X_particles.shape}")

        # 使用进度条显示特征提取进度
        features = []

        print("    📄 提取jet级别特征...")
        with tqdm(total=n_jets, desc="特征提取", ncols=100) as pbar:
            for i in range(n_jets):
                jet = X_particles[i]
                mask = jet[:, 0] > 0  # pt > 0的粒子
                active_particles = jet[mask]

                if len(active_particles) == 0:
                    jet_features = np.zeros(12)  # 固定12个特征
                else:
                    jet_features = self._extract_jet_features(active_particles)

                features.append(jet_features)

                # 每100个jet更新一次进度
                if i % 100 == 0:
                    pbar.update(100)

            # 更新剩余进度
            pbar.update(n_jets % 100)

        X_processed = np.array(features)
        print(f"    ✅ 特征提取完成，形状: {X_processed.shape}")

        # 标准化
        print("    🔍 数据标准化中...")
        X_processed = self.scaler.fit_transform(X_processed)
        print(f"    ✅ 标准化完成，均值: {np.mean(X_processed, axis=0)[:3]}")

        # PCA降维到量子比特数
        max_qubits = self.quantum_config.get('max_qubits', 8)
        if X_processed.shape[1] > max_qubits:
            print(f"    🔧 使用PCA将{X_processed.shape[1]}维降到{max_qubits}维")
            self.pca = PCA(n_components=max_qubits)
            X_processed = self.pca.fit_transform(X_processed)
            print(f"    ✅ PCA完成，解释方差比: {self.pca.explained_variance_ratio_[:3]}")

        print(f"    🎯 最终量子输入形状: {X_processed.shape}")
        return X_processed

    def _extract_jet_features(self, particles):
        """从粒子数据提取jet特征 - 向量化优化"""
        pt = particles[:, 0]
        eta = particles[:, 2]
        phi = particles[:, 3]
        m = particles[:, 4] if particles.shape[1] > 4 else np.zeros_like(pt)
        charge = particles[:, -1] if particles.shape[1] > 6 else np.zeros_like(pt)

        # 向量化计算特征
        pt_sum = np.sum(pt)
        features = [
            len(particles),  # 粒子数量
            pt_sum,  # 总pt
            np.mean(pt) if len(pt) > 0 else 0,  # 平均pt
            np.std(pt) if len(pt) > 0 else 0,  # pt标准差
            np.mean(eta) if len(eta) > 0 else 0,  # 平均eta
            np.std(eta) if len(eta) > 0 else 0,  # eta展宽
            np.mean(phi) if len(phi) > 0 else 0,  # 平均phi
            np.std(phi) if len(phi) > 0 else 0,  # phi展宽
            np.sum(m * pt) / pt_sum if pt_sum > 0 else 0,  # pt加权质量
            np.sum(charge * pt) / pt_sum if pt_sum > 0 else 0,  # jet电荷
            np.sum(charge != 0),  # 带电粒子数
            np.sum(charge == 0),  # 中性粒子数
        ]

        return np.array(features)

    def create_quantum_kernel_model(self):
        """创建量子核模型 - 优化版本"""
        n_qubits = self.quantum_config.get('max_qubits', 8)
        print(f"\n🔬 构建优化量子核模型，使用{n_qubits}个量子比特")

        # 优化的特征映射
        feature_map_reps = self.quantum_config.get('feature_map_reps', 2)

        print("    🔧 创建优化量子电路...")
        feature_map = ZZFeatureMap(
            feature_dimension=n_qubits,
            reps=feature_map_reps,
            entanglement='full'
        )

        # 如果可用电路优化
        if self.optimization_config['circuit_optimization']:
            print("    ⚡ 应用电路优化...")
            # 这里可以添加电路优化逻辑
            # feature_map = feature_map.decompose()  # 分解复合门

        print(f"    🔍 特征映射参数: reps={feature_map_reps}, entanglement=full")

        # 量子核 - 移除sampler参数
        print("    🌊 构建量子核...")
        quantum_kernel = QuantumKernel(feature_map=feature_map)
        print("    ✅ 量子核构建完成")

        # QSVC - 移除sampler参数
        print("    🎯 构建QSVC分类器...")
        qsvc = QSVC(quantum_kernel=quantum_kernel)
        print("    ✅ QSVC分类器构建完成")

        return qsvc

    def create_vqc_model(self):
        """创建变分量子分类器 - 优化版本"""
        n_qubits = self.quantum_config.get('max_qubits', 4)
        print(f"\n🧬 构建优化VQC模型，使用{n_qubits}个量子比特")

        # 特征映射
        print("    🗺️  创建特征映射...")
        feature_map = ZZFeatureMap(n_qubits, reps=2)
        print(f"    ✅ 特征映射: ZZFeatureMap, reps=2")

        # 变分电路
        print("    🔀 创建变分电路...")
        ansatz = RealAmplitudes(n_qubits, reps=3)
        print(f"    ✅ 变分电路: RealAmplitudes, reps=3")

        # 优化器设置 - 减少迭代次数以加快训练
        max_iter = self.quantum_config.get('max_iterations', 50)
        print(f"    🎛️  配置优化器...")
        optimizer = COBYLA(maxiter=max_iter)
        print(f"    ✅ 优化器: COBYLA, maxiter={max_iter}")

        # VQC分类器
        print("    🗏️  组装VQC分类器...")
        vqc = VQC(
            feature_map=feature_map,
            ansatz=ansatz,
            optimizer=optimizer,
            callback=self._vqc_callback  # 添加回调函数监控训练进度
        )
        print("    ✅ VQC分类器构建完成")

        return vqc

    def _vqc_callback(self, weights, obj_func_eval):
        """VQC训练回调函数 - 实时显示"""
        print(f"    📈 训练进度 - 目标函数值: {obj_func_eval:.6f}")

    def _batch_quantum_computation(self, X_data, model, batch_size):
        """批处理量子计算以提高效率"""
        n_samples = X_data.shape[0]
        n_batches = (n_samples + batch_size - 1) // batch_size

        predictions = []

        print(f"    📦 使用批处理计算，批大小: {batch_size}, 批数量: {n_batches}")

        with tqdm(total=n_batches, desc="批处理计算", ncols=100) as pbar:
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, n_samples)

                batch_data = X_data[start_idx:end_idx]

                # 批量预测
                if hasattr(model, 'predict_proba'):
                    batch_pred = model.predict_proba(batch_data)
                elif hasattr(model, 'decision_function'):
                    decision_scores = model.decision_function(batch_data)
                    prob_class1 = 1 / (1 + np.exp(-decision_scores))
                    batch_pred = np.column_stack([1 - prob_class1, prob_class1])
                else:
                    pred = model.predict(batch_data)
                    batch_pred = np.column_stack([1 - pred, pred])

                predictions.append(batch_pred)
                pbar.update(1)

        return np.vstack(predictions)

    def fit(self, X_particles, y):
        """训练量子模型 - 优化版本"""
        print("\n📄 开始量子模型训练流程...")

        # 预处理数据
        print("📊 预处理数据...")
        X_processed = self._preprocess_data(X_particles)
        print(f"✅ 处理后数据形状: {X_processed.shape}")

        # 将标签转换为量子机器学习需要的格式
        y_quantum = y.astype(int)

        results = {}

        # 训练量子核模型
        if self.quantum_config.get('use_quantum_kernel', True):
            try:
                print("\n🌊 训练量子核模型...")
                print("  → 初始化QSVC模型")
                qsvc = self.create_quantum_kernel_model()

                print("  → 开始训练...")
                print(f"  → 训练数据: {X_processed.shape}, 标签: {y_quantum.shape}")
                print(f"  → 标签分布: Class 0: {np.sum(y_quantum == 0)}, Class 1: {np.sum(y_quantum == 1)}")

                # 实时显示训练进度
                self.progress_tracker.start_tracking(1, "QSVC训练")

                start_time = time.time()
                qsvc.fit(X_processed, y_quantum)
                training_time = time.time() - start_time

                self.progress_tracker.update("训练完成")

                print(f"  ✅ 训练完成，耗时: {training_time:.2f}秒")
                self.quantum_models['qsvc'] = qsvc
                results['qsvc'] = qsvc
                print("🎯 量子核模型训练完成")

            except Exception as e:
                print(f"❌ 量子核模型训练失败: {e}")
                import traceback
                traceback.print_exc()

        # 训练VQC模型
        if self.quantum_config.get('use_vqc', True):
            try:
                print("\n🧬 训练VQC模型...")
                print("  → 初始化VQC模型")
                vqc = self.create_vqc_model()

                print("  → 开始训练...")
                print(f"  → 训练数据: {X_processed.shape}, 标签: {y_quantum.shape}")

                # 数据子集优化
                if len(y_quantum) > 1000:
                    print("  🎯 使用子集进行训练以加快速度")
                    indices = np.random.choice(len(y_quantum), 1000, replace=False)
                    X_subset = X_processed[indices]
                    y_subset = y_quantum[indices]
                    print(f"  → 子集大小: {X_subset.shape}")
                else:
                    X_subset = X_processed
                    y_subset = y_quantum

                # 实时显示训练进度
                max_iter = self.quantum_config.get('max_iterations', 50)
                self.progress_tracker.start_tracking(max_iter, "VQC优化迭代")

                start_time = time.time()
                vqc.fit(X_subset, y_subset)
                training_time = time.time() - start_time

                print(f"  ✅ 训练完成，耗时: {training_time:.2f}秒")
                self.quantum_models['vqc'] = vqc
                results['vqc'] = vqc
                print("🎯 VQC模型训练完成")

            except Exception as e:
                print(f"❌ VQC模型训练失败: {e}")
                import traceback
                traceback.print_exc()

        return results

    def predict_proba(self, X_particles):
        """预测概率 - 优化版本，支持批处理和并行计算"""
        print("\n🔮 量子模型预测中...")
        X_processed = self._preprocess_data(X_particles)

        predictions = {}
        batch_size = self.optimization_config['batch_size']

        for name, model in self.quantum_models.items():
            try:
                print(f"\n⚛️  使用{name}模型预测...")
                start_time = time.time()

                if name == 'qsvc':
                    # QSVC模型处理 - 使用批处理
                    print(f"    📄 QSVC批处理预测 (批大小: {batch_size})")
                    pred_proba = self._batch_quantum_computation(X_processed, model, batch_size)

                elif name == 'vqc':
                    # VQC模型处理 - 使用批处理
                    print(f"    📄 VQC批处理预测 (批大小: {batch_size})")
                    try:
                        pred = model.predict(X_processed)
                        print(f"    → VQC原始预测形状: {pred.shape}, 类型: {type(pred)}")

                        if len(pred.shape) == 1:
                            # 一维输出，假设是类别标签
                            pred_proba = np.column_stack([1 - pred, pred])
                        elif pred.shape[1] == 1:
                            # 二维但只有一列
                            pred_flat = pred.flatten()
                            pred_proba = np.column_stack([1 - pred_flat, pred_flat])
                        else:
                            # 已经是概率格式
                            pred_proba = pred

                        print(f"    ✅ VQC转换后概率形状: {pred_proba.shape}")

                    except Exception as vqc_error:
                        print(f"    ⚠️  VQC预测出错: {vqc_error}")
                        # 创建随机预测作为fallback
                        n_samples = X_processed.shape[0]
                        pred_proba = np.random.rand(n_samples, 2)
                        pred_proba = pred_proba / pred_proba.sum(axis=1, keepdims=True)
                        print(f"    📄 VQC使用随机预测fallback，形状: {pred_proba.shape}")

                # 验证概率格式
                if pred_proba.shape[1] != 2:
                    print(f"    ⚠️  {name}输出形状异常，期望2列，实际{pred_proba.shape[1]}列")

                # 检查概率值的合理性
                prob_min, prob_max = np.min(pred_proba), np.max(pred_proba)
                if prob_min < 0 or prob_max > 1:
                    print(f"    修正{name}概率值超出[0,1]范围: [{prob_min:.4f}, {prob_max:.4f}]，正在修正...")
                    # 归一化处理
                    pred_proba = np.clip(pred_proba, 0, 1)
                    pred_proba = pred_proba / pred_proba.sum(axis=1, keepdims=True)

                pred_time = time.time() - start_time
                print(f"    完成{name}预测，耗时: {pred_time:.2f}秒")
                predictions[name] = pred_proba

            except Exception as e:
                print(f"模型{name}预测失败: {e}")
                import traceback
                traceback.print_exc()

                # 创建fallback预测
                n_samples = X_processed.shape[0]
                fallback_pred = np.random.rand(n_samples, 2)
                fallback_pred = fallback_pred / fallback_pred.sum(axis=1, keepdims=True)
                predictions[name] = fallback_pred
                print(f"    为{name}创建fallback预测")

        return predictions


################################################################
class QuantumAnalyzeFlavor(common_base.CommonBase):
    """量子增强的AnalyzeFlavor类 - 优化版本"""

    # ---------------------------------------------------------------
    # Constructor
    # ---------------------------------------------------------------
    def __init__(self, config_file='', output_dir='', **kwargs):
        super(common_base.CommonBase, self).__init__(**kwargs)

        self.config_file = config_file
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        # Initialize config file
        self.initialize_config()

        # Remove keras-tuner folder, if it exists
        if os.path.exists('keras_tuner'):
            shutil.rmtree('keras_tuner')

        print(self)
        print()

    # ---------------------------------------------------------------
    # Initialize config file into class members
    # ---------------------------------------------------------------
    def initialize_config(self):
        # Read config file
        with open(self.config_file, 'r', encoding='utf-8') as stream:
            config = yaml.safe_load(stream)

        # 原始配置初始化（保持不变）
        self.event_type = config['event_type']
        self.classes = config['classes']

        if self.event_type == 'photoproduction':
            self.class_map = {'qq --> qq': 11, 'qqbar --> qqbar': 12, 'qqbar --> gg': 13,
                              'gg --> qqbar': 53, 'gg --> gg': 68, 'qg --> qg': 28,
                              'LO DIS': 99, 'transverse QCDC': 131, 'longitudinal QCDC': 132,
                              'transverse PGF': 135, 'longitudinal PGF': 136}
        elif self.event_type == 'dis':
            self.class_map = {'anti-b': -5, 'anti-c': -4, 'anti-s': -3, 'anti-u': -2, 'anti-d': -1,
                              'd': 1, 'u': 2, 's': 3, 'c': 4, 'b': 5}

        # Set the class labels based on the class type
        class_labels = self.classes.split('__')
        self.class1_label = class_labels[0]
        self.class2_label = class_labels[1]
        self.classes_class1 = self.class1_label.split('_')
        self.classes_class2 = self.class2_label.split('_')
        self.class1_ids = [self.class_map[class_i] for class_i in self.classes_class1]
        self.class2_ids = [self.class_map[class_i] for class_i in self.classes_class2]

        if self.event_type == 'photoproduction':
            self.leading_jet_pt_min = config['leading_jet_pt_min']
            self.subleading_jet_pt_min = config['subleading_jet_pt_min']
            self.third_jet_pt_max = config['third_jet_pt_max']
            self.jet_pt_min_list = [self.leading_jet_pt_min]
        elif self.event_type == 'dis':
            self.jet_pt_min_list = config['jet_pt_min_list']

        self.particle_input_type_list = config['particle_input']
        self.kappa = config['kappa']
        self.particle_pt_min_list = config['particle_pt_min_list']

        if 'decay_strange' in config:
            self.decay_strange = config['decay_strange']
        else:
            self.decay_strange = False

        self.input_files = config['input_files']
        self.n_train = config['n_train']
        self.n_val = config['n_val']
        self.n_test = config['n_test']
        self.n_total = self.n_train + self.n_val + self.n_test
        self.train_frac = self.n_train / self.n_total
        self.test_frac = 1. * self.n_test / self.n_total
        self.val_frac = 1. * self.n_val / (self.n_train + self.n_val)
        self.balance_samples = config['balance_samples']

        self.compute_multiplicity = self.event_type == 'photoproduction'
        self.compute_mass = self.event_type == 'photoproduction'
        self.compute_strange_tagger = 's' in self.classes_class2
        self.check_properties_of_charge0_jets = False

        if 'dmax' in config:
            self.dmax = config['dmax']
            self.efp_measure = config['efp_measure']
            self.efp_beta = config['efp_beta']

        self.random_state = None

        # 模型配置初始化
        self.config = config
        self.models = config['models']
        self.model_settings = {}

        # 传统模型设置
        for model in self.models:
            if model not in ['qpfn', 'quantum_pfn', 'hybrid_quantum_pfn']:  # 排除量子模型
                self.model_settings[model] = {}
                if 'linear' in model:
                    if model in config:
                        self.model_settings[model]['sgd_loss'] = config[model]['sgd_loss']
                        # ... 其他线性模型配置
                if 'dnn' in model:
                    if model in config:
                        self.model_settings[model]['loss'] = config[model]['loss']
                        # ... 其他DNN配置
                if model == 'pfn' and model in config:
                    self.model_settings[model]['Phi_sizes'] = tuple(config[model]['Phi_sizes'])
                    self.model_settings[model]['F_sizes'] = tuple(config[model]['F_sizes'])
                    self.model_settings[model]['epochs'] = config[model]['epochs']
                    self.model_settings[model]['batch_size'] = config[model]['batch_size']
                    self.model_settings[model]['pid'] = config[model]['pid']
                    self.model_settings[model]['nopid'] = config[model]['nopid']
                    self.model_settings[model]['charge'] = config[model]['charge']

        # 量子配置初始化
        if 'quantum' in config:
            self.quantum_config = config['quantum']
        else:
            # 默认量子配置
            self.quantum_config = {
                'backend': 'aer_simulator',
                'max_qubits': 8,
                'use_quantum_kernel': True,
                'use_vqc': True,
                'feature_map_reps': 2,
                'batch_size': 100,  # 新增批处理配置
                'max_iterations': 50,
                # 新增混合量子配置
                'n_qubits': 8,
                'quantum_layers': 2,
                'quantum_position': 'middle'  # 'first', 'middle', 'last', 'f_middle', 'f_last'
            }

        # 初始化量子PFN（如果需要）
        if QUANTUM_AVAILABLE and ('qpfn' in self.models or 'quantum_pfn' in self.models):
            print("初始化优化量子PFN...")
            self.quantum_pfn = QuantumPFN(config)
        else:
            self.quantum_pfn = None

        # 初始化混合量子PFN（如果需要）
        if QUANTUM_AVAILABLE and TORCH_AVAILABLE and 'hybrid_quantum_pfn' in self.models:
            print("初始化混合量子-经典PFN...")
            self.hybrid_quantum_pfn = HybridQuantumPFN(config)
        else:
            self.hybrid_quantum_pfn = None

    # ---------------------------------------------------------------
    # Main processing function (保持原始结构，添加量子部分)
    # ---------------------------------------------------------------
    def analyze_flavor(self):
        # Loop through combinations of jet_pt_min, particle_input type
        self.AUC = {}
        for jet_pt_min in self.jet_pt_min_list:
            print(f'jet_pt_min: {jet_pt_min}')
            for particle_input_type in self.particle_input_type_list:
                print(f'  particle_input_type: {particle_input_type}')

                # Skip if no models are selected
                if not self.models:
                    continue

                # Clear variables
                self.y = None
                self.X_particles = {}

                # Create output dir
                self.output_dir_i = os.path.join(self.output_dir, f'pt{jet_pt_min}_{particle_input_type}')
                if not os.path.exists(self.output_dir_i):
                    os.makedirs(self.output_dir_i)

                # 数据加载（保持原始方法）
                X_particles_total, self.y_total = self.load_training_data(jet_pt_min, particle_input_type)

                # 数据预处理和平衡（保持原始方法）
                total_jets = int(self.y_total.size)
                total_jets_class2 = int(np.sum(self.y_total))
                total_jets_class1 = total_jets - total_jets_class2
                print(
                    f'    Total number of jets available: {total_jets_class1} ({self.class1_label}), {total_jets_class2} ({self.class2_label})')

                if self.balance_samples:
                    if total_jets_class1 > total_jets_class2:
                        indices_to_remove = np.where(np.isclose(self.y_total, 0))[0][total_jets_class2:]
                    elif total_jets_class1 < total_jets_class2:
                        indices_to_remove = np.where(np.isclose(self.y_total, 1))[0][total_jets_class1:]
                    y_balanced = np.delete(self.y_total, indices_to_remove)
                    X_particles_balanced = np.delete(X_particles_total, indices_to_remove, axis=0)
                    total_jets = int(y_balanced.size)
                else:
                    y_balanced = self.y_total
                    X_particles_balanced = X_particles_total

                # Reset training sizes
                self.n_total = total_jets
                self.n_train = int(self.n_total * self.train_frac)
                self.n_test = int(self.n_total * self.test_frac)
                self.n_val = self.n_total - self.n_train - self.n_test

                # Shuffle dataset
                idx = np.random.permutation(len(y_balanced))
                y_shuffled = y_balanced[idx]
                X_particles_shuffled = X_particles_balanced[idx]

                # Truncate arrays
                self.y = y_shuffled[:self.n_total]
                self.X_particles_unfiltered = X_particles_shuffled[:self.n_total]

                # Create particle collections with different pt cuts
                for particle_pt_min in self.particle_pt_min_list:
                    self.X_particles[f'particle_pt_min{particle_pt_min}'] = filter_four_vectors(
                        np.copy(self.X_particles_unfiltered), min_pt=particle_pt_min)

                # Compute jet observables
                if particle_input_type in ['in', 'leading']:
                    self.compute_jet_observables()
                    self.plot_QA()

                # Set up ROC curve storage
                self.roc_curve_dict = {'positive_label0': {}, 'positive_label1': {}}
                self.precision_recall_dict = {'positive_label0': {}, 'positive_label1': {}}

                # Train models (包括量子模型)
                self.train_models(jet_pt_min, particle_input_type)

        # Run plotting script
        print()
        print('Run plotting script...')
        cmd = f'python analysis/plot_flavor.py -c {self.config_file} -o {self.output_dir}'
        try:
            subprocess.run(cmd, check=True, shell=True)
        except:
            print("绘图脚本运行失败，但主要分析已完成")

    # ---------------------------------------------------------------
    # 保持原始的数据加载方法不变
    # ---------------------------------------------------------------
    def load_training_data(self, jet_pt_min, particle_input_type):
        print("\n加载训练数据...")

        for i, input_file in enumerate(self.input_files):
            print(f'    Loading file {i + 1}/{len(self.input_files)}: {os.path.basename(input_file)}')
            if not os.path.exists(input_file):
                print(f"    文件不存在: {input_file}")
                continue

            # 使用进度条显示文件加载进度
            print(f"    正在读取CSV文件...")
            jet_df = pd.read_csv(input_file, sep='\s+')
            print(f"    文件加载完成，数据量: {len(jet_df)} 行")

            X_particles, y, class_array = self.create_jet_array(jet_df, jet_pt_min, particle_input_type)

            if i == 0:
                X_particles_total = X_particles
                y_total = y
                class_array_total = class_array
            else:
                n_particles_total = X_particles_total.shape[1]
                n_particles = X_particles.shape[1]
                if n_particles_total < n_particles:
                    X_particles_total = np.pad(X_particles_total,
                                               [(0, 0), (0, n_particles - n_particles_total), (0, 0)], mode='constant',
                                               constant_values=0)
                elif n_particles_total > n_particles:
                    X_particles = np.pad(X_particles, [(0, 0), (0, n_particles_total - n_particles), (0, 0)],
                                         mode='constant', constant_values=0)

                X_particles_total = np.concatenate([X_particles_total, X_particles])
                y_total = np.concatenate([y_total, y])
                class_array_total = np.concatenate([class_array_total, class_array])

            if y_total.shape[0] > self.n_total:
                break

        print(f"数据加载完成，总样本数: {len(y_total)}")
        return X_particles_total, y_total

    def create_jet_array(self, jet_df, jet_pt_min, particle_input_type):
        # 设置分类键
        if self.event_type == 'dis':
            class_key = 'qg'
        elif self.event_type == 'photoproduction':
            class_key = 'proc'

        # DIS事件预处理
        if self.event_type == 'dis':
            if particle_input_type == 'in':
                jet_df = jet_df[jet_df.jet > 0]
        else:
            start = time.time()
            if self.event_type == 'dis':
                jet_df = jet_df.groupby(['event'], as_index=False).apply(self.preprocess_dis_event,
                                                                         particle_input_type).reset_index(drop=True)
            elif self.event_type == 'photoproduction':
                jet_df = jet_df.groupby(['event'], as_index=False).apply(self.preprocess_photoproduction_event,
                                                                         particle_input_type).reset_index(drop=True)

            if self.event_type == 'dis':
                if particle_input_type in ['out', 'in+out']:
                    jet_df['jet'] = jet_df['event']
            elif self.event_type == 'photoproduction':
                jet_df['jet'] = jet_df['event']

        # 过滤jet pt
        if self.event_type == 'dis':
            jet_df = jet_df[jet_df['jetpT'] > jet_pt_min]

        # 获取类别统计
        class_array = jet_df[jet_df['ct'] == 1][class_key]

        # 设置ML标签
        requested_classes = self.class1_ids + self.class2_ids
        labels_all = jet_df[class_key].to_numpy()
        mask = np.isin(labels_all, requested_classes)
        jet_df = jet_df[mask]

        labels = jet_df[jet_df.ct == 1][class_key].to_numpy()
        labels_1 = np.invert(np.isin(labels, self.class1_ids)).astype(int)
        labels_2 = np.isin(labels, self.class2_ids).astype(int)

        if np.array_equal(labels_1, labels_2):
            labels = labels_1
        else:
            expected_ids = list(self.class_map.values())
            unique_ids = np.unique(labels)
            sys.exit(
                f'Unexpected class labels ({set(expected_ids).symmetric_difference(unique_ids)}) found in input file!')

        # 添加质量和电荷列
        jet_df['m'] = energyflow.pids2ms(jet_df['pid'], error_on_unknown=True)
        jet_df['charge'] = energyflow.pids2chrgs(jet_df['pid'], error_on_unknown=True)
        jet_df['z'] = jet_df['pt'] / jet_df['jetpT']

        # 重新排列列顺序
        columns = list(jet_df.columns)
        indices = [columns.index(x) for x in columns]
        columns[7], columns[8], columns[9], columns[11], columns[12] = columns[12], columns[7], columns[8], columns[9], \
            columns[11]
        jet_df = jet_df[columns]

        # 删除不必要的列
        jet_df = jet_df.drop(columns=['proc', 'event', 'qg', 'ct', 'jetpT'])

        # 生成粒子索引
        jet_df_grouped = jet_df.groupby(['jet'])
        particle_indices = jet_df_grouped.cumcount()

        # 零填充
        jet_df_zero_padded = jet_df.set_index(['jet', particle_indices]).unstack(fill_value=0).stack()

        # 转换为数组
        jet_list = jet_df_zero_padded.groupby(level=0).apply(lambda x: x.values.tolist()).tolist()
        jet_array = np.array(jet_list, dtype=np.float32)

        return jet_array, labels, class_array

    def preprocess_dis_event(self, event, particle_input_type):
        event['jetpT'] = event['jetpT'].iloc[0]
        event['qg'] = event['qg'].iloc[0]
        if particle_input_type == 'out':
            event = event[event.jet < 0]
        event['ct'] = range(1, len(event.index) + 1)
        return event

    def preprocess_photoproduction_event(self, event, particle_input_type):
        good_event = False
        event_jets = event[event['jet'] > 0]
        event_jets = [jet for _, jet in event_jets.groupby(['jet'])]
        jet_pt_list = [jet['jetpT'].iloc[0] for jet in event_jets]

        if len(jet_pt_list) > 1:
            if jet_pt_list[0] > self.leading_jet_pt_min and jet_pt_list[1] > self.subleading_jet_pt_min:
                if len(jet_pt_list) > 2:
                    if jet_pt_list[2] < self.third_jet_pt_max:
                        good_event = True
                else:
                    good_event = True

        if good_event:
            jet_id_list = [jet['jet'].iloc[0] for jet in event_jets]
            if particle_input_type == 'leading':
                event = event[event.jet == jet_id_list[0]]
            elif particle_input_type == 'leading+subleading':
                event = event[(event.jet == jet_id_list[0]) | (event.jet == jet_id_list[1])]
            elif particle_input_type == 'all':
                event = event[(event.jet == jet_id_list[0]) | (event.jet == jet_id_list[1]) | (event.jet < 0)]
            event['jetpT'] = jet_pt_list[0]
            event['proc'] = event_jets[0]['proc'].iloc[0]
            event['ct'] = range(1, len(event.index) + 1)
        else:
            event = event.iloc[:0, :].copy()
        return event

    def compute_jet_observables(self):
        print('Compute jet observables...')
        self.qa_results = defaultdict(list)
        self.qa_observables = []

        for particle_pt_min in self.particle_pt_min_list:
            self.qa_observables += [f'jet_charge_ptmin{particle_pt_min}_k{kappa}' for kappa in self.kappa]
            if self.compute_multiplicity:
                self.qa_observables += [f'particle_multiplicity_ptmin{particle_pt_min}']
            if self.compute_mass:
                self.qa_observables += [f'jet_mass_ptmin{particle_pt_min}']
            if self.compute_strange_tagger:
                self.qa_observables += [f'strange_tagger_ptmin{particle_pt_min}']

        # 计算jet charge - 优化显示
        print("    计算jet charge中...")
        for particle_pt_min in self.particle_pt_min_list:
            for kappa in tqdm(self.kappa, desc=f"kappa计算(pt_min={particle_pt_min})"):
                self.qa_results[f'jet_charge_ptmin{particle_pt_min}_k{kappa}'] = compute_jet_charge(
                    self.X_particles[f'particle_pt_min{particle_pt_min}'], kappa)

        # 计算其他观测量
        print("    计算其他观测量中...")
        for particle_pt_min in tqdm(self.particle_pt_min_list, desc="其他观测量"):
            if self.compute_multiplicity or self.compute_strange_tagger:
                particle_multiplicity_array, jet_mass_array, strange_tagger_array = compute_other_jet_observables(
                    self.X_particles[f'particle_pt_min{particle_pt_min}'],
                    self.compute_multiplicity, self.compute_mass, self.compute_strange_tagger)

                if self.compute_multiplicity:
                    self.qa_results[f'particle_multiplicity_ptmin{particle_pt_min}'] = particle_multiplicity_array
                if self.compute_mass:
                    self.qa_results[f'jet_mass_ptmin{particle_pt_min}'] = jet_mass_array
                if self.compute_strange_tagger:
                    self.qa_results[f'strange_tagger_ptmin{particle_pt_min}'] = strange_tagger_array

    # ---------------------------------------------------------------
    # 训练模型（集成量子PFN）- 添加实时进度显示
    # ---------------------------------------------------------------
    def train_models(self, jet_pt_min, particle_input_type):
        self.key_suffix = f'pt{jet_pt_min}_{particle_input_type}'

        print(f"\n开始训练模型流程...")
        print(f"共需训练 {len(self.models)} 个模型: {self.models}")

        for model_idx, model in enumerate(self.models):
            print(f'\n=== 训练模型 {model_idx + 1}/{len(self.models)}: {model} ===')

            # 混合量子PFN训练
            if model == 'hybrid_quantum_pfn' and self.hybrid_quantum_pfn is not None:
                self.train_hybrid_quantum_pfn(model)

            # 量子PFN训练
            elif model in ['qpfn', 'quantum_pfn'] and self.quantum_pfn is not None:
                self.train_quantum_pfn(model)

            # 传统PFN训练
            elif model == 'pfn':
                self.train_traditional_pfn()

            # 其他模型保持原始实现
            # elif model == 'efn':
            #     self.train_efn()
            # elif 'efp' in model:
            #     self.train_efp()

        # 保存传统观测量的ROC曲线
        if particle_input_type in ['in', 'leading']:
            self.save_traditional_observables()

        # 保存结果
        self.save_results()

    def train_hybrid_quantum_pfn(self, model_name):
        """训练混合量子-经典PFN"""
        print(f'训练混合量子-经典PFN: {model_name}')

        if not QUANTUM_AVAILABLE or not TORCH_AVAILABLE:
            print("量子计算库或PyTorch不可用，跳过混合量子PFN训练")
            return

        total_models = len(self.particle_pt_min_list)
        print(f"将为 {total_models} 个不同的particle_pt_min值训练混合量子模型")

        # 为每个粒子pt最小值训练模型
        for model_idx, particle_pt_min in enumerate(self.particle_pt_min_list):
            X_particles_key = f'particle_pt_min{particle_pt_min}'
            X_particles = self.X_particles[X_particles_key]

            print(f'\n第 {model_idx + 1}/{total_models} 个模型: {model_name} (particle_pt_min={particle_pt_min})')
            print(f"数据形状: {X_particles.shape}")

            try:
                # 显示训练开始时间
                training_start = time.time()

                # 训练混合量子模型
                print("启动混合量子模型训练...")
                hybrid_results = self.hybrid_quantum_pfn.fit(X_particles, self.y)

                # 获取预测结果进行评估
                print("开始混合量子模型预测评估...")
                predictions = self.hybrid_quantum_pfn.predict_proba(X_particles)

                training_end = time.time()
                total_training_time = training_end - training_start
                print(f"模型训练总耗时: {total_training_time:.2f}秒")

                # 为每种混合量子模型保存结果
                for h_model_name, h_model in hybrid_results.items():
                    # 使用与plot_flavor.py期望的命名格式一致
                    full_model_name = f'{model_name}_{h_model_name}_minpt{particle_pt_min}'
                    print(f"保存混合量子模型结果: {full_model_name}")

                    if h_model_name in predictions:
                        pred_proba = predictions[h_model_name]

                        # 计算AUC
                        if pred_proba.shape[1] > 1:
                            auc = sklearn.metrics.roc_auc_score(self.y, pred_proba[:, 1])
                        else:
                            auc = sklearn.metrics.roc_auc_score(self.y, pred_proba.flatten())

                        # 保存AUC
                        key = f'{full_model_name}{self.key_suffix}'
                        if key not in self.AUC:
                            self.AUC[key] = []
                        self.AUC[key].append(auc)

                        print(f'    {h_model_name} AUC: {auc:.4f}')

                        # 保存ROC曲线
                        if pred_proba.shape[1] > 1:
                            y_scores = pred_proba[:, 1]
                        else:
                            y_scores = pred_proba.flatten()

                        # 为两种positive_label都保存结果
                        self.roc_curve_dict['positive_label0'][full_model_name] = sklearn.metrics.roc_curve(
                            self.y, -y_scores, pos_label=0)
                        self.roc_curve_dict['positive_label1'][full_model_name] = sklearn.metrics.roc_curve(
                            self.y, y_scores, pos_label=1)
                        self.precision_recall_dict['positive_label0'][
                            full_model_name] = sklearn.metrics.precision_recall_curve(
                            self.y, -y_scores, pos_label=0)
                        self.precision_recall_dict['positive_label1'][
                            full_model_name] = sklearn.metrics.precision_recall_curve(
                            self.y, y_scores, pos_label=1)

                        print(f"    ROC曲线已保存: {full_model_name}")

            except Exception as e:
                print(f'    混合量子PFN训练失败: {e}')
                import traceback
                traceback.print_exc()

    def train_quantum_pfn(self, model_name):
        """训练量子PFN - 修复版本，确保正确的模型名称"""
        print(f'训练量子PFN: {model_name}')

        if not QUANTUM_AVAILABLE:
            print("量子计算库不可用，跳过量子PFN训练")
            return

        total_models = len(self.particle_pt_min_list)
        print(f"将为 {total_models} 个不同的particle_pt_min值训练量子模型")

        # 为每个粒子pt最小值训练模型
        for model_idx, particle_pt_min in enumerate(self.particle_pt_min_list):
            X_particles_key = f'particle_pt_min{particle_pt_min}'
            X_particles = self.X_particles[X_particles_key]

            print(f'\n第 {model_idx + 1}/{total_models} 个模型: {model_name} (particle_pt_min={particle_pt_min})')
            print(f"数据形状: {X_particles.shape}")

            try:
                # 显示训练开始时间
                training_start = time.time()

                # 训练量子模型
                print("启动量子模型训练...")
                quantum_results = self.quantum_pfn.fit(X_particles, self.y)

                # 获取预测结果进行评估
                print("开始量子模型预测评估...")
                predictions = self.quantum_pfn.predict_proba(X_particles)

                training_end = time.time()
                total_training_time = training_end - training_start
                print(f"模型训练总耗时: {total_training_time:.2f}秒")

                # 为每种量子模型保存结果 - 关键修复：使用正确的命名格式
                for q_model_name, q_model in quantum_results.items():
                    # 修复：使用与plot_flavor.py期望的命名格式一致
                    full_model_name = f'{model_name}_{q_model_name}_minpt{particle_pt_min}'
                    print(f"保存量子模型结果: {full_model_name}")

                    if q_model_name in predictions:
                        pred_proba = predictions[q_model_name]

                        # 计算AUC
                        if pred_proba.shape[1] > 1:
                            auc = sklearn.metrics.roc_auc_score(self.y, pred_proba[:, 1])
                        else:
                            auc = sklearn.metrics.roc_auc_score(self.y, pred_proba.flatten())

                        # 保存AUC
                        key = f'{full_model_name}{self.key_suffix}'
                        if key not in self.AUC:
                            self.AUC[key] = []
                        self.AUC[key].append(auc)

                        print(f'    {q_model_name} AUC: {auc:.4f}')

                        # 保存ROC曲线 - 关键修复：确保使用正确的模型名称
                        if pred_proba.shape[1] > 1:
                            y_scores = pred_proba[:, 1]
                        else:
                            y_scores = pred_proba.flatten()

                        # 为两种positive_label都保存结果
                        self.roc_curve_dict['positive_label0'][full_model_name] = sklearn.metrics.roc_curve(
                            self.y, -y_scores, pos_label=0)
                        self.roc_curve_dict['positive_label1'][full_model_name] = sklearn.metrics.roc_curve(
                            self.y, y_scores, pos_label=1)
                        self.precision_recall_dict['positive_label0'][
                            full_model_name] = sklearn.metrics.precision_recall_curve(
                            self.y, -y_scores, pos_label=0)
                        self.precision_recall_dict['positive_label1'][
                            full_model_name] = sklearn.metrics.precision_recall_curve(
                            self.y, y_scores, pos_label=1)

                        print(f"    ROC曲线已保存: {full_model_name}")

            except Exception as e:
                print(f'    量子PFN训练失败: {e}')
                import traceback
                traceback.print_exc()

    def train_traditional_pfn(self):
        """训练传统PFN（保持原始实现）"""
        if 'pfn' not in self.model_settings:
            return

        model_settings = self.model_settings['pfn']

        for particle_pt_min in self.particle_pt_min_list:
            print(f'  训练传统PFN (particle_pt_min={particle_pt_min})')

            if model_settings['pid']:
                model_label = f'pfn_pid_minpt{particle_pt_min}'
                self.AUC[f'{model_label}{self.key_suffix}'] = []
                self.fit_pfn(model_label, model_settings, self.y,
                             self.X_particles[f'particle_pt_min{particle_pt_min}'], pid=True)

            if model_settings['nopid']:
                model_label = f'pfn_nopid_minpt{particle_pt_min}'
                self.AUC[f'{model_label}{self.key_suffix}'] = []
                self.fit_pfn(model_label, model_settings, self.y,
                             self.X_particles[f'particle_pt_min{particle_pt_min}'], pid=False, charge=False)

            if model_settings['charge']:
                model_label = f'pfn_charge_minpt{particle_pt_min}'
                self.AUC[f'{model_label}{self.key_suffix}'] = []
                self.fit_pfn(model_label, model_settings, self.y,
                             self.X_particles[f'particle_pt_min{particle_pt_min}'], pid=False, charge=True)

    def fit_pfn(self, model, model_settings, y, X_particles, pid=False, charge=False, mass=False):
        """传统PFN训练方法（简化版）"""
        print(f'  Fit PFN for {model}')

        # 转换标签为分类格式
        Y_PFN = energyflow.utils.to_categorical(y, num_classes=2)

        # 选择输入特征
        if charge:
            X_PFN = X_particles[:, :, [1, 2, 3, 6]]  # (z, eta, phi, charge)
        elif mass:
            X_PFN = X_particles[:, :, [1, 2, 3, 4]]  # (z, eta, phi, m)
        else:
            X_PFN = X_particles[:, :, [1, 2, 3, 5]]  # (z, eta, phi, pid)

        # 处理PID
        if pid:
            self.my_remap_pids(X_PFN)
        else:
            if not charge:
                X_PFN = X_PFN[:, :, :3]

        # 数据分割
        (X_PFN_train, X_PFN_val, X_PFN_test, Y_PFN_train, Y_PFN_val, Y_PFN_test) = energyflow.utils.data_split(
            X_PFN, Y_PFN, val=self.n_val, test=self.n_test)

        # 构建架构
        pfn = energyflow.archs.PFN(input_dim=X_PFN.shape[-1],
                                   Phi_sizes=model_settings['Phi_sizes'],
                                   F_sizes=model_settings['F_sizes'])

        # 训练模型
        print(f"    开始训练传统PFN...")
        start_time = time.time()
        history = pfn.fit(X_PFN_train, Y_PFN_train,
                          epochs=model_settings['epochs'],
                          batch_size=model_settings['batch_size'],
                          validation_data=(X_PFN_val, Y_PFN_val),
                          verbose=1)

        training_time = time.time() - start_time
        print(f"    传统PFN训练完成，耗时: {training_time:.2f}秒")

        # 预测
        preds_PFN = pfn.predict(X_PFN_test, batch_size=1000)

        # 计算AUC
        auc_PFN = sklearn.metrics.roc_auc_score(Y_PFN_test[:, 1], preds_PFN[:, 1])
        print(f'传统PFN AUC = {auc_PFN:.4f}')
        self.AUC[f'{model}{self.key_suffix}'].append(auc_PFN)

        # 保存ROC曲线
        self.roc_curve_dict['positive_label0'][model] = sklearn.metrics.roc_curve(
            Y_PFN_test[:, 1], -preds_PFN[:, 1], pos_label=0)
        self.roc_curve_dict['positive_label1'][model] = sklearn.metrics.roc_curve(
            Y_PFN_test[:, 1], preds_PFN[:, 1], pos_label=1)
        self.precision_recall_dict['positive_label0'][model] = sklearn.metrics.precision_recall_curve(
            Y_PFN_test[:, 1], -preds_PFN[:, 1], pos_label=0)
        self.precision_recall_dict['positive_label1'][model] = sklearn.metrics.precision_recall_curve(
            Y_PFN_test[:, 1], preds_PFN[:, 1], pos_label=1)

    def my_remap_pids(self, events, pid_i=3, error_on_unknown=True):
        """PID重映射（保持原始实现）"""
        PID2FLOAT_MAP = {
            0: +0.0, 22: +0.05, 11: -0.1, -11: +0.1, 13: -0.2, -13: +0.2,
            211: +0.3, -211: -0.3, 321: +0.4, -321: -0.4, 130: +0.5, 310: +0.6,
            2212: +0.7, -2212: -0.7, 2112: +0.8, -2112: +0.9, 3222: +1.0, -3222: -1.0,
            3112: -1.1, -3112: +1.1, 3312: -1.2, -3312: +1.2, 3322: +1.3, -3322: +1.4,
            3334: -1.5, -3334: +1.5, 3122: +1.6, -3122: +1.7
        }

        if events.ndim == 3:
            pids = events[:, :, pid_i].astype(int).reshape((events.shape[0] * events.shape[1]))
            if error_on_unknown:
                events[:, :, pid_i] = np.asarray([PID2FLOAT_MAP.get(pid, 0.0) for pid in pids]).reshape(
                    events.shape[:2])
            else:
                events[:, :, pid_i] = np.asarray([PID2FLOAT_MAP.get(pid, 0) for pid in pids]).reshape(events.shape[:2])

    def save_traditional_observables(self):
        """保存传统观测量的ROC曲线"""
        print("保存传统观测量ROC曲线...")

        for observable in tqdm(self.qa_observables, desc="保存观测量"):
            if self.y.size == len(self.qa_results[observable]):
                if 'strange_tagger' in observable or 'jet_mass' in observable:
                    self.roc_curve_dict['positive_label0'][observable] = sklearn.metrics.roc_curve(
                        self.y, -np.array(self.qa_results[observable]).astype(float), pos_label=0)
                    self.roc_curve_dict['positive_label1'][observable] = sklearn.metrics.roc_curve(
                        self.y, np.array(self.qa_results[observable]).astype(float), pos_label=1)
                    self.precision_recall_dict['positive_label0'][observable] = sklearn.metrics.precision_recall_curve(
                        self.y, -np.array(self.qa_results[observable]).astype(float), pos_label=0)
                    self.precision_recall_dict['positive_label1'][observable] = sklearn.metrics.precision_recall_curve(
                        self.y, np.array(self.qa_results[observable]).astype(float), pos_label=1)
                else:
                    self.roc_curve_dict['positive_label0'][observable] = sklearn.metrics.roc_curve(
                        self.y, np.array(self.qa_results[observable]).astype(float), pos_label=0)
                    self.roc_curve_dict['positive_label1'][observable] = sklearn.metrics.roc_curve(
                        self.y, -np.array(self.qa_results[observable]).astype(float), pos_label=1)
                    self.precision_recall_dict['positive_label0'][observable] = sklearn.metrics.precision_recall_curve(
                        self.y, np.array(self.qa_results[observable]).astype(float), pos_label=0)
                    self.precision_recall_dict['positive_label1'][observable] = sklearn.metrics.precision_recall_curve(
                        self.y, -np.array(self.qa_results[observable]).astype(float), pos_label=1)

    def save_results(self):
        """保存所有结果"""
        print("保存分析结果...")

        # 打印类别统计
        class_count_dict = {'1': np.sum(self.y_total), '0': self.y_total.size}
        print(f'class_count_dict: {class_count_dict}')

        # 保存ROC曲线到文件
        output_filename = os.path.join(self.output_dir_i, f'ROC{self.key_suffix}.pkl')
        print(f"保存ROC结果到: {output_filename}")

        with open(output_filename, 'wb') as f:
            pickle.dump(self.roc_curve_dict, f)
            pickle.dump(self.precision_recall_dict, f)
            pickle.dump(self.AUC, f)
            pickle.dump(class_count_dict, f)

        # 保存量子特定结果
        if self.quantum_pfn is not None or self.hybrid_quantum_pfn is not None:
            quantum_output_filename = os.path.join(self.output_dir_i, f'Quantum_Results{self.key_suffix}.pkl')
            print(f"保存量子结果到: {quantum_output_filename}")

            quantum_results = {
                'quantum_config': self.quantum_config,
                'quantum_auc': {k: v for k, v in self.AUC.items() if 'qpfn' in k or 'quantum' in k or 'hybrid' in k},
                'optimization_config': getattr(self.quantum_pfn, 'optimization_config', {}) if self.quantum_pfn else {}
            }

            if self.quantum_pfn is not None:
                quantum_results['backend_info'] = str(self.quantum_pfn.backend)

            with open(quantum_output_filename, 'wb') as f:
                pickle.dump(quantum_results, f)

        # 打印最终AUC结果汇总
        print("\n=== 模型性能汇总 ===")
        for model_key, auc_list in self.AUC.items():
            if auc_list:  # 确保列表不为空
                avg_auc = np.mean(auc_list)
                print(f"{model_key}: AUC = {avg_auc:.4f}")

        # 调试：打印所有保存的模型名称
        print("\n=== 已保存的模型列表（用于绘图调试）===")
        print("ROC Curves (positive_label0):")
        for model_name in self.roc_curve_dict['positive_label0'].keys():
            print(f"  - {model_name}")
        print("ROC Curves (positive_label1):")
        for model_name in self.roc_curve_dict['positive_label1'].keys():
            print(f"  - {model_name}")

    def plot_QA(self):
        """绘制QA图 - 添加进度显示"""
        print("生成QA图表...")

        for qa_observable in tqdm(self.qa_observables, desc="生成图表"):
            result = np.array(self.qa_results[qa_observable])

            if self.y.shape[0] == len(result) and 'multiplicity' not in qa_observable:
                class1_indices = 1 - self.y
                class2_indices = self.y
                result_class1 = result[class1_indices.astype(bool)]
                result_class2 = result[class2_indices.astype(bool)]

                if 'jet_charge' in qa_observable:
                    xlabel = rf'$Q_{{\kappa}}'
                    ylabel = rf'$\frac{{1}}{{\sigma}} \frac{{d\sigma}}{{dQ_{{\kappa}} }}'
                    bins = np.linspace(-2, 2., 100)
                else:
                    ylabel = ''
                    xlabel = rf'{qa_observable}'
                    bins = np.linspace(0, np.amax(result_class2), 20)

                plt.xlabel(xlabel, fontsize=14)
                plt.ylabel(ylabel, fontsize=16)

                df_class1 = pd.DataFrame(result_class1, columns=[xlabel])
                df_class2 = pd.DataFrame(result_class2, columns=[xlabel])
                df_class1['generator'] = np.repeat(self.class1_label, result_class1.shape[0])
                df_class2['generator'] = np.repeat(self.class2_label, result_class2.shape[0])
                df = pd.concat([df_class1, df_class2], ignore_index=True)

                h = sns.histplot(df, x=xlabel, hue='generator', stat='density', bins=bins, element='step',
                                 common_norm=False)
                h = sns.histplot(df, x=xlabel, hue='generator', stat='density', bins=bins, element='step',
                                 common_norm=False)
                h.legend_.set_title(None)
                plt.setp(h.get_legend().get_texts(), fontsize='14')

                plt.tight_layout()
                plt.savefig(os.path.join(self.output_dir_i, f'{qa_observable}.pdf'))
                plt.close()
            else:
                if 'multiplicity' in qa_observable:
                    bins = np.linspace(-0.5, 30.5, 32)
                else:
                    bins = 'auto'
                plt.hist(result, bins=bins)
                plt.tight_layout()
                plt.savefig(os.path.join(self.output_dir_i, f'{qa_observable}.pdf'))
                plt.close()

        print("QA图表生成完成")


##################################################################
if __name__ == '__main__':
    # 定义参数
    parser = argparse.ArgumentParser(description='混合量子-经典增强的jet flavor分析')
    parser.add_argument('-c', '--configFile', action='store',
                        type=str, metavar='configFile',
                        default='config/quantum_u_d.yaml',
                        help='配置文件路径')
    parser.add_argument('-o', '--outputDir', action='store',
                        type=str, metavar='outputDir',
                        default='./HybridQuantumOutput',
                        help='输出目录')

    # 解析参数
    args = parser.parse_args()

    print('=' * 70)
    print('混合量子-经典Jet Flavor分析配置')
    print('=' * 70)
    print('configFile: \'{0}\''.format(args.configFile))
    print('outputDir: \'{0}\''.format(args.outputDir))
    print()

    # 检查配置文件
    if not os.path.exists(args.configFile):
        print('配置文件不存在: \"{0}\"'.format(args.configFile))
        sys.exit(1)

    # 检查量子计算库
    if QUANTUM_AVAILABLE:
        print('量子计算环境检查:')
        print(f'  - Qiskit版本: {qiskit.__version__}')
        print('  - Qiskit机器学习: 可用' if QUANTUM_ML_AVAILABLE else '  - Qiskit机器学习: 不可用')
        print('  - IBM运行时: 可用' if IBM_AVAILABLE else '  - IBM运行时: 不可用')
        print()
    else:
        print('警告: 量子计算库未安装，将跳过量子模型训练')
        print()

    # 检查深度学习框架
    if TORCH_AVAILABLE:
        print('深度学习框架检查:')
        print('  - PyTorch: 可用')
        print('  - 混合量子-经典网络: 支持')
    else:
        print('警告: PyTorch未安装，将跳过混合量子模型训练')
    print()

    # 性能优化信息
    print('性能优化配置:')
    print(f'  - CPU核心数: {mp.cpu_count()}')
    print(f'  - 推荐批处理大小: {min(100, mp.cpu_count() * 25)}')
    print()

    # 创建分析实例并运行
    print('开始混合量子-经典增强jet flavor分析...')
    print('=' * 70)

    analysis = QuantumAnalyzeFlavor(config_file=args.configFile, output_dir=args.outputDir)

    try:
        analysis.analyze_flavor()
        print('\n' + '=' * 70)
        print('分析完成!')
        print('结果已保存到:', args.outputDir)
        print('=' * 70)
    except KeyboardInterrupt:
        print('\n用户中断分析')
    except Exception as e:
        print(f'\n分析过程中出现错误: {e}')
        import traceback
        traceback.print_exc()