#!/usr/bin/env python3

"""
量子化的Particle Flow Network (QPFN)实现
使用量子核、量子神经网络等量子机器学习方法
"""

import os
import sys
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import pickle

# 量子计算库
import qiskit
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.algorithms.optimizers import COBYLA, SPSA, L_BFGS_B
from qiskit.circuit import Parameter, ParameterVector
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes, EfficientSU2
from qiskit.quantum_info import SparsePauliOp

# 量子机器学习
from qiskit_machine_learning.algorithms import VQC, QSVC
from qiskit_machine_learning.kernels import QuantumKernel
from qiskit_machine_learning.neural_networks import CircuitQNN, TwoLayerQNN
from qiskit_machine_learning.connectors import TorchConnector

# 量子模拟器和真实硬件接口
from qiskit_aer import Aer
from qiskit_ibm_runtime import QiskitRuntimeService, Session, Estimator, Sampler
from qiskit.providers.fake_provider import FakeManila, FakeAuckland

# PyTorch集成
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# 警告抑制
import warnings

warnings.filterwarnings("ignore")


class QuantumFeatureMap:
    """量子特征映射类"""

    def __init__(self, n_features: int, n_qubits: Optional[int] = None,
                 reps: int = 2, entanglement: str = 'full'):
        self.n_features = n_features
        self.n_qubits = n_qubits or min(n_features, 8)  # 限制量子比特数
        self.reps = reps
        self.entanglement = entanglement

        # 创建特征映射电路
        self.feature_map = ZZFeatureMap(
            feature_dimension=self.n_qubits,
            reps=reps,
            entanglement=entanglement,
            insert_barriers=True
        )

    def get_circuit(self) -> QuantumCircuit:
        return self.feature_map


class QuantumAnsatz:
    """量子变分电路类"""

    def __init__(self, n_qubits: int, layers: int = 3, entanglement: str = 'linear'):
        self.n_qubits = n_qubits
        self.layers = layers
        self.entanglement = entanglement

        # 创建变分电路
        self.ansatz = EfficientSU2(
            num_qubits=n_qubits,
            reps=layers,
            entanglement=entanglement,
            insert_barriers=True
        )

    def get_circuit(self) -> QuantumCircuit:
        return self.ansatz


class QuantumKernelPFN:
    """基于量子核的PFN替代方案"""

    def __init__(self, n_features: int, n_qubits: int = 8, backend_name: str = 'aer_simulator'):
        self.n_features = n_features
        self.n_qubits = min(n_qubits, n_features)
        self.backend_name = backend_name

        # 特征预处理
        self.scaler = MinMaxScaler(feature_range=(0, 2 * np.pi))

        # 创建量子特征映射
        self.feature_map = QuantumFeatureMap(n_features, self.n_qubits).get_circuit()

        # 设置后端
        self.backend = self._setup_backend()

        # 创建量子核
        self.quantum_kernel = QuantumKernel(
            feature_map=self.feature_map,
            quantum_instance=self.backend
        )

        # QSVC分类器
        self.qsvc = QSVC(quantum_kernel=self.quantum_kernel)

    def _setup_backend(self):
        """设置量子后端"""
        if self.backend_name == 'aer_simulator':
            return Aer.get_backend('aer_simulator')
        elif self.backend_name == 'fake_manila':
            return FakeManila()
        elif self.backend_name == 'fake_auckland':
            return FakeAuckland()
        else:
            # 尝试连接IBM量子云服务
            try:
                service = QiskitRuntimeService()
                return service.least_busy(operational=True, simulator=False)
            except:
                print("无法连接IBM量子云，使用本地模拟器")
                return Aer.get_backend('aer_simulator')

    def preprocess_data(self, X: np.ndarray) -> np.ndarray:
        """数据预处理"""
        # 标准化到[0, 2π]范围
        X_scaled = self.scaler.fit_transform(X)
        # 截断到量子比特数
        return X_scaled[:, :self.n_qubits]

    def fit(self, X: np.ndarray, y: np.ndarray):
        """训练量子核模型"""
        X_processed = self.preprocess_data(X)
        self.qsvc.fit(X_processed, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测"""
        X_processed = self.preprocess_data(X)
        return self.qsvc.predict(X_processed)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """预测概率"""
        X_processed = self.preprocess_data(X)
        # QSVC没有直接的概率预测，使用决策函数
        decision_scores = self.qsvc.decision_function(X_processed)
        # 转换为概率
        probas = 1 / (1 + np.exp(-decision_scores))
        return np.column_stack([1 - probas, probas])


class QuantumNeuralPFN:
    """基于量子神经网络的PFN"""

    def __init__(self, n_features: int, n_qubits: int = 8, layers: int = 3):
        self.n_features = n_features
        self.n_qubits = min(n_qubits, n_features)
        self.layers = layers

        # 特征预处理
        self.scaler = StandardScaler()

        # 创建量子电路
        self._create_quantum_circuit()

        # 创建量子神经网络
        self._create_qnn()

        # PyTorch集成
        self._create_torch_model()

    def _create_quantum_circuit(self):
        """创建量子电路"""
        # 特征映射
        self.feature_map = ZZFeatureMap(
            feature_dimension=self.n_qubits,
            reps=2,
            entanglement='full'
        )

        # 变分电路
        self.ansatz = EfficientSU2(
            num_qubits=self.n_qubits,
            reps=self.layers,
            entanglement='linear'
        )

        # 组合电路
        self.qc = QuantumCircuit(self.n_qubits)
        self.qc.compose(self.feature_map, inplace=True)
        self.qc.compose(self.ansatz, inplace=True)

    def _create_qnn(self):
        """创建量子神经网络"""
        # 可观测量
        observables = [SparsePauliOp.from_list([("Z" + "I" * (self.n_qubits - 1), 1)])]

        # 量子神经网络
        self.qnn = CircuitQNN(
            circuit=self.qc,
            input_params=self.feature_map.parameters,
            weight_params=self.ansatz.parameters,
            observables=observables,
            quantum_instance=Aer.get_backend('aer_simulator')
        )

    def _create_torch_model(self):
        """创建PyTorch模型"""
        # 量子层
        self.qlayer = TorchConnector(self.qnn)

        # 完整模型
        class QuantumModel(nn.Module):
            def __init__(self, quantum_layer, n_features, n_qubits):
                super().__init__()
                self.pre_net = nn.Sequential(
                    nn.Linear(n_features, 64),
                    nn.ReLU(),
                    nn.Linear(64, n_qubits)
                )
                self.quantum_layer = quantum_layer
                self.post_net = nn.Sequential(
                    nn.Linear(1, 32),
                    nn.ReLU(),
                    nn.Linear(32, 2)
                )

            def forward(self, x):
                x = self.pre_net(x)
                x = self.quantum_layer(x)
                x = self.post_net(x)
                return x

        self.model = QuantumModel(self.qlayer, self.n_features, self.n_qubits)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 20,
            batch_size: int = 32, learning_rate: float = 0.01):
        """训练模型"""
        # 数据预处理
        X_scaled = self.scaler.fit_transform(X)

        # 转换为PyTorch张量
        X_tensor = torch.FloatTensor(X_scaled)
        y_tensor = torch.LongTensor(y)

        # 数据加载器
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # 优化器和损失函数
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()

        # 训练循环
        self.model.train()
        for epoch in range(epochs):
            epoch_loss = 0
            for batch_x, batch_y in dataloader:
                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            if (epoch + 1) % 5 == 0:
                print(f'Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss / len(dataloader):.4f}')

    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测"""
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_tensor)
            predictions = torch.argmax(outputs, dim=1)

        return predictions.numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """预测概率"""
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probas = torch.softmax(outputs, dim=1)

        return probas.numpy()


class QuantumPFNManager:
    """量子PFN管理器"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.models = {}
        self.results = {}

    def create_quantum_kernel_model(self, X_train: np.ndarray, model_name: str) -> QuantumKernelPFN:
        """创建量子核模型"""
        n_features = X_train.shape[-1]
        n_qubits = min(8, n_features)  # 限制量子比特数量

        backend = self.config.get('quantum_backend', 'aer_simulator')
        model = QuantumKernelPFN(n_features, n_qubits, backend)

        self.models[f'{model_name}_qkernel'] = model
        return model

    def create_quantum_neural_model(self, X_train: np.ndarray, model_name: str) -> QuantumNeuralPFN:
        """创建量子神经网络模型"""
        n_features = X_train.shape[-1]
        n_qubits = min(6, n_features)  # QNN需要更少的量子比特
        layers = self.config.get('quantum_layers', 2)

        model = QuantumNeuralPFN(n_features, n_qubits, layers)

        self.models[f'{model_name}_qnn'] = model
        return model

    def train_and_evaluate(self, X_train: np.ndarray, y_train: np.ndarray,
                           X_test: np.ndarray, y_test: np.ndarray,
                           model_name: str):
        """训练和评估量子模型"""
        print(f"\n训练量子模型: {model_name}")
        print(f"训练数据形状: {X_train.shape}")
        print(f"测试数据形状: {X_test.shape}")

        # 数据降维处理（量子计算资源限制）
        if X_train.shape[1] > 8:
            print("数据维度过高，进行PCA降维...")
            from sklearn.decomposition import PCA
            pca = PCA(n_components=8)
            X_train = pca.fit_transform(X_train.reshape(X_train.shape[0], -1))
            X_test = pca.transform(X_test.reshape(X_test.shape[0], -1))
        else:
            X_train = X_train.reshape(X_train.shape[0], -1)
            X_test = X_test.reshape(X_test.shape[0], -1)

        results = {}

        # 1. 量子核方法
        try:
            print("训练量子核模型...")
            qk_model = self.create_quantum_kernel_model(X_train, model_name)
            qk_model.fit(X_train, y_train)

            # 评估
            y_pred_proba = qk_model.predict_proba(X_test)[:, 1]
            auc_qk = roc_auc_score(y_test, y_pred_proba)

            results['quantum_kernel'] = {
                'auc': auc_qk,
                'model': qk_model,
                'predictions': y_pred_proba
            }

            print(f"量子核 AUC: {auc_qk:.4f}")

        except Exception as e:
            print(f"量子核训练失败: {str(e)}")
            results['quantum_kernel'] = None

        # 2. 量子神经网络方法
        try:
            print("训练量子神经网络...")
            qnn_model = self.create_quantum_neural_model(X_train, model_name)

            epochs = self.config.get('quantum_epochs', 10)
            batch_size = self.config.get('quantum_batch_size', 32)

            qnn_model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size)

            # 评估
            y_pred_proba = qnn_model.predict_proba(X_test)[:, 1]
            auc_qnn = roc_auc_score(y_test, y_pred_proba)

            results['quantum_neural'] = {
                'auc': auc_qnn,
                'model': qnn_model,
                'predictions': y_pred_proba
            }

            print(f"量子神经网络 AUC: {auc_qnn:.4f}")

        except Exception as e:
            print(f"量子神经网络训练失败: {str(e)}")
            results['quantum_neural'] = None

        self.results[model_name] = results
        return results

    def save_results(self, output_dir: str):
        """保存结果"""
        os.makedirs(output_dir, exist_ok=True)

        # 保存量子模型结果
        quantum_results = {}
        for model_name, results in self.results.items():
            quantum_results[model_name] = {}
            for method, result in results.items():
                if result is not None:
                    quantum_results[model_name][method] = {
                        'auc': result['auc'],
                        'predictions': result['predictions']
                    }

        with open(os.path.join(output_dir, 'quantum_results.pkl'), 'wb') as f:
            pickle.dump(quantum_results, f)

        # 保存ROC曲线数据
        self.plot_roc_curves(output_dir)

    def plot_roc_curves(self, output_dir: str):
        """绘制ROC曲线"""
        plt.figure(figsize=(12, 8))

        colors = ['blue', 'red', 'green', 'orange', 'purple']
        color_idx = 0

        for model_name, results in self.results.items():
            for method, result in results.items():
                if result is not None:
                    # 这里需要y_test，实际使用时需要传入
                    # fpr, tpr, _ = roc_curve(y_test, result['predictions'])
                    # plt.plot(fpr, tpr, color=colors[color_idx % len(colors)],
                    #         label=f'{model_name}_{method} (AUC = {result["auc"]:.3f})')
                    color_idx += 1

        plt.plot([0, 1], [0, 1], 'k--', alpha=0.6)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Quantum Models ROC Curves')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(output_dir, 'quantum_roc_curves.pdf'))
        plt.close()


def quantum_backend_setup(backend_type: str = 'simulator'):
    """量子后端设置"""
    if backend_type == 'simulator':
        return Aer.get_backend('aer_simulator')
    elif backend_type == 'fake_device':
        return FakeManila()
    elif backend_type == 'ibm_cloud':
        try:
            # 需要先设置IBM Quantum账户
            service = QiskitRuntimeService(
                channel="ibm_quantum",
                # token="YOUR_IBM_QUANTUM_TOKEN"  # 需要替换为实际token
            )
            return service.least_busy(operational=True, simulator=False)
        except Exception as e:
            print(f"IBM云后端连接失败: {e}")
            print("使用本地模拟器...")
            return Aer.get_backend('aer_simulator')


def main_quantum_training_example():
    """主要的量子训练示例"""
    # 模拟配置
    config = {
        'quantum_backend': 'aer_simulator',
        'quantum_epochs': 15,
        'quantum_batch_size': 64,
        'quantum_layers': 2
    }

    # 创建模拟数据
    np.random.seed(42)
    n_samples = 1000
    n_features = 6  # 限制特征数量

    X_train = np.random.randn(n_samples, n_features)
    y_train = np.random.randint(0, 2, n_samples)
    X_test = np.random.randn(200, n_features)
    y_test = np.random.randint(0, 2, 200)

    # 创建量子PFN管理器
    qpfn_manager = QuantumPFNManager(config)

    # 训练和评估
    results = qpfn_manager.train_and_evaluate(
        X_train, y_train, X_test, y_test, 'demo_qpfn'
    )

    # 保存结果
    qpfn_manager.save_results('./quantum_output')

    print("\n量子训练完成！")
    print(f"结果保存在: ./quantum_output")


if __name__ == "__main__":
    main_quantum_training_example()