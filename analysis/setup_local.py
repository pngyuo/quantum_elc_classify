#!/usr/bin/env python3

"""
本地环境设置和测试脚本
用于配置量子PFN运行环境
"""

import os
import sys
import subprocess
import platform
import importlib.util


def check_python_version():
    """检查Python版本"""
    version = sys.version_info
    print(f"Python版本: {version.major}.{version.minor}.{version.micro}")

    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ 错误: 需要Python 3.8或更高版本")
        return False
    else:
        print("✅ Python版本检查通过")
        return True


def install_package(package_name, pip_name=None):
    """安装Python包"""
    if pip_name is None:
        pip_name = package_name

    try:
        importlib.util.find_spec(package_name)
        print(f"✅ {package_name} 已安装")
        return True
    except ImportError:
        print(f"⚠️  {package_name} 未安装，正在安装...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])
            print(f"✅ {package_name} 安装成功")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ {package_name} 安装失败: {e}")
            return False


def setup_quantum_environment():
    """设置量子计算环境"""
    print("\n🔧 设置量子计算环境...")

    # 核心依赖包
    packages = [
        ("qiskit", "qiskit>=0.44.0"),
        ("qiskit_aer", "qiskit-aer>=0.12.0"),
        ("qiskit_machine_learning", "qiskit-machine-learning>=0.7.0"),
        ("numpy", "numpy>=1.21.0"),
        ("scipy", "scipy>=1.7.0"),
        ("scikit-learn", "scikit-learn>=1.3.0"),
        ("matplotlib", "matplotlib>=3.5.0"),
        ("pandas", "pandas>=1.5.0"),
        ("seaborn", "seaborn>=0.11.0")
    ]

    # 可选包
    optional_packages = [
        ("qiskit_ibm_runtime", "qiskit-ibm-runtime>=0.11.0"),
        ("qiskit_ibm_provider", "qiskit-ibm-provider>=0.6.0"),
        ("torch", "torch>=2.0.0"),
        ("tensorflow", "tensorflow>=2.10.0"),
        ("energyflow", "energyflow>=1.3.0"),
        ("keras_tuner", "keras-tuner"),
        ("particle", "particle"),
        ("numba", "numba")
    ]

    failed_packages = []

    # 安装核心包
    print("\n📦 安装核心依赖包...")
    for package, pip_name in packages:
        if not install_package(package, pip_name):
            failed_packages.append(package)

    # 安装可选包
    print("\n📦 安装可选依赖包...")
    for package, pip_name in optional_packages:
        if not install_package(package, pip_name):
            print(f"⚠️  可选包 {package} 安装失败，某些功能可能不可用")

    if failed_packages:
        print(f"\n❌ 以下核心包安装失败: {failed_packages}")
        return False
    else:
        print("\n✅ 所有核心包安装成功")
        return True


def test_quantum_backend():
    """测试量子后端"""
    print("\n🧪 测试量子后端...")

    try:
        import qiskit
        from qiskit_aer import Aer
        from qiskit import QuantumCircuit

        print(f"✅ Qiskit版本: {qiskit.__version__}")

        # 测试本地模拟器
        simulator = Aer.get_backend('aer_simulator')
        print(f"✅ 本地模拟器可用: {simulator.name}")

        # 创建简单测试电路
        qc = QuantumCircuit(2, 2)
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()

        # 运行测试
        job = simulator.run(qc, shots=100)
        result = job.result()
        counts = result.get_counts(qc)
        print(f"✅ 量子电路测试成功: {counts}")

        return True

    except Exception as e:
        print(f"❌ 量子后端测试失败: {e}")
        return False


def test_ibm_quantum():
    """测试IBM量子云连接（可选）"""
    print("\n☁️  测试IBM量子云连接（可选）...")

    try:
        from qiskit_ibm_runtime import QiskitRuntimeService

        # 检查是否已保存账户
        try:
            service = QiskitRuntimeService()
            backends = service.backends()
            print(f"✅ IBM量子云连接成功，可用后端数: {len(backends)}")
            return True
        except Exception as e:
            print(f"⚠️  IBM量子云未配置或连接失败: {e}")
            print("   提示: 如需使用IBM量子云，请先注册并配置token")
            print("   注册地址: https://quantum-computing.ibm.com/")
            return False

    except ImportError:
        print("⚠️  IBM量子运行时库未安装，跳过云端测试")
        return False


def create_sample_data():
    """创建示例数据文件"""
    print("\n📁 创建示例数据...")

    # 创建目录
    data_dir = "training_data"
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"✅ 创建目录: {data_dir}")

    # 检查是否存在真实数据文件
    real_data_path = "F:\\下载\\ml-eic-flavor-main\\training_data\\LOjets.txt"
    if os.path.exists(real_data_path):
        print(f"✅ 发现真实数据文件: {real_data_path}")
        return True

    # 创建示例数据文件
    sample_file = os.path.join(data_dir, "sample_jets.txt")
    if not os.path.exists(sample_file):
        import numpy as np

        # 生成示例jet数据
        header = "proc event qg ct jet pt eta phi pid jetpT"

        with open(sample_file, 'w') as f:
            f.write(header + "\n")

            # 生成1000个示例事件
            for event in range(1000):
                qg = np.random.choice([1, 2])  # u=2, d=1
                jet_pt = np.random.uniform(15, 50)
                n_particles = np.random.randint(5, 20)

                for i in range(n_particles):
                    proc = 99
                    ct = i + 1
                    jet_id = 1
                    pt = np.random.exponential(2.0) + 0.1
                    eta = np.random.normal(0, 1.5)
                    phi = np.random.uniform(-np.pi, np.pi)
                    pid = np.random.choice([211, -211, 321, -321, 2212, -2212, 11, -11, 22])

                    f.write(f"{proc} {event} {qg} {ct} {jet_id} {pt:.3f} {eta:.3f} {phi:.3f} {pid} {jet_pt:.3f}\n")

        print(f"✅ 创建示例数据文件: {sample_file}")

        # 更新配置文件中的路径
        update_config_path(sample_file)

    return True


def update_config_path(sample_file):
    """更新配置文件中的数据路径"""
    config_file = "config/quantum_u_d.yaml"

    if os.path.exists(config_file):
        with open(config_file, 'r', encoding='utf-8') as f:
            content = f.read()

        # 替换路径
        updated_content = content.replace(
            "- 'F:\\下载\\ml-eic-flavor-main\\training_data\\LOjets.txt'",
            f"- '{sample_file}'"
        )

        with open(config_file, 'w', encoding='utf-8') as f:
            f.write(updated_content)

        print(f"✅ 更新配置文件路径: {config_file}")


def create_run_script():
    """创建运行脚本"""
    print("\n📝 创建运行脚本...")

    # 本地运行脚本
    local_script = """#!/usr/bin/env python3

'''
本地量子PFN运行脚本
'''

import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from quantum_analyze_flavor import QuantumAnalyzeFlavor

def main():
    print("=== 启动量子PFN训练 ===")

    # 配置文件路径
    config_file = 'config/quantum_u_d.yaml'
    output_dir = './quantum_output'

    # 检查配置文件
    if not os.path.exists(config_file):
        print(f"错误: 配置文件不存在 {config_file}")
        return

    try:
        # 创建分析器实例
        analyzer = QuantumAnalyzeFlavor(
            config_file=config_file,
            output_dir=output_dir
        )

        # 运行分析
        analyzer.analyze_flavor()

        print("=== 量子PFN训练完成 ===")
        print(f"结果保存在: {output_dir}")

    except Exception as e:
        print(f"运行失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
"""

    with open('run_local.py', 'w', encoding='utf-8') as f:
        f.write(local_script)

    # 使脚本可执行
    if platform.system() != 'Windows':
        os.chmod('run_local.py', 0o755)

    print("✅ 创建本地运行脚本: run_local.py")


def setup_ibm_quantum():
    """设置IBM量子云账户"""
    print("\n☁️  IBM量子云账户设置...")
    print("如果您有IBM Quantum账户，请按以下步骤配置:")
    print("1. 访问 https://quantum-computing.ibm.com/")
    print("2. 登录并获取API token")
    print("3. 运行以下Python代码保存token:")
    print()
    print("from qiskit_ibm_runtime import QiskitRuntimeService")
    print("QiskitRuntimeService.save_account(")
    print("    channel='ibm_quantum',")
    print("    token='YOUR_TOKEN_HERE'")
    print(")")
    print()

    choice = input("是否现在配置IBM量子云账户? (y/n): ").lower()

    if choice == 'y':
        try:
            from qiskit_ibm_runtime import QiskitRuntimeService

            token = input("请输入您的IBM Quantum API token: ").strip()
            if token:
                QiskitRuntimeService.save_account(
                    channel="ibm_quantum",
                    token=token,
                    overwrite=True
                )
                print("✅ IBM量子云账户配置成功")

                # 测试连接
                service = QiskitRuntimeService()
                backends = service.backends()
                print(f"✅ 连接成功，可用后端: {len(backends)}个")
                return True
            else:
                print("⚠️  未输入token，跳过配置")
        except Exception as e:
            print(f"❌ IBM量子云配置失败: {e}")

    return False


def main():
    """主设置函数"""
    print("🚀 量子PFN环境设置向导")
    print("=" * 50)

    # 检查Python版本
    if not check_python_version():
        return

    # 设置量子环境
    if not setup_quantum_environment():
        print("❌ 量子环境设置失败")
        return

    # 测试量子后端
    if not test_quantum_backend():
        print("❌ 量子后端测试失败")
        return

    # 测试IBM量子云（可选）
    test_ibm_quantum()

    # 创建示例数据
    create_sample_data()

    # 创建运行脚本
    create_run_script()

    # IBM量子云设置（可选）
    setup_ibm_quantum()

    print("\n" + "=" * 50)
    print("✅ 环境设置完成！")
    print("\n📋 下一步操作:")
    print("1. 运行本地测试: python run_local.py")
    print("2. 检查输出目录: ./quantum_output")
    print("3. 如有问题，检查配置文件: config/quantum_u_d.yaml")

    print("\n🔧 调试选项:")
    print("- 只运行传统模型: 在配置文件中设置 models: [pfn]")
    print("- 只运行量子模型: 在配置文件中设置 models: [qpfn]")
    print("- 使用更少数据: 减少配置文件中的 n_train, n_val, n_test")


if __name__ == "__main__":
    main()