#!/usr/bin/env python3

"""
量子云运行脚本
用于在IBM量子云或其他量子云平台运行量子PFN
"""

import os
import sys
import time
import yaml
from datetime import datetime


def setup_ibm_quantum_cloud():
    """设置IBM量子云环境"""
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService, Session, Estimator, Sampler

        print("🔗 连接IBM量子云...")

        # 初始化服务
        service = QiskitRuntimeService()

        # 获取可用的后端
        backends = service.backends()
        print(f"✅ 发现 {len(backends)} 个可用后端")

        # 选择最佳后端
        operational_backends = [b for b in backends if b.operational]
        if not operational_backends:
            print("❌ 没有可用的运行后端")
            return None, None

        # 按队列长度排序，选择最空闲的
        best_backend = min(operational_backends, key=lambda b: b.status().pending_jobs)

        print(f"🎯 选择后端: {best_backend.name}")
        print(f"   量子比特数: {best_backend.configuration().n_qubits}")
        print(f"   队列长度: {best_backend.status().pending_jobs}")

        return service, best_backend

    except Exception as e:
        print(f"❌ IBM量子云连接失败: {e}")
        return None, None


def optimize_for_cloud_execution(config_file):
    """为云端执行优化配置"""
    print("⚙️  优化云端执行配置...")

    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 云端优化设置
    cloud_optimizations = {
        # 减少数据量以节省量子资源
        'n_train': min(config.get('n_train', 1000000), 100000),
        'n_val': min(config.get('n_val', 200000), 20000),
        'n_test': min(config.get('n_test', 200000), 20000),

        # 量子配置优化
        'quantum': {
            'backend': 'ibm_cloud',
            'max_qubits': 5,  # 限制为较小的量子比特数
            'use_quantum_kernel': True,
            'use_vqc': False,  # VQC在真实硬件上可能较慢
            'feature_map_reps': 1,  # 减少电路深度
            'ansatz_reps': 1,
            'max_iterations': 50,  # 减少优化迭代
            'shots': 512,  # 减少shots以节省时间
            'use_error_mitigation': True,  # 启用错误缓解
            'pca_components': 5,  # 进一步减少特征维度
        }
    }

    # 更新配置
    config.update(cloud_optimizations)
    config['quantum'].update(cloud_optimizations['quantum'])

    # 保存优化后的配置
    cloud_config_file = config_file.replace('.yaml', '_cloud.yaml')
    with open(cloud_config_file, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    print(f"✅ 云端优化配置保存为: {cloud_config_file}")
    return cloud_config_file


def run_with_session_management(config_file):
    """使用Session管理运行量子作业"""
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService, Session

        service, backend = setup_ibm_quantum_cloud()
        if backend is None:
            return False

        print(f"🚀 启动量子Session在后端: {backend.name}")

        # 创建Session来减少排队时间
        with Session(service=service, backend=backend.name) as session:
            print(f"✅ Session ID: {session.session_id}")

            # 导入并运行量子分析
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
            from quantum_analyze_flavor import QuantumAnalyzeFlavor

            # 创建分析器实例
            analyzer = QuantumAnalyzeFlavor(
                config_file=config_file,
                output_dir=f'./quantum_cloud_output_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
            )

            # 更新量子后端为当前session的后端
            if hasattr(analyzer, 'quantum_pfn') and analyzer.quantum_pfn:
                analyzer.quantum_pfn.backend = backend

            # 运行分析
            start_time = time.time()
            analyzer.analyze_flavor()
            end_time = time.time()

            print(f"🎉 量子云计算完成! 总用时: {end_time - start_time:.2f} 秒")
            return True

    except Exception as e:
        print(f"❌ 量子云运行失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def estimate_quantum_cost(config):
    """估算量子计算成本"""
    print("💰 估算量子计算成本...")

    # 基础参数
    n_total = config.get('n_train', 0) + config.get('n_val', 0) + config.get('n_test', 0)
    quantum_config = config.get('quantum', {})
    shots = quantum_config.get('shots', 1024)
    max_qubits = quantum_config.get('max_qubits', 5)

    # 估算电路执行次数
    n_circuits_per_model = max_qubits * 2  # 特征映射 + 变分电路
    n_training_iterations = quantum_config.get('max_iterations', 50)

    total_shots = n_circuits_per_model * n_training_iterations * shots

    print(f"📊 成本估算:")
    print(f"   数据样本数: {n_total:,}")
    print(f"   量子比特数: {max_qubits}")
    print(f"   每次shots: {shots}")
    print(f"   训练迭代: {n_training_iterations}")
    print(f"   估计总shots: {total_shots:,}")

    # IBM量子成本估算 (假设价格)
    estimated_seconds = total_shots / 1000  # 粗略估算
    print(f"   估计运行时间: {estimated_seconds / 60:.1f} 分钟")
    print(f"   ⚠️  实际成本取决于具体的IBM定价")


def monitor_job_status():
    """监控量子作业状态"""
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService

        service = QiskitRuntimeService()

        print("📊 检查当前作业状态...")

        # 获取最近的作业
        jobs = service.jobs(limit=5)

        if not jobs:
            print("   没有找到最近的作业")
            return

        print(f"   最近 {len(jobs)} 个作业:")
        for job in jobs:
            print(f"   - {job.job_id()}: {job.status()}")

        # 检查队列状态
        backends = service.backends(operational=True)
        print(f"\n📈 后端队列状态:")
        for backend in backends[:5]:  # 显示前5个后端
            status = backend.status()
            print(f"   {backend.name}: {status.pending_jobs} 个排队作业")

    except Exception as e:
        print(f"⚠️  无法获取作业状态: {e}")


def run_quantum_comparison():
    """运行量子vs经典性能比较"""
    print("🔬 运行量子vs经典性能比较...")

    configs = [
        ('本地模拟器', 'config/quantum_u_d.yaml', {'quantum': {'backend': 'aer_simulator'}}),
        ('IBM量子云', 'config/quantum_u_d_cloud.yaml', {'quantum': {'backend': 'ibm_cloud'}})
    ]

    results = {}

    for name, config_file, overrides in configs:
        print(f"\n🧪 测试配置: {name}")

        try:
            # 创建临时配置文件
            with open('config/quantum_u_d.yaml', 'r') as f:
                config = yaml.safe_load(f)

            # 应用覆盖设置
            for key, value in overrides.items():
                if key in config:
                    config[key].update(value)
                else:
                    config[key] = value

            temp_config = f'temp_{name.lower().replace(" ", "_")}_config.yaml'
            with open(temp_config, 'w') as f:
                yaml.dump(config, f)

            # 运行测试
            if name == 'IBM量子云':
                success = run_with_session_management(temp_config)
            else:
                # 运行本地测试
                from quantum_analyze_flavor import QuantumAnalyzeFlavor
                analyzer = QuantumAnalyzeFlavor(
                    config_file=temp_config,
                    output_dir=f'./test_output_{name.lower().replace(" ", "_")}'
                )
                analyzer.analyze_flavor()
                success = True

            results[name] = 'success' if success else 'failed'

            # 清理临时文件
            os.remove(temp_config)

        except Exception as e:
            print(f"❌ {name} 测试失败: {e}")
            results[name] = 'failed'

    # 显示比较结果
    print(f"\n📋 测试结果总结:")
    for name, status in results.items():
        status_icon = "✅" if status == 'success' else "❌"
        print(f"   {status_icon} {name}: {status}")


def main():
    """主函数"""
    print("☁️  量子云PFN运行脚本")
    print("=" * 50)

    # 检查配置文件
    config_file = 'config/quantum_u_d.yaml'
    if not os.path.exists(config_file):
        print(f"❌ 配置文件不存在: {config_file}")
        print("   请先运行 python setup_local.py 进行环境设置")
        return

    # 加载配置
    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 显示菜单
    print("\n📋 选择运行模式:")
    print("1. IBM量子云运行 (推荐)")
    print("2. 本地模拟器运行")
    print("3. 量子vs经典性能比较")
    print("4. 检查量子云状态")
    print("5. 成本估算")

    choice = input("\n请选择 (1-5): ").strip()

    if choice == '1':
        # IBM量子云运行
        cloud_config = optimize_for_cloud_execution(config_file)
        estimate_quantum_cost(yaml.safe_load(open(cloud_config, 'r')))

        confirm = input("\n继续在IBM量子云运行? (y/n): ").lower()
        if confirm == 'y':
            run_with_session_management(cloud_config)

    elif choice == '2':
        # 本地模拟器运行
        print("🖥️  启动本地模拟器运行...")
        os.system('python run_local.py')

    elif choice == '3':
        # 性能比较
        run_quantum_comparison()

    elif choice == '4':
        # 检查状态
        monitor_job_status()

    elif choice == '5':
        # 成本估算
        estimate_quantum_cost(config)

    else:
        print("❌ 无效选择")


if __name__ == "__main__":
    main()