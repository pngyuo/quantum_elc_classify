#!/usr/bin/env python3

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
