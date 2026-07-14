#!/usr/bin/env python3
"""
LibSignal 精简版运行入口
支持 SUMO 多路网场景
"""

import os
import sys
import argparse
import logging
import time
from datetime import datetime

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import task
from trainer.tsc_trainer import TSCTrainer
import agent
import dataset
from common.registry import Registry
from common import interface
from common.utils import build_config
from utils.logger import setup_logging


# 命令行参数
parser = argparse.ArgumentParser(description='LibSignal - SUMO runner')
parser.add_argument('--thread_num', type=int, default=4, help='number of threads')
parser.add_argument('--ngpu', type=str, default="0", help='gpu to be used')
parser.add_argument('--prefix', type=str, default='test', help="experiment prefix")
parser.add_argument('--seed', type=int, default=None, help="random seed")
parser.add_argument('--debug', type=bool, default=True)
parser.add_argument('--interface', type=str, default="libsumo", 
                    choices=['libsumo','traci'], help="SUMO interface type")
parser.add_argument('--delay_type', type=str, default="apx", 
                    choices=['apx','real'], help="delay calculation method")

# 简化的参数（固定值）
parser.add_argument('-t', '--task', type=str, default="tsc", help="task type")
parser.add_argument('-a', '--agent', type=str, default="colight_pytorch_agent",
                    help="agent type")
parser.add_argument('-w', '--world', type=str, default="sumo", help="simulator (fixed to sumo)")
parser.add_argument('-n', '--network', type=str, default="81", help="network name")
parser.add_argument('-d', '--dataset', type=str, default='onfly', help='dataset type')
parser.add_argument('--config', type=str, default=None, help='config file path (optional)')

args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.ngpu

logging_level = logging.INFO
if args.debug:
    logging_level = logging.DEBUG


class Runner:
    """简化的运行器"""
    
    def __init__(self, pArgs):
        """初始化运行器"""
        self.args = pArgs
        self.config, self.duplicate_config = build_config(pArgs)
        self.config_registry()
    
    def config_registry(self):
        """注册配置到Registry"""
        interface.Command_Setting_Interface(self.config)
        interface.Logger_param_Interface(self.config)
        interface.World_param_Interface(self.config)
        
        # 如果需要图结构（CoLight等）
        if self.config['model'].get('graphic', False):
            param = Registry.mapping['world_mapping']['setting'].param
            roadnet_path = param['dir'] + param['roadnetFile']
            interface.Graph_World_Interface(roadnet_path)
        
        interface.Logger_path_Interface(self.config)
        
        # 创建输出目录
        output_path = Registry.mapping['logger_mapping']['path'].path
        if not os.path.exists(output_path):
            os.makedirs(output_path)
            print(f"📁 创建输出目录: {output_path}")
        
        interface.Trainer_param_Interface(self.config)
        interface.ModelAgent_param_Interface(self.config)
    
    def run(self):
        """运行训练/测试"""
        logger = setup_logging(logging_level)
        
        print(f"\n{'='*60}")
        print(f"🚦 LibSignal 精简版")
        print(f"{'='*60}")
        print(f"任务类型: {self.args.task}")
        print(f"智能体: {self.args.agent}")
        print(f"仿真器: {self.args.world}")
        print(f"路网: {self.args.network}")
        print(f"接口: {self.args.interface}")
        print(f"前缀: {self.args.prefix}")
        print(f"{'='*60}\n")
        
        # 创建训练器
        self.trainer = TSCTrainer(logger)
        
        # 创建任务
        self.task = Registry.mapping['task_mapping'][self.args.task](self.trainer)
        
        # 运行
        start_time = time.time()
        self.task.run()
        
        elapsed = time.time() - start_time
        logger.info(f"✅ 总耗时: {elapsed:.2f}秒 ({elapsed/60:.1f}分钟)")
        print(f"\n{'='*60}")
        print(f"✅ 训练/测试完成！")
        print(f"总耗时: {elapsed:.2f}秒 ({elapsed/60:.1f}分钟)")
        print(f"输出目录: {Registry.mapping['logger_mapping']['path'].path}")
        print(f"{'='*60}\n")


if __name__ == '__main__':
    # 检查SUMO环境
    if 'SUMO_HOME' not in os.environ:
        print("❌ 错误: 未设置 SUMO_HOME 环境变量")
        print("请先设置: export SUMO_HOME=/path/to/sumo")
        sys.exit(1)
    
    network = args.network
    data_dir = os.path.join('data', 'raw_data', network)
    sim_cfg_path = os.path.join('configs', 'sim', f'{network}.cfg')

    if not os.path.exists(sim_cfg_path):
        print(f"❌ 错误: 未找到仿真配置文件 {sim_cfg_path}")
        sys.exit(1)

    required_files = [f'{network}.net.xml', f'{network}.sumocfg']
    missing_files = [f for f in required_files if not os.path.exists(os.path.join(data_dir, f))]
    
    if missing_files:
        print(f"❌ 错误: 缺少数据文件: {missing_files}")
        print(f"请确保 {data_dir} 目录包含所有必要文件")
        sys.exit(1)
    
    flow_file = os.path.join(data_dir, f'{network}.rou.xml')
    if not os.path.exists(flow_file):
        print(f"\n⚠️  警告: 未找到车流文件 {network}.rou.xml")
        print("请先补齐对应场景的 route 文件后再运行。\n")
        sys.exit(1)
    
    # 运行
    runner = Runner(args)
    runner.run()

