#!/usr/bin/env python
"""
CoLight 模型测试脚本

用法:
    python test_colight.py                           # 使用默认设置
    python test_colight.py --epoch 100               # 测试第100个epoch的模型
    python test_colight.py --epoch 130 --steps 7200  # 测试130epoch，运行7200步
    python test_colight.py --model_path /path/to/model  # 指定模型目录
    python test_colight.py --gui                     # 开启SUMO可视化界面
"""

import os
import sys
import argparse
import numpy as np
import torch
import json
import copy
import signal
import atexit

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import task
import trainer
import agent
import dataset
from common.registry import Registry
from common import interface
from common.utils import build_config  # 使用 common.utils 的 build_config
from utils.logger import setup_logging
import logging


def parse_args():
    parser = argparse.ArgumentParser(description='Test CoLight Model')
    parser.add_argument('--epoch', type=int, default=130, 
                        help='要加载的模型epoch数 (默认: 130)')
    parser.add_argument('--steps', type=int, default=3600, 
                        help='测试步数 (默认: 3600)')
    parser.add_argument('--network', type=str, default='sumo81',
                        help='路网名称 (默认: sumo81)')
    parser.add_argument('--prefix', type=str, default='test',
                        help='模型目录前缀 (默认: test)')
    parser.add_argument('--model_path', type=str, default=None,
                        help='模型文件路径（如果指定则覆盖默认路径）')
    parser.add_argument('--save_replay', action='store_true',
                        help='是否保存回放文件')
    parser.add_argument('--thread_num', type=int, default=4,
                        help='线程数 (默认: 4)')
    parser.add_argument('--seed', type=int, default=None,
                        help='随机种子')
    parser.add_argument('--gui', action='store_true',
                        help='开启SUMO可视化界面 (使用traci接口，速度较慢)')
    parser.add_argument('--delay', type=float, default=0.1,
                        help='GUI模式下每步的延迟时间(秒)，用于控制可视化速度 (默认: 0.1)')
    return parser.parse_args()


class TestArgs:
    """模拟 run.py 的命令行参数"""
    def __init__(self, args):
        self.thread_num = args.thread_num
        self.ngpu = "0"
        self.prefix = args.prefix
        self.seed = args.seed
        self.debug = False
        # 如果开启GUI，使用traci接口；否则使用libsumo（更快）
        self.interface = "traci" if args.gui else "libsumo"
        self.delay_type = "apx"
        self.task = "tsc"
        self.agent = "colight_pytorch_agent"  # 使用已注册的 agent 类名
        self.world = "sumo"
        self.network = args.network
        self.dataset = "onfly"
        self.gui = args.gui  # GUI 开关
        self.gui_delay = args.delay  # GUI 延迟


def run_test(args):
    """运行测试"""
    
    # 构建参数对象
    test_args = TestArgs(args)
    
    # 构建配置
    config, duplicates_warning = build_config(test_args)
    
    # 备份原始配置文件（因为框架会修改它）
    cfg_path = os.path.join('./configs/sim', f'{args.network}.cfg')
    with open(cfg_path, 'r') as f:
        original_cfg = json.load(f)
    original_cfg_backup = copy.deepcopy(original_cfg)
    
    # 覆盖测试相关配置
    config['model']['train_model'] = False
    config['model']['test_model'] = True
    config['model']['load_model'] = True
    config['model']['epsilon'] = 0.0  # 测试时不探索
    config['trainer']['episodes'] = args.epoch  # 要加载的epoch
    config['trainer']['test_steps'] = args.steps
    config['world']['saveReplay'] = args.save_replay
    
    # GUI 可视化配置
    config['world']['gui'] = args.gui
    
    print("=" * 60)
    print("CoLight 模型测试")
    print("=" * 60)
    print(f"路网: {args.network}")
    print(f"加载模型: epoch {args.epoch}")
    print(f"测试步数: {args.steps}")
    print(f"模型目录: data/output_data/tsc/sumo_colight_pytorch_agent/{args.network}/{args.prefix}/model/")
    if args.gui:
        print(f"🖥️  可视化: 开启 (使用traci接口，延迟={args.delay}秒)")
        print("   提示: 可使用 SUMO-GUI 的播放控制按钮调节速度")
    else:
        print(f"⚡ 可视化: 关闭 (使用libsumo加速)")
    print("=" * 60)
    
    try:
        # 注册配置
        interface.Command_Setting_Interface(config)
        interface.Logger_param_Interface(config)
        interface.World_param_Interface(config)
        
        if config['model'].get('graphic', False):
            param = Registry.mapping['world_mapping']['setting'].param
            roadnet_path = param['dir'] + param['roadnetFile']
            interface.Graph_World_Interface(roadnet_path)
        
        interface.Logger_path_Interface(config)
        
        # 创建输出目录
        output_path = Registry.mapping['logger_mapping']['path'].path
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        
        interface.Trainer_param_Interface(config)
        interface.ModelAgent_param_Interface(config)
        
        # 设置日志
        logger = setup_logging(logging.INFO)
        
        # 创建 trainer
        trainer_obj = Registry.mapping['trainer_mapping']['tsc'](logger)
        
        # 运行测试
        # drop_load=False 表示由 trainer 自动加载模型
        # drop_load=True 表示模型已经加载过了，不再重复加载
        print("\n开始测试...")
        
        if args.model_path:
            # 使用自定义模型路径，手动加载模型
            print(f"使用自定义模型路径: {args.model_path}")
            for ag in trainer_obj.agents:
                model_file = os.path.join(args.model_path, f'{args.epoch}_{ag.rank}.pt')
                if os.path.exists(model_file):
                    ag.model.load_state_dict(torch.load(model_file, map_location=ag.device, weights_only=True))
                    ag.target_model.load_state_dict(torch.load(model_file, map_location=ag.device, weights_only=True))
                    print(f"已加载模型: {model_file}")
                else:
                    print(f"警告: 模型文件不存在 {model_file}")
            result = trainer_obj.test(drop_load=True)  # 已手动加载，不再重复
        else:
            # 使用默认路径，由 trainer 自动加载
            result = trainer_obj.test(drop_load=False)  # 让 trainer 加载模型
        
        # 打印结果
        print("\n" + "=" * 60)
        print("测试结果")
        print("=" * 60)
        print(f"平均行程时间: {result.real_average_travel_time():.2f} 秒")
        print(f"平均奖励: {result.rewards():.4f}")
        print(f"平均排队长度: {result.queue():.4f}")
        print(f"平均延迟: {result.delay():.4f}")
        print(f"吞吐量: {int(result.throughput())} 辆")
        print("=" * 60)
        
        return result
        
    finally:
        # 恢复原始配置文件
        with open(cfg_path, 'w') as f:
            json.dump(original_cfg_backup, f, indent=2)
        print("\n配置文件已恢复")


def cleanup_traci():
    """清理 traci 连接"""
    try:
        import traci
        # 尝试关闭当前连接
        try:
            traci.close()
        except:
            pass
    except:
        pass


def signal_handler(signum, frame):
    """处理中断信号"""
    print("\n\n⚠️  收到中断信号，正在清理...")
    cleanup_traci()
    sys.exit(0)


if __name__ == '__main__':
    # 注册清理函数
    atexit.register(cleanup_traci)
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    args = parse_args()
    
    # 设置环境变量
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    
    # 先清理可能残留的连接
    cleanup_traci()
    
    # 运行测试
    try:
        run_test(args)
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断，正在清理...")
    except Exception as e:
        print(f"\n\n❌ 发生错误: {e}")
    finally:
        cleanup_traci()

